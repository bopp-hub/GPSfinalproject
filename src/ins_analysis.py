"""Calibrated DAS-only strapdown propagation from GPS fixes, baselines, missed-fix bridging, uncertainty budget.

Each window starts at a fresh GPS fix (time of validity + latency, on the EGI/DAS time base): position = GPS,
velocity and attitude = EGI. Afterwards only calibrated DAS accelerometers and gyros are used, with calibration
fitted on the other half of the sortie. Predictions are compared with later GPS fixes.
Baselines: zero-order hold (ZOH), constant GPS velocity from the previous fix pair (CV-GPS), and two
PRIVILEGED EGI-based references that use GPS-aided EGI velocity: EGI dead reckoning (EGI-DR) and constant
EGI velocity (CV-EGI).
"""
import numpy as np
import pandas as pd

import config as C
from src import preprocessing as pre
from src.navigation import cumint, dcm, integ, propagate

HORIZONS = [0.25, 0.5, 0.75, 1.0, 2.0, 5.0, 10.0]
NST = int((max(HORIZONS) + 0.5) * C.HZ)
PRED = {"ins": "DAS-only INS", "egidr": "EGI-DR (privileged)", "cvegi": "CV-EGI (privileged)", "cvgps": "CV-GPS", "zoh": "ZOH"}
MAX_WINDOWS = 3000


def _windows_for(f, E, ev, tf, cal, rng):
    """Window starts: every fix that begins a single missed fix, every fix in dynamic flight, 3 % of the rest."""
    te = tf + C.TAU_H
    valid = (f["moving"] & f["acc_ok"]).astype(int); cv = np.r_[0, np.cumsum(valid)]
    fix_of = np.searchsorted(ev, E.i0.to_numpy())
    dyn = (np.abs(np.nan_to_num(E.av_egi)) >= 1) | (np.nan_to_num(E.ah_egi) >= 1.5) | (np.nan_to_num(E.nz) >= 2)
    rows = []
    for q, i in enumerate(fix_of):
        if i < 1 or not np.isfinite(te[i]):
            continue
        s0 = int(np.ceil(te[i] * C.HZ))
        lim = s0 + int(2.5 * C.HZ)
        if s0 < 1 or s0 + NST + 2 >= f["n"] or cv[lim + 1] - cv[s0] < lim + 1 - s0:
            continue
        missed = E.step.iat[q] == 2
        if missed or dyn[q] or rng.random() < 0.03:
            rows.append((i, s0, q, missed))
    if len(rows) > MAX_WINDOWS:
        keep = [r for r in rows if r[3]]
        rest = [r for r in rows if not r[3]]
        rows = keep + [rest[k] for k in rng.choice(len(rest), MAX_WINDOWS, replace=False)]
    return rows


def sortie_windows(f, E, geo, cal, rng):
    ev, tf = geo[0], geo[1]
    rows = _windows_for(f, E, ev, tf, cal, rng)
    if len(rows) < 5:
        return None, None
    I0 = np.array([r[0] for r in rows]); S0 = np.array([r[1] for r in rows])
    te = tf + C.TAU_H
    v0 = np.stack([f["vn"][S0], f["ve"][S0], -f["vz"][S0]], 1)
    frac0 = (S0 * C.DT - te[I0])[:, None]
    prev_ok = np.round((tf[I0] - tf[I0 - 1]) / C.GPS_PERIOD) == 1
    with np.errstate(divide="ignore", invalid="ignore"):
        vgps = pre.gps_ned(f, ev[I0], ev[I0 - 1]) / (tf[I0] - tf[I0 - 1])[:, None]
    vgps[~prev_ok] = np.nan
    cn, ce, cu = cumint(f["vn"]), cumint(f["ve"]), cumint(f["vz"])
    valid = (f["moving"] & f["acc_ok"]).astype(int); cv = np.r_[0, np.cumsum(valid)]
    r = C.LEVER_DAS_FT
    out = {"row": np.array([x[2] for x in rows]), "missed_first": np.array([x[3] for x in rows]),
           "disp_ratio": E.disp_ratio.to_numpy()[[x[2] for x in rows]]}
    av0 = np.where(E.das_frac >= 0.99, E.av_das, E.av_egi).astype(float)
    out["av0"] = av0[out["row"]]
    ins = {H: np.full((len(S0), 3), np.nan) for H in HORIZONS}
    for half in (0, 1):
        sel = (S0 < cal["mid"]) if half == 0 else (S0 >= cal["mid"])
        if not sel.any():
            continue
        Pos, Vel, Att = propagate(f, S0[sel], NST, cal["P_for_h1"] if half == 0 else cal["P_for_h2"])
        C0 = f["C"][S0[sel]]
        w0 = np.stack([f["ep"][S0[sel]], f["eq"][S0[sel]], f["er"][S0[sel]]], 1) * np.pi / 180
        dv0 = np.einsum("nij,nj->ni", C0, np.cross(w0, r))         # DAS-point minus EGI-point velocity
        ii = np.arange(sel.sum())
        for H in HORIZONS:
            j = _fix_near(tf, tf[I0[sel]] + H)
            k = np.clip(np.nan_to_num(te[j] * C.HZ - S0[sel]), 0, NST)
            k0 = np.floor(k).astype(int); k1 = np.minimum(k0 + 1, NST); wk = (k - k0)[:, None]
            p = (1 - wk) * Pos[ii, k0] + wk * Pos[ii, k1] + v0[sel] * frac0[sel]
            Ct = Att[ii, np.round(k).astype(int)]
            ins[H][sel] = p + dv0 * (te[j] - te[I0[sel]])[:, None] - np.einsum("nij,j->ni", Ct, r) + np.einsum("nij,j->ni", C0, r)
    for H in HORIZONS:
        j = _fix_near(tf, tf[I0] + H)
        good = np.abs(tf[j] - tf[I0] - H) <= 0.06
        kend = np.minimum(S0 + int(H * C.HZ) + 1, f["n"] - 1)
        good &= (cv[kend + 1] - cv[S0]) >= (kend + 1 - S0)                 # valid DAS data through the horizon
        g = pre.gps_ned(f, ev[j], ev[I0]); g[~good] = np.nan
        dt = (te[j] - te[I0])[:, None]
        out[f"ins_{H}"] = (ins[H] - g).astype(np.float32)
        out[f"egidr_{H}"] = (np.stack([integ(cn, te[I0], te[j]), integ(ce, te[I0], te[j]), -integ(cu, te[I0], te[j])], 1) - g).astype(np.float32)
        out[f"cvegi_{H}"] = (v0 * dt - g).astype(np.float32)
        out[f"cvgps_{H}"] = (vgps * dt - g).astype(np.float32)
        out[f"zoh_{H}"] = (-g).astype(np.float32)
        out[f"nsteps_{H}"] = np.round((tf[j] - tf[I0]) / C.GPS_PERIOD).astype(np.float32)
        sl = [slice(s, s + int(H * C.HZ) + 1) for s in S0]
        out[f"avmax_{H}"] = np.array([np.nanmax(np.abs(f["eaz"][q] / C.G - 1.0)) for q in sl], np.float32)
        out[f"ahmax_{H}"] = np.array([np.nanmax(np.hypot(f["eax"][q], f["eay"][q]) / C.G) for q in sl], np.float32)
        out[f"cmin_{H}"] = np.array([np.nanmin(f["c_up"][q]) for q in sl], np.float32)
    return out, S0


def _fix_near(tf, tgt):
    j = np.clip(np.searchsorted(tf, tgt), 1, len(tf) - 1)
    return np.where(np.abs(tf[j - 1] - tgt) < np.abs(tf[j] - tgt), j - 1, j)


def sensitivities(f, W, S0, cal, rng, nmax=40):
    """Position change at each horizon for one perturbation at a time, on a subset of windows."""
    hi = np.flatnonzero((W["avmax_1.0"] >= 1.5) | (W["ahmax_1.0"] >= 2.5))
    lo = np.flatnonzero((W["avmax_1.0"] < 0.3) & (W["ahmax_1.0"] < 0.3) & (W["cmin_1.0"] >= 0.5))
    pick = np.r_[rng.permutation(hi)[:nmax], rng.permutation(lo)[:nmax]]
    if len(pick) < 4:
        return None
    s = S0[pick]
    kk = [int(round(H * C.HZ)) for H in HORIZONS]
    def run(mod=None, ff=None, dlag=0):
        out = np.full((len(s), len(HORIZONS), 3), np.nan)
        for half in (0, 1):
            m = (s < cal["mid"]) if half == 0 else (s >= cal["mid"])
            if not m.any():
                continue
            P = dict(cal["P_for_h1"] if half == 0 else cal["P_for_h2"])
            if mod:
                P = mod(P)
            if dlag:
                P = {k: (v[0], v[1], v[2] + dlag) for k, v in P.items()}
            Pos, _, _ = propagate(ff or f, s[m], NST, P)
            out[m] = Pos[:, kk]
        return out
    base = run()
    def pert(k, ds=0.0, db=0.0):
        def fn(P):
            sc, b, L = P[k]
            P[k] = (sc / (1 + ds) if ds else sc, b - db * sc if db else b, L)
            return P
        return fn
    res = {"group": np.where(np.isin(pick, hi), "high", "low")}
    for name, fn in {"accel_scale_1pct_z": pert("nzd", ds=0.01), "accel_bias_10mg_x": pert("nx", db=0.01),
                     "accel_bias_10mg_y": pert("ny", db=0.01), "accel_bias_10mg_z": pert("nzd", db=0.01),
                     "gyro_bias_0.1dps_x": pert("p", db=0.1), "gyro_bias_0.1dps_y": pert("q", db=0.1),
                     "gyro_bias_0.1dps_z": pert("r", db=0.1), "gyro_scale_1pct_y": pert("q", ds=0.01)}.items():
        res[name] = np.linalg.norm(run(mod=fn) - base, axis=2)
    res["das_timing_50ms"] = np.linalg.norm(run(dlag=1) - base, axis=2)
    g = dict(f)
    for k, sd in (("nx", 0.0035), ("ny", 0.0047), ("nz", 0.015), ("p", 1.8), ("q", 1.8), ("r", 2.3)):
        g[k] = f[k] + rng.normal(0, sd, f["n"])
    res["noise_measured_level"] = np.linalg.norm(run(ff=g) - base, axis=2)
    for name, ax in (("init_roll_0.1deg", "roll"), ("init_pitch_0.1deg", "pitch"), ("init_heading_0.1deg", "hdg")):
        g = dict(f); g[ax] = f[ax].copy(); g[ax][s] += 0.1
        g["C"] = f["C"].copy(); g["C"][s] = dcm(*(np.radians(g[k][s]) for k in ("roll", "pitch", "hdg")))
        res[name] = np.linalg.norm(run(ff=g) - base, axis=2)
    L = np.array([10.0, 0, 0])
    res["antenna_lever_10ft"] = np.stack([np.linalg.norm(np.einsum("nij,j->ni", f["C"][s + k], L) - np.einsum("nij,j->ni", f["C"][s], L), axis=1) for k in kk], 1)
    res["dv_over_H"] = np.stack([np.linalg.norm(np.stack([f[c][s + k] - f[c][s] for c in ("vn", "ve", "vz")], 1), axis=1) for k in kk], 1)
    return {k: (v.astype(np.float32) if k != "group" else v) for k, v in res.items()}


# ====================================================================== aggregation

def window_table(WS):
    rows = []
    for sid, W in WS:
        for H in HORIZONS:
            d = dict(sortie=sid, H=H, missed_first=W["missed_first"], nsteps=W[f"nsteps_{H}"], cmin=W[f"cmin_{H}"],
                     avmax=W[f"avmax_{H}"], ahmax=W[f"ahmax_{H}"], av0=W["av0"], disp_ratio=W["disp_ratio"])
            for k in PRED:
                e = W[f"{k}_{H}"].astype(float)
                d[f"{k}_3d"] = np.linalg.norm(e, axis=1); d[f"{k}_v"] = np.abs(e[:, 2])
            d["ins_minus_egidr_3d"] = np.linalg.norm(W[f"ins_{H}"].astype(float) - W[f"egidr_{H}"].astype(float), axis=1)
            rows.append(pd.DataFrame(d))
    T = pd.concat(rows, ignore_index=True)
    T = T[np.isfinite(T.ins_3d)]
    T["regime"] = np.select([(T.avmax < 0.3) & (T.ahmax < 0.3) & (T.cmin >= 0.5), (T.avmax >= 1.5) & (T.cmin >= 0.5),
                             (T.ahmax >= 2.0) & (T.avmax < 0.5) & (T.cmin >= 0)], ["low dynamics", "pull-up", "level turn"], "other")
    return T


def horizon_summary(T):
    N = T[~T.missed_first & (T.nsteps == (T.H / C.GPS_PERIOD).round()) & (T.regime != "other")]
    rows = []
    for (reg, H), g in N.groupby(["regime", "H"]):
        row = dict(regime=reg, horizon_s=H, n=len(g), n_sorties=g.sortie.nunique())
        for k in list(PRED) + ["ins_minus_egidr"]:
            row[f"{k}_p50"] = g[f"{k}_3d"].median(); row[f"{k}_p90"] = g[f"{k}_3d"].quantile(0.9)
        rows.append(row)
    return pd.DataFrame(rows)


def bridging(T):
    """Single confirmed missed fixes (displacement ratio 1.6-2.4): predict the post-gap fix 0.5 s ahead.
    Controls: 0.5 s spans of two normal steps at similar vertical acceleration."""
    base = T[(T.H == 0.5) & (T.nsteps == 2) & (T.cmin >= 0.5)]
    rows = []
    for lab, lo, hi in (("|av| < 0.5 g", -0.5, 0.5), ("av 0.5-1.5 g", 0.5, 1.5), ("av >= 1.5 g", 1.5, 9)):
        for kind, g in (("missed-fix bridge", base[base.missed_first & base.disp_ratio.between(1.6, 2.4)]),
                        ("control: two normal steps", base[~base.missed_first])):
            g = g[(g.av0 >= lo) & (g.av0 < hi)]
            if len(g) >= 10:
                row = dict(vertical_accel=lab, kind=kind, n=len(g), n_sorties=g.sortie.nunique())
                for k in PRED:
                    row[f"{k}_p50"] = g[f"{k}_3d"].median()
                rows.append(row)
    return pd.DataFrame(rows)


def error_budget(SENS, STATS, T, sig_gps):
    """1-sigma position budget: perturbation sensitivities x measured (or stated assumed) error magnitudes.
    Correlated initialization: INS-GPS compares GPS(t) with an INS started at GPS(t0), so GPS error enters as
    its change sqrt(2)*sigma_fix; the initial-velocity term scales with sqrt(2(1-rho)), rho = correlation of
    GPS-aided EGI velocity error with GPS velocity error (0.5 tabulated)."""
    rows = []
    for s in SENS:
        for k, v in s.items():
            if k == "group":
                continue
            for q, H in enumerate(HORIZONS):
                for grp in ("high", "low"):
                    m = s["group"] == grp
                    if m.any():
                        rows.append(dict(source=k, group=grp, H=H, rms=float(np.sqrt(np.mean(v[m, q] ** 2)))))
    SE = pd.DataFrame(rows).groupby(["source", "group", "H"]).rms.median().unstack("H")
    St = pd.DataFrame(STATS)
    med = lambda c: float(np.nanmedian(St[c])) if c in St else np.nan
    mag = {"accel_scale_1pct_z": med("nzd_scale_change") / 0.01, "accel_bias_10mg_x": med("nx_bias_wander") / 0.01,
           "accel_bias_10mg_y": med("ny_bias_wander") / 0.01, "accel_bias_10mg_z": med("nzd_bias_wander") / 0.01,
           "gyro_bias_0.1dps_x": med("p_bias_wander") / 0.1, "gyro_bias_0.1dps_y": med("q_bias_wander") / 0.1,
           "gyro_bias_0.1dps_z": med("r_bias_wander") / 0.1, "gyro_scale_1pct_y": med("q_scale_change") / 0.01,
           "noise_measured_level": 1.0, "das_timing_50ms": 1 / np.sqrt(12),
           "init_roll_0.1deg": 1.0, "init_pitch_0.1deg": 1.0, "init_heading_0.1deg": 1.0,      # ASSUMED 0.1 deg
           "antenna_lever_10ft": 1.0}                                                          # ASSUMED 10 ft
    tau_sd, sig_v, rho = 0.02, 0.3, 0.5          # GPS-EGI offset (s), EGI velocity error (ft/s, ASSUMED), correlation
    obs = T[~T.missed_first & (T.nsteps == (T.H / C.GPS_PERIOD).round())]
    obs = obs.assign(group=np.select([obs.regime == "low dynamics", obs.regime.isin(["pull-up", "level turn"])], ["low", "high"], ""))
    o = obs[obs.group != ""].groupby(["group", "H"]).agg(obs_ins_gps_p68=("ins_3d", lambda x: x.quantile(0.68)),
                                                          obs_ins_egidr_p68=("ins_minus_egidr_3d", lambda x: x.quantile(0.68)))
    rows = []
    for grp in ("low", "high"):
        for H in HORIZONS:
            t = {s: float(SE.loc[(s, grp), H] * m) for s, m in mag.items() if (s, grp) in SE.index}
            inertial = np.sqrt(sum(v ** 2 for k, v in t.items() if k != "antenna_lever_10ft"))
            dv = float(SE.loc[("dv_over_H", grp), H])
            extra = [np.sqrt(6) * sig_gps, tau_sd * dv, np.sqrt(3) * sig_v * np.sqrt(2 * (1 - rho)) * H, t.get("antenna_lever_10ft", 0)]
            rows.append(dict(group=grp, horizon_s=H, **t, gps_fix_noise=extra[0], gps_time_offset=extra[1], init_velocity_rho05=extra[2],
                             predicted_ins_gps=float(np.sqrt(inertial ** 2 + sum(e ** 2 for e in extra))),
                             predicted_ins_egidr=float(inertial),
                             observed_ins_gps_p68=o.loc[(grp, H), "obs_ins_gps_p68"] if (grp, H) in o.index else np.nan,
                             observed_ins_egidr_p68=o.loc[(grp, H), "obs_ins_egidr_p68"] if (grp, H) in o.index else np.nan))
    return pd.DataFrame(rows), mag
