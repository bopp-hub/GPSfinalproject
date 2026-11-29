"""Training and held-out evaluation of the Kalman filters against simple baselines.

Windows (14 s, starting 6 s before an event, one strapdown/measurement set shared by every method):
  natural single missed fix (displacement-confirmed, upright), short inverted freeze (1-5 s), and artificial
  withholding of 0.5/1/2/5 s of normal fixes in straight-and-level flight, level turns and pull-ups.
Methods: ZOH, CV (last GPS fix pair), INS-w0 (strapdown from the window start, no GPS: same initialization as
the filters), INS-restart (DAS-only INS restarted at the last fix with EGI velocity/attitude: PRIVILEGED),
KF-std, KF-Q, KF-R, KF-QR, and KF-std/KF-QR with EGI attitude (not independent; sensitivity only).
Tuning (training sorties only): q0, kappa and lambda make the median NIS of regular updates match the chi-square
median in low-dynamics, high-load and pull-up updates respectively. Gap endpoints are never used for tuning.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2

import config as C
from src import kalman_filter as KF
from src import preprocessing as pre
from src.navigation import propagate

PRE_S, WIN_S = 6.0, 14.0
NST = int(WIN_S * C.HZ)
WITHHOLD = [0.5, 1.0, 2.0, 5.0]
METHODS = ["ZOH", "CV", "INS-w0", "INS-restart", "KF-std", "KF-Q", "KF-R", "KF-QR", "KF-std-EGIatt", "KF-QR-EGIatt"]
KFM = METHODS[4:]


def select_sorties(SUM):
    """80 screened sorties: the 50 with most natural pull-up missed fixes + 30 random others; 40/40 split."""
    D = SUM[SUM.ins_ok & (SUM.acc_ok_frac >= 0.9)].copy()
    top = D.sort_values(["n_pullup_miss", "file"], ascending=[False, True]).head(50)
    rest = D[~D.file.isin(top.file)].sort_values("file")
    pick = pd.concat([top, rest.sample(min(30, len(rest)), random_state=C.SEED)])
    rng = np.random.default_rng(C.SEED)
    pick = pick.iloc[rng.permutation(len(pick))].reset_index(drop=True)
    pick["split"] = np.where(np.arange(len(pick)) < len(pick) // 2, "train", "test")
    return pick[["file", "tail", "n_pullup_miss", "split"]]


def _events(E, tf):
    E = E.copy()
    E["fix"] = E["fixidx"]
    run_ok = (E.step == 1).astype(int)
    E["next20_normal"] = run_ok[::-1].rolling(21, min_periods=21).sum()[::-1] >= 21
    ev = []
    nat = E[E.missed & E.disp_ratio.between(1.6, 2.4) & (E.c_min >= 0.5) & ~E.near_inv]
    for _, r in nat.sample(min(len(nat), 60), random_state=1).iterrows():
        reg = "pull-up" if r.av >= 1.5 else ("straight-level" if abs(r.av) < 0.3 and r.ah < 0.3 else "other")
        ev.append((int(r.fix), int(r.fix) + 1, (), "natural missed fix", reg, 0.5))
    for _, r in E[(E.step >= 4) & (E.step <= 20) & (E.c_min < 0)].head(30).iterrows():
        ev.append((int(r.fix), int(r.fix) + 1, (), "inverted freeze", "inverted", float(r.step) * C.GPS_PERIOD))
    cand = {"straight-level": E.next20_normal & (E.av.abs() < 0.3) & (E.ah < 0.3) & (E.c_min >= 0.5),
            "level turn": E.next20_normal & (E.ah >= 2) & (E.av.abs() < 0.5) & (E.c_min >= 0),
            "pull-up": E.next20_normal & (E.av >= 1.5) & (E.c_min >= 0.5)}
    for reg, m in cand.items():
        c = E[m]
        for _, r in c.sample(min(len(c), 12), random_state=2).iterrows():
            e = int(r.fix)
            for W in WITHHOLD:
                k = int(round(W / C.GPS_PERIOD))
                ev.append((e, e + k, tuple(range(e + 1, e + k)), "artificial withholding", reg, W))
    return ev


def build_windows(f, E, cal, name, split):
    """Strapdown inputs, measurement schedule and baselines for every event window of one sortie."""
    ev = pre.fresh_fixes(f)
    tf = pre.fix_times(f, ev)
    E = E.copy(); E["fixidx"] = np.searchsorted(ev, E.i0.to_numpy())
    te_h, te_v = tf + C.TAU_H, tf + C.TAU_V
    valid = (f["moving"] & f["acc_ok"]).astype(int); cv = np.r_[0, np.cumsum(valid)]
    W = []
    for e, j_end, withheld, typ, reg, Wd in _events(E, tf):
        if j_end >= len(tf) or not (np.isfinite(tf[e]) and np.isfinite(tf[j_end])):
            continue
        w0 = int(np.searchsorted(tf, tf[e] - PRE_S))
        if w0 < 1 or not np.isfinite(te_h[w0]) or tf[e] - tf[w0] < PRE_S - 0.5:
            continue
        s0 = int(np.ceil(te_h[w0] * C.HZ))
        k_end = int(round(te_h[j_end] * C.HZ)) - s0
        if s0 + NST + 2 >= f["n"] or cv[s0 + NST + 1] - cv[s0] < NST + 1 or not 1 <= k_end <= NST:
            continue
        W.append(dict(e=e, j_end=j_end, withheld=set(withheld), typ=typ, reg=reg, W=Wd, w0=w0, s0=s0, k_end=k_end))
    if not W:
        return None
    S0 = np.array([w["s0"] for w in W])
    keys = ("u", "u_ea", "meas", "z", "nload", "nload_ea", "aup_fix", "aup_fix_ea", "x0", "k_end", "k_last", "zoh", "cv",
            "ins_restart", "z_end", "aup_event")
    out = {k: [] for k in keys}; meta = []
    for half in (0, 1):
        sel = np.flatnonzero((S0 < cal["mid"]) if half == 0 else (S0 >= cal["mid"]))
        if not len(sel):
            continue
        P = cal["P_for_h1"] if half == 0 else cal["P_for_h2"]
        sd = KF.strapdown_inputs(f, S0[sel], NST, P, "das")
        se = KF.strapdown_inputs(f, S0[sel], NST, P, "egi")
        for q, wi in enumerate(sel):
            w = W[wi]; s0 = w["s0"]
            js = [j for j in range(w["w0"] + 1, len(tf)) if np.isfinite(te_h[j]) and te_h[j] * C.HZ - s0 <= NST
                  and j not in w["withheld"] and not (w["e"] < j < w["j_end"])]
            meas = np.zeros(NST + 1, bool); z = np.full((NST + 1, 3), np.nan)
            g = pre.gps_ned(f, ev[np.array(js, int)], np.full(len(js), ev[w["w0"]]))
            Vel, Att = sd["Vel"][q], sd["Att"][q]
            for jj, j in enumerate(js):
                k = int(round(te_h[j] * C.HZ)) - s0
                if 1 <= k <= NST:
                    zz = g[jj].copy()
                    tk = (s0 + k) * C.DT
                    zz[:2] += Vel[k, :2] * (tk - te_h[j]); zz[2] += Vel[k, 2] * (tk - te_v[j])   # latency alignment
                    z[k] = zz - Att[k] @ C.R_ANT_FT; meas[k] = True
            k_end = w["k_end"]
            kl = np.flatnonzero(meas[:k_end])
            if len(kl) < 2 or not meas[k_end]:
                continue
            k_last, k_prev = kl[-1], kl[-2]
            v0 = np.array([f["vn"][s0], f["ve"][s0], -f["vz"][s0]])
            roll = lambda a: np.r_[np.nan, pd.Series(a).rolling(5, min_periods=1).mean().to_numpy()]
            out["u"].append(sd["u"][q]); out["u_ea"].append(se["u"][q])
            out["meas"].append(meas); out["z"].append(z)
            out["nload"].append(sd["nload"][q]); out["nload_ea"].append(se["nload"][q])
            out["aup_fix"].append(roll(sd["a_up"][q])); out["aup_fix_ea"].append(roll(se["a_up"][q]))
            out["x0"].append(np.r_[v0 * (s0 * C.DT - te_h[w["w0"]]) - Att[0] @ C.R_ANT_FT, v0])
            out["k_end"].append(k_end); out["k_last"].append(k_last)
            out["zoh"].append(z[k_last])
            out["cv"].append(z[k_last] + (z[k_last] - z[k_prev]) / ((k_last - k_prev) * C.DT) * ((k_end - k_last) * C.DT))
            out["z_end"].append(z[k_end]); out["ins_restart"].append(np.full(3, np.nan))
            out["aup_event"].append(float(np.nanmean(sd["a_up"][q][k_last:k_end])))
            meta.append(dict(file=name, split=split, typ=w["typ"], reg=w["reg"], W=w["W"], half=half, start_last=s0 + k_last))
    if not meta:
        return None
    M = pd.DataFrame(meta)
    res = {k: np.array(v) for k, v in out.items()}
    for half in (0, 1):                      # privileged baseline: restart at the last fix with EGI state
        sel = np.flatnonzero(M.half.to_numpy() == half)
        if len(sel):
            Pos, _, _ = propagate(f, M.start_last.to_numpy()[sel], 120, cal["P_for_h1"] if half == 0 else cal["P_for_h2"])
            for q, i in enumerate(sel):
                res["ins_restart"][i] = res["z"][i][res["k_last"][i]] + Pos[q, res["k_end"][i] - res["k_last"][i]]
    res["meta"] = M
    return res


def concat(parts):
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "meta"}
    D["meta"] = pd.concat([p["meta"] for p in parts], ignore_index=True)
    return D


def subset(D, m):
    return {k: (v[m] if k != "meta" else v[m].reset_index(drop=True)) for k, v in D.items()}


def run_kf(D, params, egi_attitude=False, record=False, idx=None):
    sfx = "_ea" if egi_attitude else ""
    sl = slice(None) if idx is None else idx
    inp = dict(u=D["u" + sfx][sl], meas=D["meas"][sl], z=D["z"][sl], nload=D["nload" + sfx][sl],
               aup_fix=D["aup_fix" + sfx][sl], x0=D["x0"][sl])
    return KF.run(inp, params, record)


def regular_updates(meas):
    """Updates whose previous update was one fix period (5 +-1 steps) earlier."""
    last = np.full(meas.shape[0], -100); reg = np.zeros_like(meas)
    for k in range(meas.shape[1]):
        m = meas[:, k]
        reg[:, k] = m & (k - last <= 6) & (last >= 0)
        last = np.where(m, k, last)
    return reg


def measurement_sigmas(E_train):
    """Baseline R from low-dynamics per-step GPS-minus-EGI increment residuals (a consistency statistic)."""
    m = E_train.normal & (E_train.c_min >= 0.5) & (E_train.av_egi.abs() < 0.3) & (E_train.ah_egi < 0.3)
    rv, rh = E_train.resv[m].to_numpy(float), E_train.resh[m].to_numpy(float)
    sv_step = 1.4826 * np.median(np.abs(rv - np.median(rv)))
    sh_step = np.median(rh) / np.sqrt(2 * np.log(2))                 # Rayleigh median -> per-axis sigma
    return dict(sh=float(sh_step / np.sqrt(2)), sv0=float(sv_step / np.sqrt(2)))


def tune(T, base):
    reg = regular_updates(T["meas"])
    nl = np.c_[np.ones((len(reg), 1)), T["nload"]]
    aup = np.nan_to_num(T["aup_fix"])
    low, hiload, pull = reg & (nl < 1.3) & (np.abs(aup) < 0.3), reg & (nl >= 3) & (aup < 0.5), reg & (aup >= 1.5)
    med3, med1 = chi2.median(3), chi2.median(1)
    log = []
    def best(grid, mk, mask, col, target):
        vals = {}
        for v in grid:
            o = run_kf(T, mk(v)); vals[v] = float(np.nanmedian(o[col][mask]))
            log.append(dict(**mk(v), criterion=col, value=vals[v], target=target))
        return min(vals, key=lambda v: abs(np.log(vals[v] / target)))
    q0 = best([0.1, 0.3, 1, 3, 10, 30, 100], lambda v: {**base, "q0": v}, low, "nis", med3)
    kap = best([0, 1, 3, 10, 30, 100, 300], lambda v: {**base, "q0": q0, "kappa": v}, hiload, "nis", med3)
    lams = [0, 3, 10, 30, 100, 300, 1000]
    lam_r = best(lams, lambda v: {**base, "q0": q0, "lam": v}, pull, "nis_v", med1)
    lam_qr = best(lams, lambda v: {**base, "q0": q0, "kappa": kap, "lam": v}, pull, "nis_v", med1)
    P = {"KF-std": {**base, "q0": q0}, "KF-Q": {**base, "q0": q0, "kappa": kap}, "KF-R": {**base, "q0": q0, "lam": lam_r},
         "KF-QR": {**base, "q0": q0, "kappa": kap, "lam": lam_qr}}
    return P, pd.DataFrame(log)


def _ins_w0(D):
    x = D["x0"].astype(float).copy(); out = np.full((len(x), 3), np.nan)
    for k in range(D["u"].shape[1]):
        x = x @ KF.F.T + D["u"][:, k] @ KF.B.T
        hit = D["k_end"] == k + 1
        out[hit] = x[hit, :3]
    return out


def evaluate(Te, P):
    M = Te["meta"].copy(); M["aup_event"] = Te["aup_event"]
    i, k = np.arange(len(M)), Te["k_end"]
    outs = {}
    for m in METHODS:
        if m in ("ZOH", "CV", "INS-restart", "INS-w0"):
            pred = {"ZOH": Te["zoh"], "CV": Te["cv"], "INS-restart": Te["ins_restart"]}.get(m)
            d = Te["z_end"] - (pred if pred is not None else _ins_w0(Te))
        else:
            o = run_kf(Te, P[m.replace("-EGIatt", "")], egi_attitude=m.endswith("EGIatt")); outs[m] = o
            d = o["nu"][i, k]
            M[f"{m}_nis"] = o["nis"][i, k]; M[f"{m}_nisv"] = o["nis_v"][i, k]
            M[f"{m}_corr"] = np.linalg.norm(o["corr"][i, k], axis=1)
            M[f"{m}_cov2v"] = np.abs(d[:, 2]) <= 2 * np.sqrt(o["Sd"][i, k, 2])
        M[f"{m}_3d"] = np.linalg.norm(d, axis=1); M[f"{m}_v"] = np.abs(d[:, 2])
    agg = {"n": ("file", "size"), "n_sorties": ("file", "nunique")}
    for m in METHODS:
        agg[f"{m}_3d_p50"] = (f"{m}_3d", "median"); agg[f"{m}_v_p50"] = (f"{m}_v", "median")
    for m in KFM:
        agg[f"{m}_nis_p50"] = (f"{m}_nis", "median"); agg[f"{m}_cov2v"] = (f"{m}_cov2v", "mean")
    S = M.groupby(["typ", "reg", "W"]).agg(**agg).reset_index()
    reg = regular_updates(Te["meas"]); aup = np.nan_to_num(Te["aup_fix"])
    rows = []
    for m in KFM:
        for lo, hi in ((-9, 0.3), (0.3, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, 9)):
            mm = reg & (aup >= lo) & (aup < hi)
            rows.append(dict(method=m, aup_band_g=f"[{lo},{hi})", n=int(mm.sum()), nis_median=np.nanmedian(outs[m]["nis"][mm]),
                             nisv_median=np.nanmedian(outs[m]["nis_v"][mm])))
    return M, S, pd.DataFrame(rows)


def sensitivity(Te, P, M):
    rows = []
    subsets = {"pull-up, withheld 1 s": (M.typ == "artificial withholding") & (M.reg == "pull-up") & (M.W == 1.0),
               "natural missed fix, pull-up": (M.typ == "natural missed fix") & (M.reg == "pull-up"),
               "straight-level, withheld 1 s": (M.typ == "artificial withholding") & (M.reg == "straight-level") & (M.W == 1.0)}
    i, k = np.arange(len(M)), Te["k_end"]
    for name, key in (("kappa", "kappa"), ("lambda", "lam")):
        for mult in (0, 0.25, 0.5, 1, 2, 4):
            par = dict(P["KF-QR"]); par[key] *= mult
            o = run_kf(Te, par)
            d = o["nu"][i, k]
            for sname, mm in subsets.items():
                mm = mm.to_numpy()
                rows.append(dict(param=name, value=par[key], subset=sname, n=int(mm.sum()),
                                 disc3d_p50=np.nanmedian(np.linalg.norm(d[mm], axis=1)),
                                 cov2v=np.nanmean(np.abs(d[mm, 2]) <= 2 * np.sqrt(o["Sd"][i, k, 2][mm]))))
    return pd.DataFrame(rows)
