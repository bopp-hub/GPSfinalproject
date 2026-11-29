"""GPS update continuity and consistency vs attitude and acceleration.

Per sortie: one row per interval between consecutive fresh GPS fixes (an "epoch"), per-sample freeze statistics
by attitude, and inverted-flight episodes. Aggregates use sortie-cluster bootstrap confidence intervals.
GPS-vs-EGI residuals are consistency measures (the EGI is GPS-aided), not GPS errors.
"""
import numpy as np
import pandas as pd
from scipy.signal import lfilter

import config as C
from src import calibration as cal_
from src import preprocessing as pre
from src.navigation import cumint, gravity, integ

BANK_BINS = [0, 15, 30, 45, 60, 75, 90, 135, 180.01]
ELEV_BINS = np.arange(-90, 90.01, 15)
NZ_BINS = [-9, 0.5, 1.5, 2, 3, 4, 5, 6, 9]
AV_BINS = [-3, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 3, 4.5]
AH_BINS = [0, 0.5, 1, 2, 3, 4, 6]
TAU_GRID = np.round(np.arange(-0.80, 0.201, 0.025), 3)
T_GRID = np.array([0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0])
STRATA = ["low dynamics", "moderate", "pull-up (av>=1.5)", "push-over (av<=-0.5)", "level turn (ah>=1.5)"]
FREEZE_S = 1.0


# ====================================================================== per sortie

def sortie_epochs(f, cal, nz_ok):
    """Epoch table. Dynamics are averaged over the GPS interval shifted to the GPS time of validity."""
    n = f["n"]
    ev = pre.fresh_fixes(f)
    if len(ev) < 100:
        return None, None
    tf = pre.fix_times(f, ev)
    ia, ib = np.arange(len(ev) - 1), np.arange(1, len(ev))
    a, b = ev[ia], ev[ib]
    ok = (f["moving"][a] & f["moving"][b] & np.isfinite(f["lat"][a]) & np.isfinite(f["lat"][b])
          & ((b - a) <= 40 * C.HZ) & np.isfinite(tf[ia]) & np.isfinite(tf[ib]))
    ia, ib, a, b = ia[ok], ib[ok], a[ok], b[ok]
    dt_fix = tf[ib] - tf[ia]
    # accelerations (g): calibrated 3-axis DAS where valid, EGI local-level, and the Nz-only approximation
    av_egi = f["eaz"] / C.G - gravity(np.radians(np.nanmedian(f["lat"])), np.nan_to_num(f["galt"])) / C.G
    ah_egi = np.hypot(f["eax"], f["eay"]) / C.G
    if nz_ok and cal is not None:
        av_das, ah_das = cal_.nav_accel(f, cal["P_all"])
        das_valid = f["acc_ok"].copy()
    else:
        av_das = ah_das = np.full(n, np.nan); das_valid = np.zeros(n, bool)
    av_das = np.where(das_valid, av_das, np.nan); ah_das = np.where(das_valid, ah_das, np.nan)
    nz = np.where(das_valid, f["nz"], f["nz_egi"])
    av_nz, ah_nz = nz * f["c_up"] - 1, nz * np.sqrt(np.clip(1 - f["c_up"] ** 2, 0, 1))
    sh = int(round(-C.TAU_H * C.HZ))
    a0, b0 = np.clip(a - sh, 0, n - 1), np.clip(b - sh, 0, n - 1)
    def mean(x):
        c = np.r_[0, np.cumsum(np.nan_to_num(x))]; k = np.r_[0, np.cumsum(np.isfinite(x))]
        return (c[b0 + 1] - c[a0]) / np.maximum(k[b0 + 1] - k[a0], 1), (k[b0 + 1] - k[a0]) / (b0 - a0 + 1)
    def red(x, fn):
        return np.array([fn(x[i:j + 1]) for i, j in zip(a0, b0)])
    E = pd.DataFrame({"i0": a, "dt_obs": (b - a) / C.HZ, "dt_fix": dt_fix,
                      "step": np.maximum(np.round(dt_fix / C.GPS_PERIOD), 1),
                      "c_min": red(f["c_up"], np.nanmin), "bank_max": red(np.abs(f["roll"]), np.nanmax)})
    for k, x in (("av_das", av_das), ("ah_das", ah_das), ("av_egi", av_egi), ("ah_egi", ah_egi), ("av_nz", av_nz),
                 ("ah_nz", ah_nz), ("nz", nz), ("vz", f["vz"]), ("pitch", f["pitch"]), ("tas", f["tas"]), ("palt", f["palt"])):
        E[k] = mean(x)[0]
    E["das_frac"] = mean(av_das)[1]
    # uncorrected-clock step count (arrival intervals only) for the timing-correction check
    E["step_arrival"] = np.maximum(np.round(E.dt_obs / C.GPS_PERIOD), 1)
    # displacement over the interval in units of one fix period of travel (2 = one skipped fix)
    dN, dE, dU = pre.gps_ned(f, ev[ib], ev[ia]).T
    dU = -dU
    spd = np.sqrt(f["vn"] ** 2 + f["ve"] ** 2 + f["vz"] ** 2)
    E["disp_ratio"] = np.sqrt(dN ** 2 + dE ** 2 + dU ** 2) / (0.5 * (spd[a0] + spd[b0]) * C.GPS_PERIOD)
    cn, ce, cu = cumint(f["vn"]), cumint(f["ve"]), cumint(f["vz"])
    th0, th1, tv0, tv1 = tf[ia] + C.TAU_H, tf[ib] + C.TAU_H, tf[ia] + C.TAU_V, tf[ib] + C.TAU_V
    E["resh"] = np.hypot(dN - integ(cn, th0, th1), dE - integ(ce, th0, th1))
    E["resv"] = dU - integ(cu, tv0, tv1)
    for k in E.columns:
        if E[k].dtype == float:
            E[k] = E[k].astype(np.float32)
    return E, (ev, tf, ia, ib, dN, dE, dU)


def freeze_stats(f, ev, tf):
    """Per-sample share of moving time inside a freeze (no fresh fix for > 1 s), by |bank| and by antenna
    elevation, and the inverted episodes (|bank| >= 90 deg for >= 1 s)."""
    n = f["n"]
    frz = np.zeros(n, bool)
    for j in np.flatnonzero(np.diff(tf) > FREEZE_S):
        frz[ev[j]:ev[j + 1]] = True
    mv = f["moving"]
    ab = np.abs(f["roll"]); el = np.degrees(np.arcsin(np.clip(f["c_up"], -1, 1)))
    out = {"bank_tot": np.histogram(ab[mv], BANK_BINS)[0], "bank_frz": np.histogram(ab[mv & frz], BANK_BINS)[0],
           "elev_tot": np.histogram(el[mv], ELEV_BINS)[0], "elev_frz": np.histogram(el[mv & frz], ELEV_BINS)[0]}
    inv = mv & (ab >= 90)
    e = np.flatnonzero(np.diff(np.r_[0, inv.astype(int), 0]))
    eps = []
    for s, t in zip(e[::2], e[1::2]):
        if t - s < C.HZ:
            continue
        fz = np.flatnonzero(frz[s:t])
        post = np.flatnonzero(~frz[t:min(n, t + 200)])
        eps.append(dict(i0=s, dur_s=(t - s) / C.HZ, any_freeze=len(fz) > 0, onset_s=fz[0] / C.HZ if len(fz) else np.nan,
                        recovery_s=post[0] / C.HZ if (len(fz) and frz[t - 1] and len(post)) else np.nan))
    return out, pd.DataFrame(eps)


def exposure(f, nz):
    """Airborne seconds with Nz >= 2..7 g, by antenna attitude class."""
    c = f["c_up"]; air = f["air"] & np.isfinite(nz)
    cls = {"upright": c >= 0.5, "steep": (c >= 0) & (c < 0.5), "inverted": c < 0}
    return {f"{k}_ge{t}": float((air & m & (nz >= t)).sum() / C.HZ) for k, m in cls.items() for t in range(2, 8)}


def latency_sums(f, E, geo):
    """L1 error sums of GPS increments against a delayed (tau) and first-order-lagged (T) EGI-velocity-integrated
    reference, over a (T, tau) grid, by dynamics stratum. Used for train/test latency fitting."""
    ev, tf, ia, ib, dN, dE, dU = geo
    nrm = ((E.step == 1) & (E.c_min >= 0.5)).to_numpy()
    av, ah = E.av_egi.to_numpy(), E.ah_egi.to_numpy()
    low = (np.abs(av) < 0.3) & (ah < 0.3); turn = (ah >= 1.5) & (np.abs(av) < 0.5)
    masks = [nrm & low, nrm & ~low & (av < 1.5) & (av > -0.5) & ~turn, nrm & (av >= 1.5), nrm & (av <= -0.5), nrm & turn]
    tg = np.arange(f["n"] + 1) * C.DT
    out = {}
    for ch, gps, vel in (("v", dU, f["vz"]), ("n", dN, f["vn"]), ("e", dE, f["ve"])):
        cs = cumint(vel)
        L1 = np.zeros((len(STRATA), len(T_GRID), len(TAU_GRID))); N = np.zeros_like(L1)
        for iT, T in enumerate(T_GRID):
            al = C.DT / (T + C.DT)
            Y = cs if T == 0 else lfilter([al], [1, al - 1], cs - cs[0]) + cs[0]
            for it, tau in enumerate(TAU_GRID):
                e = gps - (np.interp(tf[ib] + tau, tg, Y) - np.interp(tf[ia] + tau, tg, Y))
                for s, m in enumerate(masks):
                    mm = m & np.isfinite(e)
                    L1[s, iT, it] = np.abs(e[mm]).sum(); N[s, iT, it] = mm.sum()
        out[ch] = (L1.astype(np.float32), N.astype(np.int32))
    return out


# ====================================================================== aggregation

def rate_ci(df, col, nboot=1000, seed=C.SEED):
    """Ratio-of-sums rate (%) with a 95 % sortie-cluster bootstrap interval."""
    g = df.groupby("sortie")[col].agg(["sum", "size"])
    num, den = g["sum"].to_numpy(float), g["size"].to_numpy(float)
    if den.sum() == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(num), np.ones(len(num)) / len(num), size=nboot)
    br = (W @ num) / np.maximum(W @ den, 1e-9)
    return 100 * num.sum() / den.sum(), 100 * np.percentile(br, 2.5), 100 * np.percentile(br, 97.5)


def prepare(E):
    """Derived columns used by all aggregates."""
    E = E.sort_values(["sortie", "i0"]).reset_index(drop=True)
    inv = (E.c_min < 0).astype(float)
    E["near_inv"] = inv.groupby(E.sortie).transform(lambda x: x.rolling(41, center=True, min_periods=1).max()) > 0
    use_das = (E.das_frac >= 0.99) & np.isfinite(E.av_das)
    E["av"] = np.where(use_das, E.av_das, E.av_egi); E["ah"] = np.where(use_das, E.ah_das, E.ah_egi)
    E["attitude"] = np.select([E.c_min >= 0.5, E.c_min >= 0], ["upright", "steep"], "inverted")
    E["missed"] = E.step == 2
    E["missed_arrival"] = E.step_arrival == 2
    E["freeze"] = E.dt_fix > FREEZE_S
    E["normal"] = E.step == 1
    E["resh10"] = E.normal & (E.resh > 10)
    E["resv10"] = E.normal & (E.resv.abs() > 10)
    E["gap_clockfree"] = E.dt_obs >= 0.45
    E["clean"] = (E.c_min >= 0) & ~E.near_inv
    return E


def freeze_tables(FS, EP):
    rows = []
    for key, bins, lab in (("bank", BANK_BINS, "|bank| (deg)"), ("elev", ELEV_BINS, "antenna elevation (deg)")):
        tot = np.sum([x[f"{key}_tot"] for x in FS], 0); frz = np.sum([x[f"{key}_frz"] for x in FS], 0)
        for lo, hi, t, z in zip(bins[:-1], bins[1:], tot, frz):
            rows.append(dict(variable=lab, bin=f"[{lo:g},{hi:g})", hours=t / C.HZ / 3600, freeze_time_pct=100 * z / max(t, 1)))
    T1 = pd.DataFrame(rows)
    EP = EP.copy()
    EP["dur_bin"] = pd.cut(EP.dur_s, [1, 2, 3, 5, 10, 20, 1e9], right=False, labels=["1-2", "2-3", "3-5", "5-10", "10-20", ">20"])
    rows = []
    for b, g in EP.groupby("dur_bin", observed=True):
        r, lo, hi = rate_ci(g.assign(x=g.any_freeze.astype(float)), "x")
        rows.append(dict(inverted_duration_s=str(b), n_episodes=len(g), n_sorties=g.sortie.nunique(), p_freeze_pct=r, lo=lo, hi=hi))
    T2 = pd.DataFrame(rows)
    T2.attrs["onset_median_s"] = float(EP.onset_s.median()); T2.attrs["recovery_median_s"] = float(EP.recovery_s.median())
    return T1, T2


def missed_by_nz(E):
    rows = []
    for att in ("upright", "steep", "inverted"):
        for lo, hi in zip(NZ_BINS[:-1], NZ_BINS[1:]):
            g = E[(E.attitude == att) & (E.nz >= lo) & (E.nz < hi)]
            if len(g) < 30:
                continue
            r, l, h = rate_ci(g.assign(x=g.missed.astype(float)), "x")
            fr, _, _ = rate_ci(g.assign(x=g.freeze.astype(float)), "x")
            rows.append(dict(attitude=att, nz_bin=f"[{lo:g},{hi:g})", n_epochs=len(g), n_sorties=g.sortie.nunique(),
                             missed_pct=r, lo=l, hi=h, freeze_pct=fr))
    return pd.DataFrame(rows)


def accel_grid(E, av="av", ah="ah", col="missed", min_n=300):
    U = E[E.clean]
    t = U.groupby([pd.cut(U[av], AV_BINS), pd.cut(U[ah], AH_BINS)], observed=True)[col].agg(["mean", "size"])
    t["mean"] *= 100
    t = t[t["size"] >= min_n].reset_index()
    t.columns = ["vertical_accel_g", "horizontal_accel_g", f"{col}_pct", "n_epochs"]
    return t


def detector_check(E):
    """Is the missed-fix detection an artefact of the timing reconstruction? Compare detectors by vertical accel."""
    U = E[(E.c_min >= 0.5) & ~E.near_inv]
    rows = []
    for lo, hi in zip(AV_BINS[:-1], AV_BINS[1:]):
        g = U[(U.av >= lo) & (U.av < hi)]
        if len(g) < 300:
            continue
        m = g[g.missed]
        rows.append(dict(av_bin=f"[{lo:g},{hi:g})", n=len(g), missed_pct=100 * g.missed.mean(),
                         missed_arrival_clock_pct=100 * g.missed_arrival.mean(), clockfree_gap_pct=100 * g.gap_clockfree.mean(),
                         missed_disp_ratio_median=m.disp_ratio.median(), missed_confirmed_frac=m.disp_ratio.between(1.6, 2.4).mean(),
                         normal_jitter_sd_s=float((g[g.normal].dt_obs - g[g.normal].dt_fix).std())))
    return pd.DataFrame(rows)


def signed_vertical(E):
    U = E[(E.c_min >= 0.5) & ~E.near_inv]
    rows = []
    for lo, hi in ((0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0)):
        for sgn, lab in ((1, "pull-up (+)"), (-1, "push-over (-)")):
            g = U[(sgn * U.av >= lo) & (sgn * U.av < hi)]
            if len(g) < 50:
                continue
            r, l, h = rate_ci(g.assign(x=g.missed.astype(float)), "x")
            rows.append(dict(abs_vertical_accel_g=f"[{lo},{hi})", direction=lab, n=len(g), n_sorties=g.sortie.nunique(),
                             missed_pct=r, lo=l, hi=h))
    return pd.DataFrame(rows)


def matched_pullup_turn(E, nboot=500):
    """Mantel-Haenszel comparison within strata of Nz (0.5 g) x TAS (50 kt) x altitude (5000 ft) x tail."""
    U = E[E.clean].copy()
    U["grp"] = np.select([(U.av >= 1.0) & (U.ah < 0.5 * U.av), (U.av.abs() < 0.3) & (U.ah >= 1.0)], ["pull-up", "turn"], "")
    U = U[U.grp != ""].dropna(subset=["nz", "tas", "palt"])
    U["nzb"] = pd.cut(U.nz, np.arange(1.5, 7.01, 0.5))
    U = U.dropna(subset=["nzb"])
    U["stratum"] = U.nzb.astype(str) + "|" + (U.tas // 50).astype(int).astype(str) + "|" + (U.palt // 5000).astype(int).astype(str) + "|" + U["tail"]
    both = U.groupby("stratum").grp.nunique(); U = U[U.stratum.isin(both[both == 2].index)]
    rng = np.random.default_rng(C.SEED)
    rows = []
    for metric, frame in (("missed", U), ("resh10", U[U.normal]), ("resv10", U[U.normal])):
        c = frame.groupby(["sortie", "stratum", "grp"])[metric].agg(["sum", "size"]).reset_index()
        s_ids = {s: i for i, s in enumerate(c.sortie.unique())}; t_ids = {s: i for i, s in enumerate(c.stratum.unique())}
        ev = np.zeros((len(s_ids), len(t_ids), 2)); nn = np.zeros_like(ev)
        gi = (c.grp == "pull-up").astype(int).to_numpy()
        np.add.at(ev, (c.sortie.map(s_ids), c.stratum.map(t_ids), gi), c["sum"]); np.add.at(nn, (c.sortie.map(s_ids), c.stratum.map(t_ids), gi), c["size"])
        def mh(w):
            e, m = np.tensordot(w, ev, 1), np.tensordot(w, nn, 1)
            ok = (m[:, 0] > 0) & (m[:, 1] > 0); e, m = e[ok], m[ok]
            Nt = m.sum(1); wt = m[:, 0] * m[:, 1] / Nt
            p0, p1 = e[:, 0] / m[:, 0], e[:, 1] / m[:, 1]
            rr = (e[:, 1] * m[:, 0] / Nt).sum() / max((e[:, 0] * m[:, 1] / Nt).sum(), 1e-12)
            return (wt * (p1 - p0)).sum() / wt.sum(), rr, (wt * p0).sum() / wt.sum(), (wt * p1).sum() / wt.sum()
        base = mh(np.ones(len(s_ids)))
        B = np.array([mh(rng.multinomial(len(s_ids), np.ones(len(s_ids)) / len(s_ids)).astype(float)) for _ in range(nboot)])
        rows.append(dict(metric=metric, n_strata=len(t_ids), n_sorties=len(s_ids), n_turn=int(nn[..., 0].sum()), n_pullup=int(nn[..., 1].sum()),
                         turn_pct=100 * base[2], pullup_pct=100 * base[3], risk_diff_pp=100 * base[0],
                         rd_lo=100 * np.nanpercentile(B[:, 0], 2.5), rd_hi=100 * np.nanpercentile(B[:, 0], 97.5),
                         risk_ratio=base[1], rr_lo=np.nanpercentile(B[:, 1], 2.5), rr_hi=np.nanpercentile(B[:, 1], 97.5)))
    rows_nz = []
    for (b, grp), g in U.groupby(["nzb", "grp"], observed=True):
        if len(g) >= 30:
            r, l, h = rate_ci(g.assign(x=g.missed.astype(float)), "x", 500)
            rows_nz.append(dict(nz_bin=str(b), group=grp, n=len(g), n_sorties=g.sortie.nunique(), missed_pct=r, lo=l, hi=h))
    return pd.DataFrame(rows), pd.DataFrame(rows_nz)


def latency_fit(LAT, train):
    """Fit constant delay and delay + first-order lag on training sorties; report held-out mean |error|."""
    rows = []
    for ch_lab, chans in (("altitude", ("v",)), ("horizontal", ("n", "e"))):
        L1 = sum(np.stack([x[c][0] for x in LAT]) for c in chans); N = sum(np.stack([x[c][1] for x in LAT]) for c in chans)
        mae_tr = L1[train].sum((0, 1)) / np.maximum(N[train].sum((0, 1)), 1)
        i_d = int(np.argmin(mae_tr[0])); iT, it = np.unravel_index(np.argmin(mae_tr), mae_tr.shape)
        for s, sname in enumerate(STRATA):
            te1, teN = L1[~train][:, s].sum(0), N[~train][:, s].sum(0)
            for model, (a, b) in (("constant delay", (0, i_d)), ("delay + first-order lag", (iT, it))):
                rows.append(dict(channel=ch_lab, stratum=sname, model=model, tau_s=TAU_GRID[b], T_s=T_GRID[a],
                                 n_test=int(teN[a, b]), test_mae_ft=te1[a, b] / max(teN[a, b], 1)))
    return pd.DataFrame(rows)
