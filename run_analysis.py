"""Reproduce the project.

    python run_analysis.py extract   # read the raw CSVs once into WORK_DIR/arrays
    python run_analysis.py process   # per-sortie screening, calibration, GPS epochs, INS windows -> WORK_DIR/sorties
    python run_analysis.py gps       # GPS characterization tables and figures 1-5
    python run_analysis.py ins       # inertial navigation tables and figure 6
    python run_analysis.py kf        # Kalman filter training/evaluation, figures 7-10
    python run_analysis.py all
"""
import json
import pickle
import sys
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

import config as C
from src import calibration as cal_
from src import filter_eval as fe
from src import gps_analysis as gps
from src import ins_analysis as ins
from src import kalman_filter as KF
from src import plotting as plot
from src import preprocessing as pre

TAB = C.RESULTS_DIR / "tables"


def save(df, name, **kw):
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / name, index=False, float_format="%.4g", **kw)


# ---------------------------------------------------------------- stages

def stage_extract():
    files = pre.list_t38_files()
    print(f"extract: {len(files)} T-38 GPS/EGI files from {C.DATA_DIR}", flush=True)
    with Pool(C.N_WORKERS) as pool:
        list(pool.imap_unordered(pre.extract, files))


def process_sortie(name):
    dst = C.WORK_DIR / "sorties" / (name + ".pkl")
    if dst.exists():
        return name
    rng = np.random.default_rng([C.SEED, zlib.crc32(name.encode())])   # per-sortie, stable across runs and processes
    f = pre.load(name)
    S = pre.screen(f, name)
    out = {"summary": S}
    if S["category"] == "flight" and not S["egi_fault"]:
        cal = cal_.calibrate(f)
        E, geo = gps.sortie_epochs(f, cal, S["nz_ok"])
        if E is not None:
            Ep = gps.prepare(E.assign(sortie=name, tail=S["tail"]))
            S["n_pullup_miss"] = int((Ep.missed & Ep.disp_ratio.between(1.6, 2.4) & (Ep.c_min >= 0.5) & (Ep.av >= 1.5)).sum())
            low = Ep.normal & (Ep.c_min >= 0.5) & (Ep.av_egi.abs() < 0.3) & (Ep.ah_egi < 0.3)
            S["lowdyn_resh_median"] = float(Ep.resh[low].median()) if low.sum() >= 1000 else np.nan
            out["E"] = E
            out["freeze"], out["episodes"] = gps.freeze_stats(f, geo[0], geo[1])
            out["exposure"] = gps.exposure(f, np.where(f["acc_ok"] & S["nz_ok"], f["nz"], f["nz_egi"]))
            out["latency"] = gps.latency_sums(f, E, geo)
            out["cal"] = {k: cal[k] for k in ("mid", "P_all", "P_for_h1", "P_for_h2")}
            if S["nz_ok"] and S["gyros_ok"]:
                out["stats"] = dict(cal_.error_stats(f, cal), **dict(zip(("lever_x", "lever_y", "lever_z"), cal_.lever_arm(f, cal["fits"]["all"]))))
                W, S0 = ins.sortie_windows(f, E, geo, cal, rng)
                if W is not None:
                    out["W"], out["sens"] = W, ins.sensitivities(f, W, S0, cal, rng)
    dst.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(dst.with_suffix(".tmp"), "wb"), protocol=4)
    dst.with_suffix(".tmp").replace(dst)
    return name


def stage_process():
    files = sorted(p.name[:-4] for p in (C.WORK_DIR / "arrays").glob("*.npz") if not p.name.endswith(".tmp.npz"))
    print(f"process: {len(files)} sorties", flush=True)
    with Pool(C.N_WORKERS) as pool:
        list(pool.imap_unordered(process_sortie, files))


def load_sorties():
    R = {p.name[:-4]: pickle.load(open(p, "rb")) for p in sorted((C.WORK_DIR / "sorties").glob("*.pkl"))}
    SUM = pre.mark_duplicates(pd.DataFrame([r["summary"] for r in R.values()]))
    SUM["n_pullup_miss"] = SUM.get("n_pullup_miss", 0).fillna(0)
    use = set(SUM.file[SUM.usable]) & {k for k, r in R.items() if "E" in r}
    SUM["usable"] &= SUM.file.isin(use); SUM["ins_ok"] &= SUM.file.isin(use)
    return R, SUM


def all_epochs(R, SUM):
    tails = SUM.set_index("file")["tail"]
    E = pd.concat([R[n]["E"].assign(sortie=n, tail=tails[n]) for n in SUM.file[SUM.usable]], ignore_index=True)
    return gps.prepare(E)


def stage_gps():
    R, SUM = load_sorties()
    use = SUM.file[SUM.usable].tolist()
    fl = (SUM.category == "flight") & ~SUM.egi_fault
    save(pd.DataFrame([dict(files=len(SUM), flight=int((SUM.category == "flight").sum()), egi_fault=int(SUM.egi_fault.sum()),
                            duplicates=int((fl & SUM.duplicate).sum()),
                            gps_egi_inconsistent=int((fl & ~SUM.duplicate & ~SUM.gps_egi_consistent).sum()),
                            usable_sorties=len(use), airborne_h=SUM.airborne_h[SUM.usable].sum(),
                            ins_sorties=int(SUM.ins_ok.sum()), tails=SUM["tail"][SUM.usable].nunique())]), "t01_screening.csv")
    X = pd.DataFrame([R[n]["exposure"] for n in use])
    save(pd.DataFrame([dict(nz_ge_g=t, **{f"{c}_min": X[f"{c}_ge{t}"].sum() / 60 for c in ("upright", "steep", "inverted")},
                            n_sorties=int((X[[f"{c}_ge{t}" for c in ("upright", "steep", "inverted")]].sum(axis=1) > 0).sum()))
                       for t in range(2, 8)]), "t02_load_factor_exposure.csv")
    EP = pd.concat([R[n]["episodes"].assign(sortie=n) for n in use if len(R[n]["episodes"])], ignore_index=True)
    T1, T2 = gps.freeze_tables([R[n]["freeze"] for n in use], EP)
    save(T1, "t03_freeze_by_attitude.csv"); save(T2, "t04_inverted_episodes.csv")
    E = all_epochs(R, SUM)
    print("epochs", len(E), flush=True)
    Tnz = gps.missed_by_nz(E); save(Tnz, "t05_missed_by_load_factor.csv")
    G = gps.accel_grid(E); save(G, "t06_missed_vs_accel_grid.csv")
    D = E[(E.das_frac >= 0.99) & np.isfinite(E.av_das)]
    chk = pd.concat([gps.accel_grid(D, "av_das", "ah_das").assign(method="DAS 3-axis (DAS-valid intervals only)"),
                     gps.accel_grid(E, "av_egi", "ah_egi").assign(method="EGI nav-frame"),
                     gps.accel_grid(E, "av_nz", "ah_nz").assign(method="Nz-only approximation")])
    save(chk, "t07_accel_method_check.csv")
    save(gps.detector_check(E), "t08_missed_detector_check.csv")
    save(gps.signed_vertical(E), "t09_signed_vertical_accel.csv")
    Tm, Tmnz = gps.matched_pullup_turn(E)
    save(Tm, "t10_matched_pullup_vs_turn.csv"); save(Tmnz, "t10b_matched_by_nz.csv")
    names = np.array(use)
    train = np.random.default_rng(C.SEED).permutation(len(names)) < len(names) // 2
    save(gps.latency_fit([R[n]["latency"] for n in names], train), "t11_gps_latency_heldout.csv")
    # figures 1-5
    ok = set(SUM.file[SUM.ins_ok])
    ep = EP[(EP.dur_s >= 8) & (EP.dur_s <= 20) & EP.any_freeze & EP.recovery_s.notna() & EP.sortie.isin(ok)].sort_values(["sortie", "i0"]).iloc[0]
    f = pre.load(ep.sortie); ev = pre.fresh_fixes(f)
    plot.fig01_inverted_freeze(f, ev, pre.fix_times(f, ev), int(ep.i0), ep.dur_s, ep.sortie)
    plot.fig02_freeze_vs_attitude(T1, T2); plot.fig03_missed_vs_nz(Tnz); plot.fig04_accel_grid(G); plot.fig05_matched(Tm, Tmnz)


def stage_ins():
    R, SUM = load_sorties()
    names = SUM.file[SUM.ins_ok].tolist()
    WS = [(n, R[n]["W"]) for n in names if "W" in R[n]]
    T = ins.window_table(WS)
    Hs = ins.horizon_summary(T); save(Hs, "t12_ins_discrepancy_vs_horizon.csv")
    save(ins.bridging(T), "t13_missed_fix_bridging.csv")
    E = all_epochs(R, SUM)
    lo = E[E.normal & (E.c_min >= 0.5) & (E.av_egi.abs() < 0.3) & (E.ah_egi < 0.3)].resv
    sig = float(1.4826 * np.median(np.abs(lo - lo.median())))
    stats = [R[n]["stats"] for n in names if "stats" in R[n]]
    B, _ = ins.error_budget([R[n]["sens"] for n in names if R[n].get("sens") is not None], stats, T, sig)
    save(B, "t14_ins_uncertainty_budget.csv")
    St = pd.DataFrame(stats)
    save(St.median().rename("median").to_frame().join(St.quantile(0.1).rename("p10")).join(St.quantile(0.9).rename("p90"))
         .reset_index().rename(columns={"index": "quantity"}), "t15_das_calibration_summary.csv")
    plot.fig06_ins_horizon(Hs)


def _kf_windows(args):
    name, split = args
    r = pickle.load(open(C.WORK_DIR / "sorties" / (name + ".pkl"), "rb"))
    f = pre.load(name)
    E = gps.prepare(r["E"].assign(sortie=name, tail=r["summary"]["tail"]))
    return fe.build_windows(f, E, r["cal"], name, split)


def stage_kf():
    R, SUM = load_sorties()
    pick = fe.select_sorties(SUM)
    save(pick, "t16_kf_sorties_train_test.csv")
    with Pool(C.N_WORKERS) as pool:
        parts = [p for p in pool.map(_kf_windows, list(zip(pick.file, pick.split))) if p is not None]
    D = fe.concat(parts)
    split = D["meta"].split.to_numpy()
    Tr, Te = fe.subset(D, split == "train"), fe.subset(D, split == "test")
    E_tr = all_epochs(R, SUM[SUM.file.isin(pick.file[pick.split == "train"])])
    base = {**KF.DEFAULT, **fe.measurement_sigmas(E_tr)}
    P, log = fe.tune(Tr, base)
    json.dump(P, open(TAB / "t17_kf_parameters.json", "w"), indent=1)
    save(log, "t17b_kf_tuning_log_train.csv")
    M, S, NIS = fe.evaluate(Te, P)
    save(S, "t18_kf_endpoint_summary_test.csv"); save(NIS, "t19_kf_nis_by_vertical_accel_test.csv")
    save(fe.sensitivity(Te, P, M), "t20_kf_adaptive_sensitivity_test.csv")
    print(f"kf windows: train {len(Tr['meta'])}, test {len(Te['meta'])}; params {P}", flush=True)
    # figures 7-10
    t = np.arange(fe.NST + 1) * C.DT - fe.PRE_S
    nat = np.flatnonzero(((M.typ == "natural missed fix") & (M.reg == "pull-up")).to_numpy())
    i = int(nat[np.argmax(Te["aup_event"][nat])])
    rec = {m: fe.run_kf(Te, P[m], record=True, idx=slice(i, i + 1)) for m in ("KF-std", "KF-QR")}
    z, meas, kl, ke = Te["z"][i], Te["meas"][i], Te["k_last"][i], Te["k_end"][i]
    plot.fig07_pullup_window(t, np.r_[np.nan, -Te["u"][i][:, 2] / C.G], z, meas, kl, ke, M.file[i])
    plot.fig08_std_vs_adaptive(t, z, meas, kl, ke, rec, Te["ins_restart"][i])
    plot.fig09_filter_regimes(M, fe.METHODS)
    growth = {}
    for reg in ("straight-level", "pull-up"):
        idx = np.flatnonzero(((M.typ == "artificial withholding") & (M.reg == reg) & (M.W == 5)).to_numpy())[:200]
        for m in ("KF-std", "KF-QR"):
            o = fe.run_kf(Te, P[m], record=True, idx=idx)
            n5 = int(5 * C.HZ) - 1                # stop before the post-gap update step
            Gm = np.array([np.sqrt(o["Pd_prior"][q, k:k + n5, 2]) for q, k in enumerate(Te["k_last"][idx]) if k + n5 <= fe.NST + 1])
            growth[(reg, m)] = dict(t=np.arange(n5) * C.DT, p50=np.median(Gm, 0), p10=np.percentile(Gm, 10, 0), p90=np.percentile(Gm, 90, 0))
        obs = M[(M.typ == "artificial withholding") & (M.reg == reg)].groupby("W")["KF-std_v"].median()
        growth[(reg, "obs")] = dict(W=obs.index.to_numpy(), p50=obs.to_numpy())
    plot.fig10_consistency(NIS, growth)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    (C.RESULTS_DIR / "figures").mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
    for name, fn in (("extract", stage_extract), ("process", stage_process), ("gps", stage_gps), ("ins", stage_ins), ("kf", stage_kf)):
        if stage in (name, "all"):
            fn()
