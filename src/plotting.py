"""The ten final figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

import config as C

COL = {"upright": "#2a78d6", "steep": "#1baf7a", "inverted": "#eb6834",
       "ZOH": "#999999", "CV": "#6250d6", "INS-w0": "#0f6e4c", "INS-restart": "#8fd9bd", "KF-std": "#2a78d6",
       "KF-Q": "#7fb3ea", "KF-R": "#f2a07b", "KF-QR": "#eb6834", "KF-std-EGIatt": "#555555", "KF-QR-EGIatt": "#c9a227",
       "ins": "#eb6834", "egidr": "#2a78d6", "cvegi": "#1baf7a", "cvgps": "#6250d6", "zoh": "#999999"}
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 140, "font.size": 9, "axes.grid": True, "grid.color": "#e4e3df",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def _save(fig, name, note=None):
    if note:
        fig.text(0.01, 0.005, note, fontsize=7, color="#52514e", ha="left", va="bottom", wrap=True)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(C.RESULTS_DIR / "figures" / name)
    plt.close(fig)


def fig01_inverted_freeze(f, ev, tf, i0, dur_s, name):
    s, e = max(i0 - 200, 0), min(i0 + int((dur_s + 10) * C.HZ), f["n"] - 1)
    t = (np.arange(s, e) - i0) / C.HZ
    last = np.maximum.accumulate(np.where(np.isin(np.arange(f["n"]), ev), np.arange(f["n"]), 0))
    age = (np.arange(f["n"]) - last) / C.HZ
    fig, ax = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True)
    ax[0].plot(t, f["roll"][s:e], color="k"); ax[0].axhspan(90, 180, color=COL["inverted"], alpha=0.1)
    ax[0].axhspan(-180, -90, color=COL["inverted"], alpha=0.1); ax[0].set_ylabel("bank (deg)")
    ax[1].plot(t, age[s:e], color=COL["inverted"]); ax[1].axhline(1.0, ls=":", color="#52514e")
    ax[1].set_ylabel("time since last\nfresh GPS fix (s)")
    ax[2].plot(t, f["nz_egi"][s:e], color="#52514e"); ax[2].set_ylabel("Nz (g, EGI-derived)")
    ax[2].set_xlabel(f"time from rolling past 90 deg (s)   [{name}]")
    fig.suptitle("Representative inverted-flight GPS position freeze")
    _save(fig, "fig01_inverted_freeze_example.png", "Shaded: |bank| > 90 deg. A freeze is no new GPS position word for > 1 s.")


def fig02_freeze_vs_attitude(T1, T2):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    b = T1[T1.variable == "|bank| (deg)"]
    ax[0].bar(range(len(b)), b.freeze_time_pct, color=COL["inverted"])
    ax[0].set_xticks(range(len(b))); ax[0].set_xticklabels(b.bin, rotation=30, fontsize=8)
    ax[0].set_xlabel("|bank| (deg)"); ax[0].set_ylabel("share of moving time inside a > 1 s freeze (%)")
    for i, h in enumerate(b.hours):
        ax[0].text(i, b.freeze_time_pct.iloc[i] * 1.03 + 0.3, f"{h:.0f} h" if h >= 1 else f"{h * 60:.0f} min", ha="center", fontsize=7)
    x = np.arange(len(T2))
    ax[1].errorbar(x, T2.p_freeze_pct, yerr=[T2.p_freeze_pct - T2.lo, T2.hi - T2.p_freeze_pct], fmt="o-", color=COL["inverted"], capsize=3)
    ax[1].set_xticks(x); ax[1].set_xticklabels([f"{s}\n(n={n})" for s, n in zip(T2.inverted_duration_s, T2.n_episodes)], fontsize=7)
    ax[1].set_xlabel("duration of inverted episode (s)"); ax[1].set_ylabel("episodes containing a freeze (%)")
    fig.suptitle("GPS position freezes vs aircraft orientation")
    _save(fig, "fig02_freeze_vs_orientation.png", "Right: 95 % sortie-bootstrap CI. Freeze onset median "
          f"{T2.attrs.get('onset_median_s', np.nan):.1f} s after rolling past 90 deg; recovery median "
          f"{T2.attrs.get('recovery_median_s', np.nan):.1f} s after rolling upright.")


def fig03_missed_vs_nz(T):
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    bins = list(dict.fromkeys(T.nz_bin))
    for att, dx in (("upright", -0.15), ("steep", 0), ("inverted", 0.15)):
        t = T[T.attitude == att]
        x = np.array([bins.index(b) for b in t.nz_bin]) + dx
        ax.errorbar(x, t.missed_pct.clip(lower=0.01), yerr=[(t.missed_pct - t.lo).clip(lower=0), t.hi - t.missed_pct],
                    fmt="o", color=COL[att], capsize=2, label=att)
    ax.set_yscale("log"); ax.set_xticks(range(len(bins))); ax.set_xticklabels(bins)
    ax.set_xlabel("mean normal load factor over the GPS interval, Nz (g)"); ax.set_ylabel("single missed 4 Hz update (% of intervals)")
    ax.legend(); ax.set_title("Missed GPS updates vs normal load factor")
    _save(fig, "fig03_missed_update_vs_load_factor.png", "Upright: body-up axis within 60 deg of zenith; steep: antenna above "
          "horizon; inverted: below. 95 % sortie-bootstrap CI.")


def fig04_accel_grid(G):
    t = G.pivot(index="vertical_accel_g", columns="horizontal_accel_g", values="missed_pct")
    nn = G.pivot(index="vertical_accel_g", columns="horizontal_accel_g", values="n_epochs")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.imshow(np.log10(t.to_numpy(float) + 0.05), origin="lower", cmap="magma_r", vmin=-1, vmax=1.5, aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            if np.isfinite(t.iat[i, j]):
                ax.text(j, i, f"{t.iat[i, j]:.2f}\nn={int(nn.iat[i, j])}", ha="center", va="center", fontsize=6.5,
                        color="w" if t.iat[i, j] > 4 else "k")
    ax.set_xticks(range(t.shape[1])); ax.set_xticklabels([str(c) for c in t.columns], fontsize=8)
    ax.set_yticks(range(t.shape[0])); ax.set_yticklabels([str(c) for c in t.index], fontsize=8)
    ax.set_xlabel("horizontal acceleration (g)"); ax.set_ylabel("vertical acceleration, up positive (g)")
    ax.set_title("Missed GPS updates (%) vs vertical and horizontal acceleration")
    _save(fig, "fig04_missed_vs_vertical_horizontal_accel.png", "Calibrated 3-axis DAS acceleration (EGI where DAS invalid); antenna "
          "above horizon; no inversion within +-5 s; cells with >= 300 intervals.")


def fig05_matched(Tm, Tnz):
    fig, ax = plt.subplots(figsize=(8, 4.3))
    bins = sorted(Tnz.nz_bin.unique(), key=lambda s: float(s.split(",")[0][1:]))
    for grp, col, dx in (("turn", COL["steep"], -0.1), ("pull-up", COL["inverted"], 0.1)):
        t = Tnz[Tnz.group == grp]
        x = np.array([bins.index(b) for b in t.nz_bin]) + dx
        ax.errorbar(x, t.missed_pct.clip(lower=0.01), yerr=[(t.missed_pct - t.lo).clip(lower=0), t.hi - t.missed_pct],
                    fmt="o", color=col, capsize=2, label={"turn": "level turn", "pull-up": "pull-up"}[grp])
    ax.set_yscale("log"); ax.set_xticks(range(len(bins))); ax.set_xticklabels(bins)
    r = Tm[Tm.metric == "missed"].iloc[0]
    ax.set_xlabel("Nz (g), matched strata only"); ax.set_ylabel("single missed update (%)"); ax.legend()
    ax.set_title(f"Pull-ups vs level turns matched on Nz, TAS, altitude, tail: risk ratio {r.risk_ratio:.0f} "
                 f"(95 % CI {r.rr_lo:.0f}-{r.rr_hi:.0f})", fontsize=9)
    _save(fig, "fig05_matched_pullup_vs_turn.png", "Pull-up: av >= 1 g and ah < av/2; level turn: |av| < 0.3 g and ah >= 1 g. "
          "Zero-event bins drawn at 0.01 %. Mantel-Haenszel, sortie bootstrap.")


def fig06_ins_horizon(Hs):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    for a, reg in zip(ax, ("low dynamics", "level turn", "pull-up")):
        t = Hs[Hs.regime == reg].sort_values("horizon_s")
        for k, lab, mk in (("ins", "DAS-only INS", "o"), ("egidr", "EGI-DR (privileged)", "s"), ("cvegi", "CV-EGI (privileged)", "^"),
                           ("cvgps", "CV-GPS", "v"), ("zoh", "ZOH", "x")):
            a.plot(t.horizon_s, t[f"{k}_p50"], mk + "-", color=COL[k], label=lab)
        a.plot(t.horizon_s, t["ins_minus_egidr_p50"], "k:", label="|INS - EGI-DR|")
        a.set_xscale("log"); a.set_yscale("log"); a.set_xticks(t.horizon_s); a.set_xticklabels([f"{h:g}" for h in t.horizon_s])
        a.set_xlabel("propagation time (s)"); a.set_title(f"{reg} (n~{int(t.n.median())})")
    ax[0].set_ylabel("median |prediction - later GPS fix| (ft)"); ax[0].legend(fontsize=7)
    fig.suptitle("DAS-only strapdown: discrepancy vs propagation duration")
    _save(fig, "fig06_ins_discrepancy_vs_duration.png", "Windows start at a fresh GPS fix (GPS position, EGI velocity/attitude); "
          "calibration from the other half of the sortie. Agreement with GPS is not accuracy.")


def fig07_pullup_window(t, aup, z, meas, kl, ke, name):
    fig, ax = plt.subplots(3, 1, figsize=(9.5, 7), sharex=True)
    ax[0].plot(t, aup, color=COL["inverted"]); ax[0].axhline(0, color="#999", lw=0.6); ax[0].set_ylabel("vertical accel. (g)")
    ax[1].plot(t[meas], -z[meas, 2], "o", ms=3.5, color="k", label="fresh GPS fix")
    ax[1].axvspan(t[kl], t[ke], color=COL["inverted"], alpha=0.15, label="missing 4 Hz update"); ax[1].legend(fontsize=7)
    ax[1].set_ylabel("relative altitude (ft)")
    ax[2].step(t[meas][1:], np.diff(t[meas]), where="post", color="k"); ax[2].set_ylabel("GPS update interval (s)")
    ax[2].set_xlabel(f"time relative to the event (s)   [{name}]")
    fig.suptitle("Representative upright pull-up with a missed GPS update")
    _save(fig, "fig07_pullup_missed_update_example.png")


def fig08_std_vs_adaptive(t, z, meas, kl, ke, rec, ins_restart):
    fig, ax = plt.subplots(3, 1, figsize=(9.5, 8), sharex=True)
    sl = slice(max(kl - 40, 0), min(ke + 40, len(t) - 1) + 1)
    ax[0].plot(t[sl][meas[sl]], -z[sl][meas[sl], 2], "o", color="k", ms=4, label="GPS fix")
    for m in ("KF-std", "KF-QR"):
        x, sd = rec[m]["x"][0], np.sqrt(rec[m]["Pd"][0][:, 2])
        ax[0].plot(t[sl], -x[sl, 2], color=COL[m], label=m)
        ax[0].fill_between(t[sl], -x[sl, 2] - 2 * sd[sl], -x[sl, 2] + 2 * sd[sl], color=COL[m], alpha=0.15)
        nu, S = rec[m]["nu"][0][sl, 2], rec[m]["Sd"][0][sl, 2]; ok = np.isfinite(nu)
        ax[1].plot(t[sl][ok], nu[ok], "o-", ms=3, color=COL[m], label=f"{m} innovation")
        ax[1].plot(t[sl][ok], 2 * np.sqrt(S[ok]), ":", color=COL[m]); ax[1].plot(t[sl][ok], -2 * np.sqrt(S[ok]), ":", color=COL[m])
        ax[2].plot(t[sl], sd[sl], color=COL[m], label=m)
    ax[0].plot(t[ke], -ins_restart[2], "s", color=COL["INS-restart"], ms=7, label="INS restarted at last fix (privileged)")
    for a in ax[:1]:
        a.axvspan(t[kl], t[ke], color=COL["inverted"], alpha=0.1)
    ax[0].set_ylabel("relative altitude (ft)"); ax[1].set_ylabel("vertical innovation (ft)\n(dotted: +-2 sqrt(S))")
    ax[2].set_ylabel("posterior sigma(p_D) (ft)"); ax[2].set_xlabel("time relative to the event (s)")
    for a in ax:
        a.legend(fontsize=7)
    fig.suptitle("Standard vs maneuver-adaptive (Q+R) Kalman filter across a missed update in a pull-up")
    _save(fig, "fig08_std_vs_adaptive_kf.png")


def fig09_filter_regimes(M, methods):
    cats = [("straight-level\nwithheld 1 s", (M.typ == "artificial withholding") & (M.reg == "straight-level") & (M.W == 1)),
            ("level turn\nwithheld 1 s", (M.typ == "artificial withholding") & (M.reg == "level turn") & (M.W == 1)),
            ("pull-up\nwithheld 1 s", (M.typ == "artificial withholding") & (M.reg == "pull-up") & (M.W == 1)),
            ("natural missed\nfix, pull-up", (M.typ == "natural missed fix") & (M.reg == "pull-up")),
            ("inverted freeze\n1-5 s", M.typ == "inverted freeze")]
    fig, ax = plt.subplots(2, 1, figsize=(12, 7.5))
    w = 0.085
    for q, m in enumerate(methods):
        for a, c in ((ax[0], "3d"), (ax[1], "v")):
            a.bar(np.arange(len(cats)) + (q - (len(methods) - 1) / 2) * w, [np.nanmedian(M.loc[mm, f"{m}_{c}"]) for _, mm in cats],
                  w, color=COL[m], label=m)
    for a, lab in ((ax[0], "3-D"), (ax[1], "vertical")):
        a.set_xticks(range(len(cats))); a.set_xticklabels([f"{c}\n(n={int(mm.sum())})" for c, mm in cats], fontsize=8)
        a.set_yscale("log"); a.set_ylabel(f"median |post-gap GPS - prediction|\n{lab} (ft)")
    ax[0].legend(fontsize=7, ncol=5)
    fig.suptitle("Agreement with the post-gap GPS fix, held-out sorties (consistency, not accuracy)")
    _save(fig, "fig09_filter_performance_by_regime.png", "INS-restart uses EGI velocity/attitude at the gap start (privileged); "
          "*-EGIatt filters use EGI attitude (not independent).")


def fig10_consistency(NIS, growth):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for m in ("KF-std", "KF-Q", "KF-R", "KF-QR"):
        t = NIS[NIS.method == m]
        ax[0].plot(range(len(t)), t.nis_median, "o-", color=COL[m], label=m)
    ax[0].axhline(chi2.median(3), color="k", ls=":", label="chi-square(3) median")
    ax[0].set_xticks(range(len(t))); ax[0].set_xticklabels(t.aup_band_g); ax[0].set_yscale("log")
    ax[0].set_xlabel("vertical acceleration at update (g)"); ax[0].set_ylabel("median NIS of regular updates"); ax[0].legend(fontsize=7)
    for a, reg in zip(ax[1:], ("straight-level", "pull-up")):
        for m in ("KF-std", "KF-QR"):
            g = growth[(reg, m)]
            a.plot(g["t"], g["p50"], color=COL[m], label=f"{m}: predicted sigma(p_D)")
            a.fill_between(g["t"], g["p10"], g["p90"], color=COL[m], alpha=0.12)
        obs = growth[(reg, "obs")]
        a.plot(obs["W"], obs["p50"], "k_", ms=16, mew=2, label="observed median |vertical discrepancy| (KF-std)")
        a.set_yscale("log"); a.set_xlabel("time since last GPS update (s)"); a.set_ylabel("ft"); a.set_title(reg); a.legend(fontsize=7)
    fig.suptitle("Filter consistency: NIS by vertical acceleration and uncertainty growth during artificial outages (held-out)")
    _save(fig, "fig10_filter_consistency.png")
