"""Synthetic-data tests of the core numerical methods (no flight data needed).  Run: python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C                                                         # noqa: E402
from src import calibration as cal_                                        # noqa: E402
from src import kalman_filter as KF                                        # noqa: E402
from src import preprocessing as pre                                       # noqa: E402
from src.navigation import dcm, euler, gravity, propagate, radii           # noqa: E402

LAT0, LON0 = 34.9, -117.9


def straight_flight(n=4000, v_east=800.0, late=None, dropped=None, seed=0):
    """20 Hz record of eastbound flight with 4 Hz GPS words held between arrivals (with arrival jitter).
    late: index of a fix that arrives one period late; dropped: index of a fix that never arrives."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * C.DT
    lat = np.radians(LAT0); RM, RN = radii(lat)
    lon_true = LON0 + np.degrees(v_east * t / (RN * np.cos(lat)))
    f = {k: np.full(n, np.nan) for k in ("lat_min", "lon_min", "galt_m")}
    tfix = np.arange(0.5, t[-1] - 1, C.GPS_PERIOD)
    arrive = tfix + rng.uniform(0.0, 0.07, len(tfix))
    if late is not None:                       # as in the archive: late by most of a period, still before its successor
        arrive[late] = tfix[late] + 0.20
        arrive[late + 1] = max(arrive[late + 1], arrive[late] + 0.1)
    keep = np.ones(len(tfix), bool)
    if dropped is not None:
        keep[dropped] = False
    cur, seen = None, []
    for k in range(n):
        new = np.flatnonzero(keep & (arrive <= t[k]))
        if len(new) and new[-1] != cur:
            cur = new[-1]; seen.append(cur)
        if cur is not None:
            lon = LON0 + np.degrees(v_east * tfix[cur] / (RN * np.cos(lat)))
            f["lat_min"][k] = (LAT0 % 1) * 60
            f["lon_min"][k] = (-lon % 1) * 60
            f["galt_m"][k] = 3000.0
    f.update(n=n, moving=np.ones(n, bool), gspd=np.full(n, v_east * C.KT_PER_FTS),
             lat=np.full(n, LAT0), lon=np.where(np.isfinite(f["lon_min"]), -(np.floor(-lon_true) + f["lon_min"] / 60), np.nan))
    return f, tfix[np.array(seen)], keep


def test_dcm_euler_roundtrip():
    rng = np.random.default_rng(1)
    ang = rng.uniform([-3, -1.4, -3], [3, 1.4, 3], (100, 3))
    M = dcm(*ang.T)
    assert np.allclose(M @ M.transpose(0, 2, 1), np.eye(3), atol=1e-12)
    assert np.allclose(np.stack(euler(M), 1), ang, atol=1e-9)


def test_gps_ned_local_offsets():
    RM, RN = radii(np.radians(LAT0))
    f = {"lat": np.array([LAT0, LAT0 + np.degrees(1000 / RM)]), "lon": np.array([LON0, LON0 + np.degrees(1000 / (RN * np.cos(np.radians(LAT0))))]),
         "galt": np.array([5000.0, 5100.0])}
    assert np.allclose(pre.gps_ned(f, np.array([1]), np.array([0]))[0], [1000, 1000, -100], atol=0.01)


def test_freshness_ignores_held_words():
    f, tfix, _ = straight_flight()
    ev = pre.fresh_fixes(f)
    assert len(ev) == len(tfix)                                   # one detection per new fix, none for held samples


def test_fix_clock_dropped_vs_late_fix():
    f, tfix, keep = straight_flight(late=200, dropped=300)
    ev = pre.fresh_fixes(f)
    tf = pre.fix_times(f, ev)
    err = tf - tfix
    assert np.nanstd(err) < 0.02                                  # jitter removed (constant latency is irrelevant)
    steps = np.round(np.diff(tf) / C.GPS_PERIOD)
    assert (steps == 2).sum() == 1                                # only the genuinely dropped fix is a missed update
    f2, _, _ = straight_flight(late=200)
    tf2 = pre.fix_times(f2, pre.fresh_fixes(f2))
    assert (np.round(np.diff(tf2) / C.GPS_PERIOD) == 2).sum() == 0   # a late arrival is not a missed fix


def test_calibration_recovers_scale_bias_lag_sign():
    rng = np.random.default_rng(2)
    n = 20000
    smooth = lambda s: np.convolve(rng.normal(0, s, n), np.ones(40) / 40, "same") * 6
    f = {"n": n, "air": np.ones(n, bool), "acc_ok": np.ones(n, bool),
         "fbx_egi": smooth(0.1), "fby_egi": smooth(0.002), "fbz_egi": -1 + smooth(0.5),
         "ep": smooth(20), "eq": smooth(5), "er": smooth(3)}
    sh = lambda x, L: np.r_[np.full(L, x[0]), x[:-L]]               # DAS sample i matches EGI sample i - L
    f["nx"] = 1.02 * sh(f["fbx_egi"], 2) + 0.03
    f["ny"] = sh(f["fby_egi"], 2) + 0.15 + rng.normal(0, 0.01, n)  # weakly excited: must fall back
    f["nz"] = -(0.98 * sh(f["fbz_egi"], 2) - 0.01)
    f["p"], f["q"], f["r"] = 4.4 * sh(f["ep"], 2) + 1.0, 0.97 * sh(f["eq"], 2), -1.0 * sh(f["er"], 2) + 0.4
    fits = cal_.fit(f, f["air"])
    for k, s in (("nx", 1.02), ("nzd", 0.98), ("p", 4.4), ("q", 0.97), ("r", -1.0)):
        assert abs(fits[k]["scale"] - s) < 0.01 and fits[k]["lag"] == 2, k
    P = cal_.params(f, fits, f["air"])
    assert P["ny"][0] == 1.0 and abs(P["ny"][1] - 0.15) < 0.01


def _level_f(n, v, nz, roll=0.0):
    C3 = dcm(np.full(n, roll), np.zeros(n), np.zeros(n))
    return {"n": n, "lat": np.full(n, LAT0), "galt": np.full(n, 10000.0), "C": C3, "vn": np.full(n, v), "ve": np.zeros(n),
            "vz": np.zeros(n), "nx": np.zeros(n), "ny": np.zeros(n), "nz": np.full(n, nz), "p": np.zeros(n), "q": np.zeros(n), "r": np.zeros(n)}


UNIT = {k: (1.0, 0.0, 0) for k in cal_.CHANNELS}


def test_strapdown_level_and_pullup():
    g = gravity(np.radians(LAT0), 10000.0) / C.G                          # specific force that balances model gravity
    f = _level_f(400, 700.0, g)
    Pos, Vel, _ = propagate(f, np.array([0]), 200, UNIT)
    rise = 0.5 * 700.0 ** 2 / radii(np.radians(LAT0))[0] * 10 ** 2         # transport-rate term: earth curves away
    assert abs(Pos[0, -1, 0] - 7000) < 2 and abs(-Pos[0, -1, 2] - rise) < 0.1   # 10 s level flight north
    f = _level_f(400, 700.0, 3.0)                                          # wings-level 3 g: ~2 g upward
    Pos, _, _ = propagate(f, np.array([0]), 100, UNIT)
    up = -Pos[0, -1, 2]
    assert abs(up - 0.5 * 2 * C.G * 25) / up < 0.01


def test_kf_without_updates_reproduces_strapdown():
    f = _level_f(400, 700.0, 2.0)
    f["q"][:] = 3.0
    sd = KF.strapdown_inputs(f, np.array([0, 50]), 120, UNIT)
    inp = dict(u=sd["u"], meas=np.zeros((2, 121), bool), z=np.zeros((2, 121, 3)), nload=sd["nload"], aup_fix=np.zeros((2, 121)),
               x0=np.c_[np.zeros((2, 3)), sd["Vel"][:, 0]])
    out = KF.run(inp, {}, record=True)
    assert np.abs(out["x"][:, :, :3] - sd["Pos"]).max() < 1e-9
    assert np.isnan(out["nu"]).all()                                       # prediction only: no updates applied


def _kf_case(nw=1, nst=40, meas_every=5, aup=0.0, nload=1.0):
    meas = np.zeros((nw, nst + 1), bool); meas[:, meas_every::meas_every] = True
    return dict(u=np.zeros((nw, nst, 3)), meas=meas, z=np.zeros((nw, nst + 1, 3)), nload=np.full((nw, nst), nload),
                aup_fix=np.full((nw, nst + 1), aup), x0=np.zeros((nw, 6)))


def test_covariance_prediction_matches_closed_form():
    inp = _kf_case(meas_every=1000)
    p = dict(q0=2.0, sp0=3.0, sv_init=1.0)
    out = KF.run(inp, p, record=True)
    P = np.diag([9, 9, 9, 1, 1, 1.0])
    for _ in range(40):
        P = KF.F @ P @ KF.F.T + 2.0 * KF.QB
    assert np.allclose(out["Pd"][0, -1], np.diag(P))


def test_joseph_update_matches_standard_form():
    P = np.diag([4.0, 4, 9, 1, 1, 2]); P[0, 3] = P[3, 0] = 1.0
    R = np.diag([1.0, 1, 0.25])
    K = P @ KF.H.T @ np.linalg.inv(KF.H @ P @ KF.H.T + R)
    A = np.eye(6) - K @ KF.H
    assert np.allclose(A @ P @ A.T + K @ R @ K.T, A @ P)


def test_adaptive_r_and_q():
    base = dict(q0=1.0, sh=1.0, sv0=0.5)
    up = KF.run(_kf_case(aup=2.0), {**base, "lam": 100})["Sd"][0, 5]
    down = KF.run(_kf_case(aup=-2.0), {**base, "lam": 100})["Sd"][0, 5]
    std = KF.run(_kf_case(aup=2.0), base)["Sd"][0, 5]
    assert np.isclose(up[2] - std[2], 100 * 4) and np.allclose(up[:2], std[:2])   # vertical only, positive accel only
    assert np.allclose(down, std)
    q_hi = KF.run(_kf_case(nload=4.0, meas_every=1000), {**base, "kappa": 10}, record=True)["Pd"][0, -1]
    q_1g = KF.run(_kf_case(nload=1.0, meas_every=1000), {**base, "kappa": 10}, record=True)["Pd"][0, -1]
    q_off = KF.run(_kf_case(nload=1.0, meas_every=1000), base, record=True)["Pd"][0, -1]
    assert (q_hi > q_1g).all() and np.allclose(q_1g, q_off)


def test_kf_tracks_noisy_gps_through_a_gap():
    rng = np.random.default_rng(3)
    nst = 280
    tt = np.arange(nst + 1) * C.DT
    acc = np.c_[np.zeros(nst), np.zeros(nst), -2 * C.G * (np.arange(nst) > 100)]
    truth = np.zeros((nst + 1, 3)); v = np.array([700.0, 0, 0])
    for k in range(nst):
        vn = v + acc[k] * C.DT; truth[k + 1] = truth[k] + 0.5 * (v + vn) * C.DT; v = vn
    meas = np.zeros(nst + 1, bool); meas[5::5] = True; meas[150:170] = False          # 1 s outage during the pull-up
    z = truth + rng.normal(0, [1, 1, 0.3], truth.shape)
    inp = dict(u=acc[None] + rng.normal(0, 0.5, (1, nst, 3)), meas=meas[None], z=z[None], nload=np.ones((1, nst)),
               aup_fix=np.zeros((1, nst + 1)), x0=np.r_[0, 0, 0, 700, 0, 0][None].astype(float))
    out = KF.run(inp, dict(q0=1.0, sh=1.0, sv0=0.3), record=True)
    err = out["x"][0, :, :3] - truth
    assert np.abs(err).max() < 6
    assert np.abs(err[169, 2]) < 3 * np.sqrt(out["Pd"][0, 169, 2])                  # end of outage covered by 3 sigma
