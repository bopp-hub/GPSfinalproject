"""DAS accelerometer and rate-gyro calibration against the EGI (scale, bias, sign, lag), error statistics,
DAS-to-EGI lever arm, and calibrated navigation-frame acceleration.

The EGI references are GPS-aided; they are used only to calibrate the DAS on data outside any evaluation
window (the other half of the sortie for inertial propagation)."""
import numpy as np
import pandas as pd

import config as C
from src.navigation import corrected_das

CHANNELS = ("nx", "ny", "nzd", "p", "q", "r")


def shift(x, L):
    """y[i] = x[i + L], NaN padded."""
    y = np.full(len(x), np.nan)
    if L >= 0:
        y[:len(x) - L] = x[L:]
    else:
        y[-L:] = x[:len(x) + L]
    return y


def best_lag(a, b, mask, lags=range(-6, 7)):
    """Lag L (samples) maximizing corr(a[i], b[i + L]); positive L = b lags a."""
    best = (0, -np.inf)
    for L in lags:
        bb = shift(b, L)
        m = mask & np.isfinite(a) & np.isfinite(bb)
        if m.sum() >= 500:
            c = np.corrcoef(a[m], bb[m])[0, 1]
            if c > best[1]:
                best = (L, c)
    return best


def ols(x, y, m):
    m = m & np.isfinite(x) & np.isfinite(y)
    if m.sum() < 500 or np.std(x[m]) < 1e-9:
        return dict(scale=np.nan, bias=np.nan, corr=np.nan, rms=np.nan)
    s, b = np.polyfit(x[m], y[m], 1)
    return dict(scale=float(s), bias=float(b), corr=float(np.corrcoef(x[m], y[m])[0, 1]),
                rms=float(np.sqrt(np.mean((y[m] - s * x[m] - b) ** 2))))


def pairs(f):
    """(raw DAS, EGI reference) per channel. Body z down: nzd = -NZ. EGI rates are body rates (deg/s)."""
    return {"nx": (f["nx"], f["fbx_egi"]), "ny": (f["ny"], f["fby_egi"]), "nzd": (-f["nz"], f["fbz_egi"]),
            "p": (f["p"], f["ep"]), "q": (f["q"], f["eq"]), "r": (f["r"], f["er"])}


def fit(f, mask):
    """raw DAS = scale * EGI + bias at the best lag, per channel, on samples in mask."""
    out = {}
    for k, (x, e) in pairs(f).items():
        ok = np.isfinite(x) & (f["acc_ok"] if k in ("nx", "ny", "nzd") else True)
        valid = mask & ok
        L, c = best_lag(e, x, valid)
        if k in ("p", "q", "r") and c < 0.2:                # sign-reversed channel (DAS yaw rate)
            L2, c2 = best_lag(e, -x, valid)
            if c2 > c:
                L = L2
        vs = valid & shift(ok.astype(float), L).astype(bool) if k in ("nx", "ny", "nzd") else valid
        out[k] = dict(ols(e, shift(x, L), vs), lag=int(L))
    return out


def params(f, fits, mask):
    """(scale, bias, lag) used to correct the DAS. Poorly determined fits (|r| < 0.7, or accelerometer scale
    outside 0.8-1.25, e.g. the weakly excited Ny) fall back to unit scale (yaw: -1) and a median offset."""
    P = {}
    for k, (raw, ref) in pairs(f).items():
        c = fits[k]
        acc = k in ("nx", "ny", "nzd")
        ok = np.isfinite(c["scale"]) and abs(c["corr"]) >= 0.7 and (not acc or 0.8 <= c["scale"] <= 1.25)
        if ok:
            P[k] = (c["scale"], c["bias"], c["lag"])
        else:
            sign = -1.0 if k == "r" else 1.0
            m = mask & np.isfinite(raw) & np.isfinite(ref) & (f["acc_ok"] if acc else True)
            P[k] = (sign, float(np.nanmedian(raw[m] - sign * ref[m])) if m.sum() > 200 else 0.0, 0)
    return P


def halves(f):
    iair = np.flatnonzero(f["air"])
    mid = iair[len(iair) // 2] if len(iair) else f["n"] // 2
    i = np.arange(f["n"])
    return mid, f["air"] & (i < mid), f["air"] & (i >= mid)


def calibrate(f):
    """Fits on the whole sortie and on each half. P_for_h1 is fitted on the second half (and vice versa) so a
    window is never propagated with a calibration that saw its own data."""
    mid, h1, h2 = halves(f)
    fits = {"all": fit(f, f["air"]), "h1": fit(f, h1), "h2": fit(f, h2)}
    return dict(mid=mid, fits=fits, P_all=params(f, fits["all"], f["air"]),
                P_for_h1=params(f, fits["h2"], h2), P_for_h2=params(f, fits["h1"], h1))


def error_stats(f, cal):
    """Inputs to the inertial uncertainty budget: half-to-half scale change, 5-min bias wander, steady noise."""
    out = {}
    fa, f1, f2 = cal["fits"]["all"], cal["fits"]["h1"], cal["fits"]["h2"]
    for k, (x, e) in pairs(f).items():
        s = fa[k]["scale"]
        if not (np.isfinite(s) and abs(fa[k]["corr"]) >= 0.5):
            continue
        res = shift(x, fa[k]["lag"]) - s * e
        ok = f["air"] & np.isfinite(res) & (f["acc_ok"] if k in ("nx", "ny", "nzd") else True)
        w = int(300 * C.HZ)
        b = [np.median(res[i:i + w][ok[i:i + w]]) for i in range(0, f["n"] - w, w) if ok[i:i + w].sum() > w / 2]
        out[f"{k}_scale"] = s
        out[f"{k}_scale_change"] = abs(f1[k]["scale"] - f2[k]["scale"]) / abs(s)
        out[f"{k}_bias_wander"] = np.std(b) / abs(s) if len(b) > 2 else np.nan
    steady = f["air"] & (np.abs(f["roll"]) < 5) & (f["omega_egi"] < 2) & (np.abs(f["nz_egi"] - 1) < 0.1)
    steady &= pd.Series(steady.astype(float)).rolling(40, min_periods=40).min().to_numpy() > 0.5
    for k in ("nx", "ny", "nz", "p", "q", "r", "ep", "eq", "er"):
        x = f[k]; r = x - pd.Series(x).rolling(40, center=True, min_periods=1).mean().to_numpy()
        m = steady & np.isfinite(r) & (f["acc_ok"] if k in ("nx", "ny", "nz") else True)
        out[f"{k}_noise"] = float(np.sqrt(np.mean(r[m] ** 2))) if m.sum() > 200 else np.nan
    return out


def lever_arm(f, fits):
    """DAS position relative to the EGI (body FRD, ft) from f_DAS - f_EGI = w_dot x r + w x (w x r)."""
    w = np.stack([pd.Series(f[k] * np.pi / 180).rolling(5, center=True, min_periods=1).mean() for k in ("ep", "eq", "er")], 1)
    wd = np.gradient(w, C.DT, axis=0)
    def sk(v):
        K = np.zeros((len(v), 3, 3))
        K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -v[:, 2], v[:, 1], v[:, 2], -v[:, 0], -v[:, 1], v[:, 0]
        return K
    M = sk(wd) + sk(w) @ sk(w)
    Y = np.stack([(shift(x, fits[k]["lag"]) - fits[k]["scale"] * e - fits[k]["bias"]) * C.G
                  for k, (x, e) in list(pairs(f).items())[:3]], 1)
    m = f["air"] & f["acc_ok"] & (f["omega_egi"] > 5) & np.all(np.isfinite(Y), 1) & np.all(np.isfinite(M.reshape(-1, 9)), 1)
    if m.sum() < 2000:
        return np.full(3, np.nan)
    return np.linalg.lstsq(M[m].reshape(-1, 3), Y[m].reshape(-1), rcond=None)[0]


def nav_accel(f, P):
    """Kinematic acceleration from the calibrated 3-axis DAS (g): (vertical up, horizontal magnitude).
    The DAS-to-EGI lever-arm terms are removed and EGI attitude rotates body to NED."""
    fb, _ = corrected_das(f, np.arange(f["n"]), P)
    w = np.stack([pd.Series(f[k] * np.pi / 180).rolling(5, center=True, min_periods=1).mean() for k in ("ep", "eq", "er")], 1)
    r = C.LEVER_DAS_FT
    fb = fb - (np.cross(np.gradient(w, C.DT, axis=0), r) + np.cross(w, np.cross(w, r)))
    fn = np.einsum("nij,nj->ni", f["C"], fb)
    return -(fn[:, 2] / C.G + 1.0), np.hypot(fn[:, 0], fn[:, 1]) / C.G
