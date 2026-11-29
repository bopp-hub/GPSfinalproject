"""Frames, geodesy and the calibrated DAS strapdown mechanization (the single implementation used everywhere)."""
import numpy as np

import config as C


def dcm(roll, pitch, yaw):
    """C_b^n: body FRD -> NED for 3-2-1 Euler angles (rad); broadcasts over leading dimensions."""
    cf, sf, ct, st, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    M = np.empty(np.shape(roll) + (3, 3))
    M[..., 0, 0] = ct * cp; M[..., 0, 1] = sf * st * cp - cf * sp; M[..., 0, 2] = cf * st * cp + sf * sp
    M[..., 1, 0] = ct * sp; M[..., 1, 1] = sf * st * sp + cf * cp; M[..., 1, 2] = cf * st * sp - sf * cp
    M[..., 2, 0] = -st;     M[..., 2, 1] = sf * ct;                M[..., 2, 2] = cf * ct
    return M


def euler(M):
    return (np.arctan2(M[..., 2, 1], M[..., 2, 2]), -np.arcsin(np.clip(M[..., 2, 0], -1, 1)),
            np.arctan2(M[..., 1, 0], M[..., 0, 0]))


def radii(lat):
    """Meridian and prime-vertical radii of curvature (ft) at geodetic latitude (rad)."""
    s2 = np.sin(lat) ** 2
    return C.WGS_A * (1 - C.WGS_E2) / (1 - C.WGS_E2 * s2) ** 1.5, C.WGS_A / np.sqrt(1 - C.WGS_E2 * s2)


def gravity(lat, h_ft):
    """Normal gravity (ft/s^2): Somigliana formula with a free-air correction."""
    s2 = np.sin(lat) ** 2
    g0 = 9.7803253359 * (1 + 0.00193185265241 * s2) / np.sqrt(1 - C.WGS_E2 * s2) / 0.3048
    return g0 * (1 - 2 * h_ft / C.WGS_A)


def cumint(x):
    """Running integral of a 20 Hz zero-order-hold series at sample boundaries."""
    return np.r_[0, np.cumsum(np.nan_to_num(x))] * C.DT


def integ(cs, t0, t1):
    """Integral of the ZOH series between fractional times (s), given cumint() output."""
    tg = np.arange(len(cs)) * C.DT
    return np.interp(t1, tg, cs) - np.interp(t0, tg, cs)


def _skew(v):
    K = np.zeros(v.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -v[..., 2], v[..., 1], v[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -v[..., 0], -v[..., 1], v[..., 0]
    return K


def corrected_das(f, idx, P):
    """Calibrated DAS specific force (ft/s^2, FRD) and body rates (rad/s) at sample indices idx (EGI time base).
    P[k] = (scale, bias, lag): raw = scale * true + bias, and DAS sample i + lag matches EGI sample i."""
    lag = int(round(np.nanmedian([P[k][2] for k in P])))
    i = np.clip(idx + lag, 0, f["n"] - 1)
    cor = lambda k, raw: (raw - P[k][1]) / P[k][0]
    fb = np.stack([cor("nx", f["nx"][i]), cor("ny", f["ny"][i]), cor("nzd", -f["nz"][i])], -1) * C.G
    w = np.stack([cor("p", f["p"][i]), cor("q", f["q"][i]), cor("r", f["r"][i])], -1) * np.pi / 180
    return fb, w


def propagate(f, starts, nst, P, attitude="das"):
    """Batch strapdown in a local-level NED frame from each start sample for nst 20 Hz steps.

    Initial state: zero position, EGI velocity and EGI attitude at the start sample. Afterwards only the
    calibrated DAS accelerometers and (attitude='das') DAS gyros are used. attitude='egi' rotates the DAS
    specific force with EGI attitude instead (GPS-aided, not independent; sensitivity use only).
    Attitude: Rodrigues body increment, first-order navigation-frame (earth + transport rate) correction,
    SVD re-orthonormalization. Velocity: trapezoidal specific force, gravity, Coriolis and transport terms.
    Returns position (nw, nst+1, 3) ft, velocity (ft/s) and attitude DCMs (nw, nst+1, 3, 3)."""
    nw = len(starts)
    idx = starts[:, None] + np.arange(nst + 1)[None, :]
    fb, w = corrected_das(f, idx, P)
    lat0 = np.radians(f["lat"][starts]); h0 = f["galt"][starts]
    RM, RN = radii(lat0)
    g = gravity(lat0, h0)
    wie = np.stack([C.OMEGA_E * np.cos(lat0), np.zeros(nw), -C.OMEGA_E * np.sin(lat0)], 1)
    Cb = f["C"][starts].copy()
    v = np.stack([f["vn"][starts], f["ve"][starts], -f["vz"][starts]], 1)
    p = np.zeros((nw, 3))
    Pos = np.zeros((nw, nst + 1, 3)); Vel = np.zeros((nw, nst + 1, 3)); Att = np.zeros((nw, nst + 1, 3, 3))
    Vel[:, 0], Att[:, 0] = v, Cb
    I = np.eye(3)[None]
    for k in range(nst):
        rho = np.stack([v[:, 1] / (RN + h0), -v[:, 0] / (RM + h0), -v[:, 1] * np.tan(lat0) / (RN + h0)], 1)
        if attitude == "egi":
            C0, C1 = f["C"][idx[:, k]], f["C"][idx[:, k + 1]]
            fn = 0.5 * (np.einsum("nij,nj->ni", C0, fb[:, k]) + np.einsum("nij,nj->ni", C1, fb[:, k + 1]))
            Cb = C1
        else:
            K = _skew(0.5 * (w[:, k] + w[:, k + 1]) * C.DT)
            ang = np.linalg.norm(0.5 * (w[:, k] + w[:, k + 1]) * C.DT, axis=1)[:, None, None]
            with np.errstate(invalid="ignore", divide="ignore"):
                s1 = np.where(ang > 1e-12, np.sin(ang) / ang, 1.0)
                s2 = np.where(ang > 1e-12, (1 - np.cos(ang)) / ang ** 2, 0.5)
            fn = np.einsum("nij,nj->ni", Cb @ (I + 0.5 * K), 0.5 * (fb[:, k] + fb[:, k + 1]))
            Cb = (I - _skew((wie + rho) * C.DT)) @ Cb @ (I + s1 * K + s2 * (K @ K))
            U, _, Vt = np.linalg.svd(Cb)
            Cb = U @ Vt
        a = fn - np.cross(2 * wie + rho, v)
        a[:, 2] += g
        v_new = v + a * C.DT
        p = p + 0.5 * (v + v_new) * C.DT
        v = v_new
        Pos[:, k + 1], Vel[:, k + 1], Att[:, k + 1] = p, v, Cb
    return Pos, Vel, Att
