"""Six-state GPS/INS Kalman filter driven by the calibrated DAS strapdown.

State x = [pN, pE, pD, vN, vE, vD] (ft, ft/s), local NED at the DAS point, origin at the window start.
Attitude is NOT estimated: it is propagated externally (DAS gyros, navigation.propagate) and never corrected.

  predict   x+ = F x + B u_k,  P+ = F P F' + Q_k,  u_k = kinematic NED acceleration of the strapdown step
            F = [[I, dt I], [0, I]],  B = [[dt^2/2 I], [dt I]],  dt = 0.05 s
            Q_k = q_k [[dt^3/3 I, dt^2/2 I], [dt^2/2 I, dt I]],  q_k = q0 + kappa * max(0, n_k - 1)^2
            (white acceleration noise PSD in ft^2/s^3; n_k = |specific force| / g0 = load factor)
  update    only at fresh GPS fixes: z = GPS position (latency-aligned per axis) - C_k r_ant, H = [I 0]
            R_k = diag(sh^2, sh^2, sv0^2 + lam * max(0, a_up / g0)^2), a_up = DAS vertical acceleration
            averaged over the 0.25 s before the fix; Joseph-form covariance update
With no updates the filter reproduces navigation.propagate() exactly (the same integration rule).
"""
import numpy as np

import config as C
from src.navigation import propagate

DT = C.DT
I3 = np.eye(3)
F = np.block([[I3, DT * I3], [np.zeros((3, 3)), I3]])
B = np.vstack([0.5 * DT ** 2 * I3, DT * I3])
H = np.hstack([I3, np.zeros((3, 3))])
QB = np.block([[DT ** 3 / 3 * I3, DT ** 2 / 2 * I3], [DT ** 2 / 2 * I3, DT * I3]])
DEFAULT = dict(q0=1.0, kappa=0.0, sh=1.0, sv0=1.0, lam=0.0, sp0=3.0, sv_init=1.0)


def strapdown_inputs(f, starts, nst, P, attitude="das"):
    """Control input u = per-step NED acceleration of the existing strapdown, plus attitude, load factor and
    vertical acceleration (g) per step."""
    Pos, Vel, Att = propagate(f, starts, nst, P, attitude)
    u = np.diff(Vel, axis=1) / DT
    fn = u.copy(); fn[..., 2] -= C.G
    return dict(u=u, Vel=Vel, Att=Att, Pos=Pos, nload=np.linalg.norm(fn, axis=2) / C.G, a_up=-u[..., 2] / C.G)


def run(inp, params, record=False):
    """Vectorized filter over windows. inp: u (nw,nst,3), meas (nw,nst+1) bool, z (nw,nst+1,3),
    nload (nw,nst), aup_fix (nw,nst+1), x0 (nw,6). Returns innovations, S diagonal, NIS and corrections at
    update steps; with record=True also prior/posterior states and covariance diagonals."""
    p = {**DEFAULT, **params}
    u, meas, z = inp["u"], inp["meas"], inp["z"]
    nw, nst, _ = u.shape
    x = inp["x0"].astype(float).copy()
    P = np.zeros((nw, 6, 6))
    P[:, :3, :3] = I3 * p["sp0"] ** 2
    P[:, 3:, 3:] = I3 * p["sv_init"] ** 2
    q = p["q0"] + p["kappa"] * np.maximum(0, inp["nload"] - 1) ** 2
    nan = lambda *s: np.full(s, np.nan)
    out = dict(nu=nan(nw, nst + 1, 3), Sd=nan(nw, nst + 1, 3), nis=nan(nw, nst + 1), nis_v=nan(nw, nst + 1),
               corr=nan(nw, nst + 1, 3))
    if record:
        out.update(x=np.zeros((nw, nst + 1, 6)), Pd=np.zeros((nw, nst + 1, 6)), Pd_prior=np.zeros((nw, nst + 1, 6)))
        out["x"][:, 0] = x; out["Pd"][:, 0] = out["Pd_prior"][:, 0] = np.diagonal(P, axis1=1, axis2=2)
    for k in range(nst):
        x = x @ F.T + u[:, k] @ B.T
        P = F @ P @ F.T + q[:, k, None, None] * QB
        kk = k + 1
        if record:
            out["Pd_prior"][:, kk] = np.diagonal(P, axis1=1, axis2=2)
        idx = np.flatnonzero(meas[:, kk])
        if len(idx):
            R = np.zeros((len(idx), 3, 3))
            R[:, 0, 0] = R[:, 1, 1] = p["sh"] ** 2
            R[:, 2, 2] = p["sv0"] ** 2 + p["lam"] * np.maximum(0, inp["aup_fix"][idx, kk]) ** 2
            Pm = P[idx]
            nu = z[idx, kk] - x[idx, :3]
            S = Pm[:, :3, :3] + R
            Si = np.linalg.inv(S)
            K = Pm[:, :, :3] @ Si
            dx = np.einsum("nij,nj->ni", K, nu)
            A = np.eye(6)[None] - K @ H[None]
            P[idx] = A @ Pm @ A.transpose(0, 2, 1) + K @ R @ K.transpose(0, 2, 1)
            x[idx] += dx
            out["nu"][idx, kk] = nu
            out["Sd"][idx, kk] = np.diagonal(S, axis1=1, axis2=2)
            out["nis"][idx, kk] = np.einsum("ni,nij,nj->n", nu, Si, nu)
            out["nis_v"][idx, kk] = nu[:, 2] ** 2 / S[:, 2, 2]
            out["corr"][idx, kk] = dx[:, :3]
        if record:
            out["x"][:, kk] = x; out["Pd"][:, kk] = np.diagonal(P, axis1=1, axis2=2)
    return out
