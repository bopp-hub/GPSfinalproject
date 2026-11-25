
"""
Short Horizon INS Prediction
"""
 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
 
g = 9.80665 # [m/s^2]
gravity_NED = np.array([0, 0, g]) # Z is positive down
ant_pos = np.array([3.0, 0.0, -1.0]) # antenna relative to IMU, body frame, not sure what the real values are
 
horizon_s = 10 # prediction horizon length [s]
start_time = 0 # time in data where the window starts [s]
 
min_fixes = 5 # Only use data if there is a minimum amount of GPS fixes inside
 
# Helper functions for transformations
def skew(w):
    """turns vector into 3x3 matrix"""
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
 
def expm_so3(rotvec):
    """Rotation matrix for a small rotation vector (Rodrigues formula)."""
    th = np.linalg.norm(rotvec)
    K = skew(rotvec)
    if th < 1e-9:
        return np.eye(3) + K # avoids divide by 0
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th**2 * K @ K
 
def euler_to_NED(roll, pitch, yaw):
    """Body to NED rotation matrix from Euler angles in radians."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([
        [cp*cy, sr*sp*cy - cr*sy, cr*sp*cy + sr*sy],
        [cp*sy, sr*sp*sy + cr*cy, cr*sp*sy - sr*cy],
        [-sp,   sr*cp,            cr*cp]])
 
 
## Load CSV. Just letting AI write this part right now because I had it make some fake data for me...
df = pd.read_csv("maneuver_data.csv")
t = df["time_s"].to_numpy() # IMU timestamps [s]
 
# the math needs rad/s, rad, and m/s^2
gyro = np.deg2rad(df[["gyro_p_degps", "gyro_q_degps", "gyro_r_degps"]].to_numpy()) # body rates p, q, r (csv is deg/s)
f_body = df[["acc_x_mps2", "acc_y_mps2", "acc_z_mps2"]].to_numpy() # specific force, gravity NOT removed (csv is already m/s^2)
euler = np.deg2rad(df[["roll_deg", "pitch_deg", "yaw_deg"]].to_numpy()) # recorded attitude (csv is degrees)
 
gps_pos_all = df[["gps_n_m", "gps_e_m", "gps_d_m"]].to_numpy() # GPS position in NED [m]
gps_vel_all = df[["gps_vn_mps", "gps_ve_mps", "gps_vd_mps"]].to_numpy() # GPS velocity in NED [m/s]
 
# GPS columns repeat between updates. Keep only rows where the position actually changed (plus row 0).
changed = np.r_[True, np.any(np.diff(gps_pos_all, axis=0) != 0, axis=1)]
gps_t, gps_pos, gps_vel = t[changed], gps_pos_all[changed], gps_vel_all[changed]
print(f"{len(t)} IMU rows, {len(gps_t)} GPS fixes, IMU dt = {np.median(np.diff(t)):.4f} s")
 
## Functions for window
 
def init_window(g0):
    """ g0 is index of the gps fix time that we want to start at. Returns the start values, or None if window is invalid."""
    if g0 >= len(gps_t):
        return None
    i0 = np.searchsorted(t, gps_t[g0]) # IMU index for start time
    i1 = np.searchsorted(t, t[i0] + horizon_s)
    if t[i0] + horizon_s > t[-1]:
        return None
 
    NED = euler_to_NED(*euler[i0]) # initial attitude from recorded Euler angles. Use this as transformation matrix for initial values.
 
    p = gps_pos[g0] - NED @ ant_pos # initial IMU pos. (GPS is at an antenna, so subtract ant_pos in NED)
    v = gps_vel[g0] - (NED @ np.cross(gyro[i0], ant_pos)) # initial IMU velocity
 
    return i0, i1, NED, p, v
 
def propogate(i0, i1, NED, p, v):
    """Integrates the IMU forward from i0 to i1, using only the gyro and accel. Returns position and attitude at every step"""
    p = p.copy()
    v = v.copy()
 
    n = i1-i0
    p_history = np.zeros((n, 3))
    NED_history = np.zeros((n, 3, 3))
 
    for k in range(n):
        p_history[k] = p
        NED_history[k] = NED
 
        if k == n-1:
            break # to not exceed the window
 
        dt = t[i0 + k + 1] - t[i0+k] # next time step minus current to find dt
 
        # average angular rate and spec force (use to find the midpoint attitude (Cmid) and the acceleration)
        wbar = (gyro[i0 + k + 1] + gyro[i0 + k])/2
        fbar = (f_body[i0 + k + 1] + f_body[i0 + k])/2
 
        # attitude halway through the timestep (used for more accurate acceleration estimation)
        NEDmid = NED @ expm_so3(wbar * dt/2)
 
        # acceleration (Cmid rotates spec force from body to NED, then add gravity back)
        a_NED = NEDmid @ fbar + gravity_NED
 
        # p += v*dt + 0.5*a*dt^2 ;  v += a*dt
        # position goes first because it needs the old velocity
        p += v*dt + .5*a_NED*dt**2
        v += a_NED*dt
 
        # NED = NED @ expm_so3(wbar * dt)
        # updates attitude to end of timestep
        NED = NED @ expm_so3(wbar*dt)  
 
    return p_history, NED_history
 
def get_residuals(i0, i1, p_history, NED_history):
    """Compares the prediction to the GPS fixes inside the window. Returns sel, pred_ant, resid, or None if too few fixes"""
    # GPS fixes inside the window. The start fix is left out because it set the initial values, so its residual would be 0
    sel = np.where((gps_t>t[i0]) & (gps_t <=t[i1-1]))[0]
    if len(sel) < min_fixes:
        return None
 
    # For each selected GPS fix, find which IMU sample has the same timestamp
    # (only matches exactly if the GPS and IMU clocks line up, so not sure how it will work with our actual data)
    idx = np.searchsorted(t[i0:i1], gps_t[sel])
 
    ant_pos_pred = p_history[idx] + NED_history[idx] @ ant_pos
 
    residuals = gps_pos[sel] - ant_pos_pred
 
    return sel, ant_pos_pred, residuals
 
def residual_metrics(residuals):
    mag = np.linalg.norm(residuals, axis=1)
    return dict(rms=np.sqrt(np.mean(mag**2)),
                end=mag[-1],
                max_residual = np.max(mag),
                n_fixes=len(mag))
 
 
## Feature functions. (letting AI write this for its own data right now until we have ours)
# Our problem statement says we are going to assess how the difficulty of the maneuver affects the residuals, so these are just functions we can use to read the different "features" of whatever maneuver we are testing
 
def feat_bank(i0, i1):
    """Peak and mean bank angle [deg]"""
    roll_deg = np.abs(np.rad2deg(euler[i0:i1, 0])) # column 0 is roll, abs so left and right banks count the same
    return dict(max_roll=np.max(roll_deg), mean_roll=np.mean(roll_deg))
 
def feat_load_factor(i0, i1):
    """Peak load factor Nz [g]"""
    nz = -f_body[i0:i1, 2] / g # column 2 is body z, about 1 in level flight (bc -9.81)
    return dict(max_nz=np.max(nz))
 
def feat_rates(i0, i1):
    """Peak body rates [deg/s], each axis and total"""
    rates_dps = np.rad2deg(gyro[i0:i1]) # columns are p, q, r
    max_p, max_q, max_r = np.max(np.abs(rates_dps), axis=0) # peak p, q, r, (abs values)
    return dict(max_p=max_p, max_q=max_q, max_r=max_r,
                max_rate=np.max(np.linalg.norm(rates_dps, axis=1))) # peak of the combined rate
 
FEATURE_FUNCS = [feat_bank, feat_load_factor, feat_rates] # add new feature functions to this list
 
def get_features(i0, i1):
    """Runs every function in FEATURE_FUNCS and puts the results in one dict"""
    feats = {}
    for f in FEATURE_FUNCS:
        feats.update(f(i0, i1))
    return feats
 
 
def plot_gt_resid(i0, sel, ant_pos_pred, residuals):
    """Plots the ground track and residuals over time."""
    mag = np.linalg.norm(residuals, axis=1)
    rms = np.sqrt(np.mean(mag**2))
 
    fig, ax = plt.subplots(1, 2)
 
    ax[0].plot(gps_pos[sel, 1], gps_pos[sel, 0], "o", label="GPS") # East on x, North on y so it looks like a map
    ax[0].plot(ant_pos_pred[:, 1], ant_pos_pred[:, 0], "-", label="INS prediction")
    ax[0].set(xlabel="East [m]", ylabel="North [m]", title="Ground track", aspect="equal"); ax[0].legend()
    ax[1].plot(gps_t[sel] - t[i0], mag, "o-")
    ax[1].set(xlabel="time since window start [s]", ylabel="|residual| [m]", title="Residual growth")
    plt.tight_layout()
    plt.savefig("test_result.png")
 
 
 
# Run the prediction for one window of data
 
def run_window(g0):
    start = init_window(g0)
    if start is None:
        return None
    i0, i1, NED, p, v = start
 
    p_history, NED_history = propogate(i0, i1, NED, p, v)
 
    res = get_residuals(i0, i1, p_history, NED_history)
 
    if res is None:
        return None
    sel, ant_pos_pred, residuals = res
 
    plot_gt_resid(i0, sel, ant_pos_pred, residuals)
 
    row = dict(t0=t[i0])
    row.update(residual_metrics(residuals))
    row.update(get_features(i0,i1))
    return row
 
## Example running a window that starts at the start_time
 
g0 = np.searchsorted(gps_t, start_time)
results = run_window(g0)
 
print("\n", pd.Series(results))
 