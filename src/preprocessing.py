"""Loading, screening, unit conversion and GPS fix timing for the T-38 DAS archive.

Conventions: NED navigation frame, body axes FRD (x forward, y right, z down), feet, seconds, degrees in the
raw files and radians internally. EGI_ACCEL_X/Y/Z are local-level specific force (North, West, Up; ft/s^2).
DAS NX/NY/NZ are body specific force in g with NZ positive up (+1 in level flight).
"""
import csv
import re

import numpy as np
import pandas as pd

import config as C
from src.navigation import dcm, radii

# short name -> archive channel
COLS = {
    "t": "Delta_Irig", "lat_deg": "GPS_LAT_DEG", "lat_min": "GPS_LAT_MIN", "lat_dir": "GPS_LAT_DIRECT",
    "lon_deg": "GPS_LONG_DEG", "lon_min": "GPS_LONG_MIN", "lon_dir": "GPS_LONG_DIRECT",
    "galt_m": "GPS_P_ALTM", "galt": "GPS_ALTITUDE", "gspd": "GPS_SPEED",
    "vn": "EGI_VN", "ve": "EGI_VE", "vz": "EGI_VZ", "ealt": "EGI_ALTITUDE",
    "roll": "EGI_ROLL_ANGLE", "pitch": "EGI_PITCH_ANGLE", "hdg": "EGI_TRUE_HEADING",
    "ep": "EGI_ROLL_RATE_P", "eq": "EGI_PITCH_RATE_Q", "er": "EGI_YAW_RATE_R",
    "eax": "EGI_ACCEL_X", "eay": "EGI_ACCEL_Y", "eaz": "EGI_ACCEL_Z",
    "nx": "NX_LONG_ACCEL", "ny": "NY_LATERAL_ACCEL", "nz": "NZ_NORMAL_ACCEL",
    "p": "ROLL_RATE_P", "q": "PITCH_RATE_Q", "r": "YAW_RATE_R",
    "cas": "ADC_COMPUTED_AIRSPEED", "tas": "ADC_TRUE_AIRSPEED", "palt": "PRESS_ALT_IC",
    "wow_n": "NOSE_WOW", "wow_l": "LT_GEAR_WOW", "wow_r": "RT_GEAR_WOW",
}
REQUIRED = {"GPS_LAT_MIN", "EGI_VN", "NZ_NORMAL_ACCEL", "EGI_ROLL_ANGLE"}
F64 = {"t", "lat_deg", "lat_min", "lon_deg", "lon_min"}
SENTINELS = (65535.0, -65535.0)


def array_path(name):
    return C.WORK_DIR / "arrays" / (name + ".npz")


def list_t38_files():
    """CSV files whose header carries the T-38 GPS + EGI + DAS layout."""
    csv.field_size_limit(10 ** 9)
    out = []
    for p in sorted(C.DATA_DIR.glob("*.csv")):
        if p.name.startswith("._"):
            continue
        with open(p, errors="replace") as fh:
            header = {h.strip() for h in next(csv.reader([fh.readline(2_000_000)]), [])}
        if REQUIRED <= header:
            out.append(p.name)
    return out


def extract(name):
    """Read the needed channels of one raw CSV once; save float arrays (+ IRIG start) to WORK_DIR/arrays."""
    dst = array_path(name)
    if dst.exists():
        return name
    want = set(COLS.values()) | {"IRIG_TIME"}
    d = pd.read_csv(C.DATA_DIR / name, usecols=lambda c: c.strip() in want, low_memory=False)
    d.columns = d.columns.str.strip()
    out = {"irig_start": np.array(str(d["IRIG_TIME"].iloc[0]) if len(d) else "")}
    for k, c in COLS.items():
        if c in d:
            x = np.array(pd.to_numeric(d[c], errors="coerce"), dtype=float)
            x[np.isin(x, SENTINELS)] = np.nan
            out[k] = x if k in F64 else x.astype(np.float32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(dst)
    return name


def tail_of(name):
    for t in re.findall(r"(?<!\d)(\d{3})(?!\d)", name):
        if t in C.KNOWN_TAILS:
            return t
    return "unk"


def _sm(x, w):
    return pd.Series(x).rolling(w, center=True, min_periods=1).mean().to_numpy()


def load(name):
    """Arrays for one sortie plus derived quantities (flags, GPS lat/lon, attitude DCM, EGI body force)."""
    z = np.load(array_path(name))
    f = {k: z[k].astype(float) for k in z.files if k != "irig_start"}
    f["irig_start"] = str(z["irig_start"])
    n = len(f["t"]); f["n"] = n
    wow = np.zeros(n, bool)
    for k in ("wow_n", "wow_l", "wow_r"):
        if k in f:
            wow |= np.nan_to_num(f[k]) > 0.5
    air = ~wow & (np.fmax(np.nan_to_num(f["cas"]), np.nan_to_num(f["gspd"])) > 80)
    f.update(wow=wow, air=air, moving=air & (np.nan_to_num(f["gspd"]) > 50))
    # GPS position: degrees + arc-minutes; direction code 1 = North / West
    lat = f["lat_deg"] + f["lat_min"] / 60
    lon = -(f["lon_deg"] + f["lon_min"] / 60)
    bad = ((f["lat_deg"] == 0) | (f["lon_deg"] == 0) | (f["lat_dir"] != 1) | (f["lon_dir"] != 1)
           | (f["lat_deg"] > 90) | (f["lon_deg"] > 180) | (f["lat_min"] >= 60) | (f["lon_min"] >= 60))   # corrupted words
    lat[bad] = np.nan; lon[bad] = np.nan
    f["lat"], f["lon"] = lat, lon
    r, p, y = (np.radians(f[k]) for k in ("roll", "pitch", "hdg"))
    f["C"] = dcm(r, p, y)
    fn = np.stack([f["eax"], -f["eay"], -f["eaz"]], -1)                 # EGI specific force, NED (ft/s^2)
    fb = np.einsum("nji,nj->ni", f["C"], fn) / C.G                       # body FRD (g)
    f["fbx_egi"], f["fby_egi"], f["fbz_egi"] = fb.T
    f["nz_egi"] = -fb[:, 2]
    f["c_up"] = np.cos(r) * np.cos(p)                                    # cos(body-up axis to zenith); <0 = inverted
    f["omega_egi"] = np.sqrt(f["ep"] ** 2 + f["eq"] ** 2 + f["er"] ** 2)
    # DAS accelerometer validity: each axis within 0.5 g of the EGI-derived body force (after a constant offset),
    # dilated 1 s. Catches whole-channel failures that decay to about -12.7 g.
    acc_bad = np.zeros(n, bool)
    for k, ref, sg in (("nx", "fbx_egi", 1), ("ny", "fby_egi", 1), ("nz", "fbz_egi", -1)):
        x = f[k]
        raw_bad = ~np.isfinite(x) | (np.abs(x) >= 9)
        d = _sm(np.where(raw_bad, np.nan, x), 5) - sg * _sm(f[ref], 5)
        d0 = np.nanmedian(d[air]) if np.isfinite(d[air]).any() else 0.0
        acc_bad |= raw_bad | (np.isfinite(d) & (np.abs(d - d0) > 0.5))
    f["acc_ok"] = ~(pd.Series(acc_bad.astype(float)).rolling(int(2 * C.HZ), center=True, min_periods=1).max().to_numpy() > 0)
    return f


def screen(f, name):
    """Per-file screening flags (whole file)."""
    air = f["air"]
    no_bus = np.isnan(f["lat_min"]).mean() >= 0.999 and np.isnan(f["vn"]).mean() >= 0.999
    cat = "no_bus_data" if no_bus else "ground_only" if air.sum() == 0 else \
        "short_airborne" if air.sum() < 5 * 60 * C.HZ else "flight"
    mx = lambda k: np.nanmax(f[k][air]) if np.isfinite(f[k][air]).any() else 0.0     # EGI full-scale fault frame
    egi_fault = bool(mx("eax") > 700 or mx("ep") > 500 or mx("ealt") > 90000)
    nz = f["nz"][air]; nz = nz[np.isfinite(nz)]
    nz_ok = bool(len(nz) and nz.std() > 0 and abs(nz.mean() - 1) <= 0.6)
    def corr(a, b):
        m = air & np.isfinite(a) & np.isfinite(b)
        return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 1000 and np.std(a[m]) > 0 else 0.0
    return dict(file=name, tail=tail_of(name), irig_start=f["irig_start"], n_samples=f["n"], category=cat,
                airborne_h=air.sum() / C.HZ / 3600, egi_fault=egi_fault, nz_ok=nz_ok,
                gyros_ok=bool(abs(corr(f["p"], f["ep"])) >= 0.5 and abs(corr(f["q"], f["eq"])) >= 0.5),
                acc_ok_frac=float(f["acc_ok"][air].mean()) if air.any() else 0.0)


def mark_duplicates(S):
    """Identical recordings (same IRIG start and sample count) appear under different names; keep the first.
    Also drop sorties whose GPS and EGI are grossly inconsistent in steady flight (median per-step residual
    > 5 ft, typically 60-260 ft: a corrupted time base; 8 sorties)."""
    key = S.irig_start.astype(str) + "|" + S.n_samples.astype(str)
    S["duplicate"] = S.file != S.groupby(key).file.transform("first")
    S["gps_egi_consistent"] = S.get("lowdyn_resh_median", pd.Series(0.0, index=S.index)).fillna(0) <= 5
    S["usable"] = (S.category == "flight") & ~S.egi_fault & ~S.duplicate & S.gps_egi_consistent
    S["ins_ok"] = S.usable & S.nz_ok & S.gyros_ok
    return S


# ---------------------------------------------------------------- GPS freshness and fix timing

def fresh_fixes(f):
    """Sample indices where a new GPS position appears (any change of the lat/lon/alt words) while moving.
    Held positions repeat the previous words and are therefore never counted as new measurements."""
    chg = np.zeros(f["n"], bool)
    for k in ("lat_min", "lon_min", "galt_m"):
        x = f[k]
        chg[1:] |= (x[1:] != x[:-1]) & np.isfinite(x[1:])
    return np.flatnonzero(chg & f["moving"])


def fix_times(f, ev):
    """Time of validity (s, archive clock) of each fresh fix.

    1. The receiver produces fixes on a uniform 4 Hz clock, but they appear in the 20 Hz record with
       +-0.07 s jitter. Within each continuous run the fix number n is counted from rounded arrival
       intervals, a period T is fitted, and arrival-minus-T*n offsets are smoothed with a 41-fix running
       median.
    2. A fix that arrives late looks like a gap followed by a short interval. After any apparent 2-8 period
       gap the number of elapsed periods is re-counted from the receiver's own data, horizontal displacement
       / (GPS_SPEED x 0.25 s); if fewer periods elapsed, the fix is re-timed. Uses GPS words only.
    """
    t = ev / C.HZ
    run = np.cumsum(np.r_[True, np.diff(t) > 2.0])
    tf = np.full(len(t), np.nan)
    for r in np.unique(run):
        m = run == r
        if m.sum() < 20:
            continue
        tt = t[m]
        nn = np.r_[0, np.cumsum(np.round(np.diff(tt) / C.GPS_PERIOD))]
        T = np.polyfit(nn, tt, 1)[0]
        off = pd.Series(tt - T * nn).rolling(41, center=True, min_periods=5).median().to_numpy()
        tf[m] = T * nn + off
    gs = f["gspd"][ev] / C.KT_PER_FTS
    lat = np.radians(f["lat"][ev])
    RM, RN = radii(lat)
    for j in range(1, len(tf)):
        if not (np.isfinite(tf[j]) and np.isfinite(tf[j - 1])):
            continue
        m = int(round((tf[j] - tf[j - 1]) / C.GPS_PERIOD))
        sp = 0.5 * (gs[j] + gs[j - 1])
        if m < 2 or m > 8 or not sp > 250:
            continue
        dh = np.hypot((lat[j] - lat[j - 1]) * RM[j],
                      np.radians(f["lon"][ev[j]] - f["lon"][ev[j - 1]]) * RN[j] * np.cos(lat[j]))
        mr = max(1, int(round(dh / (sp * C.GPS_PERIOD))))
        if mr < m:
            tf[j] = tf[j - 1] + mr * C.GPS_PERIOD
    return tf


# ---------------------------------------------------------------- geodesy

def gps_ned(f, i, i0):
    """GPS position of samples i relative to samples i0 (element-wise), local NED at each i0 (ft).
    Always difference against a nearby reference: a sortie-wide reference latitude would distort east
    increments by ~2 % over the latitude span of a sortie."""
    lat0 = np.radians(f["lat"][i0]); RM, RN = radii(lat0)
    return np.stack([np.radians(f["lat"][i] - f["lat"][i0]) * RM,
                     np.radians(f["lon"][i] - f["lon"][i0]) * RN * np.cos(lat0),
                     -(f["galt"][i] - f["galt"][i0])], -1)
