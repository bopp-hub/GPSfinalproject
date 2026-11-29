"""Paths and constants. Override paths with environment variables; nothing machine-specific is hard-coded."""
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("GPS_DATA_DIR", ROOT / "data" / "raw"))      # folder of TPS DAS .csv files
WORK_DIR = Path(os.environ.get("GPS_WORK_DIR", ROOT / "work"))              # extracted arrays, per-sortie results
RESULTS_DIR = Path(os.environ.get("GPS_RESULTS_DIR", ROOT / "results"))     # final figures and tables
N_WORKERS = int(os.environ.get("GPS_WORKERS", max(1, (os.cpu_count() or 2) // 2)))
SEED = 272

# Rates and units. Archive: every channel resampled (sample-and-hold) to 20 Hz; GPS position updates at 4 Hz.
HZ = 20.0
DT = 1.0 / HZ
GPS_PERIOD = 0.25            # s
G = 32.174                   # ft/s^2 per g
KT_PER_FTS = 0.592484        # ft/s -> kt
WGS_A, WGS_E2, OMEGA_E = 20925646.3, 6.69437999014e-3, 7.292115e-5   # ft, -, rad/s

# GPS position words lag the EGI by these amounts (held-out fits, RESULTS.md section 2; the horizontal minimum
# is flat over 0.15-0.175 s).
TAU_H = -0.175               # s, horizontal position
TAU_V = -0.225               # s, altitude
# DAS accelerometer package relative to the EGI, body FRD (ft): fixed from per-sortie lever-arm fits
# (the final per-sortie median in t15 is 10.7 ft).
LEVER_DAS_FT = np.array([-10.6, -0.67, 0.47])
R_ANT_FT = -LEVER_DAS_FT     # GPS antenna relative to DAS (antenna ASSUMED at the EGI point)
KNOWN_TAILS = ("140", "179", "189", "197", "302", "382", "403", "404")
