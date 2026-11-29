# GPS performance in high-dynamic T-38 flight, and an adaptive GPS/INS Kalman filter

AA272 (Stanford) graduate course project. Using USAF Test Pilot School T-38C flight-test data, we ask how
aircraft attitude and acceleration affect GPS update continuity and consistency. We then use an independent
inertial reference and a 6-state Kalman filter to bridge the GPS interruptions we find.

Main findings (numbers in [`RESULTS.md`](RESULTS.md)):
1. Recorded GPS positions **freeze in inverted flight**: multi-second holds that start about 2 s after rolling
   inverted and end on rolling upright.
2. In **upright** flight, single missed 4 Hz updates rise with **positive vertical acceleration** (pull-ups), not
   with load factor as such. Level turns at the same g are unaffected.
3. A calibrated DAS-only strapdown INS agrees with the next GPS fixes better than zero-order hold or
   constant-velocity propagation over 0.25–2 s, and bridges real missed updates.
4. A 6-state Kalman filter with **load-factor-adaptive process noise (Q)** improves agreement with GPS and
   uncertainty consistency at high g. **Vertical-acceleration-adaptive measurement noise (R) alone makes it worse.**

There is no independent truth reference. All navigation comparisons measure *consistency* with GPS (or with the
GPS-aided EGI), not absolute accuracy.

## Data
- **Source:** USAF TPS DAS archive (T-38C DAS data, approved for public release; release letter: `TPS DAS Public Release (approved).pdf`).
- **Format:** one CSV per recording, all channels resampled (sample-and-hold) to **20 Hz**. GPS position words update at **4 Hz**.
- **Selection:** the pipeline uses the files whose header contains the T-38 GPS + EGI + DAS layout (`GPS_LAT_MIN`, `EGI_VN`, `NZ_NORMAL_ACCEL`, `EGI_ROLL_ANGLE`, ...): 984 files and about 121 GB.
- **The data are publishable but not included here because of their size.** Put the CSVs in one folder and point `GPS_DATA_DIR` at it.

Channels used (units established in the project; see `src/preprocessing.py`):

| Group | Channels |
|---|---|
| GPS | `GPS_LAT/LONG_DEG/MIN/DIRECT` (deg + arc-min, direction 1 = N/W), `GPS_ALTITUDE` (ft), `GPS_P_ALTM` (m), `GPS_SPEED` (kt, horizontal) |
| EGI | attitude (deg), body rates (deg/s), `EGI_VN/VE/VZ` (ft/s, VZ up), `EGI_ACCEL_X/Y/Z` (local-level N/W/Up specific force, ft/s²) |
| DAS | `NX/NY/NZ_*_ACCEL` (body specific force, g, NZ up), `ROLL/PITCH/YAW_RATE_*` (deg/s; yaw sign reversed, scale errors on some sorties) |
| Other | air data (`ADC_COMPUTED_AIRSPEED`, `ADC_TRUE_AIRSPEED`, `PRESS_ALT_IC`), weight-on-wheels |

## Repository
```
config.py               paths (environment variables), rates, units, validated latency and lever-arm constants
run_analysis.py         single entry point: extract | process | gps | ins | kf | all
src/preprocessing.py    loading, screening and duplicates, fault detection, GPS freshness and fix-clock reconstruction
src/navigation.py       frames, geodesy, the calibrated DAS strapdown mechanization
src/calibration.py      DAS scale/bias/sign/lag calibration vs EGI, error statistics, lever arm, nav-frame acceleration
src/gps_analysis.py     GPS epochs, freezes, missed updates vs attitude/acceleration, matched comparison, latency fits
src/ins_analysis.py     short-horizon DAS-only propagation, baselines, missed-update bridging, uncertainty budget
src/kalman_filter.py    6-state position/velocity Kalman filter (standard, adaptive Q, adaptive R)
src/filter_eval.py      event windows, train/test tuning, held-out evaluation
src/plotting.py         the ten final figures
tests/                  synthetic-data tests of the core methods
results/figures, tables final figures and compact summary tables
RESULTS.md              consolidated numerical results
```

## Installation
Python ≥ 3.11 (developed with 3.12.3, numpy 2.5, pandas 3.0, scipy 1.18, matplotlib 3.11).
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests            # synthetic tests, no flight data needed (about 1 s)
```

## Reproducing the results
```bash
export GPS_DATA_DIR=/path/to/TPS_DAS_csv_folder    # default: ./data/raw
export GPS_WORK_DIR=/path/to/scratch               # intermediate arrays/results, ~15 GB (default: ./work)
export GPS_WORKERS=16                              # parallel processes
python run_analysis.py extract    # read each raw CSV once (~35 min with 32 workers)
python run_analysis.py process    # per-sortie screening, calibration, GPS epochs, INS windows (~15 min)
python run_analysis.py gps        # GPS characterization: tables t01-t11, figures 1-5
python run_analysis.py ins        # inertial navigation: tables t12-t15, figure 6
python run_analysis.py kf         # Kalman filters (train/test): tables t16-t20, figures 7-10
```
Results go to `results/` (override with `GPS_RESULTS_DIR`). `python run_analysis.py all` runs every stage.
The train/test split and every random choice use fixed seeds, so reruns are deterministic.

## Method summary
- **Screening.**
  - Keep `flight` files only: GPS/EGI present and at least 5 min airborne.
  - Drop files with EGI full-scale fault frames.
  - Drop duplicate recordings (same IRIG start and sample count).
  - DAS accelerometer samples are valid only if each axis is within 0.5 g of the EGI-derived body specific force. This catches whole-channel failures that decay to about −12.7 g.
  - Inertial work also requires a healthy DAS Nz and DAS gyros that correlate with the EGI.
- **GPS freshness.** A new measurement is a change of the latitude/longitude/altitude words. Held words are never re-used.
- **Fix-clock reconstruction.**
  - Fixes lie on a uniform 4 Hz clock. Their 20 Hz arrival jitter (±0.07 s) is removed with a 41-fix running-median offset.
  - After an apparent gap, the number of elapsed fix periods is taken from the receiver's own data: displacement ÷ (`GPS_SPEED` × 0.25 s). A late-arriving fix is therefore not counted as a missed update.
  - Horizontal GPS position lags the EGI by 0.175 s and altitude by 0.225 s; both were fitted on training sorties and checked on held-out ones.
- **DAS calibration.** Per-sortie scale, bias, sign and lag against the EGI. Channels that are poorly determined, e.g. the weakly excited Ny, fall back to unit scale plus a median offset. Inertial windows always use the calibration from the *other* half of the sortie.
- **Strapdown.** Local-level NED mechanization:
  - Rodrigues attitude update from DAS gyros;
  - earth and transport rate;
  - Somigliana gravity;
  - Coriolis term;
  - DAS-to-EGI lever arm of 10.6 ft (estimated from the data).
- **Kalman filter.**
  - State [p, v] in NED. The strapdown's per-step acceleration is the control input, and attitude is propagated externally and not estimated.
  - White-acceleration Q with optional load-factor term κ. GPS position updates at fresh fixes only. Optional vertical-acceleration term λ in R. Joseph-form update.
  - q₀, κ and λ are tuned on 40 training sorties by matching median NIS to χ² medians, then evaluated on 40 held-out sorties.

## Assumptions and limitations
- **No ground truth.** GPS and EGI are not independent (the EGI is GPS-aided), so every residual is a consistency measure.
- **A "missed update" means only that no new GPS word appears in the DAS record.** No receiver status was recorded (satellites, lock, C/N0), so loss of lock cannot be confirmed and the cause is not identified.
- **Antenna position is assumed** to be at the EGI point. Some inputs to the uncertainty budget are also assumptions (EGI attitude 0.1°, velocity 0.3 ft/s).
- **The 6-state filter does not estimate attitude.** Open-loop gyro attitude drift limits it at high g.
- **Data coverage:** almost no data above 6 g. Inverted-flight inertial results rest on few events.
