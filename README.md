# GPS performance in high-dynamic T-38 flight, and an adaptive GPS/INS Kalman filter

AA272 graduate course project. Using USAF Test Pilot School T-38C flight-test data, we ask how
aircraft attitude and acceleration affect GPS update continuity and consistency. We then use strapdown
propagation of the separate DAS inertial sensors, and a 6-state Kalman filter, to bridge the GPS interruptions
we find.

Main findings (numbers in [`RESULTS.md`](RESULTS.md)):
1. Recorded GPS positions **freeze in inverted flight**: multi-second holds that start a median 1.6 s after
   rolling past 90° bank and end a median 0.7 s after rolling upright.
2. In **upright** flight, single missed recorded 4 Hz updates rise with **positive vertical acceleration**
   (pull-ups), not with load factor as such. Level turns at the same g are unaffected.
3. A calibrated DAS strapdown INS agrees with the next GPS fixes better than zero-order hold or
   constant-velocity propagation over 0.25–2 s, and bridges real missed updates.
4. A 6-state Kalman filter with **load-factor-adaptive process noise (Q)** gives the best agreement on
   artificial GPS gaps. Adding **vertical-acceleration-adaptive measurement noise (R)** gives the most
   consistent uncertainty (median NIS closest to 2.37) and the best agreement after natural missed updates in
   pull-ups. **Adaptive R alone makes it worse.**

There is no independent truth reference. All navigation comparisons measure *consistency* with GPS (or with the
GPS-aided EGI), not absolute navigation accuracy. The DAS INS uses sensors separate from the EGI, but each
window is initialized from GPS position and EGI velocity/attitude, and the DAS calibration is fitted against the
EGI, so it is not statistically independent of GPS or the EGI.

## Data
- **Source:** USAF TPS DAS archive (T-38C DAS data, approved for public release; the release letter `TPS DAS Public Release (approved).pdf` is distributed with the archive and not included here).
- **Format:** one CSV per recording, all channels resampled (sample-and-hold) to **20 Hz**. GPS position words update at **4 Hz**.
- **Selection:** the pipeline uses the files whose header contains the T-38 GPS + EGI + DAS layout (`GPS_LAT_MIN`, `EGI_VN`, `NZ_NORMAL_ACCEL`, `EGI_ROLL_ANGLE`, ...): 984 files and about 121 GB.
- **The data are publishable but not included here because of their size.** Put the CSVs in one folder and point `GPS_DATA_DIR` at it.

Channels used (units as handled in `src/preprocessing.py`):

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
src/ins_analysis.py     short-horizon DAS strapdown propagation, baselines, missed-update bridging, uncertainty budget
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
python -m pytest tests            # synthetic tests, no flight data needed (a few seconds)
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
Every random choice uses a fixed seed (the train/test split and the per-sortie generators derive from `SEED`, the latter combined with the file name; event sampling in `src/filter_eval.py` uses fixed constants), so reruns are deterministic. `process` skips sorties already in `GPS_WORK_DIR/sorties`; delete
that folder to recompute them.

## Method summary
- **Screening.**
  - Keep `flight` files only: GPS/EGI present and at least 5 min airborne.
  - Drop files with EGI full-scale fault frames.
  - Drop duplicate recordings (same IRIG start and sample count).
  - Drop sorties with grossly inconsistent GPS/EGI time bases.
  - Reject corrupted GPS words (minutes ≥ 60 or impossible degrees).
  - DAS accelerometer samples are valid only if each axis is within 0.5 g of the EGI-derived body specific force. This catches whole-channel failures that decay to about −12.7 g.
  - Inertial work also requires a healthy DAS Nz and DAS gyros that correlate with the EGI.
- **GPS freshness.** A new measurement is a change of the latitude/longitude/altitude words. Held words are never re-used.
- **Fix-clock reconstruction.**
  - Fixes lie on a uniform 4 Hz clock. Their 20 Hz arrival jitter (±0.07 s) is removed with a 41-fix running-median offset.
  - After an apparent gap, the number of elapsed fix periods is taken from the receiver's own data: displacement ÷ (`GPS_SPEED` × 0.25 s). A late-arriving fix is therefore not counted as a missed update.
  - GPS altitude lags the EGI by 0.225 s. Horizontal position lags by 0.15–0.175 s (a flat minimum; 0.175 s is used). Both were fitted on training sorties and checked on held-out ones.
- **DAS calibration.** Per-sortie scale, bias, sign and lag against the GPS-aided EGI. Channels that are poorly determined, e.g. the weakly excited Ny, fall back to unit scale plus a median offset. Inertial windows always use the calibration from the *other* half of the sortie.
- **Strapdown.** Each window starts at a fresh GPS fix with GPS position and EGI velocity and attitude; afterwards only the calibrated DAS accelerometers and gyros are used. Local-level NED mechanization:
  - Rodrigues attitude update from DAS gyros;
  - earth and transport rate;
  - Somigliana gravity;
  - Coriolis term;
  - DAS-to-EGI lever arm of 10.6 ft (`config.py`, estimated from the data; the final per-sortie median in t15 is 10.7 ft).
- **Kalman filter.**
  - State [p, v] in NED. The strapdown's per-step acceleration is the control input, and attitude is propagated externally and not estimated.
  - White-acceleration Q with optional load-factor term κ. GPS position updates at fresh fixes only. Optional vertical-acceleration term λ in R. Joseph-form update.
  - Data set: 80 sorties **enriched for GPS interruption events**, namely the 50 inertially screened sorties with the most natural pull-up missed updates plus 30 random others, split 40/40 at random by sortie.
  - q₀, κ and λ are tuned on the 40 training sorties by matching median NIS to χ² medians, then evaluated on the 40 held-out sorties.

## Assumptions and limitations
- **No ground truth.** GPS and EGI are not independent (the EGI is GPS-aided), so every residual is a consistency measure. Agreement with GPS is not absolute navigation accuracy.
- **The DAS INS is not statistically independent of the EGI.** It uses separate sensors, but GPS/EGI initialization and EGI-based calibration. Its agreement with EGI dead reckoning is therefore supporting, not independent, evidence.
- **A "missed update" means only that no new GPS word appears in the DAS record.** No receiver status was recorded (satellites, lock, C/N0), so loss of lock cannot be confirmed and the cause is not identified.
- **Antenna geometry is assumed.** "Antenna elevation" and "antenna above/below the horizon" are a geometric proxy: the aircraft body-up axis, as for a dorsal antenna. The actual antenna installation was not confirmed. The antenna position is likewise assumed to be at the EGI point. Some inputs to the uncertainty budget are also assumptions (EGI attitude 0.1°, velocity 0.3 ft/s).
- **The Kalman-filter data set is enriched for GPS interruptions,** so its event mix is not representative of the archive.
- **The 6-state filter does not estimate attitude.** Open-loop gyro attitude drift limits it at high g.
- **Data coverage:** almost no data above 6 g. Inverted-flight inertial results rest on few events.
