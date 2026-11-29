# Results summary

All numbers come from `python run_analysis.py all`; tables are in `results/tables`, figures in `results/figures`.
There is no truth reference: every GPS-vs-EGI or GPS-vs-INS number measures **consistency, not absolute
navigation accuracy**. A "missed update" means only that no new GPS word appears in the DAS record. The
receiver's lock or validity state was not recorded, so loss of lock is not established. The DAS INS uses separate
sensors but GPS/EGI initialization and EGI-based calibration, so it is not statistically independent of the EGI
or of EGI dead reckoning. "Antenna elevation" is the elevation of the aircraft body-up axis: a geometric proxy for
an assumed dorsal antenna, not a confirmed antenna installation.

## Data (t01, t02)
- **Screening.** 984 T-38 GPS/EGI files → 897 flights. Excluded: files with EGI fault frames (47 among all 984 files), duplicates (19 among all files), and 8 flights with grossly inconsistent GPS/EGI time bases.
- **Kept:** **844 sorties, 738 airborne hours, 8 tails.** Inertial analyses use the 616 sorties that also have healthy DAS accelerometers and gyros.
- **Load-factor exposure:**

| Nz ≥ | Upright | Steep bank | Inverted | Sorties |
|---|---|---|---|---|
| 3 g | 141 min | 526 min | 38 min | 699 |
| 4 g | 43 min | 73 min | 8.5 min | 457 |
| 5 g | 3.5 min | 3.7 min | 0.9 min | 188 |
| 6 g | 7 s | 4 s | 2 s | 31 |

## 1. GPS position freezes in inverted flight (fig01, fig02; t03, t04)
- **Freeze share by bank angle** (share of moving time inside a freeze, i.e. > 1 s without a fresh fix): below 0.7 % at |bank| < 90°, **5.7 %** at 90–135°, and **28 %** at 135–180°.
- **Freeze share by antenna-elevation proxy** (body-up axis): 18–32 % below −30°, 4.5–10 % at −30° to 0°, and below 0.9 % above the horizon.
- **Inverted episodes containing a freeze:** 16–20 % of episodes shorter than 5 s, 29 % at 5–10 s, **62 %** at 10–20 s and **64 %** beyond 20 s (95 % sortie-bootstrap CIs in t04; 2,860 episodes).
- **Timing:** freezes start a median 1.6 s after rolling past 90° and end a median 0.7 s after rolling upright.

## 2. Missed updates in upright high-g flight (fig03–fig05; t05–t10)
**Single missed 4 Hz updates, upright, by Nz:**

| Nz (g) | 0.5–1.5 | 2–3 | 3–4 | 4–5 | 5–6 |
|---|---|---|---|---|---|
| Missed updates | 0.045 % | 0.65 % | **6.1 %** [5.6–6.7] | **10.3 %** [9.3–11.3] | **13.5 %** |

In steep bank at the same Nz the rate stays at or below 1 %.

**Vertical vs horizontal acceleration** (t06, fig04):
- With vertical acceleration within ±0.5 g, the rate is 0.02–0.06 % up to **6 g horizontal**.
- At vertical acceleration of 1.5–2 g it is 3.6–5.8 %; at 2–3 g, 9.2–10.7 %; at 3–4.5 g, 11.8–15.0 %, at any horizontal load.
- The result is the same with calibrated 3-axis DAS acceleration (DAS-valid intervals only), EGI navigation-frame acceleration, or the Nz-only approximation (t07).

**Direction** (t09): at equal magnitude, push-overs are much less affected.

| \|Vertical acceleration\| | Pull-up | Push-over |
|---|---|---|
| 1–1.5 g | 1.07 % | 0.27 % |
| 1.5–2 g | 4.5 % | 1.2 % (n = 604) |

Upright push-overs beyond 1.5 g are rare.

**Matched pull-ups vs level turns** (t10, fig05). Exact strata of Nz × TAS × altitude × tail: 1,051 strata, 840 sorties, Mantel–Haenszel with sortie bootstrap.
- **Missed updates:** 3.66 % (pull-up) vs 0.020 % (turn), **risk ratio 184** [117–251].
- **Vertical residual > 10 ft:** risk ratio 35 [29–40].

**Detector checks** (t08):
- At vertical acceleration ≥ 1.5 g, flagged misses cover a median 2.01 fix periods of travel, and 98 % are displacement-confirmed.
- A clock-free detector (raw interval ≥ 0.45 s) shows the same trend.
- Recording jitter does not change with acceleration (SD 0.05–0.06 s).

**Latency** (t11, held-out sorties):
- GPS altitude lags the EGI by **0.225 s**.
- Horizontal position: −0.15 to −0.175 s (flat minimum; −0.175 s used).
- A first-order lag adds nothing. In pull-ups, held-out vertical error stays at 9.0 ft, against 0.22 ft at low dynamics, so no stationary delay model explains the vertical discrepancy.

## 3. DAS inertial navigation (fig06; t12–t15)
Separate DAS sensors; each window starts from GPS position and EGI velocity/attitude, and the DAS calibration is
fitted against the EGI.

**DAS sensors** (t15):
- **Scale:** Nx 0.97, Nz 0.98. Gyro scale 0.96–0.99 on most sorties, but 2.7–4.4× on a subset. Yaw is sign-reversed (yaw scale p10–p90: −1.98 to −0.92).
- **5-min bias wander:** Nx 7 mg, Nz 17 mg, gyros 0.10–0.12 °/s.
- **Steady-flight noise:** gyros 1.6–2.3 °/s (aliased vibration), against 0.11–0.15 °/s for the EGI (q, r).
- **Lever arm:** DAS **10.7 ft aft** of the EGI.

**DAS strapdown vs the next GPS fixes,** median 3-D (ft, t12):

| Horizon | 0.25 s | 0.5 s | 1 s | 2 s | 5 s | 10 s |
|---|---|---|---|---|---|---|
| Low dynamics: INS / CV-GPS / ZOH | 1.2 / 2.4 / 150 | 0.40 / 2.5 / 299 | 0.93 / 5.3 / 598 | 2.7 / 11.6 / 1194 | 15 / 35 | 65 / 92 |
| Level turn: INS / CV-GPS | 2.4 / 6.0 | 3.5 / 15 | 7.8 / 50 | 19 / 173 | 72 / 966 | 233 / 3548 |
| Pull-up: INS / CV-GPS | 4.8 / 5.4 | 8.2 / 12 | 17.6 / 42 | 35 / 158 | 76 / 836 | 171 / 2504 |
| Pull-up: \|INS − EGI-DR\| | 0.80 | 1.8 | 4.5 | 12 | 49 | 147 |

- The low-dynamics 0.25 s value is set by a period-2 alternation of about 1.2 ft between consecutive 4 Hz GPS fixes.
- EGI dead reckoning (privileged, GPS-aided) stays closer to GPS beyond about 1 s.

**Bridging real single missed updates** (t13, 0.5 s ahead):
- In pull-ups the post-gap fix is **38 ft** from the DAS-INS prediction, and 38 ft from EGI-DR, against **11 ft** for matched normal 0.5 s spans.
- The DAS-INS and EGI-DR predictions agree with each other while the post-gap GPS fix steps away. Both start from the same GPS/EGI state and the DAS is calibrated against the EGI, so this is supporting, not independent, evidence.
- For the same gaps, ZOH gives 446 ft and constant GPS velocity 69 ft.

**Uncertainty budget** (t14):
- **Dominant terms:** GPS fix noise at the shortest horizons; GPS time offset and antenna lever arm at high dynamics; accelerometer bias and Nz scale (× load factor at high g), gyro bias beyond about 2 s, and noise. The GPS-initialization terms are treated as correlated.
- **Low dynamics:** the predicted INS − GPS 68th percentile matches the observed within a factor of 1–3.
- **High dynamics:** observed INS − GPS is 3–4.5× the prediction, and observed INS − EGI-DR 3–22×. Unmodelled dynamic terms remain, e.g. EGI latency inside EGI-DR and the GPS vertical behaviour.

## 4. Kalman filters (fig07–fig10; t16–t20)
**Setup:**
- 80 sorties **enriched for GPS interruption events**: the 50 inertially screened sorties with the most natural pull-up missed updates, plus 30 random others. Split 40 train / 40 test by sortie (seed 272); 11,000 event windows. Event rates in this set are not representative of the archive.
- **Tuned on training sorties only:** q₀ = 1 ft²/s³, κ = 10, λ = 1000 ft² (R only) or 100 (Q+R).
- **R from residuals:** σ_h = 0.77 ft, σ_V0 = 0.13 ft.

**Agreement with the post-gap GPS fix, held-out sorties,** median 3-D (ft, t18):

| Event | CV | INS restart¹ | KF-std | KF-Q | KF-R | KF-QR |
|---|---|---|---|---|---|---|
| Straight-level, 1 s withheld | 5.4 | 1.0 | 2.5 | 2.4 | 2.8 | 2.5 |
| Level turn, 1 s | 48.6 | 8.3 | 8.9 | **5.6** | 12.0 | 6.5 |
| Pull-up, 1 s | 39.6 | 10.6 | 29.3 | **17.5** | 60.7 | 30.7 |
| Pull-up, 5 s | 710 | 71 | 164 | **148** | 175 | 149 |
| Natural missed update, pull-up | 68 | 40 | 47 | 64 | 72 | **43** |

¹ Privileged: restarts with GPS-aided EGI velocity and attitude at the gap start. INS from the same window-start initialization as the filters, with no GPS: 33 ft (straight-level 1 s), 106 ft (turn), 126 ft (pull-up).

**Consistency** (t19, fig10): median NIS of regular updates (χ²₃ median 2.37), by vertical acceleration band:

| Filter | < 0.3 g | ≥ 2.5 g |
|---|---|---|
| KF-std | 4.8 | 1,210 (overconfident by orders of magnitude) |
| KF-Q | 2.5 | 25 |
| KF-R | 4.2 | 54 |
| **KF-QR** | **2.2** | **6.1** (2.4–3.5 in between) |

Vertical 2σ coverage on natural pull-up misses: KF-std 2 %, KF-Q+R 68 %.

**Conclusions:**
- **Adaptive Q is the useful adaptation.** It improves both GPS agreement and consistency.
- **Adaptive R alone degrades agreement in turns and pull-ups:** it trusts drifting open-loop gyro attitude.
- Adaptive R does improve vertical consistency. Q+R is the best-calibrated filter.
- On artificial 0.5–1 s pull-up gaps, KF-QR is no better than KF-std in discrepancy (17.2 vs 12.3 ft, 30.7 vs 29.3 ft); at 2–5 s it is 5–10 % better. The sensitivity of κ and λ is in t20.
- In straight-level flight and pull-ups, no 6-state filter with gyro attitude matches the privileged INS restart. In 1 s level turns KF-Q and KF-QR do (5.6 and 6.5 vs 8.3 ft). With EGI attitude, KF-QR reaches 3.5 ft in 1 s turns.
- **Inverted freezes:** 51 test events, inconclusive.

## 5. Evidence classification
| Level | Statements |
|---|---|
| **Established** (robust to every check) | Inverted flight goes with GPS position freezes. Positive vertical acceleration goes with single missed updates in upright flight, independent of the acceleration estimate, timing reconstruction, tail, airspeed and altitude. Pull-ups have far more missed updates than matched level turns. Short DAS strapdown propagation agrees with later GPS better than ZOH or constant velocity. Adaptive Q improves GPS agreement and NIS consistency. Adaptive R alone degrades agreement |
| **Empirical association** | The direction asymmetry (firm to 1.5 g). Post-gap vertical steps in pull-ups. The period-2 alternation of consecutive 4 Hz fixes |
| **Plausible, untested** | Receiver fix-validation or dynamics limits under sustained positive vertical acceleration. Antenna sky masking when inverted |
| **Not claimed** | Absolute GPS or navigation accuracy. Loss of lock. The actual antenna installation. Statistical independence of the DAS INS from the EGI. Any result above about 5 g |

## 6. Changes relative to the earlier exploratory reports
The consolidated code reproduces the earlier component results exactly. The loader, freshness detector, fix clock, calibration, strapdown (≤ 10⁻⁶ ft) and Kalman filter were all regression-tested against the original scripts on real sorties. Differences in aggregate numbers come from four deliberate, documented corrections:
1. **The late-fix time-tag correction is now applied everywhere**; previously it was used only in the filter study.
   - The upright 1 g missed-update baseline falls from 0.32 % to 0.045 %, because most low-dynamics "misses" were late arrivals.
   - High-g rates are essentially unchanged: 3–4 g 6.4 → 6.1 %, 4–5 g 10.5 → 10.3 %.
   - The matched pull-up/turn risk ratio therefore rises from 41 to 184.
   - Freeze statistics now use reconstructed fix times. At 135–180° bank the freeze share is 33 % → 28 %; for inverted episodes > 20 s it is 78 % → 64 %.
2. **Corrupted GPS words are rejected** (minutes ≥ 60 or impossible degrees; 6 sorties, mostly four Evans recordings).
3. **8 sorties with inconsistent GPS/EGI time bases are excluded**: 852 → 844 sorties.
4. **Gyro health is screened with a self-contained DAS-vs-EGI correlation test** instead of an external label table. This changes the inertial sorties and the Kalman-filter selection slightly: KF test values moved by 0–4 ft, and every conclusion is unchanged.
