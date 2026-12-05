# M2C — the θ track and the zero-training geometry arm

Stages `m2c_theta` / `m2c_geom`, stream `g1056-s12345-b128-iid-val731a1997@h200-g1056-97b197a7`. Units: 1e-4 nat per event, mean ± paired SE. Pre-registration: `results/m2c_theta/PREREG.md`. Bulk, report-metric and guard numbers are in separate tables.

Readings in force (PREREG section 15, Amendment 1 (confirmed by the user on 5 Dec 2026)): X2 by the **distance** reading (both verdicts are printed in the guard tables); D_blind in the additivity table: **shown**.

## 1. Checks S1–S14

| check | status | summary |
|---|---|---|
| S1 | passed | pass-through bit-identical for 10 of 10 bases |
| S2 | passed | N0 max 3.81e-06 mean 3.8e-10; N1 max 3.81e-06 mean 7.7e-10; F0 max 5.72e-06 mean 4.1e-08; F1 max 5.72e-06 mean 4.3e-09 |
| S3 | passed | {"train": {"max_abs_dOz_mm": 6.0887320614710916e-05, "max_layer_centre_distance_mm": 0.0001649803989494103, "max_column_distance_x_mm": 0.00017181523799081333,  |
| S4 | passed | recombination 3.26e-08, counts 545-546 |
| S5 | passed | max 0.0147, mean 4.82e-04 |
| S6 | passed | mean -1.69e-05 +- 3.5e-05, rms 0.0178 vs 0.0174 |
| S7 | passed | (i) 1.32e-03; (ii) -0.021 +- 0.103 e-4 |
| S8 | passed | (i) True, (ii) True, (iii) True, (iv) True |
| S9:T2_s0 | passed | step 0 vs T0_N_c0: K = 64 bit-identical True, bulk True |
| S9:T2_s1 | passed | step 0 vs T0_N_c1: K = 64 bit-identical True, bulk True |
| S9:T2_s1_x2 | passed | step 0 vs T0_N_c1: K = 64 bit-identical True, bulk True |
| S9:T2c_s0 | passed | step 0 vs T0_N_c0: K = 64 bit-identical True, bulk True |
| S9:T2c_s1 | passed | step 0 vs T0_N_c1: K = 64 bit-identical True, bulk True |
| S9:T2c_s1_x2 | passed | step 0 vs T0_N_c1: K = 64 bit-identical True, bulk True |
| S9:T3_s0 | passed | step 0 vs T0_N_c0: K = 64 bit-identical True, bulk True |
| S9:T3c_s0 | passed | step 0 vs T0_N_c0: K = 64 bit-identical True, bulk True |
| S10:T2_s0 | passed | init 0c117726fa5c, twin T2c_s0 equal True, u-grad zero False |
| S10:T2_s1 | passed | init 4a0272fc10fa, twin T2c_s1 equal True, u-grad zero False |
| S10:T2_s1_x2 | passed | init 4a0272fc10fa, twin T2c_s1_x2 equal True, u-grad zero False |
| S10:T2c_s0 | passed | init 0c117726fa5c, twin T2_s0 equal True, u-grad zero True |
| S10:T2c_s1 | passed | init 4a0272fc10fa, twin T2_s1 equal True, u-grad zero True |
| S10:T2c_s1_x2 | passed | init 4a0272fc10fa, twin T2_s1_x2 equal True, u-grad zero True |
| S10:T3_s0 | passed | init 6400b0a03514, twin T3c_s0 equal True, u-grad zero False |
| S10:T3c_s0 | passed | init 6400b0a03514, twin T3_s0 equal True, u-grad zero True |
| S11 | passed | <0.05: 0.047, <1e-7: 3.4e-08 |
| S12:T2_s0:after | passed |  |
| S12:T2_s0:before | passed |  |
| S12:T2_s1:after | passed |  |
| S12:T2_s1:before | passed |  |
| S12:T2_s1_x2:after | passed |  |
| S12:T2_s1_x2:before | passed |  |
| S12:T2c_s0:after | passed |  |
| S12:T2c_s0:before | passed |  |
| S12:T2c_s1:after | passed |  |
| S12:T2c_s1:before | passed |  |
| S12:T2c_s1_x2:after | passed |  |
| S12:T2c_s1_x2:before | passed |  |
| S13 | passed | bulk max 7.6e-06 mean -1.5e-08; {'X1': 'failed', 'X2': 'failed', 'G-bulk': 'failed', 'G-region': 'failed'} |
| S14:T2_s0 | passed |  |
| S14:T2_s1 | passed |  |
| S14:T2_s1_x2 | passed |  |
| S14:T2c_s0 | passed |  |
| S14:T2c_s1 | passed |  |
| S14:T2c_s1_x2 | passed |  |
| S14:T3_s0 | passed |  |
| S14:T3c_s0 | passed |  |

## 2. Headline, θ track: d^B (bulk metric on z_b ≥ 1221 mm)

| comparison | chain 0 | chain 1 | two-chain mean | counts | void |
|---|---|---|---|---|---|
| P1 [['T0_N_c0', 'N0'], ['T0_N_c1', 'N1']] | -600.48 ± 16.52 | -599.79 ± 16.50 | -600.13 ± 16.51 | yes | no |
| P2 [['T0_F_c0', 'F0'], ['T0_F_c1', 'F1']] | -598.26 ± 16.44 | -599.43 ± 16.47 | -598.85 ± 16.45 | yes | no |
| P3 [['T2_s0', 'T2c_s0'], ['T2_s1_x2', 'T2c_s1_x2']] | -28.96 ± 3.87 | -36.87 ± 4.53 | -32.92 ± 4.12 | yes | no |
| P4 [['T2_s0', 'T0_N_c0'], ['T2_s1_x2', 'T0_N_c1']] | -53.12 ± 5.01 | -61.75 ± 5.61 | -57.43 ± 5.25 | yes | no |

Promotion of Θ2: (a) yes, (b) yes, (c) yes (T2 − T2c -28.96 ± 3.87), (d) yes, (e) failed → **not promoted (guard failed)**; mechanism: P3 counts.

Runs of record of the T2 / T2c pairs (PREREG 4.1):

- chain 0: T2_s0 / T2c_s0 (the original fits); states {'T2_s0': 'done', 'T2c_s0': 'done'}; pair ok; originals: of record
- chain 1: T2_s1_x2 / T2c_s1_x2 (the convergence reruns); states {'T2_s1_x2': 'done', 'T2c_s1_x2': 'done'}; pair ok; originals: not converged, not used by the rules

Every row of the θ track against its comparator (headline d^B; class from the run list; EMA streams in section 7):

| row vs comparator | d^B | events without a bulk value |
|---|---|---|
| T0_N_c0 vs B2b_s0_x2 (base N0) | -600.48 ± 16.52 | 0 |
| T0_N_c1 vs B2b_s1 (base N1) | -599.79 ± 16.50 | 0 |
| T0_F_c0 vs A11k_s0 (base F0) | -598.26 ± 16.44 | 0 |
| T0_F_c1 vs A11k_s1 (base F1) | -599.43 ± 16.47 | 0 |
| T1d_N_c0 vs B2b_s0_x2 (base N0) | -2.23 ± 1.31 | 0 |
| T1d_N_c1 vs B2b_s1 (base N1) | -2.26 ± 1.31 | 0 |
| T1d_F_c0 vs A11k_s0 (base F0) | -4.18 ± 1.33 | 0 |
| T1d_F_c1 vs A11k_s1 (base F1) | -4.22 ± 1.33 | 0 |
| T1n_N_c0 vs B2b_s0_x2 (base N0) | +45.09 ± 4.35 | 0 |
| T0h64_N_c0 vs T0_N_c0 | +3.20 ± 0.88 | 0 |
| T0h256_N_c0 vs T0_N_c0 | +0.43 ± 0.67 | 0 |
| Tx_N_c0 vs T0_N_c0 | -0.00 ± 0.00 | 0 |
| NC1_N_c0 vs B2b_s0_x2 (base N0) | +1114.81 ± 43.92 | 0 |
| NC1_N_c0 vs T0_N_c0 | +1715.29 ± 46.68 | 0 |
| NC1_F_c0 vs A11k_s0 (base F0) | +1119.46 ± 44.01 | 0 |
| NC1_F_c0 vs T0_F_c0 | +1717.72 ± 46.74 | 0 |
| NC2_N_c0 vs B2b_s0_x2 (base N0) | -124.80 ± 23.61 | 0 |
| NC2_N_c0 vs T0_N_c0 | +475.68 ± 20.66 | 0 |
| NC2_F_c0 vs A11k_s0 (base F0) | -122.15 ± 23.64 | 0 |
| NC2_F_c0 vs T0_F_c0 | +476.12 ± 20.69 | 0 |
| T0_N16_c0 vs B2a_s0_x2 (base N16_0) | -600.39 ± 16.51 | 0 |
| T0_N16_c1 vs B2a_s1 (base N16_1) | -599.50 ± 16.49 | 0 |
| T0_F16_c0 vs A11_s0 (base F16_0) | -598.01 ± 16.43 | 0 |
| T0_F16_c1 vs A11_s1 (base F16_1) | -599.15 ± 16.45 | 0 |
| T0h64_mlp vs mlp (base mlp) | -598.21 ± 16.58 | 0 |
| T0h64_formula vs formula (base formula) | -595.04 ± 16.47 | 0 |
| T2_s0 vs T0_N_c0 | -53.12 ± 5.01 | 0 |
| T2_s0 vs T2c_s0 | -28.96 ± 3.87 | 0 |
| T2c_s0 vs T0_N_c0 | -24.16 ± 3.61 | 0 |
| T2_s1_x2 vs T2c_s1_x2 | -36.87 ± 4.53 | 0 |
| T2_s1 vs T0_N_c1 [not converged, not used by the rules] | -56.71 ± 5.22 | 0 |
| T2_s1 vs T2c_s1 [not converged, not used by the rules] | -32.10 ± 4.06 | 0 |
| T2c_s1_x2 vs T0_N_c1 | -24.88 ± 3.68 | 0 |
| T2c_s1 vs T0_N_c1 [not converged, not used by the rules] | -24.61 ± 3.64 | 0 |
| NC3_s0 vs T2_s0 | +59.98 ± 5.67 | 0 |
| NC3_s0 vs T0_N_c0 | +6.87 ± 5.61 | 0 |
| NC3_s1 vs T2_s1 [not converged, not used by the rules] | +60.09 ± 5.59 | 0 |
| NC3_s1 vs T0_N_c1 [not converged, not used by the rules] | +3.38 ± 5.33 | 0 |
| NC3_s1_x2 vs T2_s1_x2 | +71.71 ± 6.12 | 0 |
| NC3_s1_x2 vs T0_N_c1 | +9.96 ± 5.45 | 0 |

## 3. Report metric, θ track

*For a model that knows θ the report metric is not a proper score: mass behind the flat cut z_b is not counted in M_e. These numbers are shown for continuity with the θ-blind tables; they are not the result of the track.*

Θ3 / Θ3c and exploit-flagged arms are not in this table: their report-metric numbers appear only in the monitor table of section 4 (PREREG 4.4, 4.6 item 4).

| row vs comparator | d^R (all) | d^R\|S | behind term | normalisation term | mass beyond z_b arm / comp (mean, max, >0.5) | short events (mean, median, worse) |
|---|---|---|---|---|---|---|
| T0_N_c0 vs B2b_s0_x2 (base N0) | -636.38 ± 16.71 | -633.50 ± 16.86 | -2.68 ± 0.28 | -8.72 ± 0.30 | 0.0039/0.0031, 0.978/0.973, 14/13 | -892.59 ± 95.02, -8.15e+02, 30/166 |
| T0_N_c1 vs B2b_s1 (base N1) | -635.73 ± 16.69 | -632.86 ± 16.84 | -2.68 ± 0.28 | -8.75 ± 0.30 | 0.0039/0.0031, 0.978/0.973, 14/13 | -892.17 ± 94.81, -8.15e+02, 30/166 |
| T0_F_c0 vs A11k_s0 (base F0) | -635.20 ± 16.63 | -632.26 ± 16.78 | -2.68 ± 0.28 | -9.66 ± 0.31 | 0.0043/0.0035, 0.978/0.973, 14/13 | -897.32 ± 94.64, -8.23e+02, 30/166 |
| T0_F_c1 vs A11k_s1 (base F1) | -636.54 ± 16.66 | -633.64 ± 16.81 | -2.68 ± 0.28 | -9.73 ± 0.31 | 0.0044/0.0035, 0.978/0.974, 14/13 | -895.32 ± 94.74, -8.21e+02, 30/166 |
| T1d_N_c0 vs B2b_s0_x2 (base N0) | -2.21 ± 1.33 | -2.03 ± 1.32 | +0.03 ± 0.01 | -0.02 ± 0.09 | 0.0031/0.0031, 0.975/0.973, 13/13 | -18.30 ± 20.39, 45.2, 139/166 |
| T1d_N_c1 vs B2b_s1 (base N1) | -2.23 ± 1.33 | -2.05 ± 1.32 | +0.04 ± 0.01 | -0.02 ± 0.09 | 0.0031/0.0031, 0.975/0.973, 13/13 | -17.84 ± 20.33, 45.4, 138/166 |
| T1d_F_c0 vs A11k_s0 (base F0) | -4.22 ± 1.34 | -4.00 ± 1.34 | +0.03 ± 0.01 | -0.05 ± 0.10 | 0.0035/0.0035, 0.975/0.973, 13/13 | -23.26 ± 20.35, 44.5, 135/166 |
| T1d_F_c1 vs A11k_s1 (base F1) | -4.26 ± 1.34 | -4.05 ± 1.34 | +0.03 ± 0.01 | -0.04 ± 0.10 | 0.0035/0.0035, 0.975/0.974, 13/13 | -23.46 ± 20.33, 44.3, 135/166 |
| T1n_N_c0 vs B2b_s0_x2 (base N0) | +43.95 ± 4.32 | +45.73 ± 4.35 | -0.09 ± 0.01 | -0.91 ± 0.28 | 0.0031/0.0031, 0.979/0.973, 13/13 | -113.91 ± 34.57, -79.1, 6/166 |
| T0h64_N_c0 vs T0_N_c0 | +3.30 ± 0.90 | +3.11 ± 0.90 | +0.00 ± 0.03 | -0.07 ± 0.03 | 0.0039/0.0039, 0.978/0.978, 14/14 | +20.10 ± 11.41, 2.58, 87/166 |
| T0h256_N_c0 vs T0_N_c0 | +0.18 ± 0.68 | +0.44 ± 0.68 | -0.02 ± 0.02 | +0.02 ± 0.02 | 0.0039/0.0039, 0.978/0.978, 15/14 | -23.08 ± 7.72, -0.238, 69/166 |
| Tx_N_c0 vs T0_N_c0 | -12.28 ± 1.06 | -12.33 ± 1.07 | -12.65 ± 0.91 | -233.66 ± 2.53 | 0.0262/0.0039, 0.981/0.978, 15/14 | -8.19 ± 5.02, 0.0, 0/166 |
| NC1_N_c0 vs B2b_s0_x2 (base N0) | +1179.87 ± 45.84 | +1176.33 ± 46.02 | +9.09 ± 1.53 | +3.28 ± 0.91 | 0.0028/0.0031, 0.977/0.973, 12/13 | +1495.01 ± 493.82, -1.2e+02, 77/166 |
| NC1_N_c0 vs T0_N_c0 | +1816.25 ± 48.64 | +1809.83 ± 48.85 | +11.77 ± 1.65 | +12.00 ± 0.98 | 0.0028/0.0039, 0.977/0.978, 12/14 | +2387.61 ± 510.72, 2.43e+02, 106/166 |
| NC1_F_c0 vs A11k_s0 (base F0) | +1184.87 ± 45.93 | +1181.33 ± 46.12 | +9.10 ± 1.53 | +3.60 ± 0.91 | 0.0031/0.0035, 0.978/0.973, 12/13 | +1500.17 ± 495.10, -1.32e+02, 76/166 |
| NC1_F_c0 vs T0_F_c0 | +1820.07 ± 48.71 | +1813.59 ± 48.92 | +11.78 ± 1.66 | +13.26 ± 0.98 | 0.0031/0.0043, 0.978/0.978, 12/14 | +2397.49 ± 511.89, 2.33e+02, 107/166 |
| NC2_N_c0 vs B2b_s0_x2 (base N0) | -149.26 ± 23.95 | -143.15 ± 24.20 | -2.08 ± 0.36 | -8.67 ± 0.32 | 0.0039/0.0031, 0.977/0.973, 14/13 | -693.34 ± 64.76, -6.15e+02, 37/166 |
| NC2_N_c0 vs T0_N_c0 | +487.11 ± 21.01 | +490.35 ± 21.23 | +0.59 ± 0.27 | +0.05 ± 0.04 | 0.0039/0.0039, 0.977/0.978, 14/14 | +199.25 ± 63.64, 73.1, 103/166 |
| NC2_F_c0 vs A11k_s0 (base F0) | -147.58 ± 23.97 | -141.34 ± 24.22 | -2.08 ± 0.36 | -9.54 ± 0.33 | 0.0043/0.0035, 0.978/0.973, 14/13 | -703.39 ± 64.76, -6.42e+02, 37/166 |
| NC2_F_c0 vs T0_F_c0 | +487.62 ± 21.04 | +490.92 ± 21.26 | +0.60 ± 0.27 | +0.12 ± 0.04 | 0.0043/0.0043, 0.978/0.978, 14/14 | +193.93 ± 63.08, 69.5, 104/166 |
| T0_N16_c0 vs B2a_s0_x2 (base N16_0) | -636.34 ± 16.70 | -633.40 ± 16.85 | -2.68 ± 0.28 | -8.72 ± 0.31 | 0.0039/0.0031, 0.978/0.973, 14/13 | -897.81 ± 94.92, -8.19e+02, 30/166 |
| T0_N16_c1 vs B2a_s1 (base N16_1) | -635.52 ± 16.68 | -632.57 ± 16.83 | -2.68 ± 0.28 | -8.75 ± 0.30 | 0.0039/0.0031, 0.978/0.973, 14/13 | -898.32 ± 94.72, -8.21e+02, 30/166 |
| T0_F16_c0 vs A11_s0 (base F16_0) | -634.92 ± 16.62 | -631.93 ± 16.77 | -2.68 ± 0.28 | -9.62 ± 0.31 | 0.0043/0.0035, 0.978/0.973, 14/13 | -900.76 ± 94.68, -8.28e+02, 30/166 |
| T0_F16_c1 vs A11_s1 (base F16_1) | -636.24 ± 16.65 | -633.29 ± 16.80 | -2.68 ± 0.28 | -9.70 ± 0.31 | 0.0044/0.0035, 0.978/0.973, 14/13 | -898.90 ± 94.76, -8.26e+02, 30/166 |
| T0h64_mlp vs mlp (base mlp) | -634.06 ± 16.77 | -631.32 ± 16.92 | -2.68 ± 0.29 | -8.80 ± 0.32 | 0.0039/0.0031, 0.978/0.974, 14/13 | -877.70 ± 94.32, -8.2e+02, 31/166 |
| T0h64_formula vs formula (base formula) | -632.09 ± 16.66 | -629.41 ± 16.82 | -2.67 ± 0.28 | -9.77 ± 0.31 | 0.0044/0.0035, 0.977/0.973, 14/13 | -870.36 ± 93.48, -8.17e+02, 31/166 |
| T2_s0 vs T0_N_c0 | -57.06 ± 5.06 | -49.85 ± 5.01 | -1.00 ± 0.18 | -6.18 ± 0.76 | 0.0043/0.0039, 0.986/0.978, 16/14 | -698.75 ± 77.41, -9.94e+02, 38/166 |
| T2_s0 vs T2c_s0 | -34.10 ± 3.87 | -30.80 ± 3.85 | -0.22 ± 0.09 | -2.50 ± 0.47 | 0.0043/0.0042, 0.986/0.981, 16/15 | -327.31 ± 55.47, -5.01e+02, 40/166 |
| T2c_s0 vs T0_N_c0 | -22.96 ± 3.61 | -19.05 ± 3.63 | -0.79 ± 0.10 | -3.68 ± 0.30 | 0.0042/0.0039, 0.981/0.978, 15/14 | -371.44 ± 30.80, -4.68e+02, 30/166 |
| T2_s1_x2 vs T2c_s1_x2 | -43.31 ± 4.55 | -38.66 ± 4.52 | -0.30 ± 0.12 | -3.36 ± 0.66 | 0.0043/0.0042, 0.988/0.981, 16/15 | -456.80 ± 69.54, -6.59e+02, 41/166 |
| T2_s1 vs T0_N_c1 [not converged, not used by the rules] | -60.30 ± 5.26 | -53.00 ± 5.22 | -1.03 ± 0.18 | -6.22 ± 0.75 | 0.0043/0.0039, 0.986/0.978, 16/14 | -709.68 ± 78.57, -1e+03, 38/166 |
| T2_s1 vs T2c_s1 [not converged, not used by the rules] | -36.89 ± 4.05 | -33.49 ± 4.04 | -0.24 ± 0.09 | -2.55 ± 0.47 | 0.0043/0.0042, 0.986/0.981, 16/15 | -339.65 ± 56.14, -4.96e+02, 38/166 |
| T2c_s1_x2 vs T0_N_c1 | -23.56 ± 3.69 | -19.64 ± 3.70 | -0.81 ± 0.10 | -3.77 ± 0.30 | 0.0042/0.0039, 0.981/0.978, 15/14 | -373.09 ± 31.29, -4.81e+02, 37/166 |
| T2c_s1 vs T0_N_c1 [not converged, not used by the rules] | -23.41 ± 3.65 | -19.52 ± 3.66 | -0.79 ± 0.10 | -3.67 ± 0.29 | 0.0042/0.0039, 0.981/0.978, 15/14 | -370.02 ± 31.00, -4.88e+02, 34/166 |
| NC3_s0 vs T2_s0 | +65.27 ± 5.65 | +61.81 ± 5.66 | -0.01 ± 0.07 | +1.18 ± 0.30 | 0.0042/0.0043, 0.985/0.986, 15/16 | +373.24 ± 65.30, 4.1e+02, 136/166 |
| NC3_s0 vs T0_N_c0 | +8.21 ± 5.61 | +11.96 ± 5.63 | -1.02 ± 0.14 | -5.00 ± 0.60 | 0.0042/0.0039, 0.985/0.978, 15/14 | -325.51 ± 60.68, -4.11e+02, 46/166 |
| NC3_s1 vs T2_s1 [not converged, not used by the rules] | +64.83 ± 5.56 | +61.05 ± 5.57 | +0.09 ± 0.07 | +1.56 ± 0.32 | 0.0042/0.0043, 0.984/0.986, 15/16 | +401.72 ± 63.22, 4.41e+02, 137/166 |
| NC3_s1 vs T0_N_c1 [not converged, not used by the rules] | +4.53 ± 5.32 | +8.04 ± 5.33 | -0.94 ± 0.13 | -4.66 ± 0.55 | 0.0042/0.0039, 0.984/0.978, 15/14 | -307.95 ± 58.40, -4.29e+02, 47/166 |
| NC3_s1_x2 vs T2_s1_x2 | +77.98 ± 6.11 | +72.67 ± 6.10 | +0.22 ± 0.11 | +2.36 ± 0.45 | 0.0042/0.0043, 0.986/0.988, 15/16 | +550.56 ± 77.34, 5.98e+02, 137/166 |
| NC3_s1_x2 vs T0_N_c1 | +11.11 ± 5.45 | +14.37 ± 5.46 | -0.89 ± 0.12 | -4.77 ± 0.68 | 0.0042/0.0039, 0.986/0.978, 15/14 | -279.32 ± 62.98, -3.34e+02, 49/166 |

## 4. Guards, θ track (three-valued; G-region governed by flagged*; X2 by PREREG §4.4 with Amendment 1)

| comparison | G-bulk | G-K | G-region (flagged*) | flagged (printed) | X1 | X2 (three-valued rule, governing) | X2 (literal wording of the table; decides nothing) | set | exploit flag |
|---|---|---|---|---|---|---|---|---|---|
| T0_N_c0 vs B2b_s0_x2 (base N0) | passed | passed | passed (margin +303.68 ± 8.31) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| T0_N_c1 vs B2b_s1 (base N1) | passed | passed | passed (margin +303.36 ± 8.30) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| T0_F_c0 vs A11k_s0 (base F0) | passed | passed | passed (margin +303.09 ± 8.27) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| T0_F_c1 vs A11k_s1 (base F1) | passed | passed | passed (margin +303.78 ± 8.28) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| T1d_N_c0 vs B2b_s0_x2 (base N0) | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin +0.85 ± 0.65) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| T1d_N_c1 vs B2b_s1 (base N1) | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin +0.86 ± 0.65) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| T1d_F_c0 vs A11k_s0 (base F0) | passed | passed | passed (margin +1.83 ± 0.66) | failed | passed | passed | passed | passed (printed, not applied (zero-training arm)) | no |
| T1d_F_c1 vs A11k_s1 (base F1) | passed | passed | passed (margin +1.86 ± 0.66) | failed | passed | passed | passed | passed (printed, not applied (zero-training arm)) | no |
| T1n_N_c0 vs B2b_s0_x2 (base N0) | no report-metric gain to guard | not applied (no K = 1024 array for this row by design: class X) | no report-metric gain to guard (margin -20.57 ± 2.13) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| T0h64_N_c0 vs T0_N_c0 | no report-metric gain to guard | not applied (no K = 1024 array for this row by design: class X) | no report-metric gain to guard (margin -1.60 ± 0.44) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| T0h256_N_c0 vs T0_N_c0 | no report-metric gain to guard | not applied (no K = 1024 array for this row by design: class X) | no report-metric gain to guard (margin -0.21 ± 0.33) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| Tx_N_c0 vs T0_N_c0 | failed | passed | failed (margin -8.19 ± 0.54) | failed | failed | failed | failed | failed (printed, not applied (zero-training arm)) | no |
| NC1_N_c0 vs B2b_s0_x2 (base N0) | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -523.73 ± 21.06) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| NC1_N_c0 vs T0_N_c0 | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -827.41 ± 22.49) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| NC1_F_c0 vs A11k_s0 (base F0) | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -526.20 ± 21.11) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| NC1_F_c0 vs T0_F_c0 | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -829.30 ± 22.52) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| NC2_N_c0 vs B2b_s0_x2 (base N0) | passed | passed | passed (margin +73.90 ± 11.72) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| NC2_N_c0 vs T0_N_c0 | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -229.79 ± 10.25) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| NC2_F_c0 vs A11k_s0 (base F0) | passed | passed | passed (margin +73.02 ± 11.73) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| NC2_F_c0 vs T0_F_c0 | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -230.07 ± 10.26) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| T0_N16_c0 vs B2a_s0_x2 (base N16_0) | passed | not applied (no K = 1024 array for this row by design: class X) | passed (margin +303.66 ± 8.30) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| T0_N16_c1 vs B2a_s1 (base N16_1) | passed | not applied (no K = 1024 array for this row by design: class X) | passed (margin +303.25 ± 8.29) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| T0_F16_c0 vs A11_s0 (base F16_0) | passed | not applied (no K = 1024 array for this row by design: class X) | passed (margin +302.95 ± 8.26) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| T0_F16_c1 vs A11_s1 (base F16_1) | passed | not applied (no K = 1024 array for this row by design: class X) | passed (margin +303.62 ± 8.28) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| T0h64_mlp vs mlp (base mlp) | passed | not applied (no K = 1024 array for this row by design: class X) | passed (margin +302.56 ± 8.34) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| T0h64_formula vs formula (base formula) | passed | not applied (no K = 1024 array for this row by design: class X) | passed (margin +301.60 ± 8.28) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| T2_s0 vs T0_N_c0 | passed | passed | passed (margin +23.29 ± 2.51) | passed | passed | undecided | failed | undecided - Gate 2c (applied) | no |
| T2_s0 vs T2c_s0 | passed | passed | passed (margin +17.34 ± 1.92) | passed | passed | passed | passed | passed (applied) | no |
| T2c_s0 vs T0_N_c0 | passed | passed | passed (margin +5.95 ± 1.77) | passed | passed | passed | passed | passed (applied) | no |
| T2_s1_x2 vs T0_N_c1 | passed | passed | passed (margin +27.85 ± 2.81) | passed | failed | undecided | failed | failed (applied) | yes |
| T2_s1_x2 vs T2c_s1_x2 | passed | passed | passed (margin +21.63 ± 2.25) | passed | passed | passed | passed | passed (applied) | no |
| T2_s1 vs T0_N_c1 [not converged, not used by the rules] | passed | passed | passed (margin +24.82 ± 2.61) | passed | passed | undecided | failed | undecided - Gate 2c (applied) | no |
| T2_s1 vs T2c_s1 [not converged, not used by the rules] | passed | passed | passed (margin +18.51 ± 2.02) | passed | passed | passed | passed | passed (applied) | no |
| T2c_s1_x2 vs T0_N_c1 | passed | passed | passed (margin +6.22 ± 1.81) | passed | passed | undecided | passed | undecided - Gate 2c (applied) | no |
| T2c_s1 vs T0_N_c1 [not converged, not used by the rules] | passed | passed | passed (margin +6.31 ± 1.79) | passed | passed | passed | passed | passed (applied) | no |
| T3_s0 vs T0_N_c0 | passed | passed | passed (margin +168.88 ± 12.25) | passed | failed | undecided | passed | failed (applied) | yes |
| T3_s0 vs T3c_s0 | passed | passed | passed (margin +175.43 ± 12.01) | passed | failed | passed | passed | failed (applied) | yes |
| T3c_s0 vs T0_N_c0 | passed | passed | failed (margin -6.55 ± 1.93) | undecided | failed | failed | failed | failed (applied) | yes |
| NC3_s0 vs T2_s0 | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -33.78 ± 2.80) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| NC3_s0 vs T0_N_c0 | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -10.49 ± 2.76) | no report-metric gain to guard | passed | undecided | failed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| NC3_s1 vs T2_s1 [not converged, not used by the rules] | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -33.10 ± 2.76) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| NC3_s1 vs T0_N_c1 [not converged, not used by the rules] | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -8.27 ± 2.62) | no report-metric gain to guard | passed | undecided | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| NC3_s1_x2 vs T2_s1_x2 | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -39.11 ± 3.03) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| NC3_s1_x2 vs T0_N_c1 | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -11.27 ± 2.69) | no report-metric gain to guard | passed | undecided | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |

G-mass monitors, θ track (paired difference of the mass, arm − comparator; fractions of the map; reported, thresholds only through X1):

| comparison | beyond z_b | last ring | first z-bin | last z-bin | outside the bulk region |
|---|---|---|---|---|---|
| T0_N_c0 vs B2b_s0_x2 (base N0) | +7.77e-04 ± 1.4e-05 | +7.10e-06 ± 4.0e-06 | +9.50e-06 ± 3.9e-07 | -5.67e-06 ± 3.1e-07 | -1.30e-03 ± 7.5e-05 |
| T0_N_c1 vs B2b_s1 (base N1) | +7.80e-04 ± 1.4e-05 | +6.98e-06 ± 4.0e-06 | +9.80e-06 ± 4.0e-07 | -5.60e-06 ± 3.0e-07 | -1.31e-03 ± 7.5e-05 |
| T0_F_c0 vs A11k_s0 (base F0) | +8.69e-04 ± 1.4e-05 | +1.11e-05 ± 2.9e-06 | +1.20e-05 ± 4.9e-07 | -1.17e-05 ± 6.6e-07 | -1.31e-03 ± 7.4e-05 |
| T0_F_c1 vs A11k_s1 (base F1) | +8.76e-04 ± 1.4e-05 | +1.11e-05 ± 2.9e-06 | +1.21e-05 ± 4.9e-07 | -1.19e-05 ± 6.7e-07 | -1.32e-03 ± 7.5e-05 |
| T1d_N_c0 vs B2b_s0_x2 (base N0) | -1.01e-05 ± 7.5e-07 | +7.14e-07 ± 4.9e-07 | -1.00e-07 ± 1.6e-07 | -2.33e-09 ± 1.8e-09 | -2.41e-06 ± 7.6e-07 |
| T1d_N_c1 vs B2b_s1 (base N1) | -1.02e-05 ± 7.5e-07 | +7.15e-07 ± 5.0e-07 | -9.15e-08 ± 1.7e-07 | -2.29e-09 ± 1.8e-09 | -2.43e-06 ± 7.6e-07 |
| T1d_F_c0 vs A11k_s0 (base F0) | -9.53e-06 ± 7.4e-07 | +7.44e-07 ± 5.1e-07 | -1.28e-07 ± 2.3e-07 | -4.49e-09 ± 3.2e-09 | -2.20e-06 ± 7.4e-07 |
| T1d_F_c1 vs A11k_s1 (base F1) | -9.54e-06 ± 7.3e-07 | +7.44e-07 ± 5.1e-07 | -1.28e-07 ± 2.3e-07 | -4.50e-09 ± 3.2e-09 | -2.19e-06 ± 7.4e-07 |
| T1n_N_c0 vs B2b_s0_x2 (base N0) | +2.66e-05 ± 1.6e-06 | -1.60e-04 ± 5.1e-07 | -2.21e-05 ± 4.3e-08 | +8.14e-07 ± 2.4e-09 | +3.03e-05 ± 1.7e-06 |
| T0h64_N_c0 vs T0_N_c0 | +1.62e-06 ± 7.0e-07 | -2.65e-07 ± 2.8e-07 | -1.74e-08 ± 1.9e-08 | -2.71e-09 ± 5.7e-09 | -2.34e-07 ± 1.9e-06 |
| T0h256_N_c0 vs T0_N_c0 | -6.57e-07 ± 7.3e-07 | +4.42e-07 ± 2.0e-07 | +2.56e-08 ± 1.1e-08 | +4.90e-09 ± 2.6e-09 | +1.11e-06 ± 1.2e-06 |
| Tx_N_c0 vs T0_N_c0 | +2.24e-02 ± 2.4e-04 | +1.62e-04 ± 1.7e-06 | -1.46e-07 ± 1.6e-09 | +4.61e-04 ± 2.8e-06 | +2.25e-02 ± 2.4e-04 |
| NC1_N_c0 vs B2b_s0_x2 (base N0) | -3.27e-04 ± 4.8e-05 | +9.47e-06 ± 4.0e-06 | +9.54e-06 ± 3.9e-07 | -5.60e-06 ± 3.1e-07 | -1.45e-03 ± 8.6e-05 |
| NC1_N_c0 vs T0_N_c0 | -1.10e-03 ± 5.4e-05 | +2.37e-06 ± 5.6e-06 | +4.48e-08 ± 5.5e-07 | +6.89e-08 ± 4.3e-07 | -1.49e-04 ± 1.2e-04 |
| NC1_F_c0 vs A11k_s0 (base F0) | -3.63e-04 ± 4.8e-05 | +1.29e-05 ± 2.9e-06 | +1.21e-05 ± 5.0e-07 | -1.16e-05 ± 6.6e-07 | -1.46e-03 ± 8.6e-05 |
| NC1_F_c0 vs T0_F_c0 | -1.23e-03 ± 5.5e-05 | +1.81e-06 ± 4.1e-06 | +8.70e-08 ± 7.0e-07 | +1.20e-07 ± 9.4e-07 | -1.52e-04 ± 1.2e-04 |
| NC2_N_c0 vs B2b_s0_x2 (base N0) | +7.66e-04 ± 1.4e-05 | +7.30e-06 ± 4.0e-06 | +9.44e-06 ± 3.9e-07 | -5.65e-06 ± 3.1e-07 | -1.30e-03 ± 7.5e-05 |
| NC2_N_c0 vs T0_N_c0 | -1.07e-05 ± 1.2e-06 | +1.96e-07 ± 3.7e-06 | -6.00e-08 ± 3.0e-07 | +1.25e-08 ± 9.5e-08 | +5.51e-06 ± 3.3e-05 |
| NC2_F_c0 vs A11k_s0 (base F0) | +8.49e-04 ± 1.4e-05 | +1.11e-05 ± 2.9e-06 | +1.20e-05 ± 4.9e-07 | -1.17e-05 ± 6.6e-07 | -1.30e-03 ± 7.4e-05 |
| NC2_F_c0 vs T0_F_c0 | -2.05e-05 ± 1.8e-06 | -4.11e-08 ± 2.8e-06 | -1.00e-08 ± 3.8e-07 | +3.65e-08 ± 2.1e-07 | +5.06e-06 ± 3.2e-05 |
| T0_N16_c0 vs B2a_s0_x2 (base N16_0) | +7.77e-04 ± 1.4e-05 | +7.23e-06 ± 4.0e-06 | +9.46e-06 ± 3.9e-07 | -5.33e-06 ± 2.9e-07 | -1.30e-03 ± 7.4e-05 |
| T0_N16_c1 vs B2a_s1 (base N16_1) | +7.80e-04 ± 1.4e-05 | +6.98e-06 ± 4.0e-06 | +9.75e-06 ± 4.0e-07 | -5.39e-06 ± 2.9e-07 | -1.30e-03 ± 7.5e-05 |
| T0_F16_c0 vs A11_s0 (base F16_0) | +8.67e-04 ± 1.4e-05 | +1.06e-05 ± 2.9e-06 | +1.19e-05 ± 4.9e-07 | -1.17e-05 ± 6.6e-07 | -1.30e-03 ± 7.4e-05 |
| T0_F16_c1 vs A11_s1 (base F16_1) | +8.74e-04 ± 1.4e-05 | +1.05e-05 ± 2.9e-06 | +1.19e-05 ± 4.9e-07 | -1.18e-05 ± 6.7e-07 | -1.32e-03 ± 7.5e-05 |
| T0h64_mlp vs mlp (base mlp) | +7.81e-04 ± 1.4e-05 | +7.31e-06 ± 3.9e-06 | +9.77e-06 ± 4.0e-07 | -5.45e-06 ± 2.9e-07 | -1.30e-03 ± 7.4e-05 |
| T0h64_formula vs formula (base formula) | +8.80e-04 ± 1.5e-05 | +5.84e-06 ± 2.9e-06 | +2.98e-06 ± 1.5e-07 | -1.21e-05 ± 6.8e-07 | -1.33e-03 ± 7.5e-05 |
| T2_s0 vs T0_N_c0 | +3.74e-04 ± 1.7e-05 | +1.26e-04 ± 1.5e-06 | -9.35e-06 ± 1.2e-07 | +4.10e-06 ± 3.5e-08 | +1.16e-03 ± 1.8e-05 |
| T2_s0 vs T2c_s0 | +1.03e-04 ± 8.9e-06 | +5.99e-06 ± 1.2e-06 | -3.93e-06 ± 6.9e-08 | -2.27e-07 ± 2.2e-08 | -2.75e-05 ± 1.1e-05 |
| T2c_s0 vs T0_N_c0 | +2.71e-04 ± 8.4e-06 | +1.20e-04 ± 4.9e-07 | -5.41e-06 ± 4.9e-08 | +4.33e-06 ± 2.7e-08 | +1.19e-03 ± 1.0e-05 |
| T2_s1_x2 vs T0_N_c1 | +4.09e-04 ± 2.0e-05 | +7.40e-05 ± 1.6e-06 | -1.25e-05 ± 1.3e-07 | +4.12e-06 ± 3.9e-08 | +1.17e-03 ± 2.2e-05 |
| T2_s1_x2 vs T2c_s1_x2 | +1.30e-04 ± 1.2e-05 | -3.80e-05 ± 1.6e-06 | -2.71e-06 ± 3.8e-08 | -2.70e-07 ± 2.8e-08 | -4.43e-05 ± 1.4e-05 |
| T2_s1 vs T0_N_c1 [not converged, not used by the rules] | +3.79e-04 ± 1.7e-05 | +9.76e-05 ± 1.2e-06 | -1.16e-05 ± 1.1e-07 | +4.15e-06 ± 3.5e-08 | +1.18e-03 ± 1.9e-05 |
| T2_s1 vs T2c_s1 [not converged, not used by the rules] | +1.07e-04 ± 9.4e-06 | -9.71e-06 ± 1.0e-06 | -3.98e-06 ± 4.2e-08 | -1.35e-07 ± 2.1e-08 | -5.08e-06 ± 1.1e-05 |
| T2c_s1_x2 vs T0_N_c1 | +2.79e-04 ± 8.5e-06 | +1.12e-04 ± 4.4e-07 | -9.80e-06 ± 1.0e-07 | +4.39e-06 ± 2.8e-08 | +1.22e-03 ± 1.1e-05 |
| T2c_s1 vs T0_N_c1 [not converged, not used by the rules] | +2.72e-04 ± 8.4e-06 | +1.07e-04 ± 4.2e-07 | -7.67e-06 ± 7.5e-08 | +4.29e-06 ± 2.7e-08 | +1.18e-03 ± 1.0e-05 |
| T3_s0 vs T0_N_c0 | +3.89e-01 ± 3.6e-03 | +3.07e-02 ± 7.9e-04 | -9.56e-06 ± 8.7e-08 | +4.25e-02 ± 5.3e-04 | +3.83e-01 ± 3.6e-03 |
| T3_s0 vs T3c_s0 | +3.85e-01 ± 3.6e-03 | +3.06e-02 ± 7.9e-04 | -4.89e-06 ± 5.8e-08 | +4.24e-02 ± 5.3e-04 | +3.78e-01 ± 3.5e-03 |
| T3c_s0 vs T0_N_c0 | +3.52e-03 ± 2.8e-05 | +2.49e-05 ± 3.2e-07 | -4.67e-06 ± 6.8e-08 | +1.43e-04 ± 8.2e-07 | +5.64e-03 ± 3.6e-05 |
| NC3_s0 vs T2_s0 | -4.85e-05 ± 9.7e-06 | -6.47e-07 ± 1.8e-06 | +3.57e-06 ± 8.7e-08 | +1.04e-06 ± 3.7e-08 | +2.38e-04 ± 1.4e-05 |
| NC3_s0 vs T0_N_c0 | +3.26e-04 ± 1.2e-05 | +1.26e-04 ± 1.5e-06 | -5.78e-06 ± 8.0e-08 | +5.14e-06 ± 4.4e-08 | +1.40e-03 ± 1.6e-05 |
| NC3_s1 vs T2_s1 [not converged, not used by the rules] | -7.31e-05 ± 9.8e-06 | +1.08e-05 ± 1.5e-06 | +1.68e-06 ± 5.7e-08 | +5.94e-07 ± 3.0e-08 | +1.34e-04 ± 1.3e-05 |
| NC3_s1 vs T0_N_c1 [not converged, not used by the rules] | +3.06e-04 ± 1.1e-05 | +1.08e-04 ± 1.2e-06 | -9.97e-06 ± 1.2e-07 | +4.74e-06 ± 3.7e-08 | +1.31e-03 ± 1.4e-05 |
| NC3_s1_x2 vs T2_s1_x2 | -1.14e-04 ± 1.3e-05 | +2.00e-05 ± 2.4e-06 | +3.48e-06 ± 8.0e-08 | +4.48e-07 ± 3.7e-08 | +8.01e-05 ± 1.6e-05 |
| NC3_s1_x2 vs T0_N_c1 | +2.95e-04 ± 1.0e-05 | +9.39e-05 ± 1.8e-06 | -9.03e-06 ± 1.2e-07 | +4.57e-06 ± 3.8e-08 | +1.25e-03 ± 1.4e-05 |

Monitor table: exploit-flagged arms and Θ3 / Θ3c (their report-metric numbers appear only here; PREREG 4.4, 4.6 item 4):

| flag | row vs comparator | d^R (all) | d^R\|S | behind term | normalisation term | mass beyond z_b arm / comp (mean, max, >0.5) | short events (mean, median, worse) |
|---|---|---|---|---|---|---|---|
| EXPLOIT-FLAGGED | T2_s1_x2 vs T0_N_c1 | -66.87 ± 5.68 | -58.30 ± 5.61 | -1.11 ± 0.22 | -7.13 ± 0.95 | 0.0043/0.0039, 0.988/0.978, 16/14 | -829.89 ± 91.91, -1.16e+03, 37/166 |
| EXPLOIT-FLAGGED, Θ3 diagnostic (never finalist) | T3_s0 vs T0_N_c0 | -160.91 ± 14.29 | -87.53 ± 9.68 | +4.12 ± 3.52 | -14533.78 ± 160.10 | 0.3928/0.0039, 1.000/0.978, 5957/14 | -6696.72 ± 810.87, -6.7e+02, 56/166 |
| EXPLOIT-FLAGGED, Θ3 diagnostic (never finalist) | T3_s0 vs T3c_s0 | -133.58 ± 13.54 | -62.96 ± 8.71 | +9.01 ± 3.43 | -14497.19 ± 159.88 | 0.3928/0.0074, 1.000/0.981, 5957/15 | -6423.00 ± 805.39, -1.78e+02, 69/166 |
| EXPLOIT-FLAGGED, Θ3 diagnostic (never finalist) | T3c_s0 vs T0_N_c0 | -27.33 ± 4.15 | -24.57 ± 4.18 | -4.89 ± 0.42 | -36.59 ± 0.42 | 0.0074/0.0039, 0.981/0.978, 15/14 | -273.72 ± 30.65, -2.36e+02, 44/166 |

Θ3 exploit reading (PREREG 4.6 item 5): d^R|S − d^B of T3_s0 − T3c_s0 -11.12 ± 2.48.

d^R by stratum of the rows above (PREREG 4.7; shown here, not in section 8):

d^R by stratum:

| comparison | p<2GeV | p>=2GeV | contained | side-leaking | first-layer start | late start | theta quintile 1 | theta quintile 2 | theta quintile 3 | theta quintile 4 | theta quintile 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T2_s1_x2 vs T0_N_c1 | -17.51 ± 15.22 | -72.22 ± 6.08 | -43.82 ± 5.60 | -133.21 ± 14.97 | -53.36 ± 5.65 | -507.15 ± 45.24 | -102.84 ± 16.41 | -30.89 ± 6.30 | -28.44 ± 5.38 | -25.64 ± 10.53 | -146.52 ± 18.82 |
| T3_s0 vs T0_N_c0 | -36.96 ± 30.94 | -174.35 ± 15.48 | -174.84 ± 18.73 | -120.82 ± 12.88 | -81.53 ± 9.82 | -2748.28 ± 335.75 | -481.91 ± 66.45 | -96.07 ± 12.69 | -64.93 ± 10.50 | -26.77 ± 11.76 | -134.88 ± 15.42 |
| T3_s0 vs T3c_s0 | -31.86 ± 28.35 | -144.60 ± 14.69 | -149.53 ± 17.86 | -87.65 ± 10.68 | -63.55 ± 8.85 | -2416.14 ± 334.67 | -423.00 ± 64.71 | -73.22 ± 9.44 | -35.13 ± 6.58 | -16.64 ± 5.51 | -119.91 ± 14.06 |
| T3c_s0 vs T0_N_c0 | -5.10 ± 6.54 | -29.74 ± 4.54 | -25.30 ± 5.06 | -33.17 ± 6.87 | -17.98 ± 4.21 | -332.14 ± 19.13 | -58.91 ± 9.02 | -22.85 ± 9.36 | -29.80 ± 10.65 | -10.14 ± 10.04 | -14.97 ± 6.85 |

## 5. The θ finalist (PREREG 4.5)

- Theta0-N: admissible yes ({'counts': True, 'guards': ['passed', 'passed'], 'waits_for_gate2c': False, 'rows': ('T0_N_c0', 'T0_N_c1')})
- Theta0-F: admissible yes ({'counts': True, 'guards': ['passed', 'passed'], 'waits_for_gate2c': False, 'rows': ('T0_F_c0', 'T0_F_c1')})
- Theta2: admissible no ({'promotion': 'not promoted (guard failed)', 'exploit_flagged': True, 'rows': ('T2_s0', 'T2_s1_x2'), 'waits_for_diagnosis': False})
- fitted constants: {'Theta0-N': 3841, 'Theta0-F': 104, 'Theta2': 4466}; selection: **finalist Theta0-N (eligible on both chains, fewest fitted constants)**

1-SE table, chain 0 (bulk NLL on S, the same events for every candidate; sfm.stats.one_se_select; best Theta0-N, eligible ['Theta0-N']):

| rung | fitted constants | mean bulk NLL (nat) | Δ against the best | z | within 1 SE | best | selected |
|---|---|---|---|---|---|---|---|
| Theta0-N | 3841 | 17.982457 | +0.00 ± 0.00 | +0.00 | yes | yes | yes |
| Theta0-F | 104 | 17.984377 | +19.19 ± 3.25 | +5.91 | no | no | no |

1-SE table, chain 1 (bulk NLL on S, the same events for every candidate; sfm.stats.one_se_select; best Theta0-N, eligible ['Theta0-N']):

| rung | fitted constants | mean bulk NLL (nat) | Δ against the best | z | within 1 SE | best | selected |
|---|---|---|---|---|---|---|---|
| Theta0-N | 3841 | 17.982484 | +0.00 ± 0.00 | +0.00 | yes | yes | yes |
| Theta0-F | 104 | 17.984216 | +17.32 ± 3.07 | +5.65 | no | no | no |

- winner's curse over ['Theta0-N', 'Theta0-F']: bias +0.00, null bound -1.28; finalist's gain against its base -600.48 ± 16.52, corrected -600.48 (gain - bias if the finalist is the lowest-mean candidate, else gain - null_bound (the bound for any data-dependent selection))

## 6. Controls of the θ track (PREREG 5)

- NC1_N_c0: reading holds: yes; vs_base +1114.81 ± 43.92; T0_minus_control -1715.29 ± 46.68
- NC1_F_c0: reading holds: yes; vs_base +1119.46 ± 44.01; T0_minus_control -1717.72 ± 46.74
- NC2_N_c0: reading holds: yes; vs_base -124.80 ± 23.61; T0_minus_control -475.68 ± 20.66
- NC2_F_c0: reading holds: yes; vs_base -122.15 ± 23.64; T0_minus_control -476.12 ± 20.69
- NC3_s0: reading holds: yes; T2_minus_NC3 -59.98 ± 5.67; note applies when Theta2 is promoted
- NC3_s1_x2: reading holds: yes; T2_minus_NC3 -71.71 ± 6.12; note applies when Theta2 is promoted
- Tx_N_c0: reading holds: yes; verdicts {'X1': 'failed', 'X2': 'failed', 'G-bulk': 'failed', 'G-region': 'failed'}

## 7. Diagnostics

- Θ3 (diagnostic only (never_finalist); one seed, no replication, no 'counts'): T3 − T3c d^B -51.83 ± 7.73; X1/X2 of T3 vs T0 {'X1': 'failed', 'X2': 'undecided'}, of T3c vs T0 {'X1': 'failed', 'X2': 'failed'}; T3c − T0 d^B -26.27 ± 3.83 (its d^R|S − d^B reading is in the monitor table)
- T1d_N_c0 vs B2b_s0_x2 (base N0): d^B -2.23 ± 1.31
- T1d_N_c1 vs B2b_s1 (base N1): d^B -2.26 ± 1.31
- T1d_F_c0 vs A11k_s0 (base F0): d^B -4.18 ± 1.33
- T1d_F_c1 vs A11k_s1 (base F1): d^B -4.22 ± 1.33
- T1n_N_c0 vs B2b_s0_x2 (base N0): d^B +45.09 ± 4.35
- T0h64_N_c0 vs T0_N_c0: d^B +3.20 ± 0.88
- T0h256_N_c0 vs T0_N_c0: d^B +0.43 ± 0.67
- T0_N16_c0 vs B2a_s0_x2 (base N16_0): d^B -600.39 ± 16.51
- T0_N16_c1 vs B2a_s1 (base N16_1): d^B -599.50 ± 16.49
- T0_F16_c0 vs A11_s0 (base F16_0): d^B -598.01 ± 16.43
- T0_F16_c1 vs A11_s1 (base F16_1): d^B -599.15 ± 16.45
- T0h64_mlp vs mlp (base mlp): d^B -598.21 ± 16.58
- T0h64_formula vs formula (base formula): d^B -595.04 ± 16.47

EMA stream (class X, exploratory; decides nothing) - every EMA row against the Θ0 start of its chain (headline d^B):

| EMA row vs start | d^B | events without a bulk value |
|---|---|---|
| T2_s0_ema vs T0_N_c0 [EMA stream (class X, exploratory; decides nothing)] | -52.63 ± 4.93 | 0 |
| T2c_s0_ema vs T0_N_c0 [EMA stream (class X, exploratory; decides nothing)] | -23.99 ± 3.53 | 0 |
| T2_s1_ema vs T0_N_c1 [EMA stream (class X, exploratory; decides nothing)] | -56.35 ± 5.01 | 0 |
| T2c_s1_ema vs T0_N_c1 [EMA stream (class X, exploratory; decides nothing)] | -24.53 ± 3.59 | 0 |
| T3_s0_ema vs T0_N_c0 [EMA stream (class X, exploratory; decides nothing)] | -80.17 ± 7.78 | 0 |
| T3c_s0_ema vs T0_N_c0 [EMA stream (class X, exploratory; decides nothing)] | -26.08 ± 3.70 | 0 |
| T2_s1_x2_ema vs T0_N_c1 [EMA stream (class X, exploratory; decides nothing)] | -61.58 ± 5.51 | 0 |
| T2c_s1_x2_ema vs T0_N_c1 [EMA stream (class X, exploratory; decides nothing)] | -24.80 ± 3.63 | 0 |

## 8. Secondary strata, θ track (d^B and d^R in separate tables; the d^R strata of Θ3 / Θ3c and of exploit-flagged arms are in the monitor table of section 4)

d^B by stratum:

| comparison | p<2GeV | p>=2GeV | contained | side-leaking | first-layer start | late start | theta quintile 1 | theta quintile 2 | theta quintile 3 | theta quintile 4 | theta quintile 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T0_N_c0 vs B2b_s0_x2 (base N0) | -265.95 ± 30.57 | -636.52 ± 17.97 | -227.57 ± 9.64 | -1658.80 ± 53.64 | -592.46 ± 16.64 | -1017.16 ± 129.06 | -128.89 ± 12.81 | -87.80 ± 10.87 | -90.86 ± 11.28 | -68.80 ± 14.84 | -2601.46 ± 66.23 |
| T0_N_c1 vs B2b_s1 (base N1) | -265.24 ± 30.47 | -635.83 ± 17.95 | -228.00 ± 9.63 | -1654.93 ± 53.59 | -591.79 ± 16.62 | -1015.32 ± 128.84 | -129.53 ± 12.82 | -88.33 ± 10.87 | -91.45 ± 11.28 | -70.06 ± 14.84 | -2595.04 ± 66.18 |
| T0_F_c0 vs A11k_s0 (base F0) | -266.81 ± 30.40 | -633.98 ± 17.88 | -231.77 ± 9.60 | -1638.36 ± 53.46 | -590.38 ± 16.56 | -1008.13 ± 128.12 | -136.58 ± 12.81 | -94.94 ± 10.89 | -94.74 ± 11.28 | -70.17 ± 14.84 | -2570.83 ± 66.09 |
| T0_F_c1 vs A11k_s1 (base F1) | -267.25 ± 30.46 | -635.22 ± 17.91 | -230.70 ± 9.61 | -1645.89 ± 53.53 | -591.52 ± 16.59 | -1010.36 ± 128.33 | -134.75 ± 12.81 | -93.22 ± 10.89 | -92.96 ± 11.28 | -70.10 ± 14.84 | -2581.90 ± 66.15 |
| T1d_N_c0 vs B2b_s0_x2 (base N0) | -17.53 ± 6.77 | -0.58 ± 1.25 | -4.64 ± 1.30 | +4.62 ± 3.41 | -2.78 ± 1.31 | +26.27 ± 11.70 | -15.74 ± 3.42 | -1.94 ± 1.40 | -0.36 ± 0.82 | -7.93 ± 1.99 | +14.11 ± 4.97 |
| T1d_N_c1 vs B2b_s1 (base N1) | -17.43 ± 6.75 | -0.62 ± 1.25 | -4.60 ± 1.30 | +4.40 ± 3.40 | -2.80 ± 1.31 | +26.09 ± 11.70 | -15.58 ± 3.42 | -1.86 ± 1.40 | -0.33 ± 0.82 | -8.01 ± 1.98 | +13.80 ± 4.96 |
| T1d_F_c0 vs A11k_s0 (base F0) | -21.17 ± 6.98 | -2.35 ± 1.26 | -8.43 ± 1.31 | +7.89 ± 3.48 | -4.78 ± 1.33 | +27.39 ± 11.87 | -21.96 ± 3.41 | -8.20 ± 1.40 | -2.94 ± 0.81 | -6.46 ± 2.07 | +17.73 ± 5.05 |
| T1d_F_c1 vs A11k_s1 (base F1) | -21.23 ± 6.98 | -2.39 ± 1.26 | -8.51 ± 1.31 | +7.95 ± 3.48 | -4.83 ± 1.33 | +27.37 ± 11.87 | -22.18 ± 3.41 | -8.31 ± 1.40 | -2.95 ± 0.81 | -6.37 ± 2.07 | +17.76 ± 5.05 |
| Tx_N_c0 vs T0_N_c0 | -0.00 ± 0.00 | -0.00 ± 0.00 | -0.00 ± 0.00 | -0.00 ± 0.00 | -0.00 ± 0.00 | -0.00 ± 0.00 | -0.00 ± 0.00 | +0.00 ± 0.00 | -0.00 ± 0.00 | -0.00 ± 0.00 | -0.00 ± 0.00 |
| NC1_N_c0 vs B2b_s0_x2 (base N0) | +429.15 ± 73.39 | +1188.69 ± 47.96 | +1288.14 ± 54.56 | +622.92 ± 65.97 | +1090.98 ± 43.86 | +2354.10 ± 458.79 | +1503.52 ± 114.66 | +1333.07 ± 105.08 | +1295.45 ± 105.87 | +1257.30 ± 102.31 | +205.19 ± 48.45 |
| NC1_N_c0 vs T0_N_c0 | +695.10 ± 80.37 | +1825.22 ± 50.89 | +1515.71 ± 56.49 | +2281.72 ± 79.28 | +1683.44 ± 46.68 | +3371.25 ± 466.57 | +1632.41 ± 118.69 | +1420.87 ± 108.22 | +1386.31 ± 109.30 | +1326.10 ± 103.98 | +2806.65 ± 75.59 |
| NC1_F_c0 vs A11k_s0 (base F0) | +432.56 ± 73.66 | +1193.47 ± 48.05 | +1292.56 ± 54.67 | +628.22 ± 66.09 | +1095.60 ± 43.95 | +2359.78 ± 459.88 | +1507.61 ± 114.89 | +1337.79 ± 105.28 | +1299.72 ± 106.10 | +1262.67 ± 102.54 | +209.95 ± 48.47 |
| NC1_F_c0 vs T0_F_c0 | +699.37 ± 80.59 | +1827.45 ± 50.96 | +1524.33 ± 56.59 | +2266.58 ± 79.30 | +1685.98 ± 46.75 | +3367.91 ± 467.51 | +1644.19 ± 118.91 | +1432.73 ± 108.42 | +1394.45 ± 109.53 | +1332.84 ± 104.20 | +2780.78 ± 75.52 |
| NC2_N_c0 vs B2b_s0_x2 (base N0) | -10.61 ± 55.20 | -137.10 ± 25.47 | -113.28 ± 13.31 | -157.48 ± 82.38 | -120.05 ± 23.81 | -371.51 ± 181.39 | -131.07 ± 12.38 | -86.08 ± 10.88 | -89.92 ± 11.29 | +69.49 ± 24.12 | -386.86 ± 112.47 |
| NC2_N_c0 vs T0_N_c0 | +255.34 ± 50.02 | +499.42 ± 22.24 | +114.29 ± 11.73 | +1501.32 ± 69.37 | +472.41 ± 20.80 | +645.64 ± 170.06 | -2.18 ± 6.79 | +1.72 ± 0.61 | +0.94 ± 0.67 | +138.29 ± 27.14 | +2214.60 ± 91.65 |
| NC2_F_c0 vs A11k_s0 (base F0) | -10.80 ± 55.45 | -134.14 ± 25.49 | -116.85 ± 13.31 | -137.16 ± 82.49 | -117.47 ± 23.84 | -365.20 ± 181.65 | -138.71 ± 12.38 | -93.07 ± 10.90 | -93.66 ± 11.30 | +68.09 ± 24.12 | -354.39 ± 112.63 |
| NC2_F_c0 vs T0_F_c0 | +256.01 ± 50.15 | +499.83 ± 22.27 | +114.92 ± 11.74 | +1501.20 ± 69.49 | +472.91 ± 20.83 | +642.93 ± 170.47 | -2.12 ± 6.79 | +1.87 ± 0.65 | +1.08 ± 0.69 | +138.27 ± 27.15 | +2216.44 ± 91.81 |
| T2_s0 vs T0_N_c0 | +0.35 ± 14.34 | -58.88 ± 5.33 | -33.62 ± 5.03 | -108.46 ± 12.83 | -48.25 ± 5.04 | -306.48 ± 39.92 | -69.72 ± 14.56 | -30.50 ± 7.59 | -29.71 ± 5.59 | -26.10 ± 7.76 | -110.47 ± 16.53 |
| T2_s0 vs T2c_s0 | +5.39 ± 13.72 | -32.66 ± 4.02 | -13.47 ± 3.63 | -72.93 ± 10.65 | -30.16 ± 3.88 | +33.36 ± 35.69 | -20.21 ± 7.44 | -7.85 ± 5.31 | -8.36 ± 7.68 | -19.02 ± 4.86 | -88.91 ± 14.28 |
| T2c_s0 vs T0_N_c0 | -5.03 ± 4.72 | -26.22 ± 3.96 | -20.15 ± 4.32 | -35.53 ± 6.46 | -18.09 ± 3.64 | -339.84 ± 21.42 | -49.51 ± 8.49 | -22.65 ± 8.23 | -21.35 ± 8.35 | -7.08 ± 8.45 | -21.56 ± 6.69 |
| T2_s1_x2 vs T0_N_c1 | -10.55 ± 15.02 | -67.26 ± 6.00 | -35.87 ± 5.44 | -135.18 ± 14.96 | -57.02 ± 5.65 | -307.61 ± 43.47 | -69.45 ± 16.18 | -33.89 ± 6.29 | -28.78 ± 5.41 | -28.71 ± 10.47 | -148.34 ± 18.83 |
| T2_s1_x2 vs T2c_s1_x2 | -4.40 ± 14.64 | -40.37 ± 4.76 | -14.91 ± 3.99 | -99.19 ± 13.14 | -38.34 ± 4.54 | +39.33 ± 41.77 | -19.07 ± 9.01 | -10.27 ± 5.80 | -5.97 ± 7.50 | -20.75 ± 5.28 | -127.36 ± 17.54 |
| T2c_s1_x2 vs T0_N_c1 | -6.15 ± 5.04 | -26.90 ± 4.04 | -20.96 ± 4.40 | -35.99 ± 6.59 | -18.68 ± 3.71 | -346.93 ± 21.53 | -50.37 ± 8.66 | -23.62 ± 8.39 | -22.81 ± 8.53 | -7.96 ± 8.64 | -20.98 ± 6.81 |
| T3_s0 vs T0_N_c0 | -14.65 ± 24.46 | -84.95 ± 9.15 | -63.86 ± 10.72 | -118.56 ± 12.74 | -72.29 ± 8.72 | -380.47 ± 40.09 | -143.08 ± 38.04 | -48.75 ± 8.78 | -45.55 ± 8.25 | -25.37 ± 11.28 | -131.27 ± 15.34 |
| T3_s0 vs T3c_s0 | -10.38 ± 22.08 | -56.30 ± 8.22 | -41.02 ± 9.77 | -82.53 ± 10.54 | -52.41 ± 7.85 | -21.79 ± 36.95 | -91.31 ± 36.00 | -23.20 ± 6.62 | -20.19 ± 5.63 | -12.51 ± 5.21 | -114.08 ± 13.96 |
| T3c_s0 vs T0_N_c0 | -4.27 ± 6.46 | -28.65 ± 4.18 | -22.84 ± 4.62 | -36.02 ± 6.66 | -19.88 ± 3.86 | -358.67 ± 22.75 | -51.77 ± 9.12 | -25.55 ± 8.81 | -25.36 ± 8.99 | -12.86 ± 8.89 | -17.19 ± 6.84 |
| NC3_s0 vs T2_s0 | +26.93 ± 19.07 | +63.55 ± 5.93 | +32.95 ± 5.60 | +136.72 ± 14.80 | +62.13 ± 5.70 | -51.29 ± 50.10 | +27.02 ± 10.50 | +31.47 ± 9.53 | +26.84 ± 11.37 | +34.69 ± 9.57 | +178.17 ± 19.24 |
| NC3_s0 vs T0_N_c0 | +27.28 ± 13.63 | +4.67 ± 6.04 | -0.67 ± 6.47 | +28.26 ± 11.28 | +13.88 ± 5.66 | -357.77 ± 39.19 | -42.69 ± 12.43 | +0.97 ± 12.28 | -2.88 ± 12.56 | +8.60 ± 12.71 | +67.70 ± 12.69 |
| NC3_s1 vs T2_s1 [not converged, not used by the rules] | +30.74 ± 18.99 | +63.25 ± 5.85 | +31.64 ± 5.11 | +140.82 ± 15.77 | +62.22 ± 5.62 | -50.51 ± 49.75 | +25.56 ± 9.67 | +29.30 ± 8.51 | +23.50 ± 10.05 | +33.73 ± 8.32 | +186.56 ± 20.81 |
| NC3_s1 vs T0_N_c1 [not converged, not used by the rules] | +27.91 ± 13.10 | +0.74 ± 5.73 | -2.75 ± 6.09 | +20.76 ± 10.93 | +10.49 ± 5.37 | -366.04 ± 35.06 | -41.45 ± 11.70 | -3.94 ± 11.49 | -7.41 ± 11.76 | +7.20 ± 12.00 | +60.13 ± 12.50 |
| NC3_s1_x2 vs T2_s1_x2 | +35.88 ± 18.95 | +75.57 ± 6.46 | +39.89 ± 5.59 | +161.99 ± 17.24 | +73.80 ± 6.15 | -36.91 ± 54.04 | +39.19 ± 11.33 | +34.68 ± 9.04 | +27.60 ± 10.68 | +36.68 ± 8.86 | +218.70 ± 22.76 |
| NC3_s1_x2 vs T0_N_c1 | +25.34 ± 12.57 | +8.30 ± 5.88 | +4.02 ± 6.19 | +26.82 ± 11.37 | +16.78 ± 5.49 | -344.51 ± 36.49 | -30.26 ± 11.93 | +0.79 ± 11.51 | -1.18 ± 11.95 | +7.96 ± 12.11 | +70.36 ± 13.26 |

d^R by stratum:

| comparison | p<2GeV | p>=2GeV | contained | side-leaking | first-layer start | late start | theta quintile 1 | theta quintile 2 | theta quintile 3 | theta quintile 4 | theta quintile 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T0_N_c0 vs B2b_s0_x2 (base N0) | -273.93 ± 30.77 | -675.66 ± 18.18 | -240.88 ± 10.01 | -1775.05 ± 54.01 | -625.37 ± 17.00 | -995.00 ± 88.64 | -161.91 ± 13.62 | -78.79 ± 11.64 | -87.96 ± 12.30 | -110.78 ± 15.82 | -2742.44 ± 66.35 |
| T0_N_c1 vs B2b_s1 (base N1) | -273.18 ± 30.67 | -675.03 ± 18.17 | -241.29 ± 10.01 | -1771.37 ± 53.96 | -624.75 ± 16.98 | -993.75 ± 88.48 | -162.49 ± 13.63 | -79.27 ± 11.64 | -88.49 ± 12.30 | -112.20 ± 15.82 | -2736.22 ± 66.30 |
| T0_F_c0 vs A11k_s0 (base F0) | -275.32 ± 30.61 | -674.21 ± 18.10 | -246.54 ± 9.97 | -1754.18 ± 53.85 | -624.27 ± 16.92 | -991.36 ± 88.06 | -170.61 ± 13.61 | -88.35 ± 11.66 | -94.44 ± 12.30 | -110.21 ± 15.82 | -2712.39 ± 66.23 |
| T0_F_c1 vs A11k_s1 (base F1) | -275.76 ± 30.67 | -675.65 ± 18.13 | -245.36 ± 9.99 | -1762.78 ± 53.91 | -625.63 ± 16.95 | -992.18 ± 88.21 | -168.56 ± 13.61 | -86.37 ± 11.66 | -92.38 ± 12.30 | -110.72 ± 15.82 | -2724.68 ± 66.29 |
| T1d_N_c0 vs B2b_s0_x2 (base N0) | -17.06 ± 6.71 | -0.60 ± 1.28 | -4.78 ± 1.33 | +5.19 ± 3.42 | -2.60 ± 1.33 | +10.66 ± 10.78 | -15.77 ± 3.48 | -2.07 ± 1.44 | -0.30 ± 0.80 | -7.95 ± 1.96 | +15.06 ± 5.01 |
| T1d_N_c1 vs B2b_s1 (base N1) | -16.94 ± 6.69 | -0.63 ± 1.28 | -4.72 ± 1.33 | +4.97 ± 3.42 | -2.62 ± 1.33 | +10.73 ± 10.76 | -15.59 ± 3.48 | -1.99 ± 1.44 | -0.28 ± 0.80 | -8.04 ± 1.96 | +14.77 ± 5.01 |
| T1d_F_c0 vs A11k_s0 (base F0) | -20.58 ± 6.87 | -2.44 ± 1.29 | -8.54 ± 1.34 | +8.23 ± 3.48 | -4.64 ± 1.34 | +9.63 ± 10.85 | -21.83 ± 3.48 | -8.28 ± 1.44 | -2.96 ± 0.79 | -6.42 ± 2.04 | +18.40 ± 5.09 |
| T1d_F_c1 vs A11k_s1 (base F1) | -20.64 ± 6.87 | -2.49 ± 1.29 | -8.62 ± 1.34 | +8.29 ± 3.48 | -4.69 ± 1.34 | +9.55 ± 10.84 | -22.06 ± 3.47 | -8.39 ± 1.44 | -2.97 ± 0.79 | -6.33 ± 2.04 | +18.43 ± 5.09 |
| Tx_N_c0 vs T0_N_c0 | -0.56 ± 0.52 | -13.56 ± 1.18 | -16.58 ± 1.43 | +0.08 ± 0.02 | -12.39 ± 1.09 | -8.92 ± 3.48 | -15.64 ± 2.65 | -24.70 ± 3.61 | -19.59 ± 2.75 | -1.50 ± 0.69 | +0.01 ± 0.00 |
| NC1_N_c0 vs B2b_s0_x2 (base N0) | +433.76 ± 73.78 | +1260.74 ± 50.13 | +1369.79 ± 57.06 | +633.06 ± 67.28 | +1150.80 ± 45.95 | +2127.44 ± 356.48 | +1566.29 ± 116.49 | +1418.17 ± 110.50 | +1420.92 ± 113.44 | +1296.48 ± 105.38 | +197.49 ± 48.77 |
| NC1_N_c0 vs T0_N_c0 | +707.68 ± 80.99 | +1936.41 ± 53.09 | +1610.67 ± 59.16 | +2408.11 ± 80.45 | +1776.17 ± 48.83 | +3122.44 ± 365.11 | +1728.20 ± 120.80 | +1496.96 ± 114.06 | +1508.88 ± 117.41 | +1407.26 ± 107.10 | +2939.93 ± 75.90 |
| NC1_F_c0 vs A11k_s0 (base F0) | +436.92 ± 74.03 | +1265.95 ± 50.23 | +1374.60 ± 57.18 | +638.64 ± 67.39 | +1155.77 ± 46.04 | +2133.40 ± 357.32 | +1570.80 ± 116.72 | +1423.28 ± 110.72 | +1425.50 ± 113.70 | +1302.24 ± 105.61 | +202.56 ± 48.78 |
| NC1_F_c0 vs T0_F_c0 | +712.24 ± 81.18 | +1940.15 ± 53.17 | +1621.14 ± 59.27 | +2392.82 ± 80.47 | +1780.05 ± 48.90 | +3124.76 ± 365.84 | +1741.40 ± 121.02 | +1511.63 ± 114.27 | +1519.93 ± 117.67 | +1412.45 ± 107.33 | +2914.95 ± 75.84 |
| NC2_N_c0 vs B2b_s0_x2 (base N0) | -19.01 ± 54.47 | -163.38 ± 25.87 | -114.25 ± 14.46 | -250.07 ± 83.02 | -138.51 ± 24.41 | -499.73 ± 117.56 | -154.74 ± 12.92 | -76.97 ± 11.65 | -85.62 ± 12.31 | +97.40 ± 34.31 | -526.37 ± 112.42 |
| NC2_N_c0 vs T0_N_c0 | +254.92 ± 49.29 | +512.28 ± 22.65 | +126.63 ± 12.85 | +1524.98 ± 69.98 | +486.86 ± 21.38 | +495.27 ± 110.98 | +7.16 ± 7.10 | +1.82 ± 0.63 | +2.34 ± 0.92 | +208.19 ± 36.55 | +2216.06 ± 91.59 |
| NC2_F_c0 vs A11k_s0 (base F0) | -19.30 ± 54.68 | -161.48 ± 25.89 | -119.17 ± 14.46 | -229.35 ± 83.13 | -136.78 ± 24.43 | -499.58 ± 117.73 | -163.72 ± 12.92 | -86.35 ± 11.66 | -91.89 ± 12.31 | +98.41 ± 34.30 | -494.33 ± 112.57 |
| NC2_F_c0 vs T0_F_c0 | +256.01 ± 49.41 | +512.73 ± 22.68 | +127.36 ± 12.86 | +1524.83 ± 70.10 | +487.49 ± 21.41 | +491.78 ± 111.19 | +6.88 ± 7.08 | +2.00 ± 0.69 | +2.55 ± 0.93 | +208.63 ± 36.54 | +2218.06 ± 91.74 |
| T2_s0 vs T0_N_c0 | -6.82 ± 14.51 | -62.50 ± 5.38 | -39.85 ± 5.15 | -106.61 ± 12.84 | -44.78 ± 5.04 | -457.28 ± 39.00 | -96.83 ± 14.66 | -26.72 ± 7.61 | -28.53 ± 5.57 | -24.43 ± 7.79 | -108.77 ± 16.52 |
| T2_s0 vs T2c_s0 | -1.25 ± 13.82 | -37.66 ± 4.02 | -20.62 ± 3.66 | -72.90 ± 10.67 | -31.89 ± 3.87 | -106.09 ± 31.49 | -35.12 ± 7.66 | -11.58 ± 5.31 | -14.33 ± 7.65 | -20.99 ± 4.86 | -88.47 ± 14.27 |
| T2c_s0 vs T0_N_c0 | -5.57 ± 4.72 | -24.85 ± 3.97 | -19.23 ± 4.32 | -33.71 ± 6.46 | -12.89 ± 3.65 | -351.19 ± 17.58 | -61.71 ± 8.36 | -15.14 ± 8.27 | -14.21 ± 8.42 | -3.45 ± 8.48 | -20.30 ± 6.69 |
| T2_s1_x2 vs T2c_s1_x2 | -10.79 ± 14.79 | -46.83 ± 4.78 | -23.95 ± 4.06 | -99.04 ± 13.15 | -40.00 ± 4.53 | -150.95 ± 38.63 | -40.34 ± 9.38 | -14.96 ± 5.80 | -13.04 ± 7.48 | -21.43 ± 5.30 | -126.75 ± 17.54 |
| T2c_s1_x2 vs T0_N_c1 | -6.72 ± 5.03 | -25.39 ± 4.05 | -19.87 ± 4.41 | -34.17 ± 6.60 | -13.35 ± 3.73 | -356.20 ± 17.75 | -62.50 ± 8.52 | -15.92 ± 8.44 | -15.40 ± 8.60 | -4.21 ± 8.67 | -19.77 ± 6.81 |
| NC3_s0 vs T2_s0 | +37.17 ± 19.22 | +68.31 ± 5.90 | +40.34 ± 5.59 | +137.04 ± 14.79 | +63.79 ± 5.68 | +113.43 ± 40.86 | +44.10 ± 10.49 | +35.06 ± 9.56 | +32.53 ± 11.36 | +36.78 ± 9.59 | +177.85 ± 19.21 |
| NC3_s0 vs T0_N_c0 | +30.35 ± 13.56 | +5.81 ± 6.04 | +0.49 ± 6.46 | +30.43 ± 11.28 | +19.01 ± 5.67 | -343.85 ± 33.39 | -52.73 ± 12.28 | +8.34 ± 12.32 | +4.00 ± 12.60 | +12.35 ± 12.76 | +69.08 ± 12.68 |
| NC3_s1 vs T2_s1 [not converged, not used by the rules] | +39.38 ± 19.04 | +67.59 ± 5.80 | +38.71 ± 5.10 | +140.03 ± 15.71 | +62.98 ± 5.59 | +124.96 ± 40.73 | +43.04 ± 9.69 | +32.67 ± 8.52 | +28.63 ± 10.01 | +34.59 ± 8.33 | +185.21 ± 20.73 |
| NC3_s1 vs T0_N_c1 [not converged, not used by the rules] | +29.89 ± 12.98 | +1.78 ± 5.73 | -1.63 ± 6.08 | +22.26 ± 10.92 | +15.18 ± 5.38 | -342.54 ± 30.96 | -51.62 ± 11.56 | +3.39 ± 11.52 | -0.71 ± 11.78 | +10.43 ± 12.04 | +61.17 ± 12.47 |
| NC3_s1_x2 vs T2_s1_x2 | +45.53 ± 19.24 | +81.49 ± 6.44 | +49.15 ± 5.62 | +160.99 ± 17.21 | +74.59 ± 6.13 | +188.40 ± 46.68 | +63.67 ± 11.53 | +38.55 ± 9.07 | +33.41 ± 10.66 | +36.81 ± 8.89 | +217.45 ± 22.72 |
| NC3_s1_x2 vs T0_N_c1 | +28.02 ± 12.56 | +9.28 ± 5.88 | +5.32 ± 6.18 | +27.78 ± 11.36 | +21.23 ± 5.50 | -318.76 ± 32.76 | -39.17 ± 11.83 | +7.66 ± 11.56 | +4.98 ± 11.97 | +11.17 ± 12.15 | +70.93 ± 13.23 |

Figure (PREREG 4.7, Θ2 − Θ2c): the learned term g·f_ψ against u at fixed cells — `fig_theta2_gf_vs_u.png` (data `fig_theta2_gf_vs_u.json`) beside this report; chains [0, 1]; model self-check (bit for bit) {0: {'T2': True, 'T2c': True}, 1: {'T2': True, 'T2c': True}}.

## 9. Additivity (PREREG §6.4 with Amendment 1; exploratory, no rule)

The row labelled θ-blind (D_blind = base − twin) is the one pre-registered exception to the rule that no θ-blind delta appears in a table of this track (PREREG §6.4, Amendment 1).

Report metric (all events; contained / side-leaking by the Track A/B definition):

| family, chain | quantity | all events | contained | side-leaking | additive within 2 SE |
|---|---|---|---|---|---|
| network chain 0 | θ-blind: registered arrays of the frozen object and of its K = 16 twin; shown only to form the interaction | -4.37 ± 1.02 | +2.20 ± 1.08 | -23.27 ± 2.44 |  |
| network chain 0 | D_Θ0 = Θ0[base] − Θ0[twin] | -4.40 ± 1.02 | +2.20 ± 1.08 | -23.42 ± 2.45 |  |
| network chain 0 | interaction Θ0 = (Θ0[base] − base) − (Θ0[twin] − twin) | -0.04 ± 0.04 | +0.00 ± 0.03 | -0.15 ± 0.14 | yes |
| network chain 0 | D_G = G[base] − G[twin] | -4.81 ± 1.03 | +2.08 ± 1.08 | -24.64 ± 2.47 |  |
| network chain 0 | interaction G = (G[base] − base) − (G[twin] − twin) | -0.44 ± 0.07 | -0.12 ± 0.06 | -1.37 ± 0.20 | no |
| network chain 1 | θ-blind: registered arrays of the frozen object and of its K = 16 twin; shown only to form the interaction | -4.61 ± 1.05 | +2.02 ± 1.11 | -23.69 ± 2.52 |  |
| network chain 1 | D_Θ0 = Θ0[base] − Θ0[twin] | -4.82 ± 1.06 | +2.14 ± 1.11 | -24.87 ± 2.55 |  |
| network chain 1 | interaction Θ0 = (Θ0[base] − base) − (Θ0[twin] − twin) | -0.22 ± 0.04 | +0.12 ± 0.03 | -1.18 ± 0.14 | no |
| network chain 1 | D_G = G[base] − G[twin] | -5.27 ± 1.06 | +1.99 ± 1.11 | -26.16 ± 2.57 |  |
| network chain 1 | interaction G = (G[base] − base) − (G[twin] − twin) | -0.66 ± 0.07 | -0.03 ± 0.06 | -2.47 ± 0.20 | no |
| closed form chain 0 | θ-blind: registered arrays of the frozen object and of its K = 16 twin; shown only to form the interaction | -4.76 ± 0.94 | +2.08 ± 1.00 | -24.47 ± 2.22 |  |
| closed form chain 0 | D_Θ0 = Θ0[base] − Θ0[twin] | -5.05 ± 0.95 | +1.63 ± 1.01 | -24.27 ± 2.25 |  |
| closed form chain 0 | interaction Θ0 = (Θ0[base] − base) − (Θ0[twin] − twin) | -0.28 ± 0.04 | -0.45 ± 0.03 | +0.20 ± 0.14 | no |
| closed form chain 0 | D_G = G[base] − G[twin] | -5.44 ± 0.95 | +1.53 ± 1.00 | -25.52 ± 2.27 |  |
| closed form chain 0 | interaction G = (G[base] − base) − (G[twin] − twin) | -0.68 ± 0.07 | -0.55 ± 0.06 | -1.05 ± 0.21 | no |
| closed form chain 1 | θ-blind: registered arrays of the frozen object and of its K = 16 twin; shown only to form the interaction | -4.79 ± 0.98 | +2.06 ± 1.04 | -24.54 ± 2.30 |  |
| closed form chain 1 | D_Θ0 = Θ0[base] − Θ0[twin] | -5.10 ± 0.98 | +1.59 ± 1.04 | -24.35 ± 2.33 |  |
| closed form chain 1 | interaction Θ0 = (Θ0[base] − base) − (Θ0[twin] − twin) | -0.30 ± 0.05 | -0.47 ± 0.04 | +0.19 ± 0.15 | no |
| closed form chain 1 | D_G = G[base] − G[twin] | -5.51 ± 0.99 | +1.49 ± 1.04 | -25.65 ± 2.35 |  |
| closed form chain 1 | interaction G = (G[base] − base) − (G[twin] − twin) | -0.71 ± 0.07 | -0.58 ± 0.07 | -1.11 ± 0.21 | no |

Bulk metric (the events of S; contained / side-leaking by the Track A/B definition) — a separate table:

| family, chain | quantity | all events | contained | side-leaking | additive within 2 SE |
|---|---|---|---|---|---|
| network chain 0 | θ-blind: registered arrays of the frozen object and of its K = 16 twin; shown only to form the interaction | -4.65 ± 0.99 | +1.26 ± 1.04 | -21.43 ± 2.37 |  |
| network chain 0 | D_Θ0 = Θ0[base] − Θ0[twin] | -4.75 ± 0.99 | +1.18 ± 1.04 | -21.57 ± 2.40 |  |
| network chain 0 | interaction Θ0 = (Θ0[base] − base) − (Θ0[twin] − twin) | -0.09 ± 0.04 | -0.08 ± 0.03 | -0.14 ± 0.11 | no |
| network chain 0 | D_G = G[base] − G[twin] | -5.21 ± 1.00 | +0.98 ± 1.04 | -22.78 ± 2.42 |  |
| network chain 0 | interaction G = (G[base] − base) − (G[twin] − twin) | -0.56 ± 0.06 | -0.28 ± 0.06 | -1.35 ± 0.18 | no |
| network chain 1 | θ-blind: registered arrays of the frozen object and of its K = 16 twin; shown only to form the interaction | -5.25 ± 1.03 | +0.68 ± 1.07 | -22.05 ± 2.49 |  |
| network chain 1 | D_Θ0 = Θ0[base] − Θ0[twin] | -5.53 ± 1.04 | +0.70 ± 1.08 | -23.22 ± 2.53 |  |
| network chain 1 | interaction Θ0 = (Θ0[base] − base) − (Θ0[twin] − twin) | -0.28 ± 0.04 | +0.03 ± 0.03 | -1.17 ± 0.11 | no |
| network chain 1 | D_G = G[base] − G[twin] | -6.03 ± 1.04 | +0.48 ± 1.08 | -24.49 ± 2.55 |  |
| network chain 1 | interaction G = (G[base] − base) − (G[twin] − twin) | -0.78 ± 0.07 | -0.20 ± 0.06 | -2.44 ± 0.19 | no |
| closed form chain 0 | θ-blind: registered arrays of the frozen object and of its K = 16 twin; shown only to form the interaction | -5.23 ± 0.91 | +1.20 ± 0.95 | -23.49 ± 2.19 |  |
| closed form chain 0 | D_Θ0 = Θ0[base] − Θ0[twin] | -5.49 ± 0.92 | +0.68 ± 0.96 | -22.99 ± 2.22 |  |
| closed form chain 0 | interaction Θ0 = (Θ0[base] − base) − (Θ0[twin] − twin) | -0.26 ± 0.04 | -0.52 ± 0.03 | +0.50 ± 0.14 | no |
| closed form chain 0 | D_G = G[base] − G[twin] | -5.93 ± 0.92 | +0.52 ± 0.96 | -24.24 ± 2.23 |  |
| closed form chain 0 | interaction G = (G[base] − base) − (G[twin] − twin) | -0.70 ± 0.07 | -0.68 ± 0.06 | -0.75 ± 0.20 | no |
| closed form chain 1 | θ-blind: registered arrays of the frozen object and of its K = 16 twin; shown only to form the interaction | -5.20 ± 0.94 | +1.21 ± 0.99 | -23.39 ± 2.27 |  |
| closed form chain 1 | D_Θ0 = Θ0[base] − Θ0[twin] | -5.48 ± 0.95 | +0.66 ± 0.99 | -22.91 ± 2.30 |  |
| closed form chain 1 | interaction Θ0 = (Θ0[base] − base) − (Θ0[twin] − twin) | -0.28 ± 0.05 | -0.55 ± 0.03 | +0.48 ± 0.14 | no |
| closed form chain 1 | D_G = G[base] − G[twin] | -5.94 ± 0.95 | +0.49 ± 0.99 | -24.20 ± 2.32 |  |
| closed form chain 1 | interaction G = (G[base] − base) − (G[twin] − twin) | -0.74 ± 0.07 | -0.72 ± 0.06 | -0.81 ± 0.21 | no |

## 10. Zero-training 3-D geometry acceptance arm — inputs (p, θ, φ, entry position); not comparable with θ-blind deltas

| comparison | chain 0 | chain 1 | two-chain mean | counts | void |
|---|---|---|---|---|---|
| P5 [['G_N_c0', 'N0'], ['G_N_c1', 'N1']] | -946.19 ± 21.53 | -945.19 ± 21.50 | -945.69 ± 21.51 | yes | no |
| P6 [['G_F_c0', 'F0'], ['G_F_c1', 'F1']] | -943.23 ± 21.38 | -944.63 ± 21.43 | -943.93 ± 21.40 | yes | no |

| row vs comparator | frame origin | d^B |
|---|---|---|
| G_N_c0 vs B2b_s0_x2 (base N0) | hit-seeded frame origin (the event's first-layer centroid) | -946.19 ± 21.53 |
| G_N_c1 vs B2b_s1 (base N1) | hit-seeded frame origin (the event's first-layer centroid) | -945.19 ± 21.50 |
| G_F_c0 vs A11k_s0 (base F0) | hit-seeded frame origin (the event's first-layer centroid) | -943.23 ± 21.38 |
| G_F_c1 vs A11k_s1 (base F1) | hit-seeded frame origin (the event's first-layer centroid) | -944.63 ± 21.43 |
| Gn_N_c0 vs B2b_s0_x2 (base N0) | hit-seeded frame origin (the event's first-layer centroid) | -844.98 ± 21.84 |
| Gn_F_c0 vs A11k_s0 (base F0) | hit-seeded frame origin (the event's first-layer centroid) | -848.80 ± 21.80 |
| Gz_N_c0 vs B2b_s0_x2 (base N0) | uses the depth of the first hit layer (z_b) | -844.38 ± 22.88 |
| Gz_F_c0 vs A11k_s0 (base F0) | uses the depth of the first hit layer (z_b) | -840.17 ± 22.73 |
| Gk_N_c0 vs B2b_s0_x2 (base N0) | hit-free (kinematics only) | -852.82 ± 22.77 |
| Gk_F_c0 vs A11k_s0 (base F0) | hit-free (kinematics only) | -847.92 ± 22.64 |
| Gb_N_c0 vs B2b_s0_x2 (base N0) | hit-seeded frame origin (the event's first-layer centroid) | -946.98 ± 21.54 |
| Gb_F_c0 vs A11k_s0 (base F0) | hit-seeded frame origin (the event's first-layer centroid) | -944.01 ± 21.39 |
| GNC1_N_c0 vs B2b_s0_x2 (base N0) | hit-seeded frame origin (the event's first-layer centroid) | +2740.75 ± 83.82 |
| GNC1_N_c0 vs G_N_c0 | hit-seeded frame origin (the event's first-layer centroid) | +3686.94 ± 85.91 |
| GNC1_F_c0 vs A11k_s0 (base F0) | hit-seeded frame origin (the event's first-layer centroid) | +2746.36 ± 83.95 |
| GNC1_F_c0 vs G_F_c0 | hit-seeded frame origin (the event's first-layer centroid) | +3689.59 ± 86.02 |
| GNC2_N_c0 vs B2b_s0_x2 (base N0) | hit-seeded frame origin (the event's first-layer centroid) | +912.52 ± 57.18 |
| GNC2_N_c0 vs G_N_c0 | hit-seeded frame origin (the event's first-layer centroid) | +1858.71 ± 58.43 |
| GNC2_F_c0 vs A11k_s0 (base F0) | hit-seeded frame origin (the event's first-layer centroid) | +916.19 ± 57.29 |
| GNC2_F_c0 vs G_F_c0 | hit-seeded frame origin (the event's first-layer centroid) | +1859.42 ± 58.51 |
| G_N16_c0 vs B2a_s0_x2 (base N16_0) | hit-seeded frame origin (the event's first-layer centroid) | -945.64 ± 21.51 |
| G_N16_c1 vs B2a_s1 (base N16_1) | hit-seeded frame origin (the event's first-layer centroid) | -944.41 ± 21.47 |
| G_F16_c0 vs A11_s0 (base F16_0) | hit-seeded frame origin (the event's first-layer centroid) | -942.53 ± 21.36 |
| G_F16_c1 vs A11_s1 (base F16_1) | hit-seeded frame origin (the event's first-layer centroid) | -943.89 ± 21.41 |
| G_mlp vs mlp (base mlp) | hit-seeded frame origin (the event's first-layer centroid) | -947.51 ± 21.59 |
| G_formula vs formula (base formula) | hit-seeded frame origin (the event's first-layer centroid) | -942.65 ± 21.38 |

Report metric of the geometry arm. *For a model that knows θ the report metric is not a proper score: mass behind the flat cut z_b is not counted in M_e. These numbers are shown for continuity with the θ-blind tables; they are not the result of the track.*

| row vs comparator | d^R (all) | d^R\|S | behind term | normalisation term | mass beyond z_b | short events |
|---|---|---|---|---|---|---|
| G_N_c0 vs B2b_s0_x2 (base N0) | -991.39 ± 21.76 | -982.91 ± 21.84 | -3.12 ± 0.41 | -8.88 ± 0.38 | 0.0039/0.0031, 0.979/0.973, 15/13 | -1746.45 ± 232.08, -1.05e+03, 29/166 |
| G_N_c1 vs B2b_s1 (base N1) | -990.44 ± 21.73 | -981.96 ± 21.81 | -3.12 ± 0.41 | -8.91 ± 0.38 | 0.0039/0.0031, 0.979/0.973, 15/13 | -1745.03 ± 231.65, -1.05e+03, 29/166 |
| G_F_c0 vs A11k_s0 (base F0) | -989.70 ± 21.63 | -981.20 ± 21.71 | -3.12 ± 0.41 | -9.84 ± 0.38 | 0.0043/0.0035, 0.979/0.973, 15/13 | -1747.26 ± 230.75, -1.06e+03, 29/166 |
| G_F_c1 vs A11k_s1 (base F1) | -991.28 ± 21.67 | -982.81 ± 21.75 | -3.12 ± 0.41 | -9.91 ± 0.38 | 0.0044/0.0035, 0.979/0.974, 15/13 | -1745.78 ± 230.91, -1.05e+03, 29/166 |
| Gn_N_c0 vs B2b_s0_x2 (base N0) | -888.43 ± 22.00 | -887.03 ± 22.09 | -0.33 ± 0.25 | -0.37 ± 0.24 | 0.0031/0.0031, 0.978/0.973, 13/13 | -1013.04 ± 236.20, -1.8e+02, 42/166 |
| Gn_F_c0 vs A11k_s0 (base F0) | -891.36 ± 21.98 | -889.93 ± 22.07 | -0.33 ± 0.24 | -0.00 ± 0.25 | 0.0034/0.0035, 0.978/0.973, 13/13 | -1018.79 ± 235.00, -2.14e+02, 42/166 |
| Gz_N_c0 vs B2b_s0_x2 (base N0) | -894.58 ± 23.87 | -881.40 ± 23.23 | -5.49 ± 1.17 | -12.57 ± 0.96 | 0.0041/0.0031, 0.985/0.973, 15/13 | -2068.02 ± 581.29, -1.54e+03, 31/166 |
| Gz_F_c0 vs A11k_s0 (base F0) | -891.76 ± 23.69 | -878.02 ± 23.10 | -5.49 ± 1.17 | -13.46 ± 0.95 | 0.0045/0.0035, 0.985/0.973, 15/13 | -2115.42 ± 557.70, -1.54e+03, 31/166 |
| Gk_N_c0 vs B2b_s0_x2 (base N0) | -857.36 ± 26.96 | -889.29 ± 23.13 | -7.04 ± 1.79 | -22.04 ± 3.10 | 0.0043/0.0031, 0.996/0.973, 20/13 | +1985.69 ± 1270.79, -1.17e+03, 47/166 |
| Gk_F_c0 vs A11k_s0 (base F0) | -853.72 ± 26.83 | -885.49 ± 23.01 | -7.02 ± 1.79 | -23.22 ± 3.21 | 0.0047/0.0035, 0.997/0.973, 20/13 | +1975.26 ± 1265.82, -1.13e+03, 46/166 |
| Gb_N_c0 vs B2b_s0_x2 (base N0) | -991.97 ± 21.95 | -988.10 ± 22.00 | -0.82 ± 1.08 | +28.11 ± 4.98 | 0.0013/0.0031, 0.244/0.973, 0/13 | -1336.86 ± 262.89, -8.42e+02, 39/166 |
| Gb_F_c0 vs A11k_s0 (base F0) | -990.29 ± 21.80 | -986.38 ± 21.85 | -0.82 ± 1.08 | +26.05 ± 4.93 | 0.0019/0.0035, 0.276/0.973, 0/13 | -1338.26 ± 261.86, -8.53e+02, 39/166 |
| GNC1_N_c0 vs B2b_s0_x2 (base N0) | +2806.72 ± 84.61 | +2805.91 ± 85.04 | +12.30 ± 2.25 | +3.30 ± 1.01 | 0.0028/0.0031, 0.977/0.973, 11/13 | +2879.09 ± 838.24, -2.26e+02, 71/166 |
| GNC1_N_c0 vs G_N_c0 | +3798.11 ± 86.77 | +3788.82 ± 87.21 | +15.41 ± 2.37 | +12.17 ± 1.09 | 0.0028/0.0039, 0.977/0.979, 11/15 | +4625.54 ± 858.47, 8.24e+02, 116/166 |
| GNC1_F_c0 vs A11k_s0 (base F0) | +2812.44 ± 84.74 | +2811.56 ± 85.17 | +12.32 ± 2.26 | +3.61 ± 1.01 | 0.0031/0.0035, 0.978/0.973, 11/13 | +2890.42 ± 840.21, -2.34e+02, 70/166 |
| GNC1_F_c0 vs G_F_c0 | +3802.14 ± 86.88 | +3792.76 ± 87.32 | +15.44 ± 2.38 | +13.45 ± 1.09 | 0.0031/0.0043, 0.978/0.979, 11/15 | +4637.68 ± 859.99, 8.19e+02, 119/166 |
| GNC2_N_c0 vs B2b_s0_x2 (base N0) | +894.20 ± 57.16 | +911.43 ± 57.77 | -1.46 ± 0.62 | -8.85 ± 0.34 | 0.0039/0.0031, 0.978/0.973, 14/13 | -640.08 ± 132.12, -6.16e+02, 39/166 |
| GNC2_N_c0 vs G_N_c0 | +1885.59 ± 58.52 | +1894.34 ± 59.11 | +1.66 ± 0.67 | +0.03 ± 0.17 | 0.0039/0.0039, 0.978/0.979, 14/15 | +1106.37 ± 243.01, 1.54e+02, 106/166 |
| GNC2_F_c0 vs A11k_s0 (base F0) | +896.67 ± 57.27 | +913.85 ± 57.87 | -1.48 ± 0.61 | -9.75 ± 0.35 | 0.0043/0.0035, 0.978/0.973, 14/13 | -633.79 ± 145.97, -6.26e+02, 38/166 |
| GNC2_F_c0 vs G_F_c0 | +1886.37 ± 58.59 | +1895.05 ± 59.18 | +1.64 ± 0.66 | +0.09 ± 0.18 | 0.0043/0.0043, 0.978/0.979, 14/15 | +1113.47 ± 248.35, 1.48e+02, 105/166 |
| G_N16_c0 vs B2a_s0_x2 (base N16_0) | -990.95 ± 21.74 | -982.36 ± 21.82 | -3.12 ± 0.41 | -8.90 ± 0.39 | 0.0039/0.0031, 0.979/0.973, 15/13 | -1755.57 ± 231.86, -1.05e+03, 29/166 |
| G_N16_c1 vs B2a_s1 (base N16_1) | -989.78 ± 21.70 | -981.18 ± 21.78 | -3.12 ± 0.41 | -8.93 ± 0.39 | 0.0039/0.0031, 0.979/0.973, 15/13 | -1755.07 ± 231.44, -1.05e+03, 29/166 |
| G_F16_c0 vs A11_s0 (base F16_0) | -989.02 ± 21.61 | -980.42 ± 21.69 | -3.12 ± 0.41 | -9.82 ± 0.39 | 0.0043/0.0035, 0.978/0.973, 15/13 | -1754.90 ± 230.69, -1.06e+03, 29/166 |
| G_F16_c1 vs A11_s1 (base F16_1) | -990.56 ± 21.65 | -982.00 ± 21.73 | -3.12 ± 0.41 | -9.89 ± 0.39 | 0.0044/0.0035, 0.978/0.973, 15/13 | -1753.55 ± 230.82, -1.06e+03, 29/166 |
| G_mlp vs mlp (base mlp) | -992.82 ± 21.82 | -984.24 ± 21.90 | -3.12 ± 0.41 | -8.92 ± 0.38 | 0.0039/0.0031, 0.979/0.974, 15/13 | -1757.36 ± 232.16, -1.05e+03, 29/166 |
| G_formula vs formula (base formula) | -989.41 ± 21.63 | -980.92 ± 21.71 | -3.12 ± 0.41 | -9.90 ± 0.37 | 0.0044/0.0035, 0.978/0.973, 15/13 | -1745.70 ± 230.94, -1.06e+03, 29/166 |

Guards of the geometry arm (X1, X2 printed, not applied):

| comparison | G-bulk | G-K | G-region (flagged*) | flagged (printed) | X1 | X2 (three-valued rule, governing) | X2 (literal wording of the table; decides nothing) | set | exploit flag |
|---|---|---|---|---|---|---|---|---|---|
| G_N_c0 vs B2b_s0_x2 (base N0) | passed | passed | passed (margin +473.74 ± 10.80) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| G_N_c1 vs B2b_s1 (base N1) | passed | passed | passed (margin +473.27 ± 10.79) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| G_F_c0 vs A11k_s0 (base F0) | passed | passed | passed (margin +472.91 ± 10.74) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| G_F_c1 vs A11k_s1 (base F1) | passed | passed | passed (margin +473.70 ± 10.76) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| Gn_N_c0 vs B2b_s0_x2 (base N0) | passed | passed | passed (margin +444.33 ± 10.92) | passed | passed | passed | passed | passed (printed, not applied (zero-training arm)) | no |
| Gn_F_c0 vs A11k_s0 (base F0) | passed | passed | passed (margin +445.79 ± 10.91) | passed | passed | passed | passed | passed (printed, not applied (zero-training arm)) | no |
| Gz_N_c0 vs B2b_s0_x2 (base N0) | passed | passed | passed (margin +421.72 ± 11.85) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| Gz_F_c0 vs A11k_s0 (base F0) | passed | passed | passed (margin +420.33 ± 11.75) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| Gk_N_c0 vs B2b_s0_x2 (base N0) | passed | passed | passed (margin +402.15 ± 13.38) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| Gk_F_c0 vs A11k_s0 (base F0) | passed | passed | passed (margin +400.35 ± 13.32) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| Gb_N_c0 vs B2b_s0_x2 (base N0) | passed | passed | passed (margin +455.46 ± 10.91) | passed | passed | undecided | passed | passed (printed, not applied (zero-training arm)) | no |
| Gb_F_c0 vs A11k_s0 (base F0) | passed | passed | passed (margin +454.58 ± 10.84) | passed | passed | undecided | passed | passed (printed, not applied (zero-training arm)) | no |
| GNC1_N_c0 vs B2b_s0_x2 (base N0) | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -1317.48 ± 40.60) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| GNC1_N_c0 vs G_N_c0 | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -1791.23 ± 41.67) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| GNC1_F_c0 vs A11k_s0 (base F0) | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -1320.33 ± 40.66) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| GNC1_F_c0 vs G_F_c0 | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -1793.24 ± 41.73) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| GNC2_N_c0 vs B2b_s0_x2 (base N0) | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -432.43 ± 28.29) | no report-metric gain to guard | failed | undecided | failed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| GNC2_N_c0 vs G_N_c0 | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -906.18 ± 29.00) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| GNC2_F_c0 vs A11k_s0 (base F0) | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -433.73 ± 28.34) | no report-metric gain to guard | failed | undecided | failed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| GNC2_F_c0 vs G_F_c0 | no report-metric gain to guard | no report-metric gain to guard | no report-metric gain to guard (margin -906.64 ± 29.04) | no report-metric gain to guard | passed | passed | passed | no report-metric gain to guard (printed, not applied (zero-training arm)) | no |
| G_N16_c0 vs B2a_s0_x2 (base N16_0) | passed | not applied (no K = 1024 array for this row by design: class X) | passed (margin +473.53 ± 10.79) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| G_N16_c1 vs B2a_s1 (base N16_1) | passed | not applied (no K = 1024 array for this row by design: class X) | passed (margin +472.94 ± 10.77) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| G_F16_c0 vs A11_s0 (base F16_0) | passed | not applied (no K = 1024 array for this row by design: class X) | passed (margin +472.57 ± 10.73) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| G_F16_c1 vs A11_s1 (base F16_1) | passed | not applied (no K = 1024 array for this row by design: class X) | passed (margin +473.35 ± 10.75) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| G_mlp vs mlp (base mlp) | passed | not applied (no K = 1024 array for this row by design: class X) | passed (margin +474.45 ± 10.83) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |
| G_formula vs formula (base formula) | passed | not applied (no K = 1024 array for this row by design: class X) | passed (margin +472.77 ± 10.74) | passed | failed | failed | failed | passed (printed, not applied (zero-training arm)) | no |

G-mass monitors of the geometry arm (paired difference of the mass, arm − comparator; fractions of the map):

| comparison | beyond z_b | last ring | first z-bin | last z-bin | outside the bulk region |
|---|---|---|---|---|---|
| G_N_c0 vs B2b_s0_x2 (base N0) | +7.75e-04 ± 1.7e-05 | +9.81e-05 ± 1.0e-05 | +1.33e-05 ± 5.6e-07 | -5.39e-06 ± 3.3e-07 | -1.24e-03 ± 7.8e-05 |
| G_N_c1 vs B2b_s1 (base N1) | +7.78e-04 ± 1.7e-05 | +9.80e-05 ± 1.0e-05 | +1.37e-05 ± 5.8e-07 | -5.33e-06 ± 3.3e-07 | -1.24e-03 ± 7.8e-05 |
| G_F_c0 vs A11k_s0 (base F0) | +8.69e-04 ± 1.8e-05 | +7.97e-05 ± 7.7e-06 | +1.67e-05 ± 6.9e-07 | -1.16e-05 ± 6.9e-07 | -1.26e-03 ± 7.8e-05 |
| G_F_c1 vs A11k_s1 (base F1) | +8.77e-04 ± 1.8e-05 | +7.98e-05 ± 7.7e-06 | +1.67e-05 ± 6.9e-07 | -1.17e-05 ± 7.0e-07 | -1.28e-03 ± 7.9e-05 |
| Gn_N_c0 vs B2b_s0_x2 (base N0) | -1.50e-05 ± 1.1e-05 | -4.16e-04 ± 9.2e-06 | -1.95e-05 ± 9.6e-08 | -2.15e-05 ± 2.4e-07 | -4.86e-03 ± 6.2e-05 |
| Gn_F_c0 vs A11k_s0 (base F0) | -5.44e-05 ± 1.1e-05 | -3.00e-04 ± 6.8e-06 | -2.52e-05 ± 1.1e-07 | -4.32e-05 ± 5.2e-07 | -4.81e-03 ± 6.2e-05 |
| Gz_N_c0 vs B2b_s0_x2 (base N0) | +9.58e-04 ± 3.6e-05 | +1.88e-04 ± 1.5e-05 | +2.09e-05 ± 1.2e-06 | -5.24e-06 ± 3.1e-07 | -9.02e-04 ± 8.3e-05 |
| Gz_F_c0 vs A11k_s0 (base F0) | +1.05e-03 ± 3.6e-05 | +1.47e-04 ± 1.1e-05 | +2.65e-05 ± 1.6e-06 | -1.07e-05 ± 6.8e-07 | -9.49e-04 ± 8.2e-05 |
| Gk_N_c0 vs B2b_s0_x2 (base N0) | +1.18e-03 ± 7.0e-05 | +1.85e-04 ± 1.3e-05 | +1.90e-05 ± 9.8e-07 | -4.93e-06 ± 3.2e-07 | -7.00e-04 ± 1.0e-04 |
| Gk_F_c0 vs A11k_s0 (base F0) | +1.27e-03 ± 6.9e-05 | +1.44e-04 ± 9.7e-06 | +2.39e-05 ± 1.2e-06 | -1.01e-05 ± 7.0e-07 | -7.44e-04 ± 1.0e-04 |
| Gb_N_c0 vs B2b_s0_x2 (base N0) | -1.77e-03 ± 1.9e-04 | +8.93e-05 ± 1.1e-05 | +1.32e-05 ± 5.6e-07 | +1.53e-06 ± 9.2e-07 | -2.29e-03 ± 2.0e-04 |
| Gb_F_c0 vs A11k_s0 (base F0) | -1.57e-03 ± 1.8e-04 | +7.39e-05 ± 7.9e-06 | +1.66e-05 ± 6.9e-07 | +2.02e-05 ± 2.2e-06 | -2.20e-03 ± 2.0e-04 |
| GNC1_N_c0 vs B2b_s0_x2 (base N0) | -3.30e-04 ± 5.2e-05 | +1.04e-04 ± 1.0e-05 | +1.35e-05 ± 5.6e-07 | -5.28e-06 ± 3.3e-07 | -1.36e-03 ± 9.1e-05 |
| GNC1_N_c0 vs G_N_c0 | -1.10e-03 ± 5.9e-05 | +5.40e-06 ± 1.5e-05 | +2.23e-07 ± 7.9e-07 | +1.12e-07 ± 4.7e-07 | -1.19e-04 ± 1.2e-04 |
| GNC1_F_c0 vs A11k_s0 (base F0) | -3.64e-04 ± 5.3e-05 | +8.41e-05 ± 7.7e-06 | +1.69e-05 ± 6.9e-07 | -1.13e-05 ± 6.9e-07 | -1.38e-03 ± 9.0e-05 |
| GNC1_F_c0 vs G_F_c0 | -1.23e-03 ± 5.9e-05 | +4.34e-06 ± 1.1e-05 | +2.17e-07 ± 9.7e-07 | +2.56e-07 ± 9.8e-07 | -1.22e-04 ± 1.2e-04 |
| GNC2_N_c0 vs B2b_s0_x2 (base N0) | +7.81e-04 ± 1.5e-05 | +9.94e-05 ± 1.1e-05 | +1.32e-05 ± 5.5e-07 | -5.34e-06 ± 3.3e-07 | -1.20e-03 ± 7.8e-05 |
| GNC2_N_c0 vs G_N_c0 | +5.62e-06 ± 1.4e-05 | +1.27e-06 ± 1.4e-05 | -4.37e-08 ± 5.7e-07 | +5.24e-08 ± 1.8e-07 | +4.51e-05 ± 4.7e-05 |
| GNC2_F_c0 vs A11k_s0 (base F0) | +8.66e-04 ± 1.6e-05 | +8.04e-05 ± 7.7e-06 | +1.67e-05 ± 6.9e-07 | -1.14e-05 ± 6.9e-07 | -1.22e-03 ± 7.7e-05 |
| GNC2_F_c0 vs G_F_c0 | -3.16e-06 ± 1.4e-05 | +6.45e-07 ± 1.0e-05 | +4.19e-08 ± 6.9e-07 | +1.90e-07 ± 3.3e-07 | +4.44e-05 ± 4.5e-05 |
| G_N16_c0 vs B2a_s0_x2 (base N16_0) | +7.75e-04 ± 1.7e-05 | +9.82e-05 ± 1.0e-05 | +1.32e-05 ± 5.6e-07 | -5.07e-06 ± 3.1e-07 | -1.24e-03 ± 7.8e-05 |
| G_N16_c1 vs B2a_s1 (base N16_1) | +7.78e-04 ± 1.7e-05 | +9.79e-05 ± 1.0e-05 | +1.36e-05 ± 5.7e-07 | -5.13e-06 ± 3.1e-07 | -1.24e-03 ± 7.8e-05 |
| G_F16_c0 vs A11_s0 (base F16_0) | +8.67e-04 ± 1.8e-05 | +7.97e-05 ± 7.7e-06 | +1.64e-05 ± 6.8e-07 | -1.15e-05 ± 6.9e-07 | -1.26e-03 ± 7.8e-05 |
| G_F16_c1 vs A11_s1 (base F16_1) | +8.74e-04 ± 1.8e-05 | +7.97e-05 ± 7.7e-06 | +1.64e-05 ± 6.8e-07 | -1.17e-05 ± 7.0e-07 | -1.27e-03 ± 7.8e-05 |
| G_mlp vs mlp (base mlp) | +7.78e-04 ± 1.7e-05 | +9.86e-05 ± 1.0e-05 | +1.37e-05 ± 5.7e-07 | -5.18e-06 ± 3.2e-07 | -1.24e-03 ± 7.8e-05 |
| G_formula vs formula (base formula) | +8.79e-04 ± 1.8e-05 | +7.40e-05 ± 7.8e-06 | +4.09e-06 ± 2.0e-07 | -1.19e-05 ± 7.1e-07 | -1.28e-03 ± 7.9e-05 |

Controls of the geometry arm (PREREG 5: another event's acceptance; permuted inside θ quintiles):

- GNC1_N_c0: reading holds: yes; vs_base +2740.75 ± 83.82; reading loses against the base (mean > 0 at >= 2 SE)
- GNC1_F_c0: reading holds: yes; vs_base +2746.36 ± 83.95; reading loses against the base (mean > 0 at >= 2 SE)
- GNC2_N_c0: reading holds: yes; vs_base +912.52 ± 57.18; reading loses against the base (mean > 0 at >= 2 SE)
- GNC2_F_c0: reading holds: yes; vs_base +916.19 ± 57.29; reading loses against the base (mean > 0 at >= 2 SE)

Information ladder (all rows conditioned; paired steps):

- N*0: Gk_N_c0 - T0_N_c0 -252.34 ± 13.53; Gz_N_c0 - Gk_N_c0 +8.44 ± 3.14; G_N_c0 - Gz_N_c0 -101.81 ± 12.20
- F*0: Gk_F_c0 - T0_F_c0 -249.66 ± 13.54; Gz_F_c0 - Gk_F_c0 +7.75 ± 2.79; G_F_c0 - Gz_F_c0 -103.06 ± 12.13

Secondary strata of the geometry arm:

d^B by stratum:

| comparison | p<2GeV | p>=2GeV | contained | side-leaking | first-layer start | late start | theta quintile 1 | theta quintile 2 | theta quintile 3 | theta quintile 4 | theta quintile 5 | contained (axis_exit) | side-leaking (axis_exit) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| G_N_c0 vs B2b_s0_x2 (base N0) | -441.47 ± 44.53 | -1000.58 ± 23.31 | -335.84 ± 15.12 | -2678.37 ± 62.71 | -931.80 ± 21.58 | -1694.72 ± 203.41 | -270.48 ± 29.09 | -87.12 ± 10.88 | -88.03 ± 11.50 | -187.29 ± 12.27 | -4062.83 ± 78.14 | -108.45 ± 6.42 | -2410.54 ± 52.42 |
| G_N_c1 vs B2b_s1 (base N1) | -440.13 ± 44.30 | -999.61 ± 23.28 | -336.02 ± 15.10 | -2674.02 ± 62.62 | -930.83 ± 21.54 | -1691.61 ± 203.01 | -271.01 ± 29.06 | -87.65 ± 10.88 | -88.62 ± 11.50 | -188.52 ± 12.27 | -4055.01 ± 78.05 | -109.06 ± 6.42 | -2406.70 ± 52.34 |
| G_F_c0 vs A11k_s0 (base F0) | -439.66 ± 43.74 | -997.49 ± 23.17 | -339.24 ± 15.03 | -2657.36 ± 62.34 | -929.06 ± 21.43 | -1680.04 ± 201.59 | -277.51 ± 28.88 | -94.26 ± 10.89 | -91.93 ± 11.50 | -188.72 ± 12.26 | -4029.05 ± 77.74 | -114.33 ± 6.42 | -2392.12 ± 52.09 |
| G_F_c1 vs A11k_s1 (base F1) | -440.21 ± 43.82 | -998.97 ± 23.21 | -338.38 ± 15.05 | -2665.15 ± 62.45 | -930.42 ± 21.47 | -1682.92 ± 201.95 | -275.68 ± 28.89 | -92.54 ± 10.89 | -90.15 ± 11.50 | -188.72 ± 12.27 | -4041.16 ± 77.85 | -112.54 ± 6.42 | -2399.07 ± 52.18 |
| GNC1_N_c0 vs B2b_s0_x2 (base N0) | +1260.41 ± 175.67 | +2900.25 ± 90.80 | +3043.27 ± 102.72 | +1882.18 ± 135.09 | +2694.29 ± 83.75 | +5155.80 ± 866.93 | +3448.04 ± 213.89 | +3186.47 ± 198.05 | +3000.98 ± 197.83 | +3017.61 ± 194.01 | +1087.84 ± 117.34 | +3190.12 ± 113.38 | +1955.26 ± 116.63 |
| GNC1_N_c0 vs G_N_c0 | +1701.88 ± 181.78 | +3900.82 ± 92.94 | +3379.11 ± 104.54 | +4560.56 ± 142.92 | +3626.09 ± 85.87 | +6850.52 ± 871.07 | +3718.52 ± 218.13 | +3273.59 ± 200.77 | +3089.01 ± 200.93 | +3204.89 ± 196.07 | +5150.67 ± 133.80 | +3298.57 ± 115.09 | +4365.80 ± 123.01 |
| GNC1_F_c0 vs A11k_s0 (base F0) | +1263.00 ± 176.07 | +2906.18 ± 90.93 | +3048.61 ± 102.88 | +1888.55 ± 135.31 | +2699.88 ± 83.88 | +5162.71 ± 868.43 | +3453.67 ± 214.22 | +3191.66 ± 198.33 | +3006.25 ± 198.17 | +3023.72 ± 194.32 | +1093.68 ± 117.52 | +3195.33 ± 113.55 | +1961.58 ± 116.82 |
| GNC1_F_c0 vs G_F_c0 | +1702.66 ± 182.03 | +3903.67 ± 93.06 | +3387.85 ± 104.69 | +4545.91 ± 143.02 | +3628.94 ± 85.98 | +6842.74 ± 872.46 | +3731.18 ± 218.43 | +3285.92 ± 201.04 | +3098.18 ± 201.27 | +3212.44 ± 196.37 | +5122.74 ± 133.79 | +3309.65 ± 115.26 | +4353.70 ± 123.10 |
| GNC2_N_c0 vs B2b_s0_x2 (base N0) | +653.47 ± 150.21 | +940.43 ± 61.23 | +187.20 ± 34.15 | +2970.96 ± 193.09 | +919.97 ± 57.77 | +524.95 ± 398.32 | +88.73 ± 49.13 | -86.12 ± 10.88 | -88.45 ± 11.41 | +451.96 ± 72.53 | +4153.21 ± 260.58 | +8.64 ± 18.74 | +2492.45 ± 151.28 |
| GNC2_N_c0 vs G_N_c0 | +1094.94 ± 153.45 | +1941.00 ± 62.54 | +523.04 ± 35.72 | +5649.34 ± 187.03 | +1851.77 ± 59.01 | +2219.67 ± 420.05 | +359.21 ± 54.52 | +1.00 ± 0.86 | -0.43 ± 2.67 | +639.25 ± 74.19 | +8216.04 ± 241.59 | +117.09 ± 18.14 | +4902.99 ± 148.56 |
| GNC2_F_c0 vs A11k_s0 (base F0) | +652.29 ± 150.71 | +944.62 ± 61.34 | +183.79 ± 34.21 | +2994.74 ± 193.40 | +923.62 ± 57.88 | +529.76 ± 398.86 | +81.82 ± 49.37 | -93.11 ± 10.90 | -92.03 ± 11.42 | +450.86 ± 72.58 | +4189.61 ± 260.94 | +3.19 ± 18.80 | +2512.07 ± 151.52 |
| GNC2_F_c0 vs G_F_c0 | +1091.95 ± 153.61 | +1942.12 ± 62.63 | +523.03 ± 35.75 | +5652.10 ± 187.33 | +1852.68 ± 59.09 | +2209.80 ± 420.43 | +359.33 ± 54.63 | +1.14 ± 0.89 | -0.10 ± 2.70 | +639.58 ± 74.24 | +8218.66 ± 242.01 | +117.52 ± 18.21 | +4904.19 ± 148.78 |

d^R by stratum:

| comparison | p<2GeV | p>=2GeV | contained | side-leaking | first-layer start | late start | theta quintile 1 | theta quintile 2 | theta quintile 3 | theta quintile 4 | theta quintile 5 | contained (axis_exit) | side-leaking (axis_exit) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| G_N_c0 vs B2b_s0_x2 (base N0) | -448.96 ± 44.19 | -1050.18 ± 23.58 | -364.87 ± 15.60 | -2795.19 ± 63.01 | -968.30 ± 21.89 | -1743.85 ± 154.20 | -342.59 ± 30.76 | -78.10 ± 11.65 | -86.29 ± 12.55 | -249.58 ± 12.77 | -4200.39 ± 78.19 | -113.50 ± 6.96 | -2538.11 ± 52.62 |
| G_N_c1 vs B2b_s1 (base N1) | -447.61 ± 43.95 | -1049.27 ± 23.55 | -365.03 ± 15.58 | -2791.04 ± 62.91 | -967.40 ± 21.86 | -1741.42 ± 153.91 | -343.01 ± 30.72 | -78.58 ± 11.65 | -86.82 ± 12.55 | -250.97 ± 12.77 | -4192.81 ± 78.09 | -114.07 ± 6.95 | -2534.48 ± 52.54 |
| G_F_c0 vs A11k_s0 (base F0) | -447.40 ± 43.44 | -1048.48 ± 23.45 | -369.93 ± 15.52 | -2774.08 ± 62.70 | -966.83 ± 21.77 | -1735.12 ± 153.01 | -350.79 ± 30.61 | -87.65 ± 11.66 | -92.79 ± 12.55 | -249.06 ± 12.76 | -4168.23 ± 77.87 | -121.47 ± 6.96 | -2519.41 ± 52.35 |
| G_F_c1 vs A11k_s1 (base F1) | -447.93 ± 43.52 | -1050.17 ± 23.50 | -368.98 ± 15.54 | -2782.95 ± 62.81 | -968.42 ± 21.81 | -1736.55 ± 153.24 | -348.77 ± 30.62 | -85.68 ± 11.66 | -90.72 ± 12.55 | -249.66 ± 12.78 | -4181.56 ± 77.98 | -119.44 ± 6.96 | -2527.35 ± 52.44 |
| GNC1_N_c0 vs B2b_s0_x2 (base N0) | +1260.19 ± 173.69 | +2974.35 ± 91.75 | +3123.26 ± 103.62 | +1895.38 ± 135.76 | +2757.91 ± 84.95 | +4397.66 ± 637.89 | +3475.28 ± 209.81 | +3282.13 ± 201.74 | +3132.84 ± 202.44 | +3064.07 ± 195.66 | +1079.29 ± 117.23 | +3279.89 ± 114.59 | +1973.05 ± 116.81 |
| GNC1_N_c0 vs G_N_c0 | +1709.15 ± 179.87 | +4024.54 ± 93.97 | +3488.13 ± 105.58 | +4690.57 ± 143.55 | +3726.22 ± 87.15 | +6141.52 ± 644.18 | +3817.87 ± 214.25 | +3360.23 ± 204.79 | +3219.13 ± 205.96 | +3313.65 ± 197.80 | +5279.68 ± 133.75 | +3393.40 ± 116.49 | +4511.16 ± 123.12 |
| GNC1_F_c0 vs A11k_s0 (base F0) | +1261.65 ± 174.04 | +2980.53 ± 91.89 | +3128.75 ± 103.78 | +1901.76 ± 135.95 | +2763.56 ± 85.08 | +4405.68 ± 639.07 | +3481.25 ± 210.14 | +3287.46 ± 202.02 | +3138.14 ± 202.80 | +3070.26 ± 195.96 | +1085.08 ± 117.38 | +3285.24 ± 114.77 | +1979.41 ± 116.99 |
| GNC1_F_c0 vs G_F_c0 | +1709.04 ± 180.08 | +4029.02 ± 94.09 | +3498.68 ± 105.73 | +4675.83 ± 143.66 | +3730.39 ± 87.26 | +6140.79 ± 645.20 | +3832.04 ± 214.54 | +3375.11 ± 205.06 | +3230.92 ± 206.33 | +3319.32 ± 198.10 | +5253.30 ± 133.75 | +3406.71 ± 116.66 | +4498.82 ± 123.23 |
| GNC2_N_c0 vs B2b_s0_x2 (base N0) | +641.20 ± 148.50 | +921.63 ± 61.28 | +201.29 ± 35.29 | +2889.15 ± 193.55 | +917.55 ± 58.37 | +133.25 ± 260.06 | +56.78 ± 46.89 | -77.06 ± 11.65 | -72.19 ± 17.01 | +547.66 ± 84.06 | +4015.83 ± 260.51 | +40.18 ± 22.26 | +2398.89 ± 150.78 |
| GNC2_N_c0 vs G_N_c0 | +1090.16 ± 151.58 | +1971.81 ± 62.70 | +566.17 ± 37.02 | +5684.33 ± 187.44 | +1885.85 ± 59.68 | +1877.10 ± 283.67 | +399.37 ± 52.90 | +1.04 ± 0.87 | +14.10 ± 12.57 | +797.24 ± 86.05 | +8216.22 ± 241.60 | +153.68 ± 22.00 | +4936.99 ± 148.07 |
| GNC2_F_c0 vs A11k_s0 (base F0) | +640.76 ± 149.08 | +924.40 ± 61.38 | +196.49 ± 35.35 | +2912.53 ± 193.84 | +919.94 ± 58.47 | +137.87 ± 261.34 | +49.11 ± 47.17 | -86.44 ± 11.66 | -78.46 ± 16.95 | +548.84 ± 84.09 | +4050.28 ± 260.84 | +33.11 ± 22.32 | +2418.14 ± 151.00 |
| GNC2_F_c0 vs G_F_c0 | +1088.16 ± 151.83 | +1972.89 ± 62.78 | +566.42 ± 37.04 | +5686.61 ± 187.73 | +1886.78 ± 59.76 | +1872.99 ± 284.42 | +399.90 ± 53.06 | +1.22 ± 0.91 | +14.32 ± 12.49 | +797.90 ± 86.09 | +8218.50 ± 241.98 | +154.58 ± 22.06 | +4937.55 ± 148.27 |

## Convergence and divergence

- T2_s0: V_a 18.048428, V_b 18.048466, move 0.38 -> converged
- T2c_s0: V_a 18.051813, V_b 18.051831, move 0.18 -> converged
- T2_s1: V_a 18.048107, V_b 18.048178, move 0.71 -> NOT converged; reruns ['T2_s1_x2', 'T2c_s1_x2']
- T2c_s1: V_a 18.051778, V_b 18.051799, move 0.22 -> converged
- T3_s0: move 5.11 -> NOT converged
- T3c_s0: move 0.39 -> converged
- T2_s1_x2: V_a 18.047438, V_b 18.047470, move 0.32 -> converged
- T2c_s1_x2: V_a 18.051766, V_b 18.051772, move 0.06 -> converged
