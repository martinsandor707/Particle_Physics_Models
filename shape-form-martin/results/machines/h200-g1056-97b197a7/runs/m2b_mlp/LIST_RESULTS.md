# Track B list (AUDIT.md section 4.2) - results

Stage `m2b_mlp`, machine `h200-g1056-97b197a7`, stream `g1056-s12345-b128-iid-val731a1997@h200-g1056-97b197a7`. Validation only; 1e-4 nat per event, paired, ± SE. NOT gated. Readings as ruled in results/m2b_mlp/REVIEW.md section 9.1.

Scoring check (A2 (i)): 43 finished fits (main and EMA rows) - the fit's last validation mean equals the registry's mean of the same weights to 1e-06 in every case (largest difference 0.0e+00).

B0 = per-event mean of b0h_seed0..2; controls against mlp_std: b0h_seed0 +1.01 ± 0.48, b0h_seed1 +1.04 ± 0.89, b0h_seed2 +0.31 ± 0.81; seed sd of the controls 0.41 (description beside (c), I12).

## Report metric (K = 64): promotion of a model against mlp_std (statement P)

| run | rung | class | k | val | Δ mlp_std | (a) ≤ −5 | (b) ≤ −3 SE | Δ B0 (z) | (c) z < −1 | Δ per control (description) | (d) replicated (literal) | (d) alternative ≤ −3 SE (decides nothing) | (e) guards | promotion | Δ comparator |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1d_m11 | B1d (primary, of record) | primary | 3841 | 18.117920 | -1.63 ± 1.42 | no | no | -2.42 ± 1.53 (z -1.59) | yes | -2.64 ± 1.58, -2.68 ± 1.63, -1.95 ± 1.51 | no (replicated over starting networks (one teacher)) | no | not evaluated | not promoted | - |
| B1d_m12 | B1d (primary, of record) | primary | 3841 | 18.118152 | +0.70 ± 1.44 | no | no | -0.09 ± 1.38 (z -0.07) | no | -0.32 ± 1.41, -0.35 ± 1.41, +0.38 ± 1.47 | see B1d_m11 | - | not evaluated | n/a (replicate; the rung's result is B1d_m11) | - |
| B1f_s0 | B1f | exploratory | 3841 | 18.117939 | -1.44 ± 1.35 | no | no | -2.23 ± 1.41 (z -1.58) | yes | -2.45 ± 1.48, -2.48 ± 1.49, -1.75 ± 1.41 | - | - | not evaluated | n/a (exploratory) | B1d_m11 +0.20 ± 0.50 |
| B2a_s0 — NOT used by the rules (rerun: B2a_s0_x2) | B2a | comparator | 3841 | 18.118178 | +0.95 ± 0.83 | no | no | +0.16 ± 0.34 (z +0.48) | no | -0.06 ± 0.60, -0.09 ± 0.37, +0.64 ± 0.55 | - | - | not evaluated | n/a (not used) | - |
| B2a_s1 — comparator of record for B2b_s1, B2c_s1 only; its rerun B2a_s1_x2 is the comparator of the rerun pair(s) | B2a | comparator | 3841 | 18.118152 | +0.69 ± 0.84 | no | no | -0.10 ± 0.33 (z -0.31) | no | -0.32 ± 0.63, -0.36 ± 0.17, +0.37 ± 0.60 | - | - | not required by the rule (user-requested guards: own table) | n/a (comparator) | - |
| B2b_s0 — not converged, NOT used by the rules (rerun: B2b_s0_x2) | B2b | primary | 3841 | 18.117664 | -4.19 ± 1.29 | no | yes | -4.98 ± 1.04 (z -4.78) | yes | -5.21 ± 1.19, -5.24 ± 1.00, -4.51 ± 1.14 | - | - | not evaluated | n/a (not used) | B2a_s0 -5.15 ± 0.98 |
| B2b_s1 | B2b (primary, of record) | primary | 3841 | 18.117691 | -3.92 ± 1.40 | no | no | -4.71 ± 1.14 (z -4.14) | yes | -4.93 ± 1.29, -4.96 ± 1.03, -4.23 ± 1.27 | see B2b_s0_x2 | - | not required by the rule (user-requested guards: own table) | n/a (replicate; the rung's result is B2b_s0_x2) | B2a_s1 -4.61 ± 1.05 |
| B2c_s0 — not converged, NOT used by the rules (rerun: B2c_s0_x2) | B2c | primary | 3841 | 18.117782 | -3.01 ± 1.11 | no | no | -3.80 ± 0.84 (z -4.54) | yes | -4.02 ± 1.00, -4.05 ± 0.81, -3.32 ± 0.95 | - | - | not evaluated | n/a (not used) | B2a_s0 -3.96 ± 0.78 |
| B2c_s1 | B2c (primary, of record) | primary | 3841 | 18.117820 | -2.63 ± 1.22 | no | no | -3.42 ± 0.93 (z -3.68) | yes | -3.64 ± 1.11, -3.67 ± 0.82, -2.94 ± 1.07 | see B2c_s0_x2 | - | not evaluated | n/a (replicate; the rung's result is B2c_s0_x2) | B2a_s1 -3.32 ± 0.85 |
| B3s_s0 | B3s | exploratory | 3841 | 18.119199 | +11.16 ± 2.15 | no | no | +10.37 ± 2.31 (z +4.49) | no | +10.15 ± 2.28, +10.12 ± 2.38, +10.85 ± 2.38 | - | - | not evaluated | n/a (exploratory) | - |
| B3s_s1 | B3s | exploratory | 3841 | 18.119692 | +16.10 ± 2.66 | no | no | +15.31 ± 2.81 (z +5.44) | no | +15.08 ± 2.74, +15.05 ± 2.89, +15.78 ± 2.89 | - | - | not evaluated | n/a (exploratory) | - |
| B4f_s0 — not converged, NOT used by the rules (rerun: B4f_s0_x2) | B4f | primary | 3841 | 18.118124 | +0.41 ± 0.79 | no | no | -0.38 ± 0.45 (z -0.85) | no | -0.60 ± 0.64, -0.63 ± 0.52, +0.10 ± 0.61 | - | - | not evaluated | n/a (not used) | B2a_s0 -0.54 ± 0.41 |
| B4f_s1 — not converged, NOT used by the rules (rerun: B4f_s1_x2) | B4f | primary | 3841 | 18.118130 | +0.47 ± 0.84 | no | no | -0.32 ± 0.46 (z -0.70) | no | -0.54 ± 0.69, -0.57 ± 0.38, +0.16 ± 0.67 | - | - | not evaluated | n/a (not used) | B2a_s1 -0.22 ± 0.33 |
| B4s_s0 | B4s | exploratory | 3841 | 18.118101 | +0.18 ± 0.81 | no | no | -0.61 ± 0.47 (z -1.29) | yes | -0.83 ± 0.65, -0.86 ± 0.54, -0.13 ± 0.64 | - | - | not evaluated | n/a (exploratory) | B2a_s0 -0.77 ± 0.45 |
| B4x_s0 | B4x | exploratory | 3841 | 18.118087 | +0.04 ± 0.82 | no | no | -0.75 ± 0.47 (z -1.59) | yes | -0.97 ± 0.66, -1.00 ± 0.54, -0.27 ± 0.64 | - | - | not evaluated | n/a (exploratory) | B2a_s0 -0.91 ± 0.44 |
| B5f_s0 | B5f | exploratory | 3841 | 18.118163 | +0.80 ± 0.77 | no | no | +0.01 ± 0.33 (z +0.02) | no | -0.21 ± 0.56, -0.25 ± 0.42, +0.48 ± 0.54 | - | - | not evaluated | n/a (exploratory) | B2a_s0 -0.16 ± 0.24 |
| B5f_s1 | B5f | exploratory | 3841 | 18.118153 | +0.70 ± 0.81 | no | no | -0.09 ± 0.35 (z -0.26) | no | -0.31 ± 0.62, -0.34 ± 0.24, +0.39 ± 0.61 | - | - | not evaluated | n/a (exploratory) | B2a_s1 +0.01 ± 0.18 |
| B6a_s0 | B6a | comparator | 3841 | 18.123053 | +49.70 ± 5.31 | no | no | +48.91 ± 5.36 (z +9.13) | no | +48.68 ± 5.29, +48.65 ± 5.32, +49.38 ± 5.50 | - | - | not evaluated | n/a (comparator) | - |
| B6a_s1 | B6a | comparator | 3841 | 18.123091 | +50.08 ± 4.69 | no | no | +49.29 ± 4.79 (z +10.29) | no | +49.07 ± 4.73, +49.04 ± 4.90, +49.77 ± 4.79 | - | - | not evaluated | n/a (comparator) | - |
| B6b_s0 | B6b | exploratory | 4897 | 18.121881 | +37.98 ± 4.44 | no | no | +37.19 ± 4.48 (z +8.30) | no | +36.96 ± 4.43, +36.93 ± 4.46, +37.66 ± 4.60 | - | - | not evaluated | n/a (exploratory) | B6a_s0 -11.72 ± 1.69 |
| B6b_s1 | B6b | exploratory | 4897 | 18.123200 | +51.17 ± 4.65 | no | no | +50.38 ± 4.78 (z +10.54) | no | +50.15 ± 4.71, +50.12 ± 4.90, +50.85 ± 4.78 | - | - | not evaluated | n/a (exploratory) | B6a_s1 +1.08 ± 1.04 |
| B6c_s0 | B6c (primary, of record) | primary | 13825 | 18.122630 | +45.47 ± 5.05 | no | no | +44.68 ± 5.12 (z +8.72) | no | +44.46 ± 5.06, +44.43 ± 5.09, +45.16 ± 5.26 | no | no | not evaluated | not promoted | B6a_s0 -4.22 ± 1.31 |
| B6c_s1 | B6c (primary, of record) | primary | 13825 | 18.124010 | +59.27 ± 5.14 | no | no | +58.48 ± 5.21 (z +11.22) | no | +58.26 ± 5.16, +58.23 ± 5.34, +58.96 ± 5.17 | see B6c_s0 | - | not evaluated | n/a (replicate; the rung's result is B6c_s0) | B6a_s1 +9.19 ± 1.75 |
| Bceil_k1_wd0_f100 | B-ceil | diagnostic | 7937 | 18.118176 | +0.93 ± 0.59 | no | no | +0.14 ± 0.80 (z +0.18) | no | -0.08 ± 0.74, -0.11 ± 0.96, +0.62 ± 0.96 | - | - | not evaluated | n/a (diagnostic) | - |
| Bceil_k1_wd1e-4_f100 | B-ceil | diagnostic | 7937 | 18.118039 | -0.44 ± 0.39 | no | no | -1.23 ± 0.69 (z -1.80) | yes | -1.46 ± 0.60, -1.49 ± 0.86, -0.76 ± 0.88 | - | - | not evaluated | n/a (diagnostic) | - |
| Bceil_k6_wd0_f25 | B-ceil | diagnostic | 28417 | 18.121784 | +37.01 ± 3.53 | no | no | +36.22 ± 3.42 (z +10.58) | no | +36.00 ± 3.47, +35.96 ± 3.44, +36.69 ± 3.41 | - | - | not evaluated | n/a (diagnostic) | - |
| Bceil_k6_wd0_f50 | B-ceil | diagnostic | 28417 | 18.119430 | +13.47 ± 2.22 | no | no | +12.68 ± 2.12 (z +5.99) | no | +12.45 ± 2.17, +12.42 ± 2.13, +13.15 ± 2.16 | - | - | not evaluated | n/a (diagnostic) | - |
| Bceil_k6_wd0_f100 | B-ceil | diagnostic | 28417 | 18.118640 | +5.57 ± 1.37 | no | no | +4.78 ± 1.27 (z +3.77) | no | +4.56 ± 1.32, +4.52 ± 1.29, +5.26 ± 1.37 | - | - | not evaluated | n/a (diagnostic) | - |
| Bceil_k6_wd1e-4_f25 | B-ceil | diagnostic | 28417 | 18.118320 | +2.37 ± 0.83 | no | no | +1.58 ± 0.99 (z +1.59) | no | +1.35 ± 0.95, +1.32 ± 1.18, +2.05 ± 1.06 | - | - | not evaluated | n/a (diagnostic) | - |
| Bceil_k6_wd1e-4_f50 | B-ceil | diagnostic | 28417 | 18.118079 | -0.04 ± 0.63 | no | no | -0.83 ± 0.82 (z -1.02) | yes | -1.06 ± 0.77, -1.09 ± 0.96, -0.36 ± 0.98 | - | - | not evaluated | n/a (diagnostic) | - |
| Bceil_k6_wd1e-4_f100 | B-ceil | diagnostic | 28417 | 18.118002 | -0.81 ± 0.42 | no | no | -1.60 ± 0.66 (z -2.41) | yes | -1.82 ± 0.60, -1.85 ± 0.84, -1.12 ± 0.85 | - | - | not evaluated | n/a (diagnostic) | - |
| B2a_s0_x2 | B2a | rerun | 3841 | 18.118169 | +0.86 ± 1.12 | no | no | +0.07 ± 0.57 (z +0.13) | no | -0.15 ± 0.82, -0.18 ± 0.40, +0.55 ± 0.77 | - | - | not required by the rule (user-requested guards: own table) | n/a (rerun) | - |
| B2a_s1_x2 | B2a | rerun | 3841 | 18.118175 | +0.92 ± 1.07 | no | no | +0.13 ± 0.51 (z +0.25) | no | -0.10 ± 0.75, -0.13 ± 0.41, +0.60 ± 0.71 | - | - | not evaluated | n/a (rerun) | - |
| B2b_s0_x2 | B2b (primary, of record) | rerun | 3841 | 18.117733 | -3.50 ± 1.62 | no | no | -4.29 ± 1.28 (z -3.35) | yes | -4.52 ± 1.44, -4.55 ± 1.16, -3.82 ± 1.40 | no [B2b_s0_x2 + B2b_s1] | no | not required by the rule (user-requested guards: own table) | not promoted | B2a_s0_x2 -4.37 ± 1.02 |
| B2c_s0_x2 | B2c (primary, of record) | rerun | 3841 | 18.117845 | -2.38 ± 1.43 | no | no | -3.17 ± 1.05 (z -3.01) | yes | -3.39 ± 1.23, -3.42 ± 0.93, -2.69 ± 1.18 | no [B2c_s0_x2 + B2c_s1] | no | not evaluated | not promoted | B2a_s0_x2 -3.24 ± 0.80 |
| B4f_s0_x2 | B4f (primary, of record) | rerun | 3841 | 18.118157 | +0.74 ± 1.06 | no | no | -0.05 ± 0.57 (z -0.08) | no | -0.27 ± 0.80, -0.30 ± 0.46, +0.43 ± 0.77 | no | no | not evaluated | not promoted | B2a_s0_x2 -0.12 ± 0.44 |
| B4f_s1_x2 | B4f (primary, of record) | rerun | 3841 | 18.118152 | +0.69 ± 1.01 | no | no | -0.10 ± 0.55 (z -0.18) | no | -0.32 ± 0.76, -0.35 ± 0.50, +0.38 ± 0.72 | see B4f_s0_x2 | - | not evaluated | n/a (replicate; the rung's result is B4f_s0_x2) | B2a_s1_x2 -0.22 ± 0.46 |
| B1d_m11_kl12000 — I4 (beta) companion, not of record (|Delta| < 0.5) | B1d | companion | 3841 | 18.117947 | -1.36 ± 1.38 | no | no | -2.15 ± 1.47 (z -1.47) | yes | -2.37 ± 1.52, -2.41 ± 1.57, -1.68 ± 1.46 | - | - | not evaluated | n/a (not used) | - |
| B1d_m12_kl12000 — I4 (beta) companion, not of record (|Delta| < 0.5) | B1d | companion | 3841 | 18.118152 | +0.69 ± 1.41 | no | no | -0.10 ± 1.36 (z -0.08) | no | -0.32 ± 1.40, -0.36 ± 1.40, +0.37 ± 1.44 | - | - | not evaluated | n/a (not used) | - |

Promotion is evaluated for the primaries' runs of record only; every other row prints n/a with its class (review B3). Multiplicity: the six pre-registered primaries (B1, B1d, B2b - B2a, B2c - B2a, B4f - B2a, B6c - B6a) are the basis of the multiple-testing accounting (A6 revised, point 6); every other row is exploratory, a comparator or a diagnostic and is reported as measured, not as a test (AUDIT 4.0).

*B1d, part (d):* replicated over starting networks (one teacher) - both B1d runs distil the same teacher (E5, one realisation) on the same grid; part (d) shows that the result does not depend on the start, it does not replicate E5.

B1 (E5, the teacher) vs mlp_std -0.83 ± 1.35; (a) no, (b) no, (c) yes. B1d − E5 (paired, the distillation loss; replaces the retained fraction): B1d_m11 -0.81 ± 0.43 (z -1.86), B1d_m12 +1.52 ± 0.82 (z +1.86).

## Primary comparisons (statement Q, I11; never combined with promotion)

| rung | row | pair used | Δ ± SE (z) | note | verdict: option (i), ruled on 26 Nov 2026 before the runs (commit `afc5f78`), confirmed by the user on 28 Nov 2026 after the data were seen | option (i) | option (iii) (decides nothing) | replication (i): seed 1 ≤ −2.5 / same sign / mean ≤ −5 / alt. ≤ −3 SE | p < 2 GeV | p ≥ 2 GeV | contained | side-leaking |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1d | seed row | B1d_m11 − mlp_std | -1.63 ± 1.42 (z -1.15) |  | | | | | -19.51 ± 13.24 | +0.31 ± 0.64 | -1.46 ± 1.68 | -2.13 ± 2.60 |
| B1d | seed row | B1d_m12 − mlp_std | +0.70 ± 1.44 (z +0.48) |  | | | | | +4.63 ± 13.44 | +0.27 ± 0.64 | +1.78 ± 1.72 | -2.42 ± 2.53 |
| B1d | two-seed mean (replicated over starting networks (one teacher)) | B1d_m11 − mlp_std + B1d_m12 − mlp_std | -0.47 ± 1.31 (z -0.36) |  | **does not count** | no | no | no / no / no / no | | | | |
| B2b | seed row | B2b_s0_x2 − B2a_s0_x2 (rerun pair) | -4.37 ± 1.02 (z -4.28) | between −3 and −5 | | | | | -12.15 ± 7.50 | -3.52 ± 0.79 | +2.20 ± 1.08 | -23.27 ± 2.44 |
| B2b | seed row | B2b_s1 − B2a_s1 | -4.61 ± 1.05 (z -4.37) | between −3 and −5 | | | | | -11.63 ± 7.60 | -3.85 ± 0.83 | +2.02 ± 1.11 | -23.69 ± 2.52 |
| B2b | two-seed mean | B2b_s0_x2 − B2a_s0_x2 + B2b_s1 − B2a_s1 (mixed original / rerun) | -4.49 ± 1.03 (z -4.36) | between −3 and −5 | **does not count** | no | yes | yes / yes / no / no | | | | |
| B2c | seed row | B2c_s0_x2 − B2a_s0_x2 (rerun pair) | -3.24 ± 0.80 (z -4.05) | between −3 and −5 | | | | | -10.72 ± 5.05 | -2.43 ± 0.70 | +2.65 ± 0.85 | -20.20 ± 1.89 |
| B2c | seed row | B2c_s1 − B2a_s1 | -3.32 ± 0.85 (z -3.91) | between −3 and −5 | | | | | -9.13 ± 5.30 | -2.69 ± 0.74 | +2.59 ± 0.90 | -20.34 ± 2.00 |
| B2c | two-seed mean | B2c_s0_x2 − B2a_s0_x2 + B2c_s1 − B2a_s1 (mixed original / rerun) | -3.28 ± 0.82 (z -4.01) | between −3 and −5 | **does not count** | no | yes | yes / yes / no / no | | | | |
| B4f | seed row | B4f_s0_x2 − B2a_s0_x2 (rerun pair) | -0.12 ± 0.44 (z -0.27) |  | | | | | -2.88 ± 3.98 | +0.18 ± 0.22 | -0.79 ± 0.55 | +1.81 ± 0.60 |
| B4f | seed row | B4f_s1_x2 − B2a_s1_x2 (rerun pair) | -0.22 ± 0.46 (z -0.49) |  | | | | | -3.74 ± 4.20 | +0.16 ± 0.22 | -0.41 ± 0.57 | +0.31 ± 0.63 |
| B4f | two-seed mean | B4f_s0_x2 − B2a_s0_x2 + B4f_s1_x2 − B2a_s1_x2 | -0.17 ± 0.44 (z -0.39) |  | **does not count** | no | no | no / yes / no / no | | | | |
| B6c | seed row | B6c_s0 − B6a_s0 | -4.22 ± 1.31 (z -3.24) | between −3 and −5 | **void** | | | | -32.72 ± 9.62 | -1.14 ± 1.00 | -6.89 ± 1.41 | +3.46 ± 3.02 |
| B6c | seed row | B6c_s1 − B6a_s1 | +9.19 ± 1.75 (z +5.25) |  | **void** | | | | +43.72 ± 13.91 | +5.45 ± 1.22 | -5.47 ± 1.95 | +51.40 ± 3.75 |
| B6c | two-seed mean | B6c_s0 − B6a_s0 + B6c_s1 − B6a_s1 | +2.48 ± 1.12 (z +2.21) |  | **void - the route control B6a missed its registered expectation (within ±2 of `mlp_std`; measured B6a_s0 +49.70 ± 5.31, B6a_s1 +50.08 ± 4.69); the paired SE does not hold the optimisation noise; no statement on capacity** | no | no | no / no / no / no | | | | |

Option (i) is the ruling (REVIEW.md 9.1, I11) - option (i), ruled on 26 Nov 2026 before the runs (commit `afc5f78`), confirmed by the user on 28 Nov 2026 after the data were seen; options (iii) and (ii) (the Δ ± SE columns) are printed beside it and decide nothing. Headers: (i) ≤ −5, ≤ −3 SE, replicated; (iii) ≤ −3, ≤ −2 SE, half −1.5, mean −3.

## Guards (bulk-restricted and other guard numbers; own table; J-a / J-b: three values)

| run | G-K Δ | G-K passed / resolved → verdict | G-bulk Δ (stratum) | G-bulk passed / resolved → verdict | report metric on stratum | G-region flagged share | G-region margin (z) | G-region passed / resolved → verdict | normalisation term | decomposition residual (run / mlp_std) | (e) | mass beyond zb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
No run of record met the promotion parts (a)-(c); no guard evaluation was required (AUDIT 4.2 note).

## Guards requested by the user for a finalist candidate (B2b); the promotion verdict of this rung is unchanged: not promoted

Request of 2026-11-28 (requested after the K = 64 result had been seen; diagnostics outside the promotion rule and outside the multiple-testing accounting): finalist candidate by the user's decision of 28 Nov 2026; not promoted by the rule of PLAN section 6. Runs of record B2b_s0_x2, B2b_s1; comparators of record B2a_s0_x2, B2a_s1 (pairs of record: B2b_s0_x2 − B2a_s0_x2; B2b_s1 − B2a_s1). These evaluations were not required by the rule (no run of record of the rung met promotion parts (a)-(c)); they decide nothing in the promotion or primary-comparison columns. Three values per guard as ruled (J-a, J-b). The registry rows of these evaluations - B2b_s0_x2 (2026-11-28T16:36:12+00:00), B2b_s1 (2026-11-28T16:38:41+00:00), B2a_s0_x2 (2026-11-28T16:38:47+00:00), B2a_s1 (2026-11-28T16:38:50+00:00) - are requested evaluations; their registry note reads "guard evaluation (AUDIT 4.2 note)" although they were not rule-driven (the registry is append-only). The verdicts printed for the comparators B2a_s0_x2, B2a_s1 against `mlp_std` are verdicts on a comparison without a gain and carry no meaning.

Model-level statement (against `mlp_std`):

| run | G-K Δ | G-K passed / resolved → verdict | G-bulk Δ (stratum) | G-bulk passed / resolved → verdict | report metric on stratum | G-region flagged share | G-region margin (z) | G-region passed / resolved → verdict | normalisation term | decomposition residual (run / mlp_std) | guards together | mass beyond zb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B2b_s0_x2 | -7.37 ± 1.53 | yes / yes → passed | -4.44 ± 1.59 | yes / yes → passed | -3.38 ± 1.62 | -0.34 | +2.95 ± 0.80 (z +3.67) | yes / yes → passed | +0.07 ± 0.03 | 1.0e-05 / 1.0e-05 | passed | 0.003112 |
| B2b_s1 | -7.77 ± 1.32 | yes / yes → passed | -4.87 ± 1.39 | yes / yes → passed | -3.57 ± 1.40 | -0.28 | +3.05 ± 0.69 (z +4.40) | yes / yes → passed | +0.00 ± 0.03 | 1.0e-05 / 1.0e-05 | passed | 0.003119 |
| B2a_s0_x2 | +0.89 ± 1.12 | no / no → undecided | +0.21 ± 1.11 | no / no → undecided | +0.65 ± 1.12 | -0.82 | -1.14 ± 0.55 (z -2.06) | no / yes → failed | +0.14 ± 0.03 | 1.1e-05 / 1.0e-05 | failed | 0.003105 |
| B2a_s1 | +0.95 ± 0.83 | no / no → undecided | +0.38 ± 0.83 | no / no → undecided | +0.64 ± 0.84 | -1.70 | -1.51 ± 0.41 (z -3.68) | no / yes → failed | +0.07 ± 0.03 | 1.1e-05 / 1.0e-05 | failed | 0.003113 |

Mechanism-level statement (the comparison with the comparator of record; the same construction with the comparator in the place of `mlp_std`):

| comparison | Δ (K = 64) | G-K Δ | G-K passed / resolved → verdict | G-bulk Δ (stratum) | G-bulk passed / resolved → verdict | report metric on stratum | G-region flagged share | G-region margin (z) | G-region passed / resolved → verdict | guards together |
|---|---|---|---|---|---|---|---|---|---|---|
| B2b_s0_x2 − B2a_s0_x2 | -4.37 ± 1.02 (z -4.28) | -8.26 ± 0.88 | yes / yes → passed | -4.65 ± 0.99 | yes / yes → passed | -4.03 ± 1.02 | -0.44 | +4.09 ± 0.50 (z +8.12) | yes / yes → passed | passed |
| B2b_s1 − B2a_s1 | -4.61 ± 1.05 (z -4.37) | -8.72 ± 0.93 | yes / yes → passed | -5.25 ± 1.03 | yes / yes → passed | -4.21 ± 1.05 | -0.49 | +4.56 ± 0.52 (z +8.84) | yes / yes → passed | passed |

Gate 1: **B2b_s0_x2** (replicate B2b_s1) - network finalist candidate designated by the user on 28 Nov 2026.

## 1-SE rule (B6; I17: per seed, then eligibility on both seeds)

- seed 0 (B6a: B6a_s0, B6b: B6b_s0, B6c: B6c_s0): best B6b, eligible ['B6b'], selected: void
- seed 1 (B6a: B6a_s1, B6b: B6b_s1, B6c: B6c_s1): best B6a, eligible ['B6a'], selected: void
- combined: **void - the route control B6a missed its registered expectation (within ±2 of `mlp_std`; measured B6a_s0 +49.70 ± 5.31, B6a_s1 +50.08 ± 4.69); the paired SE does not hold the optimisation noise; no statement on capacity**; eligible on both seeds []

## Listed for Gate 1 / for the user (not decided automatically)

- B2b_s0_x2: network finalist candidate designated by the user on 28 Nov 2026 (replicate: B2b_s1; promotion verdict of the rung unchanged: not promoted; guards in their own table)
- B6 (B6c − B6a and 1-SE): void - the route control B6a missed its registered expectation (within ±2 of `mlp_std`; measured B6a_s0 +49.70 ± 5.31, B6a_s1 +50.08 ± 4.69); the paired SE does not hold the optimisation noise; no statement on capacity (Gate 1, criterion I)

## B1d convergence (I4: option (beta), the user's decision of 28 Nov 2026)

The KL of every data-free fit as logged (initial, final and every steps/5 steps, 3 digits):
- B1d_m11: KL 8.6720e-04 -> 1.7081e-05 (6000 steps); trajectory 0: 8.672e-04, 1200: 5.044e-05, 2400: 2.786e-05, 3600: 2.227e-05, 4800: 1.936e-05
- B1d_m12: KL 6.8535e-04 -> 1.3618e-05 (6000 steps); trajectory 0: 6.853e-04, 1200: 3.408e-05, 2400: 2.292e-05, 3600: 1.817e-05, 4800: 1.539e-05
- B1d_m11_kl12000: KL 8.6720e-04 -> 1.2702e-05 (12000 steps); trajectory 0: 8.672e-04, 2400: 2.786e-05, 4800: 1.936e-05, 7200: 1.569e-05, 9600: 1.511e-05
- B1d_m12_kl12000: KL 6.8535e-04 -> 9.3855e-06 (12000 steps); trajectory 0: 6.853e-04, 2400: 2.292e-05, 4800: 1.539e-05, 7200: 1.234e-05, 9600: 1.052e-05

Option (beta): companions with 12,000 KL steps; the 6,000-step run is of record iff |Δ| < 0.5 (APPLIED: the user's decision of 28 Nov 2026):
- B1d_m11_kl12000 − B1d_m11: +0.27 ± 0.16 (z +1.68) -> of record: the 6000-step run
- B1d_m12_kl12000 − B1d_m12: -0.01 ± 0.17 (z -0.05) -> of record: the 6000-step run

## B3: EMA stream minus last iterate

- B2a_s0: +0.25 ± 0.37
- B2a_s1: -0.04 ± 0.15
- B2b_s0: +0.25 ± 0.36
- B2b_s1: -0.10 ± 0.19
- B2c_s0: +0.33 ± 0.36
- B2c_s1: -0.17 ± 0.15
- B3s_s0: +0.53 ± 0.51
- B3s_s1: +0.29 ± 0.47

## B-ceil (diagnostic)

| run | last iterate Δ mlp_std | trajectory minimum (step, mean − mlp_std mean, not paired) | train subset |
|---|---|---|---|
| Bceil_k1_wd0_f100 | +0.93 ± 0.59 | 300, +0.14 | 1.0 |
| Bceil_k1_wd1e-4_f100 | -0.44 ± 0.39 | 1400, -0.58 | 1.0 |
| Bceil_k6_wd0_f25 | +37.01 ± 3.53 | 100, +2.08 | 0.25 |
| Bceil_k6_wd0_f50 | +13.47 ± 2.22 | 100, +1.17 | 0.5 |
| Bceil_k6_wd0_f100 | +5.57 ± 1.37 | 100, +0.79 | 1.0 |
| Bceil_k6_wd1e-4_f25 | +2.37 ± 0.83 | 100, +0.35 | 0.25 |
| Bceil_k6_wd1e-4_f50 | -0.04 ± 0.63 | 1900, -0.19 | 0.5 |
| Bceil_k6_wd1e-4_f100 | -0.81 ± 0.42 | 1400, -1.01 | 1.0 |

## Status of every run (divergences, blocked runs)


## Convergence (AUDIT 4.0)

Definition (run_m2b_list.phase_converge, fixed before the data): the move is the endpoint difference of the validation mean over the last 1,000 steps, |val(last evaluation) − val(last evaluation at least 1,000 steps earlier)| (two evaluations); converged iff the move is below 0.5. Beside each move: the range (max − min) of the validation means of all evaluations inside that window, endpoints included (from the fit history; description, it decides nothing).

- B2b_s0: moved 1.49 over 1000 steps (range in the window 1.74, 5 evaluations) -> NOT converged, reruns ['B2b_s0_x2', 'B2a_s0_x2']
- B2b_s1: moved 0.26 over 1000 steps (range in the window 0.34, 5 evaluations) -> converged
- B2c_s0: moved 1.53 over 1000 steps (range in the window 1.77, 5 evaluations) -> NOT converged, reruns ['B2c_s0_x2', 'B2a_s0_x2']
- B2c_s1: moved 0.49 over 1000 steps (range in the window 0.59, 5 evaluations) -> converged
- B4f_s0: moved 2.25 over 1000 steps (range in the window 2.48, 5 evaluations) -> NOT converged, reruns ['B4f_s0_x2', 'B2a_s0_x2']
- B4f_s1: moved 0.89 over 1000 steps (range in the window 0.95, 5 evaluations) -> NOT converged, reruns ['B4f_s1_x2', 'B2a_s1_x2']
- B6c_s0: moved 0.19 over 1000 steps (range in the window 7.05, 5 evaluations) -> converged
- B6c_s1: moved 0.28 over 1000 steps (range in the window 16.29, 5 evaluations) -> converged

## Rulings applied (results/m2b_mlp/REVIEW.md section 9.1; one function each in this script)

- **I11** (ruled: two separate statements; option (i), ruled on 26 Nov 2026 before the runs (commit `afc5f78`), confirmed by the user on 28 Nov 2026 after the data were seen; `rule_primary_comparison (constant I11_READING)`): promotion of a model against mlp_std only; a primary comparison counts iff seed-0 Delta <= -5 and <= -3 SE with replication on the comparison; options (iii) and (ii) printed, deciding nothing
- **I12** (ruled [within]; `rule_better_than_b0`): paired SE against the per-event mean of the three controls, no between-seed term; Delta against each control and the controls' seed sd printed as description
- **I13** (ruled [within]; `rule_replication`): the Delta part only in both clauses: seed 1 <= -2.5 with the same sign, two-seed mean <= -5; the version with <= -3 SE is a labelled alternative; a disagreement goes to the user
- **I17** (ruled [within]; `rule_one_se`): per seed, then eligibility on both seeds; fewest weights among the eligible; none: to Gate 1
- **J-a** (ruled [within]; `rule_guard_part`): three values; unresolved = undecided (not promoted automatically, not rejected, Gate 1)
- **J-b** (ruled [within]; `rule_g_region`): passed iff main < 0 and mean(flagged - 0.5 main) >= 0; resolved at 2 SE; three values
- **B1d** (ruled [within]; `b1d_anomaly, B1D_REPLICATION_LABEL`): (d) on the two starts, labelled; B1d - E5 printed; a B1d run meeting (a)-(c) while E5 does not is an anomaly for Gate 1
- **I4** (decided by the user on 28 Nov 2026 (PLAN section 27): option (beta); `rule_b1d_convergence (constant I4_OPTION)`): (beta): companions with 12,000 KL steps (driver phase b1d_companions, not in the default list); the 6,000-step run is of record iff |Delta(12000 - 6000)| < 0.5, else the 12,000-step run; the KL trajectory of every B1d run is printed as under (alpha)
- **B6** (ruled at Gate 1 (results/gates/gate1_track_b.md, criterion I; finding A1); `rule_b6_void (constant B6_ROUTE_TOL)`): the primary comparison B6c - B6a and the 1-SE rule of B6 are void iff the route control B6a lies outside ±2 of mlp_std (its registered expectation) on either seed; the numbers stay printed, the verdict and the selection read void; no statement on capacity
