# Track A (M2A) Stage 2 - results on the machine of record

Stage `m2a_dist`, machine `h200-g1056-97b197a7`, stream `g1056-s12345-b128-iid-val731a1997@h200-g1056-97b197a7`, report code at commit `6663966410761db32b8a31add8796b0dcee0f45a` (clean clone: True). Approved Stage-1 results.json `b4d3e3d7842769cd...` (approved 2026-11-28T15:46:59Z by user (decisions of 26 Nov 2026: PLAN 20, 23, 24; recorded by the orchestrator); reading 'literal'). Validation only; deltas in 1e-4 nat per event, mean ± paired SE (n), through `sfm.provenance.paired_delta`.

## Content of A11 (user decisions of 26 Nov 2026, PLAN 20; REVIEW 10.5 R1)

- Computed kept-and-replicated list: ['A9', 'A9r']
- **User exclusion** (2026-11-26): **A9r does not enter A11** - User decision (PLAN 20; restated PLAN 23 item 2): A9 is the pre-registered primary; A9r is an exploratory variant of the same far-halo component that cannot be merged with it, and it carries a single-event fragility of about 1.0 nat on the short events.
- **Guard waiver** (2026-11-26): A9 enters under an explicit waiver of **G-region** for the class **low_abar** only, subject to Gate 1 - User decision (PLAN 20; confirmed in PLAN 23 item 1 and PLAN 24 after the short-event diagnostic and its independent check): A9 is the only replicated primary, passes G-K and G-bulk, improves the inner cells, and shows no gain in the normalisation term or the mass monitors; low_abar is by geometry where a backward-cone detector-frame halo has its support. The waiver is for the class low_abar only.
  - Stage 1, A9_s0 vs A2s_s0: G-region as registered FAILED: yes; flagged* share 0.165, margin +1.57 ± 0.41 (n 14950) -> within the waived class yes
  - Stage 1, A9_s1 vs A2s_s1: G-region as registered FAILED: yes; flagged* share 0.162, margin +1.58 ± 0.41 (n 14950) -> within the waived class yes
- **Content = computed list minus user exclusions: ['A9']** -> A11 = A2s + ['A9']; A11n: net version of A11; lr_net of record 0.001
- A11p: fitted; parameters of the [confirm] choices of REVIEW 11: short-event share 0.5, if the short events veto coefficients: fit_Z (approval file)
- Memory probe before the first k_train = 64 fit (REVIEW 10.5 R2): peak 1.91 GB for 205842 hits, limit 10.0 GB (cap 10.0) -> fits
- **Reproducibility (REVIEW 10.3 item 2):** A11 with this content is the same computation as the rung (same arguments, start, seed and schedule); the two runs are not a further replication of it, only seed 2 is new information. A11_s0 - A9_s0: max |Δ per event| 0.000e+00 nat, bit for bit: **yes**; A11_s1 - A9_s1: max |Δ per event| 0.000e+00 nat, bit for bit: **yes**

## Comparisons (REVIEW 10.4)

| comparison | run vs comparator | Δ (all events) | p<2GeV (n 1462) | p>=2GeV (n 13488) | contained (n 11096) | side-leaking (n 3854) | short (zb < 1221 mm) (n 166) | bulk (zb >= 1221 mm) (n 14784) |
|---|---|---|---|---|---|---|---|---|
| A11 - A2s | A11_s0 vs A2s_s0 | -4.67 ± 0.88 (n 14950) | -2.55 ± 3.69 (n 1462) | -4.90 ± 0.89 (n 13488) | -3.41 ± 0.89 (n 11096) | -8.27 ± 2.28 (n 3854) | +8.04 ± 7.24 (n 166) | -4.81 ± 0.89 (n 14784) |
| A11 - A2s | A11_s1 vs A2s_s1 | -4.66 ± 0.89 (n 14950) | -2.47 ± 3.72 (n 1462) | -4.89 ± 0.90 (n 13488) | -3.38 ± 0.90 (n 11096) | -8.33 ± 2.30 (n 3854) | +10.25 ± 7.31 (n 166) | -4.82 ± 0.90 (n 14784) |
| A11 - A2s | A11_s2 vs A2s_s2 | -4.70 ± 0.90 (n 14950) | -2.71 ± 3.71 (n 1462) | -4.92 ± 0.92 (n 13488) | -3.47 ± 0.91 (n 11096) | -8.24 ± 2.34 (n 3854) | +10.57 ± 7.39 (n 166) | -4.88 ± 0.91 (n 14784) |
| A11 - A2c | A11_s0 vs A2c_s0 | -4.51 ± 0.88 (n 14950) | -2.86 ± 3.64 (n 1462) | -4.69 ± 0.90 (n 13488) | -3.26 ± 0.89 (n 11096) | -8.09 ± 2.27 (n 3854) | +20.18 ± 7.73 (n 166) | -4.78 ± 0.89 (n 14784) |
| A11 - A2c | A11_s1 vs A2c_s1 | -4.52 ± 0.89 (n 14950) | -2.88 ± 3.69 (n 1462) | -4.70 ± 0.90 (n 13488) | -3.25 ± 0.90 (n 11096) | -8.19 ± 2.29 (n 3854) | +21.80 ± 7.77 (n 166) | -4.82 ± 0.90 (n 14784) |
| A11 - A2c | A11_s2 vs None | **no matched control exists for seed 2** | | | | | | |
| A11 - A9 (reproducibility) | A11_s0 vs A9_s0 | +0.00 ± 0.00 (n 14950) | +0.00 ± 0.00 (n 1462) | +0.00 ± 0.00 (n 13488) | +0.00 ± 0.00 (n 11096) | +0.00 ± 0.00 (n 3854) | +0.00 ± 0.00 (n 166) | +0.00 ± 0.00 (n 14784) |
| A11 - A9 (reproducibility) | A11_s1 vs A9_s1 | +0.00 ± 0.00 (n 14950) | +0.00 ± 0.00 (n 1462) | +0.00 ± 0.00 (n 13488) | +0.00 ± 0.00 (n 11096) | +0.00 ± 0.00 (n 3854) | +0.00 ± 0.00 (n 166) | +0.00 ± 0.00 (n 14784) |
| A11k - A11 | A11k_s0 vs A11_s0 | -4.76 ± 0.94 (n 14950) | -23.61 ± 6.43 (n 1462) | -2.72 ± 0.78 (n 13488) | +2.08 ± 1.00 (n 11096) | -24.47 ± 2.22 (n 3854) | -21.13 ± 17.24 (n 166) | -4.58 ± 0.94 (n 14784) |
| A11k - A2s | A11k_s0 vs A2s_s0 | -9.43 ± 1.30 (n 14950) | -26.16 ± 7.51 (n 1462) | -7.62 ± 1.19 (n 13488) | -1.34 ± 1.35 (n 11096) | -32.74 ± 3.20 (n 3854) | -13.09 ± 19.28 (n 166) | -9.39 ± 1.30 (n 14784) |
| A11k - A11 | A11k_s1 vs A11_s1 | -4.79 ± 0.98 (n 14950) | -25.71 ± 6.80 (n 1462) | -2.53 ± 0.79 (n 13488) | +2.06 ± 1.04 (n 11096) | -24.54 ± 2.30 (n 3854) | -22.26 ± 18.06 (n 166) | -4.60 ± 0.97 (n 14784) |
| A11k - A2s | A11k_s1 vs A2s_s1 | -9.45 ± 1.33 (n 14950) | -28.18 ± 7.84 (n 1462) | -7.42 ± 1.21 (n 13488) | -1.32 ± 1.39 (n 11096) | -32.87 ± 3.27 (n 3854) | -12.02 ± 20.12 (n 166) | -9.42 ± 1.33 (n 14784) |
| A11p - A11 | A11p_s0 vs A11_s0 | +0.07 ± 0.07 (n 14950) | -0.02 ± 0.57 (n 1462) | +0.08 ± 0.05 (n 13488) | +0.10 ± 0.09 (n 11096) | -0.05 ± 0.12 (n 3854) | -2.06 ± 2.27 (n 166) | +0.09 ± 0.07 (n 14784) |
| A11p - A2s | A11p_s0 vs A2s_s0 | -4.60 ± 0.90 (n 14950) | -2.57 ± 3.81 (n 1462) | -4.82 ± 0.90 (n 13488) | -3.31 ± 0.90 (n 11096) | -8.32 ± 2.30 (n 3854) | +5.98 ± 7.56 (n 166) | -4.72 ± 0.90 (n 14784) |
| A11p - A2c | A11p_s0 vs A2c_s0 | -4.44 ± 0.89 (n 14950) | -2.89 ± 3.75 (n 1462) | -4.61 ± 0.90 (n 13488) | -3.16 ± 0.90 (n 11096) | -8.14 ± 2.29 (n 3854) | +18.12 ± 7.87 (n 166) | -4.69 ± 0.90 (n 14784) |
| A11p - A11 | A11p_s1 vs A11_s1 | +0.05 ± 0.07 (n 14950) | -0.21 ± 0.58 (n 1462) | +0.08 ± 0.05 (n 13488) | +0.09 ± 0.09 (n 11096) | -0.05 ± 0.11 (n 3854) | -2.57 ± 2.16 (n 166) | +0.08 ± 0.07 (n 14784) |
| A11p - A2s | A11p_s1 vs A2s_s1 | -4.61 ± 0.90 (n 14950) | -2.68 ± 3.84 (n 1462) | -4.81 ± 0.91 (n 13488) | -3.30 ± 0.91 (n 11096) | -8.37 ± 2.32 (n 3854) | +7.68 ± 7.68 (n 166) | -4.74 ± 0.91 (n 14784) |
| A11p - A2c | A11p_s1 vs A2c_s1 | -4.47 ± 0.90 (n 14950) | -3.09 ± 3.79 (n 1462) | -4.62 ± 0.91 (n 13488) | -3.16 ± 0.91 (n 11096) | -8.23 ± 2.31 (n 3854) | +19.23 ± 7.94 (n 166) | -4.74 ± 0.91 (n 14784) |
| A11n - A2n (in force) | A11n_s0 vs A2n_s0 | -5.15 ± 1.00 (n 14950) | -1.62 ± 3.14 (n 1462) | -5.54 ± 1.05 (n 13488) | -4.14 ± 0.97 (n 11096) | -8.06 ± 2.69 (n 3854) | +19.38 ± 12.37 (n 166) | -5.43 ± 1.00 (n 14784) |
| A11n - A11 | A11n_s0 vs A11_s0 | +1.63 ± 1.18 (n 14950) | +10.16 ± 9.11 (n 1462) | +0.70 ± 0.86 (n 13488) | +3.53 ± 1.45 (n 11096) | -3.86 ± 1.87 (n 3854) | -31.97 ± 18.80 (n 166) | +2.00 ± 1.17 (n 14784) |
| A11n - A2n (in force) | A11n_s1 vs A2n_s1 | -5.07 ± 0.97 (n 14950) | -2.12 ± 2.98 (n 1462) | -5.39 ± 1.02 (n 13488) | -3.64 ± 0.93 (n 11096) | -9.17 ± 2.65 (n 3854) | +11.97 ± 12.26 (n 166) | -5.26 ± 0.97 (n 14784) |
| A11n - A11 | A11n_s1 vs A11_s1 | +1.66 ± 1.22 (n 14950) | +8.93 ± 8.75 (n 1462) | +0.87 ± 0.96 (n 13488) | +4.78 ± 1.47 (n 11096) | -7.33 ± 2.09 (n 3854) | -27.45 ± 18.85 (n 166) | +1.99 ± 1.22 (n 14784) |
| A2s - formula | A2s_s0 vs formula | +2.49 ± 0.82 (n 14950) | +11.91 ± 4.91 (n 1462) | +1.46 ± 0.74 (n 13488) | +0.90 ± 0.96 (n 11096) | +7.04 ± 1.57 (n 3854) | +60.77 ± 13.36 (n 166) | +1.83 ± 0.82 (n 14784) |
| A2s - formula | A2s_s1 vs formula | +2.39 ± 0.82 (n 14950) | +12.26 ± 5.04 (n 1462) | +1.32 ± 0.72 (n 13488) | -1.27 ± 0.96 (n 11096) | +12.91 ± 1.56 (n 3854) | +49.56 ± 13.44 (n 166) | +1.86 ± 0.81 (n 14784) |
| A2s - formula | A2s_s2 vs formula | +2.61 ± 0.77 (n 14950) | +13.50 ± 4.99 (n 1462) | +1.43 ± 0.66 (n 13488) | +0.76 ± 0.91 (n 11096) | +7.92 ± 1.44 (n 3854) | +67.55 ± 13.19 (n 166) | +1.88 ± 0.76 (n 14784) |
| A11 - formula | A11_s0 vs formula | -2.18 ± 1.26 (n 14950) | +9.37 ± 6.32 (n 1462) | -3.43 ± 1.22 (n 13488) | -2.51 ± 1.36 (n 11096) | -1.23 ± 2.94 (n 3854) | +68.81 ± 15.37 (n 166) | -2.98 ± 1.27 (n 14784) |
| A11 - formula | A11_s1 vs formula | -2.27 ± 1.26 (n 14950) | +9.79 ± 6.42 (n 1462) | -3.57 ± 1.21 (n 13488) | -4.65 ± 1.35 (n 11096) | +4.59 ± 2.92 (n 3854) | +59.81 ± 15.22 (n 166) | -2.96 ± 1.26 (n 14784) |
| A11 - formula | A11_s2 vs formula | -2.10 ± 1.23 (n 14950) | +10.78 ± 6.39 (n 1462) | -3.49 ± 1.17 (n 13488) | -2.71 ± 1.32 (n 11096) | -0.32 ± 2.87 (n 3854) | +78.12 ± 15.27 (n 166) | -3.00 ± 1.23 (n 14784) |
| A11k - formula | A11k_s0 vs formula | -6.95 ± 1.41 (n 14950) | -14.24 ± 7.67 (n 1462) | -6.16 ± 1.32 (n 13488) | -0.43 ± 1.51 (n 11096) | -25.70 ± 3.32 (n 3854) | +47.68 ± 20.26 (n 166) | -7.56 ± 1.41 (n 14784) |
| A11k - formula | A11k_s1 vs formula | -7.06 ± 1.45 (n 14950) | -15.92 ± 8.03 (n 1462) | -6.10 ± 1.35 (n 13488) | -2.58 ± 1.55 (n 11096) | -19.95 ± 3.39 (n 3854) | +37.55 ± 20.66 (n 166) | -7.56 ± 1.45 (n 14784) |
| A11p - formula | A11p_s0 vs formula | -2.12 ± 1.27 (n 14950) | +9.35 ± 6.43 (n 1462) | -3.36 ± 1.23 (n 13488) | -2.41 ± 1.37 (n 11096) | -1.28 ± 2.96 (n 3854) | +66.75 ± 15.16 (n 166) | -2.89 ± 1.28 (n 14784) |
| A11p - formula | A11p_s1 vs formula | -2.22 ± 1.27 (n 14950) | +9.58 ± 6.53 (n 1462) | -3.49 ± 1.21 (n 13488) | -4.56 ± 1.36 (n 11096) | +4.54 ± 2.94 (n 3854) | +57.24 ± 15.05 (n 166) | -2.88 ± 1.27 (n 14784) |
| A11n - formula | A11n_s0 vs formula | -0.55 ± 1.68 (n 14950) | +19.53 ± 10.34 (n 1462) | -2.73 ± 1.48 (n 13488) | +1.02 ± 1.88 (n 11096) | -5.09 ± 3.60 (n 3854) | +36.84 ± 24.14 (n 166) | -0.97 ± 1.67 (n 14784) |
| A11n - formula | A11n_s1 vs formula | -0.61 ± 1.69 (n 14950) | +18.72 ± 10.30 (n 1462) | -2.70 ± 1.50 (n 13488) | +0.14 ± 1.89 (n 11096) | -2.74 ± 3.66 (n 3854) | +32.36 ± 23.48 (n 166) | -0.98 ± 1.69 (n 14784) |

## Finalist (REVIEW 10.4)

REVIEW 10.4: candidates A2s, A11, A11k and A11p (A11p only if accepted without hurting the short events); for each of the seeds 0 and 1 sfm.stats.one_se_select on the candidates' registered arrays of that seed (best = lowest mean; eligible if Δ < SE, strict); a candidate is eligible if it is eligible on both seeds; the finalist is the eligible candidate with the fewest constants, ties to the lower two-seed mean. No candidate eligible on both seeds: no automatic finalist (the table goes to the user). A11n is not a candidate (PLAN 23 item 6): the table is printed once more with A11n for information, and the report escalates to the user at Gate 1 if A11n beats every polynomial candidate by more than 1 SE on both seeds.

**candidates:** ['A2s', 'A11', 'A11k', 'A11p'] (not candidates / incomplete: [])

seed 0:

| candidate | k | mean | Δ vs best | SE | within 1 SE | best |
|---|---|---|---|---|---|---|
| A2s | 101 | 18.120656 | +9.43 | 1.30 | no | no |
| A11 | 104 | 18.120189 | +4.76 | 0.94 | no | no |
| A11k | 104 | 18.119713 | +0.00 | 0.00 | yes | yes |
| A11p | 99 | 18.120196 | +4.83 | 0.95 | no | no |

seed 1:

| candidate | k | mean | Δ vs best | SE | within 1 SE | best |
|---|---|---|---|---|---|---|
| A2s | 101 | 18.120646 | +9.45 | 1.33 | no | no |
| A11 | 104 | 18.120181 | +4.79 | 0.98 | no | no |
| A11k | 104 | 18.119701 | +0.00 | 0.00 | yes | yes |
| A11p | 99 | 18.120186 | +4.85 | 0.98 | no | no |

eligible on both seeds: ['A11k'] -> finalist: **A11k**

**with A11n:** ['A2s', 'A11', 'A11k', 'A11p', 'A11n'] (not candidates / incomplete: [])

seed 0:

| candidate | k | mean | Δ vs best | SE | within 1 SE | best |
|---|---|---|---|---|---|---|
| A2s | 101 | 18.120656 | +9.43 | 1.30 | no | no |
| A11 | 104 | 18.120189 | +4.76 | 0.94 | no | no |
| A11k | 104 | 18.119713 | +0.00 | 0.00 | yes | yes |
| A11p | 99 | 18.120196 | +4.83 | 0.95 | no | no |
| A11n | 718 | 18.120352 | +6.39 | 1.50 | no | no |

seed 1:

| candidate | k | mean | Δ vs best | SE | within 1 SE | best |
|---|---|---|---|---|---|---|
| A2s | 101 | 18.120646 | +9.45 | 1.33 | no | no |
| A11 | 104 | 18.120181 | +4.79 | 0.98 | no | no |
| A11k | 104 | 18.119701 | +0.00 | 0.00 | yes | yes |
| A11p | 99 | 18.120186 | +4.85 | 0.98 | no | no |
| A11n | 718 | 18.120347 | +6.46 | 1.56 | no | no |

eligible on both seeds: ['A11k'] -> finalist: **A11k**

A11n against every polynomial candidate (PLAN 23 item 6; beats = Δ < -1 SE): A2s s0: -3.04 ± 1.48 (n 14950) beats; A2s s1: -3.00 ± 1.50 (n 14950) beats; A11 s0: +1.63 ± 1.18 (n 14950) does not beat; A11 s1: +1.66 ± 1.22 (n 14950) does not beat; A11k s0: +6.39 ± 1.50 (n 14950) does not beat; A11k s1: +6.46 ± 1.56 (n 14950) does not beat; A11p s0: +1.56 ± 1.20 (n 14950) does not beat; A11p s1: +1.61 ± 1.24 (n 14950) does not beat

## 'Cleaner' against the legacy formula

Legacy formula: k = 101, validation mean on this machine 18.120407 (reference array `<out>/shape-form-martin/results/machines/h200-g1056-97b197a7/refsets/g1056-s12345-b128-iid-val731a1997`). 'cleaner' (AUDIT 4.1 Stage 2; REVIEW 10.4; PLAN 20: the legacy formula stays the fallback comparator), against THIS machine's reference array of the legacy formula (k = 101): (c1) better by at least 3: Δ_0 <= -3e-4, with the replication rule of AUDIT 4.0 in its literal reading: Δ_1 <= -1.5e-4 and (Δ_0 + Δ_1)/2 <= -3e-4; or (c2) k <= 90 (0.9 x 101: at least 10 % fewer constants) and equal NLL against the formula on both seeds (Δ_s <= +1 SE_s and Δ_s < +1e-4). Seeds 0 and 1; seed 2 of A11 is reported and decides nothing.

| rung | k | Δ vs formula s0 | Δ vs formula s1 | (c1) Δ_0 <= -3, Δ_1 <= -1.5, mean <= -3 | (c2) k <= 90 and equal NLL s0 / s1 | cleaner |
|---|---|---|---|---|---|---|
| A11 | 104 | -2.18 ± 1.26 (n 14950) | -2.27 ± 1.26 (n 14950) | no (no, yes, no; mean -2.22) | no (no; yes / yes) | **no** |
| A11k | 104 | -6.95 ± 1.41 (n 14950) | -7.06 ± 1.45 (n 14950) | yes (yes, yes, yes; mean -7.00) | no (no; yes / yes) | **yes** |
| A11p | 99 | -2.12 ± 1.27 (n 14950) | -2.22 ± 1.27 (n 14950) | no (no, yes, no; mean -2.17) | no (no; yes / yes) | **no** |
| A11n | 718 | -0.55 ± 1.68 (n 14950) | -0.61 ± 1.69 (n 14950) | no (no, no, no; mean -0.58) | no (no; yes / yes) | **no** |

The finalist A11k is cleaner than the legacy formula by (c1); Gate 1 decides.

## A11p (REVIEW 11)

Screen `a11p/screen.json` (SHA-256 `e784e4d1427dbcdb...`): 58 candidates; threshold Q_j < 0.2e-4 nat; short events f_tr Q^S_j < 0.10e-4 nat (share 0.5). Z_0 (registered condition alone, both seeds): 6; **Z (with the short-event condition): 5**; vetoed by the short events (Z_0 minus Z): [['logit_far', 3]]. k 104 -> 99.
- seed 0: sum of Q_j over Z 0.334e-4; joint cost before the refit J +0.229e-4, J^S +47.851e-4
- seed 1: sum of Q_j over Z 0.330e-4; joint cost before the refit J +0.259e-4, J^S +46.436e-4
- autodiff check of H_j (REVIEW 11.2; 256 training events, the most resolved candidates): passed **yes** (tolerance 0.02, finite comparisons 3): logit_tr[1]: autodiff 0.03847, second difference 0.0385 (rel. 6.8e-04); s_R[1]: autodiff non-finite, second difference 0.04659 (rel. non-finite); log_R[1]: autodiff non-finite, second difference 0.2356 (rel. non-finite); logit_tr[2]: autodiff 0.02887, second difference 0.0289 (rel. 8.8e-04); log_w2[1]: autodiff 0.01001, second difference 0.0101 (rel. 8.9e-03)
- reduced degrees: s_1 0, sp_z 1, logit_end 1

Seed 0 (A11_s0; n_train 69783, short 678, f_tr 0.009716):

| row | k | c | h | H | Q (1e-4) | -g c (1e-4) | H^S | Q^S (1e-4) | f_tr Q^S (1e-4) | pass reg. | pass short |
|---|---|---|---|---|---|---|---|---|---|---|---|
| zs | 3 | 7.056 | 0.706 | 1.959e-06 | 0.4877 | +0.0334 | -1.068e-06 | 0.266 | 0.0026 | no | yes |
| zs | 2 | 21.88 | 2.19 | 2.409e-06 | 5.7689 | +0.0718 | -1.365e-06 | 3.269 | 0.0318 | no | yes |
| zs | 1 | 48.1 | 4.81 | 3.14e-06 | 36.3283 | -0.2266 | -1.956e-06 | 22.636 | 0.2199 | no | no |
| log_w1 | 3 | 0.1946 | 0.0195 | 0.009144 | 1.7320 | +0.0193 | -0.004686 | 0.888 | 0.0086 | no | yes |
| log_w1 | 2 | -0.1207 | 0.0121 | 0.0111 | 0.8087 | +0.0245 | -0.005223 | 0.380 | 0.0037 | no | yes |
| log_w1 | 1 | -0.7576 | 0.0758 | 0.01447 | 41.5173 | +0.0037 | -0.006741 | 19.344 | 0.1879 | no | no |
| log_ell | 3 | 0.7456 | 0.0746 | 0.0006562 | 1.8239 | +0.1501 | -0.01108 | 30.802 | 0.2993 | no | no |
| log_ell | 2 | 1.571 | 0.157 | 0.0007697 | 9.4964 | +0.3039 | -0.01393 | 171.814 | 1.6693 | no | no |
| log_ell | 1 | 1.494 | 0.149 | 0.0009327 | 10.4105 | +0.2447 | -0.01862 | 207.836 | 2.0193 | no | no |
| log_w2 | 3 | -0.1543 | 0.0154 | 0.002879 | 0.3428 | -0.0315 | 0.02024 | 2.410 | 0.0234 | no | yes |
| log_w2 | 2 | -0.06948 | 0.00695 | 0.00509 | 0.1229 | -0.0321 | 0.03298 | 0.796 | 0.0077 | yes | yes |
| log_w2 | 1 | 2.241 | 0.224 | 0.01122 | 281.7430 | +6.4575 | 0.06724 | 1689.083 | 16.4108 | no | no |
| kappa | 3 | 0.2434 | 0.0243 | 0.01566 | 4.6366 | +0.2944 | 0.009827 | 2.910 | 0.0283 | no | yes |
| kappa | 2 | -0.1366 | 0.0137 | 0.01936 | 1.8073 | -0.1988 | 0.01371 | 1.279 | 0.0124 | no | yes |
| kappa | 1 | -0.29 | 0.029 | 0.02552 | 10.7279 | -0.5102 | 0.01607 | 6.754 | 0.0656 | no | yes |
| log_sig | 3 | -0.3413 | 0.0341 | 0.001387 | 0.8079 | +0.1566 | 0.002966 | 1.727 | 0.0168 | no | yes |
| log_sig | 2 | -0.05213 | 0.00521 | 0.001651 | 0.0224 | +0.0258 | 0.002432 | 0.033 | 0.0003 | yes | yes |
| log_sig | 1 | -0.3808 | 0.0381 | 0.002683 | 1.9450 | +0.1964 | -0.000391 | 0.283 | 0.0028 | no | yes |
| s_sig | 2 | 1.233 | 0.123 | 0.0001289 | 0.9795 | -0.3032 | 0.003491 | 26.535 | 0.2578 | no | no |
| s_sig | 1 | 2.622 | 0.262 | 0.0001727 | 5.9387 | -0.5805 | 0.004619 | 158.837 | 1.5432 | no | no |
| log_R | 3 | 0.3808 | 0.0381 | 0.1212 | 87.8791 | -1.9686 | -0.04008 | 29.053 | 0.2823 | no | no |
| log_R | 2 | 0.08305 | 0.00831 | 0.1541 | 5.3150 | -0.5911 | -0.0491 | 1.694 | 0.0165 | no | yes |
| log_R | 1 | -0.583 | 0.0583 | 0.2123 | 360.8582 | +4.9787 | -0.06735 | 114.474 | 1.1122 | no | no |
| s_R | 2 | 0.04229 | 0.00423 | 0.03117 | 0.2787 | -0.0758 | -0.02619 | 0.234 | 0.0023 | no | yes |
| s_R | 1 | -1.934 | 0.193 | 0.04238 | 792.2696 | +4.3497 | -0.04164 | 778.495 | 7.5637 | no | no |
| s_lam | 2 | -0.5339 | 0.0534 | 0.001908 | 2.7190 | +0.1554 | 0.06981 | 99.480 | 0.9665 | no | no |
| s_lam | 1 | -0.6356 | 0.0636 | 0.002268 | 4.5814 | +0.0929 | 0.08559 | 172.872 | 1.6796 | no | no |
| logit_1 | 3 | 0.8921 | 0.0892 | 0.0002417 | 0.9616 | -0.0001 | -0.004171 | 16.600 | 0.1613 | no | no |
| logit_1 | 2 | 0.6859 | 0.0686 | 0.0002993 | 0.7042 | -0.0137 | -0.005242 | 12.331 | 0.1198 | no | no |
| logit_1 | 1 | -3.63 | 0.363 | 0.0004253 | 28.0142 | +1.0890 | -0.006692 | 440.794 | 4.2827 | no | no |
| s_1 | 2 | 0.4136 | 0.0414 | 4.387e-05 | 0.0375 | -0.0140 | -0.002255 | 1.928 | 0.0187 | yes | yes |
| s_1 | 1 | 0.6123 | 0.0612 | 5.751e-05 | 0.1078 | -0.0219 | -0.003031 | 5.681 | 0.0552 | yes | yes |
| logit_2 | 3 | 0.4002 | 0.04 | 0.001664 | 1.3326 | +0.1240 | -0.0001976 | 0.158 | 0.0015 | no | yes |
| logit_2 | 2 | -0.9041 | 0.0904 | 0.001965 | 8.0324 | -0.2892 | -0.001698 | 6.939 | 0.0674 | no | yes |
| logit_2 | 1 | 0.2707 | 0.0271 | 0.002375 | 0.8699 | +0.0900 | -0.004739 | 1.736 | 0.0169 | no | yes |
| s_2 | 2 | -1.562 | 0.156 | 0.00135 | 16.4593 | -0.2119 | 0.001215 | 14.814 | 0.1439 | no | no |
| s_2 | 1 | -1.405 | 0.141 | 0.001604 | 15.8449 | -0.0584 | -0.0003734 | 3.687 | 0.0358 | no | yes |
| logit_sp | 3 | 0.2297 | 0.023 | 0.005412 | 1.4279 | +0.0143 | 0.007695 | 2.030 | 0.0197 | no | yes |
| logit_sp | 2 | -0.02416 | 0.00242 | 0.007437 | 0.0217 | +0.0019 | 0.003373 | 0.010 | 0.0001 | yes | yes |
| logit_sp | 1 | -1.98 | 0.198 | 0.01041 | 203.9370 | +1.3236 | 0.01537 | 301.138 | 2.9258 | no | no |
| sp_z | 2 | -0.02016 | 0.00202 | -0.0002926 | 0.0006 | -0.0026 | 0.02388 | 0.049 | 0.0005 | yes | yes |
| sp_z | 1 | 0.7652 | 0.0765 | 0.0007913 | 2.3166 | -0.1568 | 0.0009332 | 2.732 | 0.0265 | no | yes |
| log_sp_sz | 2 | -1.199 | 0.12 | 8.515e-05 | 0.6125 | -0.1371 | 0.0002371 | 1.706 | 0.0166 | no | yes |
| log_sp_sz | 1 | 0.3599 | 0.036 | 0.0002009 | 0.1301 | -0.1069 | 0.0007861 | 0.509 | 0.0049 | yes | yes |
| log_sp_sr | 2 | -0.1688 | 0.0169 | 0.009056 | 1.2895 | -0.1211 | 0.0186 | 2.649 | 0.0257 | no | yes |
| log_sp_sr | 1 | 0.1991 | 0.0199 | 0.01423 | 2.8195 | +0.2756 | 0.02718 | 5.387 | 0.0523 | no | yes |
| logit_tr | 3 | -0.2881 | 0.0288 | 0.02179 | 9.0417 | -0.3971 | 0.03078 | 12.769 | 0.1241 | no | no |
| logit_tr | 2 | 1.522 | 0.152 | 0.02748 | 318.2903 | +0.6299 | 0.03936 | 455.988 | 4.4303 | no | no |
| logit_tr | 1 | -2.203 | 0.22 | 0.0377 | 914.5369 | +3.1964 | 0.05495 | 1333.176 | 12.9529 | no | no |
| logit_far | 3 | -0.5317 | 0.0532 | 6.625e-05 | 0.0936 | +0.0881 | -0.00776 | 10.967 | 0.1066 | yes | no |
| logit_far | 2 | -0.818 | 0.0818 | 9.042e-05 | 0.3025 | +0.1350 | -0.01041 | 34.841 | 0.3385 | no | no |
| logit_far | 1 | 1.106 | 0.111 | 0.0001424 | 0.8708 | -0.1009 | -0.01519 | 92.867 | 0.9023 | no | no |
| logit_end | 3 | 1.392 | 0.139 | 1.51e-05 | 0.1464 | +0.0085 | 7.113e-06 | 0.069 | 0.0007 | yes | yes |
| logit_end | 2 | 0.5722 | 0.0572 | 2.571e-05 | 0.0421 | +0.0243 | 3.007e-06 | 0.005 | 0.0000 | yes | yes |
| logit_end | 1 | -8.071 | 0.807 | 6.228e-05 | 20.2838 | +0.6146 | -7.256e-06 | 2.363 | 0.0230 | no | yes |
| logit_th | 3 | -4.366 | 0.437 | 3.508e-05 | 3.3441 | +0.4814 | 5.179e-05 | 4.937 | 0.0480 | no | yes |
| logit_th | 2 | -3.698 | 0.37 | 8.309e-05 | 5.6816 | +0.1120 | 0.0001163 | 7.949 | 0.0772 | no | yes |
| logit_th | 1 | 3.465 | 0.347 | 0.0002477 | 14.8707 | +0.1311 | 0.0003056 | 18.346 | 0.1782 | no | no |

Seed 1 (A11_s1; n_train 69783, short 678, f_tr 0.009716):

| row | k | c | h | H | Q (1e-4) | -g c (1e-4) | H^S | Q^S (1e-4) | f_tr Q^S (1e-4) | pass reg. | pass short |
|---|---|---|---|---|---|---|---|---|---|---|---|
| zs | 3 | 7.067 | 0.707 | 1.986e-06 | 0.4959 | -0.1065 | -1.402e-06 | 0.350 | 0.0034 | no | yes |
| zs | 2 | 21.89 | 2.19 | 2.43e-06 | 5.8225 | -0.4300 | -1.419e-06 | 3.401 | 0.0330 | no | yes |
| zs | 1 | 48.11 | 4.81 | 3.162e-06 | 36.5953 | -1.5239 | -1.958e-06 | 22.656 | 0.2201 | no | no |
| log_w1 | 3 | 0.1895 | 0.019 | 0.009231 | 1.6575 | +0.0437 | -0.00508 | 0.912 | 0.0089 | no | yes |
| log_w1 | 2 | -0.1223 | 0.0122 | 0.01115 | 0.8330 | +0.0133 | -0.006729 | 0.503 | 0.0049 | no | yes |
| log_w1 | 1 | -0.7615 | 0.0762 | 0.01451 | 42.0827 | -0.0059 | -0.006783 | 19.668 | 0.1911 | no | no |
| log_ell | 3 | 0.7514 | 0.0751 | 0.0006816 | 1.9241 | -0.2129 | -0.01102 | 31.116 | 0.3023 | no | no |
| log_ell | 2 | 1.575 | 0.158 | 0.0008036 | 9.9684 | -0.5620 | -0.01376 | 170.687 | 1.6584 | no | no |
| log_ell | 1 | 1.499 | 0.15 | 0.0009773 | 10.9786 | -0.7153 | -0.01842 | 206.902 | 2.0102 | no | no |
| log_w2 | 3 | -0.1542 | 0.0154 | 0.002786 | 0.3313 | +0.1493 | 0.01921 | 2.284 | 0.0222 | no | yes |
| log_w2 | 2 | -0.06807 | 0.00681 | 0.004698 | 0.1088 | +0.0765 | 0.03325 | 0.770 | 0.0075 | yes | yes |
| log_w2 | 1 | 2.246 | 0.225 | 0.01087 | 274.2094 | +1.3285 | 0.06557 | 1654.376 | 16.0736 | no | no |
| kappa | 3 | 0.2454 | 0.0245 | 0.0157 | 4.7274 | -0.3233 | 0.009598 | 2.889 | 0.0281 | no | yes |
| kappa | 2 | -0.1356 | 0.0136 | 0.0194 | 1.7826 | +0.2028 | 0.01182 | 1.086 | 0.0105 | no | yes |
| kappa | 1 | -0.2894 | 0.0289 | 0.02567 | 10.7476 | +0.5255 | 0.01575 | 6.596 | 0.0641 | no | yes |
| log_sig | 3 | -0.352 | 0.0352 | 0.001407 | 0.8718 | +0.0661 | 0.002637 | 1.634 | 0.0159 | no | yes |
| log_sig | 2 | -0.03767 | 0.00377 | 0.002468 | 0.0175 | +0.0061 | -0.004659 | 0.033 | 0.0003 | yes | yes |
| log_sig | 1 | -0.3921 | 0.0392 | 0.002699 | 2.0746 | +0.0420 | -0.001051 | 0.808 | 0.0079 | no | yes |
| s_sig | 2 | 1.222 | 0.122 | 0.0001309 | 0.9782 | -0.2224 | 0.00347 | 25.926 | 0.2519 | no | no |
| s_sig | 1 | 2.632 | 0.263 | 0.0001756 | 6.0838 | -0.3762 | 0.004577 | 158.579 | 1.5407 | no | no |
| log_R | 3 | 0.3824 | 0.0382 | 0.1214 | 88.7845 | -0.9940 | -0.04011 | 29.335 | 0.2850 | no | no |
| log_R | 2 | 0.08274 | 0.00827 | 0.1544 | 5.2863 | -0.3359 | -0.05318 | 1.820 | 0.0177 | no | yes |
| log_R | 1 | -0.5836 | 0.0584 | 0.2126 | 362.0403 | +2.7894 | -0.06737 | 114.741 | 1.1148 | no | no |
| s_R | 2 | 0.0369 | 0.00369 | 0.03039 | 0.2069 | -0.0315 | -0.0434 | 0.295 | 0.0029 | no | yes |
| s_R | 1 | -1.935 | 0.193 | 0.04242 | 794.0654 | +2.2463 | -0.04159 | 778.611 | 7.5649 | no | no |
| s_lam | 2 | -0.5368 | 0.0537 | 0.00193 | 2.7816 | +0.0429 | 0.06995 | 100.791 | 0.9793 | no | no |
| s_lam | 1 | -0.6386 | 0.0639 | 0.002287 | 4.6645 | -0.0599 | 0.08576 | 174.880 | 1.6991 | no | no |
| logit_1 | 3 | 0.8965 | 0.0897 | 0.0002388 | 0.9597 | +0.0314 | -0.00415 | 16.677 | 0.1620 | no | no |
| logit_1 | 2 | 0.6891 | 0.0689 | 0.0002977 | 0.7068 | +0.0137 | -0.005193 | 12.327 | 0.1198 | no | no |
| logit_1 | 1 | -3.627 | 0.363 | 0.0004218 | 27.7400 | +0.9455 | -0.006601 | 434.158 | 4.2182 | no | no |
| s_1 | 2 | 0.4069 | 0.0407 | 4.001e-05 | 0.0331 | -0.0006 | -0.002332 | 1.931 | 0.0188 | yes | yes |
| s_1 | 1 | 0.5996 | 0.06 | 5.834e-05 | 0.1049 | -0.0001 | -0.003065 | 5.511 | 0.0535 | yes | yes |
| logit_2 | 3 | 0.4006 | 0.0401 | 0.001678 | 1.3460 | +0.0778 | -0.00032 | 0.257 | 0.0025 | no | yes |
| logit_2 | 2 | -0.9013 | 0.0901 | 0.001969 | 7.9967 | -0.1746 | -0.001736 | 7.051 | 0.0685 | no | yes |
| logit_2 | 1 | 0.2751 | 0.0275 | 0.002379 | 0.9000 | +0.0524 | -0.004847 | 1.834 | 0.0178 | no | yes |
| s_2 | 2 | -1.566 | 0.157 | 0.001351 | 16.5682 | -0.0469 | 0.001222 | 14.988 | 0.1456 | no | no |
| s_2 | 1 | -1.408 | 0.141 | 0.001605 | 15.9069 | +0.1088 | -0.0003684 | 3.651 | 0.0355 | no | yes |
| logit_sp | 3 | 0.2272 | 0.0227 | 0.005384 | 1.3898 | +0.0100 | 0.007258 | 1.874 | 0.0182 | no | yes |
| logit_sp | 2 | -0.01874 | 0.00187 | 0.004122 | 0.0072 | +0.0021 | -0.04807 | 0.084 | 0.0008 | yes | yes |
| logit_sp | 1 | -1.976 | 0.198 | 0.01039 | 202.8403 | +1.4247 | 0.01533 | 299.294 | 2.9079 | no | no |
| sp_z | 2 | 0.03026 | 0.00303 | 0.001104 | 0.0051 | -0.0038 | -0.0149 | 0.068 | 0.0007 | yes | yes |
| sp_z | 1 | 0.7028 | 0.0703 | 0.000737 | 1.8200 | -0.1896 | 0.0008681 | 2.144 | 0.0208 | no | yes |
| log_sp_sz | 2 | -1.089 | 0.109 | 7.943e-05 | 0.4707 | +0.0307 | 0.0001855 | 1.099 | 0.0107 | no | yes |
| log_sp_sz | 1 | 0.3186 | 0.0319 | 0.0001815 | 0.0921 | -0.0575 | 0.00065 | 0.330 | 0.0032 | yes | yes |
| log_sp_sr | 2 | -0.1429 | 0.0143 | 0.009076 | 0.9269 | -0.0907 | 0.01821 | 1.860 | 0.0181 | no | yes |
| log_sp_sr | 1 | 0.1739 | 0.0174 | 0.01419 | 2.1451 | +0.3879 | 0.0266 | 4.022 | 0.0391 | no | yes |
| logit_tr | 3 | -0.289 | 0.0289 | 0.02173 | 9.0733 | -0.2688 | 0.03048 | 12.725 | 0.1236 | no | no |
| logit_tr | 2 | 1.522 | 0.152 | 0.0274 | 317.3675 | -0.2531 | 0.03926 | 454.733 | 4.4181 | no | no |
| logit_tr | 1 | -2.209 | 0.221 | 0.0376 | 917.1484 | +4.9023 | 0.05483 | 1337.420 | 12.9941 | no | no |
| logit_far | 3 | -0.5254 | 0.0525 | 7.158e-05 | 0.0988 | +0.0924 | -0.007915 | 10.927 | 0.1062 | yes | no |
| logit_far | 2 | -0.8164 | 0.0816 | 9.485e-05 | 0.3160 | +0.1484 | -0.01049 | 34.938 | 0.3395 | no | no |
| logit_far | 1 | 1.113 | 0.111 | 0.0001441 | 0.8923 | -0.1304 | -0.01527 | 94.531 | 0.9184 | no | no |
| logit_end | 3 | 1.408 | 0.141 | 1.49e-05 | 0.1478 | +0.0193 | 1.986e-06 | 0.020 | 0.0002 | yes | yes |
| logit_end | 2 | 0.5565 | 0.0556 | 2.496e-05 | 0.0387 | +0.0200 | -1.635e-05 | 0.025 | 0.0002 | yes | yes |
| logit_end | 1 | -8.07 | 0.807 | 6.119e-05 | 19.9250 | +0.5652 | -9.134e-06 | 2.974 | 0.0289 | no | yes |
| logit_th | 3 | -4.376 | 0.438 | 3.424e-05 | 3.2786 | +0.3346 | 5.396e-05 | 5.168 | 0.0502 | no | yes |
| logit_th | 2 | -3.692 | 0.369 | 8.194e-05 | 5.5855 | -0.0859 | 0.0001183 | 8.065 | 0.0784 | no | yes |
| logit_th | 1 | 3.461 | 0.346 | 0.0002465 | 14.7687 | +0.4086 | 0.0003112 | 18.644 | 0.1811 | no | no |

Acceptance (REVIEW 11.6): margin U1 M = 45.03e-4 (share 0.5, f 0.011104), U2: N_s <= 95 of 166.

| seed | Δ A11p - A11 | equal NLL | Δ^S (short) | Δ^S + 2 SE^S | U1 | N_s worse by > 1e-4 | U2 |
|---|---|---|---|---|---|---|---|
| 0 | +0.07 ± 0.07 (n 14950) | yes | -2.06 ± 2.27 (n 166) | +2.47 | yes | 70 | yes |
| 1 | +0.05 ± 0.07 (n 14950) | yes | -2.57 ± 2.16 (n 166) | +1.76 | yes | 65 | yes |

**A11p: accepted without hurting the short events.** The coefficients of Z can be removed from A11 without hurting the short events (within the margins of REVIEW 11.6). Z_0 minus Z: [['logit_far', 3]].

## Initialisation of the network runs (A11n)

| run | kl_map | reference | fit_to version / rms_max / std (column) | step-0 parity | below-floor target columns |
|---|---|---|---|---|---|
| A11n_s0 | 1.4175332580634858e-05 | m2a_dist/A11_s0 | v3 / 1.42 % (zs) | +0.06 ± 0.09 (n 14950) | none |
| A11n_s1 | 8.638238796265796e-06 | m2a_dist/A11_s1 | v3 / 1.00 % (zs) | +0.04 ± 0.07 (n 14950) | none |

## Convergence (|val(last) - val(last - window)| < 0.5e-4)

- A11_s0: converged yes, moved 0.09e-4
- A11_s1: converged yes, moved 0.37e-4
- A11_s2: converged yes, moved 0.04e-4
- A11k_s0: converged yes, moved 0.11e-4
- A11k_s1: converged no, moved 0.59e-4
- A11n_s0: converged no, moved 1.54e-4
- A11n_s1: converged no, moved 0.55e-4
- A11p_s0: converged yes, moved 0.10e-4
- A11p_s1: converged yes, moved 0.37e-4

## Guards of the Stage-2 runs (own tables)

### A11_s0 vs A2s_s0

- G-K: -4.65 ± 0.88 (n 14950), passed yes, resolved yes
- G-bulk: -4.43 ± 0.87 (n 14784), passed yes, resolved yes
- report metric on the strata: zb>=1221 (bulk events) -4.81 ± 0.89 (n 14784); zb<1221 (short events) +8.04 ± 7.24 (n 166)
- G-region as registered, hit term by class: deep -0.12 ± 0.05 (n 14950); border_ring -0.32 ± 0.13 (n 14950); border_zbin -0.36 ± 0.08 (n 14950); low_abar -2.97 ± 0.53 (n 14950); flagged -3.31 ± 0.55 (n 14950); inner -1.32 ± 0.61 (n 14950); normalisation -0.04 ± 0.02 (n 14950); flagged share 0.709, margin -0.98 ± 0.37 (n 14950) -> **FAILED**
- User's waiver of PLAN 20 (2026-11-26; A9 is part of this model; G-region, class low_abar only, subject to Gate 1): flagged* share 0.165, margin +1.57 ± 0.41 (n 14950) (resolved yes) -> the failure lies within the waived class: **yes**
- G-mass: beyond_zb +0.01 ± 0.00 (n 14950); first_z +0.23 ± 0.00 (n 14950); inside_zb -0.01 ± 0.00 (n 14950); last_ring +0.04 ± 0.00 (n 14950); last_z -0.01 ± 0.00 (n 14950); mask_abar_le_0.01 -0.01 ± 0.00 (n 14950); outside_bulk +0.39 ± 0.00 (n 14950); total +0.00 ± 0.00 (n 14950)

### A11_s1 vs A2s_s1

- G-K: -4.63 ± 0.89 (n 14950), passed yes, resolved yes
- G-bulk: -4.45 ± 0.88 (n 14784), passed yes, resolved yes
- report metric on the strata: zb>=1221 (bulk events) -4.82 ± 0.90 (n 14784); zb<1221 (short events) +10.25 ± 7.31 (n 166)
- G-region as registered, hit term by class: deep -0.12 ± 0.05 (n 14950); border_ring -0.29 ± 0.13 (n 14950); border_zbin -0.36 ± 0.08 (n 14950); low_abar -3.00 ± 0.53 (n 14950); flagged -3.33 ± 0.55 (n 14950); inner -1.29 ± 0.61 (n 14950); normalisation -0.04 ± 0.02 (n 14950); flagged share 0.715, margin -1.00 ± 0.38 (n 14950) -> **FAILED**
- User's waiver of PLAN 20 (2026-11-26; A9 is part of this model; G-region, class low_abar only, subject to Gate 1): flagged* share 0.162, margin +1.58 ± 0.41 (n 14950) (resolved yes) -> the failure lies within the waived class: **yes**
- G-mass: beyond_zb +0.01 ± 0.00 (n 14950); first_z +0.23 ± 0.00 (n 14950); inside_zb -0.01 ± 0.00 (n 14950); last_ring +0.02 ± 0.00 (n 14950); last_z -0.00 ± 0.00 (n 14950); mask_abar_le_0.01 -0.01 ± 0.00 (n 14950); outside_bulk +0.39 ± 0.00 (n 14950); total -0.00 ± 0.00 (n 14950)

### A11_s2 vs A2s_s2

- G-K: -4.68 ± 0.90 (n 14950), passed yes, resolved yes
- G-bulk: -4.50 ± 0.89 (n 14784), passed yes, resolved yes
- report metric on the strata: zb>=1221 (bulk events) -4.88 ± 0.91 (n 14784); zb<1221 (short events) +10.57 ± 7.39 (n 166)
- G-region as registered, hit term by class: deep -0.13 ± 0.05 (n 14950); border_ring -0.31 ± 0.13 (n 14950); border_zbin -0.37 ± 0.09 (n 14950); low_abar -3.04 ± 0.54 (n 14950); flagged -3.39 ± 0.56 (n 14950); inner -1.27 ± 0.62 (n 14950); normalisation -0.05 ± 0.02 (n 14950); flagged share 0.721, margin -1.04 ± 0.38 (n 14950) -> **FAILED**
- User's waiver of PLAN 20 (2026-11-26; A9 is part of this model; G-region, class low_abar only, subject to Gate 1): flagged* share 0.167, margin +1.57 ± 0.42 (n 14950) (resolved yes) -> the failure lies within the waived class: **yes**
- G-mass: beyond_zb +0.02 ± 0.00 (n 14950); first_z +0.23 ± 0.00 (n 14950); inside_zb -0.02 ± 0.00 (n 14950); last_ring +0.03 ± 0.00 (n 14950); last_z -0.00 ± 0.00 (n 14950); mask_abar_le_0.01 -0.01 ± 0.00 (n 14950); outside_bulk +0.42 ± 0.00 (n 14950); total +0.00 ± 0.00 (n 14950)

### A11k_s0 vs A2s_s0

- G-K: -13.18 ± 1.25 (n 14950), passed yes, resolved yes
- G-bulk: -9.66 ± 1.28 (n 14784), passed yes, resolved yes
- report metric on the strata: zb>=1221 (bulk events) -9.39 ± 1.30 (n 14784); zb<1221 (short events) -13.09 ± 19.28 (n 166)
- G-region as registered, hit term by class: deep -0.29 ± 0.03 (n 14950); border_ring -0.02 ± 0.14 (n 14950); border_zbin -0.36 ± 0.09 (n 14950); low_abar -2.25 ± 0.54 (n 14950); flagged -2.47 ± 0.56 (n 14950); inner -6.82 ± 1.13 (n 14950); normalisation -0.14 ± 0.02 (n 14950); flagged share 0.262, margin +2.25 ± 0.61 (n 14950) -> not failed
- G-mass: beyond_zb +0.10 ± 0.00 (n 14950); first_z +0.24 ± 0.00 (n 14950); inside_zb -0.10 ± 0.00 (n 14950); last_ring -0.12 ± 0.00 (n 14950); last_z +0.00 ± 0.00 (n 14950); mask_abar_le_0.01 -0.01 ± 0.00 (n 14950); outside_bulk +0.63 ± 0.01 (n 14950); total +0.00 ± 0.00 (n 14950)

### A11k_s1 vs A2s_s1

- G-K: -13.39 ± 1.27 (n 14950), passed yes, resolved yes
- G-bulk: -9.65 ± 1.31 (n 14784), passed yes, resolved yes
- report metric on the strata: zb>=1221 (bulk events) -9.42 ± 1.33 (n 14784); zb<1221 (short events) -12.02 ± 20.12 (n 166)
- G-region as registered, hit term by class: deep -0.30 ± 0.03 (n 14950); border_ring +0.01 ± 0.14 (n 14950); border_zbin -0.36 ± 0.09 (n 14950); low_abar -2.24 ± 0.54 (n 14950); flagged -2.44 ± 0.56 (n 14950); inner -6.86 ± 1.16 (n 14950); normalisation -0.15 ± 0.02 (n 14950); flagged share 0.259, margin +2.28 ± 0.62 (n 14950) -> not failed
- G-mass: beyond_zb +0.11 ± 0.00 (n 14950); first_z +0.24 ± 0.00 (n 14950); inside_zb -0.11 ± 0.00 (n 14950); last_ring -0.15 ± 0.00 (n 14950); last_z +0.00 ± 0.00 (n 14950); mask_abar_le_0.01 -0.01 ± 0.00 (n 14950); outside_bulk +0.63 ± 0.01 (n 14950); total +0.00 ± 0.00 (n 14950)

### A11n_s0 vs A2n_s0

- G-K: -5.18 ± 1.00 (n 14950), passed yes, resolved yes
- G-bulk: -4.91 ± 0.98 (n 14784), passed yes, resolved yes
- report metric on the strata: zb>=1221 (bulk events) -5.43 ± 1.00 (n 14784); zb<1221 (short events) +19.38 ± 12.37 (n 166)
- G-region as registered, hit term by class: deep -0.01 ± 0.05 (n 14950); border_ring -0.31 ± 0.15 (n 14950); border_zbin -0.40 ± 0.09 (n 14950); low_abar -2.83 ± 0.63 (n 14950); flagged -3.05 ± 0.65 (n 14950); inner -2.14 ± 0.64 (n 14950); normalisation +0.04 ± 0.02 (n 14950); flagged share 0.591, margin -0.47 ± 0.41 (n 14950) -> **FAILED**
- User's waiver of PLAN 20 (2026-11-26; A9 is part of this model; G-region, class low_abar only, subject to Gate 1): flagged* share 0.135, margin +1.88 ± 0.46 (n 14950) (resolved yes) -> the failure lies within the waived class: **yes**
- G-mass: beyond_zb -0.08 ± 0.00 (n 14950); first_z +0.27 ± 0.00 (n 14950); inside_zb +0.08 ± 0.00 (n 14950); last_ring -0.00 ± 0.00 (n 14950); last_z -0.01 ± 0.00 (n 14950); mask_abar_le_0.01 -0.01 ± 0.00 (n 14950); outside_bulk +0.08 ± 0.01 (n 14950); total +0.00 ± 0.00 (n 14950)

### A11n_s1 vs A2n_s1

- G-K: -5.08 ± 0.97 (n 14950), passed yes, resolved yes
- G-bulk: -4.77 ± 0.95 (n 14784), passed yes, resolved yes
- report metric on the strata: zb>=1221 (bulk events) -5.26 ± 0.97 (n 14784); zb<1221 (short events) +11.97 ± 12.26 (n 166)
- G-region as registered, hit term by class: deep -0.04 ± 0.05 (n 14950); border_ring -0.40 ± 0.15 (n 14950); border_zbin -0.40 ± 0.09 (n 14950); low_abar -2.91 ± 0.62 (n 14950); flagged -3.24 ± 0.64 (n 14950); inner -1.85 ± 0.62 (n 14950); normalisation +0.03 ± 0.02 (n 14950); flagged share 0.64, margin -0.71 ± 0.40 (n 14950) -> **FAILED**
- User's waiver of PLAN 20 (2026-11-26; A9 is part of this model; G-region, class low_abar only, subject to Gate 1): flagged* share 0.161, margin +1.72 ± 0.44 (n 14950) (resolved yes) -> the failure lies within the waived class: **yes**
- G-mass: beyond_zb -0.06 ± 0.00 (n 14950); first_z +0.27 ± 0.00 (n 14950); inside_zb +0.06 ± 0.00 (n 14950); last_ring +0.06 ± 0.00 (n 14950); last_z -0.01 ± 0.00 (n 14950); mask_abar_le_0.01 -0.01 ± 0.00 (n 14950); outside_bulk +0.18 ± 0.01 (n 14950); total +0.00 ± 0.00 (n 14950)

### A11p_s0 vs A11_s0

- G-K: +0.07 ± 0.07 (n 14950), passed no, resolved no
- G-bulk: +0.10 ± 0.07 (n 14784), passed no, resolved no
- report metric on the strata: zb>=1221 (bulk events) +0.09 ± 0.07 (n 14784); zb<1221 (short events) -2.06 ± 2.27 (n 166)
- G-region as registered, hit term by class: deep -0.01 ± 0.01 (n 14950); border_ring +0.01 ± 0.02 (n 14950); border_zbin -0.00 ± 0.00 (n 14950); low_abar -0.08 ± 0.02 (n 14950); flagged -0.08 ± 0.02 (n 14950); inner +0.14 ± 0.07 (n 14950); normalisation +0.01 ± 0.00 (n 14950); flagged share -1.151, margin -0.11 ± 0.03 (n 14950) -> **FAILED**
- User's waiver of PLAN 20 (2026-11-26; A9 is part of this model; G-region, class low_abar only, subject to Gate 1): flagged* share -0.023, margin -0.03 ± 0.04 (n 14950) (resolved no) -> the failure lies within the waived class: **no** - NOT covered by the waiver
- G-mass: beyond_zb -0.01 ± 0.00 (n 14950); first_z +0.00 ± 0.00 (n 14950); inside_zb +0.01 ± 0.00 (n 14950); last_ring +0.01 ± 0.00 (n 14950); last_z -0.01 ± 0.00 (n 14950); mask_abar_le_0.01 +0.00 ± 0.00 (n 14950); outside_bulk +0.00 ± 0.00 (n 14950); total -0.00 ± 0.00 (n 14950)

### A11p_s1 vs A11_s1

- G-K: +0.05 ± 0.07 (n 14950), passed no, resolved no
- G-bulk: +0.09 ± 0.07 (n 14784), passed no, resolved no
- report metric on the strata: zb>=1221 (bulk events) +0.08 ± 0.07 (n 14784); zb<1221 (short events) -2.57 ± 2.16 (n 166)
- G-region as registered, hit term by class: deep -0.01 ± 0.01 (n 14950); border_ring +0.01 ± 0.02 (n 14950); border_zbin -0.00 ± 0.00 (n 14950); low_abar -0.08 ± 0.02 (n 14950); flagged -0.08 ± 0.02 (n 14950); inner +0.12 ± 0.07 (n 14950); normalisation +0.01 ± 0.00 (n 14950); flagged share -1.504, margin -0.10 ± 0.03 (n 14950) -> **FAILED**
- User's waiver of PLAN 20 (2026-11-26; A9 is part of this model; G-region, class low_abar only, subject to Gate 1): flagged* share -0.002, margin -0.03 ± 0.04 (n 14950) (resolved no) -> the failure lies within the waived class: **no** - NOT covered by the waiver
- G-mass: beyond_zb -0.01 ± 0.00 (n 14950); first_z +0.00 ± 0.00 (n 14950); inside_zb +0.01 ± 0.00 (n 14950); last_ring +0.01 ± 0.00 (n 14950); last_z -0.01 ± 0.00 (n 14950); mask_abar_le_0.01 +0.00 ± 0.00 (n 14950); outside_bulk -0.00 ± 0.00 (n 14950); total -0.00 ± 0.00 (n 14950)

## Conditional controls (user decision of 26 Nov 2026, PLAN 20 item 1)

- **A2c_x2**: **not triggered** - rule: run only if a doubled-step rerun pair (<rung>_s<seed>_x2 vs A2s_s<seed>_x2) passes the keep rule or the one-seed equal-NLL rule (user decision of 26 Nov 2026, PLAN 20 item 1); then for the seeds concerned
  - A4_s1_x2 vs A2s_s1_x2: +1.44 ± 0.58 (n 14950); keep no, equal NLL (one seed) no
  - A5_s1_x2 vs A2s_s1_x2: +5.93 ± 1.18 (n 14950); keep no, equal NLL (one seed) no
  - A10_s0_x2 vs A2s_s0_x2: +78.79 ± 4.79 (n 14950); keep no, equal NLL (one seed) no
- **A2c6k**: **not triggered** - rule: run only if a mixture rung (A10, A10-2, A10-4, A10-5, A10g; any seed) passes the keep rule or the one-seed equal-NLL rule against A2s of its seed (PLAN 20 item 1); then for the seeds concerned
  - A10_s0 vs A2s_s0: +87.31 ± 4.99 (n 14950); keep no, equal NLL (one seed) no
  - A10_s1 vs A2s_s1: +87.49 ± 4.99 (n 14950); keep no, equal NLL (one seed) no
  - A10-2_s0 vs A2s_s0: +115.67 ± 5.26 (n 14950); keep no, equal NLL (one seed) no
  - A10-4_s0 vs A2s_s0: +44.49 ± 4.02 (n 14950); keep no, equal NLL (one seed) no
  - A10-5_s0 vs A2s_s0: +20.27 ± 3.06 (n 14950); keep no, equal NLL (one seed) no
  - A10g_s0 vs A2s_s0: +32.45 ± 3.93 (n 14950); keep no, equal NLL (one seed) no

## Divergence definition and warnings for Gate 1 (PLAN 20 item 2; REVIEW 10.5 R3)

Present definition: A run is 'diverged' iff (i) its FINAL validation mean is not finite, or (ii) the registry evaluation of the finished fit finds a non-finite per-event NLL (FloatingPointError), or (iii) 'frozen': in the last evaluation window at least 50 % of the training batches were skipped by sfm.train.fit for a non-finite loss or gradient, or (iv) 'blow-up': the last validation mean exceeds the reference by more than 1 nat per event (10,000 in table units), the reference being the lowest of: the finite validation means of the fit history, the step-0 validation mean of a network warm start, and the registered validation mean of the run's comparator. A non-finite validation mean in the middle of a fit that recovered (final value finite, not frozen, no blow-up) is NOT a divergence: it is a warning, counted in the run's metadata and listed in the report for Gate 1 (user decision of 26 Nov 2026, PLAN 20 item 2). Isolated skipped batches of a fit that ends finite are not a divergence either (they are reported with the run).

Re-classification of every finished run of this stage (77) from its stored fit history: runs with a non-finite validation mean anywhere in the history: 0 ; classified differently by the present definition than by that of 25 Nov 2026: **none**.

Recovered non-finite validation values (warnings for Gate 1), Stage-1 runs: none

## Diverged, blocked and warnings for Gate 1 (Stage 2)

None.
