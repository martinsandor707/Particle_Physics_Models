# Track A (M2A) - the K = 64 controls A0k and A2sk - results on the machine of record

Stage `m2a_dist`, machine `h200-g1056-97b197a7`, stream `g1056-s12345-b128-iid-val731a1997@h200-g1056-97b197a7`, report code at commit `96d567554f006b04c59048db4d9f67593bc700df` (clean clone: True). Validation only. Every delta: run - comparator of the same seed, mean ± paired SE (n events), unit 1e-4 nat per event, through `sfm.provenance.paired_delta` on this machine's registered arrays; the training K of both sides is named in every row. Report-metric tables (K = 64) and guard tables are separate.

**These are unregistered exploratory controls (Gate 1, user decision D1 of 28 Nov 2026): each is the recipe of a registered run with only the training K changed from 16 to 64, as A11k relates to A11 - A0k the recipe of A0 (the legacy structure `legacy_centre`, started at the legacy coefficients), A2sk the recipe of A2c (the A2s structure continued from the fitted A2s of the seed for 4,000 steps). They decide no registered rule. The registered 'cleaner' verdict (A11k against the legacy formula as it stands, PLAN 31, clause (c1)) is not re-opened by them. The one rule applied here is the escalation rule of the user's note on D1 (PLAN 32).**

## Escalation rule (PLAN 32)

PLAN 32 (the user's note on D1), mechanical: with Δ_s = NLL(A11k_s) - NLL(A0k_s), paired, and its SE_s, A0k is 'within 1 SE of A11k' on seed s iff Δ_s + SE_s >= 0. Both seeds: the choice of the Track A finalist goes back to the user (A0k has three constants fewer and is not a registered candidate). Exactly one seed: 'mixed', put before the user; the finalist stays unless the user says otherwise. Neither: A11k_s0 stays frozen and the PySR stage builds on it. The same quantity for A2sk is reported and decides nothing (A2sk has no halo and is not a candidate: the rule of PLAN 22 lists the candidates).

A0k within 1 SE of A11k (Δ_s = A11k_s - A0k_s, Δ_s + SE_s >= 0): seed 0: no (Δ -2.95 ± 0.96 (n 14950); Δ + SE -1.99); seed 1: no (Δ -2.98 ± 0.97 (n 14950); Δ + SE -2.01) -> **A11k_s0 stays frozen**

The same quantity for A2sk (Δ_s = A11k_s - A2sk_s; **decides nothing**): seed 0: no (Δ -4.45 ± 0.92 (n 14950); Δ + SE -3.53); seed 1: no (Δ -4.46 ± 0.93 (n 14950); Δ + SE -3.54)

## The four runs

*A0k and A2sk: unregistered exploratory control (Gate 1, user decision D1 of 28 Nov 2026); decides no registered rule.*

| run | class | twin (K = 16) | factory, kwargs | seed | steps | lr -> lr_end | batch | k_train | comparator | record fields that differ from the twin's |
|---|---|---|---|---|---|---|---|---|---|---|
| A0k_s0 | unregistered exploratory control | A0_s0 | component {"variant": "legacy_centre"} | 0 | 4000 | 0.003 -> 0.0002 | 256 | 64 | formula | done.json spec: cls, k_train, name, notes, rung; done.json build_kwargs: none; done.json fit_config: k_train, name; init.json build_kwargs: none; init.json source runs: none |
| A0k_s1 | unregistered exploratory control | A0_s1 | component {"variant": "legacy_centre"} | 1 | 4000 | 0.003 -> 0.0002 | 256 | 64 | formula | done.json spec: cls, k_train, name, notes, rung; done.json build_kwargs: none; done.json fit_config: k_train, name; init.json build_kwargs: none; init.json source runs: none |
| A2sk_s0 | unregistered exploratory control | A2c_s0 | component {"start": "m2a_dist/A2s_s0", "variant": "survival_exact"} | 0 | 4000 | 0.003 -> 0.0002 | 256 | 64 | A2s_s0 | done.json spec: cls, k_train, name, notes, rung; done.json build_kwargs: none; done.json fit_config: k_train, name; init.json build_kwargs: none; init.json source runs: none |
| A2sk_s1 | unregistered exploratory control | A2c_s1 | component {"start": "m2a_dist/A2s_s1", "variant": "survival_exact"} | 1 | 4000 | 0.003 -> 0.0002 | 256 | 64 | A2s_s1 | done.json spec: cls, k_train, name, notes, rung; done.json build_kwargs: none; done.json fit_config: k_train, name; init.json build_kwargs: none; init.json source runs: none |

Notes of each run (registry notes): A0k_s0: A0k: unregistered exploratory control (Gate 1, user decision D1 of 28 Nov 2026); decides no registered rule. The recipe of A0_s0 with k_train = 64, nothing else changed (as A11k relates to A11) / A0k_s1: A0k: unregistered exploratory control (Gate 1, user decision D1 of 28 Nov 2026); decides no registered rule. The recipe of A0_s1 with k_train = 64, nothing else changed (as A11k relates to A11) / A2sk_s0: A2sk: unregistered exploratory control (Gate 1, user decision D1 of 28 Nov 2026); decides no registered rule. The recipe of A2c_s0 with k_train = 64, nothing else changed (as A11k relates to A11) / A2sk_s1: A2sk: unregistered exploratory control (Gate 1, user decision D1 of 28 Nov 2026); decides no registered rule. The recipe of A2c_s1 with k_train = 64, nothing else changed (as A11k relates to A11)

- Memory probe before the first k_train = 64 fit of the structure of A0_s0 (REVIEW 10.5 R2): peak 1.33 GB for 205842 hits, limit 10.0 GB (cap 10.0) -> fits
- Memory probe before the first k_train = 64 fit of the structure of A2c_s0 (REVIEW 10.5 R2): peak 1.79 GB for 205842 hits, limit 10.0 GB (cap 10.0) -> fits

## Structure x training K (validation mean; constants = fitted coefficients)

*A0k and A2sk: unregistered exploratory control (Gate 1, user decision D1 of 28 Nov 2026); decides no registered rule.*

| model | structure / recipe | training K | constants | validation s0 | validation s1 |
|---|---|---|---|---|---|
| A0 | legacy structure (legacy_centre), from the legacy coefficients, 4,000 steps | 16 | 101 | 18.120471 | 18.120472 |
| A0k | the recipe of A0 with k_train 64 | 64 | 101 | 18.120008 | 18.119999 |
| A2c | A2s structure continued from the fitted A2s of the seed, 4,000 steps | 16 | 101 | 18.120640 | 18.120633 |
| A2sk | the recipe of A2c with k_train 64 | 64 | 101 | 18.120158 | 18.120147 |
| A11 | A2s structure + the Stage-2 content ['A9'], from the fitted A2s of the seed, 4,000 steps | 16 | 104 | 18.120189 | 18.120181 |
| A11k | the recipe of A11 with k_train 64 (finalist; frozen object A11k_s0) | 64 | 104 | 18.119713 | 18.119701 |
| legacy formula (benchmark array) | as trained in the original notebooks | 16 | 101 | 18.120407 | (same array) |

## Effect of the training K per structure (report metric)

*A0k and A2sk: unregistered exploratory control (Gate 1, user decision D1 of 28 Nov 2026); decides no registered rule.*

| structure | pair | seed 0 | seed 1 |
|---|---|---|---|
| legacy structure | A0k - A0 (training K 64 - 16) | -4.64 ± 0.93 (n 14950) | -4.73 ± 0.97 (n 14950) |
| A2s structure | A2sk - A2c (training K 64 - 16) | -4.82 ± 0.94 (n 14950) | -4.86 ± 0.98 (n 14950) |
| A2s structure + detector-frame halo | A11k - A11 (training K 64 - 16) | -4.76 ± 0.94 (n 14950) | -4.79 ± 0.98 (n 14950) |

## Structure at K = 64 training, beside its K = 16 counterpart (report metric)

*A0k and A2sk: unregistered exploratory control (Gate 1, user decision D1 of 28 Nov 2026); decides no registered rule.*

| model change | K = 64 training | seed 0 | seed 1 | K = 16 training | seed 0 | seed 1 |
|---|---|---|---|---|---|---|
| exact cell integration (A2s structure against the legacy structure) | A2sk - A0k (training K 64 - 64) | +1.50 ± 0.34 (n 14950) | +1.48 ± 0.34 (n 14950) | A2c - A0 (training K 16 - 16) | +1.68 ± 0.40 (n 14950) | +1.60 ± 0.39 (n 14950) |
| the detector-frame halo | A11k - A2sk (training K 64 - 64) | -4.45 ± 0.92 (n 14950) | -4.46 ± 0.93 (n 14950) | A11 - A2c (training K 16 - 16) | -4.51 ± 0.88 (n 14950) | -4.52 ± 0.89 (n 14950) |
| both | A11k - A0k (training K 64 - 64) | -2.95 ± 0.96 (n 14950) | -2.98 ± 0.97 (n 14950) | A11 - A0 (training K 16 - 16) | -2.82 ± 0.95 (n 14950) | -2.92 ± 0.95 (n 14950) |

## Each control against the formula benchmark array and against A11k (report metric)

*A0k and A2sk: unregistered exploratory control (Gate 1, user decision D1 of 28 Nov 2026); decides no registered rule.*

| pair | seed 0 | seed 1 |
|---|---|---|
| A0k - formula (training K 64 - 16) | -4.00 ± 1.00 (n 14950) | -4.08 ± 1.06 (n 14950) |
| A2sk - formula (training K 64 - 16) | -2.50 ± 1.03 (n 14950) | -2.60 ± 1.08 (n 14950) |
| A0k - A11k (training K 64 - 64) | +2.95 ± 0.96 (n 14950) | +2.98 ± 0.97 (n 14950) |
| A2sk - A11k (training K 64 - 64) | +4.45 ± 0.92 (n 14950) | +4.46 ± 0.93 (n 14950) |

## Guards of A11k - A2sk and A11k - A0k (own tables; guard metrics only)

*A0k and A2sk: unregistered exploratory control (Gate 1, user decision D1 of 28 Nov 2026); decides no registered rule.*

Never in a column or a delta with the report metric. G-K: K = 1024; G-bulk: the stratum z_b >= 1221 mm; persistence margin = guard - 0.5 main (paired, with its SE; main = the report metric on the same events); G-region: hit term by hit-centre class, margin = flagged - 0.5 main (at most half of the gain from deep, border or Abar <= 0.3 cells), normalisation term in its own column. Verdicts in three values as in the Track B table: passed (passed and resolved at 2 SE), failed (failed and resolved), undecided (not resolved); together: failed if one failed, passed if all passed, undecided otherwise. A verdict on a pair whose report-metric difference is not a gain (Δ >= 0) carries no meaning (as for A11p against A11, PLAN 28). User decision D4: the waiver of G-region for the class low_abar (PLAN 20) is recorded as covering the halo inside A11k as well; a G-region verdict here is a statement about a comparison with an unregistered control.

| pair | seed | G-K Δ | G-K margin | G-K | G-bulk Δ | G-bulk margin | G-bulk | G-region flagged (hit term) | flagged share | G-region margin | normalisation | G-region | together |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A11k - A2sk (training K 64 - 64) | 0 | -4.49 ± 0.91 (n 14950) | -2.26 ± 0.46 | passed | -4.35 ± 0.90 (n 14784), excluded 0 | -1.98 ± 0.45 | passed | -3.45 ± 0.57 (n 14950) | 0.776 | -1.23 ± 0.39 (n 14950) | -0.16 ± 0.02 (n 14950) | failed | **failed** |
| A11k - A2sk (training K 64 - 64) | 1 | -4.49 ± 0.92 (n 14950) | -2.26 ± 0.46 | passed | -4.38 ± 0.91 (n 14784), excluded 0 | -2.00 ± 0.46 | passed | -3.47 ± 0.57 (n 14950) | 0.778 | -1.24 ± 0.39 (n 14950) | -0.17 ± 0.02 (n 14950) | failed | **failed** |
| A11k - A0k (training K 64 - 64) | 0 | -3.37 ± 0.96 (n 14950) | -1.89 ± 0.48 | passed | -2.29 ± 0.94 (n 14784), excluded 0 | -0.84 ± 0.48 | undecided | -2.95 ± 0.56 (n 14950) | 0.999 | -1.47 ± 0.41 (n 14950) | +0.13 ± 0.02 (n 14950) | failed | **failed** |
| A11k - A0k (training K 64 - 64) | 1 | -3.37 ± 0.96 (n 14950) | -1.88 ± 0.48 | passed | -2.31 ± 0.95 (n 14784), excluded 0 | -0.84 ± 0.48 | undecided | -2.96 ± 0.57 (n 14950) | 0.994 | -1.47 ± 0.42 (n 14950) | +0.14 ± 0.02 (n 14950) | failed | **failed** |

A11k - A2sk (training K 64 - 64), seed 0: G-region failed; the flagged* line (deep, last ring, first / last z-bin: the cells flagged for a reason other than low acceptance; PLAN 20, D4): share 0.201, margin +1.33 ± 0.43 (n 14950) (resolved yes) -> the failure lies within the waived class: **yes** (information; decides nothing)

A11k - A2sk (training K 64 - 64), seed 1: G-region failed; the flagged* line (deep, last ring, first / last z-bin: the cells flagged for a reason other than low acceptance; PLAN 20, D4): share 0.197, margin +1.35 ± 0.43 (n 14950) (resolved yes) -> the failure lies within the waived class: **yes** (information; decides nothing)

A11k - A0k (training K 64 - 64), seed 0: G-region failed; the flagged* line (deep, last ring, first / last z-bin: the cells flagged for a reason other than low acceptance; PLAN 20, D4): share 0.141, margin +1.06 ± 0.45 (n 14950) (resolved yes) -> the failure lies within the waived class: **yes** (information; decides nothing)

A11k - A0k (training K 64 - 64), seed 1: G-region failed; the flagged* line (deep, last ring, first / last z-bin: the cells flagged for a reason other than low acceptance; PLAN 20, D4): share 0.13, margin +1.10 ± 0.45 (n 14950) (resolved yes) -> the failure lies within the waived class: **yes** (information; decides nothing)

Mass monitors (mean model mass per event; paired Δ in 1e-4):

| pair | seed | monitor | run mean | comparator mean | Δ |
|---|---|---|---|---|---|
| A11k - A2sk (training K 64 - 64) | 0 | beyond_zb | 3.4776e-03 | 3.4638e-03 | +0.14 ± 0.00 (n 14950) |
| A11k - A2sk (training K 64 - 64) | 0 | first_z | 3.3264e-05 | 9.4717e-06 | +0.24 ± 0.00 (n 14950) |
| A11k - A2sk (training K 64 - 64) | 0 | inside_zb | 9.9652e-01 | 9.9654e-01 | -0.14 ± 0.00 (n 14950) |
| A11k - A2sk (training K 64 - 64) | 0 | last_ring | 1.9243e-03 | 1.9272e-03 | -0.03 ± 0.00 (n 14950) |
| A11k - A2sk (training K 64 - 64) | 0 | last_z | 1.1994e-04 | 1.1955e-04 | +0.00 ± 0.00 (n 14950) |
| A11k - A2sk (training K 64 - 64) | 0 | mask_abar_le_0.01 | 1.5758e-05 | 1.6477e-05 | -0.01 ± 0.00 (n 14950) |
| A11k - A2sk (training K 64 - 64) | 0 | outside_bulk | 1.7138e-02 | 1.7055e-02 | +0.83 ± 0.01 (n 14950) |
| A11k - A2sk (training K 64 - 64) | 0 | total | 1.0000e+00 | 1.0000e+00 | +0.00 ± 0.00 (n 14950) |
| A11k - A2sk (training K 64 - 64) | 1 | beyond_zb | 3.5028e-03 | 3.4889e-03 | +0.14 ± 0.00 (n 14950) |
| A11k - A2sk (training K 64 - 64) | 1 | first_z | 3.3168e-05 | 9.4015e-06 | +0.24 ± 0.00 (n 14950) |
| A11k - A2sk (training K 64 - 64) | 1 | inside_zb | 9.9650e-01 | 9.9651e-01 | -0.14 ± 0.00 (n 14950) |
| A11k - A2sk (training K 64 - 64) | 1 | last_ring | 1.9228e-03 | 1.9275e-03 | -0.05 ± 0.00 (n 14950) |
| A11k - A2sk (training K 64 - 64) | 1 | last_z | 1.2121e-04 | 1.2082e-04 | +0.00 ± 0.00 (n 14950) |
| A11k - A2sk (training K 64 - 64) | 1 | mask_abar_le_0.01 | 1.5694e-05 | 1.6411e-05 | -0.01 ± 0.00 (n 14950) |
| A11k - A2sk (training K 64 - 64) | 1 | outside_bulk | 1.7261e-02 | 1.7178e-02 | +0.83 ± 0.01 (n 14950) |
| A11k - A2sk (training K 64 - 64) | 1 | total | 1.0000e+00 | 1.0000e+00 | +0.00 ± 0.00 (n 14950) |
| A11k - A0k (training K 64 - 64) | 0 | beyond_zb | 3.4776e-03 | 3.4937e-03 | -0.16 ± 0.00 (n 14950) |
| A11k - A0k (training K 64 - 64) | 0 | first_z | 3.3264e-05 | 9.7754e-06 | +0.23 ± 0.00 (n 14950) |
| A11k - A0k (training K 64 - 64) | 0 | inside_zb | 9.9652e-01 | 9.9651e-01 | +0.16 ± 0.00 (n 14950) |
| A11k - A0k (training K 64 - 64) | 0 | last_ring | 1.9243e-03 | 1.9443e-03 | -0.20 ± 0.00 (n 14950) |
| A11k - A0k (training K 64 - 64) | 0 | last_z | 1.1994e-04 | 1.2177e-04 | -0.02 ± 0.00 (n 14950) |
| A11k - A0k (training K 64 - 64) | 0 | mask_abar_le_0.01 | 1.5758e-05 | 1.6270e-05 | -0.01 ± 0.00 (n 14950) |
| A11k - A0k (training K 64 - 64) | 0 | outside_bulk | 1.7138e-02 | 1.7189e-02 | -0.51 ± 0.01 (n 14950) |
| A11k - A0k (training K 64 - 64) | 0 | total | 1.0000e+00 | 1.0000e+00 | +0.00 ± 0.00 (n 14950) |
| A11k - A0k (training K 64 - 64) | 1 | beyond_zb | 3.5028e-03 | 3.5191e-03 | -0.16 ± 0.00 (n 14950) |
| A11k - A0k (training K 64 - 64) | 1 | first_z | 3.3168e-05 | 9.6973e-06 | +0.23 ± 0.00 (n 14950) |
| A11k - A0k (training K 64 - 64) | 1 | inside_zb | 9.9650e-01 | 9.9648e-01 | +0.16 ± 0.00 (n 14950) |
| A11k - A0k (training K 64 - 64) | 1 | last_ring | 1.9228e-03 | 1.9450e-03 | -0.22 ± 0.00 (n 14950) |
| A11k - A0k (training K 64 - 64) | 1 | last_z | 1.2121e-04 | 1.2306e-04 | -0.02 ± 0.00 (n 14950) |
| A11k - A0k (training K 64 - 64) | 1 | mask_abar_le_0.01 | 1.5694e-05 | 1.6197e-05 | -0.01 ± 0.00 (n 14950) |
| A11k - A0k (training K 64 - 64) | 1 | outside_bulk | 1.7261e-02 | 1.7314e-02 | -0.53 ± 0.01 (n 14950) |
| A11k - A0k (training K 64 - 64) | 1 | total | 1.0000e+00 | 1.0000e+00 | +0.00 ± 0.00 (n 14950) |

## Short events (166 validation events with z_b < 1221 mm; report metric on the stratum, no guard covers it)

*A0k and A2sk: unregistered exploratory control (Gate 1, user decision D1 of 28 Nov 2026); decides no registered rule.*

| pair | seed | mean ± SE (n) | median | events worse (by > 1e-4 nat) |
|---|---|---|---|---|
| A0k - A0 (training K 64 - 16) | 0 | -29.89 ± 16.46 (n 166) | +3.98 | 85 of 166 |
| A0k - A0 (training K 64 - 16) | 1 | -32.61 ± 17.30 (n 166) | +2.40 | 87 of 166 |
| A2sk - A2c (training K 64 - 16) | 0 | -22.04 ± 17.16 (n 166) | +5.31 | 88 of 166 |
| A2sk - A2c (training K 64 - 16) | 1 | -23.42 ± 17.97 (n 166) | +7.41 | 86 of 166 |
| A11k - A11 (training K 64 - 16) | 0 | -21.13 ± 17.24 (n 166) | +6.44 | 87 of 166 |
| A11k - A11 (training K 64 - 16) | 1 | -22.26 ± 18.06 (n 166) | +9.02 | 89 of 166 |
| A2sk - A0k (training K 64 - 64) | 0 | -28.78 ± 10.96 (n 166) | +0.54 | 83 of 166 |
| A2sk - A0k (training K 64 - 64) | 1 | -29.22 ± 10.97 (n 166) | +1.22 | 84 of 166 |
| A2c - A0 (training K 16 - 16) | 0 | -36.62 ± 13.16 (n 166) | -0.62 | 81 of 166 |
| A2c - A0 (training K 16 - 16) | 1 | -38.41 ± 13.14 (n 166) | -3.49 | 76 of 166 |
| A11k - A2sk (training K 64 - 64) | 0 | +21.10 ± 7.66 (n 166) | +16.89 | 104 of 166 |
| A11k - A2sk (training K 64 - 64) | 1 | +22.95 ± 7.70 (n 166) | +18.28 | 105 of 166 |
| A11 - A2c (training K 16 - 16) | 0 | +20.18 ± 7.73 (n 166) | +14.22 | 106 of 166 |
| A11 - A2c (training K 16 - 16) | 1 | +21.80 ± 7.77 (n 166) | +17.49 | 107 of 166 |
| A11k - A0k (training K 64 - 64) | 0 | -7.68 ± 13.71 (n 166) | +7.14 | 90 of 166 |
| A11k - A0k (training K 64 - 64) | 1 | -6.27 ± 13.76 (n 166) | +7.93 | 93 of 166 |
| A11 - A0 (training K 16 - 16) | 0 | -16.44 ± 15.54 (n 166) | +5.29 | 84 of 166 |
| A11 - A0 (training K 16 - 16) | 1 | -16.61 ± 15.58 (n 166) | +0.12 | 82 of 166 |
| A0k - formula (training K 64 - 16) | 0 | +55.36 ± 23.51 (n 166) | +15.33 | 89 of 166 |
| A0k - formula (training K 64 - 16) | 1 | +43.81 ± 23.97 (n 166) | +2.57 | 85 of 166 |
| A2sk - formula (training K 64 - 16) | 0 | +26.58 ± 17.69 (n 166) | +27.82 | 95 of 166 |
| A2sk - formula (training K 64 - 16) | 1 | +14.60 ± 18.25 (n 166) | +8.12 | 87 of 166 |
| A0k - A11k (training K 64 - 64) | 0 | +7.68 ± 13.71 (n 166) | -7.14 | 74 of 166 |
| A0k - A11k (training K 64 - 64) | 1 | +6.27 ± 13.76 (n 166) | -7.93 | 72 of 166 |
| A2sk - A11k (training K 64 - 64) | 0 | -21.10 ± 7.66 (n 166) | -16.89 | 60 of 166 |
| A2sk - A11k (training K 64 - 64) | 1 | -22.95 ± 7.70 (n 166) | -18.28 | 58 of 166 |

## Convergence of the four fits (|val(last) - val(last - 1000 steps)| < 0.5e-4 (AUDIT 4.0), from the fit history of this machine)

*A0k and A2sk: unregistered exploratory control (Gate 1, user decision D1 of 28 Nov 2026); decides no registered rule.*

| run | converged | moved over the window | window (steps) |
|---|---|---|---|
| A0k_s0 | yes | 0.14e-4 | 3000 - 4000 |
| A0k_s1 | no | 0.59e-4 | 3000 - 4000 |
| A2sk_s0 | yes | 0.16e-4 | 3000 - 4000 |
| A2sk_s1 | no | 0.61e-4 | 3000 - 4000 |

## Diverged, blocked and warnings (the four runs)

None.
