# Gate 1, Track A (closed-form models) - independent review

Date: 28 Nov 2026. Reviewer: Fable 5.2, fresh context (no part in writing, running or reviewing Track A before).
Scope: PLAN 6 ("Gate 1"), PLAN 13 (A6 revised, point 10; guard definitions), AUDIT 4.0 / 4.1, REVIEW 10.4 / 11 / 12,
PLAN 19-24 and 28. Track B is reviewed separately and is not touched here.

Subject: `results/machines/h200-g1056-97b197a7/` (registry, reference set, `runs/m2a_dist/`), the code in
`src/sfm/` and `scripts/run_m2a*.py` at commit `c03c823` (the files of Track A and of the metric are identical to
the commit of the Stage-2 run, `6663966`: `git diff` empty), and `common.py` (SHA-256 `ece3c67f...`, equal to the
Gate 0 checksum of the original and to the value in every registry row).

Units: 1e-4 nat per event, mean ± event-paired SE, validation (14,950 events), unless written otherwise.
Report-metric numbers (K = 64) and guard-metric numbers (K = 1024; bulk-restricted) are kept in separate tables
and are never combined in one difference.

---

## 0. Verdict

**Track A: PASS WITH AMENDMENTS.**

No number, rule outcome or provenance statement of the two reports failed its recomputation, the mathematics of the
families is right, and the cross-machine check passes. Nothing has to be rerun before the Milestone 2 commit. The
amendments are statements the record must carry, one constraint on every later refit, and a choice of the frozen
object.

| Criterion | Verdict |
|---|---|
| A mathematics of the families | PASS (two remarks) |
| B identifiability | PASS WITH AMENDMENT (flat directions to be handled before PySR) |
| C training curves | PASS WITH AMENDMENT (ruling on A11k_s1) |
| D loss-metric alignment | PASS |
| E every paired delta | PASS (492 table cells, guard tables, convergence table: no mismatch) |
| F selection | PASS |
| G guards and the waiver | PASS WITH AMENDMENT (waiver upheld; one guard line to add) |
| H the two open checks of PLAN 24 | done; no defect; the halo-specific pathway is confirmed as a trade-off |
| I provenance and cross-machine check | PASS |
| J multiplicity | PASS (statements listed) |
| K physical plausibility of A11k | PASS WITH AMENDMENT (four candid limitations) |
| L rulings | section 3 |

**For the user to decide** (section 3.4): whether the word "cleaner" is used without a K = 64 control of the legacy
structure (A0k); whether that control and its companion A2sk are run; acceptance of the short-event behaviour of
the finalist; acceptance of A11k_s1 without a rerun.

---

## 1. What was verified, and how

*By my own computation* (scripts in the reviewer's scratch folder `gate1_a/`, outside the repository; numpy,
scipy, mpmath; the campaign's library was imported only to rebuild registered models and to emulate the H200 fold
stream):

- every table cell named under E, the selection rules (F), the guards with their margins (G), convergence (C),
  from the stored per-event arrays with numpy only (no `sfm` import);
- tag, hash and registry audit of every Track A array and checkpoint (I);
- the metric itself: a loop written from the definition in `common.py` (fold, look-up, normaliser), run on the CPU
  on the emulated H200 fold points, reproduces the H200 arrays of the formula, A2s, A2c, A11 and A11k with rms
  2.7e-6 nat per event or less and mean differences below 5e-8;
- the cross-machine check on the laptop GPU through the unmodified `common.event_nll` (I);
- densities, survival functions, cell masses, gradients against `scipy.stats`, 50-digit arithmetic and adaptive
  quadrature (A); an independent quadrature of the detector-frame halo (H i); per-hit and per-component
  decompositions on the H200 fold points (G, H ii); parameter trajectories and maps (B, K).

*Read only:* the Fisher quantities H_j of the A11p screen (the decision logic on them was recomputed); the
identity record and the validation-parity report of the H200 (their content was read, and the formula part agrees
with my own recomputation); the documents named under "Scope"; the training code (`train.py`) and the driver.

*Run as they are:* the existing unit tests of the families on the CPU (208 passed, 4 skipped, 1 failed, see C3).

No training, no registry row, no file written in the repository other than this one.

---

## 2. Criteria

### A. Mathematics - PASS

**Primitives** (against 50- or 60-digit arithmetic)

| Function | float64 | float32 |
|---|---|---|
| `log1mexp` value / derivative | derivative 2.0e-16 relative, finite for all x < 0 | 7.6e-8 / 8.2e-8 |
| `log_ndtr` value / derivative, x from -2e4 to 8 | 6.2e-15 / 4.4e-15 | 3.7e-6 / 1.9e-6 (torch's own derivative: factor 209 off; the custom one is needed and right) |
| `log_erfcx` value / derivative, y up to 1e4 | 8.9e-16 abs / 4.5e-13 | derivative 1.9e-5 |
| `gauss_cell_logmass`, sigma 1e-3 ... 1e4 mm | 3.7e-14 | 1.5e-5 abs in ln mass (sigma >= 0.3 mm) |

**Radial families** against `scipy.stats` (Rayleigh for the Gaussian term, Burr XII (2, 1) for the Cauchy-like
term, exponential, Burr XII, Weibull; scales 0.5 to 2000 mm): ln S within 3.5e-15 (one case 8.7e-11, the scipy
value), ln dE/dr within 3.1e-15; ring masses from survival differences against adaptive quadrature of the
*density* (two independent code paths): within 1e-12; rings + S(700 mm) = 1 within 2.2e-16; float32 ring masses
within 2.7e-5. Legacy regularised halo (A0, A2e only): 4-node ring quadrature within 8e-9 for lambda >= 70 mm
(9.5e-4 at 5 mm); plane mass formula confirmed.

**Depth families** against `scipy.stats` (gamma, generalised gamma, inverse Gaussian, log-normal, Burr XII,
exponentially modified Gaussian): within 1.4e-13 (normalised log-densities). EMG against 50-digit arithmetic up
to sigma/tau = 3000: 2.5e-16 (float64), 1.5e-7 (float32). Exp * Erlang against numerical convolution: 7e-15.
Plateau (the depth profile of the finalist chain): 9e-16.

**Cell masses sum to 1** (all 77 registered models, 61 momenta in range, 9 outside from 0.0005 to 1000 GeV)

| | float32 (as registered) | float64 |
|---|---|---|
| finalist chain (A2s, A2c, A9 = A11, A11k, A11p, A11n), in range | <= 5.8e-7 | <= 2.6e-15 |
| all 77, in range | <= 1.3e-6 (A10_s1; A10_s0, A10-5, A10g, A9r_s1 at 1.0-1.1e-6) | <= 2.6e-15 |
| all 77, outside the range | <= 4.0e-6 (A2e) | <= 2.8e-14 |

Every value finite. The float32 excess over 1e-6 in five runs that were not kept is the rounding of ln P
(ulp of a float32 near 8 is 9.5e-7), not an integration error: the same models give 2e-15 in float64.

**Exact cell integration is converged.** A11k_s0 as registered (float32, 5 coarse and 16 fine Gauss-Legendre
nodes per z cell) against a float64 reference with 24 and 128 nodes: largest |Δ ln P| over cells with P > 1e-9:
1.9e-3 at 0.0895 GeV, 1.0e-3 at 0.3 GeV, 3.9e-5 at 1 GeV, at most 2.3e-5 above (the cells that hold a kink of the
track profile); KL at most 2.3e-8 nat. On the report metric (2,560 events, identical fold points): registered
minus reference **+0.01 ± 0.01**, largest event 9.9e-4 nat (halo reference included), 1.7e-4 nat (core alone).

**Gradients.** Finite for all 77 models at momenta from 0.0005 to 1000 GeV (float32). For the finalist structure
at parameter extremes: 94 single-parameter extremes (both ends of every link; generous values of the linear
parameters) all finite in value and gradient; of 1,404 pairwise link extremes one is not finite (remark C1).

**No `log(softmax)`**: none in `src/`, `scripts/` or `common.py` (`git grep`); normalisations are `log_softmax`
or `logsumexp`. **Logs and divisions** (by reading): every logarithm of a model quantity has a clamp or a floor
(`R_TINY`, `clamp_min(1e-12)`, the 1e-6 floor of the acceptance, the +0.03 of the Bragg factor, the 1 mm floor of
the range, `clamp_max(-tiny)` in the ring masses, `LOG_ZERO` and `clamp_min(1e-6)` in the halo); cos θ in the
halo is positive for every node (θ <= 0.63 rad).

### B. Identifiability - PASS WITH AMENDMENT

**Seeds agree** (KL between the maps of two seeds, 49 momenta over the training range; largest |Δ ln P| over cells
with P > 1e-6)

| Pair | KL mean | KL max (where) | at 20 GeV | median of max \|Δ ln P\| |
|---|---|---|---|---|
| A11k seed 0 / 1 | 0.33 | 1.7 (0.10 GeV) | 0.08 | 0.034 |
| A11 seed 0 / 1 | 10.1 | 82 (0.11 GeV) | 0.07 | 0.039 |
| A11 seed 0 / 2 | 12.2 | 95 (0.10 GeV) | 0.28 | 0.035 |
| A2s seed 0 / 1 | 8.2 | 64 (0.10 GeV) | 0.07 | 0.040 |

On validation: A11k_s1 - A11k_s0 = -0.11 ± 0.19; A11_s1 - A11_s0 = -0.08 ± 0.21. Largest relative difference of
a raw trajectory between the A11k seeds: 2.2 % (`log_sp_sz`); between the A11 seeds 11 % (the same row). Halo
scalars: L = 172.4 / 173.4 / 173.0 mm (A11, three seeds), 176.4 / 177.4 mm (A11k); R = 285.1 / 283.0 / 286.4 and
287.2 / 285.1 mm; weight 1.32-1.33 % and 1.37-1.39 %. **No label switching**: the three radial terms are different
families, the components are different forms, and all seeds give the same assignment.

What seed agreement does not show: every fit starts from the same legacy coefficients, so the seeds differ in the
minibatch and fold streams only. A flat direction drifts alike in all seeds. Flat directions were therefore looked
for directly (change of the map for a 10 % change of each momentum-independent constant of A11k_s0, mean KL):

- **`log_Rf` is dead.** The far-halo radial scale is 1.16e6 mm (A11k), 1.1e6 (A11, A2c), 5.2e5 (A2s), 2.5e5
  (legacy). Any value above 1e5 mm gives the same map (KL < 1e-4); the component is "dE/dr constant out to the
  disc edge". One of the 104 constants carries no information.
- Nearly flat (KL below 0.01 for 10 %): `q_1`, `q_sig`, `log_Lf` (far-halo attenuation 1229-1384 mm across
  runs), `R0`, `zt0`, the halo's R. For comparison `k_R`: 113.
- **Spike in depth: a ridge.** `sp_z` = 4.5-6.2 mm with sigma_z = 0.67-3.7 mm sits astride the z-bin edge at
  6.25 mm; with exact integration the two rows determine one number per momentum, the split of the spike between
  z-bins 15 and 16 (A11k: 99.5 % / 0.5 % at 0.0895 GeV, 59 / 41 at 1 GeV, 53 / 47 at 20 GeV; less than 0.06 %
  elsewhere). The seed disagreement at 0.1 GeV above is this split (0.8 % against 2.7 % in bin 16).
- From the A11p screen (read): 10 of the 58 momentum coefficients have a removal cost below 0.2 on both seeds.
- **Parameters at floors or beyond the grid:** the track range sits on its 1 mm floor at 0.0895 GeV (track weight
  6e-4 there); the plateau's `ell` exceeds the grid at 20 GeV and `w2` is of its size (1481 and 1509 mm, 1169 and
  1178 mm in the two A11k seeds: the documented ridge); at z' = 1 m the "Gaussian core" has sigma = 1.9 m at
  20 GeV with fraction 0.7 %, and the Cauchy term R = 5.8 m at 0.09 GeV where there is no energy. The Gaussian
  term is the widest of the three at depth for p >= 2 GeV: the names "core, body, halo" are not literal along z'.
- **Components with negligible weight:** track below 0.15 GeV (<= 0.3 %), shower at 0.0895 GeV (0.4 %), end blob
  above 2 GeV (<= 1.3e-4), far halo 0.14-0.8 % throughout.
- The halo's L and R are far from their floors (10 and 5 mm).
- **The lower end of the momentum range is extrapolation.** The training split has 2 events below 0.1 GeV, 8
  below 0.15 GeV and 58 below 0.2 GeV (of 69,783); the validation split has none below 0.1747 GeV and 10 below
  0.2 GeV. The seed differences at 0.10 GeV in the table above are differences between extrapolations and are
  invisible to the validation metric.

Amendment (finding B3): the trajectory targets of the PySR stage must not treat these rows, or the trajectories
below about 0.2 GeV, as measured functions.

### C. Training curves - PASS WITH AMENDMENT

All 77 histories (from `done.json`; the `fit.log` values are identical): no non-finite validation or training
value anywhere, no skipped batch, last iterate selected at the final step in every run, no resumed fit, the
registered array mean equals the last logged validation value in every run. **There is no recovered non-finite
value to report as a warning.** The convergence column of both reports is reproduced for all 77 runs.

A11k_s1 over its last 1000 steps: 18.119760 -> 18.119729 -> 18.119701, that is **-0.59**, monotonically
downwards (limit 0.5). Context: every polynomial run of seed 1 moves downwards over the same window, by 0.30 to
0.67 (A2s -0.41, A2c -0.40, A9 = A11 -0.37, A7 -0.38; the two primaries that were rerun for it, A4 -0.57 and
A5 -0.67), while the seed-0 runs of the same structures move by +0.09 to +0.18: it is a property of the seed's
minibatch sequence, 0.2 larger at K = 64. The two A11k seeds end 0.11 ± 0.19 apart.

**Ruling.** No rerun is required. (i) The direction is downwards: a longer fit is expected to strengthen, not
weaken, the comparisons in which A11k_s1 is the better side. (ii) No rule outcome can depend on it: the finalist rule has a
margin of 4.8, clause (c1) needs Δ_1 <= -1.5 and has -7.06. (iii) The frozen object must be **one** checkpoint:
it is **A11k_s0**, the seed that satisfies the registered convergence rule (moved 0.11) and the first seed of the
registration; it is not the seed with the lower validation mean, so nothing is selected on validation. A11k_s1 is
the replication. If the user prefers an anchor of seed 1, a doubled-step rerun of A11k_s1 with its comparators
comes first; I see no reason for it.

A1 "not converged" (moved -1.27 and +0.61): true of all network-provider runs but one (A2n, A4n-A10n, A11n:
0.55 to 2.8; A2n_s2 0.09). Their last iterates scatter by about 2 around the best value seen (A1_s1: +2.2 above
its value at step 1000). A1 - A0 = +2.9 / +2.6 is therefore "no gain from network-predicted parameters", not a
resolved loss. A1 is a control and no rule consumes it; the same reading applies to "A11n - A11 = +1.6 ± 1.2".

### D. Loss-metric alignment - PASS

Training loss: mean per-event NLL of `sfm.metric.event_nll` (the operations of `common.event_nll`) with
K = `k_train` i.i.d. fold points from a dedicated generator; selection "last" at step 4000; registry evaluation:
unmodified `common.test_nll` at K = 64 inside `deterministic()`. From `done.json` (spec, build arguments, fit
configuration) and `init.json`: **A11k_s<seed> differs from A11_s<seed> in `k_train` (16 -> 64) and in the name,
rung and note fields, and in nothing else**; same start (the fitted A2s of the seed, hash verified in
`init.json`), same schedule, seed, learning rate 0.003 -> 0.0002, batch 256, 4000 steps, same code commit. The
legacy formula was trained in the earlier study with K = 16 (`N_FOLD`), as were A0, A2s, A2c and A11.

### E. Every paired Δ ± SE - PASS

Recomputed with numpy from the stored arrays and compared with the printed cells (tolerance: the rounding):

| Table | Cells | Mismatches |
|---|---|---|
| Stage 2 comparisons (33 rows x all events and six strata) | 231 | 0 |
| Stage 1 secondary strata (46 rows x 4) | 184 | 0 |
| Stage 0 list (A0, A1, A2e, A2s, A2n) | 14 | 0 |
| Primaries: both seeds, two-seed mean, against the formula, against A2c | 32 | 0 |
| Exploratory rows (all 18 rungs, both seeds where they exist) | 25 | 0 |
| Network column | 6 | 0 |

Also equal: A2c - A2s (-0.16 ± 0.12, -0.13 ± 0.12); A9 at step 0 (-0.58 ± 0.60, -0.64 ± 0.60); formula - MLP
+23.24 ± 2.94; the guard tables of A9, A11 (three seeds) and A11k (section G); the convergence table (77 runs);
the strata sizes (1462 / 13488; 11096 / 3854; 166 / 14784).

### F. Selection - PASS

- **Keep rule, replication, equal NLL (Stage 1).** A9 kept on both seeds and replicated (-4.67 ± 0.88,
  -4.66 ± 0.89, two-seed mean -4.66 ± 0.89); A4, A5, A10 worse; A7, A8 equal NLL and not kept. Exploratory: A9r
  kept and replicated; no other rung kept. Seed 1 of an exploratory rung exists exactly where seed 0 passed keep
  or equal NLL. The rerun pairs of the convergence rule (A4_s1, A5_s1, A10_s0 with their A2s reruns) are used as
  registered. All flags of the report are reproduced.
- **Finalist rule (REVIEW 10.4).** Seed 0: A11k best; A2s +9.43 ± 1.30, A11 +4.76 ± 0.94, A11p +4.83 ± 0.95.
  Seed 1: +9.45 ± 1.33, +4.79 ± 0.98, +4.85 ± 0.98. Eligible on both seeds: A11k alone. A11n beats no candidate
  but A2s: no escalation. Bootstrap of the selection: A11k is selected in every replicate, selection optimism 0.
- **"Cleaner".** (c1): A11k -6.95 ± 1.41, -7.06 ± 1.45, mean -7.00: met. A11 (-2.18, -2.27), A11p (-2.12,
  -2.22), A11n (-0.55, -0.61): not met. (c2): no model has at most 90 constants (A11p: 99).
- **A11p.** The screen table is internally consistent (Q = ½|H|c², thresholds, both flags: 0 inconsistencies in
  2 x 58 rows); the top-down rule on both seeds gives Z_0 (six coefficients) and Z (five; `logit_far` degree 3
  vetoed by the short-event condition) as stored; file hash as quoted. Order on the machine: A11 rows 15:51-15:53
  UTC, screen 16:09:39, A11p fits 16:10-16:11. Acceptance: +0.066 ± 0.074 (z 0.89) and +0.051 ± 0.074: equal
  NLL holds, on seed 0 by 0.008. U1: Δ^S + 2 SE = +2.47, +1.76 against 45.03. U2: 70 and 65 against 95.
  P(Bin(166, ½) > 95) = 0.026 as stated. The pruned structure has 99 constants, the masked coefficients are zero.
- **Information.** No rule was evaluated with information it should not have had. The run list and the rules
  (AUDIT 4.0 / 4.1, A11k and A11p included) date from 24 Nov; the mechanical finalist rule, "cleaner" and the
  A11p specification from 26 Nov 11:07 UTC, before any Stage-2 fit (28 Nov 15:50 UTC); the screen uses training
  events only; selection is by last iterate. Three things were fixed with Stage-1 validation numbers in view and
  are disclosed in the record: the content of A11 (A9 without A9r, a user decision between two rungs that cannot
  be merged, in favour of the pre-registered primary), the relevance threshold of U2, and the replication clause
  of (c1), which makes the criterion stricter.

### G. Guards - PASS WITH AMENDMENT

**Report metric (K = 64), for reference**

| Pair | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| A9 = A11 - A2s | -4.67 ± 0.88 | -4.66 ± 0.89 | -4.70 ± 0.90 |
| A11k - A2s | -9.43 ± 1.30 | -9.45 ± 1.33 | |
| A11k - A11 | -4.76 ± 0.94 | -4.79 ± 0.98 | |
| A11k - formula | -6.95 ± 1.41 | -7.06 ± 1.45 | |

**G-K (K = 1024; own table)**: difference, then the margin `guard - 0.5 main`

| Pair | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| A9 = A11 - A2s | -4.65 ± 0.88; -2.31 ± 0.44 | -4.63 ± 0.89; -2.30 ± 0.44 | -4.68 ± 0.90; -2.33 ± 0.45 |
| A11k - A2s | -13.18 ± 1.25; -8.47 ± 0.67 | -13.39 ± 1.27; -8.66 ± 0.69 | |
| A11k - A11 | -8.54 ± 0.87; -6.16 ± 0.50 | -8.76 ± 0.90; -6.36 ± 0.52 | |
| A11k - formula | -10.19 ± 1.37; -6.72 ± 0.72 | -10.52 ± 1.40; -6.99 ± 0.73 | |

**G-bulk (stratum z_b >= 1221 mm, 14,784 events; own table)**: difference, then the margin against the report
metric on the same stratum

| Pair | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| A9 = A11 - A2s | -4.43 ± 0.87; -2.03 ± 0.44 | -4.45 ± 0.88; -2.04 ± 0.44 | -4.50 ± 0.89; -2.06 ± 0.45 |
| A11k - A2s | -9.66 ± 1.28; -4.97 ± 0.74 | -9.65 ± 1.31; -4.94 ± 0.77 | |
| A11k - A11 | -5.23 ± 0.91; -2.94 ± 0.58 | -5.20 ± 0.94; -2.90 ± 0.62 | |
| A11k - formula | -6.75 ± 1.38; -2.97 ± 0.77 | -7.19 ± 1.42; -3.41 ± 0.80 | |

All passed and resolved (margins 3.9 to 12.7 SE below zero). The gain of A11k over A11 is larger in the G-K
table than in the report-metric table: A11k is the sharper map, and the less biased estimator favours it more.

**G-region (hit term by hit-centre class, K = 64 points)**

| Pair | flagged | of which low_abar | flagged* | inner | normalisation | flagged share | margin `flagged - 0.5 main` | verdict |
|---|---|---|---|---|---|---|---|---|
| A11 - A2s, s0 | -3.31 ± 0.55 | -2.97 ± 0.53 | -0.77 ± 0.17 | -1.32 ± 0.61 | -0.04 ± 0.02 | 0.709 | -0.98 ± 0.37 | FAILED |
| A11 - A2s, s1 | -3.33 ± 0.55 | -3.00 ± 0.53 | -0.75 ± 0.17 | -1.29 ± 0.61 | -0.04 ± 0.02 | 0.715 | -1.00 ± 0.38 | FAILED |
| A11 - A2s, s2 | -3.39 ± 0.56 | -3.04 ± 0.54 | -0.78 ± 0.17 | -1.27 ± 0.62 | -0.05 ± 0.02 | 0.721 | -1.04 ± 0.38 | FAILED |
| A11k - A2s, s0 | -2.47 ± 0.56 | -2.25 ± 0.54 | -0.65 ± 0.18 | -6.82 ± 1.13 | -0.14 ± 0.02 | 0.262 | +2.25 ± 0.61 | not failed, resolved |
| A11k - A2s, s1 | -2.44 ± 0.56 | -2.24 ± 0.54 | -0.63 ± 0.18 | -6.86 ± 1.16 | -0.15 ± 0.02 | 0.259 | +2.28 ± 0.62 | not failed, resolved |
| A11k - A11, s0 | +0.84 ± 0.09 | +0.72 ± 0.06 | +0.12 ± 0.07 | -5.50 ± 0.93 | -0.11 ± 0.01 | -0.18 | +3.23 ± 0.47 | not failed, resolved |
| A11k - A11, s1 | +0.89 ± 0.09 | +0.76 ± 0.06 | +0.12 ± 0.07 | -5.58 ± 0.97 | -0.10 ± 0.01 | -0.19 | +3.28 ± 0.48 | not failed, resolved |
| **A11k - formula, s0** (own loop) | -2.75 ± 0.64 | -3.32 ± 0.60 | +0.13 ± 0.22 | -4.53 ± 1.18 | +0.33 ± 0.02 | 0.395 | +0.73 ± 0.64 | **not failed, not resolved** |
| **A11k - formula, s1** (own loop) | -3.08 ± 0.63 | -3.18 ± 0.60 | -0.36 ± 0.21 | -4.04 ± 1.23 | +0.06 ± 0.03 | 0.437 | +0.45 ± 0.66 | **not failed, not resolved** |

The waiver line (flagged* in place of flagged) for A11 - A2s: share 0.165 / 0.162 / 0.167, margin +1.57 ± 0.41,
+1.58 ± 0.41, +1.57 ± 0.42: as reported. The rows against the formula are new: the reference set holds no
G-region arrays of the formula, so I rebuilt its map (`legacy_centre` with the legacy coefficients, which
reproduces the H200 formula array with rms 2.7e-6 per event) and decomposed on the H200 fold points.

**Mass monitors** (mean model mass; A2s -> A11 -> A11k, seed 0): beyond z_b 3.4674e-3 -> 3.4683e-3 -> 3.4776e-3
(a change of 1e-5, 0.3 % of itself);
cells with Ā <= 0.01: 1.69e-5 -> 1.63e-5 -> 1.58e-5; last ring 1.937e-3 -> 1.940e-3 -> 1.924e-3; first z-bin
0.96e-5 -> 3.27e-5 -> 3.33e-5 (the halo's backward wedge reaches the first z-bin); outside the bulk region
1.7075e-2 -> 1.7114e-2 -> 1.7138e-2; total 1. No mass is parked behind the normaliser or in dead cells.

**Audit of the waiver (G-region, class `low_abar`, for A11).** The stated reason is that the class is by geometry
where a backward-cone detector-frame halo has its support. Measured:

1. The class is 406 of 4096 cells: 329 at z' < 0 (in front of the shower origin, reachable only on one side of a
   tilted event) and 77 at z' >= 1150 mm. Hits with their centre in it carry 0.29 % of the validation energy, all
   but 0.003 % at z' < 0.
2. The gain sits at z' < 0 and nowhere else: -2.96 ± 0.53 there, -0.01 at z' >= 1150 mm.
3. It is energy inside the detector, not at its edge: -2.79 ± 0.46 comes from hits whose centre lies at least 1.5
   layers deep in the detector frame (22 % of the class's energy), -0.17 ± 0.22 from the first two layers. For
   those hits the density rises by about 0.4 nat: hits a few layers deep and far out on the tilt side, where an
   attenuation in the detector frame is the relevant geometry and the product "core x acceptance template" is not.
4. Data against model mass in the backward, wide block (z' < -6.6 mm, r >= 203 mm): data 0.313 % of the energy;
   formula 0.196 %, A2s 0.203 %, A11 and A11k 0.256 %. The halo moves the model towards the data and still
   undershoots: no over-allocation.
5. The normalisation term is -0.04 ± 0.02; the mass in dead cells falls; G-K and G-bulk hold at 4.6 to 5.3 SE;
   outside the waived class the rule passes and is resolved.

**The waiver is upheld.** One precision for the record: only 4.4-4.5 % of the halo's own mass lies in the class
(all of it at z' < 0); the class dominates the gain because the model without the halo is a third too low there,
not because the halo lives there. The halo's largest mass is at 0 <= z' < 300 mm (62 %).

**A11k needs no waiver - confirmed by the letter, with a qualification.** Against its registered comparator A2s
the flagged share is 0.26 and the margin +2.25 ± 0.61 / +2.28 ± 0.62. The reason is dilution: the halo's part is
unchanged (the hits at least 1.5 layers deep still give -2.79 ± 0.46 in A11k), and the K = 64 training adds
-5.5 in the inner class while it costs +0.73 at first-layer hits of the class. The waiver's subject, the halo, is
in A11k as it is in A11; the audit above covers it.

Amendment (finding A2): the record adds the guard lines of the comparison that carries the claim, A11k against
the formula: G-K and G-bulk passed and resolved; G-region not failed, flagged share 0.40 / 0.44, not resolved at
2 SE.

### H. The two open checks of PLAN 24, extended to A11k

**(i) Independent quadrature of the detector-frame halo.** Own numpy code from the documented formula (closed
form in z', Gauss-Legendre in r, midpoint in the azimuth), checked against a three-dimensional Riemann sum of the
integrand with the indicator and no closed form (10 cells: 6.3e-6 relative). Reference a: the same 24 angle nodes
with 6 radial and 720 azimuth nodes; reference b: 200 quantiles of the 69,783 training angles (the stored angle
file equals the training split's angles exactly; no validation angle enters), 4 and 360 nodes. Registered: 24
angle nodes, 2 radial, 24 azimuth, float32.

| | A11_s0 | A11k_s0 | A11k_s1 |
|---|---|---|---|
| L, R, weight | 172.4 mm, 285.1 mm, 1.32 % | 176.4 mm, 287.2 mm, 1.37 % | 177.4 mm, 285.1 mm, 1.39 % |
| registered against b: KL / total variation | 2.0e-5 nat / 1.0e-3 | 2.0e-5 / 1.0e-3 | 1.9e-5 / 1.0e-3 |
| largest \|Δ ln P\| over the cells holding 99.9 % of the halo | 5.2e-2 | 5.1e-2 | 5.1e-2 |
| **halo mass in front of z_b, mean over the 166 short events** (registered / reference) | 0.94193 / 0.94193 | 0.94074 / 0.94074 | 0.94045 / 0.94046 |
| largest difference over the 166 events | 8.6e-5 | 8.4e-5 | 8.3e-5 |
| **halo mass in deep, wide cells** (z' >= 300, r >= 200 mm; registered / reference) | 0.11566 / 0.11565 | 0.11914 / 0.11914 | 0.11931 / 0.11931 |
| largest \|Δ ln P\| in those cells (within the 99.9 % set) | 3.2e-3 | 3.2e-3 | 3.1e-3 |

Reference a gives the same figures as b: the 24 angle nodes are not the limitation; the 5 % deviations are single
cells cut by the wedge boundary (2 radial x 24 azimuth nodes on a kinked integrand), as the module documents.
Halo mass in front of z_b as a function of z_b (A11k_s0; registered = reference to four digits): 0.16 at 10 mm,
0.41 at 100, 0.62 at 200, 0.77 at 300, 0.89 at 450, 0.95 at 600, 0.98 at 800, 0.994 at 1000, 0.9987 at 1221 mm.
Effect of replacing the registered halo map by reference b on the report metric: all events +0.00 ± 0.00, short
events -0.18 ± 0.14, largest event 2.4e-3 nat (A11_s0 and A11k_s0 alike). **The halo component is integrated
correctly; its mass in front of z_b and its density in deep, wide cells are right.** The normalisation term on
the 22 events with z_b < 600 mm (-18.3 ± 10.9 for A11 - A2c, the model mass in front of z_b lower by 0.18 %) is
the halo's own depth profile (5 to 84 % of it lies behind a back face at 600 to 10 mm), not an error.

**(ii) Difference of ln density between A11 and A2c at the deep hits of the short events, by component.** Hits
with centre at z' >= 300 mm and r >= 200 mm of the 166 events with z_b < 1221 mm (36.8 % of their energy; the
other events 7.4 %). Per-hit folded densities on the H200 fold points, split exactly into the additive parts of
the map; the totals reproduce the stored arrays to the last printed digit. NLL sign: positive = worse.

| | A11 - A2c, s0 | s1 | A11k - A2c, s0 | s1 | A11k - A11, s0 | s1 |
|---|---|---|---|---|---|---|
| short events, all terms (stored arrays) | +20.18 ± 7.73 | +21.80 ± 7.77 | -0.95 ± 19.92 | -0.47 ± 20.75 | -21.13 ± 17.24 | -22.26 ± 18.06 |
| hit term at the deep, wide hits | **+25.36 ± 6.17** | +27.06 ± 6.21 | **+47.16 ± 8.67** | +51.15 ± 8.87 | +21.80 ± 6.59 | +24.09 ± 6.79 |
| ... shower | -12.4 ± 7.9 | -10.9 ± 8.0 | +42.5 ± 8.5 | +48.8 ± 8.9 | +55.2 ± 9.1 | +60.0 ± 9.5 |
| ... far halo | **+127.5 ± 15.2** | +128.3 ± 15.4 | +96.7 ± 12.7 | +95.1 ± 12.6 | -31.0 ± 3.4 | -33.4 ± 3.7 |
| ... detector halo | **-90.5 ± 11.8** | -91.2 ± 11.9 | -97.5 ± 12.7 | -98.3 ± 12.8 | -7.2 ± 1.0 | -7.2 ± 1.0 |
| ... track, end blob | -0.5, +0.9 | -0.5, +0.8 | +3.5, +0.9 | +3.6, +0.9 | +4.1, 0.0 | +4.1, +0.1 |
| hit term at all other hits | -2.01 ± 4.52 | -2.13 ± 4.53 | -43.30 ± 16.63 | -47.12 ± 17.38 | -41.29 ± 15.41 | -44.99 ± 16.18 |
| normalisation term | -3.17 ± 1.49 | -3.13 ± 1.49 | -4.80 ± 1.97 | -4.49 ± 1.91 | -1.63 ± 0.75 | -1.36 ± 0.62 |
| mean density change at these hits | -0.68 % | -0.72 % | -1.25 % | -1.36 % | -0.58 % | -0.64 % |
| the other 14,784 events, deep, wide hits | +0.33 ± 0.13 | +0.66 ± 0.13 | -0.21 ± 0.16 | +0.37 ± 0.16 | -0.54 ± 0.11 | -0.29 ± 0.11 |

(Component rows: first-order split, (g_c of the first model - g_c of the second) / g of the second; their sum is
within 1.2 of the exact logarithmic term.) Share of each component in the density at these hits: A2c shower
86.7 %, far halo 12.5 %; A11 shower 87.5 %, far halo 9.2 %, detector halo 2.5 %; A11k 86.5 %, 10.1 %, 2.7 %.

**Finding.** The pathway named in REVIEW 12 and left untested is the mechanism: in A11 the detector halo takes
over far-halo weight (far-halo weight at 10 and 20 GeV: 0.63 % and 0.45 % against 0.88 % and 0.69 % in A2c), and
at deep, wide hits the far halo's loss (+127) is only partly returned by the detector halo (-91), which decays
with a length of 172 mm in detector depth. The diagnostic's sentence "nothing in it is specific to the halo" is
wrong for the mechanism (it is right for the size of the stratum mean). It is a trade-off of a model with one
momentum-independent halo, not a defect: the component is integrated correctly (i), the loss is 0.7 % of density
on 1.1 % of the events (0.22 on the overall mean), three quarters of it at hits within 300 mm of the events' own
back face (which hold half of that energy).

**A11k on the short-event stratum** (166 events; stored arrays; "worse" = by more than 1e-4 nat)

| Pair (K = 64) | Mean, s0 / s1 | Median | Worse | Better | 10 % trimmed mean |
|---|---|---|---|---|---|
| A11k - A11 | -21.1 ± 17.2 / -22.3 ± 18.1 | +6.4 / +9.0 | 87 / 89 | 78 / 77 | -16.1 / -15.5 |
| A11k - A2c | -0.9 ± 19.9 / -0.5 ± 20.8 | **+35.3 / +34.7** | **100 / 102** | 65 / 63 | +2.9 / +4.7 |
| A11 - A2c (for comparison) | +20.2 ± 7.7 / +21.8 ± 7.8 | +14.2 / +17.5 | 106 / 107 | 57 / 55 | +18.6 / +20.3 |
| A11k - formula | +47.7 ± 20.3 / +37.6 ± 20.7 | +36.4 / +35.3 | 96 / 96 | 67 / 69 | +41.8 / +31.7 |
| A2s - formula (for comparison) | +60.8 ± 13.4 / +49.6 ± 13.4 | +38.5 / +29.9 | 107 / 97 | 58 / 68 | +56.1 / +45.5 |

At K = 1024 (own line): A11k - A11 = -13.4 ± 15.8 / -13.6 ± 16.6, median +4.8 / +5.0, 87 / 88 worse. The two seed
pairs are near-copies (per-event correlation 0.997). By depth of the back face, A11k - A11, seed 0: z_b < 300 mm
(14 events) -349 ± 63; 300-600 mm (8) -200 ± 57; 600-900 mm (24) +61 ± 43; 900-1221 mm (120) +12.7 ± 17.1 with
median +18.7 and 70 worse against 49 better.

Read plainly: against A11 the stratum mean of A11k is not worse (-21 ± 17), but that mean is made by the 22
events whose back face is nearer than 600 mm, which gain 200 to 350; the other 144 are worse more often than
better. Against the control A2c the mean is zero and the median is +35, with 100 and 102 of 166 events worse: the
breadth test of the A11p conditions (at most 95), applied here as an illustration only, would fail as it does
for A11, while the size test passes. At the deep, wide hits A11k's deficit against A2c is twice A11's (+47
against +25); the addition comes from the shower component, which K = 64 training makes narrower. Every model
with exact integration, A2s included, is 38 to 69 worse than the legacy formula on this stratum (+0.4 to +0.8 on
the overall mean, contained in the reported differences). No registered rule concerns the finalist on this
stratum and no guard covers it (G-bulk excludes it).

### I. Provenance - PASS

- **Arrays.** 484 tagged per-event arrays of Track A and of the reference set (validation K = 64, K = 1024,
  bulk stratum, G-region classes): array SHA-256 equal to the sidecar, machine `h200-g1056-97b197a7`, native
  draw, launch grid 1056, seed 12345, batch 128, TF32 off, deterministic on, the same split fingerprint: no
  exception, no non-finite value, no file with "test" in its name.
- **Registry.** 120 Track A rows (82 names). For the latest row of each: array hash and mean, checkpoint file
  hash (77 checkpoints), stream, `trained_on` and `scored_on` the H200, device cuda, `common.py` hash, benchmark
  array hash, and `vs_formula` recomputed against the H200 formula array: no discrepancy. The laptop registry
  holds eight rows, all of Track B, none of Track A; `results.json` and `results_stage2.json` name the H200
  stream and reference no laptop array (the word "laptop" occurs once, in the labelled template note).
- **Fits.** All 77 checkpoints carry the H200 machine tag and one host id; no fit was resumed; every start,
  initialisation and network source recorded in `init.json` is an H200 run whose present file has the recorded
  hash; every comparator has a done-marker of the H200.
- **Reference set.** Created on the H200 on 25 Nov at a clean commit; six arrays with matching hashes; formula
  18.120407, MLP 18.118083, formula - MLP +23.24 ± 2.94: the targets of A6 point 3. Identity record: NVIDIA H200,
  132 x 2048, launch grid 1056, torch 2.14.0+cu130, generator check passed for 7 shapes and 4 seeds, pristine
  clone.
- **A0 at step 0** against the H200 formula array: largest event 1.14e-5, mean +9.9e-9: within 1e-4 and 1e-6.
- **A11_s0 = A9_s0 and A11_s1 = A9_s1 bit for bit**: the K = 64 arrays, the K = 1024 arrays and every weight
  tensor are identical.
- **Approval.** The approval file names the SHA-256 of the present Stage-1 `results.json` (`b4d3e3d7...`), which
  I recomputed; it precedes the first Stage-2 fit by four minutes.

**Cross-machine check** (laptop GPU, launch grid 144, emulated H200 stream at grid 1056 through
`sfm.refstream.test_nll_ref`, unmodified `common.event_nll`, inside `deterministic()`; 10.4 s of GPU time under
`gpu_lock`). Criterion: every event within 1e-4, mean within 1e-6.

| Model | Largest event | rms | Mean difference | Events above 1e-5 | Verdict |
|---|---|---|---|---|---|
| formula benchmark | 3.8e-6 | 6.7e-7 | -1.1e-9 | 0 | PASS |
| A11_s0 | 5.7e-6 | 6.1e-7 | -4.7e-9 | 0 | PASS |
| A11k_s0 | 5.7e-6 | 6.5e-7 | +2.0e-9 | 0 | PASS |
| A11k_s1 | 5.7e-6 | 6.3e-7 | -4.7e-9 | 0 | PASS |
| A11p_s0 | 5.7e-6 | 6.4e-7 | -1.4e-9 | 0 | PASS |

The formula figures equal those of the H200's own parity report of 25 Nov. The same computation on the CPU
(another arithmetic, not the registered criterion) gives means within 3.2e-8 and rms 4.6e-6, with one event
(index 9207, the same in all five models, the benchmark included) at 1.4-1.5e-4: a fold point that changes its
grid cell through a last-bit difference of its coordinates between CPU and GPU. Remark C4.

### J. Multiplicity

Six pre-registered primaries, each against A2s of its seed (z on seed 0 / seed 1; Holm over the six, one-sided
on seed 0):

| Primary | z | Holm-adjusted p | Outcome |
|---|---|---|---|
| A9 detector-frame halo | -5.28 / -5.23 | 3.9e-7 | kept and replicated |
| A7 Burr radial body | -1.90 / -1.66 | 0.15 | null (equal NLL) |
| A8 Weibull halo | -0.22 / -0.16 | 1 | null (equal NLL) |
| A4 EMG | +3.13 / +2.50 | 1 | worse |
| A5 generalised gamma | +5.10 / +5.02 | 1 | worse |
| A10 mixture, K = 3 | +16.5 / +17.5 | 1 | much worse |

Exploratory, and to be labelled so: the network column, A2c, every rung of the exploratory table (A9r and A12
among them), the strata columns, the short-event stratum, and all of Stage 2 as far as it is a comparison
(A11k - A11, A11p - A11, A11n). The finalist rule and "cleaner" are registered procedures, not tests.

The report may state: (1) of six pre-registered families one, the detector-frame halo, improves on the base, by
-4.7 ± 0.9 on two seeds and a third replication (-4.70 ± 0.90), significant after correction for six tests; (2)
EMG, generalised gamma and a pure mixture are worse, the Burr body and the Weibull halo change nothing resolvable;
(3) as an exploratory, replicated observation, training at the evaluation's K gains -4.8 ± 1.0 for the closed
form, with the same size in Track B; (4) by the registered rule the finalist is A11k, -7.0 ± 1.4 against the
legacy formula as trained, with the decomposition of section 3.2; (5) all of this on validation; the test claim
follows the final run. It may not state that the halo alone makes the closed form better than the legacy formula
by the registered margin (-2.2 ± 1.3), nor that a network-predicted parametrisation is worse (C, above).

### K. Physical plausibility of A11k - PASS WITH AMENDMENT

Checked on A11k_s0 and s1 at 0.0734, 0.0895, 0.2, 0.5, 1, 2, 5, 10, 20 and 25 GeV.

*Sound.* Depth profiles have the maxima one expects and no others: the first layer; the onset of the track
component in the z-bin at 38 mm, after a shallow dip at 26 mm between spike and track (inherited from the base
structure); the stopping point at low momentum (245 mm at 0.5 GeV, the fitted range); and the shower maximum,
moving from 51 mm at 2 GeV to 167 mm at 20 GeV; mean depth 33 -> 389 mm; r50 near 56 mm above 2 GeV. All
polynomial trajectories are smooth (at most two turning points over the range). Energy fractions in 21 coarse
blocks (hit centres against model mass inside z_b, so blocks cut by the first layers carry the cell smearing)
agree with the validation data within 5 % in every block beyond
z' = 19 mm that holds more than 1 % of the energy (for example z' 96-303 mm, r < 50 mm: data 26.8 %, model
27.3 %; 303-599 mm, r >= 203 mm: 3.65 % and 3.53 %). Against the legacy formula A11k is between 19 points
closer to the data (backward, wide block) and 6.5 points further (behind 1218 mm at mid radius, 0.1 % of the
energy). The area density rises with r only at z' < -26 mm, where the acceptance template makes it so. The largest
ratio between neighbouring z cells (7.7e5) is the template's floor at the detector front face, common to the
legacy formula; the core map's own largest ratio is 3.4e3 at 0.0895 GeV and 40 at 20 GeV. Halo: L = 176 mm,
R = 287 mm, weight 1.37 %, the same within 1 % on both seeds and within 3 % of A11.

*Limitations, to be said in the report.*

1. **The near-axis profile depends on the training K.** Mass within r < 6.3 mm: A11k against A11 +51 % at
   0.0895 GeV (0.226 against 0.150), +18 % at 1 GeV, +14 % at 20 GeV; peak-cell density x1.68, x1.28, x1.24;
   spike radial width 9.9 against 11.3 mm at 20 GeV and 5.8 against 7.6 mm at 0.0895 GeV. In the hit term the
   K effect is -73 at inner hits with r < 30 mm and +67 at 30-200 mm, net -5. The rings there (1.9 to 30 mm) are
   finer than the detector cell (48.6 mm), so this profile is a deconvolution whose sharpness follows the
   estimator. The K = 1024 guard prefers A11k by more (-8.5), so the sharper profile is the better estimate, and
   a larger training K would presumably sharpen it further. It is not a measured shower core at millimetre scale.
2. **Sub-cell structure in depth.** The spike's sigma_z of 0.67 to 3.7 mm against 12.9 mm cells is the ridge of
   section B: the registered map contains only the split between two z-bins. A density drawn from the formula at
   sub-cell resolution would show a feature the data cannot resolve.
3. **The halo is momentum-independent** in weight and shape (three constants). At 0.0895 GeV it supplies 61 % of
   the model mass at z' >= 300 mm, r >= 200 mm (a region holding 0.27 % there); at 20 GeV 39 % of the mass in the
   backward low-acceptance cells and 1.8 % deep and wide. Section H is the cost of this rigidity.
4. **The lower edge of the momentum range is weakly determined.** KL between A11k and A11 reaches 574 near
   0.13 GeV against 9.7 at 20 GeV; A11p differs from A11 by 548 at 0.0895 GeV at equal validation NLL; 8
   training events and no validation event lie below 0.15 GeV (section B). Below the range the map changes fast
   (r50 = 19 mm at 0.0895 GeV, 74 mm at 0.0734 GeV, the momentum of the one test event below the training
   range): the pre-registered second test number without that event (PLAN 13, A5) matters for this model.

Also: dead and nearly flat constants (B); the short-event stratum (H).

---

## 3. Rulings (criterion L)

### 3.1 Is A11k "cleaner", and may it be frozen?

**Under the registered criterion A11k is "cleaner" than the legacy formula, by clause (c1)**: Δ_0 = -6.95 ± 1.41
<= -3, Δ_1 = -7.06 ± 1.45 <= -1.5, two-seed mean -7.00 (per-event mean of the two seeds -7.00 ± 1.43). Clause
(c2) is not met by any model. The criterion was registered in this form: PLAN 5 defines the finalist as trained
at K = 64 and "cleaner" against the fixed value of the formula as it stands; nothing was reinterpreted to reach
the result. For this comparison G-K and G-bulk hold and are resolved, G-region is not failed and not resolved
(section G); the selection carries no optimism.

**A11k may be frozen as the Track A finalist and as the baseline of the PySR stage; the legacy formula does not
stay.** (The user may wish to see the two K = 64 controls of 3.4 item 1 before the anchor is used; the ruling
does not depend on them.) The frozen object is **A11k_s0**: checkpoint SHA-256 `e0b97597155ae6d0cb93097cd8bcf4a270cf56007919fb2d968c9f03ebb6db65`,
weights SHA-256 `ffbedfaea1b5feada38068eb35376a60041ec31d0d875fc852d90bfaf69063a8`, validation array SHA-256
`57c3dd0ce1b86462d04cc37269a564a3cb78fa179abda343464becfaa99fc607`, 104 constants, validation 18.119713
(ruling of section C).

Conditions: the statement of 3.2 wherever the result is quoted; finding B1 before any refit is compared with it.

What the ruling does not say: that the *structure* of A11k is better than the legacy structure by the registered
margin. That is not established (3.2).

### 3.2 What the report must say about K

A11k was trained with K = 64 fold points per hit, the legacy formula with K = 16; both are evaluated at K = 64.
The difference is three steps, each measured as a same-seed pair on the machine of record:

| Step (report metric, K = 64) | Seed 0 | Seed 1 |
|---|---|---|
| legacy formula -> A2s: exact cell integration, regularisers dropped, refit (K = 16) | +2.49 ± 0.82 | +2.39 ± 0.82 |
| A2s -> A11: detector-frame halo (K = 16) | -4.67 ± 0.88 | -4.66 ± 0.89 |
| A11 -> A11k: training K 16 -> 64, nothing else changed | -4.76 ± 0.94 | -4.79 ± 0.98 |
| **legacy formula -> A11k** | **-6.95 ± 1.41** | **-7.06 ± 1.45** |
| for comparison, A11 - formula (both trained at K = 16) | -2.18 ± 1.26 | -2.27 ± 1.26 |

The same steps at K = 1024 (guard metric; own table): +2.99 ± 0.81 / +2.87 ± 0.81; -4.65 ± 0.88 / -4.63 ± 0.89;
-8.54 ± 0.87 / -8.76 ± 0.90; total -10.19 ± 1.37 / -10.52 ± 1.40.

Required sentences, in substance:

1. "A11k is better than the legacy formula as trained by 7.0 ± 1.4. Of this, 4.8 comes from training with the
   evaluation's number of fold points, a change of recipe that the legacy formula has not received; the model
   changes at equal training K give 2.2 ± 1.3 (exact integration +2.5, detector-frame halo -4.7), which alone
   does not reach the registered margin of 3."
2. "The gain from the training K is not specific to the closed form: the network gains the same amount (Track B).
   Whether the legacy formula trained at K = 64 would gain it as well has not been measured."
3. Every later comparison with A11k names the training K of both sides.
4. The gap to the MLP is quoted like for like: A11k +16.3 ± 3.0 against `mlp_std` (trained at K = 16), and
   against the K = 64-trained network of Track B once that is gated; "30 % of the gap closed" compares a
   K = 64-trained formula with a K = 16-trained network and must not stand alone.

### 3.3 Before the Milestone 2 commit, and what can wait

Before the commit (text only, nothing to run): findings A1 and A2.
Before the affected later step: B1 to B5. Remarks: C1 to C8.

### 3.4 For the user

1. **"Cleaner" as a word.** By the registered criterion it applies. Like for like it is open. Two short fits
   would settle it and complete the 2 x 2 design: **A0k** (the legacy structure, `legacy_centre`, 101 constants,
   `k_train = 64`, seeds 0 and 1) and **A2sk** (A2s with `k_train = 64`, seeds 0 and 1, which is also the matched
   comparator for the halo's guards inside A11k). They are not registered: exploratory controls, labelled so,
   deciding no registered rule. On present numbers they are unlikely to change which model is frozen: a legacy
   structure that gained the full 4.8 would still be about 2.2 behind A11k (A11 against the formula at equal
   training K: -2.2 ± 1.3), outside one SE. It is not excluded: if A0k came within one SE of A11k, the choice
   of the finalist would return to the user, since A0k has three constants fewer and is not a registered
   candidate. They also decide whether the report may say that the structure, not only the recipe, is better.
   My recommendation: run both (four fits of about a minute on the machine of record) before the PySR stage
   builds on the anchor; neither is needed for the commit.
2. **Short events.** The finalist is neutral in the stratum mean against A11 and A2c, worse in the median and
   in the count against A2c, and 38 to 48 worse than the legacy formula (section H). No registered condition
   applies to A11k. Accept, or ask for a condition before the freeze.
3. **A11k_s1.** Accepted here without a rerun, with seed 0 as the frozen object. Say so if a rerun is wanted.
4. **The waiver** is upheld by this audit; it is recorded as covering the halo in A11k as well.

---

## 4. Findings

### (A) Blocking for the Milestone 2 commit (text conditions; no rerun)

**A1. The record must not say "cleaner than the legacy formula" without the decomposition.**
`RESULTS_stage2.md` and PLAN 28 state the verdict of clause (c1) and, separately, the K = 64 effect; neither says
that the margin is reached only through the training K, nor that the legacy formula was trained at K = 16.
Evidence: section 3.2 (A11 - formula = -2.18 ± 1.26 and -2.27 ± 1.26; A11k - A11 = -4.76 ± 0.94 and
-4.79 ± 0.98; `done.json` of A11 and A11k differ in `k_train` only). Fix: the sentences of 3.2 in the Milestone 2
entry of the plan and in any summary; the machine report stays as issued.

**A2. Three statements are missing from the record of the finalist.** (a) The frozen object is one checkpoint,
A11k_s0, with the hashes of 3.1; A11k_s1 is not converged by the registered rule (0.59 against 0.5) and is the
replication. (b) Guards of the claim against the formula: G-K and G-bulk passed and resolved; G-region not failed
and not resolved (flagged share 0.40 / 0.44, margin +0.73 ± 0.64 / +0.45 ± 0.66); "no waiver needed" holds
against A2s by dilution, the halo's low-acceptance gain being unchanged (section G). (c) The short-event stratum
of the finalist: the table of section H in two lines (mean, median, count against A11 and A2c; +38 to +48 against
the formula), with the sentence that no guard covers the stratum. Also to be said, as PLAN 28 already notes: the
guard verdicts printed for A11p against A11 ("FAILED", "not covered by the waiver") are verdicts on a comparison
without a gain (+0.07 ± 0.07) and mean nothing.

### (B) To fix before the affected later step

**B1. Every refit that is compared with the frozen A11k must be trained at `k_train = 64`** (PySR likelihood
refits and their controls C1 and C2, any closed-form arm of the θ track or of the geometry arm), or be paired with
a K-matched control. `sfm.sr.refit` takes its `FitConfig` from the caller and the default is 16; a "refit only"
control at K = 16 started from A11k would drift towards the K = 16 optimum and show a loss of up to 4.8 that has
nothing to do with the equation under test. To be fixed in the refit configuration and checked at Gate 2-pilot.
The Fisher weights of the trajectory targets should be computed at the K of the anchor as well.

**B2. A0k and A2sk** (3.4 item 1; user decision): recommended before the PySR stage builds on the anchor, and
needed before any statement that the structure, not only the recipe, is better than the legacy formula's.

**B3. Trajectory targets of the PySR stage** must exclude or fix the rows that carry no information (section B):
`log_Rf` (dead), the pair `sp_z` / `log_sp_sz` (one identified combination), `log_Lf`, `q_1`, `q_sig`, `R0`,
`zt0` (nearly flat), and must not weight momenta below about 0.2 GeV as if the trajectories were determined
there. Otherwise the search fits noise and the tail and slope rules anchored to the frozen finalist inherit an
undetermined far-halo scale.

**B4. Final test evaluation.** Pre-register for the Track A finalist, next to the headline: the row on the
short-event stratum with median and count, the second number without the event below the training range, the
G-region line against the formula. To be written into the lock before Gate 2c.

**B5. The count of constants.** 104 is the number of fitted coefficients; at least one (`log_Rf`) is dead and the
spike pair carries one degree of freedom. If the report compares numbers of constants with the legacy formula's
101 (which has the same dead constant), it should say so.

### (C) Remarks

- **C1.** The end blob's ln masses overflow float32 when the range exceeds about 1e19 times its depth width
  (`gauss_cell_logmass` computes in float64 and casts without a clamp): one of 1,404 pairwise link extremes
  (`log_R1` = +35 with `log_sez` = -12), and `k_R` outside about [-4, 6] (fitted 1.77). `ms_pow` = -30 (fitted
  1.56) gives a non-finite gradient. Not reachable from the fitted values (range at 1000 GeV: 4e7 mm); 0 skipped
  batches in 77 fits. A clamp before the cast would close it; relevant to refits "without clamps".
- **C2.** The halo as registered is defined by its quadrature (24 x 2 x 24 nodes): single cells on the wedge
  boundary deviate by up to 5 % from the integral. Effect on the metric 0.00 overall, -0.18 ± 0.14 on the short
  events. A reader who re-implements the formula needs the node set or accepts that difference.
- **C3.** `tests/test_families_components.py::test_centre_mode_parity_residual_is_legacy_float32_rounding` fails
  on a CPU-only run (1.9e-6 instead of below 1e-10). The difference is identical for every momentum and
  component, with KL 5e-14: a per-ring constant, two float32 ulp of a grid volume whose logarithm is rounded
  differently on CPU and GPU. No number of record is touched (A0 at step 0 reproduces the formula array). The
  test is not portable to the CPU; I did not repeat it on the GPU, which was reserved for criterion I.
- **C4.** A CPU evaluation on the emulated stream differs from the H200 arrays by 1.4-1.5e-4 in one event
  (index 9207), in every model and in the benchmark; on the laptop GPU the largest difference is 5.7e-6. Any
  later tolerance check must be made on a GPU, as registered.
- **C5.** A11p is accepted at equal NLL on seed 0 by 0.008 (z = 0.89). It is not the finalist and stays above 90
  constants, so nothing follows; its map differs from A11's by KL 548 at 0.0895 GeV at equal validation NLL.
- **C6.** Five runs that were not kept sum to 1 within 1.0-1.3e-6 in float32 (2e-15 in float64): rounding of
  ln P, not integration.
- **C7.** `fit.log` holds the absolute output path of the machine of record. The files are not tracked (the
  repository ignores `*.log`) and must stay so; the tracked JSON files use placeholders throughout.
- **C8.** REVIEW 12 and `SHORT_EVENTS.md` say that nothing in the short-event shift is specific to the halo.
  Section H shows the mechanism in A9 / A11 to be the halo pair. PLAN 24 already limits the statement to the size
  of the mean; the plan text should record the result of the open check.

---

## 5. Not verified

- The Fisher quantities of the A11p screen (three evaluations of the training objective per coefficient) were
  not recomputed; the decision logic on the stored values was.
- No training was repeated: that the fits are reproducible rests on A11 = A9 bit for bit on the H200.
- The K = 1024 and bulk arrays were used as stored (tags and hashes checked), not recomputed.
- The legacy formula's own training (K, selection) is taken from `common.py` (`N_FOLD = 16`) and the plan, not
  from a training record of the earlier study.
- The validation-parity and identity records of the H200 were read, not re-derived, except the formula part.
- The unit test of C3 on a GPU.
- Track B, the θ track, the PySR modules: out of scope.
- The H200 test copy was not used; everything ran on the laptop.

---

## 6. Integrity

- **Test split.** Not opened. No test cache, test array, `test_v3_nll.npz` or `test_event_number.npy` was loaded
  by any script of this review; the validation and training splits were read from `cache/pion_s1_trainval.pt`
  only; `shape-form-proton/` was reached only through `sfm.legacy`. `results/test_access.log` has exactly two
  lines, SHA-256 `effa9734743f51959806d7d8b87e2d262c10773a9be25f2104ceeca9557f0c60`, unchanged.
- **Search hygiene (disclosure).** No search of mine walked the campaign folder as a whole, the cache folder or
  `shape-form-proton/`. One content search touched a folder that also holds test-derived arrays, before the rule
  against it was issued: `grep -rn 'common.py' results/m0_parity/*.json | head -5`, run
  from `shape-form-martin/`. The shell pattern limited it to the six JSON reports of that folder
  (`c1_reference_stream.json`, `cache_build.json`, `checksums.json`, `checksums_verify.json`,
  `mc_noise_val.json`, `parity.json`); no `.npy` array and no cache file was read. Two of the six are Gate 0
  reports that contain test summary numbers already quoted in the plan. It printed three lines, from
  `checksums.json` (lines 2424, 8000, 8001) and `checksums_verify.json` (line 16), all file names and checksum
  keys. I then read lines 7996-8008 of `checksums.json` (the checksum entry of `common.py`). My other recursive
  searches were confined to `src/sfm` (a `grep -r` for "softmax") and to the H200 machine directory (a `grep -rl`
  over its text files for a path string, and the tag audit, which loaded and hashed its `.npy` arrays and found
  no file with "test" in its name); neither holds a test-derived file. Later searches used `git grep` or named
  files.
- **Writes.** This file, and scratch files in the reviewer's scratch folder outside the repository. No other
  file in the repository was created or changed (`git status` before and after the unit tests identical; the
  tests ran with bytecode and the pytest cache disabled). No git command that writes. `shape-form-original/` and
  `shape-form-proton/` untouched. The GPU lock file in the ignored cache folder was written by `gpu_lock`, as it
  is by every holder. At the end of this review `git status` also lists two modified Track B files
  (`scripts/run_m2b_list_report.py`, `tests/test_run_m2b_list.py`) and the Track B gate file; they were changed
  by others while this review ran and are not mine.
- **Training and registry.** No training, no registry row, no evaluation written anywhere but scratch.
- **GPU.** Used once, for the cross-machine check, 10.4 s under `sfm.gpulock.gpu_lock`. Everything else on the
  CPU with CUDA hidden.
- **Resources (incident).** The first version of my halo quadrature built its node arrays in one piece and
  reached 13.4 GB of memory on the user's laptop before the coordinator stopped it; no result of that run is
  used. It was rewritten in chunks (peak 1.0 GB) and every later script ran under a hard 4 GB cap with at most
  four threads (largest peak 2.9 GB).
- **H200.** Not contacted. This file contains no host address, port, key path or absolute home-directory path.
