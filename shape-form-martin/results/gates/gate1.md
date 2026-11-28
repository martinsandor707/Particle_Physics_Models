# Gate 1 — Tracks A and B (28 November 2026)

Gate 1 was taken as two independent Fable reviews with fresh context, one per track. Each reviewer recomputed from
the stored per-event arrays of the machine of record (machine id `h200-g1056-97b197a7`) and from the code, and wrote
its own file. This file is the index and the state of the conditions; the criteria with their measured values are in
the two track files.

| Track | File | Verdict |
|---|---|---|
| A — closed-form models | `gate1_track_a.md` (criteria A–L) | **PASS WITH AMENDMENTS** |
| B — networks, ensembles, machine provenance | `gate1_track_b.md` (criteria A–N) | **PASS WITH AMENDMENTS** |

All numbers below are validation numbers (14,950 events), 10⁻⁴ nat per event, paired SE. Nothing here uses the test
split. No finding of either review changes a number, a rule outcome or a decision already taken.

## What the gate establishes

- **Provenance.** Every array behind a delta, a rule or a table was computed on the machine of record against the
  reference set created there (Track A: 484 tagged arrays, 82 registry rows, 77 checkpoints; Track B: 71 registry
  rows, 649 sidecars). No laptop array or row is read by a table; no fit was continued across machines; the registry
  is append-only across the result commits.
- **Cross-machine check** (laptop GPU, emulated stream of the machine of record; criterion: every event within
  10⁻⁴, mean within 10⁻⁶). Track B: `mlp_std`, `B2b_s0_x2`, `B2b_s1`, `B2a_s0_x2` bit-identical. Track A: formula,
  `A11_s0`, `A11k_s0`, `A11k_s1`, `A11p_s0` within 5.7·10⁻⁶ per event and 4.7·10⁻⁹ on the mean.
- **Recomputation.** Every Δ ± SE of the tables, every rule outcome (keep, replication, equal NLL, finalist and
  "cleaner" clauses, A11p screen logic and U1 / U2; promotion parts (a)–(e), I11 reading (i), I12, I13, I17, I4 (β))
  and every guard reproduces.
- **Mathematics of the families** (finalist chain): densities and survival functions against `scipy` and 50-digit
  references; cell masses sum to 1 within 5.8·10⁻⁷ in float32; no `log(softmax)`.

## Track A

- **Finalist: A11k, frozen object `A11k_s0`** (checkpoint SHA-256 `e0b97597…db65`, validation 18.119713, 104 fitted
  coefficients); `A11k_s1` is the replication (it moved 0.59 over its last window against a limit of 0.5: a monotone
  descent, no rerun required by the gate).
- **"Cleaner" than the legacy formula by the registered clause (c1): −6.95 ± 1.41 and −7.06 ± 1.45.** The gate's
  condition on this statement: it is never quoted without its decomposition.

| Step (report metric) | Seed 0 | Seed 1 |
|---|---|---|
| legacy formula → A2s: exact cell integration, refit (training K = 16) | +2.49 ± 0.82 | +2.39 ± 0.82 |
| A2s → A11: detector-frame halo (training K = 16) | −4.67 ± 0.88 | −4.66 ± 0.89 |
| A11 → A11k: training K 16 → 64, nothing else changed | −4.76 ± 0.94 | −4.79 ± 0.98 |
| **legacy formula → A11k** | **−6.95 ± 1.41** | **−7.06 ± 1.45** |
| for comparison, A11 − formula (both trained at K = 16) | −2.18 ± 1.26 | −2.27 ± 1.26 |

  Of the 7.0, 4.8 comes from training with the evaluation's number of fold points, a change of recipe that the legacy
  formula has not received; the model changes at equal training K give 2.2 ± 1.3, which alone does not reach the
  registered margin of 3. Whether the legacy formula trained at K = 64 would gain as well has not been measured.
- **Guards of the claim against the formula** (own columns): G-K −10.19 ± 1.37 / −10.52 ± 1.40 and G-bulk
  −6.75 ± 1.38 / −7.19 ± 1.42, both passed and resolved; G-region not failed and not resolved (flagged share 0.40 /
  0.44).
- **Waiver of G-region for `low_abar` (A11): upheld.** The gain there sits at z′ < 0, mostly at least 1.5 layers deep,
  where the model still undershoots the data. It is recorded as covering the halo inside A11k as well.
- **Short events** (166 with z_b < 1221 mm; no guard covers them). A11k against A11: mean −21.1 ± 17.2 / −22.3 ± 18.1,
  median +6.4 / +9.0, 87 / 89 events worse. Against the legacy formula: +47.7 ± 20.3 / +37.6 ± 20.7, median +36,
  96 events worse. The open check of the plan is answered: in A9 / A11 the mechanism is the halo pair (the detector
  halo takes over far-halo weight that also served deep, wide hits) — a trade-off, not a defect.

## Track B

- Nothing is promoted by the pre-registered rule; none of the four primary comparisons counts under reading (i),
  which the user confirmed on 28 Nov 2026 after the data, as ruled on 26 Nov before the runs.
- **Network finalist candidate (designated by the user): `B2b_s0_x2`**, replicate `B2b_s1`: −3.50 ± 1.62 and
  −3.92 ± 1.40 against `mlp_std`. Best rung on validation, not separated at 2 SE from the six-member ensemble or the
  distilled network; no simpler network within 1 SE. Winner's-curse ruling: 53 candidates, corrected validation gain
  about −2.5 ± 1.6. Its guards (requested after the result was seen) all pass.
- **B6 (capacity) is void**, not a null: the warm-start route was under-budgeted, the same-size control ends about 50
  worse than `mlp_std`.
- Milestone 1's "K is not a lever" concerned the evaluation K of models trained at K = 16; training K is a lever in
  both tracks (about 4.5 to 4.8).

## Conditions before the Milestone 2 commit

| # | Condition | State |
|---|---|---|
| A-A1 | the "cleaner" statement carries the K decomposition wherever it is quoted | met by this file and by the Milestone 2 entry of `PLAN.md` |
| A-A2 | frozen object, guards against the formula, short-event behaviour on record | met by this file and by the Milestone 2 entry of `PLAN.md` |
| B-A1 | status text of the Track B table of record corrected (re-issue, numbers unchanged) | **met** — re-check GO (`results/m2b_mlp/REVIEW.md` section 12); report-only re-issue on the machine of record on 28 Nov 2026, 20:16 UTC: table SHA-256 `3aceee12…619f` as predicted by the re-check, no number or boolean of `list_results.json` changed, none removed, registry unchanged (191 rows) |

**All three conditions are met: Milestone 2 is reached (28 November 2026).**

## Carried to later steps

- Every refit compared with the frozen A11k is trained at K = 64, or paired with a K-matched control (Track A, B1).
- PySR trajectory targets exclude the uninformative parameter rows and do not weight momenta below about 0.2 GeV as
  determined (Track A, B3).
- Lock file before Gate 2c: the winner's-curse set, the short-event row, the row without the event below the
  training momentum range, the G-region line against the formula (Track A, B4; Track B, B1, B6).
- Training K of the trained θ arms (Track B, B4).

## Incidents disclosed by the reviewers

- **Test lock, letter breached once.** A recursive text search of the Track B reviewer over the whole campaign folder
  read the bytes of the test cache and of the test-derived arrays; its whole output was one file name, and no content
  was shown or used. `results/test_access.log` is unchanged (two lines, SHA-256 `effa9734…0c60`). By the user's
  decision the incident is recorded and goes to Gate 2c. The Track A reviewer read, by a pattern-limited search, the
  six tracked JSON reports of `results/m0_parity/` (two hold Gate 0 summary numbers that the plan already prints); no
  array and no cache file.
- **Memory.** A script of the Track A reviewer reached 13.4 GB on the user's laptop and was stopped; none of its
  output is used. Since then every laptop process runs under a 4 GB cap.
