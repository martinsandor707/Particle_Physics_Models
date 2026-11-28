# Gate 1 - Track B (networks, ensembles, machine of record)

28 Nov 2026. Reviewer: Fable, fresh context, independent of the Track B worker and of the earlier reviews
(`results/m2b_mlp/REVIEW.md`). Track A (closed forms, the formula) is the other reviewer's scope and is not repeated.

State reviewed: branch `shape-form-martin` at `c03c823`. The code under `scripts/`, `src/`, `configs/` and `common.py`
is identical to `d7994db`, the commit of the last H200 job (`git diff --stat`: empty). H200 records as committed in
`5ddfd9f` (batch 1), `17bb126` (rest of the list) and `fd1b40b` (companions, requested guards).

All numbers are validation numbers (14,950 events), unit 10⁻⁴ nat per event, paired SE (sd of the per-event
difference, ddof 1, over √n). Machine of record: `h200-g1056-97b197a7`. Report metric = unmodified `common.test_nll`,
K = 64. Guard metrics (K = 1024; bulk-restricted on the stratum z_b ≥ 1221 mm, n = 14,784) stand in their own columns.

## 0. Verdict

**Track B: PASS WITH AMENDMENTS.**

- Every number behind a table, a delta or a rule was recomputed from the stored H200 arrays with my own numpy code and
  agrees with the tables to the printed digits. No promotion, no primary comparison under reading (i), no selection
  changes.
- Provenance holds: 71 of 71 Track B registry rows, their arrays, sidecars and checkpoint files are consistent, were
  scored on the H200 against the reference set created there, and the registry is append-only across the three commits.
- Cross-machine check: the four K = 64 arrays recomputed on the laptop GPU with the emulated H200 stream are
  **bit-identical** to the H200 arrays.
- One blocking item for the Milestone 2 commit (A1): the table of record must be re-issued with corrected status
  texts (I11 confirmed; requested guards labelled as requested after the result; B6 marked void). No number changes.
- B6 (capacity): no defect in the code of the route; the route was under-budgeted and its registered expectation was
  wrong. The comparison is void. No rerun is required.
- B2b: status wording is correct everywhere. It is the best rung on validation; it is a sub-cell-scale sharpening of the
  map, located at the shower origin of side-leaking events; contained events lose at K = 64. The report must say so.

## 1. What was recomputed and what was only read

**Recomputed here** (laptop; scripts in `<scratch>/gate1_b/`, not kept in the repository):
- all hashes of arrays, sidecars, reference-set files and checkpoint files (71 rows, 649 sidecars);
- every Δ ± SE of batch 1, of the promotion table, of the primary-comparison table with its four secondary columns,
  the two-seed means, part (c) against the B0 mean and against each control, B1d − E5, I4, the EMA rows, the 1-SE rule;
- all rules (a)-(e), I11 (i) and (iii), I12, I13, I17, the convergence moves from the stored trajectories;
- the guards of B2b at model and mechanism level (G-K, G-bulk, G-region, normalisation term, residual, mass monitors);
- the K = 64 arrays of `mlp_std`, `B2b_s0_x2`, `B2b_s1`, `B2a_s0_x2` on the laptop GPU with the emulated grid 1056;
- the maps of B2b, B2a, `mlp_std` and others on the CPU (roughness, ringing, marginals, mass monitors), a hit-level
  decomposition of B2b − B2a at K = 64 on the CPU with the emulated H200 points, the ensemble identity, the
  pre-registered quantity S of the five members, and winner's-curse estimates.

**Read only** (not reproducible from the copied-back records):
- the H200 test runs (109 and 26 passed), the job logs, the guard log, exit codes, "no divergence", timing;
- the content of the identity record and of the three parity reports (their hashes and internal consistency were
  checked; the computations behind R0, R1, R1b, R2, R3 were not repeated, except R1 for the MLP through criterion C);
- the SHA-256 of `mlp_std.pt` (recorded value compared with `transfer/SHA256SUMS`; the file was not opened by me
  other than through `sfm.legacy`);
- every Track A number quoted in section N (PLAN §28).

## 2. Criteria

### A. Machine identity and validation parity - PASS

| Item | Measured |
|---|---|
| Identity record | GPU "NVIDIA H200", 132 SMs × (2048 // 256) = **launch grid 1056**, torch 2.14.0+cu130, CUDA 13.0, cuDNN 92400, Python 3.13.12, TF32 off (matmul and cuDNN), one device, no MIG, clone clean at `247017d`, pristine mode, file-access guard active |
| Generator test | emulator = `torch.rand` for 7 shapes and 4 seeds, all equal (record) |
| Parity runs | three: 19:54:43Z (no creation), 19:56:29Z (creation), 20:07:10Z (`exists_identical`); all items pass in all three |
| MLP, float32 mean | 18.118083954, target 18.118083954, difference 0.0 (limit 4·10⁻⁶) |
| Formula, float32 mean | 18.120407104, target 18.120407104, difference 0.0 |
| Formula − MLP | +23.24 ± 2.94 (recomputed from the reference arrays: +23.24 ± 2.94) |
| Against the laptop's emulated arrays | MLP bit-identical; formula max 3.8·10⁻⁶, mean 1.1·10⁻⁹; no event above 5·10⁻⁵ (strict clause stays) |
| Native = emulated grid 1056; second run | bit-identical; bit-identical |
| R1b (laptop stream emulated), R3 (run-to-run) | max 2.7·10⁻⁵; max 2.9·10⁻⁵ (limit 10⁻⁴) |
| Reference set | created 2026-11-25T20:06:59Z, after `report_20261125T195629Z_parity.json` (SHA-256 `88789778…`, recomputed, equal to the value in `refset.json`); six array files hashed, all equal to `refset.json` |
| Guard references | K = 1024: 18.115555635 / 18.117736431; bulk: 18.042949706 / 18.044877802; stratum 14,784; all within 4·10⁻⁸ of target |

- Creation only after a passing parity run, also by the code: `val_parity.py` creates the set inside the branch
  `pre_ok` of the same process; `registry.create_reference_set` and `registry.reference_set` refuse a set without the
  record `parity.verdict = PASS`.
- The eight laptop-trained networks: checkpoint SHA-256 of the laptop row = of the H200 row = of the file on disk,
  8 of 8. Re-scored means against the predicted table of PLAN §16.3: largest difference 3.5·10⁻⁸ (limit 10⁻⁶); all
  eight Δ ± SE equal the predicted values to the printed digits (+21.87 ± 3.17 … +1.00 ± 0.41).
- Remark C1: `identity.json` holds `driver.cuda_driver_version: null`; the driver version asked for by run-book step 2
  is not on record.

### B. Provenance - PASS

- 71 Track B rows, 67 distinct names (the four requested guard evaluations added a second row for an existing name;
  array and checkpoint hashes identical to the first row). For 71 of 71: array path under the machine folder; array
  hash = row = sidecar; sidecar machine and stream = row; mean and Δ against `mlp_std` recomputed = row (< 10⁻¹⁰);
  reference set `refset.json` `3096aec6…`; `common.py` `ece3c67f…`; clone clean; checkpoint file on disk = row hash.
- 649 sidecars under the machine folder: all split "val", fingerprint `731a1997…`, 14,950 or 14,784 events.
- No table reads a laptop array: shown by outcome. Every printed number is reproduced from H200 arrays alone.
- Control B0: `b0h_seed0..2`, trained on the H200 (`003bf796…`, `b0d31e6a…`, `be6270dd…`). The laptop file
  `b0_seed0` is `75de31f2…` and differs from `b0h_seed0` by −0.01 ± 0.21; it enters no mean, scatter or rule.
- No fit continued across machines: 41 fits, `resumed_from: null` in all, skipped batches 0 / 0.
- Starting points, verified by hash in `init.json` / `done.json`:
  - 12 list runs and the three controls start from `mlp_std` (file `ee1978a4…`, weights `60f23193…` at the start);
    B4, B6 and B-ceil use the same file as base or target;
  - `s2_seed13..15` from the laptop's stage-1 files `5e8e7ef9…`, `c0d23ad2…`, `95cb4fa4…` (= laptop rows);
  - B1d from `0a1c0f02…` (`s2_seed11`) and `165123ad…` (`s2_seed12`), teacher `4e1c073b…` (`E5_s2`);
  - B1f from `5ec47560…` (`B1d_m11`); the three acceptance templates are hashed.
- The two distillation starts are constants of the spec (`B1D_START_ORDER`). By validation they are third and fourth
  of the five members (+1.82, +3.40; the best is `s2_seed14`, +0.54): not a favourable choice.
- Comparators (`B2a`, `B6a`, `b0h`) were trained on the H200 in the same job and commit as their variants.
- Registry append-only: the first 20, 163 and 191 lines of the current file hash to the committed files of
  `5ddfd9f`, `17bb126`, `fd1b40b`.
- The set of runs equals AUDIT §4.2: 31 runs, 8 EMA rows, 6 reruns by the convergence rule, 2 companions by the
  user's decision. Fits ran one at a time; no side-by-side equivalence check applies.
- By design (A6 revised, point 5), not a finding: members 11 and 12 of the ensemble are laptop-trained, 13 to 15
  were fine-tuned on the H200 from laptop-trained stage-1 networks.

### C. Cross-machine check - PASS

Laptop GPU (launch grid 144), `sfm.refstream.test_nll_ref(grid=1056)` inside `metric.deterministic()`, under
`gpu_lock`, held 7.2 s. Models built from the hashed checkpoint files.

| Array | max \|Δ\| per event | Δ mean | events above 10⁻⁴ | bit-identical |
|---|---|---|---|---|
| `mlp_std` | 0.0 | 0.0 | 0 | yes |
| `B2b_s0_x2` | 0.0 | 0.0 | 0 | yes |
| `B2b_s1` | 0.0 | 0.0 | 0 | yes |
| `B2a_s0_x2` | 0.0 | 0.0 | 0 | yes |

Criterion (every event within 10⁻⁴, mean within 10⁻⁶): met with zero difference.

Not the criterion, for information: the same computation on the CPU (used for criterion L) agrees in the mean to
2·10⁻⁸ with rms 4.7·10⁻⁶; one event differs by 1.6·10⁻⁴ (accumulation order of the CPU).

### D. Every paired Δ ± SE - PASS

All values below are my recomputation; they equal the tables.

Batch 1 (Δ against `mlp_std`; Δ against the per-event mean of the three controls):

| Model | Δ `mlp_std` | Δ B0 mean |
|---|---|---|
| `s2_seed11..15` | +1.82 ± 1.74, +3.40 ± 1.73, +1.73 ± 1.42, +0.54 ± 1.64, +6.54 ± 2.25 | +1.03, +2.61, +0.94, −0.25, +5.75 |
| `b0h_seed0..2` | +1.01 ± 0.48, +1.04 ± 0.89, +0.31 ± 0.81 (seed sd 0.41; B0 mean +0.79 ± 0.64) | — |
| E2, E3, E4 | +0.73 ± 1.47, −0.22 ± 1.32, −1.11 ± 1.28 | −0.06 ± 1.53, −1.01 ± 1.36, −1.90 ± 1.29 |
| **E5 (primary B1)** | **−0.83 ± 1.35** | −1.62 ± 1.42 (z −1.14) |
| E6 | −1.39 ± 1.13 | −2.18 ± 1.22 |
| E5 of the stage-1 networks | +6.01 ± 1.78 | +5.22 ± 1.91 |
| E5 − mean member | −3.63 ± 0.32 (mean member − `mlp_std` +2.81 ± 1.35) | |

Runs of record of the list (Δ against `mlp_std`; against the comparator of record):

| Rung | seed 0 | seed 1 | comparison, seed 0 | comparison, seed 1 | two-seed mean |
|---|---|---|---|---|---|
| B1d (starts 11, 12) | −1.63 ± 1.42 | +0.70 ± 1.44 | B1d − E5: −0.81 ± 0.43 | +1.52 ± 0.82 | −0.47 ± 1.31 (against `mlp_std`) |
| B2b | −3.50 ± 1.62 | −3.92 ± 1.40 | −4.37 ± 1.02 | −4.61 ± 1.05 | −4.49 ± 1.03 |
| B2c | −2.38 ± 1.43 | −2.63 ± 1.22 | −3.24 ± 0.80 | −3.32 ± 0.85 | −3.28 ± 0.82 |
| B4f | +0.74 ± 1.06 | +0.69 ± 1.01 | −0.12 ± 0.44 | −0.22 ± 0.46 | −0.17 ± 0.44 |
| B6c | +45.47 ± 5.05 | +59.27 ± 5.14 | −4.22 ± 1.31 | +9.19 ± 1.75 | +2.48 ± 1.12 |
| B2a (comparator) | +0.86 ± 1.12 | +0.69 ± 0.84 | | | |
| B6a (comparator) | +49.70 ± 5.31 | +50.08 ± 4.69 | | | |

- Also equal to the table: all 51 rows of the promotion table (Δ, z, Δ B0, z, Δ per control); the secondary columns
  (p < 2 GeV, p ≥ 2 GeV, contained, side-leaking) of all ten seed rows; B1f − B1d +0.20 ± 0.50; the EMA rows
  (+0.25 ± 0.37, −0.04 ± 0.15, +0.25 ± 0.36, −0.10 ± 0.19, +0.33 ± 0.36, −0.17 ± 0.15, +0.53 ± 0.51, +0.29 ± 0.47);
  the eight B-ceil rows (best −0.81 ± 0.42) and their trajectory minima; I4: +0.27 ± 0.16 and −0.01 ± 0.17.
- One sentence of PLAN §26 is not exact (C2): "EMA rows differ from the last iterate by less than their SE". Two of
  eight are slightly above 1 SE (+0.53 ± 0.51, −0.17 ± 0.15). Correct wording: at most 1.1 SE, |Δ| ≤ 0.53.

### E. Rules reproduced independently - PASS

- **Promotion (a)-(e).** No run of record meets (a) Δ ≤ −5; none meets (b) ≤ −3 SE (B2b: z −2.16 and −2.79). (c) is
  met by B1d start 11, B2b and B2c (B2b: −4.29 ± 1.28, z −3.35; −4.71 ± 1.14, z −4.14). (d) fails for every rung
  (B2b two-seed mean −3.71 ± 1.50). (e) not required. **Nothing is promoted.** E5: (a) no, (b) no, (c) yes.
- **I12.** Part (c) recomputed against the per-event mean of the three controls and against each control; equal.
- **I13.** Seed 1 ≤ −2.5 with the same sign and two-seed mean ≤ −5: reproduced for five promotions and five comparisons.
- **I11, reading (i).** None of the four comparisons counts:

| Comparison | seed 0 ≤ −5 and ≤ −3 SE | seed 1 ≤ −2.5, same sign | two-seed mean ≤ −5 | (i) | (iii), decides nothing |
|---|---|---|---|---|---|
| B2b − B2a | no (−4.37, z −4.28) | yes | no (−4.49) | does not count | would count |
| B2c − B2a | no (−3.24, z −4.05) | yes | no (−3.28) | does not count | would count |
| B4f − B2a | no | no | no | does not count | no |
| B6c − B6a | no | no (sign) | no | does not count | no |

- Robustness of the (i) verdict against the choice of pair: with the original, not converged seed-0 pair
  (`B2b_s0` − `B2a_s0` = −5.15 ± 0.98) the seed-0 clause would hold, but the two-seed mean is −4.88: still "does not
  count". With `B2a_s1_x2` as seed-1 comparator: −4.84 ± 1.07, mean −4.60: unchanged. B2c: unchanged in all variants.
- The ruling of reading (i) is in commit `afc5f78` of 26 Nov 2026, 18:42 UTC; the runs started on 28 Nov, 14:41 UTC.
  `I11_READING = "i"` at the run commit `d31f6bd` and at `d7994db`. The user's confirmation of 28 Nov came after the
  data and keeps the reading fixed before them.
- **I17, 1-SE rule of B6.** Seed 0: best B6b, eligible {B6b}. Seed 1: best B6a, eligible {B6a}. Nothing eligible on
  both seeds. Reproduced. See criterion I for what it means.
- **Convergence.** Endpoint moves recomputed from `done.json`: B2b 1.49 / 0.26, B2c 1.53 / 0.49, B4f 2.25 / 0.89,
  B6c 0.19 / 0.28. Reruns and pairs of record as in the table: B2b and B2c seed 0 with `B2a_s0_x2`, seed 1 originals;
  B4f both seeds rerun; B6c originals.
- Remark C3 on the convergence rule. The code takes |val(last) − val(last − 1000 steps)|, two evaluations. The
  validation mean of a finished B2 fit fluctuates by sd 0.2 to 1.0 between evaluations 250 steps apart, without a
  trend. The rule therefore measures the noise of the last iterate. No B2 or B4 verdict depends on it (see above).
  For B6c it is misleading: the last five evaluations of `B6c_s1` are +59.0, +45.4, +43.0, +44.0, +59.3 (range 16.3)
  and the run is printed as "converged". The reading was fixed in the code before the data; it is not re-read now.
- **I4 (β).** |Δ(12,000 − 6,000)| = 0.27 and 0.01, both below 0.5: the 6,000-step runs are of record.

### F. Guards of B2b - PASS WITH AMENDMENT

Recomputed from the stored arrays. Each column is its own metric.

| Statement | Report metric, K = 64 | G-K column (K = 1024) | G-K margin (z) | G-bulk column (stratum) | G-bulk margin (z) | G-region: flagged share; margin (z) |
|---|---|---|---|---|---|---|
| `B2b_s0_x2` − `mlp_std` | −3.50 ± 1.62 | −7.37 ± 1.53 | −5.61 ± 0.80 (−7.0) | −4.44 ± 1.59 | −2.75 ± 0.91 (−3.0) | −0.34; +2.95 ± 0.80 (+3.7) |
| `B2b_s1` − `mlp_std` | −3.92 ± 1.40 | −7.77 ± 1.32 | −5.81 ± 0.71 (−8.2) | −4.87 ± 1.39 | −3.09 ± 0.81 (−3.8) | −0.28; +3.05 ± 0.69 (+4.4) |
| `B2b_s0_x2` − `B2a_s0_x2` | −4.37 ± 1.02 | −8.26 ± 0.88 | −6.08 ± 0.51 (−12.0) | −4.65 ± 0.99 | −2.64 ± 0.66 (−4.0) | −0.44; +4.09 ± 0.50 (+8.1) |
| `B2b_s1` − `B2a_s1` | −4.61 ± 1.05 | −8.72 ± 0.93 | −6.42 ± 0.53 (−12.2) | −5.25 ± 1.03 | −3.14 ± 0.67 (−4.7) | −0.49; +4.56 ± 0.52 (+8.8) |

- Margins are the registered `guard − 0.5·main` (G-bulk: against the report metric on the stratum, −3.38, −3.57,
  −4.03, −4.21). All passed and resolved. Equal to the registry and to the table.
- G-region detail: the flagged cells are a net loss (+1.20 ± 0.41, +1.09 ± 0.34 against `mlp_std`; +1.90 ± 0.25,
  +2.26 ± 0.27 against B2a), essentially all of it in the class Ā ≤ 0.3; the inner cells carry −4.8 to −6.8.
- Normalisation term: +0.07 ± 0.03, +0.00 ± 0.03 (model level); −0.07 ± 0.01 on both seeds (mechanism level, not in
  the table). Decomposition residual 1.0·10⁻⁵.
- Mass monitors: mass beyond z_b 0.003112 (`B2b_s0_x2`), 0.003119 (`B2b_s1`), 0.003105 and 0.003113 (B2a),
  0.003113 (`mlp_std`, computed here on the CPU). Mass in cells with Ā ≤ 0.01: 8·10⁻⁹ and 3·10⁻⁸ (B2b), 1.6·10⁻⁷
  (`mlp_std`). No mass moved behind the back face or into dead cells.

**"The gain grows at K = 1024": correct, and to be read as follows.** The table below is a property of each model
(its Jensen penalty, the quantity PLAN §13 names as the reading of G-K). It is not a gain under either metric and is
kept out of every gain column. The coefficients are two-point values (K = 64 and 1024); the audit's 0.160 is a fit
over four K.

| Model | NLL(K = 64) − NLL(K = 1024) | two-point Jensen coefficient |
|---|---|---|
| `mlp_std` | +25.27 | 0.173 |
| `B2a_s0_x2`, `B2a_s1` | +25.24, +25.01 | 0.172, 0.171 |
| `B2b_s0_x2`, `B2b_s1` | +29.13, +29.12 | 0.199, 0.199 |

- B2b pays +3.89 ± 0.50 and +4.11 ± 0.50 more Jensen penalty at K = 64 than its comparator (z ≈ 8): its map is
  sharper at the scale of a detector cell, by 15 to 17 % in the Jensen coefficient. The surcharge is the same for
  contained (+3.9, +4.2) and side-leaking events (+3.8, +3.9).
- A gain produced by matching the training K to the evaluation K would shrink at K = 1024. It doubles. The statement
  of PLAN §29 ("not produced by evaluating at the training K"; "sharper and pays more of that bias at K = 64") is right.
- The K = 1024 column is a guard column. The size of the gain under the report metric is the K = 64 column.
- G-K cannot tell whether a sharpening is physics of the shower or of the detector folding; criterion L does.

**Labelling of the requested guards.** Correct in PLAN §27 and §29, in STATUS §10, in `list_decisions.json`
(`guards_requested`, with the user's words), in the (e) cells ("not required by the rule") and in the heading of the
table section. The rule-driven guard table is empty and the promotion column is unchanged: no verdict changes.
Two gaps, both part of amendment A1:
- the section of the table of record gives the date of the request but not that it was made **after the K = 64
  result had been seen**;
- the four registry rows of 2026-11-28, 16:36 to 16:38 UTC, carry the note "guard evaluation (AUDIT 4.2 note)", the
  wording of rule-driven guards. The registry is append-only; the table must name these rows as requested ones.

### G. Loss-metric alignment and training - PASS

- `B2b_s0_x2` against `B2a_s0_x2`, `B2b_s1` against `B2a_s1`, `B2b_s0` against `B2a_s0`: the spec and the stored fit
  configuration differ in `k_train` (64, 16) and in nothing else. B2c against B2a: `fold` (stratified, iid) only.
  Same seed, same start weights `60f23193…`, same commit. Reruns differ from their originals in `steps` only.
- Checkpoint policy:

| Runs | Selection | Validation used for it |
|---|---|---|
| all 35 fits of the list and its reruns | last iterate (`selected_step` = `steps` in every fit) | none; K = 64 on the registry's points is monitored only |
| B1d and companions | end of the data-free KL fit | none |
| `b0h_seed0..2`, `s2_seed13..15` (and the laptop members) | best validation state, K = 16 (steps 3250, 6000, 3500; 5750, 3500, 6000) | yes, the same 14,950 events at K = 16 |
| `mlp_std` (earlier study) | best validation state, K = 16 | yes |

- Consequence. No comparison between list runs carries validation information. `mlp_std`, the controls and the
  ensemble members do: their validation values are slightly optimistic. That works against the candidates in
  "Δ `mlp_std`" and in part (c), and in favour of B1 and B1d. No verdict is helped by it. For the test it means that
  `mlp_std` should lose a little against a last-iterate network relative to validation; the shrinkage must be read
  with that in mind (B2).
- Training curves (`done.json`, `fit.log`): no skipped batch, no divergence, no resume. B2 fits sit on a plateau from
  about step 500 on. The K = 64 effect is present at the first evaluation of both seeds (B2b − B2a at step 250, from
  the trajectory means: −4.5 and −3.8). Last-window sd of the validation mean: 0.2 to 1.2 (B2, B4, B5), 2 to 8 (B6).
- Convergence flags: see remark C3 under criterion E.

### H. Ensembles - PASS

- `Ensemble.forward` is `logsumexp` over the members' log-probabilities plus `log_softmax` of the (zero) log-weights:
  a uniform probability average. Checked on the CPU at 12 momenta: the stored `E5_s2` model equals my own
  log(mean of the member probabilities) to 3.8·10⁻⁶ in ln P, total mass 1 within 1.4·10⁻⁷. The normalised geometric
  mean is a different map (difference up to 34 in ln P in empty cells).
- Members by hash: the five member weight sets inside `E5_s2/model.pt` equal the member checkpoints tensor by tensor;
  the row and `done.json` list the five file hashes with the training machine of each.
- **B1 (five-seed ensemble against `mlp_std`): −0.83 ± 1.35 (0.6 SE). Not promoted.** What may be stated: averaging
  five networks gains 3.63 ± 0.32 over their mean member, but the members are on average 2.81 ± 1.35 worse than
  `mlp_std`, so the ensemble with five times the weights is not distinguishable from `mlp_std`. Nothing more.
- The pre-registered data-free check of AUDIT §3.3 and §4.2 ("measure S and compare the E5 gain with 0.12 S") is not
  in any report. Supplied here (CPU, maps only, no fold points): S = 3.81·10⁻³, 0.12 S = 4.6, measured 3.63 ± 0.32.
  The realised factor r is 0.48 against 0.60 ± 0.08 of Milestone 1: inside the predicted range (3.5 to 8.5) at its
  lower edge. To be quoted in the report (B5).

### I. Capacity comparison B6 - ruling

Diagnosis from code and records, no training.

- **No defect in the route's code.** `kl_warm_start` minimises the forward KL to `mlp_std` (evaluated once, eval mode)
  on the 256 training-momentum quantiles with Adam at 10⁻³; the factory is called as registered (3,000 steps). The
  same function brings the acceptance models of B4 to 9·10⁻⁵ and the distillations of B1d to 1.4·10⁻⁵ to 1.7·10⁻⁵.
- **The route is under-budgeted.** From a random initialisation 3,000 steps reach KL 6.3·10⁻³ to 7.0·10⁻³ for all six
  networks, whatever their size, and the KL is still falling (7.5·10⁻³ at step 2,400 to 6.3·10⁻³ at 3,000). By the
  AUDIT's own conversion (§4.5) a start 7·10⁻³ away lies 20 to 40 above the base. The fits start at +51 to +83 (step
  250) and 6,000 steps at 10⁻³ → 10⁻⁴ do not close that: final maps are still KL 4.4·10⁻³ to 6.6·10⁻³ from `mlp_std`.
  For scale: the scratch runs B3s (12,000 steps from 3·10⁻³) end at +11 and +16.
- **The registered expectation "B6a within ±2 of `mlp_std`" assumed a start that reproduces `mlp_std`.** It was wrong
  for this budget. Measured: +49.70 ± 5.31 and +50.08 ± 4.69.
- **The sign disagreement is optimisation noise.** The paired SE (1.3, 1.75) holds event noise only. The last
  iterate of these fits moves by sd 2 to 8 between evaluations (B6c seed 1: range 16.3 in the last window), and equal
  recipes differ between seeds by −13.8 ± 4.7 (B6c) and −13.2 ± 3.8 (B6b). On the EMA streams of the same fits (means
  from the trajectories, no per-event arrays) B6c − B6a is −1.4 and −0.5: no sign conflict, no effect.

**Ruling.**
1. The primary comparison B6c − B6a is **void**: its route control failed. It is not a null result on capacity and
   not evidence for or against width. It stays one of the six pre-registered primaries in the multiplicity count.
2. The 1-SE statement of B6 ("no capacity eligible on both seeds") is void for the same reason.
3. The report may state: "Capacity was not tested. The warm-start route registered for it did not reproduce the
   benchmark (same-size control +50), so the comparison of sizes carries no information." It may not state that
   capacity is flat, that width hurts, or quote −4.22 or +9.19 as effects.
4. **Nothing has to be re-run** for Milestone 2 or for the finalists: the finalist candidate has the benchmark's
   architecture. A rerun under the convergence rule is not due (B6c is "converged" under the reading fixed before
   the data) and would not help: twice the steps would still leave the networks far above ±2.
5. Recommendation, for the user: no new run. If a statement on capacity is wanted for the thesis, it needs a new
   design registered before it runs, as an exploratory study: the full two-stage recipe per size, at least five
   seeds per size (the seed sd of single networks is 2.3), the fine-tune at the finalist's K.

### J. Open remarks

Six (C) remarks of REVIEW §11.3:

| Remark | Status | Needed |
|---|---|---|
| C1 registry note of the requested rows | confirmed (4 rows) | before the Milestone 2 commit: named in the re-issued table (A1) |
| C2 mixed KL budgets in the (d) cell | did not occur (both 6,000-step runs of record) | nothing |
| C3 diverged companion | did not occur | nothing |
| C4 second issue replaces the `evaluated` record | the record of the first job is in `list_decisions.json` | the re-issue runs the `report` phase only |
| C5 timing warnings | timing only | nothing |
| C6 mechanism table without normalisation term and residual | values given under F (−0.07 ± 0.01; 1.0·10⁻⁵) | can wait; add at the re-issue if convenient |

Nine (C) remarks of REVIEW §10.4: C1 fixed. C2, C3 did not occur (every comparator rerun exists; B6c was not rerun).
C4 harmless. C5 (guard log by process ID) not verifiable from the records. C6 (git state at the end not stored by
the list driver): every row carries the commit and `clean: true`; can wait. C7 moot (nothing promoted; both B2b rows
pass). C8 nothing. C9 closed: `B4x_s0` ran on the GPU (+0.04 ± 0.82).

Earlier (C) remarks of REVIEW §7.1: C3 closed (B4 warm-start KL on record, 8.9·10⁻⁵ to 9.3·10⁻⁵, below the 10⁻⁴ of
Track A; the fields `initial` / `final` of that record are null and only the log lines carry the values). C5, C6
done. C7: the registry holds the stages `m2a_dist` and `m2b_mlp` only, no smoke row; the missing refusal can wait.
C8 closed by the records (`weights_sha256_at_start` equal for every `mlp_std` start). C1, C2, C4, C9: nothing.

The header noted in the brief ("awaiting the user's confirmation") stands in three places of the table of record
(lines 61, 79, 172) and in STATUS lines 62, 90, 369. The table: A1. STATUS is a dated log: one dated note suffices.

### K. The finalist candidate B2b - ruling

- **Status wording: correct everywhere** (PLAN §27, §29; STATUS §10; `LIST_RESULTS.md`; `list_decisions.json`;
  the working brief): "network finalist candidate designated by the user on 28 Nov 2026", "not promoted".
- **Best on validation: yes, as a rung.** The five lowest validation means of all 67 registered names are the five
  B2b arrays (three runs, two EMA rows), then five B2c arrays, then `B1d_m11`, `B1f_s0`, E6. The run of record
  `B2b_s0_x2` is the least favourable of the three B2b last iterates (−3.50; the others −4.19, −3.92): the
  designation by rule (seed 0 of record) is conservative.
- **Separation.** Against B2c, same seed: −1.12 ± 0.51, −1.29 ± 0.54. Against E6: −2.11 ± 1.97, −2.53 ± 1.77.
  Against E5: −2.68 ± 2.10, −3.09 ± 1.92. Against `B1d_m11`: −1.87 ± 2.19. It is the best by point estimate; it is
  not separated at 2 SE from the six-member ensemble or from the distilled network.
- **Simplest within 1 SE.** Within 1 SE of `B2b_s0_x2` lie the other B2b arrays, `B2c_s0`, one B2c EMA row and
  `B1d_m11`. All have 3,841 weights; none is simpler. `mlp_std` (3,841 weights) is not within 1 SE (+3.50 ± 1.62,
  +3.92 ± 1.40). The 1-SE rule returns B2b itself: **Track B supplies no separate "simplest within 1 SE" finalist.**
- **Winner's-curse correction.** The pool scored on the H200 when the designation was made is **89 arrays** (67
  registered names and 22 subset ensembles of B1c that have no row). The finalist is not the lowest array of that
  pool (`B2b_s0` is), so `winners_curse_correction` on all 89 corrects another array. The selection that was made is
  "best rung, then its seed-0 run of record". Estimates for it:

| Candidate set | m | bias | corrected Δ against `mlp_std` |
|---|---|---|---|
| one array per rung of the list, E5, E6 | 15 | −0.93 ± 0.03 | −2.58 |
| the same with B1c representatives, the eight B-ceil settings, the five members | 31 | −0.97 ± 0.03 | −2.53 |
| the 31 and the 22 unregistered subset ensembles | 53 | −1.05 ± 0.03 | −2.45 |
| bootstrap of the two-step selection over 17 rungs (own code) | 17 | −0.69 ± 0.03 | −2.81 |

  Ruling: the correction enters the test claim with **m = 53** (each rung's seed-0 run of record or single run, and
  every scored ensemble subset), bias about −1.0, corrected validation gain about **−2.5 ± 1.6**. The set and the
  estimator are written into `LOCK.json` and fixed by Gate 2c before the run (B1). The apparent −3.50 is not used
  for the consistency test.
- **Before the locked test the report may state:** the measured validation deltas with their SE; that K = 64 training
  gains 4.5 ± 1.0 over K = 16 training on two seeds (about 4.3 SE on each; after Holm over the six primaries
  p ≈ 4·10⁻⁵) and that this is below the pre-registered size threshold, so the comparison does not count; that the
  network is not promoted; that the user carries it to the test as finalist candidate; the guards as diagnostics
  requested after the result; where the gain sits and that contained events lose (criterion L).
- **It may not state:** that B2b beats, improves on or is better than `mlp_std` as a result (2.2 and 2.8 SE; about
  1.5 SE after the correction); "promoted"; "passed the guards" without the label; "finalist" without "candidate,
  designated by the user, not promoted by the rule"; the K = 1024 number as the size of the gain; any expectation of a
  win. With a test SE near 1.6, the 3-SE rule of §8 needs a test Δ of about −4.9; the corrected validation gain is
  −2.5. The expected outcome is a difference inside the metric's own systematics (below 5).

### L. Physical plausibility of B2b - PASS WITH AMENDMENT

CPU, maps from the hashed checkpoints.

**Bulk (z′ > 60 mm): as smooth as `mlp_std`.**
- P-weighted rms of the bin-to-bin step in ln P at 5 GeV: 0.0426 (`mlp_std`), 0.0422 (B2a), 0.0427, 0.0428 (B2b).
- P-weighted rms second difference: 0.0082 (`mlp_std`), 0.0081 (B2a), 0.0085 to 0.0092 (B2b).
- Structure of ln P − ln P(`mlp_std`) at periods of two and three depth bins (26 and 39 mm): amplitude ≤ 2·10⁻⁴ nat
  for B2b and B2a (4·10⁻⁴ for one independently trained member). No bin-scale zigzag.
- Ringing at 1650/k mm (k = 1…8), amplitude of ln P − ln P(`mlp_std`), cubic removed: B2b 0.014 to 0.060 nat
  (the 12,000-step run about twice the 6,000-step run); B2a 0.008 to 0.028; an independently trained member 0.025
  to 0.095. B2b carries no ringing beyond what two independent networks differ by; it moved further from `mlp_std`
  than the K = 16 continuation did.

**What changes: two structures below the cell size (48.6 × 48.6 × 20.5 mm).**
- *The wall upstream of the shower origin.* One depth bin upstream (z′ ≈ −13 mm, r ≈ 10 mm, 5 GeV) the log-density
  lies 9.6 below the origin bin in `mlp_std`, 10.7 in `B2a_s0_x2`, 19 to 24 in B2b. At z′ ≈ −65 mm: −51, −85, −101
  to −155. 97 to 99 % of the depth curvature of every map sits at −20 < z′ < 40 mm; its P-weighted value at 5 GeV is
  2.0 (`mlp_std`), 2.1 to 2.5 (B2a), 8.5 and 9.0 (B2b, 6,000 steps), 13.4 (`B2b_s0_x2`, 12,000 steps).
- The wall keeps steepening with the number of K = 64 steps. Beyond the first upstream bin no hit constrains it:
  those values are extrapolation, not physics. The metric works in log space (`logsumexp`), so nothing underflows.
- *The lateral core.* B2b / B2a, both seeds, 1 to 20 GeV: the r-marginal rises by 6 to 13 % at r ≈ 10 to 17 mm and
  falls by 3 to 9 % at r ≈ 26 to 36 mm. Mass moves inward by 10 to 20 mm.
- Low momentum: the maps differ most there (KL(B2b ‖ B2a) 15·10⁻⁴ at 20 GeV, 60·10⁻⁴ at 1 GeV, 230·10⁻⁴ at 0.3 GeV),
  reproducibly on both seeds.
- Mass beyond z_b and in dead cells: unchanged (criterion F).

**Where the K = 64 gain sits** (report metric; B2b − B2a, seed 0 / seed 1):

| Events | n | Δ at K = 64 | contribution to the total |
|---|---|---|---|
| side-leaking | 3,854 | −23.27 ± 2.44 / −23.69 ± 2.52 | −6.0 / −6.1 |
| contained | 11,096 | **+2.20 ± 1.08 / +2.02 ± 1.11** | +1.6 / +1.5 |
| p < 2 GeV | 1,462 | −12.2 ± 7.5 / −11.6 ± 7.6 (not resolved) | −1.2 / −1.1 |
| short (z_b < 1221 mm) | 166 | −34.6 ± 14.0 / −39.9 ± 15.0 | −0.4 / −0.4 |

By momentum, contained events: +4.3 ± 2.4, +2.4 ± 1.4, +3.3 ± 0.9 at 2-5, 5-10, 10-20 GeV (seed 1: +4.6, +2.1,
+2.9 ± 1.0). Side-leaking events: −17 to −25 in each bin above 2 GeV.

Hit terms of `B2b_s0_x2` − `B2a_s0_x2` by position of the hit centre (CPU, emulated H200 points; totals reproduce the
H200 arrays; seed 1 agrees within 2.1 in every cell; normalisation term −0.07):

| z′ of the hit | r < 30 mm | 30-100 mm | > 100 mm | row |
|---|---|---|---|---|
| < −20 mm | +0.0 | +1.4 | +0.5 | +1.9 ± 0.3 |
| −20 … 20 mm | −16.3 | +11.5 | +0.3 | **−4.5 ± 0.7** |
| 20 … 60 mm | −7.0 | +5.4 | +0.6 | −1.0 ± 0.3 |
| 60 … 300 mm | −28.3 | +24.1 | +3.3 | −0.9 ± 0.4 |
| 300 … 1000 mm | −17.7 | +14.8 | +3.1 | +0.2 ± 0.3 |
| > 1000 mm | −1.0 | +0.8 | +0.2 | +0.0 ± 0.1 |

- The effect is a lateral redistribution: hits within 30 mm of the axis gain about 70, hits at 30 to 100 mm lose
  about 58, hits beyond 100 mm lose about 8. The net of −4.4 is what remains, and it sits in the origin row.
- In side-leaking events the origin row gives −17.0 ± 1.6 (seed 1: −18.9) and the 60-300 mm row −8.5; in contained
  events the origin row is zero (−0.2 ± 0.7) and the 60-300 mm row is +1.8 ± 0.5.

**Is the loss on contained events real? Yes, at K = 64.**
- It has the same sign and size on both seeds, in the original pair (+1.85 ± 1.01), in B2c (+2.65 ± 0.85,
  +2.59 ± 0.90) and, as read from PLAN §28, in Track A (+2.1 ± 1.0). For contained events of 10 to 20 GeV it is
  +3.3 ± 0.9 and +2.9 ± 1.0.
- It is the Jensen surcharge of the sharper map. In the K = 1024 column the contained events gain (−1.73 ± 0.91,
  −2.16 ± 0.96) and the side-leaking ones gain −27.1 ± 2.2, −27.6 ± 2.3; the surcharge of about +4 at K = 64 is the
  same for both classes (criterion F).
- 74 % of the events are therefore described slightly worse by B2b under the report metric; the net gain comes from
  the 26 % whose axis leaves through a side face. The median per-event difference of B2b − `mlp_std` is positive
  (+6·10⁻⁴ and +10·10⁻⁴ nat); 47 % and 46 % of the events improve.

**Judgement.** Nothing unphysical is exploited: no mass behind the back face, none in dead cells, flagged cells
lose, the bulk is as smooth as before. The gain is a sharpening at sub-cell scale that K = 16 training suppresses,
and it is largest where the cell is seen most obliquely. It says how well the map is matched to the detector
folding in inclined events; it is not a new feature of the shower in the bulk. The amendment (B3): the report
describes it in these terms, shows the contained / side-leaking split, and does not interpret the map at z′ < 0.

### M. Multiplicity and leakage - PASS

- Six pre-registered primaries: B1, B1d, B2b − B2a, B2c − B2a, B4f − B2a, B6c − B6a (AUDIT §4.2; the sentence is in
  the table). Outcome: none counts. Everything else is exploratory, comparator or diagnostic. The requested guards
  and the hit-level analysis of this gate are diagnostics outside the count.
- No test number. All 191 registry rows: `n_events` 14,950, split "val"; no key and no word containing "test"
  other than `common.test_nll`. All 649 sidecars: split "val". `list_results.json`, `list_decisions.json`,
  `summary.json`, `ensemble_scaling.json`: no test value. The Track B scripts, `registry.py`, `train.py` and the
  model factories contain no `allow_test` and no test file name. A pattern search for the known test values hit only
  validation and training-loss values of other runs (checked one by one).
- `results/test_access.log`: two lines of 24 Nov 2026, SHA-256
  `effa9734743f51959806d7d8b87e2d262c10773a9be25f2104ceeca9557f0c60`, unchanged.

### N. Reconciliation with Milestone 1 ("K is not a lever")

**What Milestone 1 measured** (AUDIT §3.2). The dependence of the *evaluation* on K for two fixed models, both
trained at K = 16: their Jensen coefficients agree (0.160 and 0.161), so the formula − MLP gap is the same at every
evaluation K. From this it *inferred* that K = 16 training had not smoothed the network, on the assumption that the
101-constant formula is too rigid to be smoothed itself. With c_F − c_MLP < 0.003 its own trade-off estimate,
½ (1/16 − 1/64) Δc, gave at most 0.7, and B2 was registered as an expected null. The audit named the caveat.

**What these runs measure.** The effect of the *training* K at a fixed evaluation. Both the network and the closed
form respond: −4.4, −4.6 (B2b − B2a) and −4.8 (A11k − A11, read from PLAN §28). The assumption fails: a model trained
at K = 16 is smoothed whether it has 3,841 weights or 104 constants, so equal coefficients of two K = 16 models say
nothing about the bias both share.

**The numbers fit.** The Jensen coefficient of B2b is higher than its comparator's by Δc = 0.027 (0.199 against
0.172). The audit's own formula with this Δc gives ½ · 0.0469 · 0.027 ≈ 6, against 4.4 to 4.6 measured. The same
one-parameter model predicts a ratio of 1.6 between the K = 1024 and K = 64 columns; measured 1.9.

**What stays true.** The measurement of Milestone 1 stands. Its headline is right for the *gap*: both tracks gain
the same amount, so K does not bring the closed form closer to the network. It is wrong for the *level* of each model.
The first inspection was right (PLAN §2, finding 5: "the training objective penalises sharp structure more than the
metric does: a real lever for the networks"; expectation of §6 for B2: 1 to 6).

**Sentence for the report.** "The Milestone 1 audit found that the formula − MLP difference does not depend on the
number K of fold points used in the evaluation, and concluded that K was not a lever. That conclusion holds for the
difference between the two models but not for either model alone: both had been trained at K = 16, and training at
the evaluation's K = 64 lowers the validation NLL of the network by 4.5 ± 1.0 and of the closed form by a similar
amount, because K = 16 training favours maps that are too smooth at the scale of a detector cell."

One line for the other reviewer: on the H200 arrays gap(K = 64) − gap(K = 1024) of formula − MLP is +1.44 ± 0.76
(1.9 SE). Equal Jensen coefficients of the two benchmarks are not contradicted at 2 SE but are less tight than quoted.

## 3. Findings

No finding changes a number, a rule outcome or a decision.

**(A) Blocking for the Milestone 2 commit**

- **A1. Re-issue the table of record** (`LIST_RESULTS.md`, `list_results.json`; phase `report` only, no training, no
  `guards` phase; or a tracked erratum beside the table). Evidence: lines 61, 79, 172 state "awaiting / needs the
  user's confirmation"; the requested-guards section (line 89) has the date but not "after the result"; the last
  four lines of the registry carry the rule-driven note; lines 75 to 77, 111 to 113 and 167 to 168 present B6 as a
  comparison with "converged" runs. Required text:
  1. I11: "option (i), ruled on 26 Nov 2026 before the runs (commit `afc5f78`), confirmed by the user on 28 Nov 2026
     after the data were seen";
  2. requested guards: "requested after the K = 64 result had been seen; diagnostics outside the promotion rule and
     outside the multiple-testing accounting", and the four registry rows named as requested evaluations;
  3. B6: the comparison and the 1-SE lines marked "void - the route control B6a missed its registered expectation
     (+49.7, +50.1 against ±2); the paired SE does not hold the optimisation noise; no statement on capacity";
  4. convergence: the definition printed (endpoint difference over 1,000 steps) with the range of the window beside
     each move (B6c: 7.1 and 16.3).
  Acceptance: every number of `list_results.json` unchanged; registry still 191 rows.

**(B) To fix before the named later step**

- **B1, before `LOCK.json` / Gate 2c.** Winner's-curse specification as ruled under K: pool of 89 arrays on record,
  correction on the 53-candidate set (or the two-step bootstrap, to be fixed there), corrected validation gain about
  −2.5. `LOCK.json` names `B2b_s0_x2` by hash `4402f2e9…` and states whether the replicate `B2b_s1` is scored on test
  as a labelled, non-finalist row (user).
- **B2, before the test claim is read.** The benchmark and the controls were selected on validation, the finalist is
  a last iterate (criterion G): the shrinkage statement must say so.
- **B3, before the Milestone 2 report text.** The report describes B2b as under L and K: the contained /
  side-leaking split with the contained loss, the sub-cell sharpening, no reading of the map at z′ < 0, the sentence
  of N, and that the registered expectation of B2b ("0 ± 1; ≤ −3 with 5 %") was missed.
- **B4, before the θ track (M2C).** AUDIT §4.3 registers the trained Θ arms as "T_B with K = 16, start = N*". With
  N* = B2b a K = 16 fine-tune re-smooths the map and costs about 4.5 by itself, confounded with every Θ effect. The
  training K of the Θ arms (64, or a retrained Θ0 control) needs a decision before M2C starts (user).
- **B5, before the Milestone 2 report text.** B1: quote the S check (H). B-ceil: state the registered consequence
  (best value −0.81 ± 0.42, trajectory minimum −1.01, above −3: no further single-map variant is opened) together
  with its limit: it is a ceiling under K = 16 training. B2b, a single map of 3,841 weights, gains more than this
  "ceiling" of 28,417 weights. The cap for the PySR residual target must not be taken from B-ceil without that caveat.
- **B6, before the final test.** The pre-registered column "without the test event below the training momentum
  range" is mandatory for B2b: its maps differ most from `mlp_std` at low momentum, and the three largest validation
  losses of B2b − `mlp_std` are events of 0.18 to 0.42 GeV (the largest +0.87 nat, +0.6 on the mean by itself).

**(C) Remarks**

- C1. `identity.json`: driver version not recorded.
- C2. PLAN §26: the EMA sentence (criterion D).
- C3. The convergence rule measures last-iterate noise (criterion E). The rerun `B4f_s0_x2` again moves 0.67; the
  rule says "once". Half of all plateaued runs are flagged by chance. No verdict depends on it.
- C4. The two B2b runs of record differ in length (12,000 and 6,000 steps), each paired with a comparator of its own
  length. The wall of criterion L grows with the length: the finalist file is the more extreme of the two.
- C5. The gain of B2b sits in the events for which a θ-blind map is least adequate. Part of it may be absorbed once
  the θ track or the geometry arm supplies the geometry; gains of B2b and of Θ1 need not add.
- C6. B4 warm-start records: `initial` / `final` null, values only in the log lines.
- C7. STATUS lines 62, 90, 369 and PLAN line 2306 are dated statements superseded by PLAN §29.
- C8. The first parity run of 19:54:43Z (no creation) and the two later ones are all on record; fine.

## 4. For the user

1. **B6:** accept "void, capacity not tested, no rerun" (recommended), or ask for a new exploratory design (I, point 5).
2. **θ track:** training K of the Θ arms now that N* is a K = 64 network (B4).
3. **`LOCK.json`:** the winner's-curse set and estimator (B1), and whether `B2b_s1` is scored on test as a labelled
   replicate row.
4. No decision is needed on promotion, on I11 or on the finalist designation: the records are consistent with the
   decisions taken.
5. **Test lock:** one recursive text search of mine read the bytes of the test cache and of the test-derived arrays
   without showing or using any of their content (section 6). Whether this needs an entry in the record that Gate 2c
   checks is the user's call.

## 5. Not verified

- Anything that exists only on the H200: the real output folder, the guard log, job logs, exit codes, the test runs.
- The parity computations R0, R1 (formula), R1b, R2, R3 themselves; the K = 1024 and bulk arrays were not recomputed
  across machines (criterion C covers four K = 64 arrays).
- Reproducibility of any training (no training was run).
- The H200 test copy was not used; no job of mine ran on that machine.
- Track A numbers, the formula, and everything about the test split.

## 6. Integrity

- Written: this file, and scratch files under `<scratch>/gate1_b/`. The lock file under `cache/` (git-ignored) was
  written and emptied by `gpu_lock`, as designed. Nothing else in the repository changed; `git status` shows only the
  untracked working brief that was there before.
- No git command that writes. No training. No registry row. Evaluations wrote to scratch only (`SFM_OUT_ROOT` set to
  a scratch folder).
- Test split: no test event was loaded, scored or looked at, and no test value entered this review or any file.
  `shape-form-proton/` was touched only through `sfm.legacy`. `results/test_access.log`: two lines, SHA-256
  `effa9734743f51959806d7d8b87e2d262c10773a9be25f2104ceeca9557f0c60`, unchanged.
- **One breach of the letter of the test lock, disclosed.** One of my searches was a recursive text search over the
  whole campaign folder (`grep -rl` for the string "0.12 S", to find where the pre-registered S check was reported).
  It walked `cache/` and `results/m0_parity/`, so the search program read the bytes of the test cache
  (`cache/pion_s1_test.pt`), of the four laptop test arrays and of `test_event_number.npy` there, and of the helper
  script under `cache/h200_tools/`, looking for that string. Its whole output was one file name (`AUDIT.md`). No
  content of those files was printed, copied or used. The access log does not record such a read. No other command
  of mine opened these files; two `ls` / `stat` calls on the test cache and one `find` by name read metadata only.
  The constraint says "never open", so this is reported to the user rather than judged by me.
- GPU: one use, criterion C, 7.2 s under the lock. Everything else on the CPU.
- Resource limits (4 GB, 4 threads, one heavy process) reached me late in the review. No process of mine was running
  then. Scripts before that ran with up to 8 threads and unmeasured memory. Afterwards every run was inside a 4 GB
  cap; the heaviest check (hit-level pass) was repeated under the cap with identical results: peak 1.0 GB, 31 s.
- This file holds no host address, port, key path or home-directory path.
