# M2C build (θ track and zero-training geometry arm): items B1–B9, status

3 December 2026. Engineering worker. Specification: `results/m2c_theta/PREREG.md` (all of it) with the user's
decisions of PLAN §35 item 2 (Q1 a, Q2 a, Q3 yes, Q4 `flagged*`, Q5 yes, Q6 no; interpretations I1–I14 approved).
**State:** B1–B9 built. Tested on the laptop CPU and in the H200 **test copy** (slot `ta`, roots `m2cpre`, `m2ctest`;
smoke stages only). **Nothing ran in the real clone; nothing was fitted at real length; nothing is committed.**
B10 (`LOCK.json`, `final_test.py`) is not part of this round. Waiting for the independent review.

Units of every NLL number: 1e-4 nat per event. Numbers quoted from the test copy are **smoke numbers** (shortened fits,
stand-in frozen objects and a stand-in origin): they show code paths, not results.

---

## 1. Files

New
- `configs/m2c/frozen.json` (B1): N*₀ `B2b_s0_x2`, N*₁ `B2b_s1`, F*₀ `A11k_s0`, F*₁ `A11k_s1`, the K = 16 twins
  `B2a_s0_x2`, `B2a_s1`, `A11_s0`, `A11_s1`, each with stage, k, training K, checkpoint / weights / validation-array
  SHA-256 (= PREREG §1.2) and the K = 1024 and bulk array SHA-256 of their guarded rows on the machine of record;
  `closed_form_finalist` as a named parameter (the replacement rule of PREREG §1.2 and the status of PLAN §36 in the
  file); the smoke stand-ins.
- `configs/m2c/list_recipes.json` (B7): recipe hashes of the 44 zero-training rows, the 6 fits and the 4 possible
  reruns, the hash of the constants (floor, quadrature, nodes, gate, u, probe, permutation seed, quintiles, stratum,
  convergence rule, check seed, T_Θ) and the pinned input hashes (origin file and sidecar = PREREG §7.1,
  `geometry.py` = `a164a43c…0633a9`, the three laptop records). Written by `run_m2c.py --pin` (laptop, GPU hidden).
- `src/sfm/conditioned.py` (B2–B4): tables (`TableBuilder`, `build_tables`, `save_tables` / `load_tables` with a
  hashed JSON record, never overwritten), `theta_template` (PREREG §1.4 step 3) and the hard-bin variant, node counts
  of the validation acceptance arrays (uint16), the ONE shared pre-softmax function `factor_pre` (+ `renorm`) with
  `theta0_pre`, the probe, the gate, `u_input`, `theta_aux` (θ only), the permutations of §5, the straight-line and
  kinematics-only origins; the trained arms `Theta2` / `Theta3` (`forward(lnp, aux)`, aux required,
  `needs_aux = True`, `n_params()` → `ParamCounts(frozen, trained, inert)`, `spec()`), `build_model`, `load_model`;
  the scoring loop `score_maps` (fold points of `common.test_nll`), `hit_class_masks` (+ `behind`, `flagged_star`),
  `hit_terms`.
- `scripts/run_m2c.py` (B7): phases `verify tables checks zero_theta zero_geom fit_theta2 fit_theta3 converge guards
  report`, `--list`, `--pin`, `--smoke` (`SFM_M2C_SMOKE=1`), hard stops (exit 3), resource stop (exit 4),
  divergence records.
- `scripts/run_m2c_report.py` (B8): the rules of PREREG §4 and §5, tables 1–10 of §10.2 →
  `RESULTS_m2c.md`, `results_m2c.json` (in the θ stage directory).
- `tests/test_conditioned.py`, `tests/test_run_m2c.py` (PREREG §10.3).
- this file.

Changed
- `src/sfm/train.py` (B5): `fit(..., aux=None)`, `val_nll(..., aux=None)`; with aux the map is
  `model(b.lnp, aux[idx])` and the NLL goes through `metric.event_nll` with that log P; the SHA-256 of the per-event
  inputs is stored in checkpoint, `model.pt` and done-marker and a resume / finished run with other inputs is refused.
  With `aux=None` none of the new code runs (shown bit-identical, §4.2).
- `src/sfm/provenance.py` (B6): points-tag field `inputs` (absent for θ-blind arrays, so every existing tag, id and
  sidecar is unchanged), `inputs_of`, `is_conditioned`; `check_pairable` (hence `paired_delta` /
  `paired_difference`) refuses a conditioned array with a θ-blind one (`CrossBoundaryRefused`) and lets conditioned
  arrays pair whatever their labels (information ladder); `cross_boundary_delta` — the one function that pairs a
  conditioned arm with a θ-blind base, only with a base in an explicit allowed set (by SHA-256) and otherwise identical
  points and machine.
- `src/sfm/registry.py` (B6): `evaluate_conditioned` (stages `m2c_theta`, `m2c_geom` and their smoke stages only;
  K = 64, bulk on z_b ≥ 1221 mm, K = 1024, hit classes incl. `behind` and `flagged_star`, normalisation term, mass
  monitors, all tagged with the input label; row fields `inputs`, `base`, `tables`; no θ-blind delta in the row);
  `conditioned_row_array`, `conditioned_points`, `is_conditioned_row`; refusals (`ConditionedRefused`) in `evaluate`
  (conditioned stage, or a model that needs per-event inputs — checked before start-up), `registered_row` and
  `row_array` (conditioned rows), `select_1se`, `table` (lists θ-blind rows only).
- `scripts/make_transfer_package.py` (B9): the origin pair as group b1 inputs ("now", same path), the three geometry
  records as group b2 laptop records ("now", quarantine, read through `provenance.laptop_record`); the obsolete group-c
  entry "absolute shower origin (NOT YET EXISTING)" and the exclusion of `train_columns.npz` removed; the group-c θ
  entry now names `run_m2c.py`. `tests/test_transfer_package.py`: the assertion on the old group-c entry replaced by
  assertions on the five new entries.
- **Not regenerated:** `transfer/*` (section 5, blocker 1).

Not touched: `src/sfm/geometry.py` (needed no change), every file of the other workers.

## 2. Choices where PREREG is silent (each one documented; nothing PREREG fixes was changed)

1. **Stages.** Real `m2c_theta` / `m2c_geom`; smoke `m2c_theta_smoke` / `m2c_geom_smoke` (“smoke mode under its own
   stage”: one smoke stage per real stage, because the input labels differ). `evaluate_conditioned` accepts exactly
   these four names; the θ-blind `evaluate` refuses all four.
2. **Tables location.** `runs/<θ stage>/tables/`: one `.npy` per array and `tables.json` (edges, node positions,
   counts, constants, array and file SHA-256, origin-file / `geometry.py` / `conditioned.py` / `frozen.json` hashes,
   machine, git state). The geometry arm reads the same tables. The validation acceptance arrays are stored for F, FS,
   FSB (true origin) and FS with both straight-line origins (F added for Θ1-diag / Θ1-naive), as node counts
   k = 256 A (uint16; exactness checked, round trip bit-identical). 5 × 122 MB.
3. **Arithmetic of T(c; θ).** v = −cos θ, j, w in float64 on the tables' device; T = (1 − w) T_j + w T_{j+1} in
   float64, returned float32. u = 1/cos θ − 1.1 in float64, 10 u m returned float32. Gate σ((300 − z′_c)/50) in
   float32 at `common.ZC`.
4. **The shared function** is `conditioned.factor_pre` (+ `renorm`), the operation order of
   `geometry.apply_acceptance`; every zero-training map and both trained arms use it. Unit test: bit-identical to
   `apply_acceptance` (ratio and naive form), and Θ0 = Θ2 = Θ3 at initialisation bit for bit.
5. **Θ3 extension:** h₁ = Linear₀(x) + w_u · (10 u m), w_u (32) zero-initialised, then the remaining layers of the
   base FieldNet (a copy; the frozen object is never modified). Θ2 uses the base module itself, frozen.
6. **`n_params()`** returns `ParamCounts(frozen, trained, inert)`; `int()` of it is frozen + trained (Θ2 4,466,
   Θ3 3,873), the fitted constants of PREREG §4.5, so the repository convention `int(model.n_params())` holds.
7. **S1 extended** to every base of a row: besides N*₀, N*₁, F*₀, F*₁ (reported separately) also the four K = 16 twins
   and the two benchmarks; all must pass (they are bases of cross-boundary pairs). During S1 the pass-through hit-term
   classes and mass monitors of every base are stored as θ-blind tagged arrays under `runs/<θ stage>/bases/<key>/`;
   `bases.json` (written only when S1 passed) is the allowed set of `cross_boundary_delta`: the registered K = 64,
   K = 1024 and bulk arrays plus these pass-through arrays.
8. **K = 1024** is computed for rows of class P, C, C+, C−, D and for every trained row, EMA row and NC3 row; rows of
   class X get K = 64, bulk, hit classes and monitors (the last two come free with the K = 64 pass).
9. **S2** is run for all four frozen objects.
10. **S3** criterion "distance to a column centre ≤ 0.01 mm" read as |ΔX| and |ΔY| to the nearest column centre of the
    nearest cell row, each ≤ 0.01 mm; layer distance |Z − (3662.4 + 20.5 k)|; global position by
    `geometry.to_global` with the float64 angles.
11. **S5–S7 samples:** seed `CHECK_SEED = 20261203` (+6 for S6, +7 for S7): S5 4,096 training events; S6 32 training
    events with a finite `axis_exit` and 32 without; MC points per cell: z′ uniform in the bin, r² uniform in the ring,
    α uniform; criterion: mean of the per-cell differences within 3 of its SE, rms within 5 % of
    √mean(A(1 − A)/256), every event mean ≤ 2e-3. S7 (ii): the report metric on the S5 events, fold points seed 12345,
    batches of 128 of that subset, both maps on the same points.
12. **S9** compares the K = 64 and bulk arrays of the model before its first optimiser step with the registered arrays
    of its Θ0 start (`T0_N_c{s}`), bit for bit; **S10** compares the hash of the initial trained weights of the two
    masks of a seed and measures the u-weight gradient on one training batch on a COPY whose Θ2 output layer is set to
    0.01 (at initialisation every gradient behind the zero output layer vanishes for either mask, so the plain check
    would be empty); m = 0 must give exactly zero; **S12** before and after every Θ2 fit (and rerun); **S14** with
    tolerance 1e-6 (the Track B value).
13. **S13** runs once, after `T0_N_c0` and `Tx_N_c0` are registered and before the other zero-training rows and any
    fit; the phase `guards` re-checks the probe's verdicts.
14. **Convergence:** windows of exactly four evaluations (real: the last 1,000 steps and the 1,000 before; smoke: 4 ×
    15 steps); "not available" otherwise.
15. **NC3** is scored for every T2 run that exists (originals and reruns: `NC3_s{s}`, `NC3_s{s}_x2`); the report uses
    the one of the T2 of record. Its comparisons are on d^B; X1/X2 are not applied to it (a control, no fit).
16. **Guard formation:** "negative at 2 SE" = mean < 0 and z ≤ −2. **X1** margin per event m_arm − 1.1 m_start on S;
    **X2** margin = `behind` difference + 1e-4; verdicts three-valued at |z| ≥ 2 (the distance rule; see §9 item 1).
17. **Controls** are read on d^B; GNC1 / GNC2 "lose against the base" = mean > 0 at ≥ 2 SE.
18. **Winner's curse** (§4.5 point 5): `stats.winners_curse_correction` over the admissible candidates' chain-0 bulk
    arrays; corrected gain = gain − `bias` if the finalist is the lowest-mean candidate, else gain − `null_bound`
    (the bound valid for any data-dependent selection). Report only (the test claim is B10).
19. **First-layer start** (reporting stratum): |z_b cos θ − 1219.75 mm| ≤ 0.01 mm.
20. **Quintiles:** PREREG's literal [0, .2, .4, .6, .8, 1]; whether the audit's `np.linspace(0, 1, 6)` gives the same
    classes is recorded (`quintile_classes_equal_to_audit_linspace`).
21. **Smoke mode:** frozen objects = the Track B / Track A smoke runs of the same output root (`smoke_standins` of
    `frozen.json`; their hashes are read from the live smoke rows once and recorded in `frozen_smoke.json`); origin =
    a labelled stand-in file (straight-line origin O^z from θ, φ, z_b; written into the smoke stage, `STAND_IN` in its
    sidecar); fits 120 steps (reruns 240), evaluation every 15; `T2_s0` is forced "not converged" to exercise the rerun
    path. A check that cannot run on smoke data is recorded `not run on smoke data: <reason>` with whatever it could
    measure — never "passed". Origin-dependent: S3 (hash, columns, volume), S4 (against the audit arrays), S6, S7.
22. **Re-issue:** a recorded check (passed, or "not run on smoke data") is not re-measured; registered rows with the
    pinned recipe hash, finished fits (done-marker with recipe hash) and diverged runs are skipped; tables are loaded
    and hash-checked, never recomputed.
23. **Benchmark files** (`mlp_std.pt`, `new3_std_n3.pt`, `abar.pt`) are verified against `transfer/SHA256SUMS` in the
    phase `verify` (Track B pattern).
24. **Additivity (§6.4):** D_blind (two θ-blind registered arrays) is printed in the additivity table, labelled, and
    used only for the interaction, which is formed as (x[base] − base) − (x[twin] − twin) from two
    `cross_boundary_delta` differences (see §9 item 2).
25. **`--pin`** runs on the laptop (never in pristine mode, i.e. never on the H200), also with the GPU hidden.

## 3. What the driver does on the machine of record (real mode)

verify → the eight frozen objects (registry rows on the live stream with exactly the pinned hashes, model files,
rebuilt weights), the origin file and sidecar (PREREG hash, `contains_test_events` false, listed in SHA256SUMS
`inputs`), the three records (quarantine, verified against SHA256SUMS), `geometry.py` hash, benchmark files, reference
set, recipe pins → tables (from the shipped TRAINING origins; ~30 s) → checks S1–S8, S11 (`checks.json`) →
zero_theta (22 rows, S13 after the first two) → zero_geom (22 rows) → fit_theta2 (4 fits) → fit_theta3 (2 fits;
refused unless the Θ2 fits finished) → converge (reruns `T2_s*_x2`, `T2c_s*_x2` where a pair is not converged; NC3)
→ guards (`guards.json`; the probe must be flagged) → report.

## 4. Evidence

### 4.1 Unit tests

| where | suites | result |
|---|---|---|
| laptop CPU (GPU hidden, 4 GB cap, 4 threads) | `test_conditioned.py`, `test_run_m2c.py` | 45 passed, 1 skipped (the SHA256SUMS check: transfer outputs not regenerated) |
| laptop CPU | `test_train.py`, `test_registry.py`, `test_provenance.py`, `test_transfer_package.py`, `test_geometry.py`, `test_metric.py` | 104 passed, 17 skipped (CUDA-only and data-dependent tests) |
| laptop CPU | `test_run_m2b_list.py`, `test_run_m2a.py`, `test_review_fixes.py`, `test_models.py`, `test_dist_factory.py` | 188 passed, 9 skipped, 2 failed: `test_a11p_curvature_against_autodiff_on_real_events` (GPU test on the CPU) and `test_r9_compare_on_the_real_approved_table` (approved-table hash fixture) — the pre-existing failures of `results/m2a_dist/REVIEW.md` 15.5, same messages |
| H200 test copy, GPU | the six base suites | 90 passed, 5 skipped, 2 failed + 24 errors — all from the file-access guard of test jobs: two `test_geometry.py` tests import a Parquet reader (synthetic file), and 24 synthetic-repository tests of `test_transfer_package.py` create files with deferred names (the run-book runs that file in a process of its own, step 5b). They pass on the laptop (row 2). The CUDA tests of `test_train.py` (resume equivalence in deterministic mode, `val_nll` = `common.test_nll`, `fit_fast` equivalence) pass |
| H200 test copy, CPU (CUDA hidden) | `test_conditioned.py`, `test_run_m2c.py` | 45 passed, 1 skipped |
| H200 test copy, GPU | the five θ-blind driver suites | 193 passed, 4 skipped, 2 failed: `test_r9_…` (as above) and `test_C4_git_state_and_env_record` (needs a git work tree; the test copy is not one) — both pre-existing |

PREREG §10.3, test by test: interpolation (node values at the node positions, linear between, constant outside), edges
and counts on a synthetic θ sample, recombination (`test_edges_…`, `test_template_…`, `test_recombination_…`);
`apply_acceptance` paths — unit factor, floor, ratio against naive — and the shared ℓ^Θ0 (`test_factor_pre_…`,
`test_shared_theta0_…`); counts 625 / 3,873 (`test_parameter_counts_…`); zero initialisation = Θ0 bit for bit
(`test_shared_theta0_…`); m = 0 → zero u-gradient (`test_mask_zero_…`); base unchanged by an optimiser step of Θ2
(`test_theta2_optimiser_step_…`); S8 i–iv (`test_s8_…`, `test_s8_synthetic_through_the_driver`); `registry.evaluate`
refuses a model that needs aux (`test_aux_is_required_…`); the candidate set refuses other names
(`test_finalist_rule_…`); `train.fit` with `aux=None` reproduces the existing tests (`test_train.py`, rows 2 and 4) and
a model that ignores aux gives the weights, histories and EMA of a fit without aux (`test_fit_with_ignored_aux_…`);
rules on constructed arrays — counts, three-valued guards, X1, X2, 1-SE over two chains (`test_counts_rule`,
`test_three_valued_guards`, `test_x1_x2_…`, `test_finalist_rule_…`); the probe on a synthetic map: bulk unchanged
(< 1e-5), report metric lower by ln 10 × the energy behind z_b (2e-5) (`test_probe_…`). Plus: `score_maps` =
`metric.test_nll` bit for bit (K, chunked K, bulk on a subset), hit-class identities, table save/load refusals,
`load_model` refusals, `cross_boundary_delta` refusals, registry refusals, `--list`, pins, frozen hashes against PREREG
§1.2 and the copied-back registry, hard stop → exit 3, phase order.
**No test can start a phase, a GPU job, a fit, a registration or a write under `results/`:** the autouse fixture of
`test_run_m2c.py` makes `run_m2b_lib.start`, `run_m2b_lib.run_on_gpu`, `sfm.machine.startup`, `sfm.train.fit`,
`registry.evaluate_conditioned` and every `paths.check_output_path` under `results/` fail the test; the tracked
registry and `test_access.log` are checked unchanged after the module.

### 4.2 Bit-identity of the θ-blind path

**`train.fit` and `registry.evaluate`, HEAD against the changed code** (H200 test copy, root `m2cpre`; the same probe
script once with the tree at HEAD for the three files, once after the change; 40-step `field_mlp_std` fits,
`deterministic=True`, EMA 0.999; guarded evaluation for the K = 64 fit; mlp_std scored with fixed weights):

| object | quantity | HEAD (`pre`) = changed (`post`) |
|---|---|---|
| fit K_train 16 | weights / EMA weights | `fe3b8990de4b1d43…` / `cb90c49ec9b1a5c5…` |
| | history (step, train, val, val_ema, skips) | `64db6f4c8cf5fff1…` |
| | registered K = 64 array | `c0890c539932e97d…` (val mean 18.1182295907699) |
| fit K_train 64 | weights / EMA weights | `bd2af2783a3a7178…` / `a3699baac3f7a3c2…` |
| | history | `c6bc7dc3f33eee52…` |
| | K = 64 / K = 1024 / bulk arrays | `9c3a95656eda4518…` / `bc2aabb07639…` / `43cfd6144fd7…` |
| | mass-monitor file, guard numbers | `d073ef2ea84a…`, `bff6400c4aaf…` |
| mlp_std (fixed weights) | K = 64 / K = 1024 / bulk | `a945ce3a7422a571…` / `facb31878ea8…` / `402ed01e88fb…` |

All equal. On the laptop CPU (no run-to-run noise, so also `deterministic=False`), a scratch copy of the HEAD package
against the working tree, tiny fits with smoothness and weight decay: weights `0eeaeafd411b884b…`, EMA
`d4a92aa6d18d7771…`, history `2395975f70d3bcf3…`, validation array `1f2f506aa5d8de9f…` in both, both flags (output
files byte-identical).

**θ-blind reports re-issued on a smoke root** (`m2cpre`: Track A Stage-1 smoke list with the added phases, a Stage-2
smoke state built through a harness that fixed the content `["A9"]` and skipped A11p, the Track B smoke list after
re-scoring two members; 146 registry rows):

| report file | HEAD code | changed code, before any M2C row | changed code, after the M2C smoke (68 conditioned rows in the registry) |
|---|---|---|---|
| `m2a_smoke/RESULTS.md` | `7dd95e0b…690e` | same | same |
| `m2a_smoke/results.json` | `23564f4a…8676` | same | same |
| `m2a_smoke/RESULTS_stage2.md` | `f33e1359…5127` | same | same |
| `m2a_smoke/results_stage2.json` | `563d3218…b431` | same | same |
| `m2b_smoke/LIST_RESULTS.md` | `368e5819…c97d` | same | same |
| `m2b_smoke/list_results.json` | content without `created_utc` `803dda47…93da9` | same (file differs in `created_utc` only) | same |

### 4.3 Complete smoke pass in the H200 test copy (`SFM_M2C_SMOKE=1 run_m2c.py --smoke`, root `m2cpre`)

Exit 0 (after one fix, below). Wall clock 3 min 36 s: verify < 1 s, tables 27 s (69,783 + 14,950 events), checks
10 s (S1–S5 at the first attempt: 30 s), zero_theta 42 s (22 rows), zero_geom 48 s (22 rows), six smoke fits about
8 s each, four reruns about 12 s each, guards 1 s, report 2 s.

| check | smoke outcome |
|---|---|
| S1 | **passed**: the conditioned path reproduces the registered K = 64, K = 1024 and bulk arrays bit for bit for all 10 bases (8 frozen stand-ins + 2 benchmarks) |
| S2 | passed: max 3.8e-6 … 7.6e-6 per event, mean ≤ 1.4e-8 (criterion 1e-4 / 1e-6) |
| S3 | not run on smoke data (stand-in origin): event numbers equal, \|ΔO_z\| 0.0, layer-centre distance ≤ 2.2e-4 mm for every train / val hit; hash, columns and volume need the shipped file |
| S4 | not run on smoke data (audit arrays absent in the test copy): recombination 3.1e-8, node counts 545–546 |
| S5 | passed: max \|ΔA\| 0.0147, mean 4.8e-4 (audit 0.0148, 0.00048) |
| S6 | not run on smoke data (no training column list in the test copy) |
| S7 | not run on smoke data (stand-in origin): (i) 1.3e-3, (ii) +0.82 ± 0.39 — see "fix" below |
| S8 | passed: (i)–(iv) |
| S9 | passed for all 10 fits (step 0 = `T0_N_c{s}` bit for bit, K = 64 and bulk) |
| S10 | passed: equal initial hashes per seed and mask pair; u-gradient exactly 0 for m = 0, non-zero for m = 1 |
| S11 | passed: ≤ 0.047 for z′ ≥ 450 mm, ≤ 3.4e-8 for z′ ≥ 1150 mm |
| S12 | passed before and after every Θ2 fit and rerun |
| S13 | passed: bulk max 5.7e-6 per event, mean 1.9e-10 (design number 5.7e-6); X1, X2, G-bulk, G-region all failed |
| S14 | passed for main and EMA stream of all 10 fits |

Fix during the pass: the first attempt stopped at S7 (a hard stop, as designed): with the straight-line stand-in
origin, hits lie in cells of near-zero acceptance and the (2, 64) vs (4, 256) quadrature moves the NLL by 0.8; the
criterion is defined for the true origin, so in smoke mode S7 now records its values as "not run on smoke data" when
the origin is a stand-in. Nothing else changed between the attempts.
Code paths exercised: all 44 zero-training rows; the rerun path (forced on `T2_s0`; the short smoke fits left all
pairs unconverged); NC3 on originals and reruns; the report with every table; the information ladder (G − G-line-z =
0.00 ± 0.00 in smoke, as it must be: the stand-in origin IS the straight-line origin with z_b).
Smoke numbers close to the design numbers (not results): P1 d^B −603.4 ± 16.5 [report −644.5], Θ1-diag −2.2 ± 1.3,
Θ1-naive +45.0 ± 4.4, hard 64 − Θ0 +3.6 ± 1.1, hard 256 − Θ0 +0.6 ± 0.7, probe [−12.2 ± 1.1, behind −12.6 ± 0.9].

**Second issue changes nothing but the issue time.** Snapshots (size + SHA-256 of every file under the root) before
and after an issue with unchanged code: no file added or removed; content changed only in `results_m2c.json`, and
there only `created_utc`; `RESULTS_m2c.md`, `guards.json`, `decisions.json` rewritten byte-identical. No fit, no
registration, no check re-measured (the registry is unchanged).
**Nothing written outside the smoke stages:** of the 2,799 files written by the M2C smoke issues, 2,018 are under
`runs/m2c_theta_smoke/`, 780 under `runs/m2c_geom_smoke/`, and the one file outside them is the machine's
`registry.jsonl` (68 rows appended, all of the two smoke stages — the shared per-machine registry, as for every smoke
run).

### 4.4 S3 and S6 with the true inputs (laptop CPU; not numbers of record)

The test copy holds neither the origin file nor the column list, so `run_m2c.check_s3` and `check_s6` were exercised
on the laptop CPU (GPU hidden, 4 GB cap) through a scratch harness that replaced `check_or_stop` by a print and pointed
`laptop_record_path` at the original column file (SHA256SUMS is not regenerated); nothing was written in the
repository. **S3 passed**: origin SHA-256 equal to PREREG §7.1, `contains_test_events` false, event numbers equal in
order, \|ΔO_z\| ≤ 6.09e-5 mm, every one of the 19,423,809 training and 4,168,192 validation hit centres within
1.72e-4 mm (X) / 1.05e-4 mm (Y) of a column centre and 1.65e-4 mm of a layer centre, 0 outside the stepped volume
(design numbers 6.1e-5, 1.7e-4, 0). **S6 passed**: 64 events, mean −1.69e-5 ± 3.48e-5, rms 0.0178 against the
binomial 0.0174, largest event mean 0.0008 (audit −1.8e-5 ± 3.9e-5, 0.0173 / 0.0170, 0.0008). 4 s and 11 s. Both are
re-measured on the H200 in job A.

### 4.5 B9 (transfer manifest)

The five entries are in the tables of `make_transfer_package.py`; the five files on the laptop have exactly the sizes
and SHA-256 of PREREG §7.1 (origin `a82a3118…220a` 3,392,685 B; sidecar `5e044e5b…9070` 1,659 B; columns
`ba4b1691…2d3c` 210,778 B; `abar_train.npz` `be3b740b…ee7f` 123,614 B; `abar_train_by_theta.npz` `33b6d6e5…62c0`
1,215,587 B), all git-ignored. `test_transfer_package.py` passes (laptop). **`list` and `verify --source-machine` were
NOT run** — see §5.

## 5. What could not be done, and what blocks the real run

1. **`make_transfer_package.py list` / `verify --source-machine` cannot run as instructed.** By reading the code:
   `build_manifest` hashes every file of the four lists (`sha256_file`, line ~1070) and `verify --source-machine`
   checks all four lists at their live paths. That includes the six campaign test-derived files that are mode 000 on
   the laptop (and `test_v3_nll.npz`) and the 2.6 GB raw Parquet table. Per the brief I stopped there and changed no
   permission. Independently, `list` refuses at HEAD already: 27 of the 41 `file:line` citations of its CONSTANTS /
   ABSENCE tables no longer match (16 moved, 11 gone since 25 Nov — e.g. `registry.py:94 m0 / f"{b}_val_nll.npy"`,
   `run_m2a.py:43 FORMULA_OF_RECORD`); they need a re-audit, not only new line numbers. **Consequence:** until
   `transfer/SHA256SUMS` lists the five files, the real-mode `verify` phase of `run_m2c.py` stops (it requires the
   origin pair in the `inputs` section and verifies the three records through `provenance.laptop_record`, as PREREG
   §7.1 says). Decision for the orchestrator / user: how `list` is to be run (the memory note says the six files are
   made readable with `chmod 644` for it) and whether the stale citation table is re-audited first.
2. S3 (hash, columns, volume), S4 (against the audit arrays), S6 and S7 can only be measured on the H200 with the five
   files; in the test copy they are recorded as "not run on smoke data".
3. B10 (`LOCK.json`, `final_test.py`) — not in this round.

## 6. Commands on the H200 (real clone; after the review, the commit, and the regenerated transfer outputs)

`<repo>` the clone, `<area>` the user's folder, `<ssh options>` the login options (not recorded here).

**Copy of the five files (through the manifest; PREREG §7.1, user decision Q3).**
```
# laptop, repository root (after `list` has written transfer/ with the five entries and they are committed and pushed)
tar -cf <scratch>/m2c_inputs.tar  shape-form-martin/cache/pion_s1_geometry_trainval.pt shape-form-martin/cache/pion_s1_geometry_trainval.json
tar -cf <scratch>/m2c_records.tar shape-form-martin/results/m2c_theta/geometry/explore/train_columns.npz shape-form-martin/results/m2c_theta/geometry/arrays/abar_train.npz shape-form-martin/results/m2c_theta/geometry/arrays/abar_train_by_theta.npz
scp <ssh options> <scratch>/m2c_inputs.tar <scratch>/m2c_records.tar <user>@<h200>:<area>/
# H200
cd <repo> && git pull --ff-only && git status --porcelain        # must print nothing
tar -xf <area>/m2c_inputs.tar                                     # origin pair to its live path under cache/
tar -xf <area>/m2c_records.tar -C shape-form-martin/cache/laptop_records    # the three records into the quarantine
rm <area>/m2c_inputs.tar <area>/m2c_records.tar                   # own transfer archives
python3 -B shape-form-martin/scripts/make_transfer_package.py verify    # PASS incl. the five files; deferred absent (8)
```
Expected: `verify` PASS, the five files OK by size and SHA-256, "deferred files absent: yes (8 checked …)". Seconds.

**The θ track and the geometry arm (two jobs; one job at a time on the machine).**
```
cd <repo>; export SFM_OUT_ROOT=<area>/sfm_out SFM_USER_CACHE=<area>/sfm_cache
L=shape-form-martin/scripts/launch.sh; P=.venv/bin/python
$P -B shape-form-martin/scripts/run_m2c.py --list                 # optional; no GPU work, writes nothing
$L m2c_a $P -B shape-form-martin/scripts/run_m2c.py verify tables checks zero_theta zero_geom
$L m2c_b $P -B shape-form-martin/scripts/run_m2c.py fit_theta2 fit_theta3 converge guards report
```
Expected durations (from the smoke pass on this machine and PREREG §2.5): job A 6–10 min (tables 0.5 min; checks
3–6 min, dominated by S3 over 23.6 million hits and S6's 67 million Monte-Carlo points, both on the CPU; 44
zero-training rows 1.5–2 min). Job B 15–35 min without reruns (six 6,000-step fits at K = 64, 1.5–3 min each plus
about 10 s of scoring each), up to about 60 min with the four possible 12,000-step reruns; guards and report under
1 min. A re-issue of either command resumes (finished fits, registered rows and recorded checks are skipped).
Stop only with `shape-form-martin/scripts/stop_job.sh <pid file>`.

## 7. Copy-back list (after job B; `<id>` = `h200-g1056-97b197a7`)

```
tar -C <area>/sfm_out -cf <area>/m2c_back.tar \
    shape-form-martin/results/machines/<id>/runs/m2c_theta \
    shape-form-martin/results/machines/<id>/runs/m2c_geom \
    shape-form-martin/results/machines/<id>/registry.jsonl
```
About 0.8 GB (the five validation acceptance arrays of the tables are 610 MB and are needed by reviewer check R4;
everything `.npy` stays git-ignored on the laptop). Tracked after the copy-back: the JSON records and sidecars
(`tables/tables.json`, `checks.json`, `decisions.json`, `bases.json`, `guards.json`, `results_m2c.json`, the
`*.tag.json` sidecars, the fits' `done.json`), `RESULTS_m2c.md` and the registry. Run the host-detail check before
committing (PLAN §18).

## 8. What to read in the logs

Job A
1. Start line: machine `h200-g1056-97b197a7`, `file-access guard ACTIVE`, outputs under `<out>/…`, git clean True.
2. `verify:` the eight frozen objects with their names; `origin shipped file verified`; laptop records
   `[('train_columns', True), ('abar_train', True), ('abar_train_by_theta', True)]`; `recipes pinned`.
3. `tables: written (20 arrays) …; node counts 545 ... 546`.
4. One `[check Sx] passed` line each for S1 (10 of 10 bases), S2 (every max ≤ 1e-4), S3 (\|ΔO_z\| ≤ 1e-3 mm; column
   and layer distances ≤ 0.01 mm; 0 hits outside), S4 (recombination ≤ 1e-6; audit ≤ 1e-5 / 2e-5), S5 (max ≤ 0.02,
   mean ≤ 1e-3), S6, S7 ((i) ≤ 2e-3, (ii) \|ΔNLL\| ≤ 0.3), S8, S11; then S13 (bulk max ~6e-6; all four verdicts
   failed). Then 44 `registered (` lines. Exit 0.
Job B
5. For each fit: `[check S10:<name>]`, `[check S12:<name>:before]` (Θ2), the `start: 6000 steps, batch 256, K_train 64`
   line, `[check S12:<name>:after]`, `[check S14:<name>] passed`, `registered: val …`. No `DIVERGED`.
6. `converge`: reruns appear only if a T2 / T2c pair moved by ≥ 0.5 between its two windows; then NC3 rows.
7. `guards: … comparisons -> guards.json`; `wrote <out>/…/RESULTS_m2c.md`; `=== finished`; exit 0.
Exit 3 = `HARD STOP (PLAN.md section 23, item 13) - …`: a failed check; nothing later ran; wait for the user. Exit 4 =
too little free GPU memory; re-issue later.

## 9. Points of PREREG for the orchestrator (reported, not worked around)

1. **X2 wording.** The table says X2 "fails iff ≤ −1 and ≤ −2 SE" (significance against 0), the paragraph after it
   says the verdict is formed on the distance to the threshold (failed iff beyond −1 by ≥ 2 SE). They differ for,
   e.g., −1.1 ± 0.2 (fails by the table, undecided by the distance rule). Implemented: the distance rule (it says how
   the verdict is formed); both numbers are printed.
2. **D_blind in the additivity table (§6.4) against R6 / §4.4 (iv)** ("no M2C table holds a θ-blind delta"). §6.4
   pre-registers D_blind = base − twin (θ-blind) as a column of an M2C table. Implemented as §6.4 says, labelled and
   used only for the interaction; the reviewer's R6 check will see it.
3. **S1 lists four objects**, but the twins and the benchmarks are bases of rows too; I required their pass-through
   identity as well (§2 item 7). If that is not wanted, a twin or benchmark failure would otherwise silently feed
   cross-boundary pairs.
4. PREREG §1.3 gives the `geometry.py` hash only abbreviated; the pinned full hash `a164a43c…0633a9` matches the file.
5. B9's "regenerate `transfer/` with `list`" collides with the mode-000 protection and the raw-table rule, and `list`
   is stale since 25 Nov (§5 item 1).

## 10. Transfer manifest: carry-over mode, citation audit, `transfer/` regenerated (3 Dec 2026, engineering worker)

Resolves §5 item 1 and §9 item 5 by the orchestrator's decision of PLAN §37 item 1. Changed:
`scripts/make_transfer_package.py`, `tests/test_transfer_package.py`, `transfer/{MANIFEST.json, SHA256SUMS,
files_b_inputs.txt, files_b_laptop_records.txt}` (written by the script only), this section. Nothing else; nothing
committed; nothing run on the machine of record. None of the eight deferred files was opened, read, hashed or
chmod-ed; the six campaign files are still mode 000 (checked with `stat` after the runs).

### 10.1 Carry-over mode (`--carry-deferred`)

- `list --carry-deferred` takes size and SHA-256 of the eight deferred entries from `transfer/MANIFEST.json` and
  `transfer/SHA256SUMS` **at HEAD, read with `git show`** (a locally modified copy is never the source; the two
  committed files must agree). Each deferred file is only `os.stat()`-ed: a regular file at its live path, size equal,
  modification time equal where the committed entry recorded one (the raw table: `mtime_ns` of its checksums.json
  cross-check; after this run: every carried entry), and not later than the time its SHA-256 was computed (the source
  manifest's `generated_utc`, + 1 s for its whole-second rounding; propagated through later carry-overs). Any mismatch
  refuses and writes nothing.
- `MANIFEST.json` records it: top-level `carry_over` (source commit `90b9bb6…`, blob ids, the source manifest's own
  generation commit `83ab7bd…` and time) and per entry `carried_over` (`from_commit`, `re_hashed: false`,
  `sha256_computed_at_commit`, `sha256_computed_utc`, `stat` = size and `mtime_ns` seen). `SHA256SUMS` notes it in the
  header and in sections 3–4, and its laptop check line now names the two "now" sections only.
- `verify --source-machine --carry-deferred`: the deferred entries by `os.stat` (size, recorded mtime) and against the
  committed MANIFEST.json / SHA256SUMS at HEAD, never opened; everything else as before. `--carry-deferred` without
  `--source-machine` is refused (exit 2). Without the flag both commands behave as before, except that `list` now runs
  every cheap check (tables, git, stat, citations, readability via `os.access`) **before hashing anything**: on the
  laptop today, plain `list` refuses on the unreadable files instead of hashing the 2.6 GB raw table first.
- Group a: a glob now counts tracked files only; untracked matches are reported and recorded, not listed
  (`groups.a.untracked_matches`). Today: `src/sfm/conditioned.py` (θ build) and `src/sfm/sr/anchor.py` (PySR). **When
  they are committed, raise the counts of `src/sfm/*.py` to 16 and `src/sfm/sr/*.py` to 9** (`list` refuses until then)
  and re-run `list --carry-deferred`.

### 10.2 Citation audit (41 checked citations → 33)

All 41 cited lines were read in the working tree (it includes the θ build's uncommitted edits of `registry.py` and
`train.py`: if the review changes those files, `list` refuses again and the entries citing them need re-pointing).
- **Same line, still true (14):** `common.py:313`, `common.py:64` (consequence rewritten: the campaign entry points
  call `sfm.machine.startup`, which raises `NoCUDA`), `audit_lib.py:48`, `test_families_components.py:532`,
  `check_protected.py:49`, `metric.py:79`, `pyproject.toml:5`, `uv.lock:2450`; ABSENCE `parity.py:316` (text: the
  record-writer guard at `:350` now comes first), `check_protected.py:152`, `c06_cache_fidelity.py:28`,
  `test_data.py:17`, `c08_parity_stats.py:117`, `test_data.py:34`.
- **Moved (15 kept):** `train.py` 235→255 (resume and finished-run reload now refuse another machine's files,
  `:536`, `:505`), `refstream.py` 64→69 and 89→94, `run_m2b_lib.py` 110→194, `data.py` 135→138, `parity.py` 412→423,
  `data.py` 258→296 (rewritten: the log line now carries host id, GPU, grid, machine id), `gpulock.py` 32→33,
  `paths.py` 26→35 (+ `SFM_OUT_ROOT`); ABSENCE `data.py` 286→339 (rewritten: `check_test_access_allowed` at `:338`
  raises before the log line while no `results/final/LOCK.json` exists), `parity.py` 368→379 and 472→483 (record-writer
  guard and LOCK check), `data.py` 55→58 (build_cache's guard at `build_cache.py:40` first), 132→135 (the origin file
  now exists: group b1), 168→171.
- **Re-pointed, meaning changed (4):** `registry.py:94` (laptop pairing arrays) → `registry.py:455` (pairing only with
  the reference set of the live tag, no fallback); `run_m2b_lib.py:62` → `registry.py:992` (registered_row matches the
  live stream id first); `test_refstream.py:113` → `:141` (the Gate 0 record through `provenance.laptop_record`);
  `registry.py:440` → `:750` (rows store `paths.portable` paths).
- **Removed (8), one line each:**
  - `run_m2a.py:43` `FORMULA_OF_RECORD`: gone; the parity phase is a paired criterion against this machine's formula
    reference array (`run_m2a.py:87`, `:328-332`).
  - `run_m2a.py:172` laptop formula array in the A0 drift rule: gone; the rule pairs with `run_m2a_lib.formula_array()`
    (`run_m2a.py:401`, `run_m2a_lib.py:345-347`).
  - `run_m2a.py:44` `BUDGET_S`: gone with the budget and the drop order (user decision P2).
  - `registry.py:328` guard-spec reuse: `_bench_guard_arrays` removed; guard arrays only from the reference set.
  - `run_m2b_ensembles.py:177` laptop mlp array: the scaling table pairs with the reference set (`:234`).
  - `refstream.py:51` `LOCAL_GRID = 144`: renamed `LAPTOP_GRID` (`:54`), now only the grid of the laptop records.
  - `test_refstream.py:52`: the test was replaced by `test_local_grid_follows_the_rule_on_this_gpu` (passes anywhere).
  - `test_refstream.py:76` (now `:84`): compares with `LAPTOP_GRID` on a grid-1056 GPU (`:81`); passes anywhere.
- **Other cited lines (about 150 inline `file:line` references)** were checked against the reference version of
  each cited file and the working tree: line numbers updated throughout; text corrected where the cited code changed
  meaning — group-a hazards of `registry.jsonl` (now `LEGACY_REGISTRY`), `test_access.log`, `guard_spec.json` (no
  longer read), the done/fit_done/resources/stage1-monitor markers (read only in this machine's run directory),
  `summary.json`, `parity.json`, `cache_build.json`, `mc_noise_val.json` (record-writer guards); b1 readers (test cache
  behind `check_test_access_allowed`; model.pt on the live stream); b2 readers of the pairing arrays, guard arrays,
  the eight `val_nll.npy`, guard arrays and monitors, Gate 0 grid-1056 arrays (now comparison targets of
  `val_parity.py`, `rescore_registered.py`, `test_refstream.py` through `laptop_record`) and their regeneration
  commands, which contradicted the cited code; group c Track A (no longer blocked by `FORMULA_OF_RECORD`); EXCLUDED;
  policies; cache-decision facts; the two refstream tests of `tests_expected_to_fail_on_h200` (now PASS).
  Group-a counts updated: `src/sfm/*.py` 10→15, `sr/*.py` 3→8, `configs/m2b/*.toml` 8→11.
- **Seen, not rewritten (no line citation; for a later pass):** group-c entries still say "no command exists yet" for
  the H200 pairing arrays, the H200 guard arrays ("automatic at the first evaluate") and the re-scoring of the eight
  runs (`val_parity.py` and `rescore_registered.py` exist); group a does not list the scripts added since 25 Nov
  (`val_parity.py`, `rescore_registered.py`, `run_m2b_list.py`, `run_m2c.py`, `launch.sh`, …); `common.py:313` still
  calls the H200 grid 1056 a prediction.

### 10.3 `transfer/` against HEAD

- `SHA256SUMS`: +5 hash lines (2 in `inputs`, 3 in `laptop_records`), 0 changed, 0 removed; the hash lines of the two
  deferred sections are identical. Comment lines: generation line, laptop check line, the carry-over notes.
- Lists: `files_b_inputs.txt` 19→21 and `files_b_laptop_records.txt` 51→54 (appended); the deferred lists unchanged.
- `MANIFEST.json`: group b 78→83 entries; size and SHA-256 of all 78 common entries identical; the 8 deferred
  entries carried over from `90b9bb6` (hashed at `83ab7bd`, 2026-11-25T11:46:58Z); group a 129→142; machine
  constants 29→21; new key `carry_over`; text changes from the audit (readers of 58 entries, regeneration 25,
  hazard 14, decision 4, test_note 2, stream 2). Phase "now": 75 files, 399,746,297 B; after Gate 2c: 8 files,
  2,674,270,935 B (unchanged).

### 10.4 The five files of PREREG §7.1 (sizes and SHA-256 as hashed by `list`, equal to PREREG)

| file (under `shape-form-martin/`) | list → destination | bytes | SHA-256 |
|---|---|---|---|
| `cache/pion_s1_geometry_trainval.pt` | inputs → live path | 3,392,685 | `a82a31186d5e3964245e8ccb8b7685175f743e1a62f87c5be167ee8fe0b4220a` |
| `cache/pion_s1_geometry_trainval.json` | inputs → live path | 1,659 | `5e044e5bd74e24a5d1f4b9cc2c172f33d8d9612fed56bdf42b67e45f817c9070` |
| `results/m2c_theta/geometry/explore/train_columns.npz` | laptop_records → quarantine | 210,778 | `ba4b16915c12e76f712cb3191d286c543386a1c09a84403ac1061faaedd62d3c` |
| `results/m2c_theta/geometry/arrays/abar_train.npz` | laptop_records → quarantine | 123,614 | `be3b740b1c3c667241d1bc9a6335d21702fd50ed0e5443929844ab407ce5ee7f` |
| `results/m2c_theta/geometry/arrays/abar_train_by_theta.npz` | laptop_records → quarantine | 1,215,587 | `33b6d6e5bad10545834f7853a9a55c0ae6fe621c08dc37d196af7ea75b5f62c0` |

### 10.5 Evidence (laptop CPU, GPU hidden, 4 GB cap, 4 threads)

- `list --carry-deferred`: written; `verify --source-machine --carry-deferred`: PASS, 85 checks, 0 failures,
  0 warnings, "deferred files: present at their source paths, stat-checked, SHA-256 carried over (not re-hashed);
  consistent: yes (8 checked: 7 test-derived + the raw Parquet table)".
- `tests/test_transfer_package.py`: 39 passed (26 existing, 13 new: carry-over with the deferred files unreadable and
  every `open` of them made to fail, the same under an audit hook in a fresh interpreter, a control showing that guard
  catches the default mode's read, refusals on size / mtime / modified-after-hash / missing / tampered or absent
  committed sources, a locally edited manifest ignored, a carried manifest's round trip before and after Gate 2c,
  group-a counting, the citation check on a synthetic and on the real tree, the five entries against PREREG §7.1).
- `tests/test_run_m2c.py::test_geometry_py_and_shipped_files_are_pinned`: passed (skipped before: SHA256SUMS lacked
  the five files).

### 10.6 Copy of the five files to the machine of record (after the review, the commit and the push; the copy needs
the user's approval, PREREG §7.3 item 1)

`<user>@<h200>` the login, `<ssh options>` its key and port options (`-P` for `scp`), `<repo>` the clone, `<area>` the
user's folder there (never the shared home), `<laptop scratch>` any folder on the laptop outside the repository.
Archives are built from the two **"now" lists only** — never from `files_b_test_derived_*.txt`, which name the
deferred files. They also carry the 70 files of Copy 1 again, byte-identical; to send only the five new files, name
them instead of `-T <list>` (the commands of §6).
```
# laptop, repository root
tar -cf <laptop scratch>/m2c_inputs.tar  -T shape-form-martin/transfer/files_b_inputs.txt
tar -cf <laptop scratch>/m2c_records.tar -T shape-form-martin/transfer/files_b_laptop_records.txt
scp <ssh options> <laptop scratch>/m2c_inputs.tar <laptop scratch>/m2c_records.tar <user>@<h200>:<area>/
# machine of record
cd <repo> && git pull --ff-only && git status --porcelain      # must print nothing; HEAD holds the new transfer/
tar -xf <area>/m2c_inputs.tar                                  # inputs to their live paths (origin pair under cache/)
mkdir -p shape-form-martin/cache/laptop_records
tar -xf <area>/m2c_records.tar -C shape-form-martin/cache/laptop_records   # records into the quarantine root
rm <area>/m2c_inputs.tar <area>/m2c_records.tar                # own transfer archives only
git status --porcelain                                         # still nothing (every copied file is git-ignored)
.venv/bin/python -B shape-form-martin/scripts/make_transfer_package.py verify
```
Expected: PASS; the five files OK by size and SHA-256 (two at their live paths, three under
`cache/laptop_records/`); "deferred files absent: yes (8 checked: 7 test-derived + the raw Parquet table)". Seconds
(the inputs archive is about 392 MB). Then the jobs of §6.
