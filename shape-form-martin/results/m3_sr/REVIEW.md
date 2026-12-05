# PySR preparation round and target export: independent review

**Reviewer:** Fable, fresh context; nothing taken from the author on trust. Started 3 Dec 2026 at HEAD `90b9bb6`,
stopped the same evening at the user's request, finished 5 Dec 2026 at HEAD `bedb7cb` (only `PLAN.md` changed in
between; the reviewed files have the same hashes on both days). **Every number below comes from a run of 5 Dec 2026
whose output exists in the reviewer's scratch folder** (outside the repository; its location is in the hand-over
message). The runs of 3 Dec gave the same values; their outputs were not kept.

**Reviewed** (uncommitted; SHA-256, first 16 digits): `src/sfm/sr/anchor.py` `695022608b17c75e`, `refit.py`
`2bf4f7497e496f38`, `targets.py` `7947424cde838a3b` (with the coordinator's edit of the preset `k64_ens5`), `STATUS.md`
section 17 `984205068c728137`, `scripts/sr_targets.py` `0aa7965daaf34200`, `sr_pilot.py` `c88b8542d97cd88a`,
`sr_smoke_inputs.py` `3b0e9231047e5d34`, `tests/test_sr_targets.py` `d683f0358ae1b29b`, `test_sr_refit.py`
`62ee0ebf3ee665fb`, `test_sr_pilot.py` `7017f4310311a152`. Not reviewed: the other workers' uncommitted files.

No PySR or Julia search was started. No test-derived file and no raw table was opened. Nothing ran in the real
clone. The only file written in the repository is this one.

## 0. Verdict

| What | Verdict |
|---|---|
| `scripts/sr_targets.py`, once, in the real clone, as stated in STATUS 17.6 (`--name pilot_v1 --teacher k64_pair --compare-teachers`, anchor `m2a_dist/A11k_s0` with its hash) | **GO**, at a commit that holds the ten files **and the fix of A1** (two lines of a test); with the checks of section 9 before and after the run |
| the same script with `--teacher k64_ens5` (the target of Stage 1 and Stage 2) | **NO-GO until A2** is fixed and that change re-checked |
| the one-seed pilot and the trajectory acceptance test | not run and not part of this verdict; they need the user's permission at that time, and findings B8 and B9 before they start |

No check in the test copy is outstanding: the end-to-end run and the refusals were repeated there on 5 Dec.

| Question | Result |
|---|---|
| 1 safety of the export on the machine of record | PASS WITH AMENDMENT (A2, B1, B10) |
| 2 K = 64 plumbing | PASS WITH AMENDMENT (B4) |
| 3 teacher of target (iii) | PASS: the author's conclusion is confirmed; AMENDMENT for the record (B2, B3) |
| 4 trajectory targets | PASS WITH AMENDMENT (B5, B6) |
| 5 tail record and S4 | PASS WITH AMENDMENT (B4, B5) |
| 6 what cannot be met as specified | all eleven proposals are sound, with corrections to items 2 and 9; five items need the user (section 7; B7) |
| 7 the pilot commands | PASS WITH AMENDMENT (B8, B9) |
| 8 tests | 316 passed, **1 failed** (A1); in the test copy 315 passed, **1 failed** (B11) |
| 9 verdict | above; section 9 has the preconditions, the log and the stop conditions |

## 1. What was recomputed, and what was only read

**Recomputed with my own code** (scripts in the scratch folder; laptop CPU, 4 threads, each process under a 4 GB
hard cap, no GPU; `sfm.sr` is not imported unless stated):

1. **Tests** from a scratch export of `git archive HEAD` (explicit paths: code, configs, `common.py`) plus the ten
   reviewed files. `src/sfm/{train,registry,provenance}.py` there hash to HEAD's versions, `conditioned.py` is absent.
2. **Imports:** the export script, the pilot script and everything they import lazily load from that export only;
   `sfm.registry`, `sfm.conditioned`, `pysr` and `juliacall` are not loaded; `RECIPE_KEYS` and `SCHEDULE_KEYS`
   together are exactly the 21 fields of `FitConfig` at HEAD.
3. **Input hashes:** the local copy of every checkpoint the export reads equals its row in the machine's
   `registry.jsonl` (16 runs) or its line in the committed `transfer/SHA256SUMS` (cache, `s1_seed11..15`,
   `s2_seed11..12`).
4. **Teacher decomposition** (question 3): own slices, own cell-box response (K = 64, own generator, sparse sums
   per batch), own masks and statistics, on all 69,783 training events, for the anchor, the two K = 64 networks and
   their K = 16 twins, the five K = 16 members, the five K = 64 teacher members of record and the two 6,000-step
   runs that were replaced. Models rebuilt with the committed `sfm.models.load_run` only.
5. **Fisher matrices** (question 4) at K = 64 in float64 on the 3,000 training events the export's dry run draws:
   own per-hit log-likelihood written from `common.event_nll` (it reproduces the metric to 1.9e-5 nat per event in
   float32), own shift wrapper, own fold points, step 5e-4 instead of 1e-3, checked against a 4-point formula.
6. **Row classification** with my own formulas (weighted variance, Schur complement by eigen-decomposition,
   pointwise correlation) on the author's matrices.
7. **Direct flattening costs** without any quadratic approximation (change of the mean training NLL on the same
   events and fold points).
8. **Tail record** (question 5): radial and depth slopes of the anchor's own float32 `core_map` on the standard
   grid; the float64 rebuild against it; the continuation with another ring layout; the effect of drifting
   far-halo and end-blob constants.
9. **K pairing and fixed rows on the real anchor** (one batch, no training step).
10. **The export itself:** its dry run from the HEAD export on the real inputs with `--teacher k64_ens5
    --compare-teachers --fisher-events 3000` (632 s, peak 1.71 GB, exit 0); and end to end on the GPU in the test
    copy of the machine of record (slot `ra`, a new output root, stand-in inputs of `sr_smoke_inputs.py`), with
    five refusal cases and the test selection.

**Only read:** `search.py`, `sr_run.py`, `sr_post.py` (committed, unchanged in this round) and the kill-and-resume
mechanics (evidence of the smoke tests of PLAN 17.8); the internals of `audit.py`; `launch.sh`; the author's
6,000-event row table; the duration of the export on the real inputs on the GPU (inferred from the stand-in run).

## 2. Question 1: safety of the export on the machine of record. PASS WITH AMENDMENT

**Run in the test copy, 5 Dec** (job `sr_targets_smoke`, through the launcher): exit 0 in **187 s** (response 4.8 s,
Fisher on all 69,783 events 181 s, tail 0.2 s); **peak GPU memory 0.81 GB** under the 10 GB cap, 4 CPU threads,
**peak host memory 1.84 GB**. `targets.json` there: `dry_run: false`, `not_of_record: false`,
`registry_rows_written: 0`, `splits_loaded: ["train"]`, `file_access_guard_active: true`, `pristine_mode: true`,
`guard_refusals: 1`, no absolute path anywhere in the file, cache hash `9984886f...` (the laptop's).

| Point | Finding |
|---|---|
| reads | as listed in STATUS 17.6: the named checkpoints, the halo's angle file, the benchmark files through `sfm.legacy`, and the data through `sfm.data.load_sets(("train",))`, which unpickles the train/validation file and unpacks the training split only (the validation tensors are deserialised and dropped: the same call as every driver). With `--teacher k64_ens5` it also reads `m3_teacher/T64_ens5` and its five members with their starts; the table of 17.6 does not list them yet |
| no test-derived file, no raw table | confirmed by reading and by the guard log of the test copy: one line per job, the refused `pyarrow` import, nothing else. The names of the deferred files are refused by the guard in any case |
| writes | in the test copy, after the run: `guard/guard.log`, `jobs/` (four launcher files per job) and seven files in `runs/m3_sr/targets/<name>/` (eight with `--compare-teachers`). Nothing else is new besides the stand-in inputs of the job before. Inside the clone only the GPU lock in `cache/` (by reading) |
| registry | no registry file exists in the test output root after the run; `sfm.registry` is not imported (runtime check) |
| guard, caps, threads | start refused without them by `machine.startup` (by reading); in force in the run above |
| second issue onto a name | **refused** (exit 1, nothing computed), which is right: a target of record must not change under a search that names it by hash. Two details: a start that fails before the first file leaves an empty directory that may be reused; a start that fails later leaves a partial directory without `DONE.json` and burns the name (correct; do not delete it). The directory is claimed before the GPU lock is taken, so a second start of the same name during the first run would pass the emptiness test and overwrite it afterwards (B10) |
| hash mismatch | **the anchor fails closed** before anything is unpickled (tested in the test copy with one changed digit: `AnchorMismatch`, exit 1). Ensemble members are compared with the hashes their ensemble recorded. **Every other checkpoint is unpickled without an expected hash** (A2, B1) |
| other refusals (test copy) | a dry-run option without `--dry-run`: exit 2; records of another machine: exit 1; a teacher run that is absent: `FileNotFoundError`, exit 1 |
| `registry_rows_written`, `splits_loaded` | both are literals in the script, not measurements. They are true by construction; the evidence is the unchanged registry file and the code. `dry_run` and `not_of_record` follow the flag |

## 3. Question 2: K = 64 plumbing. PASS WITH AMENDMENT

On the real anchor (`q2_fixrows.log`):

- `paired_fit_config(anchor_record, ...)` returns the anchor's recipe exactly (`k_train` 64, fold `iid`, batch 256,
  `k_val` 64, selection `last`, clip 5, `fold_rng` `dedicated`, no weight decay); an override of `k_train`, `batch`
  or `selection` raises `TypeError`. No `FitConfig` field is outside the two key lists.
- `fit_candidate` on real data: without the machine switch `RefitNotAllowed`; with it and without `anchor_k_train`
  `KMismatch`; with a default `FitConfig` (`k_train` 16) against anchor 64 `KMismatch`. Nothing was trained.
- C1 and C2 have no fit call of their own: `control_c1` / `control_c2` build models, `fit_candidate` is the only
  call of `sfm.train.fit` in `sfm.sr`. `fisher_scores` without `K` raises; the export passes the anchor's.
- `fix_rows(model, ["log_Rf"])`: same loss to the last digit, gradient of the row exactly zero (free: 1.4e-7),
  every other gradient identical, `n_params` 104, `n_fixed` 1.

**Is a path left by which a refit compared with the anchor runs at K = 16?** Not through `paired_fit_config` and
`fit_candidate`. What remains needs a careless or deliberate caller, and the refit driver for the machine of record
is not written. Finding **B4** lists what that driver and `register_refit` must close: the anchor's K is a number the
caller passes (`check_k_pairing(16, 16)` returns "comparable"); `synthetic=True` skips the requirement; a direct
`sfm.train.fit` with a default configuration bypasses everything; `fix_rows` is a convention that nothing enforces.

**One trap found on the real anchor, not about K but about the same comparisons (B4a).** `anchor.load_anchor`
returns the model with all gradients off. `control_c1` turns them on. `CorrectedModel(base, ...)` and `control_c2`
do not. Built from that model, a candidate with two constants has **2** trainable elements and C2 has 2, while C1
has 178: the "joint" refit of the candidate and of C2 would train the correction alone, silently, and C1 would
train the whole baseline. `n_params()` hides it: it reports 104 for all three (102 polynomial coefficients counted
from the mask whether trainable or not, plus 2; the two halo scalars drop out). With the gradients switched on
first the candidate has 106 constants and 180 trainable elements.

## 4. Question 3: teacher of target (iii). PASS, conclusion confirmed

**The author's table is reproduced** (`q3_stats.log`; energy-weighted, slice-centred variances of the folded log
ratio over the masked cells; all training events):

| Field | Author | Mine |
|---|---|---|
| residual of `k64_pair` against the anchor; projection on the recipe field | 2.77e-3; +0.19 | 2.760e-3; +0.187 |
| `k64_single` | 2.81e-3; +0.18 | 2.804e-3; +0.178 |
| `k16_ens5` | 2.90e-3; -0.86 (correlation -0.38) | 2.893e-3; -0.867 (-0.381) |
| `k16_ens5_to_k64` (shift added before the fold, as the export does) | 2.54e-3; +0.18 | 2.529e-3; +0.170 |
| recipe field, mean of the two pairs; correlation between the pairs | 5.6e-4; 0.991 | 5.579e-4; 0.9907 |
| `k16_ens5` minus `k64_pair` | 1.06e-3; -1.06 (-0.77) | 1.058e-3; -1.054 (-0.766) |
| `k16_ens5_to_k64` minus `k64_pair` | 4.4e-4; -0.02 | 4.43e-4; -0.017 |
| seed noise of one network; of the mean of five (K = 16 members) | 4.3e-4; 0.85e-4 | 4.262e-4; 0.853e-4 |
| difference of the two K = 64 networks | 0.4e-4 | 0.394e-4 |
| seed mask of `k64_pair`: cells and energy share removed, two lowest slices | 604 (16.9 %), 758 (7.1 %) | 605 (17.1 %), 759 (7.1 %) |

**Conclusion confirmed.** The K = 16 five-seed ensemble as it stands would put the anchor's K = 64 sharpening into
the residual: its residual contains the recipe field with coefficient -0.87, which is 14.5 % of its variance; 43 %
of that field's variance sits at -20 < z' < 20 mm and r < 100 mm (the origin row).

**New: the five K = 64 runs now exist, and they test what the author could only assume.**

| Quantity (mine) | Value |
|---|---|
| residual of `k64_ens5` (five members of record) against the anchor | 2.492e-3 (size 12.5); projection on the recipe field +0.149, like the pair's |
| `k64_ens5` minus `k16_ens5` | 6.29e-4, projection **+1.02**, correlation +0.96: each seed moved by the recipe field |
| each member minus its own K = 16 start | projection +0.97 to +1.05 on all five seeds |
| `k64_ens5` minus the constructed `k16_ens5_to_k64` | **5.7e-5 = 2.3 % of the residual variance**, projection -0.02 |
| `k64_ens5` minus `k64_pair` | 3.9e-4, projection -0.04 (seed noise of one seed plus five, no recipe term) |
| seed noise of one K = 64 member | 4.51e-4 (K = 16 members: 4.26e-4): the author's untested assumption holds |
| members of mixed length: 12,000-step rerun minus the 6,000-step run, seeds 13 and 14 | 1.0e-4 and 0.33e-4, correlation +0.29 between them |
| ... effect on the teacher (members of record against all five at 6,000 steps) | **6.8e-6 = 0.3 % of the residual variance** |
| seed mask from its own five members | removes 231 cells (2.3 % of the energy) in the lowest slice, 44 (0.2 %) in the next, at most 32 cells (0.03 %) in any slice above; with all members at 6,000 steps 220 and 24 |

**The three options.**

- **`k64_pair`:** construction correct (probability mean after the fold; K checked against the checkpoints; mask and
  seed-null from the five K = 16 members scaled to one seed, kappa 1.095). Real maps, no assumption. Its noise is
  that of one stage-1 seed: the expected seed share of its null loss is **12 %** on the kept cells, and neither the
  mask nor the seed-null sees what is specific to `mlp_std`. It may be reported as "the mean of two K = 64
  fine-tunes of one network". Right for the pilot.
- **`k16_ens5_to_k64`:** construction correct; the shift is added to the unfolded log density of every member and
  reaches -90 nat in the wall upstream of the origin (16.7 nat inside the masked cells), which the fold absorbs. The
  additivity assumption is now measured: the real five-seed K = 64 ensemble differs from it by 2.3 % of the residual
  variance. It is **no longer needed**. If it is kept as a diagnostic, its seed-null (0.025) understates its error by
  about that 2.3 %, which the seed-null cannot see.
- **`k64_ens5`** (real runs, the user's choice pending this review): **confirmed**. Recipe-matched by training,
  five independent seeds, mask and seed-null from its own members, expected seed share of the null **3.5 %**. The
  mixed length of the members is harmless at the level of 0.3 %. It may be reported as "the probability mean of five
  independent K = 64 continuations, teacher-only". Its ceiling is the distance from the anchor to `T64_ens5` on the
  report metric: 18.119713 - 18.117359 = **23.5** by the two validation means of the registry (19.8 for
  `B2b_s0_x2`); STATUS 17.4 quotes the pair's and needs that line.

**My recommendation** (the choice is the user's): `k64_ens5` for Stage 1 and Stage 2; `k64_pair` for the pilot and
as the cross-check target of 17.1; drop `k16_ens5_to_k64`; never `k16_ens5`.

**Two points for the record.**

- **B2.** `compare_teachers` does not include `k64_ens5`, so the export of record would carry no map statistics of the
  teacher that is used; and STATUS 17.1, 17.4, 17.6 and 17.9 still describe it as a run that cannot be built.
- **B3. The seed-null is one draw of ten, and a low one.** The registered split (first three members against the
  last two) gives seed-null / null 0.024 for `k64_ens5` and 0.098 for `k64_pair`. Over the ten possible splits the
  ratio runs from 0.022 to 0.060 and from 0.079 to 0.207; the mean over the splits equals the direct estimate, 0.035
  and 0.123. The split was fixed in advance, so it is not a selection, but STATUS 17.4 point 5 quotes its value as
  "the noise floor": the floor to quote is the expected share (0.035, 0.12), and C3 on the registered split is read
  against the range.

Where the residual of `k64_ens5` sits: 28 % of its variance at 300 < z' < 1150 mm and r > 100 mm, 8 % at z' < -20 mm
(0.6 % of the energy), the region Gate 1 asked not to interpret in the network maps. Largest |y| in the sampled
rows: 0.77 nat (lowest slice), 0.60 above; STATUS 17.4 point 4 quotes 0.46 for the pair.

## 5. Question 4: trajectory targets. PASS WITH AMENDMENT

**Fisher matrices: reproduced.** On the same 3,000 events, own code and own fold points against the export's dry
run (`q4_classify_own3000.log`): the diagonal flattening costs agree within 1.2 % for 18 of the 22
momentum-dependent rows, within 1.8 to 4.5 % for `logit_end`, `sp_z` and `log_sp_sz`, and `log_sp_sr` differs by a
third (0.32 against 0.24); profile costs within 3 % except `log_sp_sz` (6 %) and that row (25 %); partner correlations within 0.001
except `logit_sp` / `log_sp_sr` (-0.31 against -0.34); the 10 % costs of all 22 constants within 3 %; **every class
is the same**. The spike rows are sub-cell quantities with 75 events in the lowest point: there the fold points
alone move the numbers. My difference quotient agrees with a 4-point formula to 1.6e-3 in the worst row and 5e-8
in the median, so the float64 derivatives are not a source of error.

**Classification arithmetic: reproduced exactly.** My formulas on the author's matrices give his diagonal cost,
profile cost and partner correlation for all 22 momentum-dependent rows and his 10 % cost for all 22 constants to
four digits, and the same class for every row.

**Row classes** (3,000 events; the author's table in STATUS is from 6,000 others):

- **Constants: 22, confirmed** (21 legacy constants and `logit_dh`). **`log_Rf` is dead** (6.6e-10 for a 10 %
  change; next `log_Lf` 0.0015, `q_1` 0.0034, `log_sez` 0.0038).
- **Ridges above 0.95, confirmed:** `sp_z` / `log_sp_sz` +0.998, `log_ell` / `kappa` +0.998, `log_w2` / `kappa`
  +0.983, `log_ell` / `log_w2` +0.962. The next pair is `logit_2` / `s_2` at +0.941, then nothing above 0.86: any
  limit between 0.942 and 0.98 gives the same classes.
- **Searched: 13, kept: 9, confirmed at this statistics**, with one row on the line: `log_sp_sr` has a diagonal cost
  of 0.24 here, 0.32 with my fold points on the same events, 0.34 in the author's 6,000 (limit 0.2); three quarters
  of it come from the lowest point, which holds 75 events here. `s_2` depends on 0.941 staying below 0.95. The
  weak flags and the strict rule's count are not stable either (three flags and 10 rows here, two and 11 in STATUS).
  **The list of record is whatever the rule gives on all events on the machine of record: 12 to 14 rows are
  possible, and that is not a defect.**

**The "cost of flattening" is a curvature index, not a likelihood cost (B5).** Replacing a row by a constant and
measuring the mean NLL on the same events and fold points:

(`q4_fisher_author3000.log`; 3,000 events; 1e-4 nat per event; the errors are standard errors of the paired mean
and are large because the per-event changes have heavy tails.)

- **Rows with a large index: the direct cost at the Fisher-weighted constant agrees with it within the errors.**
  `zs` 5.9 +- 4.0 (index 6.0), `log_w2` 76 +- 15 (68), `s_R` 43 +- 9 (40), `logit_tr` 44 +- 13 (36), `log_sig`
  3.2 +- 2.6 (3.1), `s_sig` 2.8 +- 2.6 (3.3); `logit_sp` 19 +- 7 (35) is 2.3 standard errors low.
- **Six rows, with the constant scanned over the row's range as well:**

  | Row | Class by the rule | Index | Direct, at the Fisher-weighted constant | Direct, smallest in the scan |
  |---|---|---|---|---|
  | `log_ell` | kept: ridge | 4.1 | **65 +- 13** | 2.1 +- 4.1 (at 3.9; the weighted constant is 6.5) |
  | `kappa` | kept: ridge, "not resolved" | 0.14 | 1.2 +- 0.6 | **1.0 +- 0.7** (at one end of its range; 17 at the other) |
  | `logit_end` | kept: "not resolved" | 0.045 | **5.7 +- 2.1** | 0.37 +- 2.2 (at -12.8; the weighted constant is -4.5) |
  | `logit_far` | kept: "not resolved" | 0.032 | 0.90 +- 0.34 | 0.43 +- 0.95 |
  | `s_1` | kept: "not resolved" | 0.052 | 0.38 +- 0.37 | 0.38 +- 0.37 |
  | `logit_2` | kept: "not resolved" | 0.11 | -0.14 +- 0.45 | -0.15 +- 0.53 |

- Where a row acts through an exponential or a logistic weight the Fisher-weighted constant is not the best
  constant: for `log_ell` and `logit_end` it costs 16 and 126 times the index, the best constant of the scan 0.5 and
  8 times. For `kappa` no constant of its range costs less than 1.0 +- 0.7, against an index of 0.14.
- For the four rows the rule keeps as "not resolved", the direct best-constant cost is 0.4, 0.4, 0.4 and -0.15
  with errors of 0.4 to 2.2: 3,000 events can neither confirm nor refute the limit of 0.2. On all events the errors
  would be about five times smaller: enough to decide `s_1` and `logit_2`, not the other two.
- **Constants: the index is a cost.** A direct 10 % change gives 1.7e-6 +- 2.2e-6 for `log_Rf` (dead: confirmed),
  0.004 +- 0.003 for `log_Lf`, 0.62 +- 0.06 for `zt0` (index 0.54), 0.14 +- 0.09 for `R0` (0.114).

No consequence for correctness: a kept row stays in the model as its fitted polynomial. For the record: what the
row table calls "the cost of replacing a row by its best constant" is the second-order index at the fitted point
and should be called that; this is the point STATUS lists as not verified. If the classes of those four rows
matter, a direct scan on the machine of record decides them (about ten map evaluations per row on the training
split; no equation is involved).

**The disclosed change of the rule after the 256-event preview.**

- *Searched rows (strict rule replaced by the default rule):* **not a selection problem.** The rule uses the
  anchor and training events only; no search and no validation number existed; it decides what is offered to the
  search, never how a result is scored (the joint refit and its controls on the machine of record do that); kept
  rows stay in the model as fitted, so a wrong class costs coverage, not correctness. The record must say: the rule
  and its limits were fixed after a 256-event preview and before any search; both lists are in `targets.json`
  (`rows` and `alternative_rule`); rows flagged weakly identified are parametrisations, not measured laws; the
  rule is not touched again after the full table has been seen.
- *Dead threshold lowered from 0.01 to 1e-6 "so that only `log_Rf` is fixed":* **this part I do not endorse as
  neutral (B5).** It is a threshold set to an outcome, and it released `log_Lf`, `q_1` and `log_sez` (10 % costs
  0.0015, 0.0034, 0.0038). Measured on the anchor's continued core (`q5b_lf.log`; tolerances of the tail
  comparisons 1e-3 in the radial slope, 1e-5 per mm in depth):

  | Change | Largest flattening of the radial log-log slope | Largest rise of the depth slope |
  |---|---|---|
  | `log_Rf` +10 %; doubled | 2.1e-4; **1.2e-3** (at ln rho 25 below the peak) | 1.9e-6; 1.1e-5 per mm |
  | `log_Lf` +1 %; -1 % | **9.5e-3; 3.1e-2** (3.5e-3 to 7.6e-3 at densities within 15 of the peak) | 1.9e-5; 1.0e-4 per mm |
  | `log_Lf` +5 %; -5 % | 4.5e-2; 0.16 (1.3e-3 to 2.9e-3 within 10 of the peak) | 9.0e-5; 5.3e-4 per mm |
  | `q_1` +10 % | 9.6e-2 (3.0e-2 within 10 of the peak) | 4.8e-4 per mm |
  | `log_sez` +10 % | 0.46 (at 0.05 GeV, 19 below the peak; 1.8e-2 within 15) | **6.2e-3 per mm** (7.6 below the peak) |

  The one row that is fixed is the least tail-sensitive of the four: only a doubling of `Rf` reaches the tolerance.
  The three that were released move the tail tables by ten to several hundred tolerances for changes the
  likelihood cannot resist. Left free, they will drift under Adam (Gate 1: `Lf` 1229 to 1384 mm across runs), and
  the comparison of every refitted baseline with the fixed reference, C1 first, will then report flattening that
  has nothing to do with an equation. **Proposal: the fixed list is the first threshold's (`log_Rf`, `log_Lf`,
  `q_1`, `log_sez`: every constant whose 10 % change costs less than 0.01), or the user decides it together with the
  C1 test of PLAN 23 item 9.** The export need not wait: `targets.json` records the 10 % cost of every constant, so
  the list can be fixed from the record of record; its field `fixed_rows_for_every_anchor_paired_refit` would
  then be superseded by that decision, in writing.

**Lower cut at 0.2 GeV: sound and as Gate 1 asked.** The rows whose information comes mostly from below the cut
(`logit_end`, `log_ser`, `log_sez`) are a kept row and two constants; nothing searched depends on those events.

**Momentum weighting: as the plan defines it, and correct. Point placement: too coarse where the loss is (B6).**
The 40 points are event quantiles of a sample that is flat in p, so they are 0.5 GeV apart: the three lowest sit
at x = -0.27, -0.02, +0.14 (about 0.41, 0.8, 1.3 GeV) and the lowest stands for 0.2 to 0.6 GeV (x from -0.58 to -0.12).
Share of each searched row's weighted variation in the lowest point and in the lowest three: `log_sp_sr` 0.75 /
0.78, `logit_tr` 0.43 / 0.76, `logit_1` 0.31 / 0.67, `log_sig` 0.27 / 0.43, `logit_th` 0.27 / 0.32, `log_w1` 0.17 /
0.52, `logit_sp` 0.17 / 0.53. For nine of the thirteen searched rows between a third and three quarters of what the
search is asked to explain lies in the lowest three points. A finer division in x below about 1.5 GeV, with the
same weights (event fraction times Fisher diagonal per bin), keeps the loss an estimate of 2 Delta NLL and resolves
the region. The number of points is not a registered number; it belongs with the slicing question (section 7,
item 7), before the T searches. It does not matter for the 2-minute acceptance test.

## 6. Question 5: tail record and S4. PASS WITH AMENDMENT

**The record is reproduced** (`q5_tail.log`):

- From the anchor's own float32 `core_map` on the standard grid, with no rebuild and no continuation: largest
  d ln rho / d ln r = **-0.9098 at 1 GeV, z' = 1160 mm, r = 193 mm**; no slope at or above zero; 25.6 % of the grid's
  points above -2. z_90 = 116, 90, 387, 674, 858, 911, 952 mm. So the unmodified anchor does **not** satisfy
  "slope <= -2", it is monotone, and by S4 the radial rule in force is `monotone_and_no_flattening`. The largest
  slope lies inside the grid: this verdict does not depend on the continuation.
- The export's float64 rebuild of the core agrees with the anchor's own to 8.5e-5 nat (float32 rounding).
- The record of my dry run: the same largest slope and location, the same z_90, 2,059 rising cells (0, 0, 24, 11,
  422, 768, 834), record hash `ca30b95832a7f59f6a49cf27d697bb68`. Its numbers do not use the GPU or the data, so the
  run of record should print the same.
- **Of the 2,059 rising cells, 126 are inside the grid** (24, 11, 0, 27, 64 at 1, 5, 20, 30, 50 GeV; my own count
  agrees); 1,933 are in the 24 continuation rings. With 48 rings the count is 3,992: the number belongs to the
  record's grid; shares and regions are the stable statement.

**Consistent with the user's decisions.** S4 (PLAN 17.11) asks that the check be made on the machine of record on
the unmodified baseline before the rule is applied: the export does that and binds the record to the anchor's
hash. PLAN 20 item 4 asks for one immutable reference, with C1 tested against it at delta = 0: the record is of
kind `track_a_finalist`; the anchor against its own record passes with no violation once the tolerance is carried
(point 2 below). PLAN 17.13 asks that every rising location be logged for judgement. Mine: 1 GeV (24 cells, z' 709
to 760 mm, up to +0.36 nat per 100 mm) is the
track's Bragg factor before its range end, a feature of the model's physics; 5 GeV (11 cells in the last depth
row, +0.49) is the end blob piling up at the grid's end, an artefact of construction with 1.8e-4 of the energy;
20, 30 and 50 GeV (422, 768, 834 cells, +0.05 to +0.10, beyond 540 mm and mostly beyond the grid) is the widening
of the shower, which is extrapolation in radius, and at 30 and 50 GeV in momentum too. These are 2.4 to 4.6 times
the slopes of the legacy preview the user saw when deciding (+0.02 to +0.04) and cover 17 to 39 % of the cells
beyond z_90: the inheriting rule is correspondingly permissive there. It follows the decision, but Gate 2 should
see the two numbers side by side.

**The reference is the core without the detector-frame halo: consequences.**

1. The stated mismatch is smaller than STATUS says: **1.6e-5** in ln P on the shared rings (the record's own
   note; STATUS 17.5 item 9 says 4e-5). As an error of the slopes it is 7.1e-5 (radial) and 3.5e-7 per mm (depth),
   14 and 28 times below the tolerances. Harmless.
2. **`refit.c1_against_reference` cannot run on the anchor's structure as coded (B4b).** It builds the model-side
   table with the default `max_match_error = 1e-6` and raises `ValueError` on the 1.6e-5. With 1e-4 the same call
   runs and the anchor against itself passes. Every table of a refitted baseline needs the tolerance of the
   record.
3. What is certified is the shower-frame density (core times exp f), not the scored map. On the grid at r >= 200 mm
   the halo holds 3.5 to 6.3 % of the mass, and the full map is not monotone in r there (slopes up to +1.9 where
   the template acts). The correction multiplies the halo as well, and the search target is built on the full
   map. This is the convention of the legacy preview extended to a component the legacy formula did not have: a
   reading of S4, to be ruled on before any finalist is certified, and the report must say "before the acceptance
   template and without the detector-frame halo".
4. The slope comparisons live at 1e-3 and 1e-5 per mm; float32 maps cannot serve (my float32 check differs from the
   float64 record by 1e-3 in single slopes), and nearly flat constants move the tables far more than that (B5).

## 7. Question 6: what cannot be met as specified (STATUS 17.5)

| # | Item | Proposal sound? | Needs the user? |
|---|---|---|---|
| 1 | audit verdict of C2 | yes: by form at the pilot (tanh of a polynomial is bounded for any coefficients), fitted verdict with the first refits | **to be told:** the item was put on the pilot's checklist by the user (PLAN 17.5); it moves to Gate 2a |
| 2 | convergence per tier | workable. But four chunks of 3.75 min give a plateau flag over another window than S1's 5-minute chunks; four chunks of 5 min (20 min, inside the plan's 15 to 20) would use the registered chunk length | only through the duration named in the permission request (22 instead of 17 minutes of search) |
| 3 | kill-and-resume | yes | no |
| 4 | multi-output acceptance test | yes | **yes:** a second search start, same permission |
| 5 | seed mask of a one-seed teacher | yes for the pilot: the K = 64 seed noise equals the K = 16 one (4.5e-4, 4.3e-4). The five teacher members could now serve as a K-matched noise ensemble; optional | no |
| 6 | about 650 cells per slice | yes. The low n_eff of the lowest slice (57 with the pair, 77 with the ensemble) is the population's own (81 effective cells), not a loss by sampling | no |
| 7 | twelve slices at event quantiles | **the registered slicing does not resolve the lowest momenta**, see below | **yes** |
| 8 | O(1) inputs | yes: the scale is the plan's; 10 % of the weight sits at rh above 10, the largest is 30 | no |
| 9 | tail reference without the detector-frame halo | sound as a reading (section 6) | **a ruling before any finalist is certified** (Gate 2 or the user) |
| 10 | Gate 1 B1 checked on code and metadata | yes; section 3 adds the check on the real anchor | no |
| 11 | 4 GB cap, memory of the search unknown | yes | no |

**Item 7, measured** (`q6_slicing.log`). The twelve slice medians lie at x = +0.02, +0.36, ... +0.99; the lowest
slice spans x from -1.00 to +0.24 and is represented by x = +0.02. Inside it the residual field changes: against
the field at the slice median (0.90 GeV) the variance of the change is 0.10 of the field's own at 0.6 GeV, 0.51 at
0.45 GeV, 1.9 at 0.3 GeV and 5.6 at 0.2 GeV (correlation 0.95, 0.79, 0.52, 0.23). Above the median, and inside the
next slice, it stays below 0.05. So the target is silent on the x-dependence below about 0.6 GeV (x < -0.12): under
3 % of the events, but the region where the maps differ most. My recommendation for Stage 1: keep the eleven upper
slices and split the lowest at its event terciles (0.67 and 1.16 GeV), fourteen slices; n_eff of the new slices
will be small and is recorded. It changes a registered number: the user's decision. The pilot does not need it.

**Two more decisions my findings put before the user:** which nearly flat constants are fixed in refits (B5), and
the placement of the trajectory points (B6).

## 8. Question 7: the pilot. PASS WITH AMENDMENT (not run)

- **The commands do what is stated.** `make-spec` checks `DONE.json`, the hash of every file, refuses a dry-run
  export and an existing spec, writes relative paths and the registered pilot (target (iii), Stage-1 vocabulary,
  gauge loss, size 30, one seed, 20 threads, 15 minutes in four chunks); `--trajectory` writes the 2-minute
  multi-output spec (size 18, weighted L2, guesses as a list of lists). `audit` and `evidence` use no data. The
  search itself is the committed runner, whose kill-and-resume was shown on synthetic targets (PLAN 17.8).
- **A search starts only when the user runs `sr_run.py`** without `--status`. Nothing else imports PySR.
- **No likelihood is computed on the laptop.** Post-processing recomputes the search's own loss on the target
  rows and the round trip; the audit is exact mathematics on the equation; the C2 verdict is by form.
- **Memory:** the three search commands run in a scope with a 4 GB hard cap and no swap; a kill by the cap leaves
  the seed resumable. The other commands are not under the cap (B8).
- **Outside the stated folders:** the spec file where the user puts it; the seed directory under
  `results/m3_sr/P_pilot/`; and what any Julia start touches (its depot and temporary files).

## 9. The export run: preconditions, what to read, stop conditions

**Before the start.**

1. The commit holds the ten files and the fix of A1; the test selection of section 10 passes on the laptop at that
   commit (317 expected). The clone is at that commit and clean.
2. Because the script does not verify them (A2, B1): a read-only `sha256sum` of the inputs in the real output root
   and clone, compared with the registry rows: `A11k_s0` `e0b97597155ae6d0`, `A11k_s1` `0d2284360db1727a`,
   `B2b_s0_x2` `4402f2e9414011b3`, `B2b_s1` `9c1ae898c9fd888b`, `B2a_s0_x2` `9194a51fd9434bfe`, `B2a_s1`
   `03ae2b9764f082a9`, `E5_s2` `4e1c073bddba36a1`, `s2_seed13` `e83f06d8ca1008b7`, `s2_seed14` `0eb39689025e0b9f`,
   `s2_seed15` `20e7bdf853d65200`; from `transfer/SHA256SUMS`: `s2_seed11` `0a1c0f02c39349aa`, `s2_seed12`
   `165123ad4ed76680`, the cache `9984886fb90214b9`, and `s1_seed11..15`, which are read for the architecture only
   (full values in those two tracked files).
3. No other campaign job; the name `pilot_v1` does not exist; the registry has 207 lines.

**In the log.** `machine h200-g1056-97b197a7; device cuda; caps {'gpu_mem_cap_gb': 10.0, 'cpu_threads': 4, ...}; dry
run: False`. `anchor m2a_dist/A11k_s0@e0b97597155a: component, k = 104, trained at K = 64`. `teacher k64_pair: 2
member(s) trained at K = 64; noise ensemble: 5 member(s)` without `TRAINING-K MISMATCH`. `training split: 69783 of
69783 events, 19423809 hits on cuda`. Response with about 958,500 entries. Twelve slices; the lowest with about 520
rows and n_eff about 57. `target (iii)`: about 7,670 rows, null loss 2.3e-3 to 2.4e-3 (2.34e-3 on the whole masked
population by my computation), seed-null / null about 0.10. Row table: `log_Rf` the only dead row; the two ridges;
12 to 14 searched rows; `Fisher at K = 64 on 69783 events`; `58 events below 0.2 GeV`. Tail: `largest d ln rho / d
ln r = -0.910 at p = 1 GeV, z' = 1160 mm, r = 193 mm; <= -2 everywhere: False; monotone: True`, rule
`monotone_and_no_flattening`, 2,059 rising cells (24, 11, 422, 768, 834). `done`, `# exit status 0`, after 3 to 5
minutes.

**Afterwards.** `targets.json`: `dry_run` false, `not_of_record` false, `registry_rows_written` 0, `splits_loaded`
`["train"]`, `file_access_guard_active` true, `pristine_mode` true, `git.clean` true at the expected commit, `env`
without `SFM_ALLOW_DIRTY_CLONE`, `SFM_ALLOW_CPU` or a path override, `guard_refusals` 1, `anchor.k_train` 64,
`teacher.teacher_k_matches_anchor` true, `trajectory.K_fisher` 64 on 69,783 events, the cache hash, and **every
recorded input hash equal to the list above**. The guard log gained one line (the `pyarrow` import). The registry
still has 207 lines. `git status` in the clone is empty. New files only in `runs/m3_sr/targets/pilot_v1/` (eight)
and in `jobs/`.

**Stop, and change nothing, if:** the exit status is not 0; `AnchorMismatch`, `UnguardedStart`, `DirtyClone`,
`InsufficientGPUMemory` or a guard refusal other than that one line appears; `TRAINING-K MISMATCH` appears; the
event or hit count or the cache hash differs; a recorded input hash differs from the registry; the tail numbers
differ from those above; `log_Rf` is not flagged dead or another row is; the registry changed; a file appeared
elsewhere. A failed run leaves its directory: do not delete it and do not reuse the name. **After the row table has
been read, the rule is not changed.**

## 10. Question 8: tests

**Laptop, from the HEAD export plus the ten files** (CPU, 4 threads, 4 GB cap, Julia tests excluded by
`-k "sr_ and not search"`, `SFM_RUN_JULIA_TESTS` unset): **316 passed, 1 failed**, 619 deselected, none skipped.

- **A1. The failure:** `tests/test_sr_targets.py::test_teacher_definitions` still expects the placeholder preset
  (`len(members) == 5`, "DO NOT EXIST" in its text); the coordinator's edit made it `["m3_teacher/T64_ens5"]`.
  **Ruling (PLAN 23 item 13): test-only.** The preset is what the user's decision requires; no production code and
  no tolerance is involved. Permitted change, exactly: replace that one assertion by
  `assert new["members"] == ["m3_teacher/T64_ens5"] and new["k_train"] == 64 and new["k_effective"] == 64` and
  `assert new["noise"] is None and new["m_eff"] is None and new["shift"] is None and "T64_ens5" in new["doc"]`.
  Tried on a scratch copy: the test passes. Nobody changed the repository's test or re-ran it there.

**Test copy of the machine of record** (Python 3.13.12; the same selection with that one test deselected): **315
passed, 1 failed** (B11, a committed test of another file, not of this round).

**Do the new tests test what they claim?** Yes, with these limits:

- `test_refits_compared_with_the_anchor_...` and `test_dead_rows_are_fixed_in_a_refit` do, on synthetic models.
  Neither meets the real anchor, so neither sees B4a.
- `test_anchor_is_a_named_parameter_with_a_checked_hash` does: the file it offers is not a checkpoint, so the
  mismatch must have been raised before unpickling.
- `test_trajectory_row_classification`, the cut, the noise-ensemble and the map-statistics tests do.
- `test_response_estimate_is_memory_bounded_...` tests that merging does not change the result; it does not
  measure memory (the dry run does: 1.7 GB).
- `test_scripts_never_start_julia_or_write_registry_rows` reads the source text only. My runtime check gives the
  behaviour it claims; a subprocess test of `sys.modules` would be the real test.
- **Nothing tests the export script's own guards** (existing name, records of another machine, dry-run options,
  teacher K against the checkpoints, member hashes). I ran five of them in the test copy; they belong in the
  suite.

## 11. Findings

### (A) Blocking

- **A1, for the commit the export runs at.** The stale assertion of section 10. Two lines of a test.
- **A2, for every export with `--teacher k64_ens5`.** PLAN 37 and the review of the teacher runs (its B2) require
  that each member's checkpoint be verified against its `m3_teacher` registry row before anything is unpickled.
  `expand_members` unpickles `T64_ens5/model.pt` first, without any check, and takes the members' expected hashes
  from inside that file; the registry is never read. (The five hashes it finds do equal the registry rows today.)
  The expected values are in two tracked files, the machine's `registry.jsonl` and `transfer/SHA256SUMS`; reading
  them needs no import of the registry writer.

### (B) To fix before the pilot or before Stage 1

- **B1. Unverified inputs in general** (with A2, one change; before the Stage-1 export). The teacher's members given
  by run name, the ensemble file itself, the replication seed, the K = 16 twins and the nested start files are
  unpickled with no expected hash. `expand_members` passes no hash, silently, when an ensemble recorded none.
  `train_theta.npy` defines the anchor's detector-frame halo (five buffers that are not in the checkpoint) and is
  neither hashed nor compared with `templates.json` (`train_theta_sha256`). "Hashes of every input" in
  `targets.json` lacks the ensemble file, that file and the benchmark files. Until then: the manual check of
  section 9.
- **B2. `k64_ens5` in the record** (before the Stage-1 export): add it to `compare_teachers`, with the seed noise
  of its own members; bring STATUS 17.1, 17.4 (ceiling 23.5, largest |y| 0.77), 17.6 (reads) and 17.9 up to date.
- **B3. Seed-null** (before Stage 1): record all ten splits and the direct estimate in `targets.json`; quote the
  expected seed share as the floor.
- **B4. The refit path** (before the first refit of record, Gate 2a; the driver is not written):
  a. a base from `load_anchor` is frozen inside `CorrectedModel` and `control_c2`, and `n_params` hides it (section
     3): switch the gradients on where the model is wrapped, count trainable constants, and test it on the real
     anchor;
  b. `c1_against_reference` raises on the anchor's structure (section 6): carry the record's tolerance;
  c. `fix_rows` is not enforced and changes the state-dict layout (`provider.provider.coef`, `provider.keep`), so a
     refit checkpoint is reloaded only through the same wrapper;
  d. `anchor_k_train` should be read by the code from the hash-checked anchor record, and `register_refit` must
     refuse a row whose `comparable_with_anchor` is not true.
- **B5. Row rule and fixed rows** (before the first refit; a user decision): section 5. The fixed list; and the
  wording: the costs of the row table are second-order indices, not measured costs.
- **B6. Trajectory points** (before the T searches): section 5.
- **B7. Slicing of target (iii)** (before Stage 1; the user): section 7.
- **B8. Pilot commands** (before the pilot): put steps 0 and 3 of STATUS 17.7 under the same 4 GB scope with four
  threads (the post-processing loads torch with its default thread count); `MemoryPeak` can be read only while
  the scope exists, so poll it or the number is lost; `make-spec` only warns when the teacher's K differs from the
  anchor's and should refuse unless told otherwise; decide 4 x 3.75 or 4 x 5 minutes before asking the user.
- **B9. Absolute paths in the pilot's seed directory** (before anything of it is committed): the runner's
  `spec_snapshot.json` stores the spec's absolute path, `post_chunk*.json` the seed directory's, and PySR's own
  run folder pickles its output directory. `results/m3_sr/smoke/runs/` is git-ignored for this reason;
  `results/m3_sr/P_pilot/` is not. Ignore the run folders and commit a scrubbed evidence copy.
- **B10. Export robustness** (with the next change of the script): claim the directory exclusively or test it
  again under the GPU lock; print the full hashes in `AnchorMismatch` (with a difference beyond the sixteenth digit
  the message shows two equal prefixes).
- **B11. Incident: a failed unit test in the test copy** (before the PySR tests next run on that machine).
  `tests/test_sr_post.py::test_post_scan_dedup_round_trip_and_plateau`, committed since `a75dedb`, passes on the
  laptop and fails there: `numpy_torch_max_diff 4096.0` against the absolute tolerance 1e-5 for the fixture member
  `(ppow(zt, rh) * 0.1) + tanh(zt)`, whose values reach 1e23. 4096 is one unit in the last place near 2e19: NumPy
  and torch round `pow` differently on that CPU. The member is the fixture's deliberately invalid one. **Ruling:**
  not a defect of this round, and nothing the export or the laptop pilot uses (post-processing runs on the laptop,
  real members are bounded by the audit at 16 nat). A fixture whose invalid member stays small is a test-only fix;
  a relative tolerance would be a change of a registered rule and the user's. Nobody fixed it; I ran it twice
  unchanged (3 and 5 Dec) to record it.

### (C) Remarks

- STATUS 17.5 item 9: the mismatch is 1.6e-5, not 4e-5. STATUS 17.9: the count is 316 passed and 1 failed until A1.
- "2,059 rising cells" depends on the 24 continuation rings; quote regions and shares.
- `registry_rows_written` and `splits_loaded` are literals; the size and hash of the registry file before and
  after would be evidence.
- The target files (`*.npz`) are git-ignored under `results/`; they are the data of record of the searches and are
  small. `targets.json` carries their hashes; consider tracking them.
- 8 % of the residual of `k64_ens5` sits at z' < -20 mm; Gate 2-pilot should look at it under "target scaling".
- The pointwise correlation is the right ridge measure for functions of x. `log_w2` has a profile cost of 0.74
  only because cubics cannot trade it against `kappa`; at each momentum the pair still carries one combination.
- `sr_smoke_inputs.py` refuses without `SFM_SR_SMOKE=1` and outside an output root: as stated; its stand-in is
  bit-identical on both days.

## 12. Not verified

- The export on the real inputs on the GPU: not run by anyone (it is the job this verdict is about). Its duration
  and the full-statistics row table are unknown until then.
- Every search-side item; the memory of a 20-thread search; the kill-and-resume on a real target.
- Every refit: none exists. B4 and B5 are statements about code and about the anchor's maps, not about a fit.
- The direct flattening costs are from 3,000 events and have large errors; they show where the quadratic index
  fails, not what the classes should be.
- Whether the constants released by the dead threshold do drift in a refit: inferred from Gate 1's spread of `Lf`
  and from the anchor's history of `Rf`.

## 13. Integrity

- Laptop: CPU only, 4 threads, each process in a scope with `MemoryMax=4G` and no swap, one heavy process at a
  time; largest peak 1.71 GB. Test copy: slot `ra`, output roots `rev_sr_1203b` (3 Dec) and `rev_sr_1205` (5 Dec),
  one job at a time through the helper; nothing of them is in the repository. On 5 Dec five export starts of mine
  ended in an argument error of my own command line (exit 2, nothing started) before the five refusal cases ran as
  intended; the log of that attempt is kept beside the others.
- Two failed unit tests were met (A1, B11). Neither was changed or re-run to a pass in the repository or in the
  test copy; the proposed change of A1 was tried on a scratch copy only.
- No recursive content search; tracked text was searched with `git grep`, everything else by named file. The
  train/validation cache was opened through `sfm.data.load_sets(("train",))` only.
