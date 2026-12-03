# Independent review: the K = 64 teacher driver `scripts/run_teacher_k64.py` (PLAN.md section 35, item 1)

> **Written by an Opus reviewer, not Fable.** The Fable allowance was exhausted; the user's rule (PLAN.md section 23,
> item 12, recalled in section 35) allows Opus for routine code re-checks in that case, and the user has been
> notified. I did not write the code under review. 3 Dec 2026.

Reviewed: the four untracked files on top of HEAD `cfbf145`, branch `shape-form-martin`.

| file | SHA-256 |
|---|---|
| `scripts/run_teacher_k64.py` | `6747f89b1f37cdefb31f8a30db813bae89acdf895cf0bbc99fbb0d89e77e20a3` |
| `configs/m3_teacher/teacher_recipes.json` | `5bfe97f15c62fcb2c2d9156c0b0ec46a8e7d3e155e33935fb310cf47fbf5b2f7` |
| `tests/test_run_teacher_k64.py` | `b38010f5f3dd7a40bd6bc234f05946dfa2eca1e1fb96d5a4d9cefd4d4c6d9d38` |
| `results/m3_teacher/STATUS.md` (the author's evidence) | `db6c196e641f69850e1afd6588a2e8e19297324f8e0c04155dac0937d9400f1f` |

These are the same driver, test and pin-file versions the author tested last (prefixes `6747f89b`, `b38010f5`,
`5bfe97f1` in STATUS.md section 3).

## 0. Verdict

**GO** for one job in the clean clone of the machine of record:

```
shape-form-martin/scripts/launch.sh teacher_k64 .venv/bin/python -B shape-form-martin/scripts/run_teacher_k64.py verify fit converge ensemble report
```

This holds at a commit that is `cfbf145` plus these four files (this review may go with them), with **no other
change** under `scripts/`, `src/`, `configs/` or to `common.py`. I found **no blocking finding**. The two class-B
findings concern later steps (the `LOCK.json` / `final_test.py` code and the PySR target export), not this job.
Section 5 has the preconditions, what to read in the log, the copy-back list and the stop conditions.

## 1. What I verified with my own runs, and what I only read

**Laptop, committed library.** I built a scratch export of `git archive HEAD`, with explicit paths only: code,
configs, `common.py`, `transfer/SHA256SUMS`, the laptop registry and records, and the tracked machine directory
`h200-g1056-97b197a7`. No test-derived file is in it. To that I added the driver, the pin file, the tests and copies of the git-ignored
checkpoints `s1_seed11..15`, `s2_seed11..15` and `B2b_s0_x2`. The export's `src/sfm/{registry,train,provenance}.py`
hash to HEAD's versions (not the working tree's), and `conditioned.py` is absent. A runtime check confirms this:
every module imports from the export, and no M2C symbol exists. Runs were CPU only (`CUDA_VISIBLE_DEVICES=""`),
under a 4 GB hard memory cap, with 4 threads.
- The author's `tests/test_run_teacher_k64.py`: **15 passed**, none skipped. The H200-records test ran because the
  start files were copied in.
- **My own 8 checks: 8 passed.** They live in a scratch file, never in the repository:
  1. the imports come from the committed library;
  2. **not stubbed:** the five real start files hash to the pins and match the live rows of the machine of record.
     The machine identity is taken from that machine's own registry row. Each start is **built** by the driver's
     factory call (`from_run`, `results_dir = REPO_RESULTS`) and passes `check_built`. The built networks have the
     parameter layout of `B2b_s0_x2`'s checkpoint (FieldNet, 3,841 weights = the `k` of `B2b_s0_x2`'s row). The
     author's tests stub `models.build`, so this path had not been exercised on the real starts before;
  3. the fit configurations of `T64_seed<k>` and `T64_seed<k>_x2` differ from the configurations that **B2b actually
     ran with on the H200** (the tracked `fit_done.json` of `B2b_s0`, `B2b_s1`, `B2b_s0_x2`) only in `name` and
     `seed`;
  4. `phase_converge`, with `run_one` stubbed, reruns exactly the members that have not converged:
     - a move of 0.3 has converged;
     - a move of exactly 0.5 is rerun, and so is a move of 1.2;
     - a missing value at the start of the window is rerun;
     - a member without `done.json` is "not available".
     Each rerun has 12,000 steps, seed k, class `teacher_only` and start `s2_seed<k>`. Nothing is written outside
     `runs/m3_teacher/`, and nothing under `runs/m2b_mlp/`. An `_x2` recipe that is not pinned is a hard stop before
     anything runs;
  5. on 200 random histories, the move, the window and the decision equal the expression of
     `run_m2b_list.phase_converge`;
  6. a diverged rerun leaves its seed without a member of record, and the ensemble is not built;
  7. `check_mode` refuses a smoke registry row of stage `m3_teacher` in a real job, and ignores the other stages;
  8. `main` maps `train.ConfigMismatch`, `train.MachineMismatch`, `registry.UntaggedRow` and `FileExistsError` to
     exit 3 with the HARD STOP line, and never writes Track B's decisions file.
- I ran the same 23 tests on a second copy that carries the working tree's θ-track edits of `registry.py`,
  `train.py`, `provenance.py` and `conditioned.py`: 23 passed.

**H200 test copy, slot `rb`, fresh output root `tkrev1`.** The laptop working tree was synced, so other workers'
edits were present (section 3.7). The file-access guard was active, with 10 GB / 4 threads and one job at a time.
This covers the whole smoke, the Track B report before and after, idempotence and four negative tests. Results are in
section 4. The author's unit tests on the H200 environment (Python 3.13.12): 14 passed, 1 skipped (the H200-records
test, because the start files are git-ignored and not in the test copy).

**`git grep`** over tracked `*.py` found every whole-registry reader and directory walk (section 3.3).

**Only read, not run by me:**
- the real-length fits, their convergence and their numbers;
- the real ensemble and report;
- the author's map measurement quoted in section 3.4 (`src/sfm/sr/STATUS.md` 17.1, an uncommitted file of another
  worker, not yet reviewed);
- `scripts/sr_targets.py` and `expand_members`.

## 2. Findings

### A: blocking

None.

### B: to fix before a later step (not before this job)

- **B1. `LOCK.json`, `final_test.py`, and any Holm or winner's-curse set (E8): the code does not exist yet.** It must
  be **closed by construction** against teacher rows. Today nothing stops it, because the guard is only the stage
  name.
  - Build every Track B list from **explicit names** in stage `m2b_mlp`, never from "all rows on the stream": the
    finalist candidate and its designation trail, the `non_finalist_replicate` row (`B2b_s1`, D7), the Holm set
    over the six primaries, and the **m = 53** winner's-curse set of the Gate 1 ruling.
    `sfm.stats.winners_curse_correction(val_matrix, …)` and `holm(pvalues)` take explicit inputs, so the candidate
    list is where the guard belongs.
  - **Refuse mechanically** (a hard stop, not a filter) any row with `stage == "m3_teacher"`, or
    `extra.cls == "teacher_only"`, or `extra.teacher_only`, or `extra.rung == "T64"`, in any of those lists.
  - If the teacher is recorded at all, for example as provenance of a PySR finalist's target, put it in a separate
    labelled section such as `teacher_provenance` (`T64_ens5` plus the member SHA-256 and class `teacher_only`).
    Gate 2c then checks mechanically that no teacher row appears in a Track B list.
  - `final_test.py` must not score teacher-only runs as Track B competitors.
  - Any recount of "the pool scored on the H200" (Gate 1: 89 arrays, 67 registered names) must filter by stage
    `m2b_mlp`. After this job the machine registry holds 6 to 11 more rows.
  - Library option (for the owner of `sfm.registry`; not required): `registry.select_1se`, `table` and `latest`
    read every stage when called without a stage. No campaign code calls them that way today (section 3.3). A set
    of non-competitor stages could be refused there by the same mechanism as the uncommitted M2C edit's
    `CONDITIONED_STAGES`.
- **B2. The PySR target export on `k64_ens5`** (the next step; another worker's uncommitted `src/sfm/sr/targets.py` and
  `scripts/sr_targets.py`; not reviewed here). It must take the members of record from this job's
  `teacher_k64.json` (`members_of_record`), or use `T64_ens5`. It must verify every member's `model.pt` SHA-256
  against its registry row of stage `m3_teacher` and against the hashes recorded in `T64_ens5/model.pt` (the check
  `phase_ensemble` makes) before it unpickles anything. A member is `T64_seed<k>` or, where the rule applied,
  `T64_seed<k>_x2`, so the names are not fixed in advance.

### C: remarks (no action needed for this job)

- **C1. Missing value in the convergence window.** A value missing at either end of the window gives a NaN move, hence
  a rerun. `run_m2b_list.phase_converge` would raise `TypeError` on `float(None)` there. The teacher's handling is
  the conservative reading of "converged iff the move is below 0.5". On finite histories the two agree exactly
  (section 1, check 5), and on the H200 Track B records bit for bit (the author's test).
- **C2. The seed replays a batch order.** Seed = k means the per-epoch batch permutation sequence of the `s2_seed<k>`
  fine-tune is replayed: same shuffle generator `1000 + k`, batch 256, same training set (its `fit_done.json`: seed
  11, batch 256). The fold points differ: a dedicated generator `20000 + k` against s2's global generator. This is
  harmless for a teacher, and SEED_NOTE states it.
- **C3. One file is unpickled without a hash check.** "Nothing is unpickled before its SHA-256 is checked" is true
  for the start file. Building a start goes through `load_run`, which also unpickles the start's parent checkpoint
  `results/m2b_mlp/s1_seed<k>/model.pt` (the start's `meta.model` is `from_run m2b_mlp/s1_seed<k>`) without a hash
  check. It does so only to rebuild the architecture. The weights are then replaced in full by the verified s2
  state, and `check_built` confirms them. Every Track B build from these members does the same (B1d, the batch-1
  ensembles), so this is pre-existing library behaviour, not a teacher defect.
- **C4. Smoke runs use the real stage name.** Smoke mode writes under `m3_teacher` itself, whereas Track B uses
  `m2b_smoke`. This is protected by `--smoke` plus `SFM_TEACHER_SMOKE=1`, by `check_mode` (in `verify`), by
  `check_marker` (every marker read), and by the rule that test roots are never copied. The real command includes
  `verify`. A separate smoke stage would be cleaner, but the acceptance asked for the same name.
- **C5. One author test runs outside pristine mode.** The H200-records test sets the output root to the repository.
  It writes nothing today (by reading `verify_start`, `run_m2b_list.verify_sources` and `pin_content`), and the
  module fixture checks the registries, the pin files and several listings. Keep it read-only if it is ever
  extended.
- **C6. The deltas against `B2b_s0_x2` are information only.** An ensemble of five K = 64 networks will probably
  beat the single finalist candidate on validation. That is not a Track B result and must not be quoted as one. The
  report header says so.
- **C7. The working tree changed during this review.** The θ-track worker added `scripts/run_m2c.py` and
  `run_m2c_report.py` and modified `scripts/make_transfer_package.py` and `tests/test_transfer_package.py`. Stage the
  commit with explicit paths only (section 5).
- **C8. Track B report on the real root (optional).** Re-issuing the Track B report on the real output root is not
  part of this job. Byte-identity was shown on two independent smoke roots (the author's and mine). If a real-root
  proof is wanted, issue `run_m2b_list.py report` immediately before and after the teacher job in the same batch
  and compare.
- **C9. Cosmetic.** A quick re-issue makes `launch.sh` print "FAILED: job … ended within 3 s (exit status 0)"; read
  the `.exit` file. In the smoke report, the table header names the nominal window (10 steps) while each cell names
  the actual one (15 steps); in the real run both are 1000 steps. The fit lines carry two timestamps, as in Track B.

## 3. Item by item

### 3.1 Recipe (item 1): my judgement is that it is consistent

`T64_seed<k>` is `run_m2b_list.build_list()`'s `B2b_s0` through `dataclasses.replace`, and the fit configuration is
`run_m2b_list.fit_config` called unchanged, with only the output folder replaced. `fit_config` refuses to run if
`run_m2b_list`'s context was changed in the process. The pins are checked twice: the base hashes against
`configs/m2b/list_recipes.json` (`af5d37fb9a620a16`, rerun `6f5d7429b8701e1f`), and the ten teacher hashes against the
teacher pin file. The B2b training fields are all unchanged:

- steps 6,000 (rerun 12,000), cosine schedule 1e-3 → 1e-4, batch 256;
- K_train 64 with i.i.d. fold points from the dedicated generator, K_val 64 every 250 steps;
- EMA 0.999 trained and validated, checkpoints every 250 steps, selection "last";
- clip 5, smooth 0, weight decay 0, train fraction 1, `deterministic=False`.

My check 3 shows this against the configurations B2b actually ran with on the machine of record. The four
differences beyond name, stage, class, notes and start:

- **seed = k.** In the Track B pin family the seed is a replicate index: `B2b_s0` and `B2b_s1` are one recipe that
  differs in seed, comparator and replicate link (the author's test). Five members need five independent noise
  streams. Seed 0 for all five would give them one batch order and one fold-point stream. This is the only one of
  the four with a training effect, and it is the field in which B2b's own runs differ. **Consistent.**
- **rung `T64`.** A label, not a training field. Track B's rung filters (for example the user-requested guards for
  rung `B2b`, the per-rung tables) can never match a teacher row, even if a stage filter were missing. **Consistent;
  it strengthens the guardrail.**
- **no comparator.** `B2a_s0` as comparator would make the convergence rule rerun a Track B comparator (`B2a_s0_x2`)
  from a teacher job, and would add a Track B pairing. Without it the rule reduces to rerunning the run itself, which
  is the orchestrator's reading in section 35. Divergence keeps its other criteria; the blow-up reference becomes
  the run's own history. Against B2a's mean this makes no practical difference at a 1-nat threshold. **Consistent
  with "decides no registered Track B rule".**
- **no EMA row.** The EMA is still trained, validated every evaluation (`val_ema` in the history) and saved
  (`ema_state` in `model.pt`). Only the separate `<name>_ema` registry row, a B3 Track B rung, is not written. The
  teacher is the last iterate, and `B2b_s0_x2`, B2b's member of record for seed 0, has no EMA row either.
  **Consistent.**

The remaining setup is also the same as `run_m2b_list.run_spec`: the same seeding before the build, the same
`BuildContext`, and the same `registry.evaluate` call. The full training set is used, so `train_subset` at fraction 1
is the identity. The divergence-injection hook is smoke-only in Track B and is not passed here.

### 3.2 Starts (item 2): verified

- **Location.** `resolve_start` uses `run_m2b_lib.member`, exactly as Track B does. `s2_seed11` and `s2_seed12`
  resolve to `repo:m2b_mlp/…`, the laptop records in the clone. Track B's real B1d runs on the machine of record
  resolved them the same way, with file hashes `0a1c0f02…` and `165123ad…` (their tracked `init.json`). `s2_seed13`
  to `s2_seed15` resolve to `out:machines/h200-g1056-97b197a7/runs/m2b_mlp/…`.
- **Order of checks** in `verify_start`:
  1. the file's SHA-256 and its kind (`repo` or `out`) against the pin, before anything is unpickled;
  2. then `run_m2b_list.verify_sources`: a row of `(m2b_mlp, s2_seed<k>)` on the live stream must carry this file's
     SHA-256, and the file's state must hash to the row's `weights_sha256`;
  3. after the build, `check_built`: the model's weights must equal that hash.
- **Refusal paths.**
  - Wrong hash: hard stop "nothing loaded, nothing trained". Shown in the author's test, with `torch.load` and the
    factory stubbed to fail, and in my H200 negative test.
  - Right bytes in the wrong place: a kind mismatch, hence a hard stop (the author's test). A copy of
    `s2_seed11` under this machine's `out:` folder would be preferred by `member` and refused by the kind check.
    An H200 member missing from `out:` cannot be taken from the clone (`member` raises, hence a hard stop).
  - No live row: hard stop, also in smoke mode (the author's test).
- **Pins.** The pinned values are reproduced exactly from the committed H200 registry, the laptop registry and the
  files (the author's test, passed on the committed library). My check 2 builds the real starts and confirms the
  weights.

### 3.3 `teacher_only` isolation (item 3): verified

**Labels.** Stage `m3_teacher` and class `teacher_only` appear in the spec, `init.json`, `done.json`, the `model.pt`
meta and the registry row (`extra.cls`, `extra.teacher_only`, `extra.rung = "T64"`, `notes` starting
"TEACHER-ONLY …"), and in the report. I confirmed all of them on the eight smoke rows and the fetched markers.

**Readers** (`git grep` over tracked `*.py`):
- `run_m2b_list.py` and `run_m2b_list_report.py` read rows only through `registry.registered_row(<own stage or
  m2b_mlp>, <name>)` (`D.row`, `given_row`, `R.tagged`).
- `run_m2b_ensembles._live_rows` and `run_m2b_report.main` call `registry.latest(read_registry())` and keep only
  stage `m2b_mlp`.
- Track A reads `registered_row(CTX.stage, …)` and globs only its own stage folder.
- `run_m2b_lib.verify_init`, `rescore_registered.py` and `make_transfer_package.py` read the laptop registry.
- The PySR code has no registry reader, either at HEAD or in the uncommitted files.
- `select_1se`, `table` and `latest` are called with no stage nowhere in campaign code: only the docstring example
  (`stage="m2b_mlp"`), the definitions and the registry's own tests.

**Writes.** The driver writes only under `<machine dir>/runs/m3_teacher/`, plus append-only registry rows. Its stops
go to `teacher_decisions.json`, never to Track B's `list_decisions.json`. This was confirmed on the H200 (section
4). **The guard needed later** is B1.

### 3.4 Convergence rule (item 4): the boundary is correct, and mixed step counts are acceptable

**Boundary.** AUDIT section 4.0 says "a run has converged if the validation mean moved by less than 0.5 over its last
1000 steps". `run_m2b_list` uses `move < CONVERGED_MOVE = 0.5e-4`. The driver uses the same comparison, the same
window search (the last evaluation against the last evaluation at least 1,000 steps earlier) and the same smoke window
(10 steps). A move of exactly 0.5 is therefore rerun, which is right. The rerun has doubled steps, the same start and
the same seed, and it is the member of record whatever its own move. That is as in Track B ("rerun once").

**Mixed step counts.** My judgement is that mixing 6,000- and 12,000-step members is acceptable for a teacher that
decides no rule, and that a uniform step count is not clearly better:

1. It is the literal recipe the user asked for. The orchestrator's recorded reading in section 35 includes the rule
   ("a doubled-step rerun being the member of record where it applies").
2. B2b's own runs of record are mixed. `B2b_s0` moved 1.49, so its rerun `B2b_s0_x2` (12,000 steps) is of record,
   rerun together with `B2a_s0_x2`. `B2b_s1` moved 0.26 and is of record with 6,000 steps. Source: the tracked
   `list_decisions.json` of the machine of record.
3. The rule is pre-stated and mechanical. It uses the movement, not the level, of the validation curve. With no
   comparison and no selection downstream, there is no selection effect to protect. The information it uses is one
   bit per member, the same as went into B2b itself.
4. Each alternative is a recipe change and therefore the user's decision:
   - "all at 6,000" keeps members the registered rule calls unconverged;
   - "all at 12,000" changes the recipe of members that converged (as `B2b_s1` did). It would cost about 5 × 100 s.
5. The author cites a map measurement in support (`src/sfm/sr/STATUS.md` 17.1, not re-verified by me). The K = 64
   recipe field of the 12,000-step pair and of the 6,000-step pair correlate at 0.991. The two K = 64 networks
   differ by 0.4e-4 in variance, about a tenth of one network's seed noise (4.3e-4).

The report prints the steps of every member, so the composition is visible.

### 3.5 Driver behaviour (item 5): verified

- **No phase trains by default.** `DEFAULT_PHASES = ()`. With no phase named the driver exits 2 before start-up (the
  author's test; my H200 negative test).
- **Only `fit` and `converge` can reach a fit.** They are the only callers of `run_one`, and `run_one` is the only
  caller of `train.fit`. This was read in the code and asserted by source inspection in the author's test.
  `ensemble` scores on the GPU but trains nothing.
- **Hard stops** (exit 3 with the HARD STOP line): a failed pin, start, row, weights or other-mode marker or row, the
  scoring check (fit against registry, 1e-6), the file-access guard, and a dirty clone at the end (exit 3 from
  `run_m2b_lib.finish`). Too little GPU memory gives exit 4.
- **Divergence** (the Track B definition) is recorded as "diverged - awaiting diagnosis". The run is never
  registered or refitted, and the ensemble is then not built (the author's test; my check 6).
- **Idempotent.** A second issue fitted nothing and gave the same report bytes (H200, section 4).
- **Smoke and real records never mix:** `check_mode` and `check_marker` (the author's tests, my check 7, the H200
  negative test).
- **The ensemble** is `sfm.models.Ensemble`, `logsumexp(log_softmax(0) + log P_m)`, which is the probability mean
  with uniform weights. It is built only when all five members of record exist and their `model.pt` hashes match
  their `done.json` and a live row. It is registered as `T64_ens5`, `teacher_only`, k = 19,205 = 5 × 3,841.
- **The report** opens with "These numbers decide nothing. The runs are teacher-only …".
- **The tests** make `run_on_gpu` and `start` fail if reached, and stub `train.fit`, `registry.evaluate` and the
  factory wherever a run is exercised. Outputs go to `tmp_path` in pristine mode (C5 is the one exception). `main`
  is only called as `main([])` with `_main` replaced; `_main` with `[]` and `["--list"]`.

### 3.6 Track B unchanged (item 6): reproduced in my own root

See section 4. On the same root, `LIST_RESULTS.md` is **byte-identical** before and after the teacher runs exist,
`list_results.json` differs only in `created_utc`, and `list_decisions.json` is byte-identical.

### 3.7 Other workers' uncommitted library edits

The working-tree edits of `src/sfm/train.py`, `registry.py` and `provenance.py` (M2C) are additive:
- `train.fit(…, aux=None)` leaves the θ-blind path unchanged;
- `points_tag(…, inputs=None)` writes no new field;
- `check_pairable` and `registered_row` / `row_array` / `select_1se` / `table` / `evaluate` only add refusals of
  conditioned stages or rows, plus a lazy `_needs_aux` import of the new `conditioned.py` in `evaluate`.

The driver uses no symbol that exists only in those edits; I checked every library name it uses against HEAD with
`git grep HEAD`. The library files at HEAD date from 25 and 26 Nov, the versions the real Track B list job (28 Nov)
and the Track A K = 64 job ran with. The real job's commit will not contain these edits. I ran the unit tests on the
committed library (the export) and also on the edited one, with the same results. The H200 smoke necessarily ran
with the edits present, because `sync` copies the working tree. They are additive and cannot change θ-blind numbers.

## 4. H200 smoke in my own root (slot `rb`, root `tkrev1`; test copy only)

| step (job) | result |
|---|---|
| `rescore_registered.py --names s2_seed11 s2_seed12` | PASS: both laptop records verified by SHA-256 and registered on the root's stream |
| fixture: stand-ins `s2_seed13..15` (the author's code from STATUS.md section 3; asserts a test root) | exit 0: the weights of the laptop records `s1_seed13..15`, registered as `m2b_mlp/s2_seed1x` in the test root only |
| `SFM_M2B_SMOKE=1 run_m2b_list.py --smoke` | exit 0, about 110 s |
| `run_m2b_list.py --smoke report` (**before**) | exit 0; `LIST_RESULTS.md` 23,239 B, SHA-256 `5a97bbdbcd4b8ed5…`; registry 58 rows (`m2b_mlp` 5, `m2b_smoke` 53) |
| `SFM_TEACHER_SMOKE=1 run_teacher_k64.py --smoke verify fit converge ensemble report` (issue 1) | exit 0 in about 20 s. Verify: `s2_seed11`, `s2_seed12` = pinned (`0a1c0f02…`, `165123ad…`) and = their live rows; the three stand-ins recorded as "not the pinned file" (smoke only), their live rows verified; `(pinned: 2/5)`, mode smoke. Fit: five 60-step fits, K_train 64, seeds 11 to 15, 3,841 parameters. Converge: `T64_seed11` 1.59 (forced in the smoke), `T64_seed12` 0.83 → rerun (120 steps); `T64_seed13` 0.40, `T64_seed14` 0.14, `T64_seed15` 0.14 → converged. Members of record `T64_seed11_x2`, `T64_seed12_x2`, `T64_seed13`, `T64_seed14`, `T64_seed15`. `T64_ens5` registered, k 19,205. Scoring check: 7 fits, largest difference 0.0 |
| registry after issue 1 | 58 → 66 rows, **append-only** (the old 58 rows unchanged); the 8 new rows all stage `m3_teacher`, `extra.cls` `teacher_only`, `extra.rung` `T64`, `extra.teacher_only` true, smoke true, notes "TEACHER-ONLY …"; arrays under `runs/m3_teacher/<name>/scores/<points id>/` |
| `run_m2b_list.py --smoke report` (**after**) | `LIST_RESULTS.md` **byte-identical** (`5a97bbdbcd4b8ed5…`, 23,239 B); `list_results.json` 3,626 leaves, only `created_utc` differs; `list_decisions.json` byte-identical |
| listings before / after | `runs/m2b_mlp/` unchanged (only the parent-link time); in `runs/m2b_smoke/` only `LIST_RESULTS.md` and `list_results.json` were rewritten, by the after-report and at its time, not the teacher job's; new: `runs/m3_teacher/` with the 8 run folders, `TEACHER_K64.md` (6,041 B), `teacher_k64.json`, `teacher_decisions.json` |
| the same teacher command again (issue 2) | exit 0; seven "not fitted again" and one "not built again"; no fit started, nothing registered (registry still 66 rows, same bytes); `TEACHER_K64.md` **byte-identical** (6,041 B, `db56b82ec5738a46…`, the same bytes as the author's issues 2 to 5); `teacher_k64.json` only `created_utc` (287 leaves); `teacher_decisions.json` identical |
| `run_teacher_k64.py` (no phase, real mode) | exit 2: "no phase named: nothing is run (there is no default)" |
| `run_teacher_k64.py verify` (real mode; negative test) | exit 3: `s2_seed11`, `s2_seed12` = pinned, then `HARD STOP … T64_seed13: start s2_seed13 (out:…) has SHA-256 6fd8f49d6221b5d3... (out), the pinned start is e83f06d8ca1008b7... (out); nothing loaded, nothing trained` |
| `run_teacher_k64.py report` (real mode; negative test) | exit 3: `HARD STOP … T64_seed11: a smoke done.json in a real job; smoke runs and runs of record never share an output root` |
| `run_teacher_k64.py --smoke report` without `SFM_TEACHER_SMOKE=1` | refused (exit 1): "smoke mode refused: set SFM_TEACHER_SMOKE=1 explicitly …" |
| after the negative tests | both stops recorded in `teacher_decisions.json` (smoke false); `m2b_smoke/list_decisions.json` unchanged; no `runs/m2b_mlp/list_decisions.json` created; registry unchanged |
| `pytest tests/test_run_teacher_k64.py` (H200 environment) | 14 passed, 1 skipped (H200-records test: start files not in the test copy) |

## 5. The real job

**Commit.** `cfbf145` plus, staged by explicit path only (never `git add -A` or `.`; the working tree holds other
workers' edits, C7):

```
shape-form-martin/scripts/run_teacher_k64.py
shape-form-martin/configs/m3_teacher/teacher_recipes.json
shape-form-martin/tests/test_run_teacher_k64.py
shape-form-martin/results/m3_teacher/STATUS.md
shape-form-martin/results/m3_teacher/REVIEW.md
```

`git diff --cached --name-only` must list exactly these. The driver refuses to start without the pin file.

**Preconditions in the clone** (read-only checks before the launch):
- `git log -1` is that commit, and `git status` is clean.
- `sha256sum` of the driver and the pin file equal the values at the top of this review.
- `git diff --stat cfbf145 HEAD -- shape-form-martin/scripts shape-form-martin/src shape-form-martin/configs
  shape-form-martin/common.py` lists only `scripts/run_teacher_k64.py` and `configs/m3_teacher/teacher_recipes.json`.
- `nvidia-smi` has been read, and no other campaign job is running.
- `<out>/shape-form-martin/results/machines/h200-g1056-97b197a7/runs/m3_teacher/` does not exist yet.

```
cd <repo>
export SFM_OUT_ROOT=<area>/sfm_out SFM_USER_CACHE=<area>/sfm_cache
shape-form-martin/scripts/launch.sh teacher_k64 .venv/bin/python -B shape-form-martin/scripts/run_teacher_k64.py verify fit converge ensemble report
# stop only with: shape-form-martin/scripts/stop_job.sh <pid file>
```

**Expected duration:** about 6 to 14 minutes (the author's estimate; `B2b_s0` took 51 s for 6,000 steps, a rerun
about 100 s).

**What to read in the log:**
1. **The start line.** It reads `[run_teacher_k64 (m3_teacher)] machine h200-g1056-97b197a7 (GPU NVIDIA H200, grid
   1056, torch 2.14.0+cu130, Python 3.13.12, TF32 False/False); caps {'gpu_mem_cap_gb': 10.0, 'cpu_threads': 4, …}`,
   then `git {'commit': '<that commit>', 'clean': True, …}` and `file-access guard ACTIVE`. There is no ", smoke"
   and no "WARNING (dry run" anywhere.
2. **`=== phase verify`.** Five lines `[T64_seed1x] start s2_seed1x: <ref>, file SHA-256 <prefix>... = pinned, =
   checkpoint of the live row <time>`, with these refs, hash prefixes and expected row times (the pin's
   `row_of_the_machine_of_record`):

   | member | ref | SHA-256 prefix | row time (+00:00) |
   |---|---|---|---|
   | `s2_seed11` | `repo:m2b_mlp/s2_seed11` | `0a1c0f02c39349aa` | 2026-11-25T20:33:59 |
   | `s2_seed12` | `repo:m2b_mlp/s2_seed12` | `165123ad4ed76680` | 2026-11-25T20:34:02 |
   | `s2_seed13` | `out:machines/h200-g1056-97b197a7/runs/m2b_mlp/s2_seed13` | `e83f06d8ca1008b7` | 2026-11-25T20:35:22 |
   | `s2_seed14` | `out:machines/h200-g1056-97b197a7/runs/m2b_mlp/s2_seed14` | `0eb39689025e0b9f` | 2026-11-25T20:36:02 |
   | `s2_seed15` | `out:machines/h200-g1056-97b197a7/runs/m2b_mlp/s2_seed15` | `20e7bdf853d65200` | 2026-11-25T20:36:42 |

   Then the summary `verify: recipes pinned (base B2b_s0 af5d37fb9a620a16); reference set parity PASS; starts […]
   verified (pinned: 5/5); {'markers_and_rows_checked': 11, 'mode': 'real'}`. There is no `SMOKE:` line.
3. **`=== phase fit`.** For each member:
   - the start line again;
   - `[T64_seed1x] start: 6000 steps, batch 256, K_train 64 (iid), K_val 64, lr 0.001 -> 0.0001, selection last,
     EMA 0.999, wd 0, smooth 0, seed 1x, 3841 trainable parameters, device cuda:0`;
   - 24 validation lines;
   - `done: 6000 steps, skipped batches loss/grad 0/0, selected last @ step 6000` (0/0 expected; a skipped
     batch is recorded as a warning, and a frozen last window is a divergence);
   - `[T64_seed1x] registered (teacher_only, stage m3_teacher): val … (information only)`.
4. **`=== phase converge`.** One line per member, either `moved a.bc over 1000 steps (…) -> converged; member of
   record T64_seed1x` or `-> NOT converged; rerun T64_seed1x_x2 (12000 steps)`. A rerun line is followed by that
   12,000-step fit (48 validation lines) and its registration. There is no "(forced in the smoke mode)".
5. **`=== phase ensemble`.** `[T64_ens5] registered (teacher_only, stage m3_teacher): members [<the five members of
   record>]`.
6. **`=== phase report`.** The printed report has no "SMOKE" in its title, k 19205, and a scoring check whose
   largest difference is ≤ 1e-6. Then `wrote <out>/…/runs/m3_teacher/TEACHER_K64.md and teacher_k64.json`.
7. **The end.** `=== finished: ['verify', 'fit', 'converge', 'ensemble', 'report']`, `# exit status 0`, and `.exit` =
   0. There is no `HARD STOP`, `DIVERGED` or `Traceback` line. The guard log holds only the tolerated Parquet-reader
   import lines of this PID.

**Copy back** `<out>/shape-form-martin/results/machines/h200-g1056-97b197a7/`:
- **Tracked:**
  - `registry.jsonl`. It must be append-only: the old rows byte-identical, every new row of stage `m3_teacher` with
    `extra.cls` `teacher_only`.
  - `runs/m3_teacher/{TEACHER_K64.md,teacher_k64.json,teacher_decisions.json}`.
  - `runs/m3_teacher/T64_*/{done.json,init.json,fit_done.json}`, plus `init_rebuild*.json` and `diverged.json` where
    present.
  - `runs/m3_teacher/*/scores/*/val_nll.tag.json`.
- **By hand (git-ignored):** `runs/m3_teacher/T64_*/model.pt` (5 to 10 members plus `T64_ens5`) and
  `runs/m3_teacher/*/scores/*/val_nll.npy`. Both are needed by the PySR target export and to re-derive the report on
  the laptop.
- **Not needed:** `checkpoint.pt` and `fit.log`, as for Track B, whose tracked run records are `done.json`,
  `fit_done.json`, `init.json` and the tag sidecars.

Before the commit, run the usual host-detail check, and confirm that nothing outside the machine directory (and the
status note) is staged.

**Stop conditions:**
- **Exit 3 with a last line `HARD STOP (PLAN.md section 23, item 13) - …`.** This covers the pin, start hash or kind,
  live row, built weights, a marker or row of the other mode, the scoring check, the file-access guard, and a dirty
  clone at the end. Stop, do not re-issue, and wait for the user.
- **Exit 4 `STOPPED (resources)`.** Not a failed check. The same command may be re-issued later within the approved
  batch, and it resumes.
- **Exit 1 or a traceback.** An unexpected error: stop and report, and do not re-issue without a ruling.
- **A `DIVERGED … awaiting diagnosis` line.** The job continues by design, but the teacher is then incomplete (no
  `T64_ens5`). Stop after the job; there is no retraining without a Fable diagnosis.
- **Anything unexpected in the log:** "SMOKE", "!= pinned", "(pinned: n/5)" with n < 5, a start ref other than the
  five above, a convergence window other than 1000 steps, or a step count other than 6,000 or 12,000. Stop and
  report; most of these are hard stops in code anyway.
- **After the copy-back:** a new registry row of another stage, a changed old row, or a file outside
  `runs/m3_teacher/` and the registry. Stop and report.
