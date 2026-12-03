# K = 64 teacher runs `k64_ens5` (PLAN.md section 35, item 1) - status of 3 Dec 2026

**Built and smoke-tested in the H200 test copy; NOT RUN in the clone of record; no number of record exists.** Waiting
for the independent re-check, then for one job in the real clone (section 4). Everything here is class
`teacher_only`: these runs decide no registered Track B rule, never enter Track B promotion or finalist selection,
never enter the multiple-testing or winner's-curse accounting, and never appear in `LOCK.json` as Track B competitors.

## 1. What was built

| file | what |
|---|---|
| `scripts/run_teacher_k64.py` | the driver: phases `verify fit converge ensemble report` (no default; `fit` and `converge` are the only phases that train), `--list`, `--pin`, `--smoke` |
| `configs/m3_teacher/teacher_recipes.json` | the pin file: the base recipe `B2b_s0` / `B2b_s0_x2` with their Track B hashes, the ten teacher recipe hashes, the five start SHA-256 (written by `--pin` on the laptop from the committed H200 registry, the laptop registry and the files; checked before every job) |
| `tests/test_run_teacher_k64.py` | 15 unit tests, CPU only, every GPU entry stubbed |
| this file | |

Nothing existing changed: no `scripts/run_m2b_*.py`, `configs/m2b/*`, `tests/test_run_m2b_list.py`, `src/sfm/*`,
`common.py`. The driver imports `run_m2b_lib`, `run_m2b_list` (never configured: its `CTX` stays at stage `m2b_mlp`,
real mode; `fit_config` refuses to run if anything changed it) and `run_m2b_list_report.convergence_window`
read-only, and writes only under `<machine dir>/runs/m3_teacher/`.

**Recipe.** `T64_seed<k>` (k = 11..15) is `B2b_s0` exactly as `run_m2b_list.build_list()` builds it - its hash checked
against `configs/m2b/list_recipes.json` (`af5d37fb9a620a16`, rerun `6f5d7429b8701e1f`) - and the fit configuration is
the one `run_m2b_list.fit_config` produces from it, called unchanged, with only the run directory replaced. The
fields of `run_m2b_list.Spec` that differ from `B2b_s0` (the test prints the diff):

| field | B2b_s0 | T64_seed<k> | why |
|---|---|---|---|
| name, cls, notes | `B2b_s0`, primary, - | `T64_seed<k>`, **teacher_only**, "TEACHER-ONLY ..." | the labels |
| factory, kwargs | `field_mlp_std`, {} | `from_run`, {run: `<s2_seed<k>>`} | the start (the only change of the recipe) |
| seed | 0 | k | decided here: the member's own seed (below) |
| rung | B2b | T64 | a rung filter on "B2b" anywhere must never match a teacher row |
| comparator | B2a_s0 | none | with B2a_s0 the convergence rule would rerun a Track B comparator; a teacher run is compared with nothing |
| ema_row | true | false | no `<name>_ema` row (B3 is a Track B rung); the EMA stream is still trained, validated and saved (decay 0.999), and `B2b_s0_x2`, the member of record of B2b, has no EMA row either |

Equal to B2b's: steps 6000 (rerun 12000), cosine 1e-3 -> 1e-4, batch 256, K_train 64 (i.i.d., dedicated fold
generator), K_val 64 every 250 steps on the main and EMA stream, checkpoints every 250 steps, selection last, clip 5,
smooth 0, weight decay 0, train fraction 1, `deterministic=False`. The rerun `T64_seed<k>_x2` is
`run_m2b_list.x2_spec` of the teacher spec, kept in the class `teacher_only` (its diff against `B2b_s0_x2`: the same
fields without `ema_row`).

**Starts.** Located as the Track B code locates a stage-2 member (`run_m2b_lib.member`): `s2_seed11`, `s2_seed12` are
the laptop's records in the clone (`repo:m2b_mlp/s2_seed1x`), `s2_seed13..15` this machine's runs
(`out:machines/<id>/runs/m2b_mlp/s2_seed1x`). Before anything is unpickled the file's SHA-256 and kind (repo / out)
must equal the pinned ones (`0a1c0f02...`, `165123ad...`, `e83f06d8...`, `0eb39689...`, `20e7bdf8...`: the checkpoints
of the five rows on the H200 stream; for the two laptop records also of the laptop rows of 24 Nov 2026); then
`run_m2b_list.verify_sources` requires a row of `(m2b_mlp, s2_seed<k>)` on the live stream with that SHA-256 and the
same weights; after the build the model's weights must equal the file's. Any mismatch: hard stop, nothing trained.
The record (file, SHA-256, pinned match, row timestamp, weights) is in `init.json`, `model.pt`, `done.json`, the
registry row (`extra.start`) and the report.

**Seed.** k for `T64_seed<k>` and its rerun: the member's own seed, fixed by the spec, so deterministic. `train.fit`
seeds random / numpy / torch with it, the batch order with 1000 + k (so the permutation sequence of the `s2_seed<k>`
fine-tune is replayed - the generator convention of every fit, harmless: same data, other objective and start) and the
dedicated fold generator with 20000 + k (`s2_seed<k>` used the global generator). The training is not bit-reproducible
on CUDA (`deterministic=False`, as for B2b); every validation and registry score is.

**Convergence** (phase `converge`): the rule of B2b as `run_m2b_list.phase_converge` applies it - move = |val(last
evaluation) - val(last evaluation at least 1,000 steps earlier)|; converged iff the move is **below** 0.5e-4 (so a move
of exactly 0.5 reruns, as in the Track B code; the brief says "more than 0.5"); otherwise one rerun with doubled steps,
which is the member of record whatever its own move. The report prints both moves and the range in each window
(`convergence_window`). On the real H200 records the function reproduces the Track B decisions bit for bit (test).
*Why the rule is questionable for teacher runs (implemented as stated anyway):* in Track B it protects a comparison (a
primary and its comparator are rerun together); a teacher makes no comparison and needs five maps of one recipe. Per
member it can produce members of record with 6,000 and with 12,000 steps - an ensemble whose members differ by recipe,
not only by seed (B2b itself ended mixed: `B2b_s0_x2` 12,000, `B2b_s1` 6,000, and so does `k64_pair`); and validation
values then decide which network is a member. Mitigation measured before (`src/sfm/sr/STATUS.md` 17.1): the K = 64
recipe field was the same at 12,000 and at 6,000 steps (correlation 0.991). A uniform alternative (all five at the
step count of the slowest) would be the user's decision.

**Ensemble** (phase `ensemble`): supported by the existing code - the "ensemble" factory (`sfm.models.Ensemble`,
uniform weights, probability mean) over the five members of record, `model.pt` in the format of
`run_m2b_ensembles.py` (`meta.model` = the factory spec, `meta.members` = SHA-256 per member: the format
`scripts/sr_targets.py expand_members` reads), registered as `T64_ens5` (teacher_only), only when all five members of
record exist.

**Report** (`runs/m3_teacher/TEACHER_K64.md` and `teacher_k64.json`): the header "These numbers decide nothing. The
runs are teacher-only ...", per member the start and its SHA-256, the steps, the move and the range in its window, the
validation mean, Delta vs `mlp_std` and vs `B2b_s0_x2` (paired, `provenance.paired_delta`, 1e-4 nat), the reruns, the
members of record, the ensemble, the scoring check, the rule and the seed. It reads only markers and registry rows; the
JSON carries the issue time, the Markdown none.

**Launcher conventions** as in `run_m2b_list.py`: `run_m2b_lib.start` (CUDA, TF32 off, 10 GB / 4 threads caps,
file-access guard, clean clone in pristine mode), one fit at a time under the GPU lock, the guard log checked after
every phase, `run_m2b_lib.finish` (dirty clone = exit 3); hard stops (exit 3, last line `HARD STOP (PLAN.md section
23, item 13) - ...`) for a failed pin, reference (start SHA-256, live row, built weights, a marker of the other mode, a
checkpoint of another recipe or machine), scoring (fit vs registry to 1e-6) or file-access check; exit 4 for too
little GPU memory (resumable). A run whose last validation mean is not finite, frozen or a blow-up (the Track B
definition) is recorded as `diverged - awaiting diagnosis`; the job continues and the ensemble is then not built.
Stops go to the stage's own `teacher_decisions.json`, never to Track B's `list_decisions.json`. Idempotent: finished
runs are recognised by `done.json` (class, stage, recipe hash, smoke flag checked); interrupted fits resume.

**Smoke mode** (`--smoke` with `SFM_TEACHER_SMOKE=1`; test roots only): fits, evaluation interval and window divided
by 100 (the Track B smoke rule), the same stage name `m3_teacher` (the acceptance asks for it), every record marked
`smoke`; a real job refuses a smoke marker or row in its root and vice versa (`check_mode`, `check_marker`). A start
that is not the pinned file is recorded instead of stopping (the live-row check stays a hard stop); the rerun of
`T64_seed11` is forced so that the rerun path always runs; Delta vs `B2b_s0_x2` uses the Track B smoke stage.

## 2. Stage isolation: who reads what

- **Registry, paths, delta function accept a new stage unchanged:** the stage is data (`registry._check_name`, the
  regex `^[A-Za-z0-9][A-Za-z0-9_.+-]*$`); rows are keyed by (stage, name, stream); arrays go to
  `provenance.run_scores_dir(results, stage, name, ...)` = `runs/m3_teacher/<name>/scores/<points id>/`;
  `provenance.paired_delta` takes two tagged arrays and has no stage at all. Shown by the smoke (section 3) and a test.
- **Track B reads only its own stage** (`git grep` of every whole-registry or directory read): `run_m2b_list.py` and
  `run_m2b_list_report.py` read rows only through `registry.registered_row(<own stage or m2b_mlp>, <name>)` for names
  of `build_list()`, the reruns, the companions and the batch-1 names; `run_m2b_ensembles._live_rows` and
  `run_m2b_report.main` read the whole registry but keep `r["stage"] == "m2b_mlp"`; `run_m2b_lib.verify_init` reads
  the laptop registry by stage and name; the only directory listing is `init_rebuild*.json` inside a run's own folder.
  A test writes teacher rows (one named `B2b_s0` on purpose) next to a Track B row: Track B sees only its own row.
  Nothing in Track B reads across stages; no guard is needed there.
- **Library functions that could read across stages** (no change made): `registry.select_1se(stage=None, names=None)`
  and `registry.table()` / `registry.latest()` without a stage take every stage. No campaign code calls them that way
  today (only the tests of the registry). **Proposed guard** for the code still to be written (E8: `final_test.py`,
  the `LOCK.json` writer, any Holm / winner's-curse set): select by stage `m2b_mlp` or by explicit names, and refuse
  mechanically any row of stage `m3_teacher` or with `extra.cls == "teacher_only"` (as D7 tags `B2b_s1` as
  `non_finalist_replicate`); optionally `select_1se` could refuse a call with neither stage nor names (a library
  change: for the user / the owner of `sfm.registry`). Note: another worker's uncommitted M2C edit of
  `sfm.registry` (in the working tree on 3 Dec, not reviewed) adds `CONDITIONED_STAGES` with refusals in
  `select_1se`, `table`, `registered_row` and `row_array`; a set of teacher-only stages could be refused by the same
  mechanism.

## 3. Evidence

**Unit tests, laptop** (CPU only: `CUDA_VISIBLE_DEVICES=""`, `systemd-run --user --scope -p MemoryMax=4G -p
MemorySwapMax=0`, 4 threads, `pytest -p no:cacheprovider --basetemp=<session scratch>`): `tests/test_run_teacher_k64.py`
**15 passed**. What they show: the five specs and their reruns equal `B2b_s0` / `B2b_s0_x2` in every field but those of
section 1 and the fit configurations equal `run_m2b_list.fit_config(B2b_s0)` but for name, seed and directory (the
diff is printed); `B2b_s0` and `B2b_s1` are one recipe; both pin files are current and a changed recipe, start or
class pin is a hard stop; a wrong start file (wrong SHA-256, right bytes in the wrong place, no live row) is refused
before anything is unpickled (`torch.load` and the factory are stubbed to fail), also in the smoke mode for the
live-row check; the built weights must be the start's; on the copied-back H200 records (machine identity patched in,
read-only) the five starts resolve to `repo:m2b_mlp/s2_seed11`, `repo:m2b_mlp/s2_seed12`,
`out:machines/h200-g1056-97b197a7/runs/m2b_mlp/s2_seed13..15` and verify against the real H200 rows, and the pin file
is reproduced exactly; no phase runs without being named (`_main([])` = exit 2 with `run_m2b_lib.start` stubbed to
fail; `run_plan` calls only the named phases; only `fit` / `converge` reach `run_one`, only `run_one` reaches
`train.fit`); `--list` trains nothing; the stage is data for the registry, the per-run paths and the delta function,
and Track B code does not see teacher rows (one deliberately named `B2b_s0`) while it sees its own; the convergence
function reproduces the H200 Track B decisions bit for bit (moves, windows, ranges of `list_decisions.json` /
`list_results.json`), the boundary 0.5 reruns, a missing value reruns, the smoke window and forced rerun; members of
record take the rerun where the rule asks for it and the ensemble is not built while one is missing; a diverged run is
recorded ("diverged - awaiting diagnosis") and never registered or refitted; a finished run is registered under
`m3_teacher` with class, rung, note and smoke flag in the registry meta, `init.json`, `done.json` and the `model.pt`
meta, and is not refitted; markers of the other mode or another recipe / class / stage are hard stops; a hard stop
ends with exit 3 and the HARD STOP line, recorded in the stage's own decisions file and not in Track B's; the report
header and idempotence. Every GPU entry is stubbed; outputs go to pytest's temporary folder (pristine mode); the
registry, the test-access log, the pin files and the listings under `results/` are checked unchanged.

**Smoke in the H200 test copy** (slot `tb`, fresh root `tk1`, the laptop working tree synced; machine
`h200-g1056-97b197a7`, file-access guard active, 10 GB / 4 threads; never the real clone or output root):

| step (job) | result |
|---|---|
| `rescore_registered.py --names s2_seed11 s2_seed12` | PASS: the two laptop records registered on the root's stream |
| fixture (code below; test root only) | stand-ins of `s2_seed13..15`: the weights of the laptop records `s1_seed13..15`, saved as `runs/m2b_mlp/s2_seed1x/model.pt` of the root and registered there with the note "SMOKE STAND-IN" |
| `SFM_M2B_SMOKE=1 run_m2b_list.py --smoke` (all default phases) | exit 0, about 2 min |
| `run_m2b_list.py --smoke report` (**before**) | exit 0; `LIST_RESULTS.md` 23,239 bytes, SHA-256 `ad8a1e8aae961bf5...`; registry 58 rows (`m2b_smoke` 53, `m2b_mlp` 5) |
| `SFM_TEACHER_SMOKE=1 run_teacher_k64.py --smoke verify fit converge ensemble report` (issue 1) | **exit 0 in 20 s.** verify: `s2_seed11` / `s2_seed12` = pinned and = their live rows; `s2_seed13..15` (out:) stand-ins, recorded, live rows verified. Five 60-step fits registered under `m3_teacher`. converge: `T64_seed11` 1.59 (rerun forced in the smoke), `T64_seed12` 0.83 -> NOT converged -> `T64_seed12_x2`, `T64_seed13` 0.40, `T64_seed14` 0.14, `T64_seed15` 0.14 -> converged; members of record `T64_seed11_x2, T64_seed12_x2, T64_seed13, T64_seed14, T64_seed15`; `T64_ens5` registered (k 19,205); report written; scoring check over 7 fits, largest difference 0.0. Registry +8 rows, all stage `m3_teacher`, `extra.cls` = teacher_only, rung T64, smoke true, note "TEACHER-ONLY ..."; arrays at `runs/m3_teacher/<name>/scores/g1056-s12345-b128-iid-val731a1997/val_nll.npy` |
| the same command, issues 2, 3, 4 | exit 0 each, nothing fitted or registered ("finished already: not fitted again" for the seven fits, "not built again" for the ensemble); registry SHA-256 `98b918f7...` after issues 1 to 4; `TEACHER_K64.md` byte-identical in issues 2, 3, 4 (6,041 bytes, SHA-256 `db56b82ec5738a46...`), `teacher_k64.json` differs only in `created_utc` (287 leaves). Issue 1 ran before a text fix of the report (the window was printed as "1,000 steps" also in the smoke): its Markdown differs from issue 2 in exactly those 3 lines, its JSON in that text and the added key `convergence_window_steps` |
| `run_m2b_list.py --smoke report` (**after**) | exit 0; `LIST_RESULTS.md` **byte-identical** (SHA-256 `ad8a1e8aae961bf5...`), `list_results.json` identical apart from `created_utc` (3,626 leaves) - while the registry grew to 66 rows (+8 `m3_teacher`) |
| `run_teacher_k64.py` (no phase, real mode) | exit 2, "no phase named: nothing is run (there is no default)" |
| `run_teacher_k64.py verify` (real mode; deliberate negative test) | exit 3: `s2_seed11`, `s2_seed12` = pinned, then `HARD STOP ... T64_seed13: start s2_seed13 (out:...) has SHA-256 6fd8f49d6221b5d3... (out), the pinned start is e83f06d8ca1008b7... (out); nothing loaded, nothing trained` |
| `run_teacher_k64.py report` (real mode; deliberate negative test) | exit 3: `HARD STOP ... T64_seed11: a smoke done.json in a real job; smoke runs and runs of record never share an output root` (both stops recorded in the root's `teacher_decisions.json`, the only change of that file in issue 4) |
| `--smoke --list` | exit 0: ten specs, starts on this machine, pinned SHA-256, statuses |
| `pytest tests/test_run_teacher_k64.py` | 14 passed, 1 skipped (the H200-records test: the start files are git-ignored, not in the test copy); the warnings are pytest failing to clean other tests' old folders in the shared temporary directory |
| final files synced once more (driver SHA-256 `6747f89b...`, test `b38010f5...`, pin file `5bfe97f1...`) | tests 14 passed, 1 skipped; `--smoke --list` exit 0; issue 5 of the same command: nothing fitted, `TEACHER_K64.md` byte-identical to issues 2-4 (`db56b82ec5738a46...`), JSON only `created_utc`, registry unchanged (`98b918f7...`) |

The Track B smoke, issues 1 to 3 and both Track B reports ran on the committed library of `cfbf145` (plus other
workers' uncommitted PySR files and a new, unused `src/sfm/conditioned.py`). Another worker's uncommitted M2C edits of
`src/sfm/registry.py`, `train.py`, `provenance.py` (additive; theta-blind paths unchanged by design) were in the tree
for the last laptop test runs, the test-copy tests and issues 4 and 5 - same results, same report bytes. On a re-issue the job
ends within the launcher's 3-second grace period, so `launch.sh` prints "FAILED: job ... ended within 3 s (exit status
0)": read the `.exit` file (0).

The smoke fixture (passed as `python -B -c` through the helper; kept in the session scratch folder, never in a real
root; a reviewer reproducing the smoke runs it after the re-score):

```python
import sys; sys.path.insert(0, "shape-form-martin/scripts")
import run_m2b_lib as lib
from sfm import models, paths, registry, train
assert paths.pristine_mode() and "sfm_dev_out" in str(paths.OUT_ROOT), "smoke fixture: test output roots only"
batch = lib.start("smoke fixture of run_teacher_k64: stand-ins of s2_seed13..15 (test root only)")
def job():
    val = registry.load_validation()
    for s in (13, 14, 15):
        n, d = f"s2_seed{s}", lib.OUT / f"s2_seed{s}"
        if (d / "model.pt").exists(): continue
        paths.check_output_path(d); d.mkdir(parents=True, exist_ok=True)
        m = models.build("from_run", models.BuildContext(device=train.C.DEVICE, results_dir=paths.REPO_RESULTS),
                         run=f"m2b_mlp/s1_seed{s}").eval()
        train.atomic_save({"state": {k: v.detach().clone() for k, v in m.state_dict().items()},
                           "meta": {"model": {"factory": "from_run", "kwargs": {"run": f"m2b_mlp/s1_seed{s}"}},
                                    "smoke_stand_in": True}, "machine_tag": lib.MACHINE.to_dict()}, d / "model.pt")
        registry.evaluate(m, n, "m2b_mlp", val, meta={"checkpoint": str(d / "model.pt"), "seed": s,
                          "notes": f"SMOKE STAND-IN (test root only): the weights of the laptop record s1_seed{s}"})
lib.run_on_gpu("smoke fixture stand-ins s2_seed13..15", job)
lib.finish(batch)
```

## 4. The real job (clone of record; NOT run by this worker)

Preconditions: the clean clone pulled at a commit that contains `scripts/run_teacher_k64.py` **and**
`configs/m3_teacher/teacher_recipes.json` (the driver refuses to start without the pin file); batch 1's
`s2_seed13..15` runs and the re-score rows of `s2_seed11` / `s2_seed12` on the live stream (present since 25 Nov);
the reference set (present). One job, nothing else running:

```
cd <repo>
export SFM_OUT_ROOT=<area>/sfm_out SFM_USER_CACHE=<area>/sfm_cache
shape-form-martin/scripts/launch.sh teacher_k64 .venv/bin/python -B shape-form-martin/scripts/run_teacher_k64.py verify fit converge ensemble report
# stop only with: shape-form-martin/scripts/stop_job.sh <pid file>; resume: the same command again
```

**Expected duration: about 6 minutes, up to about 14 minutes.** Start-up and data about 0.5-1 min; five 6,000-step
K = 64 fits at about 51 s each (`B2b_s0`: 51 s, 24 evaluations on two streams included) = 4.3 min; 0 to 5
convergence reruns at about 100 s each (`B2b_s0_x2`: 100 s); the ensemble's registration a few seconds; the report
seconds. (B2b needed the rerun on seed 0 and not on seed 1.)

**Read in the log:** the start line (machine `h200-g1056-97b197a7`, caps 10 GB / 4 threads, the commit, `clean`,
outputs under `<out>`, file-access guard ACTIVE); `=== phase verify` and the line `verify: recipes pinned (base B2b_s0
af5d37fb9a620a16); reference set parity PASS; starts ['repo:m2b_mlp/s2_seed11', 'repo:m2b_mlp/s2_seed12',
'out:machines/h200-g1056-97b197a7/runs/m2b_mlp/s2_seed13', ...] verified (pinned: 5/5); {..., 'mode': 'real'}`;
under `=== phase fit` per member `[T64_seed1x] start s2_seed1x: <ref>, file SHA-256 <16 hex>... = pinned, = checkpoint
of the live row <time>`, the fit's start line (`6000 steps, batch 256, K_train 64 (iid), K_val 64, lr 0.001 -> 0.0001,
selection last, EMA 0.999 ... seed 1x`), its 24 validation lines and `[T64_seed1x] registered (teacher_only, stage
m3_teacher): val ...`; under `=== phase converge` one line per member, `moved <a> over 1000 steps (<range>) ->
converged` or `-> NOT converged; rerun T64_seed1x_x2 (12000 steps)` followed by that fit; under `=== phase ensemble`
`[T64_ens5] registered (teacher_only, stage m3_teacher): members [...]`; `=== phase report`, the printed report and
`wrote <out>/.../runs/m3_teacher/TEACHER_K64.md and teacher_k64.json`; `=== finished: ['verify', 'fit', 'converge',
'ensemble', 'report']`; `.exit` = 0; the guard log holds only Parquet-reader import lines of this process. A
`DIVERGED` line: read that run's `diverged.json` ("awaiting diagnosis"; the job continues, the ensemble is then not
built). `.exit` 3 with a last line `HARD STOP ...`: a failed check, wait for the user; 4: not enough GPU memory,
re-issue later. The same command again fits nothing and rewrites the report identically.

**Copy back** `<area>/sfm_out/shape-form-martin/results/machines/h200-g1056-97b197a7/` as for the Track B list:
tracked - `registry.jsonl` (the new rows of stage `m3_teacher`), `runs/m3_teacher/{teacher_decisions.json,
teacher_k64.json,TEACHER_K64.md}`, `runs/m3_teacher/T64_*/{done.json,init.json,init_rebuild*.json,fit_done.json,
diverged.json}` where present, every `runs/m3_teacher/**/*.tag.json`; by hand (git-ignored) - `runs/m3_teacher/T64_*/model.pt` and the
per-event arrays `runs/m3_teacher/T64_*/scores/*/val_nll.npy`; not needed - `checkpoint.pt`, `fit.log`. Before the
commit the usual host-detail check.

**Afterwards (not this worker's files):** the preset `k64_ens5` in `src/sfm/sr/targets.py` names the five members of
record as `m3_teacher/<name>` (listed under "Members of record" in `TEACHER_K64.md`; a member is `T64_seed<k>` or,
where the rule asked for it, `T64_seed<k>_x2`) - or the single run `m3_teacher/T64_ens5`, which
`sr_targets.expand_members` expands into its members with the SHA-256 the ensemble recorded.

## 5. Interpretations made here, and what is not verified

- *Fields beyond "name, stage, class, notes, start"*: seed, rung, comparator and ema_row also differ (section 1, with
  the reason for each); every training field is B2b's, and the fit configuration differs from B2b_s0's only in name,
  seed and directory.
- *Seed*: the member's own (k). *Base*: `B2b_s0` (B2b_s1 has the same recipe; it differs only in seed, comparator and
  replicate link - checked by a test).
- *Convergence boundary*: the code's (a move of exactly 0.5 reruns); the divergence check has no comparator mean as a
  blow-up reference (the run's own history only), since a teacher run has no comparator.
- *Smoke under the real stage name* in a test root (the acceptance asks for stage `m3_teacher`), with the
  smoke/real marker and row checks; the H200-trained starts were stand-ins created by a fixture in the test root
  (section 3), so the smoke's pinned-hash comparison could only match for `s2_seed11` / `s2_seed12`; the pinned
  match of all five real starts is shown on the laptop against the copied-back H200 records (test).
- *Not verified*: the real fits (their convergence, their numbers); the ensemble and the report on real numbers; the
  PySR target export on these runs.
