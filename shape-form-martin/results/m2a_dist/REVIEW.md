# Track A (M2A) driver - independent review of commit `c4f39fd`

Reviewer: independent session (mathematics, statistics, verification). Date: 25 Nov 2026.
Subject: `scripts/run_m2a.py`, `scripts/run_m2a_lib.py`, `scripts/run_m2a_report.py`, `src/sfm/models/paramnet.py`,
`src/sfm/models/dist_factory.py` and their tests, as committed in `c4f39fd`, judged against the base modules as
settled in commit `0c38b32` (the five Track A files and their three test files are byte-identical in both commits;
`HEAD` at the end of the review is `7fdf96c`; since `0c38b32` only one test file of the base modules and two
documents changed).
Units below: 1e-4 nat per event, mean ± paired SE, unless a unit is written. `<scratch>` is the reviewer's scratch
directory (reproducers and logs; not part of the repository).

**STATUS OF THIS FILE: complete (25 Nov 2026). All tests of section 4 have finished.**
**Addendum: section 7, re-check of commit `ee462fc` (the fixes for B1-B5 and C2) - GO for starting the real run at
`ee462fc`.** Sections 0 to 6 are as written for `c4f39fd` and were not changed by the addendum.
**Second addendum: section 8, re-review of commit `a05c86e` (A2c control, scale floor, divergence handling) - GO
for `warmstart-check warmstart-rerun a2c report` after the present job has ended.**
**Third addendum (26 Nov 2026): section 9, re-check of commit `aab7aba` - the six fixes are closed; section 10,
review of Stage 2 as coded - the runs are as registered, Stage 2 is not ready to run, requirements R1 to R9;
section 11, the specification of A11p, written before any Stage-2 result exists.**
**Fourth addendum (26 Nov 2026): section 12, check of the short-event diagnostic (`2c3c8db`) - no physical bug
specific to the halo; Stage 2 can proceed with the finding recorded for Gate 1.**
**Fifth addendum (28 Nov 2026): section 13, final re-check of the Stage-2 code (`70677c6`) - GO for step 1 and for
`stage2`; the comparison of step 2 will stop as written (B13-1) and needs one of two remedies first.**
**Sixth addendum (28 Nov 2026): section 14, re-check of `5a61c1f` - GO for the sequence on the machine of record;
the approval text is in 14.4.**

## 0. Files reviewed (SHA-256 of the content in commit `c4f39fd`)

| File | SHA-256 |
|---|---|
| `scripts/run_m2a.py` | `98f13ee96882f71486a274282d571a5601b32997db4fff9dd4dd46c9ca26c6e0` |
| `scripts/run_m2a_lib.py` | `18b211cee78276e9eaa0fafef18849b0138ebef6507f14c451ca3e2209c00ab5` |
| `scripts/run_m2a_report.py` | `086d7f6955779ca040f6a83be29598269164a24b78d301614be9920bab09b113` |
| `src/sfm/models/paramnet.py` | `9f9a14d33c39ce29d76fb126f233b6ccd7e7c0e56842cbd8562d2bc903595a62` |
| `src/sfm/models/dist_factory.py` | `ddc5a7ddbaa28265cb0fb3aba814607047208f19238e217458b648516c1ab728` |
| `tests/test_dist_factory.py` | `ed214b470293859fadd959ceec64c72b6d4fa8a342492d7af0e56880b7d3fbfb` |
| `tests/test_models.py` | `1693096df8cd9afa7f97cfc4a7635868dd9928d1444c524b9ae1883e8542a0e2` |
| `tests/test_run_m2a.py` | `932fdaa3aff7a80eb5be0b442cc5369a2134a712613643ea597e25ff95f731ec` |
| `results/m2a_dist/STATUS.md` (the worker's account) | `42b8a3fa48c8fd9c4c4d53f466ac07fe2a3d676893e534ab6d4a300d9930482c` |

Guardrail files, before and after the review: `common.py` `ece3c67f...ebb3` (no diff against `HEAD`; last changed
in the Milestone 0 commit), `results/registry.jsonl` `017edeba...81de`, `results/test_access.log` `effa9734...0c60`
(the value of PLAN 13, A6 revised point 9). No test array, test cache or `*.csv` file was opened; `load_sets` was
called with `("train", "val")` or `("val",)` only. No real Track A fit was run. In the clone the review wrote this
file only (and touched the git-ignored `cache/gpu.lock`).

## 1. Verdict

**PASS WITH REQUIRED FIXES. No finding of class (A): nothing has to change before the run starts.** What the
driver fits and registers is the pre-registered list and its rules. Six findings of class (B) concern the report,
the reading of the table and Stage 2; they change no fit and no registry row and can be made while the fits run,
but before the Stage-1 table is read (B1 to B4, B6) or before Stage 2 (B5). One robustness weakness (C1) is
recommended before the start if that does not delay it: without it the run is still correct, it can only stop
early and wait for a person.

Conditions of the start, unchanged from STATUS section 4: batch 1 has passed on the H200 (reference set with its
parity record); the command is issued through the launcher; no `--smoke`, no opt-out variable.

Limits of this verdict: no real-length fit exists anywhere, and nothing ran on the H200 (section 4, last two
lists). The review looked for what would make the run's results unusable, biased or other than pre-registered; it
does not predict that every one of up to 86 fits runs through.

## 2. Findings

### (A) To be fixed before the real run starts

None. The run list, the model structures and constant counts, the training configuration, the seeds, the starting
points, the conditions of the conditional runs and the pairing are the pre-registered ones (section 5); the stops
(parity, drift) are enforced in real mode; Stage 2 is not in the default list.

### (B) To be fixed before the Stage-1 table is read, or before Stage 2 (none changes a fit or a registry row)

**B1. The report applies the rules to the non-converged original of a primary even when its rerun exists.**
- *Evidence.* `run_m2a_report.py:240-248`: `c` holds `<rung>_s<seed>` against `A2s_s<seed>`; the reruns go to
  `reruns_x2` and are only printed (`:337-340`). `replication`, `equal_both`, the "cleaner" flags and
  `kept_and_replicated` (`:262-270`) - the input of Stage 2 - are computed from `c` alone. Seen by execution: the
  rerun path was not taken in any smoke run; forced once in this review (section 4), the report printed the rerun
  as an extra row and left every rule column on the original.
- *Why.* AUDIT 4.0: "A non-converged primary is rerun once with doubled steps together with its comparator;
  nothing else changes." The rerun pair is the measurement of that seed; the table would otherwise show "kept"
  from a fit the rule has just declared unfinished, or miss a rung that passes only when converged.
- *Fix.* For each seed use the pair (`_x2`, `A2s_..._x2`) when it exists, mark the row "rerun", and compute
  replication, equal NLL and `kept_and_replicated` from the pairs so chosen (seeds may then mix an original and a
  rerun: each is paired with its own comparator, which is what the rule needs). Keep the original as a labelled
  extra row.

**B2. The initialisation record that AUDIT 4.1 asks for is stored but not shown, and a degraded network warm
start would not be visible in the table.**
- *Evidence.* AUDIT 4.1, column "Initialisation": A4 "log `kl_map`", A7 "exactly A2s at (c, k) = (2, 1)", A8
  "exactly A2s at b = 1". `kl_map` is written to `init.json`, `done.json` and the row (`run_m2a_lib.py:455-459`),
  but `run_m2a_report.py` prints none of it. For the net runs the fit report of `fit_to` (`rms_max`, constant and
  near-floor columns, L-BFGS stop) is stored in `init.json` only.
- *Why.* (i) "Exactly A2s" is a claim the table should carry (smoke: `kl_map` of A7, A7s, A8 between -1e-8 and
  +2e-8, i.e. zero up to rounding; A9 at `logit_dh` = -5: 2.3e-4). (ii) The warm start of a net run can fail
  without any error - see the ruling on `fit_to` in section 3: one target column of small but non-zero spread
  leaves **all** columns at 14-17 % of their spread instead of 0.04 %. The comparison "net version - A2n" would
  then start from a damaged copy and nobody reading the table could tell. The reference value of a healthy warm
  start is `kl_map` = 5.5e-6 nat (control A1 with the pre-registered call, built on the CPU in this review). The
  smoke runs say nothing here: their shortened warm start (40 Adam steps, no L-BFGS) gives 0.06-0.09 nat.
- *Fix.* An "Initialisation" table in `RESULTS.md`: for every run `kl_map` and its reference; for net runs also
  `rms_max` with its column, the columns whose relative spread sd / max(1, |mean|) is below 1e-2, and whether
  L-BFGS stopped. Flag a net run whose `kl_map` exceeds 1e-4 nat (one unit of the tables; fixed here, before any
  net run exists) as "warm start degraded - net column not interpretable for this run". Everything needed is in
  the stored files; the relative spreads can be recomputed from the fitted polynomial run.

**B3. Two flagged readings decide columns of the table; the alternative should be printed beside the literal
one, so that the user's choice needs no recomputation.**
- Replication (`run_m2a_report.py:100-116`): print, next to "replicated", whether the two-seed mean is also
  <= -2 of its paired SE (the numbers are already in `two_seed_mean`).
- G-region (`run_m2a_report.py:190-211`): print the flagged share of the hit-term total beside the flagged share
  of the total gain. With the total gain in the denominator a gain in the normalisation term - the signature of
  mass moved beyond `z_b` - *lowers* the flagged share. Example: hit term flagged -3, inner -1, normalisation -6
  gives 30 % of the total (pass) and 75 % of the hit term (fail).
- Rulings on both: section 3.

**B4. The limitations of the two computed templates must be stated with the A3c / A3x results.** Text and
measured numbers: section 3, Q1 and Q2. `RESULTS.md` should print them from `templates.json` (it already holds
`fb_vs_stored_abar` and `cells_above_1`; add the count above 1.01, the lowest depth at which that happens and the
smallest denominator).

**B5. Stage 2 is not covered by this review and is weakly interlocked.**
- `phase_stage2` (`run_m2a.py:644-655`) is refused only while `results.json` does not exist, and the default run
  writes that file itself: after the default run nothing but the operator stands between the table and A11
  (shown by execution, section 4).
- A11p is not implemented; the content of A11 depends on the replication reading (B3) and on B1.
- *Fix before Stage 2 is started:* require a hand-written approval file that names the SHA-256 of the
  `results.json` the user saw; refuse if the file is absent or the hash differs; review `stage2_specs` and the
  missing A11p then.

**B6. (Statistics; a property of the pre-registered design, not a defect of the code.) Every rung that starts at
the fitted A2s carries a common "continued training" term, and the list has no control for it.**
- *Evidence.* By the list, a rung is A2s (4000 steps) continued for 4000 more steps with a new optimiser state and
  a new learning-rate cycle, and is compared with the A2s it started from. The convergence rule looks at the rung,
  not at A2s, and a small movement at the end of a cosine cycle (rate lr/15) does not show that a second cycle
  would find nothing. In the smoke runs the six rungs that start exactly at A2s and add one to three constants
  all sit at the same offset from A2s: A7 +0.55, A7s +0.50, A8 +0.50, A8c +0.52, A78 +0.52, A12 +0.43 (each
  ± 0.24), while their mutual paired differences are -0.07 ... +0.04 (± 0.05). Six different families with one
  offset: the offset belongs to what they share, the continuation (here 40 smoke steps with a fresh optimiser),
  not to the family. Its sign and size in the real run are not known; after 4000 steps it may well be a gain.
- *Why.* The keep rule (Δ <= -3 and <= -2 SE against A2s) is pre-registered and stays. But a "kept" of size 3 to 5
  cannot be attributed to the family unless the continuation term is known to be small.
- *What to do.* (i) Reading aid, no new run: differences **between** rungs that share the start (for example
  A78 - A7, paired) are free of the common term; the least favourable of the rungs that start exactly at A2s
  (A7, A7s, A8, A8c, A78, A12) bounds it from one side. The report should print the convergence movement of
  A2s_s0 / A2s_s1 beside the primaries table (it is already in the convergence table). (ii) **[confirm]** a
  control "A2c" = A2s continued unchanged (start = A2s of the same seed, T_A, seeds 0 and 1; two fits). It is not
  in the pre-registered list, selects nothing and can be added at any time after A2s exists - also after Stage 1.
  The run may start without it.

### (C) Not blocking

- **C1. A non-finite evaluation stops the track, and a restart stops again at the same run (recommended before
  the start).** `sfm/registry.py:679-680` raises `FloatingPointError` when any per-event value is not finite;
  `run_m2a_lib.py:471-478` does not handle it. `sfm/train.py:544-551` skips batches with a non-finite loss, so a
  fit that leaves the finite region ends frozen there, writes `model.pt` and `fit_done.json`, and fails only at
  registration; on a restart `train.fit` returns the finished fit and the evaluation raises again. Shown by
  injection (section 4). No run is skipped silently and no number is wrong; the run waits for a person.
  Handling proposed here, to be fixed now so that such a stop is not followed by an improvised decision: *a
  learning-rate pilot without finite scores loses* (**[within]**: the rule "the lowest last-iterate validation
  mean wins" already says so); *an exploratory rung or a net version without finite scores is recorded as "FAILED:
  non-finite validation NLL", gets no second seed, and the list continues* (**[confirm]**: the list has no rule
  for it; until confirmed the stop stands); *for a base, control or primary run the stop stands and the user
  decides*. Implementation: catch the exception for the classes `pilot`, `exploratory`, `primary-net`; write
  `failed.json` (reason, fit summary with the skip counters) instead of `done.json`; decide P-lr among the pilots
  that have a registry row and stop if a class has none; print the failures in the report. In the smoke pilot at
  the largest rate (0.03) the validation mean stayed within 25 of the start and no batch was skipped, so the case
  is not expected - which is why this is not class (A).
- **C2. A failure in the guards phase leaves the run without a table.** `guards` precedes `report` in the default
  list; the report needs no GPU. Put a `report` before `guards` as well (order `... stage1x report guards report`).
  The guards phase re-evaluates every target and accepts only a bit-identical K = 64 array; where evaluations are
  not reproducible bit for bit it stops at the first target (laptop: identical; the H200 is checked by batch 1).
- **C3. The drift rule is checked after seven fits.** `phase_plr` trains A2s_s0 and the three net pilots before
  `phase_stage0` trains A0 and applies the drift rule. Nothing is wrong with the numbers; moving A0 (seeds 0, 1)
  and the drift rule to the point where `lr_poly` is frozen would stop a broken harness four fits earlier (about
  10 minutes at laptop speed).
- **C4. Phases started by name do not re-check the recorded stops.** `plr` checks the parity record; `stage1p`,
  `stage1x`, `guards` check neither `parity.passed` nor `A0_drift.stop`. In the default sequence the stops are
  exceptions and nothing runs after them; the check matters only for a hand-issued phase list.
- **C5. Templates.** (i) `phase_templates` skips when the files exist, without comparing `templates.json` with the
  code (`nsub`, `nphi`, definition); after any change of the template code an old directory would be used
  silently. (ii) The detector-halo tables of A9 / A9r / A9n are non-persistent buffers
  (`families/halo_det.py:158-162`) rebuilt from `train_theta.npy`, so they are **not** covered by `model.pt` or
  `weights_sha256` (the acceptance template is: `logA` is a persistent buffer). Record `train_theta_sha256` in
  `init.json` of those runs and verify it when the file is loaded.
- **C6. `ParamNet.fit_to`.** A scale floor for columns of small relative spread (section 3) - a change of the
  warm-start procedure, to be decided with the user, not now. Docstring: explicit `(G, P)` weights are described
  as "used as given", but `paramnet.py:242` normalises every column to sum 1, which removes the relative scale
  between columns (not used by Track A).
- **C7. Absolute paths in logs.** `sfm/train.py:452, 491, 619` print `model_path` / `ck_path` unscrubbed into
  `fit.log` and the job log, and `sfm.gpulock` prints the path of the lock file into the job log (both seen in
  the review's smoke logs). These files are git-ignored; they must stay uncommitted or the lines get
  `paths.portable` (base modules; for `train.py` the worker's proposal in STATUS section 7).
- **C8.** `run_m2a_lib.gpu_seconds_total` parses every line of `gpu_time.jsonl` on every phase start; a truncated
  last line would block every restart. Skip unparsable lines (the number is information only).
- **C9.** The guard row of a run (`run_m2a.py:565-570`) is the "latest row" of that name and lacks the `sources`,
  `rung`, `comparator` and `kl_map` entries of the first row; anything that reads provenance from the latest row
  must go to `done.json`. Copy the first row's `extra` into the guard row.
- **C10. STATUS.md.** Stop a job with `scripts/stop_job.sh <pid file>` (base commit `0c38b32`), not a bare `kill`.
  The start-up failures now also include `UnguardedStart`, `ReferenceSetNotLicensed` and `ReferenceSetDisputed`.
  "Q2: 56 cells" is the count above 1.1; above 1 there are 906 cells, above 1.01 there are 79.
- **C11.** On the capped device a job is refused when less than 14 GB is free, and the process exits
  (`run_m2a_lib.py:255-257`). On a GPU that another user fills at times this ends the unattended run at an
  arbitrary rung; a bounded number of retries (for example three, ten minutes apart, lock released in between)
  would not conflict with "do not wait for an empty GPU". The GPU lock itself is taken without a timeout: a
  campaign job that never releases it makes Track A wait, with the holder named in the log.
- **C12.** `RESULTS.md`: label primaries and exploratory rungs in the "kept and replicated" line; add one sentence
  on multiplicity (six pre-registered comparisons; every other row exploratory and not a test). The replication
  rule is applied in seed order (keep on seed 0, replication by seed 1); a primary that passes keep on seed 1 only
  is "not kept" - the table shows both keep flags, a footnote should say so.
- **C13.** Cosmetic: the listing shows `A2e_s<seed>` as comparator of the `A2s_s<seed>_x2` rows. `--list` reads
  the device properties when the module is imported (it allocates nothing and writes nothing).

## 3. Rulings

Each ruling is marked **[within]** = within the pre-registration (the most literal reading, or a numerical detail
the text leaves open), or **[confirm]** = needs the user's confirmation. For every [confirm] it is said whether the
run may start without it and what would have to be redone. **No ruling requires the user before the start.**

### Q1 - front-face bin of the computed templates **[within]: runs as registered, limitation stated**

The ported `acceptances` is a faithful copy of `results/m1_audit/checks/c_side.py::acceptances`, the code AUDIT 4.1
names ("computes all of them"): 2 x 2 sub-points per cell, 24 azimuth nodes. It is not an incorrect port. Its
quadrature is coarse in exactly one place. Measured (training events, `<scratch>/templates_check.json`):

| Quantity | Value |
|---|---|
| computed front+back vs stored `abar.pt`: max abs difference | 0.146, in z-bin 14 ([-19.5, -6.6) mm), innermost ring: 0.500 against 0.354 |
| the same outside z-bin 14 | <= 0.016 (bins 9-19 and 99-104), mean 7.6e-4 |
| cause outside bin 14 | 24 azimuth nodes: 24 against 96 nodes on the same events differ by up to 0.017 |
| with 4 sub-points (the rule of the stored templates), bin 14 | within 0.005 of `abar.pt` |
| `abar.pt` itself | reproduced exactly (0.0) by the earlier study's rule (analytic in azimuth, 4 sub-points); with 16 sub-points the innermost value of bin 14 is 0.369 |
| ratio computed / stored in bin 14 | 1.41, 1.08, 0.96 in rings 0, 1, 2; from ring 8 outwards the two agree within 1 % |

What it costs, at the legacy coefficients, on validation (K = 64, the laptop's fold points; a diagnostic, never a
number of record, never registered):

| Comparison | Δ |
|---|---|
| stored template with bin 14 replaced by the 2-sub-point values, minus stored | -0.10 ± 0.01 |
| A3c as coded minus A3c with the stored template as numerator | -0.16 ± 0.02 |
| A3x as coded minus A3x with 4 sub-points | -0.14 ± 0.02 |

These are 20 to 30 times below the keep threshold (3) and about a seventh of a typical paired SE. The difference
between A3c / A3x and A2s is therefore the template definition, not the sampling error, to that accuracy.
*Statement to print with the result:* "numerator by the 2 x 2-point rule of `c_side.py`; in the z-bin of the front
face it overestimates the innermost rings (0.50 against 0.35); effect on the validation NLL at the legacy
coefficients -0.1 to -0.2." A reading with the stored template as numerator (`stored` "= mean_e A_front∧back
(exists)" in the same paragraph of the audit) is equally literal for A3c; the measured difference between the two
makes the choice immaterial, so the code stays as it is.

### Q2 - `back_corrected` above 1 **[within]: runs as registered, limitation stated**

The ratio is the definition, literally, and values above 1 are its geometry, not an error: the back plane is
tilted, so a ring at depth z' > zb_e is still partly inside the detector up to z' = zb_e + r tan θ, while
1[z' < zb_e] is already 0. Measured: 906 cells above 1, of which 824 by less than 0.1 %; 79 above 1.01, all at
z' >= 1379 mm; 56 above 1.1 (from 1392 mm); maximum 1.81 in the corner (last ring, z' = 1444 mm), where the
denominator is 0.186. The 2-point denominator differs from the exact event mean (linear in the bin of zb_e, as
the metric's normaliser) by at most 6.4e-4.
*Statement to print with the result:* "the template exceeds 1 by more than 1 % in 79 cells at z' >= 1379 mm
(maximum 1.81): it adds density behind the flat cut, where the metric's normaliser does not count mass. A gain of
A3c is to be read with the G-region class `deep` and the `beyond_zb` mass monitor." Both are computed
automatically if A3c passes the keep or the equal-NLL rule.

**Rungs affected by Q1 and Q2:** A3c and A3x only (and A11 if one of them were kept and replicated). A3f uses the
existing file `abar_front.pt`; A9 / A9r / A9n use the training angles, not the templates. **None is a primary.**
For Track B: a `back_corrected` arm of B4 would inherit both statements; the primary B4f uses `abar_front.pt`.
If the user later prefers another numerator or a finer rule, only A3c and A3x (one seed each, plus a second seed
if triggered) would be refitted; nothing else depends on them in Stage 1.

For orientation only (legacy coefficients, before any refit, same diagnostic): A3f - stored = +11.2 ± 1.2,
A3c - stored = +8.1 ± 1.1, A3x - stored = +13.2 ± 2.8.

### The `ParamNet.fit_to` fix **[within]**

- *Mathematics of the constant-column treatment: correct.* A column with weight 0 contributes `0 * (f - t)^2` to
  the objective, so its last-layer row and bias receive an exactly zero gradient; Adam (no weight decay inside
  `fit_to`) leaves them at 0 / the mean, L-BFGS directions are zero in those entries, and they are reset at the
  end in any case. For an exactly constant target (c, 0) minimises the column's own term for every value of the
  hidden layers, so weight 0 selects a minimiser of the original problem. The float64 detection makes a
  bitwise-constant column constant whatever the float32 mean rounds to.
- *"Other columns bit-identical to the old code": true with two qualifications.* (i) It holds when L-BFGS is
  monotone from chunk to chunk; the new code keeps the best chunk, the old one the last (equal on the test
  trajectories). (ii) Scalars of `names_const` are now the exact constant instead of the float32 mean of 48
  equal numbers - a change of a few ulp, in the right direction; every real net run has such scalars, so "no
  constant column present" never applies to the run list. Neither matters for a number of record.
- *Effect on the pre-registered net runs.* None that matters: the only constant **net** column of the list is
  `logit_dh` of A9n, which the code before the fix could not fit at all. For A1 the pre-registered call
  (48 points, 2000 Adam steps, 500 L-BFGS iterations) gives `kl_map` = 5.5e-6 nat, worst column 1.1 % of its
  spread (`<scratch>/a1_warmstart.json`); the 21 constants are reproduced exactly.
- *A column nearly but not exactly constant falls on the wrong side - shown, not present at the starting
  coefficients, not excluded for fitted targets.* Reproducer `<scratch>/fit_to_floor.py` (CPU, the pre-registered
  call, six ordinary cubic columns plus one column 2.0 + small cubic):

  | relative spread of the extra column, sd / max(1, \|mean\|) | treated as | worst rms / spread of the six ordinary columns |
  |---|---|---|
  | no extra column | - | 0.04 % |
  | 0, or 1.8e-7 | constant | 0.04 % |
  | 1.0e-6 (ratio to the floor 1.1) | varying | 17 % |
  | 1.0e-5, 1.0e-4, 1.0e-3 | varying | 17 %, 15 %, 14 % |
  | 2.5e-3, 5e-3 | varying | 4.2 %, 1.6 % |
  | 1e-2, 2e-2, 4e-2 | varying | 0.7 %, 0.2 %, 0.1 % |

  Cause: the variance normalisation asks for an absolute precision of 1e-3 of the column's spread; Adam's step and
  float32 cannot deliver it for a small spread, the column's term stays of order 1, dominates the shared layers,
  and L-BFGS stalls on rounding noise. The floor 2^-20 removes only the exactly constant end of this range, and
  `near_floor_columns` reports ratios below 1e3 only, i.e. not the cases at 1e-3 to 5e-3 either.
  The 22 momentum-dependent legacy columns have relative spreads from 0.041 to 1.21, outside the range; the
  worker's test covers the eight net models at their **starting** coefficients. The real targets are the
  **fitted** polynomial runs, which do not exist yet. A fitted degree-3 row that barely depends on momentum
  (relative spread below about 5e-3) would damage the warm start of that net run silently. Consequence: finding B2
  (make it visible, with a fixed flag threshold). A cure inside `fit_to` (a scale floor of about 2^-5 max(1,
  |mean|), below every legacy column, so that all starting fits stay bit-identical) changes the pre-registered
  warm start in the affected case and is **[confirm]** - the run may start without it; if the user wants it after
  seeing a flagged run, only the flagged net runs (and, if A2n is flagged, the net column) would be refitted.

### Flagged readings (numbering of STATUS.md section 3)

| # | Reading implemented | Ruling | May the run start? What would be redone? |
|---|---|---|---|
| 1 | parity: A0 at step 0 equals this machine's formula array within 1e-4 per event and 1e-6 on the mean | [within] - A6 revised point 4, verbatim | - |
| 2 | drift: \|A0 - formula array\| > 2 on either seed stops, two-sided | [within] | - |
| 3 | P-lr: lowest mean; within 0.5 of it the smaller rate; net pilots fitted to the Stage-0 run A2s_s0 (4000 steps at the frozen `lr_poly`) | [within] - "A2n: fit_to A2s (same seed)"; the tie rule is the text | - |
| 4 | equal NLL, one-sided: Δ <= +1 SE and Δ < +1; a second exploratory seed on keep or one-seed equal NLL | [within] - "within +1 paired SE" has a sign; the two-sided reading would run fewer second seeds, never more | yes; nothing |
| 5 | replication: seed 1 <= -1.5 with the same sign, two-seed mean <= -3, no 2-SE condition on the mean | [within] as the literal reading: "half the threshold" can only be half of a number, and the same word in the same sentence then means that number. **[confirm] before Stage 2**, because it decides the content of A11 | yes; nothing is refitted - one column of the table and the Stage-2 list change (B3 prints both) |
| 6 | kept and replicated = keep on seed 0 and replication | [within], with B1 (reruns) to be fixed | yes; nothing |
| 7 | convergence: \|val(last) - val(last - 1000)\| < 0.5; reruns for the poly primaries only, comparator rerun shared per seed; the rerun starts from the original A2s, as the first run did | [within] - "nothing else changes"; the net versions are exploratory and are fitted to the first poly run | yes; nothing |
| 8 | guards for every rung that passes keep or one-seed equal NLL, and their comparators | [within] - a superset; guards select nothing in Stage 1; they add registry rows and change no array | - |
| 9 | G-region: hit term by hit centre; flagged share of the **total** gain; margin form with SE | [within] - "the gain" is the report-metric gain, as in G-K and G-bulk. The share of the hit-term total is the stricter number where the normalisation term gains; print both (B3) | yes; nothing |
| 10, 11 | G-mass paired per monitor, no threshold; G-bulk on zb >= 1221 mm, non-finite bulk values masked in both runs and counted | [within] | - |
| 12, 13, 14, 17 | secondary columns; "cleaner" shown per rung against this machine's formula array; no 1-SE rule in Stage 1; A9 step-0 rows | [within] | - |
| 15 | A6b: observed information of the raw coefficient of `sh_rk` on training events, second difference | [within] - exploratory; the audit asks to "report the Fisher information of k" without a definition | - |
| 16 | Stage 2 | not ruled here (B5) | Stage 2 does not start |
| - | net split: radial shape names are constants, not net outputs | [within] - the counts follow the audit's formula 304 + 17 n_net + n_const (A1, A2n: 699) | - |
| - | A9r: `logit_dh` starts at the logit of the training-event mean of the fitted far-halo weight | [within] - exploratory; one constant has to stand for a momentum-dependent weight | - |
| - | A10: `init_from_target(..., seed=0)` for both seeds | [within] - 0 is the default of the pre-registered call | - |
| - | a control A2c (finding B6) | **[confirm]** - an addition to the list | yes; two fits, at any time after A2s |
| - | a run without finite validation scores (finding C1): a pilot loses; an exploratory rung or a net version is recorded as failed and the list continues | pilot: [within] (the P-lr rule); exploratory / net: **[confirm]** | yes; as coded the run stops at such a run and waits. Nothing is refitted either way |

## 4. What was verified, and how

Everything below ran on the laptop (launch grid 144), with `SFM_OUT_ROOT` in the review's scratch directory, on the
base of commit `0c38b32`. Fits ran in smoke mode only (stage `m2a_smoke`, steps / 100). Reproducers and logs:
`<scratch>/` (`counts.py`, `templates_check.py`, `fit_to_floor.py`, `a1_warmstart.py`, `inject.py`,
`force_rerun.py`, `check_state.py`, `rebuild_check.py`, `recompute_report.py`, `common_term.py`, `smoke_seq.sh`,
`smoke_seq2.sh`, `logs/`).

### Verified by execution

| What | Result |
|---|---|
| `run_m2a.py --list` | 97 rows; 54 unconditional fits, 224,000 steps; at most 32 conditional fits; compared with AUDIT 4.1 line by line (section 5) |
| constant counts, every model of the list built on the CPU | 29 of 29 equal the audit's column; `logit_dh` of A9 starts at -5 (weight 0.67 %), degree 0; net versions of the primaries: 665 / 699 / 701 / 700 / 718 / 599 by the audit's formula |
| `pytest tests/test_dist_factory.py tests/test_run_m2a.py tests/test_models.py` | 82 passed, 0 skipped (templates present) |
| reference set in a fresh scratch root: `val_parity.py`, then `val_parity.py --create-refset` | both "ALL APPLICABLE CHECKS: PASS"; set created with its parity record and accepted by the driver |
| real mode, `templates parity` (an evaluation, not a fit; templates copied from the worker's dry run) | parity -1.869e-08 ± 1.1e-08 nat, largest event 1.34e-05 -> PASS; a second `parity` re-reads the registered row and decides the same |
| real mode, refusals | `stage2` before any report: refused; `plr` before parity: refused; `report stage2`: refused; `--smoke` without `SFM_M2A_SMOKE=1`: refused |
| kill inside a fit (pilot, step 25 of 30) | restart resumes at the checkpoint of step 21 |
| kill after the fit, before registration | restart loads the finished fit and registers it |
| kill inside registration (arrays saved, row not appended) | restart recomputes, the identical arrays are accepted, one row |
| kill after the row, before `done.json` | restart finds the row by the checkpoint's SHA-256, writes `done.json`, no second evaluation |
| state after these four kills and Stage 0 | 19 rows, 18 done-markers, no duplicate row, every `done.json` backed by a row of its `model.pt` |
| kill inside the fit of a net run (A4n) | restart resumes without a second warm start (`init.json` kept) |
| non-finite evaluation (one NaN injected into the array of A4t_s0) | `FloatingPointError`, exit 1, no row, no `done.json`; the restart stops at the same place (finding C1) |
| kill inside the report (`results.json` written, `RESULTS.md` not) | restart rewrites both |
| end of the smoke run | 55 finished runs (54 + A9r seed 1, triggered by one-seed equal NLL), 64 rows, no duplicates; drift, P-lr winners, Fisher information of A6b (1442.8) equal to the worker's dry run to the printed digits |
| every Stage-1 number of `results.json`, recomputed with numpy only from the stored arrays | 37 comparisons: means, paired SE, keep / equal flags, two-seed means and replication flags identical (difference 0) |
| guard blocks recomputed the same way (4 blocks) | G-K and G-bulk margins and SE, pass flags, G-region margins identical; bulk arrays have the stratum length (14,784); hit term + normalisation term reproduces the main difference to 1.5e-5 per event |
| a finished run rebuilt from `model.pt` (the path of the guards phase, of Stage 2 and of Gate 1) | 15 of 15 models - poly, net, mixture, net mixture, last-ring wrapper, detector halo, template rungs - give the registered K = 64 array bit for bit |
| the real report after a complete smoke run | "0 primaries, 0 exploratory rungs, 0 guard blocks": smoke rows are not read (other stage) |
| real `stage2` after that (empty) report | passes the gate and stops only because `plr.json` is missing (finding B5) |
| the convergence-rerun path, forced for one primary (A7_s0; it was not taken in any smoke run) | `A2s_s0_x2` (from the legacy coefficients, doubled steps) and `A7_s0_x2` (from the original A2s_s0, `kl_map` 1.4e-8) trained and registered; a plain restart changes nothing; the rerun pair gets its own guard block (5 blocks, recomputed identically); the report prints the rerun as an extra row (+0.59 ± 0.18) and takes replication, equal NLL and `kept_and_replicated` from the original (finding B1); end state 68 rows, 57 finished runs, no duplicates |
| written files | no JSON, registry or Markdown file under the scratch output root contains a local path (308 files); 55 `fit.log` files do (finding C7); nothing written in the clone |
| templates (Q1, Q2), `fit_to` (constant and nearly constant columns, the A1 warm start) | section 3 |
| offset shared by the rungs that start exactly at A2s (smoke, seed 0) | A7 +0.55, A7s +0.50, A8 +0.50, A8c +0.52, A78 +0.52, A12 +0.43 (each ± 0.24); their mutual differences -0.07 ... +0.04 (± 0.05) (finding B6) |

GPU memory: every smoke fit (same batch and K as the real ones), the K = 1024 guard evaluations, the templates and
the Fisher step ran on an 8 GB device that another process shared (1.5 to 3 GB), i.e. within about 5 GB.

### By reading only

- Real-length fits: none was run anywhere. The warm starts of the net runs on **fitted** targets and
  `init_from_target` with its real settings (1500 + 1500 steps, 400 search points) have not been executed.
- Enforcement of the parity and drift stops in real mode (`raise SystemExit`; the smoke path records and
  continues), the tie rule of P-lr with real numbers, the second-seed trigger on "keep".
- The capped-device branch of `on_gpu` (refusal below cap + 4 GB) and the clean-clone refusal.
- Stage 2 (`stage2_specs`, the merge table): not reviewed for execution (B5).
- The mathematics of the families, of `init_shower_long` and of the metric: taken from the earlier gates.

### Only on the H200

- The numbers themselves (launch grid 1056 expected; every delta against the reference set created there).
- Start-up under the launcher: guard active, output root outside the clone, clean clone, `HEAD` pushed.
- The 10 GB cap and the free-memory refusal next to another user's process.
- Bit-identical re-evaluation next to another user's process - needed by the guards phase and by a restart inside
  a registration (batch 1 checks it; C2 protects the table if it fails).
- Speed, and with it the duration of the run.

## 5. Answers to the questions of the review

**The run list.** `run_m2a.py --list` gives 97 rows: the step-0 row, 54 unconditional fits (6 pilots, 12 Stage-0
runs, 12 + 6 primaries, 18 exploratory rungs at seed 0) and at most 32 conditional ones (18 second seeds, 12
primary reruns, 2 comparator reruns). Compared line by line with AUDIT 4.1:

| AUDIT 4.1 | Listing and code | Result |
|---|---|---|
| P-lr: A2s at 0.003 / 0.01 / 0.03, A2n at 0.001 / 0.003 / 0.01, seed 0, 3000 steps, winner frozen per provider class | rows 2-8; `frozen_lr` read by every later run | same |
| Stage 0: A0, A1, A2e seeds 0, 1; A2s, A2n seeds 0, 1, 2; 4000 steps | rows 5, 9-19 | same; A2s_s0 is trained inside the P-lr phase because the net pilots are fitted to it |
| primaries A4 A5 A7 A8 A9 A10: poly seeds 0, 1 from A2s of the same seed, against A2s of the same seed; net seed 0 fitted to the poly run of seed 0, against A2n seed 0; A10 6000 steps; A9 with step-0 rows | rows 20-37 | same |
| reruns: a non-converged primary once, doubled steps, with its comparator | rows 38-61, conditional | same (poly primaries only; ruling 7) |
| 18 exploratory rungs in table order, seed 0; seed 1 on keep or equal NLL; A10 variants 6000 steps | rows 62-97 | same |
| Stage 2 | not in the list; explicit phase | as approved (PLAN 17.6) |
| constants | every model built on the CPU: 29 of 29 counts equal the audit's column | same |
| training configuration T_A | `fit_config`: batch 256, k_train 16, iid, cosine lr -> lr/15, eval and checkpoint every 500, k_val 64, last iterate, smooth 0, dedicated fold generator, clip 5; weight decay 0 (poly) / 1e-4 (net) | same |
| initialisations | A0 / A2e / A2s legacy coefficients; A1 `fit_to` the legacy provider; A2n `fit_to` A2s of the same seed; A4 / A5 and the A4t-A6 rungs `init_shower_long` on A2s; A7 / A8 copy of A2s with the family defaults; A9 `logit_dh` = -5; A10 family `init_from_target` on `A2s.core_map`, steps (1500, 1500), 400 search points; A7l `log_lam` + ln 20; A6b `sh_rk` degree 0; A12 last-ring scalar at 0 | same |

Nothing is missing, nothing is extra. Deviations in order only: A2s_s0 before A0 (finding C3).

**The rules.** Keep, equal NLL, replication, convergence, drift, parity and the P-lr decision are implemented as
ruled in section 3. The conditional runs are triggered by exactly the pre-registered conditions, each computed from
registered arrays of the live stream of this machine (tag and SHA-256 checked) or, for convergence, from the fit
history of this machine's run; a restart recomputes the same numbers from the same arrays. The order is the
order of the tables. Exception: the rules of the *report* ignore the reruns (B1).

**The guards.** G-K: K = 1024 arrays of run and comparator, paired; margin `guard - 0.5 main` with its paired SE
on the same 14,950 events; resolved at 2 SE. G-bulk: `Bulk(short="raise")` on the stratum zb >= 1221 mm, margin
against the report-metric difference of the **same** stratum events; the short events are their own row. G-mass:
paired per monitor. G-region: section 3, ruling 9. Recomputed from the stored arrays with numpy only (section 4).
Applying the guards to a superset (keep or equal NLL, on any seed, plus comparators) is harmless: guards select
nothing in Stage 1; the only side effects are more K = 1024 evaluations and a second registry row per target.

**Multiple testing.** The report keeps the distinction: one table for the six pre-registered poly comparisons, one
for the net column ("exploratory"), one for the exploratory rungs; secondary columns are labelled "never selection
criteria". Nothing in the driver lets an exploratory result into a primary decision: the learning rates come from
the base configurations, the reruns from the primary's own history, and the exploratory phase runs after the
primaries are finished. To add: C12 (labels in the last line, one sentence on multiplicity).

**Step-0 parity and drift.** Correct: the A0 step-0 array (the re-implemented `legacy_centre` in the registry
harness) is paired with the formula array of the reference set, which was computed by another code path
(`legacy.load_component_formula` and `common.test_nll`), so the check is not circular. Real mode, laptop, the
review's own reference set: -1.87e-8 ± 1.1e-8 nat, largest event 1.34e-5 -> PASS. Sufficient for what it claims:
model code, template, data identity and evaluation harness of the centre-rule model. Not covered by it, and by
nothing else that is pre-registered: the training loop (the drift rule sees only a gross failure: 2 units after
4000 steps from the optimum) and the exact-integration variants (covered by the earlier unit tests; A2e is
expected to start at +4.07 on the laptop's points).

**`fit_to`, Q1, Q2.** Section 3.

**Robustness.** Section 4 (kill and resume at six points - inside a fit, between fit and registration, inside the
registration, between registration and done-marker, inside the fit of a net run, inside the report -, non-finite
evaluation, smoke separation, Stage-2 gate) and findings C1, C2, C8, C11. In short: no double registration and no
silently skipped run were found; one diverging fit of any class stops the track and a restart does not get past
it (C1); the default phase list ends with the report and never contains Stage 2; smoke rows live in another stage
and the real report does not read them; all outputs go below the output root; `verify_sources` checks every
starting point against a registry row of this machine by file and weight hashes before the factory reads it.

**`dist_factory.py`.** The commit changes no model: template location per machine, the workaround replica removed
in favour of the fixed `fit_to`, two keyword arguments for the smoke mode whose defaults are the audit's values
(2000 / 500). All constant counts are unchanged and equal the audit's.

## 6. The base changes of commit `0c38b32` and the Track A driver

None of the five changes alters what the driver fits, registers or decides.
1. *Reference set only with a passing parity record.* The driver takes the set only through
   `registry.reference_set()`; a set without the record, or a disputed one, now raises at the first use (the
   parity phase). Checked: a set created in a fresh scratch root by `val_parity.py` and then
   `val_parity.py --create-refset` was accepted; the driver has no fallback.
2. *Stable machine id.* `run_m2a_lib.MACHINE_DIR`, the registry's directory, the done-markers and the fit's
   checkpoints now agree on one id whatever the per-call flags; outputs written under an older id are not found
   (a fresh output root was used here; on the H200 nothing exists yet).
3. *`registered_row(stream_id=None)` raises.* The driver always passes the live stream id.
4. *Fail-closed start-up off the laptop.* `run_m2a_lib.start()`, `train.fit` and `registry.evaluate` all go
   through it; on the H200 the command of STATUS section 4 (through the launcher) satisfies it. `--list` does not
   call the start-up (it computes nothing).
5. *Launcher liveness, `stop_job.sh`.* The stop helper sends SIGTERM; the driver has no handler, so a stop is a
   kill at an arbitrary point, which is the case tested in section 4. `verify_sources`, the resume logic and the
   use of the reference set are unchanged; the three test files pass on this base (82 passed, 0 skipped).

## 7. Re-check of commit `ee462fc` (fixes for B1-B5 and C2)

25 Nov 2026, same reviewer, same rules as the review above (read-only; scratch output roots with a reference set
made by the two-step `val_parity.py`; smoke mode only; no test split; no real Track A fit).

Subject: commit `ee462fc`. Against the reviewed commit `c4f39fd` three files of Track A differ:

| File | SHA-256 in `ee462fc` |
|---|---|
| `scripts/run_m2a.py` | `d04e6cb95dc91c60f9508443ea06c647d0085f06a48473268cdaada11aa2b411` |
| `scripts/run_m2a_report.py` | `8a1149981bb3eab04756250934bd9f0c768e5303f45ab7d59d922f72749ebc99` |
| `tests/test_run_m2a.py` | `91554e26d4c4dcc60cbf2abbaa11f9159e4b489fa5116e20860e2c6b8c597be2` |

`scripts/run_m2a_lib.py`, `src/sfm/models/paramnet.py`, `src/sfm/models/dist_factory.py`, `tests/test_dist_factory.py`
and `tests/test_models.py` have the SHA-256 of section 0. In the whole repository, between the base of the review
(`0c38b32`) and `ee462fc`, only these files changed: the two scripts, `tests/test_run_m2a.py`,
`tests/test_provenance.py` and four documents. No base module, no family, no configuration; `common.py`,
`results/registry.jsonl` and `results/test_access.log` have the hashes of section 0 before and after this re-check.

### 7.1 Starting the real run at `ee462fc`: **GO**

Nothing that a phase up to and including `guards` fits, registers or decides differs from the reviewed commit.
(Commit `247017d`, where the five Track A files equal `c4f39fd`, stays GO as well; it would produce the same fits
and rows.)

| Check | Result |
|---|---|
| diff of `run_m2a.py`, read line by line | three hunks and no other line: `phase_report` passes one argument (`with_guards`; the default is the full report as before); the new `stage2_approval`, used by `phase_stage2`; `main()` gets the option `--without-guards`, refused unless the phase list is exactly `report` |
| the same, function by function (syntax trees of both versions) | 59 top-level items identical, among them every spec builder (`plr_specs`, `stage0_specs`, `primary_kwargs`, `primary_specs`, `exploratory_spec`, `rerun_specs`), every rule (`keep_rule`, `equal_rule_one`, `converged`, `_plr_decide`), `phase_templates`, `phase_parity`, `phase_plr`, `phase_stage0`, `phase_stage1p`, `phase_stage1x`, `guard_targets`, `phase_guards` with its helpers, `stage2_specs`, `listing`, all thresholds and `DEFAULT_PHASES`; changed: `main`, `phase_report`, `phase_stage2`; new: `stage2_approval` and three constants |
| default invocation | without `--without-guards` the new lines of `main()` are not entered; phase list and order unchanged; `stage2` still refused in any list but its own; `--without-guards` without a phase list is refused, so the default run cannot be started with it |
| the report module | imported only inside `phase_report`; it writes `results*.json` and `RESULTS*.md` and nothing else (registry of the scratch root byte-identical before and after a report) |
| `run_m2a.py --list` | byte-identical to the listing of `c4f39fd` (SHA-256 `8762ba00...`, as the worker states) |
| tests | `tests/test_dist_factory.py tests/test_run_m2a.py tests/test_models.py`: 88 passed, 0 skipped |
| execution: a fresh smoke run with the code of `ee462fc` (second scratch root, own reference set) against the smoke run of the reviewed code (section 4) | 58 registry rows without guards on both sides, same names (the two rows of the forced rerun of section 4 set aside): SHA-256 of the validation array, SHA-256 of the weight tensors, constant count, configuration hash, seed and comparator identical in all 58. The K = 1024, bulk and mass-monitor arrays of the six guard targets: identical. `plr.json`: identical (lr_poly 0.003, lr_net 0.01). The decisions `parity`, `A0_drift`, `convergence_primaries`, `exploratory_seed1`, `dropped`, `budget_rule`, `guard_targets`: identical. The default command (no phase list) at `ee462fc` ran `templates ... guards report` in that order and ended with 55 finished runs and 64 rows, no duplicates, as the reviewed code did |

Why the execution check is decisive: smoke training is bit-reproducible on this laptop - the worker's dry run and
the first smoke run of this review, two independent sessions, agree in all 60 common rows in the SHA-256 of the
validation array and of the weight tensors. Any change in what the new code fits or registers before the report
would show as a different hash.

What is new at the end of the default run: the report executes more code than the reviewed one (it rebuilds the
target model of every net warm start on the CPU, reads the template files, prints more tables). All fits, guard
evaluations and registry rows are complete before it starts; if it failed, `run_m2a.py report` can be repeated at
any time and nothing is lost. The warm-start recomputation catches its own errors per run.

### 7.2 The findings of section 2

| Finding | State | How it was checked |
|---|---|---|
| B1 reruns | **closed** | On the smoke state with a forced rerun of A7_s0 the new report uses the pair `A7_s0_x2` vs `A2s_s0_x2` for seed 0 and the original for seed 1 (column "pairs used by the rules": "rerun / original"), prints the original as "A7 s0 original - not converged, NOT used by the rules", and records `replication.pairs`. The two-seed mean of the mixed pairs (+0.42 ± 0.18), every other Stage-1 number and the keep / equal / replication flags were recomputed with numpy only from the arrays named in `results.json`: identical (37 comparisons, 5 guard blocks). |
| B2 initialisation | **closed** | Table of 57 rows on the smoke state: `kl_map` and its reference for every run; "exactly A2s: yes" for A7, A7s, A8, A8c, A78, A12 and the A7 rerun (\|kl_map\| <= 3.4e-8); all 14 smoke net runs flagged (their shortened warm start gives 0.008-0.09 nat, as expected). Variation: a target model with one momentum-dependent row flattened to a relative spread of 1.0e-4 is listed as nearly constant; flattened to exactly constant it is listed as constant. |
| B3 alternatives | **closed, with remarks R1 and R2 on the labels** | Both alternatives are printed and decide nothing in Stage 1; the two constructed cases of 7.3 show what a reader can misread. |
| B4 template limitations | **closed** | Printed below the exploratory table; the Q2 numbers are computed from the machine's own template files and equal section 3 (79 cells from 1379 mm, maximum 1.81, denominator 0.186; 906 above 1, 56 above 1.1). The Q1 sizes are the laptop diagnostics of section 3, quoted and labelled as such. |
| B5 Stage-2 gate | **closed for the interlock; Stage 2 itself still needs its review** (`stage2_specs`, the missing A11p) | Gate function called directly on the smoke state (no Stage-2 fit started): refused without an approval file; with a stale hash; with A7 added to the approved list; with an unknown reading; without `approved_by`; after `results.json` was changed by one byte; after `results.json` was hand-edited. Accepted: the valid approval (also under the reading `two_se` with the list of that reading). The command `run_m2a.py --smoke stage2` refused without and with a stale file and created no A11 directory. Two limits: remarks R6 and R7. |
| C2 table without guards | **closed as an operator option, not as an automatic step** | `run_m2a.py report --without-guards` writes `RESULTS_without_guards.md` / `results_without_guards.json` with the banner and leaves `results.json` byte-identical; refused with any other phase list. The default phase list is unchanged, so after a guards failure in the unattended run a table exists only once someone issues that command (or the full `report`, which now lists the pairs whose guard data is missing). |
| also: C12, B6 (i) | done | multiplicity sentence, kept line split into primaries and exploratory, footnote on the seed order, convergence movement of A2s_s0 / A2s_s1 beside the primaries table |
| not implemented, awaiting the user (unchanged) | open | the control A2c (B6 ii); a scale floor in `fit_to`; record-and-continue for a non-finite evaluation (C1: the run stops there and waits) |

### 7.3 Remarks on the new report (for whoever reads the Stage-1 table; none blocks the start)

- **R1. The column "alternative - decides nothing: two-seed mean <= -2 SE" shows that one condition, not the verdict
  of the alternative reading.** Constructed case: both seeds at -2.0 ± 0.1 - not kept, not replicated - give
  "replicated: no" and "alternative: **yes**", while the alternative reading (literal conditions *and* 2 SE) says
  no. The verdict of the alternative reading is only in the last section ("kept and replicated ... alternative").
  Read the column as "the mean is 2 SE away from zero", never as "replicated under the alternative". Fix: print
  `replicated_alternative_2se` in the column, or head it "also <= -2 SE (in addition to the literal conditions)".
  The words "decides nothing" hold for this report; in the Stage-2 approval the user may choose that reading.
- **R2. The G-region alternative "would pass" does not require a gain.** It tests the hit term alone
  (`run_m2a_report.py:235-236`). Constructed case: total +1.0 (no gain), hit term -1.0 with the flagged cells at
  -0.2, normalisation +2.0: literal "passed no", alternative "would pass **yes**". Fix: require the total gain to
  be negative there as well, or print "share condition only".
- **R3. A full report made before the guards phase has run says "No run passed the keep or the equal-NLL rule: no
  guard columns".** Seen by execution: in the second scratch root, after `stage1x` and before any `guards`, `run_m2a.py report` printed that sentence although rungs pass the equal-NLL rule there (A7, A9, A9r and five net versions). In the default sequence the guards phase always precedes the report, so this needs a
  report issued by hand while fits are running or after a stop; then the sentence is wrong. Use
  `report --without-guards` for an interim look. Fix: when `decisions.json` has no `guard_targets`, print "the
  guards phase has not run".
- **R4. Guard blocks of an original that the rules do not use are not labelled.** With a rerun, both
  `A7_s0 vs A2s_s0` and `A7_s0_x2 vs A2s_s0_x2` get a block; only the second belongs to the pair the rules use
  (the secondary columns do carry the label).
- **R5. `rms_max` in the Initialisation table is absolute, in raw units of the worst column.** For the healthy
  warm start of A1 it is 0.36 (column `zs`, spread 32.5, i.e. 1.1 %); the number alone looks alarming. The flag
  and `kl_map` are what to read. The row marks "(template note Q1/Q2)" stand on A3x too, although Q2 concerns
  A3c only.
- **R6. (before Stage 2) The gate binds the approval to the file, not the file to the arrays.** A `results.json`
  that was hand-edited (A7 set to kept) together with a new approval naming its hash is accepted. Since the full
  report is byte-stable (two runs on the same state gave the same SHA-256), `phase_stage2` can recompute the
  report in memory and require equality with the file on disk; then only a table that follows from the registered
  arrays can be approved. Corollary: STATUS says any re-run of the full report makes a new approval necessary;
  that is so only when the table changes.
- **R7. (before Stage 2) An approval without the key `kept_and_replicated` is accepted when nothing is kept.**
  The missing key counts as the empty list. Require the key.
- **R8.** `results.json` does not record the commit of the report code; with fits and report meant to be one
  commit, add `machine.git_state()` to it.

None of R1 to R8 changes a number. R1 to R5 are labels; if they are fixed after the start, the report code is a
later commit than the fits (the report is a deterministic function of the registered arrays and can be re-run).
If fits and report shall be one commit, this section is the reading note that goes with the table of `ee462fc`.

### 7.4 What this re-check did not do

Nothing ran on the H200 and no real-length fit exists; the lists "by reading only" and "only on the H200" of
section 4 stand. Stage 2 was not started (the gate function was called; no A11 fit). The new report was exercised
on smoke rows only: its real-run inputs (converged fits, real warm starts, the H200's templates) are first seen on
the H200.

## 8. Re-review of commit `a05c86e` (A2c control, scale floor, divergence handling)

25 Nov 2026, same reviewer, same rules as before (read-only; scratch output roots with reference sets made by the
two-step `val_parity.py`; smoke mode only; no test split; no real Track A fit). Decisions of record: PLAN 17.11.
The worker's account: STATUS section R3. Code at `HEAD` (`aee67a6`) equals `a05c86e` in every script, module and
test. The real job runs on the H200 from `5ddfd9f`, whose five Track A files are those of `ee462fc` (section 7).

| File | SHA-256 in `a05c86e` |
|---|---|
| `scripts/run_m2a.py` | `0a38533507ef7ccb09df5230bf27fd57b1c111c74d743257f1401b28ccff6a9b` |
| `scripts/run_m2a_lib.py` | `e65f1478ee36346c3dc567adf58ed016fb35ff115bb9e52111ab44026354a4ab` |
| `scripts/run_m2a_report.py` | `9acb49a4717fe8af8f4135488e08543dc80c7c0948c3f741d92f2861d85b42a7` |
| `src/sfm/models/paramnet.py` | `1cd02599d66b7f02397e551543e47de1847fabbb3987b90ec401978dd3737d1f` |
| `src/sfm/models/dist_factory.py` | `09612b3fe25e5c8ac7aa7dc7ec4fee08087bec5bd53602e173e28bb964112b8d` |

`common.py`, `results/registry.jsonl`, `results/test_access.log`: hashes of section 0, before and after.

### 8.1 Verdict

**GO for `run_m2a.py warmstart-check warmstart-rerun a2c report` on the H200 at `a05c86e`, after the present job
has ended. Nothing must be fixed first.** The command leaves every run of the present job untouched (8.2), applies
the PLAN 17.11 rule as written (8.5), and A2c is the control proposed in B6 (8.3).

Conditions: (i) pull only after the job's process has exited (8.2, last row); (ii) the findings of class (B) below
before Stage 2 - none of them concerns the planned command's numbers.

### 8.2 Hard constraint: the runs of the present job

| Check | Result |
|---|---|
| run list | `--list`: the 102 lines of the reviewed listing are byte-identical (SHA-256 `8762ba00...` for that part); the additions follow in a block of their own. `listing`, every spec builder, the rules, the thresholds, `DEFAULT_PHASES`, `main`, `fit_config`, `Spec`, `verify_sources`, `guard_targets`, `phase_guards`, `phase_parity`, `phase_templates` are identical syntax trees |
| what changed in existing phases | `_plr_decide`, `phase_plr`, `phase_stage0`, `phase_stage1p`, `phase_stage1x`: branches that are entered only for a run without a registry row (diverged or blocked); with every run registered they compute and record what the reviewed code did. `stage1_comparisons`: maps a superseded network run to its re-run. `run_spec`: a done run is returned at its `done.json` before any new line |
| execution: the planned command on a copy of a finished smoke state made by the code of `ee462fc` | exit 0; the 64 registry lines of the old state byte-identical, 16 appended (14 re-runs, 2 A2c); `done.json`, `model.pt`, `init.json`, `fit_done.json` of all old runs unchanged; all old tagged arrays unchanged; the old keys of `decisions.json` unchanged, four new keys; all Stage-1 comparisons of the polynomial rungs (pairs, deltas, flags, two-seed means, kept lists) identical in the new report |
| the same command a second time | no fit started, registry unchanged, decisions identical, `results.json` byte-identical |
| the existing phases `plr stage0 stage1p stage1x` issued with the new code on that finished state | no fit started, registry unchanged, `decisions.json` and `plr.json` identical |
| would new code fit differently? (only relevant if the default list were re-issued with it) | a polynomial run retrained by the new `run_spec`: same weights and validation array as the old code's row; the 14 network re-runs (fit_to version 3, step-0 parity evaluated before training): bit-identical to their originals |
| comparators | not changed for any existing run. Where a re-run exists, tables and guard pairs name it explicitly (`A4n_s0_ws vs A2n_s0_ws`), and the original pair stays as a labelled row |
| **pulling while the job runs** | **do not.** The report module is imported only when the report phase starts: a pull before that makes the old process load the new report, which calls functions the old library in memory does not have - the report phase would end with an error (fits and rows intact, no table). And every row registered after the pull (guards phase) would record the new commit although old code computed it |

### 8.3 A2c

- *Definition.* `A2c_s0`, `A2c_s1`: the structure of A2s, coefficients copied from the fitted A2s of the same seed
  (`kl_map` 0.0 in smoke), T_A with 4000 steps, the frozen `lr_poly`, the seed of the rung (hence the same batches
  and fold points as the rungs of that seed), fresh optimiser and cosine cycle; class `control`; comparator A2s of
  the same seed. **This is the control of B6 (ii), and it is what "trained for the matched longer step budget"
  means:** A2s plus exactly what every matched rung gets on top of A2s. (A single 8000-step cycle from the legacy
  coefficients would be the other reading; it would not match the optimiser restart that the rungs have.)
- *No rule consumes it.* Keep, replication, equal NLL, "cleaner", the kept lists, the guard targets and
  `stage2_specs` read the comparison against A2s (or the rerun pair) only; A2c appears in its own section, in the
  column "control: Δ vs A2c" and in the Stage-2 precondition "A2c finished". The section says "No pre-registered
  rule consumes it ... decides nothing" and the report carries "NOT FINAL" while A2c is missing. The column stands in
  the table of the pre-registered comparisons; its header should say "(decides nothing)" as the alternative column
  does (C).
- *What it shows (smoke).* A2c_s0 - A2s_s0 = +0.51 ± 0.24: the offset that section 2 (B6) found common to the six
  rungs starting exactly at A2s (+0.50 ± 0.24) is the continuation. Against A2c those rungs are at +0.03 ± 0.07
  (A7), -0.01 ± 0.04 (A8), -0.01 ± 0.02 (A7s), +0.01 ± 0.06 (A78), -0.08 ± 0.05 (A12): the control comparison is
  also two to ten times sharper than the one against A2s.
- *Are A2c6k and A2c_x2 needed?* **Not for the 19 matched rungs, and not unconditionally.** Rule proposed here,
  before any Track A result has been read by the reviewer: **A2c_x2** is needed if and only if the rules use a
  doubled-step rerun pair for some primary (then that row has no matched control: 4000 + 8000 steps against a
  comparator of 8000); **A2c6k** is needed if and only if a mixture rung (A10, A10-2, A10-4, A10-5, A10g) passes the
  keep rule or the one-seed equal-NLL rule (a mixture far worse than A2s needs no control for its training budget;
  it also does not continue A2s's weights, so the control would bound, not match, its budget effect). In either
  case the control runs before the content of A11 is decided. Both are additions to the list: **[confirm]**.
  Until then the report's "not matched (...)" in those cells is the correct statement.

### 8.4 Scale floor (`fit_to` version 3) and step-0 parity

- *Mathematics: correct.* For a varying column the weight is 1 / max(s_j, F)^2, F = 1e-2 in raw units, s_j the
  float64 standard deviation over the grid; the detection `s_j < F` and the constant-column rule are disjoint;
  columns with `s_j >= F` keep the float32 `1 / var_j` of version 2 through an unchanged tensor operation, so
  nothing changes for them; the weight is continuous at `s_j = F`.
- *An absolute floor is the right kind.* Reproducer `<scratch>/fit_to_v3.py` (CPU, the pre-registered call; six
  ordinary columns plus one extra column): worst ordinary column, as a fraction of its spread -

  | extra column: std (raw units) | at mean 2: version 2 / version 3 | at mean 0 | at mean 46 |
  |---|---|---|---|
  | 2e-6 ... 2e-3 (below the floor) | 17 %, 15 %, 14 % / 1.3 %, 0.5 %, 0.7 % | 11 % / 0.4 % (std 2e-3) | 14 % / 1.8 % (std 2e-3) |
  | 5e-3 (below) | 4.3 % / 1.9 % | | |
  | 1e-2 (just above: not floored) | 1.6 % / 1.6 % | 0.7 % | 1.8 % |
  | 2e-2, 5e-2 | 0.7 % (2e-2) | 0.3 %, 0.2 % | 1.1 %, 0.9 % |
  | no extra column | 0.04 % | | |

  The damage follows the absolute spread, not the spread relative to the mean (same picture at mean 0, 2 and 46):
  the optimiser's step acts in raw units. The user's absolute form is therefore better founded than the relative
  one suggested in section 3. With the floor the worst case is of the size of the healthy A1 warm start (worst
  column 1.1 %, `kl_map` 5.5e-6 nat). Units: of the 22 momentum-dependent legacy columns, 21 are logs, logits and
  similar unconstrained arguments by their names (|mean| below 10, std 0.10 ... 3.8), where 1e-2 is about one per
  cent of the constrained quantity; `zs` (mean 46, std 32.5) is a length, for which the floor is practically
  inactive - consistent with the table: what counts is the spread in the units in which the network's output
  layer works, and a column with std above 1e-2 is outside the badly damaged range whatever its mean.
- *"Bit-identical for the existing targets": true where no column lies below the floor* - by construction, in all
  nine such cases of the reproducer (state dictionaries equal), in the worker's test over the eight net models at
  their starting coefficients, and in the execution of 8.2 (14 of 14 re-runs bit-identical). Whether a **fitted**
  target of the job has a column below the floor is what `warmstart-check` finds out on the H200.
- *Step-0 parity: correct.* The step-0 network is scored with the registry's computation (unmodified
  `common.test_nll` inside `deterministic()`, same points), saved as a tagged array (not a registry row) and paired
  through `provenance.paired_delta` with the registered array of its source: `net_from` for every run fitted to a
  polynomial run (pilots and A2n: A2s of the seed; net versions: their polynomial primary), `A0_init` for A1 (the
  legacy coefficients at step 0). Seen in the logs of 8.2 for all 14. It does not disturb the training (re-runs
  bit-identical).

### 8.5 `warmstart-check` and `warmstart-rerun`

- *The rule is PLAN 17.11, verbatim, and nothing else:* `warmstart_affected` returns (a) "a varying target column
  has std < 1e-2" - varying by `fit_to`'s own constant rule, std in float64 on `default_lnp(48)` with uniform
  weights, target rebuilt from the source run - or (b) "recorded `kl_map` > 1e-4 nat", read from the run's
  `init.json`. The rebuilt warm start and its step-0 parity are reported and do not enter the decision.
- *The rebuild is faithful:* same seed, same order (seed, context, build) and same arguments as `run_spec`, with
  `fit_to_scale_floor=None`; judged by equality of the rebuilt and the recorded `kl_map`: 14 of 14 on a state made
  in another session by the code of `ee462fc`, and again identical on the second issue.
- *Cascade.* Re-runs are named `<name>_ws`; pilots first; the fit target stays the (never superseded) polynomial
  run; a net version is compared with `A2n_s0_ws` when A2n_s0 was re-run (order guarantees it exists); `A1_ws` with
  A0, `A2n_ws` with A2s; the guards phase runs on the pairs with the superseding names; conditional second seeds
  and convergence reruns do not depend on a network run. It cannot loop: only runs made with a `fit_to` before
  version 3 are checked, re-runs never. Originals keep their rows and files, are labelled "superseded: warm start"
  in the Stage-0 table, the net column and the Initialisation table, and leave the rules through one mapping
  (`decisions.json: warmstart_rerun.superseded`).
- *If a re-run pilot changes `lr_net`,* every other network run is re-run with the new rate ("dependent"). That
  goes beyond "if and only if (a) or (b)" and is **[within]** the pre-registration all the same: P-lr freezes one
  rate for all network runs. Two remarks: B8-1 and C8-2 below.

### 8.6 Divergence handling - rulings on the worker's definitions

| Definition | Ruling |
|---|---|
| (i) a non-finite validation mean anywhere in the fit history | literal to "non-finite value", **but not conservative in one corner: a fit whose validation was non-finite once and that ends finite and good is declared diverged, is not registered, and is terminal** (checked: history NaN at step 500, then 18.121, 18.1205, 18.1203 -> diverged). Proposed: (i) applies to the last value or to a fit that did not recover; an earlier non-finite value is reported with the run like isolated skipped batches. **[confirm]**; it cannot matter for the planned command unless a re-run or A2c shows it |
| (ii) non-finite per-event value at registration | **[within]** - the case of C1 |
| (iii) "frozen": at least half the batches of the last evaluation window skipped | **[within]**; unambiguous (window = the last two history points); a healthy fit has no skipped batch |
| (iv) "blow-up": last value more than 1 nat above the lowest of history, step-0 value, comparator | **[within]** as a threshold: the worst smoke fit after 60 steps is 0.05 nat above A2s. Property to know: against the comparator it would also label a stable but very bad model "diverged" (checked with a constructed history); no model of the list is expected within a factor 20 of that |
| classes: pilots lose; exploratory rungs and the net column "diverged", no second seed; primary, base, control, rerun "diverged - awaiting diagnosis", no rule marks them failed; dependents "blocked"; the independent rungs finish | **[within]** the user's decision. A diverged A0 seed makes the drift rule "not evaluable" and the list continues: the user's wording ("for primary comparisons and controls the independent rungs still finish"), although A0 is the control behind a pre-registered stop; in the present job A0 is finished |
| Stage 2 refuses while a diagnosis is pending | **sound** - it only adds caution; see B8-2 for two cases in which it can never be lifted |

Not dropped silently: a diverged or blocked run appears with its status in the primaries, net, exploratory,
Stage-0, secondary and P-lr tables and in the section "Diverged and blocked runs" with its record; it has no row in
the convergence and Initialisation tables (those list finished runs). Exercised in 8.8.

### 8.7 Findings

**(A) before the planned command:** none.

**(B) before Stage 2:**
- **B8-1. `plr.json` keeps the old `lr_net` when the re-run pilots change it.** `phase_warmstart_rerun` records
  the new rate in `decisions.json` and passes it to the re-runs, but `frozen_lr("net")` - which every later network
  run reads, A11n of Stage 2 among them - still returns the old one; and `stage2_specs` names `A2n_s<seed>` as
  comparator, not its superseding run. Only if `lr_net` changes; to be fixed with the Stage-2 review of B5.
- **B8-2. Two states that Stage 2 can never leave.** (i) A warm-start re-run that diverged has no registry row, so
  "warm-start re-runs missing" is raised for ever (for the net column there is no diagnosis path at all). (ii) A
  diverged A2c seed keeps "A2c is not finished" even after a diagnosis (seen: refused with exactly that message;
  the report then says "NOT FINAL ... run a2c", which cannot help either). Both need a divergence in the planned
  command to occur; the gate should accept "diverged and diagnosed (or exploratory)" as finished.
- **B8-3. Rule lines for a primary with a diverged seed.** The kept line and "equal NLL (both)" print "no" for it
  (`kept_and_replicated[r]` and `equal_both` are False when a seed has no comparison). "No rule marks it failed"
  asks for "not evaluable" there. Cannot occur in the present job's primaries (all finished).

**(C) not blocking:**
- **C8-1.** Divergence criterion (i): ruling above.
- **C8-2.** If the pilots are re-run under rule (b) alone (no column below the floor), version 3 does not change
  their warm start and the re-runs are replicates; `lr_net` is then decided a second time on replicates. On the
  laptop replicates are bit-identical (14 of 14), so nothing can change; should the H200 not train bit-reproducibly,
  a near-tie could flip the rate and re-run the whole net column. Read the log line "lr_net after the warm-start
  re-run"; a change without a below-floor column in the pilots' target is not caused by the fix and goes to the
  user before the re-runs are used. Simplest guard: decide `lr_net` again only when a pilot was re-run under (a).
- **C8-3.** Tagged step-0 arrays are written once: a restart of a network run killed between its step-0 array and
  its first checkpoint, and every re-issue of `warmstart-check`, need the warm start to be rebuilt bit for bit
  (true on the laptop, twice). Otherwise `save_tagged` refuses loudly; the run or the check then needs the stale
  array moved aside by hand.
- **C8-4.** A re-run that diverges still supersedes its original (`sup[name]` is set whatever the status): the
  rules then see "diverged" where the original had numbers (seen with the injected case: all six net rows lost
  their numbers to "comparator A2n_s0_ws: diverged"). Visible in the table; arguably right (the original's warm
  start was flagged), but it should be said in the superseded row.
- **C8-5.** A2c is not in the "exactly A2s" claims of the Initialisation table (its `kl_map` is printed: 0.0).
  The header of the control column should carry "(decides nothing)".

### 8.8 R1 to R8 of section 7

| Remark | State |
|---|---|
| R1 alternative column | closed - the column is `replicated_alternative_2se`, headed "replicated under the alternative reading (literal conditions AND two-seed mean <= -2 SE; ...)" |
| R2 G-region alternative | closed - requires a gain in the total, and says so |
| R3 report before the guards phase | closed - "The guards phase has not run" when no guard targets are recorded |
| R4 guard blocks of unused originals | closed - "(original, NOT the pair used by the rules)", also for superseded network runs |
| R5 `rms_max`, template marks | closed - printed relative to the column's spread; "Q1, Q2" on A3c, "Q1" on A3x |
| R6 gate bound to the arrays | closed - `stage2_preconditions` recomputes the report; a hand-edited `results.json` with a matching new approval is refused ("differs from the report recomputed from the registered arrays (keys ['kept_and_replicated'])"); the valid approval on a complete state is accepted (function calls only, no Stage-2 fit) |
| R7 approval without the list | closed - refused |
| R8 commit of the report code | closed - `results.json` and the header of `RESULTS.md` carry commit and clean flag; the gate's comparison therefore also binds Stage 2 to the commit of the report |

### 8.9 What was verified, and how

*By execution (laptop, smoke stage, scratch roots):* tests 110 passed, 0 skipped; the listing; the planned command
on a copy of an old-code state, twice (8.2); one polynomial run retrained by the new code; the planned command with two divergences injected through the smoke-only hook - a re-run base (`A2n_s0_ws`) and one control seed (`A2c_s1`): both recorded as "diverged - awaiting diagnosis" with their records, the command ran on to its report (exit 0), the six net versions were trained and are shown as "comparator A2n_s0_ws: diverged - awaiting diagnosis", the report carries "NOT FINAL" and the diverged section, a second issue started no fit, Stage 2 was refused; the new report on the earlier state with a doubled-step rerun ("rerun / original", control "not matched (doubled-step rerun)", all numbers again equal to the numpy-only recomputation); the Stage-2
gate (valid, missing key, forged table); `fit_to` versions 2 and 3 on 15 constructed targets; the divergence
classifier on constructed histories; the syntax-tree comparison of driver and library with the running commit.

*By reading only:* the branches of `phase_plr`, `phase_stage0`, `phase_stage1p`, `phase_stage1x` for diverged or
blocked runs in a default list (the worker's fresh-root run exercised them; not repeated here); the `lr_net`-changed
branch of `warmstart-rerun` (never taken in smoke: the rate did not change); Stage 2 itself.

*Only on the H200:* whether a fitted target has a column below the floor; whether rebuilt warm starts and
replicate trainings are bit for bit as on the laptop (C8-2, C8-3); the real `kl_map` values and step-0 parities.

## 9. Re-check of `aab7aba` (fixes for B8-1 to B8-3 and C8-3 to C8-5)

Date: 26 Nov 2026. Subject: the five Track A files as committed in `aab7aba`, and section R4 of `STATUS.md`.
Units as before. Two circumstances of this re-check:

- **The reproducers of sections 4 to 8 no longer exist.** The scratch directory named `<scratch>` there was
  cleared between the sessions (the worker lost its scratch roots in the same way). Everything below was rebuilt
  from nothing in a new scratch directory; where a number is compared with "the `a05c86e` run", the reference is
  the value written into section 8 or logged then.
- **The working tree moved during the re-check** (other workers edited the driver, the library and the test file
  while it ran). Every execution below therefore used a snapshot of `aab7aba` (`git archive` of `scripts/`, `src/`
  and `tests/`), loaded under the real file paths by an import hook with the bytecode cache bypassed; each run
  prints how many modules came from the snapshot and that none came from the working tree. `common.py` is
  unchanged since `aab7aba`.

| File | SHA-256 in `aab7aba` |
|---|---|
| `scripts/run_m2a.py` | `7088e735c40668114cc971ce67833d27167d1f2cb0cc03a30df3a5d41cd71928` |
| `scripts/run_m2a_lib.py` | `41c6b305ce5c6a756a8622ac60c2a1855f3f85c035cc9b43484a8bc56506764b` |
| `scripts/run_m2a_report.py` | `5c1cca7f967d3d8d5b82ac082c4c6924189b36fb1b929d378c078855d2c397dd` |
| `src/sfm/models/paramnet.py` | `1cd02599d66b7f02397e551543e47de1847fabbb3987b90ec401978dd3737d1f` (unchanged since `a05c86e`) |
| `src/sfm/models/dist_factory.py` | `09612b3fe25e5c8ac7aa7dc7ec4fee08087bec5bd53602e173e28bb964112b8d` (unchanged since `a05c86e`) |

### 9.1 Verdict

**All six findings are closed, each shown by at least one variation. Nothing in `aab7aba` changes what the
phases that have run fit or register.** As far as these fixes go, nothing stands in the way of Stage 2. What does
stand in its way is the subject of section 10.

### 9.2 The six findings

| Finding | Fix as coded | Variation executed | State |
|---|---|---|---|
| B8-1 `lr_net` after re-run pilots; comparator of A11n | `frozen_lr("net")` returns the rate decided again by `warmstart-rerun` when one is recorded, else `plr.json`; `stage2_specs` takes the comparator of A11n from `L.effective` | fabricated records in a scratch `decisions.json`: no record, the record of the machine of record (no `lr_net_after_rerun`), `lr_net_after` null: 0.01 (= `plr.json`) each time; `lr_net_after` 0.003: `frozen_lr`, `fit_config(A11n_s0).lr` and the recorded `lr_net_of_record` are 0.003, the polynomial rate stays 0.003 from `plr.json`. Comparator of `A11n_s0`: follows a supersession in force, ignores a recorded re-run without a registry row | closed |
| B8-2 states the gate could not leave | `_resolved`: a run the gate waits for is registered, or diverged with a valid diagnosis; used for the A2c seeds and for the re-runs | the planned command with two divergences injected through the smoke-only hook (`A2c_s1`, `A9n_s0_ws`), then the gate step by step with fixtures: no diagnosis -> refused ("the A2c control is not finished or diverged without a valid diagnosis (['A2c_s1'])"); a diagnosis naming another `diverged.json` -> still refused; a valid one -> the next refusal ("warm-start re-runs missing, or diverged without a valid diagnosis, for ['A9n_s0']"); valid diagnosis of the re-run -> the next refusal (the table on disk differs from the recomputed one); report and approval renewed -> the gate passes. Both states can be left | closed |
| B8-3 rule lines with a diverged seed | `_kept_status` | six constructed cases: seed 0 awaiting diagnosis -> "not evaluable (X_s0: diverged - awaiting diagnosis)"; seed 0 failed by diagnosis -> "no (failed, diagnosed: X_s0)"; seed 0 kept and seed 1 diverged -> "not evaluable (X_s1: ...)"; seed 0 not kept and seed 1 diverged -> "no" (seed 1 cannot change it); seed 0 missing -> "not evaluable"; both fine and replicated -> "yes" | closed |
| C8-3 step-0 arrays written once | a re-issued check reuses a record whose array still verifies and whose inputs are unchanged; a rebuild that differs from an existing array is written next to it | re-issue on the finished state: 14 of 14 records reused, nothing rebuilt. One array of the check deleted: rebuilt bit for bit, same hash and same paired numbers. One first-build array replaced by a validly tagged array with one value changed by 1e-3: the rebuild goes to `val_nll_rebuild1.npy`, the record carries `rebuilt_after_restart`, the hash of the first array and the maximum difference 1.0e-3; nothing is overwritten; the list for re-run is unchanged | closed |
| C8-4 a diverged re-run superseded its original | `superseded()` = the supersessions in force (re-run registered); `superseded_recorded()`, `rerun_not_in_force()` for the report | on the same state: 14 supersessions recorded, 13 in force, `A9n_s0` listed as not in force (re-run diverged); `effective(A9n_s0)` is `A9n_s0`, the other network runs map to their re-runs; the report prints "A9n_s0_ws (warm-start re-run of A9n_s0: **diverged** - NOT in force; A9n_s0 stays in force)" and the row of A9n keeps its numbers. On fabricated records: a recorded re-run without a registry row does not supersede, one with a row does | closed |
| C8-5 A2c in the Initialisation table; header of the control column | report | in the smoke report: "A2c_s0 ... 0.00e+00 ... exactly A2s: yes" (both seeds); both control columns headed "control: Δ vs A2c s0 / s1 (decides nothing)" | closed |

The tests committed with `aab7aba`, run against the snapshot: `test_run_m2a.py`, `test_dist_factory.py`,
`test_review_fixes.py` - 106 passed, 3 skipped (three template tests of `test_dist_factory.py` that need
the Track A templates in the default output root of this machine).

### 9.3 The loose end: the `init.json` files that differed

The worker's comparison roots are gone, so the question was answered on new material: which fields of `init.json`
can differ between two executions of the same computation.

- `A9_s0` and `A11_s0` in one root are the same computation executed twice (10.2); weights and per-event arrays are
  bit-identical. Their `init.json` differ in `build_seconds` (wall time of the build), in
  `sources_verified/start/row/timestamp` and `.../trained_on/source` (the *latest* registry row of the source is
  recorded: its time stamp and origin label change when the guards phase adds a row for the source in between), and
  in the name fields of `spec`. No content field differs: `n_params`, `init_info` with `kl_map`, `build_kwargs`,
  the hashes of the source's weights and of its validation array are equal.
- `model.pt` differs as a file between any two executions (`saved_utc`, the history with its wall times, the
  configuration with the run name) while the weights are identical. `sources_verified` records the file hash of
  the source's checkpoint (`model_sha256`, `row/checkpoint_sha256`) *and* the hash of its weights
  (`weights_sha256`). Hence, for a run whose source was rebuilt independently - the worker's case, A4n fitted to a
  rebuilt `A4_s0` - the two file hashes differ as well, and the weights hash and `row/val_nll_sha256` are the
  fields that must agree.

So the difference the worker saw is of the kind it assumed (time-dependent fields), with one refinement: next to
the time stamp, the checkpoint *file* hash of an independently rebuilt source differs by construction. A byte
comparison of `init.json` is not a test of reproducibility; the comparison has to be on `weights_sha256`, the
arrays and `kl_map`. Not blocking; a one-line note in `STATUS.md` suffices.

### 9.4 Nothing changes for the phases that have run

*By the syntax tree* (`a05c86e` -> `aab7aba`): in the driver only `phase_stage2`, `phase_warmstart_check`,
`stage2_preconditions`, `stage2_specs` changed and `_lr_net_or_none`, `_resolved`, `_reusable_check_record` are
new; 81 items are identical, among them the run list, every spec builder, the rules, `phase_warmstart_rerun`,
`phase_a2c`, `phase_guards`, `guard_targets`, `stage1_comparisons`. In the library `frozen_lr`, `step0_parity`,
`superseded` changed (and the docstring of `effective`), `rerun_not_in_force` and `superseded_recorded` are new;
`run_spec`, `fit_config`, `divergence_check` are identical. In the report `collect`, `initialisation_table`,
`markdown` changed; `_diagnosed`, `_kept_status`, `_lr_net_of_record` are new.

*By execution* (smoke, laptop):

- `--list`: SHA-256 `5d67b5e2...` as the worker states; its first 102 lines are the listing reviewed in section 4
  (`8762ba00...`), unchanged since `c4f39fd`.
- A finished smoke state was made with the `aab7aba` code and network warm starts of `fit_to` version 2 (as the
  job of record made them): 64 registry rows, 58 runs. Then the planned command (`warmstart-check warmstart-rerun
  a2c report`) with the `aab7aba` code: the 64 old registry lines remain a byte-identical prefix (80 lines after);
  14 of 14 warm starts rebuilt bit for bit; the 12 `kl_map` values and the 12 step-0 parities written down from
  the `a05c86e` run are reproduced to every printed digit (for example `A9n_s0` 0.06985222548246384 and
  +79.956 ± 6.337); the 14 re-runs are bit-identical to their originals; `lr_net` is decided again and stays 0.01;
  `A2c_s0` 18.120563, A2c - A2s +0.51 ± 0.24 and +0.21 ± 0.21 - the numbers of the `a05c86e` run.
- The same command issued again on the finished state: no fit starts, 14 records reused, the registry and all 736
  result files are byte-identical (logs and the GPU-time file aside).
- On the machine of record the check listed no run, so no `lr_net_after_rerun` exists and no supersession is
  recorded: `frozen_lr("net")` returns the value of `plr.json`, `effective` is the identity, and the pairs of the
  Stage-1 table are those of the registered runs. This is the first case of the B8-1 variation.

### 9.5 Remarks (none blocks)

- **Rm1.** `phase_warmstart_rerun` is unchanged and still works on the *recorded* map in two places: the comparator
  given to a re-run (`sup.get(...)`) and the second decision of `lr_net`, in which a pilot re-run that diverged
  "loses" although, by C8-4, its original stays in force. Both need a re-run to diverge; neither can occur on the
  machine of record (nothing was listed). To be aligned with C8-4 when R3 of section 10 touches the function.
- **Rm2.** PLAN 20 items 2 and 3 (divergence only for a non-finite final value or an unrecovered fit; escalation of
  an `lr_net` change without a column below the floor) are decisions taken after `aab7aba` and are not in it:
  criterion (i) is unchanged. They are requirement R3 of section 10.
- **Rm3.** The gate's recomputation (R6, R8 of section 7) includes the commit of the report. Seen here: a commit
  by another worker, touching no Track A file, landed between a report and the gate, and the gate refused with
  "differs from the report recomputed from the registered arrays (keys [..., 'git', ...])". This is as designed,
  and it has a consequence for the machine of record: Stage 2 needs a new commit there, so the Stage-1 report has
  to be issued again at that commit and the approval written for the new file. It must then be shown that the new
  `results.json` differs from the one the user saw in the `git` field only (requirement R9 of section 10).
- **Rm4.** The smoke state above differs from the state of the job of record in one respect: its original network
  runs already carry a step-0 parity record, because the `aab7aba` code writes one at build time. The check
  recomputes the parity of the old warm start in its own directory in both cases.

### 9.6 What was verified, and how

*By execution (laptop, smoke stage, scratch roots, snapshot of `aab7aba`):* the tests; the listing; the pristine
state, the planned command on it, and its re-issue; the C8-3 variations; the B8-1, B8-3 and C8-4 variations on
fabricated records; the planned command with two injected divergences and the gate on that state, step by step
(B8-2, C8-4); the Stage-2 probes of 10.6. All approval and diagnosis files used were reviewer fixtures in scratch
roots and were removed.

*By reading only:* the `lr_net`-changed branch of `warmstart-rerun` (never taken in smoke); the report's wording
for a diagnosed A2c seed beyond the lines quoted.

*Not verified:* anything on the H200. Whether replicate trainings there are bit-identical is still unknown; the
comparison of `A11_s0` / `A11_s1` with `A9_s0` / `A9_s1` (10.3) will show it.

## 10. Stage 2: review and requirements

Subject: `stage2_specs`, `STAGE2_MERGE`, `stage2_approval`, `stage2_preconditions`, `phase_stage2` as committed in
`aab7aba`, against AUDIT 4.0 / 4.1 and the user's decisions of PLAN 20. Stage 2 has not run anywhere.

### 10.1 Verdict

**The three runs that are coded (A11, A11k, A11n) are as the audit registers them. Stage 2 is nevertheless not
ready to run:** on the state of the machine of record the phase refuses (correctly), the user's decisions have no
representation in the gate, and nothing that Stage 2 is run for - the comparisons, the guards on its models, the
finalist rule, the "cleaner" test, A11p - is implemented. The requirements are in 10.5; none of them touches a
phase that has already run.

### 10.2 The runs as coded, against the registration

| Run | Registered (AUDIT 4.1) | As coded | Judgement |
|---|---|---|---|
| A11, seeds 0, 1, 2 | A2s plus every kept and replicated rung, joint refit (poly, T_A) | `component` with the merged arguments of the kept rungs (`STAGE2_MERGE`; for A9 equal to the arguments of its own spec, 10.6), `start` = the fitted A2s of the same seed (copy by name), polynomial provider, 4000 steps, k_train 16, the polynomial rate of record, comparator `A2s_s<seed>` | **[within]**. "Joint refit" from the fitted A2s is the procedure by which every rung was fitted; it adds no training to A11 that the rungs did not have. Starting from a rung's fit would add 4000 steps and is not what is coded. |
| A11k, seeds 0, 1 | the same with k_train = 64 | the A11 spec with `k_train=64`, comparator `A2s_s<seed>` | **[within]**; the comparison that isolates k_train (against `A11_s<seed>`) is missing from any report (10.5) |
| A11n, seeds 0, 1 | net version of A11 | `provider="net"`, `net_from` = the fitted `A11_s<seed>` (`fit_to` version 3, step-0 parity recorded), the network rate of record (B8-1), 4000 steps, comparator = the A2n of the same seed that is in force | **[within]** |
| A11p, seeds 0, 1 | pruning | recorded as "not implemented" | section 11 |
| finalist, "cleaner" | simplest within 1 paired SE of the best; cleaner: >= 3 better than the A0 value or >= 10 % fewer constants at equal NLL | not implemented; Stage-2 runs appear in no report | 10.4, 10.5 |
| guards | applied to kept Track A rungs (4.0) | `guard_targets()` covers the Stage-1 comparisons only | 10.5 |

Constants: with the user's content, A11 and A11k have 104 (the 101 of A2s, `logit_dh`, two halo scalars) - read
from the registered A9 of the machine of record (provider mask 102 in 44 rows, two scalars outside it).

Verified by execution (10.6): the merge refuses the kept list of the machine of record; with the content "A9" the
seven specs are as in the table; `A11_s0` is the same computation as `A9_s0`.

### 10.3 What the user's decisions change

1. **Content of A11.** `results.json` of the machine of record gives the kept-and-replicated list [A9, A9r] under
   both readings (the list is by the NLL rules; guards are separate tables). The gate requires the approved list to
   equal it, and `stage2_specs` then stops: A9 and A9r conflict on `far` ("decide A11 by hand"). This is the right
   behaviour of the code as it is - the combination is the user's decision - but the decision now exists (A9 only;
   A9r excluded) and has no place in the approval file. It needs one (R1).
2. **A11 with the content "A9" is A9.** Same factory arguments (`det_halo`, `far`, start A2s of the seed), same
   provider, seed, schedule; the step-0 evaluation that A9 has and A11 has not does not touch the training random
   streams (`train.fit` seeds itself and uses dedicated generators). `A11_s0` and `A11_s1` therefore repeat
   `A9_s0` and `A9_s1`: bit for bit in smoke on the laptop (10.6), and on the H200 if training there is
   reproducible, which has not been observed yet. Consequences: the two runs are to be made as registered (8
   minutes) and compared bit for bit with A9 - a reproducibility check of the machine of record that the campaign
   does not have so far; they are not a further replication of A9; only seed 2 is new information.
3. **The waiver.** A11 will fail G-region exactly as A9 does (it is the same model). The waiver is for the class
   `low_abar` only. The existing per-class arrays overlap (a hit can be deep and low-acceptance), so "G-region
   without `low_abar`" cannot be computed from them: a further class is needed, flagged* = deep or last ring or
   first / last z-bin, that is, flagged for a reason other than low acceptance alone (R6).
4. **The formula as fallback comparator.** Every Stage-2 model has to be paired with this machine's formula array,
   and both clauses of "cleaner" are against the formula (k = 101, 18.120407 on the machine of record) - the
   Stage-1 column `cleaner_by_constants` tested equal NLL against A2s, which is not the Stage-2 question.
   For orientation, from Stage 1: A9 is at -2.18 ± 1.26 against the formula with 104 constants, so A11 by itself
   meets neither clause; "cleaner" can only come from A11k (a further -0.8) or from A11p (k <= 90, that is at least
   14 coefficients dropped). This is the situation in which a pruning rule is most exposed to being tuned;
   section 11 is fixed without knowledge of how many coefficients pass.
5. **Guards on the Stage-2 models** (G-K, G-bulk, G-region, G-mass) with the guard code as fixed for the
   bottleneck (`dde1764`, bit-equality shown by its author; not part of this re-check).
6. **PLAN 20 items 2 and 3** change code that Stage 2 executes: criterion (i) of the divergence definition is still
   "any non-finite validation mean in the history" at `aab7aba` (the user: only a non-finite final value or an
   unrecovered fit; a recovered one is a warning with its count in the metadata), and `warmstart-rerun` still
   changes the network rate without escalation. The second is moot on the machine of record (no re-run was
   listed); the first can decide the fate of a Stage-2 fit.

### 10.4 Comparisons and the finalist rule, made mechanical

Every number through `provenance.paired_delta` on registered arrays of the machine of record.

| Comparison | Seeds | What it says | Rule attached |
|---|---|---|---|
| A11 - A2s | 0, 1, 2 | gain of the content against the base (registered comparator) | none new (the rung is already kept) |
| A11 - A9 | 0, 1 | reproducibility: maximum absolute per-event difference | must be 0; otherwise a finding for Gate 1 |
| A11 - A2c | 0, 1 | gain against the matched control (no control exists for seed 2: say so) | none |
| A11k - A11, A11k - A2s | 0, 1 | effect of k_train = 64; registered comparator | none; A11k is a candidate below |
| A11p - A11 | 0, 1 | acceptance (section 11) | equal NLL, U1, U2 |
| A11n - A2n (in force), A11n - A11 | 0, 1 | network column; polynomial bias of the final structure | none |
| each of them - formula array | all | fallback comparator | "cleaner" |

Strata as in Stage 1 (the two registered secondary columns and the short stratum), never as selection criteria
except where section 11 says so.

**Finalist [within], with one point for the user.** Candidates: the models with a countable set of constants -
A2s (101), A11 (104), A11k (104), A11p (104 - |Z|, only if accepted without hurting the short events). For each of
the seeds 0 and 1 the rule `sfm.stats.one_se_select` is applied to the candidates' registered arrays of that seed
(best = lowest mean; eligible if Δ < SE, strict; pairing by seed as 4.0 demands). A candidate is eligible if it is
eligible on both seeds; the finalist is the eligible candidate with the fewest constants, ties (A11, A11k) to the
lower two-seed mean. If no candidate is eligible on both seeds, there is no automatic finalist and the table goes
to the user. A11n is not a candidate (its constants are network weights; it measures the polynomial bias); the
same table is printed once more with A11n included, and **if that changes the selection - the network better than
every polynomial model by more than 1 SE on both seeds - the choice is the user's at Gate 1 [confirm]**.
Seed 2 of A11 is reported and selects nothing (no other candidate has it).

**"Cleaner" [within].** For the finalist F with k_F constants, against the formula array:
(c1) better by at least 3: Δ_0 <= -3, with the replication rule of 4.0 in its literal reading (ruling 5): Δ_1 <=
-1.5 and (Δ_0 + Δ_1)/2 <= -3; or
(c2) k_F <= 90 (10 % fewer than 101) and equal NLL on both seeds (Δ_s <= +1 SE_s and Δ_s < +1).
Both are printed per seed with their numbers. If neither holds, the report says in these words that the finalist is
not cleaner than the legacy formula and that the legacy formula remains the Track A baseline (PLAN 20).

### 10.5 Requirements for the worker

**R1 - content of A11 by recorded decision.** The approval file gains: `a11_content` (list of rungs), `excluded`
(rung -> reason, for every kept-and-replicated rung not in the content), `waivers` (list of {rung, guard, class,
basis, "subject to Gate 1"}). The gate refuses unless: the content is a subset of the kept-and-replicated list of
`results.json` under the approved reading; every other rung of that list has an exclusion with a reason; every
content rung whose guard block in `results.json` fails a guard has a waiver for exactly that guard, and no waiver
exists without such a failure; the content merges without conflict. `kept_and_replicated` stays as it is (it must
still equal the table). Content, exclusions and waivers go into `decisions.json` and into the head of the Stage-2
report. For the machine of record: content [A9], A9r excluded (user, PLAN 20), waiver {A9, G-region, low_abar}.

**R2 - runs.** A11 (0, 1, 2), A11k (0, 1), A11n (0, 1) as coded. Nothing in their specs changes. Before the first
k_train = 64 fit: the memory estimate against the cap of the machine; if it does not fit, stop and report (the
batch is part of T_A and is not to be changed).

**R3 - PLAN 20 items 2 and 3** in the divergence check and in `warmstart-rerun`, with tests on constructed
histories: a recovered non-finite value mid-run registers the run with a warning and the count in its metadata; a
non-finite final value, a frozen last window and a blow-up remain terminal. Every run registered so far must be
classified as before (none had a non-finite value: show it from the stored histories).

**R4 - Stage-2 guards.** Guard rows and G-region arrays for every Stage-2 run and its comparator, existing arrays
and markers reused, none rewritten. The per-run timing record of PLAN 21.

**R5 - Stage-2 report**, separate from the Stage-1 report (`results.json` and `RESULTS.md` of Stage 1 stay
byte-identical; the gate's recomputation must still pass after Stage 2, its guards and its report have run - a
re-issued `stage2` on a finished state starts no fit and is not refused). Content: the comparisons of 10.4; the
initialisation table for A11n (kl_map, step-0 parity, columns below the floor); convergence; warnings of R3; the
candidates table per seed and the finalist; "cleaner" (c1), (c2); the guard tables; the statement of 10.3 item 2
with the measured maximum difference; commit and clean flag.

**R6 - the waiver in the guard table.** G-region is printed as registered (it fails) and, in a separate line
headed as the user's waiver of PLAN 20, with the flagged class replaced by flagged* (10.3 item 3; new tagged
arrays under a new subset name and a new marker; the same rule: gain < 0 and at most 50 % of it from flagged*).
Never the word "passes" for G-region of a model with the halo; if the flagged* line fails as well, the failure is
not covered by the waiver and is reported as such. Applies to A11, A11k, A11p, A11n alike.

**R7 - A11p** exactly as section 11: the screen (its own phase or script, training events only, output files with
hashes), the factory argument for reduced degrees, the fits, the acceptance by the report. The screen runs after
`A11_s0` and `A11_s1` are registered and before any A11p fit; its table is written to disk and hashed before the
fits start, and the fits refuse a pruning set other than the hashed one.

**R8 - nothing that has run changes.** The real listing (`--list`) unchanged or its difference explained line by
line; specs, `fit_config`, `run_spec`'s training path, the rules and the Stage-1 report untouched; shown by
continuing a finished smoke state made with the present code: no fit starts, the registry gains no line, the
Stage-1 `results.json` is byte-identical apart from the commit fields.

**R9 - order, and the approval on the machine of record.** After the Stage-2 commit is on the machine: the
Stage-1 `report` is issued again (the gate binds the table to the commit, 9.5 Rm3); a key-by-key comparison shows
that the new `results.json` differs from the file the user saw in the `git` field only; the approval file names
the new SHA-256 and records the old one. The commit that carries section 11 precedes the first Stage-2 fit.
Then: `stage2` (fits) -> Stage-2 guards -> A11p screen -> A11p fits -> their guards -> Stage-2 report. No Stage-2
number is used to change a rule.

### 10.6 Verified by execution, and what the final re-check needs

*Executed now (smoke, laptop, snapshot of `aab7aba` as in section 9):*

- `stage2_specs` with the kept list of the machine of record, [A9, A9r]: "stage2: kept rungs conflict on far (True
  vs False); decide A11 by hand". With the content [A9]: seven specs - `A11_s0/1/2` (`det_halo`, `far`, start
  `A2s_s<seed>`, k_train 16, comparator `A2s_s<seed>`), `A11k_s0/1` (the same, k_train 64), `A11n_s0/1`
  (`net_from` the `A11_s<seed>`, comparator `A2n_s<seed>`).
- `A11_s0` against `A9_s0`: the specs differ in name, rung, class, `init_eval` and notes, the fit configurations
  in the name only. Fitted in a scratch root: the per-event validation arrays are identical (maximum absolute
  difference 0.0 on 14,950 events) and so is every tensor of the fitted state.
- The gate on a finished smoke state (nothing kept there, so Stage 2 is A11k alone): refused without an approval
  file; with a fixture approval `A11k_s0`, `A11k_s1` are fitted with K_train 64 and registered; issued again: no
  fit, not refused; the Stage-1 report issued again after Stage 2: `results.json` byte-identical (the Stage-2 runs
  appear nowhere in it); `stage2` a third time: accepted, no fit. The mechanics are idempotent as they stand; R5
  asks that they stay so once guards and a report for Stage 2 exist.

*For the final re-check of the Stage-2 commit I need:* the commit id and its difference against `aab7aba` and
against the guard commit; the test results; the hash of `--list`; the text of the approval file as it will be
placed on the machine of record (before it is placed); and I will run, in smoke on scratch copies: the continuation
of a finished state (R8); the gate with each refusal of R1 (no content, content not in the list, missing
exclusion, missing waiver, superfluous waiver, conflict, forged table) and a valid file; `stage2` twice (second
time no fit); `A11_s0` against `A9_s0` bit for bit; R3 on injected histories; the screen of section 11 on the
smoke A11 with the comparison against automatic differentiation, and a pruned fit; the Stage-2 report recomputed
from the arrays with numpy (candidates, finalist, both "cleaner" clauses, U1, U2, the flagged* line).

## 11. A11p specification (written before any Stage-2 result exists)

Fixed on 26 Nov 2026. No Stage-2 run exists at this time (orchestrator's statement; the laptop's copy of the
machine of record has no approval file and no A11 row in its registry), and nothing below was chosen with
reference to a Stage-2 result. (The smoke fits of 10.6 - 40 steps in scratch roots - are code tests and carry
no information about Stage 2.) The Stage-1 numbers that were looked at are listed in 11.10; where one of them was
known before a choice was made, the choice says so. Each choice is marked **[within]** (within the
pre-registration) or **[confirm]** (needs the user's confirmation). Units: 1e-4 nat per event unless written.

Registered text (AUDIT 4.1): "pruning: drop the highest-degree coefficients whose removal costs < 0.2 by the
diagonal Fisher information on training events, refit; accepted at equal NLL", seeds 0, 1. User's addition
(PLAN 20): the short-event stratum must not be hurt; A11p is to determine systematically which parameters of A11
can be removed without hurting the short events.

### 11.1 Objects

- `A11_s`, s = 0, 1: the fitted polynomial models of Stage 2 (10.2). With the user's content (A9 only) they have
  104 constants: the 101 of A2s, the row `logit_dh` (degree 0) and the two scalars of the detector-frame halo.
- Provider rows: raw_i(x) = sum_{k=0..d_i} c_ik x^k with x = (ln T - v0)/vs in [-1, 1] - the monomial basis in which
  `PolyProvider` stores and trains the coefficients (`coef * mask`). In the A9 structure 14 rows have degree 3
  (`zs, log_w1, log_ell, log_w2, kappa, log_sig, log_R, logit_1, logit_2, logit_sp, logit_tr, logit_far,
  logit_end, logit_th`), 8 rows degree 2 (`s_sig, s_R, s_lam, s_1, s_2, sp_z, log_sp_sz, log_sp_sr`) and 22 rows
  degree 0. **Candidates are the 58 coefficients with k >= 1** (14 x 3 + 8 x 2); the code must assert this count.
- Objective: L(c) = (1/n) sum_e l_e(c) over the n = 69,783 training events, l_e the per-event NLL as trained (the
  energy-weighted hit term plus the normalisation term), evaluated at fixed fold points with
  `sfm.metric.test_nll(model, train, K=16, deterministic_sum=True)` (seed 12345, batch 128, inside
  `deterministic()`) - the estimator `fisher_k_a6b` already uses. Per-event values are differenced and summed in
  float64. L^S is the same mean over the short training events S_tr = {zb < 1221 mm}, n_S = 678,
  f_tr = 678 / 69,783 = 0.009716; L = f_tr L^S + (1 - f_tr) L^L holds exactly.

### 11.2 The Fisher quantity **[within]**

For candidate j = (i, k) of the fitted model, with c the fitted coefficient vector and e_j the unit vector:

    h_j   = max(0.1 |c_j|, 1e-3)
    H_j   = [ L(c + h_j e_j) - 2 L(c) + L(c - h_j e_j) ] / h_j^2          (observed information per event)
    g_j   = [ L(c + h_j e_j) - L(c - h_j e_j) ] / (2 h_j)                 (reported only)
    Q_j   = (1/2) |H_j| c_j^2                                             (predicted cost of removal, nat per event)

and H^S_j, Q^S_j by the same three evaluations restricted to S_tr (no further model evaluation is needed: the
per-event arrays are summed over the stratum). One base evaluation and two per candidate: 117 passes over the
training set per seed.

Why the diagonal of the *observed* information, in the stored parametrisation:

1. The registered criterion is a cost in NLL units ("removal costs < 0.2"). Setting c_j to zero with the other
   coefficients fixed changes the objective by -g_j c_j + (1/2) H_j c_j^2 + O(c_j^3). The second-order term with the
   diagonal curvature is the saliency of optimal-brain-damage pruning; it is what "cost by the diagonal Fisher
   information" computes when the information is the curvature of the objective.
2. The expected-information estimator by squared scores is not available here. The objective is an
   energy-weighted pseudo-likelihood: under a rescaling of the hit weights by a, the curvature scales with a and the
   mean squared score with a^2, so the information identity does not hold and (1/2) F_j c_j^2 would not be in the
   units of the table. The campaign decided the same for the PySR audit (PLAN 17.1) and for A6b (ruling 15,
   section 3).
3. |H_j| instead of H_j: a curvature that is not positive gives no prediction; with the absolute value a
   coefficient without effect (H_j near zero with either sign) passes and a coefficient in a direction of
   resolved negative curvature does not. The sign of H_j is printed.
4. The first-order term is left out of the decision (the fit is the last iterate of a stochastic optimiser, so
   g_j is small but not zero); -g_j c_j is printed next to Q_j.

Numerical resolution: the per-event values are float32 near 18 (spacing 1.9e-6); the rounding noise of Q_j is about
0.5 (c_j/h_j)^2 x 9e-9 nat = 0.005 units on all events and 0.05 units on the short stratum at h_j = 0.1 |c_j| -
small against the thresholds 0.2 and 10.3 below. A unit test must compare H_j with the exact second derivative by
automatic differentiation on a fixed subset of events for at least three coefficients (agreement within 2 %).

The quantity depends on the parametrisation (monomials in x, raw scale of each row, reference component of the
logits). It is invariant under a rescaling of a coefficient, not under a change of basis. Because x^3 and x (and
x^2 and 1) are correlated on [-1, 1], the cost at fixed lower coefficients is larger than the cost after the lower
coefficients have adapted: the screen errs towards keeping coefficients. A profiled cost (Schur complement within a
row) would not be the *diagonal* information and is not used.

**Units of the threshold [within]:** every number of AUDIT 4.0 / 4.1 is in 1e-4 nat per event of the mean NLL, so
"< 0.2" is Q_j < 0.2 x 1e-4 nat per training event. For the record, the other conceivable reading - 0.2 nat on the
summed training NLL - would be 0.029 units, seven times stricter; it has no statistical meaning for an
energy-weighted sum and is not adopted.

### 11.3 "Highest-degree coefficients" **[within]**

Per row, from the top: the leading coefficient c_{i,d_i} is dropped if it passes; then, and only then, the next
lower one is examined; the row stops at the first coefficient that does not pass. The constant (k = 0) is never a
candidate, so the 22 degree-0 rows (`logit_dh` among them) and the two halo scalars are never touched: **A11p lowers
polynomial degrees in the momentum variable; it cannot remove a component or a parameter that does not depend on
momentum.** A row whose coefficients all pass becomes a constant. Readings not adopted: only one coefficient per
row (the registered text has the plural and no such limit); any coefficient regardless of order (polynomials with
gaps; contradicts "highest-degree").

### 11.4 One at a time, both seeds, one shot **[within]**

- Each candidate is judged by its own Q_j, all evaluated once at the fitted A11 (no re-evaluation after a drop):
  that is what the diagonal means. The accumulated cost is controlled by the registered sequel - refit and
  acceptance - and not by a cap; a cap or a greedy budget would be a rule the registration does not contain.
- The screen is run on `A11_s0` and on `A11_s1`. A coefficient passes only if it passes on **both** seeds. One
  pruned structure results, with one number of constants, fitted on both seeds; a per-seed structure would give two
  different models under one name. (Choice among readings; the stricter one is taken.)
- One shot: one pruning set, one fit per seed, no second attempt with another set. If no coefficient passes, A11p
  is recorded as "no coefficient passes the screen" and nothing is fitted.

Reported with the set, deciding nothing: sum of Q_j over the dropped set per seed (the predicted accumulated cost
under the diagonal approximation), and the realised joint cost before any refit on the training events,
J = L(c with the dropped set at zero) - L(c), with J^S (one further pass per seed).

### 11.5 The refit **[within]**, with the alternative named

`A11p_s` (s = 0, 1) is the pruned structure fitted **by the procedure of A11 itself**: start = the fitted A2s of
the same seed, coefficients copied by name up to the reduced degrees, T_A (4000 steps, k_train 16, the polynomial
learning rate of record), seed s, comparator `A11_s`, step-0 row registered (`init_eval`). Reason: `A11p_s` and
`A11_s` then differ in the structure alone - same start, same schedule, same seed, same minibatch sequence - and
their paired difference contains no continued-training term. Stage 1 measured that term: -0.16 ± 0.12 on all
events and about -12 on the short events (A2c - A2s), so it is of the size of the effects A11p is asked to resolve
on the stratum. "Refit" in the row of A11p is read as in the row of A11 ("joint refit (poly, T_A)").

Alternative, not adopted: continue from the fitted A11 with the dropped coefficients at zero. It is the more usual
meaning of pruning, but the comparison with A11 then needs a matched control (A11 continued unchanged for T_A, two
further fits, not registered) - **[confirm]** if the user prefers it.

Implementation requirements: the factory refuses a `degrees` override for legacy rows; a new argument (for example
`prune={row: degree}`) is needed. The call without it must build the A11 model bit for bit; the dropped
coefficients are zero and stay zero (mask), `n_params()` = 104 - |Z|; `load_run` rebuilds the pruned structure
from the stored arguments; tests for all four.

### 11.6 Acceptance

**Registered [within].** With d_e = nll_e(`A11p_s`) - nll_e(`A11_s`) on the registered validation arrays (K = 64,
n = 14,950, machine of record, `provenance.paired_delta`), mean Δ_s and paired SE_s: A11p is **accepted at equal
NLL** if on both seeds Δ_s <= +1 SE_s and Δ_s < +1 (AUDIT 4.0).

**Short events [confirm] - the user's addition made mechanical.** One principle, stated once: *the short events may
take at most half of each registered tolerance*. It enters in two places.

(a) In the screen. A coefficient passes only if, on both seeds, also

    f_tr Q^S_j < 0.1 x 1e-4 nat          (equivalently Q^S_j < 10.29 units per short training event)

that is, its predicted cost on the short events, counted in the mean over all events, is below half the registered
threshold. (The registered condition alone bounds this contribution only by the full 0.2.) The table states both
sets: Z_0 by the registered condition alone and Z with the addition; Z_0 minus Z are the coefficients that the
short events veto. A11p is fitted with Z. If Z differs from Z_0, the set Z_0 is recorded and not fitted unless the
user asks for it (two further fits).

(b) At acceptance, on the short validation events S = {zb < 1221 mm}, n_S = 166, f = 166 / 14,950 = 0.011104, with
mean Δ^S_s and SE^S_s of d_e over S. On both seeds:

    U1 (size):     Δ^S_s + 2 SE^S_s  <  M,     M = 0.5 / f = 45.03 units
    U2 (breadth):  N_s = #{ e in S : d_e > 1 unit }  <=  95

U1 is a non-inferiority test: the one-sided 97.5 % bound of the stratum mean must lie below the margin at which
the short events alone would use half of the absolute bound (+1) of the equal-NLL rule. U2 is a sign test with a
relevance threshold: under "no more than half of the short events are worse by more than 1e-4 nat", N_s is at most
binomial(166, 1/2), and P(N > 95) = 0.026. U1 guards against a few events with large losses, U2 against a broad
small shift; U2 does not depend on the tails, which matter on this stratum (11.8).

Outcome: "accepted" = the registered condition; "accepted without hurting the short events" = registered and U1
and U2 on both seeds. Only the second makes A11p a candidate for the finalist (10.4); the first alone is reported
as "equal NLL overall, short events hurt".

Why not "within 1 SE" on the stratum: the event-paired SE of 166 events describes the sampling of events for two
given fits, not the variation between fits. Two fits of the same structure with different seeds differ there by
five of these SE (11.10), so a 1-SE condition would be decided by the seed. A fixed margin and a requirement on
both seeds do not have this defect; the same-seed pairing of 11.5 removes most of the fit-to-fit variation from d_e.

What the margin means, for the user's decision: M = 45 is twice the degradation of the short events by the kept
rung itself against the matched control (11.10) and four times the seed-to-seed difference. A smaller share is the
user's choice - the principle has one number: at share x the screen threshold is x x 0.2 / f_tr and M = x / f
(x = 1/2 proposed; x = 1/4 gives 5.1 and 22.5). The share 1/2 and both conditions were fixed before the
illustration of 11.10 was computed; the relevance threshold of U2 (1 unit instead of 0) was fixed after the
Stage-1 medians and sign counts of the stratum had been seen, and changes none of the Stage-1 verdicts shown there.

### 11.7 What the worker delivers

1. Per seed a table of the 58 candidates: row, k, c_j, h_j, H_j, Q_j, -g_j c_j, H^S_j, Q^S_j, f_tr Q^S_j, the
   two pass flags; then the pass on both seeds, Z_0, Z, the resulting degree of every row, k = 104 - |Z|.
2. Sum of Q_j, J and J^S per seed (11.4).
3. The fits `A11p_s0`, `A11p_s1` (and their step-0 rows), their paired differences against `A11_s`, A2s, the
   formula array and A2c of the same seed, on all events, on the registered secondary strata and on S; Δ_s, SE_s,
   Δ^S_s, SE^S_s, N_s, and the three verdicts (registered, U1, U2) with the numbers they were decided on.
4. The sentence that answers the user's question: "the coefficients of Z can be removed from A11 without hurting
   the short events (within the margins of 11.6)" or "cannot", and the list Z_0 minus Z.

For orientation, not a target: the "cleaner" clause by constants needs k <= 90 (10.4), that is |Z| >= 14. The
screen does not know this number, and the set is not to be enlarged or reduced towards it.

### 11.8 What A11p may and may not conclude about A9r and the short events

- A9r differs from A9 by a removed component: the far halo, that is the row `logit_far` (four coefficients) and
  two rows without momentum dependence, six constants (104 to 98; read from the two registered models). A11p
  never removes a component (11.3); the most it can do to the far halo is to make its weight independent of
  momentum (three coefficients). It therefore neither tests nor reproduces the change that A9r made.
- The degradation of the short events by A9r is not a property of the stratum that A11p could confirm. PLAN 20
  quotes +91.9 ± 67.2: that is A9r - A2s on seed 0; against A9 itself it is +83.9 ± 62.9. Of these 83.9 units
  one event contributes 62; the median is -1.3, 74 of 166 events are worse
  by more than one unit, and without the three largest |d_e| the mean is +12.2. Nothing is resolved about the
  class; the "1.4 SE" is a statement about one event.
- A11p may conclude: which momentum coefficients the short events do not need (Z), which they veto (Z_0 minus Z,
  with Q^S_j), and whether the pruned model leaves the stratum within the margins of 11.6 relative to A11.
- A11p may not conclude: that A9r's degradation is real or not; that the far halo is needed by the short events
  (a large Q^S of the `logit_far` coefficients would be suggestive of momentum dependence of its weight, not of
  the need for the component); that the short events are described well - every condition is relative to A11.

### 11.9 Summary of the choices

| Choice | Status |
|---|---|
| observed information (curvature of the training objective) on the diagonal, stored monomial parametrisation, central second difference at fixed fold points, K = 16, all training events | [within] |
| cost Q_j = (1/2) abs(H_j) c_j^2; first-order term reported only | [within] |
| threshold 0.2 = 0.2 x 1e-4 nat per training event | [within] |
| candidates: coefficients with k >= 1; per row from the top, stop at the first failure; constants never | [within] |
| each coefficient judged alone, once, at the fitted A11; no cap on the sum; one shot | [within] |
| screen on `A11_s0` and `A11_s1`, pass on both; one structure for both seeds | [within] (choice among readings, the stricter) |
| refit = the A11 procedure on the pruned structure (start A2s of the seed, T_A) | [within]; continuing from the fitted A11 with a matched control: [confirm] |
| acceptance: equal NLL against `A11_s` on both seeds | [within] |
| short events: screen condition f_tr Q^S_j < 0.1; U1 with M = 0.5 / f; U2 with N <= 95; share 1/2; failure of U1 or U2 removes A11p from the finalist candidates | [confirm] |
| if Z differs from Z_0: Z is fitted, Z_0 recorded and not fitted | [confirm] |

### 11.10 Stage-1 numbers looked at (machine of record, validation; none from Stage 2)

From PLAN 19 / 20 and `RESULTS.md`: the Stage-1 table, the guard tables of A9 and the short-stratum rows. From the
registered arrays (reviewer's computation; short stratum = 166 events):

| Pair | All events | Short stratum | Median | Worse by > 1 unit | U1 | U2 |
|---|---|---|---|---|---|---|
| A2c - A2s, seed 0 / 1 | -0.16 ± 0.12 / -0.13 ± 0.12 | -12.14 ± 2.40 / -11.55 ± 2.33 | -7.4 (seed 0) | 53 (seed 0) | pass | pass |
| A2s_s1 - A2s_s0 (same structure, other seed) | | -11.21 ± 2.32 | | | | |
| A9_s1 - A9_s0 (same structure, other seed) | | -9.00 ± 2.47 | | | | |
| A9 - A2s, seed 0 / 1 | -4.67 ± 0.88 / -4.66 ± 0.89 | +8.04 ± 7.24 / +10.25 ± 7.31 | +5.1 / +7.5 | 91 / 93 | pass | pass |
| **A9 - A2c, seed 0 / 1** | | **+20.18 ± 7.73 / +21.80 ± 7.77** | +14.2 / +17.5 | 106 / 107 | pass | **fail** |
| A7 - A2c, seed 0 | | +22.62 ± 7.13 | +5.9 | 92 | pass | pass |
| A7 - A7s (nested pair, same start) | | +0.31 ± 1.22 | 0.0 | 71 | pass | pass |
| A7l - A2c | | +0.99 ± 2.09 | +0.7 | 80 | pass | pass |
| A8c - A2c | | -2.48 ± 1.20 | -0.5 | 64 | pass | pass |
| A8 - A7 | | +1.57 ± 11.20 | -3.0 | 77 | pass | pass |
| A78 - A7 | | +42.93 ± 14.49 | +2.2 | 87 | fail | pass |
| A3x - A2c | | +46.54 ± 9.25 | +12.5 | 107 | fail | fail |
| A9r - A9, seed 0 / 1 | | +83.86 ± 62.94 / +83.37 ± 62.52 | -1.3 / -0.8 | 74 / 75 | fail | pass |

Also seen: A8 - A2c +24.20 ± 10.43, A7s - A2c +22.32 ± 7.40, A78 - A2c +65.56 ± 18.38, A12 - A2c -131.21 ± 50.83,
A9r - A2c +104.04 ± 68.00 (short stratum, seed 0); A2s_s0 on the stratum: mean NLL 19.9155, sd 3.88.

The last two columns apply the conditions of 11.6 to existing pairs, as an illustration of what they separate:
nested pairs with the same start pass; structures with a resolved loss on the stratum fail one or both.

**One of these numbers is a finding of its own, outside this specification** (for the user and Gate 1): against the
matched control A2c - the base continued with the schedule the rungs have - the kept rung A9 is worse on the short
events by +20.2 ± 7.7 and +21.8 ± 7.8 (2.6 and 2.8 SE; 106 and 107 of 166 events worse by more than one unit).
The Stage-1 table shows +8.0 ± 7.2 against A2s because A2s itself is 12 units worse than A2c on this stratum. A7,
A7s and A8 show the same +22 to +24. The conditions of 11.6 are relative to A11 and cannot repair this; whether it
matters for the finalist is not for A11p to decide.

## 12. Check of the short-event diagnostic (`short_events/SHORT_EVENTS.md`, commit `2c3c8db`)

Date: 26 Nov 2026. Subject: the diagnostic the user asked for in PLAN 23 item 1, on the finding of 11.10 (A9 worse
than the control A2c on the 166 short validation events). Everything below is from the registered arrays of the
machine of record as copied to the laptop, on the CPU, with the reviewer's own code (nothing imported from the
diagnostic); no model was evaluated, nothing trained, the test split not opened. Units: 1e-4 nat per event,
mean ± event-paired SE. The scratch directory of sections 9 to 11 was cleared again in the meantime; the scripts of
this section are in a new one.

### 12.1 Ruling on the user's criterion

**"No physical bug specific to the halo" holds: the diagnostic shows no defect and this check finds none. Stage 2
can proceed, with the finding recorded for Gate 1 (text in 12.4).**

What is established, and what is not:

- *Established.* The numbers of the diagnostic are right (12.2). The shift is reproducible, not a fold effect, lies in
  the hit term at deep, wide hits, and the normalisation term favours A9. Rungs without any halo code show a shift
  of the same size against A2c (A7, A7s, A4). No implementation defect: the recomputed decomposition equals the
  guard arrays stored on the machine of record, values are finite, the normaliser lies in (0, 1].
- *Not established.* That the cause is common to these rungs. The diagnostic's sentences "nothing in it is specific
  to the halo" and "A9 behaves like the null rungs on the same events" are true of the stratum mean only (12.3 a);
  its explanation by the deep last-ring mass covers a fifth of A9's shift (12.3 c); a halo-specific pathway - the
  detector halo taking over part of the far-halo weight - is named by the diagnostic itself and is untested. If it
  is the cause, it is a modelling trade-off (20 units on 1.1 % of the events, 0.22 on the mean, against 4.8 on the
  rest), not a bug. Two zero-training checks would settle it and belong to Gate 1 (12.4).

### 12.2 Spot-checks

| Quantity (short events unless said) | Diagnostic | This check |
|---|---|---|
| A9 - A2c, seed 0 / 1 | +20.18 ± 7.73 / +21.80 ± 7.77 | +20.18 ± 7.73 / +21.80 ± 7.77; others -4.78 ± 0.89 / -4.82 ± 0.90 |
| per-event correlation of the two seed pairs | 0.999 | 0.9993 |
| A9 - A7, seed 0 / 1 | -2.44 ± 6.80 / +0.21 ± 6.84 | the same; medians +5.0 / +4.5 |
| A9 - A8, seed 0 / 1 | -4.02 ± 14.20 / -3.53 ± 14.23 | the same; medians +6.0 / +6.4 |
| A7 - A2c, A8 - A2c, A4 - A2c (seed 0 / 1) | +22.62 / +21.59, +24.20 / +25.33, +21.83 / +20.17 | the same |
| A2s doubled schedule, seed 0: x2 - A2s | -44.3 ± 5.6; others +0.70 ± 0.22 | -44.31 ± 5.59; others +0.70 ± 0.22; median -20.3 |
| the same, seed 1 | -0.7 ± 4.1 | -0.71 ± 4.05; others +0.07 ± 0.24 |
| A2c - A2s, seed 0 / 1 | -12.14 ± 2.40 / -11.55 ± 2.33 | the same |
| seed offsets: A2s_s1 - A2s_s0, A2c_s1 - A2c_s0, A9_s1 - A9_s0 | -11.21, -10.62, -9.00 | the same |
| network column: A9n - A2n, A7n - A2n, A8n - A2n | +19.38 ± 12.37, +28.35 ± 8.98, +48.75 ± 11.35 | the same |
| K = 1024: A9 - A2s, A9 - A7 (seed 0) | +7.95 ± 7.25, -2.64 ± 6.81 | the same, from the stored K = 1024 arrays |
| split of A9 - A2s (seed 0): normalisation / hit term | -2.80 ± 1.49 / +10.84 ± 7.20 | the same, **from the G-region arrays stored by the guards phase** (not used by the diagnostic); seed 1: -2.81 ± 1.49 / +13.05 ± 7.27 |
| split of A9 - A7 (seed 0): normalisation / hit / last ring | -3.12 ± 1.31 / +0.68 ± 6.76 / -4.42 ± 2.30 | the same, from the stored arrays; identity with the registered difference to 1.4e-5 per event |
| A9r - A9: normalisation / hit | +1.32 ± 0.38 / +82.54 ± 62.92 | the same, from the stored arrays |
| A12 - A2c, last-ring hits | -217.5 ± 46.6 | stored arrays: A12 - A2s -221.45 ± 47.62; with the diagnostic's A2s - A2c last ring (+3.91) that is -217.5 |

The split of A9 - A2c itself (-3.17 / +23.35) needs A2c, which has no guard arrays; it follows from the verified
A9 - A2s and the diagnostic's A2c - A2s (+0.37 / -12.51), whose recomputation agrees with the stored arrays in
every pair that could be compared here (A9 - A2s, A9 - A7, A9r - A9, and the last ring of A12 below). Not recomputed by me: the per-hit regional
tables, the masses, the parameter moves.

### 12.3 The reasoning

**(a) "Shared with A7 / A8 / the network column, hence not specific to the halo."** The step holds for the size of
the mean and fails for the events. Per-event shifts against A2c on the 166 short events (seed 0 / seed 1):

| Rung - A2c | Mean | 10 % trimmed mean | Median | Worse by > 1 unit | Share of the mean in the 5 largest abs(d) | Correlation with A9's shift (Pearson / Spearman) |
|---|---|---|---|---|---|---|
| A9 | +20.2 / +21.8 | +17.5 / +18.9 | +14.2 / +17.5 | **106 / 107** | +3.1 | 1 |
| A7 | +22.6 / +21.6 | +19.3 / +18.9 | +5.9 / +4.5 | 92 / 90 | +0.6 | +0.58 / +0.34 |
| A8 | +24.2 / +25.3 | **+5.9 / +6.5** | -1.7 / -2.5 | 74 / 76 | **+17.6** | **-0.20 / -0.08** |
| A4 | +21.8 / +20.2 | +14.1 / +12.3 | +10.7 / +10.4 | 97 / 93 | +6.3 | +0.46 / -0.02 |
| A2s (the start of all of them) | +12.1 | +9.3 | +7.4 | 104 | +3.2 | +0.35 / +0.20 |
| A9r | +104.0 | +15.5 | +9.0 | 92 | +76.4 | +0.69 / +0.68 |
| A12 | -131.2 | **0.0** | +0.7 | 82 | -84.7 | +0.04 / -0.15 |
| A2s doubled schedule | -32.2 | -30.4 | -13.0 | 59 | -2.5 | -0.25 / -0.35 |
| A8c | -2.5 | -2.1 | -0.5 | 64 | | +0.17 / +0.02 |
| A7l | +1.0 | +2.5 | +0.7 | 80 | | +0.35 / +0.30 |

Four means between +20 and +25 come from four different event patterns. A8's is five events (trimmed mean +6, more
events better than worse) and is uncorrelated with A9's; A7's is intermediate; A9's is the broadest - the only one of
the four rungs A9, A7, A8, A4 that fails a sign test on both seeds (limit 95). About half of that breadth is A2c's own broad gain over the
common start (A2s against A2c: 104 events worse); against A2s, A9 has 91 and 93 events worse. So: the *size* of the
shift is no evidence against the halo, since rungs without it reach the same size; equal means are no evidence of a
common cause either. And the summary sentence "every change of structure started from A2s shows the same shift" is
not what the diagnostic's own cluster table says (A8c, A7l at zero; A3x, A78 at +47, +66).

**(b) The network column** supports "not specific to the polynomial provider" and nothing more: its SEs are 9 to 12
and its base A2n is itself -43 ± 16 against A2s on this stratum.

**(c) "The ordering follows the deep last-ring mass": mechanism or correlation?** Both, for different parts.
For the last-ring hits it is an identity and it checks: the short events have 7.0 % of their energy in the last
ring, so a change of ln density by x per cent there moves the stratum by 7.0 x units - A12 (+44.5 % of mass, 36.8 %
in ln): 258 predicted, -217.5 ± 46.6 found; A7 (-1.65 %): 11.6 against +8.7 ± 4.0; A9 (-1.30 %): 9.1 against
+4.2 ± 4.1. But for A9 the
last ring is a fifth of the hit-term shift (+4.2 of +23.4; against its start A2s it is +0.3 ± 3.9, nothing); the
rest sits at r = 30 to 663 mm, where the diagnostic's own mass column shows no relation with the outcome (deep-wide
mass: A9 -0.04 %, A7 +0.29 %, doubled schedule +0.81 %). And the seven-point ordering is an ordering of *means*:
with trimmed means A12 is at 0.0 and A9r at +15.5 - the extremes of the table are a handful of events with energy
in the last ring. The last-ring mass explains the heavy tail of the stratum, not the broad shift of A9.

**(d) "The other 14,784 events barely constrain that tail."** Not in energy: the others hold 95 % of all energy at
z' >= 300 mm, r >= 200 mm (1096 event-equivalents against 61), 92 % at z' >= 600 mm, r >= 200 mm, and two thirds of
the last-ring energy. What is true is a statement about leverage. Per event the short events carry 36.8 % of
their energy in that region (others 7.4 %), 25.6 % at z' >= 600 mm, r >= 200 mm (others 3.3 %), 7.0 % in the last
ring (others 0.17 %); and on the others the terms compensate. From the diagnostic's table (`q_deepwide.json`):

| Pair | Others: deep-wide hits | Others: all other hits | Short: deep-wide hits |
|---|---|---|---|
| A2s doubled schedule - A2c, seed 0 | -5.76 ± 0.08 | +6.61 ± 0.16 | -34.6 ± 3.4 |
| A7 - A2c | -2.10 ± 0.07 | +1.41 ± 0.23 | +29.6 ± 5.5 |
| A8 - A2c | -1.83 ± 0.18 | +1.83 ± 0.18 | +23.5 ± 10.3 |
| A9 - A2c | +0.33 ± 0.13 | -4.98 ± 0.86 | +25.4 ± 6.2 |

A redistribution worth ±6 units inside the model costs the others 0.7 in total and moves the short events by -44;
in A7 and A8 the deep, wide hits of the others *gain* while those of the short events lose, so the two populations
sit in different parts of the same region. The model has directions along which the objective is flat because the
bulk's own terms cancel, and the short stratum reads those directions with a gain of 37 units per 1 % of density.
A9's +21 is 0.7 % of density at the short events' deep, wide hits.

**(e) The doubled schedule** moves the stratum on one seed (-44.3 ± 5.6) and not on the other (-0.7 ± 4.1). It is
evidence that the level of the base structure on this stratum is not reproducible between trainings, not of a
schedule effect. The continued-training step A2c - A2s is the opposite case: -12 on both seeds with the same events.

**(f) "+21 is about two run-to-run standard deviations."** The 7.3 is almost entirely an offset between seed 0
and seed 1 that every polynomial rung shares (-9 to -13) and that cancels in a same-seed pair; it is not the noise
of the comparison. The comparison itself reproduces to 1.6 units between the seed pairs. The useful statement is
the third row of that table: unrelated structure changes that are null elsewhere span 0 to +25.

**(g) Checked for a defect by the diagnostic, and adequate:** recomputation against the registered arrays, finite
values, normaliser, monotone cumulative profile, stored mass monitors, K dependence. One limit: these compare the
model code with itself. Whether the detector-halo component's mass in front of zb and its density in deep, wide
cells are *right* is a matter of independent quadrature, which is Gate 1's method. The normalisation term gives a
place to look: it is -18.3 for the 22 events with zb < 600 mm (A9 has 0.18 % less mass in front of zb there) and
about -1 for the other short events.

### 12.4 Text for Gate 1 (for the Stage-2 record and the plan)

> **Short events (zb < 1221 mm; 166 of 14,950 validation events).** Against the matched control A2c, A9 - and
> therefore A11 - is worse on this stratum by +20.2 ± 7.7 (seed 0) and +21.8 ± 7.8 (seed 1), 106 and 107 events
> worse by more than 1e-4 nat. The shift reproduces between the seed pairs (per-event correlation 0.999) and at
> K = 1024, lies in the hit term (+23.4 ± 7.7; the normalisation term is -3.2 ± 1.5 in A9's favour) at hits with
> z' >= 300 mm and r >= 200 mm, and amounts to 0.7 % of model density there. It costs 0.22 on the overall mean and is
> contained in A9's -4.5 against A2c. A diagnostic on the stored arrays (`results/m2a_dist/short_events/`) and its
> independent check (`REVIEW.md` section 12) found no implementation defect. The size is not specific to the halo:
> A7, A7s and A4 are at +20 to +23 against A2c without one. The event pattern is A9's own (correlation with A7's
> shift 0.58, with A8's -0.20; A9's is the broadest), and one halo-specific pathway - the detector halo taking over
> far-halo weight that also served deep, wide hits - is plausible and untested. **Open for Gate 1, both without
> training:** (i) independent quadrature of the detector-halo component: its mass in front of zb for short events
> (zb from 10 to 1221 mm) and its density in deep, wide cells; (ii) the difference of ln density between A11 and A2c
> at the short events' deep hits, split by component (shower, far halo, detector halo).
>
> **The stratum as a yardstick.** The short events carry 37 % of their energy at z' >= 300 mm, r >= 200 mm (the
> others 7 %) and 7 % in the last ring (the others 0.2 %): 1 % of model density there is 37 units of the stratum
> mean, respectively 7. The model can move density in that region at almost no cost on the other 14,784 events,
> whose own terms compensate (A2s with a doubled schedule, seed 0: -5.8 and +6.6 on the others, net +0.7, and -44 on
> the short events; seed 1: -0.7). The stratum mean therefore moves by about 10 units between seeds (the same for
> every polynomial rung, cancelling in same-seed pairs), by -12 under continued training of the unchanged structure
> (both seeds), by 0 to +25 under structure changes that are null elsewhere, and by -44 or 0 under a doubled
> schedule. A2c is a reproducible reference, not a privileged one. Differences on this stratum mean something only
> as same-seed, same-start, same-schedule pairs; their means are heavy-tailed (in A12, A9r and A8 five events carry
> 65 to 75 % of the mean) and are to be read with the median and the count of events worse. G-bulk excludes exactly
> this stratum, so no guard covers it.

### 12.5 Bearing on the A11p conditions U1 and U2

No change to the thresholds the user confirmed (screen below 10.3; U1 below 45; U2 at most 95 of 166). Changing
them now, with the Stage-1 patterns in view, would be tuning. Four things for the record:

1. U1 and U2 compare `A11p_s` with `A11_s` of the same seed, start and schedule - the one kind of comparison that
   the diagnostic shows to be reproducible on this stratum. The choice of 11.5 (refit from A2s, not continued from
   A11) matters more than it seemed: a continued-training term alone is worth 12 units here.
2. In such pairs the two seeds are near-copies (per-event correlation 0.99 and above in every pair of the
   diagnostic's table 2.2). "On both seeds" is in effect one test: its level is that of a single one (2.5 % for U1,
   2.6 % for U2), not its square.
3. Structure changes that are null on the other events have moved this stratum by 0 (A8c, A7l), +20 (A7, A4: pass
   U1; A4 fails U2 on one seed), +47 and +66 (A3x, A78: fail U1). A pruned model can therefore fail with no visible
   change elsewhere - that is what the conditions are for - and a pass certifies only "not worse than A11 within the
   margin". A11 itself is 20 units above A2c, and the margin of 45 admits a further shift of that size (+20 ± 7
   gives 34 to 37) unless it is broad, which U2 catches (A9 against A2c: 106, 107).
4. The screen predicts the cost of removing one coefficient at fixed others from a diagonal curvature. (d) shows
   that after a refit the stratum can move by tens of units along compensated directions, which a diagonal quantity
   does not see. The screen will veto coefficients of tail rows and errs towards keeping them; its prediction for
   the stratum after the refit is weak. The acceptance conditions are the operative control, as specified.

### 12.6 What was verified, and how

*By my own computation from registered arrays:* every row of 12.2; the table of (a); the energy shares of (d) and
12.4 (hit centres and weights of the validation split); the last-ring identity of (c) with the diagnostic's mass
changes as input. *Taken from the diagnostic's tables:* the regional hit terms, the deep-wide split including the
table of (d), the model masses, the component shares, the checks of its section 5. *Not done:* a recomputation of
A2c's parts; any evaluation of a model; the two Gate-1 checks of 12.4.

## 13. Final re-check of the Stage-2 code (`70677c6`)

Date: 28 Nov 2026. Subject: `scripts/run_m2a.py`, `run_m2a_lib.py`, `run_m2a_report.py`,
`src/sfm/models/dist_factory.py` and `tests/test_run_m2a.py` as committed in `70677c6` (the working tree at
`b9eea62` has these files unchanged), section R6 of `STATUS.md`, and the worker's sequence for the machine of record.
Units: 1e-4 nat per event unless written.

Where things ran. GPU jobs: only in the test copy on the H200 (the reviewer's slot, two fresh output roots, smoke
stage, through the helper); the test copy is not a git repository. Checks against the registered arrays of the
machine of record: on the laptop copy, CPU only. The scratch directory of sections 9 to 12 had been cleared again;
everything here was rebuilt. Approval files used in the test roots were reviewer fixtures and were removed.

### 13.1 Verdicts

| Step of the worker's sequence | Verdict |
|---|---|
| 1. `run_m2a.py conditional-controls guards report` | **GO** |
| 2. `run_m2a_report.py --compare <new> <approved>` expecting "keys that differ: ['git']" | **NO-GO as written: it will stop on the machine of record, with certainty** (B13-1). GO with either remedy of 13.3 |
| 3. approval file | text endorsed in 13.6, to be placed after step 2 has passed in its corrected form |
| 4. `run_m2a.py stage2` | **GO**, once step 2 is settled and the approval is in place |

Nothing found makes a number wrong: no finding of class (A). The one blocking finding concerns a comparison whose
expectation cannot be met; it fails closed.

### 13.2 What was checked, and the result

| Item asked for | How | Result |
|---|---|---|
| Tests | test copy, GPU | `test_run_m2a.py`, `test_dist_factory.py`, `test_review_fixes.py`: 130 passed, 3 skipped (templates), 1 failed - `test_C4_git_state_and_env_record`, which needs a git repository (as the worker states). The GPU autodiff test is among the passed |
| Listing | laptop, `--list` (no GPU) | 128 lines, SHA-256 `1f1808a3...`; first 102 lines `8762ba00...`, first 108 `5d67b5e2...`: the reviewed listing and the block of 25 Nov are byte-identical, the new block is appended. Phase order: conditional-controls, guards, report |
| R1 refusals | test copy, the real `stage2_approval` with the kept list [A9, A9r] supplied in memory, fixture files | 16 refusals, each with its own message: no file; forged table hash; no `a11_content`; approved list differs; content outside the list; A9r neither content nor excluded; content [A9, A9r] ("does not merge ... conflict on far"); exclusion without reason; exclusion outside the list; exclusion of a content rung; waiver of G-K; waiver of another class; waiver for a rung outside the content; two waivers; waiver without basis; malformed `lr_net_escalation`. (Four further cases met "no guard data for A9" - the smoke state guards A7 and A8 - and were repeated on a table with guard blocks, next two rows) |
| content check with guard data | test copy, `stage2_content_check` on a table with guard blocks for A9 | G-region fails on both pairs and flagged* covers: accepted; does not cover: refused; flagged* arrays missing: refused; no waiver: refused; nothing fails and a waiver exists: refused ("waivers without a failure"); nothing fails, no waiver: accepted; G-K fails as well: refused (not waivable); failure on one seed only, covered: accepted |
| A11p parameters | test copy | share 0.5 / `fit_Z` with or without date and basis, and absent (defaults): accepted; share 0, 1.5, "half", an unknown key, an unknown `if_vetoed`: refused |
| `stage2` end to end with the content [A9] | test copy (coverage check bypassed there: smoke numbers) | A11 (3), memory probe 1.91 GB of 10 GB, A11k (2), A11n (2), 12 guarded runs, screen (10.5 min), A11p (2) with step-0 rows, 4 guarded runs, report; registry 70 -> 93 rows |
| `stage2` twice | test copy | second issue: no fit, registry byte-identical, no result file changed or added |
| A11 against A9 | test copy, registered arrays | `A11_s0`, `A11_s1` bit-identical to `A9_s0`, `A9_s1` (smoke length, the H200's GPU) |
| R3 | `divergence_check`, `recovered_nonfinite` on eight constructed histories | recovered non-finite values: no criterion, counted with their steps; non-finite or missing final value, frozen window, blow-up: terminal |
| R3, registered runs | laptop copy: the 68 stored fit histories of the machine of record | 608 validation evaluations, none non-finite, no skipped batch: every run has the same class under both definitions |
| Screen against its definition | test copy, own code, `A11_s0` | base value equal to 9 digits, repeat evaluation bit-identical; for five candidates (smallest, median and largest Q, the last passing and the first failing one - 0.188 and 0.274 around the threshold 0.2) c, H, Q, H^S, f Q^S and both flags equal the screen's to every printed digit |
| Screen against automatic differentiation | test copy, own double backward, 256 events | `logit_tr[1]` 6.0e-4, `logit_tr[2]` 5.8e-4, `log_w2[1]` 7.5e-3 relative; `s_R[1]`, `log_R[1]`: the autodiff second derivative is not finite (C13-2) |
| Pruned fit | test copy | k 104 -> 94; mask sum 92 plus two scalars; dropped coefficients exactly zero after training; degrees equal the screen's; `init.json` carries the hashed pruning set and the start A2s of the seed; step-0 rows registered |
| Stage-2 report | laptop, numpy, own code, from the registered arrays fetched from the test root | no difference: 231 means, SEs and counts of the 34 comparison rows and their strata; acceptance (equal NLL, U1 with margin 45.03, U2 with N of 166) and verdict; candidates, eligibility on both seeds, finalist, the table with A11n, the A11n escalation; (c1), (c2) for four rungs; screen flags, Z_0, Z, pruning set and k from the recorded H and c; the flagged* lines of the two A11 pairs |
| Hard stops | test copy | a Stage-2 run returning "diverged" or "blocked": `STOP (PLAN 23 item 13) ...`; screen file altered by one byte: "a11p refused ... not the recorded screen; nothing is overwritten"; approval with another share: "the hashed screen used the share 0.5 ..."; another pruning set in a started run: "a11p refused ...". By reading: the guard identity and flagged* stops, the memory stop, `--compare` |
| `dist_factory.py` | reading (28 lines) and the runs above | `prune=None` (and `{}`) takes no new branch; the argument is appended to the signature; `_prune_rows` acts only on the provider just built, before the start is copied. No existing model can change |
| Live-tag wrapping | reading | the Stage-2 code pairs registered arrays (`L.tagged`) and tagged derived arrays loaded with their machine id and marker hash; it adds no wrap. The Stage-1 guard block, reused for the Stage-2 guard tables, still wraps the mass-monitor arrays in the live tag after checking the file's SHA-256 against a registry row of the live stream; no cross-stream pairing can arise from it |

**Conformance of A11p with section 11, point by point.** 11.1 candidates: every (row, k >= 1) from the top, 58
asserted for the content [A9]; objective at K = 16, seed 12345, batch 128, deterministic sums, all 69,783 training
events; short training events 678. 11.2: h = max(0.1 abs(c), 1e-3) with the realised float32 steps in the
three-point formula (a refinement within the definition), Q = 0.5 abs(H) c^2, first-order term recorded only,
threshold 0.2e-4 nat. 11.3 / 11.4: per row from the top, stop at the first failure; both seeds; evaluated once;
sum of Q, J and J^S recorded; one shot; empty set -> nothing fitted. 11.5: the A11 spec with `prune`, start A2s of
the seed, comparator `A11_s`, step-0 row. 11.6: short condition f_tr Q^S < share x 0.2e-4 in the screen; equal NLL,
U1 with M = share x 1e-4 / f, U2 with 95 of 166 on both seeds; only "accepted without hurting the short events"
makes A11p a candidate. 11.7: table, sums, comparisons against A11, A2s, A2c and the formula with strata, the
sentence. PLAN 23 items 3 to 6: share 1/2 and `fit_Z` are the recorded defaults; Z_0 is logged; the refit is from
A2s; A11n is no candidate and the escalation line exists. **Conforms.**

### 13.3 Finding B13-1: step 2 will stop

The approved table (`results.json`, SHA-256 `a76f96b4...`, commit `732039b`) was written by the report code of
`a05c86e`. The fixes of `aab7aba` (sections 8 and 9) added fields to the Stage-1 table; `70677c6` carries them. The
worker's evidence compared two versions that both had them.

- By reading: `collect` now also writes `kept_status`, `lr_net_of_record`, `warm_start_reruns_not_in_force`,
  `a2c.diagnosed_divergence`, and the "exactly A2s" claim of the two A2c rows of the Initialisation table.
- By execution (test copy): the table computed by the code of `732039b` on the reviewer's smoke state against the
  present code's: exactly these paths differ - `/a2c/diagnosed_divergence`, `/initialisation[i]/claim` and
  `/claim_holds` (two A2c rows), `/kept_status`, `/lr_net_of_record`, `/warm_start_reruns_not_in_force`. No number
  of the table differs.
- On the real approved file (laptop): with these additions and nothing else, the tool prints
  "keys that differ: ['a2c', 'git', 'initialisation', 'kept_status', 'lr_net_of_record',
  'warm_start_reruns_not_in_force']" and "STOP (PLAN 23 item 13) ...", exit 1.

Remedies, either one:

(a) **Preferred: correct the tool** (`compare_results`, a pure function; then a re-check of that function only).
Compare path by path, print every differing path with both values, and exit 0 only if each is one of: `/git`;
`/kept_status` absent before, now "yes" exactly for the rungs whose `kept_and_replicated` is true and "no" for the
others; `/lr_net_of_record` absent before, now equal to `/plr/lr_net` of the approved file (0.001);
`/warm_start_reruns_not_in_force` absent before, now `{}`; `/a2c/diagnosed_divergence` absent before, now `{}`;
`/initialisation[i]/claim` and `/claim_holds` absent or null before, now "exactly A2s" and true, for the rows of
`A2c_s0` and `A2c_s1` only. Anything else: exit 1.

(b) Without a code change: the stop of step 2 is taken to the user as what it is, together with the path-level
comparison of the copied-back file made on the laptop; the approval is written after the user's reply. This keeps
the rule of PLAN 23 item 13 but uses it for a difference that is known beforehand.

### 13.4 Other findings (none blocks)

- **C13-1.** STATUS R6.1 says that no rerun pair exists on the machine of record. Three exist: `A4_s1_x2`
  +1.44 ± 0.58, `A5_s1_x2` +5.93 ± 1.18, `A10_s0_x2` +78.79 ± 4.79 against `A2s_s<seed>_x2`. None passes keep or
  one-seed equal NLL, and the six mixture pairs are at +20.3 to +115.7, so neither control is triggered - the
  conclusion stands, the sentence does not. (Reviewer's computation on the registered arrays.)
- **C13-2. The screen's own autodiff check can stop for a reason that is not a disagreement.** For several rows
  the second derivative by automatic differentiation is not finite although the function is smooth and its second
  difference is finite and stable: on the registered `A9_s0` of the machine of record (CPU, 256 training events)
  this holds for `s_R`, `log_R`, `logit_1`, `logit_th`, `s_2` - 4 of the 8 most resolved candidates and 7 of the
  14. The check walks at most 8 candidates and needs 3 finite ones; on that proxy it finds 4 and passes
  (2.9e-4 to 4.5e-3). With the ranking on all events it could find fewer; the phase would then stop with a hashed
  screen that cannot be redone without a manual step. Recommended with the change of 13.3 (a): walk the ranked
  list until three finite comparisons exist (no change of the screen). If left as it is: a stop with
  `n_finite < 3` is this artefact, not a failed comparison. The non-finite second derivatives themselves are for
  Gate 1 (an operation of the lateral part whose double backward is singular; first derivatives are finite, every
  fit ran without a skipped batch).
- **C13-3.** STATUS R6.2 names two prefixes of a stop line. There are more ("a11p refused: ...", "stage2 stopped
  before ..."). Stops are to be detected by the exit status.
- **C13-4.** A difference between `A11_s0` / `A11_s1` and `A9_s0` / `A9_s1` on the machine of record is printed by
  the report and stops nothing. Under PLAN 23 item 13 it is to be treated as a failed parity check for the *use*
  of Stage 2: read that line first; if it does not say "bit for bit: yes" twice, nothing of Stage 2 goes further
  until the user has replied. No code change is needed for this.
- **C13-5.** The waiver line is also printed under guard blocks whose G-region did not fail, with the words "the
  failure lies within the waived class: yes". Cosmetic; "no failure to cover" would be exact.
- **C13-6.** Disclosure: for C13-2 a 256-event table of second differences of the registered `A9_s0` was computed
  on the laptop, which is a coarse preview of the real screen of `A11_s0`. It was looked at only for the ranking and
  the finiteness of the autodiff values; section 11 was fixed and implemented before, and nothing in it changes.

### 13.5 The waiver line of A9 on the real Stage-1 arrays

In the worker's smoke run the content check refused A9 because the flagged* line did not cover. That is the smoke
state: after 40 training steps the classes carry other shares (in the reviewer's smoke run the line of
`A11_s0` against `A2s_s0` has margin -0.26 and does not cover, that of seed 1 covers).

For the machine of record the line was computed here before the machine computes it: per-hit terms of `A9_s0`,
`A2s_s0`, `A9_s1`, `A2s_s1` recomputed on the laptop CPU on the emulated fold points, class masks written anew from
the definition. Validation: the five class arrays recomputed this way equal the arrays stored by the guards phase
within 3.8e-6 per event, and the identity flagged = flagged* + (low_abar only) holds to 3.9e-6.

| Pair | Gain | G-region as registered | flagged* | Margin flagged* - 0.5 gain | Waiver line |
|---|---|---|---|---|---|
| `A9_s0` - `A2s_s0` | -4.67 ± 0.88 | flagged -3.31 ± 0.55, share 0.709, margin -0.98 ± 0.37: fails | -0.768 ± 0.170, share 0.165 | **+1.565 ± 0.410** (3.8 SE) | **covers** |
| `A9_s1` - `A2s_s1` | -4.66 ± 0.89 | flagged -3.33 ± 0.55, share 0.715, margin -1.00 ± 0.38: fails | -0.753 ± 0.170, share 0.162 | **+1.576 ± 0.413** (3.8 SE) | **covers** |

Of the 68,945 flagged hits 16,603 are flagged for low acceptance alone; they carry -2.54 and -2.58 of the gain.
G-K and G-bulk pass for both pairs; A9r's blocks pass all three (it is excluded anyway). The gate will therefore
find exactly one failing guard per pair, one waiver, and coverage on both. The numbers the machine will record
should equal these to about 1e-3.

### 13.6 The endorsed sequence, what to read, when to stop

Every step: a non-zero exit status is a stop; nothing after it is run; the user is told (PLAN 23 item 13).

**Step 1** - `run_m2a.py conditional-controls guards report` (trains nothing, registers nothing).
Read: "conditional control A2c_x2: not triggered (A4_s1_x2 +1.44 +- 0.58; A5_s1_x2 +5.93 +- 1.18; A10_s0_x2
+78.79 +- 4.79)" and "A2c6k: not triggered" with six pairs between +20.27 and +115.67; "guards: 27 runs"; a "guard
timing" line per run and no line with STOP (the flagged class recomputed for each of the 27 runs must equal the
stored one bit for bit - shown so far for two); `registry.jsonl` byte-identical; the report line. Then the 27
markers `g_region_star.json` with `flagged_recomputed_bit_identical_to_stored: true`. Stop also if a control is
reported as TRIGGERED (it would train; the numbers above say it cannot).

**Step 2** - the comparison in the form of 13.3 (a) or (b). Expected differing paths: `/git` and the six kinds of
13.3, with `kept_status` "yes" for A9 and A9r only and `lr_net_of_record` 0.001. Any other path: stop.

**Step 3** - the approval file below, with the SHA-256 of the `results.json` that step 1 wrote.

**Step 4** - `run_m2a.py stage2` (about an hour). Read in the log, in this order: no "stage2 refused"; `A11_s0`,
`A11_s1`, `A11_s2` registered; "memory probe ... -> fits" (1.9 GB in the test copy); `A11k_s0/1`; `A11n_s0/1` with
their step-0 parity lines; "stage2 guards: 12 runs"; "a11p screen: N of 58 coefficients pass (Z_0: N0); k 104 ->
..."; then either "no coefficient passes the screen; nothing is fitted" or `A11p_s0/1` with their step-0 rows and
"stage2 guards: 4 runs"; "stage2 report: ... finalist ...". In `decisions.json`: `stage2_content.waiver_checks`
with `covered: true` for both A9 pairs and margins near +1.57 and +1.58.
Then `RESULTS_stage2.md`, first the reproducibility line (C13-4), then: warnings and re-classification (expected:
none, 0 runs classified differently); the screen table and its autodiff check; A11p's verdict with the numbers of
U1 and U2; the candidates table and the finalist; (c1), (c2) and the sentence on the legacy formula; the line
"ESCALATE TO THE USER AT GATE 1" if present; the guard tables with "G-region as registered ... FAILED" and the
waiver line for every model with the halo.
No Stage-2 number changes a rule; the copy-back is as before, with `a11p/`, the timing files and the new arrays.

**Approval text (endorsed).** Placeholders in angle brackets:

    {
     "results_json_sha256": "<SHA-256 of runs/m2a_dist/results.json as written by step 1>",
     "replication_reading": "literal",
     "kept_and_replicated": ["A9", "A9r"],
     "a11_content": ["A9"],
     "excluded": {"A9r": {"reason": "User decision (PLAN 20; restated PLAN 23 item 2): A9 is the pre-registered primary; A9r is an exploratory variant of the same far-halo component that cannot be merged with it, and it carries a single-event fragility of about 1.0 nat on the short events.", "date": "2026-11-26"}},
     "waivers": [{"rung": "A9", "guard": "G-region", "class": "low_abar",
                  "basis": "User decision (PLAN 20; confirmed in PLAN 23 item 1 and PLAN 24 after the short-event diagnostic and its independent check): A9 is the only replicated primary, passes G-K and G-bulk, improves the inner cells, and shows no gain in the normalisation term or the mass monitors; low_abar is by geometry where a backward-cone detector-frame halo has its support. The waiver is for the class low_abar only.",
                  "subject_to": "Gate 1", "date": "2026-11-26"}],
     "lr_net_escalation": null,
     "a11p_parameters": {"short_event_share": 0.5, "if_vetoed": "fit_Z", "date": "2026-11-26", "basis": "PLAN 23 items 3 to 5; REVIEW 11.6"},
     "approved_utc": "<time of writing, UTC>",
     "approved_by": "user (decisions of 26 Nov 2026: PLAN 20, 23, 24; recorded by the orchestrator)",
     "notes": "Table the user approved: results.json SHA-256 a76f96b43074aece01b3a7f9d154744986579be921866f9254b6ec246d689c1f (commit 732039b). Re-issued by step 1 at commit <commit>; step 2 found only the additions listed in REVIEW 13.3 and no change of a number."
    }

Both readings give the same list on the machine of record, so "literal" decides nothing here. The gate ignores
`notes`; every other key is read.

### 13.7 Not verified

- Nothing of the present code has read the real state of the machine of record: step 1 is the first time. In
  particular the bit-for-bit reproduction of the stored flagged class for all 27 runs (a stop if not), and the
  content of the re-issued table beyond what 13.3 derives.
- Training of full length on the H200: whether `A11_s0` / `A11_s1` repeat `A9_s0` / `A9_s1` bit for bit (they do at
  smoke length), the memory of a k_train = 64 step on real fits (the probe's batch is the same as in smoke), the
  duration, and the outcome of the screen's autodiff check on the real ranking (C13-2).
- In the test copy the commit part of the gate and the comparison of step 2 cannot run (no repository); the tool of
  step 2 was run on the laptop on the real approved file.
- The gate refusals used a kept list supplied in memory and fixture approvals; the valid approval of 13.6 was
  not run against real guard data (none exists outside the machine of record) - its outcome is predicted in 13.5.
- `registry.jsonl`, `test_access.log` and `common.py` of the repository are byte-identical; no git operation; the
  test split was not opened.

## 14. Re-check of `5a61c1f` (the change set asked for in section 13)

Date: 28 Nov 2026. Subject: commit `5a61c1f` on top of `70677c6`. Among the Track A files it changes
`scripts/run_m2a.py` (+24/-7), `scripts/run_m2a_report.py` (+87/-12) and `tests/test_run_m2a.py`;
`run_m2a_lib.py`, everything under `src/` and `common.py` are unchanged.

### 14.1 Verdict

**GO for the sequence on the machine of record: step 1, step 2, the approval file of 14.4, `stage2`.** No finding
of class (A) or (B). One remark (C14-1), which blocks nothing.

### 14.2 What was checked

| Question | How | Result |
|---|---|---|
| Is the allow-list exactly 13.3 (a)? | reading; and `compare_results` on the real approved table (laptop copy, SHA-256 `a76f96b4...`) against copies with differences of the reviewer's making | The six kinds of 13.3 (a) and `/git/...`, nothing else. Exactly the additions and the commit: 9 differing paths, each printed with both values and its reason, exit 0. The commit alone: exit 0. Exit 1, with the path printed as "NOT allow-listed", for each of 24 other differences: a guard-block number changed by 1e-12 relative; a guard verdict flipped; a row added to the Initialisation table; an exploratory rung added; two thresholds changed (`kl_threshold_nat`, the scale floor); a number turned into a string (twice); true turned into "yes"; a dict turned into null; a kept rung flipped; `kept_status` wrong for A9r, with a rung missing, with another text; a top-level key removed; a key added at the top and deep inside; `claim_holds` false on an A2c row; the claim on another row; `kl_map` of an A2c row changed; `lr_net_of_record` 0.003; either of the two dicts non-empty; two table rows swapped |
| The autodiff walk | reading; test copy, GPU | The whole ranked list is walked until three finite comparisons exist; the criterion (each within 2 %) is unchanged; skipped candidates are recorded with the reason. On the smoke `A11_s0`: 5 of 58 walked, `s_R[1]` and `log_R[1]` skipped, 6.0e-4, 5.8e-4, 7.5e-3, passed. Forced: every autodiff value non-finite - all 58 walked, not passed; the second of three finite comparisons at 5 % - not passed |
| The stop before the hash | reading; test copy, forced failing check with the screen file moved aside | "STOP (PLAN 23 item 13, screen check) ... nothing written"; `screen.json` does not exist afterwards and `decisions.json` is unchanged, so a re-issue recomputes the screen. The second check in `a11p_run` remains |
| Nothing else changed | the difference against `70677c6`; `--list` | driver: `curvature_check` and the stop in `a11p_screen` only; report: `compare_results` with its helpers and `stage2_waiver_lines` (the waiver line only under a guard table whose G-region failed, C13-5); listing byte-identical (`1f1808a3...`) |
| Tests | test copy | the three Track A test files: 133 passed, 3 skipped (templates), 1 failed (`test_C4_git_state_and_env_record`, no repository in the test copy, as before); the GPU test is among the passed |
| The approval text of 14.4 | the gate's own functions of `5a61c1f` on the real approved table (laptop, no GPU) | the kept list under the reading is [A9, A9r]; the format checks pass; the content check on the real guard blocks (G-region fails on both A9 pairs, G-K and G-bulk pass) accepts the content [A9] with one waiver when the flagged* line covers - as computed in 13.5 - and refuses without the waiver or without coverage |

**C14-1.** The comparison uses Python equality, under which the JSON values true, 1 and 1.0 are equal (likewise an
integer and the same number written as a float). Two of the reviewer's type changes - true -> 1, and 14950 ->
14950.0 - are therefore not reported. No value can change unnoticed this way, only its JSON type; a verdict cannot
flip (true against 0 differs) and no number can move. The approved file contains no NaN or Infinity, so no path can
differ from itself. Not blocking; a type-strict comparison is a possible later tightening.

### 14.3 The sequence, what to read, when to stop

A non-zero exit status of any step is a stop: nothing after it is run and the user is told (PLAN 23 item 13). The
clone carries the Track A files of `5a61c1f`.

1. **`run_m2a.py conditional-controls guards report`** - trains nothing, registers nothing.
   Read: "conditional control A2c_x2: not triggered (A4_s1_x2 +1.44 +- 0.58; A5_s1_x2 +5.93 +- 1.18; A10_s0_x2
   +78.79 +- 4.79)"; "A2c6k: not triggered" with six pairs between +20.27 and +115.67; "guards: 27 runs" with one
   "guard timing" line per run; the report line; `registry.jsonl` byte-identical; 27 markers `g_region_star.json`,
   each with `flagged_recomputed_bit_identical_to_stored: true`. A "WARNING: guard part ... took" line is
   information. Stop also on any "TRIGGERED".
2. **`run_m2a_report.py --compare <re-issued results.json> <approved results.json of the clone>`** (may be chained
   to step 1 with `&&`). Read: 9 differing paths (10 if the clean flag differs), each "allow-listed": `/git/...`;
   `/kept_status` with "yes" for A9 and A9r only; `/lr_net_of_record` 0.001; `/warm_start_reruns_not_in_force` {};
   `/a2c/diagnosed_divergence` {}; `claim` and `claim_holds` of the rows `A2c_s0` and `A2c_s1`; last line "OK: every
   difference is allow-listed ...". Any "NOT allow-listed": stop.
3. **The approval file** `runs/m2a_dist/stage2_approval.json`: the text of 14.4 with the SHA-256 of the
   `results.json` that step 1 wrote and the time of writing.
4. **`run_m2a.py stage2`** (about an hour). Read in the log, in order: no "stage2 refused"; `A11_s0`, `A11_s1`,
   `A11_s2` registered; "memory probe ... -> fits"; `A11k_s0/1`; `A11n_s0/1` with their step-0 parity lines;
   "stage2 guards: 12 runs"; "a11p screen: N of 58 coefficients pass (Z_0: N0); k 104 -> ..."; then either "no
   coefficient passes the screen; nothing is fitted" or `A11p_s0/1` with their step-0 rows and "stage2 guards: 4
   runs"; "stage2 report: ... finalist ...". In `decisions.json`: `stage2_content.waiver_checks` with
   `covered: true` for both A9 pairs, margins near +1.57 and +1.58 (13.5).
   A stop by "STOP (PLAN 23 item 13, screen check)" writes nothing; its message lists the comparisons - a finite
   one beyond 2 % is a disagreement, fewer than three finite ones in 58 is the artefact of C13-2.
5. **Before any Stage-2 number is used**, in `RESULTS_stage2.md`: the reproducibility line - if it does not say
   "bit for bit: yes" for both seeds, nothing goes further until the user has replied (C13-4). Then: warnings and
   re-classification (expected: none; 0 runs classified differently); the screen table and its check; A11p's
   verdict with the numbers of U1 and U2; the candidates and the finalist; (c1), (c2) and the sentence on the legacy
   formula; "ESCALATE TO THE USER AT GATE 1" if present; the guard tables ("G-region as registered ... FAILED" and
   the waiver line for every model with the halo). Copy back as before, with `a11p/`, the timing files and the new
   arrays.

### 14.4 The approval text (endorsed; valid JSON; two placeholders)

To be completed in two places only: `results_json_sha256` and `approved_utc`.

    {
     "results_json_sha256": "<SHA-256 of runs/m2a_dist/results.json as written by step 1>",
     "replication_reading": "literal",
     "kept_and_replicated": [
      "A9",
      "A9r"
     ],
     "a11_content": [
      "A9"
     ],
     "excluded": {
      "A9r": {
       "reason": "User decision (PLAN 20; restated PLAN 23 item 2): A9 is the pre-registered primary; A9r is an exploratory variant of the same far-halo component that cannot be merged with it, and it carries a single-event fragility of about 1.0 nat on the short events.",
       "date": "2026-11-26"
      }
     },
     "waivers": [
      {
       "rung": "A9",
       "guard": "G-region",
       "class": "low_abar",
       "basis": "User decision (PLAN 20; confirmed in PLAN 23 item 1 and PLAN 24 after the short-event diagnostic and its independent check): A9 is the only replicated primary, passes G-K and G-bulk, improves the inner cells, and shows no gain in the normalisation term or the mass monitors; low_abar is by geometry where a backward-cone detector-frame halo has its support. The waiver is for the class low_abar only.",
       "subject_to": "Gate 1",
       "date": "2026-11-26"
      }
     ],
     "lr_net_escalation": null,
     "a11p_parameters": {
      "short_event_share": 0.5,
      "if_vetoed": "fit_Z",
      "date": "2026-11-26",
      "basis": "PLAN 23 items 3 to 5; REVIEW 11.6"
     },
     "approved_utc": "<time of writing, UTC, e.g. 2026-11-28T18:00:00Z>",
     "approved_by": "user (decisions of 26 Nov 2026: PLAN 20, 23, 24; recorded by the orchestrator)",
     "notes": "Table the user approved: results.json SHA-256 a76f96b43074aece01b3a7f9d154744986579be921866f9254b6ec246d689c1f (commit 732039b). Re-issued by step 1 with the Track A code of commit 5a61c1f; step 2 (run_m2a_report.py --compare) found only the allow-listed additions of REVIEW 13.3 (a) and no change of a number."
    }

The gate reads every key except `notes`. The sentence about step 2 in `notes` is to be true when the file is
written, that is, after step 2 has ended with exit 0.

### 14.5 Not verified

As in 13.7: the present code has not yet read the real state of the machine of record (step 1 is the first time);
the bit-for-bit reproduction of the stored flagged class for all 27 runs; training of full length on the H200;
the outcome of the autodiff walk on the real ranking; the commit part of the gate, which cannot run in the test
copy. `registry.jsonl`, `test_access.log` and `common.py` are byte-identical; no git operation; the test split was
not opened; the reviewer's screen file in the test root was restored to its recorded hash.

## 15. Re-check of the driver change for the K = 64 controls A0k and A2sk (PLAN 32)

**Written by an Opus reviewer because the Fable allowance was exhausted.** The user's rule allows Opus for routine
code re-checks in that case. Date: 3 Dec 2026. Subject: the uncommitted changes against `5b10233` in
`scripts/run_m2a.py` (+122/-8), `scripts/run_m2a_lib.py` (+15), `scripts/run_m2a_report.py` (+411/-5),
`tests/test_run_m2a.py` (+188, appended only) and section R7 of `results/m2a_dist/STATUS.md` (+116). The other uncommitted
files in the working tree (the PySR files under `src/sfm/sr/`, `scripts/sr_*.py`, `tests/test_sr_*`,
`OPEN_DECISIONS.md`) are not part of this re-check. None of the three driver files or the Track A tests imports them.
A previous re-check of the same change was started and stopped before it wrote anything. Its scratch folder was looked
at as data only (how it built a harness); every result below comes from my own runs.

Where things ran. Laptop: CPU only (`CUDA_VISIBLE_DEVICES=""`), every process under a 4 GB hard cap with 4 threads,
one at a time. The driver's `main` was never called with a phase list there; `--list` was the only call of `main`.
GPU and smoke work ran in the H200 test copy, slot `rb`, in a new output root `k64o`, through the helper: one sync of
the laptop working tree, then six jobs one after another. Nothing from that root went into the repository; my
snapshots went to `<scratch>` only. No git command that writes was used, nothing ran in the real clone, and nothing
was trained at real length. The test split was not opened. Units: 1e-4 nat per event, mean ± paired SE.

### 15.1 Verdict

**GO for `run_m2a.py k64-controls` as one job in the real clone.** The job must run at a commit that holds the five
files as reviewed here, and nothing else under `scripts/`, `src/`, `configs/` or in `common.py`. The PySR files of the
working tree must therefore be left out. The commit may also hold the test-only changes allowed in 15.4 and 15.5.
There is **no finding of class (A).** Three findings of class (B) concern later steps or text (15.6). None of them
changes what this job computes or writes.

### 15.2 What was checked, and the result

| Item | How | Result |
|---|---|---|
| 1. Recipes against the **recorded** twins | Laptop CPU. The present code built the four control specs and their `fit_config`, with `lr_poly` taken from `plr.json` of the machine of record (0.003). They were compared with the tracked `done.json` / `init.json` of `A0_s0/1` (trained at `5ddfd9f`) and `A2c_s0/1` (trained at `732039b`). | For each control: spec differs from the recorded twin spec in `cls, k_train, name, notes, rung` only. `fit_config` differs in `k_train, name` only. `build_kwargs` are identical. The twin's spec and `fit_config` rebuilt by the present code equal the recorded ones field for field, so the recipe has not drifted since 25/26 Nov. Reference relation as recorded: `A11k_s<s>` differs from `A11_s<s>` in `k_train, name, notes, rung` (spec) and `k_train, name` (fit_config), the same kind of difference. Between `5ddfd9f` and HEAD, `train.py`, `metric.py`, `families/`, `data.py` and `common.py` are unchanged. `dist_factory.py` changed only on the network path (scale floor) and through `prune=None`, which takes no new branch. |
| 1. A0k starts at the legacy coefficients | Laptop CPU: `legacy_centre` built by the present code at step 0; weights SHA-256 compared with the registry row `A0_init` of the machine of record | Equal (`5f278c94...`); 101 constants on both sides |
| 1. Labels | Reading; smoke registry and report | Class `unregistered exploratory control`. Notes start with the label in the spec, in the registry rows of the fits and in the guard rows of the controls (`guard columns (G-K, G-bulk, G-mass) of A0k_s0: unregistered exploratory control ...`). The label stands above every table of the report. |
| 2. Phase `k64-controls` | Reading; unit tests; smoke | It is in no default or added list and runs only alone: `all k64-controls`, `report k64-controls` and `k64-controls stage2` are refused before start-up. The phase refuses for each of the 10 prerequisite runs when that run is missing. Memory probe before the first fit of each structure (smoke: 1.33 GB for `A0_s0`, 1.79 GB for `A2c_s0`, 205,842 hits, limit 10 GB), recorded under keys of its own. Fits go through `L.run_spec`, and `run_k64_spec` stops on `diverged` / `blocked`, exactly as `run_stage2_spec`. Guards go through `guard_run`, and A11k (already guarded) is skipped without evaluation. The second issue on the finished smoke state ran no probe, no fit and no guard evaluation. `registry.jsonl`, `decisions.json`, `gpu_time.jsonl`, `results_k64_controls.json` and `RESULTS_k64_controls.md` stayed byte-identical. |
| 2. What the first issue writes (smoke) | Snapshots before and after, fetched to `<scratch>` | Registry 87 -> 95 rows: 4 fits and 4 guard rows of the controls; the 87 rows before are a byte prefix. `decisions.json`: exactly the three keys `k64_controls_guard_targets`, `k64_controls_memory_probe_A0_s0` and `k64_controls_memory_probe_A2c_s0` were added; no existing key changed, and the key order was kept. `gpu_time.jsonl`: 10 lines appended. |
| 3. Nothing existing changes | `--list` with the HEAD files and with the new files (laptop); smoke snapshots | Listing: the first 128 lines are identical to HEAD (`1f1808a3...`; the first 102 lines `8762ba00...`), and a 7-line block is appended. `DEFAULT_PHASES`, the Stage-2 approval code (`stage2_approval`, `stage2_preconditions`, `_stage2_gate`) and the default texts of `guard_run` and `memory_probe_k64` are unchanged. In the smoke root, `RESULTS.md` `7dd95e0b...`, `results.json` `2b0b766d...`, `RESULTS_stage2.md` `1920ed75...` and `results_stage2.json` `0191b6a3...` were the same before the controls existed, after the first issue and after the second issue. **But see 15.3**: on the real state the Stage-1 table is already not reproduced, for a reason that comes before this change. |
| 4. Report numbers | Test copy: my own numpy code reads the stored per-event arrays of the smoke root (no driver, report or provenance function) and is compared with `results_k64_controls.json` | 26 report-metric rows (mean and SE), 26 short-event rows (mean, SE, median, count worse than 1e-4 nat, n = 166), the grid means, and the G-K / G-bulk / G-region numbers of the 4 guard pairs (Δ, margin `guard - 0.5 main` and its SE, flagged share): largest difference **0.0**. Every delta is a same-seed pair through `provenance.paired_delta`, and the training K of both sides is named in every row. Guards have their own table, and no report-metric column or delta appears in it. |
| 4. Report content against PLAN 32 | Reading; the smoke report | Present: header; escalation line; the same quantity for A2sk ("decides nothing"); the four recipes with the record fields that differ from the twin's; grid structure x training K with constants and the formula; effect of K per structure (A0k - A0, A2sk - A2c, A11k - A11); structure at K = 64 beside K = 16 (A2sk - A0k \| A2c - A0, A11k - A2sk \| A11 - A2c, A11k - A0k \| A11 - A0); each control against the formula and against A11k; guards of A11k - A2sk and A11k - A0k (G-K, G-bulk, G-region with the normalisation term in its own column, mass monitors, flagged* line where G-region failed, the D4 sentence, the sentence on pairs without a gain); short events; convergence with the window range; diverged / blocked / warnings. |
| 4. Escalation rule | `k64_escalation` on 13 constructed cases (laptop); smoke; a harness that hides `A0k_s1` (test copy, nothing written) | Both seeds within (A11k better by less than 1 SE, or A0k better) -> ESCALATE. Seed 0 only / seed 1 only -> MIXED. Neither -> "A11k_s0 stays frozen". Boundary `Δ + SE = 0` exactly, on both seeds or on one -> counted as within. SE one ulp short of the boundary -> outside. A seed missing, both missing, or the key absent -> NOT EVALUABLE. The outcome is one line, and the dict survives a JSON round trip. Smoke: my own Δ + SE (+3.38, +2.68) gives ESCALATE, the same as the report (smoke numbers, not results). With `A0k_s1` hidden, the report renders and prints "NOT EVALUABLE ...". |
| Tests | Laptop CPU, working tree and a scratch copy of the HEAD files; test copy GPU | Laptop, `test_run_m2a.py`: 67 passed, 2 failed. The HEAD copy: 60 passed, the same 2 failed with identical messages (15.5). Test copy, `test_run_m2a.py` + `test_dist_factory.py` + `test_review_fixes.py`: 142 passed, 2 failed (`test_r9...`, `test_C4...`), 0 skipped. The templates exist in my root, so the three template tests ran instead of being skipped. The seven new tests and the GPU curvature test pass. |

### 15.3 The exclusion mechanism: what it hides, and the residue it leaves (finding B15-1)

The Stage-1 and Stage-2 reports leave out two kinds of records. The first is run directories whose name matches
`^(?:A0k|A2sk)_s\d+$`; they are skipped in `initialisation_table`, `convergence_all`, `gate1_warnings` and
`reclassification`. The second is decisions keys that start with `k64_controls`, together with the entries of those
runs in per-run maps; this filtering happens in `stage1_decisions` and in `diverged_records`. By reading, every
skip is needed: without it, the controls (class not `stage2`) would enter the Stage-1 initialisation table and
`convergence_all`, the Stage-2 counts `finished_runs`, and the Stage-1 warnings printed in the Stage-2 report.

- **Can it hide anything else now?** No. The pattern is anchored at both ends, and no existing run, rung or decisions
  key matches it. The Stage-2 report reads only named keys and maps filtered by `is_stage2_run`, and neither report
  reads the registry as a whole or `gpu_time.jsonl`.
- **Later:** any future run named `A0k_s<n>` / `A2sk_s<n>` and any future key with the prefix would also be
  invisible in both reports. A variant such as `A0k_s0_x2` would *not* be hidden, and would then change both reports.
  No code creates either today (C15-1).
- **The residue (B15-1).** `stage1_decisions` keeps a per-run map whose entries are all filtered out, as an empty
  dict. This behaviour predates the change and is inherited from the Stage-2 filter. On the **real** state it already
  shows. On the machine of record, `decisions.json` has a key `step0_parity` that holds only `A11n_s0` / `A11n_s1`:
  the Stage-1 network runs were trained before step-0 parity was recorded. The Stage-1 `results.json` of record was
  written before Stage 2 and has no such key. Run on the real `decisions.json`, `stage1_decisions` of HEAD and of the
  new code both give the record's decisions block plus `step0_parity: {}`. `--compare` would therefore report a
  difference, and precondition (vi) of `stage2` / `a11p` would refuse any re-issue on the machine of record already
  today. The new code adds one more way to get such a residue. If a control records a recovered non-finite
  validation mean (a warning under PLAN 20 item 2, which does not stop the job), a new key `warnings` appears in the
  real `decisions.json`. The Stage-1 table would then gain `warnings: {}` as well. I computed this on the real file
  with an injected entry. A clean run (the three keys only) adds nothing.
  The smoke state cannot show any of this. There the Stage-1 network runs do record step-0 parity, so the key exists
  with Stage-1 entries, and the smoke `results.json` stayed byte-identical. The author's byte-identity evidence and
  mine hold relative to a re-issue, not relative to the file of record. `RESULTS.md` does not print these keys, so
  only `results.json` is affected. **Consequences:** this job is not affected, because it writes neither Stage-1 nor
  Stage-2 report. The parenthesis in STATUS R7.3, "a later re-issue at a new commit changes only their commit line",
  is wrong. Before any later re-issue of `report`, `stage2` or `a11p` on the machine of record, `stage1_decisions`
  should drop a key whose map becomes empty only because every entry belonged to a Stage-2 or K = 64 run. That change
  needs a re-check, and `--compare` against the table of record must then show only `/git`.

### 15.4 The incident of STATUS R7.2

**The account agrees with the code, with one omission.** `main` builds the phase list
`phases = DEFAULT_PHASES if "all" in args.phases`. A check made on that expanded list could not see `k64-controls`
next to `all`. The process then went `L.configure` -> `L.start` (`machine.startup`) -> `phase_templates` ->
`L.on_gpu("templates")`, which wrote the templates and `gpu_time.jsonl` under the machine directory. Next came
`phase_parity` -> `L.registered_row("A0_init")` -> the live stream, which has no reference set for that machine
directory: `NoReferenceSet`, before anything was registered. All of this matches the record: 17.6 s, a new folder,
no registry row.
**The omission:** the test process saw the laptop GPU. The folder name `rtx-4060-laptop-gpu-g144-76c0f59a` is the
machine id derived from the visible GPU. With the GPU hidden, `machine.startup` calls `require_cuda` without the CPU
opt-in and raises `NoCUDA`. That happens before the first phase and before any write. So the failing test also
broke the laptop rule for test runs (GPU hidden, testing on the H200), and the account should say so. Nothing
test-derived was involved: `templates` reads training events and the stored acceptance maps.

**The fix closes the path, and `all` alone is unchanged.** The new check runs on `args.phases`, the phases as given
and deduplicated. `all k64-controls`, `k64-controls all` and `report k64-controls` are refused before start-up, and
`k64-controls k64-controls` is accepted. `all` alone and no phases at all still expand to `DEFAULT_PHASES`, and the
check does not fire because `k64-controls` is not among the phases given. The Stage-2 check is unchanged.

**Can a test in `tests/test_run_m2a.py` still start a real phase, a GPU job or a write under `results/`?** By
reading every test: not today.
- The seven `M.main` calls (lines 116, 285, 287, 1013, 1464, 1466, 1468) all end in a refusal before `L.start`. The
  one new test also replaces `L.start` and every phase.
- Direct phase calls (`phase_warmstart_rerun`, `phase_conditional_controls`, `phase_k64_controls`) replace
  `run_spec`, the probe, the guards, `note_decision` or `out_dir`, as each needs.
- All writes go to `tmp_path`. One test reads the laptop's (absent) `decisions.json`.
- The only GPU use is by design: `test_a11p_curvature_against_autodiff_on_real_events` runs on `common.DEVICE`, which
  is the laptop GPU if it is visible.

The protection is therefore only as good as each refusal under test. A future regression in a check would start
real phases wherever the GPU is visible: on the laptop, or in the H200 test copy, where a real-length run would occupy
the shared GPU. **The guard that rules it out for good** is an autouse fixture in `tests/test_run_m2a.py` (B15-2;
test-only; allowed to go into this commit):

    @pytest.fixture(autouse=True)
    def _no_phase_no_gpu_job_no_output(monkeypatch):
        """No unit test may start a phase (L.start), a GPU job of the driver (L.on_gpu) or a write under this machine's
        output directory (STATUS R7.2): each fails the test at once. A test that needs one of them replaces it itself."""
        monkeypatch.setattr(L, "start", lambda what: pytest.fail(f"a unit test reached L.start({what!r})"))
        monkeypatch.setattr(L, "on_gpu", lambda label, fn, *a, **k: pytest.fail(f"a unit test reached L.on_gpu({label!r})"))
        check = paths.check_output_path

        def no_output(p, *a, **k):
            if Path(p).resolve().is_relative_to(L.MACHINE_DIR.resolve()):
                pytest.fail(f"a unit test tried to write under the machine directory: {p}")
            return check(p, *a, **k)
        monkeypatch.setattr(paths, "check_output_path", no_output)

Every write of the driver, registry, training and provenance code goes through the attribute
`paths.check_output_path`. `pytest.fail` raises a `BaseException` that no `except Exception` of the driver swallows.
Tests that need `on_gpu` or `start` already replace them, and their own `setattr` comes later and wins. In a scratch
copy of the working-tree test file with this fixture, the result on the laptop CPU was unchanged: 67 passed, the same
curvature failure, and the copy of the approved table skipped because it is absent from the scratch copy.
Independently, laptop test runs keep the GPU hidden. That convention alone would have stopped the incident at
start-up.

### 15.5 Rulings on the three failing unit tests (PLAN 23 item 13)

Incident log: three unit tests fail. Nobody fixed or re-ran any of them before this ruling. To check that the
permitted changes work, I ran modified **copies** in `<scratch>`; the repository files are untouched. All three
failures exist at HEAD, none involves production code, and none needs a tolerance change.

**(a) `test_r9_compare_on_the_real_approved_table`: pre-existing; strictly a fixture matter.** The test checks that
the repository copy of the approved table has SHA-256 `a76f96b4...`. That is the version committed in `b0c0f1c`.
In `091979e` (Stage 2, 28 Nov, 17:14) the file was replaced by the re-issued table (`b4d3e3d7...`), 38 minutes
after the test was added in `5a61c1f`. So the test has failed everywhere since `091979e`. It fails at its first
assertion, before `compare_results` is called, with the identical message for the HEAD files and the new files. The
function under test is unchanged. **Permitted change** (test-only; no assertion, expected value or allow-list
changes):

    APPROVED_REL = "shape-form-martin/results/machines/h200-g1056-97b197a7/runs/m2a_dist/results.json"
    APPROVED_COMMIT = "b0c0f1c"   # the approved table (SHA-256 a76f96b4...); the file itself was re-issued in 091979e


    def _approved_table(tmp_path) -> Path:
        """The approved table as committed in APPROVED_COMMIT, written to tmp_path; skipped without git (test copy)."""
        import subprocess
        p = subprocess.run(["git", "-C", str(paths.REPO_ROOT), "show", f"{APPROVED_COMMIT}:{APPROVED_REL}"],
                           capture_output=True)
        if p.returncode != 0:
            pytest.skip(f"the approved table is not reachable through git here ({APPROVED_COMMIT}:{APPROVED_REL})")
        f = tmp_path / "approved.json"
        f.write_bytes(p.stdout)
        return f

Place these lines after the existing `APPROVED_H200 = ...` line. In the test, remove the `skipif` decorator. Replace
`approved = _json.loads(APPROVED_H200.read_text())` and the SHA line with
`approved_f = _approved_table(tmp_path)`, `approved = _json.loads(approved_f.read_text())` and
`assert provenance.sha256_file(approved_f) == "a76f96b4..."` (the full SHA, unchanged). In `check`, replace
`APPROVED_H200` with `approved_f`. The helper must stay at module level, because the test has a local variable
`paths`. With this change, a scratch copy passed on the laptop: the git object of `b0c0f1c` was read, with 9
allow-listed paths and 7 refusals, as at `5a61c1f`. In the test copy, which is not a git repository, the test will
skip. Alternatively, "none: leave as is" is acceptable, but then the laptop run keeps one known failure. (Earlier
sections 13.3 and 14.4 name `732039b` as the commit of `a76f96b4...`; that commit holds `7f86bbc5...`, C15-5.)

**(b) `test_C4_git_state_and_env_record` (`tests/test_review_fixes.py`): pre-existing; strictly an environment
matter.** The test copy is a tar copy with no git work tree. `machine.git_state()` then returns
`{commit: None, clean: None, error}` without `upstream` / `head_equals_upstream`. The test passes on the laptop.
Neither the test nor `machine.py` has changed since HEAD. The failure was already recorded in 13.2 and 14.2.
**Ruling: none; leave as is.** If a clean test-copy run is wanted, this one decorator is permitted and nothing else:
`@pytest.mark.skipif(not (paths.REPO_ROOT / ".git").exists(), reason="needs a git work tree; the H200 test copy is a
tar copy (REVIEW 13.2, 15.5)")`.

**(c) `test_a11p_curvature_against_autodiff_on_real_events`: pre-existing (since `70677c6`); an environment matter;
no production or tolerance defect.** On the laptop CPU, `log_ell[1]` gives autodiff 6.994e-4 against a second
difference of 7.453e-4: +6.57 %, identical with the HEAD files. The other two coefficients agree within 0.2 % and
0.5 %. On the test copy's GPU the test passes: `log_ell[1]` +1.22 %, the others 0.38 % and 0.59 %. The cause, from my
own scan at h = (0.25, 0.5, 1, 2, 4) x h0:
- on the CPU: -10.5, +12.7, +6.6, +4.7, +16.2 %;
- on the GPU: +29.5, -0.1, +1.2, +4.8, +15.4 %;
- seven tiny shifts of c on the GPU: +1.2 to +3.2 %.

The large-h end grows like h² (truncation, about +1 % at h0). Below that, float32 rounding of the per-event values
dominates. `log_ell[1]` is the least resolved of the three (|H| h² about 1.7e-5 nat on 256 events, against 1.1e-4
and 4.6e-4), so the 2 % agreement there depends on the arithmetic and the fold-point stream. Autodiff itself is
consistent with the moderate-h differences on both devices. The production check is not affected: `curvature_check`
ranks candidates by resolution, runs on the GPU only (through `on_gpu`), and passed on the machine of record. The
docstring of the test defines it as a test that runs on the GPU when one is present. **Permitted change** (test-only;
no tolerance, coefficient, event count or step change):

    @pytest.mark.skipif(not torch.cuda.is_available(),
                        reason="GPU test (see its docstring): on a CPU-only run the float32 second difference of "
                               "log_ell[1] is not resolved to 2 % (REVIEW.md section 15)")
    def test_a11p_curvature_against_autodiff_on_real_events():

With (a) and (c) applied, plus the fixture of 15.4, a scratch copy gave on the laptop CPU: 68 passed, 1 skipped (this
test). If any of these changes goes into the commit, `test_run_m2a.py` is to be run once more in the test copy
before the job. Expected there: the r9 test skipped (no git), the curvature test passed, all else passed.

### 15.6 Findings

**(A) blocking:** none.

**(B) to fix before a later step**
- **B15-1** (15.3). The empty-dict residue in `stage1_decisions`. On the machine of record, any re-issue of the
  Stage-1 table already differs from the table of record (`decisions.step0_parity: {}`; this predates the change), so
  `stage2` / `a11p` would be refused. A control with a recorded warning would add `decisions.warnings: {}`. Fix
  before any re-issue of `report`, `stage2` or `a11p` on the machine of record. Not needed for this job.
- **B15-2** (15.4). The test-safety fixture. Add it before the next change of the driver or its tests, or with this
  commit (test-only).
- **B15-3** (text, STATUS R7, with this commit or the copy-back commit). R7.3: delete or correct the parenthesis "a
  later re-issue at a new commit changes only their commit line" (15.3). R7.2: add that the laptop GPU was visible to
  the test process that started the phases (15.4).

**(C) remarks**
- C15-1. The exclusion is by exact name and prefix. A future variant name (`A0k_s0_x2`) would not be excluded, and a
  future key with the prefix would vanish from the Stage-1 table. Keep this in mind when the controls are extended.
- C15-2. `k64_escalation` treats a non-finite Δ or SE as "outside", which would lead to "frozen". This cannot occur,
  because the registry refuses non-finite per-event values. Treating such a value as "not evaluable" would fail
  closed.
- C15-3. Cosmetics. The short-event table also lists the mirror pairs A0k - A11k and A2sk - A11k. The listing's
  guards row prints seed `-1` and `k_train None None`. The G-region margin cell carries `(n ...)` where the G-K and
  G-bulk margins do not.
- C15-4. Reading the outcome. A0k is started at the legacy coefficients and gets 4,000 steps at K = 64, as its twin
  did at K = 16. If the outcome is "A11k_s0 stays frozen" while an A0k seed is "not converged" in the report's
  convergence table, the comparison may understate A0k. In that case, put the numbers before the user instead of
  treating "frozen" as final. The twin definition itself is right for the purpose:
  - A0k is A0 with K = 64, so A0k - A0 is the K effect of the legacy structure.
  - A2sk shares A11k's start and schedule, so A11k - A2sk isolates the halo at K = 64.
  - Each structure difference at K = 64 stands beside its K = 16 counterpart, which has the same asymmetry of start.
- C15-5. In sections 13.3 / 14.4, `a76f96b4...` is attributed to `732039b`; it is the version of `b0c0f1c`.
- C15-6. A diverged control (its class is not exploratory) is recorded as "diverged - awaiting diagnosis", so a later
  re-issue of `stage2` would be refused until a diagnosis is on file. This is consistent with the hard stop, and the
  author flags it as reading (3).
- C15-7. My test-copy count (142 passed, 0 skipped) differs from the author's (139 passed, 3 skipped) only because my
  root holds templates.

### 15.7 The job: what to read, what to copy back, when to stop

Preconditions: clean clone at the reviewed commit; `A0`, `A2s`, `A2c`, `A11`, `A11k` of seeds 0 and 1 registered
(all are in the repository copy of the registry); no other campaign job running. The command is STATUS R7.3's
(`launch.sh m2a_k64 .venv/bin/python -B shape-form-martin/scripts/run_m2a.py k64-controls`). It should take about 5
minutes, or up to about 10 minutes if the host-side stall of the G-region step recurs.

**Read in the log, in order:**
1. The start line: machine `h200-g1056-97b197a7`, `git` with the reviewed commit and `clean: True`, stage
   `m2a_dist`, `file-access guard ACTIVE`; then `=== phase k64-controls (stage m2a_dist ...`.
2. `memory probe (k_train 64, batch 256, 205842 hits): peak ... -> fits`, once before `[A0k_s0] built` (smoke 1.33 GB)
   and once before `[A2sk_s0] built` (smoke 1.79 GB).
3. For each of `A0k_s0`, `A0k_s1`, `A2sk_s0`, `A2sk_s1`:
   - `built component {'variant': 'legacy_centre'}: 101 constants` (A0k), or
     `{'variant': 'survival_exact', 'start': 'm2a_dist/A2s_s<s>'}: 101 constants, kl_map 0.0` (A2sk);
   - `start: 4000 steps, batch 256, K_train 64 (iid), K_val 64, lr 0.003 -> 0.0002, ... seed <s>`;
   - `done: 4000 steps ...` and `registered: val ...`;
   - no `DIVERGED`, `BLOCKED` or `WARNING: ... non-finite` line.
4. `k64-controls guards: 6 runs (['A11k_s0', 'A2sk_s0', 'A0k_s0', 'A11k_s1', 'A2sk_s1', 'A0k_s1'])`, then exactly four
   `guard timing` lines, for `A2sk_s0`, `A0k_s0`, `A2sk_s1`, `A0k_s1`. A `WARNING: guard part ... took` line is timing
   only.
5. `k64-controls report: ... written; escalation rule: <line>`, then `=== finished ['k64-controls'] ===` and `.exit`
   0.

Then, in `RESULTS_k64_controls.md`:
- In the four-runs table, the column "record fields that differ from the twin's" must read
  `done.json spec: cls, k_train, name, notes, rung; done.json build_kwargs: none; done.json fit_config: k_train, name;
  init.json build_kwargs: none; init.json source runs: none` for every control.
- Then the escalation line, the convergence table (C15-4) and the guard table.

**Stop** (nothing after it; the user is told) on any of the following:
- a non-zero exit status, or any `refused`, `stopped before`, `STOP (PLAN 23 item 13 ...)` line or traceback;
- a `DOES NOT FIT` probe;
- a `DIVERGED` / `BLOCKED` / non-finite warning line;
- a `guard timing` line for `A11k_s0` or `A11k_s1` (their guard data is complete in the record; such a line would
  mean new files in a Stage-2 run folder);
- a recipe difference beyond the fields listed above.

**Copy back:**
- `registry.jsonl`. Expect 191 -> 199 rows; the first 191 must be byte-identical.
- `runs/m2a_dist/decisions.json`. Exactly the three new keys; no existing key changed.
- `gpu_time.jsonl`, appended lines only.
- `RESULTS_k64_controls.md` and `results_k64_controls.json`.
- For each control run: `done.json`, `init.json`, `fit_done.json`, `scores/<points id>/*.tag.json`,
  `g_region.json`, `g_region_star.json` and `guard_timing_*.json`. By hand, as for the earlier runs (git-ignored):
  `model.pt`, the `*.npy` arrays, `val_mass_monitors.npz` and `fit.log`.
- The job log, kept for reading.

Check before committing:
- `RESULTS.md`, `results.json`, `RESULTS_stage2.md`, `results_stage2.json`, `stage2_approval.json`, `plr.json` and
  every file of the existing run folders (`A11k_s0/1` in particular) are byte-identical to the repository copies.
- The host-detail check passes.

### 15.8 Not verified

- Training at full length.
- The real outcome of the escalation rule.
- The memory and time of the real fits beyond the probe batch, which is the same as in the smoke run.
- The behaviour of the commit part of start-up, which cannot run in the test copy. In the real clone,
  `require_clean_clone` refuses a dirty clone.
- A re-issue of the Stage-1 report from the real records with the new code. By reading and by the pure check of
  15.3 it differs from the table of record by the residue only.

`registry.jsonl`, `results/test_access.log` (`effa9734...`) and `common.py` of the repository are unchanged. Of this
file only this section was added.
