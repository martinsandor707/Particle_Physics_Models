# M2C build (θ track, zero-training geometry arm) and the transfer-manifest fix — independent review

Fable reviewer, fresh context. Started 3 December 2026, stopped at the user's request at 22:41, resumed and finished
on 5 December 2026. Reviewed state: the uncommitted working tree on branch `shape-form-martin` (code files last
modified 3 Dec 20:17–21:53; unchanged between the two sittings: `train.py` `ab92d0df…`, `registry.py` `9bfb07a4…`,
`provenance.py` `bddab9bc…`). Specification: `results/m2c_theta/PREREG.md` with the user's decisions of PLAN §35 item 2.
Units of every likelihood number: 10⁻⁴ nat per event. **No validation likelihood of any arm of this track was
computed or looked at**; every likelihood below is on training events with the stand-in network `mlp_std`, or on
constructed arrays. No test-derived file was opened, read, hashed or chmod-ed (the six campaign files are still
mode 000). `<scratch>` is the session's scratch folder `m2c_review/` (not part of the repository).

## 0. Verdicts

| Step | Verdict | Must be done first |
|---|---|---|
| (i) Commit of the θ build and the transfer fix | **GO** | nothing blocking; use the commit sequence of §9.4 |
| (ii) Copy of the five files and `verify` on the H200 | **GO** (after the commit is pushed and pulled there) | — |
| (iii) Job A `run_m2c.py verify tables checks zero_theta zero_geom` | **GO** (after (ii) reports PASS) | — |
| (iv) Job B `run_m2c.py … fit_theta2 fit_theta3 converge guards report` | **NO-GO as it stands** | A1, A2 fixed and re-checked; A3 = the user's confirmation of the X2 reading (§7 (i)), recorded as a dated amendment of PREREG |

Job B is held by a defect in the mechanical application of one pre-registered rule (the guard set, A1), a
mis-pairing in a low-probability branch (A2) and one ambiguity of PREREG that governs trained arms only (A3).
Nothing found puts job A, the tables or the zero-training rows in doubt.

## 1. What ran where

| What | Where | Result |
|---|---|---|
| `tests/test_conditioned.py`, `test_run_m2c.py`, `test_transfer_package.py` | laptop CPU (GPU hidden, 4 GB cap) | 85 passed (3 and 5 Dec) |
| `test_train.py`, `test_registry.py`, `test_provenance.py`, `test_geometry.py`, `test_metric.py` | laptop CPU | 78 passed, 17 skipped (CUDA-only and data-dependent tests) (3 and 5 Dec) |
| `test_run_m2b_list.py`, `test_run_m2a.py`, `test_review_fixes.py`, `test_models.py`, `test_dist_factory.py`, `test_run_teacher_k64.py` | laptop CPU | 203 passed, 9 skipped, 2 failed — the two known failures (§8) (3 and 5 Dec) |
| `test_train.py`, `test_registry.py`, `test_provenance.py`, `test_metric.py` (CUDA paths) | H200 test copy, slot `rb`, root `m2crev`, job `rv_tests`, 3 Dec | 76 passed, none failed or skipped |
| HEAD against changed library, θ-blind path (`<scratch>/probe/inner.py`) | laptop CPU | identical for both fits (3 and 5 Dec; §5) |
| the same with `registry.evaluate` and guards | H200 test copy, job `rv_probe`, 3 Dec | identical throughout (§5) |
| `run_m2c.py --smoke tables` (tables only; my root has no stand-in rows) | H200 test copy, job `rv_tables`, 3 Dec | 20 arrays, node counts 545–546 (§3) |
| Tables, front face, renormalisation, bulk quantity, probe (`<scratch>/calc_geom.py`, `calc2.py`) | laptop CPU, 4 threads, 4 GB cap | §3 |
| Carry-over mode on a synthetic tree and on the real tree, under an audit hook and `strace` (`<scratch>/carry_audit.py`, `real_carry.py`) | laptop | §9 |
| Guard rules on constructed arrays (`<scratch>/rule_check.py`) | laptop CPU | finding A1 |

On 5 Dec the logs of my four jobs of 3 Dec and the small table files were fetched again from the test root into
`<scratch>/h200/` and re-read; the working tree had not changed since (same file hashes), so the jobs were not
repeated. No check is outstanding on that machine.
Not run by me: the complete smoke pass of `run_m2c.py` (it needs Track A / Track B smoke rows in the output root)
and the re-issue of the θ-blind reports on a smoke root. For the smoke pass I read the builder's primary records in
the test area (job log `m2c_smoke1` and `checks.json` of root `ta/m2cpre`, read-only): all ten phases in order,
exit 0; S1 bit-identical for all ten bases on the H200; S9 bit-identical for all ten fits; S12 passed 16 times; S13
passed with X1, X2, G-bulk and G-region all "failed"; S14 passed for every fit. For the reports I have STATUS §4.2
only (§12).

## 2. Question 1 — fidelity to PREREG §10.1 (B1–B9): PASS WITH AMENDMENT

| Item | Finding |
|---|---|
| B1 `configs/m2c/frozen.json` | PASS. All eight objects equal the registry rows of the machine of record (checkpoint, weights, K = 64, K = 1024 and bulk hashes, k, stream) and, for the four frozen objects, PREREG §1.2 (`<scratch>/static_checks.py`). `closed_form_finalist` is a named parameter. Its `status` text still says "subject to the user's final word"; the user decided on 3 Dec (PLAN §37): C1 |
| B2 tables | PASS. Ā (F, FS, FSB, FS with O^z, FS with O^k) and T from training events only; 128 equal-count bins by `np.quantile`, node position = mean of −cos θ, float64 accumulation, float32 storage; linear interpolation in −cos θ with the weight clamped (constant continuation); hard-bin tables 64 and 256; validation acceptance arrays as node counts with an exactness check; one JSON record with hashes; never overwritten; `load_tables` hash-checked. Recomputed independently: §3 |
| B3 maps | PASS. One shared pre-softmax function `factor_pre` (+ `renorm`), used by every zero-training row, Θ2 and Θ3; operation order of `geometry.apply_acceptance` (unit test: bit-identical). Θ1-diag takes the front-face array, which is a function of θ alone (§3). Rows naive / hard-64 / hard-256 / probe / NC1 / NC2 and the geometry rows G, G-naive, G-line-z, G-line-k (each with its own training mean), G-all, GNC1 / GNC2 are as PREREG §2.1, §2.3, §5; permutations seeded 20261126, π₂ inside quintiles |
| B4 models | PASS. Θ2: 625 trained, 3,841 frozen (16 inert with m = 0); Θ3: 3,873 trained (32 inert); output layer of ψ and w_u exactly zero, step 0 equals the Θ0 map bit for bit (§3); input 10·u·m with u = 1/cos θ − 1.1; gate σ((300 − z′_c)/50) at the cell centres; the base of Θ2 is evaluated under `no_grad`, has `requires_grad = False`, stays in eval mode and is not in the optimiser (`train.fit` takes `requires_grad` parameters only); the EMA uses `lerp_`, which is exact for an unchanged weight. Θ3 trains a deep copy |
| B5 `train.py` | PASS. `aux=None` runs the previous statements (§5) |
| B6 provenance / registry | PASS (§4) |
| B7 driver | PASS WITH AMENDMENT. Run list = PREREG §2.4 (22 + 22 zero-training rows, six fits, four possible reruns); T_Θ as registered (K = 64, 6,000 steps, cosine 10⁻³ → 10⁻⁴, batch 256, last iterate, EMA 0.999, `deterministic = True`, seeds 0 / 1 chain-wise); pins by hash; S1–S8, S11 before any row, S13 after the first two rows, S9 / S10 / S12 before a fit, S12 / S14 after; tolerances as PREREG §3; hard stops exit 3; divergence recorded, job continues; convergence from two four-evaluation windows, reruns of a pair with doubled steps. Amendments: B1–B4, B6 of §11 |
| B8 report | **FAIL in one rule** (A1), one branch (A2); otherwise the rules are applied as written: the six primaries on d^B with "counts" (−5 and −3 SE; −2.5 same sign; two-chain mean −5), voiding, promotion (a)–(e), X1 / X2 three-valued on the distance to the threshold, `flagged*` governing with `flagged` printed, the finalist rule over exactly `Theta0-N`, `Theta0-F`, `Theta2` (any other name raises) with the per-chain 1-SE tables, control readings of §5. Presentation gaps: B5 |
| B9 transfer | PASS (§9) |

## 3. Question 2 — mathematics checked independently: PASS

All numbers from `<scratch>/calc_geom.py` and `<scratch>/calc2.py` (5 Dec; logs beside them).

| Check | Result |
|---|---|
| Front face, closed form. A point (r cos α, r sin α, z′) is in front of the plane iff −r cos α sin θ + z′ cos θ ≥ −10.25, i.e. cos α ≤ c = (z′ cos θ + 10.25)/(r sin θ): fraction 1 for c ≥ 1, 0 for c ≤ −1, else 1 − arccos(c)/π | my own count of the 2 × 2 × 64 nodes against `geometry.acceptance` (what `build_tables` stores for Θ1-diag): 256 training events: identical in all 1,048,576 cells; 128 validation events (geometry only): identical except one cell, by two nodes (a float32 tie on the plane). Against the exact azimuthal integral: max 0.0143, mean 4.8·10⁻⁴ (the size S5 measures) |
| A^F depends on θ only | the cached rotation has R[0,2] = float32(−sin θ), R[1,2] = 0, R[2,2] = float32(cos θ) for all 69,783 training events: true for all three |
| T, node positions, counts, Ā^F, Ā^FS, Ā^FSB from the origin file, all 69,783 training events, laptop CPU, my own accumulation | counts 545–546; against the builder's `TableBuilder` on the same per-event arrays: edges, counts and node positions equal; T, Ā^F, Ā^FS, Ā^FSB and the 64-bin table equal bit for bit (max 0.0); recombination Σ n_b T_b / N − Ā^FS: 3.3·10⁻⁸ (S4 allows 10⁻⁶) |
| The same against the laptop's audit arrays (laptop GPU) | Ā F / FS / FSB: 1.8·10⁻⁷ / 1.6·10⁻⁷ / 1.8·10⁻⁷ (S4 allows 10⁻⁵); 64-bin table: edges equal; max 7.2·10⁻⁶ (two quadrature nodes of one event in a bin of 1,090), 155 of 262,144 cells above 10⁻⁶ — CPU against laptop GPU (S4 allows 2·10⁻⁵) |
| Interpolation of §1.4 step 3 | `theta_template` against my formula at 208 angles: 0.0; constant continuation below the first and above the last node; node values reproduced at the node positions |
| Origins | O_z = 4882.15 − z_b cos θ: max 6.1·10⁻⁵ mm (training), 6.0·10⁻⁵ mm (validation); O^z and O^k of the builder against my formulas: 0.0 mm |
| Sizes | S / short: 69,105 / 678 (training), 14,784 / 166 (validation); first-layer starts in training 67,905 — all as in PREREG §1.1 and §12.2 |
| Renormalisation and M_e (384 training events of S, stand-in map, fold points of `common.test_nll`) | `score_maps` with the model's own map = `metric.test_nll` bit for bit: true. My float64 NLL (ĝ from the renormalised density, M_e = mass of the renormalised map in front of the flat cut, linear inside the z-bin of z_b) against `score_maps`: max per event 2.9·10⁻⁵ (base), 2.1·10⁻⁵ (Θ0-type map), 2.1·10⁻⁵ (probe) — float32 rounding of the metric; exp(log_mass) against my M_e: 7·10⁻⁷; every renormalised map sums to 1 within 7·10⁻⁷. PREREG §1.5 identity (the normaliser cancels): (NLL_Θ0 − NLL_base) of the code minus Δ_e of the formula: max 3.1·10⁻⁵ per event. So M_e is the renormalised map's mass in front of z_b for every arm, and no term of the metric is changed |
| Bulk-restricted quantity (PLAN §13 A4: stratum z_b ≥ 1221 mm, `Bulk(1150, 1, renormalise, short="raise")`; region z′ ∈ [−200, 1150) × rings 0…30, hits and normaliser alike) | my own implementation against `score_maps(bulk=…)`: max per event 2.9·10⁻⁵ / 2.0·10⁻⁵ / 2.0·10⁻⁵; `BULK_SPEC` and the stratum constant are those of A4 |
| Probe | bulk: max 3.8·10⁻⁶ nat per event, mean 1·10⁻⁸ nat (design number 5.7·10⁻⁶); report metric −34.6 ± 13.5 against −ln 10 × energy behind z_b −32.2 ± 10.8 on the same 384 events (an exact equality on the unit test's synthetic map, where fold boxes stay inside their cells; on real events only approximately: 47 events with a hit behind z_b carry all of it; the per-event gain differs from −ln 10 × the energy of hit centres behind z_b in both directions, because cells and fold boxes straddle z_b); mass beyond z_b 0.0022 (base) → 0.0029 (Θ0-type) → 0.0264 (probe, × 9); `behind` term −30.9 ± 10.4; flagged + inner + normalisation = NLL within 2·10⁻⁵ |
| Trained arms on 512 training events with my tables | (frozen, trained, inert) = (3,841, 625, 0) for Θ2, (3,841, 625, 16) for Θ2c, (0, 3,873, 0) for Θ3, (0, 3,873, 32) for Θ3c; the K = 64 arrays at step 0 equal those of the Θ0 map bit for bit for all four |
| Frozen base | Θ2 under AdamW over **all** parameters with weight decay, three steps: base weights hash unchanged, base gradients `None`, base in eval mode, ψ moved. Through `train.fit` with EMA: base hash unchanged in `state`, in `ema_state` and in the live object; the SHA-256 of the per-event inputs is stored |
| Strata, permutations, gate, u (validation geometry only) | contained / side-leaking 11,096 / 3,854 (`exit_depth`) and 9,537 / 5,413 (`axis_exit`), as PREREG §1.1; π₁ has 1 fixed point, π₂ has 4 and stays inside the quintiles (5 × 2,990), classes equal to the audit's; u from −0.0986 to +0.1361, one validation event outside the training θ range; gate 0.99995 at z′ = −193.6 mm, ≤ 0.0466 for z′ ≥ 450 mm, ≤ 3.4·10⁻⁸ for z′ ≥ 1150 mm, ≤ 9.3·10⁻⁹ for z′ ≥ 1221 mm |
| S7 (i) predicted with the driver's own sample | mean \|ΔA\| = 1.32·10⁻³ between (2, 64) and (4, 512) on the 256 training events the driver will draw (criterion 2·10⁻³). S7 (ii) was not predicted (it needs N*₀; the audit's value is −0.04 ± 0.10 against the limit 0.3) |
| H200 against laptop (jobs `rv_edges`, `rv_tables` of 3 Dec; `<scratch>/h200_compare.py`) | numpy 2.5.3 on both; `np.quantile` 64-bin edges of the H200 equal to the audit's `edges` bit for bit (SHA prefix `6b08cb7d…`; laptop today: the same SHA for 64, 128 and 256 bins and for the 128 node positions; the H200's 128-bin edges, node positions and counts of the smoke tables equal mine bit for bit); Ā^F computed on the H200 GPU by `build_tables` equal to the laptop-GPU audit array in every cell (max 0.0). S4's two comparisons with the audit arrays are therefore expected to pass |

## 4. Question 3 — separation of the conditioned world from the θ-blind world: PASS (remarks C2, C3)

- **Writers.** `registry.evaluate_conditioned` accepts exactly the stages `m2c_theta`, `m2c_geom` and their smoke
  stages, and only the input labels of that stage; `registry.evaluate` refuses those stages and any model that needs
  per-event inputs, before start-up. Rows carry `conditioned`, `inputs`, `base`, `tables` and no `vs_mlp` /
  `vs_formula`. Every array of such a row is tagged with the points field `inputs`.
- **Readers.** `registered_row` (without `conditioned=True`), `row_array`, `select_1se` and `table` refuse or leave
  out conditioned rows. The other readers of the registry in tracked code (`run_m2b_report.py:65`,
  `run_m2b_ensembles.py:211`, `run_teacher_k64.py:297/472`, `run_m2b_lib.py:267`, `rescore_registered.py:105`)
  filter by their own stage. No row of the two tracked registries (207 + 8 rows) is touched by the new refusals.
- **Deltas.** `check_pairable` (hence `paired_delta`, `paired_difference`) refuses a conditioned array with a
  θ-blind one. The report forms every arm − base difference in one helper (`run_m2c_report.diff`) through
  `provenance.cross_boundary_delta`, with the allowed set read from `bases.json`, which exists only if S1 passed
  and lists the registered K = 64 / K = 1024 / bulk arrays of the ten bases and their pass-through hit-class and
  monitor arrays from the very pass whose NLL array was bit-identical. The only θ-blind delta in an M2C table is
  D_blind of §6.4 (§7 (ii)). No M2C number can reach a θ-blind table.
- **C2.** The allowed set is an argument of `cross_boundary_delta`: the protection is the single caller, not the
  function. **C3 (teacher-only rows).** No M2C code names stage `m3_teacher`; bases come only from the explicit
  names of `frozen.json`, whose hashes are those of `m2b_mlp` / `m2a_dist` rows without `extra.teacher_only`; a
  teacher array is θ-blind and not in `bases.json`, so it can be neither paired nor used as a base. There is no
  explicit refusal; a three-line one in `verify_frozen` (stage ∈ {`m2b_mlp`, `m2a_dist`}, `extra.teacher_only` not
  set) would make it mechanical.

## 5. Question 4 — bit-identity of the θ-blind path: PASS

- **Reading the three diffs.** `train.py`: with `aux=None` the validation loop, the training step, the checkpoint
  dictionary (same keys, same order), `model.pt` and the done-marker are produced by the previous expressions;
  `_check_aux_stored(None, None)` passes. `provenance.py`: no tag field is written for θ-blind arrays;
  `check_pairable` takes the old comparison when no array is conditioned. `registry.py`: `evaluate` gains two
  refusals before start-up and nothing else; the four readers gain refusals that no θ-blind row can trigger.
  One inaccuracy: the comment at `registry.py:315` says the θ-blind path imports nothing new, but `evaluate` now
  imports `sfm.conditioned` (and `sfm.geometry`) on its first call; the import creates no tensor and draws no
  random number (C4).
- **My own run, GPU (3 Dec, H200 test copy).** One interpreter per variant, the HEAD sources of the three modules
  (SHA prefixes `16b0000b`, `3e7f75d3`, `e10ae3c5`) loaded in place of the changed ones: 40-step fits of
  `field_mlp_std`, K_train 16 and 64, EMA, `deterministic=True`; `registry.evaluate` (guards for K = 64); `mlp_std`
  with fixed weights. Weights, EMA weights, history, validation arrays, the registry rows (all fields except names,
  paths, times), guard arrays, `registered_row`, `row_array`, `table`: identical. The hashes are those of STATUS §4.2
  (K_train 16 weights `fe3b8990de4b1d43…`, EMA `cb90c49ec9b1a5c5…`; K_train 64 `bd2af2783a3a7178…`, `a3699baac3f7a3c2…`;
  `mlp_std` K = 64 `a945ce3a7422a571…`, K = 1024 `facb31878ea8…`), reached independently.
- **My own run, CPU (5 Dec).** The same probe on the laptop CPU (fits and `val_nll`; `registry.evaluate` is CUDA-only): weights, EMA weights, history, validation array and the key sets of `checkpoint.pt`, `model.pt` and the done-marker identical for HEAD and changed code, K_train 16 and 64 (`<scratch>/probe/local.log`). The CPU hashes of 3 Dec and of 5 Dec differ from each other in the ninth digit of the validation mean (the laptop's system libraries were updated in between); on each day the two variants agree. The GPU hashes are the ones that matter and equal the builder's.
- **Reports.** The Track A / Track B / teacher report scripts are unchanged; the registry functions they call are
  the ones covered above. The byte-identity of re-issued reports on a smoke root (STATUS §4.2) was read, not
  reproduced (§12).

## 6. Question 5 — the builder's choices where PREREG was silent (STATUS §2)

Sound and not needing the user: stage names (1); table location and the added front-face array (2); float64
interpolation weights, float32 result (3); the shared function (4); Θ3 as a zero-initialised extension of a copy
(5); `ParamCounts` (6); K = 1024 for rows of class P, C, D, S and the trained rows only (8); S2 on all four objects
(9); S3 read per coordinate (10: laxer than a Euclidean 0.01 mm by √2 at most, against measured 1.7·10⁻⁴); fixed
check seeds (11); S9 as written, S12 before and after, S14 at 10⁻⁶ (12); S13 once, re-checked by `guards` (13);
windows of exactly four evaluations (14); NC3 for every Θ2 run, no X1 / X2 (15); "negative at 2 SE" (16); X1 on
the per-event margin m_arm − 1.1·m_start (16: the threshold is itself a sample mean, so this is the correct paired
form); controls read on d^B, "GNC loses" = mean > 0 at 2 SE (17: stricter than "loses"; an unresolved positive value
would be reported as a failed reading and go to Gate 2c, which is the cautious side); winner's curse `bias` if the
finalist is the lowest-mean candidate, else `null_bound` (18: `null_bound` bounds the bias of any data-dependent
selection; report only, the claim is B10 — see B7); first-layer stratum |z_b cos θ − 1219.75| ≤ 0.01 mm (19);
literal quintiles with the audit's classes recorded as equal (20); smoke stand-ins, and S7 recorded as "not run on
smoke data" with a stand-in origin (21: that branch cannot be taken in real mode); no re-measurement of passed
checks (22); benchmark files verified (23); `--pin` on the laptop only (25).

- **S10 on a copy with a non-zero output layer (12): sound.** With the zero output layer the gradient of every
  weight behind it is zero for either mask, so the plain check would say nothing.
- **S10, order (12): deviation, B1.** The equality of the initial weights of a mask pair is checked when the
  second arm of the pair is built, after the first arm's fit. PREREG asks for S10 before every arm's first step.
- **S1 extended (7), X2 (16), additivity (24):** §7.

## 7. Question 6 — rulings on three points of PREREG (made without any result of this track)

**(i) X2 is stated two ways.** Table: "fails iff ≤ −1 and ≤ −2 SE". Paragraph below it: "For X1 and X2 the
verdict is formed on the distance to the threshold: failed iff beyond it by ≥ 2 SE, passed iff inside it by ≥ 2 SE,
undecided otherwise." **Ruling: the distance rule (as built).** Reasons: §4.4 opens with "verdicts are
three-valued", and only the paragraph defines three values; X1's row uses the same construction ("exceeds … at
≥ 2 SE"); read literally, the table gives a definite verdict to a value that cannot be told from the threshold.
The two readings never contradict each other in the direction that matters: whatever the distance rule passes the
table does not fail, and whatever it fails the table fails; they differ only where the distance rule says
"undecided", which sends the comparison to Gate 2c and stops the automatic selection (`<scratch>/rule_check.py`:
−1.1 ± 0.2 undecided against "fails"; −0.9 ± 0.2 and −3.0 ± 2.0 undecided against "does not fail"; the probe's
design value −12.6 ± 1.5 fails under both). Amendment asked for: print the literal-table verdict beside the
distance verdict in the guard table (B5). **Needs the user's confirmation: yes, before job B** (X2 is applied to
trained arms only; S13 in job A uses it on the probe, where a disagreement of the two readings would be a hard
stop in any case).

**(ii) §6.4 puts D_blind, a θ-blind delta, into an M2C table, against R6 and §4.4 (iv).** **Ruling: §6.4 stands as
the one specific, pre-registered exception; R6 and §4.4 (iv) are read "except the additivity table of §6.4".**
Reasons: §6.4 defines the table and its columns explicitly, and §6.3 forbids the word "additive" without it; §4.1
names the registered twins as admissible bases of the one cross-boundary function for exactly this purpose; the
interaction is, identically, (x[base] − base) − (x[twin] − twin), two differences that PREREG allows. As built:
D_blind is formed from the two registered θ-blind arrays, labelled, used for nothing else. **Needs the user's
confirmation: yes, because it qualifies the user's own rule that the geometry arm is never put beside a θ-blind
delta (PLAN §14, U2) — before the M2C report is used for Gate 2c, not before job A or job B** (the arrays are the
same either way; without the column the table would show D_Θ0, D_G and the two interactions only).

**(iii) S1 names four objects; the builder requires the twins and both benchmarks as well.** **Ruling: accepted.**
§4.1 rests every arm − base pair on S1's certificate that the conditioned path gives the bits of
`common.test_nll`, and the twins and benchmarks are bases of registered rows; the outcome for the four named
objects is recorded on its own (`four_frozen_objects_passed`); the extension can only stop earlier, it cannot
change a number or a rule outcome. **Does not need the user's confirmation**; to be listed for information in the
same amendment. (S4 also requires the 64-bin edges to equal the audit's: the same kind of strengthening; it holds
on the H200, §3.)

## 8. Question 7 — tests: PASS

- The suites test what they claim. Spot-read: zero initialisation against the Θ0 map and against
  `apply_acceptance`; counts; mask gradient; optimiser step; `score_maps` against `metric.test_nll` (K, chunked K,
  bulk on a subset with the index check); the probe identity on a synthetic map; refusals of the registry and of
  `cross_boundary_delta`; rules on constructed arrays; the carry-over tests of the transfer script.
- **Gap:** no test builds a comparison in which some guards have no verdict; that is how A1 passed unnoticed. The
  fix of A1 must come with such a test (trained arm, resolved bulk gain, report-metric difference not negative at
  2 SE → set "undecided", promotion "undecided — Gate 2c").
- **Safety fixture of `test_run_m2c.py`: effective.** It replaces `run_m2b_lib.start`, `run_m2b_lib.run_on_gpu`,
  `sfm.machine.startup`, `sfm.train.fit`, `registry.evaluate_conditioned` and `paths.check_output_path` (for any
  path under `results/`) by failures; every writer of the campaign reaches the last one through the module
  attribute. `registry.evaluate` is covered through `machine.startup`. The tracked registry and `test_access.log`
  are compared before and after the module. The whole module is skipped when CUDA is visible. After my runs
  `git status` listed the same entries as before, plus this file and the other reviewer's.
- **Failing tests (PLAN §23 item 13).** Two tests fail on the laptop CPU, with the messages recorded in `results/m2a_dist/REVIEW.md` §15.5: `test_r9_compare_on_the_real_approved_table` (the table's SHA-256 `b4d3e3d7…` against the expected `a76f96b4…`: §15.5 (a)) and `test_a11p_curvature_against_autodiff_on_real_events` (`log_ell[1]` +6.57 % on the CPU: §15.5 (c)). **Ruling:** both pre-existing (the same messages are recorded in §15.5, written before this build existed; the tests are in `tests/test_run_m2a.py`, which this build does not touch); strictly fixture (a) and environment (c) matters; no production code or tolerance is involved; the permitted changes are exactly those written out in §15.5 (a) and (c), nothing new. The third known failure, `test_C4_git_state_and_env_record` (§15.5 (b)), occurs only where there is no git work tree; it passed here. The builder's failures and errors of `test_geometry.py` and `test_transfer_package.py` in the test copy come from the file-access guard of test jobs (a Parquet reader import; synthetic files with deferred names): an environment matter; both files pass on the laptop, where they belong, and no change is needed. No incident beyond these: nobody changed or re-ran a failing test.

## 9. Question 8 — the transfer fix: PASS

**9.1 (a) Carry-over mode.** Code path read: with `--carry-deferred`, `list` takes the eight entries from
`git show HEAD:…/MANIFEST.json` and `…/SHA256SUMS`, checks each file by `os.stat` only (regular file, size, recorded
modification time where the committed entry has one, not modified after the time its SHA-256 was computed) and
skips the readability test and `sha256_file` for them; an array cross-check on a deferred file is refused; the
`checksums_stat`, `meta` and `checksums` cross-checks read JSON records, not the file. My own tests
(`<scratch>/carry_audit.log`, `real_carry.log`, 5 Dec; the same results as on 3 Dec):
- synthetic tree, eight deferred files at mode 000, audit hook on every event that names one of them, `strace -f`
  on `open*`, `chmod*`, `utimensat`, `truncate`, `unlink*`, `rename*` (47 processes, git children included):
  `list --carry-deferred` and `verify --source-machine --carry-deferred` exit 0; **no audit event and no traced
  system call names a deferred file**; mode, size, mtime, ctime and atime unchanged; the carried SHA-256 equals the
  true one; every deferred entry has `carried_over.re_hashed = false`. Control: the default `verify` opens all
  eight and the hook sees it.
- refusals: mtime later than the hash time, another size, missing file → exit 1, nothing written; a second
  carry-over (from a carried manifest) with the mtime changed by 5 ns → `list` and `verify` exit 1; a locally edited
  manifest is not the source; `--carry-deferred` without `--source-machine` → exit 2.
- real tree, outputs to `<scratch>` (`--out`), under a guard that refuses any open / chmod / utime / remove /
  rename of the eight real files and under `strace`: exit 0, PASS (85 checks), no guard hit, 0 of 8,839 traced
  calls name a deferred file; the six files are still mode 000.
- Limit (C5): at the first carry-over from a hashed manifest, seven of the eight entries have no recorded mtime;
  a change that kept the size and back-dated the mtime would not be seen. The hash check proper is
  `verify --after-gate2c` on the H200.

**9.2 (b) Regenerated outputs.** Against HEAD: 78 → 83 entries; none removed; size, SHA-256, phase, list,
destination and flags of all 78 unchanged; the eight deferred entries the same, all carried over (hashed at
`83ab7bd`, 25 Nov); the five files of PREREG §7.1 with the sizes and SHA-256 of PREREG, which I also computed from
the files; origin pair in `files_b_inputs.txt` (same path, ignored by `shape-form-martin/.gitignore` `cache/`),
the three records in `files_b_laptop_records.txt` (destination under `cache/laptop_records/`); the two deferred
lists byte-identical. My own regeneration differs from the working-tree outputs only in the commit ids, the time
and a group-a size snapshot (`PLAN.md` has grown).

**9.3 (c) Citation audit.** All 21 + 12 checked citations match their lines in the working tree. Read against the
code, 3 Dec: the four re-pointed entries (`registry.py:455`, `:992`, `:750`, `test_refstream.py:141`) and more than
twenty secondary line references of the rewritten entries (`registry.py:713/727/979/994`,
`train.py:253/505/522/536/721`, `data.py:264/297/335/337/338/340`, `machine.py:120`, `run_m2b_lib.py:67/119`,
`run_m2a_lib.py:126/253/328`, `parity.py:300/314/318/350/353/418`, `build_cache.py:40/43`, `paths.py:40/45/54`,
`refstream.py:60`): all correct. The eight removed entries: `FORMULA_OF_RECORD`, `BUDGET_S`, `_bench_guard_arrays`
and `LOCAL_GRID` no longer occur; `run_m2a.py:401` pairs with the formula array of the live stream,
`run_m2b_ensembles.py:234` with the reference set, `test_refstream.py:81/84` use `LAPTOP_GRID`. Left as the builder
says: the consequence text of `common.py:313` still calls grid 1056 a prediction (C6).

**9.4 (d) Commit sequence.** Facts: `list` counts group-a globs with `git ls-files`, i.e. in the **index**; a
staged file counts as tracked (checked on the synthetic repository). `verify` does not use the tables: it checks
the files listed in `MANIFEST.json`, and that the manifest's commit is an ancestor of HEAD. Only two globs are
affected: `src/sfm/*.py` (15 → 16 with `conditioned.py`) and `src/sfm/sr/*.py` (8 → 9 with `sr/anchor.py`).

One commit (checked end to end on the synthetic repository: laptop `verify` 0; a clone at the new commit with only
the "now" files copied: default `verify` 0, `git status` clean):
1. In the `GROUP_A` table of `scripts/make_transfer_package.py` set the count of `src/sfm/*.py` to 16.
2. Stage by explicit path: `configs/m2c/frozen.json`, `configs/m2c/list_recipes.json`, `src/sfm/conditioned.py`,
   `src/sfm/train.py`, `src/sfm/provenance.py`, `src/sfm/registry.py`, `scripts/run_m2c.py`,
   `scripts/run_m2c_report.py`, `scripts/make_transfer_package.py`, `tests/test_conditioned.py`,
   `tests/test_run_m2c.py`, `tests/test_transfer_package.py`, `results/m2c_theta/STATUS.md`,
   `results/m2c_theta/REVIEW.md`.
3. Run `make_transfer_package.py list --carry-deferred` (never without the flag). Expected: 75 files now, 8 carried
   over, group a 143 files, `conditioned.py` no longer among the untracked matches, manifest commit = the present
   HEAD. Then `verify --source-machine --carry-deferred` → PASS, and `test_transfer_package.py`, `test_run_m2c.py`.
4. Stage the six files under `transfer/` by explicit path; check `git diff --cached --name-only`; commit; push. Do
   not amend or rebase afterwards: the manifest names the parent commit.
- Two commits (code first, then count + regenerated outputs), as STATUS §10.1 describes, are equally valid.
- **PySR files.** Committed before step 1: set `src/sfm/sr/*.py` to 9 in step 1 as well (`list` refuses otherwise
  and names the pattern). Committed after: nothing to redo for the H200 — `verify` there does not look at the
  counts — but the next `list` (at the latest for the transfer after Gate 2c) needs the count 9. A review fix
  that moves a cited line of `registry.py`, `train.py`, `data.py` or `parity.py` makes `list` refuse until the
  citation is re-pointed; the fixes asked for in §11 touch `run_m2c.py` and `run_m2c_report.py` only, which are
  not cited.

**9.5 (e) Copy plan.** Confirmed from the code of `verify` (default mode): manifest commit an ancestor of HEAD;
the listed group-a files present and tracked; each of the 21 inputs at its live path and each of the 54 records
under `cache/laptop_records/` by size and SHA-256 — 70 are there since the first transfer, the origin pair and the
three records are the five new files; a record at its live path would fail, and none of the three is created there
by `git pull`; the eight deferred files searched by name in the clone and required absent. With the five files in
place and nothing else changed, `verify` passes and prints "deferred files absent: yes (8 checked: 7 test-derived +
the raw Parquet table)". All five destinations lie under `shape-form-martin/cache/`, which is git-ignored, so
`git status --porcelain` of the clone stays empty (the drivers' start and end checks need that). The tar commands
of STATUS §6 put the files at exactly the manifest's destinations.

## 10. Question 9 — the H200 run

**Safe to run unattended: job A yes; job B after A1–A3.** Start-up through `run_m2b_lib.start` (CUDA, TF32 off,
10 GB memory fraction, 4 threads from the launcher, clean clone in pristine mode, file-access guard); every GPU
section under the GPU lock with the free-memory check (exit 4, resumable); every write through
`paths.check_output_path`, in the two stage directories, the machine's `registry.jsonl` (append) and `jobs/`;
guard refusals of the job's own process are a hard stop after every phase; pins checked at start; tables and
passed checks never recomputed; registered rows, finished fits and diverged runs skipped on a re-issue; a diverged
fit is recorded and the job goes on.

**Job A — read in the log:** start line (machine `h200-g1056-97b197a7`, guard ACTIVE, caps, git clean); `verify:`
with the eight objects, "origin shipped file verified", the three records `True`; `tables: written (20 arrays) …
node counts 545 ... 546`; one `[check Sx] passed` each for S1 (10 of 10 bases), S2, S3, S4, S5, S6, S7, S8, S11; the
rows `T0_N_c0`, `Tx_N_c0`; `[check S13] passed` with all four verdicts `failed`; 42 further `registered` lines;
`=== finished`; exit 0. **Before job B is started:** `checks.json` holds S1–S8, S11, S13 as "passed" with
`smoke: false`; the registry grew by 44 rows (207 → 251), all of the two M2C stages, earlier rows byte-identical;
the clone is clean.
**Job B — read in the log:** per fit `[check S9:…] passed`, `[check S10:…] passed`, `[check S12:…:before]` and
`:after` (Θ2), the start line (6,000 steps, batch 256, K_train 64; 625 or 3,873 trainable parameters),
`[check S14:…] passed`, `registered`; `converge` with the moves, reruns only for a pair that moved ≥ 0.5; NC3 rows;
`guards: … -> guards.json`; the report; `=== finished`; exit 0.
**Stop conditions (both jobs):** any exit status other than 0 — 3 is a hard stop (wait for the user), 4 is "too
little GPU memory" (re-issue later), anything else is an unexpected error and is treated as a hard stop (a hash
mismatch of the tables or of the origin file surfaces as such an error, not as exit 3: B6); a `DIVERGED` line for a
primary or a control (the job continues; the run is "awaiting diagnosis" and is not repeated); a registry that
changed other than by appended M2C rows; a clone that is not clean.
**Stops that would not be code defects:** S4's comparison of the 64-bin table with the laptop's audit array (my
CPU recomputation already differs from the laptop-GPU array by two quadrature nodes in the worst cell; the limit
is five) and S7 (ii), which has not been measured with N*₀ and the true origin anywhere. Either would be a hard
stop for the user, as PREREG orders.
**Job B command:** put `verify` first (`run_m2c.py verify fit_theta2 fit_theta3 converge guards report`): PREREG
§1.2 lets the driver start only with the frozen objects verified, and job B alone verifies only the two networks
it loads (B4).

**Copy-back.** `runs/m2c_theta`, `runs/m2c_geom`, `registry.jsonl` of the machine directory, and the two job logs.
**The 610 MB are not all necessary.** Gate 2c's check R4 needs the validation acceptance array of the primary row
only (`tables/val_counts_FS.npy`, 122 MB), and PREREG gives it a fallback (recompute on the laptop: mean within
10⁻⁶, fewer than 1 % of events beyond 10⁻⁴). Recommended: exclude `val_counts_F.npy`, `val_counts_FSB.npy`,
`val_counts_FS_line_z.npy`, `val_counts_FS_line_k.npy` from the archive (their hashes are in `tables.json`; the
files stay on the H200, where nothing overwrites them): about 0.3 GB instead of 0.8 GB.

## 11. Findings

**(A) Blocking for job B**
- **A1 — the guard set calls "passed" what PREREG calls "undecided".** `run_m2c_report.py:264–269`: a guard
  without a verdict ("no report-metric gain to guard", "not evaluated") is dropped before `combine`. For a trained
  arm X1 and X2 always have verdicts, so a comparison whose headline counts while its report-metric difference is
  not negative at 2 SE gets the set "passed", and promotion part (e) becomes "passed" (`<scratch>/rule_check.log`,
  case A: d^B −8.00 resolved, d^R −2.59 ± 1.92 → set "passed"). PREREG §4.4: "a guard set is … passed if all
  passed", and for such a comparison "its guard set is undecided and goes to Gate 2c". Fix: the set is "failed" if
  an applied guard failed; "passed" only if **every** applied guard has the verdict passed; otherwise
  "undecided - Gate 2c" (the label "no report-metric gain to guard" may stay when no applied guard has a verdict —
  `combine` in the promotion already treats it as undecided). With a unit test (§8).
- **A2 — the run of record of a rerun pair.** `record_name` (`run_m2c_report.py:393`) takes the `_x2` run only if
  its done-marker exists. If a rerun diverges (or the job ends between the two reruns), the report pairs the rerun
  of one arm with the non-converged original of the other, and `ctrl_div` (`:488`) looks at the original control.
  Fix: once `decisions.convergence` records reruns for a pair, both `_x2` runs are the runs of record; a missing
  or diverged one makes P3 / P4 and the promotion "diverged — awaiting diagnosis" (void), never a silent
  substitution.
- **A3 — the user's confirmation of ruling (i) (X2)**, appended to PREREG as a dated amendment before job B; the
  same amendment should record rulings (ii) and (iii).

**(B) To fix before a later step** (B1–B6 best in the same change as A1 / A2, before job B)
- B1: S10 — compare the initial trained weights with the twin before the **first** arm's first step (build the
  twin under the same seed and hash it), as PREREG §3 orders.
- B2: `fit_theta2` / `fit_theta3` do not require S1–S8, S11 and S13 as passed; after a hard stop at S13 a later
  `fit_theta2` would train `T2_s0` (its start row exists). Call `require_checks` (with S13) at the top of both.
- B3: `phase_guards` (`run_m2c.py:1813–1814`) skips the positive-control check without a word if the comparison
  `Tx_N_c0 vs T0_N_c0` is missing; make that a hard stop.
- B4: job B with `verify` as its first phase (§10).
- B5: report content against PREREG §10.2 / §4.4 / §4.6 / §4.7 / §6.4: the report-metric numbers of `T3_s0` and
  `T3c_s0` appear in table 3 unless exploit-flagged, but §4.6 item 4 allows them in the monitor table only; G-mass
  is in the JSON, not in the guard table; the two 1-SE tables are in the JSON, the markdown shows best and eligible
  only; the additivity table gives the contained / side-leaking split for the interaction only (§6.4: each
  quantity) and prints report and bulk rows in one list (§6.4: separate tables); the GNC readings are printed
  among the θ controls, not under the geometry title; EMA rows are registered but shown nowhere; the literal X2
  verdict beside the distance verdict (§7 (i)); the figure of g·f_ψ against u (§4.7) is not built (before Gate 2c).
- B6: a non-finite EMA score, a table or origin hash mismatch and differing event numbers end the job with a
  traceback instead of the hard-stop line and exit 3 (they still stop it). Map them to hard stops, or keep the
  stop condition "any exit status other than 0".
- B7 (for B10): for a Θ2 finalist the gain that the winner's-curse correction applies to is taken against Θ0
  (`run_m2c_report.py:552–553`); PREREG §8 defines the claim row against the frozen base.

**(C) Remarks**
- C1: `frozen.json` `status` text is out of date (PLAN §37 R2 a). Correct it before the commit or leave it: job A
  records the file's SHA-256 in `tables.json`, so the file should not change between job A and Gate 2c.
- C2, C3: §4. C4: §5 (comment at `registry.py:315`). C5: §9.1. C6: §9.3.
- C7: `check_s8` proves (ii) on re-written copies of the map expressions, not through `make_map`; the rows' own
  dependence on θ alone rests on S8 (i), on the front-face check of §3 and on the row definitions read in §2.
- C8: the job log prints validation means of every registered row; that is where the track stops being blind.

## 12. Verified by my own computation or run, and only read

- **Computed or run by me:** everything in §1, §3, §5 (fits and scoring, CPU and GPU), §9.1, §9.2, the citation
  lines of §9.3, the commit sequence of §9.4 on a synthetic repository, A1 and the X2 comparison on constructed
  arrays, the frozen-object and registry checks of §2 and §4.
- **Only read (code or the builder's record):** the complete smoke pass of the driver in the test copy (STATUS
  §4.3: all 44 rows, six fits, four reruns, S1 / S9 / S13 on the H200); the byte-identity of the re-issued Track A /
  Track B / teacher reports on a smoke root (STATUS §4.2); S3 and S6 with the true inputs (STATUS §4.4); S7 (ii);
  the behaviour of `verify` on the real H200 clone (read from the code and run on a synthetic clone); A2, B1–B4, B6
  (read, not triggered).
- **Run on 3 Dec and not repeated** (the scratch folder was cleared during the pause): the four jobs in the H200
  test copy (`rv_probe`, `rv_tests`, `rv_tables`, `rv_edges`); their logs and small table files were fetched again
  on 5 Dec (`<scratch>/h200/`). The reading of the citation lines (§9.3) is of 3 Dec; the automatic check of all 33
  ran again on 5 Dec (in `list --carry-deferred` and in `test_transfer_package.py`). Everything else was run again
  on 5 Dec and its output is in `<scratch>`.

This file holds no host address, port, key path or home-directory path.

## 13. Re-check of the fixes for job B and of Amendment 1 (5 December 2026)

Same reviewer, same rules. Reviewed: the uncommitted working tree against HEAD `8c60eff` — `scripts/run_m2c.py`
(SHA-256 `b3312ff9…`), `scripts/run_m2c_report.py` (`31b7e807…`), `tests/test_run_m2c.py`, `STATUS.md` §11 and the
corrected point 2 of Amendment 1 in `PREREG.md` §15. Nothing under `src/`, `configs/` or `common.py` differs from
`577cf34`, the commit of job A. `<scratch>/r13/` holds my scripts and logs. No trained arm exists; I read no
likelihood of this track except one recorded figure of the probe that the amendment quotes (§13.6).

### 13.1 Verdict for job B: **GO**

`run_m2c.py verify fit_theta2 fit_theta3 converge guards report` as one job in the real clone, at a commit that
holds exactly these files (the two SHA prefixes above) and the corrected amendment and no other change under
`scripts/`, `src/`, `configs/` or to `common.py`; job A's output root as job A left it; clone clean after the pull.
No finding of class (A) or (B) is open for this step.

### 13.2 The findings, one by one

Verified by my own tests on constructed inputs (`<scratch>/r13/check_fixes.py`, 28 checks, all passed; one thread, no
campaign data), by the worker's unit tests (105 passed in the three suites, run by me), and on the H200 by my own
end-to-end smoke pass with the final files (slot `rb`, root `m2cr13`, seeded with the smoke stand-ins of `ta/m2cpre`:
smoke job A, then smoke job B, both exit 0).

| Finding | State | What I checked |
|---|---|---|
| A1 guard set | fixed | `guard_set`: failed if one applied guard failed, passed only if every applied guard passed, otherwise "undecided - Gate 2c"; my case of §11 (d^B −8 resolved, no report-metric gain at 2 SE) now gives the set "undecided - Gate 2c" and the promotion "undecided - Gate 2c (meets (a)-(d), guards undecided)"; the all-resolved control still gives "passed" / "promoted"; a zero-training arm without any gain keeps the label "no report-metric gain to guard", which the promotion treats as not passed |
| A2 runs of record | fixed | `phase_converge` writes the rerun decision to `decisions.json` before the first rerun starts (read; seen in my smoke root: `reruns` recorded for both chains). `pair_of_record`: no rerun → originals; rerun decided and none or one finished → "incomplete"; one diverged → "diverged - awaiting diagnosis"; both done → the `_x2` pair. With a diverged rerun P3 and P4 are not formed (`available` false, status, void) and the promotion carries the status; never a rerun paired with an original |
| B1 S10 order | fixed | `check_s10_pair` builds both arms of a mask pair, compares the hashes and measures the u-gradient before the first step of either; both records are written before a failure stops the job; the model built for the fit must have the hash S10 checked. On synthetic data: Θ2, Θ3 and a rerun pair pass with `equal_to_twin` true; a forced inequality gives a hard stop with both records "failed" and no fit. In my smoke job B every S10 pair line precedes the first `start:` line of its pair (five pairs) |
| B2 fit prerequisites | fixed | `require_fit_checks` at the top of both fit phases, in every `run_fit` and before reruns; refuses without S13, with a failed S4, and with a record written by a smoke run in real mode; passes on job A's real `checks.json`. The worker's incomplete root `ta/m2cb23` shows the hard-stop line and exit 3 (read from its logs) |
| B3 probe check | fixed | `check_probe_guards` before `guards.json` is written: missing comparison, disagreeing X2 readings and a monitor that is not "failed" are each a hard stop (constructed; and `ta/m2cb23` for the missing comparison) |
| B4 `verify` first | fixed | the command starts with `verify`; `verify_tables_state` (§13.4) |
| B5 report content | fixed | read in the code and seen in my smoke report: Θ3 / Θ3c only in the monitor table; G-mass tables; both 1-SE tables; additivity with every quantity for all / contained / side-leaking and report and bulk as separate tables; GNC readings under the geometry title; EMA rows listed with their label; both X2 verdicts in the guard tables; the figure of §4.7 |
| B6 stops | fixed | `as_hard_stop` turns a table or origin hash mismatch, differing event numbers and a missing file into the hard-stop line and exit 3 and passes a guard refusal on unchanged; a non-finite EMA score is a hard stop of S14 |
| C3 teacher rows | fixed | `refuse_teacher` refuses stage `m3_teacher`, the flag `teacher_only` and any stage other than `m2b_mlp` / `m2a_dist` (smoke: the two smoke stages), on the name and on the resolved row; the eight real frozen rows pass, a real teacher row is refused |
| B7 | open, as intended | belongs to the lock-file work (B10) |

### 13.3 The two switches

- `X2_READING` ("distance" default, "table"): on one constructed comparison whose `behind` term is −0.9 ± 0.2 the
  switch changes exactly three fields — `X2.reading`, the governing `X2.verdict` and the `set` ("undecided - Gate 2c" →
  "passed") — and neither recorded verdict (`verdict_distance`, `verdict_table`). On six constructed values the
  distance rule never passes what the literal wording fails and never fails what it does not fail. The guard table
  prints "X2 (three-valued rule, governing)" and "X2 (literal wording of the table; decides nothing)". An unknown
  value is refused. With a non-default value the report and `guards.json` say "NOT the readings of PREREG Amendment 1 …
  (test only)".
- `ADDITIVITY_D_BLIND` (True default, False): on constructed arrays the two results are equal in every entry except
  the D_blind entries of the report and of the bulk table; interaction = D_x − D_blind holds; the label in the code is
  word for word the label of the amendment, and the caption names the exception.
- The worker's counts on its smoke root (107 JSON key paths and 19 / 21 markdown lines for the first switch, 10 and
  11 / 1 for the second; stored report equal to a fresh rendering) are in its job log `variants` of root `ta/m2cfix`:
  read, not reproduced.

### 13.4 Continuation from job A's real state

Read-only on the laptop, from the copied records (`<scratch>/r13/jobA_state.py`; statuses, hashes and key names only):
- `checks.json`: S1–S8, S11, S13 all "passed" with `smoke: false` → the fit prerequisites are met.
- `tables/tables.json`: its recorded SHA-256 of `frozen.json`, `geometry.py`, `conditioned.py` and the origin file
  equal the present files; built at `577cf34` with a clean clone; the 16 arrays that were copied back have the file
  hashes of the record (the four acceptance arrays not copied back exist on the H200 only: `verify` will hash them
  there). **`frozen.json` is unchanged since job A.**
- `bases.json`: ten bases; the registered K = 64 and bulk arrays of every frozen object and twin are in the allowed
  set, so D_blind can be formed.
- The registry holds 251 rows, 44 of the two M2C stages, none of a trained arm.
- What job B writes into job A's files: `checks.json` gains entries S9 / S10 / S12 / S14 (in my smoke root the ten
  job-A entries kept their time stamps); `decisions.json` gains "convergence" and its "verify" entry is replaced by
  job B's (the same content plus `job_a_state`; job A's version stays in commit `92314bf`); the registry is appended.
  Tables, `bases.json`, the zero-training rows and everything under `runs/m2c_geom` are not written by any phase of
  job B.

### 13.5 The worker's interpretations

(a) D_blind formed directly, both arrays required in the S1-certified set: correct — `cross_boundary_delta` refuses
a θ-blind arm (checked), and the membership test is a hard stop (checked). (b) G-K "not applied" only for rows
registered without K = 1024 by design: sound; it follows the run-list flag for all 44 rows, never the absence of a
file (a missing array where one is expected leaves the set undecided). (c) "only in the monitor table" for every
report-metric number of Θ3 / Θ3c including the absolute validation means of the convergence lines: sound, the
stricter reading; the move is still printed, the JSON keeps everything. (d) The figure: z′-bins 0 / 8 / 16 / 24 / 32
(where the gate is open) at ring 0, training-momentum quartiles, 64 θ values over the training range — geometry and
kinematics only, fixed before any fit; the term is rebuilt from the model's layers and checked bit for bit against
the model's own map (true for all four runs in my smoke root); it decides nothing. None of the four needs the user.

### 13.6 Amendment 1 as it now stands

Checked against my rulings (§7) and against the code: **no word of it is wrong.**
- Point 1 is ruling (i) and is what `x2_both` computes (threshold −1 on the hit term of `behind`, all events;
  failed / passed at 2 SE beyond / inside, undecided otherwise; the literal verdict printed, deciding nothing). The
  quoted figure of the probe (−12.65 ± 0.91, failed under both readings) is the one in job A's S13 record.
- Point 2, corrected: D_blind is formed directly from the two registered θ-blind arrays, both in the S1-certified
  set, and the two interactions go through the cross-boundary function — exactly the code. The dated note about the
  corrected wording is accurate; the decision is unchanged.
- Point 3 is ruling (iii).
- Two precisions that could be added, neither changing a decision: in point 1, "an undecided X2 makes the guard set
  undecided" holds unless another applied guard has failed (the set is then failed, as §4.4 says and the code does);
  and the preamble of PREREG announced the answers to Q1–Q6 as its first amendment — one line pointing to PLAN §35
  item 2 would close that.

### 13.7 Blindness

The fix contains no constant taken from data: the changes are rule logic, order of checks, refusals and layout; the
figure's cells and momenta are geometry and training kinematics. Both switches default to rulings made before job A
existed (§7, committed in `577cf34`, the commit job A ran at) and confirmed afterwards without change; the user's
preview held zero-training deltas only, which say nothing about the `behind` term of a trained arm. The worker's
evidence is on smoke stand-ins. My own checks used constructed arrays, smoke roots, and of job A only statuses,
hashes and the one probe figure of §13.6.

### 13.8 Job B: log, stop conditions, copy-back, re-issue

**Read these lines and no others** (they carry no likelihood; the pattern returned 68 lines for my smoke job B):
`grep -n -E '^\[run_m2c|=== phase|=== finished|HARD STOP|STOPPED|DIVERGED|\[check S|\] start:| verify:| guards: |^wrote |# exit status'`
1. start line: machine `h200-g1056-97b197a7`, guard ACTIVE, caps, git clean;
2. `verify:` with the eight objects, "origin shipped file verified", the three records `True`, "recipes pinned",
   **"tables verified"**;
3. for each mask pair both `[check S10:…] passed … equal True` lines **before** the first `start:` of either arm
   (u-grad zero `True` for the masked arm, `False` for the other);
4. per fit `[check S9:…] passed … bit-identical True, bulk True`, `[check S12:…:before]` and `:after` (Θ2 only), the
   `start:` line (6000 steps, batch 256, K_train 64; 625 or 3873 trainable parameters), `[check S14:…] passed`;
5. `=== phase converge`; `_x2` pairs appear only for a pair that moved;
6. `guards: … positive control` with X1, X2, G-bulk, G-region `failed` and both X2 readings `failed`;
7. `=== finished` with the six phases; `# exit status 0`.
**Do not read** the fit progress lines (`step … val …`), the `done:` and `registered: val …` lines or the report
that the last phase prints into the log: they are report-metric means, which for a conditioned arm are not a
proper score and which for Θ3 and for an exploit-flagged arm may appear in the monitor table only. Results are
read from `RESULTS_m2c.md`, where the rules have been applied: checks, runs of record, headline, guards, finalist.
**Stop conditions:** any exit status other than 0 (3 hard stop; 4 too little GPU memory, re-issue; anything else
treated as a hard stop); a `DIVERGED` line (the job continues; that run is "awaiting diagnosis" and is not repeated);
any deviation from points 2–6; afterwards a registry that grew other than by 14 to 24 rows of stage `m2c_theta`, a
changed entry S1–S8, S11, S13 of `checks.json`, a changed file under `tables/` or `runs/m2c_geom`, or a clone that
is not clean.
**Copy-back:** as STATUS §11.4 (`runs/m2c_theta` without `tables/`, the registry, the job log). Commit this first
issue before anything else is done with the report.
**Re-issue of the report without fits: yes.** `report` (and `guards report`) only read registered arrays and write
`results_m2c.json`, `RESULTS_m2c.md`, the figure files and `guards.json`; no fit, no registration, no check is
re-measured (the worker's second issue changed `created_utc` only; my reading of the code agrees). Conditions:
through the launcher in the clean clone; a commit that changes the report script and its tests only; the two
readings left at the amended values; the previous issue committed first, because the files are overwritten; the
registry unchanged by the re-issue.

### 13.9 New remarks (class C) and what was only read

- C9: the two precisions of §13.6.
- C10: the d^B of an exploit-flagged arm is left out of the row list of section 2 of the report (behaviour unchanged
  by the fix); PREREG restricts only its report-metric number. It remains in the primaries table and in the JSON; for
  a report-only re-issue.
- C11: the figure is built before the report files are written; a plotting failure would end the job after the fits
  and guards without a report. The report can then be re-issued.
- C12: the worker's smoke job B with fits (13:10 UTC) ran before the last edit of the two scripts (14:23 local time,
  all three files in the same second); the final files ran end to end in my root `rb/m2cr13` afterwards.
- C13: two of the new tests call the driver's `main` with a phase list while start-up is replaced and `train.fit`
  and GPU jobs are trapped; no phase ran on the laptop and the working tree was unchanged after the suite.
- **Only read:** the worker's switch counts (§13.3), its snapshots of files before and after job B, B5 beyond what
  the smoke report shows, the behaviour of the real clone (the real job B has not run).

This section holds no host address, port, key path or home-directory path.
