# Review of the Track B list driver and report (commit `43ccfd6`)

26 Nov 2026. Independent code review (mathematics, statistics, verification). Reviewed: the committed state of `43ccfd6`
(`git archive` export in a scratch directory; the working tree holds another worker's uncommitted changes to
`scripts/run_m2a*.py`, `src/sfm/models/dist_factory.py`, `tests/test_run_m2a.py`, which were not used). Between `43ccfd6`
and `HEAD` (`d5060c6`) only `PLAN.md` and `results/m2a_dist/REVIEW.md` changed, so the code a pull of `HEAD` would run is
the reviewed code. The worker's account (`results/m2b_mlp/STATUS.md`) was read as a list of claims. Nothing under review
was edited; nothing ran on the H200. `results/registry.jsonl`, `results/test_access.log` and `common.py` were hashed
before and after (section 8).

Units: 1e-4 nat per event, paired, ± SE over the 14,950 validation events, unless stated.

**STATUS OF THIS FILE: complete. Verdict: NO-GO at `43ccfd6`** (A1: B1d / B1f starts chosen by validation rank,
excluded by the user's decision; A2: conformance with the hard-stop rule). **GO after a commit with exactly A1 (+ A2 as
decided) and a narrow re-check** (section 7). Report findings B1-B4 (among them an inverted G-K / G-bulk pass test) must
be fixed before the table is read; the report can be re-run from the registered arrays. Judgement items for the
separate reviewer: I11, I12, I13, I17, J-a, J-b (I1, I2, I5 decided by the user).

Since this review began the working tree has also gained uncommitted changes to `scripts/run_m2b_list.py`,
`run_m2b_list_report.py`, `configs/m2b/list_recipes.json` and `tests/test_run_m2b_list.py` (the author's A1 fix in
progress); they were not read.

---

## 1. The run list against AUDIT 4.2 (question 1)

Produced with `run_m2b_list.py --list` from the export (scratch output root; the batch-1 runs show "MISSING" on the
laptop because they exist on the H200 only - the read-only recomputation of section 5.3 recognises all 13 of them on the
H200 records in the repository). 31 runs, 159,000 training steps, plus KL steps (B1d 2 × 6000, B6 6 × 3000, B4 4 × 500).
T_B in the code (`Spec` defaults + `fit_config`): 6000 steps, cosine 1e-3 → 1e-4, batch 256, `k_val` 64, `eval_every`
250, selection last, smooth 0, weight decay 0, `fold_rng` dedicated, EMA 0.999, clip 5 (harness default, as for the
b0h controls), validation seed 12345, batch 128 - equal to AUDIT 4.2 "Fine-tune configuration T_B".

| AUDIT 4.2 row | AUDIT definition (verbatim essentials) | code (`build_list`, factory) | seeds AUDIT / code | comparator AUDIT / code | class AUDIT / code | match |
|---|---|---|---|---|---|---|
| S2-11…15, B0 | taken as given; B0 = `b0_seed0..2` | given, never re-run; B0 = `b0h_seed0..2` (A6 revised point 5, P5 supersedes the AUDIT names) | - | - | given | yes (amended name) |
| B1 | `ensemble(S2-11…15)`, uniform | given (`E5_s2`, batch 1) | - | mlp_std | primary / primary (done) | yes |
| B1c | 31 subsets; E5 + `mlp_std` | given (subset arrays, `E6_s2_mlpstd`) | - | - | exploratory | yes |
| B1d | `FieldNet(32, 4)` from the best member; `kl_warm_start(student, target=E5, 256 training-momentum quantiles, steps=6000, lr=1e-3)`, no data; second run from the second-best member | `field_distill(start=<best|second member>, target=E5_s2, grid=256, kl_steps=6000, kl_lr=1e-3)`, `steps=0`, `data_free`; members ranked by registered val mean (I2) | "2 starts" / `B1d_best`, `B1d_second` | "≤ −3 vs `mlp_std`" / mlp_std | primary / primary | yes (readings I1-I3) |
| B1f | B1d + 3000 steps, 3e-4 → 3e-5, K = 16, T_B otherwise | `from_run(B1d_best)`, 3000 steps, 3e-4 → 3e-5, K 16, EMA 0.999, eval 250 | 0 / 0 | "drifts back by 1-3" / `B1d_best` | exploratory / exploratory | yes (I5) |
| B2a | `field_mlp_std`, T_B, `k_train` 16, iid | same | 0, 1 / 0, 1 | "B2a − B0 within ±1" / mlp_std, Δ B0 shown | comparator / comparator | yes |
| B2b | as B2a, `k_train` 64 | same | 0, 1 / 0, 1 | B2b − B2a / `B2a_s<seed>` | primary / primary | yes |
| B2c | as B2a, `fold = "stratified"` | same | 0, 1 / 0, 1 | B2c − B2a / `B2a_s<seed>` | primary / primary | yes |
| B3 | EMA streams of B2a, B2b, B2c | `<B2x>_ema` rows, EMA − last iterate | - | own last iterate | exploratory / exploratory | yes (I6) |
| B3s | `field(32, 4)` fresh; 12,000 steps, 3e-3 → 1e-4, batch 256, K 16, `smooth` 1e-4, EMA 0.999 | same; eval 250, `k_val` 64, selection last, wd 0 from T_B; **plus** an EMA row `B3s_s<seed>_ema` | 0, 1 / 0, 1 | "+5 … +20 vs mlp_std" / mlp_std | exploratory / exploratory | yes, one extra labelled row (I6, I7) |
| B4f | `field_acc(template="front", base="mlp_std", warm_steps=500)`, T_B, K 16 | same (factory defaults: warm-start grid 64 points uniform in ln p, warm lr 1e-3) | 0, 1 / 0, 1 | B4f − B2a / `B2a_s<seed>` | primary / primary | yes |
| B4s / B4x | `template="stored"` / `"full_box"` | same; front/stored files checked against `transfer/SHA256SUMS`, full_box against the H200's Track A `templates.json` | 0 / 0 | (as B4f) / `B2a_s0` | exploratory / exploratory | yes (I16) |
| B5f | `field_mlp_std`, T_B, K 16, `smooth` 1e-4 (against B2a) | same | 0, 1 / 0, 1 | B2a / `B2a_s<seed>` | exploratory / exploratory | yes |
| B6a | `field(32, 4)` fresh, `kl_warm_start(target=mlp_std, 256 quantile momenta, steps=3000, lr=1e-3)`, T_B K 16 | `field_kl(32, 4, target=mlp_std, grid=256, kl_steps=3000, kl_lr=1e-3)` | 0, 1 / 0, 1 | "B6a − mlp_std within ±2" / mlp_std | comparator / comparator | yes |
| B6b | `field(32, 5)`, same route | `field_kl(32, 5, …)` | 0, 1 / 0, 1 | B6a / `B6a_s<seed>` | exploratory / exploratory | yes |
| B6c | `field(64, 4)`, same route; 1-SE rule | `field_kl(64, 4, …)`; 1-SE per seed in the report | 0, 1 / 0, 1 | B6c − B6a / `B6a_s<seed>` | primary / primary | yes (I17) |
| B-ceil | `residual_table(base="mlp_std", knots="uniform", freeze_base=True)`: (1 knot; wd 0, 1e-4; 100 %), (6 knots; wd 0, 1e-4; 25, 50, 100 %); 3000 steps, 3e-3 → 3e-4, K 16, `eval_every` 100; last iterate and trajectory minimum | 8 runs exactly so; knots at 0.0895, 0.264, 0.78, 2.3, 6.78, 20 GeV (one knot: 0.0895 GeV, momentum-independent table); subsets by `Showers.subset` of a permutation seeded 0 (nested 25 % ⊂ 50 %); batch 256, `k_val` 64, selection last from T_B; EMA computed but not registered | 0 / 0 | (base) / mlp_std | diagnostic / diagnostic | yes (I7-I9) |
| B7 | closed | listed as closed | - | - | closed | yes |
| primaries | B1, B1d, B2b, B2c, B4f, B6c | `PRIMARY_RUNGS` identical | | | | yes |
| convergence (4.0) | moved < 0.5 over the last 1000 steps; non-converged primary rerun once with doubled steps with its comparator | `|val(last) − val(last − 1000)| < 0.5e-4`; `<name>_x2` with `2 × steps`, its comparator `<comp>_x2` once (pinned in `x2_recipes`) | | | | yes in the driver; **not used by the report** (finding B2) |
| secondary columns (4.0) | p < 2 / ≥ 2 GeV; contained / side-leaking | same definitions as the Track A report (`dist_factory.exit_depth`, 1450 mm) | | | | yes |

Nothing of the list is missing, nothing is changed. Additions beyond the text, all labelled and outside every rule: the
EMA rows of B3s, the unregistered EMA stream of B-ceil (wall time only), the G-region reference arrays of `mlp_std`, and
in the smoke mode the stand-in ensemble `E5_smoke`. Constants: `count_params` gives 3,841 / 4,897 / 13,825 for
(32, 4) / (32, 5) / (64, 4) and 3,841 + 4,096 per knot for B-ceil, as the AUDIT's Constants column.

## 2. The 17 readings of STATUS.md section 3 (question 2)

"Literal" = is the author's reading the most literal reading of AUDIT 4.2 / 4.0 (with the quoted text). "Class" =
**mechanical** (follows from the text or the campaign's own conventions; no ruling needed) or **judgement** (a
mathematical or statistical question a separate reviewer must rule on; the question is stated). "Trains?" = whether a
different ruling would change what is trained on the H200 (such readings must be settled BEFORE the run: A6 revised
point 5 forbids repeating a run to choose between outcomes, and run names cannot be reused).

What the list says about B1d's starts (AUDIT 4.2, row B1d, verbatim): Model and initialisation "`FieldNet(32, 4)` from
the best member; `kl_warm_start(student, target=E5, lnp_grid = 256 training-momentum quantiles, steps=6000, lr=1e-3)`,
no data. Second run from the second-best member"; Training "data-free"; Seeds "2 starts"; Cost "2 × 3 min"; Class
"**primary**"; Expected "≤ −3 vs `mlp_std`: 35 %; retains 30–70 % of B1". The criterion for "best" is not stated in the
row. The AUDIT's own usage elsewhere is by validation score: section 1, row "D8: three local members, − `mlp_std` / −
best member", where "best member" is the member with the lowest validation NLL.

**I1, I2 and I5 are decided (orchestrator's note during this review, relaying a user decision):** the two B1d starts
must be chosen by a strictly validation-blind rule - the fixed seed order `s2_seed11` and `s2_seed12` - and the same
principle applies to B1f's start. The author is making that change in the working tree (a later commit, not reviewed
here). These three rows are therefore recorded as **finding A1 (fixed by user decision, to be verified in the
re-check)**, not as open questions; the analysis below is kept because it is what the re-check has to confirm.

| # | reading taken | literal? (quoted text) | class | trains? |
|---|---|---|---|---|
| I1 | B1d's two starts are the two replicates; part (d) of B1d compares `B1d_second` with `B1d_best` | **yes** - Seeds column "2 starts" puts the starts where the other rows have seeds; AUDIT 4.0 "a result counts only if the second seed gives …" | **judgement**: does a second data-free distillation from a different starting member, to the *same* fixed teacher E5 on the *same* 256 grid points, satisfy "reproduced by a second seed" (PLAN 6) / the AUDIT 4.0 replication rule? The two runs share every source of randomness except the start (no data order, no fold points, one realisation of E5), so they test only the dependence on the start, not the sampling variability of the teacher; and the second start is itself selected (I2). Alternatives: accept as is; or treat B1d's (d) as "not applicable - single teacher" and require something else (e.g. replication through B1f, or a distillation of a different ensemble realisation). **Status: decided with I2 (finding A1).** With the starts fixed as `s2_seed11` / `s2_seed12` the "second start = replicate" structure remains; the re-check must confirm that the report's part (d) for B1d pairs the two new runs and that no remaining code path ranks them. The statistical point above (one teacher, so the replicate tests only the start) is unaffected by the decision and should be stated beside B1d's (d) in the table. | no (report only) |
| I2 | "best" / "second-best" member = lowest / second-lowest registered K = 64 validation mean of `s2_seed11..15` on the live stream (H200: `s2_seed14`, then `s2_seed13`) | **yes** - the row gives no criterion; the only registered score is the validation mean, and the AUDIT uses "best member" in that sense (D8 row quoted above) | **judgement**: the starts are selected on the validation events on which B1d is then scored. On the H200 arrays (recomputed, section 5.3): best − second = −1.19 ± 1.28, second − third (`s2_seed13` − `s2_seed11`) = −0.09 ± 1.51, i.e. the order is not resolved and the second start is decided by noise. The members' spread (+0.54 … +6.54 vs `mlp_std`) is of the size of the promotion threshold (−5), so whatever part of the start's validation advantage survives 6000 KL steps enters B1d's Δ as a selection effect. Question (as it stood): is selecting the B1d starts by validation rank acceptable, or must the starts be fixed by a validation-free rule? **Status: decided - validation-blind, fixed seed order `s2_seed11`, `s2_seed12` (finding A1).** The reading taken at `43ccfd6` (literal by the AUDIT's own usage) is thereby rejected; the code at `43ccfd6` must not run (`run_m2b_list.py` lines 350-362 `member_ranking`, 372-377 `resolve`). Note for the re-check: `s2_seed11` and `s2_seed12` are laptop-trained records re-scored on the H200; `lib.member` resolves them to `repo:m2b_mlp/s2_seed1x` (the clone's record files), and `verify_sources` then needs the H200 row of each whose `checkpoint_sha256` equals that file (the H200 rows exist: `0a1c0f02c3…`, `165123ad4e…`). | **yes - settled before the run** |
| I3 | the 256 quantiles at probabilities (i + ½)/256 (midpoints) | yes - "256 training-momentum quantiles" does not fix the probability levels; midpoints are the standard quadrature of E_p[KL] over the training momentum distribution and keep the grid inside the range `kl_warm_start` enforces. Note: the code's own precedent `_knots(..., "quantile")` uses `linspace(0, 1, n)` (end points included), which would also pass the range check; the readings differ only at the two extreme points | mechanical | yes, negligibly; author's choice acceptable |
| I4 | B1d: no validation trajectory, so the convergence rule is not applied | yes - AUDIT 4.0 defines convergence on "the validation mean … over its last 1000 steps"; B1d has none | mechanical (the KL trajectory is in `init.json` and can be read at the gate) | no |
| I5 | B1f from `B1d_best`, one run (seed 0) | yes at `43ccfd6` - "B1d + 3000 steps", Seeds "0", Cost "2 min" | **decided (finding A1)**: B1f's start must follow the same validation-blind rule (the B1d run from the first fixed start, not a run named or chosen by rank); `run_m2b_list.py` lines 170-171 and 378-379 at `43ccfd6` | yes - settled before the run |
| I6 | each EMA state registered as `<run>_ema` (exploratory), compared with its own last iterate; B3s also gets an EMA row | yes for B3 ("EMA streams of B2a, B2b, B2c"; T_B "the EMA stream is evaluated separately"). The B3s EMA row is an addition; B3s's own row is the last iterate, as AUDIT 4.0 "Selection of every new fit: last iterate" requires | mechanical | no |
| I7 | unspecified settings of B3s and B-ceil from T_B (`k_val` 64, selection last, `eval_every` 250 for B3s, dedicated folds, EMA 0.999; no EMA row for B-ceil) | yes - nothing else is defined; selection last is AUDIT 4.0; B-ceil's EMA does not change its weights (wall time only, finding C2) | mechanical | no effect on the weights |
| I8 | B-ceil `train_fraction`: first round(f N) of a permutation of the training split seeded with the run seed (0), storage order kept; index SHA-256 recorded | yes - AUDIT note "`Showers.subset` on a seeded permutation". Consequence (good for a learning curve): the 25 % subset is contained in the 50 % one | mechanical | yes; unambiguous |
| I9 | B-ceil "minimum over the trajectory" = minimum of the K = 64 validation means of the history (every 100 steps), printed, not paired | yes - "report the last iterate and the minimum over the trajectory". The printed difference to the `mlp_std` mean is exact (mean of differences = difference of means on the same points); only its SE is missing; optimistic by construction, labelled so | mechanical | no |
| I10 | comparators: B2a, B3s, B6a, B-ceil against `mlp_std` (B2a also against B0); B1f against `B1d_best` | yes - each follows the row's Expected column: B2a "B2a − B0 within ±1", B3s "+5 … +20 vs `mlp_std`", B6a "B6a − `mlp_std` within ±2", B-ceil's base is `mlp_std`, B1f "drifts back by 1–3" (relative to B1d) | mechanical | no |
| I11 | the Track B thresholds (−5 and −3 SE) and the AUDIT 4.0 replication rule applied to the primary comparisons (B2b − B2a etc.); promotion itself against `mlp_std` | **not uniquely**: AUDIT 4.0 states for Track B only the promotion rule "Δ ≤ −5 and ≤ −3 SE against `mlp_std` …"; the rows say "**primary** (B2b − B2a)" without a threshold, and their Expected columns quote "≤ −3: 5 %" | **judgement**: which decision rule governs the primary comparisons B2b − B2a, B2c − B2a, B4f − B2a, B6c − B6a: (i) the promotion thresholds and replication applied to the comparison (author); (ii) only the promotion rule against `mlp_std`, the comparison being the pre-registered *descriptive* contrast; (iii) another threshold (e.g. −3, as the Expected columns quote)? And how does a "pass" of the comparison combine with promotion? | no (report only) |
| I12 | "better than B0 by > 1 SE" = z of the paired Δ against the per-event mean of `b0h_seed0..2` below −1 | yes - PLAN 6 "better than B0 by > 1 SE"; A6 revised point 5 "the B0 mean use these three runs only"; guardrail "paired SE everywhere" | **judgement**: the per-event paired SE against the B0 mean treats B0 as fixed. The three controls scatter by sd ≈ 0.41 between seeds (+1.01, +1.04, +0.31 vs `mlp_std`), the same size as the paired SE of a variant against the B0 mean (≈ 0.4). Recomputed on the H200 arrays: the control `b0h_seed2` itself is "better than B0" at z = −1.21, so part (c) is passed by a plain control. Question: should (c) use (i) the paired SE against the per-event B0 mean (author), (ii) an SE that includes B0's between-seed variance (e.g. √(SE²_paired + s²_seeds/3)), or (iii) a comparison with each control (all three, or their seed-matched one)? | no (report only) |
| I13 | replication: seed-1 Δ ≤ −2.5 with the same sign, and the two-seed mean (per-event mean of the two runs against the reference) meets (a) **and** (b) | **not uniquely**, and **inconsistent with Track A**: AUDIT 4.0 "the second seed gives Δ ≤ half the threshold with the same sign and the mean of the two seeds meets the threshold". The Track A report (three reviews) reads "the threshold" as the Δ part only for both clauses and prints the SE version as a labelled alternative; this report uses the Δ part for the first clause and Δ **and** SE for the second | **judgement**: for Track B, is "the threshold" in the replication rule the Δ part only (−5; half −2.5) or the full promotion threshold (−5 and −3 SE; half −2.5 and −1.5 SE)? One ruling for both clauses and both tracks. (Also implied by the code: seed 0 is the result, seed 1 the replicate - the literal "second seed".) | no (report only) |
| I14 | guards only for runs meeting (a)-(c) on a seed, plus the other seed of the rung; G-region with `run_m2a.g_region_compute`, `mlp_std` as reference | yes - AUDIT 4.2 note "Guards for every candidate that meets the promotion rule": (d) needs the other seed and (e) is the guard itself, so (a)-(c) is the non-circular reading; the reference of promotion is `mlp_std` | mechanical (but the x2 reruns are not candidates: finding B2) | H200 computation, additive (can be added later) |
| I15 | a comparator shared by two primaries is rerun once (`B2a_sX_x2`) | yes - "rerun once with doubled steps together with its comparator; nothing else changes" | mechanical | yes; unambiguous |
| I16 | templates: front = `abar_front.pt`, stored = `abar.pt` (both against `transfer/SHA256SUMS`), full_box = the H200's Track A template (against its `templates.json`) | yes - AUDIT "Template definitions for A3 (and B4)": front and stored "(exists)", full_box the new kind of `acceptance_template`, computed from the training events on the machine of record (A6 revised point 1) | mechanical | yes; unambiguous |
| I17 | 1-SE for B6 per seed among B6a, B6b, B6c (`registry.select_1se`) | not uniquely - B6c "capacity; 1-SE rule" does not say per seed or pooled | **judgement** (narrow, low stakes): per seed (two selections that may disagree) or once on the per-event two-seed means of B6a, B6b, B6c; and what is reported if the per-seed selections differ? | no (report only) |

Two further points need a ruling and are not in the author's list:
- **J-a (guards, part (e)).** PLAN 13 "Guard definitions refined": the persistence margin is "called resolved only at
  2 SE". The report counts a G-K / G-bulk guard as passed only if it passes **and** is resolved; the Track A report
  prints "passed" and "resolved" side by side without combining them. Question: does an unresolved pass (|z| < 2)
  count as "guards passed" for promotion, as a fail, or as "undecided"? (Independent of finding B1, which is a sign
  error.)
- **J-b (G-region).** The report passes G-region on the point estimate (margin flagged − ½ main ≥ 0) without a
  resolution flag; the Track A report adds "resolved at 2 SE". Same question as J-a for G-region.

### 2.1 Sweep: every place where a validation number decides what is TRAINED (orchestrator's point 2)

Line numbers are those of `43ccfd6`. "Allowed" = a pre-registered rule deciding what is reported or re-run (the user's
distinction); "leak" = a validation number choosing a starting point, replicate, variant or schedule.

| # | file:line | what the validation number decides | verdict |
|---|---|---|---|
| V1 | `scripts/run_m2b_list.py:350-362` (`member_ranking`: `ranked.append((r["val_mean"], n))`, sorted), used at `:372-377` (`resolve`: `kw["start"] = lib.member(rank[0] if … "<best member>" else rank[1])`) | the two starting networks of B1d | **leak - finding A1 (decided by the user: fixed seed order `s2_seed11`, `s2_seed12`)** |
| V2 | `scripts/run_m2b_list.py:164-169` (specs `B1d_best` / `B1d_second`, placeholders `<best member>` / `<second member>`), `:170-171` and `:378-379` (B1f `from_run` `<B1d_best>`) | B1f's starting network (the B1d run whose start ranked first on validation) | **leak - finding A1 (decided)**; the names `B1d_best` / `B1d_second` / `<B1d_best>` and the pinned recipe hashes `B1d_best`, `B1d_second`, `B1f_s0` in `configs/m2b/list_recipes.json` carry the ranking and must change with it |
| V3 | `scripts/run_m2b_list.py:721-731` (`smoke_prep` calls `member_ranking`) | the members of the smoke stand-in ensemble `E5_smoke` | smoke only, not of record; the order does not change a uniform ensemble. Harmless, but the fix should not keep `member_ranking` alive for any real-mode path |
| V4 | `scripts/run_m2b_list.py:760-790` (`phase_converge`: `move = abs(last["val"] − prev["val"])`, `:778`; reruns `:781-788`) | whether a primary and its comparator are re-trained as `<name>_x2` with doubled steps | **allowed** - the pre-registered convergence rule of AUDIT 4.0 deciding a re-run (it does not choose a start, variant or schedule other than the registered doubled one) |
| V5 | `scripts/run_m2b_list.py:480-500` (`divergence_check`: non-finite last validation mean; last mean > min(history ∪ comparator's registered mean) + 1 nat), `:562-566` (`_comparator_mean` reads the comparator's registered `val_mean`), `:587-594` (a diverged source blocks the runs started from it) | whether a run is "diverged", and thereby whether a dependent run is trained (only B1f depends on another run of the list, B1d; B1d is data-free, so it can diverge only through a non-finite KL, `:612-613`, or a non-finite registry score, `:662-664`) | **allowed** - PLAN 20 item 2 (user decision) defines divergence; blocking a dependent of a diverged run is a stop, not a choice between outcomes. (The 1-nat blow-up threshold is the implementation's, the same as Track A's reviewed `BLOWUP_NAT`) |
| V6 | `scripts/run_m2b_list.py:793-806` with `scripts/run_m2b_list_report.py:169-184` (`guard_candidates`: parts (a)-(c) on validation) | which runs get guard EVALUATIONS (K = 1024, bulk, mass, G-region) - no training | **allowed** (AUDIT 4.2 note); the forced smoke candidate `:797-798` is smoke only |
| V7 | `scripts/run_m2b_list.py:134` (`selection = "last"` for every spec), `:556` (passed to `FitConfig`); `src/sfm/train.py:563-575, 590-599` (best states are kept only under `selection == "best_val"`, never used here; the EMA state is selected by the same "last" rule) | nothing: no checkpoint, early stop or schedule is chosen on validation | clean |
| V8 | factories `field_distill`, `field_kl`, `field_acc` (`src/sfm/models/__init__.py:139-158, 199-231`), B-ceil subset (`run_m2b_list.py:461-469`) | nothing: KL warm starts are data-free on the training-momentum grid (B4: uniform ln p grid); the subset is a seeded permutation | clean |

No further leak was found. The report's 1-SE selection, B-ceil trajectory minimum and retention fraction are reporting
only.

### 2.2 Hard stops on the H200 (orchestrator's point 3: "any failed parity, reference, scoring, guard or file-access check is a hard stop")

Every check below raises an uncaught exception or `SystemExit(message)`; the driver has no broad `except` (the only
handlers catch `FloatingPointError`, `run_m2b_list.py:612` and `:662`), so the process ends with exit status 1, no later
phase runs, and the launcher's `.exit` file records it. Resuming is the same command.

| check | where | behaviour at `43ccfd6` |
|---|---|---|
| start-up (CUDA, TF32, pristine output root, file-access guard active off the laptop) | `lib.start` → `machine.startup`; again in `train.fit` and `registry.evaluate` | **stops** |
| reference set: missing, parity verdict not PASS, disputed, wrong machine/points, array hash | `registry.reference_set` (`phase_verify`, and inside every `registry.evaluate`) | **stops** (with `verify` skipped, at the first registration, i.e. after one fit) |
| parity itself | not run by the driver; relied on through the reference set's parity record | stops via the reference set |
| validation-set identity | `registry.check_validation` in every `evaluate` | **stops** |
| batch-1 rows, starting files, `mlp_std.pt`, templates, recipe pins | `phase_verify`, `verify_sources`, `verify_template`, `check_pins` (`SystemExit`) | **stops** |
| tagged array would be overwritten / mixed tags / marker of another machine | `provenance.save_tagged`, `check_pairable`, `done_marker`, `diverged_marker`, `train._check_machine` | **stops** |
| file-access guard refusal raised in campaign code | `sfm.guard` (`GuardRefused`, a `PermissionError`) | **stops** |
| file-access guard refusal swallowed by third-party code (the tolerated `pyarrow` imports of pandas) | outside the driver | **continues, exit 0** - visible only in the guard log; the operator must read it (STATUS's acceptance line). Also `registry._trained_on_from_checkpoint` (base module) has `except Exception: return None`, which would swallow a refusal there |
| non-finite per-event validation NLL at registration (a scoring failure of one run) | `run_m2b_list.py:660-664` | **continues**: recorded as a divergence (exploratory: "diverged"; primary/comparator/diagnostic: "diverged - awaiting diagnosis"), as PLAN 20 item 2 decided. Under the new standing rule this is a conflict the orchestrator must resolve: either "non-finite score of a run = divergence (continue)" stays, or it becomes a hard stop |
| non-finite KL in a factory's warm start | `run_m2b_list.py:610-613` | continues, recorded as a divergence (same conflict) |
| guard COMPUTATION errors (missing guard arrays in the reference set, I/O) | `registry._guards`, `reference_set(need_guards=True)` | **stops** |
| guard RESULTS (a candidate failing G-K / G-bulk / G-region) | report | continue - these are results, not failed checks |
| G-region decomposition identity (parts vs the registered array) | **not computed at all** in Track B (Track A's `g_region_arrays` does it) | cannot stop anything - finding C6 |
| clone no longer clean at the end of the job | `lib.finish` (`run_m2b_lib.py:81-88`) | **continues: prints a WARNING, exit 0** |
| report with fewer than three B0 controls | `run_m2b_list_report.py:296-298` | continues, exit 0 (the batch-1 report exits 2 in that case); in the real mode `phase_verify` already stops if a b0h row is missing |
| GPU memory below cap + 4 GB at a job start | `lib.run_on_gpu` → `machine.check_free_memory` | stops |

## 3. Models and training code against their definitions (question 3)

- **Distillation (`field_distill`, B1d).** Student = `field_model(src.hidden, src.n_layers, src.n_freq)` carrying the
  start's selected weights (`load_run(start)` → `load_state_dict`); the members are `FieldNet(32, 4)` (3,841), so the
  student is the AUDIT's `FieldNet(32, 4)`. Objective (`models/field.py:97-143`): mean over the grid of the forward KL
  Σ_cells P_E5 (ln P_E5 − ln P_student), P_E5 = exp(log P) of the teacher evaluated once in `eval()` under `no_grad`;
  Adam, constant lr 1e-3, 6000 full-batch steps on the 256 grid points; a non-finite KL raises `FloatingPointError`,
  which the driver records as a divergence. The teacher `Ensemble.forward` is `logsumexp_m(log_softmax(w)_m + log P_m)`.
  With uniform weights over midpoint quantiles the loss is the quadrature of E_{p ~ train}[KL(P_E5 ‖ P_student)] - the
  right objective for "distil the ensemble's map". No data, no validation. On a rebuild (`skip_init`) the KL fit is
  skipped and the stored weights are loaded (`run_m2b_list.py:629-637`). Correct.
- **KL warm start for the capacity variants (`field_kl`, B6).** Fresh `field_model(h, L)` initialised after
  `seed_everything(seed)` (`run_m2b_list.py:607-611`, so B6a/b/c of one seed are reproducible), KL to `mlp_std` on the
  256 training quantiles, 3000 steps, lr 1e-3; any target other than `mlp_std` is refused. Correct.
- **Acceptance on the logits (`field_acc`, B4).** `FieldAcc`: log P = log_softmax(logits + ln max(A, 1e-6)) (ln of the
  clamped template, never of a softmax); base = `mlp_std`'s weights, warm-started by KL to `mlp_std`'s own map for 500
  steps on the factory's default grid (64 points uniform in ln p over [0.0895, 20] GeV - the literal call of AUDIT 4.2;
  note it weights low momenta more than the training distribution does). Templates: `front` = `abar_front.pt`,
  `stored` = `abar.pt` (both SHA-256 against `transfer/SHA256SUMS`), `full_box` read by
  `dist_factory.acceptance_template` from the H200's Track A template directory after its SHA-256 and machine id were
  checked against `templates.json`. The factory does not store its warm-start KL in `init_info` (finding C3).
- **Stratified fold points (B2c).** `metric.draw(fold="stratified")`: K = 16 → strata (4, 4, 1), one uniform point per
  equal-volume sub-box; unbiased, variance never above i.i.d. (existing, reviewed code); training only - validation stays
  i.i.d. K = 64, seed 12345, the metric of record.
- **EMA rows (B3).** `_EMA`: shadow initialised at the starting weights, `lerp_(p, 1 − 0.999)` after every ACCEPTED
  optimiser step only (skipped batches do not update it), buffers from the live model; selected by the same "last" rule,
  saved as `model.pt["ema_state"]`, evaluated by the registry as its own row `<name>_ema` with `rung = "B3"`, compared
  with its own last iterate (`run_m2b_list.py:665-677`). Correct; no bias correction is needed (warm starts; for B3s
  the random initialisation's weight after 12,000 steps is 0.999^12000 ≈ 6e-6).
- **Smoothness penalty (B3s, B5f).** `smooth · mean((log P[:, 2:] − 2 log P[:, 1:-1] + log P[:, :-2])²)` along depth,
  added to the mean per-event NLL (`train.py:542-543`) - character for character the expression of `common.fit`
  (`common.py:356-357`). Correct.
- **`train_fraction` (B-ceil).** `torch.randperm(N, Generator().manual_seed(seed))`, first round(f N), sorted, then
  `Showers.subset`; index SHA-256 recorded in `init.json`, `done.json` and the registry meta. The fit's shuffle
  generator then runs on the subset. Nested subsets (25 % ⊂ 50 %). The quantile grid of `field_kl` / `field_distill`
  always uses the full training split (B-ceil uses no grid). Correct.
- **Numerical hygiene.** No `log(softmax)` anywhere in the new code: `FieldModel`, `FieldAcc`, `ResidualTable` use
  `log_softmax`, `Ensemble` uses `logsumexp`; the KL uses log-probabilities and `0 · finite = 0` where P underflows;
  `ln A` from a clamped A; the metric's log mass is clamped at 1e-8 (base code). Divisions: frozen-window `n = max(1,
  …)`, retention only for a negative B1 gain, G-region share only for a non-zero gain. Modes: the fit trains in
  `train()` and validates in `eval()` under `inference_mode()` inside `deterministic()`; registry scoring in `eval()`
  inside `deterministic()`; `kl_warm_start` puts the teacher in `eval()` and restores it; `g_region_compute` calls
  `eval()`. Seeds: `seed_everything(seed)` before every build, again inside `fit` on a fresh start; dedicated shuffle
  (1000 + seed) and fold (20000 + seed) generators; the subset generator is its own. Recipes: B2a/B2b/B2c/B5f of one
  seed share the shuffle order, as the pairing by seed intends.
- **Measured on the laptop GPU (under the GPU lock, real training events, batch 256, 20 steps each):** peak allocated
  memory 1,555 MiB (B2a, K = 16), 1,755 MiB (B2b, K = 64), 2,707 MiB (B6c, width 64), step time 1 : 1.26 : 1.53. All far
  below the H200's 10 GB cap, so the K = 64 and width-64 runs carry no memory risk.

## 4. Provenance and safety (question 4)

- **Starting points.** Every `start` / `target` / `run` reference must have a row on the live stream whose
  `checkpoint_sha256` is the file's SHA-256 and whose `weights_sha256` equals the stored state's (`verify_sources`,
  `run_m2b_list.py:393-424`, before the factory reads weights); `mlp_std.pt` and the front / stored templates against
  `transfer/SHA256SUMS`; `full_box` against the H200's `templates.json` with its machine id. Recomputed: on the H200
  records in the repository, the batch-1 rows of the members and of `E5_s2` are found and verify (section 5.3; the
  author's test `test_batch1_runs_recognised_and_sources_verified_on_the_h200_records` passes). For the decided starts
  `s2_seed11` / `s2_seed12`, `lib.member` gives `repo:m2b_mlp/s2_seed1x` (as for `E5_s2` on the H200, whose members
  were referenced the same way), and the H200 rows of both exist with the files' SHA-256 - the re-check should run that
  test with the new starts.
- **Recipes pinned.** `Spec.recipe_hash()` (all fields but notes) must equal `configs/m2b/list_recipes.json`
  (`check_pins`, in `verify` or at start-up); the x2 reruns have their own pins; names may not collide with batch-1
  names. `--pin` refuses off the laptop of record and in pristine mode. The pin file and the spec come from the same
  commit, so the pin protects against an edited working copy (which pristine mode already refuses) - fine as defence in
  depth. A1 changes three recipes; the pin file must be regenerated in the same commit.
- **Outputs.** Every write goes through `paths.check_output_path` into `machines/<id>/runs/<stage>/` (markers, models,
  decisions, G-region arrays, `LIST_RESULTS.md`) or the registry's tagged score directories; JSON is passed through
  `paths.scrub_str`. The fit's own `fit.log` contains absolute paths (base code, as in batch 1); it is not copied back.
- **Nothing registered is changed.** Run names are disjoint from `BATCH1_NAMES`; batch-1 rows and files are only read;
  guard rows are appended only for runs of the list; tagged arrays are never overwritten (`save_tagged` keeps a
  bit-identical array, else raises).
- **`fit.py` / `fit_queue.py`** now refuse off the laptop of record right after `machine.startup` (identity from the
  hardware fields in `sfm.policy`, no environment override). `run_m2b_fit.py` additionally refuses a config outside
  `configs/` or with an unpinned hash for the eight batch-1 names.
- **Escape hatches.** None added. `SFM_M2B_INJECT_DIVERGENCE` is refused in the real mode; the smoke mode needs
  `SFM_M2B_SMOKE=1` and writes under its own stage - but it is not refused off the laptop (finding C7).

## 5. The report (question 5)

### 5.1 Rule by rule

| rule | implementation (`run_m2b_list_report.py`) | verdict |
|---|---|---|
| (a) Δ vs `mlp_std` ≤ −5 | `paired_delta(a, refset mlp)`, `mean <= -5e-4` | correct |
| (b) ≤ −3 SE | `z <= -3` | correct |
| (c) better than B0 by > 1 SE | per-event mean of exactly `b0h_seed0..2` (stage `m2b_mlp`, live stream, `check_pairable`), `z < -1`; "B0 incomplete" otherwise | correct as read (I12 is a judgement; a plain control passes it, section 5.3) |
| (d) replication | seed 1 Δ ≤ −2.5, same sign, two-seed per-event mean meets (a) **and** (b); evaluated on the seed-0 row, the seed-1 row shows "see …" | computes what it says; the reading differs from Track A's (finding B4, judgement I13) |
| (e) guards | G-K / G-bulk: `margin >= 0 and resolved`; G-region: flagged hit-term difference − ½ main ≥ 0 on the point estimate | **G-K / G-bulk inverted - finding B1**; G-region sign correct (share ≤ ½ ⟺ flagged − ½ main ≥ 0 when main < 0), no resolution flag (J-b) |
| promoted | (a) ∧ (b) ∧ (c) ∧ (d) ∧ (e) for EVERY run, including comparators, exploratory runs and B-ceil diagnostics | finding B3 |
| primary comparisons | B1d vs `mlp_std`; B2b − B2a, B2c − B2a, B4f − B2a, B6c − B6a same seed; thresholds and replication on the comparison | computes what it says (I11 judgement); **original runs only, never the x2 rerun pair - finding B2** |
| convergence reruns | listed in a "Convergence" section (move, rerun names); their arrays are never paired, never enter (a)-(e), the primary comparisons, replication or the 1-SE rule; `guard_candidates` does not consider them | **finding B2** (the Track A report was required to use the rerun pair - its review B1) |
| 1-SE (B6) | per seed, `registry.select_1se` over the rows of B6a, B6b, B6c (k = 3,841 / 4,897 / 13,825) | correct as read (I17 judgement); only where registered |
| B3 | `paired_delta(<name>_ema, <name>)` | correct |
| B-ceil | registered last iterate; trajectory minimum from the fit history, printed as mean − `mlp_std` mean (unpaired, labelled) | correct |
| secondary columns | p < 2 / ≥ 2 GeV, contained / side-leaking (same definition as Track A), masks through `paired_delta(mask=…)` | correct; never used by a rule |
| separate tables | report metric (K = 64, all events) in the main and primary tables; G-K, G-bulk, the report metric restricted to the stratum (own column, needed for the persistence margin), G-region and G-mass in the guard table; never one column or one delta | correct |
| B1 retention | `B1d Δ / E5 Δ` whenever E5's Δ < 0 | finding C5 (on the H200 E5 is −0.83 ± 1.35: a ratio with an unresolved denominator) |
| nulls | every row printed as measured; diverged / blocked runs listed with status and diagnosis | correct |

### 5.2 Finding B1 reproduced (G-K / G-bulk pass test inverted)

`sfm.stats.guard_persistence(main, guard)` returns `margin = mean(guard − 0.5 main)` and passes the "fraction" check iff
`margin <= 0` (with `main < 0` and `guard < 0`). The report's `guards()` (lines 136-137) instead calls a guard passed iff
`margin >= 0` and resolved, and ignores the decision's `passed` and its sign checks. Reproducer
(`scratchpad/m2b_review/repro_guard_sign.py`, synthetic arrays, CPU, the report's own function with a registry row built
as `registry._guards` builds it):

```
P: guard keeps 100 % of the gain: stats.guard_persistence passed=True resolved=True margin=-5.12e-4 (z -41.1) | report gk_ok=False bulk_ok=False passed=False
F: guard keeps 0 % of the gain:   stats.guard_persistence passed=False resolved=True margin=+5.07e-4 (z +40.6) | report gk_ok=True bulk_ok=True passed=True
```

A gain that survives the guard fails it, and a pure metric artefact passes. Fix: take `g[...]["passed"]` (and
`flags["resolved"]` as its own column, as the Track A report does; how an unresolved pass counts is J-a). Not caught by
the tests: `tests/test_run_m2b_list.py` has no test of `guards()`.

### 5.3 Independent recomputation (numpy) on the real H200 arrays

A smoke run end to end could not be repeated (section 8). Instead the report's functions were called on the REAL batch-1
arrays of the H200 that are in the repository (validation only; H200 identity patched in exactly as the author's test
does; read-only) and compared with plain-numpy recomputations from the `.npy` files named in the latest registry rows
(`scratchpad/m2b_review/recompute_h200.py`):

| quantity | report function | numpy |
|---|---|---|
| `mlp_std` reference array (refset) | mean 18.118082943664348 | identical array |
| B0 per-event mean of `b0h_seed0..2` | `b0_mean()` | bit-identical |
| `E5_s2` vs `mlp_std` | −0.8258 ± 1.3548; (a) no, (b) no | −0.8258 ± 1.3548 |
| `E5_s2` vs B0 | −1.6155, z −1.140 → (c) yes | −1.6155, z −1.140 |
| `s2_seed14` vs `mlp_std` / vs B0 | +0.5416 ± 1.6449 / −0.2481, z −0.161 | identical |
| **`b0h_seed2` vs B0 (a control)** | **−0.4761, z −1.209 → (c) yes** | identical |
| two-seed mean (`s2_seed14`, `s2_seed13`) vs `mlp_std` | +1.1350 ± 1.3963 | +1.1350 ± 1.3963 |
| replication record on that pair | seed-1 half threshold no, same sign yes, replicated no | as defined |
| 1-SE over (`s2_seed14`, `s2_seed13`, `E5_s2`) | selected `E5_s2`, best `E5_s2` | best `E5_s2`, eligible {`E5_s2`}, selected `E5_s2` |
| member ranking | `s2_seed14, s2_seed13, s2_seed11, s2_seed12, s2_seed15` | same; best − second −1.19 ± 1.28; second − third −0.09 ± 1.51 |

All numbers agree to the printed digits. The B0 line shows the point of I12: against the per-event B0 mean, whose
paired SE (≈ 0.39) is as large as the seed scatter of the controls (sd 0.41), one of the three controls is itself
"better than B0 by more than 1 SE".

## 6. Robustness of an unattended run (question 6)

By code reading (the author's smoke log shows two kills and a mid-fit resume; I could not repeat it, section 8):

| kill point | what the next start does | double registration? |
|---|---|---|
| during B1d's KL fit (data-free, no checkpoint) | rebuilds from the start, KL again; nothing was written before the build finished | no |
| after `init.json`, before the first checkpoint | rebuilds (KL / warm start again), keeps the first `init.json`, writes `init_rebuild<k>.json`; on CUDA the rebuilt start may differ in the last bits (non-deterministic training mode), and that is recorded | no |
| mid-fit, after a checkpoint | factory with `skip_init` (no KL / warm start), `fit` resumes from `checkpoint.pt` after checking its config hash and machine tag | no |
| after `fit_done.json`, before registration | `fit` returns the finished run (config, machine, model SHA-256 checked); the divergence check is repeated on the stored history; `row(name, ckpt)` is empty → registered once | no |
| after the main row, before the EMA row | main row found by checkpoint SHA-256; EMA row registered | no |
| after both rows, before `done.json` | both found by checkpoint SHA-256; `done.json` written | no |
| in the guards phase | the guard row is found with `need_guards`; G-region arrays are kept if bit-identical, the marker written last | no (the guard row is a deliberate second row, as in Track A) |
| in `converge` | reruns go through the same `run_spec` | no |

- **Divergence handling** matches PLAN 17.11 / 20 item 2: exploratory → "diverged", job continues; primary,
  comparator, diagnostic and rerun → "diverged - awaiting diagnosis", job continues; "failed" is never written by code,
  a diagnosis counts only with the SHA-256 of the run's `diverged.json`; runs started from a diverged run are blocked
  (only B1f). A recovered mid-run non-finite value is a warning counted in `done.json`. The conflict with the new
  hard-stop rule is section 2.2 / finding A2.
- **A failure in one phase** that is not a divergence (an exception, `SystemExit`) ends the job; later phases do not
  run; the same command resumes. A diverged comparator leaves its comparisons "not available"; a diverged primary has
  no convergence entry; the report still runs.
- **Convergence reruns** are triggered and pinned correctly (I15); they are not used by the report (B2).
- **`run_m2a.g_region_compute` for an MLP field: correct.** It decomposes the metric itself, nll_e = −Σ_{i∈e} w_i ln g_i
  + W_e ln M_e, from `metric.test_nll(return_parts=True)` on the registry's points, and sums the hit term by
  hit-centre class (deep z′ ≥ 1221 mm, last ring, first / last z-bin, Ā ≤ 0.3 of the stored template). Nothing in it is
  model-specific; it works for `FieldNet`, `FieldAcc`, `ResidualTable` and the B1d student. The masks cached by
  `_g_region_static` (commit `dde1764`) depend only on the validation hits and the stored template; the key is the id of
  the CPU validation `Showers`, which the driver keeps for the whole process (`_DATA["tv"]`), so they are computed once
  and are valid for every model, `mlp_std`'s reference included. Two caveats: the Track A identity check (parts against
  the registered array) is not repeated here (C6); and the import executes `run_m2a.py` / `run_m2a_lib.py` of the pulled
  commit - the Track A worker has uncommitted changes to both, so the re-check must confirm that `g_region_compute`,
  `_g_region_static` and `_g_region_masks` are unchanged at the commit the H200 pulls.
- **Expected wall time** is about an hour, not 25 minutes (C1): every T_B fit validates at K = 64 every 250 steps,
  main and EMA stream (48 passes per 6000-step fit, 96 for B3s, 60 per B-ceil fit: ≈ 1,580 passes at the measured
  1.6 s of a registry evaluation ≈ 40 min) on top of ≈ 20 min of training steps; convergence reruns come on top.

## 7. Verdict, findings, step list (question 7)

**Verdict: NO-GO for `run_m2b_list.py` on the H200 at `43ccfd6`.** The committed driver chooses B1d's two starts, and
through `B1d_best` B1f's start, by validation rank, which the user has excluded (A1); run names and pinned recipes would
be spent on the rejected starts and A6 revised point 5 forbids repeating them. Everything else that the job trains and
registers is, as far as this review can see, correct and safe; the report's defects (B) do not touch what the job
trains and can be fixed afterwards, because the report re-reads registered arrays.

**GO after:** one commit that does exactly A1 (and A2 as decided), with the pin file regenerated, and a narrow
re-check of that diff (section 7.2, step 1).

### 7.1 Findings

(A) must be fixed before the run
- **A1 (fixed by user decision, to be verified in the re-check).** B1d starts by validation rank (`run_m2b_list.py:350-362,
  372-377`) and B1f from the rank-named `B1d_best` (`:164-171, 378-379`). Required: the fixed, validation-blind starts
  `s2_seed11`, `s2_seed12`; B1f from the B1d run of the first fixed start; names and the three pinned recipes changed
  with it; no other code path ranking members in the real mode (section 2.1: none found besides V1-V3).
- **A2 (decision + small change).** Conformance with the standing hard-stop rule (section 2.2): (a) a non-finite
  per-event validation NLL at registration and a non-finite KL in a factory are recorded as divergences and the job
  continues (PLAN 20 item 2) - the orchestrator must say whether that stays or becomes a hard stop; (b) a clone that is
  no longer clean at the end of the job only prints a WARNING and exits 0 (`run_m2b_lib.finish`, base code) - under the
  rule it should exit non-zero; (c) guard refusals swallowed by third-party imports exit 0 - keep as an operator check
  of the guard log (as accepted in batch 1) or decide otherwise.

(B) must be fixed before the table is read (report only; re-run the report on the H200 as its own job afterwards)
- **B1.** G-K / G-bulk pass test inverted (`run_m2b_list_report.py:136-137`, `margin >= 0`): artefacts pass, real gains
  fail (section 5.2). Use the decision's `passed`; show `resolved` separately; rule J-a.
- **B2.** Convergence reruns ignored: when `<name>_x2` / `<comp>_x2` exist they must be the pair of record for (a)-(e),
  the primary comparisons, replication and the 1-SE rule, with the original printed as a labelled row no rule uses (the
  Track A report's review B1); `guard_candidates` must consider the x2 runs (then a `guards report` job on the H200).
- **B3.** "promoted" is computed and printed for comparators, exploratory runs and B-ceil diagnostics; AUDIT 4.0 says
  everything outside the six primaries is "exploratory and is reported as such" - print "meets the rule (exploratory)"
  or leave the column empty for non-primaries.
- **B4.** The replication rule's second clause (two-seed mean meets (a) **and** (b)) differs from the Track A report's
  reading (Δ only, SE as a labelled alternative). Needs the ruling on I13, then the same code in both reports.
- Before the table is read, the judgement items must also be ruled: I11, I12, I13, I17, J-a, J-b.

(C) not blocking
- **C1.** Run-time estimate ≈ 2× low (section 6); tell the operator to expect about an hour plus reruns.
- **C2.** B-ceil carries EMA 0.999 from T_B: 30 extra validation passes per fit, weights unaffected (changing it now
  changes eight pinned recipes; leaving it is fine).
- **C3.** `field_acc` does not store its warm-start KL in `init_info` (B4's `init.json` has `init_info: null`); the
  gate cannot see whether B4 starts from `mlp_std`'s function (Track A flags warm starts with KL > 1e-4).
- **C4.** The EMA-row registration (`run_m2b_list.py:675`) is not protected against `FloatingPointError`; a non-finite
  EMA score would stop the job and block resumption at that run (practically unreachable: the EMA averages accepted
  finite iterates).
- **C5.** B1 retention fraction printed with an unresolved denominator (E5 −0.83 ± 1.35 on the H200); print only with
  its SE or when |z(E5)| ≥ 2.
- **C6.** G-region: no identity check of the parts against the registered array, no resolution flag, normalisation
  term printed only in the JSON - the Track A implementation has all three.
- **C7.** The smoke mode is not refused off the laptop of record (it would put `m2b_smoke` rows into the machine of
  record's registry).
- **C8.** No post-build weight check for the `field_mlp_std` starts (`run_m2b_fit`'s `check_built_weights`); the file
  hash is checked, the factory reads the same path - low risk.
- **C9.** Tests: nothing covers the report's guard pass test, its x2 handling or (c) on real arrays; B1 would have
  been caught by a two-line test. STATUS's "31, plus 8 + 2 `_ema` rows" should read 31 + 8 EMA rows (6 of B2, 2 of B3s).

### 7.2 Step list I endorse (after A1/A2 are committed and re-checked)

1. Laptop, re-check: `git diff 43ccfd6 <fix commit> --stat` shows only `run_m2b_list.py`, `configs/m2b/list_recipes.json`,
   the tests (and whatever A2 needs); `git diff 43ccfd6 <fix commit> -- scripts/run_m2a.py scripts/run_m2a_lib.py
   src/sfm/models/dist_factory.py` shows no change to `g_region_compute`, `_g_region_static`, `_g_region_masks`,
   `template_dir`, `acceptance_template`; `uv run pytest shape-form-martin/tests/test_run_m2b_list.py` passes, with the
   H200-records test verifying `s2_seed11` / `s2_seed12` and `E5_s2` by SHA-256; `run_m2b_list.py --list` prints the B1d
   starts as `s2_seed11`, `s2_seed12`.
2. H200: pull only; `git status --porcelain` empty; `git rev-parse HEAD` = `origin/shape-form-martin`; `nvidia-smi` shows
   ≥ 14 GB free.
3. `$L m2b_list_ls $P -B shape-form-martin/scripts/run_m2b_list.py --list` → read: the 13 given runs "registered",
   31 runs "pending", the B1d starts the fixed seeds.
4. `$L m2b_list $P -B shape-form-martin/scripts/run_m2b_list.py` (one detached job; stop only with `stop_job.sh`; resume =
   the same command). Read in the log:
   - first lines: `outputs under <out>/…`, `file-access guard ACTIVE`, the git commit of step 1, clean;
   - `verify: reference set {… 'parity': 'PASS'}; batch-1 runs present: 13/13; templates ['front', 'full_box',
     'stored']; recipes pinned`;
   - one `registered:` line per run (31) plus `EMA` on the 8 runs with EMA rows; the `field_distill … KL a -> b` lines
     of the two B1d runs (b ≪ a) and `field_kl` / `field_acc warm start` lines (read the final KL);
   - any `DIVERGED` line: read its `diverged.json` (exploratory: continues; otherwise "awaiting diagnosis");
   - `=== phase converge`: the move of every primary; `_x2` reruns only where a primary moved ≥ 0.5;
   - `=== phase guards`: either nothing (no run met (a)-(c)) or one guard row and G-region arrays per candidate;
   - `=== finished`, `.exit` = 0, no "clone is no longer clean" WARNING, the guard log only the tolerated `pyarrow` lines.
   - The `LIST_RESULTS.md` this job writes is **not** the table of record while B1-B4 are open.
5. Copy back as STATUS section 5 (registry, markers, `init*.json`, `diverged.json`, tag sidecars, `g_region` markers and
   arrays, decisions; model files and per-event arrays by hand).
6. After B1-B4 are fixed and reviewed and the judgement items are ruled: on the H200, `$L m2b_list_rep $P -B
   shape-form-martin/scripts/run_m2b_list.py guards report` (adds guard rows for x2 candidates if any; rewrites the
   report); that table goes to the gate.

## 8. What could not be verified, and integrity of the campaign files

- **No smoke run end to end.** Creating a scratch reference set needs the formula benchmark, whose builder reads a file
  of the earlier study (`shape-form-proton/results/particles/pion/test.json`, its stored configuration); copying it into
  the scratch export was refused by the permission system, and I did not work around that. Without a reference set no
  registry evaluation is possible, so the fits, the resume points, the guards phase and the report were not executed
  on the laptop; they were reviewed by reading, and the report's arithmetic was recomputed on the real H200 batch-1
  arrays instead (section 5.3). The author's smoke evidence (STATUS section 6) is therefore unconfirmed by me.
- Not verified: the H200 run itself, its step costs and convergence; the warm-start quality of B4; the A1 fix (moving
  files, not reviewed).
- Executed: `run_m2b_list.py --list` from the export; `tests/test_run_m2b_list.py` from the export (9 passed - this
  suite touches CUDA for about two seconds and ran without the GPU lock, a slip on my side; nothing else used the GPU
  outside `sfm.gpulock.gpu_lock`); the guard-sign reproducer (CPU); the read-only recomputation on the H200 arrays; the
  memory probe (under the GPU lock, about one minute). Scratch outputs only under the session's scratchpad.
- Campaign files, SHA-256 before and after this review (identical): `results/registry.jsonl` `017edeba030c…81de`,
  `results/test_access.log` `effa9734743f…0c60`, `common.py` `ece3c67f89cd…bb3`. No test array, test cache or CSV file
  was opened; nothing under `shape-form-proton/` or `shape-form-original/` was modified; no git command that writes was
  used.

---

## 9. Fable rulings and check of the review

26 Nov 2026, evening. Written by the second reviewer (mathematics and statistics). Subject: the committed state of
`43ccfd6`; the author's uncommitted fix in the working tree was not read. Sections 1-8 above are the Opus review and
are not edited. Everything executed here ran from a `git archive` export of `43ccfd6` in a scratch directory or with
plain numpy on the H200 batch-1 validation arrays that are in the repository; no GPU computation, no test data.
Reproducers: `<scratch>/fable_m2b/` (`numpy_h200.py`, `h200_guards.py`, `spot_check.py`).

Marking: **[within]** = follows from the pre-registered text; **[confirm]** = the text does not fix it, the user
decides; for those the difference between the options is stated. None of the rulings changes a fit: all of them act
on the report, which re-reads registered arrays.

### 9.1 Rulings

**I11 - which rule decides the primary comparisons. Ruling: option (i), as two separate statements. [confirm]**
- Text. AUDIT 4.0: "Every Δ is paired by event against the comparator trained with the same seed."; "Promotion,
  Track B (PLAN §6): Δ ≤ −5 and ≤ −3 SE against `mlp_std`, better than B0 by > 1 SE, guards passed."; "a result
  counts only if the second seed gives Δ ≤ half the threshold ...". AUDIT 4.2: class "**primary** (B2b − B2a)" and
  likewise for B2c, B4f, B6c; Expected "0 ± 1; ≤ −3: 5 %". A6 revised, point 6: the six primary comparisons "remain
  the basis of the multiple-testing accounting".
- Ruling. (P) *Promotion of a model* is decided against `mlp_std` only, parts (a)-(e). (Q) *The primary comparison*
  is the test of the isolated mechanism; its Δ is the paired difference to the same-seed comparator, and it counts
  iff Δ₀ ≤ −5 and ≤ −3 SE and the replication rule (I13) holds on the comparison. The two are never combined: a
  promoted run whose comparison is null is promoted as a model, and the report says that the mechanism is not shown.
- Why [confirm]. The list gives the bracketed contrast no threshold of its own; −5 / −3 SE is the only threshold
  Track B has, and it is the strictest of the candidates, but the Expected column counts "≤ −3".
- What differs. No run. In the primary table: under (i) a contrast with Δ between −5 and −3 is "no"; under (iii)
  (−3 and −2 SE, half −1.5, the Track A keep rule) it is "yes"; under (ii) the table has Δ ± SE and no verdict.
- Report requirement whatever is confirmed: Δ ± SE per seed and the two-seed mean for every contrast, and a neutral
  note "between −3 and −5" where that applies, not a second pass / fail.

**I12 - part (c), "better than B0 by more than 1 SE". Ruling: keep the paired SE against the per-event B0 mean. [within]**
- Text. PLAN §6: "better than B0 by > 1 SE"; "Every variant is compared with **B0**"; A6 revised, point 5: "its seed
  scatter and the B0 mean use these three runs only".
- Formula. d_e = ℓ_run(e) − (1/3) Σ_k ℓ_b0h_seed-k(e) over the 14,950 validation events; Δ_B0 = mean(d);
  SE = sd(d, ddof 1)/√n; (c) holds iff Δ_B0 / SE < −1. Formed only when all three controls are registered.
- Why no between-seed term (numpy on the H200 arrays):

| quantity | value |
|---|---|
| controls against `mlp_std` | +1.01 ± 0.48, +1.04 ± 0.89, +0.31 ± 0.81 |
| pairwise differences of the controls | −0.03 ± 0.67, +0.70 ± 0.71, +0.73 ± 0.65 (largest 1.13 SE) |
| between-seed variance of the three means, observed | 0.170 (sd 0.41) |
| the same, expected from event noise alone (Σ pairwise SE² / 6) | 0.228 |
| chance that at least one of three controls lies below −1 SE of their common mean, equal true means | 0.46 |

  The scatter of the controls is not larger than what the paired SE already carries; adding s²/3 would count the
  same noise twice. A control at z = −1.21 is what a 1-SE bar does in nearly half of all cases; the heavy bars of
  the rule are (a), (b) and (d).
- The three options cannot differ in any decision. B0 lies +0.79 ± 0.64 above `mlp_std`. For a run exactly at the
  threshold (Δ = −5 at −3 SE) the triangle inequality gives z ≤ −2.51 against the B0 mean, −2.50 with the
  between-seed term added, and ≤ −2.15 against every single control; larger gains only move away from −1. So (a)
  and (b) imply (c) under all three readings, for promotion and for the choice of guard candidates. Only the printed
  (c) of rows that fail (a) or (b) could differ.
- Print beside (c), as description: the seed sd of the controls and Δ against each single control.

**I13 - "the threshold" in the replication rule. Ruling: the Δ part only, in both clauses, in both tracks. [within]**
- Text. AUDIT 4.0: "a result counts only if the second seed gives Δ ≤ half the threshold with the same sign and the
  mean of the two seeds meets the threshold."
- Ruling. "Half the threshold" can only be half of a number; the same word in the same sentence then means that
  number. Track B: Δ₁ ≤ −2.5 with the sign of Δ₀, and the two-seed mean ≤ −5, where the two-seed mean is the paired
  delta of the per-event mean of the two runs against the per-event mean of their references. This is ruling 5 of
  `results/m2a_dist/REVIEW.md` (Track A: −1.5 and −3), which the Stage-1 table already uses.
- The stricter version (literal conditions and two-seed mean ≤ −3 SE) is printed as a labelled alternative column,
  as in the Track A report (`replicated_alternative_2se` there). If the two columns disagree on a primary comparison
  or on a promotion row, that row goes to the user.
- The code at `43ccfd6` uses Δ for the first clause and Δ and SE for the second: neither reading. To be changed
  (finding B4).
- Seed order: seed 0 is the result, seed 1 the replicate ("the second seed"), as in Track A. A row that passes on
  seed 1 only is printed and not promoted.

**I17 - the 1-SE rule of B6. Ruling: per seed, then eligibility on both seeds. [within]**
- Text. AUDIT 4.2, B6c: "capacity; 1-SE rule"; AUDIT 4.0: pairing "against the comparator trained with the same
  seed"; the same form as the finalist rule of `results/m2a_dist/REVIEW.md` section 10.4.
- Ruling. For each seed, `sfm.stats.one_se_select` over B6a, B6b, B6c of that seed (the pairs of record, B2). A
  capacity is eligible if it is eligible on both seeds; the selection is the eligible capacity with the fewest
  weights. Reported: both per-seed tables (best, eligible set, selected) and the combined line. If the per-seed
  selections differ, the report says so and gives the combined selection; if no capacity is eligible on both seeds,
  it says "no automatic selection" and the table goes to Gate 1.

**J-a - an unresolved G-K or G-bulk result. Ruling: undecided; neither passed nor failed. [within]**
- Text. PLAN §6: "G-K re-evaluation at K=1024 (sign holds, ≥ 50 % of the gain persists)"; PLAN §13: "evaluated as
  the paired margin `guard − 0.5·main` with its SE, and is called resolved only at 2 SE"; `guard_persistence`: "A
  pass or a fail with `resolved` False is a statement about noise, not about the candidate."
- Ruling. The verdict is the registered point-estimate check (`passed`: main < 0, guard < 0, margin ≤ 0), printed
  with `resolved` (|z| of the margin ≥ 2) beside it, as the Track A report does. For part (e): passed and resolved =
  passed; failed and resolved = failed; anything unresolved = undecided. With an undecided guard the automatic
  "promoted" flag is not set and the row is not rejected: it is listed "meets (a)-(d), guard undecided" for Gate 1,
  where the guards are a named item (PLAN §6).
- If the user prefers that an unresolved pass promotes automatically, only the "promoted" column changes.

**J-b - G-region. Ruling: the same three values. [within]**
- Text. PLAN §6: "**G-region** ≤ 50 % of the gain from deep, border or `Ā ≤ 0.3` cells"; PLAN §13: "G-region
  localises the hit term only; the normalisation term is reported as its own row."; ruling 9 of the Track A review
  ("margin form with SE").
- Ruling. Passed iff main < 0 and mean(flagged − 0.5·main) ≥ 0; resolved iff |z| of that margin ≥ 2; unresolved =
  undecided, as J-a. The sign is opposite to G-K because here at most half may come from the flagged cells. The
  report prints the normalisation term and the decomposition residual (finding C6).

**B1d - how to read part (d). Ruling: evaluated on the two starts, labelled as what it is. [within]**
- Text. AUDIT 4.2, B1d, Seeds column: "2 starts"; PLAN §23 item 7 (fixed starts `s2_seed11`, `s2_seed12`).
- Ruling. (d) is computed mechanically with the first start as the result and the second as the replicate, and is
  labelled "replicated over starting networks (one teacher)". It shows that the result does not depend on the
  start. It does not replicate E5, which is one realisation and is itself −0.83 ± 1.35 against `mlp_std`.
- The report prints B1d − E5 (paired) for both starts; that is the distillation loss. It replaces the retained
  fraction, which has no meaning while B1 is not a gain (finding C5).
- If a B1d run met (a)-(c) while its teacher does not, the student would beat the teacher by more than 4: listed for
  Gate 1 as an anomaly, not promoted automatically.

**I4 - convergence of B1d (classed "mechanical" in section 2; I do not agree). [confirm]**
- Text. AUDIT 4.0: "A run has converged if the validation mean moved by less than 0.5 over its last 1000 steps. A
  non-converged primary is rerun once with doubled steps together with its comparator; nothing else changes."
- B1d is a primary and has no validation trajectory, so the rule cannot be applied as written. Section 2 says the KL
  trajectory is in `init.json`; it is not: `kl_warm_start` returns `kl_initial`, `kl_final` and `steps`, and the
  five intermediate values exist only as `warm start step` lines of the job log.
- Options. (α) No convergence statement for B1d; the table shows KL initial and final and the five log lines, which
  must then be copied back. (β) Two unconditional companions with 12,000 KL steps (data-free, about a minute each,
  new pinned names): the 6,000-step run is of record iff |Δ(12,000 − 6,000)| < 0.5 on the registered arrays, else
  the 12,000-step run. No validation number decides whether they run.
- What differs: two short runs and one table line per start. (β) can run as its own job after the batch; nothing
  else depends on it (B1f starts from the 6,000-step run, "B1d + 3000 steps"). I recommend (β).

**A2(i) - a non-finite score of a candidate. Ruling: agreed; no need to bring it to the user. [within]**
- Text. PLAN 17.11: "for exploratory rungs a divergence ... is caught, recorded ... and the job continues ... a
  primary rung is marked as failed only after a Fable diagnosis"; PLAN 20 item 2: "Only a non-finite final value or
  an unrecovered fit ... counts as diverged"; PLAN 23 item 13: "Any failed parity, reference, scoring, guard, or
  file-access / deferred-file check is a hard stop".
- Ruling. A check compares a computation with something known beforehand: parity targets, the reference set, the
  predicted re-scoring table, hashes, the file-access guard. A candidate's fit has no known answer; its non-finite
  outcome, and a non-finite KL in its warm start, is a result and stays a recorded divergence. A non-finite value in
  a benchmark, reference or parity computation is a failed check and stops the job.
- One boundary case belongs to the hard stops. The fit's last validation mean (K = 64, the registry's points) and
  the registry's mean of the same weights are two scorings of one thing. If the fit ended finite and the registry
  then finds non-finite values, or the two means differ by more than 1e-6, that is a failed scoring check, not a
  divergence. At `43ccfd6` the first case is recorded as a divergence (`run_m2b_list.py:660-664`) and the second is
  not looked at. Either the driver stops there, or the comparison is made for all runs from `done.json` and the
  registry before the table is read.

### 9.2 Check of the Opus review

**B1 (G-K / G-bulk test inverted): confirmed.**
- From the definition. `sfm.stats.guard_persistence`: main and guard are run − reference, so a gain is negative;
  margin = mean(guard − 0.5·main); the "fraction" check passes iff margin ≤ 0. `run_m2b_list_report.py:136-137`
  asks for `margin >= 0 and resolved` and ignores `passed`.
- On the real H200 arrays (margin recomputed with numpy, equal to the registry's to four digits) and with the
  report's own `guards()` on the real rows:

| row | main | G-K | margin (z) | registry | report at `43ccfd6` |
|---|---|---|---|---|---|
| `E5_s2` | −0.83 ± 1.35 | −0.48 ± 1.34 | −0.07 (−0.1) | passed, unresolved | not ok |
| `b0h_seed0` | +1.01 ± 0.48 | +1.21 ± 0.48 | +0.70 (+2.8) | failed, resolved | **ok** |
| `s2_seed15` | +6.54 ± 2.25 | +6.70 ± 2.23 | +3.43 (+3.1) | failed, resolved | **ok** |

  A network that is worse than `mlp_std` under both metrics passes the guard.

**B2 (convergence reruns never the pair of record): confirmed.** The report at `43ccfd6` contains no reference to an
`_x2` run; `collect` iterates `spec_map()` (the 31 originals) for parts (a)-(e), the primary table, replication and
the 1-SE rule, and `guard_candidates` does the same. The reruns appear only as names in the convergence section.

**"The report's functions reproduce numpy on the real H200 arrays": confirmed.** Independent numpy from the `.npy`
files: E5 −0.8258 ± 1.3548 and −1.6155 (z −1.140) against B0; `s2_seed14` +0.5416 ± 1.6449 and −0.2481 (z −0.161);
`b0h_seed2` against B0 −0.4761 (z −1.209); two-seed mean of `s2_seed14`, `s2_seed13` +1.1350 ± 1.3963; best −
second −1.19 ± 1.28, second − third −0.09 ± 1.51. Equal to section 5.3 in every digit.

**Spot check of the list (section 1): six runs printed in full from the committed code, all as registered.**

| run | AUDIT 4.2 | committed spec and fit configuration |
|---|---|---|
| `B1d_second` (distillation) | `FieldNet(32, 4)` from a member; `kl_warm_start(target=E5, 256 training-momentum quantiles, steps=6000, lr=1e-3)`, no data; primary | `field_distill`, grid 256, 6000 KL steps, lr 1e-3, data-free, comparator `mlp_std`, primary. The start is the point of A1 |
| `B4x_s0` (acceptance) | `field_acc(template="full_box", base="mlp_std", warm_steps=500)`, T_B, K = 16, seed 0, exploratory | the same; T_B exactly; comparator `B2a_s0` |
| `B6c_s1` (capacity) | `field(64, 4)`, KL to `mlp_std` on 256 quantiles, 3000 steps, 1e-3; T_B, K = 16; primary (B6c − B6a) | `field_kl(64, 4, mlp_std, 256, 3000, 1e-3)`; T_B, seed 1; comparator `B6a_s1`; replicate of `B6c_s0`; rerun pinned |
| `B3s_s0` | fresh `field(32, 4)`; 12,000 steps, 3e-3 → 1e-4, batch 256, K = 16, smooth 1e-4, EMA 0.999 | the same; `k_val` 64, eval 250, selection last |
| `Bceil_k6_wd1e-4_f25` | 6 uniform knots, frozen base, wd 1e-4, 25 % of train; 3000 steps, 3e-3 → 3e-4, K = 16, eval 100 | the same; seed 0 |
| `B2c_s1` | `field_mlp_std`, T_B, K = 16, stratified; primary (B2c − B2a) | the same; comparator `B2a_s1` |

T_B in every fit: 6000 steps, 1e-3 → 1e-4, batch 256, `k_val` 64, eval 250, selection last, smooth 0, weight decay 0,
dedicated fold generator, EMA 0.999. I agree with section 1: nothing missing, nothing changed.

**The sweep for validation-dependent training choices (section 2.1): complete as far as I can see.** V1 and V2 are
the only leaks; V4 to V6 are pre-registered rules that decide a rerun, a block or an evaluation. One remark on the
user's fix: the fixed order `s2_seed11`, `s2_seed12` is the convention batch 1 already used for its representative
ensembles ("the lexicographically first subset of the seeds (no selection)"), and these two members are third and
fourth by validation (+1.82, +3.40), so the rule cannot be read as favourable.

**Where I differ from the review.**
- I4 is not mechanical, and the statement about `init.json` is wrong (9.1).
- Run time: section 6 multiplies the validation passes by 1.6 s; PLAN §21 measured 0.6 s for a K = 64 pass of a
  component model on the H200. My estimate is 35 to 45 minutes plus reruns. Either way more than the 25 minutes the
  user was told.
- B3: the promotion rule of PLAN §6 is written for any variant, so the column may stay for every run with two seeds.
  What the report must add is the class beside it and one sentence on multiplicity: six pre-registered comparisons,
  every other row exploratory and not a test (as C12 of the Track A review).
- Nothing in sections 1 to 6 is too lenient on a point that changes what is trained.

**From my interrupted first pass (same commit, executed; scratch since lost, so stated from the session record).**
- Factories and options at smoke scale: parameter counts 3,841 / 4,897 / 13,825 and 4,096 per knot; `kl_warm_start`
  KL equal to a float64 numpy computation to 5e-8; quantile grid equal to `np.quantile` at (i + ½)/256, range 0.225
  to 19.96 GeV; a zero residual table reproduces `mlp_std` exactly; weight decay acts on the 3-D table only; the
  25 % subset lies inside the 50 % subset; smoothness penalty of `mlp_std` 0.32, times 1e-4 = 3.2e-5, the AUDIT's
  number; `field_kl` is bit-reproducible for one seed.
- End-to-end smoke in the committed tree, through the launcher with the guard active: two-step reference set
  (parity PASS, then created), two members re-scored, smoke job stopped by `stop_job.sh` inside the fit of `B3s_s0`
  (exit 143), second job skipped the finished runs and went on through b3s, b4 and b5. Injected divergences were
  handled as decided: the comparator `B2a_s1` "diverged - awaiting diagnosis; the job continues", the exploratory
  `B5f_s0` "diverged; the job continues". I was interrupted before the phases b6, bceil, converge, guards and
  report; those are not confirmed by me either.

### 9.3 What the final re-check must show

For the author's fix commit, before the batch may run:

1. **Scope.** The diff against `43ccfd6` touches `run_m2b_list.py`, `run_m2b_list_report.py`, the pin file, the tests
   and, for A2, `run_m2b_lib.finish`. `common.py`, `registry.py`, `metric.py`, `train.py`, `provenance.py` and the
   factories are unchanged. At the commit the H200 pulls, `g_region_compute`, `_g_region_static`, `_g_region_masks`,
   `template_dir`, `acceptance_template` and `exit_depth` are unchanged from `43ccfd6`, or are reviewed again.
2. **A1.** The two starts are the constants `s2_seed11`, `s2_seed12` in the spec; no real-mode code path reads a
   `val_mean` to choose anything; run names carry no rank; B1f starts from the B1d run of the first start; the three
   recipes are re-pinned and the old names are gone; `verify_sources` verifies both starting files and `E5_s2`
   against their H200 rows on the records in the repository.
3. **A2.** A candidate's non-finite score or KL stays a divergence; the scoring-consistency case of 9.1 is a stop or
   a mandatory post-run comparison; a clone that is not clean at the end gives a non-zero exit.
4. **B1, J-a, J-b.** Guard verdicts from the registry's `passed`, `resolved` beside them, three values; G-region with
   its resolution flag, the normalisation term and the decomposition residual. Shown on the two synthetic cases of
   section 5.2 and on the real rows of 9.2 (`E5_s2` undecided, `b0h_seed0` failed).
5. **B2.** Where `_x2` runs exist they are the pair of record for (a)-(e), the primary table, replication, the 1-SE
   rule and the guard candidates; the originals are printed as labelled rows that no rule uses; a column names the
   pairs used when seeds mix an original and a rerun.
6. **B4, I13.** Replication in the literal reading with the alternative column; constants −5 and −2.5.
7. **I11, I12, I17, B1d.** The primary table as ruled, with the neutral note; (c) as ruled with the descriptive
   columns; the 1-SE rule with both-seed eligibility; the B1d label and B1d − E5.
8. **B3.** Class beside the promotion column; the sentence on multiplicity.
9. **I4.** As the user decides; under either option the KL lines are copied back.
10. **Tests** of the fix commit pass from an export of it, the H200-records test with the fixed starts included.
11. **End to end, smoke mode, from an export of the fix commit:** two-step reference set, a stop inside a fit and a
    resume, one injected divergence each for an exploratory run, a comparator and a primary, a forced convergence
    rerun and a forced guard evaluation, the report reading the rerun pair; no write inside the clone; the guard log
    with `pyarrow` lines only.
12. **Numbers.** The fixed report's functions against numpy on the real H200 arrays, as section 5.3.

Parts I want to do myself: items 4 to 7 and 12 (the rule logic, recomputed with numpy on constructed and real
arrays), and item 11, which the first review could not run and which my export ran as far as b5. Items 1 to 3 and 10
are a routine re-check.

### 9.4 Not verified here, and integrity

- Not verified: the author's fix (not read); the phases b6 to report end to end; anything on the H200; the real
  warm-start quality of B4 and B6 (smoke mode only, by rule).
- `results/registry.jsonl` `017edeba…81de`, `results/test_access.log` `effa9734…0c60` and `common.py` `ece3c67f…bb3`
  are unchanged. This section is the only change to the repository. No test array was opened; no git command that
  writes was used.

## 10. Re-check of the fix commits (e7d3524, b9eea62)

28 Nov 2026. Written by the second reviewer (mathematics and statistics). Subject: the committed state of `b9eea62`
(the working tree was clean for every tracked file). Sections 1-9 above are not edited. Where things ran: on the
laptop, CPU only, plain numpy and the report's own functions on the H200 batch-1 validation arrays that are in the
repository; on the H200 test copy (my slot, synced from the clean tree at `b9eea62`, a fresh scratch output root),
the tests and the smoke mode through the launcher. No fit of real length, no test data, nothing in the real clone or
the real output folder of the H200. Reproducers: `<scratch>/fable_m2b_recheck/` (`recheck_real.py`,
`recheck_collect.py`, `recheck_sources.py`, `recheck_realstage.py`, `recheck_b4x.py`, `recheck_smoke.py`).

### 10.1 Verdict

**GO** for running `shape-form-martin/scripts/run_m2b_list.py` (default phases, no arguments) on the H200 at the
pushed HEAD `b9eea62`, or at a later commit whose diff against `b9eea62` touches nothing under `scripts/`, `src/`,
`configs/` and not `common.py` (a commit that only adds this section is such a commit). While this section was
written the branch moved to `7671b31`: its diff against `b9eea62` is one file, the text of the Track A review, so
it is such a commit too.

- No finding of class (A) (before the run) and none of class (B) (before the table is read). Nine remarks of
  class (C), section 10.4.
- All twelve items of my list 9.3 are met, section 10.2.
- Two rulings still wait for the user: I11 (which reading gives the verdict of a primary comparison) and I4 (B1d
  convergence). Neither changes what is trained, re-run or guarded: I11 is one constant of the report
  (`I11_READING`), and the table says "AWAITING THE USER'S CONFIRMATION" in the header of that column; I4 option
  (alpha) needs no run, option (beta) is two extra unconditional data-free runs in their own phase
  (`b1d_companions`), which can be added afterwards. So the batch does not have to wait for either answer; the
  primary-comparison verdict column is not final until I11 is confirmed.

### 10.2 The twelve items of 9.3

| # | item | result | how I know |
|---|---|---|---|
| 1 | scope | met | `git diff 43ccfd6 b9eea62 --stat`: Track B code changes only in `run_m2b_list.py`, `run_m2b_list_report.py`, `run_m2b_lib.py` (`finish`), `configs/m2b/list_recipes.json`, `tests/test_run_m2b_list.py`. `common.py`, `registry.py`, `metric.py`, `train.py`, `provenance.py`, `stats.py`, the field factories: no diff. Track A files changed in the same range (`run_m2a.py`, `run_m2a_lib.py`, `run_m2a_report.py`, `dist_factory.py`): reviewed for the helpers Track B imports, section 10.3 point 4. |
| 2 | A1 | met | `B1D_START_ORDER = ("s2_seed11", "s2_seed12")` in the spec; runs `B1d_m11`, `B1d_m12`; `B1f_s0` from `<B1d_m11>`; `member_ranking` is gone, `registered_members` returns the seed order. Every use of a validation number in the driver read again (10.3 point 7): none chooses a start, a recipe or a checkpoint. Pins: `B1d_best`, `B1d_second` removed, `B1d_m11`, `B1d_m12`, `B1f_s0` and two companion recipes added, the other 28 + 12 hashes unchanged; the pin test passes on both machines. On the real H200 records (CPU, the machine tag taken from a stored row): `verify_sources` accepts `s2_seed11` (file `0a1c0f02c393`), `s2_seed12` (`165123ad4ed7`) and `E5_s2` (`4e1c073bddba`) against their H200 rows, by file and by weights; all 13 batch-1 runs are found; the full_box template verifies against the Track A record; the reference set is licensed (parity PASS). |
| 3 | A2 | met | Code read: a non-finite last validation mean, a non-finite KL in a factory and a non-finite score of the data-free B1d stay recorded divergences; a finite fit value with a non-finite registry score, or a difference above 1e-6, is `HardStop("scoring")`; `finish` exits 3 with a `HARD STOP` line if the clone is not clean at the end. Smoke: four injected divergences recorded, the job continued; 39 fits compared, largest difference 0.0. Hard stop end to end through the launcher on the test copy: exit status 3 and the last line as specified (10.5). The end-of-job clone check itself: unit test and reading only (10.3 point 6). |
| 4 | B1, J-a, J-b | met | `guard_decision` takes the registry's `passed` and `resolved`; `rule_guard_part` gives three values; `rule_g_region` as ruled, with the normalisation term and both decomposition residuals in the table. Real rows, numpy against the report: `E5_s2` G-K margin −0.07 (z −0.11), G-bulk −0.20 (z −0.29): passed, not resolved → undecided. `b0h_seed0` +0.70 (z +2.81) and +0.58 (z +2.10) → failed. `s2_seed15` +3.43 (z +3.07) → failed. `s2_seed12` +1.98 (z +2.28) → failed. `s2_seed11` +1.17 (z +1.36) → undecided. The two synthetic cases of 5.2 are the author's test (passes) and part of my scenario (10.5). |
| 5 | B2 | met | Scenario with a rerun of `B2b_s0` and of its comparator: the runs of record are `B2b_s0_x2`, `B2b_s1`; (a)-(e), replication, the comparison pair (`B2b_s0_x2 − B2a_s0_x2`), the guard candidates and the 1-SE candidates use them; the original prints "not converged, NOT used by the rules", "n/a (not used)"; the mixed pair is named in the (d) column. Same in the smoke on the H200 (five primaries rerun there). |
| 6 | B4, I13 | met | `rule_replication`: seed 1 ≤ −2.5 with the sign of seed 0 and two-seed mean ≤ −5; alternative column "and two-seed mean ≤ −3 SE", deciding nothing; a disagreement is listed for the user. Constants read from the function: −2.5e-4, −5e-4, −3. Checked against my own arithmetic on five rungs (promotion) and five comparisons. |
| 7 | I11, I12, I17, B1d | met | I11: option (i), never combined with promotion (a promoted model whose comparison does not count gets the note "the mechanism is not shown"); options (iii) and (ii) in labelled columns; setting the constant to "iii" or "ii" changes the verdict column and nothing else (checked). I12: `Δ_B0`, SE and z equal numpy to 1e-12 on nine real arrays (`E5_s2` −1.6155 ± 1.4167, z −1.140; `b0h_seed2` −0.4761, z −1.209); seed sd of the controls 0.4126; Δ against each control printed. I17: per seed, eligible on both seeds, fewest weights, else Gate 1. B1d: label, B1d − E5, anomaly listed for Gate 1 and not promoted. |
| 8 | B3 | met | Non-primary rows print "n/a (<class>)"; the multiplicity sentence is under the table. Either form was acceptable. |
| 9 | I4 | met for (alpha); (beta) prepared | The KL lines of every build are kept in `init.json`, `model.pt` (data-free runs) and `done.json`; the report prints initial, final and the five logged values for the B1d runs, no convergence statement. Phase `b1d_companions` (pinned, not in the default phases) ran in the smoke; under (alpha) its rows are labelled "NOT used by the rules". |
| 10 | tests | met | H200 test copy: `tests/test_run_m2b_list.py` 26 passed, 1 skipped (the real-array test; those arrays are not in the test copy). Laptop without the GPU: 24 passed, 3 skipped (need CUDA); the related files (`test_review_fixes`, `test_stats`, `test_provenance`, `test_registry`, `test_guard`) 59 passed, 16 skipped. The H200-records check with the fixed starts: item 2 (my own script: that test needs CUDA on the laptop, and on the test copy its SHA-256 part runs only where the model files are present, which I could not see from here). |
| 11 | end to end | met, with two limits | Smoke on the H200 test copy, 10.5. Limits: the scratch root was seeded with a valid reference set by the helper (the two-step creation was not repeated here; that code is unchanged since my earlier check); "no write inside the clone" cannot be checked there (the test copy is not a git repository). |
| 12 | numbers | met | 10.5: nine real arrays, zero disagreements with numpy; the report's `collect` run on the real H200 records gives B0 complete, `E5_s2` −0.8258 ± 1.3548, against B0 −1.6155 (z −1.140), (a) no, (b) no, (c) yes. |

### 10.3 The points raised with the hand-over

1. **J-b, the sign.** Correct as implemented: G-region passes iff main < 0 and mean(flagged − 0.5 main) ≥ 0. Gains
   are negative, so "at most half of the gain from flagged cells" is flagged ≥ 0.5 main. The opposite sign to G-K is
   intended: there at least half must persist, here at most half may come from the flagged cells. Three checks: the
   Track A report uses the same expression; its A9 row (flagged share 0.709, margin −0.98 ± 0.37) fed to
   `rule_g_region` gives "failed", and the same margin with the sign reversed gives "passed"; in my scenario a share
   of 0.2 passes and 0.8 fails; on the smoke row `B2b_s0_x2` numpy from the fetched arrays gives share −0.53, margin
   +0.99 ± 0.63 (z +1.57), passed but not resolved → undecided, as the table says.
2. **Scoring-consistency hard stop: like with like.** Yes. Both numbers are `float(np.mean(x, dtype=float64))` of a
   float32 per-event array; both arrays come from the loop of `common.test_nll` with K = 64, generator seed 12345 on
   the data's device, batches of 128, on the same validation object, inside `metric.deterministic()`; the fit
   validates the final iterate at `step == steps` before anything else touches the weights, and the EMA value is of
   the state that is saved. `check_scoring_settings` stops if the fit's K, seed or batch ever differ from the
   registry's. Measured: 39 fits in the smoke (main and EMA rows, one of them resumed from a checkpoint in a second
   process), every difference exactly 0.0. A false stop would need the same computation to give two answers on one
   GPU in deterministic mode, which is itself the thing the stop is for. Not applicable to the data-free B1d: agreed.
3. **Module identity.** Fixed and exercised: the guards and report phases ran inside the driver process on the H200
   test copy and worked under the smoke stage (with the defect the guards phase looked under the real stage). The
   unit test asserts that the report's `D` is the running module and that there is one `HardStop` class; it passes on
   both machines. A hard stop raised from inside the report was not produced end to end (10.7).
4. **Track A helpers at HEAD.** `g_region_compute` now takes two optional arguments (`timing`, `run`) and wraps its
   two halves in `PartTimer`; arithmetic and return value are unchanged. `PartTimer` reads `/proc` files (outside the
   guarded area, read errors tolerated) and writes nothing. `_g_region_static`, `_g_region_masks`: no diff since
   `43ccfd6`. `dist_factory`: the diff adds `_prune_rows` and a `prune` argument of `component`; `template_dir`,
   `acceptance_template`, `exit_depth` have no diff. Run at HEAD on the H200 under the active guard: decomposition
   residual 1.2e-05 (run) and 1.0e-05 (`mlp_std`), difference to the registered array 0.0, no guard-log line.
5. **"n/a (<class>)" with the multiplicity sentence.** Accepted (item 8).
6. **End-of-job clone check not covered by a smoke.** Accepted as it is: ten lines, read; the unit test passes on
   both machines; the exit path is `SystemExit(3)` from `finish`, which `main` does not catch. On the real clone the
   job starts only from a clean clone, so the check can fail only if something changes the clone during the run.
   Consequence for the operator in 10.6.
7. **Where a validation number still acts in the driver** (my own sweep of `run_m2b_list.py`; it agrees with the
   author's table in STATUS 3a): the blow-up criterion of the divergence definition (a run's last value against the
   lowest of its own history and its comparator's registered mean, threshold 1 nat); the convergence rule (what is
   re-run with doubled steps); the guard candidates (what gets a guard evaluation); the scoring check; log lines. All
   are pre-registered rules or records. None selects a start, a recipe, a checkpoint or a run to report.

### 10.4 New findings

(A) before the run: none. (B) before the table is read: none.

(C) not blocking; the report-side ones can be fixed at any time, because the report only re-reads registered arrays
and markers:
- **C1.** `guard_one` looks for its marker at `<run>/g_region.json`; the marker is written to
  `<run>/g_region/g_region.json`. The "already done" shortcut therefore never fires, and a guards phase that is
  entered again recomputes the G-region pass of every candidate (seconds each). It then relies on `save_tagged`
  finding the arrays bit-identical. Confirmed on the test copy: a second `guards report` job recomputed both
  candidates, kept the arrays, exit 0, same table. One-line fix later.
- **C2.** `pair_of_record`: if `<primary>_x2` is registered and `<comparator>_x2` has neither a row nor a divergence
  marker, the comparison pairs the rerun with the ORIGINAL comparator (12,000 against 6,000 steps) and still prints
  "(rerun pair)". This cannot happen after a complete converge phase (the driver runs both reruns and reports
  afterwards). It can happen only if the report script is started by hand between the two reruns of an interrupted
  converge phase. Rule for reading: the table of record is the one written after `=== phase converge` has completed.
- **C3.** 1-SE with reruns: when `B6c_s<seed>` is rerun, that seed's line compares `B6a_x2` and `B6c_x2` (12,000
  steps) with `B6b` (6,000 steps; exploratory, never rerun). The line names the three runs but carries no caveat. My
  ruling I17 said "pairs of record" and did not spell this consequence out. Rule for reading: in that case the
  eligibility of B6b on that seed is not a like-for-like statement, and the combined statement goes to Gate 1 with
  this remark. Nothing is trained on the outcome.
- **C4.** The Gate-1 list gets a "replication: literal and alternative disagree" entry also for a rung that fails
  (a)-(c), where the disagreement is moot. Harmless.
- **C5.** `check_guard_log` selects lines by process ID only, and the guard log of an output root accumulates over
  jobs. A line of an earlier process with the same ID would be read as this job's (a false hard stop at the start;
  safe, and improbable). Related: the acceptance line "the guard log holds only `pyarrow` lines" (STATUS section 5)
  should read "no line with this job's process ID other than the Parquet-reader import". In my scratch root the
  pytest job left eight refusal lines: pytest clearing stale temporary folders that hold fixture files with deferred
  names, refused by name; nothing real was opened or removed. No pytest job should point at the real output root.
- **C6.** The git state at the end, which `finish` returns, is checked but not stored by the list driver (the other
  scripts write it into their report). The state at the start is in the batch record.
- **C7.** Part (e) of the promotion uses the guards of the seed-0 run of record, which is the literal reading (seed 0
  is the result). The replicate's guard verdicts are in the guards table, but a replicate with a failed guard beside
  a promoted seed 0 is not put on the Gate-1 list automatically. Rule for reading: read both rows of a promoted rung.
- **C8.** Errors that are not one of the listed checks (for example a checkpoint with another configuration, an
  out-of-memory error inside the 10 GB cap, an unexpected error in a factory) end the job with a traceback and exit
  status 1, without the `HARD STOP` line. The job stops all the same and no later phase runs. The operator treats
  every status other than 0 and 4 as "stop and report" (10.6).
- **C9.** `B4x_s0` (`field_acc` with the Track A `full_box` template) is skipped by every smoke, because a scratch
  root has no Track A template. I built it on the CPU with the H200's template from the repository: the factory
  builds, the warm start runs, the NLL of 256 validation events is finite. It has not run on a GPU. It is
  exploratory; an error there would stop the job in phase b4 with status 1, resumable.

Of the first review's (C) list, C2 (B-ceil keeps EMA 0.999), C7 (the smoke mode is not refused off the laptop) and C8
(no post-build weight check of the `mlp_std` starts) are unchanged and stay non-blocking. C3 is covered in practice:
the KL lines of every build, B4 included, are now in `init.json` and `done.json` (`kl.log_lines`).

### 10.5 What I ran

Laptop, CPU only (GPU hidden), outputs in the scratch folder:
- **Real H200 arrays against numpy** (`recheck_real.py`): Δ, SE, z against `mlp_std` and against the per-event mean
  of the three controls for `E5_s2`, `s2_seed11..15`, `b0h_seed0..2`; the two-seed mean of `s2_seed14`, `s2_seed13`
  (+1.1350 ± 1.3963); the seed sd of the controls (0.4126); the G-K margin recomputed from the K = 1024 arrays and
  compared with the stored decision and the report's verdict for five rows. Disagreements: 0.
- **The report's `collect` and `markdown` on constructed arrays** (`recheck_collect.py`): 31 runs plus reruns, EMA
  rows, guard rows and G-region arrays built so that the cases the smoke cannot produce occur: a promoted primary
  through a rerun pair (B2b), an undecided guard with a replication disagreement (B2c), a model promoted while its
  mechanism does not count (B4f), a replication failure with option (iii) yes and option (i) no and the note "between
  −3 and −5" (B6c), the B1d anomaly, G-region shares 0.2 and 0.8, a 1-SE case where the per-seed selections differ,
  and both [confirm] constants switched. Every verdict compared with my own arithmetic from the same arrays: 116
  checks, 0 disagreements. (Three first mismatches were errors of my checking script, not of the report.)
- **Starts and teacher on the real records** (`recheck_sources.py`), item 2 above.
- **The report's read path for the batch-1 rows** (`recheck_realstage.py`): `collect` on the H200 records in the
  repository, nothing written; numbers in item 12.
- **B4x** (`recheck_b4x.py`), finding C9.

H200 test copy, through the helper only (file-access guard active, 10 GB cap, one job at a time):
- Two members re-scored in the scratch root: PASS, +1.82 ± 1.74 and +3.40 ± 1.73, the values of the real H200 rows;
  the reference array of the scratch root is byte-identical to the real H200 one in the repository.
- Tests: 26 passed, 1 skipped.
- Smoke job 1, injected divergences `B2c_s0` (primary), `B6a_s0` (comparator), `B3s_s1` (exploratory),
  `Bceil_k6_wd0_f50` (diagnostic): the first three recorded with the right label, "the job continues"; stopped with
  the stop helper inside the fit of `Bceil_k1_wd0_f100` (exit status 143).
- Smoke job 2, the same command: finished runs skipped by their markers, diverged runs not run again,
  `[Bceil_k1_wd0_f100] resuming from step 28 of 30`, the fourth divergence recorded, all twelve phases, exit status
  0. Converge: `B2b_s0` (forced in the smoke mode), `B4f_s0`, `B4f_s1`, `B6c_s0`, `B6c_s1` not converged, nine
  reruns with their comparators; `B6a_s0_x2` trained although `B6a_s0` had diverged, so the rerun pair exists.
  Guards on the runs of record of B2b (`B2b_s0_x2`, `B2b_s1`). Report: scoring check over 39 fits, largest
  difference 0.0; rerun pairs, labels and the mixed pair as in item 5; `B2c_s1` "not evaluated (the other seed of
  record is missing or diverged)"; three values per guard; KL lines of both B1d runs; Gate-1 list empty.
- The guard row of `B2b_s0_x2` recomputed with numpy from the fetched validation arrays (`recheck_smoke.py`): main
  −0.97 ± 1.30; G-K guard −3.26, margin −2.78 (z −4.23) → passed, resolved; G-region as in 10.3 point 1;
  normalisation term +0.14 ± 0.08; residual 1.2e-05. Equal to the table.
- `guards report` again on the finished root: exit status 0, same table (finding C1).
- `b1d_companions report`: two companions registered, labelled as not used, the (beta) comparison printed and not
  applied; exit status 0.
- `--list` in the real mode: 31 runs, 159,000 steps, B1d from `s2_seed11` and `s2_seed12`, B1f from `B1d_m11`, the
  two companions listed as prepared; exit status 0.
- The `verify` phase alone in the real mode in the scratch root, where only two members are registered: exit status
  3, last line `HARD STOP (PLAN.md section 23, item 13) - reference: verify: batch-1 run s2_seed13 (S2-11..15) is not
  registered on the live stream - no later phase was run; waiting for the user`. No fit ran.
- The real mode with `SFM_M2B_INJECT_DIVERGENCE` set: refused before anything ran (exit status 1).
- Guard log of the scratch root: every line of the seven driver processes is the tolerated Parquet-reader import.

### 10.6 Step list I endorse

Section 5 of STATUS.md, with these additions. `$L` is the launcher, `$P` the Python of the clone.

1. **Before.** The real clone: pull only; `git status --porcelain` empty; `git rev-parse HEAD` equal to the pushed
   branch and equal to `b9eea62` or a commit allowed in 10.1. No other campaign job running. `SFM_M2B_SMOKE`,
   `SFM_M2B_INJECT_DIVERGENCE` and `SFM_ALLOW_DIRTY_CLONE` are not set. No test run inside the real clone and none
   against the real output root (the test copy has run them).
2. **List.** `$L m2b_list_ls $P -B shape-form-martin/scripts/run_m2b_list.py --list`. Read: the 13 batch-1 runs
   "registered", 31 runs "pending", 159,000 steps, B1d "from s2_seed11" / "from s2_seed12", B1f "from B1d_m11", the
   two companions under "Prepared, NOT in the default phases". The launcher may print "FAILED: job ... ended within
   3 s (exit status 0)" for this short job: status 0 is success (known message, finding N1 of the enabling review).
3. **Run.** `$L m2b_list $P -B shape-form-martin/scripts/run_m2b_list.py`: one detached job, no arguments. **Do not
   touch the real clone while it runs** (no pull, no edit, no test run): the job ends with exit status 3 if
   `git status` is not clean at the end. Stop only with `stop_job.sh` and the PID file; resume = the same command.
4. **Read in the log.**
   - First lines: the machine `h200-g1056-97b197a7`, `git {'commit': <the commit of step 1>, 'clean': True, ...}`,
     outputs under the output root, `file-access guard ACTIVE`.
   - `verify: reference set {... 'parity': 'PASS'}; batch-1 runs present: 13/13; templates ['front', 'full_box',
     'stored']; recipes pinned`.
   - One `registered:` line per run: 31, with `; EMA ...` on the 8 runs that carry an EMA row; one more per rerun.
   - The final KL of the three kinds of warm start, to be reported with the results: `field_distill ... KL a -> b`
     (B1d, twice, with five `warm start step` lines each), `field_acc warm start (...)` (B4, four times),
     `field_kl(...) warm start` (B6, six times); reruns repeat theirs. No threshold is pre-registered for them; they
     are read at Gate 1.
   - A `DIVERGED` line is not a reason to stop: the job continues. Note the run and its class. Afterwards: an
     exploratory run stays recorded; a primary, comparator or diagnostic is "diverged - awaiting diagnosis" and needs
     the diagnosis before anyone calls it failed or runs it again; `BLOCKED` on `B1f_s0` means `B1d_m11` diverged.
   - `=== phase converge`: reruns `<name>_x2` appear only for primaries that moved by 0.5 or more over the last 1000
     steps, each with its comparator; the moves are in the report's convergence section.
   - `=== phase guards`: either nothing, or one `m2b list guards <name>` block per run of record of a rung that met
     (a)-(c).
   - `=== phase report`: the line "Scoring check (A2 (i)): N finished fits ... largest difference"; the section
     "Listed for Gate 1 / for the user"; then `=== finished: [...]` with the twelve phases.
5. **When it stops.**
   - Exit status 0 and `=== finished`: done.
   - Exit status 3 and a last line `HARD STOP (PLAN.md section 23, item 13) - ...`: a failed check. Do nothing on
     the H200; give the user that line. Do not issue the command again before the user answers (it would stop at the
     same check).
   - Exit status 4, `STOPPED (resources)`: too little free GPU memory; issue the same command again later.
   - Any other status (a traceback, or 143 after a stop): do not edit anything on the H200; report the last 40 lines.
     The same command resumes, at the same commit, once the cause is understood.
   - By hand: stop only if the user asks, or if the log gets no new line for 15 minutes while the job is alive.
6. **After.** The guard log has no line with this job's process ID other than the Parquet-reader import. Copy back as
   in STATUS section 5 (the `kl` records travel inside `init.json` and `done.json`). `LIST_RESULTS.md` of this job is
   the table for Gate 1, with two reservations that are printed in it: the verdict column of the primary comparisons
   waits for the user's answer on I11, and B1d carries no convergence statement (I4, option (alpha)). Nothing is
   promoted before Gate 1; "undecided", "anomaly" and every entry of the Gate-1 list are for the gate.
7. **Later, if the user chooses.** I11 other than (i): change `I11_READING`, commit, pull, and run
   `run_m2b_list.py report` as its own job (no training). I4 (beta): set `I4_OPTION = "beta"`, commit, pull, and run
   `run_m2b_list.py b1d_companions report` (two data-free runs of 12,000 KL steps; the recipes are pinned already).

Expected duration: as in STATUS section 5 and 9.2 (35 to 65 minutes without reruns, up to about two hours with every
rerun), longer if the machine stays as loaded by other users as it was today.

### 10.7 Not verified, and integrity

- Not verified: any fit of real length (by rule); the warm-start quality of B1d, B4 and B6 at real length (smoke
  only; read from the log, step 4); `B4x_s0` on a GPU (C9); the end-of-job clone check on a real git clone on the
  H200 (unit test and reading); "no write inside the clone" on the test copy (not a git repository; the path checks
  that enforce it are unchanged and were exercised in my earlier exports); a stop during a KL warm start (the
  rebuild path `init_rebuild<k>.json` was read, not exercised here); a hard stop raised from inside the report
  through the launcher (the stop I produced came from the verify phase); the divergence of a data-free B1d run and
  the resulting `BLOCKED` of B1f (the injection hook acts inside a fit only; code read); a guard evaluation of a B1d
  run (its loading path is exercised by B1f); the real H200 output folder (not readable from the test copy), in
  particular whether its guard log already holds lines of earlier jobs (C5).
- `results/registry.jsonl` `017edeba…81de`, `results/test_access.log` `effa9734…0c60` and `common.py` `ece3c67f…bb3`
  are unchanged. This section is the only change to the repository; no file inside the repository was written by any
  check. No test array was opened; the only arrays read are validation arrays. No git command that writes was used.
  No GPU computation on the laptop. No job of mine is left on the H200.

## 11. Re-check of the companion and requested-guard change

28 Nov 2026, evening. Written by the second reviewer. Subject: the committed state of `3d50177` (working tree clean
for every tracked file); its diff against `b9eea62` in the Track B code is `run_m2b_list.py`, `run_m2b_list_report.py`
and `tests/test_run_m2b_list.py`; the pin file, `run_m2b_lib.py`, `src/` and `common.py` have no diff, and the Track A
changes in that range do not touch the helpers Track B imports. Sections 1-10 are not edited. Laptop: CPU only, on the
real H200 records in the repository. H200: test copy only, through the helper (my slot, fresh scratch root). No fit of
real length, no test data. Reproducers: `<scratch>/fable_m2b_recheck/r11/` (`dump_collect.py`, `compare.py`,
`recheck_collect_new.py`, `recheck_mech.py`).

### 11.1 Verdict

**GO** for the H200 job `run_m2b_list.py b1d_companions guards report` in the real clone at the pushed HEAD
`3d50177`, or at a later commit that touches nothing under `scripts/`, `src/`, `configs/` and not `common.py`.
No finding of class (A) or (B). Six remarks of class (C), section 11.3.

### 11.2 The five points

1. **Nothing of the default list changes: confirmed.**
   - The list: the text of `--list` on the real records is identical with the old and the new driver (48 lines); the
     31 recipes and the two companion recipes are identical and equal the pin file.
   - The table on the real H200 records: I ran the old report (`b9eea62`) and the new one side by side and compared
     both with the job's `list_results.json`. For all 37 runs the deltas, (a), (b), (c), (d), promotion, labels and
     secondary columns are identical; so are the five primary comparisons (all "does not count" under option (i)),
     the 1-SE lines, the runs of record, B1d − E5, the EMA and B-ceil sections and the scoring check (43 fits). The
     old code reproduces the text of the job's `LIST_RESULTS.md` exactly.
   - The only differences of the new table: the (e) cell of four rows now reads "not required by the rule
     (user-requested guards: own table)" instead of "not evaluated"; the new section; one Gate-1 line; the I4 section.
   - `I11_READING` is "i". I note for the gate that the choice is no longer neutral: on the real table B2b − B2a and
     B2c − B2a do not count under (i) and would count under (iii). The ruling was made before these data; the
     constant must not follow the outcome.
   - The rule logic itself: my 116 checks of section 10.5 on constructed arrays pass unchanged against the new report.
2. **I4 (beta): as specified, in one place.** `b1d_record` decides, per start, through `rule_b1d_convergence`: the
   6,000-step run is of record iff |mean(12,000 − 6,000)| < 0.5 on the registered arrays, otherwise the 12,000-step
   run. `records` is its only caller, and (a)-(d), the comparison, B1d − E5 and the guard candidates all read
   `records`. Checked on constructed arrays (one start below 0.5, one above): runs of record `B1d_m11`,
   `B1d_m12_kl12000`; replication from those two; the run that is not of record is labelled and carries no verdict;
   every other rung unchanged. Before the companions exist the 6,000-step runs are used and the table says "the
   companions are not registered yet (driver phase b1d_companions); until they are, the 6,000-step runs are used";
   the rows are then those of option (alpha). Smoke on the H200: −0.39 ± 0.20 and −0.22 ± 0.19, both 6,000-step runs
   of record, equal to numpy.
3. **The requested guards.**
   - Derivation: from the pairs of record. On the real state `requested_guard_runs` gives runs `B2b_s0_x2`, `B2b_s1`,
     comparators `B2a_s0_x2`, `B2a_s1`, pairs `B2b_s0_x2 − B2a_s0_x2` and `B2b_s1 − B2a_s1`; rule-driven candidates:
     none.
   - Evaluation: the same `guard_one` as for a rule-driven candidate. In the smoke each of the four runs got one
     additional registry row with guard columns; its K = 64 array, mean, checkpoint hash and weight count equal the
     first row's; nothing was overwritten. A second issue of the same command evaluated nothing (no GPU lock taken),
     left the registry and `LIST_RESULTS.md` byte-identical and exited 0.
   - Separation: the rule-driven guard table still says "No run of record met the promotion parts (a)-(c)"; (e) and
     promotion of the four rows are untouched ("not promoted" for `B2b_s0_x2`); the requested tables stand in their
     own section, whose heading repeats the unchanged promotion verdict; `list_decisions.json` keeps them under
     `guards_requested`, the rule-driven `guards` stays empty.
   - **The mechanism-level construction is statistically right.** It is the registry's construction with the
     comparator's arrays in the place of the reference arrays, and every quantity is linear in per-event values, so
     each mechanism-level margin is the difference of the two model-level margins on the same events. Main: K = 64
     difference of the two registered arrays (same stream, same fold points; `check_pairable`). G-K: K = 1024
     difference, margin guard − 0.5 main, paired SE over the events. G-bulk: the bulk arrays on the stratum
     zb ≥ 1221 mm, restricted to events finite in both, against the K = 64 difference on the same events. G-region:
     flagged hit term of the run minus that of the comparator, margin flagged − 0.5 main, sign as ruled (J-b). The
     verdicts are the three values of J-a / J-b; "guards together" is not called (e).
   - Recomputed with plain numpy from the arrays of my smoke state (both pairs; the stratum index from the validation
     events' zb, 14,784 events): `B2b_s0_x2 − B2a_s0_x2`: main −4.02 ± 0.81; G-K −6.64 ± 0.77, margin −4.63
     (z −11.7), passed; G-bulk −4.60 ± 0.80 against −3.57 ± 0.80 on the stratum, margin −2.81 (z −6.3), passed;
     G-region share −0.29, margin +3.19 ± 0.39 (z +8.1), passed. `B2b_s1 − B2a_s1`: −3.45 ± 0.79; margins −4.01,
     −2.48, +2.78 ± 0.39; all passed. Every number and verdict equals the report's (differences below 1e-12). These
     are smoke numbers and say nothing about the real networks.
   - How to read the real table: these guards were asked for after the K = 64 result was seen and are outside the
     promotion rule. They are diagnostics for Gate 1, with no place in the multiple-testing accounting.
4. **C1 of section 10.4: fixed.** `guard_one` now looks at `<run>/g_region/g_region.json`. Shown by the second issue
   of the command in point 3 (`{"row": "exists", "g_region": "exists"}` for all four).
5. **GO**, section 11.1; what to read in the log, section 11.4.

Tests: `tests/test_run_m2b_list.py` on the H200 test copy 28 passed, 1 skipped (real arrays); on the laptop without
the GPU 26 passed, 3 skipped (need CUDA).

### 11.3 Remarks, all (C)

- **C1.** The registry rows written by the requested evaluations carry the note "guard evaluation (AUDIT 4.2 note)",
  the wording of a rule-driven evaluation. The registry is append-only, so the note stays. No code reads it; the
  correct label is in `list_decisions.json` (`guards_requested`, with the user's words), in the job log and in the
  table. Either change that one string before the job or state the fact where the copy-back is recorded.
- **C2.** Under (beta) the two B1d runs of record can have different KL budgets (6,000 and 12,000 steps). The (d)
  cell names a mixed pair only for `_x2` reruns, not for this case. The rows are labelled individually and the I4
  section says which run is of record, so the table can be read; the cell should name the two runs. This may occur on
  the real data: `B1d_m12` − E5 is +1.52 ± 0.82.
- **C3.** If one companion diverges, its start keeps the 6,000-step run; the I4 section then lists only the other
  companion, and the diverged one appears in the status section. Rule for reading: in that case "of record iff
  |Δ| < 0.5" was not evaluated for that start, and B1d goes to Gate 1 with that remark.
- **C4.** A second issue of the command replaces the `evaluated` record under `guards_requested` (row timestamp and
  array hashes of the first evaluation) by "exists". Nothing is lost (registry and markers hold it); copy back
  `list_decisions.json` after the first job.
- **C5.** Timing. The G-region host part took 177 s and 102 s for the first two runs in my smoke and a few seconds
  for the other two (the machine was loaded by other users; the log prints `WARNING: guard part 'G-region host
  work' of  took ... s`, with an empty run name because Track B does not pass it). These lines are timing notes, not
  failures. My job took about 5 minutes instead of the author's 86 s; the real job can take 5 to 15 minutes.
- **C6.** The mechanism-level table has no normalisation-term and residual columns. Both are in the model-level
  table for each of the four runs, and the decomposition is checked at evaluation time (hard stop above 1e-4).

### 11.4 What to read in the log of the H200 job

The command and the list of STATUS section 10, with these additions. Before: clean real clone at an allowed commit;
no smoke, injection or dirty-clone variable; no other campaign job; do not touch the clone while it runs.

- Start lines: machine `h200-g1056-97b197a7`, `'clean': True`, outputs under the output root, guard ACTIVE.
- `=== phase b1d_companions`: for each companion five `warm start step` lines, `field_distill from
  repo:m2b_mlp/s2_seed1x to out:.../E5_s2: KL a -> b`, then `[B1d_m1x_kl12000] registered: ...`. The companion is
  the same fit continued, so its logged KL at steps 0, 2400 and 4800 should be close to the 6,000-step run's
  (8.672e-04, 2.786e-05, 1.936e-05 for `m11`; 6.853e-04, 2.292e-05, 1.539e-05 for `m12`) and its final KL below
  1.71e-05 and 1.36e-05. Small differences in the last digits are not an error; a clearly different trajectory is to
  be reported with the results.
- `=== phase guards`: the line `guards requested by the user for B2b (2026-11-28): runs of record ['B2b_s0_x2',
  'B2b_s1'], comparators of record ['B2a_s0_x2', 'B2a_s1'] - the promotion verdict is not changed` with exactly these
  names; four `m2b list guards <name>` lock lines; timing warnings as in C5.
- `=== phase report`: "Scoring check (A2 (i)): 43 finished fits ... 0.0e+00" as before; the rule-driven guard table
  still "No run of record met the promotion parts (a)-(c)"; the section "Guards requested by the user for a finalist
  candidate (B2b); the promotion verdict of this rung is unchanged: not promoted" with four model-level rows and two
  mechanism-level rows filled; the Gate-1 list with the B6 line and the finalist line; "B1d convergence (I4: option
  (beta) ...)" with two lines "-> of record: the 6000-step run" or "the 12000-step run".
- End: `=== finished: ['b1d_companions', 'guards', 'report']`, exit status 0, no line of this job's process in the
  guard log other than the Parquet-reader import.
- Stops: exit status 3 with a `HARD STOP` last line means a failed check; wait for the user and do not issue the
  command again. In particular `FileExistsError` there means a re-evaluated K = 64 array was not bit-identical to the
  registered one. Exit status 4: issue the same command later. Any other status: report, do not edit. A `DIVERGED`
  line for a companion: the job continues; see C3.
- After: compare the re-issued table with the table of `17bb126`. Expected differences only: two companion rows,
  the (e) cell of the four requested rows, the new section, the Gate-1 line, the I4 section, and the B1d rows if a
  companion becomes of record. Anything else is to be reported before the table is used.

### 11.5 Not verified, and integrity

- Not verified: the companions and the four guard evaluations at real length (the job itself); a hard stop on the
  requested path; the request for a rung that is not a primary (unit level only: it is a hard stop in the code);
  the real H200 output folder.
- `results/registry.jsonl` `017edeba…81de`, `results/test_access.log` `effa9734…0c60` and `common.py` `ece3c67f…bb3`
  are unchanged. This section is the only change to the repository. No test array was opened; the arrays read are
  validation arrays. No git command that writes was used. No GPU computation on the laptop. No job of mine is left on
  the H200.

## 12. Re-check of the text-only re-issue (Gate 1, finding A1) and ruling on a failing unit test

28 Nov 2026, late evening. Written by the second reviewer. Subject: the uncommitted changes against `943741e` in three
files, as they stood when I read them (SHA-256, first 16 digits): `scripts/run_m2b_list_report.py` `903f7409b8bfe376`,
`tests/test_run_m2b_list.py` `4c46cff6a241124b`, `results/m2b_mlp/STATUS.md` (new section 11) `219dd943ee7f4ad8`.
`run_m2b_list.py`, `run_m2b_lib.py`, `src/`, `configs/` and `common.py` have no change. Specification: the four
required texts of finding A1 in `results/gates/gate1_track_b.md`. Sections 1-11 are not edited. Laptop: CPU only,
every process under a 4 GB cap with 4 threads (peak 1.1 GB), on the real H200 records in the repository, read-only.
H200: test copy only, through the helper (my slot). No training, no test data. Reproducers:
`<scratch>/fable_m2b_recheck/r12/` (`dump2.py`, `walk.py`, `emul.py`, `fixed_test_emul.py`, `after_reissue.py`).

### 12.1 Verdict

**GO** for `run_m2b_list.py report` (phase `report` only) in the real clone, at a commit that contains the three
files with the hashes above, or the same with the test-only change permitted in 12.4 (the test file then has
SHA-256 `56c904cf43151262…`) and no other change under `scripts/`, `src/`, `configs/` or to `common.py`.
No finding of class (A) or (B). Six remarks of class (C), section 12.5.

### 12.2 The four texts

| A1 | required | what the new table prints | result |
|---|---|---|---|
| 1 | I11: "option (i), ruled on 26 Nov 2026 before the runs (commit `afc5f78`), confirmed by the user on 28 Nov 2026 after the data were seen" | exactly this text, from one constant, in the header of the verdict column, in the note under the table and in the line "Rulings applied". No "awaiting", "needs the user's confirmation" or "[confirm" is left in the table. `I11_READING` is "i". | met |
| 2 | requested guards: "requested after the K = 64 result had been seen; diagnostics outside the promotion rule and outside the multiple-testing accounting"; the four registry rows named as requested evaluations | exactly this text in the paragraph of the section; then the four rows with their registry times (`B2b_s0_x2` 16:36:12, `B2b_s1` 16:38:41, `B2a_s0_x2` 16:38:47, `B2a_s1` 16:38:50 UTC), called requested evaluations whose note reads "guard evaluation (AUDIT 4.2 note)" although they were not rule-driven. I read the registry myself: these are its last four lines, and the only guarded rows of the stage with that note are these four. | met |
| 3 | B6: comparison and 1-SE lines marked void, with the reason | "void - the route control B6a missed its registered expectation (within ±2 of `mlp_std`; measured B6a_s0 +49.70 ± 5.31, B6a_s1 +50.08 ± 4.69); the paired SE does not hold the optimisation noise; no statement on capacity" in the verdict cell of the two-seed row, in the combined 1-SE line and in the Gate-1 list; "**void**" in the two seed rows; "selected: void" in the two per-seed 1-SE lines. The measured values are computed, not typed in. The gate's wording gives them rounded (+49.7, +50.1 against ±2); same content. | met |
| 4 | convergence: the definition, and the range of the window beside each move (B6c: 7.1 and 16.3) | the definition as the code has it (endpoint difference over the last 1,000 steps, two evaluations, converged iff below 0.5); beside each move "range in the window ..., 5 evaluations": B6c 7.05 and 16.29. I recomputed all eight moves and ranges from the fit histories: equal. | met |

`rule_b6_void` is one function with one constant (2e-4): void iff |Δ of the route control of record against
`mlp_std`| > 2 on either seed. The registered expectation is the AUDIT's "B6a − `mlp_std` within ±2" (table of
section 4.2). It is a ruling made at Gate 1, after the data, and the table says so in its line "Rulings applied".

### 12.3 Nothing else changes

Checked independently: the report of `943741e` and the new one run side by side on the real H200 records, each
serialised as the report itself does.

- The old code reproduces the committed table: `LIST_RESULTS.md` byte-identical (SHA-256 `68d5b681…`),
  `list_results.json` equal except `created_utc`.
- JSON, walk over all leaves, old against new: 0 numbers or booleans changed, 0 leaves removed, key order and the
  order of runs, comparisons and status rows unchanged. 3 text leaves changed (`rulings/I11/status`, `gate1[1]/row`,
  `gate1[1]/reason`), plus `created_utc`, which changes at every issue. 58 leaves added: `b6_void` 15,
  `convergence_window` 32, `requested_guards/B2b/registry_rows` 8, `rulings/B6` 3. (My walk counts 4,119 and 4,177
  leaves, the author's 4,122 and 4,180; both differ by 58.) The numbers under `b6_void/control_vs_mlp` are copies of
  the B6a rows' own Δ against `mlp_std`.
- Table: no number of the old table is missing in the new one; 74 table rows in the same order with the same first
  two cells and the same number of columns; 70 of them byte-identical, the other four are the header of the
  comparison table and the three B6c rows, changed in the verdict cell only; the 13 headings are identical. 19 lines
  changed, 3 added (the definition, an empty line, the ruling B6).
- Function level: the only functions that differ are `collect`, `markdown` and the docstring of
  `rule_primary_comparison`; four functions are new.
- Second issue: `LIST_RESULTS.md` byte-identical, JSON identical. Registry: SHA-256 `e7b8c1f7…`, 191 rows, not
  touched (content, row count and modification time checked before and after every run).
- H200 test copy, smoke state of section 11: `--smoke report` twice, exit 0; the second table byte-identical to the
  first; against the table the old code had written there 0 numbers changed and none removed; registry and
  `list_decisions.json` byte-identical before and after. The void path ran there on rerun pairs.

The author's interpretations, judged:
- New JSON keys under "every number unchanged": accepted. The acceptance line protects what is on record; item 4 of
  A1 itself asks for new numbers.
- Seed rows "void", per-seed 1-SE lines "selected: void", numbers kept: accepted; this is what "marked void" means for
  rows that still have to show what was measured.
- A missing control gives "not available"; exactly ±2 counts as inside: accepted ("within ±2" is inclusive).
- The comparator sentence: its statement is right for the record (`B2a_s0_x2` +0.86 ± 1.12, `B2a_s1` +0.69 ± 0.84:
  no gain, so a persistence verdict has no object), and PLAN section 29 states the same. See remark C1 for the
  other branch of that sentence.
- `created_utc` changes at each issue: inherent.

### 12.4 Ruling on the failing unit test (PLAN section 23, item 13) - incident log

**Incident.** 28 Nov 2026, H200 test copy, the author's test run on the working tree: 30 passed, 1 skipped, 1 failed:
`test_batch1_runs_recognised_and_sources_verified_on_the_h200_records`, line 255, `FileNotFoundError: ...
runs/m2b_mlp/B1d_m11/scores/.../val_nll.npy: no such tagged array`. The author neither changed nor re-ran it.
Reproduced by me in my own slot on the same tree: 1 failed, 30 passed, 1 skipped, same line, same call path
(`requested_guard_runs` → `records` → `b1d_record` → `tagged` → `row_array` → `load_tagged`).

**Ruling: strictly a test-fixture matter. No production code and no tolerance is involved.** Evidence:
1. *Not caused by the diff under review.* The failing test and every function on that call path are textually
   identical at `943741e` and in the working tree (16 functions compared). The code of `943741e` fails in the same
   way on a tree that holds the tracked H200 records only (built in scratch from `git ls-files`: 1,165 files, among
   them no array and no model file).
2. *Onset.* Code and tests are identical from `3d50177` to `943741e`. The tracked registry has 185 rows without
   companion rows up to `d7994db` and 191 rows with the two companions from `fd1b40b` on. With the registry cut to its
   first 185 rows the same line passes without any array; at `3d50177` the whole file passed on the test copy (section
   11). Under I4 (beta), once a companion is registered, `b1d_record` must read the two B1d arrays to decide the run of
   record. The test line was written when no companion existed.
3. *Fixture, not product.* The test copy holds tracked files only; per-event arrays are not tracked. Where the arrays
   exist the same line passes with the old and with the new code (laptop). In the real output root every row has its
   array, and the job of `fd1b40b` went through this path and ended with exit status 0. A registered row whose array
   is absent is refused by design. No report path is at risk in the real root.
4. The other array-dependent lines of the same test are already guarded by the presence of the reference array.

**Permitted fix, exactly this and nothing else.** In `tests/test_run_m2b_list.py`, in that test, replace

```
        q = rep_.requested_guard_runs(rep_.all_specs())["B2b"]          # derived from the pairs of record
        assert q["runs"] == ["B2b_s0_x2", "B2b_s1"] and q["comparators"] == ["B2a_s0_x2", "B2a_s1"]
        if list((H200 / "refsets").glob("*/mlp_val_nll.npy")):        # per-event arrays: laptop repository only
            assert rep_.guard_candidates(rep_.all_specs()) == []        # the rule required no guard evaluation
```

by

```
        if list((H200 / "refsets").glob("*/mlp_val_nll.npy")):        # per-event arrays: laptop repository only
            q = rep_.requested_guard_runs(rep_.all_specs())["B2b"]      # derived from the pairs of record
            assert q["runs"] == ["B2b_s0_x2", "B2b_s1"] and q["comparators"] == ["B2a_s0_x2", "B2a_s1"]
            assert rep_.guard_candidates(rep_.all_specs()) == []        # the rule required no guard evaluation
```

No assertion, no expected value and no production file changes; the test file then has SHA-256
`56c904cf43151262…`. I ran the body of the test on the H200 test copy with this replacement applied in memory (the
file there was not changed): as committed it fails as above, with the guard it passes. After the fix the file is to be
re-run once on the test copy; expected 31 passed, 1 skipped. Any other outcome is a new incident.

What the guard gives up: on a copy without arrays the derivation of the requested runs on the real state is no longer
asserted. It stays covered by `test_user_requested_guards_record_and_derivation` (no arrays needed), by the job
record `guards_requested` in `list_decisions.json`, and by section 11.

### 12.5 Remarks, all (C)

- **C1.** The comparator sentence always ends "and carry no meaning". When a comparator has a negative Δ against
  `mlp_std`, or is missing, it reads "verdicts on comparators, not on candidates and carry no meaning"; "not on
  candidates" would be enough there. Not reachable on the record.
- **C2.** The JSON keeps the rule outputs of B6 (`primary/B6c/rung/counts` false, `one_se/statement`) and adds
  `b6_void`. Anyone reading the JSON instead of the table must read `b6_void` first.
- **C3.** The neutral note "between −3 and −5" still stands on the void seed row `B6c_s0 − B6a_s0`. Harmless beside
  "void"; it could be dropped for void rows.
- **C4.** With one control run missing and the other outside ±2, `rule_b6_void` says "not available", where "on either
  seed" would give void. Hypothetical on a closed record.
- **C5.** The heading "Rulings applied (REVIEW.md section 9.1 ...)" now also lists a ruling of Gate 1; the line
  itself names its source.
- **C6.** Routine test runs no longer execute the H200-records test anywhere with arrays present: on the laptop it
  needs CUDA, which is not used there any more, and the test copy has no arrays. Making it CPU-capable (machine tag
  from a stored row, as my scripts do) is a test change for another time.

### 12.6 The H200 job: what to read, expected outcome

Command and reading list as in STATUS section 11. Before: clean real clone at the commit of 12.1; no other campaign
job; do not touch the clone while it runs.

- Log: start lines with the commit and `'clean': True`, guard ACTIVE; `=== phase report` and no other phase; no
  `registered:` line and no GPU lock line; in the printed table the scoring check "43 finished fits ... 0.0e+00", the
  I11 text in the header, the requested-guards paragraph with the four rows, "void - ..." three times and "**void**"
  twice, "selected: void" twice, the definition line and "range in the window 7.05" / "16.29"; `=== finished:
  ['report']`; exit status 0; no `HARD STOP`.
- Outcome: `LIST_RESULTS.md` with SHA-256 `3aceee12790310f38c2a5f9595a5954cba500da78f581e0360873b68a690619f` (my
  reproduction gives the same file as the author's); `list_results.json` differing from the committed one in
  `created_utc`, the three text leaves and the 58 added leaves of 12.3, nothing removed; `registry.jsonl` still
  SHA-256 `e7b8c1f7…` with 191 rows; `list_decisions.json` unchanged.
- A different hash of `LIST_RESULTS.md`, a changed registry or any exit status other than 0: stop and report; do not
  commit the table.

### 12.7 For the user, not verified, integrity

- For the user: (1) one unit test failed on the H200 test copy; ruled test-only above, fix permitted, to be logged in
  the plan as an incident under section 23, item 13. (2) The re-issue replaces the table of record; the earlier table
  stays in git history at `fd1b40b`. (3) B6 now reads "void" through a rule written after the data, on the ruling of
  Gate 1, which the user accepted (PLAN section 32, D5: void, no rerun, no new design); the table names the ruling.
- Not verified: the job itself in the real clone; the real output folder of the H200.
- `results/registry.jsonl` `017edeba…81de`, `results/test_access.log` `effa9734…0c60` and `common.py` `ece3c67f…bb3`
  are unchanged. This section is the only change I made to the repository. No test array was opened; no recursive
  content search was run; `cache/`, `results/m0_parity/` and `shape-form-proton/` were not walked. No git command
  that writes. No GPU computation on the laptop. No job of mine is left on the H200.
