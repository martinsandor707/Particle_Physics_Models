# Gate 2-pilot: the one-seed PySR pilot (5 December 2026)

Operational gate of PLAN §7 on the pilot of 5 Dec 2026, before any further laptop time is spent on searches.
Reviewer: Fable. Judged: the evidence in `results/m3_sr/pilot_evidence/` (commit `f6b3149`), the git-ignored run
folders `results/m3_sr/P_pilot/{residual_k64_pair,trajectory_smoke}/seed0`, the target of record
`results/machines/h200-g1056-97b197a7/runs/m3_sr/targets/pilot_v1/` and the committed code (HEAD `38d7d01`; the PySR
files are identical to `166726f`, the commit the pilot ran from; the working tree was being edited and was not
used). **No search was started for this gate, no likelihood was computed, no equation was selected, ranked or
screened.** The losses below are the search's own loss on the target rows.

## 0. Verdict

**PASS WITH AMENDMENTS.** The machinery works on the real targets: the search accepts the operators, the gauge loss
and the multi-output layout; the kill and the resume lose only the chunk in flight; every member of the residual
front is reproduced, scanned and audited without a failure. One check failed by its letter (the loss recomputation
on the trajectory test, criterion 10): the fault is the checker's tolerance, not the members. Nothing found here
speaks against the three-seed searches. Before they are asked for, two things must be settled (section 5, A1 and
A2), and the user has six decisions to take (section 4).

**The pilot is not a result.** Its front lowers the search loss by 10 to 16 % of the null loss; the seed noise of
its teacher (`k64_pair`) is 10 to 12 % of the null loss. It shows neither structure beyond that noise nor its
absence.

## 1. What I verified myself, and what I only read

**Recomputed with my own code** (scratch scripts; Python `ast` and NumPy as evaluator; nothing of `sfm` imported; no
PySR, no Julia, no torch; laptop CPU, every process under a 4 GB cap):

1. The target of record from its files: hashes against `targets.json` and `DONE.json`, rows, slices, gauge, null
   loss, seed-null, n_eff, input ranges; the trajectory target's shapes and that every row is an exact cubic.
2. Every hall-of-fame snapshot of the residual seed: tier bests per chunk; for the 22 final members the loss, the
   complexity, the nesting scan (my own reading of PLAN §7), the float32 error on the target rows.
3. Julia's own exported predictions against my evaluation of the printed strings, row by row, for all 164 members.
4. The kill-and-resume record: time stamps, state hashes, the staircase of every snapshot against the one before.
5. The trajectory test: all 142 members in float64 and, for the polynomial ones, in exact rational arithmetic; the
   dropped members; the sub-cubic tiers after each chunk; what each simpler form costs in nat.
6. The memory and CPU series of the three search processes from the monitor logs.
7. The loss-recomputation rule and an alternative, on all 164 members; the committed gauge loss, statement by
   statement, on constants from 1e6 to 9e18.
8. The unit tests at HEAD (no Julia): 317 passed.

**Only read:** the translator's torch round trip and the audit's verdicts (from `residual_post_chunk003.json`,
`residual_audit_chunk003.json`, `trajectory_post_chunk001.json`); the `top -H` thread samples; the operator's
description of what was on disk at the kill. Not examined: PySR's pickled checkpoints.

## 2. Criteria

| # | Criterion (PLAN §7, §17.5, §17.8, §23 item 10; REVIEW §7, §8) | Measured | Result |
|---|---|---|---|
| 1 | target scaling: inputs | 7,668 rows. zt -0.39 to 4.42; rh 0.48 to 29.9, with 25.5 % of the weight above 5 and 9.0 % above 10; **x +0.021 to +0.987 only** | PASS WITH AMENDMENT: rh is the plan's own scale; the x range is the registered twelve slices and is changed by the user's decision S1 |
| 2 | gauge | twelve contiguous slices; largest weighted slice mean of y 5e-18; adding a constant to a member leaves its loss unchanged to 14 digits (C = 10 and C = 12) | PASS |
| 3 | weights, loss scale | weight sums 0.98 to 1.03 per slice; null loss 2.300093e-3 (mine, equal to the record); weighted rms of y 0.048 nat, largest \|y\| 0.469; seed-null / null 0.0996 | PASS |
| 4 | n_eff per momentum slice | 56.9 in the lowest slice (518 rows), 386 to 494 in the others; equal to the record | PASS (logged); the lowest slice is below 100 |
| 5 | training K | anchor 64, teacher 64, Fisher weights 64 | PASS |
| 6 | nesting constraints; constant exponent of `ppow` | residual: 0 of 22 members violate (my scan); the three `ppow` members have constant exponents. Trajectory: 4 of 142 members dropped, all of the form `ppow(c, x)` | PASS (ruling 2) |
| 7 | custom operators and gauge loss accepted | 4 + 2 chunks, no error entry; no warning, error or exception in either search log; Julia 1.13.4, SymbolicRegression.jl 2.7.2 | PASS |
| 8 | translator round trip (rule 1e-5) | torch against Julia: 2.2e-16 (residual), 8.9e-16 (trajectory), read. My NumPy against Julia: 2.2e-16 and 4.4e-15 | PASS |
| 9 | complexity equal to PySR's | my count: 22 of 22 and 142 of 142 | PASS |
| 10 | loss recomputation (rule: relative 1e-6) | residual: 6.8e-15 for 21 members, 2.8e-7 for the pure-gauge member. **Trajectory: 6 of 142 members exceed the rule (0.03 to 4.3); `sr_post.py` exited 1** | residual PASS; trajectory **FAIL by the letter**, the members are correct (ruling 1) |
| 11 | convergence per tier | best loss at C <= 12 / 20 / 30 after chunk 0: 2.0719e-3 / 1.9756e-3 / 1.9338e-3; after chunk 3: 2.0646e-3 / 1.9751e-3 / 1.9293e-3. Improvement over the three chunks 0.35 % / 0.02 % / 0.23 % (rule: under 1 %): plateau flag true | PASS; per-seed times in section 3 |
| 12 | thread use | 20 Julia threads at both starts; 21 OS threads at 63 to 66 % each; 14.6 and 14.3 cores busy on average (16.8 in the trajectory test); 4.8e4 evaluations per second | PASS (ruling 5) |
| 13 | kill-and-resume | SIGKILL 75.8 s into chunk 2. Restored state: 60 populations, 1,620 members, 30 hall-of-fame entries, both hashes equal to the end of chunk 1 and different from chunk 0; no fallback. The front written during the killed chunk (5 members newer than chunk 1) was salvaged as 22 guesses; no later front lies above an earlier one at any size | PASS |
| 14 | search process without torch | false in all six chunks | PASS |
| 15 | audit of the front | 21 members after the gauge duplicate is removed: 21 passed, 21 certified; largest certified half-swing 0.499 nat (limit 1). On the target rows the largest half-swing is 0.087 nat (mine) | PASS |
| 16 | float32 error bound after the gauge mechanism | certified bound at most 5.64e-5 nat; 13 of 21 members at or below 1e-5, the 8 members with C >= 21 above it (1.9e-5 to 5.6e-5). Measured on the target rows: at most 3.7e-8 nat for those eight, 2.6e-7 for any member with a real term | PASS as a logged quantity: the correction is evaluated in float64 only, which the refit code enforces |
| 17 | C2 verdict | by form: tanh(polynomial) with k = 1 to 5 certified at zero and at coefficients of size 10 (half-swing at most 1 + 1e-9) | PASS by form; the fitted verdict belongs to Gate 2a (the user has been told) |
| 18 | finite gradients of every operator at 0 | unit tests at HEAD, run for this gate: 317 passed, among them every total operator at exactly +0 and -0 and the cusp tests | PASS |
| 19 | multi-output acceptance | 13 outputs; y and weights (40, 13); guesses as 13 lists of one string; 13 halls of fame, 142 members | PASS |
| 20 | memory under the 4 GiB cap | peaks 2.61, 2.54 and 3.06 GiB; no kill by the cap | PASS for the pilot; no headroom figure for longer runs (ruling 4) |

Wall times: search 548.0 s until the kill, resume 442.6 s, trajectory test 128.6 s; the fit walls of the four
residual chunks sum to 905.2 s for a budget of 900 s.

## 3. Rulings and recommendations

### 1. The failed loss recomputation (U1): the checker's tolerance, not the members

- All six members are exact fits of a cubic target: their losses are 2.5e-33 to 9.4e-28. In exact rational
  arithmetic the same six strings give 3.5e-32 to 1.1e-27. Julia's value, NumPy's value and the exact value differ
  from each other by amounts of the size of the loss itself: all three are round-off. The other 136 members agree
  with the search to 1.4e-13.
- A relative tolerance has no meaning for a quantity at the round-off floor. For `zs` the floor is about
  (eps |y|)^2 = 4e-28, and the losses are 9e-28.
- **It will happen again in every trajectory search** (the cubic guess is exact and stays in the hall of fame), and
  it can happen in a residual search: the pure-gauge member of the pilot carries the constant 4.56e10, PySR's own
  loss for it is 1.8e-6 away from the exact null loss, and the check passed at 2.8e-7 only because NumPy rounds the
  same way.

Options (a tolerance: the user's decision):

| Option | Rule | Judgement |
|---|---|---|
| A | relative 1e-6 only (as now) | fails on every exact fit and, by chance, on drifted gauge constants |
| B | relative 1e-6 plus a fixed floor (for example 1e-20) | works, but the number is arbitrary and depends on the units of the row |
| **C** | **\|L_re - L\| <= 1e-6 L + 2 sqrt(L) t + t^2, with t = 32 eps sqrt(weighted mean of f^2 + y^2)** | **recommended.** t is the round-off of one evaluation (one unit per node, the largest tree has 30); the two extra terms are what such an error can do to a weighted sum of squares |
| D | exempt members below a loss threshold from the check | hides the members instead of checking them |

Tested on all 164 members of the pilot: A fails six, C fails none, for any factor from 1 to 32 in place of 32 (the
six differences are at most 2.4e-4 of the floor). For the 114 members that are neither exact fits nor the
pure-gauge constant, C is rule A: the tolerance grows by more than 4 % only for three near-exact members with
losses below 2e-14. For the pure-gauge member C allows 1.4 %, which is what a constant of 4.56e10 leaves of the
precision.

**Does it block?** Not the searches. It blocks reading them: under the campaign's rule a failed check is a stop.
For the trajectory searches the stop is certain, for Stage 1 it is possible. The rule should be decided and built
in before the three-seed searches are post-processed (A1).

### 2. `ppow(c, x)` on trajectory targets (PLAN §23 item 10)

- Four of 142 members have a variable exponent: `log_sig` C = 6 (`4.90 - ppow(0.71, x)`), `s_lam` C = 6 and C = 8,
  `s_2` C = 6. Each is an exponential in x, written with the cheaper operator: `ppow(c, x)` costs 4, `exp(k x)` costs
  5, and the search cannot be told that the exponent must be a constant, only that it has size 1.
- Rewritten as `exp(k x)` at one size more, three of the four would be dominated by the member already at that size.
  One would stay (`s_lam` at C = 7), at a cost of 2e-9 nat per event. On these targets the rule removes nothing
  that matters.
- Limitation: the targets are cubics, so an exponential has no standing here; the test cannot show whether a
  target with a real exponential law would lose its best member.

**Recommendation: adopt the rewriting for the trajectory searches.** `ppow(c, x)` with a constant base becomes
`exp(ln(1 + |c|) x)`, its size is counted again, and scan, front and audit run on the rewritten member. It is exact,
safe on the whole audit box, and loses nothing; dropping loses a legitimate member whenever nothing better sits one
size higher. For the residual searches the rule stays as it is (0 of 22 here). The user decides.

### 3. The trajectory searches as a search problem

Every row of the target is the anchor's own cubic or quadratic, and the export passes that polynomial as a guess.
The search therefore holds the exact answer from its first second (at C = 13 for the cubic rows, 9 for the
quadratic ones), and no member can be better. **The T step cannot find a law and cannot gain likelihood. It can
compress:** for each row, the simplest form that reproduces the fitted trajectory within a stated cost. The loss
converts to a cost per event: cost = 1/2 x nat factor x number of points x loss.

What the 2-minute test already shows (cost in 1e-4 nat per event; not a search of record):

| Row | Cost of a constant | First member within 0.1: size, constants | First member within 0.01: size, constants | Anchor: constants |
|---|---|---|---|---|
| `zs` | 6.06 | 3, 1 | 6, 2 | 4 |
| `log_w1` | 2.88 | 5, 2 | 7, 2 | 4 |
| `log_sig` | 2.95 | 5, 1 | 8, 2 | 4 |
| `s_sig` | 3.44 | 4, 1 | 6, 2 | 3 |
| `log_R` | 3.20 | 8, 2 | 10, 3 | 4 |
| `s_R` | 37.9 | 5, 2 | 5, 2 | 3 |
| `s_lam` | 0.52 | 3, 1 | 4, 1 | 3 |
| `logit_1` | 4.63 | 6, 2 | 8, 3 | 4 |
| `s_2` | 1.39 | 3, 1 | 5, 2 | 3 |
| `logit_sp` | 32.9 | 5, 2 | 7, 1 | 4 |
| `log_sp_sr` | 0.24 | 5, 1 | 8, 3 | 3 |
| `logit_tr` | 34.3 | 6, 2 | 10, 3 | 4 |
| `logit_th` | 2.46 | 8, 3 | 12, 4 | 4 |
| total constants | | 21 | 30 | 47 |

- The tiers that matter were converged within the first minute: the best loss at C <= 6 is the same after 60 s and
  after 95 s in all 13 outputs, and at C <= 12 it changed only below 3e-5 (same units).
- The cost is the second-order index of the row table, each row alone (REVIEW B5); whether a compressed set holds
  is decided by the joint refit on the machine of record.

**Recommendation.** Keep the registered setup (one multi-output search per seed, size 18, three seeds) at the lower
end, **10 minutes per seed**; the time is ten times what the informative part needs, and 30 minutes of laptop time
is cheap. Two things for the user: (a) **state before the searches what the step reports**: per row, over the
three seeds' fronts after scan and audit, the member with the fewest constants (then the smallest size) whose cost
is at most 0.01, and the same at 0.1 as a second column; rows without such a member keep their polynomial; (b)
whether to cut the step to 5 minutes per seed, which is below the plan's range. If the aim were discovery rather
than compression, the target could not be the cubic itself; that would be a new target and a new decision.

### 4. Memory under the 4 GiB cap

Measured (cgroup of each scope, samples every 20 s):

| Process | First chunk | After the first chunk boundary | Later | Peak |
|---|---|---|---|---|
| A, residual | 2.0 to 2.15 GiB, flat after the start | 2.36 to 2.43 (+0.3) | third chunk, 75 s: 2.40 to 2.44 (+0.03), one sample at 2.59 | 2.61 |
| B, resume | 2.15 to 2.23, flat | 2.41 to 2.49 (+0.3) | | 2.54 |
| T, 13 outputs | 2.45 to 2.57 | 2.87 to 2.98 (+0.4), rising at the end | | 3.06 |

- The memory is flat inside a chunk and steps up at a chunk boundary. The residual search (7,668 rows, one output)
  holds about 2.1 GiB in its first chunk, the trajectory test (40 rows, thirteen outputs) about 2.5 GiB: most of
  it is Julia and compiled code, not data.
- **Expected for a 30-minute residual seed** (six chunks of 5 minutes, one process): 2.6 to 2.9 GiB if the later
  steps stay as small as the one that was seen, 3.6 GiB if every boundary added 0.3. Fourteen slices add 19 % of
  rows, which is megabytes. **For a 10-minute trajectory seed** (two chunks of 5 minutes): about 3.0 to 3.2 GiB if
  the growth belongs to the boundary, unknown if it belongs to time. Neither was measured.
- **Run one seed per process** (`sr_run.py <spec> --seeds k`, each in its own scope). The runner otherwise runs all
  seeds in one Julia, and nothing is known about memory across seeds. A fresh process starts at the base again.
- **Measure first:** the first seed of each kind with the 20-second monitor, read at every chunk boundary. Stop
  rule, stated in advance: above 3.6 GiB at a boundary, set the runner's STOP file (it ends after the chunk,
  resumable) and report. If the cap kills a process, do not raise the cap; the seed is resumable and the number
  goes to the user, as in permission P1.
- **If the cap is too low for the trajectory search,** in this order: one chunk per seed (no boundary inside a
  seed); a heap-size hint for Julia (`PYTHON_JULIACALL_HEAP_SIZE_HINT`; the installed juliacall 0.9.36 has the
  option; not tried in the pilot); the outputs split over two or three processes per seed (needs a small change of
  export or runner); a higher cap for this search only, which is the user's decision. One output per process would
  mean 39 starts and about 20 minutes of compilation.

### 5. Thread count

- With 20 threads each worker was busy 63 to 66 % of the time and 14.3 to 14.6 cores were in use, on a machine with
  24 logical CPUs and the user at work.
- Sixteen would not be as fast. Two estimates, neither a measurement: the smoke tests' factor of 1.86 from 8 to 20
  threads gives 87 % of the 20-thread rate at 16; the busy share per worker gives about 80 %.
- Speed is not what limits these searches: the tier bests moved by less than 0.4 % after the first 3.75 minutes,
  and a Stage-1 seed is eight times as long.

**Recommendation: 16 threads for the three-seed searches**, with `populations = 60` written into the spec so that
the search is the one the pilot tested (the default is three per thread and would become 48). It leaves eight
logical CPUs to the user for some three hours. If the user prefers 20, nothing speaks against it. The first seed's
evaluation rate gives the real cost.

### 6. U2 to U6, and what the permission request must state

- **U2, the gauge constant 4.56e10: nothing to fix in the search.** I ran the committed loss, statement by
  statement, on constants up to 9e18. My loop returns the pilot's value for that member to all digits. Up to about
  1e10 the loss of a pure constant scatters around the null loss by at most 2e-6 (relative); beyond 1e11 it rises,
  by 2e-4 at 1e11, 1.5 % at 1e12, a factor 2.6 at 1e13. A real member plus a constant behaves the same. A large
  constant can therefore gain a member at most about 3e-6 of its loss and cannot empty the front. The constant did
  not drift further either: it has the same 17 digits in all five snapshots. What it does need is ruling 1, and
  the float32 pass of `sr_post.py` should run after the gauge terms are stripped (its 152 for this member means
  nothing).
- **U3, memory:** ruling 4. It belongs in the permission request.
- **U4, evidence index:** confirmed in the committed `sr_pilot.py`: it reads `operators`, `loss` and `threads` at the
  top of `spec_snapshot.json`, where the runner stores `identity.operators`, `identity.loss` and `threads_at_start`;
  and it lists the `ppow` removals of one seed directory only. To fix before the Stage-1 evidence is collected.
- **U5 (PILOT.md U7), fast plateau:** no fix. It fixes the per-seed time at the lower end. It says nothing about
  what other seeds or a cleaner teacher find; the plan's extension rule stays.
- **U6, thread efficiency:** no fix; ruling 5.
- PILOT.md U5 (the runner's estimate of the lost time, 70.4 s against 75.8 s): cosmetic.

**Settings recommended for the three-seed searches**

| Search | Target | Seeds x time | Chunks | Size | Starts |
|---|---|---|---|---|---|
| T, trajectories | target (i) of the Stage-1 export, 13 outputs | 3 x 10 min | 2 x 5 min | 18 | 3 |
| S1, residual | target (iii) on `k64_ens5`, fourteen slices | 3 x 30 min | 6 x 5 min | 30 | 3 |
| C3, seed-null | the same rows with the seed-null | 3 x 30 min, or 1 x 30 min (user) | 6 x 5 min | 30 | 3 or 1 |

Stage-1 vocabulary, seeds 0, 1, 2, one process per seed, 16 threads with 60 populations, every process in a scope
with `MemoryMax=4G` and no swap, the 20-second monitor, post-processing under the same cap with 4 threads.
**Laptop time: 3.5 hours of search in 9 starts with C3 at three seeds, 2.5 hours in 7 starts with C3 at one**, plus
about half a minute of compilation per start. Stage 2 (another 3 x 30 minutes) comes after Gate 2a and is not
part of this request.

**The permission request must state:** the number of starts (and that a resume after a kill by the cap is a
further start, made only after the measured memory has gone to the user); the thread count; the time per search
and in total; the cap and the expected memory with what was and was not measured; the stop rule at 3.6 GiB; the
order (the first seed of each kind is the measurement); and that the trajectory step is a compression step.

## 4. For the user to decide

1. **The loss-check rule** (ruling 1): option C recommended.
2. **`ppow(c, x)` in trajectory searches** (ruling 2): rewrite as `exp` recommended.
3. **The trajectory step** (ruling 3): what it reports (costs of 0.01 and 0.1 recommended) and whether it keeps
   10 minutes per seed.
4. **Threads** (ruling 5): 16 recommended, 20 possible.
5. **C3:** three seeds or one. The staged budget of PLAN §7 has no line for it, and with three seeds Stage 1, C3
   and Stage 2 together take 4.5 hours against the plan's "3 to 4". One seed is enough to measure what the search
   takes out of pure noise once the three Stage-1 seeds are seen to agree; three if they do not.
6. **Memory** (ruling 4): the cap stays at 4 GiB; the order of fallbacks for the trajectory search.

And the permission itself.

## 5. Findings

**(A) To settle before the three-seed searches are asked for**

- **A1.** The loss-recomputation rule (ruling 1): the user's decision, then the change in `sr_post.py` with a test
  on an exact-fit member and on a member with a large gauge constant. Without it the trajectory post-processing
  exits 1 again.
- **A2.** The memory plan of ruling 4 in the commands and in the permission request: one seed per process, the
  monitor, the stop rule.

**(B) To fix with the same change, before the Stage-1 evidence is collected**

- **B1.** The evidence index (U4): the three keys, and the `ppow` removals of every seed directory.
- **B2.** The spec writer: `populations = 60` explicit; chunks of 5 minutes; one spec per search of the table above.
- **B3.** If the user adopts ruling 2: the rewriting in `sr_post.py`, before the scan.
- **B4.** The float32 pass of `sr_post.py` after the gauge terms are stripped.
- **B5.** The trajectory report of ruling 3 as a defined output of the post-processing, not a reading by eye.

**(C) Remarks**

- The pure-gauge member sits 1.8e-6 below the exact null loss: the search did pick the luckiest rounding in its
  decade (my 200 constants between 1e10 and 9e10 reach -1.77e-6 at best). Harmless, and bounded as ruling 6 says.
- The certified half-swing of the C = 7 member is 0.499 nat where its true value is 0.032: the bound stops refining
  once it is below the limit. Correct for a pass, but not a measurement of size.
- The trajectory search keeps 31 threads active at under 50 % each: with 40 rows the work is overhead. More threads
  buy nothing there.
- The slice variable enters the residual front at C = 13 and is in every larger member, mostly as a difference
  with zt inside `linv` or `l1p`; the target constrains x between +0.02 and +0.99 only. The fourteen slices of S1
  are what makes the x-dependence of a Stage-1 member mean something.
- PLAN §41 gives the start as "about 14:35 CET"; the search started at 14:23:55 CET.

## 6. Not verified

- Memory and time of a 30-minute seed, of several seeds, of a multi-output search beyond two minutes; 16 threads.
- Kill paths other than SIGKILL in mid-chunk; the multi-output resume. The synthetic smoke tests of PLAN §17.8
  covered them.
- Anything about likelihood: no refit exists. The plateau rule's second part, the fitted C2 verdict and whether any
  member improves on the anchor belong to Gate 2a on the machine of record.
- The Stage-1 target (fourteen slices, `k64_ens5`, the finer trajectory grid) does not exist yet; this gate judged
  the pilot's target.

## 7. Integrity

Written: this file, and scratch files outside the repository. No git command that writes. No search, no Julia, no
GPU. No test-derived file and no raw table was opened. No recursive content search: tracked text with `git show`
and `git grep`, the evidence and run folders by named file. The run folders hold local paths; nothing with a path
is quoted from them.
