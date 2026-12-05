# PySR one-seed pilot (P1) on the laptop: evidence for Gate 2-pilot (5 Dec 2026)

Run under the user's permission P1 of 5 Dec 2026 (PLAN §41): one search on target (iii) with one deliberate kill
and resume, one 2-minute multi-output test search on target (i). Nothing else was started: two search starts and one
resume, no rerun. Commands of `src/sfm/sr/STATUS.md` §17.7 with the amendments B8/B9 of `results/m3_sr/REVIEW.md`:
every step in its own systemd scope with `MemoryMax=4G`, `MemorySwapMax=0`; `CUDA_VISIBLE_DEVICES=""` everywhere; the
non-search steps with 4 threads (`OMP/MKL/OPENBLAS_NUM_THREADS=4`); memory polled every 2 s (logged every 20 s) while
each scope existed. **No likelihood was computed. No equation was selected, ranked or screened.** The halls of fame
below are as the search wrote them. Nothing here is a result of record. It shows only that the machinery works on
the real targets.

- Inputs: export `pilot_v1` of the machine of record (`results/machines/h200-g1056-97b197a7/runs/m3_sr/targets/pilot_v1`,
  anchor `m2a_dist/A11k_s0@e0b97597155a`, teacher `k64_pair`). `make-spec` verified `DONE.json` and every file hash.
- Code: the PySR files are identical to commit `166726f` / `cbe4c94`. The branch head moved during the run
  (`8c60eff`, `1d6ec63`, θ-track and plan files only). `git diff 166726f HEAD` over `src/sfm/sr`, `scripts/sr_*.py` and
  `tests/test_sr_*.py` is empty.
- Machine: laptop, i7-14650HX (8 P-cores with HT plus 8 E-cores: 24 logical CPUs, 16 physical), 31 GB. The user was
  working on it at the same time. Julia 1.13.4, SymbolicRegression.jl 2.7.2.
- Specs (written by `make-spec`, not edited): `configs/m3_sr/pilot_residual.toml` (target (iii)
  `residual_k64_pair`, Stage-1 vocabulary, gauge loss, maxsize 30, seed 0, 20 threads, 60 populations, 900 s in
  chunks of 225 s) and `configs/m3_sr/pilot_trajectory_smoke.toml` (13 outputs, wl2, maxsize 18, 20 threads, 120 s in
  chunks of 60 s). `--status` before the start: both "not started". Resolved settings: `console_step0_resolved_spec.out`.
- Run folder (git-ignored, absolute paths inside): `results/m3_sr/P_pilot/{residual_k64_pair,trajectory_smoke}/seed0`.
  This folder holds a scrubbed copy of what Gate 2-pilot reads, with `<repo>`, `<home>`, `<scratch>`, `<tmp>` and
  `<user>` in place of local paths and the login name.
- Files here: `residual_*` and `trajectory_*` (copies of the seed directories' `progress.json`, `events.jsonl`,
  `DONE.json`, `spec_snapshot.json`, `post/*.json`, and the final halls of fame as text); `monitor_sr-pilot-{a,b,t}.txt`
  (memory and thread logs); `operator_*.txt` (time stamps, the kill, the state on disk around it; step 0 and step 5
  logs); `console_*` (what each command printed). The monitor and operator logs are named `.txt` because the
  repository ignores `*.log`. The PySR run folder `pysr/` (pickled checkpoint), `predictions/`, `hof_snapshots/` and
  `search.log` stay in the git-ignored run folder only.

## Timeline and wall times (UTC)

| Step | Unit | Start - end | Wall | Exit |
|---|---|---|---|---|
| 0 make-spec residual / trajectory | `sr-pilot-spec-r`, `-t` | 13:20:31 | 0.36 s / 0.38 s | 0 / 0 |
| 1 search A (residual), killed on purpose | `sr-pilot-a` | 13:23:55.6 - 13:33:03.6 | 548.0 s | 137 (SIGKILL) |
| 3 resume (same command) | `sr-pilot-b` | 13:33:14 - 13:40:37.5 | 442.6 s | 0 |
| 4 search T (trajectory, 2 min) | `sr-pilot-t` | 13:40:43.5 - 13:42:52.1 | 128.6 s | 0 |
| 5 `sr_post.py --float32` residual / trajectory | `sr-pilot-post-*` | 13:43:16.8 - 13:43:21.0 | under 2.1 s each | 0 / **1** (see U1) |
| 5 `sr_pilot.py audit`, `evidence`, `sr_run.py --status` | `sr-pilot-post-*` | 13:43:44.6 - 13:43:50.8 | under 2.1 s each | 0 / 0 / 0 |

Wall time of all search processes: 1,119 s (18.7 min). The permission estimated about 22 min.

Per chunk (`residual_progress.json -> history`):

| Chunk | Process | Timeout | `fit_wall_s` (overhead) | Julia eval rate, mean of the 5-s prints |
|---|---|---|---|---|
| 0 | A | 225 s | 238.4 s (13.4 s, first compilation) | 4.96e4 /s |
| 1 | A | 225 s | 229.5 s (4.5 s) | 4.96e4 /s |
| 2 (killed) | A | 225 s | killed 75.8 s in | 4.84e4 /s |
| 2 | B | 225 s | 252.8 s (27.8 s: compilation after `from_file`, plus 22 salvaged guesses) | 4.65e4 /s |
| 3 | B | 179.3 s (remaining budget) | 184.5 s (5.2 s) | 4.44e4 /s |

`elapsed_search_s` = 905.2 s of 900 s. This counts the fit walls, overheads included. It does not count the 75.8 s
lost in the killed chunk. Julia import took 3.1 s (A) and 2.9 s (B). Trajectory: chunk 0 85.4 s (60 s plus 25.4 s
overhead), chunk 1 38.8 s (34.6 s plus 4.2 s); `elapsed_search_s` 124.2 s.

## Peak memory of each search (cap 4 GiB = 4,294,967,296 B, no swap)

Read from the scope's cgroup (`memory.peak`, the same value as `systemctl --user show -p MemoryPeak`) while the
scope existed (`monitor_sr-pilot-*.txt`).

| Search | Peak (cgroup, includes page cache) | Largest RSS of the search process (20-s samples) | OOM kills |
|---|---|---|---|
| A (residual, chunks 0-1 and 75 s of chunk 2) | **2,802,610,176 B = 2.61 GiB** (65 % of the cap) | 2.50 GiB | 0 |
| B (resume, chunks 2-3) | **2,728,837,120 B = 2.54 GiB** (64 %) | 2.28 GiB | 0 |
| T (trajectory, 13 outputs, 2 chunks) | **3,289,243,648 B = 3.06 GiB** (77 %) | 3.05 GiB | 0 |

Memory steps up at every chunk boundary, by roughly 0.1 to 0.3 GB each time (end-of-chunk export and the next warm
start). Within a chunk it stays flat. T was still rising when it ended (3.0 GiB current at 124 s). The post-processing
steps finish in under 2 s, faster than the 2-s poll, so their peak was not resolved. Their first samples are about
20 MB.

## Gate 2-pilot items (STATUS §17.7 evidence table)

| Item | Measured | Where |
|---|---|---|
| Target scaling | 7,668 rows, 12 slices. zt from -0.393 to 4.424, rh from 0.476 to 29.92, **x from +0.021 to +0.987 only**. Weighted rms of y 0.048 nat (0.039 to 0.069 per slice). Largest \|y\| 0.469 nat. Null loss 2.300e-3. Seed-null loss 2.29e-4, seed-null / null 0.0996 | `T/targets.json -> residual.summary`, `residual.meta`; `residual_gate2_pilot_evidence.json -> target_scaling` |
| Gauge | y has a Horvitz-Thompson-weighted mean of zero per slice; slices are contiguous (`save_target` refuses anything else); the loss is the within-slice weighted variance. Loss recomputed in NumPy from the 17-digit strings against PySR's: max rel. diff **2.7e-7**, from the C = 1 member. All others are 6.6e-15 or less (rule 1e-6). 2 members carry gauge terms (C = 1: bare constant 4.56e10; C = 12: + 6.21). 1 gauge duplicate (C = 12 equals C = 10 plus a constant), so the front after de-duplication has 21 members | `residual_post_chunk003.json -> summary` |
| Weights and n_eff per slice | table below (omega^0.5, with the omega^1 value). Slice 0: n_eff 57 (below 100, noted by `make-spec`) | `T/targets.json -> residual.n_eff` |
| Training K | anchor `k_train` 64; teacher `k64_pair` `k_train` 64, `k_effective` 64, `teacher_k_matches_anchor` true; `trajectory.K_fisher` 64 | `T/targets.json`; `residual_gate2_pilot_evidence.json -> teacher_and_anchor_K` |
| Nesting constraints / `ppow` | residual: **0 of 22** members violate. The three `ppow` members (C = 6, 8, 9) all have a constant exponent. Trajectory: **4 of 142** members dropped, each with "ppow: exponent is not a constant" (`ppow(c, x)` forms in log_sig, s_lam (2), s_2) | `residual_post_chunk003.json -> summary.violating`; `trajectory_post_chunk001.json` |
| Custom operators and gauge loss accepted | 4 chunks, `errors` []. The snapshot holds the Stage-1 operators (`ppow`, `softplus`, `l1p`, `sqa`, `linv`, ...) and `sfm_gauge_loss`. `search.log` contains no warning, error, exception or "Recreating population" line | `residual_progress.json`, `residual_spec_snapshot.json -> identity` (the evidence index shows `null` here, see U4) |
| Translator round trip (rule 1e-5) and complexity | max \|torch - Julia\| **2.2e-16** (float64), all 22 passed; complexity equals PySR's for all. Float32 torch pass (information): at most 3.8e-7, except the C = 1 member (151.8 absolute, from the drifted constant 4.56e10). Trajectory: at most 8.9e-16, complexity ok in all 13 outputs | `residual_post_chunk003.json -> summary`; `trajectory_post_chunk001.json` |
| Convergence per tier (12 / 20 / 30) | best loss after chunks 0, 1, 2, 3: C<=12 2.0719e-3, 2.0719e-3, 2.0719e-3, 2.0646e-3. C<=20 1.9756e-3, 1.9751e-3, 1.9751e-3, 1.9751e-3. C<=30 1.9338e-3, 1.9298e-3, 1.9294e-3, 1.9293e-3. **Plateau flag true** (loss part; one evaluation, chunk 0 to chunk 3: 0.35 %, 0.023 %, 0.23 % improvement, rule < 1 %). The same after the scan and gauge de-duplication. Validation-NLL part: n/a | `residual_progress.json -> history, plateau`; `residual_plateau_gauge.json` |
| Thread use | `julia.nthreads` 20 (+1 interactive, 11 GC threads) at both starts; `threads_history` 20, 20. The search process has 91 OS threads. `top -H` (3-s windows at 91 s and 301 s of A and B): **21 threads at 50 % CPU or more** (the 20 workers and the main thread), each about 63 %, 1,419 to 1,487 % CPU in total; the GC threads about 16 % each. cgroup CPU: mean **14.6 cores (A), 14.1 (B), 16.2 (T)**, peak 17.8. Eval rate 4.4e4 to 5.0e4 /s (residual), 2.2e6 to 2.5e6 /s (trajectory, 40 rows) | `residual_progress.json -> julia, threads_history`; `monitor_sr-pilot-*.txt` |
| Kill-and-resume | `chunks_completed` = 2 detected at 13:31:48.5 (chunk 2 in flight since 13:31:47.753). SIGKILL to the scope at 13:33:03.555: 75.0 s after detection, **75.8 s into chunk 2**. State on disk after the kill: `progress.json` "running", `chunks_completed` 2, `in_flight` chunk 2; `pysr/checkpoint.pkl` written at 13:31:47.688 (end of chunk 1, before chunk 2 began); `pysr/hall_of_fame.csv` at 13:32:58.2 (the in-flight front). Resume: **`aborted_chunks` = [chunk 2]** (estimated lost 70.4 s, from the CSV time stamp; actually 75.8 s); orphan front snapshotted (`hof_snapshots/aborted002_*`), 22 guesses salvaged; restore `from_file` in 0.13 s after chunk 1, **`same_as_chunk_end` = true** (60 populations, 1,620 members, 30 hall-of-fame entries, hashes equal); **`fallback_used` = false**; chunks 2 and 3 ran to DONE; the front was never worse than the previous chunk's | `residual_progress.json -> aborted_chunks, restores`; `residual_events.jsonl`; `operator_A_events.txt`, `operator_B_events.txt` |
| Search process torch-free | `torch_in_process` false in all 4 residual and 2 trajectory chunks | `*_progress.json -> history` |
| Audit of the front | 21 members after scan and de-duplication: **21 passed, 21 certified**. Domain safe. Magnitude certified, largest H_upper 0.499 nat (limit 1). Raw limit (16 nat) certified. Stripped gauge terms in 2 members | `residual_audit_chunk003.json -> members, summary` |
| Float32 error bound | **largest 5.64e-5 nat** (C = 21). 13 of 21 members float32-safe (bound at most 1e-5 nat); all 8 members with C >= 21 exceed it (1.9e-5 to 5.6e-5 nat). Float64 bounds at most 2.4e-9 nat | `residual_audit_chunk003.json -> members[*].rounding_bound_float32_nat`, `summary` |
| C2 verdict (by form) | tanh(tensor polynomial) for k = 1 to 5 (the k of the front): passed and certified at zero coefficients and at coefficients of size 10 (H_upper at most 1 + 9.4e-10, inside the 1e-6 nat rounding tolerance). The fitted verdict comes with the refit on the machine of record | `residual_audit_chunk003.json -> c2_by_form` |
| Finite gradients at 0 | **not run in this session.** The test run of record is the one of commit `166726f` (PySR selection, 317 passed; PLAN §40). The PySR code is unchanged since then | `tests/test_sr_operators.py`, `tests/test_sr_refit.py` |
| Multi-output acceptance | `nout` 13, X (40, 1), y and weights **(40, 13)**, guesses **list[list[str]]** (13 Horner cubics from the export), **13 halls of fame** (`pysr/hall_of_fame_output1..13.csv`), 142 members; scan, round trip and complexity per output as above; 4 `ppow(c, x)` members dropped. Loss recomputation: 6 members fail the relative rule, see U1 | `trajectory_progress.json`; `trajectory_post_chunk001.json`; `trajectory_hall_of_fame.txt` |
| Peak memory and wall time | see the two sections above | `monitor_sr-pilot-*.txt`, `operator_*_events.txt`, `*_progress.json` |

n_eff per slice (`T/targets.json`):

| Slice | p / GeV | x | rows | n_eff (omega^0.5) | n_eff (omega^1) | null loss | rms y | max \|y\| | seed-null / null |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.902 | +0.021 | 518 | **56.9** | 56.9 | 3.49e-3 | 0.059 | 0.238 | 0.128 |
| 1 | 2.548 | +0.364 | 650 | 386.0 | 399.0 | 4.79e-3 | 0.069 | 0.404 | 0.086 |
| 2 | 4.206 | +0.522 | 650 | 449.2 | 512.7 | 2.83e-3 | 0.053 | 0.371 | 0.105 |
| 3 | 5.871 | +0.625 | 650 | 451.9 | 529.7 | 1.51e-3 | 0.039 | 0.248 | 0.143 |
| 4 | 7.527 | +0.702 | 650 | 461.8 | 543.2 | 1.54e-3 | 0.039 | 0.310 | 0.110 |
| 5 | 9.183 | +0.763 | 650 | 472.3 | 556.6 | 1.55e-3 | 0.039 | 0.469 | 0.093 |
| 6 | 10.857 | +0.814 | 650 | 472.9 | 564.5 | 1.84e-3 | 0.043 | 0.238 | 0.079 |
| 7 | 12.523 | +0.858 | 650 | 472.3 | 574.4 | 1.88e-3 | 0.043 | 0.347 | 0.090 |
| 8 | 14.187 | +0.896 | 650 | 476.0 | 580.6 | 1.93e-3 | 0.044 | 0.306 | 0.086 |
| 9 | 15.841 | +0.929 | 650 | 482.4 | 583.5 | 1.98e-3 | 0.045 | 0.288 | 0.088 |
| 10 | 17.512 | +0.960 | 650 | 483.7 | 591.0 | 2.06e-3 | 0.045 | 0.310 | 0.095 |
| 11 | 19.164 | +0.987 | 650 | 494.3 | 599.2 | 2.22e-3 | 0.047 | 0.356 | 0.095 |

## Final front of the residual search (as written, `residual_hall_of_fame.txt`)

22 members, C = 1 to 30, loss from 2.3001e-3 (C = 1) to 1.9293e-3 (C = 30). C = 1 is a pure gauge constant. The slice
variable x first appears at C = 13 (`linv(x - zt) * l1p(...)`). The full list with 17-digit constants is in the text
file.

## Unexpected, or worth a look

- **U1. `sr_post.py` exited with status 1 on the trajectory test.** The loss recomputation failed for 6 of 142
  members: output zs at C = 13 and 14, log_sig C = 14, s_sig C = 11, s_2 C = 13, log_sp_sr C = 14. Every one of them
  has a loss of **9.4e-28 or less**, at the float64 round-off floor (relative differences 0.03 to 4.3). The check uses
  a relative tolerance of 1e-6 and no absolute floor. The trajectory rows are the anchor's cubics in x, so the
  export's Horner-cubic guesses are exact and the search keeps them. Round trip, complexity and scan passed in every
  output. Neither the script nor its rule was changed, and the step was not repeated. The audit and evidence steps
  (residual seed only) do not depend on it and were run afterwards.
- **U2. The gauge constant drifted to 4.56e10** in the C = 1 member (the smoke test saw 188). Under the gauge loss it
  is harmless: the audit strips it, so H = 0. But the member's float32 round trip is off by 152 (absolute), its CSV
  loss is 1.8e-6 (relative) away from the null loss, and its NumPy recomputation differs from PySR's by 2.7e-7,
  closest to the 1e-6 rule. Anything that evaluates raw members (before `drop_gauge_terms`) in float32 would be wrong.
- **U3. Memory headroom.** The 13-output test reached 3.06 GiB (77 % of the cap) in 2 minutes and was still rising
  at chunk boundaries. Longer multi-output searches, or several seeds in one process (the runner runs seeds one after
  another in one Julia), were not measured and may reach the cap.
- **U4. Evidence index (`sr_pilot.py evidence`).** It shows `custom_operators_and_loss_accepted.operators = null`,
  `loss_keys = []` and `thread_use.threads_requested = null`. It reads `spec_snapshot.json -> operators / loss /
  threads`, but the runner stores these under `identity.operators`, `identity.loss` and `threads_at_start` (20). The
  information is present. The index's `ppow_members_removed` covers only the residual seed (0); the 4 trajectory
  removals are in `trajectory_post_chunk001.json`. Not fixed (no code change in this run).
- **U5. Lost-time estimate.** The runner's `lost_s_estimate` (70.4 s) comes from the in-flight CSV's last write. The
  kill came 75.8 s into the chunk.
- **U6. Thread efficiency.** Each of the 20 workers was about 63 % busy (about 14.6 cores in total on 16 physical
  cores, with the user's own work running alongside). Not diagnosed.
- **U7. Fast plateau.** The tier bests hardly moved after chunk 0 (C<=20 is unchanged from chunk 1 on). The plateau
  flag is true at its first possible evaluation. By STATUS §17.5 item 2 this does not raise the S1 per-seed time.
  It says nothing about whether longer or other seeds find more.
- PLAN §41 records the start as "about 14:35 CET". The search started at 14:23:55 CET.

## What the pilot did not show

- No likelihood, no refit, no validation NLL: the plateau rule's second part, the fitted C2 verdict, and whether any
  member improves on the anchor are all open (Gate 2a, machine of record).
- One seed, 15 minutes, chunks of 3.75 minutes (S1 uses 5 minutes and several seeds): no seed variance, no
  extension rule (it needs two or more seeds), no memory or time figures for a 30 to 45 minute seed or for several
  seeds in one process.
- The trajectory test reproduced exact polynomial targets from exact guesses. It shows acceptance mechanics only
  (shapes, guesses, one hall of fame per output, `ppow(c, x)` removal), not discovery. It ran 2 chunks, so it gives
  no plateau and no kill-and-resume for multi-output.
- One kill path only (SIGKILL mid-chunk). SIGINT, SIGTERM, the STOP file and the checkpoint fallback were not run
  here; the synthetic smoke tests covered them.
- The finite-gradient tests were not run in this session.
- Thread scaling (20 against fewer threads) was not measured here.
- Target coverage: x below +0.02 (momenta below about 0.9 GeV) is not in the registered target. Slice 0 has
  n_eff 57. The pilot used the registered twelve slices.
