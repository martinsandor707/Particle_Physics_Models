# K = 64 teacher runs (PLAN.md section 35, item 1) - teacher-only

**These numbers decide nothing. The runs are teacher-only** (class `teacher_only`, PLAN.md section 35, item 1): K = 64 continuations of the five fine-tuned networks `s2_seed11` ... `s2_seed15` with the registered recipe of `B2b`, made only to serve as the teacher `k64_ens5` of the PySR residual target (iii). They decide no registered Track B rule, never enter Track B promotion or finalist selection, never enter the multiple-testing or winner's-curse accounting, and never appear in `LOCK.json` as Track B competitors. The deltas against `mlp_std` and against `B2b_s0_x2` are printed for information only.

Stage `m3_teacher`, class `teacher_only`, machine `h200-g1056-97b197a7`, stream `g1056-s12345-b128-iid-val731a1997@h200-g1056-97b197a7`. Validation only; 1e-4 nat per event, paired, ± SE over the validation events. Not gated.

Recipe: `B2b_s0` as registered (`shape-form-martin/configs/m2b/list_recipes.json`, recipe af5d37fb9a620a16; its rerun `B2b_s0_x2` 6f5d7429b8701e1f) with only the start changed to the member's fitted checkpoint (factory `from_run`, verified by SHA-256 before loading); the ten teacher recipes and the five start hashes are pinned in `shape-form-martin/configs/m3_teacher/teacher_recipes.json`. Fields that differ from `B2b_s0`: name, rung, cls, factory, kwargs, seed, ema_row, comparator, notes. Fit: 6000 steps (12000 for a rerun), cosine 0.001 -> 0.0001, batch 256, K_train 64 (iid, dedicated fold generator), K_val 64 every 250 steps on the main and the EMA stream (decay 0.999), checkpoints every 250 steps, selection last, clip 5, smooth 0, weight decay 0, deterministic training False (as for B2b; validation always deterministic).

## Members: the five K = 64 continuations

| run | start | start file SHA-256 | = pinned | seed | steps | move over the last 1,000 steps (range in the window) | converged | val mean | Δ vs mlp_std | Δ vs B2b_s0_x2 |
|---|---|---|---|---|---|---|---|---|---|---|
| T64_seed11 | `repo:m2b_mlp/s2_seed11` | `0a1c0f02c39349aa…` | yes | 11 | 6000 | 0.24 over 1000 steps (0.45) | yes | 18.117757 | -3.26 ± 1.87 | +0.24 ± 1.96 |
| T64_seed12 | `repo:m2b_mlp/s2_seed12` | `165123ad4ed76680…` | yes | 12 | 6000 | 0.17 over 1000 steps (2.23) | yes | 18.117880 | -2.03 ± 2.12 | +1.47 ± 1.87 |
| T64_seed13 | `out:machines/h200-g1056-97b197a7/runs/m2b_mlp/s2_seed13` | `e83f06d8ca1008b7…` | yes | 13 | 6000 | 0.79 over 1000 steps (1.09) | no | 18.117712 | -3.71 ± 1.76 | -0.21 ± 1.72 |
| T64_seed14 | `out:machines/h200-g1056-97b197a7/runs/m2b_mlp/s2_seed14` | `0eb39689025e0b9f…` | yes | 14 | 6000 | 1.04 over 1000 steps (1.60) | no | 18.117707 | -3.76 ± 2.02 | -0.25 ± 1.82 |
| T64_seed15 | `out:machines/h200-g1056-97b197a7/runs/m2b_mlp/s2_seed15` | `20e7bdf853d65200…` | yes | 15 | 6000 | 0.01 over 1000 steps (0.59) | yes | 18.117869 | -2.14 ± 2.27 | +1.36 ± 2.67 |

## Convergence reruns (doubled steps)

The rule is applied once: a rerun is the member of record whatever its own move, which is printed for information.

| run | start | start file SHA-256 | = pinned | seed | steps | move over the last 1,000 steps (range in the window) | converged | val mean | Δ vs mlp_std | Δ vs B2b_s0_x2 |
|---|---|---|---|---|---|---|---|---|---|---|
| T64_seed13_x2 | `out:machines/h200-g1056-97b197a7/runs/m2b_mlp/s2_seed13` | `e83f06d8ca1008b7…` | yes | 13 | 12000 | 0.21 over 1000 steps (1.23) | yes | 18.117643 | -4.40 ± 1.87 | -0.90 ± 1.88 |
| T64_seed14_x2 | `out:machines/h200-g1056-97b197a7/runs/m2b_mlp/s2_seed14` | `0eb39689025e0b9f…` | yes | 14 | 12000 | 0.20 over 1000 steps (0.39) | yes | 18.117767 | -3.16 ± 2.14 | +0.34 ± 1.84 |

## Members of record

`T64_seed11`, `T64_seed12`, `T64_seed13_x2`, `T64_seed14_x2`, `T64_seed15`

## Ensemble `T64_ens5` (probability mean of the members of record, uniform weights)

| ensemble | members | k | val mean | Δ vs mlp_std | Δ vs B2b_s0_x2 |
|---|---|---|---|---|---|
| T64_ens5 | T64_seed11, T64_seed12, T64_seed13_x2, T64_seed14_x2, T64_seed15 | 19205 | 18.117359 | -7.24 ± 1.65 | -3.74 ± 1.80 |

## Notes

- Convergence rule: AUDIT 4.0, the rule of B2b (run_m2b_list.phase_converge): the move is |val(last evaluation) - val(last evaluation at least 1,000 steps earlier)| (two evaluations); converged iff the move is below 0.5e-4 nat per event; otherwise one rerun with doubled steps (<name>_x2), which is then the member of record. The range is max - min of the validation means of all evaluations in that window, endpoints included (run_m2b_list_report.convergence_window); it decides nothing.
- Seed: seed = k for T64_seed<k> (and its rerun), the member's own seed (that of s1_seed<k> / s2_seed<k>); fixed by the spec, so the choice is deterministic. train.fit seeds random / numpy / torch with it, the batch order with 1000 + k (the generator convention of every fit: the permutation sequence of the s2_seed<k> fine-tune is replayed) and the dedicated fold generator with 20000 + k (s2_seed<k> drew its fold points from the global generator). As for B2b, the training is not bit-reproducible on CUDA (deterministic=False); every validation and registry score is.
- Scoring check (the Track B list's A2 (i)): 7 finished fits - the fit's last validation mean equals the registry's mean of the same weights to 1e-06 in every case (largest difference 0.0e+00).
- `B2b_s0_x2` (stage `m2b_mlp`): registered on this stream, val mean 18.117733
- Starts: located as the Track B code locates a stage-2 member (`run_m2b_lib.member`): the laptop's records `repo:m2b_mlp/s2_seed11`, `repo:m2b_mlp/s2_seed12`, this machine's runs `out:.../runs/m2b_mlp/s2_seed13..15`; each file's SHA-256 is compared with the pinned one and with the checkpoint of its row on the live stream before it is loaded, and the built weights with the file's.
- Guardrail: decides no registered Track B rule; never enters Track B promotion or finalist selection, the multiple-testing or winner's-curse accounting; never a Track B competitor in LOCK.json.
