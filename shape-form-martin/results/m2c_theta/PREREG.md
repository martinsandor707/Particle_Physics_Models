# M2C pre-registration — the θ-conditioned track and the zero-training geometry arm

*Designed and computed on 28 November 2026, completed on 3 December 2026; no plan change in between touches this
track. Written before any θ run exists and before any code of the track exists; the only code it builds
on is the audited library `src/sfm/geometry.py`. Scope: PLAN §6 (θ track), §8 (Gate 2c), §13 (amendment A4, guard
definitions, A6 revised), §14 (geometry arm), §17.3, §17.11, §30–§33; `results/m1_audit/AUDIT.md` §4.0 and §4.3;
`results/m2c_theta/geometry/GEOMETRY.md`; the Gate 1 files.*

**What this file is.** The run list, the exact definitions, the rules, the guards and the controls of Milestone 2C.
The engineering worker implements exactly what is written here; Gate 2c audits the acceptance mathematics and every
rule outcome against it. Anything this file leaves open is not to be chosen after a result exists: it goes back to
the user through the orchestrator (§11). Where this file differs from AUDIT §4.3, this file applies (§9). After the
commit that freezes it, the file changes only by dated amendments appended at its end, each made before the run it
affects exists; the answers to the open questions of §11 are the first such amendment.

**Three kinds of numbers appear, always labelled.**
- *Audit numbers*: `GEOMETRY.md` — validation, the laptop's fold points (launch grid 144), the stand-in models
  `mlp_std` and the component formula. They motivated the user's decisions; none is a number of record.
- *Design numbers*: computed for this document on the laptop CPU, **training events only**, stand-in `mlp_std`
  (§12). They fix constants of the design. No design choice was made by comparing validation likelihoods of arms.
- *Numbers of record*: the H200 registry (machine `h200-g1056-97b197a7`), validation. Of this track none exists.

Unit of every likelihood number: 10⁻⁴ nat per event, mean ± paired standard error over events; negative = better.

---

## 0. Fixed by the user (built on, not reopened)

| # | Decision | Source |
|---|---|---|
| U1 | Trained conditioned arms have inputs strictly (p, θ). No network with inputs (p, θ, φ, x0, y0) is trained | PLAN §14 |
| U2 | Geometry arm: zero training, inputs (p, θ, φ, entry position), own table, never beside a θ-blind delta; applied to the frozen θ-blind network and to the best closed form | PLAN §14 |
| U3 | Geometry arm, form: ratio `log P + ln max(A_e, f) − ln max(Ā, f)`, f = 10⁻³, primary; naive `log P + ln A_e` a secondary row | PLAN §17.11 |
| U4 | Geometry arm, entry position: true frame origin primary; straight-line origin an explicitly labelled secondary row | PLAN §17.11 |
| U5 | θ track = Θ0 (zero training: frozen finalists × training-mean front + side ratio acceptance of the event's θ), Θ1-diag (front face only, ratio, zero training, null reference), Θ2 (entrance-gated network in u = 1/cos θ − 1.1, gate σ((300 mm − z′)/50 mm), trained on top of Θ0), Θ3 (unrestricted trained (p, θ) network; diagnostic only, never a finalist) | PLAN §17.11 |
| U6 | Headline of the θ track: G-bulk on the stratum z_b ≥ 1221 mm; the report metric and the mass beyond z_b beside it | PLAN §11, §13 A4, §17.11 |
| U7 | Trained θ arms are trained at K = 64; a closed-form arm compared with the frozen closed form is trained at K = 64 or paired with a K-matched control | PLAN §32 D6, §31 |
| U8 | Frozen θ-blind finalists: network `B2b_s0_x2` (candidate by the user's designation; replicate `B2b_s1`); closed form `A11k_s0` (subject to the escalation rule of PLAN §32) | PLAN §27, §31, §32 |
| U9 | At most one finalist of the θ track, in its own table | PLAN §8 |
| U10 | Machine of record H200; validation only; test split locked until after Gate 2c | PLAN §13 A6 revised |
| U11 | Rule style: paired Δ ± SE against the comparator of the same seed; thresholds and replication of AUDIT §4.0; at most six primary comparisons; guards G-K, G-bulk, G-region, G-mass with the margin `guard − 0.5·main` resolved at 2 SE; a diverged run is recorded, not dropped | AUDIT §4.0, PLAN §13, §17.11 |

---

## 1. Definitions

### 1.1 Grid, metrics, strata

- **Grid.** 128 bins in z′ ∈ [−200, 1450) mm (width 12.890625 mm) × 32 rings in r ∈ [0, 700) mm (edges
  700·(k/32)^1.7 mm). A map is log P of shape (128, 32) with Σ_c P(c) = 1.
- **Report metric** (`common.event_nll` / `common.test_nll`, K = 64, CUDA generator seed 12345, batches of 128 in
  storage order). For event e with hits i (weights w_i, Σ_i w_i = 1), map P_e and density ρ_e = P_e / cell volume:
  ĝ_i = (1/K) Σ_k ρ_e(cell of x_ik), M_e = Σ_{z′ < z_b,e} P_e(c) (linear inside the z-bin of z_b,e),
  NLL_e = −Σ_i w_i ln ĝ_i + ln M_e. For a θ-blind model P_e = P(· | ln p_e); for a conditioned arm P_e depends on
  the arm's inputs (§1.6). Nothing else in the formula changes.
- **Bulk metric** (guard G-bulk, headline of this track): `sfm.metric.Bulk(z_cut=1150, drop_rings=1,
  renormalise=True, short="raise")`. Region A = {−200 ≤ z′ < 1150 mm} × rings 0…30; hits and normaliser are
  restricted alike; the value is invariant under any change of the map outside A (docstring of `Bulk`, property 3).
- **Stratum S** = events with z_b ≥ 1221 mm (validation: 14,784; training: 69,105). **Short events** = z_b < 1221 mm
  (validation: 166; training: 678): own row, report metric, never removed from the report metric.
- **K = 1024 metric** (guard G-K): `sfm.metric.test_nll(K=1024, chunk=64)`, same seed and batches.
- **Per-event differences** of an arm against its comparator, always on identical fold points on the H200:
  d^B (bulk metric, events of S with a finite value for both), d^R (report metric, all events), d^R|S (report metric
  on the events of d^B), d^K (K = 1024, all events).
- **Hit classes** (by hit centre; for the hit-term decomposition of `sfm.metric.Parts`): `behind` z′ ≥ z_b,e;
  `deep` z′ ≥ 1221 mm; `border_ring` last ring; `border_zbin` first or last z-bin; `low_abar` stored acceptance
  ≤ 0.3 in the cell of the hit centre; `flagged*` = deep ∪ border_ring ∪ border_zbin; `flagged` = flagged* ∪ low_abar;
  `inner` = not flagged. The normalisation term (weight_sum·ln M_e) is its own row. (`flagged`, `flagged*` as in
  `scripts/run_m2a.py`; `behind` is new.) When an arm moves mass, every class term carries the common shift of the
  softmax normaliser, with the opposite sign in the normalisation term (design number, probe of §2.1: `inner` +230,
  normalisation −228): the class table is read together with the normalisation row; the rules below use only
  classes that hold little energy, where the shift is negligible.
- **Mass beyond z_b**: m_e = `sfm.metric.mass_monitors(log P_e, b)["beyond_zb"]`.
- **Reporting strata** (never selection criteria, never model inputs): p < 2 GeV / p ≥ 2 GeV; contained /
  side-leaking by the Track A/B definition (`sfm.models.dist_factory.exit_depth`, box and straight line, needs θ, φ,
  z_b only; validation 11,096 / 3,854); θ quintiles of the validation events; first-layer start / late start. The
  geometry-arm tables add contained / side-leaking by `sfm.geometry.axis_exit` (stepped outline, true origin, exit
  before min(z_b, 1450 mm); validation 9,537 / 5,413).

### 1.2 Frozen objects (numbers of record; hashes from the H200 registry)

| Symbol | Run (stage) | Constants | Training K | Checkpoint SHA-256 | Weights SHA-256 | Validation array SHA-256 |
|---|---|---|---|---|---|---|
| N*₀ | `B2b_s0_x2` (`m2b_mlp`) | 3,841 | 64 | `4402f2e9414011b34f04ad4ea851f462b2751a2f4d30d9d2ba017d50f6a0bb45` | `10710fc24d8387e51420e23991dc305a3317488dfe35e0a64a70b3289d2c43f1` | `7f669370c81549f45b5bf40c3173bfc08db654a760975c88468870374702eca5` |
| N*₁ | `B2b_s1` (`m2b_mlp`) | 3,841 | 64 | `9c1ae898c9fd888b25acb76c67f51282804ab183e2087428089602efa45b884a` | `d62d3edfbb6b9ef1cc07a205b2ee1766546f1530b7f7c01cd845712c52be05d7` | `ff75ea448d540db6371f9987c709afccf27ac2968c24e40cc98633fb2a18fd46` |
| F*₀ | `A11k_s0` (`m2a_dist`) | 104 | 64 | `e0b97597155ae6d0cb93097cd8bcf4a270cf56007919fb2d968c9f03ebb6db65` | `ffbedfaea1b5feada38068eb35376a60041ec31d0d875fc852d90bfaf69063a8` | `57c3dd0ce1b86462d04cc37269a564a3cb78fa179abda343464becfaa99fc607` |
| F*₁ | `A11k_s1` (`m2a_dist`) | 104 | 64 | `0d2284360db1727af61b30ce4eae20fa373995aa507593c575166afcbeb16c50` | `09229c8ea7c0bfe027fd219f4bb1e68cc8fba0514f537a3ffee20c84ad306c49` | `44158e42809959b1183fce72dbc153d7c58b9d8140af980acf81ff6bb5749dea` |

- **Chains.** Chain 0 = (N*₀, F*₀), the frozen finalists. Chain 1 = (N*₁, F*₁), their registered replicates. A
  zero-training arm has no seed of its own: its replication is the same arm on chain 1. A trained arm with seed s is
  built on the network of chain s (as Track A built each seed's rung on the fitted base of the same seed).
- **K = 16 twins** (for §6.4 only): `B2a_s0_x2`, `B2a_s1` (network), `A11_s0`, `A11_s1` (closed form).
- **F\* is a named parameter** (`closed_form_finalist`, with its replicate and its K = 16 twin, in the frozen-objects
  file of §10 B1). Default as in the table. If the escalation rule of PLAN §32 changes the Track A finalist before
  the first M2C registry row exists, the three names are replaced by the new finalist's seed-0 run, seed-1 run and
  K = 16 twin, and nothing else in this document changes. After the first M2C row exists F* does not change without
  a new pre-registration of the affected rows.
- The driver refuses to start unless the registry rows of the four frozen objects carry exactly these hashes (F* as
  tabulated or as replaced under the previous point), the four twins the hashes recorded for them in the
  frozen-objects file, and every model file its checkpoint hash.

### 1.3 Per-event acceptance (as computed by `sfm.geometry.acceptance`)

For event e: rotation R_e = `common.rotation(θ_e, φ_e)` (rows = shower axes), frame origin O_e (global, mm). A
shower-frame point x′ = (r cos α, r sin α, z′) lies at the global position O_e + R_eᵀ x′. For a set V of faces

    A_e^V(c) = (1/|c|) ∫_c dz′ d(r²) (1/2π) ∫ dα  1[ O_e + R_eᵀ x′ inside every face of V ]

| Face | Condition (global coordinates, mm) | Depends on |
|---|---|---|
| front | Z ≥ O_e,z − 10.25, i.e. −r cos α sin θ_e + z′ cos θ_e ≥ −10.25 (the plane half a layer in front of the first hit layer, `front_plane="first_hit_layer"`) | θ only |
| side | (X, Y) inside `Volume("stepped")`: with a = min(⌊\|Y\|/101⌋, 25), \|X − 2.5\| ≤ `X_LAST[a]` − 2.5 + 24.3 and \|Y\| ≤ 2624.1, and not in the beam hole (\|Y\| < 303 and `HOLE_LEFT[min(a,2)]` + 24.3 < X < `HOLE_RIGHT[min(a,2)]` − 24.3) | θ, φ, O_e |
| back | Z ≤ 4882.15 | θ, O_e,z |

Constants: those of `sfm/geometry.py` at file SHA-256 `a164a43c…0633a9` (stepped outline and hole read off training
hits; `GEOMETRY.md` §1). Face sets: F (front), FS (front + side), FSB (all faces). Quadrature, fixed: `nsub = 2`
mid-points in z′ and 2 equal-area sub-rings in r per grid cell, `nphi = 64` equidistant azimuths (mid-point rule):
256 nodes per cell, A ∈ {0, 1/256, …, 1}, node arithmetic in float32.

Origins used:
- **true origin** O_e: energy-weighted centroid of the lowest-z hit layer over all rows of the event (the
  repository's shower-frame definition); from the shipped file of §7.
- **straight line with z_b**, O_e^z = (ρ cos φ, ρ sin φ, z₀), z₀ = 4882.15 − z_b cos θ, ρ = z₀ tan θ
  (`geometry.straight_line_origin(θ, φ, z_b)`; the audit's construct).
- **kinematics only**, O_e^k: the same with z₀ = 3662.4 mm for every event (first-layer start assumed).

### 1.4 Templates (geometry of training events; nothing is fitted to hits)

- **Training means.** Ā^V(c) = (1/N) Σ_{e ∈ train} A_e^V(c) over all N = 69,783 training events
  (`geometry.mean_acceptance`, float64 accumulation, stored float32), for V ∈ {F, FS, FSB} with the true origin and
  for FS with each straight-line origin (each acceptance definition has its own training mean).
- **θ-conditional mean T(c; θ)** — the only new object of Θ0. Estimator, fixed by the design computation of §12.1:
  1. Bin edges e_k = `np.quantile(θ_train, k/128)`, k = 0…128 (float64): 128 equal-count bins (545 or 546 training
     events each). Bin of a training event: `clip(searchsorted(e[1:-1], θ, side="right"), 0, 127)`.
  2. Node b: template T_b(c) = mean of A_e^FS(c) over the training events of bin b (true origin; float64
     accumulation, stored float32); position v_b = mean of −cos θ_e over the same events (float64).
  3. For an event with angle θ: v = −cos θ, j = `clip(searchsorted(v_nodes, v, side="right") − 1, 0, 126)`,
     w = clip((v − v_j)/(v_{j+1} − v_j), 0, 1), **T(c; θ) = (1 − w)·T_j(c) + w·T_{j+1}(c)**.
     Edge of the range: below the first node position and above the last one w is clamped, so T is the outermost
     node's template (constant continuation). One validation event lies outside the training θ range, by 1.2·10⁻⁵ rad.
  T is a fixed table of 128 × 4096 geometric numbers and 128 positions. It depends on a validation event only
  through that event's θ. Identity: Σ_b n_b T_b / N = Ā^FS (check S4).
- **Floor** f = 10⁻³ everywhere an acceptance or a template enters a logarithm (fixed on a training subsample by the
  geometry audit before validation was scored; not re-tuned here).
- The tables of record are computed **on the H200** from the shipped training origins and identified by SHA-256
  (§7, §8); the laptop's audit arrays are comparison targets only.

### 1.5 How a factor enters a map, and what M_e is

For a base map log P_*(· | ln p_e) (the frozen finalist's own normalised output) and an arm with log-factor λ_e(c):

    log P_e = log_softmax_c( log P_*(c | ln p_e) + λ_e(c) )            (softmax over all 4096 cells)

computed by `sfm.geometry.apply_acceptance(logP, A, floor=1e-3, template=Ā)`:
λ_e = ln max(A, f) − ln max(Ā, f) (ratio form) or λ_e = ln max(A, f) (naive form, `template=None`).

- The factor enters **before** normalisation; the map is renormalised over the whole grid; M_e is then the
  renormalised map's mass in front of the flat cut z′ < z_b,e, exactly as for a θ-blind model. No term of the metric
  is changed.
- With S_e = Σ_c P_* e^{λ_e} the normaliser cancels between the hit term and ln M_e (`GEOMETRY.md` §4.2):
  Δ_e = −Σ_i w_i ln( ĝ_i[P_* e^λ] / ĝ_i[P_*] ) + ln( Σ_{z′<z_b} P_* e^λ / Σ_{z′<z_b} P_* ).
  Mass behind z_b does not appear in the second term. A factor that raises the density behind z_b is therefore not
  charged for it: the back-face exploit of PLAN §2, finding 9. Scaling the density behind z_b by Λ changes NLL_e by
  −ln Λ × (energy fraction of the event behind z_b), without bound.
- Where both the acceptance and the template are below f the map is left as it is.
- Trained arms add their term to the same pre-softmax quantity (§2.2), so that their step 0 is the Θ0 map exactly.

### 1.6 Inputs of each arm, and what depends on the event's own hits

| Arm | Per-event inputs of the map | Hit-derived? |
|---|---|---|
| frozen θ-blind finalists | p | no |
| Θ0, Θ1-diag, Θ2, Θ2c, Θ3, Θ3c, the exploit probe Θx, control N3 | p, θ | no |
| controls N1, N2 | p, and the θ of another event | no |
| geometry arm: primary, naive, all faces | p, θ, φ, O_e (three numbers) | **yes**: O_e is the energy-weighted centroid of the event's first hit layer |
| geometry arm: straight line with z_b | p, θ, φ, z_b | one number: the depth of the first hit layer |
| geometry arm: kinematics only | p, θ, φ | no |
| the metric, for every arm and every θ-blind model | hit coordinates in the shower frame, R_e in the fold, z_b in M_e | yes, by the definition of the frame |

p and θ are the generator's true momentum and incidence angle of the same event (`ev["p"]`, cache extras `theta`,
float64). The tables Ā and T are built from θ, φ and origins of **training** events: no energy, no hit weight, no
fitted parameter enters them. The front-face acceptance is a function of θ alone (§1.3): Θ1-diag needs no binning.

---

## 2. Arms and recipes

### 2.1 Zero-training arms of the θ track (inputs (p, θ))

For base B ∈ {N*, F*} of a chain, all through `apply_acceptance` with f = 10⁻³:

| Arm | Log-factor λ_e(c) | Remark |
|---|---|---|
| **Θ0** | λ^Θ0_e(c) = ln max(T(c; θ_e), f) − ln max(Ā^FS(c), f) | T of §1.4 |
| **Θ1-diag** | ln max(A^F(c; θ_e), f) − ln max(Ā^F(c), f) | exact front acceptance of the event's θ |
| Θ1-naive (not trained; labelled) | ln max(A^F(c; θ_e), f) | the Θ1 of PLAN §6 as a zero-training row; documents why it was replaced |
| Θ0-h64, Θ0-h256 (sensitivity) | as Θ0 with hard bins: T = the mean of the event's bin, 64 or 256 equal-count bins | h64 is the audit's construct |
| **Θx** (exploit probe, positive control) | λ^Θ0_e(c) + ln 10 · 1[z′_c ≥ 1219.75 mm / cos θ_e] | raises the density behind the nominal back face of a first-layer start; a function of (p, θ) |
| N1, N2 (negative controls) | Θ0 with θ_e replaced by θ_π(e) | π of §5 |

The closed form keeps its stored template inside log P_* (one recipe for both finalists, as in the audit).

### 2.2 Trained arms (inputs (p, θ); network chain only)

Common to all four: u_e = 1/cos θ_e − 1.1 (range −0.099 … +0.136), fed as 10·u_e (a fixed rescaling; the function
class is that of u); a mask m ∈ {1, 0} multiplies this input (m = 0: the θ-input is removed, nothing else changes);
X(c) = the 18 static cell features of `common.FieldModel` (z′ and r scaled, sin/cos of orders 1–4); activation SiLU;
ℓ^Θ0_e(c) = log P_{N*}(c | ln p_e) + ln max(T(c; θ_e), f) − ln max(Ā^FS(c), f), the pre-softmax Θ0 map of §2.1,
evaluated in the operation order of `apply_acceptance` by **one shared function** for the zero-training arm and for
every trained arm (this is what makes step 0 bit-identical).

**Θ2 — entrance-gated network on top of Θ0, base frozen.**

    log P_e = log_softmax_c( ℓ^Θ0_e(c) + g(z′_c) · f_ψ( X(c), ln p_e / 3, 10·u_e·m ) )
    g(z′) = σ((300 mm − z′)/50 mm) at the cell centre;   f_ψ: MLP 20 → 16 → 16 → 1

- New trained parameters: 20·16 + 16 + 16·16 + 16 + 16 + 1 = **625** (ψ). The 3,841 weights of N* are frozen
  (`requires_grad = False`, eval mode) and their hash is unchanged after training (check S12).
- Initialisation: hidden layers PyTorch default under `seed_everything(seed)`; **output layer weight and bias zero**,
  hence f_ψ ≡ 0 and step 0 = Θ0 bit for bit (check S9).
- Gate values at the cell centres: 0.99995 at z′ = −193.6 mm, 0.5 at 300 mm, ≤ 0.047 for z′ ≥ 450 mm, ≤ 3.4·10⁻⁸ for
  z′ ≥ 1150 mm, ≤ 9.4·10⁻⁹ for z′ ≥ 1221 mm. The trained term cannot reach the back face of an event of S; for a short
  event the model does not know z_b (it is not a function of (p, θ)).
- **Θ2** has m = 1. **Θ2c** (control) has m = 0, the same seed, hence the same initial ψ, and the same schedule: the
  two records differ in the mask and in name fields only. Θ2c is a θ-blind entrance correction on top of Θ0; it
  measures what the 625 weights gain without the angle.

**Θ3 — unrestricted (p, θ) network on top of Θ0 (diagnostic), all weights trained.**

    h₁ = W₁ [X(c), ln p_e / 3] + b₁ + w_u · (10·u_e·m);  then the remaining layers of FieldNet(32, 4)  →  logits ℓ_e(c)
    log P_e = log_softmax_c( log_softmax_c(ℓ_e) + ln max(T(c; θ_e), f) − ln max(Ā^FS(c), f) )

- The second line is the shared function of Θ0 with the trained network's own normalised output as base.
- Weights: the 3,841 of N*₀ as start, plus w_u (32, **zero-initialised**): 3,873, all trained. Step 0 = Θ0 bit for
  bit (the added term is exactly zero; the first layer of N* is not rebuilt with 20 inputs).
- **Θ3** has m = 1; **Θ3c** (its control) m = 0: the continued training of N* under the Θ0 factor, same seed and
  schedule. Neither is ever a finalist (§4.6).

**Continued training, and what each control removes.** The campaign's precedent is a control that continues the
start object with the identical schedule (B0, A2c).
- Θ2 has no continued-training term: its base does not move. What could be mistaken for a θ effect is the added
  capacity at the entrance; Θ2c removes exactly that (expected −1 ± 2).
- Θ3 moves every weight, so Θ3 − Θ0 would mix three things: continued K = 64 training, the refit of the base under
  the Θ0 factor, and the angle. Θ3c carries the first two with the identical schedule; Θ3 − Θ3c is the angle alone.
- Sizes to expect. More K = 64 training of the network without any factor matters by under 1 on the report metric:
  the 6,000-step and the 12,000-step run of seed 0 (`B2b_s0`, `B2b_s0_x2`) stand at −4.19 and −3.50 against
  `mlp_std`, with a last-iterate noise of 0.2 to 1.0. A continuation at K = 16 would cost about 4.5 (Gate 1, Track
  B, finding B4): the reason for D6. The refit under the factor is not known; −5 … −40 is a judgement.

**Training configuration T_Θ** (all trained arms; = T_B of AUDIT §4.2 with K = 64, as decided in D6):
6,000 steps, batch 256, **`k_train = 64`**, `fold = "iid"`, cosine 1·10⁻³ → 1·10⁻⁴, `k_val = 64`, `eval_every = 250`,
`selection = "last"`, `smooth = 0`, `weight_decay = 0`, `fold_rng = "dedicated"`, `clip = 5`, `ema_decay = 0.999`
(the EMA stream is registered as `<name>_ema`, exploratory, never a candidate), **`deterministic = True`** (the one
field that differs from the Track B driver; it makes the fits bit-reproducible on the H200 and changes no
expectation). Objective: the report-metric NLL of the conditioned map on training batches (`metric.event_nll` with
the precomputed log P). Seeds: Θ2, Θ2c: 0 on chain 0 and 1 on chain 1; Θ3, Θ3c: seed 0, chain 0 only. Checkpoint
policy: last iterate; the validation numbers logged during a fit select nothing.

### 2.3 Geometry arm (zero training; inputs (p, θ, φ, entry position); stage and tables of its own)

For base B ∈ {N*, F*}, through `apply_acceptance` with f = 10⁻³ and `Volume("stepped")`:

| Row | Log-factor | Inputs | Class |
|---|---|---|---|
| **G** | ln max(A_e^FS, f) − ln max(Ā^FS, f), true origin | p, θ, φ, O_e | primary |
| G-naive | ln max(A_e^FS, f), true origin | p, θ, φ, O_e | secondary (U3) |
| G-line-z | ratio form with A^FS from O_e^z and its own training mean | p, θ, φ, z_b | secondary (U4; the audit's construct) |
| G-line-k | ratio form with A^FS from O_e^k and its own training mean | p, θ, φ | secondary (U4; strictly hit-free) |
| G-all | ratio form with FSB (true origin) | p, θ, φ, O_e | secondary (the audit's recommendation: all faces with the mass monitor) |
| GN1, GN2 | G with A_π(e) in place of A_e | — | negative controls (§5) |

Table title, fixed: "Zero-training 3-D geometry acceptance arm — inputs (p, θ, φ, entry position); not comparable
with θ-blind deltas". The table states for each row whether the frame origin is hit-seeded (G, G-naive, G-all),
uses the depth of the first hit layer (G-line-z) or is hit-free (G-line-k).

### 2.4 Run list

Run names are ASCII (`T` = Θ, `c0` / `c1` = chain, `N` / `F` = base). Class: **P** primary comparison, C control,
D diagnostic, X exploratory (reported, decides nothing), S secondary row. "Expected" for zero-training rows is the
audit's stand-in number moved by the design numbers of §12; for trained rows it is a judgement.

**(a) Zero training, stage `m2c_theta`.**

| Run | Class | Definition | Comparator | Chains | New constants | Expected (headline d^B; report metric in brackets) |
|---|---|---|---|---|---|---|
| `T0_N_c*` | **P1** | Θ0 on N* | N* of the chain | 0, 1 | 0 | −600 (−560 … −640) [−638]: audit −598.3 ± 16.6 [−634.2 ± 16.8] with 64 hard bins, about −4 for the interpolated table |
| `T0_F_c*` | **P2** | Θ0 on F* | F* of the chain | 0, 1 | 0 | −599 [−637]: audit −595.1 ± 16.5 [−632.2 ± 16.7], same shift |
| `T1d_N_c*`, `T1d_F_c*` | D | Θ1-diag | base | 0, 1 | 0 | null: −1.8 ± 1.3 / −3.6 ± 1.3 [−2.1 ± 1.3 / −3.8 ± 1.3]; \|Δ\| < 10 with 95 % |
| `T1n_N_c0` | X | Θ1-naive | N*₀ | 0 | 0 | a loss: [+42.6 ± 4.3] on the stand-in |
| `T0h64_N_c0`, `T0h256_N_c0` | X | Θ0 with 64 / 256 hard bins | `T0_N_c0` | 0 | 0 | +4.1 ± 1.3 and −0.4 ± 0.9 against the interpolated table (design numbers, training events) |
| `Tx_N_c0` | C+ | exploit probe Θx | `T0_N_c0` | 0 | 0 | d^B = 0 (S13); [−12 ± 2]; mass beyond z_b × 9; must trip the monitors (§4.4) |
| `NC1_N_c0`, `NC1_F_c0` | C− | Θ0 with the θ of a random other event | base, and `T0_*_c0` | 0 | 0 | worse than Θ0 by several hundred; against the base ≥ 0 |
| `NC2_N_c0`, `NC2_F_c0` | C− | Θ0 with θ permuted inside θ quintiles | base, and `T0_*_c0` | 0 | 0 | worse than Θ0, mostly in the top quintile |
| `T0_N16_c*`, `T0_F16_c*` | X | Θ0 on the K = 16 twins | twin | 0, 1 | 0 | for §6.4 |
| `T0h64_mlp`, `T0h64_formula` | X | the audit's construct on the benchmarks, H200 fold points | `mlp_std`, formula | — | 0 | −598.3, −595.1 [−634.2, −632.2] within ±5 (same events, other fold points) |

**(b) Trained, stage `m2c_theta`.**

| Run | Class | Definition | Comparator | Seed / chain | New trained constants | Fit cost (H200) | Expected (d^B; judgement) |
|---|---|---|---|---|---|---|---|
| `T2_s0`, `T2_s1` | **P4** (model), **P3** (mechanism) | Θ2 | P4: `T0_N_c{s}`; P3: `T2c_s{s}` | 0 / 0, 1 / 1 | 625 | 2 × 1.5–3 min | P4: −3 … −20; counts with 35 %. P3: −2 … −15; counts with 30 % |
| `T2c_s0`, `T2c_s1` | C | Θ2c (mask 0) | `T0_N_c{s}` | 0 / 0, 1 / 1 | 625 (16 inert) | 2 × 1.5–3 min | −1 ± 2 (the residual table of B-ceil, 28,417 weights, gained 0.8 on `mlp_std` under K = 16 training) |
| `NC3_s0`, `NC3_s1` | C− | `T2_s*` evaluated with u of a random other event (no fit) | `T2_s*`, `T0_N_c*` | — | 0 | — | loses what P3 gains, or more |
| `T3_s0` | D | Θ3 | `T3c_s0` | 0 / 0 | 3,873 (all trained) | 1.5–3 min | d^B −5 … −40; report-metric gain larger than the bulk gain by 5 … 50 with mass beyond z_b rising: 60 % |
| `T3c_s0` | C (of D) | Θ3c (mask 0) | `T0_N_c0` | 0 / 0 | 3,873 (32 inert) | 1.5–3 min | −5 … −40: the base re-fitted under the Θ0 factor |

Six fits. Convergence reruns (§4.1) add at most four fits of 12,000 steps (`T2_s*_x2` with `T2c_s*_x2`).

**(c) Zero training, stage `m2c_geom`.**

| Run | Class | Definition | Comparator | Chains | Expected (d^B; report metric in brackets; audit, stand-ins) |
|---|---|---|---|---|---|
| `G_N_c*` | **P5** | G on N* | N* | 0, 1 | −947.7 ± 21.6 [−993.3 ± 21.8] |
| `G_F_c*` | **P6** | G on F* | F* | 0, 1 | −942.8 ± 21.4 [−989.9 ± 21.6] |
| `Gn_N_c0`, `Gn_F_c0` | S | G-naive | base | 0 | −849.4 ± 21.9 [−893.1 ± 22.1] |
| `Gz_N_c0`, `Gz_F_c0` | S | G-line-z | base | 0 | [−897.0 ± 23.9] |
| `Gk_N_c0`, `Gk_F_c0` | S | G-line-k | base | 0 | not measured; between Θ0 and G-line-z |
| `Gb_N_c0`, `Gb_F_c0` | S | G-all | base | 0 | −948.5 ± 21.6 [−993.7 ± 22.0]; back-face share [−0.4 ± 2.3] |
| `GNC1_*_c0`, `GNC2_*_c0` | C− | another event's acceptance; permuted inside θ quintiles | base, `G_*_c0` | 0 | [+2803 ± 85], [+889 ± 57] against the base |
| `G_N16_c*`, `G_F16_c*` | X | G on the K = 16 twins | twin | 0, 1 | for §6.4 |
| `G_mlp`, `G_formula` | X | G on the benchmarks, H200 fold points | `mlp_std`, formula | — | the audit's numbers within ±5 (same events, other fold points) |

Information ladder (own table, all rows conditioned, paired steps on N*₀ and F*₀): Θ0 → G-line-k (adds φ) →
G-line-z (adds the depth of the first hit layer) → G (adds the entry position). Audit, stand-in:
φ and z_b together −266.8 ± 15.3, the entry position −92.3 ± 13.7.

**Not run** (reasons in §13): a fine-tuned naive Θ1 (PLAN §17.11); Θ2 with a trained base; any trained arm at
K = 16; any trained closed-form arm (hence no K-matched closed-form control is needed; the rule U7 stays in force for
any later addition); a learning-rate pilot.

### 2.5 Cost (H200; estimates, nothing of this track has run)

- Tables Ā, T: acceptances of 84,733 events: under 2 min (7 ms per event on four laptop CPU threads).
- Zero-training rows: about 45 maps; report metric and bulk for all, K = 1024, hit classes and mass monitors for the
  rows of class P, C and D: 5–10 min.
- Six fits at K = 64, 6,000 steps: 1.5–3 min each (a 6,000-step fine-tune of the 3,841-weight network takes 38 s at
  K = 16; the fold work is four times larger at K = 64, the 48 validation passes at K = 64 — 24 evaluations of the
  main and of the EMA stream — are unchanged; deterministic mode adds about 5 %): 9–18 min.
  Reruns: at most four fits of 12,000 steps, 12–24 min.
- Guards of the trained arms and the report: 5–10 min.
- Total: 20–40 min without reruns, at most about 65 min. No wall-clock rule applies (A6 revised, point 6): the list
  runs in full.

---

## 3. Checks before any number is registered

Order: all of S1–S8 and S11 before any zero-training row is registered; S13 as soon as `T0_N_c0` and `Tx_N_c0`
are scored, before any fit; S9, S10 and S12 for every trained arm before its first optimiser step (S12 also after
its last); S14 after every fit. A failed check is a **hard stop** (PLAN §23, item 13). Every check writes its
measured values to the track's `checks.json`.

| # | Check | Criterion |
|---|---|---|
| S1 | **Pass-through identity.** The conditioned scoring path, given each frozen object's own forward output as the per-event map (no factor, no renormalisation), reproduces its registered arrays | bit for bit: K = 64, K = 1024 and bulk arrays of N*₀, N*₁, F*₀, F*₁ (hashes of the registry rows) |
| S2 | **Unit-factor identity.** Θ0 with T ≡ Ā ≡ 1 through `apply_acceptance` | ≤ 10⁻⁴ nat per event and ≤ 10⁻⁶ on the mean against the registered array (the campaign's tolerance, amendment A2). Bit identity cannot hold: the map passes one more `log_softmax` (design number, CPU: 5.7·10⁻⁶ per event, 4·10⁻⁹ on the mean) |
| S3 | **Origin file.** SHA-256 of the shipped file equals the value of §7; event numbers equal the cache's, in order, for train and val; `contains_test_events` false; O_z = 4882.15 − z_b cos θ for every event; every cached hit centre of train and val, mapped to global coordinates with the shipped origin, lies on a cell column of the training column list and on a layer centre and inside `Volume("stepped")` | hash equal; \|ΔO_z\| ≤ 10⁻³ mm; distance to a column centre and to a layer centre ≤ 0.01 mm for all 19,423,809 + 4,168,192 hits; 0 hits outside (design numbers: 6·10⁻⁵ mm; 1.7·10⁻⁴ mm; 0) |
| S4 | **Tables.** Σ_b n_b T_b / N = Ā^FS; node counts; Ā and the 64-bin hard table against the laptop's audit arrays | recombination ≤ 10⁻⁶ in every cell; 545 ≤ n_b ≤ 546; max \|Δ\| ≤ 10⁻⁵ against `abar_train.npz` (F, FS, FSB) and ≤ 2·10⁻⁵ against `abar_train_by_theta.npz` (FS). Devices differ by single quadrature nodes on a face: one node of one event is 3.6·10⁻⁶ in a bin of 1,090 events and 5.6·10⁻⁸ in a training mean (design number: a CPU recomputation of four bins differs from the laptop-GPU table by exactly one node in the worst cell) |
| S5 | **Front face against the closed form.** A^F of the library against `legacy.C["event_slab"](front=True, back=False)` at the same sub-points, 4,096 training events (fixed seed) | max \|ΔA\| ≤ 0.02, mean \|ΔA\| ≤ 10⁻³ (audit: 0.0148, 0.00048) |
| S6 | **Brute-force azimuthal integration.** A^FS of the library against a Monte-Carlo integration with 256 random points per cell and the independent point test `geometry.columns_inside` on the training column list: 64 training events (32 with a finite `axis_exit`, 32 without; fixed seed) | mean difference within 3 SE of 0; rms within 5 % of the binomial expectation; every event-mean difference ≤ 2·10⁻³ (audit: −1.8·10⁻⁵ ± 3.9·10⁻⁵; 0.0173 against 0.0170; 0.0008) |
| S7 | **Quadrature.** (i) A^FS at (2, 64) against (4, 512), 256 training events. (ii) The NLL of the G map on N*₀ with A_e at (2, 64) against (4, 256), the template unchanged, on the 4,096 training events of S5 | (i) mean \|ΔA\| ≤ 2·10⁻³ (audit: 0.0014); (ii) \|mean ΔNLL\| ≤ 0.3 (audit: −0.04 ± 0.10) |
| S8 | **Inputs.** (i) A^F is bit-identical for two events with equal θ and different φ and origin. (ii) The map of every `m2c_theta` arm is bit-identical for two synthetic events with equal (p, θ) and different φ, origin, z_b and hits. (iii) The aux builder of the θ arms takes θ and nothing else. (iv) A `m2c_theta` array carries `inputs = "p,theta"`, a `m2c_geom` array its own input label; `provenance.check_pairable` refuses to pair either with a θ-blind array | all four hold |
| S9 | **Step 0 of a trained arm** (all four, both chains where applicable): scored before the first optimiser step | K = 64 and bulk arrays bit-identical to the registered arrays of `T0_N_c{s}` |
| S10 | **Mask.** Θ2 and Θ2c (Θ3 and Θ3c) of a seed have identical initial trained weights; with m = 0 the gradient of the weights on u is exactly zero | hash equality; zero gradient on one batch |
| S11 | **Gate.** g at the 128 cell centres | equal to σ((300 − z′_c)/50) in float32; < 0.05 for z′_c ≥ 450 mm; < 10⁻⁷ for z′_c ≥ 1150 mm |
| S12 | **Frozen base.** Weights hash of N* inside every Θ2 / Θ2c object, before and after training | equal to §1.2 |
| S13 | **Probe.** `Tx_N_c0` against `T0_N_c0` | bulk arrays within 10⁻⁴ nat per event and 10⁻⁶ on the mean (design number: 5.7·10⁻⁶ per event); X1, X2, G-bulk and G-region all fail, resolved |
| S14 | **Scoring.** For every fit: the fit's last validation mean (main and EMA stream) against the registered mean of the same weights | ≤ 10⁻⁶ |

---

## 4. Rules

### 4.1 Common

- **Harness.** Conditioned maps are scored by `sfm.metric.event_nll_multi` on the fold points of `common.test_nll`
  (K = 64, seed 12345, batches of 128 in storage order) inside `sfm.metric.deterministic()`, validation split only.
  `common.test_nll` itself accepts `forward(lnp)` only and stays the harness of the θ-blind tracks; S1 certifies on
  the H200 that the two give the same bits (amendment A2 of PLAN §13).
- **Pairing.** Every Δ is the mean of a per-event difference between two H200 arrays on identical fold points; a
  trained arm is paired with the comparator of the same seed and chain. The comparator of a zero-training arm is its
  own frozen base: this is the one place where a conditioned array is paired with a θ-blind array, through one
  dedicated function that accepts only the frozen objects of §1.2 and the registered twins and benchmarks as base.
- **Headline.** d^B on S. Thresholds, replication, the 1-SE rule and the test claim are evaluated on d^B.
- **A comparison counts** (the reading confirmed by the user for Track B, PLAN §29) iff on chain 0
  Δ ≤ −5 and Δ ≤ −3 SE, on chain 1 Δ ≤ −2.5 with the same sign, and the two-chain mean (per-event mean of the two
  differences) is ≤ −5.
- **Convergence** (trained arms). With validation means at every 250 steps: V_a = mean of the four evaluations in
  the last 1,000 steps, V_b = mean of the four in the 1,000 steps before. Converged iff |V_a − V_b| < 0.5. If `T2_s`
  or `T2c_s` is not converged, both are rerun once with 12,000 steps and nothing else changed (`_x2`); the rerun
  pair is the pair of record of that chain and the originals are printed as "not converged, not used by the rules".
  Θ3 and Θ3c are not rerun; their flag is printed. (The endpoint form of AUDIT §4.0 measured last-iterate noise:
  Gate 1, Track B, remark C3.)
- **Divergence.** As in the Track B driver: last validation mean not finite, a non-finite per-event value in the
  registry, a frozen last window (≥ 50 % of its batches skipped), or a last value more than 1 nat above the best of
  its history or its comparator. A diverged run is recorded with full diagnostics and the job continues; a primary
  or a control is "diverged — awaiting diagnosis", never silently dropped and never "failed" without a diagnosis.
- **Nothing learned from one arm changes another.** Every recipe is pinned by hash before the first fit; the Θ2 fits
  run before Θ3; no validation value chooses what is trained.
- **Multiplicity.** Six primary comparisons (§4.2). Holm over the six where p-values are quoted. Every other row is a
  control, a diagnostic, a secondary row or exploratory and is labelled so in the tables.

### 4.2 The six primary comparisons

| # | Comparison (d^B on S; chains 0 and 1) | What it tests |
|---|---|---|
| P1 | `T0_N` − N* | the θ-conditional mean acceptance on the frozen network |
| P2 | `T0_F` − F* | the same on the frozen closed form |
| P3 | `T2` − `T2c`, same seed | mechanism: a θ-dependence of the entrance region beyond Θ0 |
| P4 | `T2` − `T0_N`, same chain | model: the trained entrance arm against its zero-training start |
| P5 | `G_N` − N* | the per-event geometry acceptance on the frozen network |
| P6 | `G_F` − F* | the same on the frozen closed form |

Each counts or does not count by §4.1. P1, P2, P5, P6 are void if S1–S8 did not pass; P3 and P4 are void if S9–S12
failed for either run or if the control diverged.

### 4.3 Promotion of Θ2 (the Track B promotion rule, with Θ0 as reference and Θ2c as control)

Θ2 is **promoted** iff, on d^B:
(a) `T2_s0` − `T0_N_c0` ≤ −5; (b) ≤ −3 SE; (c) `T2_s0` − `T2c_s0` < −1 SE (better than the control);
(d) replication: `T2_s1` − `T0_N_c1` ≤ −2.5 with the same sign and the two-chain mean ≤ −5; (e) the guards of §4.4
passed for `T2_s0` − `T0_N_c0` and for `T2_s1` − `T0_N_c1`.
Promotion (a model statement) and P3 (the mechanism) are separate, as in Track B: a promoted Θ2 whose P3 does not
count is promoted as a model and "the θ-dependence at the entrance is not shown".

### 4.4 Guards, and the back-face exploit

Each guard column is its own metric: own table, never one column or one delta with the report metric or with the
headline. Verdicts are three-valued: *passed* (passed and resolved at 2 SE), *failed* (failed and resolved),
*undecided* (not resolved). A guard set is failed if one guard failed, passed if all passed, otherwise
"undecided — Gate 2c".

| Guard | Statistic (arm − comparator) | Passes iff |
|---|---|---|
| G-bulk | margin d^B − 0.5·d^R\|S (`stats.guard_persistence`) | mean d^R\|S < 0, mean d^B < 0, mean margin ≤ 0. Read for this track in both directions: a failed margin says that more than half of the report-metric gain lies outside the bulk |
| G-K | margin d^K − 0.5·d^R | as registered |
| G-region | hit term of `flagged*` − 0.5·d^R | mean d^R < 0 and mean margin ≥ 0 (at most half of the gain from deep or border hits). The line with `flagged` (including `low_abar`) is printed beside it and does not govern: the cells with stored acceptance ≤ 0.3 are the entrance cells that this track models explicitly and that lie inside the bulk region; this is the waiver line of Track A, registered here before any run |
| G-mass | per-event monitors, paired: beyond z_b, last ring, first / last z-bin, outside the bulk region | reported; thresholds only through X1 |
| **X1** (trained arms, against the Θ0 start of the chain) | mean over S of m_e(arm) − m_e(start) | **fails** iff the mean exceeds +10 % of the start's mean mass beyond z_b on S, at ≥ 2 SE |
| **X2** (trained arms, against the Θ0 start) | hit term of the class `behind`, all events | **fails** iff ≤ −1 and ≤ −2 SE |

- For X1 and X2 the verdict is formed on the distance to the threshold: *failed* iff beyond it by ≥ 2 SE, *passed*
  iff inside it by ≥ 2 SE, *undecided* otherwise. G-bulk, G-K and G-region ask where a report-metric gain comes
  from: their verdicts are formed when the report-metric difference of the comparison (d^R; d^R|S for G-bulk) is
  negative at 2 SE. Otherwise the table prints "no report-metric gain to guard" (a verdict on a comparison without
  a gain carries no meaning: PLAN §28, §29); if the headline of such a comparison nevertheless counts, its guard set
  is undecided and goes to Gate 2c. G-K, taken on the report metric of the same pair of maps, also serves as the
  Jensen check of the headline: the bias is a property of the two maps and of K, and the bulk metric uses the same K.
- **Sizes behind the thresholds** (design numbers, training events, stand-in). The events of S hold 7·10⁻⁴ of their
  energy behind z_b (validation: 6.5·10⁻⁴; 1,412 events with such a hit); the probe (density × 10 behind the nominal
  back face) gains −12.3 ± 1.7 on the report metric — −5.3 per unit of ln Λ, without bound — and nothing on the
  bulk metric beyond rounding. A mass rise of 10 % can therefore fake at most about 0.5; a `behind` term of −1 is
  a density rise of about 20 % there.
- **A trained arm that fails X1, X2 or G-bulk is exploit-flagged**: it is not admissible as finalist, and its
  report-metric number is printed only in the monitor table with the flag, in no sentence.
- **Zero-training arms** have no fitted parameter and cannot learn the exploit; for them X1 and X2 are printed, not
  applied. Expected for Θ0 (design numbers): mass beyond z_b on S 0.0020 → 0.0026 (+34 %, because the events with
  z_b inside the grid are the low-θ events, whose acceptance at depth is above the training mean), `behind` term
  −2.6 ± 0.4 of −613.5 ± 22.6. Audit, geometry arm: −3.4 ± 0.3 of −993.3.
- **Positive control.** `Tx_N_c0` must be exploit-flagged by X1, X2, G-bulk and G-region (S13). If it is not, the
  guard code is wrong: hard stop.
- **How the report-metric number is shown without becoming the claim.** (i) The headline table holds d^B only.
  (ii) The report metric has its own table directly after it, with a fixed column set: d^R (all events), d^R|S,
  the `behind` term, the normalisation term, mass beyond z_b (arm and comparator; mean, maximum, events above 0.5),
  the short-event row (mean, median, number of events worse). Its caption carries the sentence: "For a model that
  knows θ the report metric is not a proper score: mass behind the flat cut z_b is not counted in M_e. These numbers
  are shown for continuity with the θ-blind tables; they are not the result of the track." (iii) In running text a
  report-metric number of this track appears only in brackets after the bulk number, labelled. (iv) No number of
  this track is placed in a θ-blind table, column, figure panel or delta, in either direction.

### 4.5 The θ finalist

"The θ finalist" is the single conditioned model with inputs (p, θ) that is carried to the locked test evaluation,
in its own table: a frozen θ-blind finalist with the table T, with or without the trained entrance network.

1. **Candidate rungs, fixed now:** Θ0-N, Θ0-F, Θ2. Never candidates: Θ1-diag, Θ1-naive, the sensitivity rows, Θ2c,
   Θ3, Θ3c, Θx, every negative control, every EMA row, every geometry-arm row (other inputs, own table).
2. **Admissible:** Θ0-N iff P1 counts and its guards are not failed; Θ0-F iff P2 counts and its guards are not
   failed; Θ2 iff promoted (§4.3). For a rung with an undecided guard the selection waits for Gate 2c.
3. **1-SE rule on the headline arrays** (bulk NLL on S, the same events for all candidates), per chain, with
   `stats.one_se_select`: best = lowest mean; eligible = within one paired SE of the best. A rung is eligible iff it
   is eligible on both chains. **The finalist is the eligible rung with the fewest fitted constants** (Θ0-F: those of
   F*; Θ0-N: 3,841; Θ2: 4,466; the tables Ā and T hold no fitted constant and are named in the row). The frozen
   object is its chain-0 instance.
4. No admissible rung: no θ finalist. No rung eligible on both chains: no automatic selection; the two tables go to
   the user.
5. Selection uses validation only. For the test claim the validation gain of the finalist is corrected with
   `stats.winners_curse_correction` over the admissible candidates (at most three).

Expected: Θ0-F is not within 1 SE of Θ0-N (the audit's stand-ins differ by +25.5 ± 2.9 inside the arm), so the
finalist is Θ0-N unless Θ2 is promoted.

### 4.6 What makes Θ3 "diagnostic only", operationally

1. Its two rows carry class D and the flag `never_finalist`; the candidate set of §4.5 is a constant of the report
   code and the selection function raises on any other name.
2. It runs after the Θ2 fits and cannot change them; its recipe is pinned with the others.
3. It has no test row: `LOCK.json` lists it under `not_scored_on_test`, and the final run scores only listed rows.
4. Its report-metric number appears only in the monitor table.
5. Its reading is fixed: d^B of `T3_s0` − `T3c_s0` is the θ-dependence in the bulk that an unrestricted network
   finds in 6,000 steps beyond Θ0 — a lower bound on what exists and the reference for what Θ2 leaves out
   (compared with d^B of `T2_s0` − `T2c_s0`). Whether it learned the exploit is read from d^R|S − d^B of
   `T3_s0` − `T3c_s0` and from X1 and X2 of `T3_s0` and of `T3c_s0`, each against `T0_N_c0`. `T3c_s0` − `T0_N_c0`
   shows what refitting the base under the Θ0 factor is worth. One seed: no replication, no "counts".

### 4.7 Secondary columns (pre-registered, never selection criteria)

For every row of class P, C and D: the reporting strata of §1.1, separately for d^B (own table) and d^R (own
table); the short-event row; the hit term by class and the normalisation term; the G-mass monitors. For Θ2 − Θ2c in
addition: the learned term g·f_ψ as a function of u at fixed cells (figure), and d^B by θ quintile.

---

## 5. Negative and positive controls

Permutations, fixed: `rng = np.random.default_rng(20261126)`; π₁ = `rng.permutation(N_val)`; then π₂ = the identity
with, for each validation θ quintile in turn, its indices permuted by `rng.permutation` (quintile edges
`np.quantile(θ_val, [0, 0.2, 0.4, 0.6, 0.8, 1])`, class `clip(searchsorted(edges[1:-1], θ, side="right"), 0, 4)`; the
audit's code; fixed points are counted and printed).

| Control | Row | Reading; the reading fails if |
|---|---|---|
| another event's θ | `NC1_*`: Θ0 with θ_π₁(e) | the Θ0 gain belongs to the event's own angle; fails if `NC1` − base ≤ −5 at 3 SE (a random template still gains) or if `T0` − `NC1` is not ≤ −5 at 3 SE |
| θ permuted inside quintiles | `NC2_*`: Θ0 with θ_π₂(e) | the gain needs θ at a resolution finer than a quintile; fails if `T0` − `NC2` is not ≤ −5 at 3 SE |
| the angle removed from the trained arm | `T2c_s*` (trained) | P3 |
| the angle scrambled in the trained arm | `NC3_s*`: `T2_s*` with u_π₁(e), T with the event's own θ | fails if Θ2 is promoted and `T2` − `NC3` is not negative at 2 SE |
| geometry of another event | `GNC1_*`, `GNC2_*`: G with A_π₁(e), A_π₂(e) | as the audit: both must lose against the base |
| exploit probe (positive) | `Tx_N_c0` | §4.4 |

A failed reading is reported as measured, goes to Gate 2c, and withdraws the corresponding sentence of §6.2.

---

## 6. What a result may be called

### 6.1 What the gains mean

- A θ-blind map describes the energy distribution averaged over where the detector ends. In 36 % of the validation
  events the shower axis leaves through a side face or into the beam hole before the back face; for them the map puts
  mass where this event has no detector, and the metric charges for it ("acceptance is the model's job").
- **Θ0 removes the part of that mismatch which θ determines** — the mean position of the side faces and of the hole
  at that incidence angle, averaged over azimuth and entry position of the training sample. The geometry arm removes
  it event by event. Neither fits a parameter; the frozen map of the shower is unchanged.
- The gain therefore measures **information about this detector's boundary in this sample's angular distribution**.
  It would be different for another lateral size, another beam spot or another θ range. It is **not** a better model
  of the shower shape ρ(z′, r | p), and it is not a statement about the physics of hadronic showers.
- The θ-blind tables answer "which map describes the leak-averaged energy distribution best under the report
  metric". This track answers "how much of the remaining NLL is detector acceptance that the incidence angle (or the
  full entry geometry) determines". The two are different questions with different inputs: their numbers are never
  put in one table, column, sum, ratio or delta.
- A gain of Θ2 over Θ0 is a θ-dependence of the first 300 mm that the mean acceptance does not describe. Two effects
  can produce it and the arm does not separate them: the 1/cos θ path length in the front material, and the
  θ-dependence of the frame origin itself (the centroid of the first hit layer; AUDIT §4.4, item 10).

### 6.2 Sentences the report may use (numbers from the H200 tables; the labels are part of the sentence)

- "With the incidence angle as an additional input and no fitted parameter, the bulk-restricted NLL of the frozen
  network (closed form) improves by … ± … on the … events with z_b ≥ 1221 mm (report metric, in brackets: …; of
  which … from hits behind the back-face cut)."
- "This gain is the mean acceptance of the side faces and of the beam hole at the event's angle; … % of it comes
  from the … % of events whose axis leaves through a side face or the hole."
- "The same factor built from another event's angle loses … against the θ-blind map."
- "With azimuth and entry position as well, the geometry arm gives … (hit-seeded frame origin) and … (kinematics
  only)."
- If P3 counts and Θ2 is promoted: "A trained correction of the first 300 mm that knows θ adds … to Θ0; the same
  network without the angle adds …." If Θ2 is promoted and P3 does not count: the first half only, followed by "a
  θ-dependence of the entrance region is not shown".
- "An unrestricted (p, θ) network gains … on the report metric and … in the bulk; mass behind the back-face cut
  rose from … to …" (the exploit, as a diagnostic).
- "The order of the two frozen finalists is unchanged inside the arm: … ± …."

### 6.3 Sentences the report may not use

- Any comparison of a number of this track with a θ-blind delta: "beats / improves on the MLP (the benchmark, the
  formula) by …", "a gain x times the formula − MLP gap", a θ row in a θ-blind table.
- "A better description of the shower", "the shower depends on θ" for Θ0 or the geometry arm.
- The report-metric number as the leading figure of a result; a report-metric number of an exploit-flagged arm.
- "1/cos θ path length in the front plate" as the established cause of a Θ2 gain.
- "Θ3" as a result, a candidate or a bound from above.
- "Parameter-free" for the geometry arm without "the frame origin is the event's own first-layer centroid".
- "Additive" for the gains of K = 64 training and of this track without the table of §6.4.

### 6.4 Remark C5 of the Track B gate: the K = 64 gain and this track need not add

The K = 64 gain of the frozen network sits in side-leaking events (−23 against +2.2 for contained events), the
events for which a θ-blind map is least adequate. Pre-registered table, own table, exploratory, no rule: for the
network (N* against its K = 16 twin `B2a`) and for the closed form (F* against `A11`), per chain,

| Quantity | Definition |
|---|---|
| D_blind | base − twin (registered, report metric: network −4.37 ± 1.02 / −4.61 ± 1.05; closed form −4.76 ± 0.94 / −4.79 ± 0.98) |
| D_Θ0 | Θ0[base] − Θ0[twin] |
| D_G | G[base] − G[twin] |
| interaction | D_Θ0 − D_blind and D_G − D_blind, paired per event |

each on the report metric (all events, contained, side-leaking), and — in a separate table — on the bulk metric.
The report states the K = 64 gain inside the arm and outside it; it gives a sum of "the θ gain" and "the K = 64
gain" only if the interaction is zero within 2 SE, and otherwise the decomposition in both orders.

---

## 7. Data and provenance on the machine of record

### 7.1 What the H200 has and what it lacks

It has: the train/val cache with θ, φ, z_b, R and the hits of training and validation events; the frozen objects
with their registered arrays; the reference set. It lacks, and needs for this track:

| File (path relative to `shape-form-martin/`) | Bytes | SHA-256 | Content | Needed for |
|---|---|---|---|---|
| `cache/pion_s1_geometry_trainval.pt` | 3,392,685 | `a82a31186d5e3964245e8ccb8b7685175f743e1a62f87c5be167ee8fe0b4220a` | frame origins (float64) and event numbers of the 69,783 training and 14,950 validation events; no test event | T and Ā (training origins); the geometry arm and the `axis_exit` strata (validation origins) |
| `cache/pion_s1_geometry_trainval.json` | 1,659 | `5e044e5bd74e24a5d1f4b9cc2c172f33d8d9612fed56bdf42b67e45f817c9070` | its sidecar (holds the hash above) | `geometry.load_origins(check_sha=True)` |
| `results/m2c_theta/geometry/explore/train_columns.npz` | 210,778 | `ba4b16915c12e76f712cb3191d286c543386a1c09a84403ac1061faaedd62d3c` | the 8,752 cell columns seen in training hits | S3, S6; five tests of `tests/test_geometry.py` |
| `results/m2c_theta/geometry/arrays/abar_train.npz` | 123,614 | `be3b740b1c3c667241d1bc9a6335d21702fd50ed0e5443929844ab407ce5ee7f` | the laptop's training means (audit) | S4, comparison target only |
| `results/m2c_theta/geometry/arrays/abar_train_by_theta.npz` | 1,215,587 | `33b6d6e5bad10545834f7853a9a55c0ae6fe621c08dc37d196af7ea75b5f62c0` | the laptop's 64-bin table (audit) | S4, comparison target only |

- The origin file was built on the laptop from training and validation rows of the raw table only (pushed-down
  filter on the event numbers; `GEOMETRY.md` §6). It is an **input**: it goes to its live path under `cache/` (the
  one place the pristine clone may hold untracked files). The other three are **laptop records**: they go to the
  quarantine folder and are read through `sfm.provenance.laptop_record`, hash-verified against `transfer/SHA256SUMS`.
- All five enter the transfer manifest (`scripts/make_transfer_package.py`: the origin pair in the input list, the
  three records in the laptop-records list) and `SHA256SUMS`; `verify` must still report the eight deferred files
  absent. The code (`src/sfm/geometry.py`, its tests, everything of §10) arrives by `git pull`.
- **Integrity on the H200 without the raw table**: check S3. It is strong: with the shipped origins every one of
  the 23.6 million cached hit centres of training and validation lands within 1.7·10⁻⁴ mm of a known cell column
  and of a layer centre (design number); a wrong origin cannot do that on a lattice with module gaps.
- **Tables of record.** Ā (all variants) and T are computed on the H200 with `geometry.acceptance` from the shipped
  training origins, saved once under the machine directory with a JSON record (edges, node positions, counts,
  constants, array hashes, origin-file hash, `geometry.py` hash), never overwritten, and named by hash in every row
  that uses them and in `LOCK.json`.

### 7.2 What the final test run will need

- **The θ finalist needs no origin.** Θ0 and Θ2 use the test event's θ (in the test cache) and the training-derived
  tables. Its reporting strata on test use the Track A/B definition (θ, φ, z_b).
- **The geometry arm needs the test events' origins, which exist nowhere.** They can only be made from the raw
  table, which reaches the H200 after Gate 2c with the other deferred files. Proposed (open question Q2):
  `final_test.py` computes them with `geometry.origins_from_parquet(test event numbers)` — the pushed-down filter,
  returning rows of the requested events only — after its stop-rule first step and **after every θ-blind and θ
  finalist row has been scored and written**, inside the same process and under the same test-access log line;
  check S3 is repeated for the test events (O_z identity; every test-cache hit on the lattice within 0.01 mm) and a
  failure skips the geometry rows without touching the rest of the run. The origins are written to the run's output
  directory with split "test"; `save_origins` keeps refusing a test split under `cache/`.

### 7.3 Needs the user's approval

1. Copying the five files of §7.1 to the H200 (new manifest entries; the user's standing rules for that machine).
2. The geometry arm in the single test run, with the raw-table read of §7.2 — or validation only (Q2).
3. Nothing else: no test-derived file and no raw table is needed before Gate 2c.

---

## 8. Lock-file entries (`results/final/LOCK.json`, block `m2c`)

Written after the M2C report, before Gate 2c; no test access.

| Key | Content |
|---|---|
| `prereg` | path and SHA-256 of this file at the commit that froze it |
| `geometry_inputs` | SHA-256 of the origin file, of the training column list, of `src/sfm/geometry.py`; the constants f = 10⁻³, quadrature (2, 64), `front_plane = "first_hit_layer"`, `Volume("stepped")` |
| `tables` | for Ā^F, Ā^FS, Ā^FSB, the two straight-line means and T: array SHA-256 as computed on the H200; for T also the 129 edges, 128 node positions and counts; the hashes of the per-event validation acceptance arrays of the geometry arm |
| `frozen_bases` | N*₀, N*₁, F*₀, F*₁ with the hashes of §1.2 (or of the replaced F*) |
| `theta_finalist` | the rung and run name, or null; for Θ2: checkpoint SHA-256, weights SHA-256 of ψ, base weights SHA-256, `k_train = 64`, seed, training machine; hashes of its bulk, K = 64 and K = 1024 validation arrays and of the base arrays they were paired with; the trail of §4.5 (counts, promotion parts, guards, both 1-SE tables); the winner's-curse set and the corrected validation gain |
| `test_rows` | the rows below, each with its tag and its pre-registered columns |
| `not_scored_on_test` | Θ1-diag, Θ1-naive, sensitivity rows, Θ2c, Θ3, Θ3c, Θx, every negative control, every EMA row, the K = 16 twins, the benchmark rows; reason per entry |

Pre-registered rows of the test run:

| Row | Tag | Table |
|---|---|---|
| the θ finalist (chain 0) against its frozen base | `theta_finalist` | θ table (claim row; at most one) |
| the same rung on chain 1 | `non_finalist_replicate` | θ table |
| Θ0-N and Θ0-F on chain 0, where not the finalist | `non_finalist_reference` | θ table (Θ0 is applied to both frozen finalists; if Θ2 is the finalist, Θ0-N is the step of its decomposition) |
| `G_N_c0`, `G_F_c0` (subject to Q2) | `geometry_arm_primary` | geometry table (own claim rows; Holm over the two) |
| G-naive, G-line-z, G-line-k, G-all on chain 0 (subject to Q2) | `geometry_arm_secondary` | geometry table |

- Columns per row: headline d^B on the test stratum against the base's bulk array of the same run; d^R (all events)
  and d^R|S; K = 1024; mass beyond z_b (arm and base); the `behind` term; the short-event row (mean, median, number
  of events worse); every number also without the test event below the training momentum range (0.0734 GeV).
- A row whose tag is not `theta_finalist` or `geometry_arm_primary` enters no claim sentence and no Holm correction;
  no M2C row enters the Holm correction of the θ-blind finalists. Gate 2c and Gate 3 check this from the tags.
- Claim rule for the θ finalist (PLAN §8, on the headline): the test d^B negative by ≥ 3 SE and consistent within
  2 SE with the selection-corrected validation d^B.

---

## 9. Reconciliation with AUDIT §4.3, PLAN §17.11 and the later decisions

| Item as registered at Milestone 1 (AUDIT §4.3) | Status here | Basis |
|---|---|---|
| Own harness `forward(lnp, aux)`, own tables | kept; plus the tag field `inputs` and a refusal in `check_pairable` | §4.1, S8 |
| N* = the frozen best θ-blind network | N* = `B2b_s0_x2`; the closed form F* joins for the zero-training arms | U5, U8 |
| Headline G-bulk on S with `Bulk(1150, 1, short="raise")`; short events in their own row; report metric and mass beyond z_b beside it; every number for contained and side-leaking events | kept; the strata definition is fixed (§1.1); X1, X2 and the `behind` term added | U6, §4.4 |
| Training of the trained arms: T_B with **K = 16**, seeds 0 and 1, start = N* | **K = 64** (D6). Seeds 0 and 1 on chains 0 and 1 (interpretation I5). Start = Θ0 on N*, base frozen for Θ2 (I2) | PLAN §32 D6 |
| "Θ0": N* unchanged under the Θ evaluation, reference | now check S1 (pass-through identity). The name Θ0 is reassigned to the zero-training θ arm | PLAN §17.11 |
| Θ1a-0: naive front acceptance from `event_slab`, floor 10⁻⁶, expected −155 | superseded: a loss on the stand-in (+42.6 ± 4.3). Kept as the labelled zero-training row Θ1-naive (floor 10⁻³, library quadrature, checked against `event_slab` in S5) | PLAN §17.3, §17.11 |
| Θ1a: the same, network fine-tuned | not run | PLAN §17.11 |
| Θ1b-0 / Θ1b: front and lateral faces of the box from θ, φ and the absolute origin | became the zero-training geometry arm: stepped outline with hole instead of the box, ratio form, true origin from the shipped file, straight-line rows labelled; never trained | PLAN §14, §17.3, §17.11 |
| Θ2: Θ1 + gated correction, MLP 20 → 16 → 16 → 1, zero-initialised output, 625 parameters | architecture kept; on top of Θ0 instead of Θ1; K = 64; base frozen; control Θ2c and control N3 added | PLAN §17.11; I2, I4 |
| Θ3: u as an ungated input of FieldNet(32, 4), `kl_warm_start` to N*, run once, +32 | diagnostic kept; on top of Θ0 so that it measures the residual; exact zero-initialised extension instead of the KL warm start (B6 showed that route can miss its target; exactness is available here); control Θ3c; the probe Θx | PLAN §17.11; I3 |
| "Θ1b with the straight-line origin must not be run before the cache stores the absolute origin" | resolved by the audit: origin file; the straight-line rows are secondary rows | `GEOMETRY.md` §2 |
| "Gate 2c should re-derive the lateral-face acceptance with the front-face one" | kept: S5, S6, S7 and §10.3 | PLAN §8 |
| Expectation of the track 0.006–0.012 nat (PLAN §6) | withdrawn by the user; expectations of §2.4 | PLAN §17.11 |

Interpretations and additions of this document (each is listed for the user in the hand-over; I2, I7 and I9 are
also open questions):

| # | Point | Choice | Why |
|---|---|---|---|
| I1 | "Θ bin (smooth or finely binned)" | 128 equal-count nodes, linear interpolation in cos θ | chosen on held-out training events by a rule fixed beforehand (§12.1); the audit's 64 hard bins are 4.1 ± 1.3 worse there; hard-64 and hard-256 stay as sensitivity rows |
| I2 | Θ2 "trained on top of Θ0" | only the 625 gate weights are trained; N* stays frozen | the finalist-eligible arm keeps the frozen finalist as one hashed object; no continued-training term by construction; a trained base under a θ-dependent factor has a handle on the back-face exploit, a gated term has none. What a trained base gives is measured by Θ3c |
| I3 | Θ3 | on top of Θ0, all weights trained, with its own control | "bounds residual θ-dependence" needs the Θ0 factor in place; an ungated network without it would have to learn the side faces from hits |
| I4 | Controls beyond the audit's two | Θ2c, N3, Θx, Θ3c | separation of a θ effect from added capacity and from continued training; a positive case for the monitors |
| I5 | Replication | chain-wise: seed 1 arms are built on the replicate base | the Track A precedent; an independent base makes the replicate independent |
| I6 | Input of the trained arms | 10·u | conditioning only; the function class is that of u |
| I7 | G-region | governing class `flagged*`; `flagged` printed | §4.4 |
| I8 | T_Θ | `deterministic = True`; convergence from window means | reproducible fits; Gate 1 Track B remark C3 |
| I9 | Geometry arm | headline G-bulk as for the θ track; all-faces row kept; straight-line row in two variants (with z_b; kinematics only) | finding 9 applies to every θ-aware map; the audit recommended the all-faces row; "no hit information" holds strictly only without z_b |
| I10 | Report-metric numbers of conditioned arms | `sfm.metric` on the fold points of `common.test_nll`, certified by S1 | `common.test_nll` takes `forward(lnp)` only, and that is the mechanical barrier between the harnesses |
| I11 | Θ1-diag | exact front acceptance of the event's θ | it is a function of θ alone |
| I12 | Promotion of Θ2 | the Track B promotion rule with Θ0 as reference and Θ2c as control | U11 |
| I13 | "A constant acceptance reproduces the array bit for bit" | bit identity for the pass-through (S1) and for step 0 (S9); a tolerance for the unit factor (S2) | one more `log_softmax` changes the last bits |
| I14 | Closed-form arms | none is trained; Θ0 and the geometry arm are applied to F* without a fit | U5 names no trained closed-form arm; U7 has no object in this list and binds any later addition (Q6) |

---

## 10. Build list for the engineering worker

Guardrails of PLAN §10 and §30 apply (test split locked; no recursive content search over the campaign folder;
`cache/`, `results/m0_parity/`, `shape-form-proton/` never walked; laptop limits; hard stops on the H200; explicit
staging). Nothing below may read a validation likelihood to choose a constant.

### 10.1 Code

| # | Item | Content | Section |
|---|---|---|---|
| B1 | `configs/m2c/frozen.json` | names and hashes of N*₀, N*₁, F*₀, F*₁, the twins; `closed_form_finalist` as a named parameter | §1.2 |
| B2 | `src/sfm/conditioned.py` — tables | `build_tables` (Ā variants, T with edges, node positions, counts; H200; saved once with a JSON record and hashes), `load_tables` (hash-checked), `theta_template(theta)` (interpolation of §1.4), the hard-bin variants; the per-event acceptance arrays of the validation events used by the geometry arm are saved once as node counts (uint16) with their hashes in the same record | §1.4, §7.1 |
| B3 | `src/sfm/conditioned.py` — maps | one shared function for the pre-softmax Θ0 map ℓ^Θ0; `theta_aux(theta)` (θ only); zero-training map builders for §2.1 and §2.3 on top of `geometry.apply_acceptance`; the probe; the permutations of §5 | §1.5, §2.1, §2.3, §5 |
| B4 | `src/sfm/conditioned.py` — models | `Theta2(base, tables, mask)`, `Theta3(base, tables, mask)` with `forward(lnp, aux)` (aux required, no default), zero initialisation, `n_params()` returning frozen, trained and inert counts; factories and `load_run` support | §2.2 |
| B5 | `src/sfm/train.py` | optional per-event `aux` for the training and validation loops (`model(b.lnp, aux[idx])`, the NLL through `metric.event_nll` with the precomputed log P); with `aux=None` the existing path is bit-identical | §2.2 |
| B6 | `src/sfm/provenance.py`, `src/sfm/registry.py` | tag field `inputs`; `registry.evaluate_conditioned` (stages `m2c_theta`, `m2c_geom` only; arrays K = 64, bulk, K = 1024, hit classes including `behind`, normalisation term, mass monitors; row fields `inputs`, `base`, table hashes); the one cross-boundary delta function; `registry.evaluate`, `select_1se` and the θ-blind reports refuse conditioned rows and models | §4.1, S8 |
| B7 | `scripts/run_m2c.py` | phases `verify` (frozen objects, shipped files, pins) → `tables` → `checks` (S1–S8, S11) → `zero_theta` (with S13) → `zero_geom` → `fit_theta2` (S9, S10, S12, S14; four fits) → `fit_theta3` (the same checks; two fits) → `converge` → `guards` → `report`; `--list`; recipes pinned in `configs/m2c/list_recipes.json`; smoke mode under its own stage; hard stops; divergence records | §2.4, §3, §4.1 |
| B8 | `scripts/run_m2c_report.py` | the rules of §4 applied mechanically; tables of §10.2; `RESULTS_m2c.md`, `results_m2c.json`; CPU only | §4, §5, §6.4 |
| B9 | `scripts/make_transfer_package.py` | the five files of §7.1 in the manifest and `SHA256SUMS` | §7.1 |
| B10 | `LOCK.json` writer and `final_test.py` (E8) | block `m2c` and the rows and tags of §8; the origin step of §7.2 if approved | §7.2, §8 |

### 10.2 Report tables (each traceable to a rule; bulk, report-metric and guard numbers never share a table)

1. Checks S1–S14 with measured values.
2. Headline, θ track: d^B per row and chain; "counts"; promotion parts (a)–(e). (§4.2, §4.3)
3. Report metric, θ track, with the fixed caption. (§4.4)
4. Guards: G-bulk, G-K, G-region (`flagged*`, and `flagged` beside it), G-mass, X1, X2, three-valued. (§4.4)
5. Finalist trail: admissibility, the two 1-SE tables, the selection. (§4.5)
6. Controls with their readings. (§5)
7. Diagnostics: Θ1-diag, Θ3 with its reading, the sensitivity rows, the audit reconciliation rows. (§2.4, §4.6)
8. Secondary strata, bulk and report metric separately. (§4.7)
9. Additivity table. (§6.4)
10. Geometry arm: the same tables 2–4, 6, 8 under the fixed title, and the information ladder. (§2.3)

### 10.3 Tests, and the checks a reviewer will run

Unit tests (`tests/test_conditioned.py`, `tests/test_run_m2c.py`; synthetic data unless stated):
- interpolation of §1.4: node values reproduced at the node positions, linear between, constant outside; edges and
  counts on a synthetic θ sample; recombination identity;
- `apply_acceptance` paths: unit factor, floor, ratio against naive; the shared ℓ^Θ0 used by Θ0, Θ2 and Θ3;
- Θ2 and Θ3: parameter counts 625 and 3,873; zero initialisation gives the Θ0 map bit for bit; mask m = 0 gives zero
  gradient on the u weights; the base weights do not change in an optimiser step of Θ2;
- inputs (S8 i–iii) and tags (S8 iv); `registry.evaluate` refuses a model that needs aux; the candidate set of the
  finalist rule refuses other names;
- `train.fit` with `aux=None` reproduces the existing tests unchanged; with a model that ignores aux, the weights
  equal those of a fit without aux;
- rules of §4 on constructed arrays: counts, promotion, three-valued guards, X1, X2, the 1-SE rule over two chains;
- the probe on a synthetic map: bulk value unchanged, report metric lower by ln 10 × the energy behind z_b.

A reviewer (Gate 2c) will, independently of the worker's code:
- R1 re-derive the front-face acceptance in closed form and compare it with the library on a sample; integrate
  A^FS by brute force for a sample of events with a point test that does not use the outline constants;
- R2 recompute T and Ā on the laptop from the origin file for a sample of nodes and compare with the H200 tables
  (per cell within 3·10⁻⁵ for a node of T and 10⁻⁵ for Ā: devices differ by single quadrature nodes, S4);
- R3 recompute every Δ ± SE, every "counts", the promotion parts, the guards and the 1-SE tables from the copied
  per-event arrays;
- R4 recompute, on the laptop with the emulated H200 stream and the H200's tables, the K = 64 and bulk arrays of
  `T0_N_c0`, `T0_F_c0` and of the θ finalist (criterion: every event within 10⁻⁴, mean within 10⁻⁶; on a GPU); the
  same for `G_N_c0` with the H200's per-event acceptance arrays (B2). If those are recomputed on the laptop instead,
  single quadrature nodes can differ between devices: the mean must still agree within 10⁻⁶, and the events beyond
  10⁻⁴ are listed and must number fewer than 1 %;
- R5 verify S1, S9 and S12 from the stored hashes; verify that the frozen objects are those of §1.2;
- R6 check that no M2C array or row is read by a θ-blind table and that no M2C table holds a θ-blind delta;
- R7 check the probe: bulk invariance, tripped monitors; and the mass beyond z_b of every arm;
- R8 check that the origin file on the H200 has the hash of §7.1, that S3 passed there, and that the eight deferred
  files were absent.

---

## 11. Open questions for the user

**Q1 — Θ2: is the frozen network kept frozen?** "Trained on top of Θ0" does not say whether the 3,841 base weights
move. AUDIT §4.3 had implied a fine-tuned base.

| Option | Consequence |
|---|---|
| **a — base frozen, 625 gate weights trained (recommended; as written)** | the θ finalist stays "frozen finalist + table + entrance network"; no continued-training term; no handle on the back-face exploit. What a moving base would add is still measured, as a diagnostic (`T3c_s0`) |
| b — base and gate trained together | closer to the Milestone 1 wording; needs a continued-training control (base trained under Θ0 without the gate, two seeds: two more fits) and the exploit rule on every arm; the finalist would no longer contain the frozen network |

**Q2 — Is the geometry arm scored in the single test run?** It needs the test events' frame origins, which can
only be made from the raw table on the H200 after Gate 2c (§7.2).

| Option | Consequence |
|---|---|
| **a — yes, last step of `final_test.py`, isolated (recommended)** | the geometry table gets test numbers; one read of the raw table for the test events inside the logged final run; a failure there cannot touch the θ-blind or θ rows |
| b — validation only | no raw-table read for test events; the geometry table carries validation numbers and says so |

**Q3 — Copy the five files of §7.1 to the H200** (3.4 MB of origins of training and validation events, the column
list, two audit arrays as comparison targets). Recommended: yes; without the origin file neither Θ0 nor the geometry
arm can be computed there.

**Q4 — G-region for this track.** The registered class `flagged` contains the cells with stored acceptance ≤ 0.3,
which are the entrance cells this track models; Track A needed a waiver there. Recommended: the governing line is
`flagged*` (deep and border hits), registered now, with `flagged` printed beside it (I7). Alternative: keep
`flagged` and decide on a waiver once the numbers exist.

**Q5 — Geometry arm: headline and secondary rows (I9).** Recommended: G-bulk as headline, as for the θ track; the
all-faces row kept; the straight-line row in both variants, labelled "uses the depth of the first hit layer" and
"kinematics only". Alternative: the report metric as the leading column, as in the audit's draft table.

**Q6 — Optional closed-form arms, not in the user's list and not registered here.** (i) The detector-frame halo of
A11k evaluated at the event's θ instead of the θ-average (zero new constants; needs a per-event halo in
`sfm.families`). (ii) F* refitted under the Θ0 factor at K = 64 with a K-matched continued-training control (four
fits): it would show whether the fitted coefficients are leak-averaged. Recommended: neither now; if wanted, as an
amendment before the first M2C run.

---

## 12. Design computations behind this document

Laptop CPU, four threads, under a 4 GB cap, no GPU; the train/val cache and the origin file only; the raw table,
the test cache and every test-derived file were not opened. Stand-in model `mlp_std`; fold points of a CPU generator
(seed 12345, K = 64). The scripts (`d1_stats.py`, `d2_cv.py`, `d3_data.py`, `d4_origin_check.py`, `d5_parts.py`,
`d6_table_check.py`) and their outputs are in the session's scratch directory and are named in the hand-over
report; they are not part of the repository. They ran on 28 November 2026; the scratch directory was cleared
afterwards, the scripts were written again and re-run on 3 December 2026, and every number below was reproduced
to the digits given.

### 12.1 The estimator of T (held-out training events)

8,192 randomly drawn training events E were held out; every template was built from the other 61,591; the Θ0-type
map was scored on E. **Rule, fixed before the numbers were looked at:** best = lowest mean bulk NLL on E; among the
estimators within one paired SE of the best, the fewest nodes; at equal node number hard binning if it is within
one SE, otherwise interpolation. Bins either equal-count in θ (uniform in cos θ, as the sample is) or of equal
width in tan θ (equal steps of the entry radius).

| Estimator (equal-count bins) | Δ against the base, bulk (n = 8,116) | against the best |
|---|---|---|
| hard 8 / 16 / 32 | −454.9 / −540.6 / −569.5 | +126.7 ± 9.0 / +41.0 ± 4.7 / +12.1 ± 2.4 |
| hard 64 (the audit's construct) | −577.1 ± 22.3 | +4.5 ± 1.6 |
| hard 128 | −579.6 ± 22.3 | +1.93 ± 0.98 |
| hard 256 (best) | −581.5 ± 22.3 | 0 |
| linear 32 / 64 | −576.2 / −580.4 | +5.4 ± 1.4 / +1.11 ± 1.04 |
| **linear 128 (chosen)** | **−581.1 ± 22.3** | **+0.42 ± 0.88** |
| linear 256 | −581.1 ± 22.3 | +0.5 ± 0.6 |

- Within one SE of the best: hard 256, linear 256, linear 128, and their tan θ counterparts. Fewest nodes: 128;
  hard 128 is not within one SE, hence linear 128. Linear 64 misses the criterion by 0.07; against it linear 128 is
  −0.7 ± 0.5. The choice between the two is immaterial for every number of the track (under 1 in about 580) and was
  made by the rule, not by judgement.
- Equal-count against equal-width in tan θ at linear 128: +0.2 ± 0.4, not resolved; equal-count is taken (the same
  number of training events behind every node, 545–546 with the full sample, against between about 30 and 700).
  This tie-break was not part of the rule fixed beforehand; it was made on the stated ground, with the two
  estimators indistinguishable.
- Chosen against the audit's construct: −4.1 ± 1.3. On the report metric (n = 8,192): linear 128 −617.5 ± 22.6,
  hard 64 −613.1 ± 22.7.
- For orientation, same events: per-event front + side acceptance (the geometry arm) −938.5 ± 29.0 bulk,
  −981.4 ± 29.3 report metric; per-event front face −0.2 ± 1.6.

### 12.2 Other design numbers

| Quantity | Value |
|---|---|
| θ range, training / validation | 0.05239 … 0.62831 / 0.05380 … 0.62832 rad; uniform in cos θ; φ uniform; 1 validation event outside the training range |
| z_b of a first-layer start | 1219.75 mm / cos θ (67,905 of 69,783 training events; agreement 2·10⁻⁴ mm): for 97 % of the events z_b is a function of θ — the handle of the exploit |
| unit-factor identity (S2) | max 5.7·10⁻⁶ nat per event, mean 4·10⁻⁹ |
| probe (density × 10 behind the nominal back face), against its Θ0-type start | report metric −12.3 ± 1.7; bulk +0.00015 ± 0.00013 (max 5.7·10⁻⁶ nat per event); `behind` term −12.6 ± 1.5; `flagged*` margin −8.2 ± 0.8 (fails G-region); mass beyond z_b on S 0.0026 → 0.0241 |
| mass beyond z_b on S: base / Θ0-type / per-event FS | 0.00197 / 0.00264 / 0.00266 (all events: 0.00294 / 0.00368 / 0.00368) |
| energy fraction behind z_b (hit centres): S / short / all | training 7.2·10⁻⁴ / 0.031 / 1.02·10⁻³; validation 6.5·10⁻⁴ / 0.034 / 1.02·10⁻³ |
| Θ0-type gain by hit class (training events, audit template): total / inner / `flagged` / `flagged*` / `behind` / normalisation | −613.5 ± 22.6 / −576.4 / −28.7 ± 2.9 / −13.0 ± 1.9 / −2.6 ± 0.4 / −8.4 ± 0.4 |
| Θ0-type gain by θ quintile (training events, report metric) | −129 ± 17, −82 ± 16, −59 ± 16, −140 ± 20, −2,655 ± 92 |
| energy at z′ < 0, first-layer starts with a contained axis (Track A/B definition), by θ quintile (training) | 1.66, 2.05, 2.67, 2.84, 4.57 % (± 0.05 … 0.20) |
| origin check without the raw table (S3) | 23.6 million hits: ≤ 1.7·10⁻⁴ mm from a column centre and from a layer centre; 0 outside the stepped volume; \|ΔO_z\| ≤ 6.1·10⁻⁵ mm |
| the audit's 64-bin table (laptop GPU) against a CPU recomputation of bins 0, 21, 42, 63 | identical edges; largest cell difference 3.6·10⁻⁶ = one quadrature node of one event (S4) |
| acceptance of one event, (2, 64), four CPU threads, machine otherwise idle | 7 ms |

---

## 13. Considered and not chosen

- **T from an exact azimuthal integral with the straight-line origin** (no training events needed): it ignores the
  measured displacement of the true origin (per event 96 ± 14 worse in the audit) and the late starts; the user's
  definition is the training mean.
- **Leave-one-out tables for training events**: an event contributes 1/545 to its own node, as any training event
  contributes to a fitted model.
- **The template E[A_e / visible mass] instead of E[A_e]**: argued, not measured, in the audit; Θ3c absorbs the
  difference if it matters.
- **The factor on the logits instead of on log P**: equal up to a per-event constant; log P is the audited library
  path and serves both finalists.
- **Pushing per-event maps through `common.test_nll` with a cursor over the storage order**: it would make a
  conditioned model look like `forward(lnp)` and open the θ-blind harness to it.
- **A permuted u as the trained control**: adds a noise input; u ≡ 0 removes the information and nothing else. The
  permutation is used at evaluation time (N3).
- **Training on the bulk-restricted objective**: T_B is kept with only K changed; the gated arm cannot reach
  outside the bulk, and Θ3 is meant to show the exploit.
- **A learning-rate pilot**: it would select a recipe on validation.
- **`kl_warm_start` for Θ3**: an exact function-preserving start exists.
- **Reconstructing test origins from the test cache by matching the hits to the cell lattice**: no raw table
  needed, but ambiguous for events with few hits, and a reconstruction where a definition exists. The lattice is
  used as a check (S3) instead.
- **The bulk metric with `short="clip"` for the short events**: a proper score for them too, but a second
  definition of the headline; the short events stay a report-metric row as in amendment A4.

## 14. Limits

- Every expectation for a trained arm is a judgement; no θ fit has been run anywhere.
- The design numbers come from training events, a stand-in network and CPU fold points. They fix constants; they
  are not predictions for the frozen finalists on the H200 beyond their order of magnitude.
- The estimator of T was chosen with the training hits of 8,192 events and one stand-in map; T itself contains no
  hit information. Its sampling noise is common to all validation events of a node and is not part of the paired SE.
- The paired SE holds event noise only: not the run-to-run noise of a fit (one fit per seed), not the uncertainty of
  the outline (known to half a cell; `GEOMETRY.md` §1).
- The exploit rule X1, X2 was sized on one probe. A trained arm could move mass in ways the probe does not imitate;
  the bulk headline is immune by construction, the report-metric column is not.
- Θ2 − Θ2c isolates the angle as an input of the entrance network. It does not separate front-material path length
  from the θ-dependence of the frame origin.
- This file holds no host address, port, key path or home-directory path.

---

## 15. Amendments

### Amendment 1 — 5 December 2026, before job B (no trained arm of this track exists)

**State when written.** Job A ran on the machine of record on 5 Dec 2026, 12:34–12:37 UTC: tables, checks S1–S8, S11
and S13, and the 44 zero-training rows. No fit of this track has run. The two readings below were ruled by the
independent review without any result of this track (`REVIEW.md` §7) and confirmed by the user on 5 Dec 2026, after
job A and before job B; point 1 concerns trained arms only, point 2 the layout of one table.

**1. The exploit rule X2 (§4.4): the three-valued reading governs** (user decision T1 a). §4.4 states X2 twice: in
its table ("fails iff ≤ −1 and ≤ −2 SE") and in the paragraph below it. The paragraph is the rule: with the
threshold of the table (−1, in 10⁻⁴ nat per event, on the hit term of the class `behind`, all events), X2 is
**failed** iff the value lies beyond the threshold by at least 2 SE, **passed** iff it lies inside the threshold by
at least 2 SE, and **undecided** otherwise. An undecided X2 makes the guard set of the comparison undecided: no
automatic promotion or selection, and the comparison goes to Gate 2c. The two-valued verdict of the table's literal
wording is printed beside it in the guard table and decides nothing. Whatever the three-valued rule passes the
literal wording does not fail, and whatever it fails the literal wording fails. On the positive control of S13 the
two readings agree, as they must (hit term behind the back face of the probe: −12.65 ± 0.91; failed under both).

**2. The additivity table of §6.4: D_blind stays, as the one pre-registered exception, with an explicit θ-blind
label** (user decision T2 a). R6 (§10.3) and §4.4 (iv) are read "except the additivity table of §6.4". In that
table the row D_blind carries the label "θ-blind: registered arrays of the frozen object and of its K = 16 twin;
shown only to form the interaction". It is formed directly from those two registered θ-blind arrays, both of
which must belong to the set of bases certified by S1, and is used for nothing but the interaction; the two
interactions themselves are formed through the one cross-boundary function. No other table of this track holds a
θ-blind delta, and no number of this track enters a θ-blind table. This qualifies U2 (§0; `PLAN.md` §14) for this
one table only. *(Wording corrected on 5 Dec 2026, before job B: the first version of this point said that
D_blind is formed "through the one cross-boundary function"; that function refuses a θ-blind arm by design, so
D_blind is formed directly, as the review describes it. The decision is unchanged.)*

**3. For information (review ruling (iii); no decision needed).** S1 is applied to the four frozen objects and, in
addition, to the K = 16 twins and to both benchmarks (ten bases in all); the outcome for the four named objects is
recorded on its own. S4 additionally requires the 64-bin edges to equal the audit's. Both additions can only stop a
run earlier; neither changes a number or a rule outcome.

Nothing else of this document is changed.
