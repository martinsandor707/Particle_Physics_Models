"""sfm.sr.targets - the regression targets of Milestone 3 (PLAN.md section 7), written as `.npz` files that the
search process reads (``sfm.sr.search.load_target``; that process never imports torch).

The constructions are NumPy functions of maps and counts, so they are tested on synthetic inputs. The two functions
that touch events (``estimate_response``, ``hit_loglik`` / ``fisher_scores``) import torch and ``common`` on demand and
take a ``common.Showers`` object: pass the TRAINING split (``sfm.data.load_sets(("train",))``). Nothing here opens the
test split, and nothing here computes a likelihood of a candidate equation.

Target (iii) - residual (``build_residual_target``)
    y_s(c') = ln (R_s rho_T,s)(c') - ln (R_s rho_B,s)(c')  for momentum slice s and centre cell c', both maps
    evaluated at the slice momentum p_s and folded with the train-estimated, energy-weighted cell-box response
        R_s[c', c] = sum_{i in s, cell(h_i) = c'} w_i (1/K) sum_k 1{cell(h_i + R_e u_ik) = c} / W_s(c'),
        W_s(c') = sum of w_i over the training hits of the slice centred in c'.
    Teacher: probability mean of the ensemble, ln rho_T = logsumexp_m ln rho_m - ln M.
    Abscissae: the centroid of the tilted response S_s[c', c] = R_s[c', c] rho_B(c) / (R_s rho_B)(c') - the exact
    first-order point at which a correction f enters ln R(rho_B e^f) - in the search variables zt, rh; x = x(p_s)
    is identical for all rows of a slice (the gauge loss finds the slices by runs of equal x).
    Masks: z' < 1150 mm, not the first z row, not the last ring, A > 0.05, at least ``min_hits`` hits in the cell,
    standard error of the teacher mean <= 0.05 nat (skipped and flagged for a single teacher), finite values.
    Slices: p_s >= 0.0895 GeV is ENFORCED (the benchmark maps are not teachers below the training minimum).
    Sampling: ``n_per_slice`` (~650) cells per slice, fixed-size systematic sampling with inclusion probability
    pi_c proportional to omega_c^gamma (omega_c = W_s(c') / sum W_s over the masked cells; gamma = 0.5 so that tail
    cells are represented; units with pi >= 1 are taken with certainty), Horvitz-Thompson weight omega_c / pi_c.
    The residual itself is not used in the design. Gauge: y has HT-weighted mean zero per slice, so the weighted L2
    of f = 0 equals the gauge loss of f = 0 (the null loss).
    What the weights do and do not guarantee: sum_sample (omega/pi) g is an UNBIASED estimate of the linear total
    sum_cells omega g. The search loss is not such a total: the within-slice weighted variance
    sum w (e - ebar)^2 / sum w is a nonlinear function of three weighted sums (a ratio estimator), so it is
    DESIGN-CONSISTENT (asymptotically unbiased, with a bias of relative order 1 / n_eff), not unbiased.
    The effective sample size n_eff = (sum w)^2 / sum w^2 of the weights is stored per slice (``slice_n_eff``,
    and in ``meta_json``), next to the value a sample of the same size would have under strict proportionality
    (gamma = 1, ``slice_n_eff_gamma1``) and the effective number of cells of the population 1 / sum omega^2:
    Gate 2-pilot logs them (``n_eff_report`` / ``format_n_eff``).
    Seed-null (control C3): y_null = kappa [ln R rho_A - ln R rho_B] for two halves of the ensemble on the same rows
    and weights, kappa = sqrt((1/M) / (1/a + 1/b)), so that its noise variance equals that of the full teacher.
    Teacher definitions (``TEACHER_PRESETS`` / ``resolve_teacher``; STATUS.md section 17a): the teacher is a list of
    member runs with their training K. A teacher whose members are NOT independent seeds (one network, or two
    fine-tunes of one start) cannot supply its own seed variance; it is then given an independent NOISE ENSEMBLE
    (``noise_log_rho``) and the number ``noise_m_eff`` of independent seeds it averages: the seed-variance mask uses
    sd(noise members) / sqrt(m_eff) and the seed-null is built from halves of the noise ensemble with
    kappa = sqrt((1/m_eff) / (1/a + 1/b)).
    What K has to do with it: the target is a difference of MAPS folded with the linear operator R_s - the K -> inf
    limit of the detector fold. The number of fold points used to ESTIMATE R_s only sets its Monte Carlo noise
    (``estimate_response(K=)``); no Jensen term enters, because no logarithm of a K-point mean is taken. K enters
    through the maps themselves: the K each side was TRAINED with (a K = 16-trained map is smoother below the cell
    size than a K = 64-trained one, and the fold does not remove that - it is what the metric measures).

Target (i) - trajectories (``build_trajectory_target``)
    X (G, 1) = x at G points, y (G, n_out) = the raw parameters of the Track-A finalist, weights (G, n_out) =
    n_g F_jj(x_g): momentum density (fraction of events at point g) times the diagonal Fisher information, so that
    sum_g w_gj Delta_j(x_g)^2 ~ 2 Delta NLL_j. The Fisher information is the EXPECTED HESSIAN of the energy-weighted
    pseudo-likelihood -sum_i w_i l_i (l_i = per-hit log-likelihood):
        F_jk(x) = E[ sum_i w_i d_j l_i d_k l_i | x ]                    (``fisher_from_hit_scores``)
    and NOT the covariance of the per-event scores E[(sum_i w_i d_j l_i)(sum_i w_i d_k l_i)], which is smaller by
    about sum_i w_i^2 (the effective number of hits) because the event NLL is not a log-likelihood of the event.
    ``guesses``: weighted-least-squares cubics in Horner form, ``list[list[str]]`` (one list per output).
    The Fisher information is computed at the ANCHOR'S training K (``fisher_scores(K=)`` has no default; Gate 1,
    finding B1). Which rows are searched at all is decided by ``classify_trajectory_rows`` from the anchor and the
    training events alone (Gate 1, finding B3; STATUS.md section 17b), and no point is placed below
    ``TRAJECTORY_P_CUT`` (0.2 GeV): the 58 training events below it do not determine a trajectory.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.special import logsumexp

from . import operators as O
from . import translate as T

__all__ = ["SCHEMA_VERSION", "event_slices", "ht_sample", "build_residual_target", "seed_null_kappa",
           "effective_sample_size", "n_eff_report", "format_n_eff", "inclusion_probabilities",
           "fisher_from_hit_scores", "score_covariance_from_hit_scores", "trajectory_weights",
           "build_trajectory_target", "cubic_guesses", "save_target", "load_target_arrays", "null_loss",
           "estimate_response", "hit_loglik", "fisher_scores", "ShiftedProvider", "RESIDUAL_MASK_DEFAULTS",
           "TEACHER_PRESETS", "resolve_teacher", "teacher_noise_halves", "TRAJECTORY_P_CUT", "ROW_RULE",
           "ROW_RULE_STRICT",
           "trajectory_bins", "coefficient_fisher", "classify_trajectory_rows", "format_row_table",
           "slice_log_density", "member_models", "residual_summary", "map_statistics", "population_mask",
           "folded_log_ratio"]

SCHEMA_VERSION = "sfm.sr.target/1"
RESIDUAL_MASK_DEFAULTS = {"z_max_mm": 1150.0, "a_min": 0.05, "min_hits": 30, "max_se": 0.05}

# ----------------------------------------------------------------------------------------------------------------------
# Teacher definitions of target (iii) (STATUS.md section 17a). Runs are "<stage>/<name>" of the machine of record; an
# ensemble run stands for its members. ``k_train`` is checked against every member's stored fit configuration.
# ``noise`` / ``m_eff``: see the module docstring ("Teacher definitions").
# ----------------------------------------------------------------------------------------------------------------------
TEACHER_PRESETS = {
    "k64_pair": {
        "members": ["m2b_mlp/B2b_s0_x2", "m2b_mlp/B2b_s1"], "k_train": 64, "noise": "m2b_mlp/E5_s2", "m_eff": 1.0,
        "doc": "probability mean of the two K = 64-trained networks (both fine-tunes of mlp_std: ONE independent "
               "stage-1 seed); seed-variance mask and seed-null from the five independent K = 16 members"},
    "k64_single": {
        "members": ["m2b_mlp/B2b_s0_x2"], "k_train": 64, "noise": "m2b_mlp/E5_s2", "m_eff": 1.0,
        "doc": "the network finalist candidate alone (K = 64-trained); noise model as for k64_pair"},
    "k16_ens5": {
        "members": ["m2b_mlp/E5_s2"], "k_train": 16, "noise": None, "m_eff": None,
        "doc": "the five-seed ensemble of K = 16-trained networks (the plan's literal teacher); its training K "
               "differs from the K = 64 anchor's: the residual then contains the recipe difference"},
    "k16_ens5_to_k64": {
        "members": ["m2b_mlp/E5_s2"], "k_train": 16, "noise": None, "m_eff": None,
        "shift": [["m2b_mlp/B2b_s0_x2", "m2b_mlp/B2a_s0_x2"], ["m2b_mlp/B2b_s1", "m2b_mlp/B2a_s1"]], "shift_to_k": 64,
        "doc": "the five-seed K = 16 ensemble with the measured recipe field added to every member: ln rho_m + "
               "mean over the pairs of [ln rho(K = 64 fine-tune) - ln rho(its K = 16 twin)]. Five independent seeds "
               "AND the anchor's training K to first order; a constructed map (no network has it) that assumes "
               "the recipe field is additive and the same for every network"},
    "k64_ens5": {
        "members": ["m3_teacher/T64_ens5"], "k_train": 64, "noise": None,
        "m_eff": None,
        "doc": "five independent K = 64-trained networks: the teacher-only K = 64 continuations of s2_seed11..15 with "
               "the B2b recipe (user decision of 3 Dec 2026, PLAN 35; scripts/run_teacher_k64.py, stage m3_teacher); "
               "the ensemble run T64_ens5 stands for its five members of record"},
}
TRAJECTORY_P_CUT = 0.2          # GeV; Gate 1, Track A, finding B3: 58 of 69,783 training events lie below it
# The row rule of target (i), fixed before any search (STATUS.md section 17b). Costs in 1e-4 nat per event.
# dead_cost_e4: a constant whose 10 % change costs less than this (1e-10 nat per event: below the resolution of the
# metric in float32) is DEAD - the likelihood does not depend on it - and is fixed in every refit (refit.fix_rows);
# nearly_flat_cost_e4: constants below this are flagged for the count of constants (Gate 1, finding B5), no action.
# min_flatten_cost_e4: the momentum dependence of a row must be worth at least this much with everything else fixed
# (the diagonal measure and the 0.2 of the registered A11p screen, AUDIT 4.1); ridge_correlation: a row whose
# pointwise Fisher correlation with another momentum-dependent row reaches this carries no combination of its own;
# min_profile_flatten_cost_e4: None = not required (rows below weak_profile_cost_e4 are FLAGGED "weakly identified");
# a number = the stricter rule (the row's momentum dependence must survive the re-adjustment of all coefficients).
ROW_RULE = {"min_flatten_cost_e4": 0.2, "ridge_correlation": 0.95, "min_profile_flatten_cost_e4": None,
            "weak_profile_cost_e4": 0.2, "dead_cost_e4": 1e-6, "nearly_flat_cost_e4": 0.2,
            "change_for_constant_cost": 0.10}
ROW_RULE_STRICT = dict(ROW_RULE, min_profile_flatten_cost_e4=0.2)


# ----------------------------------------------------------------------------------------------------------------------
# Slices and sampling
# ----------------------------------------------------------------------------------------------------------------------
def event_slices(p, n_slices: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """Slices at event quantiles of the momentum: (slice index per event, median momentum per slice)."""
    p = np.asarray(p, dtype=np.float64)
    edges = np.quantile(p, np.linspace(0.0, 1.0, n_slices + 1))
    sid = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_slices - 1)
    med = np.array([np.median(p[sid == s]) for s in range(n_slices)])
    return sid, med


def inclusion_probabilities(size: np.ndarray, n: int) -> np.ndarray:
    """pi_c = min(1, n size_c / sum size) with the certainty units removed iteratively (sum pi = min(n, #units))."""
    size = np.asarray(size, dtype=np.float64)
    if np.any(size < 0) or not np.all(np.isfinite(size)):
        raise ValueError("sizes must be finite and non-negative")
    pos = size > 0
    pi = np.zeros_like(size)
    if pos.sum() <= n:
        pi[pos] = 1.0
        return pi
    certain = np.zeros(len(size), bool)
    while True:
        free = pos & ~certain
        m = n - int(certain.sum())
        pi_free = m * size[free] / size[free].sum()
        over = pi_free >= 1.0
        if not over.any():
            pi[free], pi[certain] = pi_free, 1.0
            return pi
        certain[np.flatnonzero(free)[over]] = True


def ht_sample(omega: np.ndarray, n: int, gamma: float = 0.5, rng=None) -> Tuple[np.ndarray, np.ndarray]:
    """Fixed-size systematic sample with pi proportional to omega^gamma. Returns (indices, pi of all units).
    The Horvitz-Thompson weight of a sampled unit is omega / pi: sum over the sample of (omega/pi) g is an unbiased
    estimate of the LINEAR total sum over all units of omega g. A nonlinear function of such sums - the weighted
    variance that the search minimises - is design-consistent (asymptotically unbiased), not unbiased."""
    rng = np.random.default_rng(rng)
    omega = np.asarray(omega, dtype=np.float64)
    pi = inclusion_probabilities(np.where(omega > 0, omega ** gamma, 0.0), int(n))
    order = rng.permutation(len(omega))                    # random order, then systematic: fixed size, pi exact
    cum = np.cumsum(pi[order])
    total = int(round(cum[-1])) if len(cum) else 0
    if total:
        cum = cum * (total / cum[-1])                      # exact integer total: the sample size is fixed
    u = rng.uniform(0.0, 1.0)
    picks = np.searchsorted(cum, u + np.arange(total), side="right")
    picks = np.clip(picks, 0, len(order) - 1)
    return np.sort(order[np.unique(picks)]), pi


def effective_sample_size(w) -> float:
    """n_eff = (sum w)^2 / sum w^2 (Kish): the number of equally weighted rows with the same variance inflation."""
    w = np.asarray(w, dtype=np.float64)
    return float(w.sum() ** 2 / np.sum(w * w)) if len(w) and np.sum(w * w) > 0 else 0.0


def seed_null_kappa(m: float, a: int, b: int) -> float:
    """kappa with Var[kappa (mean_A - mean_B)] = Var[mean of M independent members]: sqrt((1/M)/(1/a+1/b)).
    ``m`` may be an effective number of independent seeds (1 for a teacher built on one stage-1 seed)."""
    if not (m > 0 and a > 0 and b > 0):
        raise ValueError("seed_null_kappa: m, a, b must be positive")
    return math.sqrt((1.0 / float(m)) / (1.0 / a + 1.0 / b))


def resolve_teacher(spec) -> dict:
    """A validated teacher definition {"name", "members", "k_train", "noise", "m_eff", "shift", "shift_to_k",
    "k_effective", "doc"} from a preset name (``TEACHER_PRESETS``) or a mapping with the same keys. ``noise`` (an
    ensemble run or a list of runs) and ``m_eff`` go together: a teacher with a noise ensemble must say how many
    independent seeds it averages. ``shift`` (pairs [run trained at ``shift_to_k``, its twin trained at
    ``k_train``]) and ``shift_to_k`` go together: the mean over the pairs of the difference of the two log maps is
    added to every member - the measured effect of the training K, transferred. ``k_effective`` = ``shift_to_k``
    if there is a shift, else ``k_train``: the K that is compared with the anchor's."""
    if isinstance(spec, str):
        if spec not in TEACHER_PRESETS:
            raise KeyError(f"unknown teacher {spec!r}; presets: {sorted(TEACHER_PRESETS)}")
        d = dict(TEACHER_PRESETS[spec], name=spec)
    else:
        d = dict(spec)
        d.setdefault("name", "custom")
        d.setdefault("doc", "")
    unknown = set(d) - {"name", "members", "k_train", "noise", "m_eff", "doc", "shift", "shift_to_k", "k_effective"}
    if unknown:
        raise KeyError(f"teacher definition: unknown key(s) {sorted(unknown)}")
    mem = d.get("members")
    if isinstance(mem, str):
        mem = [mem]
    if not mem or not all(isinstance(m, str) and m for m in mem) or len(set(mem)) != len(mem):
        raise ValueError("teacher definition: `members` must be a non-empty list of distinct run names")
    if not isinstance(d.get("k_train"), int) or isinstance(d.get("k_train"), bool) or d["k_train"] < 1:
        raise ValueError("teacher definition: `k_train` (the K its members were trained with) must be a positive int")
    noise, m_eff = d.get("noise"), d.get("m_eff")
    if (noise is None) != (m_eff is None):
        raise ValueError("teacher definition: `noise` and `m_eff` are given together or not at all")
    if noise is not None:
        noise = [noise] if isinstance(noise, str) else list(noise)
        if not noise or float(m_eff) <= 0:
            raise ValueError("teacher definition: `noise` must name runs and `m_eff` must be positive")
        if set(noise) & set(mem):
            raise ValueError("teacher definition: the noise ensemble must be independent of the teacher's members")
        m_eff = float(m_eff)
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", str(d["name"])):
        raise ValueError("teacher definition: `name` must be a simple name")
    shift, to_k = d.get("shift"), d.get("shift_to_k")
    if (shift is None) != (to_k is None):
        raise ValueError("teacher definition: `shift` and `shift_to_k` are given together or not at all")
    if shift is not None:
        shift = [[str(h), str(lo)] for h, lo in shift]
        flat = [r for pr in shift for r in pr]
        if not shift or len(set(flat)) != len(flat) or set(flat) & set(mem):
            raise ValueError("teacher definition: `shift` must be pairs of distinct runs that are not members")
        if not isinstance(to_k, int) or isinstance(to_k, bool) or to_k < 1 or to_k == int(d["k_train"]):
            raise ValueError("teacher definition: `shift_to_k` must be a positive int different from `k_train`")
    return {"name": str(d["name"]), "members": list(mem), "k_train": int(d["k_train"]), "noise": noise,
            "m_eff": m_eff, "shift": shift, "shift_to_k": (int(to_k) if to_k is not None else None),
            "k_effective": int(to_k) if to_k is not None else int(d["k_train"]), "doc": str(d.get("doc", ""))}


def teacher_noise_halves(n: int) -> Tuple[List[int], List[int]]:
    """The fixed split of n noise (or teacher) members into two halves for the seed-null: the first ceil(n/2)
    against the rest, in the order of the definition (no choice is left to the caller)."""
    if n < 2:
        raise ValueError("a seed-null needs at least two members")
    k = (n + 1) // 2
    return list(range(k)), list(range(k, n))


def _apply(R, v: np.ndarray) -> np.ndarray:
    return np.asarray(R @ v).reshape(-1) if R is not None else v


# ----------------------------------------------------------------------------------------------------------------------
# Target (iii)
# ----------------------------------------------------------------------------------------------------------------------
def build_residual_target(log_rho_teacher, log_rho_base, slice_p, energy_w, n_hits, z_mm, r_mm, *, response=None,
                          a_bar=None, n_per_slice: int = 650, gamma: float = 0.5,
                          z_max_mm: float = RESIDUAL_MASK_DEFAULTS["z_max_mm"],
                          a_min: float = RESIDUAL_MASK_DEFAULTS["a_min"],
                          min_hits: int = RESIDUAL_MASK_DEFAULTS["min_hits"],
                          max_se: float = RESIDUAL_MASK_DEFAULTS["max_se"], halves=None, seed: int = 0,
                          p_min: float = O.TRAIN_P_MIN, meta: Optional[Mapping] = None,
                          noise_log_rho=None, noise_m_eff: Optional[float] = None) -> Dict[str, np.ndarray]:
    """Build target (iii). See the module docstring.

    log_rho_teacher   (M, S, NZ, NR) member log-densities at the slice momenta, or (S, NZ, NR) for one teacher
    log_rho_base      (S, NZ, NR) log-density of the final baseline at the slice momenta
    slice_p           (S,) slice momenta in GeV (medians of the event-quantile bins), each >= p_min
    energy_w, n_hits  (S, NZ, NR) summed energy weight and number of TRAINING hits centred in each cell, per slice
    z_mm, r_mm        (NZ,), (NR,) cell centres
    response          None (no smoothing) or a sequence of S matrices (dense or scipy.sparse), R[c', c] row-stochastic
                      on the rows with hits, cells flattened as iz * NR + ir (``estimate_response``)
    a_bar             (NZ, NR) acceptance template, or None (mask skipped and recorded)
    halves            (index array A, index array B) of ensemble members for the seed-null target, or None
    noise_log_rho     None, or (Mn, S, NZ, NR) log-densities of an INDEPENDENT ensemble that stands for the seed
                      noise of a teacher whose own members are not independent seeds; ``noise_m_eff`` = the number
                      of independent seeds the teacher averages (1 for one network or for fine-tunes of one start).
                      The seed-variance mask is then sd(noise members, folded) / sqrt(noise_m_eff) <= max_se, and
                      ``halves`` index the NOISE members, with kappa = sqrt((1/noise_m_eff) / (1/a + 1/b)).
                      Without it the teacher's own members supply both (M > 1), as before.
    Returns the arrays of the `.npz` schema (``save_target``).
    """
    lt = np.asarray(log_rho_teacher, dtype=np.float64)
    single = lt.ndim == 3
    if single:
        lt = lt[None]
    lb = np.asarray(log_rho_base, dtype=np.float64)
    M, S, NZ, NR = lt.shape
    slice_p = np.asarray(slice_p, dtype=np.float64)
    W = np.asarray(energy_w, dtype=np.float64)
    NH = np.asarray(n_hits)
    z_mm, r_mm = np.asarray(z_mm, dtype=np.float64), np.asarray(r_mm, dtype=np.float64)
    if lb.shape != (S, NZ, NR) or W.shape != (S, NZ, NR) or NH.shape != (S, NZ, NR) or slice_p.shape != (S,):
        raise ValueError("shapes: teacher (M, S, NZ, NR), base / energy_w / n_hits (S, NZ, NR), slice_p (S,)")
    if z_mm.shape != (NZ,) or r_mm.shape != (NR,):
        raise ValueError("z_mm (NZ,) and r_mm (NR,) are the cell centres")
    if np.any(slice_p < p_min * (1 - 1e-9)):
        raise ValueError(f"slice momenta below the training minimum {p_min:.4f} GeV: the benchmark maps are not "
                         f"used as teachers there (PLAN section 13); got {slice_p.min():.4f} GeV")
    if response is not None and len(response) != S:
        raise ValueError("response: one matrix per slice")
    if len(np.unique(slice_p)) != S:
        raise ValueError("slice momenta must be distinct (the gauge loss separates slices by the value of x)")
    ln_noise = None
    if (noise_log_rho is None) != (noise_m_eff is None):
        raise ValueError("noise_log_rho and noise_m_eff are given together or not at all")
    if noise_log_rho is not None:
        ln_noise = np.asarray(noise_log_rho, dtype=np.float64)
        if ln_noise.ndim != 4 or ln_noise.shape[1:] != (S, NZ, NR) or ln_noise.shape[0] < 2:
            raise ValueError("noise_log_rho must be (Mn >= 2, S, NZ, NR)")
        if not float(noise_m_eff) > 0:
            raise ValueError("noise_m_eff must be positive")
    n_null = M if ln_noise is None else ln_noise.shape[0]          # members the seed statistics are taken from
    m_null = float(M) if ln_noise is None else float(noise_m_eff)  # independent seeds the teacher averages
    rng = np.random.default_rng(seed)
    zz, rr = np.meshgrid(z_mm, r_mm, indexing="ij")
    zf, rf = zz.reshape(-1), rr.reshape(-1)
    geom = (zz < z_max_mm) & (np.arange(NZ)[:, None] > 0) & (np.arange(NR)[None, :] < NR - 1)
    if a_bar is not None:
        geom &= np.asarray(a_bar, dtype=np.float64) > a_min
    x_s = O.x_of_p(slice_p)
    order = np.argsort(x_s)
    out: Dict[str, list] = {k: [] for k in ("X", "y", "w", "sid", "iz", "ir", "pi", "omega", "se", "ynull", "neff",
                                            "msd")}
    counts = {"geometry": int(geom.sum()), "per_slice": []}
    kappa = None
    if halves is not None:
        ia, ib = np.asarray(halves[0]), np.asarray(halves[1])
        if len(np.intersect1d(ia, ib)) or len(ia) == 0 or len(ib) == 0:
            raise ValueError("halves must be two disjoint, non-empty sets of member indices")
        if max(ia.max(), ib.max()) >= n_null or min(ia.min(), ib.min()) < 0:
            raise ValueError(f"halves index {'noise' if ln_noise is not None else 'teacher'} members 0..{n_null - 1}")
        kappa = seed_null_kappa(m_null, len(ia), len(ib))
    for new_id, s in enumerate(order):
        R = response[s] if response is not None else None
        rho_b = np.exp(lb[s].reshape(-1))
        fb = _apply(R, rho_b)
        fm = np.stack([_apply(R, np.exp(lt[m, s].reshape(-1))) for m in range(M)])       # (M, C) folded members
        fn = fm if ln_noise is None else \
            np.stack([_apply(R, np.exp(ln_noise[m, s].reshape(-1))) for m in range(n_null)])   # (Mn, C) folded
        with np.errstate(divide="ignore", invalid="ignore"):
            ln_fm = np.log(fm)
            ln_t = logsumexp(ln_fm, axis=0) - math.log(M)
            y = ln_t - np.log(fb)
            msd = ln_fm.std(axis=0, ddof=1) if M > 1 else np.zeros_like(y)        # spread of the teacher's own members
            se = np.log(fn).std(axis=0, ddof=1) / math.sqrt(m_null) if n_null > 1 else np.zeros_like(y)
            if R is not None:                               # centroid of the tilted response
                zc = _apply(R, rho_b * zf) / fb
                rc = _apply(R, rho_b * rf) / fb
            else:
                zc, rc = zf, rf
            yn = kappa * (np.log(fn[ia].mean(0)) - np.log(fn[ib].mean(0))) if halves is not None else None
        mask = geom.reshape(-1) & (NH[s].reshape(-1) >= min_hits) & (W[s].reshape(-1) > 0) & np.isfinite(y) & \
            np.isfinite(zc) & np.isfinite(rc)
        if yn is not None:
            mask &= np.isfinite(yn)
        n_before_se = int(mask.sum())
        e_before_se = float(W[s].reshape(-1)[mask].sum())
        if n_null > 1:
            mask &= np.isfinite(se) & (se <= max_se)
        idx = np.flatnonzero(mask)
        if len(idx) < 2:
            raise ValueError(f"slice {s} (p = {slice_p[s]:.3f} GeV): fewer than two cells survive the masks")
        omega = W[s].reshape(-1)[idx]
        omega = omega / omega.sum()
        pick, pi = ht_sample(omega, n_per_slice, gamma, rng)
        w = omega[pick] / pi[pick]
        # for the pilot log: the same sample size under strict proportionality (own generator: the sample above
        # does not depend on this comparison draw)
        pick1, pi1 = ht_sample(omega, n_per_slice, 1.0, np.random.default_rng([int(seed), 7919, int(new_id)]))
        n_eff, n_eff_1 = effective_sample_size(w), effective_sample_size(omega[pick1] / pi1[pick1])
        out["neff"].append((n_eff, n_eff_1, 1.0 / float(np.sum(omega * omega)), len(pick), len(idx)))
        yy = y[idx][pick]
        yy = yy - np.sum(w * yy) / np.sum(w)               # gauge: HT-weighted mean zero per slice
        cells = idx[pick]
        out["X"].append(np.column_stack([zc[cells] / O.ZETA_SCALE_MM, rc[cells] / O.RHO_SCALE_MM,
                                         np.full(len(cells), x_s[s])]))
        out["y"].append(yy)
        out["w"].append(w)
        out["sid"].append(np.full(len(cells), new_id))
        out["iz"].append(cells // NR)
        out["ir"].append(cells % NR)
        out["pi"].append(pi[pick])
        out["omega"].append(omega[pick])
        out["se"].append(se[cells])
        out["msd"].append(msd[cells])
        if yn is not None:
            v = yn[cells]
            out["ynull"].append(v - np.sum(w * v) / np.sum(w))
        counts["per_slice"].append({"p": float(slice_p[s]), "x": float(x_s[s]), "masked_cells": int(len(idx)),
                                    "cells_before_seed_mask": n_before_se,
                                    "cells_removed_by_seed_mask": n_before_se - int(len(idx)),
                                    "energy_share_removed_by_seed_mask": float(
                                        1.0 - W[s].reshape(-1)[idx].sum() / max(e_before_se, 1e-300)),
                                    "sampled": int(len(cells)), "certain": int((pi[pick] >= 1.0).sum()),
                                    "ht_weight_sum": float(w.sum()), "n_eff": n_eff, "n_eff_gamma1": n_eff_1,
                                    "n_eff_population": 1.0 / float(np.sum(omega * omega))})
    X = np.concatenate(out["X"])
    info = {"kind": "residual", "n_members": int(M), "single_teacher": bool(single or M == 1),
            "se_mask_applied": bool(n_null > 1), "acceptance_mask_applied": a_bar is not None,
            "noise_model": {"source": "the teacher's own members" if ln_noise is None else "independent noise ensemble",
                            "n_members": int(n_null), "independent_seeds_averaged_by_the_teacher": m_null,
                            "seed_se": "sd over the members of the folded ln density / sqrt(independent seeds "
                                       "averaged by the teacher)" if n_null > 1 else "not available (one map)",
                            "halves": None if halves is None else [np.asarray(halves[0]).tolist(),
                                                                   np.asarray(halves[1]).tolist()]},
            "response": "none" if response is None else "train-estimated cell-box response",
            "masks": {"z_max_mm": z_max_mm, "a_min": a_min, "min_hits": int(min_hits), "max_se": max_se,
                      "first_z_row": "excluded", "last_ring": "excluded"},
            "n_per_slice": int(n_per_slice), "gamma": float(gamma), "seed": int(seed), "p_min": float(p_min),
            "counts": counts, "seed_null_kappa": kappa, "scales_mm": [O.ZETA_SCALE_MM, O.RHO_SCALE_MM],
            "loss_note": "rows of a slice are contiguous and share one x: use operators.gauge_loss_julia(3) with "
                         "batching=False; weights are Horvitz-Thompson weights (sum ~ 1 per slice)",
            "estimator_note": "HT weights make linear totals unbiased; the within-slice weighted variance (the "
                              "loss) is a nonlinear function of weighted sums: design-consistent, asymptotically "
                              "unbiased, bias of relative order 1 / n_eff",
            "n_eff_note": "n_eff = (sum w)^2 / sum w^2 per slice under the size measure omega^gamma; "
                          "n_eff_gamma1 = the same for a comparison sample of equal size with gamma = 1; "
                          "n_eff_population = 1 / sum omega^2 over the masked cells"}
    info.update(dict(meta or {}))
    res = {"X": X, "y": np.concatenate(out["y"]), "weights": np.concatenate(out["w"]),
           "variable_names": np.array(O.VARIABLE_NAMES), "slice_id": np.concatenate(out["sid"]).astype(np.int64),
           "slice_p": slice_p[order], "slice_x": x_s[order], "cell_iz": np.concatenate(out["iz"]).astype(np.int64),
           "cell_ir": np.concatenate(out["ir"]).astype(np.int64), "pi": np.concatenate(out["pi"]),
           "omega": np.concatenate(out["omega"]), "seed_se": np.concatenate(out["se"]),
           "member_sd": np.concatenate(out["msd"]),
           "slice_n_eff": np.array([r[0] for r in out["neff"]]),
           "slice_n_eff_gamma1": np.array([r[1] for r in out["neff"]]),
           "slice_n_eff_population": np.array([r[2] for r in out["neff"]]),
           "slice_n_sampled": np.array([r[3] for r in out["neff"]], dtype=np.int64),
           "slice_n_masked": np.array([r[4] for r in out["neff"]], dtype=np.int64),
           "sampling_gamma": np.array(float(gamma)),
           "kind": np.array("residual"), "loss": np.array("gauge"), "schema_version": np.array(SCHEMA_VERSION),
           "meta_json": np.array(json.dumps(info))}
    if halves is not None:
        res["y_null"] = np.concatenate(out["ynull"])
    return res


def residual_summary(target: Mapping[str, np.ndarray]) -> dict:
    """Scale numbers of a residual target for the design note and the pilot log (maps only - no likelihood):
    per slice and overall the null loss L0 (within-slice weighted variance of y, = loss of f = 0), the same for the
    seed-null target, their ratio, the weighted rms and the largest |y|, the mean seed SE, and n_eff.
    ``kl_equivalent_e4`` = 1e4 * L0 / 2: the loss is about 2 KL, so this is the size of the teacher - baseline
    difference in the units of the NLL tables (1e-4 nat), in the folded K -> inf sense."""
    sid = np.asarray(target["slice_id"])
    y, w = np.asarray(target["y"], dtype=np.float64), np.asarray(target["weights"], dtype=np.float64)
    yn = np.asarray(target["y_null"], dtype=np.float64) if "y_null" in target else None
    x = np.asarray(target["X"])[:, 2]
    rows = []
    for s_ in range(len(np.asarray(target["slice_p"]))):
        m = sid == s_
        ws = w[m] / w[m].sum()
        l0 = float(np.sum(ws * (y[m] - np.sum(ws * y[m])) ** 2))
        ln = float(np.sum(ws * (yn[m] - np.sum(ws * yn[m])) ** 2)) if yn is not None else None
        rows.append({"slice": s_, "p_GeV": float(np.asarray(target["slice_p"])[s_]), "n": int(m.sum()),
                     "n_eff": float(np.asarray(target["slice_n_eff"])[s_]),
                     "n_masked_cells": int(np.asarray(target["slice_n_masked"])[s_]), "null_loss": l0,
                     "rms_y": math.sqrt(l0), "max_abs_y": float(np.abs(y[m]).max()), "seed_null_loss": ln,
                     "seed_null_over_null": (ln / l0 if (ln is not None and l0 > 0) else None),
                     "mean_seed_se": float(np.sum(ws * np.asarray(target["seed_se"])[m]))})
    l0 = O.gauge_loss_numpy(np.zeros_like(y), y, w, x)
    ln = O.gauge_loss_numpy(np.zeros_like(yn), yn, w, x) if yn is not None else None
    return {"null_loss": float(l0), "kl_equivalent_e4": 1e4 * float(l0) / 2.0,
            "seed_null_loss": (float(ln) if ln is not None else None),
            "seed_null_over_null": (float(ln / l0) if (ln is not None and l0 > 0) else None),
            "n_rows": int(len(y)), "slices": rows,
            "note": "null_loss = gauge loss of f = 0 (weights as stored: slices enter with their Horvitz-Thompson "
                    "weight sums, about 1 each); map statistics, not likelihoods"}


def n_eff_report(target: Mapping[str, np.ndarray]) -> List[dict]:
    """Per momentum slice: sampled rows, effective sample size of the Horvitz-Thompson weights (recomputed from the
    stored weights and checked against the stored value), the comparison value under gamma = 1, the effective
    number of cells of the population, and the design effect n / n_eff. For the Gate 2-pilot log."""
    sid, w = np.asarray(target["slice_id"]), np.asarray(target["weights"], dtype=np.float64)
    rows = []
    for s in range(len(np.asarray(target["slice_p"]))):
        m = sid == s
        ne = effective_sample_size(w[m])
        stored = float(np.asarray(target["slice_n_eff"])[s])
        if abs(ne - stored) > 1e-6 * max(1.0, stored):
            raise ValueError(f"slice {s}: stored n_eff {stored} does not match the weights ({ne})")
        rows.append({"slice": s, "p_GeV": float(np.asarray(target["slice_p"])[s]),
                     "x": float(np.asarray(target["slice_x"])[s]), "n": int(m.sum()), "n_eff": ne,
                     "n_eff_gamma1": float(np.asarray(target["slice_n_eff_gamma1"])[s]),
                     "n_eff_population": float(np.asarray(target["slice_n_eff_population"])[s]),
                     "n_masked_cells": int(np.asarray(target["slice_n_masked"])[s]),
                     "design_effect": float(m.sum() / ne) if ne > 0 else math.inf,
                     "gamma": float(np.asarray(target["sampling_gamma"]))})
    return rows


def format_n_eff(target: Mapping[str, np.ndarray]) -> str:
    """The table Gate 2-pilot logs (one line per slice)."""
    rows = n_eff_report(target)
    g = rows[0]["gamma"] if rows else float("nan")
    out = [f"effective sample size per momentum slice (size measure omega^{g:g}; loss = within-slice weighted "
           "variance: design-consistent, asymptotically unbiased, not unbiased)",
           " slice    p/GeV        x      n   n_eff  n_eff(gamma=1)  n_eff(population)  masked cells"]
    for r in rows:
        out.append(f" {r['slice']:5d} {r['p_GeV']:8.3f} {r['x']:8.3f} {r['n']:6d} {r['n_eff']:7.1f} "
                   f"{r['n_eff_gamma1']:15.1f} {r['n_eff_population']:18.1f} {r['n_masked_cells']:13d}")
    return "\n".join(out)


def null_loss(target: Mapping[str, np.ndarray], key: str = "y") -> float:
    """Loss of f = 0: the scale against which every search loss is read (for the residual target it equals both
    the gauge loss and the weighted L2, because y is centred per slice)."""
    y, w = np.asarray(target[key]), np.asarray(target["weights"])
    if str(target["loss"]) == "gauge":
        return O.gauge_loss_numpy(np.zeros_like(y), y, w, np.asarray(target["X"])[:, 2])
    return float(np.sum(w * y * y, axis=0).sum() / np.sum(w, axis=0).sum()) if y.ndim == 1 else \
        [O.wl2_loss_numpy(np.zeros(len(y)), y[:, j], w[:, j]) for j in range(y.shape[1])]


# ----------------------------------------------------------------------------------------------------------------------
# Target (i)
# ----------------------------------------------------------------------------------------------------------------------
def fisher_from_hit_scores(dl, w, ev, n_events: int) -> np.ndarray:
    """Per-event diagonal of the expected Hessian of the energy-weighted pseudo-likelihood:
    F_e,j = sum_{i in e} w_i (d_j l_i)^2, for per-hit score derivatives ``dl`` (H, P), hit weights ``w`` (H,) and
    hit -> event index ``ev`` (H,). Its mean over the events at a momentum estimates F_jj(x)."""
    dl, w, ev = np.asarray(dl, dtype=np.float64), np.asarray(w, dtype=np.float64), np.asarray(ev)
    out = np.zeros((int(n_events), dl.shape[1]))
    np.add.at(out, ev, w[:, None] * dl * dl)
    return out


def score_covariance_from_hit_scores(dl, w, ev, n_events: int) -> np.ndarray:
    """For comparison only: the per-event squared score (sum_i w_i d_j l_i)^2. NOT the curvature of the loss."""
    dl, w, ev = np.asarray(dl, dtype=np.float64), np.asarray(w, dtype=np.float64), np.asarray(ev)
    s = np.zeros((int(n_events), dl.shape[1]))
    np.add.at(s, ev, w[:, None] * dl)
    return s * s


def trajectory_bins(x_events, n_points: int = 40, x_min: Optional[float] = None) -> Dict[str, np.ndarray]:
    """Quantile bins of x for the trajectory points. Events with x < ``x_min`` (the lower momentum cut) get bin -1
    and no point is placed there. Returns {"bin": (E,) int, "x": (G,) bin medians, "n": (G,) fraction of ALL events
    in each bin (so sum n = share of the events above the cut), "edges", "n_below_cut", "n_events"}."""
    x = np.asarray(x_events, dtype=np.float64)
    keep = np.ones(len(x), bool) if x_min is None else x >= float(x_min)
    if keep.sum() < n_points:
        raise ValueError("fewer events above the cut than trajectory points")
    edges = np.quantile(x[keep], np.linspace(0, 1, n_points + 1))
    g = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n_points - 1)
    g = np.where(keep, g, -1)
    xg = np.array([np.median(x[g == k]) for k in range(n_points)])
    ng = np.array([(g == k).sum() for k in range(n_points)], dtype=np.float64) / len(x)
    return {"bin": g, "x": xg, "n": ng, "edges": edges, "n_below_cut": int((~keep).sum()), "n_events": int(len(x))}


def trajectory_weights(x_events, fisher_events, n_points: int = 40, x_min: Optional[float] = None
                       ) -> Dict[str, np.ndarray]:
    """Points at event quantiles of x and the weights n_g F_jj(x_g): events are cut into ``n_points`` quantile bins;
    x_g = bin median, n_g = fraction of events in the bin, F_jj(x_g) = bin mean of the per-event Fisher diagonal.
    sum_g w_gj Delta_j(x_g)^2 then approximates 2 Delta NLL_j (mean per event) for a perturbation Delta_j(x).
    ``x_min``: lower cut (``O.x_of_p(TRAJECTORY_P_CUT)``); events below it get no point and no weight - their
    contribution to 2 Delta NLL is NOT in the loss (Gate 1, finding B3: the trajectories are not determined there)."""
    F = np.asarray(fisher_events, dtype=np.float64)
    tb = trajectory_bins(x_events, n_points, x_min)
    g = tb["bin"]
    Fg = np.stack([F[g == k].mean(0) for k in range(n_points)])
    return {"x": tb["x"], "n": tb["n"], "fisher": Fg, "weights": tb["n"][:, None] * Fg, "bin": g,
            "n_below_cut": tb["n_below_cut"]}


def coefficient_fisher(x_points, n_fraction, fisher_full, degrees) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """The expected Hessian in COEFFICIENT space for polynomial rows raw_j(x) = sum_a c_ja x^a (a <= degree_j):
    A[(j,a),(k,b)] = sum_g n_g x_g^a x_g^b F_jk(x_g), from the binned full matrices ``fisher_full`` (G, P, P).
    Returns (A, index) with index[i] = (row j, power a). A quadratic form c^T A c is 2 Delta NLL per event for the
    coefficient change c, to second order, cross terms between rows included."""
    x = np.asarray(x_points, dtype=np.float64).reshape(-1)
    n = np.asarray(n_fraction, dtype=np.float64).reshape(-1)
    F = np.asarray(fisher_full, dtype=np.float64)
    deg = [int(d) for d in degrees]
    if F.ndim != 3 or F.shape != (len(x), len(deg), len(deg)) or n.shape != x.shape:
        raise ValueError("shapes: x, n (G,), fisher_full (G, P, P), degrees (P,)")
    index = [(j, a) for j, d in enumerate(deg) for a in range(d + 1)]
    rows = np.array([j for j, _ in index])
    pw = np.array([a for _, a in index])
    V = x[:, None] ** pw[None, :]                                              # (G, N)
    A = np.einsum("g,gi,gj,gij->ij", n, V, V, F[:, rows][:, :, rows], optimize=True)
    return 0.5 * (A + A.T), index


def _schur(A: np.ndarray, block: np.ndarray) -> np.ndarray:
    """A_BB - A_BO pinv(A_OO) A_OB: the information about the block that is left when every other coefficient
    re-adjusts (directions without information in O are free: pseudo-inverse)."""
    other = np.setdiff1d(np.arange(len(A)), block)
    if len(other) == 0:
        return A[np.ix_(block, block)]
    Aoo = A[np.ix_(other, other)]
    sc = np.sqrt(np.clip(np.diag(Aoo), 1e-300, None))                         # scale-free pseudo-inverse
    pin = np.linalg.pinv(Aoo / np.outer(sc, sc), rcond=1e-10, hermitian=True) / np.outer(sc, sc)
    Abo = A[np.ix_(block, other)]
    return A[np.ix_(block, block)] - Abo @ pin @ Abo.T


def classify_trajectory_rows(names: Sequence[str], degrees, coef, x_points, n_fraction, fisher_full, *,
                             replica_coef=None, rule: Optional[Mapping] = None) -> dict:
    """Which raw-parameter rows of the anchor are SEARCHED as trajectories, which are KEPT as their fitted
    polynomial, and which are CONSTANTS - from the anchor and the training events alone (Gate 1, Track A, finding
    B3; no search outcome enters). All costs are second-order (expected Hessian), in 1e-4 nat per event.

    names, degrees (P,)   raw rows of the provider and their polynomial degrees
    coef (P, D + 1)       the anchor's coefficients (powers of x ascending); ``replica_coef``: the replication seed
    x_points, n_fraction  (G,) trajectory points and event fractions (``trajectory_bins``; nothing below the cut)
    fisher_full (G, P, P) bin means of the per-event full Fisher matrix at the anchor's training K
    rule                  thresholds, default ``ROW_RULE``

    Per row (``rows[name]``):
      info                  sum_g n_g F_jj                     diagonal information per unit raw change squared
      degree 0 ("constant"; never a trajectory, kept as its fitted constant):
        cost_of_10pct_e4    1/2 info s^2, s = ln 1.1 for a log_ parameter, else 0.1 |value|: the gate's test.
                            "dead" below ``dead_cost_e4``, "nearly_flat" below ``nearly_flat_cost_e4``.
      degree >= 1:
        flatten_cost_diag_e4     1/2 sum_g n_g F_jj (y - ybar)^2 : cost of replacing the row by its best constant,
                                 everything else fixed - what the search loss of this output measures
        flatten_cost_profile_e4  the same when ALL other coefficients re-adjust (Schur complement in coefficient
                                 space): how much of the row's momentum dependence the data identify
        ridge_partner, ridge_correlation   the other momentum-dependent row with the largest pointwise Fisher
                                 correlation sum n F_jk / sum n sqrt(F_jj F_kk) (1 = one identified combination)
        independent_fraction     sum_g n_g [F_jj - F_jo F_oo^+ F_oj] / sum_g n_g F_jj, o = the other
                                 momentum-dependent rows, point by point in x: the share of the diagonal
                                 information that is not shared with another such row (0 on an exact ridge)
        seed_*                   replication seed: rms raw difference, its size relative to the row's own
                                 variation, and what the diagonal weights charge for it
    Rule: a row is "searched" iff degree >= 1, flatten_cost_diag_e4 >= ``min_flatten_cost_e4`` (its momentum
    dependence is resolved by the measure the search loss itself uses) and |ridge_correlation| <
    ``ridge_correlation`` (it is not half of a pair that carries one identified combination); other rows of
    degree >= 1 are "kept_polynomial". A searched row whose flatten_cost_profile_e4 is below
    ``weak_profile_cost_e4`` is flagged "weakly_identified": its trajectory is determined GIVEN the other rows,
    but the data could trade its whole momentum dependence against them - a formula found for it is a
    parametrisation, not a measured law. With ``min_profile_flatten_cost_e4`` set (``ROW_RULE_STRICT``) such rows
    are not searched either.
    Returns {"rows", "searched", "kept_polynomial", "constant", "dead", "nearly_flat", "weakly_identified", "rule",
    "n_coefficients"}."""
    rule = dict(ROW_RULE, **dict(rule or {}))
    names = [str(n) for n in names]
    deg = np.array([int(d) for d in degrees])
    C_ = np.asarray(coef, dtype=np.float64)
    x = np.asarray(x_points, dtype=np.float64).reshape(-1)
    n = np.asarray(n_fraction, dtype=np.float64).reshape(-1)
    F = np.asarray(fisher_full, dtype=np.float64)
    P_ = len(names)
    if C_.shape[0] != P_ or F.shape != (len(x), P_, P_):
        raise ValueError("shapes: coef (P, D + 1), fisher_full (G, P, P)")
    pw = np.arange(C_.shape[1])
    msk = (pw[None, :] <= deg[:, None]).astype(np.float64)
    Y = (x[:, None] ** pw[None, :]) @ (C_ * msk).T                               # (G, P)
    Y1 = None if replica_coef is None else (x[:, None] ** pw[None, :]) @ (np.asarray(replica_coef, float) * msk).T
    Fd = np.einsum("gjj->gj", F)
    Wg = n[:, None] * Fd
    info = Wg.sum(0)
    A, index = coefficient_fisher(x, n, F, deg)
    idx_of = {jk: i for i, jk in enumerate(index)}
    T_ = np.flatnonzero(deg >= 1)
    # pointwise structure among the momentum-dependent rows
    cross = np.einsum("g,gjk->jk", n, F)
    geo = np.einsum("g,gj,gk->jk", n, np.sqrt(np.clip(Fd, 0, None)), np.sqrt(np.clip(Fd, 0, None)))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(geo > 0, cross / geo, 0.0)
    indep = np.full(P_, np.nan)
    if len(T_):
        num = np.zeros(len(T_))
        for g in range(len(x)):
            Ft = F[g][np.ix_(T_, T_)]
            for i in range(len(T_)):                         # Schur complement: 0 for a row on an exact ridge
                num[i] += n[g] * max(float(_schur(Ft, np.array([i]))[0, 0]), 0.0)
        indep[T_] = np.where(info[T_] > 0, num / np.where(info[T_] > 0, info[T_], 1.0), 0.0)
    rows, cls = {}, {"searched": [], "kept_polynomial": [], "constant": [], "dead": [], "nearly_flat": [],
                     "weakly_identified": []}
    for j, name in enumerate(names):
        r = {"index": j, "degree": int(deg[j]), "info": float(info[j]),
             "coefficients": C_[j, :deg[j] + 1].tolist()}
        if deg[j] == 0:
            v = float(C_[j, 0])
            step = math.log1p(rule["change_for_constant_cost"]) if name.startswith("log_") else \
                rule["change_for_constant_cost"] * abs(v)
            cost = 0.5 * info[j] * step * step * 1e4
            flags = (["dead"] if cost < rule["dead_cost_e4"] else
                     ["nearly_flat"] if cost < rule["nearly_flat_cost_e4"] else [])
            r.update({"class": "constant", "value": v, "raw_step_of_10pct": float(step),
                      "cost_of_10pct_e4": float(cost), "flags": flags,
                      "representation": ("its fitted constant, FIXED in every refit (no gradient): the likelihood "
                                         "does not depend on it" if "dead" in flags else "its fitted constant")})
            cls["constant"].append(name)
            for f in flags:
                cls[f].append(name)
            if Y1 is not None:
                r["seed_difference_raw"] = float(np.asarray(replica_coef, float)[j, 0] - v)
            rows[name] = r
            continue
        w = Wg[:, j]
        ybar = float(np.sum(w * Y[:, j]) / w.sum()) if w.sum() > 0 else float(np.mean(Y[:, j]))
        q_diag = 0.5 * float(np.sum(w * (Y[:, j] - ybar) ** 2)) * 1e4
        blk = np.array([idx_of[(j, a)] for a in range(1, deg[j] + 1)])
        c = C_[j, 1:deg[j] + 1]
        q_prof = 0.5 * float(c @ _schur(A, blk) @ c) * 1e4
        others = [k for k in T_ if k != j]
        k_best = max(others, key=lambda k: abs(corr[j, k])) if others else None
        reasons = []
        if q_diag < rule["min_flatten_cost_e4"]:
            reasons.append(f"momentum dependence not resolved: replacing the row by a constant costs "
                           f"{q_diag:.3g}e-4 nat with everything else fixed (limit {rule['min_flatten_cost_e4']:g})")
        strict = rule.get("min_profile_flatten_cost_e4")
        if strict is not None and q_prof < strict:
            reasons.append(f"momentum dependence not identified: removing it costs {q_prof:.3g}e-4 nat when the "
                           f"other coefficients re-adjust (limit {strict:g}; {q_diag:.3g} with everything else "
                           "fixed)")
        if k_best is not None and abs(corr[j, k_best]) >= rule["ridge_correlation"]:
            reasons.append(f"ridge with {names[k_best]}: pointwise Fisher correlation {corr[j, k_best]:+.3f} "
                           f"(limit {rule['ridge_correlation']:g}): the pair carries one identified combination")
        weak = (not reasons) and q_prof < rule["weak_profile_cost_e4"]
        if weak:
            cls["weakly_identified"].append(name)
        r.update({"class": "searched" if not reasons else "kept_polynomial", "reasons": reasons,
                  "flags": ["weakly_identified"] if weak else [],
                  "flatten_cost_diag_e4": q_diag, "flatten_cost_profile_e4": max(q_prof, 0.0),
                  "ridge_partner": None if k_best is None else names[k_best],
                  "ridge_correlation": None if k_best is None else float(corr[j, k_best]),
                  "independent_fraction": float(indep[j]),
                  "value_range": [float(Y[:, j].min()), float(Y[:, j].max())],
                  "representation": ("replaced by the equation found for it (refit.SubstitutedProvider)"
                                     if not reasons else "its fitted polynomial, unchanged in form, trainable in "
                                     "the joint refit like every baseline coefficient")})
        if Y1 is not None:
            d = Y1[:, j] - Y[:, j]
            var = float(np.sum(w * (Y[:, j] - ybar) ** 2))
            r.update({"seed_rms_raw": float(math.sqrt(np.sum(n * d * d) / n.sum())),
                      "seed_relative_to_variation": (float(math.sqrt(np.sum(w * d * d) / var)) if var > 0 else None),
                      "seed_cost_diag_e4": 0.5 * float(np.sum(w * d * d)) * 1e4})
        cls[r["class"]].append(name)
        rows[name] = r
    return {"rows": rows, **cls, "rule": rule, "n_coefficients": int(len(index)),
            "note": "second-order costs from the expected Hessian of the energy-weighted pseudo-likelihood at the "
                    "anchor's training K, training events at or above the lower momentum cut only"}


def format_row_table(table: Mapping) -> str:
    """The row table of ``classify_trajectory_rows`` as text (one line per raw parameter)."""
    out = ["raw rows of the anchor (costs in 1e-4 nat per event, second order; rule: " +
           json.dumps(table["rule"]) + ")",
           " row            deg  class            flatten(diag)  flatten(profile)  ridge partner (corr)        "
           "indep.frac  seed rel.  seed cost   | constants: cost of a 10 % change, flags"]
    for name, r in table["rows"].items():
        if r["class"] == "constant":
            sd = r.get("seed_difference_raw")
            out.append(f" {name:14s} {r['degree']:3d}  {'constant':16s} {'':13s}  {'':16s}  {'':26s}  {'':10s} "
                       f"{'':9s}  {'':9s}   | {r['cost_of_10pct_e4']:10.4g}  {','.join(r['flags']) or '-'}"
                       + (f"  (seed diff {sd:+.3g})" if sd is not None else ""))
        else:
            part = f"{r['ridge_partner']} ({r['ridge_correlation']:+.3f})" if r["ridge_partner"] else "-"
            sr, sc = r.get("seed_relative_to_variation"), r.get("seed_cost_diag_e4")
            lab = r["class"] + ("*" if r.get("flags") else "")
            out.append(f" {name:14s} {r['degree']:3d}  {lab:16s} {r['flatten_cost_diag_e4']:13.4g}  "
                       f"{r['flatten_cost_profile_e4']:16.4g}  {part:26s}  {r['independent_fraction']:10.3g} "
                       f"{'' if sr is None else format(sr, '9.3g'):>9s}  {'' if sc is None else format(sc, '9.3g'):>9s}")
    out.append(f" searched: {len(table['searched'])} {table['searched']}; of them weakly identified (*): "
               f"{table['weakly_identified']}; kept as polynomial: {table['kept_polynomial']}; dead "
               f"constants: {table['dead']}; nearly flat constants: {table['nearly_flat']}")
    return "\n".join(out)


def cubic_guesses(x, y, weights, degree: int = 3, variable: str = "x") -> List[List[str]]:
    """Weighted-least-squares polynomials per output in Horner form: ``guesses`` for a multi-output PySR fit,
    ``list[list[str]]`` with one list per output."""
    x, y, w = np.asarray(x, dtype=np.float64).reshape(-1), np.asarray(y, dtype=np.float64), np.asarray(weights)
    out = []
    for j in range(y.shape[1]):
        sw = np.sqrt(np.maximum(w[:, j], 0.0))
        V = np.vander(x, degree + 1, increasing=True)
        coef, *_ = np.linalg.lstsq(V * sw[:, None], y[:, j] * sw, rcond=None)
        out.append([T.horner_string(coef, variable)])
    return out


def build_trajectory_target(x_points, values, n_fraction, fisher_diag, names: Sequence[str], *,
                            x_range: Tuple[float, float] = O.TRAIN_X_RANGE, meta: Optional[Mapping] = None,
                            x_min: Optional[float] = None) -> Dict[str, np.ndarray]:
    """Target (i): X (G, 1), y (G, n_out), weights (G, n_out) = n_g F_jj(x_g) normalised to mean 1 per output (the
    factor back to nats is stored in ``nat_factor``: sum_g weights_gj Delta^2 * nat_factor_j ~ 2 Delta NLL_j),
    ``guesses`` as JSON (list of lists). Points outside the training range of x are refused."""
    x = np.asarray(x_points, dtype=np.float64).reshape(-1)
    y = np.asarray(values, dtype=np.float64)
    n = np.asarray(n_fraction, dtype=np.float64).reshape(-1)
    F = np.asarray(fisher_diag, dtype=np.float64)
    G = len(x)
    if y.shape != (G, len(names)) or F.shape != y.shape or n.shape != (G,):
        raise ValueError("shapes: x (G,), values and fisher_diag (G, n_out), n_fraction (G,), names (n_out,)")
    tol = 1e-3
    if x.min() < x_range[0] - tol or x.max() > x_range[1] + tol:
        raise ValueError(f"trajectory points must lie in the training range of x {x_range}; got "
                         f"[{x.min():.3f}, {x.max():.3f}]")
    if x_min is not None and x.min() < float(x_min) - 1e-9:
        raise ValueError(f"trajectory points below the lower cut x = {float(x_min):.4f} (p = "
                         f"{TRAJECTORY_P_CUT} GeV by default): the trajectories are not determined there "
                         f"(Gate 1, finding B3); got x_min = {x.min():.4f}")
    if np.any(F < 0) or np.any(n < 0) or not (np.all(np.isfinite(F)) and np.all(np.isfinite(y))):
        raise ValueError("Fisher information and event fractions must be finite and non-negative")
    raw = n[:, None] * F
    mean = raw.mean(0)
    if np.any(mean <= 0):
        bad = [names[j] for j in np.flatnonzero(mean <= 0)]
        raise ValueError(f"outputs without Fisher information (the likelihood does not depend on them): {bad}")
    w = raw / mean
    guesses = cubic_guesses(x, y, w)
    info = {"kind": "trajectory", "names": list(names), "nat_factor": mean.tolist(),
            "x_min": (None if x_min is None else float(x_min)), "x_points_range": [float(x.min()), float(x.max())],
            "event_fraction_covered": float(n.sum()),
            "weights": "event fraction x diagonal expected Hessian of the energy-weighted pseudo-likelihood, "
                       "normalised to mean 1 per output", "guesses": guesses}
    info.update(dict(meta or {}))
    order = np.argsort(x)
    return {"X": x[order, None], "y": y[order], "weights": w[order], "variable_names": np.array(["x"]),
            "output_names": np.array(list(names)), "nat_factor": mean, "event_fraction": n[order],
            "fisher_diag": F[order], "guesses_json": np.array(json.dumps(guesses)), "kind": np.array("trajectory"),
            "loss": np.array("wl2"), "schema_version": np.array(SCHEMA_VERSION), "meta_json": np.array(json.dumps(info))}


# ----------------------------------------------------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------------------------------------------------
def save_target(path, target: Mapping[str, np.ndarray]) -> Path:
    """Write the `.npz` (no pickles). ``sfm.sr.search.load_target`` reads X, y, weights, variable_names from it."""
    path = Path(path)
    for k in ("X", "y", "weights", "variable_names", "kind", "loss", "schema_version", "meta_json"):
        if k not in target:
            raise KeyError(f"target is missing `{k}`")
    X, y, w = (np.asarray(target[k]) for k in ("X", "y", "weights"))
    if w.shape != y.shape or len(X) != len(y) or np.any(w < 0) or not np.all(np.isfinite(w)):
        raise ValueError("weights must have the shape of y and be finite and non-negative")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
        raise ValueError("X and y must be finite")
    if str(target["loss"]) == "gauge":
        key = X[:, 2]
        runs = 1 + int(np.sum(key[1:] != key[:-1]))
        if runs != len(np.unique(key)):
            raise ValueError("gauge loss: the rows of a slice must be contiguous (one run of equal x per slice)")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: np.asarray(v) for k, v in target.items()})
    return path


def load_target_arrays(path) -> Dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ----------------------------------------------------------------------------------------------------------------------
# Event-level estimators (torch; training split only)
# ----------------------------------------------------------------------------------------------------------------------
def estimate_response(showers, slice_of_event, n_slices: int, K: int = 64, seed: int = 0, batch: int = 256,
                      merge_every: int = 16) -> dict:
    """The energy-weighted cell-box response of each slice from hits of ``showers`` (pass the TRAINING split):
    {"R": [scipy.sparse.csr_matrix (C, C)] * S, "energy_w": (S, NZ, NR), "n_hits": (S, NZ, NR), "n_events": (S,),
    "K", "seed", "nnz"}. Fold points as in the metric (``common.fold``, K per hit, seeded generator on the data's
    device).

    K sets only the Monte Carlo noise of the estimate: R is a LINEAR operator (the probability that a point of the
    cell box of a hit centred in c' lies in cell c), so the folded map R rho is the K -> inf limit of the metric's
    per-hit mean for any K used here, without a Jensen term. Default 64 (the evaluation's K); more only lowers the
    noise. Memory is bounded: the (slice, c', c) counts are merged every ``merge_every`` batches (a few million
    distinct entries in total), never one entry per fold point."""
    import scipy.sparse as sp
    import torch

    import common as C

    dev = showers.xyz.device
    sid_ev = torch.as_tensor(np.asarray(slice_of_event), dtype=torch.long, device=dev)
    if len(sid_ev) != len(showers):
        raise ValueError("slice_of_event: one entry per event")
    if int(sid_ev.min()) < 0 or int(sid_ev.max()) >= n_slices:
        raise ValueError("slice_of_event must lie in 0 .. n_slices - 1")
    ncell = C.N_Z * C.N_R
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    W = torch.zeros(n_slices, ncell, dtype=torch.float64, device=dev)
    NH = torch.zeros(n_slices, ncell, dtype=torch.float64, device=dev)
    acc_k, acc_v = np.zeros(0, np.int64), np.zeros(0, np.float64)
    pend_k, pend_v = [], []

    def merge(acc_k, acc_v):
        k = np.concatenate([acc_k] + pend_k)
        v = np.concatenate([acc_v] + pend_v)
        pend_k.clear()
        pend_v.clear()
        uk, inv = np.unique(k, return_inverse=True)
        return uk, np.bincount(inv, weights=v, minlength=len(uk))

    pos = 0
    with torch.inference_mode():
        for b in showers.batches(int(batch)):
            n_b = len(b.lnp)
            s_hit = sid_ev[pos:pos + n_b][b.ev]
            pos += n_b
            iz0, ir0 = C.locate(b.xyz[:, 2], torch.sqrt(b.xyz[:, 0] ** 2 + b.xyz[:, 1] ** 2))
            c0 = iz0 * C.N_R + ir0
            pts = C.fold(b, showers.box, int(K), gen)
            iz, ir = C.locate(pts[..., 2], torch.sqrt(pts[..., 0] ** 2 + pts[..., 1] ** 2))
            c1 = iz * C.N_R + ir
            w = b.w.double()
            W.index_put_((s_hit, c0), w, accumulate=True)
            NH.index_put_((s_hit, c0), torch.ones_like(w), accumulate=True)
            key = ((s_hit * ncell + c0)[:, None] * ncell + c1).reshape(-1)
            val = (w[:, None] / K).expand(-1, int(K)).reshape(-1)
            uk, inv = torch.unique(key, return_inverse=True)
            uv = torch.zeros(len(uk), dtype=torch.float64, device=dev).index_add_(0, inv, val)
            pend_k.append(uk.cpu().numpy())
            pend_v.append(uv.cpu().numpy())
            del pts, iz, ir, c1, key, val, inv
            if len(pend_k) >= int(merge_every):
                acc_k, acc_v = merge(acc_k, acc_v)
    acc_k, acc_v = merge(acc_k, acc_v)
    sl, rem = np.divmod(acc_k, ncell * ncell)
    rows, cols = np.divmod(rem, ncell)
    Wn = W.cpu().numpy()
    R = []
    for s in range(n_slices):
        m = sl == s
        mat = sp.coo_matrix((acc_v[m], (rows[m], cols[m])), shape=(ncell, ncell)).tocsr()
        inv = np.where(Wn[s] > 0, 1.0 / np.where(Wn[s] > 0, Wn[s], 1.0), 0.0)
        R.append(sp.diags(inv) @ mat)
    return {"R": R, "energy_w": Wn.reshape(n_slices, C.N_Z, C.N_R),
            "n_hits": NH.cpu().numpy().reshape(n_slices, C.N_Z, C.N_R).astype(np.int64),
            "n_events": np.bincount(sid_ev.cpu().numpy(), minlength=n_slices), "K": int(K), "seed": int(seed),
            "nnz": int(len(acc_k))}


def hit_loglik(model, b, box, K: int, gen=None, pts=None):
    """Per-hit folded log-likelihood l_i = ln g_i - ln M_e (the summand of ``common.event_nll``) and the fold
    points used, so that several models can be evaluated on COMMON fold points (``pts=``)."""
    import torch

    import common as C

    logP = model(b.lnp)
    logrho = logP - C.LOG_VOL
    if pts is None:
        pts = C.fold(b, box, K, gen)
    iz, ir = C.locate(pts[..., 2], torch.sqrt(pts[..., 0] ** 2 + pts[..., 1] ** 2))
    logg = torch.logsumexp(logrho[b.ev[:, None].expand_as(iz), iz, ir], 1) - math.log(pts.shape[1])
    Pz = logP.exp().sum(2)
    cdf = torch.cat([Pz.new_zeros(len(Pz), 1), torch.cumsum(Pz, 1)], 1)
    t = ((b.zb - C.Z_MIN) / C.DZ).clamp(0, C.N_Z)
    k = t.floor().long().clamp(max=C.N_Z - 1)
    ar = torch.arange(len(Pz), device=Pz.device)
    mass = cdf[ar, k] + Pz[ar, k] * (t - k)
    return logg - torch.log(mass.clamp_min(1e-8))[b.ev], pts


def ShiftedProvider(provider, column: int, eps: float):
    """Wrap a parameter provider: raw_j -> raw_j + eps (one column), for central differences of the likelihood.
    An ``nn.Module`` with ``names`` (so it can stand in for a registered sub-module for one evaluation)."""
    import torch.nn as nn

    class _Shifted(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner, self.column, self.eps = provider, int(column), float(eps)
            self.names = list(provider.names)

        def forward(self, lnp):
            raw = self.inner(lnp).clone()
            raw[:, self.column] = raw[:, self.column] + self.eps
            return raw

    return _Shifted()


def fisher_scores(model, showers, columns: Sequence[int], *, K: int, provider_attr: str = "provider",
                  eps: float = 1e-3, seed: int = 0, batch: int = 128, max_events: Optional[int] = None,
                  bin_of_event=None, n_bins: Optional[int] = None, progress=None, double: bool = True) -> dict:
    """Per-event Fisher diagonal of the raw parameters ``columns`` of ``getattr(model, provider_attr)``:
    d_j l_i by central differences (step ``eps`` in the raw parameter) of the per-hit folded log-likelihood on
    common fold points; F_e,j = sum_i w_i (d_j l_i)^2. Also returns the squared per-event score for comparison.
    Pass the TRAINING split.

    K has NO default: the Fisher weights of the trajectory targets are computed at the ANCHOR'S training K
    (Gate 1, Track A, finding B1) - pass ``anchor_record["k_train"]``.
    bin_of_event, n_bins   optional (E,) bin index per event (-1 = not binned) and the number of bins: the FULL
                           matrices sum_{e in bin} sum_i w_i d_j l_i d_k l_i are accumulated per bin
                           ("fisher_binned" (G, P, P) sums, "bin_events" (G,) counts; bin mean = sums / counts) -
                           the cross terms that the diagonal weights neglect (``classify_trajectory_rows``).
    double                 (default True) the derivatives are taken on a float64 COPY of the model, on the same
                           fold points. In float32 the per-hit log-likelihood carries a rounding error of about
                           1e-6, i.e. 1e-3 in a central difference with eps = 1e-3 - the size of the true derivative
                           for rows in millimetres (zs, sp_z, R0, zt0), whose Fisher information would then be
                           rounding noise. The model itself is not modified.
    Returns {"fisher": (E, P), "score_sq": (E, P), "x": (E,), "p": (E,), "K", ["fisher_binned", "bin_events"]}."""
    import copy as _copy
    from types import SimpleNamespace

    import torch

    if K is None or int(K) < 1:
        raise ValueError("fisher_scores: K (the anchor's training K) must be given")
    if double:
        model = _copy.deepcopy(model).double()
    prov = getattr(model, provider_attr)
    dev = showers.xyz.device
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    was = model.training
    model.eval()
    fis, sco, ps = [], [], []
    done = 0
    P_ = len(columns)
    binned = counts = bins = None
    if bin_of_event is not None:
        bins = torch.as_tensor(np.asarray(bin_of_event), dtype=torch.long, device=dev)
        if len(bins) != len(showers) or n_bins is None or int(bins.max()) >= int(n_bins):
            raise ValueError("bin_of_event: one entry per event, values in -1 .. n_bins - 1")
        binned = torch.zeros(int(n_bins), P_, P_, dtype=torch.float64, device=dev)
        counts = torch.zeros(int(n_bins), dtype=torch.float64, device=dev)
    try:
        with torch.inference_mode():
            for b in showers.batches(int(batch)):
                pts = None
                if double:                                  # fold points as the metric draws them (float32 hits)
                    import common as C
                    pts = C.fold(b, showers.box, int(K), gen)
                    b = SimpleNamespace(**{**vars(b), "lnp": b.lnp.double(), "zb": b.zb.double()})
                else:
                    _, pts = hit_loglik(model, b, showers.box, int(K), gen)
                dl = []
                for j in columns:
                    vals = []
                    for sgn in (+1.0, -1.0):
                        setattr(model, provider_attr, ShiftedProvider(prov, j, sgn * eps))
                        try:
                            vals.append(hit_loglik(model, b, showers.box, int(K), pts=pts)[0].double())
                        finally:
                            setattr(model, provider_attr, prov)
                    dl.append((vals[0] - vals[1]) / (2.0 * eps))
                dl_t = torch.stack(dl, 1)
                if binned is not None:
                    g_ev = bins[done:done + len(b.lnp)]
                    g_hit = g_ev[b.ev]
                    a = dl_t * torch.sqrt(b.w.double())[:, None]
                    for g in torch.unique(g_ev).tolist():
                        if g < 0:
                            continue
                        ag = a[g_hit == g]
                        binned[g] += ag.T @ ag
                        counts[g] += float((g_ev == g).sum())
                dl = dl_t.cpu().numpy()
                w, ev = b.w.double().cpu().numpy(), b.ev.cpu().numpy()
                fis.append(fisher_from_hit_scores(dl, w, ev, len(b.lnp)))
                sco.append(score_covariance_from_hit_scores(dl, w, ev, len(b.lnp)))
                ps.append(b.p.cpu().numpy())
                done += len(b.lnp)
                if progress is not None:
                    progress(done, len(showers))
                if max_events is not None and done >= max_events:
                    break
    finally:
        setattr(model, provider_attr, prov)
        model.train(was)
    p = np.concatenate(ps)
    out = {"fisher": np.concatenate(fis), "score_sq": np.concatenate(sco), "p": p, "x": O.x_of_p(p), "K": int(K)}
    if binned is not None:
        out["fisher_binned"] = binned.cpu().numpy()
        out["bin_events"] = counts.cpu().numpy()
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Maps (torch on demand) and map statistics (NumPy; design evidence, never a likelihood of an equation)
# ----------------------------------------------------------------------------------------------------------------------
def member_models(model) -> list:
    """The independent maps a run stands for: the members of an ``sfm.models.Ensemble``, else the model itself."""
    mem = getattr(model, "members", None)
    return list(mem) if mem is not None and len(mem) > 0 else [model]


def slice_log_density(model, momenta) -> np.ndarray:
    """ln rho (S, NZ, NR) = ln P - ln(cell volume) of ``model`` at the momenta (GeV), float64, on the grid of
    ``common.py``; the model is evaluated as it is scored (its own dtype, eval mode, no gradients)."""
    import torch

    import common as C

    try:
        dev = next(model.parameters()).device
    except StopIteration:
        dev = C.DEVICE
    lnp = torch.log(torch.as_tensor(np.asarray(momenta, dtype=np.float64), dtype=torch.float32, device=dev))
    was = model.training
    model.eval()
    try:
        with torch.inference_mode():
            logp = model(lnp)
            out = logp.double() - C.LOG_VOL.to(logp.device).double()[None]
    finally:
        model.train(was)
    return out.cpu().numpy()


def population_mask(energy_w, n_hits, z_mm, r_mm, a_bar=None, *, z_max_mm: float = RESIDUAL_MASK_DEFAULTS["z_max_mm"],
                    a_min: float = RESIDUAL_MASK_DEFAULTS["a_min"],
                    min_hits: int = RESIDUAL_MASK_DEFAULTS["min_hits"]) -> np.ndarray:
    """(S, NZ, NR) the cells of each slice that pass the geometric, acceptance and hit-count masks of target (iii)
    (everything but the seed-variance mask): the population the residual is sampled from."""
    W, NH = np.asarray(energy_w), np.asarray(n_hits)
    S, NZ, NR = W.shape
    zz = np.asarray(z_mm, dtype=np.float64)[:, None] + 0.0 * np.asarray(r_mm, dtype=np.float64)[None, :]
    geom = (zz < z_max_mm) & (np.arange(NZ)[:, None] > 0) & (np.arange(NR)[None, :] < NR - 1)
    if a_bar is not None:
        geom &= np.asarray(a_bar, dtype=np.float64) > a_min
    return geom[None] & (NH >= min_hits) & (W > 0)


def folded_log_ratio(log_rho_a, log_rho_b, response=None) -> np.ndarray:
    """(S, NZ * NR): ln (R_s rho_a) - ln (R_s rho_b) per slice (no response: the plain log ratio)."""
    a, b = np.asarray(log_rho_a, dtype=np.float64), np.asarray(log_rho_b, dtype=np.float64)
    S = a.shape[0]
    out = np.empty((S, a[0].size))
    with np.errstate(divide="ignore", invalid="ignore"):
        for s in range(S):
            R = response[s] if response is not None else None
            out[s] = np.log(_apply(R, np.exp(a[s].reshape(-1)))) - np.log(_apply(R, np.exp(b[s].reshape(-1))))
    return out


def map_statistics(u, v, energy_w, mask) -> dict:
    """Energy-weighted, slice-centred second moments of two fields u, v (S, C) over the masked cells: per slice
    var(u), var(v), cov(u, v) with weights omega = W / sum W, and their means over the slices. var is the null loss
    a search would see for that field (population value, no sampling); 1e4 var / 2 is its size in the units of the
    NLL tables (the loss is about 2 KL). Map statistics only."""
    u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    W, M = np.asarray(energy_w, dtype=np.float64), np.asarray(mask, bool)
    S = u.shape[0]
    rows = []
    for s in range(S):
        m = M[s].reshape(-1) & np.isfinite(u[s]) & np.isfinite(v[s])
        w = W[s].reshape(-1)[m]
        w = w / w.sum()
        du, dv = u[s][m] - np.sum(w * u[s][m]), v[s][m] - np.sum(w * v[s][m])
        rows.append({"var_u": float(np.sum(w * du * du)), "var_v": float(np.sum(w * dv * dv)),
                     "cov": float(np.sum(w * du * dv)), "cells": int(m.sum())})
    mean = {k: float(np.mean([r[k] for r in rows])) for k in ("var_u", "var_v", "cov")}
    den = math.sqrt(mean["var_u"] * mean["var_v"])
    return {"per_slice": rows, **mean, "correlation": (mean["cov"] / den if den > 0 else None),
            "u_e4": 1e4 * mean["var_u"] / 2.0, "v_e4": 1e4 * mean["var_v"] / 2.0}
