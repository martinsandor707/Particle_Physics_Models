"""sfm.conditioned - the theta-conditioned track and the zero-training geometry arm (Milestone 2C).

Specification: ``results/m2c_theta/PREREG.md`` (sections 1, 2, 5 and the build list 10.1, items B2 - B4); the user's
decisions on it: PLAN.md section 35, item 2. Everything here is either parameter-free geometry built from TRAINING
events (the tables) or a model whose inputs are strictly (p, theta) (the trained arms). Numbers produced with it are
never put beside a theta-blind delta: their arrays carry the tag field ``inputs`` (``sfm.provenance``) and the one
place where a conditioned array meets a theta-blind one is ``sfm.provenance.cross_boundary_delta``.

Tables (B2; PREREG 1.4)
    Abar^V(c)      mean over all training events of A_e^V(c), V in F, FS, FSB (true origin) and FS with each
                   straight-line origin (O^z with z_b, O^k kinematics only); float64 accumulation, stored float32
    T_b(c), v_b    the theta-conditional template: 128 equal-count bins of the training theta (edges
                   np.quantile(theta_train, k/128)); T_b = mean of A_e^FS over the bin, v_b = mean of -cos(theta)
    T(c; theta)    linear interpolation in v = -cos(theta) between the two nodes around v, clamped outside
                   (``theta_template``); hard-bin variants with 64 and 256 equal-count bins (``hard_template``)
    validation     the per-event acceptance arrays of the validation events (F, FS, FSB with the true origin, FS
                   with both straight-line origins) as node counts (uint16, A * 256 is an exact integer)
    ``build_tables`` computes all of them in one pass (on the H200) and ``save_tables`` writes them ONCE with a JSON
    record (edges, node positions, counts, constants, array hashes, origin-file and geometry.py hashes);
    ``load_tables`` refuses a file whose content differs from the record.

Maps (B3; PREREG 1.5, 2.1, 2.3)
    ``factor_pre``    the ONE shared pre-softmax function, in the operation order of ``geometry.apply_acceptance``:
                      log P + ln max(A, f) [- ln max(template, f)]. ``renorm`` = the log_softmax over the 4096 cells.
                      renorm(factor_pre(...)) equals geometry.apply_acceptance(...) bit for bit (tests). Theta0, the
                      trained arms (their step 0) and every zero-training arm go through it.
    ``theta_aux``     the per-event input of the theta arms: theta and nothing else
    ``probe_pre``     the exploit probe Theta_x: the Theta0 pre-softmax map + ln 10 behind the nominal back face of
                      a first-layer start (z'_c >= 1219.75 mm / cos theta)
    ``permutations``  pi_1 (random) and pi_2 (inside validation theta quintiles) of PREREG section 5

Models (B4; PREREG 2.2)
    ``Theta2(base, tables, mask)``   log_softmax(l_Theta0 + g(z') f_psi(X(c), ln p / 3, 10 u m)): 625 trained
                                     weights, the 3,841 of the base frozen (eval mode, no gradient); output layer
                                     zero-initialised, so step 0 is Theta0 bit for bit
    ``Theta3(base, tables, mask)``   the base network with the extra first-layer input w_u (10 u m), all 3,873 weights
                                     trained, w_u zero-initialised; its normalised output enters the shared function
    Both have ``forward(lnp, aux)`` with aux REQUIRED (theta per event; ``needs_aux = True``, so the theta-blind
    registry refuses them), ``n_params()`` -> ParamCounts(frozen, trained, inert) (int() = frozen + trained, the
    fitted constants of PREREG 4.5) and ``spec()`` for ``load_model``.

Scoring (used by ``sfm.registry.evaluate_conditioned``)
    ``score_maps``    the per-event NLL of per-batch maps on the fold points of ``common.test_nll`` (generator on
                      common.DEVICE seeded 12345, batches of 128 in storage order, inside ``metric.deterministic()``
                      and ``torch.inference_mode()``); report metric, bulk metric on a subset, K = 1024 (chunked),
                      the per-hit terms for the hit classes and the mass monitors
    ``hit_class_masks``  per-hit classes by the hit centre (``scripts/run_m2a.py`` construction plus ``behind``)
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import inspect
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, NamedTuple, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import geometry, metric, paths, provenance

if str(paths.MARTIN_DIR) not in sys.path:
    sys.path.insert(0, str(paths.MARTIN_DIR))
import common as C  # noqa: E402  (shape-form-martin/common.py; read only)

__all__ = ["FLOOR", "NSUB", "NPHI", "N_THETA_NODES", "HARD_BINS", "THETA_INPUTS", "GEOM_INPUTS", "THETA_BLIND_INPUTS",
           "ThetaTables", "TableBuilder", "theta_edges", "theta_bins", "build_tables", "save_tables", "load_tables",
           "theta_template", "hard_template", "theta_aux", "factor_pre", "renorm", "theta0_pre", "theta0_map",
           "probe_pre", "gate_values", "permutations", "straight_line_origins", "kinematic_origins",
           "ParamCounts", "Theta2", "Theta3", "build_model", "load_model", "needs_aux", "score_maps",
           "hit_class_masks", "HIT_CLASSES", "MONITORS", "node_counts", "from_node_counts"]

# ----------------------------------------------------------------------------------------------------------------------
# Constants fixed by the pre-registration (PREREG 1.1 - 1.4, 2.1, 2.2, 5)
# ----------------------------------------------------------------------------------------------------------------------
FLOOR = 1e-3                                   # f, wherever an acceptance or a template enters a logarithm
NSUB, NPHI = 2, 64                             # quadrature: 2 x 2 sub-points per cell, 64 azimuths (256 nodes)
NODES_PER_CELL = NSUB * NSUB * NPHI
FRONT_PLANE = "first_hit_layer"
VOLUME_KIND = "stepped"
N_THETA_NODES = 128                            # equal-count theta nodes of T (interpolated)
HARD_BINS = (64, 256)                          # sensitivity rows (hard bins)
Z_LINE_K = geometry.Z_LAYER0                   # 3662.4 mm: first-layer start for the kinematics-only origin
GATE_Z0, GATE_WIDTH = 300.0, 50.0              # g(z') = sigmoid((300 mm - z') / 50 mm) at the cell centre
U_SHIFT, U_SCALE = 1.1, 10.0                   # u = 1/cos(theta) - 1.1, fed as 10 u
PROBE_Z_COS = geometry.Z_BACK - geometry.Z_LAYER0      # 1219.75 mm: back face of a first-layer start on the axis
PROBE_LOG_FACTOR = math.log(10.0)
PERMUTATION_SEED = 20261126
QUINTILE_PROBS = (0, 0.2, 0.4, 0.6, 0.8, 1)    # PREREG 5 (the audit used np.linspace(0, 1, 6); checked equal)
S_STRATUM_MM = 1221.0
THETA_BLIND_INPUTS = "p"
THETA_INPUTS = "p,theta"
GEOM_INPUTS = {"origin": "p,theta,phi,origin", "line_z": "p,theta,phi,zb", "line_k": "p,theta,phi"}
TRAIN_VARIANTS = {"F": ("front",), "FS": ("front", "side"), "FSB": ("front", "side", "back")}
LINE_VARIANTS = ("FS_line_z", "FS_line_k")
VAL_ACCEPTANCE = ("F", "FS", "FSB", "FS_line_z", "FS_line_k")
HIT_CLASSES = ("deep", "border_ring", "border_zbin", "low_abar", "flagged_star", "flagged", "inner", "behind")
MONITORS = ("beyond_zb", "last_ring", "first_z", "last_z", "outside_bulk", "total")
TABLES_RECORD = "tables.json"
TABLE_SCHEMA = 1


def _sha_array(a) -> str:
    return provenance.sha256_array(np.asarray(a))


# ----------------------------------------------------------------------------------------------------------------------
# theta bins and the template T(c; theta)
# ----------------------------------------------------------------------------------------------------------------------
def theta_edges(theta_train, n: int = N_THETA_NODES) -> np.ndarray:
    """Equal-count bin edges e_k = np.quantile(theta_train, k / n), k = 0 ... n (float64; PREREG 1.4 step 1)."""
    th = np.asarray(theta_train, dtype=np.float64)
    if th.ndim != 1 or len(th) < n:
        raise ValueError("theta_edges: need a 1-D array with at least n values")
    return np.quantile(th, np.arange(int(n) + 1) / int(n))


def theta_bins(theta, edges) -> np.ndarray:
    """Bin of each theta: clip(searchsorted(e[1:-1], theta, side="right"), 0, n - 1)."""
    e = np.asarray(edges, dtype=np.float64)
    return np.clip(np.searchsorted(e[1:-1], np.asarray(theta, dtype=np.float64), side="right"), 0, len(e) - 2)


def theta_template(theta, T: torch.Tensor, v_nodes) -> torch.Tensor:
    """T(c; theta) of PREREG 1.4 step 3 for a batch: v = -cos(theta); j = clip(searchsorted(v_nodes, v, right) - 1,
    0, n - 2); w = clip((v - v_j) / (v_{j+1} - v_j), 0, 1); T = (1 - w) T_j + w T_{j+1} (float64 arithmetic on T's
    device, returned float32 (B, N_Z, N_R)). Outside the node range w is clamped: the outermost node's template."""
    dev = T.device
    th = torch.as_tensor(theta, dtype=torch.float64).to(dev).reshape(-1)
    vn = torch.as_tensor(v_nodes, dtype=torch.float64).to(dev)
    n = vn.numel()
    v = -torch.cos(th)
    j = (torch.searchsorted(vn, v, right=True) - 1).clamp(0, n - 2)
    w = ((v - vn[j]) / (vn[j + 1] - vn[j])).clamp(0.0, 1.0)
    out = (1.0 - w)[:, None, None] * T[j].to(torch.float64) + w[:, None, None] * T[j + 1].to(torch.float64)
    return out.to(torch.float32)


def hard_template(theta, T_hard: torch.Tensor, edges) -> torch.Tensor:
    """Hard-bin template: the mean of the event's bin (equal-count bins with ``edges``), float32 (B, N_Z, N_R)."""
    b = theta_bins(np.asarray(torch.as_tensor(theta, dtype=torch.float64).cpu()), edges)
    return T_hard[torch.as_tensor(b, device=T_hard.device)]


def theta_aux(theta) -> torch.Tensor:
    """The per-event input of every theta arm: theta (float64, shape (N,)) and nothing else (PREREG S8 iii)."""
    t = torch.as_tensor(np.asarray(theta, dtype=np.float64))
    if t.ndim != 1:
        raise ValueError("theta_aux: theta must be a 1-D per-event array")
    return t


def u_input(theta: torch.Tensor, mask: float) -> torch.Tensor:
    """10 u m with u = 1/cos(theta) - 1.1 (float64 arithmetic, float32 result; PREREG 2.2)."""
    th = theta.to(torch.float64)
    return ((1.0 / torch.cos(th) - U_SHIFT) * U_SCALE * float(mask)).to(torch.float32)


# ----------------------------------------------------------------------------------------------------------------------
# The shared pre-softmax function and the maps of the zero-training arms
# ----------------------------------------------------------------------------------------------------------------------
def factor_pre(logP: torch.Tensor, A: torch.Tensor, template: Optional[torch.Tensor] = None,
               floor: float = FLOOR) -> torch.Tensor:
    """log P + ln max(A, f) [- ln max(template, f)] - the pre-softmax quantity of ``geometry.apply_acceptance``, in
    its operation order (the ONE shared function of PREREG 2.2: Theta0, every trained arm and every zero-training
    arm add their terms to it). ``A`` (B, N_Z, N_R); ``template`` (N_Z, N_R) or (B, N_Z, N_R) or None (naive form)."""
    if not floor > 0:
        raise ValueError("floor must be positive")
    if A.shape != logP.shape:
        raise ValueError(f"acceptance has shape {tuple(A.shape)}, log P {tuple(logP.shape)}")
    lp = logP + torch.log(A.to(logP.dtype).clamp_min(floor))
    if template is not None:
        if template.shape[-2:] != logP.shape[-2:]:
            raise ValueError(f"template has shape {tuple(template.shape)}, log P {tuple(logP.shape)}")
        lp = lp - torch.log(template.to(logP.dtype).clamp_min(floor))
    return lp


def renorm(lp: torch.Tensor) -> torch.Tensor:
    """log_softmax over all 4096 cells of every event (the last step of ``geometry.apply_acceptance``)."""
    return F.log_softmax(lp.reshape(len(lp), -1), 1).reshape(lp.shape)


def theta0_pre(logP: torch.Tensor, T_e: torch.Tensor, abar_fs: torch.Tensor) -> torch.Tensor:
    """l_Theta0 = log P_* + ln max(T(c; theta_e), f) - ln max(Abar^FS(c), f) (PREREG 2.2)."""
    return factor_pre(logP, T_e, abar_fs, FLOOR)


def theta0_map(logP: torch.Tensor, T_e: torch.Tensor, abar_fs: torch.Tensor) -> torch.Tensor:
    return renorm(theta0_pre(logP, T_e, abar_fs))


def probe_pre(logP: torch.Tensor, T_e: torch.Tensor, abar_fs: torch.Tensor, theta) -> torch.Tensor:
    """Theta_x (PREREG 2.1): l_Theta0 + ln 10 * 1[z'_c >= 1219.75 mm / cos(theta_e)] (cell centre z'_c)."""
    th = torch.as_tensor(theta, dtype=torch.float64).to(logP.device).reshape(-1)
    zc = C.ZC.to(device=logP.device, dtype=torch.float64)
    behind = (zc[None, :] >= (PROBE_Z_COS / torch.cos(th))[:, None])                     # (B, N_Z)
    add = behind.to(logP.dtype)[:, :, None].expand(-1, -1, C.N_R) * PROBE_LOG_FACTOR
    return theta0_pre(logP, T_e, abar_fs) + add


def gate_values(device=None) -> torch.Tensor:
    """g(z'_c) = sigmoid((300 mm - z'_c) / 50 mm) at the 128 cell centres, float32 (PREREG 2.2, S11)."""
    zc = C.ZC.to(device=device or C.ZC.device, dtype=torch.float32)
    return torch.sigmoid((GATE_Z0 - zc) / GATE_WIDTH)


def permutations(theta_val, seed: int = PERMUTATION_SEED) -> dict:
    """pi_1 = rng.permutation(N); pi_2 = the identity with the indices of each validation theta quintile permuted in
    turn (quintile edges np.quantile(theta_val, [0, .2, .4, .6, .8, 1]); class clip(searchsorted(edges[1:-1],
    theta, right), 0, 4)); rng = np.random.default_rng(20261126) (PREREG 5; the audit's code). Fixed points are
    counted; ``quintile_classes_equal_to_audit_linspace`` records that the audit's np.linspace(0, 1, 6) gives the same
    classes."""
    th = np.asarray(theta_val, dtype=np.float64)
    n = len(th)
    rng = np.random.default_rng(int(seed))
    pi1 = rng.permutation(n)
    qe = np.quantile(th, list(QUINTILE_PROBS))
    qc = np.clip(np.searchsorted(qe[1:-1], th, side="right"), 0, 4)
    qe_aud = np.quantile(th, np.linspace(0, 1, 6))
    qc_aud = np.clip(np.searchsorted(qe_aud[1:-1], th, side="right"), 0, 4)
    pi2 = np.arange(n)
    for q in range(5):
        i = np.flatnonzero(qc == q)
        pi2[i] = rng.permutation(i)
    ident = np.arange(n)
    return {"pi1": pi1, "pi2": pi2, "quintile_edges": qe, "quintile_class": qc,
            "fixed_points": {"pi1": int((pi1 == ident).sum()), "pi2": int((pi2 == ident).sum())},
            "quintile_classes_equal_to_audit_linspace": bool(np.array_equal(qc, qc_aud)),
            "sha256": {"pi1": _sha_array(pi1), "pi2": _sha_array(pi2)}}


def straight_line_origins(theta, phi, zb) -> np.ndarray:
    """O^z (PREREG 1.3): geometry.straight_line_origin(theta, phi, z_b), z0 = 4882.15 - z_b cos(theta)."""
    return geometry.straight_line_origin(theta, phi, np.asarray(zb, dtype=np.float64))


def kinematic_origins(theta, phi, z0: float = Z_LINE_K) -> np.ndarray:
    """O^k (PREREG 1.3): the straight line from the global origin along (theta, phi) at z0 = 3662.4 mm for every
    event (first-layer start assumed): (rho cos phi, rho sin phi, z0), rho = z0 tan(theta)."""
    th, ph = (np.asarray(v, dtype=np.float64) for v in (theta, phi))
    rho = z0 * np.tan(th)
    return np.stack([rho * np.cos(ph), rho * np.sin(ph), np.full_like(th, z0)], 1)


def node_counts(A: torch.Tensor) -> np.ndarray:
    """A (float32, values k / 256) -> the node counts k (uint16), checked to be exact."""
    a = A.detach().cpu().numpy()
    k = np.rint(a.astype(np.float64) * NODES_PER_CELL)
    if not np.array_equal((k / NODES_PER_CELL).astype(np.float32), a):
        raise ValueError("acceptance values are not multiples of 1/256: not a (2, 64) quadrature result")
    return k.astype(np.uint16)


def from_node_counts(k, device=None) -> torch.Tensor:
    """Node counts (uint16) -> A as float32 (bit-identical to the computed acceptance)."""
    t = torch.from_numpy(np.asarray(k).astype(np.float32))
    return (t / NODES_PER_CELL).to(device or "cpu")


# ----------------------------------------------------------------------------------------------------------------------
# Building, saving and loading the tables
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class ThetaTables:
    """The tables of record (float32 CPU tensors unless stated)."""
    abar: dict                        # {"F", "FS", "FSB", "FS_line_z", "FS_line_k": (N_Z, N_R)}
    edges: np.ndarray                 # (129,) float64
    T: torch.Tensor                   # (128, N_Z, N_R)
    v_nodes: np.ndarray               # (128,) float64
    counts: np.ndarray                # (128,) int64
    hard: dict                        # {64: {"edges", "T", "counts"}, 256: {...}}
    n_train: int
    val_counts: dict = field(default_factory=dict)      # {variant: (N_val, N_Z, N_R) uint16 node counts}
    record: dict = field(default_factory=dict)

    def device_copy(self, device) -> "ThetaTables":
        return ThetaTables(abar={k: v.to(device) for k, v in self.abar.items()}, edges=self.edges,
                           T=self.T.to(device), v_nodes=self.v_nodes, counts=self.counts,
                           hard={n: {**h, "T": h["T"].to(device)} for n, h in self.hard.items()},
                           n_train=self.n_train, val_counts=self.val_counts, record=self.record)

    def template(self, theta) -> torch.Tensor:
        return theta_template(theta, self.T, self.v_nodes)

    def hard_template(self, theta, nbins: int) -> torch.Tensor:
        h = self.hard[int(nbins)]
        return hard_template(theta, h["T"], h["edges"])

    def val_acceptance(self, variant: str, idx, device) -> torch.Tensor:
        return from_node_counts(self.val_counts[variant][np.asarray(idx)], device)

    def hashes(self) -> dict:
        return dict((self.record or {}).get("arrays_sha256") or {})


class TableBuilder:
    """One pass over the training events: the training means of every variant, the 128-node table T with node
    positions and counts, and the hard-bin tables (float64 accumulation)."""

    def __init__(self, theta_train):
        self.theta = np.asarray(theta_train, dtype=np.float64)
        self.N = len(self.theta)
        self.edges = theta_edges(self.theta, N_THETA_NODES)
        self.bins = theta_bins(self.theta, self.edges)
        self.hard_edges = {n: theta_edges(self.theta, n) for n in HARD_BINS}
        self.hard_bins = {n: theta_bins(self.theta, e) for n, e in self.hard_edges.items()}
        z = lambda *s: torch.zeros(*s, dtype=torch.float64)               # noqa: E731
        self.abar_sum = {k: z(C.N_Z, C.N_R) for k in list(TRAIN_VARIANTS) + list(LINE_VARIANTS)}
        self.T_sum = z(N_THETA_NODES, C.N_Z, C.N_R)
        self.v_sum = np.zeros(N_THETA_NODES, dtype=np.float64)
        self.counts = np.bincount(self.bins, minlength=N_THETA_NODES).astype(np.int64)
        self.hard_sum = {n: z(n, C.N_Z, C.N_R) for n in HARD_BINS}
        self.hard_counts = {n: np.bincount(b, minlength=n).astype(np.int64) for n, b in self.hard_bins.items()}
        np.add.at(self.v_sum, self.bins, -np.cos(self.theta))
        self.seen = np.zeros(self.N, dtype=bool)

    def add(self, idx, A: Mapping[str, torch.Tensor]) -> None:
        """A: {variant: (B, N_Z, N_R)} acceptance of the training events ``idx`` (positions in theta_train)."""
        idx = np.asarray(idx)
        if self.seen[idx].any():
            raise ValueError("TableBuilder.add: an event was added twice")
        self.seen[idx] = True
        for k in self.abar_sum:
            self.abar_sum[k] += A[k].double().sum(0).cpu()
        fs = A["FS"].double().cpu()
        self.T_sum.index_add_(0, torch.as_tensor(self.bins[idx]), fs)
        for n in HARD_BINS:
            self.hard_sum[n].index_add_(0, torch.as_tensor(self.hard_bins[n][idx]), fs)

    def finish(self) -> ThetaTables:
        if not self.seen.all():
            raise ValueError(f"TableBuilder.finish: {int((~self.seen).sum())} training events were not added")
        abar = {k: (v / self.N).float() for k, v in self.abar_sum.items()}
        cnt = torch.as_tensor(self.counts, dtype=torch.float64)[:, None, None]
        T = (self.T_sum / cnt).float()
        v_nodes = self.v_sum / self.counts
        hard = {n: {"edges": self.hard_edges[n], "counts": self.hard_counts[n],
                    "T": (self.hard_sum[n] / torch.as_tensor(self.hard_counts[n], dtype=torch.float64)[:, None, None])
                    .float()} for n in HARD_BINS}
        return ThetaTables(abar=abar, edges=self.edges, T=T, v_nodes=v_nodes, counts=self.counts, hard=hard,
                           n_train=self.N)


def _acceptance_batch(R, origin, origin_line_z, origin_line_k, device, need_lines: bool = True) -> dict:
    vol = geometry.Volume(VOLUME_KIND)
    A = geometry.acceptance(R.to(device), origin.to(device), vol, TRAIN_VARIANTS, nsub=NSUB, nphi=NPHI,
                            front_plane=FRONT_PLANE)
    out = {k: v.cpu() for k, v in A.items()}
    if need_lines:
        for key, o in (("FS_line_z", origin_line_z), ("FS_line_k", origin_line_k)):
            out[key] = geometry.acceptance(R.to(device), o.to(device), vol, {"FS": ("front", "side")}, nsub=NSUB,
                                           nphi=NPHI, front_plane=FRONT_PLANE)["FS"].cpu()
    return out


@torch.no_grad()
def build_tables(train_R, train_origin, train_theta, train_phi, train_zb, val_R=None, val_origin=None, val_theta=None,
                 val_phi=None, val_zb=None, *, device=None, chunk: int = 32, log: Callable = print) -> ThetaTables:
    """All tables of PREREG 1.4 from the TRAINING events (R (N, 3, 3), true origins (N, 3), theta, phi, z_b), and -
    if the validation arguments are given - the node counts of the validation events' acceptance arrays (F, FS, FSB
    with the true origin, FS with both straight-line origins). ``device``: where ``geometry.acceptance`` runs."""
    R = torch.as_tensor(train_R)
    O = torch.as_tensor(np.asarray(train_origin, dtype=np.float64))
    Oz = torch.as_tensor(straight_line_origins(train_theta, train_phi, train_zb))
    Ok = torch.as_tensor(kinematic_origins(train_theta, train_phi))
    tb = TableBuilder(train_theta)
    n = len(R)
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n))
        tb.add(np.arange(sl.start, sl.stop), _acceptance_batch(R[sl], O[sl], Oz[sl], Ok[sl], device))
        if log and (s // chunk) % 500 == 0:
            log(f"[tables] training events {sl.stop:,} / {n:,}")
    tables = tb.finish()
    if val_R is not None:
        vR = torch.as_tensor(val_R)
        vO = torch.as_tensor(np.asarray(val_origin, dtype=np.float64))
        vOz = torch.as_tensor(straight_line_origins(val_theta, val_phi, val_zb))
        vOk = torch.as_tensor(kinematic_origins(val_theta, val_phi))
        nv = len(vR)
        acc = {k: np.zeros((nv, C.N_Z, C.N_R), dtype=np.uint16) for k in VAL_ACCEPTANCE}
        for s in range(0, nv, chunk):
            sl = slice(s, min(s + chunk, nv))
            A = _acceptance_batch(vR[sl], vO[sl], vOz[sl], vOk[sl], device)
            for k in VAL_ACCEPTANCE:
                acc[k][sl] = node_counts(A[k])
        tables.val_counts = acc
        if log:
            log(f"[tables] validation acceptance arrays: {nv:,} events x {len(VAL_ACCEPTANCE)} variants")
    return tables


def save_tables(tables: ThetaTables, out_dir, *, provenance_record: Mapping) -> dict:
    """Write the tables ONCE into ``out_dir`` (one .npy per array) with ``tables.json`` (edges, node positions,
    counts, constants, array and file SHA-256, and ``provenance_record``: origin-file hash, geometry.py hash, machine,
    git state, ...). An existing record is never overwritten: if it exists, the tables passed in must be
    bit-identical to the stored ones (else FileExistsError)."""
    out_dir = paths.check_output_path(Path(out_dir))
    rec_path = out_dir / TABLES_RECORD
    arrays = {f"abar_{k}": v.numpy() for k, v in tables.abar.items()}
    arrays.update({"theta_edges": tables.edges, "T": tables.T.numpy(), "v_nodes": tables.v_nodes,
                   "counts": tables.counts})
    for nb, h in tables.hard.items():
        arrays.update({f"hard{nb}_edges": h["edges"], f"hard{nb}_T": h["T"].numpy(), f"hard{nb}_counts": h["counts"]})
    for k, v in tables.val_counts.items():
        arrays[f"val_counts_{k}"] = v
    shas = {k: _sha_array(v) for k, v in arrays.items()}
    if rec_path.exists():
        old = json.loads(rec_path.read_text())
        if old.get("arrays_sha256") != shas:
            diff = sorted(k for k in set(shas) | set(old.get("arrays_sha256") or {})
                          if shas.get(k) != (old.get("arrays_sha256") or {}).get(k))
            raise FileExistsError(f"{paths.portable(rec_path)} exists with other content ({diff}); the tables of record "
                                  "are never overwritten")
        return old
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for k, v in arrays.items():
        f = out_dir / f"{k}.npy"
        if f.exists():
            raise FileExistsError(f"{paths.portable(f)} exists without a tables record; refusing to overwrite")
        tmp = f.with_name(f".{f.stem}.tmp{os.getpid()}.npy")
        np.save(tmp, np.asarray(v))
        os.replace(tmp, f)
        files[k] = provenance.sha256_file(f)
    record = {"table_schema": TABLE_SCHEMA, "prereg": "results/m2c_theta/PREREG.md section 1.4",
              "n_train": int(tables.n_train), "n_theta_nodes": N_THETA_NODES, "hard_bins": list(HARD_BINS),
              "theta_edges": [float(x) for x in tables.edges], "v_nodes": [float(x) for x in tables.v_nodes],
              "counts": [int(x) for x in tables.counts],
              "constants": {"floor": FLOOR, "nsub": NSUB, "nphi": NPHI, "front_plane": FRONT_PLANE,
                            "volume": VOLUME_KIND, "z_line_k_mm": Z_LINE_K, "interpolation": "linear in -cos(theta), "
                            "w in float64, clamped outside the node range; T stored float32",
                            "accumulation": "float64, stored float32", "val_counts": "node counts k = 256 A (uint16)"},
              "variants": {"F": "front, true origin", "FS": "front + side (stepped volume), true origin",
                           "FSB": "front + side + back, true origin", "FS_line_z": "front + side, straight-line origin "
                           "with z_b (O^z)", "FS_line_k": "front + side, kinematics-only origin (O^k, z0 = 3662.4 mm)"},
              "arrays_sha256": shas, "files_sha256": files, "provenance": dict(provenance_record)}
    tmp = rec_path.with_name(f".{rec_path.name}.tmp{os.getpid()}")
    tmp.write_text(paths.scrub_str(json.dumps(record, indent=1, default=str)) + "\n")
    os.replace(tmp, rec_path)
    tables.record = record
    return record


def load_tables(out_dir, *, with_val: bool = True, expect: Optional[Mapping] = None) -> ThetaTables:
    """Read the tables written by ``save_tables``; every array must have the SHA-256 of the record (and of
    ``expect``, a {name: sha256} mapping, if given)."""
    out_dir = Path(out_dir)
    rec = json.loads((out_dir / TABLES_RECORD).read_text())
    want = rec["arrays_sha256"]
    for k, v in (expect or {}).items():
        if want.get(k) != v:
            raise RuntimeError(f"tables: {k} has SHA-256 {str(want.get(k))[:16]} in the record, expected {v[:16]}")

    def get(name):
        a = np.load(out_dir / f"{name}.npy")
        if _sha_array(a) != want[name]:
            raise RuntimeError(f"tables: {name}.npy differs from {TABLES_RECORD} (SHA-256)")
        return a
    abar = {k[len("abar_"):]: torch.from_numpy(get(k)) for k in want if k.startswith("abar_")}
    hard = {nb: {"edges": get(f"hard{nb}_edges"), "T": torch.from_numpy(get(f"hard{nb}_T")),
                 "counts": get(f"hard{nb}_counts")} for nb in rec["hard_bins"]}
    val = {k[len("val_counts_"):]: get(k) for k in want if k.startswith("val_counts_")} if with_val else {}
    return ThetaTables(abar=abar, edges=get("theta_edges"), T=torch.from_numpy(get("T")), v_nodes=get("v_nodes"),
                       counts=get("counts"), hard=hard, n_train=int(rec["n_train"]), val_counts=val, record=rec)


# ----------------------------------------------------------------------------------------------------------------------
# Trained arms
# ----------------------------------------------------------------------------------------------------------------------
class ParamCounts(NamedTuple):
    """Constants of a conditioned model: frozen (not trained), trained, inert (trained but with an exactly zero
    gradient: the weights on the theta input when the mask is 0). int() = frozen + trained = the fitted constants
    of PREREG 4.5 (Theta2: 3,841 + 625 = 4,466; Theta3: 3,873)."""
    frozen: int
    trained: int
    inert: int

    @property
    def total(self) -> int:
        return int(self.frozen + self.trained)

    def __int__(self) -> int:
        return self.total


def needs_aux(model) -> bool:
    """True if a model cannot be called as ``model(lnp)``: it declares ``needs_aux`` or its forward has a required
    argument beyond the first (the theta-blind harness refuses such models)."""
    if bool(getattr(model, "needs_aux", False)):
        return True
    fwd = getattr(model, "forward", None)
    if fwd is None:
        return False
    try:
        sig = inspect.signature(fwd)
    except (TypeError, ValueError):
        return False
    req = [p for p in sig.parameters.values()
           if p.default is inspect.Parameter.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    return len(req) > 1


def _check_mask(mask) -> int:
    if mask not in (0, 1) or isinstance(mask, bool):
        raise ValueError("mask must be the int 0 or 1")
    return int(mask)


class _ThetaModel(nn.Module):
    needs_aux = True
    inputs = THETA_INPUTS

    def _register_tables(self, tables: ThetaTables, device):
        self.register_buffer("T_nodes", tables.T.to(device=device, dtype=torch.float32).clone())
        self.register_buffer("v_nodes", torch.as_tensor(tables.v_nodes, dtype=torch.float64).to(device).clone())
        self.register_buffer("abar_fs", tables.abar["FS"].to(device=device, dtype=torch.float32).clone())
        self.tables_sha256 = {k: v for k, v in tables.hashes().items() if k in ("T", "v_nodes", "abar_FS")}

    def template(self, theta) -> torch.Tensor:
        return theta_template(theta, self.T_nodes, self.v_nodes)


class Theta2(_ThetaModel):
    """Entrance-gated network on top of Theta0 with the base frozen (PREREG 2.2, user decision Q1 a):

        log P_e = log_softmax( l_Theta0_e(c) + g(z'_c) f_psi(X(c), ln p_e / 3, 10 u_e m) ),   f_psi: 20 -> 16 -> 16 -> 1

    The base (the frozen finalist N*) is kept in eval mode with requires_grad False; only psi (625) is trained. Build
    under ``train.seed_everything(seed)``: hidden layers PyTorch default, output layer weight and bias zero."""

    def __init__(self, base: nn.Module, tables: ThetaTables, mask: int):
        super().__init__()
        self.mask = _check_mask(mask)
        dev = next(base.parameters()).device
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.base.eval()
        if not hasattr(base, "static"):
            raise ValueError("Theta2: the base must be a FieldNet (it provides the 18 static cell features)")
        self._register_tables(tables, dev)
        self.register_buffer("gate", gate_values(dev))
        n_in = int(base.static.shape[-1]) + 2
        self.psi = nn.Sequential(nn.Linear(n_in, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1)).to(dev)
        with torch.no_grad():
            self.psi[-1].weight.zero_()
            self.psi[-1].bias.zero_()

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()                                   # the frozen finalist is never put in train mode
        return self

    def forward(self, lnp: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        return self.forward_split(lnp, aux, aux)

    def forward_split(self, lnp: torch.Tensor, theta_table: torch.Tensor, theta_u: torch.Tensor) -> torch.Tensor:
        """Map with the template of ``theta_table`` and the network input of ``theta_u`` (control N3: u of another
        event, T of the event's own theta)."""
        with torch.no_grad():
            logP0 = self.base(lnp)
        pre = theta0_pre(logP0, self.template(theta_table), self.abar_fs)
        B = len(lnp)
        s = u_input(torch.as_tensor(theta_u).to(lnp.device), self.mask)
        x = torch.cat([self.base.static[None].expand(B, -1, -1, -1),
                       (lnp / 3)[:, None, None, None].expand(-1, C.N_Z, C.N_R, 1),
                       s[:, None, None, None].expand(-1, C.N_Z, C.N_R, 1)], -1)
        f = self.psi(x).squeeze(-1)
        return renorm(pre + self.gate[None, :, None] * f)

    def n_params(self) -> ParamCounts:
        frozen = sum(p.numel() for p in self.base.parameters())
        trained = sum(p.numel() for p in self.psi.parameters())
        inert = int(self.psi[0].weight.shape[0]) if self.mask == 0 else 0          # the 16 weights on the u input
        return ParamCounts(int(frozen), int(trained), inert)

    def spec(self) -> dict:
        return {"kind": "theta2", "mask": self.mask, "inputs": self.inputs, "tables_sha256": self.tables_sha256}


class Theta3(_ThetaModel):
    """Unrestricted (p, theta) network on top of Theta0, all weights trained (PREREG 2.2; diagnostic only):

        h1 = W1 [X(c), ln p / 3] + b1 + w_u (10 u m),  the remaining layers of the base FieldNet -> logits
        log P_e = log_softmax( log_softmax(logits) + ln max(T(c; theta), f) - ln max(Abar^FS(c), f) )

    The base's weights are COPIED (the frozen object itself is never modified); w_u (hidden) starts at zero, so step 0
    is Theta0 on the base bit for bit."""

    def __init__(self, base: nn.Module, tables: ThetaTables, mask: int):
        super().__init__()
        self.mask = _check_mask(mask)
        if not (hasattr(base, "static") and hasattr(base, "mlp")):
            raise ValueError("Theta3: the base must be a FieldNet")
        dev = next(base.parameters()).device
        self.net = copy.deepcopy(base)
        for p in self.net.parameters():
            p.requires_grad_(True)
        self._register_tables(tables, dev)
        self.w_u = nn.Parameter(torch.zeros(int(self.net.mlp[0].out_features), device=dev))

    def forward(self, lnp: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        B = len(lnp)
        x = torch.cat([self.net.static[None].expand(B, -1, -1, -1),
                       (lnp / 3)[:, None, None, None].expand(-1, C.N_Z, C.N_R, 1)], -1)
        mlp = self.net.mlp
        s = u_input(torch.as_tensor(aux).to(lnp.device), self.mask)
        h = mlp[0](x) + self.w_u * s[:, None, None, None]
        for layer in list(mlp)[1:]:
            h = layer(h)
        logits = h.squeeze(-1)
        base_logP = F.log_softmax(logits.reshape(B, -1), 1).reshape(B, C.N_Z, C.N_R)
        return renorm(theta0_pre(base_logP, self.template(aux), self.abar_fs))

    def n_params(self) -> ParamCounts:
        trained = sum(p.numel() for p in self.parameters())
        inert = int(self.w_u.numel()) if self.mask == 0 else 0
        return ParamCounts(0, int(trained), inert)

    def spec(self) -> dict:
        return {"kind": "theta3", "mask": self.mask, "inputs": self.inputs, "tables_sha256": self.tables_sha256}


MODEL_KINDS = {"theta2": Theta2, "theta3": Theta3}


def build_model(kind: str, base: nn.Module, tables: ThetaTables, mask: int) -> nn.Module:
    """Factory of the trained arms (seed the RNG with ``train.seed_everything(seed)`` BEFORE calling it)."""
    if kind not in MODEL_KINDS:
        raise KeyError(f"unknown conditioned model kind {kind!r}; known: {sorted(MODEL_KINDS)}")
    return MODEL_KINDS[kind](base, tables, mask)


def load_model(model_path, base: nn.Module, tables: ThetaTables, *, stream: str = "state",
               expect_spec: Optional[Mapping] = None) -> nn.Module:
    """Rebuild a finished trained arm from its ``model.pt`` (``sfm.train.fit`` output): the stored spec
    (meta["m2c_model"]: kind, mask, base weights hash, tables hashes) must match the base and tables passed in and
    ``expect_spec`` (if given); ``stream`` = "state" (selected weights) or "ema_state"."""
    obj = torch.load(model_path, map_location=next(base.parameters()).device, weights_only=False)
    spec = (obj.get("meta") or {}).get("m2c_model")
    if not spec:
        raise ValueError(f"{model_path}: no conditioned model spec (meta.m2c_model)")
    for k, v in (expect_spec or {}).items():
        if spec.get(k) != v:
            raise ValueError(f"{model_path}: spec {k} = {spec.get(k)!r}, expected {v!r}")
    bw = provenance.weights_sha256(base.state_dict())
    if spec.get("base_weights_sha256") != bw:
        raise ValueError(f"{model_path}: built on base weights {str(spec.get('base_weights_sha256'))[:12]}, the base "
                         f"given has {bw[:12]}")
    model = build_model(spec["kind"], base, tables, int(spec["mask"]))
    if model.spec()["tables_sha256"] != spec.get("tables_sha256"):
        raise ValueError(f"{model_path}: tables differ from the ones it was trained with")
    state = obj[stream]
    if state is None:
        raise ValueError(f"{model_path}: no {stream}")
    if isinstance(model, Theta2):                           # the base module is shared: check before loading into it
        stored_base = {k[len("base."):]: v for k, v in state.items() if k.startswith("base.")}
        if provenance.weights_sha256(stored_base) != bw:
            raise ValueError(f"{model_path}: the stored {stream} carries other base weights than the frozen base")
    model.load_state_dict(state)
    return model.eval()


# ----------------------------------------------------------------------------------------------------------------------
# Scoring on the fold points of common.test_nll
# ----------------------------------------------------------------------------------------------------------------------
def hit_class_masks(showers_cpu, abar_stored) -> dict:
    """Per-hit classes by the hit centre (PREREG 1.1; ``scripts/run_m2a.py _g_region_masks`` plus ``behind`` and
    ``flagged_star``): deep z' >= 1221 mm; border_ring = last ring; border_zbin = first or last z-bin; low_abar =
    stored acceptance <= 0.3 in the hit-centre cell; flagged_star = deep | border_ring | border_zbin; flagged =
    flagged_star | low_abar; inner = not flagged; behind = z' >= z_b of the hit's event. Also returns the event
    index of every hit (key "_ev")."""
    xyz = showers_cpu.xyz.numpy().astype(np.float64)
    z, r = xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])
    ze = C.Z_EDGES.cpu().numpy().astype(np.float64)
    re = C.R_EDGES.cpu().numpy().astype(np.float64)
    iz = np.clip(np.searchsorted(ze, z, side="right") - 1, 0, C.N_Z - 1)
    ir = np.clip(np.searchsorted(re, r, side="right") - 1, 0, C.N_R - 1)
    ab = torch.as_tensor(abar_stored).double().cpu().numpy()
    off = showers_cpu.off.numpy()
    ev = np.repeat(np.arange(len(off) - 1), np.diff(off))
    zb = showers_cpu.ev["zb"].numpy().astype(np.float64)
    deep = z >= S_STRATUM_MM
    ring = ir >= C.N_R - 1
    zbin = (iz == 0) | (iz == C.N_Z - 1)
    low = ab[iz, ir] <= 0.3
    star = deep | ring | zbin
    flagged = star | low
    return {"deep": deep, "border_ring": ring, "border_zbin": zbin, "low_abar": low, "flagged_star": star,
            "flagged": flagged, "inner": ~flagged, "behind": z >= zb[ev], "_ev": ev}


def score_maps(make_logP: Callable, data, index=None, *, K: int = C.N_FOLD_EVAL, seed: int = 12345,
               batch: int = 128, chunk: Optional[int] = None, bulk=None, keep_hits: bool = False,
               monitors: bool = False) -> dict:
    """Per-event NLL of per-batch maps on the fold points of ``common.test_nll`` / ``metric.test_nll`` (the loop of
    ``metric.test_nll_multi``: generator ``torch.Generator(device=common.DEVICE).manual_seed(seed)``, batches of
    ``batch`` events of ``data`` in storage order, one ``torch.rand(H, K, 3)`` per batch, inside
    ``torch.inference_mode()`` and ``metric.deterministic()``).

    make_logP(b, idx) -> log P (B, N_Z, N_R) for the batch ``b``; ``idx`` (numpy) are the positions of the batch's
    events in ``index`` (default: in ``data``) - e.g. the validation positions of a stratum subset, so per-event
    inputs (theta, acceptance arrays) are looked up there. A map equal to a model's own output reproduces the
    model's ``common.test_nll`` / ``metric.test_nll`` array bit for bit (PREREG S1).
    Returns {"nll": (N,) float32, "weight_sum", "log_mass": float32, ["hit": per-hit float32 in data order],
    [monitors: {name: (N,) float64}]}."""
    n = len(data)
    index = np.arange(n) if index is None else np.asarray(index)
    if len(index) != n:
        raise ValueError("score_maps: index must have one entry per event of data")
    dev = data.off.device
    out = {"nll": [], "weight_sum": [], "log_mass": []}
    if keep_hits:
        out["hit"] = []
    mon = {k: [] for k in MONITORS} if monitors else None
    with contextlib.ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        stack.enter_context(metric.deterministic())
        gen = torch.Generator(device=C.DEVICE).manual_seed(int(seed))
        for s in range(0, n, int(batch)):
            pos = torch.arange(s, min(s + int(batch), n), device=dev)
            b = data.batch(pos)
            logP = make_logP(b, index[s:s + int(batch)])
            nll, logP, parts = metric.event_nll_multi([logP], b, data.box, int(K), gen, chunk=chunk, bulk=bulk,
                                                      return_parts=True)[0]
            out["nll"].append(nll.cpu())
            out["weight_sum"].append(parts.weight_sum.cpu())
            out["log_mass"].append(parts.log_mass.cpu())
            if keep_hits:
                out["hit"].append(parts.hit.cpu())
            if mon is not None:
                mm = metric.mass_monitors(logP, b)
                for k in MONITORS:
                    mon[k].append(mm[k].cpu())
    res = {k: torch.cat(v).numpy() for k, v in out.items()}
    if mon is not None:
        res["monitors"] = {k: torch.cat(v).numpy().astype(np.float64) for k, v in mon.items()}
    return res


def hit_terms(hit, weight_sum, log_mass, masks: Mapping) -> dict:
    """Per-event hit-term contribution per class, np.bincount(ev, weights=-hit * mask) in float64 (the expression of
    ``scripts/run_m2a.py g_region_compute``), and the normalisation term weight_sum * log_mass (float64)."""
    ev = masks["_ev"]
    N = len(weight_sum)
    h = np.asarray(hit, dtype=np.float32).astype(np.float64)
    out = {c: np.bincount(ev, weights=-h * masks[c], minlength=N) for c in HIT_CLASSES}
    out["normalisation"] = (np.asarray(weight_sum, dtype=np.float32).astype(np.float64)
                            * np.asarray(log_mass, dtype=np.float32).astype(np.float64))
    return out
