"""M2C driver: the theta-conditioned track and the zero-training geometry arm (results/m2c_theta/PREREG.md, build item
B7), run IN FULL, in order, one GPU job at a time, in ONE process, resumable (the pattern of scripts/run_m2b_list.py).

    .venv/bin/python -B shape-form-martin/scripts/run_m2c.py                 # all phases, in order (below)
    .venv/bin/python -B shape-form-martin/scripts/run_m2c.py <phase> ...     # selected phases (same order rules)
    .venv/bin/python -B shape-form-martin/scripts/run_m2c.py --list          # the run list with the status of every
                                                                             # row (no GPU, nothing written)
    uv run python -B shape-form-martin/scripts/run_m2c.py --pin              # laptop only: write the pinned recipe
                                                                             # file configs/m2c/list_recipes.json
    SFM_M2C_SMOKE=1 ... run_m2c.py --smoke                                   # stages m2c_theta_smoke / m2c_geom_smoke

Phases (PREREG 10.1, B7): verify tables checks zero_theta zero_geom fit_theta2 fit_theta3 converge guards report
    verify      the frozen objects of configs/m2c/frozen.json (registry rows on the live stream with exactly the pinned
                hashes, model files with their checkpoint hash; PREREG 1.2), the shipped files of PREREG 7.1 (origin
                file with its sidecar; the three laptop records through sfm.provenance.laptop_record against
                transfer/SHA256SUMS), sfm/geometry.py at its pinned SHA-256, every recipe equal to the pinned file
    tables      Abar (F, FS, FSB, the two straight-line FS variants), the 128-node table T with edges, node positions
                and counts, the hard-bin tables (64, 256) - all from the TRAINING origins - and the validation
                events' acceptance arrays (node counts); computed once, saved with a JSON record, never overwritten
    checks      S1 - S8 and S11 (PREREG 3) before any row is registered; checks.json holds every measured value. S1 also
                stores the pass-through arrays of every base (hit-term classes, mass monitors) and writes bases.json,
                the allowed set of sfm.provenance.cross_boundary_delta
    zero_theta  the zero-training rows of PREREG 2.4 (a) (stage m2c_theta), then S13 (the probe) - before any fit
    zero_geom   the rows of PREREG 2.4 (c) (stage m2c_geom; inputs with phi and the entry position)
    fit_theta2  T2_s0, T2c_s0, T2_s1, T2c_s1 (K = 64, deterministic; the EMA stream registered as <name>_ema): S9, S10,
                S12 before the first optimiser step, S12 and S14 after the last
    fit_theta3  T3_s0, T3c_s0 (the same checks; no S12: every weight moves)
    converge    PREREG 4.1: V_a, V_b = means of the four evaluations in the last 1,000 steps and in the 1,000 before;
                converged iff |V_a - V_b| < 0.5e-4. A non-converged T2_s / T2c_s pair is rerun once with 12,000 steps
                (<name>_x2, nothing else changed); Theta3 is flagged only. Then the control N3 (NC3_s*: every T2 run
                evaluated with u of another event, pi_1, and T of its own theta; no fit)
    guards      G-bulk, G-K, G-region (flagged*, flagged beside it), G-mass, X1, X2 for every comparison of the rules
                (three-valued; PREREG 4.4) -> guards.json; the positive control Tx must be flagged (S13)
    report      scripts/run_m2c_report.py: the rules of PREREG 4 applied mechanically -> RESULTS_m2c.md, results_m2c.json

Hard stops (PLAN section 23 item 13): a failed check S1 - S14, a failed reference, scoring, guard or file-access check
ends the job at once with exit code 3 and the last line "HARD STOP (PLAN.md section 23, item 13) - ..."; too little
free GPU memory ends it with exit code 4 ("STOPPED (resources)", resumable). In the smoke mode a check that cannot run
on smoke data (the stand-in origin file, the laptop records that the test copy does not hold) is recorded with the
reason ("not run on smoke data: ..."), never as passed.
Divergence (PREREG 4.1; the Track B definition): a fit is diverged iff its last validation mean is not finite, the
registry finds a non-finite per-event value, its last evaluation window is frozen (>= 50 % of the batches skipped) or
its last value lies more than 1 nat above the best of its history or its comparator. A diverged run is recorded with
full diagnostics (runs/<stage>/<name>/diverged.json) and the job continues; a primary or a control is "diverged -
awaiting diagnosis", never silently dropped and never "failed" without a diagnosis.
No validation value chooses what is trained: every recipe is pinned before the first fit, the Theta2 fits run before
Theta3, selection "last", fixed seeds; validation values only drive the pre-registered convergence rule and the
reported rules.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
if __name__ == "__main__":
    # ONE module instance: the report imports this file as "run_m2c" (its own CTX and HardStop otherwise)
    sys.modules.setdefault("run_m2c", sys.modules[__name__])
import run_m2b_lib as lib  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from sfm import conditioned as cond  # noqa: E402
from sfm import data as sfm_data  # noqa: E402
from sfm import geometry, machine, metric, models, paths, provenance, registry, train  # noqa: E402

common = train.C
REAL_STAGES = {"theta": "m2c_theta", "geom": "m2c_geom"}
SMOKE_STAGES = {"theta": "m2c_theta_smoke", "geom": "m2c_geom_smoke"}
SMOKE_ENV = "SFM_M2C_SMOKE"
SMOKE_STEPS, SMOKE_EVAL = 120, 15                     # smoke fits: 8 evaluations (two convergence windows of 4)
SMOKE_FORCED_RERUN = "T2_s0"                          # smoke only: treated as not converged (exercises the rerun path)
PIN_FILE = paths.MARTIN_DIR / "configs" / "m2c" / "list_recipes.json"
FROZEN_FILE = paths.MARTIN_DIR / "configs" / "m2c" / "frozen.json"
PHASE_ORDER = ("verify", "tables", "checks", "zero_theta", "zero_geom", "fit_theta2", "fit_theta3", "converge",
               "guards", "report")
DEFAULT_PHASES = PHASE_ORDER
ROLES = ("N0", "N1", "F0", "F1", "N16_0", "N16_1", "F16_0", "F16_1")
BENCH = ("mlp", "formula")
HARD_STOP_EXIT, RESOURCE_EXIT = 3, 4
# PREREG 7.1 (shipped files) and 1.3 (geometry.py): pinned here and in configs/m2c/list_recipes.json
ORIGIN_REL = "cache/pion_s1_geometry_trainval.pt"
ORIGIN_JSON_REL = "cache/pion_s1_geometry_trainval.json"
ORIGIN_SHA256 = "a82a31186d5e3964245e8ccb8b7685175f743e1a62f87c5be167ee8fe0b4220a"
ORIGIN_JSON_SHA256 = "5e044e5bd74e24a5d1f4b9cc2c172f33d8d9612fed56bdf42b67e45f817c9070"
LAPTOP_RECORDS = {"train_columns": "results/m2c_theta/geometry/explore/train_columns.npz",
                  "abar_train": "results/m2c_theta/geometry/arrays/abar_train.npz",
                  "abar_train_by_theta": "results/m2c_theta/geometry/arrays/abar_train_by_theta.npz"}
LAPTOP_RECORD_SHA256 = {"train_columns": "ba4b16915c12e76f712cb3191d286c543386a1c09a84403ac1061faaedd62d3c",
                        "abar_train": "be3b740b1c3c667241d1bc9a6335d21702fd50ed0e5443929844ab407ce5ee7f",
                        "abar_train_by_theta": "33b6d6e5bad10545834f7853a9a55c0ae6fe621c08dc37d196af7ea75b5f62c0"}
GEOMETRY_PY_SHA256 = "a164a43c493b44700f62997278768b4972121c64320a61e8920b0c87050633a9"
# convergence (PREREG 4.1), divergence (Track B), scoring (S14)
CONVERGED_MOVE, CONV_WINDOW, CONV_N = 0.5e-4, 1000, 4
BLOWUP_NAT, FROZEN_FRACTION = 1.0, 0.5
SCORING_TOL = 1e-6
# check criteria (PREREG 3)
S2_EVENT_TOL, S2_MEAN_TOL = 1e-4, 1e-6
S3_OZ_TOL, S3_LATTICE_TOL = 1e-3, 0.01
S4_RECOMB_TOL, S4_ABAR_TOL, S4_HARD_TOL, S4_N_MIN, S4_N_MAX = 1e-6, 1e-5, 2e-5, 545, 546
S5_MAX, S5_MEAN, S5_EVENTS = 0.02, 1e-3, 4096
S6_EVENTS, S6_POINTS = 64, 256
S7_EVENTS_A, S7_MEAN_A, S7_NLL_TOL = 256, 2e-3, 0.3e-4
S13_EVENT_TOL, S13_MEAN_TOL = 1e-4, 1e-6
CHECK_SEED = 20261203                                  # fixed seed of the check samples (S5 - S7), set before any data


class HardStop(RuntimeError):
    """A failed check (PLAN.md section 23, item 13): the job stops at once and waits for the user."""

    def __init__(self, check: str, msg: str):
        super().__init__(f"{check}: {msg}")
        self.check = check


def hard_stop(check: str, msg: str):
    raise HardStop(check, msg)


class Ctx:
    smoke = False
    stages = dict(REAL_STAGES)
    batch: dict = {}


CTX = Ctx()


def log(msg: str) -> None:
    print(f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} {msg}", flush=True)


def configure(smoke: bool) -> None:
    if smoke and os.environ.get(SMOKE_ENV) != "1":
        raise SystemExit(f"smoke mode refused: set {SMOKE_ENV}=1 explicitly (end-to-end testing only; rows under the "
                         f"stages {sorted(SMOKE_STAGES.values())}, never numbers of record)")
    CTX.smoke = bool(smoke)
    CTX.stages = dict(SMOKE_STAGES if smoke else REAL_STAGES)


def stage(arm: str = "theta") -> str:
    return CTX.stages[arm]


def stage_dir(arm: str = "theta") -> Path:
    return lib.MACHINE_DIR / "runs" / stage(arm)


def tables_dir() -> Path:
    return stage_dir("theta") / "tables"


def checks_file() -> Path:
    return stage_dir("theta") / "checks.json"


def decisions_file() -> Path:
    return stage_dir("theta") / "decisions.json"


def bases_file() -> Path:
    return stage_dir("theta") / "bases.json"


# ----------------------------------------------------------------------------------------------------------------------
# json helpers
# ----------------------------------------------------------------------------------------------------------------------
def read_json(p, default=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else default


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, Path):
        return paths.portable(o)
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    return o


def write_json(obj, path) -> None:
    path = paths.check_output_path(Path(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    train.atomic_write_json(json.loads(paths.scrub_str(json.dumps(_jsonable(obj)))), path)


def decisions() -> dict:
    return read_json(decisions_file(), {}) or {}


def record_decision(key: str, name: str, value) -> None:
    d = decisions()
    d.setdefault(key, {})[name] = value
    write_json(d, decisions_file())


def checks() -> dict:
    return read_json(checks_file(), {}) or {}


def record_check(key: str, value: dict) -> dict:
    """Write the measured values of a check to checks.json (PREREG 3: 'every check writes its measured values')."""
    d = checks()
    d[key] = {**value, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "smoke": CTX.smoke}
    write_json(d, checks_file())
    return d[key]


def check_or_stop(key: str, value: dict) -> dict:
    """Record a check; a check that ran and failed is a hard stop. ``value["status"]``: "passed" | "failed" |
    "not run on smoke data: <reason>" (smoke mode only)."""
    st = value.get("status")
    if st not in ("passed", "failed") and not (CTX.smoke and str(st).startswith("not run on smoke data")):
        raise ValueError(f"check {key}: bad status {st!r}")
    rec = record_check(key, value)
    log(f"[check {key}] {st}" + (f" - {value.get('summary')}" if value.get("summary") else ""))
    if st == "failed":
        hard_stop(f"check {key}", value.get("summary") or json.dumps(_jsonable(value))[:400])
    return rec


# ----------------------------------------------------------------------------------------------------------------------
# frozen objects (PREREG 1.2, B1)
# ----------------------------------------------------------------------------------------------------------------------
def frozen_config() -> dict:
    if not FROZEN_FILE.exists():
        hard_stop("reference", f"{paths.portable(FROZEN_FILE)} missing")
    return json.loads(FROZEN_FILE.read_text())


def role_names(cfg: Optional[dict] = None) -> dict:
    """{role: (stage, name)} of the eight frozen objects (real: frozen.json; smoke: its smoke stand-ins)."""
    cfg = cfg or frozen_config()
    if CTX.smoke:
        return {r: tuple(cfg["smoke_standins"][r]) for r in ROLES}
    nf, cf = cfg["network_finalist"], cfg["closed_form_finalist"]
    names = {"N0": nf["chain0"], "N1": nf["chain1"], "N16_0": nf["k16_twin"]["chain0"],
             "N16_1": nf["k16_twin"]["chain1"], "F0": cf["chain0"], "F1": cf["chain1"],
             "F16_0": cf["k16_twin"]["chain0"], "F16_1": cf["k16_twin"]["chain1"]}
    return {r: (cfg["objects"][n]["stage"], n) for r, n in names.items()}


def runs_root() -> Path:
    return lib.MACHINE_DIR / "runs"


def role_model_file(role: str) -> Path:
    st, name = role_names()[role]
    return runs_root() / st / name / "model.pt"


def role_row(role: str) -> Optional[dict]:
    st, name = role_names()[role]
    return registry.registered_row(st, name, stream_id=lib.live_stream_id(), ckpt=role_model_file(role),
                                   need_guards=True)


def _row_hashes(r: dict) -> dict:
    g = (r.get("guards") or {}).get("arrays") or {}
    return {"checkpoint_sha256": r.get("checkpoint_sha256"), "weights_sha256": r.get("weights_sha256"),
            "val_nll_sha256": r.get("val_nll_sha256"), "k1024_sha256": (g.get("k1024") or {}).get("sha256"),
            "bulk_zb1221_sha256": (g.get("bulk_zb1221") or {}).get("sha256"), "k": r.get("k")}


def expected_hashes() -> dict:
    """{role: expected hashes}: real mode from frozen.json; smoke from frozen_smoke.json (written from the live smoke
    rows at the first verify and checked afterwards)."""
    if not CTX.smoke:
        cfg = frozen_config()
        return {r: {k: cfg["objects"][n][k] for k in ("checkpoint_sha256", "weights_sha256", "val_nll_sha256",
                                                       "k1024_sha256", "bulk_zb1221_sha256", "k")}
                for r, (_, n) in role_names(cfg).items()}
    f = stage_dir("theta") / "frozen_smoke.json"
    rec = read_json(f)
    if rec is None:
        rec = {"what": "smoke stand-ins of the frozen objects (hashes of the live smoke rows); NOT numbers of record",
               "roles": {}}
        for r in ROLES:
            row = role_row(r)
            if row is None:
                hard_stop("reference", f"smoke: the stand-in {role_names()[r]} for {r} has no guarded row on the live "
                          "stream (run the Track A / Track B smoke states into this output root first)")
            rec["roles"][r] = {"stage": role_names()[r][0], "name": role_names()[r][1], **_row_hashes(row)}
        write_json(rec, f)
    return {r: {k: v for k, v in e.items() if k not in ("stage", "name")} for r, e in rec["roles"].items()}


def verify_frozen() -> dict:
    """PREREG 1.2: the registry rows of the frozen objects (and twins) carry exactly the pinned hashes, every model
    file its checkpoint hash, and the built model the weights hash."""
    exp = expected_hashes()
    out = {}
    for r in ROLES:
        st, name = role_names()[r]
        f = role_model_file(r)
        if not f.exists():
            hard_stop("reference", f"{r} = {st}/{name}: model file {paths.portable(f)} missing")
        fsha = provenance.sha256_file(f)
        row = role_row(r)
        if row is None:
            hard_stop("reference", f"{r} = {st}/{name}: no guarded registry row on the live stream with the checkpoint "
                      f"SHA-256 {fsha[:12]}")
        have = _row_hashes(row)
        bad = {k: (have.get(k), v) for k, v in exp[r].items() if have.get(k) != v}
        if fsha != exp[r]["checkpoint_sha256"]:
            bad["model_file_sha256"] = (fsha, exp[r]["checkpoint_sha256"])
        if bad:
            hard_stop("reference", f"{r} = {st}/{name}: hashes differ from the frozen-objects file: {bad}")
        obj = torch.load(f, map_location="cpu", weights_only=False)
        w = provenance.weights_sha256(obj["state"])
        if w != exp[r]["weights_sha256"]:
            hard_stop("reference", f"{r} = {st}/{name}: weights of model.pt {w[:12]} differ from the pinned hash")
        out[r] = {"stage": st, "name": name, **have, "row_timestamp": row.get("timestamp")}
    return out


# ----------------------------------------------------------------------------------------------------------------------
# the run list (PREREG 2.4) - every recipe pinned in configs/m2c/list_recipes.json
# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ZSpec:
    """A zero-training row: map = arm applied to the frozen base ``base`` (role or benchmark)."""
    name: str
    arm: str                       # T0 T1d T1n T0h64 T0h256 Tx NC1 NC2 | G Gn Gz Gk Gb GNC1 GNC2
    cls: str                       # P C C+ C- D X S
    base: str                      # N0 N1 F0 F1 N16_0 ... | mlp | formula
    track: str                     # theta | geom
    inputs: str
    comparators: tuple = ("base",)
    full: bool = True              # K = 1024 array as well (rows of class P, C and D)
    notes: str = ""

    def recipe(self) -> dict:
        d = asdict(self)
        d.pop("notes")
        d["comparators"] = list(d["comparators"])
        return d

    def recipe_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.recipe(), sort_keys=True).encode()).hexdigest()[:16]


T_THETA = {"steps": 6000, "lr": 1e-3, "lr_end": 1e-4, "batch": 256, "k_train": 64, "fold": "iid", "k_val": 64,
           "eval_every": 250, "selection": "last", "smooth": 0.0, "weight_decay": 0.0, "fold_rng": "dedicated",
           "clip": 5.0, "ema_decay": 0.999, "deterministic": True}


@dataclass(frozen=True)
class FSpec:
    """A trained arm (PREREG 2.2, training configuration T_Theta)."""
    name: str
    kind: str                      # theta2 | theta3
    mask: int
    seed: int
    chain: int
    cls: str                       # P | C | D | rerun
    start: str                     # the Theta0 start of the chain (comparator of X1, X2, S9)
    comparator: str
    steps: int = 6000
    lr: float = 1e-3
    lr_end: float = 1e-4
    batch: int = 256
    k_train: int = 64
    fold: str = "iid"
    k_val: int = 64
    eval_every: int = 250
    selection: str = "last"
    smooth: float = 0.0
    weight_decay: float = 0.0
    fold_rng: str = "dedicated"
    clip: float = 5.0
    ema_decay: float = 0.999
    deterministic: bool = True
    rerun_of: Optional[str] = None
    notes: str = ""

    def recipe(self) -> dict:
        d = asdict(self)
        d.pop("notes")
        return d

    def recipe_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.recipe(), sort_keys=True, default=str).encode()).hexdigest()[:16]

    @property
    def base_role(self) -> str:
        return f"N{self.chain}"

    @property
    def out_dir(self) -> Path:
        return stage_dir("theta") / self.name


TI, GI = cond.THETA_INPUTS, cond.GEOM_INPUTS


def zero_theta_specs() -> list:
    L = []
    for c in (0, 1):
        L.append(ZSpec(f"T0_N_c{c}", "T0", "P", f"N{c}", "theta", TI, notes="P1: Theta0 on N*"))
    for c in (0, 1):
        L.append(ZSpec(f"T0_F_c{c}", "T0", "P", f"F{c}", "theta", TI, notes="P2: Theta0 on F*"))
    for b in ("N", "F"):
        for c in (0, 1):
            L.append(ZSpec(f"T1d_{b}_c{c}", "T1d", "D", f"{b}{c}", "theta", TI, notes="Theta1-diag (null reference)"))
    L.append(ZSpec("T1n_N_c0", "T1n", "X", "N0", "theta", TI, full=False, notes="Theta1-naive (labelled)"))
    L.append(ZSpec("T0h64_N_c0", "T0h64", "X", "N0", "theta", TI, ("T0_N_c0",), full=False,
                   notes="sensitivity: 64 hard bins (the audit's construct)"))
    L.append(ZSpec("T0h256_N_c0", "T0h256", "X", "N0", "theta", TI, ("T0_N_c0",), full=False,
                   notes="sensitivity: 256 hard bins"))
    L.append(ZSpec("Tx_N_c0", "Tx", "C+", "N0", "theta", TI, ("T0_N_c0",), notes="exploit probe (positive control)"))
    for arm in ("NC1", "NC2"):
        for b in ("N", "F"):
            L.append(ZSpec(f"{arm}_{b}_c0", arm, "C-", f"{b}0", "theta", TI, ("base", f"T0_{b}_c0"),
                           notes="Theta0 with the theta of another event (pi_1)" if arm == "NC1"
                           else "Theta0 with theta permuted inside quintiles (pi_2)"))
    for b in ("N16", "F16"):
        for c in (0, 1):
            L.append(ZSpec(f"T0_{b}_c{c}", "T0", "X", f"{b}_{c}", "theta", TI, full=False,
                           notes="Theta0 on the K = 16 twin (PREREG 6.4)"))
    for b in BENCH:
        L.append(ZSpec(f"T0h64_{b}", "T0h64", "X", b, "theta", TI, full=False,
                       notes="the audit's construct on the benchmark, H200 fold points"))
    return L


def zero_geom_specs() -> list:
    L = []
    for b in ("N", "F"):
        for c in (0, 1):
            L.append(ZSpec(f"G_{b}_c{c}", "G", "P", f"{b}{c}", "geom", GI["origin"],
                           notes=("P5" if b == "N" else "P6") + ": G (ratio form, true origin)"))
    for arm, lab, note in (("Gn", "origin", "G-naive"), ("Gz", "line_z", "G-line-z (uses the depth of the first hit "
                                                                           "layer)"),
                           ("Gk", "line_k", "G-line-k (kinematics only)"), ("Gb", "origin", "G-all (all faces)")):
        for b in ("N", "F"):
            L.append(ZSpec(f"{arm}_{b}_c0", arm, "S", f"{b}0", "geom", GI[lab], notes=note))
    for arm in ("GNC1", "GNC2"):
        for b in ("N", "F"):
            L.append(ZSpec(f"{arm}_{b}_c0", arm, "C-", f"{b}0", "geom", GI["origin"], ("base", f"G_{b}_c0"),
                           notes="G with the acceptance of another event (" + ("pi_1" if arm == "GNC1" else "pi_2")
                           + ")"))
    for b in ("N16", "F16"):
        for c in (0, 1):
            L.append(ZSpec(f"G_{b}_c{c}", "G", "X", f"{b}_{c}", "geom", GI["origin"], full=False,
                           notes="G on the K = 16 twin (PREREG 6.4)"))
    for b in BENCH:
        L.append(ZSpec(f"G_{b}", "G", "X", b, "geom", GI["origin"], full=False,
                       notes="G on the benchmark, H200 fold points"))
    return L


def fit_specs() -> list:
    L = []
    for s in (0, 1):
        L.append(FSpec(f"T2_s{s}", "theta2", 1, s, s, "P", f"T0_N_c{s}", f"T2c_s{s}",
                       notes="Theta2 (P4 against T0_N; P3 against T2c)"))
        L.append(FSpec(f"T2c_s{s}", "theta2", 0, s, s, "C", f"T0_N_c{s}", f"T0_N_c{s}",
                       notes="Theta2c: the theta input masked (m = 0)"))
    L.append(FSpec("T3_s0", "theta3", 1, 0, 0, "D", "T0_N_c0", "T3c_s0", notes="Theta3 (diagnostic only)"))
    L.append(FSpec("T3c_s0", "theta3", 0, 0, 0, "C", "T0_N_c0", "T0_N_c0",
                   notes="Theta3c: continued training of N* under the Theta0 factor (m = 0)"))
    return L


def x2_spec(s: FSpec) -> FSpec:
    """The convergence rerun (PREREG 4.1): 12,000 steps, nothing else changed."""
    return replace(s, name=f"{s.name}_x2", cls="rerun", steps=2 * s.steps, rerun_of=s.name,
                   comparator=(f"{s.comparator}_x2" if s.comparator.startswith("T2") else s.comparator),
                   notes=f"convergence rerun of {s.name} (doubled steps)")


def all_zero_specs() -> list:
    return zero_theta_specs() + zero_geom_specs()


def zspec_map() -> dict:
    return {s.name: s for s in all_zero_specs()}


def fspec_map(with_x2: bool = True) -> dict:
    m = {s.name: s for s in fit_specs()}
    if with_x2:
        for s in fit_specs():
            if s.kind == "theta2":
                m[x2_spec(s).name] = x2_spec(s)
    return m


CONSTANTS = {"floor": cond.FLOOR, "nsub": cond.NSUB, "nphi": cond.NPHI, "n_theta_nodes": cond.N_THETA_NODES,
             "hard_bins": list(cond.HARD_BINS), "front_plane": cond.FRONT_PLANE, "volume": cond.VOLUME_KIND,
             "gate": [cond.GATE_Z0, cond.GATE_WIDTH], "u": [cond.U_SHIFT, cond.U_SCALE],
             "probe": [cond.PROBE_Z_COS, cond.PROBE_LOG_FACTOR], "permutation_seed": cond.PERMUTATION_SEED,
             "quintiles": list(cond.QUINTILE_PROBS), "stratum_mm": cond.S_STRATUM_MM, "z_line_k": cond.Z_LINE_K,
             "convergence": [CONVERGED_MOVE, CONV_WINDOW, CONV_N], "check_seed": CHECK_SEED,
             "t_theta": T_THETA}


def constants_hash() -> str:
    return hashlib.sha256(json.dumps(CONSTANTS, sort_keys=True).encode()).hexdigest()[:16]


def pinned() -> dict:
    if not PIN_FILE.exists():
        hard_stop("recipe pin", f"{paths.portable(PIN_FILE)} missing: the recipes are not pinned")
    return json.loads(PIN_FILE.read_text())


def check_pins() -> dict:
    p = pinned()
    bad = []
    for s in all_zero_specs():
        if (p.get("zero") or {}).get(s.name) != s.recipe_hash():
            bad.append(s.name)
    for n, s in fspec_map().items():
        if (p.get("fits") or {}).get(n) != s.recipe_hash():
            bad.append(n)
    if p.get("constants") != constants_hash():
        bad.append("constants")
    inp = p.get("inputs") or {}
    want = {"origin_file_sha256": ORIGIN_SHA256, "origin_json_sha256": ORIGIN_JSON_SHA256,
            "geometry_py_sha256": GEOMETRY_PY_SHA256, **{f"{k}_sha256": v for k, v in LAPTOP_RECORD_SHA256.items()}}
    if inp != want:
        bad.append("inputs")
    if bad:
        hard_stop("recipe pin", f"recipes differ from the pinned file {paths.portable(PIN_FILE)}: {bad[:8]}")
    if paths.pristine_mode() and not str(PIN_FILE.resolve()).startswith(str(paths.REPO_ROOT.resolve())):
        hard_stop("recipe pin", "the pin file must be the tracked file inside the clone")
    return p


def pins_dict() -> dict:
    """The content of configs/m2c/list_recipes.json (machine-independent)."""
    return {"source": "scripts/run_m2c.py - results/m2c_theta/PREREG.md section 2.4",
            "zero": {s.name: s.recipe_hash() for s in all_zero_specs()},
            "fits": {n: s.recipe_hash() for n, s in fspec_map().items()},
            "constants": constants_hash(),
            "inputs": {"origin_file_sha256": ORIGIN_SHA256, "origin_json_sha256": ORIGIN_JSON_SHA256,
                       "geometry_py_sha256": GEOMETRY_PY_SHA256,
                       **{f"{k}_sha256": v for k, v in LAPTOP_RECORD_SHA256.items()}}}


def write_pins() -> None:
    """Laptop only (never in pristine mode, i.e. never on the H200); works with the GPU hidden."""
    if paths.pristine_mode() or not (machine.is_laptop_of_record()
                                     or machine.machine_tag().fields.get("gpu_name") == "cpu"):
        raise SystemExit("--pin runs on the laptop only (the file is committed from there)")
    out = pins_dict()
    PIN_FILE.parent.mkdir(parents=True, exist_ok=True)
    PIN_FILE.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"pinned {len(out['zero'])} zero-training rows and {len(out['fits'])} fits in {paths.portable(PIN_FILE)}")


# ----------------------------------------------------------------------------------------------------------------------
# data, origins, tables, bases (cached per process)
# ----------------------------------------------------------------------------------------------------------------------
_C: dict = {}


def data_cpu():
    if "tv" not in _C:
        log("loading train / val from the cache (CPU)")
        _C["tv"] = sfm_data.load_sets(("train", "val"), device="cpu")
    return _C["tv"]


def standin_dir() -> Path:
    return stage_dir("theta") / "standin_origin"


def origin_source() -> dict:
    """Where the frame origins come from: the shipped file (real mode) or a labelled stand-in (smoke mode: the
    straight-line origin O^z from theta, phi, z_b of the cache, written once into the smoke stage)."""
    if not CTX.smoke:
        return {"cache_dir": paths.CACHE_DIR, "stand_in": False, "file": paths.CACHE_DIR / Path(ORIGIN_REL).name}
    d = standin_dir()
    f = d / Path(ORIGIN_REL).name
    if not f.exists():
        sets, extras = data_cpu()
        per = {}
        for split in ("train", "val"):
            ex = extras[split]
            o = cond.straight_line_origins(ex["theta"], ex["phi"], sets[split].ev["zb"].numpy())
            per[split] = {"event_number": ex["event_number"], "origin": o, "rows": np.zeros(len(o), dtype=np.int64),
                          "spread": np.zeros_like(o)}
        paths.check_output_path(d)
        d.mkdir(parents=True, exist_ok=True)
        geometry.save_origins(per, cache_dir=d, extra_meta={
            "STAND_IN": "SMOKE STAND-IN of the M2C build (test copy): straight-line origin O^z from theta, phi and z_b "
                        "of the cache; NOT the energy-weighted centroid of the first hit layer; no number of record",
            "source": "scripts/run_m2c.py --smoke"})
        log(f"[smoke] stand-in origin file written: {paths.portable(f)} (straight-line origin, labelled)")
    return {"cache_dir": d, "stand_in": True, "file": f}


def origins(split: str) -> np.ndarray:
    key = f"origins_{split}"
    if key not in _C:
        src = origin_source()
        _, extras = data_cpu()
        _C[key] = geometry.load_origins(split, event_numbers=extras[split]["event_number"], cache_dir=src["cache_dir"],
                                        check_sha=True)
    return _C[key]


def tables(device=None) -> cond.ThetaTables:
    key = ("tables", str(device))
    if key not in _C:
        if not (tables_dir() / cond.TABLES_RECORD).exists():
            hard_stop("reference", "the tables do not exist: run the phase 'tables' first")
        t = cond.load_tables(tables_dir())
        _C[key] = t if device is None else t.device_copy(device)
    return _C[key]


def table_hashes(*names) -> dict:
    h = tables().hashes()
    return {n: h[n] for n in names}


def dev():
    return common.DEVICE


def val_gpu():
    if "val" not in _C:
        sets, extras = data_cpu()
        _C["val"] = registry.ValidationSet(sets["val"].to(dev()), extras["val"]["event_number"])
    return _C["val"]


def theta_val() -> torch.Tensor:
    if "theta_val" not in _C:
        _C["theta_val"] = cond.theta_aux(data_cpu()[1]["val"]["theta"]).to(dev())
    return _C["theta_val"]


def theta_train() -> torch.Tensor:
    if "theta_train" not in _C:
        _C["theta_train"] = cond.theta_aux(data_cpu()[1]["train"]["theta"]).to(dev())
    return _C["theta_train"]


def perms() -> dict:
    if "perms" not in _C:
        _C["perms"] = cond.permutations(data_cpu()[1]["val"]["theta"])
    return _C["perms"]


def hit_masks() -> dict:
    if "hit_masks" not in _C:
        from sfm.models.dist_factory import acceptance_template
        _C["hit_masks"] = cond.hit_class_masks(data_cpu()[0]["val"], acceptance_template("stored", "cpu"))
    return _C["hit_masks"]


def base_model(key: str):
    """The frozen object of a role, or a benchmark, on the GPU in eval mode (weights verified)."""
    ck = ("model", key)
    if ck in _C:
        return _C[ck]
    if key in BENCH:
        from sfm import legacy
        m = legacy.load_mlp_std(dev()) if key == "mlp" else legacy.load_component_formula(data_cpu()[0]["train"])
        m = m.to(dev()).eval()
    else:
        st, name = role_names()[key]
        m = models.load_run(f"{st}/{name}", models.BuildContext(device=dev(), train=None, seed=0, log=log,
                                                                 skip_init=True, results_dir=runs_root())).eval()
        w = provenance.weights_sha256(m.state_dict())
        if w != expected_hashes()[key]["weights_sha256"]:
            hard_stop("reference", f"{key}: the rebuilt model's weights {w[:12]} differ from the pinned hash")
    for p in m.parameters():
        p.requires_grad_(False)
    _C[ck] = m
    return m


def base_k(key: str) -> int:
    if key in BENCH:
        return {"mlp": 3841, "formula": 101}[key]
    return int(expected_hashes()[key]["k"])


def base_arrays(key: str) -> dict:
    """The registered theta-blind arrays of a base: {"k64", "k1024", "bulk_zb1221": TaggedArray}."""
    ck = ("base_arrays", key)
    if ck in _C:
        return _C[ck]
    if key in BENCH:
        rs = registry.reference_set(need_guards=True)
        out = {"k64": rs.bench[key], "k1024": rs.guards[key]["k1024"], "bulk_zb1221": rs.guards[key]["bulk_zb1221"]}
    else:
        r = role_row(key)
        out = {k: registry.row_array(r, kind=k) for k in ("k64", "k1024", "bulk_zb1221")}
    _C[ck] = out
    return out


def base_label(key: str) -> dict:
    if key in BENCH:
        return {"key": key, "stage": "reference set", "name": key, "chain": None}
    st, name = role_names()[key]
    ch = int(key[-1]) if key[-1] in "01" else None
    return {"key": key, "stage": st, "name": name, "chain": ch,
            "val_nll_sha256": expected_hashes()[key]["val_nll_sha256"]}


# ----------------------------------------------------------------------------------------------------------------------
# maps of the zero-training rows (PREREG 2.1, 2.3)
# ----------------------------------------------------------------------------------------------------------------------
def make_map(s: ZSpec) -> Callable:
    T = tables(dev())
    base = base_model(s.base)
    th = theta_val()
    p = perms()
    pi1 = torch.as_tensor(p["pi1"], device=dev())
    pi2 = torch.as_tensor(p["pi2"], device=dev())
    ab = T.abar

    def acc(variant, idx):
        return T.val_acceptance(variant, idx, dev())

    def fn(b, idx):
        i = torch.as_tensor(idx, device=dev())
        lp = base(b.lnp)
        if s.arm == "T0":
            return cond.renorm(cond.theta0_pre(lp, T.template(th[i]), ab["FS"]))
        if s.arm == "NC1":
            return cond.renorm(cond.theta0_pre(lp, T.template(th[pi1[i]]), ab["FS"]))
        if s.arm == "NC2":
            return cond.renorm(cond.theta0_pre(lp, T.template(th[pi2[i]]), ab["FS"]))
        if s.arm == "T1d":
            return cond.renorm(cond.factor_pre(lp, acc("F", idx), ab["F"]))
        if s.arm == "T1n":
            return cond.renorm(cond.factor_pre(lp, acc("F", idx), None))
        if s.arm in ("T0h64", "T0h256"):
            return cond.renorm(cond.factor_pre(lp, T.hard_template(th[i], int(s.arm[3:])), ab["FS"]))
        if s.arm == "Tx":
            return cond.renorm(cond.probe_pre(lp, T.template(th[i]), ab["FS"], th[i]))
        if s.arm == "G":
            return cond.renorm(cond.factor_pre(lp, acc("FS", idx), ab["FS"]))
        if s.arm == "Gn":
            return cond.renorm(cond.factor_pre(lp, acc("FS", idx), None))
        if s.arm == "Gz":
            return cond.renorm(cond.factor_pre(lp, acc("FS_line_z", idx), ab["FS_line_z"]))
        if s.arm == "Gk":
            return cond.renorm(cond.factor_pre(lp, acc("FS_line_k", idx), ab["FS_line_k"]))
        if s.arm == "Gb":
            return cond.renorm(cond.factor_pre(lp, acc("FSB", idx), ab["FSB"]))
        if s.arm in ("GNC1", "GNC2"):
            perm = p["pi1"] if s.arm == "GNC1" else p["pi2"]
            return cond.renorm(cond.factor_pre(lp, acc("FS", perm[np.asarray(idx)]), ab["FS"]))
        raise KeyError(f"unknown arm {s.arm}")
    return fn


ARM_TABLES = {"T0": ("T", "v_nodes", "abar_FS"), "NC1": ("T", "v_nodes", "abar_FS"), "NC2": ("T", "v_nodes", "abar_FS"),
              "T1d": ("val_counts_F", "abar_F"), "T1n": ("val_counts_F",),
              "T0h64": ("hard64_T", "hard64_edges", "abar_FS"), "T0h256": ("hard256_T", "hard256_edges", "abar_FS"),
              "Tx": ("T", "v_nodes", "abar_FS"), "G": ("val_counts_FS", "abar_FS"), "Gn": ("val_counts_FS",),
              "Gz": ("val_counts_FS_line_z", "abar_FS_line_z"), "Gk": ("val_counts_FS_line_k", "abar_FS_line_k"),
              "Gb": ("val_counts_FSB", "abar_FSB"), "GNC1": ("val_counts_FS", "abar_FS"),
              "GNC2": ("val_counts_FS", "abar_FS")}


def zrow(name: str) -> Optional[dict]:
    s = zspec_map()[name]
    return registry.registered_row(stage(s.track), name, stream_id=lib.live_stream_id(), conditioned=True)


def frow(name: str) -> Optional[dict]:
    return registry.registered_row(stage("theta"), name, stream_id=lib.live_stream_id(), conditioned=True)


def score_zero(s: ZSpec) -> dict:
    r = zrow(s.name)
    if r is not None:
        if r.get("config_hash") != s.recipe_hash():
            hard_stop("reference", f"{s.name}: the registered row carries recipe {r.get('config_hash')}, the pinned "
                      f"recipe is {s.recipe_hash()}")
        return r
    row = registry.evaluate_conditioned(
        make_map(s), s.name, stage(s.track), val_gpu(), inputs=s.inputs, base=base_label(s.base),
        tables=table_hashes(*ARM_TABLES[s.arm]), k=base_k(s.base), full=s.full, hit_masks=hit_masks(),
        meta={"config": s.recipe(), "config_hash": s.recipe_hash(), "cls": s.cls, "arm": s.arm, "smoke": CTX.smoke,
              "comparators": list(s.comparators), "notes": s.notes or None,
              "origin_stand_in": bool(origin_source()["stand_in"])})
    log(f"[{s.name}] registered ({s.cls}, inputs {s.inputs}): val {row['val_mean']:.6f}, bulk {row['bulk']['mean']}")
    return row


# ----------------------------------------------------------------------------------------------------------------------
# phase verify
# ----------------------------------------------------------------------------------------------------------------------
def verify_shipped() -> dict:
    """PREREG 7.1: the origin file and its sidecar (hash, contains_test_events false) and the three laptop records
    (sfm.provenance.laptop_record against transfer/SHA256SUMS). Smoke mode: the stand-in origin is labelled and the
    laptop records are reported as absent if the test copy does not hold them."""
    out = {"origin": {}, "laptop_records": {}}
    src = origin_source()
    if src["stand_in"]:
        out["origin"] = {"stand_in": True, "file": paths.portable(src["file"])}
    else:
        f, js = paths.MARTIN_DIR / ORIGIN_REL, paths.MARTIN_DIR / ORIGIN_JSON_REL
        if not (f.exists() and js.exists()):
            hard_stop("reference", f"the origin file {ORIGIN_REL} (+ sidecar) is not at its live path (PREREG 7.1)")
        sha, jsha = provenance.sha256_file(f), provenance.sha256_file(js)
        meta = json.loads(js.read_text())
        want_in = lib.input_hashes()
        bad = []
        if sha != ORIGIN_SHA256 or meta.get("sha256") != ORIGIN_SHA256:
            bad.append(f"origin file SHA-256 {sha[:12]} (sidecar {str(meta.get('sha256'))[:12]})")
        if jsha != ORIGIN_JSON_SHA256:
            bad.append(f"sidecar SHA-256 {jsha[:12]}")
        for rel, h in ((f"shape-form-martin/{ORIGIN_REL}", sha), (f"shape-form-martin/{ORIGIN_JSON_REL}", jsha)):
            if want_in.get(rel) != h:
                bad.append(f"{rel}: not in transfer/SHA256SUMS (inputs) with this hash")
        if meta.get("contains_test_events") is not False:
            bad.append("contains_test_events is not false")
        if bad:
            hard_stop("reference", "origin file: " + "; ".join(bad))
        out["origin"] = {"stand_in": False, "sha256": sha, "json_sha256": jsha, "contains_test_events": False}
    for key, rel in LAPTOP_RECORDS.items():
        rec = provenance.laptop_record(rel, allow_original=not paths.pristine_mode())
        ok = rec["verified"] and rec["sha256"] == LAPTOP_RECORD_SHA256[key]
        out["laptop_records"][key] = {"where": rec["where"], "verified": bool(ok), "sha256": rec["sha256"]}
        if not ok and not CTX.smoke:
            hard_stop("reference", f"laptop record {rel}: {rec['where'] or 'absent'} / not verified against "
                      "transfer/SHA256SUMS (PREREG 7.1)")
    return out


def laptop_record_path(key: str) -> Optional[Path]:
    rec = provenance.laptop_record(LAPTOP_RECORDS[key], allow_original=not paths.pristine_mode())
    if rec["path"] is None or not rec["verified"] or rec["sha256"] != LAPTOP_RECORD_SHA256[key]:
        return None
    return Path(rec["path"])


def phase_verify() -> dict:
    check_pins()
    out = {"frozen": verify_frozen(), "shipped": verify_shipped(), "recipes_pinned": True}
    g = provenance.sha256_file(paths.SFM_DIR / "geometry.py")
    if g != GEOMETRY_PY_SHA256:
        hard_stop("reference", f"src/sfm/geometry.py has SHA-256 {g[:12]}, the pinned one is {GEOMETRY_PY_SHA256[:12]}")
    out["geometry_py_sha256"] = g
    want = lib.input_hashes()
    out["benchmark_files"] = {}
    for rel in ("shape-form-proton/results/particles/pion/mlp_std.pt",
                "shape-form-proton/results/particles/pion/new3_std_n3.pt",
                "shape-form-proton/results/particles/pion/abar.pt"):
        sha = provenance.sha256_file(paths.REPO_ROOT / rel)
        if sha != want.get(rel):
            hard_stop("reference", f"{rel}: SHA-256 {sha[:12]} differs from transfer/SHA256SUMS")
        out["benchmark_files"][rel] = sha
    rs = registry.reference_set(need_guards=True)
    out["reference_set"] = {"dir": paths.portable(rs.dir), "parity": rs.manifest.get("parity", {}).get("verdict")}
    write_json({**decisions(), "verify": out}, decisions_file())
    log(f"verify: frozen objects {[(r, v['name']) for r, v in out['frozen'].items()]}; origin "
        f"{'STAND-IN (smoke)' if out['shipped']['origin'].get('stand_in') else 'shipped file verified'}; laptop "
        f"records {[(k, v['verified']) for k, v in out['shipped']['laptop_records'].items()]}; recipes pinned")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# phase tables
# ----------------------------------------------------------------------------------------------------------------------
def phase_tables() -> dict:
    if (tables_dir() / cond.TABLES_RECORD).exists():
        t = tables()
        log(f"tables: exist ({paths.portable(tables_dir())}), hashes verified; never recomputed or overwritten")
        return t.record
    sets, extras = data_cpu()
    src = origin_source()
    o_tr, o_va = origins("train"), origins("val")

    def job():
        t0 = time.time()
        tr, va = sets["train"], sets["val"]
        tb = cond.build_tables(tr.ev["R"], o_tr, extras["train"]["theta"], extras["train"]["phi"],
                               tr.ev["zb"].numpy(), va.ev["R"], o_va, extras["val"]["theta"], extras["val"]["phi"],
                               va.ev["zb"].numpy(), device=dev(), log=log)
        rec = cond.save_tables(tb, tables_dir(), provenance_record={
            "origin_file": paths.portable(src["file"]), "origin_file_sha256": provenance.sha256_file(src["file"]),
            "origin_stand_in": bool(src["stand_in"]),
            "geometry_py_sha256": provenance.sha256_file(paths.SFM_DIR / "geometry.py"),
            "conditioned_py_sha256": provenance.sha256_file(paths.SFM_DIR / "conditioned.py"),
            "frozen_json_sha256": provenance.sha256_file(FROZEN_FILE), "machine_id": lib.MACHINE.id,
            "git": machine.git_state(), "n_val": int(len(va)), "seconds": time.time() - t0,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        return rec
    rec = lib.run_on_gpu(f"m2c tables {stage()}", job)
    lib.free_cuda()
    log(f"tables: written ({len(rec['arrays_sha256'])} arrays) in {paths.portable(tables_dir())}; node counts "
        f"{min(rec['counts'])} ... {max(rec['counts'])}")
    return rec


# ----------------------------------------------------------------------------------------------------------------------
# phase checks: S1 - S8, S11 (PREREG 3)
# ----------------------------------------------------------------------------------------------------------------------
def _bit(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return bool(a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True))


def _stratum():
    zb = data_cpu()[0]["val"].ev["zb"].numpy()
    return np.flatnonzero(zb >= registry.ZB_STRATUM_MM)


def pass_through(key: str) -> dict:
    """S1 for one base: the conditioned scoring path with the base's own output as the per-event map (no factor, no
    renormalisation). Returns the arrays and the comparison with the registered ones; saves the pass-through hit-term
    classes and mass monitors as theta-blind tagged arrays under runs/<stage>/bases/<key>/."""
    base = base_model(key)
    val = val_gpu()
    fn = lambda b, idx: base(b.lnp)                                                              # noqa: E731
    r64 = cond.score_maps(fn, val.showers, K=registry.EVAL_K, keep_hits=True, monitors=True)
    idx_s = _stratum()
    sub = val.showers.subset(torch.as_tensor(idx_s, device=val.showers.off.device))
    rb = cond.score_maps(fn, sub, idx_s, K=registry.EVAL_K, bulk=metric.Bulk(**registry.BULK_SPEC))
    r1k = cond.score_maps(fn, val.showers, K=registry.K_GUARD, chunk=registry.GUARD_CHUNK)
    reg = base_arrays(key)
    cmp_ = {"k64": _bit(r64["nll"], reg["k64"].values), "bulk_zb1221": _bit(rb["nll"], reg["bulk_zb1221"].values),
            "k1024": _bit(r1k["nll"], reg["k1024"].values)}
    out = {"bit_identical": cmp_, "registered_sha256": {k: v.sha256 for k, v in reg.items()},
           "pass_through_sha256": {"k64": provenance.sha256_array(r64["nll"]),
                                   "bulk_zb1221": provenance.sha256_array(rb["nll"]),
                                   "k1024": provenance.sha256_array(r1k["nll"])}}
    if not all(cmp_.values()):
        for k, ok in cmp_.items():
            if not ok:
                a = {"k64": r64, "bulk_zb1221": rb, "k1024": r1k}[k]["nll"]
                out.setdefault("differences", {})[k] = provenance.tolerance_check(a, reg[k].values, top=3)
        return out
    terms = cond.hit_terms(r64["hit"], r64["weight_sum"], r64["log_mass"], hit_masks())
    st = registry.live_stream()
    pts, m = st["points"], st["machine"]
    d = stage_dir("theta") / "bases" / key
    saved = {}
    for c, a in terms.items():
        p = registry._points(pts["split_fingerprint"], pts["grid"], "k64")
        p = provenance.points_tag(grid=p["grid"], K=p["K"], split_fingerprint=p["split_fingerprint"], seed=p["seed"],
                                  batch=p["batch"], subset=f"g_region:{c}")
        ta = provenance.save_tagged(d / f"g_region_{c}.npy", a, p, m, label=f"base {key}:g_region:{c}")
        saved[f"part:{c}"] = {"path": os.path.relpath(ta.path, paths.OUT_RESULTS), "sha256": ta.sha256}
    for k_, a in r64["monitors"].items():
        p = provenance.points_tag(grid=pts["grid"], K=registry.EVAL_K, split_fingerprint=pts["split_fingerprint"],
                                  seed=registry.EVAL_SEED, batch=registry.EVAL_BATCH, subset=f"mass:{k_}")
        ta = provenance.save_tagged(d / f"mass_{k_}.npy", a, p, m, label=f"base {key}:mass:{k_}")
        saved[f"monitor:{k_}"] = {"path": os.path.relpath(ta.path, paths.OUT_RESULTS), "sha256": ta.sha256}
    out["pass_through_arrays"] = saved
    out["decomposition_residual_max"] = float(np.abs(terms["flagged"] + terms["inner"] + terms["normalisation"]
                                                     - r64["nll"].astype(np.float64)).max())
    return out


def check_s1() -> dict:
    keys = list(ROLES) + list(BENCH)
    res = {k: pass_through(k) for k in keys}
    four = ("N0", "N1", "F0", "F1")
    ok4 = all(all(res[k]["bit_identical"].values()) for k in four)
    ok_all = all(all(res[k]["bit_identical"].values()) for k in keys)
    if ok_all:
        bases = {}
        for k in keys:
            reg = base_arrays(k)
            arrays = {kind: {"path": os.path.relpath(ta.path, paths.OUT_RESULTS), "sha256": ta.sha256}
                      for kind, ta in reg.items()}
            arrays.update(res[k]["pass_through_arrays"])
            bases[k] = {**base_label(k), "k": base_k(k), "arrays": arrays}
        write_json({"what": "bases of the zero-training rows: registered arrays and pass-through arrays certified by "
                            "check S1 - the allowed set of sfm.provenance.cross_boundary_delta", "bases": bases,
                    "stream_id": lib.live_stream_id(), "smoke": CTX.smoke}, bases_file())
    st = "passed" if ok_all else "failed"
    return check_or_stop("S1", {"status": st, "criterion": "bit for bit: K = 64, K = 1024 and bulk arrays of N*0, N*1, "
                                "F*0, F*1 (also required, because they are bases of rows: the K = 16 twins and the "
                                "two benchmarks)", "four_frozen_objects_passed": ok4,
                                "per_base": {k: {kk: vv for kk, vv in v.items() if kk != "pass_through_arrays"}
                                             for k, v in res.items()},
                                "summary": f"pass-through bit-identical for {sum(all(v['bit_identical'].values()) for v in res.values())} of {len(res)} bases"})


def check_s2() -> dict:
    val = val_gpu()
    out, ok = {}, True
    for key in ("N0", "N1", "F0", "F1"):
        base = base_model(key)
        one = torch.ones(common.N_Z, common.N_R, device=dev())

        def fn(b, idx, base=base):
            lp = base(b.lnp)
            return cond.renorm(cond.factor_pre(lp, one.expand_as(lp), one))
        r = cond.score_maps(fn, val.showers, K=registry.EVAL_K)
        tc = provenance.tolerance_check(r["nll"], base_arrays(key)["k64"].values, event_tol=S2_EVENT_TOL,
                                        mean_tol=S2_MEAN_TOL, top=3)
        out[key] = {"max_abs": tc["max_abs"], "mean_diff": tc["mean_diff"], "bit_identical": tc["bit_identical"],
                    "pass": tc["strict_pass"]}
        ok &= bool(tc["strict_pass"])
    return check_or_stop("S2", {"status": "passed" if ok else "failed", "criterion": "<= 1e-4 per event and <= 1e-6 on "
                                "the mean against the registered array", "per_base": out,
                                "summary": "; ".join(f"{k} max {v['max_abs']:.2e} mean {v['mean_diff']:.1e}"
                                                     for k, v in out.items())})


def _nearest_column(X, Y, ux, uy) -> tuple:
    """Distances (|dX|, |dY|) of points to the nearest column centre of the nearest cell row (float64)."""
    ys = np.unique(np.round(np.asarray(uy, dtype=np.float64), 3))
    row_of_col = np.searchsorted(ys, np.round(np.asarray(uy, dtype=np.float64), 3))
    j = np.clip(np.searchsorted(ys, Y), 1, len(ys) - 1)
    row = np.where(np.abs(Y - ys[j - 1]) <= np.abs(ys[j] - Y), j - 1, j)
    dy = np.abs(Y - ys[row])
    span = 1.0e5
    key_c = row_of_col * span + (np.asarray(ux, dtype=np.float64) + span / 2)
    o = np.argsort(key_c)
    key_c, row_c, x_c = key_c[o], row_of_col[o], np.asarray(ux, dtype=np.float64)[o]
    kp = row * span + (X + span / 2)
    r = np.searchsorted(key_c, kp)
    n = len(key_c)
    ri, li = np.minimum(r, n - 1), np.maximum(r - 1, 0)
    dr = np.where((r < n) & (row_c[ri] == row), np.abs(x_c[ri] - X), np.inf)
    dl = np.where((r > 0) & (row_c[li] == row), np.abs(X - x_c[li]), np.inf)
    return np.minimum(dr, dl), dy


def check_s3() -> dict:
    sets, extras = data_cpu()
    src = origin_source()
    out = {"stand_in": bool(src["stand_in"]), "splits": {}}
    ok = True
    if not src["stand_in"]:
        sha = provenance.sha256_file(src["file"])
        out["sha256"] = sha
        out["sha256_equal"] = sha == ORIGIN_SHA256
        meta = json.loads(src["file"].with_suffix(".json").read_text())
        out["contains_test_events"] = meta.get("contains_test_events")
        ok &= out["sha256_equal"] and meta.get("contains_test_events") is False
    cols = laptop_record_path("train_columns")
    if cols is not None:
        with np.load(cols) as z:
            ux, uy = z["ux"], z["uy"]
    vol = geometry.Volume(cond.VOLUME_KIND)
    for split in ("train", "val"):
        sh, ex = sets[split], extras[split]
        o = origins(split)                                        # raises if the event numbers differ (in order)
        th, ph = ex["theta"].astype(np.float64), ex["phi"].astype(np.float64)
        zb = sh.ev["zb"].numpy().astype(np.float64)
        doz = np.abs(o[:, 2] - (geometry.Z_BACK - zb * np.cos(th)))
        rec = {"events": int(len(o)), "event_numbers_equal": True, "max_abs_dOz_mm": float(doz.max())}
        ok &= bool(doz.max() <= S3_OZ_TOL)
        off = sh.off.numpy()
        ev = np.repeat(np.arange(len(o)), np.diff(off))
        xyz = sh.xyz.numpy().astype(np.float64)
        n_out, max_dx, max_dy, max_dz, H = 0, 0.0, 0.0, 0.0, len(xyz)
        for s in range(0, H, 1 << 21):
            e = ev[s:s + (1 << 21)]
            g = o[e] + geometry.to_global(xyz[s:s + (1 << 21)], th[e], ph[e])
            k = np.rint((g[:, 2] - geometry.Z_LAYER0) / geometry.LAYER)
            max_dz = max(max_dz, float(np.abs(g[:, 2] - (geometry.Z_LAYER0 + geometry.LAYER * k)).max()))
            if not src["stand_in"]:
                n_out += int((~vol.inside_xy_np(g[:, 0], g[:, 1])).sum())
                if cols is not None:
                    dx, dy = _nearest_column(g[:, 0], g[:, 1], ux, uy)
                    max_dx, max_dy = max(max_dx, float(dx.max())), max(max_dy, float(dy.max()))
        rec.update({"hits": int(H), "max_layer_centre_distance_mm": max_dz})
        ok &= bool(max_dz <= S3_LATTICE_TOL)
        if not src["stand_in"]:
            rec["hits_outside_stepped_volume"] = n_out
            ok &= n_out == 0
            if cols is not None:
                rec.update({"max_column_distance_x_mm": max_dx, "max_column_distance_y_mm": max_dy})
                ok &= bool(max(max_dx, max_dy) <= S3_LATTICE_TOL)
        out["splits"][split] = rec
    if not src["stand_in"] and cols is None:
        ok = False
        out["column_list"] = "absent or not verified (PREREG 7.1)"
    status = "passed" if ok else "failed"
    if src["stand_in"]:
        status = ("not run on smoke data: stand-in origin (straight-line); the event numbers, the O_z identity and the "
                  "layer-centre distance were measured, the column / volume part and the hash need the shipped file"
                  if ok else "failed")
    return check_or_stop("S3", {"status": status, "criterion": "hash equal; |dO_z| <= 1e-3 mm; column and layer centre "
                                "within 0.01 mm for every hit; 0 hits outside", **out,
                                "summary": json.dumps(_jsonable({s: {k: v for k, v in r.items() if k.startswith('max')}
                                                                 for s, r in out['splits'].items()}))})


def check_s4() -> dict:
    t = tables()
    T64 = t.T.double()
    recomb = (torch.as_tensor(t.counts, dtype=torch.float64)[:, None, None] * T64).sum(0) / t.n_train
    rmax = float((recomb - t.abar["FS"].double()).abs().max())
    out = {"recombination_max_abs": rmax, "counts_min": int(t.counts.min()), "counts_max": int(t.counts.max())}
    ok = rmax <= S4_RECOMB_TOL and S4_N_MIN <= out["counts_min"] and out["counts_max"] <= S4_N_MAX
    a1, a2 = laptop_record_path("abar_train"), laptop_record_path("abar_train_by_theta")
    reason = None
    if a1 is None or a2 is None:
        reason = "the laptop's audit arrays are not available here"
    elif origin_source()["stand_in"]:
        reason = "stand-in origin: the tables are not those of the true origin"
    else:
        with np.load(a1) as z:
            out["abar_vs_audit_max_abs"] = {k: float(np.abs(t.abar[k].numpy() - z[k]).max()) for k in ("F", "FS", "FSB")}
        with np.load(a2) as z:
            h = t.hard[64]
            out["hard64_edges_equal_to_audit"] = bool(np.array_equal(h["edges"], z["edges"]))
            out["hard64_vs_audit_max_abs"] = float(np.abs(h["T"].numpy() - z["FS"]).max())
        ok = ok and max(out["abar_vs_audit_max_abs"].values()) <= S4_ABAR_TOL and \
            out["hard64_vs_audit_max_abs"] <= S4_HARD_TOL and out["hard64_edges_equal_to_audit"]
    if reason and not CTX.smoke:
        ok = False
        out["missing"] = reason
    status = "passed" if ok else "failed"
    if reason and CTX.smoke and ok:
        status = f"not run on smoke data: {reason} (recombination and node counts measured and within the criterion)"
    return check_or_stop("S4", {"status": status, "criterion": "recombination <= 1e-6; 545 <= n_b <= 546; <= 1e-5 "
                                "against abar_train.npz (F, FS, FSB) and <= 2e-5 against abar_train_by_theta.npz (FS)",
                                **out, "summary": f"recombination {rmax:.2e}, counts {out['counts_min']}-"
                                                  f"{out['counts_max']}"})


def _check_sample(n_pick: int, rng) -> np.ndarray:
    N = len(data_cpu()[0]["train"])
    return np.sort(rng.choice(N, size=n_pick, replace=False))


def check_s5() -> dict:
    from sfm import legacy
    sets, extras = data_cpu()
    rng = np.random.default_rng(CHECK_SEED)
    pick = _check_sample(S5_EVENTS, rng)
    tr = sets["train"].subset(torch.as_tensor(pick)).to(dev())
    o = torch.as_tensor(origins("train")[pick])
    lib_A = geometry.event_acceptance(tr.ev["R"].cpu(), o, geometry.Volume(cond.VOLUME_KIND), {"F": ("front",)},
                                      nsub=cond.NSUB, nphi=cond.NPHI, front_plane=cond.FRONT_PLANE, device=dev())["F"]
    leg = []
    with torch.inference_mode():
        for s in range(0, len(tr), 256):
            b = tr.batch(torch.arange(s, min(s + 256, len(tr)), device=dev()))
            leg.append(legacy.C["event_slab"](b, tr.box, cond.NSUB, True, False).cpu())
    d = (lib_A - torch.cat(leg).to(lib_A.dtype)).abs()
    out = {"events": int(len(pick)), "max_abs": float(d.max()), "mean_abs": float(d.mean()),
           "sample_sha256": provenance.sha256_array(pick)}
    ok = out["max_abs"] <= S5_MAX and out["mean_abs"] <= S5_MEAN
    _C["s5_pick"] = pick
    return check_or_stop("S5", {"status": "passed" if ok else "failed", "criterion": "max |dA| <= 0.02, mean |dA| <= "
                                "1e-3", **out, "summary": f"max {out['max_abs']:.4f}, mean {out['mean_abs']:.2e}"})


def _cell_points(n: int, gen: torch.Generator, device) -> tuple:
    """n uniform random points in every grid cell: z' uniform in the z-bin, r^2 uniform in the ring, azimuth uniform.
    Returns (z', r, alpha) of shape (N_Z, N_R, n)."""
    ze, re = common.Z_EDGES.to(device, torch.float64), common.R_EDGES.to(device, torch.float64)
    u = torch.rand(3, common.N_Z, common.N_R, n, generator=gen, device=device, dtype=torch.float64)
    z = ze[:-1, None, None] + (ze[1:] - ze[:-1])[:, None, None] * u[0]
    r = torch.sqrt(re[:-1][None, :, None] ** 2 + (re[1:] ** 2 - re[:-1] ** 2)[None, :, None] * u[1])
    return z, r, 2 * math.pi * u[2]


def check_s6() -> dict:
    cols = laptop_record_path("train_columns")
    if cols is None or origin_source()["stand_in"]:
        reason = ("the training column list is not available here" if cols is None
                  else "stand-in origin (the brute-force test needs the true origin)")
        if CTX.smoke:
            return check_or_stop("S6", {"status": f"not run on smoke data: {reason}"})
        hard_stop("check S6", reason)
    with np.load(cols) as z:
        ux, uy = z["ux"], z["uy"]
    sets, extras = data_cpu()
    tr = sets["train"]
    o_all = origins("train")
    ex = geometry.axis_exit(tr.ev["R"].numpy(), o_all)
    rng = np.random.default_rng(CHECK_SEED + 6)
    fin, inf = np.flatnonzero(np.isfinite(ex)), np.flatnonzero(~np.isfinite(ex))
    pick = np.sort(np.concatenate([rng.choice(fin, S6_EVENTS // 2, replace=False),
                                   rng.choice(inf, S6_EVENTS // 2, replace=False)]))
    R = tr.ev["R"][torch.as_tensor(pick)]
    o = o_all[pick]
    A = geometry.event_acceptance(R, torch.as_tensor(o), geometry.Volume(cond.VOLUME_KIND), {"FS": ("front", "side")},
                                  nsub=cond.NSUB, nphi=cond.NPHI, front_plane=cond.FRONT_PLANE, device=dev())["FS"]
    gen = torch.Generator(device="cpu").manual_seed(CHECK_SEED + 66)
    diffs, ev_means, var_exp = [], [], []
    for i in range(len(pick)):
        z, r, al = _cell_points(S6_POINTS, gen, "cpu")
        loc = np.stack([(r * torch.cos(al)).numpy(), (r * torch.sin(al)).numpy(), z.numpy()], -1).reshape(-1, 3)
        th, ph = float(extras["train"]["theta"][pick[i]]), float(extras["train"]["phi"][pick[i]])
        g = o[i] + geometry.to_global(loc, np.full(len(loc), th), np.full(len(loc), ph))
        inside = geometry.columns_inside(g[:, 0], g[:, 1], ux, uy) & (g[:, 2] >= o[i][2] - geometry.LAYER / 2)
        p_mc = inside.reshape(common.N_Z, common.N_R, S6_POINTS).mean(-1)
        a = A[i].numpy().astype(np.float64)
        d = p_mc - a
        diffs.append(d.ravel())
        ev_means.append(float(d.mean()))
        var_exp.append((a * (1 - a) / S6_POINTS).ravel())
    d = np.concatenate(diffs)
    se = float(d.std(ddof=1) / math.sqrt(len(d)))
    rms, rms_exp = float(np.sqrt(np.mean(d ** 2))), float(np.sqrt(np.mean(np.concatenate(var_exp))))
    out = {"events": int(len(pick)), "mean_diff": float(d.mean()), "se": se, "rms": rms, "rms_binomial": rms_exp,
           "max_event_mean_abs": float(np.max(np.abs(ev_means)))}
    ok = abs(out["mean_diff"]) <= 3 * se and abs(rms / rms_exp - 1) <= 0.05 and out["max_event_mean_abs"] <= 2e-3
    return check_or_stop("S6", {"status": "passed" if ok else "failed", "criterion": "mean within 3 SE of 0; rms within "
                                "5 % of the binomial expectation; every event mean <= 2e-3", **out,
                                "summary": f"mean {out['mean_diff']:.2e} +- {se:.1e}, rms {rms:.4f} vs {rms_exp:.4f}"})


def check_s7() -> dict:
    sets, extras = data_cpu()
    tr = sets["train"]
    rng = np.random.default_rng(CHECK_SEED + 7)
    pick_a = _check_sample(S7_EVENTS_A, rng)
    o_all = origins("train")
    R = tr.ev["R"][torch.as_tensor(pick_a)]
    vol = geometry.Volume(cond.VOLUME_KIND)
    A0 = geometry.event_acceptance(R, torch.as_tensor(o_all[pick_a]), vol, {"FS": ("front", "side")}, nsub=2, nphi=64,
                                   device=dev(), chunk=8)["FS"]
    A1 = geometry.event_acceptance(R, torch.as_tensor(o_all[pick_a]), vol, {"FS": ("front", "side")}, nsub=4,
                                   nphi=512, device=dev(), chunk=2)["FS"]
    mean_a = float((A0 - A1).abs().mean())
    pick = _C.get("s5_pick")
    if pick is None:
        pick = _check_sample(S5_EVENTS, np.random.default_rng(CHECK_SEED))
    sub = tr.subset(torch.as_tensor(pick)).to(dev())
    Rb = sub.ev["R"].cpu()
    ob = torch.as_tensor(o_all[pick])
    Ac = geometry.event_acceptance(Rb, ob, vol, {"FS": ("front", "side")}, nsub=2, nphi=64, device=dev())["FS"]
    Af = geometry.event_acceptance(Rb, ob, vol, {"FS": ("front", "side")}, nsub=4, nphi=256, device=dev(),
                                   chunk=8)["FS"]
    base = base_model("N0")
    ab = tables(dev()).abar["FS"]

    def mk(A):
        return lambda b, idx: cond.renorm(cond.factor_pre(base(b.lnp), A[np.asarray(idx)].to(dev()), ab))
    n0 = cond.score_maps(mk(Ac), sub, K=registry.EVAL_K)["nll"].astype(np.float64)
    n1 = cond.score_maps(mk(Af), sub, K=registry.EVAL_K)["nll"].astype(np.float64)
    d = n0 - n1
    out = {"i_events": int(len(pick_a)), "i_mean_abs_dA": mean_a, "ii_events": int(len(pick)),
           "ii_mean_dNLL": float(d.mean()), "ii_se": float(d.std(ddof=1) / math.sqrt(len(d)))}
    ok = mean_a <= S7_MEAN_A and abs(out["ii_mean_dNLL"]) <= S7_NLL_TOL
    status = "passed" if ok else "failed"
    if origin_source()["stand_in"]:
        # both parts depend on the frame origin: with the straight-line stand-in, hits sit in cells of near-zero
        # acceptance, where the quadrature matters; the criterion is defined for the true origin (PREREG S7)
        status = (f"not run on smoke data: stand-in origin; measured values recorded (would be "
                  f"{'within' if ok else 'outside'} the criterion, which is defined for the true frame origin)")
    return check_or_stop("S7", {"status": status, "criterion": "(i) mean |dA| <= 2e-3; (ii) |mean "
                                "dNLL| <= 0.3e-4", **out, "summary": f"(i) {mean_a:.2e}; (ii) "
                                                                     f"{out['ii_mean_dNLL'] * 1e4:+.3f} +- {out['ii_se'] * 1e4:.3f} e-4"})


def s8_synthetic(T: cond.ThetaTables, device) -> dict:
    """S8 (i) - (iii) on synthetic events (PREREG 3): two events with equal (p, theta) and different phi, origin, z_b
    and hits."""
    theta, p = 0.31, 4.2
    phis = (0.4, -2.2)
    R = torch.as_tensor(common.rotation(np.array([theta, theta]), np.array(phis)))
    o = torch.tensor([[150.0, -300.0, 3662.4], [-900.0, 1200.0, 3744.4]], dtype=torch.float64)
    AF = geometry.acceptance(R.to(device), o.to(device), geometry.Volume(cond.VOLUME_KIND), {"F": ("front",)},
                             nsub=cond.NSUB, nphi=cond.NPHI, front_plane=cond.FRONT_PLANE)["F"]
    i_ok = bool(torch.equal(AF[0], AF[1]))
    lnp = torch.full((2,), math.log(p), device=device)
    th = torch.full((2,), theta, dtype=torch.float64, device=device)
    torch.manual_seed(CHECK_SEED)
    net = models.field_model(8, 2, 4, device=device).eval()
    lp = net(lnp)
    ab = T.abar
    maps = {"T0": cond.renorm(cond.theta0_pre(lp, T.template(th), ab["FS"])),
            "T1d": cond.renorm(cond.factor_pre(lp, AF, ab["F"])),
            "T1n": cond.renorm(cond.factor_pre(lp, AF, None)),
            "T0h64": cond.renorm(cond.factor_pre(lp, T.hard_template(th, 64), ab["FS"])),
            "T0h256": cond.renorm(cond.factor_pre(lp, T.hard_template(th, 256), ab["FS"])),
            "Tx": cond.renorm(cond.probe_pre(lp, T.template(th), ab["FS"], th))}
    torch.manual_seed(CHECK_SEED + 1)
    base = models.field_model(32, 4, 4, device=device).eval()
    for kind in ("theta2", "theta3"):
        mdl = cond.build_model(kind, base, T, 1).eval()
        with torch.no_grad():                               # a non-trivial trained term for the test
            for prm in (mdl.psi.parameters() if kind == "theta2" else [mdl.w_u]):
                prm.add_(0.05)
        with torch.no_grad():
            maps[kind] = mdl(lnp, th)
    ii = {k: bool(torch.equal(v[0], v[1])) for k, v in maps.items()}
    sig = inspect.signature(cond.theta_aux)
    aux = cond.theta_aux(np.array([theta, 0.2]))
    iii = bool(list(sig.parameters) == ["theta"] and torch.equal(aux, torch.tensor([theta, 0.2], dtype=torch.float64)))
    return {"i_front_acceptance_bit_identical": i_ok, "ii_maps_bit_identical": ii, "iii_aux_takes_theta_only": iii}


def s8_tags() -> dict:
    """S8 (iv): input labels of the arrays and the refusal of check_pairable."""
    st = registry.live_stream()
    pts, m = st["points"], st["machine"]
    a = np.zeros(4, dtype=np.float32)
    t_blind = provenance.TaggedArray.make(a, registry._points(pts["split_fingerprint"], pts["grid"], "k64"), m)
    t_theta = provenance.TaggedArray.make(a, registry.conditioned_points(pts["split_fingerprint"], pts["grid"], "k64",
                                                                          cond.THETA_INPUTS), m)
    t_geom = provenance.TaggedArray.make(a, registry.conditioned_points(pts["split_fingerprint"], pts["grid"], "k64",
                                                                         cond.GEOM_INPUTS["origin"]), m)
    refused = {}
    for nm, (x, y) in {"theta_vs_blind": (t_theta, t_blind), "geom_vs_blind": (t_geom, t_blind)}.items():
        try:
            provenance.check_pairable(x, y)
            refused[nm] = False
        except provenance.MixedTags:
            refused[nm] = True
    labels = {"m2c_theta": provenance.inputs_of(t_theta), "m2c_geom": provenance.inputs_of(t_geom),
              "theta_blind": provenance.inputs_of(t_blind)}
    try:
        provenance.check_pairable(t_theta, t_geom)
        cond_pair = True
    except provenance.MixedTags:
        cond_pair = False
    return {"labels": labels, "check_pairable_refuses": refused, "conditioned_pair_with_each_other": cond_pair,
            "registered_rows_labels": {"stage_theta": registry.CONDITIONED_STAGES[stage("theta")],
                                       "stage_geom": registry.CONDITIONED_STAGES[stage("geom")]}}


def check_s8() -> dict:
    syn = s8_synthetic(tables(dev()), dev())
    tags = s8_tags()
    ok = (syn["i_front_acceptance_bit_identical"] and all(syn["ii_maps_bit_identical"].values())
          and syn["iii_aux_takes_theta_only"] and all(tags["check_pairable_refuses"].values())
          and tags["labels"]["m2c_theta"] == cond.THETA_INPUTS and tags["labels"]["m2c_geom"] != cond.THETA_INPUTS
          and tags["labels"]["theta_blind"] == provenance.THETA_BLIND_INPUTS)
    return check_or_stop("S8", {"status": "passed" if ok else "failed", "criterion": "(i)-(iv) hold", **syn, **tags,
                                "summary": f"(i) {syn['i_front_acceptance_bit_identical']}, (ii) "
                                           f"{all(syn['ii_maps_bit_identical'].values())}, (iii) "
                                           f"{syn['iii_aux_takes_theta_only']}, (iv) "
                                           f"{all(tags['check_pairable_refuses'].values())}"})


def check_s11() -> dict:
    g = cond.gate_values("cpu").numpy()
    zc = common.ZC.cpu().numpy().astype(np.float64)
    ref = (1.0 / (1.0 + np.exp(-(cond.GATE_Z0 - zc) / cond.GATE_WIDTH))).astype(np.float32)
    out = {"max_abs_vs_float64_sigmoid": float(np.abs(g.astype(np.float64) - ref.astype(np.float64)).max()),
           "max_g_z_ge_450": float(g[zc >= 450].max()), "max_g_z_ge_1150": float(g[zc >= 1150].max()),
           "g_first_cell": float(g[0])}
    ok = out["max_abs_vs_float64_sigmoid"] <= 1e-7 and out["max_g_z_ge_450"] < 0.05 and out["max_g_z_ge_1150"] < 1e-7
    return check_or_stop("S11", {"status": "passed" if ok else "failed", "criterion": "sigma((300 - z'_c)/50) in "
                                 "float32; < 0.05 for z'_c >= 450 mm; < 1e-7 for z'_c >= 1150 mm", **out,
                                 "summary": f"<0.05: {out['max_g_z_ge_450']:.3f}, <1e-7: {out['max_g_z_ge_1150']:.1e}"})


def phase_checks() -> dict:
    sets, extras = data_cpu()

    def job():
        out = {}
        for k, fn in (("S1", check_s1), ("S2", check_s2), ("S3", check_s3), ("S4", check_s4), ("S5", check_s5),
                      ("S6", check_s6), ("S7", check_s7), ("S8", check_s8), ("S11", check_s11)):
            prev = checks().get(k)
            st = (prev or {}).get("status")
            done = st == "passed" or (CTX.smoke and str(st).startswith("not run on smoke data"))
            if done and (k != "S1" or bases_file().exists()):        # deterministic: a re-issue does not re-measure
                out[k] = prev
                continue
            out[k] = fn()
        return out
    res = lib.run_on_gpu(f"m2c checks {stage()}", job)
    lib.free_cuda()
    return res


def require_checks(keys) -> None:
    """P1, P2, P5, P6 are void if S1 - S8 did not pass (PREREG 4.2): nothing is registered before they ran."""
    ch = checks()
    for k in keys:
        st = (ch.get(k) or {}).get("status")
        if st == "passed" or (CTX.smoke and str(st).startswith("not run on smoke data")):
            continue
        hard_stop(f"check {k}", f"check {k} has status {st!r}: no row is registered before S1 - S8 and S11 ran "
                  "(PREREG 3)")


# ----------------------------------------------------------------------------------------------------------------------
# phases zero_theta (with S13) and zero_geom
# ----------------------------------------------------------------------------------------------------------------------
def phase_zero_theta() -> list:
    require_checks(("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S11"))

    def job():
        out = []
        specs = zero_theta_specs()
        first = [s for s in specs if s.name in ("T0_N_c0", "Tx_N_c0")]
        for s in first:
            out.append(score_zero(s))
        check_s13()
        for s in specs:
            if s not in first:
                out.append(score_zero(s))
        return out
    res = lib.run_on_gpu(f"m2c zero_theta {stage()}", job)
    lib.free_cuda()
    return res


def check_s13() -> dict:
    """S13: Tx_N_c0 against T0_N_c0 - bulk arrays within 1e-4 per event and 1e-6 on the mean; X1, X2, G-bulk and
    G-region all fail, resolved (the guard code is wrong otherwise: hard stop)."""
    prev = checks().get("S13")
    if prev and prev.get("status") == "passed":
        return prev
    import run_m2c_report as R
    tx, t0 = zrow("Tx_N_c0"), zrow("T0_N_c0")
    a = registry.conditioned_row_array(tx, "bulk_zb1221")
    b = registry.conditioned_row_array(t0, "bulk_zb1221")
    tc = provenance.tolerance_check(a.values, b.values, event_tol=S13_EVENT_TOL, mean_tol=S13_MEAN_TOL, top=3)
    g = R.pair_guards(R.cond_arrays(tx), R.cond_arrays(t0), trained=True)
    verdicts = {k: g[k]["verdict"] for k in ("X1", "X2", "G-bulk", "G-region")}
    ok = bool(tc["strict_pass"]) and all(v == "failed" for v in verdicts.values())
    return check_or_stop("S13", {"status": "passed" if ok else "failed", "criterion": "bulk within 1e-4 per event and "
                                 "1e-6 on the mean; X1, X2, G-bulk and G-region all fail, resolved",
                                 "bulk_max_abs": tc["max_abs"], "bulk_mean_diff": tc["mean_diff"],
                                 "verdicts": verdicts, "guards": g,
                                 "summary": f"bulk max {tc['max_abs']:.1e} mean {tc['mean_diff']:.1e}; {verdicts}"})


def phase_zero_geom() -> list:
    require_checks(("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S11"))

    def job():
        return [score_zero(s) for s in zero_geom_specs()]
    res = lib.run_on_gpu(f"m2c zero_geom {stage()}", job)
    lib.free_cuda()
    return res


# ----------------------------------------------------------------------------------------------------------------------
# trained arms
# ----------------------------------------------------------------------------------------------------------------------
def fit_config(s: FSpec) -> train.FitConfig:
    steps = (SMOKE_STEPS * (2 if s.rerun_of else 1)) if CTX.smoke else s.steps
    every = SMOKE_EVAL if CTX.smoke else s.eval_every
    return train.FitConfig(steps=int(steps), lr=float(s.lr), lr_end=float(s.lr_end), batch=int(s.batch),
                           k_train=int(s.k_train), fold=s.fold, k_val=int(s.k_val), eval_every=int(every),
                           selection=s.selection, ema_decay=s.ema_decay, smooth=float(s.smooth),
                           weight_decay=float(s.weight_decay), seed=int(s.seed), name=s.name, out_dir=str(s.out_dir),
                           ckpt_every=int(every), clip=float(s.clip), val_seed=registry.EVAL_SEED,
                           val_batch=registry.EVAL_BATCH, fold_rng=s.fold_rng, deterministic=bool(s.deterministic)
                           ).validate()


def conv_window() -> int:
    return CONV_N * SMOKE_EVAL if CTX.smoke else CONV_WINDOW


DIVERGENCE_DEFINITION = (
    "Diverged iff (i) the LAST validation mean of the fit is not finite, or (ii) the registry finds a non-finite "
    "per-event NLL, or (iii) frozen: >= 50 % of the batches of the last evaluation window were skipped, or (iv) "
    "blow-up: the last validation mean exceeds the lowest of the fit history and of the comparator's registered mean by "
    "more than 1 nat per event (PREREG 4.1; the Track B definition).")


def divergence_check(history: list, refs: list) -> tuple:
    crit, warn = [], []
    vals = [h.get("val") for h in history]
    bad = [h["step"] for h in history if h.get("val") is None or not math.isfinite(float(h["val"]))]
    if history:
        last = history[-1]
        lv = last.get("val")
        if lv is None or not math.isfinite(float(lv)):
            crit.append("last validation mean not finite")
        elif bad:
            warn.append(f"recovered non-finite validation mean at steps {bad}")
        prev = history[-2] if len(history) >= 2 else {"step": 0, "skipped_loss": 0, "skipped_grad": 0}
        n = max(1, int(last["step"]) - int(prev["step"]))
        sk = (last.get("skipped_loss", 0) + last.get("skipped_grad", 0) - prev.get("skipped_loss", 0)
              - prev.get("skipped_grad", 0))
        if sk >= FROZEN_FRACTION * n:
            crit.append(f"frozen: {sk} of {n} batches skipped in the last evaluation window")
        good = [float(v) for v in list(vals) + list(refs) if v is not None and math.isfinite(float(v))]
        if lv is not None and math.isfinite(float(lv)) and good and float(lv) - min(good) > BLOWUP_NAT:
            crit.append(f"blow-up: last {float(lv):.4f} > reference {min(good):.4f} + {BLOWUP_NAT} nat")
    return crit, warn


def diverged_marker(name: str) -> Optional[dict]:
    f = stage_dir("theta") / name / "diverged.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    if d.get("machine_id") != lib.MACHINE.id:
        raise RuntimeError(f"{paths.portable(f)}: written on machine {d.get('machine_id')!r}")
    return d


def done_marker(name: str) -> Optional[dict]:
    return lib.done_marker(stage_dir("theta") / name / "done.json")


def record_divergence(s: FSpec, crit, res=None, eval_error=None) -> dict:
    rec = {"status": "diverged", "status_label": "diverged - awaiting diagnosis", "run": s.name, "cls": s.cls,
           "seed": s.seed, "criteria": crit, "definition": DIVERGENCE_DEFINITION, "eval_error": eval_error,
           "history": res.history if res is not None else None, "fit": res.summary() if res is not None else None,
           "machine_id": lib.MACHINE.id, "stream_id": lib.live_stream_id(), "batch": CTX.batch,
           "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    write_json(rec, s.out_dir / "diverged.json")
    record_decision("diverged", s.name, {"criteria": crit, "status": rec["status_label"], "cls": s.cls})
    log(f"[{s.name}] DIVERGED ({'; '.join(crit)}) -> {rec['status_label']}; the job continues")
    return rec


def scoring_check(name: str, fit_value, reg_value) -> dict:
    """S14: the fit's last validation mean and the registered mean of the same weights (main / EMA) agree to 1e-6."""
    if fit_value is None or reg_value is None or not math.isfinite(float(fit_value)) \
            or not math.isfinite(float(reg_value)):
        hard_stop("check S14", f"{name}: fit {fit_value}, registry {reg_value}")
    d = abs(float(fit_value) - float(reg_value))
    if d > SCORING_TOL:
        hard_stop("check S14", f"{name}: the fit's last validation mean {float(fit_value):.9f} and the registry's "
                  f"{float(reg_value):.9f} differ by {d:.3e} > {SCORING_TOL:g}")
    return {"fit_last_val": float(fit_value), "registry_val_mean": float(reg_value), "abs_diff": d, "passed": True}


def trained_weights_sha(model) -> str:
    return provenance.weights_sha256({k: p.detach() for k, p in model.named_parameters() if p.requires_grad})


def u_weight_gradient(model, s: FSpec, tr, aux_tr) -> dict:
    """S10 (second part): the gradient of the weights on u for one training batch, on a COPY of the model (exactly
    zero with m = 0). At initialisation the output layer of Theta2 is zero, so every gradient behind it vanishes for
    either mask; the copy's output layer is therefore set to 0.01 first, which makes the m = 1 gradient non-zero and
    leaves the m = 0 gradient exactly zero (its input is 0)."""
    m = model
    if s.kind == "theta2":
        with torch.no_grad():
            m.psi[-1].weight.fill_(0.01)
    m.train()
    gen = torch.Generator(device=tr.xyz.device).manual_seed(CHECK_SEED + 10)
    idx = torch.arange(0, min(256, len(tr)), device=tr.off.device)
    b = tr.batch(idx)
    nll, _ = metric.event_nll(m(b.lnp, aux_tr[idx]), b, tr.box, s.k_train, gen)
    m.zero_grad(set_to_none=True)
    nll.mean().backward()
    if s.kind == "theta2":
        g = m.psi[0].weight.grad[:, -1]
    else:
        g = m.w_u.grad
    out = {"max_abs_grad_u_weights": float(g.abs().max()), "n_weights": int(g.numel()),
           "exactly_zero": bool(torch.count_nonzero(g) == 0)}
    m.zero_grad(set_to_none=True)
    m.eval()
    return out


def step0_scores(model, aux_val) -> dict:
    """The K = 64 and bulk arrays of a trained arm before its first optimiser step (S9)."""
    val = val_gpu()
    fn = lambda b, idx: model(b.lnp, aux_val[torch.as_tensor(idx, device=dev())])               # noqa: E731
    model.eval()
    r64 = cond.score_maps(fn, val.showers, K=registry.EVAL_K)
    idx_s = _stratum()
    sub = val.showers.subset(torch.as_tensor(idx_s, device=val.showers.off.device))
    rb = cond.score_maps(fn, sub, idx_s, K=registry.EVAL_K, bulk=metric.Bulk(**registry.BULK_SPEC))
    return {"k64": r64["nll"], "bulk_zb1221": rb["nll"]}


def model_spec_meta(s: FSpec, model) -> dict:
    base_w = provenance.weights_sha256(base_model(s.base_role).state_dict())
    return {**model.spec(), "base_role": s.base_role, "base": base_label(s.base_role), "base_weights_sha256": base_w}


def run_fit(s: FSpec) -> dict:
    d = done_marker(s.name)
    if d is not None:
        if d.get("recipe_hash") != s.recipe_hash():
            hard_stop("reference", f"{s.name}: the finished run carries recipe {d.get('recipe_hash')}, the pinned one "
                      f"is {s.recipe_hash()}")
        return d
    dv = diverged_marker(s.name)
    if dv is not None:
        return dv
    start_row = zrow(s.start)
    if start_row is None:
        hard_stop("reference", f"{s.name}: its Theta0 start {s.start} is not registered (phase zero_theta first)")
    sets, extras = data_cpu()

    def job():
        t0 = time.time()
        tr, va = sets["train"].to(dev()), val_gpu().showers
        aux = {"train": theta_train(), "val": theta_val()}
        T = tables(dev())
        base = base_model(s.base_role)
        base_w0 = provenance.weights_sha256(base.state_dict())
        paths.check_output_path(s.out_dir)
        s.out_dir.mkdir(parents=True, exist_ok=True)
        resuming = (s.out_dir / train.CHECKPOINT).exists() or (s.out_dir / train.MODEL_FILE).exists()
        train.seed_everything(s.seed)
        model = cond.build_model(s.kind, base, T, s.mask)
        pc = model.n_params()
        init_sha = trained_weights_sha(model)
        checks_rec = {"S10_initial_trained_weights_sha256": init_sha, "param_counts": pc._asdict()}
        if not resuming:
            # S9: step 0 equals the Theta0 start bit for bit (K = 64 and bulk arrays)
            sc = step0_scores(model, aux["val"])
            reg64 = registry.conditioned_row_array(start_row, "k64").values
            regb = registry.conditioned_row_array(start_row, "bulk_zb1221").values
            s9 = {"k64_bit_identical": _bit(sc["k64"], reg64), "bulk_bit_identical": _bit(sc["bulk_zb1221"], regb),
                  "start": s.start}
            rec9 = record_check(f"S9:{s.name}", {"status": "passed" if all(v for k, v in s9.items() if k != "start")
                                                 else "failed", **s9,
                                                 "summary": f"step 0 vs {s.start}: K = 64 bit-identical "
                                                            f"{s9['k64_bit_identical']}, bulk {s9['bulk_bit_identical']}"})
            if rec9["status"] != "passed":
                hard_stop("check S9", f"{s.name}: step 0 differs from {s.start}: {s9}")
            # S10: identical initial trained weights for the two masks of a seed; zero gradient on u for m = 0
            twin = next((x for x in fspec_map().values() if x.kind == s.kind and x.seed == s.seed and
                         x.mask != s.mask and bool(x.rerun_of) == bool(s.rerun_of)), None)
            g = u_weight_gradient(copy_model(model), s, tr, aux["train"])
            prev = checks().get(f"S10:{twin.name}") if twin else None
            s10 = {"initial_sha256": init_sha, "mask": s.mask, "u_gradient": g,
                   "twin": twin.name if twin else None,
                   "twin_initial_sha256": (prev or {}).get("initial_sha256"),
                   "equal_to_twin": (None if not prev else prev.get("initial_sha256") == init_sha)}
            ok10 = (s.mask == 1 or g["exactly_zero"]) and s10["equal_to_twin"] is not False
            check_or_stop(f"S10:{s.name}", {"status": "passed" if ok10 else "failed", **s10,
                                            "summary": f"init {init_sha[:12]}, twin equal {s10['equal_to_twin']}, "
                                                       f"u-grad zero {g['exactly_zero']}"})
            if s.kind == "theta2":
                s12 = {"before": base_w0, "pinned": expected_hashes()[s.base_role]["weights_sha256"]}
                check_or_stop(f"S12:{s.name}:before", {"status": "passed" if s12["before"] == s12["pinned"]
                                                       else "failed", **s12})
        meta = {"m2c_model": model_spec_meta(s, model), "spec": asdict(s), "stage": stage(), "smoke": CTX.smoke}
        res = train.fit(model, tr, va, fit_config(s), meta=_jsonable(meta), log=log, aux=aux)
        comp_mean = [(zrow(s.start) or {}).get("val_mean")]
        crit, warn = divergence_check(res.history, comp_mean)
        if crit:
            return record_divergence(s, crit, res)
        if s.kind == "theta2":
            after = provenance.weights_sha256(model.base.state_dict())
            s12 = {"after": after, "pinned": expected_hashes()[s.base_role]["weights_sha256"]}
            check_or_stop(f"S12:{s.name}:after", {"status": "passed" if after == s12["pinned"] else "failed", **s12})
        aux_val = aux["val"]
        fn = lambda b, idx: model(b.lnp, aux_val[torch.as_tensor(idx, device=dev())])        # noqa: E731
        k = int(pc)
        rmeta = {"config": {"spec": asdict(s), "fit": fit_config(s).result_dict()}, "config_hash": s.recipe_hash(),
                 "checkpoint": str(res.model_path), "cls": s.cls, "seed": s.seed, "smoke": CTX.smoke,
                 "start": s.start, "comparator": s.comparator, "param_counts": pc._asdict(),
                 "trained_on": {"machine_id": lib.MACHINE.id, "source": "trained in this job"}}
        r = frow(s.name)
        if r is None:
            try:
                r = registry.evaluate_conditioned(fn, s.name, stage(), val_gpu(), inputs=cond.THETA_INPUTS,
                                                  base=base_label(s.base_role),
                                                  tables=model.spec()["tables_sha256"], k=k, meta=rmeta, model=model,
                                                  hit_masks=hit_masks())
            except FloatingPointError as err:
                hard_stop("check S14", f"{s.name}: finite fit value, non-finite registry score ({err})")
        s14 = {"main": scoring_check(s.name, res.history[-1].get("val"), r["val_mean"])}
        ema_row = None
        if s.ema_decay is not None:
            m_ema = cond.load_model(res.model_path, base, T, stream="ema_state")
            fn_e = lambda b, idx: m_ema(b.lnp, aux_val[torch.as_tensor(idx, device=dev())])   # noqa: E731
            ema_row = frow(f"{s.name}_ema")
            if ema_row is None:
                ema_row = registry.evaluate_conditioned(
                    fn_e, f"{s.name}_ema", stage(), val_gpu(), inputs=cond.THETA_INPUTS, base=base_label(s.base_role),
                    tables=model.spec()["tables_sha256"], k=k, model=m_ema,
                    meta={**rmeta, "cls": "X", "notes": f"EMA stream (decay {s.ema_decay}) of {s.name}; exploratory, "
                                                        "never a candidate"}, hit_masks=hit_masks())
            s14["ema"] = scoring_check(f"{s.name}_ema", res.history[-1].get("val_ema"), ema_row["val_mean"])
        check_or_stop(f"S14:{s.name}", {"status": "passed", **s14})
        done = {"name": s.name, "stage": stage(), "smoke": CTX.smoke, "cls": s.cls, "spec": asdict(s),
                "recipe_hash": s.recipe_hash(), "fit": res.summary(), "history": res.history, "warnings": warn,
                "val_mean": r["val_mean"], "k": k, "param_counts": pc._asdict(),
                "checkpoint_sha256": r.get("checkpoint_sha256"), "weights_sha256": r.get("weights_sha256"),
                "val_nll_sha256": r.get("val_nll_sha256"), "initial_trained_weights_sha256": init_sha,
                "ema_row": ({"name": ema_row["name"], "val_mean": ema_row["val_mean"]} if ema_row else None),
                "scoring_check": s14, "job_seconds": time.time() - t0, "machine_tag": lib.MACHINE.to_dict(),
                "stream_id": lib.live_stream_id(), "batch": CTX.batch, **checks_rec,
                "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        write_json(done, s.out_dir / "done.json")
        log(f"[{s.name}] registered: val {r['val_mean']:.6f}, bulk {r['bulk']['mean']}; EMA "
            f"{ema_row['val_mean'] if ema_row else None}")
        return done
    out = lib.run_on_gpu(f"m2c fit {stage()}/{s.name}", job)
    lib.free_cuda()
    return out


def copy_model(model):
    import copy
    return copy.deepcopy(model)


def phase_fit_theta2() -> list:
    return [run_fit(s) for s in fit_specs() if s.kind == "theta2"]


def phase_fit_theta3() -> list:
    for s in fit_specs():
        if s.kind == "theta2" and done_marker(s.name) is None and diverged_marker(s.name) is None:
            hard_stop("reference", f"fit_theta3 refused: {s.name} has not finished (the Theta2 fits run before Theta3)")
    return [run_fit(s) for s in fit_specs() if s.kind == "theta3"]


def convergence(history: list, window: Optional[int] = None) -> dict:
    """PREREG 4.1: V_a = mean of the four evaluations in the last ``window`` steps, V_b = mean of the four in the
    ``window`` steps before; converged iff |V_a - V_b| < 0.5e-4."""
    window = window or conv_window()
    h = [x for x in (history or []) if x.get("val") is not None]
    if not h:
        return {"available": False, "reason": "no history"}
    last = int(h[-1]["step"])
    a = [x for x in h if last - window < int(x["step"]) <= last]
    b = [x for x in h if last - 2 * window < int(x["step"]) <= last - window]
    if len(a) != CONV_N or len(b) != CONV_N:
        return {"available": False, "reason": f"{len(a)} / {len(b)} evaluations in the windows (need {CONV_N})"}
    va = float(np.mean([float(x["val"]) for x in a]))
    vb = float(np.mean([float(x["val"]) for x in b]))
    return {"available": True, "V_a": va, "V_b": vb, "move": abs(va - vb), "window_steps": window,
            "converged": abs(va - vb) < CONVERGED_MOVE, "steps_a": [x["step"] for x in a],
            "steps_b": [x["step"] for x in b]}


def phase_converge() -> dict:
    res = {}
    fm = fspec_map(with_x2=False)
    for s in fit_specs():
        d = done_marker(s.name)
        c = convergence((d or {}).get("history")) if d else {"available": False, "reason": "not finished"}
        forced = CTX.smoke and s.name == SMOKE_FORCED_RERUN
        if forced and c.get("available"):
            c = {**c, "converged": False, "forced_in_the_smoke_mode": True}
        res[s.name] = c
    for s0 in (0, 1):
        a, b = f"T2_s{s0}", f"T2c_s{s0}"
        if res.get(a, {}).get("available") and res.get(b, {}).get("available") and \
                not (res[a]["converged"] and res[b]["converged"]):
            for n in (a, b):
                x = x2_spec(fm[n])
                if (pinned().get("fits") or {}).get(x.name) != x.recipe_hash():
                    hard_stop("recipe pin", f"{x.name}: rerun recipe not pinned")
                res[a].setdefault("reruns", []).append(x.name)
                run_fit(x)
            res[f"T2_s{s0}_x2"] = convergence((done_marker(f"T2_s{s0}_x2") or {}).get("history"))
            res[f"T2c_s{s0}_x2"] = convergence((done_marker(f"T2c_s{s0}_x2") or {}).get("history"))
    write_json({**decisions(), "convergence": res}, decisions_file())
    phase_nc3()
    return res


def phase_nc3() -> list:
    """Control N3 (PREREG 5): every finished T2 run (and rerun) evaluated with u of another event (pi_1) and T of the
    event's own theta; no fit."""
    out = []
    names = [n for n in ("T2_s0", "T2_s1", "T2_s0_x2", "T2_s1_x2") if done_marker(n) is not None]

    def job():
        for n in names:
            nc = "NC3_" + n[len("T2_"):]
            if frow(nc) is not None:
                out.append(frow(nc))
                continue
            s = fspec_map()[n]
            base = base_model(s.base_role)
            T = tables(dev())
            model = cond.load_model(s.out_dir / train.MODEL_FILE, base, T, expect_spec={"kind": "theta2", "mask": 1})
            th = theta_val()
            pi1 = torch.as_tensor(perms()["pi1"], device=dev())
            fn = lambda b, idx: model.forward_split(b.lnp, th[torch.as_tensor(idx, device=dev())],      # noqa: E731
                                                    th[pi1[torch.as_tensor(idx, device=dev())]])
            r = registry.evaluate_conditioned(fn, nc, stage(), val_gpu(), inputs=cond.THETA_INPUTS,
                                              base=base_label(s.base_role), tables=model.spec()["tables_sha256"],
                                              k=int(model.n_params()), model=model, hit_masks=hit_masks(),
                                              meta={"cls": "C-", "of": n, "smoke": CTX.smoke,
                                                    "notes": f"control N3: {n} with u of another event (pi_1), T of "
                                                             "the event's own theta (no fit)",
                                                    "checkpoint": str(s.out_dir / train.MODEL_FILE),
                                                    "permutation_sha256": perms()["sha256"]["pi1"]})
            out.append(r)
        return out
    if names:
        lib.run_on_gpu(f"m2c nc3 {stage()}", job)
        lib.free_cuda()
    return out


def phase_guards() -> dict:
    import run_m2c_report as R
    g = R.collect_guards()
    write_json({"what": "guards of every comparison of the rules (PREREG 4.4), three-valued; computed by "
                        "run_m2c_report.collect_guards", "stream_id": lib.live_stream_id(), "smoke": CTX.smoke,
                "guards": g}, stage_dir("theta") / "guards.json")
    tx = (g.get("theta") or {}).get("Tx_N_c0 vs T0_N_c0") or {}
    if tx and not all((tx.get(k) or {}).get("verdict") == "failed" for k in ("X1", "X2", "G-bulk", "G-region")):
        hard_stop("guard", f"the positive control Tx_N_c0 is not flagged by X1, X2, G-bulk and G-region: "
                  f"{ {k: (tx.get(k) or {}).get('verdict') for k in ('X1', 'X2', 'G-bulk', 'G-region')} }")
    log(f"guards: {sum(len(v) for v in g.values())} comparisons -> guards.json")
    return g


def phase_report() -> None:
    import run_m2c_report as R
    R.run(["--smoke"] if CTX.smoke else [])


PHASES = {"verify": phase_verify, "tables": phase_tables, "checks": phase_checks, "zero_theta": phase_zero_theta,
          "zero_geom": phase_zero_geom, "fit_theta2": phase_fit_theta2, "fit_theta3": phase_fit_theta3,
          "converge": phase_converge, "guards": phase_guards, "report": phase_report}


# ----------------------------------------------------------------------------------------------------------------------
# --list
# ----------------------------------------------------------------------------------------------------------------------
def status_of(name: str) -> str:
    try:
        if name in zspec_map():
            return "registered" if zrow(name) is not None else "pending"
        if done_marker(name) is not None:
            return "done"
        if diverged_marker(name) is not None:
            return "diverged - awaiting diagnosis"
        if (stage_dir("theta") / name / train.CHECKPOINT).exists():
            return "interrupted (resumes)"
    except Exception as err:                              # --list never fails on a status
        return f"status unavailable ({type(err).__name__})"
    return "pending"


def print_list() -> None:
    cfg = frozen_config()
    rn = role_names(cfg)
    print(f"M2C run list (results/m2c_theta/PREREG.md section 2.4), stages {stage('theta')} / {stage('geom')}\n")
    print("Frozen objects (configs/m2c/frozen.json): " + ", ".join(f"{r} = {s}/{n}" for r, (s, n) in rn.items()))
    print(f"\n{'name':<16} {'class':<5} {'arm':<7} {'base':<8} {'inputs':<20} {'K1024':<5} {'comparators':<22} status")
    for s in all_zero_specs():
        print(f"{s.name:<16} {s.cls:<5} {s.arm:<7} {s.base:<8} {s.inputs:<20} {str(s.full):<5} "
              f"{','.join(s.comparators):<22} {status_of(s.name)}")
    print(f"\n{'fit':<12} {'kind':<7} {'mask':>4} {'seed':>4} {'chain':>5} {'class':<6} {'steps':>6} {'K':>3} "
          f"{'start':<9} {'comparator':<10} status")
    for s in list(fspec_map().values()):
        print(f"{s.name:<12} {s.kind:<7} {s.mask:>4} {s.seed:>4} {s.chain:>5} {s.cls:<6} {s.steps:>6} {s.k_train:>3} "
              f"{s.start:<9} {s.comparator:<10} {status_of(s.name)}"
              + ("   (only if the pair is not converged)" if s.rerun_of else ""))
    print(f"\nControls N3 (no fit): NC3_s0, NC3_s1 (and NC3_s*_x2 for reruns). {len(all_zero_specs())} zero-training "
          f"rows, {len(fit_specs())} fits (+ at most 4 reruns of 12,000 steps); EMA streams registered as <name>_ema.")


# ----------------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------------
TOLERATED_GUARD_REASON = "import of a Parquet reader while the guard is active"


def check_guard_log() -> None:
    from sfm import guard
    f = guard.guard_log_path()
    if not f.exists():
        return
    bad = [ln for ln in f.read_text().splitlines()
           if f"\tpid {os.getpid()}\t" in ln and TOLERATED_GUARD_REASON not in ln]
    if bad:
        hard_stop("file access", f"{len(bad)} refusal(s) by the file-access guard in this job: " + "; ".join(bad[:10]))


def _stop_line(kind: str, msg: str) -> None:
    line = (f"HARD STOP (PLAN.md section 23, item 13) - {msg} - no later phase was run; waiting for the user"
            if kind == "hard" else f"STOPPED (resources) - {msg} - re-issue the same command later (resumes)")
    try:
        record_decision("stops", datetime.now(timezone.utc).isoformat(timespec="seconds"), {"kind": kind, "msg": msg})
    except Exception:
        pass
    print(paths.scrub_str(line), flush=True)


def main(argv=None) -> int:
    """Exit codes: 0 finished; 3 HARD STOP; 4 stopped for lack of GPU memory (resumable); else an unexpected error."""
    from sfm import guard
    hard = (HardStop, registry.NoReferenceSet, registry.ReferenceSetNotLicensed, registry.ReferenceSetDisputed,
            registry.NotValidationSet, registry.UntaggedRow, registry.ConditionedRefused, provenance.MixedTags,
            provenance.UntaggedArray, guard.GuardRefused, FileExistsError)
    try:
        return _main(argv)
    except hard as err:
        check = getattr(err, "check", None) or type(err).__name__
        _stop_line("hard", f"{check} check failed: {type(err).__name__}: {err}" if not isinstance(err, HardStop)
                   else f"{err}")
        return HARD_STOP_EXIT
    except machine.InsufficientGPUMemory as err:
        _stop_line("resource", str(err))
        return RESOURCE_EXIT


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phases", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    unknown = [p for p in args.phases if p not in PHASES]
    if unknown:
        raise SystemExit(f"unknown phase(s) {unknown}; known: {list(PHASES)}")
    configure(args.smoke)
    if args.pin:
        write_pins()
        return 0
    if args.list:
        print_list()
        return 0
    CTX.batch = lib.start(f"run_m2c ({stage('theta')}, {stage('geom')})")
    phases = args.phases or list(DEFAULT_PHASES)
    check_pins()
    check_guard_log()
    for p in [x for x in PHASE_ORDER if x in phases]:
        log(f"=== phase {p}")
        PHASES[p]()
        check_guard_log()
    log(f"=== finished: {phases}")
    lib.finish(CTX.batch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
