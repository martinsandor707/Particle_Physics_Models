"""K = 64 teacher runs of the PySR residual target (iii), teacher `k64_ens5` (PLAN.md section 35, item 1: the user's
decision of 3 Dec 2026; design: src/sfm/sr/STATUS.md section 17.1). TEACHER-ONLY: class `teacher_only`, stage
`m3_teacher` (outputs under <machine dir>/runs/m3_teacher/), never a Track B run.

    .venv/bin/python -B shape-form-martin/scripts/run_teacher_k64.py --list     # specs, starts, status (no training)
    .venv/bin/python -B shape-form-martin/scripts/run_teacher_k64.py verify fit converge ensemble report
    .venv/bin/python -B shape-form-martin/scripts/run_teacher_k64.py report     # the report only (nothing fitted)
    uv run python -B shape-form-martin/scripts/run_teacher_k64.py --pin         # laptop (non-pristine) only: write
                                                                                # configs/m3_teacher/teacher_recipes.json
    SFM_TEACHER_SMOKE=1 ... run_teacher_k64.py --smoke <phases>                 # smoke-length fits, test roots only

There is NO default: without a named phase nothing is run (exit 2). Named phases always run in this order:
    verify    the recipes: the registered B2b recipe (B2b_s0 and its rerun B2b_s0_x2, pinned in
              configs/m2b/list_recipes.json) and the ten teacher recipes (pinned in configs/m3_teacher/
              teacher_recipes.json); the reference set of the live tag; the five starts (as in "fit"); no smoke record
              in a real root and no real record in a smoke root. No start is unpickled before its SHA-256 is checked.
    fit       TRAINS T64_seed11 .. T64_seed15: the registered recipe of B2b_s0, exactly as run_m2b_list.build_list()
              builds it and run_m2b_list.fit_config() maps it (6000 steps, cosine 1e-3 -> 1e-4, batch 256, K_train 64
              i.i.d. fold points from the dedicated generator, validation at K = 64 every 250 steps on the main and the
              EMA stream (decay 0.999), checkpoints every 250 steps, selection "last", clip 5, no smoothing, no weight
              decay), with ONLY the start changed: the fitted checkpoint of s2_seed<k> (factory "from_run"), located as
              the Track B code locates a stage-2 member (run_m2b_lib.member: s2_seed11 / s2_seed12 are the laptop's
              records in the clone, s2_seed13..15 runs of this machine), its file SHA-256 equal to the pinned one and to
              the checkpoint of its row on the live stream, the built weights equal to the file's. Seed = k, the
              member's own seed (deterministic; the GPU training itself is not bit-reproducible, deterministic=False as
              for B2b). Each run is registered (stage m3_teacher, class teacher_only) and passes the scoring check of the
              Track B list (fit's last validation mean = registry mean of the same weights to 1e-6, else a hard stop).
    converge  TRAINS where the rule applies: the convergence rule of B2b (AUDIT 4.0; run_m2b_list.phase_converge): a run
              whose validation mean moved by >= 0.5e-4 over its last 1000 steps is rerun once with doubled steps
              (T64_seed<k>_x2), which is then the member of record. A teacher run has no comparator, so nothing else
              is rerun.
    ensemble  no training: the probability-mean ensemble of the five members of record (sfm.models.Ensemble through the
              "ensemble" factory, uniform weights; model.pt in the format of run_m2b_ensembles.py), registered as
              T64_ens5 (teacher_only); only when all five members of record exist.
    report    TEACHER_K64.md and teacher_k64.json under runs/m3_teacher/: per member the start and its SHA-256, the
              steps, the convergence move and the range in its window, the validation mean, and Delta against mlp_std
              and against B2b_s0_x2 (paired; for information only - these numbers decide nothing).

Guardrails (the user's, PLAN.md section 35, item 1): the runs are `teacher_only`. They decide no registered Track B
rule, never enter Track B promotion or finalist selection or the multiple-testing / winner's-curse accounting, and
never appear in LOCK.json as Track B competitors. Implementation: a stage of their own, m3_teacher (nothing that reads
stage m2b_mlp can see them; nothing here writes under m2b_mlp or into a Track B file); class `teacher_only` in the
spec, init.json, model.pt, done.json, every registry row ("extra.cls", "notes") and the report; rung "T64", no
comparator, no EMA row.
Hard stops (user, PLAN.md section 23, item 13), as in scripts/run_m2b_list.py: a failed recipe-pin, reference (start
SHA-256, live registry row, built weights, markers of another mode), scoring, file-access or deferred-file check ends
the job at once with exit code 3 and the last line "HARD STOP (PLAN.md section 23, item 13) - ..."; too little free GPU
memory: exit 4 ("STOPPED (resources)", resumable). A teacher run whose LAST validation mean is not finite (or frozen,
or a blow-up: the Track B definition) is recorded as "diverged - awaiting diagnosis", the job continues, and the run is
never retrained here (the ensemble is then not built).
Idempotent and resumable: finished runs are recognised by their done.json (recipe hash, class, stage and smoke flag
checked), interrupted fits resume from their checkpoint; a second issue fits nothing and rewrites the report
identically (TEACHER_K64.md byte for byte; teacher_k64.json differs only in "created_utc").
Smoke mode (--smoke and SFM_TEACHER_SMOKE=1, end-to-end tests in a test output root only): steps, evaluation interval and
convergence window divided by 100 (run_m2b_list.SMOKE_DIV), the same stage name, every record marked "smoke"; a start
that is not the pinned file (a stand-in of the test root) is recorded instead of stopping, the live-row check stays a
hard stop; the convergence rerun of T64_seed11 is forced so that the rerun path always runs; Delta against B2b_s0_x2
then uses the Track B smoke stage (m2b_smoke).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_m2b_lib as lib  # noqa: E402
import run_m2b_list as D  # noqa: E402  (read-only use: the list, its pins and checks; never configured from here)
import run_m2b_list_report as REP  # noqa: E402  (read-only use: convergence_window)

import torch  # noqa: E402

from sfm import data as sfm_data  # noqa: E402
from sfm import machine, models, paths, provenance, registry, train  # noqa: E402

common = train.C
STAGE, CLS, RUNG = "m3_teacher", "teacher_only", "T64"
BASE = "B2b_s0"                              # the registered recipe of B2b (Track B list, configs/m2b/list_recipes.json)
MEMBER_SEEDS = tuple(lib.S1_SEEDS)           # 11..15: the five fine-tuned networks s2_seed11..15
ENSEMBLE = "T64_ens5"
REF_RUN = "B2b_s0_x2"                        # the network finalist candidate; Delta against it is information only
SMOKE_ENV = "SFM_TEACHER_SMOKE"
SMOKE_FORCED_RERUN = "T64_seed11"            # smoke only: treated as not converged, so the rerun path runs end to end
PIN_FILE = paths.MARTIN_DIR / "configs" / "m3_teacher" / "teacher_recipes.json"
MACHINE_OF_RECORD = "h200-g1056-97b197a7"    # where s2_seed13..15 were trained (batch 1, 25 Nov 2026); --pin only
PHASE_ORDER = ("verify", "fit", "converge", "ensemble", "report")
DEFAULT_PHASES = ()                          # no default: every phase runs only when named
TRAINING_PHASES = ("fit", "converge")
REPORT_MD, REPORT_JSON, DECISIONS = "TEACHER_K64.md", "teacher_k64.json", "teacher_decisions.json"
# The fields of run_m2b_list.Spec in which a teacher spec differs from B2b_s0 (and its rerun from B2b_s0_x2). The
# training fields (steps, lr, lr_end, batch, k_train, fold, smooth, weight_decay, ema_decay, eval_every, selection,
# train_fraction, data_free) are B2b's. name / cls / notes: the labels; factory + kwargs: the start; seed: the member's
# own; rung "T64", comparator None, ema_row False: no Track B link (B2b_s0's comparator B2a_s0 would make the convergence
# rule rerun a Track B comparator, its rung would match Track B's rung filters, ema_row would register a B3 EMA row).
SPEC_FIELDS_CHANGED = ("name", "rung", "cls", "factory", "kwargs", "seed", "ema_row", "comparator", "notes")
X2_FIELDS_CHANGED = ("name", "rung", "cls", "factory", "kwargs", "seed", "comparator", "notes")
TEACHER_TAG = "TEACHER-ONLY (class teacher_only, PLAN.md section 35 item 1)"
GUARDRAIL = ("decides no registered Track B rule; never enters Track B promotion or finalist selection, the "
             "multiple-testing or winner's-curse accounting; never a Track B competitor in LOCK.json")
HEADER = ("**These numbers decide nothing. The runs are teacher-only** (class `teacher_only`, PLAN.md section 35, "
          "item 1): K = 64 continuations of the five fine-tuned networks `s2_seed11` ... `s2_seed15` with the "
          "registered recipe of `B2b`, made only to serve as the teacher `k64_ens5` of the PySR residual target "
          "(iii). They decide no registered Track B rule, never enter Track B promotion or finalist selection, never "
          "enter the multiple-testing or winner's-curse accounting, and never appear in `LOCK.json` as Track B "
          "competitors. The deltas against `mlp_std` and against `B2b_s0_x2` are printed for information only.")
CONVERGENCE_RULE = ("AUDIT 4.0, the rule of B2b (run_m2b_list.phase_converge): the move is |val(last evaluation) - "
                    "val(last evaluation at least {win:,} steps earlier)| (two evaluations); converged iff the move is "
                    "below 0.5e-4 nat per event; otherwise one rerun with doubled steps (<name>_x2), which is then the "
                    "member of record. The range is max - min of the validation means of all evaluations in that "
                    "window, endpoints included (run_m2b_list_report.convergence_window); it decides nothing.")
STATUS_LABEL = "diverged - awaiting diagnosis"   # a teacher member is needed: never "failed" without a diagnosis
SEED_NOTE = ("seed = k for T64_seed<k> (and its rerun), the member's own seed (that of s1_seed<k> / s2_seed<k>); fixed "
             "by the spec, so the choice is deterministic. train.fit seeds random / numpy / torch with it, the batch "
             "order with 1000 + k (the generator convention of every fit: the permutation sequence of the s2_seed<k> "
             "fine-tune is replayed) and the dedicated fold generator with 20000 + k (s2_seed<k> drew its fold points "
             "from the global generator). As for B2b, the training is not bit-reproducible on CUDA (deterministic="
             "False); every validation and registry score is.")
HardStop, hard_stop = D.HardStop, D.hard_stop
HARD_STOP_EXIT, RESOURCE_EXIT = D.HARD_STOP_EXIT, D.RESOURCE_EXIT
log = D.log
E4 = 1e4


class Ctx:
    smoke = False
    batch: dict = {}


CTX = Ctx()


def configure(smoke: bool) -> None:
    if smoke and os.environ.get(SMOKE_ENV) != "1":
        raise SystemExit(f"smoke mode refused: set {SMOKE_ENV}=1 explicitly (end-to-end tests in a test output root "
                         "only; smoke runs are never numbers of record)")
    CTX.smoke = bool(smoke)


# ----------------------------------------------------------------------------------------------------------------------
# locations (this machine's directory of the stage m3_teacher; nothing else is written)
# ----------------------------------------------------------------------------------------------------------------------
def out_dir() -> Path:
    return lib.MACHINE_DIR / "runs" / STAGE


def run_dir(name: str) -> Path:
    return out_dir() / name


def ref_of(name: str) -> str:
    """The sfm.models run reference of a teacher run: "out:machines/<id>/runs/m3_teacher/<name>"."""
    return f"out:{os.path.relpath(run_dir(name), paths.OUT_RESULTS)}"


def decisions_file() -> Path:
    return out_dir() / DECISIONS


def decisions() -> dict:
    return D.read_json(decisions_file(), {}) or {}


def record_decision(key: str, value, name: Optional[str] = None) -> None:
    """The stage's own decisions file (never run_m2b_list's list_decisions.json)."""
    d = decisions()
    d.setdefault("class", CLS)
    d.setdefault("stage", STAGE)
    if name is None:
        d[key] = value
    else:
        d.setdefault(key, {})[name] = value
    D.write_json(d, decisions_file())


def _write_text(path: Path, text: str) -> None:
    path = paths.check_output_path(Path(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(paths.scrub_str(text))
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------------------------------
# the specs: B2b's registered recipe with only the start changed
# ----------------------------------------------------------------------------------------------------------------------
def base_spec() -> "D.Spec":
    """B2b_s0 as run_m2b_list.build_list() builds it, checked (with its rerun B2b_s0_x2) against the Track B pin file."""
    b = D.spec_map()[BASE]
    x = D.x2_spec(b)
    pins = D.pinned()
    if (pins.get("recipes") or {}).get(BASE) != b.recipe_hash() or \
            (pins.get("x2_recipes") or {}).get(x.name) != x.recipe_hash():
        hard_stop("recipe pin", f"{BASE} / {x.name}: recipe hashes {b.recipe_hash()} / {x.recipe_hash()} differ from "
                  f"{paths.portable(D.PIN_FILE)}; the teacher runs use only the registered recipe of B2b")
    return b


def teacher_spec(k: int, base: Optional["D.Spec"] = None) -> "D.Spec":
    b = base or base_spec()
    return replace(b, name=f"T64_seed{k}", rung=RUNG, cls=CLS, factory="from_run", kwargs={"run": f"<s2_seed{k}>"},
                   seed=int(k), ema_row=False, comparator=None, replicate_of=None,
                   notes=f"{TEACHER_TAG}: K = 64 continuation of s2_seed{k} with the registered recipe of {BASE} "
                         f"(only the start changed; seed {k} = the member's own)")


def teacher_x2_spec(k: int, base: Optional["D.Spec"] = None) -> "D.Spec":
    """The doubled-step rerun of the convergence rule (run_m2b_list.x2_spec), kept in the class teacher_only."""
    t = teacher_spec(k, base)
    return replace(D.x2_spec(t), cls=CLS,
                   notes=f"{TEACHER_TAG}: convergence rerun of {t.name} (doubled steps; the rule of {BASE})")


def specs(base: Optional["D.Spec"] = None) -> dict:
    base = base or base_spec()
    return {s.name: s for s in (teacher_spec(k, base) for k in MEMBER_SEEDS)}


def x2_specs(base: Optional["D.Spec"] = None) -> dict:
    base = base or base_spec()
    return {s.name: s for s in (teacher_x2_spec(k, base) for k in MEMBER_SEEDS)}


def spec_diff(a: "D.Spec", b: "D.Spec") -> dict:
    """{field: (value in a, value in b)} for the fields of two run_m2b_list.Spec that differ."""
    da, db = asdict(a), asdict(b)
    return {k: (da[k], db[k]) for k in da if da[k] != db[k]}


def start_of(s: "D.Spec") -> str:
    return str(s.kwargs["run"]).strip("<>")


def fit_config(s: "D.Spec") -> train.FitConfig:
    """run_m2b_list.fit_config (the Track B list's mapping recipe -> FitConfig, called unchanged) with this stage's run
    directory; in the smoke mode the Track B smoke shortening (steps // 100, four evaluations)."""
    if D.CTX.smoke or D.CTX.stage != D.REAL_STAGE:
        raise RuntimeError("run_m2b_list.CTX was changed in this process; the Track B mapping is used only unconfigured")
    cfg = D.fit_config(s)
    if CTX.smoke:
        steps = max(4, s.steps // D.SMOKE_DIV)
        every = max(1, steps // 4)
        cfg = replace(cfg, steps=int(steps), eval_every=int(every), ckpt_every=int(every))
    return replace(cfg, out_dir=str(run_dir(s.name))).validate()


# ----------------------------------------------------------------------------------------------------------------------
# pins (review note N5 of the Track B list: only tracked, pinned recipes run)
# ----------------------------------------------------------------------------------------------------------------------
def pinned_teacher() -> dict:
    if not PIN_FILE.exists():
        hard_stop("recipe pin", f"{paths.portable(PIN_FILE)} missing: the teacher recipes are not pinned (write it with "
                  "--pin on the laptop and commit it)")
    return json.loads(PIN_FILE.read_text())


def pinned_starts() -> dict:
    return pinned_teacher().get("starts") or {}


def check_pins(base: Optional["D.Spec"] = None) -> "D.Spec":
    base = base or base_spec()
    p = pinned_teacher()
    bx = D.x2_spec(base)
    want = {"recipe": BASE, "recipe_hash": base.recipe_hash(), "x2_recipe": bx.name, "x2_recipe_hash": bx.recipe_hash()}
    have = {k: (p.get("base") or {}).get(k) for k in want}
    if have != want or p.get("stage") != STAGE or p.get("class") != CLS:
        hard_stop("recipe pin", f"{paths.portable(PIN_FILE)}: base {have} / stage {p.get('stage')} / class "
                  f"{p.get('class')}, expected {want} / {STAGE} / {CLS}")
    bad = [(n, s.recipe_hash(), (p.get("recipes") or {}).get(n)) for n, s in specs(base).items()
           if (p.get("recipes") or {}).get(n) != s.recipe_hash()]
    bad += [(n, s.recipe_hash(), (p.get("x2_recipes") or {}).get(n)) for n, s in x2_specs(base).items()
            if (p.get("x2_recipes") or {}).get(n) != s.recipe_hash()]
    if bad:
        hard_stop("recipe pin", f"teacher recipes differ from {paths.portable(PIN_FILE)}: {bad[:4]}")
    st = p.get("starts") or {}
    if sorted(st) != sorted(f"s2_seed{k}" for k in MEMBER_SEEDS) or not all(
            len(str(v.get("sha256", ""))) == 64 and v.get("kind") in ("repo", "out") for v in st.values()):
        hard_stop("recipe pin", f"{paths.portable(PIN_FILE)}: the five pinned starts are incomplete")
    if paths.pristine_mode() and not str(PIN_FILE.resolve()).startswith(str(paths.REPO_ROOT.resolve())):
        hard_stop("recipe pin", "the pin file must be the tracked file inside the clone")
    return base


def start_records_of_record() -> dict:
    """The five starts as they are on record (for --pin): the checkpoint SHA-256 of the latest row of the machine of
    record (its tracked registry.jsonl), for the laptop's s2_seed11 / s2_seed12 equal to the laptop row of 24 Nov 2026
    (results/registry.jsonl), and equal to the file here. Any disagreement or a missing file: SystemExit."""
    reg = paths.REPO_RESULTS / "machines" / MACHINE_OF_RECORD / "registry.jsonl"
    rows = [r for r in registry.read_registry(reg) if r.get("stage") == lib.STAGE
            and (r.get("stream") or {}).get("machine_id") == MACHINE_OF_RECORD]
    legacy = [r for r in registry.read_registry(registry.LEGACY_REGISTRY) if r.get("stage") == lib.STAGE
              and registry.row_stream_id(r) is None]
    out = {}
    for k in MEMBER_SEEDS:
        n = f"s2_seed{k}"
        mine = [r for r in rows if r.get("name") == n]
        if not mine:
            raise SystemExit(f"{n}: no row in {paths.portable(reg)}")
        r = mine[-1]
        sha = str(r.get("checkpoint_sha256"))
        laptop = n in lib.LAPTOP_TRAINED
        f = (paths.REPO_RESULTS / lib.STAGE / n / "model.pt") if laptop else \
            (paths.REPO_RESULTS / "machines" / MACHINE_OF_RECORD / "runs" / lib.STAGE / n / "model.pt")
        rec = {"sha256": sha, "kind": "repo" if laptop else "out",
               "location": (f"repo:{lib.STAGE}/{n}" if laptop else f"out:machines/<this machine>/runs/{lib.STAGE}/{n}"),
               "trained_on": machine.LAPTOP_RECORD_LABEL if laptop else MACHINE_OF_RECORD,
               "row_of_the_machine_of_record": r.get("timestamp")}
        if laptop:
            lr = [x for x in legacy if x.get("name") == n]
            if not lr or lr[-1].get("checkpoint_sha256") != sha:
                raise SystemExit(f"{n}: the laptop row and the row of {MACHINE_OF_RECORD} name different checkpoints")
            rec["laptop_row"] = lr[-1].get("timestamp")
        if not f.exists() or provenance.sha256_file(f) != sha:
            raise SystemExit(f"{n}: {paths.portable(f)} missing or not the checkpoint of record ({sha[:16]})")
        out[n] = rec
    return out


def pin_content() -> dict:
    base = base_spec()
    bx = D.x2_spec(base)
    return {"source": "scripts/run_teacher_k64.py: specs(), x2_specs(), start_records_of_record()",
            "decision": "PLAN.md section 35, item 1 (the user's decision of 3 Dec 2026): teacher k64_ens5",
            "stage": STAGE, "class": CLS,
            "base": {"pin_file": "shape-form-martin/configs/m2b/list_recipes.json", "recipe": BASE,
                     "recipe_hash": base.recipe_hash(), "x2_recipe": bx.name, "x2_recipe_hash": bx.recipe_hash()},
            "fields_changed": list(SPEC_FIELDS_CHANGED), "x2_fields_changed": list(X2_FIELDS_CHANGED),
            "recipes": {n: s.recipe_hash() for n, s in specs(base).items()},
            "x2_recipes": {n: s.recipe_hash() for n, s in x2_specs(base).items()},
            "starts": start_records_of_record()}


def write_pins() -> None:
    if paths.pristine_mode():
        raise SystemExit("--pin writes a tracked file: only in a working copy whose outputs stay inside it (the laptop), "
                         "never in a pristine clone")
    out = pin_content()
    PIN_FILE.parent.mkdir(parents=True, exist_ok=True)
    PIN_FILE.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"pinned {len(out['recipes'])} + {len(out['x2_recipes'])} teacher recipes and {len(out['starts'])} starts in "
          f"{paths.portable(PIN_FILE)}")


# ----------------------------------------------------------------------------------------------------------------------
# the starts: located as the Track B code locates a stage-2 member, verified by SHA-256 before anything is loaded
# ----------------------------------------------------------------------------------------------------------------------
def resolve_start(s: "D.Spec") -> str:
    src = start_of(s)
    if src not in {f"s2_seed{k}" for k in MEMBER_SEEDS}:
        hard_stop("reference", f"{s.name}: start {src!r} is not one of the five fine-tuned networks")
    try:
        return lib.member(src)
    except FileNotFoundError as err:
        hard_stop("reference", f"{s.name}: start {src} is not on this machine ({err})")


def verify_start(s: "D.Spec", ref: str) -> dict:
    """(1) the file's SHA-256 (not unpickled) against the pinned start and its kind (laptop record "repo" / run of this
    machine "out"); (2) run_m2b_list.verify_sources: a row of (m2b_mlp, s2_seed<k>) on the live stream with this file's
    SHA-256, then the weights against that row. A mismatch is a hard stop; in the smoke mode only (1) is recorded
    instead (a stand-in of the test root), (2) stays a hard stop. Returns the record stored with the run."""
    src = start_of(s)
    pin = pinned_starts().get(src)
    if not pin:
        hard_stop("recipe pin", f"{s.name}: start {src} is not pinned in {paths.portable(PIN_FILE)}")
    f = models._run_dir(ref, models.BuildContext()) / train.MODEL_FILE
    if not f.exists():
        hard_stop("reference", f"{s.name}: start file {paths.portable(f)} missing")
    sha = provenance.sha256_file(f)                       # before anything unpickles the file
    kind = ref.split(":", 1)[0]
    ok = sha == pin.get("sha256") and kind == pin.get("kind")
    if not ok and not CTX.smoke:
        hard_stop("reference", f"{s.name}: start {src} ({ref}) has SHA-256 {sha[:16]}... ({kind}), the pinned start is "
                  f"{str(pin.get('sha256'))[:16]}... ({pin.get('kind')}); nothing loaded, nothing trained")
    if not ok:
        log(f"[{s.name}] SMOKE: start {src} ({ref}) is not the pinned file ({sha[:16]}... vs "
            f"{str(pin.get('sha256'))[:16]}...): a stand-in of this test root, recorded")
    row = D.verify_sources(s, {"run": ref})["run"]       # hard stop without a live row of this file / these weights
    rec = {"start": src, "ref": ref, "file": paths.portable(f), "file_sha256": sha, "kind": kind,
           "pinned_sha256": pin.get("sha256"), "pinned_kind": pin.get("kind"), "pinned_match": bool(ok),
           "weights_sha256": row["weights_sha256"], "row_stage": row["stage"], "row_name": row["name"],
           "row_timestamp": row["row_timestamp"], "row_val_nll_sha256": row["row_val_nll_sha256"],
           "trained_on": row["trained_on"]}
    log(f"[{s.name}] start {src}: {ref}, file SHA-256 {sha[:16]}... "
        f"{'= pinned' if ok else '!= pinned (smoke stand-in)'}, = checkpoint of the live row {row['row_timestamp']}")
    return rec


def check_built(model, start: dict) -> None:
    w = provenance.weights_sha256(model.state_dict())
    if w != start["weights_sha256"]:
        hard_stop("reference", f"built model weights {w[:12]} differ from the verified start {start['start']} "
                  f"({str(start['weights_sha256'])[:12]}); not trained")


# ----------------------------------------------------------------------------------------------------------------------
# markers, rows, data
# ----------------------------------------------------------------------------------------------------------------------
_DATA = {}


def data_cpu():
    if "tv" not in _DATA:
        log("loading train / val from the cache (CPU)")
        _DATA["tv"] = sfm_data.load_sets(("train", "val"), device="cpu")
    return _DATA["tv"]


def done_marker(name: str) -> Optional[dict]:
    return lib.done_marker(run_dir(name) / "done.json")


def diverged_marker(name: str) -> Optional[dict]:
    f = run_dir(name) / "diverged.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    if d.get("machine_id") != lib.MACHINE.id:
        raise RuntimeError(f"{paths.portable(f)}: written on machine {d.get('machine_id')!r}")
    return d


def check_marker(d: dict, s: "D.Spec", what: str = "done.json") -> dict:
    """A finished (or diverged) run is never re-run or re-interpreted: same class, stage, recipe and mode."""
    if d.get("cls") != CLS or d.get("stage") != STAGE:
        hard_stop("reference", f"{s.name}: its {what} carries class {d.get('cls')!r} / stage {d.get('stage')!r}")
    if bool(d.get("smoke")) != CTX.smoke:
        hard_stop("reference", f"{s.name}: a {'smoke' if d.get('smoke') else 'real'} {what} in a "
                  f"{'smoke' if CTX.smoke else 'real'} job; smoke runs and runs of record never share an output root")
    if d.get("recipe_hash") != s.recipe_hash():
        hard_stop("reference", f"{s.name}: its {what} carries recipe {d.get('recipe_hash')}, the pinned recipe is "
                  f"{s.recipe_hash()}")
    return d


def status(s: "D.Spec") -> str:
    if done_marker(s.name) is not None:
        return "done"
    dv = diverged_marker(s.name)
    if dv is not None:
        return dv.get("status_label", "diverged")
    if (run_dir(s.name) / train.CHECKPOINT).exists():
        return "interrupted (resumes)"
    return "pending"


def row(name: str, ckpt=None) -> Optional[dict]:
    """The latest row of (m3_teacher, name) on the live stream [with this checkpoint's SHA-256]."""
    return registry.registered_row(STAGE, name, stream_id=lib.live_stream_id(), ckpt=ckpt)


def check_mode() -> dict:
    """No smoke record in a real job's root (and no real record in a smoke job's root): markers and registry rows of
    this stage on the live stream."""
    base = base_spec()
    names = list(specs(base)) + list(x2_specs(base)) + [ENSEMBLE]
    bad = []
    for n in names:
        for fn in ("done.json", "diverged.json"):
            p = run_dir(n) / fn
            if p.exists() and bool(json.loads(p.read_text()).get("smoke")) != CTX.smoke:
                bad.append(f"{n}/{fn}")
    sid = lib.live_stream_id()
    for r in registry.read_registry():
        if r.get("stage") == STAGE and registry.row_stream_id(r) == sid and \
                bool((r.get("extra") or {}).get("smoke")) != CTX.smoke:
            bad.append(f"registry row {r.get('name')} ({r.get('timestamp')})")
    if bad:
        hard_stop("reference", f"a {'smoke' if CTX.smoke else 'real'} job in a root that holds "
                  f"{'real' if CTX.smoke else 'smoke'} records of stage {STAGE}: {bad[:6]}; smoke runs and runs of record "
                  "never share an output root")
    return {"markers_and_rows_checked": len(names), "mode": "smoke" if CTX.smoke else "real"}


# ----------------------------------------------------------------------------------------------------------------------
# one run
# ----------------------------------------------------------------------------------------------------------------------
def teacher_note(s: "D.Spec") -> str:
    return (f"{s.notes}; {GUARDRAIL}" + ("; SMOKE (test root, not a number of record)" if CTX.smoke else ""))


def record_divergence(s: "D.Spec", crit: list, res=None, eval_error: Optional[str] = None) -> dict:
    rec = {"status": "diverged", "status_label": STATUS_LABEL, "run": s.name, "stage": STAGE, "cls": CLS,
           "smoke": CTX.smoke, "recipe_hash": s.recipe_hash(), "seed": s.seed, "criteria": crit,
           "definition": D.DIVERGENCE_DEFINITION, "eval_error": eval_error,
           "history": res.history if res is not None else None, "fit": res.summary() if res is not None else None,
           "machine_id": lib.MACHINE.id, "stream_id": lib.live_stream_id(), "batch": CTX.batch,
           "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    D.write_json(rec, run_dir(s.name) / "diverged.json")
    record_decision("diverged", {"criteria": crit, "status": STATUS_LABEL, "smoke": CTX.smoke}, name=s.name)
    log(f"[{s.name}] DIVERGED ({'; '.join(crit)}) -> {STATUS_LABEL}; the job continues")
    return rec


def run_one(s: "D.Spec") -> dict:
    """Execute, skip or resume one teacher run; returns its done.json or its diverged record."""
    d = done_marker(s.name)
    if d is not None:
        check_marker(d, s)
        log(f"[{s.name}] finished already ({d.get('finished_utc')}): not fitted again")
        return d
    dv = diverged_marker(s.name)
    if dv is not None:
        check_marker(dv, s, "diverged.json")
        log(f"[{s.name}] {dv.get('status_label')}: not fitted again")
        return dv
    ref = resolve_start(s)
    sets, extras = data_cpu()

    def job():
        t0 = time.time()
        dev = common.DEVICE
        tr, va = sets["train"].to(dev), sets["val"].to(dev)
        val = registry.ValidationSet(va, extras["val"]["event_number"])
        sdir = paths.check_output_path(run_dir(s.name))
        sdir.mkdir(parents=True, exist_ok=True)
        resuming = (sdir / train.CHECKPOINT).exists() or (sdir / train.MODEL_FILE).exists()
        start = verify_start(s, ref)                     # SHA-256 first (pinned, live row), then the weights
        kw = {"run": ref}
        train.seed_everything(s.seed)
        ctx = models.BuildContext(device=dev, train=tr, seed=s.seed, log=log, skip_init=resuming,
                                  results_dir=paths.REPO_RESULTS)
        model = models.build(s.factory, ctx, **kw)
        check_built(model, start)
        cfg = fit_config(s)
        rec = {"spec": asdict(s), "recipe_hash": s.recipe_hash(), "stage": STAGE, "cls": CLS, "smoke": CTX.smoke,
               "recipe_of": BASE, "build_kwargs": kw, "start": start, "fit_config": cfg.result_dict(),
               "n_params": models.count_params(model),
               "weights_sha256_at_start": provenance.weights_sha256(model.state_dict()),
               "machine_id": lib.MACHINE.id, "batch": CTX.batch, "notes": teacher_note(s)}
        init_file = sdir / "init.json"
        if not init_file.exists():
            D.write_json(rec, init_file)
        elif not resuming:                  # killed before the first checkpoint: rebuilt; the first record is kept
            k = 1
            while (sdir / f"init_rebuild{k}.json").exists():
                k += 1
            D.write_json({**rec, "rebuilt_after_restart": True}, sdir / f"init_rebuild{k}.json")
        D.check_scoring_settings(cfg)
        meta_model = {"factory": s.factory, "kwargs": kw}
        res = train.fit(model, tr, va, cfg,
                        meta=D._jsonable({"model": meta_model, "spec": asdict(s), "stage": STAGE, "cls": CLS,
                                          "smoke": CTX.smoke, "recipe_of": BASE, "start": start,
                                          "sources": {"run": start}, "notes": teacher_note(s)}),
                        log=log)
        crit, warn = D.divergence_check(res.history, [])                 # no comparator: the run's own history
        if crit:
            return record_divergence(s, crit, res)
        fit_last = res.history[-1].get("val") if res.history else None
        r = row(s.name, ckpt=res.model_path)
        if r is None:
            meta = {"k": models.count_params(model), "seed": s.seed,
                    "config": {"spec": asdict(s), "build_kwargs": kw, "fit": cfg.result_dict()},
                    "config_hash": s.recipe_hash(), "checkpoint": str(res.model_path), "rung": s.rung, "cls": CLS,
                    "teacher_only": True, "recipe_of": BASE, "comparator": None, "smoke": CTX.smoke, "start": start,
                    "sources": {"run": start},
                    "trained_on": {"machine_id": lib.MACHINE.id, "source": "trained in this job", "init_from": start},
                    "notes": teacher_note(s)}
            try:
                r = registry.evaluate(model, s.name, STAGE, val, meta=meta)
            except FloatingPointError as err:
                D.scoring_check(s.name, fit_last, reg_error=str(err))   # a finite fit value: hard stop
                return record_divergence(s, ["non-finite per-event validation NLL at registration"], res,
                                         eval_error=str(err))
        check = D.scoring_check(s.name, fit_last, r["val_mean"])
        log(f"[{s.name}] registered ({CLS}, stage {STAGE}): val {r['val_mean']:.6f}  vs mlp "
            f"{r['vs_mlp']['mean'] * E4:+.2f} +- {r['vs_mlp']['se'] * E4:.2f}e-4 (information only)")
        done = {"name": s.name, "stage": STAGE, "cls": CLS, "rung": s.rung, "smoke": CTX.smoke, "teacher_only": True,
                "recipe_of": BASE, "spec": asdict(s), "recipe_hash": s.recipe_hash(), "build_kwargs": kw,
                "start": start, "fit_config": cfg.result_dict(), "fit": res.summary(), "history": res.history,
                "warnings": warn, "val_mean": r["val_mean"], "k": r["k"],
                "checkpoint_sha256": r.get("checkpoint_sha256"), "weights_sha256": r.get("weights_sha256"),
                "val_nll_sha256": r.get("val_nll_sha256"), "registry_timestamp": r.get("timestamp"),
                "scoring_check": {"note": D.SCORING_CHECK_NOTE, "main": check}, "notes": teacher_note(s),
                "job_seconds": time.time() - t0, "machine_tag": lib.MACHINE.to_dict(),
                "stream_id": lib.live_stream_id(), "batch": CTX.batch,
                "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        D.write_json(done, sdir / "done.json")
        return done

    out = lib.run_on_gpu(f"teacher k64 {STAGE}/{s.name}", job)
    lib.free_cuda()
    return out


# ----------------------------------------------------------------------------------------------------------------------
# convergence (the rule of B2b) and the members of record
# ----------------------------------------------------------------------------------------------------------------------
def _val(v) -> float:
    return float("nan") if v is None else float(v)


def window_steps(smoke: bool) -> int:
    """The convergence window of run_m2b_list.phase_converge: 1000 steps (smoke: divided by SMOKE_DIV)."""
    return max(1, D.CONVERGENCE_WINDOW // D.SMOKE_DIV) if smoke else D.CONVERGENCE_WINDOW


def convergence(history, name: str, smoke: bool = False) -> dict:
    """The move of run_m2b_list.phase_converge (same window, same comparison) and the range of
    run_m2b_list_report.convergence_window. A missing (non-finite) value gives a NaN move: not converged."""
    win = window_steps(smoke)
    h = [x for x in (history or []) if x.get("step") is not None]
    last = h[-1] if h else None
    prev = next((x for x in reversed(h) if x["step"] <= last["step"] - win), None) if last else None
    if last is None or prev is None:
        return {"available": False, "reason": "history shorter than the window", "window": win}
    move = abs(_val(last.get("val")) - _val(prev.get("val")))
    forced = bool(smoke and name == SMOKE_FORCED_RERUN)
    ws = int(last["step"]) - int(prev["step"])
    out = {"available": True, "move": move, "window_steps": ws, "converged": bool(move < D.CONVERGED_MOVE and not forced),
           "range_in_window": REP.convergence_window(h, ws)}
    if forced:
        out["forced_in_the_smoke_mode"] = True
    return out


def _conv_text(c: dict) -> str:
    if not c or not c.get("available"):
        return "not available"
    rg = (c.get("range_in_window") or {}).get("range")
    rgt = f"{rg * E4:.2f}" if rg is not None and math.isfinite(rg) else "n/a"
    mv = f"{c['move'] * E4:.2f}" if math.isfinite(c["move"]) else "n/a"
    return f"{mv} over {c['window_steps']} steps ({rgt})"


def members_of_record(base: Optional["D.Spec"] = None) -> tuple:
    """([member of record of each seed], {run: reason it is missing}): the run itself where it converged, its rerun
    where the rule asked for one."""
    base = base or base_spec()
    names, missing = [], {}
    for k in MEMBER_SEEDS:
        s = teacher_spec(k, base)
        d = done_marker(s.name)
        if d is None:
            missing[s.name] = status(s)
            continue
        check_marker(d, s)
        c = convergence(d.get("history"), s.name, smoke=bool(d.get("smoke")))
        if not c.get("available"):
            missing[s.name] = f"convergence not available ({c.get('reason')})"
            continue
        if c["converged"]:
            names.append(s.name)
            continue
        x = teacher_x2_spec(k, base)
        dx = done_marker(x.name)
        if dx is None:
            missing[x.name] = f"rerun required by the rule: {status(x)}"
            continue
        check_marker(dx, x)
        names.append(x.name)
    return names, missing


# ----------------------------------------------------------------------------------------------------------------------
# phases
# ----------------------------------------------------------------------------------------------------------------------
def phase_verify() -> dict:
    base = check_pins()
    rs = registry.reference_set()
    out = {"smoke": CTX.smoke, "recipes": {"base": BASE, "base_recipe_hash": base.recipe_hash(), "pinned": True},
           "reference_set": {"dir": paths.portable(rs.dir), "parity": (rs.manifest.get("parity") or {}).get("verdict")},
           "starts": {}}
    for s in specs(base).values():
        st = verify_start(s, resolve_start(s))
        out["starts"][s.name] = {k: st[k] for k in ("start", "ref", "file_sha256", "kind", "pinned_match",
                                                     "row_timestamp")}
    out["mode"] = check_mode()
    record_decision("verify", out)
    log(f"verify: recipes pinned (base {BASE} {base.recipe_hash()}); reference set parity "
        f"{out['reference_set']['parity']}; starts {[v['ref'] for v in out['starts'].values()]} verified "
        f"(pinned: {sum(v['pinned_match'] for v in out['starts'].values())}/{len(out['starts'])}); {out['mode']}")
    return out


def phase_fit() -> list:
    """TRAINS: the five registered teacher recipes (finished runs are skipped by their done.json)."""
    return [run_one(s) for s in specs().values()]


def phase_converge() -> dict:
    """TRAINS where the rule applies: the doubled-step rerun of a member that has not converged (the rule of B2b)."""
    base = base_spec()
    pins = pinned_teacher().get("x2_recipes") or {}
    res = {}
    for k in MEMBER_SEEDS:
        s = teacher_spec(k, base)
        d = done_marker(s.name)
        if d is None:
            res[s.name] = {"available": False, "reason": status(s)}
            log(f"convergence {s.name}: not available ({res[s.name]['reason']})")
            continue
        check_marker(d, s)
        c = convergence(d.get("history"), s.name, smoke=CTX.smoke)
        res[s.name] = c
        if not c["available"]:
            log(f"convergence {s.name}: not available ({c['reason']})")
            continue
        if c["converged"]:
            log(f"convergence {s.name}: moved {_conv_text(c)} -> converged; member of record {s.name}")
            continue
        x = teacher_x2_spec(k, base)
        if pins.get(x.name) != x.recipe_hash():
            hard_stop("recipe pin", f"{x.name}: rerun recipe {x.recipe_hash()} not pinned in {paths.portable(PIN_FILE)}")
        c["rerun"] = x.name
        log(f"convergence {s.name}: moved {_conv_text(c)} -> NOT converged"
            f"{' (forced in the smoke mode)' if c.get('forced_in_the_smoke_mode') else ''}; rerun {x.name} "
            f"({fit_config(x).steps} steps), then the member of record")
        run_one(x)
    record_decision("convergence", {"rule": CONVERGENCE_RULE.format(win=window_steps(CTX.smoke)), "smoke": CTX.smoke,
                                    "runs": res})
    return res


def phase_ensemble() -> dict:
    """No training: the probability-mean ensemble of the five members of record, registered as T64_ens5."""
    base = base_spec()
    names, missing = members_of_record(base)
    if missing:
        rec = {"built": False, "missing": missing, "smoke": CTX.smoke}
        record_decision("ensemble", rec)
        log(f"ensemble {ENSEMBLE}: NOT built - members of record missing: {missing}")
        return rec
    refs = [ref_of(n) for n in names]
    d = done_marker(ENSEMBLE)
    if d is not None:
        if d.get("members") != refs or bool(d.get("smoke")) != CTX.smoke or d.get("cls") != CLS:
            hard_stop("reference", f"{ENSEMBLE}: the finished ensemble holds {d.get('members')} "
                      f"(smoke {d.get('smoke')}), the members of record are {refs}")
        log(f"ensemble {ENSEMBLE}: finished already ({d.get('finished_utc')}): not built again")
        record_decision("ensemble", {"built": True, "members": names, "smoke": CTX.smoke})
        return d
    info = {}
    for n, ref in zip(names, refs):
        f = run_dir(n) / train.MODEL_FILE
        sha = provenance.sha256_file(f)
        if sha != (done_marker(n) or {}).get("checkpoint_sha256") or row(n, ckpt=f) is None:
            hard_stop("reference", f"{ENSEMBLE}: member {n}: model.pt SHA-256 {sha[:12]} is not its registered checkpoint")
        info[ref] = {"sha256": sha, "run": n, "trained_on": lib.MACHINE.id}

    def job():
        t0 = time.time()
        val = registry.load_validation()
        kwargs = {"members": list(refs), "include_mlp_std": False}
        ens = models.build("ensemble", models.BuildContext(device=common.DEVICE, results_dir=paths.REPO_RESULTS),
                           **kwargs).eval()
        edir = paths.check_output_path(run_dir(ENSEMBLE))
        edir.mkdir(parents=True, exist_ok=True)
        mf = edir / train.MODEL_FILE
        if mf.exists():
            obj = torch.load(mf, map_location=common.DEVICE, weights_only=False)
            st = ens.state_dict()
            if set(obj["state"]) != set(st) or not all(torch.equal(obj["state"][k], st[k]) for k in st):
                hard_stop("reference", f"{paths.portable(mf)} holds other weights than its members")
            del obj
        else:
            train.atomic_save({"state": {k: v.detach().clone() for k, v in ens.state_dict().items()},
                               "meta": {"model": {"factory": "ensemble", "kwargs": kwargs}, "members": info,
                                        "stage": STAGE, "cls": CLS, "smoke": CTX.smoke},
                               "machine_tag": lib.MACHINE.to_dict(),
                               "saved_utc": datetime.now(timezone.utc).isoformat()}, mf)
        r = row(ENSEMBLE, ckpt=mf)
        if r is None:
            note = (f"{TEACHER_TAG}: probability-mean ensemble (uniform weights) of the five members of record "
                    f"{names} (teacher k64_ens5); {GUARDRAIL}" + ("; SMOKE (test root, not a number of record)"
                                                                  if CTX.smoke else ""))
            try:
                r = registry.evaluate(ens, ENSEMBLE, STAGE, val,
                                      meta={"config": {"factory": "ensemble", **kwargs,
                                                       "weights": "uniform (probability average)"},
                                            "checkpoint": str(mf), "rung": RUNG, "cls": CLS, "teacher_only": True,
                                            "members": info, "n_members": len(refs), "smoke": CTX.smoke,
                                            "trained_on": {"zero_training_ensemble_of": info}, "notes": note})
            except FloatingPointError as err:
                hard_stop("scoring", f"{ENSEMBLE}: non-finite per-event NLL of an ensemble of finite, registered "
                          f"members ({err})")
        log(f"[{ENSEMBLE}] registered ({CLS}, stage {STAGE}): members {names}; val {r['val_mean']:.6f}  vs mlp "
            f"{r['vs_mlp']['mean'] * E4:+.2f} +- {r['vs_mlp']['se'] * E4:.2f}e-4 (information only)")
        done = {"name": ENSEMBLE, "stage": STAGE, "cls": CLS, "rung": RUNG, "smoke": CTX.smoke, "teacher_only": True,
                "members": refs, "member_runs": names, "member_info": info, "k": r["k"], "val_mean": r["val_mean"],
                "model_sha256": provenance.sha256_file(mf), "checkpoint_sha256": r.get("checkpoint_sha256"),
                "val_nll_sha256": r.get("val_nll_sha256"), "registry_timestamp": r.get("timestamp"),
                "job_seconds": time.time() - t0, "machine_tag": lib.MACHINE.to_dict(),
                "stream_id": lib.live_stream_id(), "batch": CTX.batch,
                "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        D.write_json(done, edir / "done.json")
        del ens, val
        return done

    out = lib.run_on_gpu(f"teacher k64 {STAGE}/{ENSEMBLE}", job)
    lib.free_cuda()
    record_decision("ensemble", {"built": True, "members": names, "smoke": CTX.smoke})
    return out


# ----------------------------------------------------------------------------------------------------------------------
# report (validation only; reads markers and registry rows, never an output of its own)
# ----------------------------------------------------------------------------------------------------------------------
def _pd(p) -> dict:
    return {"mean": p.mean, "se": p.se, "z": p.z, "n": p.n}


def _pd_text(p) -> str:
    return "not available" if not p else f"{p['mean'] * E4:+.2f} ± {p['se'] * E4:.2f}"


def fit_summary(base: "D.Spec") -> str:
    c, cx = fit_config(teacher_spec(MEMBER_SEEDS[0], base)), fit_config(teacher_x2_spec(MEMBER_SEEDS[0], base))
    return (f"{c.steps} steps ({cx.steps} for a rerun), cosine {c.lr:g} -> {c.lr_end:g}, batch {c.batch}, K_train "
            f"{c.k_train} ({c.fold}, {c.fold_rng} fold generator), K_val {c.k_val} every {c.eval_every} steps on the main "
            f"and the EMA stream (decay {c.ema_decay}), checkpoints every {c.ckpt_every} steps, selection {c.selection}, "
            f"clip {c.clip:g}, smooth {c.smooth:g}, weight decay {c.weight_decay:g}, deterministic training "
            f"{c.deterministic} (as for B2b; validation always deterministic)")


def collect() -> dict:
    base = base_spec()
    sid = lib.live_stream_id()
    mlp = registry.reference_set().bench["mlp"]
    ref_stage = D.SMOKE_STAGE if CTX.smoke else D.REAL_STAGE
    rr = registry.registered_row(ref_stage, REF_RUN, stream_id=sid)
    ref_arr = registry.row_array(rr) if rr is not None else None
    names, missing = members_of_record(base)
    bx = D.x2_spec(base)
    res = {"stage": STAGE, "class": CLS, "smoke": CTX.smoke, "machine_id": lib.MACHINE.id, "stream_id": sid,
           "header": HEADER, "guardrail": GUARDRAIL,
           "base": {"recipe": BASE, "recipe_hash": base.recipe_hash(), "x2_recipe": bx.name,
                    "x2_recipe_hash": bx.recipe_hash(), "pin_file": "shape-form-martin/configs/m2b/list_recipes.json",
                    "teacher_pin_file": "shape-form-martin/configs/m3_teacher/teacher_recipes.json",
                    "fields_changed": list(SPEC_FIELDS_CHANGED), "x2_fields_changed": list(X2_FIELDS_CHANGED),
                    "fit": fit_summary(base)},
           "reference_run": {"name": REF_RUN, "stage": ref_stage, "available": rr is not None,
                             "val_mean": rr["val_mean"] if rr else None},
           "convergence_window_steps": window_steps(CTX.smoke),
           "convergence_rule": CONVERGENCE_RULE.format(win=window_steps(CTX.smoke)), "seed_note": SEED_NOTE,
           "members": {}, "reruns": {}, "members_of_record": names, "missing": missing, "ensemble": None,
           "scoring_check": {}}

    def entry(s):
        d = done_marker(s.name)
        if d is None:
            return {"status": status(s)}
        check_marker(d, s)
        r = row(s.name)
        if r is None or r.get("checkpoint_sha256") != d.get("checkpoint_sha256"):
            hard_stop("reference", f"{s.name}: the latest live row does not name the checkpoint of its done.json")
        a = registry.row_array(r)
        res["scoring_check"][s.name] = D.scoring_check(s.name, (d.get("history") or [{}])[-1].get("val"), r["val_mean"])
        st = d.get("start") or {}
        return {"status": "done", "start": st.get("start"), "start_ref": st.get("ref"),
                "start_file_sha256": st.get("file_sha256"), "start_pinned_match": st.get("pinned_match"),
                "seed": s.seed, "steps": (d.get("fit") or {}).get("step"), "k_train": (d.get("fit_config") or {}).get(
                    "k_train"), "convergence": convergence(d.get("history"), s.name, smoke=bool(d.get("smoke"))),
                "val_mean": r["val_mean"], "vs_mlp_std": _pd(provenance.paired_delta(a, mlp)),
                f"vs_{REF_RUN}": _pd(provenance.paired_delta(a, ref_arr)) if ref_arr is not None else None,
                "checkpoint_sha256": r.get("checkpoint_sha256"), "registry_timestamp": r.get("timestamp")}

    for k in MEMBER_SEEDS:
        s, x = teacher_spec(k, base), teacher_x2_spec(k, base)
        res["members"][s.name] = entry(s)
        if done_marker(x.name) is not None or diverged_marker(x.name) is not None:
            res["reruns"][x.name] = entry(x)
    d = done_marker(ENSEMBLE)
    if d is not None:
        r = row(ENSEMBLE)
        if r is None or r.get("checkpoint_sha256") != d.get("checkpoint_sha256") or d.get("member_runs") != names:
            hard_stop("reference", f"{ENSEMBLE}: its row or members differ from the members of record {names}")
        a = registry.row_array(r)
        res["ensemble"] = {"name": ENSEMBLE, "members": names, "k": r["k"], "val_mean": r["val_mean"],
                           "vs_mlp_std": _pd(provenance.paired_delta(a, mlp)),
                           f"vs_{REF_RUN}": _pd(provenance.paired_delta(a, ref_arr)) if ref_arr is not None else None,
                           "checkpoint_sha256": r.get("checkpoint_sha256"), "registry_timestamp": r.get("timestamp")}
    return res


def markdown(res: dict) -> str:
    L = []
    w = L.append
    b = res["base"]
    w(f"# K = 64 teacher runs (PLAN.md section 35, item 1) - teacher-only"
      f"{' - SMOKE (test root, not numbers of record)' if res['smoke'] else ''}\n")
    w(res["header"] + "\n")
    w(f"Stage `{res['stage']}`, class `{res['class']}`, machine `{res['machine_id']}`, stream `{res['stream_id']}`. "
      "Validation only; 1e-4 nat per event, paired, ± SE over the validation events. Not gated.\n")
    w(f"Recipe: `{b['recipe']}` as registered (`{b['pin_file']}`, recipe {b['recipe_hash']}; its rerun `{b['x2_recipe']}`"
      f" {b['x2_recipe_hash']}) with only the start changed to the member's fitted checkpoint (factory `from_run`, "
      f"verified by SHA-256 before loading); the ten teacher recipes and the five start hashes are pinned in "
      f"`{b['teacher_pin_file']}`. Fields that differ from `{b['recipe']}`: {', '.join(b['fields_changed'])}. "
      f"Fit: {b['fit']}.\n")
    cols = (f"| run | start | start file SHA-256 | = pinned | seed | steps | move over the last "
            f"{res['convergence_window_steps']:,} steps (range in the window) | converged | val mean | Δ vs mlp_std | "
            f"Δ vs {REF_RUN} |")
    sep = "|---|---|---|---|---|---|---|---|---|---|---|"

    def line(n, e):
        if e.get("status") != "done":
            return f"| {n} | - | - | - | - | - | - | - | {e.get('status')} | - | - |"
        c = e.get("convergence") or {}
        conv = "-" if not c.get("available") else ("yes" if c["converged"] else
                                                    "no" + (" (forced, smoke)" if c.get("forced_in_the_smoke_mode") else ""))
        return (f"| {n} | `{e['start_ref']}` | `{str(e['start_file_sha256'])[:16]}…` | "
                f"{'yes' if e['start_pinned_match'] else 'no (smoke stand-in)'} | {e['seed']} | {e['steps']} | "
                f"{_conv_text(c)} | {conv} | {e['val_mean']:.6f} | {_pd_text(e['vs_mlp_std'])} | "
                f"{_pd_text(e.get(f'vs_{REF_RUN}'))} |")
    w("## Members: the five K = 64 continuations\n")
    w(cols)
    w(sep)
    for n, e in res["members"].items():
        w(line(n, e))
    w("")
    if res["reruns"]:
        w("## Convergence reruns (doubled steps)\n")
        w("The rule is applied once: a rerun is the member of record whatever its own move, which is printed for "
          "information.\n")
        w(cols)
        w(sep)
        for n, e in res["reruns"].items():
            w(line(n, e))
        w("")
    w("## Members of record\n")
    w(", ".join(f"`{n}`" for n in res["members_of_record"]) if res["members_of_record"] else "none")
    if res["missing"]:
        w("\nMissing: " + "; ".join(f"`{n}`: {v}" for n, v in res["missing"].items()))
    w("")
    w(f"## Ensemble `{ENSEMBLE}` (probability mean of the members of record, uniform weights)\n")
    e = res["ensemble"]
    if e is None:
        w("not built (it needs all five members of record)")
    else:
        w(f"| ensemble | members | k | val mean | Δ vs mlp_std | Δ vs {REF_RUN} |")
        w("|---|---|---|---|---|---|")
        w(f"| {e['name']} | {', '.join(e['members'])} | {e['k']} | {e['val_mean']:.6f} | {_pd_text(e['vs_mlp_std'])} | "
          f"{_pd_text(e.get(f'vs_{REF_RUN}'))} |")
    w("")
    w("## Notes\n")
    w(f"- Convergence rule: {res['convergence_rule']}")
    w(f"- Seed: {res['seed_note']}")
    sc = [v for v in res["scoring_check"].values() if isinstance(v, dict)]
    w(f"- Scoring check (the Track B list's A2 (i)): {len(sc)} finished fits - the fit's last validation mean equals the "
      f"registry's mean of the same weights to {D.SCORING_TOL:g} in every case (largest difference "
      f"{max([v['abs_diff'] for v in sc], default=0.0):.1e}).")
    rr = res["reference_run"]
    w(f"- `{rr['name']}` (stage `{rr['stage']}`): " + (f"registered on this stream, val mean {rr['val_mean']:.6f}"
                                                      if rr["available"] else "not registered on this stream"))
    w(f"- Starts: located as the Track B code locates a stage-2 member (`run_m2b_lib.member`): the laptop's records "
      "`repo:m2b_mlp/s2_seed11`, `repo:m2b_mlp/s2_seed12`, this machine's runs `out:.../runs/m2b_mlp/s2_seed13..15`; "
      "each file's SHA-256 is compared with the pinned one and with the checkpoint of its row on the live stream before "
      "it is loaded, and the built weights with the file's.")
    w(f"- Guardrail: {res['guardrail']}.")
    return "\n".join(L) + "\n"


def write_report(res: dict) -> str:
    md = markdown(res)
    D.write_json({**res, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                 out_dir() / REPORT_JSON)
    _write_text(out_dir() / REPORT_MD, md)
    return md


def phase_report() -> str:
    md = write_report(collect())
    print(md, flush=True)
    log(f"wrote {paths.portable(out_dir() / REPORT_MD)} and {REPORT_JSON}")
    return md


# ----------------------------------------------------------------------------------------------------------------------
# --list, dispatch, main
# ----------------------------------------------------------------------------------------------------------------------
def print_list() -> None:
    base = base_spec()
    print(f"K = 64 teacher runs (PLAN.md section 35, item 1): class {CLS}, stage {STAGE}"
          f"{' - SMOKE MODE' if CTX.smoke else ''}; machine {lib.MACHINE.id}; outputs under {paths.portable(out_dir())}")
    print(f"Recipe: {BASE} as registered ({paths.portable(D.PIN_FILE)}, recipe {base.recipe_hash()}) with only the start "
          f"changed (and the seed = the member's own). Fit: {fit_summary(base)}\n")
    try:
        pins = pinned_starts()
    except HardStop as err:
        pins = {}
        print(f"PIN FILE: {err}")
    print(f"{'run':<16} {'start':<10} {'seed':>4} {'steps':>6} {'K':>3}  {'start on this machine':<58} "
          f"{'pinned start SHA-256':<21} status")
    for s in list(specs(base).values()) + list(x2_specs(base).values()):
        src = start_of(s)
        try:
            where = lib.member(src)
        except FileNotFoundError:
            where = "NOT ON THIS MACHINE"
        print(f"{s.name:<16} {src:<10} {s.seed:>4} {fit_config(s).steps:>6} {s.k_train:>3}  {where:<58} "
              f"{str((pins.get(src) or {}).get('sha256', '-'))[:16] + '...':<21} {status(s)}")
    print(f"\nThe *_x2 runs are trained only where the convergence rule applies "
          f"({CONVERGENCE_RULE.format(win=window_steps(CTX.smoke))})")
    d = done_marker(ENSEMBLE)
    print(f"Ensemble {ENSEMBLE}: {'done, members ' + str(d.get('member_runs')) if d else 'not built'}")


PHASES = {"verify": phase_verify, "fit": phase_fit, "converge": phase_converge, "ensemble": phase_ensemble,
          "report": phase_report}


def phase_plan(names) -> list:
    """The named phases in their fixed order; [] when none is named (there is no default)."""
    unknown = [p for p in names if p not in PHASE_ORDER]
    if unknown:
        raise SystemExit(f"unknown phase(s) {unknown}; known: {list(PHASE_ORDER)} (there is no default phase)")
    return [p for p in PHASE_ORDER if p in names]


def run_plan(plan) -> None:
    D.check_guard_log()
    for p in plan:
        log(f"=== phase {p}")
        PHASES[p]()
        D.check_guard_log()


def _stop_line(kind: str, msg: str) -> None:
    line = (f"HARD STOP (PLAN.md section 23, item 13) - {msg} - no later phase was run; waiting for the user"
            if kind == "hard" else f"STOPPED (resources) - {msg} - re-issue the same command later (resumes)")
    try:
        record_decision("stops", {"kind": kind, "msg": msg, "smoke": CTX.smoke},
                        name=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    except Exception:
        pass
    print(paths.scrub_str(line), flush=True)


def main(argv=None) -> int:
    """Exit codes: 0 finished; 2 no phase named (nothing run); 3 HARD STOP (a failed check, waiting for the user);
    4 stopped for lack of GPU memory (resumable); anything else is an unexpected error (traceback, exit 1)."""
    from sfm import guard
    hard = (HardStop, registry.NoReferenceSet, registry.ReferenceSetNotLicensed, registry.ReferenceSetDisputed,
            registry.NotValidationSet, registry.UntaggedRow, provenance.MixedTags, provenance.UntaggedArray,
            guard.GuardRefused, FileExistsError, train.ConfigMismatch, train.MachineMismatch)
    try:
        return _main(argv)
    except hard as err:
        check = getattr(err, "check", None) or {
            "NoReferenceSet": "reference", "ReferenceSetNotLicensed": "parity", "ReferenceSetDisputed": "reference",
            "NotValidationSet": "scoring", "UntaggedRow": "scoring", "MixedTags": "scoring",
            "UntaggedArray": "scoring", "GuardRefused": "file access", "FileExistsError": "scoring",
            "ConfigMismatch": "reference", "MachineMismatch": "reference"}.get(type(err).__name__, "check")
        _stop_line("hard", f"{check} check failed: {type(err).__name__}: {err}" if not isinstance(err, HardStop)
                   else f"{err}")
        return HARD_STOP_EXIT
    except machine.InsufficientGPUMemory as err:
        _stop_line("resource", str(err))
        return RESOURCE_EXIT


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phases", nargs="*", help=f"any of {list(PHASE_ORDER)}, run in that order; none = nothing runs")
    ap.add_argument("--list", action="store_true", help="the specs, the starts and the status of every run")
    ap.add_argument("--pin", action="store_true", help="laptop only: write configs/m3_teacher/teacher_recipes.json")
    ap.add_argument("--smoke", action="store_true", help=f"smoke-length fits (needs {SMOKE_ENV}=1; test roots only)")
    args = ap.parse_args(argv)
    configure(args.smoke)
    if args.pin:
        write_pins()
        return 0
    if args.list:
        print_list()
        return 0
    plan = phase_plan(args.phases)
    if not plan:
        print(f"no phase named: nothing is run (there is no default). Phases: {' '.join(PHASE_ORDER)}; the training "
              f"phases are {' and '.join(TRAINING_PHASES)}. See --help and --list.", flush=True)
        return 2
    CTX.batch = lib.start(f"run_teacher_k64 ({STAGE}{', smoke' if CTX.smoke else ''})")
    check_pins()
    run_plan(plan)
    log(f"=== finished: {plan}")
    lib.finish(CTX.batch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
