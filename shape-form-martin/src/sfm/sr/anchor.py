"""sfm.sr.anchor - the anchor of the PySR stage as a NAMED PARAMETER: one finished Track A run and the SHA-256 of
its ``model.pt``. Nothing in ``sfm.sr`` is tied to a particular run beyond the default below.

    ref = AnchorRef("m2a_dist/A11k_s0", "e0b97597...db65")        # or default_anchor()
    model, rec = load_anchor(ref, runs_dir=machine_runs_dir(), device=dev)      # hash checked before anything is built
    cfg = paired_fit_config(rec, name="sr_c1_s0", steps=4000, lr=3e-3, lr_end=2e-4)   # k_train = the anchor's

Why (Gate 1, Track A, finding B1; PLAN.md section 31 "Carried to later steps"). The frozen Track A finalist was
trained with K = 64 fold points per hit. Training K alone shifts the validation NLL by about 4.8e-4 nat, so a
refit that is compared with the anchor - the joint likelihood refit of an equation, the controls C1 and C2, any
later arm - must be trained at the anchor's K (or be paired with a control trained at the refit's K).
``sfm.train.FitConfig`` defaults to ``k_train = 16``; ``paired_fit_config`` is the one place that builds the
configuration of an anchor-paired refit, and it takes K (and the rest of the training recipe that is not a
schedule) from the anchor's own stored configuration. ``sfm.sr.refit.fit_candidate`` then refuses a configuration
whose ``k_train`` differs from the anchor's unless a K-matched control is named.

The escalation rule of PLAN.md section 32 can still send the choice of the finalist back to the user: every
function here takes the reference as an argument; ``DEFAULT_ANCHOR_RUN`` / ``DEFAULT_ANCHOR_SHA256`` are only the
default of the command-line tools.

Where records live. A run ``<stage>/<name>`` is looked up in ``<records>/machines/<machine id>/runs/``:
``records_in="out"`` (default) = ``paths.OUT_RESULTS`` (the output root; on the machine of record that is where
its own runs are), ``records_in="repo"`` = ``paths.REPO_RESULTS`` (a machine directory copied back into a working
copy: laptop dry runs and reviews). No absolute path is written anywhere (``paths.portable``).

torch and the campaign code are imported on demand, so that importing this module stays cheap and torch-free.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Tuple

__all__ = ["AnchorRef", "AnchorMismatch", "DEFAULT_ANCHOR_RUN", "DEFAULT_ANCHOR_SHA256", "default_anchor",
           "machine_runs_dir", "run_checkpoint", "load_run_checked", "load_anchor", "paired_fit_config",
           "RECIPE_KEYS", "SCHEDULE_KEYS"]

# The frozen Track A finalist of Gate 1 (PLAN.md section 31). A default, not a constant of the mathematics.
DEFAULT_ANCHOR_RUN = "m2a_dist/A11k_s0"
DEFAULT_ANCHOR_SHA256 = "e0b97597155ae6d0cb93097cd8bcf4a270cf56007919fb2d968c9f03ebb6db65"

# Fields of the anchor's FitConfig that a paired refit INHERITS (they define the estimator the fit optimises and
# may not differ between the two sides of a comparison) ...
RECIPE_KEYS = ("k_train", "fold", "batch", "k_val", "selection", "smooth", "weight_decay", "clip", "val_seed",
               "val_batch", "fold_rng", "ema_decay", "deterministic")
# ... and the fields the caller sets (the schedule of the refit: the SAME for a candidate and its controls).
SCHEDULE_KEYS = ("steps", "lr", "lr_end", "eval_every", "seed", "name", "out_dir", "ckpt_every")


class AnchorMismatch(RuntimeError):
    """The file found for a run does not have the SHA-256 that was asked for."""


@dataclass(frozen=True)
class AnchorRef:
    """One finished run, identified by ``<stage>/<name>`` and the SHA-256 of its ``model.pt``."""
    run: str
    sha256: str

    def __post_init__(self):
        st, _, name = str(self.run).partition("/")
        if not st or not name or "/" in name or str(self.run).startswith(("repo:", "out:", "/")):
            raise ValueError(f"anchor run must be '<stage>/<name>', got {self.run!r}")
        h = str(self.sha256).lower()
        if len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
            raise ValueError("anchor sha256 must be the full 64-digit SHA-256 of model.pt")
        object.__setattr__(self, "sha256", h)

    @property
    def name(self) -> str:
        return self.run.partition("/")[2]

    @property
    def stage(self) -> str:
        return self.run.partition("/")[0]

    def label(self) -> str:
        return f"{self.run}@{self.sha256[:12]}"


def default_anchor() -> AnchorRef:
    return AnchorRef(DEFAULT_ANCHOR_RUN, DEFAULT_ANCHOR_SHA256)


def machine_runs_dir(machine_id: Optional[str] = None, records_in: str = "out") -> Path:
    """``<records>/machines/<machine id>/runs``; machine id default: the live machine (``sfm.machine``)."""
    from .. import paths
    if records_in not in ("out", "repo"):
        raise ValueError("records_in must be 'out' (the output root) or 'repo' (records copied into the clone)")
    root = paths.OUT_RESULTS if records_in == "out" else paths.REPO_RESULTS
    if machine_id is None:
        from .. import machine
        return Path(machine.machine_dir_live()) / "runs" if records_in == "out" else \
            root / "machines" / machine.machine_tag().id / "runs"
    if "/" in machine_id or machine_id.startswith("."):
        raise ValueError("machine id must be a plain directory name")
    return root / "machines" / machine_id / "runs"


def run_checkpoint(run: str, runs_dir) -> Path:
    """``model.pt`` of ``run``: '<stage>/<name>' inside ``runs_dir``, or the prefixed forms of
    ``sfm.models.load_run`` ('repo:<stage>/<name>', 'out:machines/<id>/runs/<stage>/<name>')."""
    from .. import paths
    if run.startswith("repo:"):
        return paths.REPO_RESULTS / run[len("repo:"):] / "model.pt"
    if run.startswith("out:"):
        return paths.OUT_RESULTS / run[len("out:"):] / "model.pt"
    return Path(runs_dir) / run / "model.pt"


def load_run_checked(run: str, runs_dir, device, sha256: Optional[str] = None) -> Tuple[object, dict]:
    """Rebuild a finished run (``sfm.models.load_run``) in eval mode without gradients and return it with a record
    of what was read: {"run", "file" (portable), "sha256", "weights_sha256", "k_train", "fit_config", "factory",
    "kwargs", "trained_on"}. With ``sha256`` the file is hashed and compared BEFORE it is unpickled."""
    import torch

    from .. import models, paths, provenance
    from ..models import dist_factory                       # registers the Track A factories

    runs_dir = Path(runs_dir)
    f = run_checkpoint(run, runs_dir)
    if not f.exists():
        raise FileNotFoundError(f"no checkpoint for run {run!r}: {paths.portable(f)}")
    got = provenance.sha256_file(f)
    if sha256 is not None and got != str(sha256).lower():
        raise AnchorMismatch(f"run {run!r}: model.pt has SHA-256 {got[:16]}..., expected {str(sha256)[:16]}... "
                             f"({paths.portable(f)}); refusing to build anything on it")
    # Track A models with a detector-frame halo or a machine-made template read them next to the runs they belong to
    tdir = runs_dir / dist_factory.STAGE / "templates"
    if tdir.is_dir():
        dist_factory.set_template_dir(tdir)
    # The checkpoint's own weights are loaded after the build; a factory may name ANOTHER run for the architecture
    # (Track A: relative to the machine's runs/, not needed with skip_init; Track B "from_run": relative to the
    # records in the clone). Both conventions are tried, in this order, and the one used is recorded.
    model, nested = None, None
    for label, rdir in (("machine runs", runs_dir), ("repository records", paths.REPO_RESULTS)):
        ctx = models.BuildContext(device=device, train=None, seed=0, log=lambda *a, **k: None, skip_init=True,
                                  results_dir=rdir)
        try:
            model = models.load_run(str(f.parent.resolve()), ctx)
            nested = label
            break
        except FileNotFoundError as err:
            last = err
    if model is None:
        raise last
    n_params = int(model.n_params()) if hasattr(model, "n_params") else None      # before gradients are switched off
    model = model.eval().requires_grad_(False)
    obj = torch.load(f, map_location="cpu", weights_only=False)
    cfg = dict(obj.get("config") or {})
    spec = dict((obj.get("meta") or {}).get("model") or {})
    tag = obj.get("machine_tag") or {}
    rec = {"run": run, "file": paths.portable(f), "sha256": got,
           "weights_sha256": provenance.weights_sha256(obj["state"]),
           "k_train": (int(cfg["k_train"]) if "k_train" in cfg else None), "fit_config": cfg,
           "factory": spec.get("factory"), "kwargs": spec.get("kwargs"),
           "trained_on": tag.get("id") if isinstance(tag, Mapping) else None,
           "n_params": n_params, "nested_runs_resolved_in": nested}
    del obj
    return model, rec


def load_anchor(ref: AnchorRef, *, runs_dir, device) -> Tuple[object, dict]:
    """The anchor's model and its record; the SHA-256 is checked first (``AnchorMismatch``). The record carries
    ``k_train`` (the K every anchor-paired refit and the Fisher weights of the trajectory targets must use)."""
    model, rec = load_run_checked(ref.run, runs_dir, device, sha256=ref.sha256)
    if rec["k_train"] is None:
        raise ValueError(f"anchor {ref.label()}: the checkpoint stores no fit configuration (k_train unknown)")
    rec["role"] = "anchor"
    return model, rec


def paired_fit_config(anchor_record: Mapping, *, name: str, steps: int, lr: float, lr_end: float,
                      seed: int = 0, out_dir: Optional[str] = None, eval_every: Optional[int] = None,
                      ckpt_every: Optional[int] = None, **forbidden):
    """The ``sfm.train.FitConfig`` of a refit that will be COMPARED WITH THE ANCHOR: the anchor's own recipe
    (``RECIPE_KEYS``: k_train first of all, fold scheme, batch, selection rule, clip, ...) with the caller's
    schedule (``SCHEDULE_KEYS``). The joint refit of an equation, C1 and C2 of one comparison are built with the
    same call and differ in ``name`` / ``out_dir`` only.

    A recipe field cannot be overridden here (``TypeError``): a refit at another K is a different experiment and
    needs ``sfm.train.FitConfig`` directly plus a K-matched control (``refit.fit_candidate(k_matched_control=)``).
    """
    from .. import train as sfm_train

    if forbidden:
        bad = sorted(forbidden)
        raise TypeError(f"paired_fit_config: {bad} cannot be set: recipe fields come from the anchor "
                        f"({', '.join(RECIPE_KEYS)}); schedule fields are {', '.join(SCHEDULE_KEYS)}")
    src = dict(anchor_record.get("fit_config") or {})
    missing = [k for k in ("k_train", "fold", "batch") if k not in src]
    if missing:
        raise ValueError(f"the anchor record lacks the recipe field(s) {missing}")
    d = {k: src[k] for k in RECIPE_KEYS if k in src}
    d.update(name=str(name), steps=int(steps), lr=float(lr), lr_end=float(lr_end), seed=int(seed))
    if out_dir is not None:
        d["out_dir"] = str(out_dir)
    d["eval_every"] = int(eval_every) if eval_every is not None else int(src.get("eval_every", 250))
    if ckpt_every is not None:
        d["ckpt_every"] = int(ckpt_every)
    return sfm_train.FitConfig.from_dict(d)
