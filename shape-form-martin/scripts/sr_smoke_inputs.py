"""Stand-in inputs for an END-TO-END SMOKE TEST of ``scripts/sr_targets.py`` where the anchor of record is absent
(the test copy on the machine of record holds no run of record). NOTHING THIS WRITES IS A RESULT.

    SFM_SR_SMOKE=1 <launcher> .venv/bin/python -B shape-form-martin/scripts/sr_smoke_inputs.py

It refuses to run without ``SFM_SR_SMOKE=1`` in the environment, so that it is never started by accident in the
clone of record.

It writes, under ``<out>/shape-form-martin/results/machines/<machine id>/runs/m3_smoke_inputs/``:
    standin_anchor/model.pt   an UNTRAINED component model with the anchor's structure class (exact cell integration,
                              regulariser-free halos, far halo; no detector-frame halo) carrying the legacy
                              coefficients, in the checkpoint layout of ``sfm.train`` with a fit configuration that
                              says k_train = 64 - so that the export takes the same code path and does the same
                              amount of work as for the frozen Track A finalist
    teacher.json              a teacher definition made of networks that the transfer package ships with the clone
                              (two K = 16 fine-tunes as members, three stage-1 networks as noise ensemble)
and prints the SHA-256 of the stand-in and the export command. It refuses to write into the repository's results
(the output root must lie outside the clone) and uses a stage name that no table reads. No training, no data, no
registry row.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from sfm import machine, models, paths, provenance, train  # noqa: E402
from sfm.models import dist_factory  # noqa: E402,F401  (registers the "component" factory)

STAGE = "m3_smoke_inputs"
KWARGS = {"variant": "survival_exact", "far": True, "det_halo": False}
TEACHER = {"name": "smoke_standin", "members": ["repo:m2b_mlp/s2_seed11", "repo:m2b_mlp/s2_seed12"], "k_train": 16,
           "noise": ["repo:m2b_mlp/s1_seed13", "repo:m2b_mlp/s1_seed14", "repo:m2b_mlp/s1_seed15"], "m_eff": 1.0,
           "doc": "SMOKE TEST ONLY: networks shipped with the clone stand in for the teacher and the noise ensemble"}


def main() -> int:
    import os
    if os.environ.get("SFM_SR_SMOKE") != "1":
        raise SystemExit("sr_smoke_inputs writes stand-in inputs for a smoke test: set SFM_SR_SMOKE=1 (test copy only)")
    tag = machine.startup("sr_smoke_inputs")
    if not paths.pristine_mode():
        raise SystemExit("smoke inputs are written under an output root outside the clone only")
    out = Path(machine.machine_dir_live()) / "runs" / STAGE
    adir = out / "standin_anchor"
    paths.check_output_path(adir)
    if (adir / "model.pt").exists():
        raise SystemExit(f"{paths.portable(adir)} exists already")
    adir.mkdir(parents=True, exist_ok=True)
    dev = train.C.DEVICE
    model = models.build("component", models.BuildContext(device=dev, skip_init=True, log=lambda *a, **k: None),
                         **KWARGS)
    cfg = train.FitConfig(steps=1, lr=0.003, lr_end=0.0002, batch=256, k_train=64, k_val=64, name="standin_anchor")
    with torch.inference_mode():
        mass = float(model(torch.log(torch.tensor([1.0, 10.0], device=dev))).exp().sum((1, 2)).max())
    train.atomic_save({"state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                       "config": cfg.result_dict(), "history": [], "summary": {"smoke": True},
                       "meta": {"model": {"factory": "component", "kwargs": KWARGS}, "smoke": True,
                                "note": "UNTRAINED stand-in for a smoke test of scripts/sr_targets.py"},
                       "machine_tag": tag.to_dict()}, adir / "model.pt")
    train.atomic_write_json(TEACHER, out / "teacher.json")
    sha = provenance.sha256_file(adir / "model.pt")
    rel = (out / "teacher.json").resolve().relative_to(paths.OUT_ROOT.resolve()).as_posix()
    print(json.dumps({"written": paths.portable(adir / "model.pt"), "sha256": sha, "n_params": int(model.n_params()),
                      "total_mass": mass, "teacher": paths.portable(out / "teacher.json"),
                      "export_arguments": ["--anchor-run", f"{STAGE}/standin_anchor", "--anchor-sha256", sha,
                                           "--teacher", f"@out:{rel}", "--no-replica"]}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
