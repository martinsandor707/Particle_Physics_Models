"""scripts/sr_targets.py and scripts/sr_pilot.py: the paperwork around the pilot. Nothing here starts Julia or imports
PySR; the export script itself is exercised on real inputs by its dry run (STATUS.md section 17), here only its
guards and its command line."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sfm.sr import search as S
from sfm.sr import targets as TG

HERE = Path(__file__).resolve().parent
MARTIN = HERE.parent
SCRIPTS = MARTIN / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fake_export(tmp: Path, dry: bool = False, k_teacher: int = 64) -> Path:
    """A directory with the files and metadata keys of ``scripts/sr_targets.py`` (synthetic maps)."""
    from test_sr_targets import synthetic
    d = tmp / ("export_dry" if dry else f"export_k{k_teacher}")
    d.mkdir()
    t = TG.build_residual_target(**synthetic(m=6, noise=0.01, seed=3), n_per_slice=120, max_se=1.0,
                                 halves=([0, 1, 2], [3, 4, 5]), seed=1)
    TG.save_target(d / "residual.npz", t)
    null = dict(t)
    null["y"] = t["y_null"]
    TG.save_target(d / "residual_null.npz", null)
    meta = {"schema": "sfm.sr.targets_export/1", "name": d.name, "dry_run": dry, "registry_rows_written": 0,
            "machine": {"id": "test-machine"},
            "anchor": {"run": "m2a_dist/A11k_s0", "sha256": "e0" * 32, "k_train": 64},
            "teacher": {"definition": {"name": "k64_pair"}, "k_train": k_teacher,
                        "teacher_k_matches_anchor": k_teacher == 64, "members": [{"run": "m2b_mlp/B2b_s0_x2"}]},
            "residual": {"n_eff": TG.n_eff_report(t), "summary": TG.residual_summary(t)},
            "files": {n: {"sha256": _sha(d / n)} for n in ("residual.npz", "residual_null.npz")}}
    x = np.linspace(-0.55, 1.0, 20)                           # a two-output trajectory target
    TG.save_target(d / "trajectory.npz", TG.build_trajectory_target(
        x, np.column_stack([x, x ** 2]), np.full(20, 0.05), np.ones((20, 2)), ["zs", "log_w1"], x_min=-0.6))
    meta["files"]["trajectory.npz"] = {"sha256": _sha(d / "trajectory.npz")}
    (d / "targets.json").write_text(json.dumps(meta))
    (d / "DONE.json").write_text(json.dumps({"targets_json_sha256": _sha(d / "targets.json")}))
    return d


def test_pilot_spec_is_the_registered_pilot(tmp_path, capsys):
    import sr_pilot
    exp = fake_export(tmp_path)
    spec_file = tmp_path / "specs" / "pilot.toml"
    assert sr_pilot.main(["make-spec", "--targets", str(exp), "--out", str(spec_file), "--output-root",
                          str(tmp_path / "specs" / "runs")]) == 0
    printed = json.loads(capsys.readouterr().out)
    spec = S.parse_spec(S.resolve_search_config(S.load_spec_file(spec_file)))
    assert spec.step == "P_pilot" and spec.target == "residual_k64_pair" and spec.seeds == [0]
    assert spec.threads == 20 and spec.maxsize == 30 and spec.tiers == (12, 20, 30)          # PLAN 7, step P
    assert spec.budget_s == 15 * 60 and spec.chunk_s == 225.0 and spec.budget_s / spec.chunk_s == 4   # plateau: 4 chunks
    assert 15 * 60 <= spec.budget_s <= 20 * 60
    assert list(spec.loss) == ["loss_function"]                                               # the gauge loss
    assert spec.pysr["precision"] == 64 and spec.pysr["batching"] is False
    assert "ppow" in str(spec.operators) and "sin" not in str(spec.operators["unary_operators"])       # Stage 1
    assert spec.data == (exp / "residual.npz").resolve() and spec.output_root == (tmp_path / "specs" / "runs").resolve()
    text = spec_file.read_text()                               # relative paths only: a spec may be tracked
    assert str(tmp_path) not in text and 'data = "../export_k64/residual.npz"' in text and 'output_root = "runs"' in text
    f = printed["target_facts"]
    assert f["teacher"]["k_matches_anchor"] and f["anchor"]["k_train"] == 64 and f["rows"] == 480
    assert set(f["input_ranges"]) == {"zt", "rh", "x"} and f["n_eff_min"] > 1 and f["has_seed_null"]
    assert f["residual_sha256"] == _sha(exp / "residual.npz")
    with pytest.raises(SystemExit, match="never overwritten"):
        sr_pilot.main(["make-spec", "--targets", str(exp), "--out", str(spec_file)])
    null_file = tmp_path / "specs" / "pilot_null.toml"                       # control C3: same rows, y := seed-null
    sr_pilot.main(["make-spec", "--targets", str(exp), "--out", str(null_file), "--seed-null"])
    null = S.parse_spec(S.resolve_search_config(S.load_spec_file(null_file)))
    assert null.target == "residual_k64_pair_seednull" and null.data.name == "residual_null.npz"
    assert "output_root" not in null_file.read_text() and null.output_root.name == "m3_sr"   # the runner's default


def test_trajectory_smoke_spec(tmp_path, capsys):
    """PLAN 7: the pilot also runs a short multi-output smoke test on the real trajectory target."""
    import sr_pilot
    exp = fake_export(tmp_path)
    f = tmp_path / "specs" / "traj.toml"
    assert sr_pilot.main(["make-spec", "--targets", str(exp), "--out", str(f), "--trajectory"]) == 0
    printed = json.loads(capsys.readouterr().out)
    spec = S.parse_spec(S.resolve_search_config(S.load_spec_file(f)))
    assert spec.maxsize == 18 and spec.threads == 20 and spec.budget_s == 120 and spec.tiers == (6, 12, 18)
    assert list(spec.loss) == ["elementwise_loss"] and spec.data.name == "trajectory.npz"
    assert isinstance(spec.guesses, list) and len(spec.guesses) == 2 and all(len(g) == 1 for g in spec.guesses)
    assert printed["n_outputs"] == 2 and printed["outputs"] == ["zs", "log_w1"] and str(tmp_path) not in f.read_text()


def test_pilot_spec_refuses_a_dry_run_or_a_tampered_target(tmp_path):
    import sr_pilot
    dry = fake_export(tmp_path, dry=True)
    with pytest.raises(SystemExit, match="DRY-RUN export"):
        sr_pilot.main(["make-spec", "--targets", str(dry), "--out", str(tmp_path / "a.toml")])
    sr_pilot.main(["make-spec", "--targets", str(dry), "--out", str(tmp_path / "a.toml"), "--allow-dry-run-target"])
    spec = S.parse_spec(S.resolve_search_config(S.load_spec_file(tmp_path / "a.toml")))
    assert spec.step == "P_pilot_dry" and "NOT OF RECORD" in spec.raw["description"]
    exp = fake_export(tmp_path)
    z = dict(np.load(exp / "residual.npz"))
    z["y"] = z["y"] * 1.01
    np.savez(exp / "residual.npz", **z)
    with pytest.raises(SystemExit, match="SHA-256 differs"):
        sr_pilot.main(["make-spec", "--targets", str(exp), "--out", str(tmp_path / "b.toml")])


def test_scripts_never_start_julia_or_write_registry_rows():
    for name in ("sr_pilot.py", "sr_targets.py"):
        src = (SCRIPTS / name).read_text()
        assert "import pysr" not in src and "juliacall" not in src and "_pysr(" not in src
        assert "registry.evaluate" not in src and "import registry" not in src and "sfm.registry" not in \
            src.replace("``sfm.registry`` is not imported", "")
    src = (SCRIPTS / "sr_targets.py").read_text()
    assert '("train",)' in src and '"val"' not in src and "allow_test" not in src        # training split only
    assert "machine.startup(" in src and "gpu_lock(" in src and "check_free_memory(" in src
    assert "check_output_path(" in src and "AN.load_anchor(" in src


def test_front_audit_and_evidence_index(tmp_path):
    """``sr_pilot.py audit`` and ``evidence`` on a hand-made seed directory (child process, CPU): the float32 bound
    and the stripped gauge terms of every front member, the by-form verdict of the registered C2, and the index."""
    exp = fake_export(tmp_path)
    seed = tmp_path / "runs" / "P_pilot" / "residual_k64_pair" / "seed0"
    (seed / "post").mkdir(parents=True)
    front = [{"effective_complexity": 6, "complexity": 6, "loss": 1e-3, "equation": "tanh(zt + -2.0) * 0.5"},
             {"effective_complexity": 9, "complexity": 11, "loss": 8e-4,
              "equation": "(tanh(zt + -2.0) * 0.5) + (x * 3.0)"},
             {"effective_complexity": 12, "complexity": 12, "loss": 5e-4,
              "equation": "(tanh(zt + -2.0) * 0.5) + (linv(rh * 0.2) * 20.0)"}]
    post = {"chunks_completed": 4, "template": None, "outputs": [{"output": 0, "summary": {
        "n_members": 5, "n_violating": 1, "violating": [{"complexity": 7, "equation": "ppow(zt, rh)",
                                                        "violations": ["ppow exponent is not a constant"]}],
        "n_gauge_duplicates": 1, "members_with_gauge_terms": 1, "n_front_after_scan_and_dedup": 3,
        "front_after_scan_and_dedup": front, "tier_best_after_scan_and_dedup": {"12": 5e-4, "20": 5e-4, "30": 5e-4},
        "round_trip_max_diff": 4.4e-16, "round_trip_all_passed": True, "loss_max_rel_diff": 6e-15,
        "complexity_all_ok": True}}]}
    (seed / "post" / "post_chunk003.json").write_text(json.dumps(post))
    (seed / "progress.json").write_text(json.dumps({
        "chunks_completed": 4, "history": [{"torch_in_process": False}] * 4, "julia": {"nthreads": 20},
        "aborted_chunks": [{"chunk": 1, "lost_s_estimate": 70.0}], "fallback_used": False,
        "restores": [{"same_as_chunk_end": True, "restore_s": 0.1}]}))
    (seed / "spec_snapshot.json").write_text(json.dumps({"threads": 20, "operators": {"unary_operators": ["tanh"]},
                                                         "loss": {"loss_function": "..."}}))
    (seed / "events.jsonl").write_text("\n".join(json.dumps({"kind": k}) for k in
                                                 ("start", "chunk", "aborted_chunk_detected", "restored", "finish")))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    for args in (["audit", "--seed-dir", str(seed)], ["evidence", "--seed-dir", str(seed), "--targets", str(exp)]):
        r = subprocess.run([sys.executable, "-B", str(SCRIPTS / "sr_pilot.py"), *args], env=env, capture_output=True,
                           text=True, timeout=600)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    aud = json.loads((seed / "post" / "audit_chunk003.json").read_text())
    m = aud["members"]
    assert [x["passed"] for x in m] == [True, True, False] and m[0]["certified"] and m[0]["float32_safe"]
    assert 0 < m[0]["rounding_bound_float64_nat"] < 1e-12 < m[0]["rounding_bound_float32_nat"] < 1e-5
    assert m[1]["k"] == 2 and m[1]["k_as_written"] == 3 and len(m[1]["stripped_gauge_terms"]) == 1   # + x * 3.0
    assert m[2]["raw"] == "failed" or m[2]["magnitude"] == "failed"         # 20 nat: beyond both limits
    assert aud["summary"]["n_members"] == 3 and aud["summary"]["n_passed"] == 2
    c2 = aud["c2_by_form"]["2"]["verdicts"]
    assert [v["coefficients"] for v in c2] == [0.0, 10.0] and all(v["passed"] and v["certified"] for v in c2)
    assert all(v["H_upper"] <= 1.0 + 1e-9 for v in c2)                      # tanh(polynomial): bounded by form
    ev = json.loads((seed / "post" / "gate2_pilot_evidence.json").read_text())
    it = ev["items"]
    assert set(it) >= {"target_scaling", "gauge", "weights_and_n_eff", "nesting_constraints", "translator_round_trip",
                       "convergence_per_tier", "thread_use", "kill_and_resume", "c2_audit_verdict",
                       "audit_of_the_front_and_float32_bound", "finite_gradients_at_zero", "teacher_and_anchor_K"}
    assert it["kill_and_resume"]["status"] == "present" and it["nesting_constraints"]["n_violating"] == 1
    assert it["kill_and_resume"]["restores"][0]["same_as_chunk_end"] and it["thread_use"]["julia"]["nthreads"] == 20
    assert it["ppow_members_removed"]["violating"][0]["equation"] == "ppow(zt, rh)"
    assert it["translator_round_trip"]["max_abs_diff"] == 4.4e-16 and it["teacher_and_anchor_K"]["anchor"]["k_train"] == 64
    assert len(it["weights_and_n_eff"]["n_eff"]) == 4 and ev["missing"] == []
