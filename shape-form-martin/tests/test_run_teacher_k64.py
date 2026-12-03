"""Tests of the K = 64 teacher driver (scripts/run_teacher_k64.py; PLAN.md section 35, item 1).

CPU only. Every phase that would train or score is stubbed (run_m2b_lib.run_on_gpu and run_m2b_lib.start fail if they
are reached, unless a test replaces them by a stub), so no GPU job is started; the driver's outputs go to pytest's
tmp_path (the output root is moved there, which also puts sfm.paths in pristine mode: a write inside the clone would
raise); nothing is written under results/ (checked at the end of the module); the test split is never opened; no
driver main() is called with a phase list."""
import inspect
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from sfm import machine, paths, provenance, registry, train

HERE = Path(__file__).resolve().parent
MARTIN = HERE.parent
sys.path.insert(0, str(MARTIN / "scripts"))
import run_m2b_lib as lib  # noqa: E402
import run_m2b_list as D  # noqa: E402
import run_teacher_k64 as T  # noqa: E402

H200 = MARTIN / "results" / "machines" / T.MACHINE_OF_RECORD
H200_IDENTITY = {"gpu_name": "NVIDIA H200", "sm_count": 132, "max_threads_per_sm": 2048, "launch_grid": 1056,
                 "torch": "2.14.0+cu130", "cuda": "13.0", "cudnn": 92400, "python": "3.13.12", "tf32_matmul": False,
                 "tf32_cudnn": False}
H200_STREAM = f"g1056-s12345-b128-iid-val731a1997@{T.MACHINE_OF_RECORD}"
TRAINING_FIELDS = ("steps", "lr", "lr_end", "batch", "k_train", "fold", "smooth", "weight_decay", "ema_decay",
                   "eval_every", "selection", "train_fraction", "data_free")
START_FILES = ([paths.REPO_RESULTS / "m2b_mlp" / f"s2_seed{k}" / "model.pt" for k in (11, 12)]
               + [H200 / "runs" / "m2b_mlp" / f"s2_seed{k}" / "model.pt" for k in (13, 14, 15)])


def _sha(p):
    return provenance.sha256_file(p) if Path(p).exists() else None


def _names(d: Path):
    return sorted(p.name for p in d.iterdir()) if d.is_dir() else None    # names only, no content is read


@pytest.fixture(scope="module", autouse=True)
def campaign_files_unchanged():
    files = [paths.REPO_RESULTS / "registry.jsonl", paths.REPO_RESULTS / "test_access.log", H200 / "registry.jsonl",
             T.PIN_FILE, D.PIN_FILE]
    dirs = [paths.REPO_RESULTS, H200 / "runs", paths.REPO_RESULTS / T.STAGE, H200 / "runs" / T.STAGE,
            paths.REPO_RESULTS / "machines"]
    before = ({str(f): _sha(f) for f in files}, [_names(d) for d in dirs])
    yield
    assert ({str(f): _sha(f) for f in files}, [_names(d) for d in dirs]) == before


@pytest.fixture(autouse=True)
def real_mode_and_no_gpu(monkeypatch):
    """Every test starts in the real mode with run_m2b_list's context untouched, and cannot reach the GPU."""
    monkeypatch.setattr(T.CTX, "smoke", False)
    monkeypatch.setattr(T.CTX, "batch", {})
    monkeypatch.setattr(D.CTX, "stage", D.REAL_STAGE)
    monkeypatch.setattr(D.CTX, "smoke", False)
    monkeypatch.delenv(T.SMOKE_ENV, raising=False)

    def no_gpu(*a, **k):
        raise AssertionError("a test reached run_m2b_lib.run_on_gpu / start")
    monkeypatch.setattr(lib, "run_on_gpu", no_gpu)
    monkeypatch.setattr(lib, "start", no_gpu)
    yield


def _isolate(monkeypatch, tmp_path, stream="S"):
    """The driver's outputs (and the machine's registry) under tmp_path; the live stream id fixed (no cache read)."""
    root = tmp_path / "out"
    out = root / "shape-form-martin" / "results"
    monkeypatch.setattr(paths, "OUT_ROOT", root)                     # pristine mode: writes inside the clone raise
    monkeypatch.setattr(paths, "OUT_RESULTS", out)
    monkeypatch.setattr(lib, "MACHINE_DIR", out / "machines" / lib.MACHINE.id)
    monkeypatch.setattr(lib, "OUT", out / "machines" / lib.MACHINE.id / "runs" / "m2b_mlp")
    monkeypatch.setattr(lib, "live_stream_id", lambda: stream)
    return out


def _fail(what):
    def f(*a, **k):
        raise AssertionError(f"{what} was called")
    return f


# ---- the specification: B2b's registered recipe with only the start changed ----------------------------------------
def test_teacher_specs_equal_b2b_except_the_documented_fields(capsys):
    base, base1 = D.spec_map()["B2b_s0"], D.spec_map()["B2b_s1"]
    bx = D.x2_spec(base)
    assert set(T.spec_diff(base, base1)) == {"name", "seed", "comparator", "replicate_of"}   # B2b is one recipe
    lines = []
    for k in T.MEMBER_SEEDS:
        t, tx = T.teacher_spec(k), T.teacher_x2_spec(k)
        d, dx = T.spec_diff(base, t), T.spec_diff(bx, tx)
        assert tuple(f for f in asdict(base) if f in d) == T.SPEC_FIELDS_CHANGED
        assert tuple(f for f in asdict(bx) if f in dx) == T.X2_FIELDS_CHANGED
        assert all(getattr(t, f) == getattr(base, f) and getattr(tx, f) == getattr(bx, f) for f in TRAINING_FIELDS)
        assert (t.k_train, t.steps, tx.steps, t.fold, t.selection) == (64, 6000, 12000, "iid", "last")
        assert (t.name, tx.name, t.rung, t.cls, tx.cls, t.factory, t.kwargs, t.seed, t.comparator, tx.comparator,
                t.ema_row, tx.ema_row, t.replicate_of) == (
            f"T64_seed{k}", f"T64_seed{k}_x2", "T64", "teacher_only", "teacher_only", "from_run",
            {"run": f"<s2_seed{k}>"}, k, None, None, False, False, None)
        assert t.notes.startswith(T.TEACHER_TAG) and tx.notes.startswith(T.TEACHER_TAG)
        # the fit configuration is run_m2b_list.fit_config's: only the name, the seed and the run directory differ
        c, cb = asdict(T.fit_config(t)), asdict(D.fit_config(base))
        cx, cbx = asdict(T.fit_config(tx)), asdict(D.fit_config(bx))
        assert {f for f in c if c[f] != cb[f]} == {f for f in cx if cx[f] != cbx[f]} == {"name", "seed", "out_dir"}
        assert c["out_dir"].endswith(f"runs/{T.STAGE}/T64_seed{k}") and (c["k_train"], c["k_val"]) == (64, 64)
        lines += [f"{t.name} vs {base.name}: {f}: {a!r} -> {b!r}" for f, (a, b) in d.items()]
        lines += [f"{tx.name} vs {bx.name}: {f}: {a!r} -> {b!r}" for f, (a, b) in dx.items()]
        lines += [f"fit_config({t.name}) vs fit_config({base.name}): {f}: {cb[f]!r} -> {c[f]!r}"
                  for f in ("name", "seed")]
    with capsys.disabled():                                            # the diff, printed whatever the capture mode
        print("\nspec diff (every other field of run_m2b_list.Spec / sfm.train.FitConfig is equal):\n"
              + "\n".join(lines))


def test_pin_files_current_and_enforced(monkeypatch, tmp_path):
    T.check_pins()                                                     # the committed pin files are up to date
    pinned = json.loads(T.PIN_FILE.read_text())
    assert pinned["recipes"] == {n: s.recipe_hash() for n, s in T.specs().items()}
    assert pinned["x2_recipes"] == {n: s.recipe_hash() for n, s in T.x2_specs().items()}
    assert (pinned["stage"], pinned["class"], pinned["base"]["recipe"]) == ("m3_teacher", "teacher_only", "B2b_s0")
    rows = registry.read_registry(H200 / "registry.jsonl")             # the tracked records of the machine of record
    for n, v in pinned["starts"].items():
        r = [x for x in rows if x["stage"] == "m2b_mlp" and x["name"] == n][-1]
        assert v["sha256"] == r["checkpoint_sha256"] and v["kind"] == ("repo" if n in lib.LAPTOP_TRAINED else "out")
    f = tmp_path / "pins.json"
    monkeypatch.setattr(T, "PIN_FILE", f)
    for bad in (dict(pinned, recipes={**pinned["recipes"], "T64_seed13": "0" * 16}),
                dict(pinned, x2_recipes={**pinned["x2_recipes"], "T64_seed15_x2": "0" * 16}),
                dict(pinned, starts={k: v for k, v in pinned["starts"].items() if k != "s2_seed15"}),
                dict(pinned, **{"class": "primary"})):
        f.write_text(json.dumps(bad))
        with pytest.raises(T.HardStop) as e:
            T.check_pins()
        assert e.value.check == "recipe pin"
    monkeypatch.setattr(T, "PIN_FILE", tmp_path / "missing.json")
    with pytest.raises(T.HardStop):
        T.check_pins()
    tb = D.pinned()                                                    # B2b's own pin changed: no teacher spec at all
    monkeypatch.setattr(D, "pinned", lambda: {**tb, "recipes": {**tb["recipes"], "B2b_s0": "0" * 16}})
    with pytest.raises(T.HardStop) as e:
        T.base_spec()
    assert e.value.check == "recipe pin"


# ---- the starts --------------------------------------------------------------------------------------------------------
def test_a_wrong_start_hash_is_refused_before_anything_is_loaded(monkeypatch, tmp_path):
    out = _isolate(monkeypatch, tmp_path)
    repo = tmp_path / "repo_results"
    f = repo / "m2b_mlp" / "s2_seed11" / "model.pt"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"not a checkpoint: unpickling it would fail loudly")
    monkeypatch.setattr(paths, "REPO_RESULTS", repo)
    good = provenance.sha256_file(f)
    pins = {f"s2_seed{k}": {"sha256": "0" * 64, "kind": "repo"} for k in T.MEMBER_SEEDS}
    monkeypatch.setattr(T, "pinned_starts", lambda: pins)
    monkeypatch.setattr(torch, "load", _fail("torch.load of a start"))
    monkeypatch.setattr(T.models, "build", _fail("models.build"))
    s = T.teacher_spec(11)
    with pytest.raises(T.HardStop) as e:                               # (1) not the pinned file
        T.verify_start(s, "repo:m2b_mlp/s2_seed11")
    assert e.value.check == "reference" and "the pinned start is 000000" in str(e.value) and "nothing loaded" in str(e.value)
    pins["s2_seed11"] = {"sha256": good, "kind": "repo"}
    g = out / "machines" / "x" / "runs" / "m2b_mlp" / "s2_seed11" / "model.pt"
    g.parent.mkdir(parents=True)
    g.write_bytes(f.read_bytes())
    with pytest.raises(T.HardStop) as e:                               # (1') the right bytes in the wrong place
        T.verify_start(s, "out:machines/x/runs/m2b_mlp/s2_seed11")
    assert "(out), the pinned start" in str(e.value)
    monkeypatch.setattr(registry, "registered_row", lambda *a, **k: None)
    with pytest.raises(T.HardStop) as e:                               # (2) pinned, but no live row of this file
        T.verify_start(s, "repo:m2b_mlp/s2_seed11")
    assert "matches no row on the live stream" in str(e.value)
    monkeypatch.setenv(T.SMOKE_ENV, "1")                              # smoke: (1) is recorded, (2) still stops
    T.configure(True)
    pins["s2_seed11"] = {"sha256": "1" * 64, "kind": "repo"}
    with pytest.raises(T.HardStop) as e:
        T.verify_start(s, "repo:m2b_mlp/s2_seed11")
    assert "matches no row on the live stream" in str(e.value)


def test_built_weights_must_be_the_verified_start():
    m = torch.nn.Linear(2, 2)
    T.check_built(m, {"start": "s2_seed11", "weights_sha256": provenance.weights_sha256(m.state_dict())})
    with pytest.raises(T.HardStop):
        T.check_built(m, {"start": "s2_seed11", "weights_sha256": "0" * 64})


@pytest.mark.skipif(not all(p.exists() for p in START_FILES),
                    reason="the start files are git-ignored: present on the laptop, not in the test copy")
def test_starts_located_and_verified_on_the_h200_records(monkeypatch):
    """Read-only, CPU: with the machine of record's identity patched in and its returned directory as output root, the
    five starts resolve as the Track B code resolves them and verify against the real H200 rows."""
    real = machine.machine_tag

    def live(deterministic=True, draw="native", device=0):
        return real(deterministic=deterministic, draw=draw, device=device).with_(**H200_IDENTITY)
    monkeypatch.setattr(machine, "machine_tag", live)
    assert live().id == T.MACHINE_OF_RECORD
    monkeypatch.setattr(paths, "OUT_RESULTS", paths.REPO_RESULTS)
    monkeypatch.setattr(lib, "MACHINE", live())
    monkeypatch.setattr(lib, "MACHINE_DIR", H200)
    monkeypatch.setattr(lib, "OUT", H200 / "runs" / "m2b_mlp")
    monkeypatch.setattr(lib, "live_stream_id", lambda: H200_STREAM)
    monkeypatch.setattr(T.models, "build", _fail("models.build"))
    rows = registry.read_registry(H200 / "registry.jsonl")
    for k in T.MEMBER_SEEDS:
        s = T.teacher_spec(k)
        ref = T.resolve_start(s)
        assert ref == (f"repo:m2b_mlp/s2_seed{k}" if k in (11, 12)
                       else f"out:machines/{T.MACHINE_OF_RECORD}/runs/m2b_mlp/s2_seed{k}")
        rec = T.verify_start(s, ref)
        r = [x for x in rows if x["stage"] == "m2b_mlp" and x["name"] == f"s2_seed{k}"][-1]
        assert rec["pinned_match"] and rec["file_sha256"] == r["checkpoint_sha256"]
        assert (rec["row_timestamp"], rec["weights_sha256"], rec["kind"]) == (r["timestamp"], r["weights_sha256"],
                                                                              "repo" if k in (11, 12) else "out")
    assert T.pin_content() == json.loads(T.PIN_FILE.read_text())      # the pins are reproduced from the records


# ---- phases: nothing runs, nothing trains, without being named -----------------------------------------------------
def test_no_phase_runs_or_trains_without_being_named(monkeypatch, capsys):
    assert T.DEFAULT_PHASES == () and T.phase_plan([]) == [] and T.TRAINING_PHASES == ("fit", "converge")
    assert T.phase_plan(["report", "verify"]) == ["verify", "report"]
    with pytest.raises(SystemExit):
        T.phase_plan(["all"])
    # only "fit" and "converge" reach a fit; the other phases, --list and --pin never call run_one or train.fit
    for fn in (T.phase_verify, T.phase_ensemble, T.phase_report, T.collect, T.print_list, T.write_pins, T.check_mode):
        src = inspect.getsource(fn)
        assert "run_one(" not in src and "train.fit(" not in src, fn.__name__
    assert "run_one(" in inspect.getsource(T.phase_fit) and "run_one(" in inspect.getsource(T.phase_converge)
    assert "train.fit(" in inspect.getsource(T.run_one)
    called = []
    monkeypatch.setattr(T, "PHASES", {p: (lambda p=p: called.append(p)) for p in T.PHASE_ORDER})
    for name, obj, attr in (("run_one", T, "run_one"), ("train.fit", train, "fit"),
                            ("registry.evaluate", registry, "evaluate")):
        monkeypatch.setattr(obj, attr, _fail(name))
    assert T._main([]) == 2 and called == []                           # no phase named: nothing (lib.start fails)
    assert "nothing is run (there is no default)" in capsys.readouterr().out
    monkeypatch.setattr(T, "print_list", lambda: called.append("--list"))
    assert T._main(["--list"]) == 0 and called == ["--list"]
    monkeypatch.setattr(D, "check_guard_log", lambda: None)
    T.run_plan(T.phase_plan(["report"]))
    T.run_plan(T.phase_plan(["report", "ensemble", "verify"]))
    assert called == ["--list", "report", "verify", "ensemble", "report"]


def test_list_shows_the_specs_and_trains_nothing(monkeypatch, tmp_path, capsys):
    _isolate(monkeypatch, tmp_path)
    monkeypatch.setattr(train, "fit", _fail("train.fit"))
    T.print_list()
    out = capsys.readouterr().out
    for k in T.MEMBER_SEEDS:
        assert f"T64_seed{k} " in out and f"T64_seed{k}_x2" in out
    assert "class teacher_only, stage m3_teacher" in out and "pending" in out
    lines = {ln.split()[0]: ln for ln in out.splitlines() if ln.startswith("T64_")}
    if (paths.REPO_RESULTS / "m2b_mlp" / "s2_seed11" / "model.pt").exists():
        assert "repo:m2b_mlp/s2_seed11" in lines["T64_seed11"]
    assert "NOT ON THIS MACHINE" in lines["T64_seed13"]              # no H200 run in this (tmp) machine directory


# ---- stage isolation -------------------------------------------------------------------------------------------------
def test_the_new_stage_is_accepted_unchanged_and_invisible_to_track_b(monkeypatch, tmp_path):
    out = _isolate(monkeypatch, tmp_path)
    assert registry._check_name(T.STAGE, "stage") == T.STAGE           # the registry takes the stage as data
    pts = provenance.points_tag(grid=1056, K=64, split_fingerprint="val731a1997x")
    assert provenance.run_scores_dir(out, T.STAGE, "T64_seed11", "m", pts) == \
        out / "machines" / "m" / "runs" / "m3_teacher" / "T64_seed11" / "scores" / provenance.points_id(pts)
    assert "stage" not in inspect.signature(provenance.paired_delta).parameters
    reg = registry.RegistryEnv().registry_path
    assert str(reg).startswith(str(tmp_path))
    rows = [{"name": n, "stage": st, "schema": 2, "stream": {"stream_id": "S", "machine_id": lib.MACHINE.id},
             "checkpoint_sha256": "c", "val_mean": 18.0, "extra": {"cls": cls}}
            for n, st, cls in (("T64_seed11", T.STAGE, T.CLS), ("B2b_s0", T.STAGE, T.CLS), ("E5_s2", T.STAGE, T.CLS),
                               ("s2_seed11", "m2b_mlp", None))]           # the last one: a Track B control row
    reg.parent.mkdir(parents=True)
    reg.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert registry.registered_row(T.STAGE, "B2b_s0", stream_id="S")["extra"]["cls"] == T.CLS
    assert D.row("B2b_s0") is None and D.row("T64_seed11") is None and D.row("E5_s2") is None
    assert D.row("s2_seed11")["name"] == "s2_seed11"                   # Track B still sees its own stage
    import run_m2b_ensembles as ENS
    import run_m2b_list_report as R
    import run_m2b_report as RB
    assert R.tagged("B2b_s0") is None and not any(n.startswith("T64") for n in R.all_specs())
    assert set(ENS._live_rows()) == {"s2_seed11"}
    assert 'if r["stage"] == lib.STAGE' in inspect.getsource(RB.main)   # the batch-1 report filters the same way


# ---- the convergence rule of B2b -----------------------------------------------------------------------------------
def test_convergence_rule_reproduces_the_track_b_decisions_on_the_h200_records():
    dec = json.loads((H200 / "runs" / "m2b_mlp" / "list_decisions.json").read_text())["convergence"]
    win = json.loads((H200 / "runs" / "m2b_mlp" / "list_results.json").read_text())["convergence_window"]
    assert {"B2b_s0", "B2b_s1"} <= set(dec)
    for n, want in dec.items():
        h = json.loads((H200 / "runs" / "m2b_mlp" / n / "done.json").read_text())["history"]
        c = T.convergence(h, n)
        assert (c["available"], c["move"], c["window_steps"], c["converged"]) == (
            True, want["move"], want["window_steps"], want["converged"]), n
        assert c["range_in_window"] == win[n], n
    z = lambda *sv: [{"step": s, "val": v} for s, v in sv]  # noqa: E731
    assert not T.convergence(z((5000, 0.0), (6000, D.CONVERGED_MOVE)), "T64_seed12")["converged"]   # boundary: rerun
    assert T.convergence(z((5000, 0.0), (6000, 0.4e-4)), "T64_seed12")["converged"]
    assert not T.convergence(z((5250, 0.0), (6000, 0.0)), "T64_seed12")["available"]
    assert not T.convergence(z((5000, None), (6000, 0.0)), "T64_seed12")["converged"]   # a missing value: rerun
    sm = z((15, 0.0), (30, 0.0), (45, 0.0), (60, 0.0))
    c = T.convergence(sm, "T64_seed12", smoke=True)
    assert c["converged"] and c["window_steps"] == 15
    c = T.convergence(sm, T.SMOKE_FORCED_RERUN, smoke=True)
    assert not c["converged"] and c["forced_in_the_smoke_mode"]
    assert not T.convergence(sm, T.SMOKE_FORCED_RERUN)["available"]


def _marker(monkeypatch, name, spec, history, smoke=False):
    d = T.run_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    (d / "done.json").write_text(json.dumps({"name": name, "stage": T.STAGE, "cls": T.CLS, "smoke": smoke,
                                             "recipe_hash": spec.recipe_hash(), "history": history,
                                             "machine_tag": {"id": lib.MACHINE.id}, "checkpoint_sha256": "c"}))


def test_members_of_record_take_the_rerun_where_the_rule_asks_for_it(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    flat = [{"step": 5000, "val": 18.1}, {"step": 6000, "val": 18.1}]
    moved = [{"step": 5000, "val": 18.1}, {"step": 6000, "val": 18.1 + 2e-4}]
    for k, h in ((11, flat), (12, moved), (13, moved), (14, flat)):
        _marker(monkeypatch, f"T64_seed{k}", T.teacher_spec(k), h)
    _marker(monkeypatch, "T64_seed12_x2", T.teacher_x2_spec(12), flat)
    names, missing = T.members_of_record()
    assert names == ["T64_seed11", "T64_seed12_x2", "T64_seed14"]
    assert missing == {"T64_seed13_x2": "rerun required by the rule: pending", "T64_seed15": "pending"}
    rec = T.phase_ensemble()                                           # incomplete: not built, no GPU job
    assert rec["built"] is False and T.decisions()["ensemble"]["missing"] == missing


# ---- one run: divergence, registration, labels (everything below the GPU stubbed) -----------------------------------
class _FakeSet:
    def to(self, dev):
        return self


def _stub_run(monkeypatch, history, fit_meta):
    monkeypatch.setattr(T, "resolve_start", lambda s: f"repo:m2b_mlp/{T.start_of(s)}")
    monkeypatch.setattr(T, "data_cpu", lambda: ({"train": _FakeSet(), "val": _FakeSet()}, {"val": {"event_number": 0}}))
    monkeypatch.setattr(registry, "ValidationSet", lambda *a, **k: None)
    monkeypatch.setattr(T, "verify_start", lambda s, ref: {"start": T.start_of(s), "ref": ref, "file_sha256": "a" * 64,
                                                           "pinned_match": True, "kind": "repo",
                                                           "weights_sha256": "b" * 64})
    monkeypatch.setattr(T.models, "build", lambda *a, **k: torch.nn.Linear(1, 1))
    monkeypatch.setattr(T, "check_built", lambda m, st: None)
    monkeypatch.setattr(D, "check_scoring_settings", lambda cfg: None)

    class Res:
        def __init__(self, cfg):
            self.history, self.model_path = history, Path(cfg.out_dir) / "model.pt"

        def summary(self):
            return {"step": history[-1]["step"], "selection": "last"}

    def fake_fit(model, tr, va, cfg, meta=None, log=None, callback=None):
        fit_meta.update(meta=meta, cfg=cfg)
        return Res(cfg)
    monkeypatch.setattr(train, "fit", fake_fit)
    monkeypatch.setattr(lib, "run_on_gpu", lambda label, fn, **k: fn())
    monkeypatch.setattr(lib, "free_cuda", lambda: None)


def test_a_diverged_teacher_run_is_recorded_not_registered(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    fit_meta = {}
    _stub_run(monkeypatch, [{"step": 6000, "val": float("nan"), "skipped_loss": 0, "skipped_grad": 0}], fit_meta)
    monkeypatch.setattr(registry, "evaluate", _fail("registry.evaluate of a diverged run"))
    s = T.teacher_spec(12)
    out = T.run_one(s)
    assert (out["status_label"], out["cls"], out["stage"]) == ("diverged - awaiting diagnosis", T.CLS, T.STAGE)
    assert T.status(s) == "diverged - awaiting diagnosis" and (T.run_dir(s.name) / "diverged.json").exists()
    assert T.decisions()["diverged"][s.name]["criteria"] == ["last validation mean not finite"]
    monkeypatch.setattr(train, "fit", _fail("a second fit of a diverged run"))
    assert T.run_one(s)["status"] == "diverged"                         # never retrained here


def test_a_finished_run_is_registered_under_its_own_stage_with_the_label(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    fit_meta, seen = {}, {}
    _stub_run(monkeypatch, [{"step": 6000, "val": 18.11766, "val_ema": 18.1177, "skipped_loss": 0, "skipped_grad": 0}],
              fit_meta)
    monkeypatch.setattr(T, "row", lambda name, ckpt=None: None)

    def fake_evaluate(model, name, stage, val, meta=None, **k):
        seen.update(name=name, stage=stage, meta=meta)
        return {"val_mean": 18.11766, "k": 4, "checkpoint_sha256": "c", "weights_sha256": "w", "val_nll_sha256": "v",
                "timestamp": "t", "vs_mlp": {"mean": -1e-4, "se": 1e-4}}
    monkeypatch.setattr(registry, "evaluate", fake_evaluate)
    s = T.teacher_spec(14)
    done = T.run_one(s)
    assert (seen["name"], seen["stage"]) == ("T64_seed14", "m3_teacher")
    m = seen["meta"]
    assert (m["cls"], m["rung"], m["teacher_only"], m["comparator"], m["smoke"]) == (T.CLS, "T64", True, None, False)
    assert m["notes"].startswith(T.TEACHER_TAG) and "LOCK.json" in m["notes"] and "winner's-curse" in m["notes"]
    assert fit_meta["meta"]["cls"] == T.CLS and fit_meta["meta"]["model"] == {"factory": "from_run",
                                                                              "kwargs": {"run": "repo:m2b_mlp/s2_seed14"}}
    assert fit_meta["cfg"].k_train == 64 and fit_meta["cfg"].seed == 14 and fit_meta["cfg"].steps == 6000
    for f in ("done.json", "init.json"):
        rec = json.loads((T.run_dir(s.name) / f).read_text())
        assert (rec["cls"], rec["stage"], rec["smoke"], rec["recipe_hash"]) == (T.CLS, T.STAGE, False, s.recipe_hash())
    assert done["scoring_check"]["main"]["consistent"] is True
    monkeypatch.setattr(train, "fit", _fail("a second fit"))
    assert T.run_one(s)["name"] == s.name                               # idempotent: recognised by its done.json


# ---- modes, hard stops, the report -----------------------------------------------------------------------------------
def test_smoke_switch_and_markers_of_another_mode(monkeypatch):
    with pytest.raises(SystemExit):
        T.configure(True)
    monkeypatch.setenv(T.SMOKE_ENV, "1")
    T.configure(True)
    t, tx = T.teacher_spec(13), T.teacher_x2_spec(13)
    assert (T.fit_config(t).steps, T.fit_config(t).eval_every, T.fit_config(tx).steps) == (60, 15, 120)
    d = {"cls": T.CLS, "stage": T.STAGE, "smoke": False, "recipe_hash": t.recipe_hash()}
    with pytest.raises(T.HardStop):
        T.check_marker(d, t)                                           # a real marker in a smoke job
    T.check_marker({**d, "smoke": True}, t)
    T.configure(False)
    assert T.fit_config(t).steps == 6000
    for bad in ({**d, "smoke": True}, {**d, "recipe_hash": "x"}, {**d, "cls": "primary"}, {**d, "stage": "m2b_mlp"}):
        with pytest.raises(T.HardStop):
            T.check_marker(bad, t)
    monkeypatch.setattr(D.CTX, "smoke", True)                          # run_m2b_list configured elsewhere: refused
    with pytest.raises(RuntimeError):
        T.fit_config(t)


def test_hard_stop_exit_code_last_line_and_own_decisions_file(monkeypatch, tmp_path, capsys):
    _isolate(monkeypatch, tmp_path)
    monkeypatch.setattr(T, "_main", lambda argv=None: T.hard_stop("reference", "unit test: start SHA-256 differs"))
    assert T.main([]) == T.HARD_STOP_EXIT == 3
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith("HARD STOP (PLAN.md section 23, item 13) - reference: unit test") and "waiting" in last
    assert [v["kind"] for v in T.decisions()["stops"].values()] == ["hard"]
    assert not D.decisions_file().exists()                              # never Track B's list_decisions.json
    monkeypatch.setattr(T, "_main", lambda argv=None: (_ for _ in ()).throw(provenance.MixedTags("x")))
    assert T.main([]) == 3 and "scoring check failed" in capsys.readouterr().out.strip().splitlines()[-1]
    monkeypatch.setattr(T, "_main", lambda argv=None: (_ for _ in ()).throw(machine.InsufficientGPUMemory("full")))
    assert T.main([]) == T.RESOURCE_EXIT == 4


def _synthetic_res():
    def entry(k, steps, conv):
        return {"status": "done", "start": f"s2_seed{k}", "start_ref": f"repo:m2b_mlp/s2_seed{k}",
                "start_file_sha256": "a" * 64, "start_pinned_match": True, "seed": k, "steps": steps, "k_train": 64,
                "convergence": {"available": True, "move": 0.7e-4, "window_steps": 1000, "converged": conv,
                                "range_in_window": {"from_step": steps - 1000, "to_step": steps, "n_evaluations": 5,
                                                    "range": 1.1e-4}},
                "val_mean": 18.1177, "vs_mlp_std": {"mean": -4e-4, "se": 1.5e-4, "z": -2.7, "n": 14950},
                f"vs_{T.REF_RUN}": {"mean": 0.2e-4, "se": 0.8e-4, "z": 0.25, "n": 14950},
                "checkpoint_sha256": "c", "registry_timestamp": "t"}
    return {"stage": T.STAGE, "class": T.CLS, "smoke": False, "machine_id": "m", "stream_id": "S", "header": T.HEADER,
            "guardrail": T.GUARDRAIL,
            "base": {"recipe": "B2b_s0", "recipe_hash": "h", "x2_recipe": "B2b_s0_x2", "x2_recipe_hash": "h2",
                     "pin_file": "p", "teacher_pin_file": "q", "fields_changed": list(T.SPEC_FIELDS_CHANGED),
                     "x2_fields_changed": list(T.X2_FIELDS_CHANGED), "fit": "6000 steps"},
            "reference_run": {"name": T.REF_RUN, "stage": "m2b_mlp", "available": True, "val_mean": 18.1177},
            "convergence_window_steps": T.window_steps(False),
            "convergence_rule": T.CONVERGENCE_RULE.format(win=T.window_steps(False)), "seed_note": T.SEED_NOTE,
            "members": {f"T64_seed{k}": entry(k, 6000, k != 11) for k in T.MEMBER_SEEDS},
            "reruns": {"T64_seed11_x2": entry(11, 12000, True)},
            "members_of_record": ["T64_seed11_x2"] + [f"T64_seed{k}" for k in (12, 13, 14, 15)], "missing": {},
            "ensemble": {"name": T.ENSEMBLE, "members": ["T64_seed11_x2"], "k": 19205, "val_mean": 18.1170,
                         "vs_mlp_std": {"mean": -9e-4, "se": 1.2e-4, "z": -7.5, "n": 14950},
                         f"vs_{T.REF_RUN}": {"mean": -4e-4, "se": 1e-4, "z": -4, "n": 14950},
                         "checkpoint_sha256": "e", "registry_timestamp": "t"},
            "scoring_check": {"T64_seed12": {"abs_diff": 0.0, "consistent": True}}}


def test_report_header_label_and_idempotence(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    res = _synthetic_res()
    md1 = T.write_report(res)
    b1, j1 = (T.out_dir() / T.REPORT_MD).read_bytes(), json.loads((T.out_dir() / T.REPORT_JSON).read_text())
    md2 = T.write_report(res)
    b2, j2 = (T.out_dir() / T.REPORT_MD).read_bytes(), json.loads((T.out_dir() / T.REPORT_JSON).read_text())
    assert md1 == md2 and b1 == b2 and {k for k in set(j1) | set(j2) if j1.get(k) != j2.get(k)} <= {"created_utc"}
    assert T.HEADER in md1 and md1.splitlines()[0].endswith("teacher-only")
    for phrase in ("These numbers decide nothing", "teacher_only", "never enter the multiple-testing or winner's-curse",
                   "`LOCK.json`", "for information only", "| T64_seed11 |", "| T64_seed11_x2 |", "T64_ens5",
                   "move over the last 1,000 steps", "at least 1,000 steps earlier"):
        assert phrase in md1, phrase
    assert (T.window_steps(False), T.window_steps(True)) == (1000, 10)    # the Track B smoke shortening
    assert j1["class"] == T.CLS and str(tmp_path) not in md1 and "/home/" not in md1
