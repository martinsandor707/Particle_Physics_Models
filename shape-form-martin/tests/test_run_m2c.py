"""Tests of the M2C driver and report (scripts/run_m2c.py, scripts/run_m2c_report.py; PREREG 10.3).

No test can start a phase, a GPU job, a fit, a registration or a write under results/: an autouse fixture makes
start-up (run_m2b_lib.start, sfm.machine.startup), GPU jobs (run_m2b_lib.run_on_gpu), sfm.train.fit and
sfm.registry.evaluate_conditioned fail the test at once, and the campaign's tracked registry / test-access log must be
unchanged after the module. A test that needs one of them replaces it itself. CPU only, synthetic data.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import common as C
from sfm import conditioned as cond
from sfm import machine, paths, provenance, registry, stats, train

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_m2b_lib as lib  # noqa: E402
import run_m2c as D  # noqa: E402
import run_m2c_report as R  # noqa: E402

pytestmark = pytest.mark.skipif(torch.device(C.DEVICE).type != "cpu",
                                reason="CPU tests: run with CUDA_VISIBLE_DEVICES=''")


def _sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


@pytest.fixture(scope="module", autouse=True)
def campaign_files_unchanged():
    files = [paths.REPO_RESULTS / "registry.jsonl", paths.REPO_RESULTS / "test_access.log"]
    before = {f: _sha(f) for f in files}
    yield
    assert {f: _sha(f) for f in files} == before


@pytest.fixture(autouse=True)
def _no_phase_no_gpu_job_no_output(monkeypatch):
    """No unit test may start a phase (start-up), a GPU job, a fit or a registration: each fails the test at once."""
    monkeypatch.setattr(lib, "start", lambda what: pytest.fail(f"a unit test reached run_m2b_lib.start({what!r})"))
    monkeypatch.setattr(lib, "run_on_gpu", lambda label, fn, *a, **k: pytest.fail(f"a unit test reached a GPU job "
                                                                                     f"({label!r})"))
    monkeypatch.setattr(machine, "startup", lambda *a, **k: pytest.fail("a unit test reached sfm.machine.startup"))
    monkeypatch.setattr(train, "fit", lambda *a, **k: pytest.fail("a unit test reached sfm.train.fit"))
    monkeypatch.setattr(registry, "evaluate_conditioned",
                        lambda *a, **k: pytest.fail("a unit test reached registry.evaluate_conditioned"))
    real_check = paths.check_output_path

    def no_results_write(p):                     # every writer of the campaign calls paths.check_output_path first
        if paths._inside(Path(p), paths.REPO_RESULTS) or paths._inside(Path(p), paths.OUT_RESULTS):
            pytest.fail(f"a unit test tried to write under results/: {p}")
        return real_check(p)
    monkeypatch.setattr(paths, "check_output_path", no_results_write)
    D.configure(False)
    yield
    D.configure(False)


# ----------------------------------------------------------------------------------------------------------------------
# the run list against PREREG 2.4
# ----------------------------------------------------------------------------------------------------------------------
def test_zero_training_rows_match_prereg_2_4():
    zs = D.zspec_map()
    assert len(zs) == 44
    theta = {n for n, s in zs.items() if s.track == "theta"}
    geom = {n for n, s in zs.items() if s.track == "geom"}
    assert theta == {"T0_N_c0", "T0_N_c1", "T0_F_c0", "T0_F_c1", "T1d_N_c0", "T1d_N_c1", "T1d_F_c0", "T1d_F_c1",
                     "T1n_N_c0", "T0h64_N_c0", "T0h256_N_c0", "Tx_N_c0", "NC1_N_c0", "NC1_F_c0", "NC2_N_c0",
                     "NC2_F_c0", "T0_N16_c0", "T0_N16_c1", "T0_F16_c0", "T0_F16_c1", "T0h64_mlp", "T0h64_formula"}
    assert geom == {"G_N_c0", "G_N_c1", "G_F_c0", "G_F_c1", "Gn_N_c0", "Gn_F_c0", "Gz_N_c0", "Gz_F_c0", "Gk_N_c0",
                    "Gk_F_c0", "Gb_N_c0", "Gb_F_c0", "GNC1_N_c0", "GNC1_F_c0", "GNC2_N_c0", "GNC2_F_c0", "G_N16_c0",
                    "G_N16_c1", "G_F16_c0", "G_F16_c1", "G_mlp", "G_formula"}
    assert {n for n, s in zs.items() if s.cls == "P"} == {"T0_N_c0", "T0_N_c1", "T0_F_c0", "T0_F_c1", "G_N_c0",
                                                          "G_N_c1", "G_F_c0", "G_F_c1"}
    assert all(s.inputs == "p,theta" for n, s in zs.items() if n in theta)
    assert zs["G_N_c0"].inputs == "p,theta,phi,origin" and zs["Gb_F_c0"].inputs == "p,theta,phi,origin"
    assert zs["Gz_N_c0"].inputs == "p,theta,phi,zb" and zs["Gk_N_c0"].inputs == "p,theta,phi"
    assert zs["Tx_N_c0"].cls == "C+" and zs["Tx_N_c0"].comparators == ("T0_N_c0",)
    assert zs["NC1_F_c0"].comparators == ("base", "T0_F_c0") and zs["GNC2_N_c0"].comparators == ("base", "G_N_c0")
    assert zs["T0h64_N_c0"].comparators == ("T0_N_c0",) and zs["T0_N16_c1"].base == "N16_1"
    assert not zs["T1n_N_c0"].full and zs["T1d_N_c0"].full and zs["G_N_c0"].full and not zs["G_mlp"].full
    for s in zs.values():
        assert s.inputs in registry.CONDITIONED_STAGES[D.REAL_STAGES[s.track]]


def test_fits_match_prereg_2_2_and_2_4():
    fs = {s.name: s for s in D.fit_specs()}
    assert list(fs) == ["T2_s0", "T2c_s0", "T2_s1", "T2c_s1", "T3_s0", "T3c_s0"]          # Theta2 before Theta3
    assert (fs["T2_s1"].mask, fs["T2c_s1"].mask, fs["T2_s1"].chain, fs["T2_s1"].seed) == (1, 0, 1, 1)
    assert fs["T2_s0"].start == "T0_N_c0" and fs["T2c_s1"].start == "T0_N_c1" and fs["T3c_s0"].start == "T0_N_c0"
    assert fs["T2_s0"].comparator == "T2c_s0" and fs["T3_s0"].comparator == "T3c_s0"
    assert (fs["T3_s0"].kind, fs["T3_s0"].cls) == ("theta3", "D")
    for s in fs.values():
        assert {k: getattr(s, k) for k in D.T_THETA} == D.T_THETA                              # T_Theta, K = 64
    x = D.x2_spec(fs["T2_s0"])
    assert (x.name, x.steps, x.comparator, x.rerun_of) == ("T2_s0_x2", 12000, "T2c_s0_x2", "T2_s0")
    assert D.x2_spec(fs["T2c_s1"]).comparator == "T0_N_c1"
    assert set(D.fspec_map()) == set(fs) | {"T2_s0_x2", "T2c_s0_x2", "T2_s1_x2", "T2c_s1_x2"}


def test_fit_config_real_and_smoke(monkeypatch):
    s = D.fspec_map()["T2_s0"]
    c = D.fit_config(s)
    assert (c.steps, c.k_train, c.batch, c.lr, c.lr_end, c.eval_every, c.selection, c.ema_decay, c.deterministic,
            c.fold_rng, c.clip, c.k_val, c.val_seed, c.val_batch) == (6000, 64, 256, 1e-3, 1e-4, 250, "last", 0.999,
                                                                     True, "dedicated", 5.0, 64, 12345, 128)
    monkeypatch.setenv(D.SMOKE_ENV, "1")
    D.configure(True)
    c = D.fit_config(s)
    assert (c.steps, c.eval_every) == (D.SMOKE_STEPS, D.SMOKE_EVAL)
    assert D.fit_config(D.fspec_map()["T2_s0_x2"]).steps == 2 * D.SMOKE_STEPS
    assert D.stage("theta") == "m2c_theta_smoke" and D.stage("geom") == "m2c_geom_smoke"


def test_smoke_refused_without_its_environment_variable(monkeypatch):
    monkeypatch.delenv(D.SMOKE_ENV, raising=False)
    with pytest.raises(SystemExit):
        D.configure(True)


def test_pins_match_the_committed_file_and_a_changed_recipe_is_a_hard_stop(monkeypatch):
    p = D.check_pins()
    assert p["zero"] == D.pins_dict()["zero"] and p["fits"] == D.pins_dict()["fits"]
    assert p["inputs"]["origin_file_sha256"] == "a82a31186d5e3964245e8ccb8b7685175f743e1a62f87c5be167ee8fe0b4220a"
    monkeypatch.setitem(D.T_THETA, "steps", 6001)
    monkeypatch.setattr(D, "CONSTANTS", {**D.CONSTANTS, "t_theta": dict(D.T_THETA)})
    with pytest.raises(D.HardStop):
        D.check_pins()


def test_frozen_objects_file_carries_the_hashes_of_prereg_1_2():
    cfg = D.frozen_config()
    rn = D.role_names(cfg)
    assert rn["N0"] == ("m2b_mlp", "B2b_s0_x2") and rn["N1"] == ("m2b_mlp", "B2b_s1")
    assert rn["F0"] == ("m2a_dist", "A11k_s0") and rn["F1"] == ("m2a_dist", "A11k_s1")
    assert rn["N16_0"][1] == "B2a_s0_x2" and rn["F16_1"][1] == "A11_s1"
    o = cfg["objects"]
    prereg = {"B2b_s0_x2": ("4402f2e9414011b34f04ad4ea851f462b2751a2f4d30d9d2ba017d50f6a0bb45",
                            "10710fc24d8387e51420e23991dc305a3317488dfe35e0a64a70b3289d2c43f1",
                            "7f669370c81549f45b5bf40c3173bfc08db654a760975c88468870374702eca5"),
              "B2b_s1": ("9c1ae898c9fd888b25acb76c67f51282804ab183e2087428089602efa45b884a",
                         "d62d3edfbb6b9ef1cc07a205b2ee1766546f1530b7f7c01cd845712c52be05d7",
                         "ff75ea448d540db6371f9987c709afccf27ac2968c24e40cc98633fb2a18fd46"),
              "A11k_s0": ("e0b97597155ae6d0cb93097cd8bcf4a270cf56007919fb2d968c9f03ebb6db65",
                          "ffbedfaea1b5feada38068eb35376a60041ec31d0d875fc852d90bfaf69063a8",
                          "57c3dd0ce1b86462d04cc37269a564a3cb78fa179abda343464becfaa99fc607"),
              "A11k_s1": ("0d2284360db1727af61b30ce4eae20fa373995aa507593c575166afcbeb16c50",
                          "09229c8ea7c0bfe027fd219f4bb1e68cc8fba0514f537a3ffee20c84ad306c49",
                          "44158e42809959b1183fce72dbc153d7c58b9d8140af980acf81ff6bb5749dea")}
    for n, (ck, w, v) in prereg.items():
        assert (o[n]["checkpoint_sha256"], o[n]["weights_sha256"], o[n]["val_nll_sha256"]) == (ck, w, v)
    assert o["B2b_s0_x2"]["k"] == 3841 and o["A11k_s0"]["k"] == 104
    assert cfg["closed_form_finalist"]["named_parameter"].startswith("closed_form_finalist")
    # the twins and the K = 64 objects as in the machine of record's tracked registry (copied back)
    reg = paths.REPO_RESULTS / "machines" / cfg["machine_id"] / "registry.jsonl"
    if reg.exists():
        rows = [json.loads(x) for x in reg.read_text().splitlines() if x.strip()]
        for n, e in o.items():
            r = [x for x in rows if x["name"] == n and x["stage"] == e["stage"] and x.get("guards")][-1]
            assert r["checkpoint_sha256"] == e["checkpoint_sha256"] and r["weights_sha256"] == e["weights_sha256"]
            assert r["guards"]["arrays"]["k1024"]["sha256"] == e["k1024_sha256"]
            assert r["guards"]["arrays"]["bulk_zb1221"]["sha256"] == e["bulk_zb1221_sha256"]


def test_geometry_py_and_shipped_files_are_pinned():
    assert provenance.sha256_file(paths.SFM_DIR / "geometry.py") == D.GEOMETRY_PY_SHA256
    assert D.GEOMETRY_PY_SHA256.startswith("a164a43c") and D.GEOMETRY_PY_SHA256.endswith("0633a9")
    sums = (paths.MARTIN_DIR / "transfer" / "SHA256SUMS").read_text()
    if D.ORIGIN_SHA256 not in sums:
        pytest.skip("transfer/SHA256SUMS is not yet regenerated with the five M2C files (make_transfer_package.py list)")
    for key, rel in D.LAPTOP_RECORDS.items():
        assert f"{D.LAPTOP_RECORD_SHA256[key]}  shape-form-martin/{rel}" in sums
    assert f"{D.ORIGIN_SHA256}  shape-form-martin/{D.ORIGIN_REL}" in sums
    assert f"{D.ORIGIN_JSON_SHA256}  shape-form-martin/{D.ORIGIN_JSON_REL}" in sums


# ----------------------------------------------------------------------------------------------------------------------
# main: refusals before start-up, hard stops, phase order
# ----------------------------------------------------------------------------------------------------------------------
def test_main_refuses_unknown_phases_before_start_up():
    with pytest.raises(SystemExit):
        D.main(["bogus"])
    with pytest.raises(SystemExit):
        D.main(["verify", "not_a_phase"])


def test_main_runs_phases_in_the_registered_order_and_maps_a_hard_stop_to_exit_3(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(lib, "start", lambda what: {"what": what})
    monkeypatch.setattr(lib, "finish", lambda rec: rec)
    monkeypatch.setattr(D, "check_pins", lambda: {})
    monkeypatch.setattr(D, "check_guard_log", lambda: None)
    monkeypatch.setattr(D, "record_decision", lambda *a, **k: None)
    phases = {p: (lambda p=p: seen.append(p)) for p in D.PHASE_ORDER}
    monkeypatch.setattr(D, "PHASES", phases)
    assert D.main(["report", "tables", "verify"]) == 0
    assert seen == ["verify", "tables", "report"]

    def boom():
        D.hard_stop("check S1", "constructed failure")
    monkeypatch.setattr(D, "PHASES", {**phases, "checks": boom})
    seen.clear()
    assert D.main(["checks", "zero_theta"]) == D.HARD_STOP_EXIT
    assert seen == [] and "HARD STOP (PLAN.md section 23, item 13)" in capsys.readouterr().out


def test_check_or_stop_records_and_stops(monkeypatch):
    rec = {}
    monkeypatch.setattr(D, "record_check", lambda k, v: rec.setdefault(k, v))
    assert D.check_or_stop("S11", {"status": "passed"})["status"] == "passed"
    with pytest.raises(D.HardStop):
        D.check_or_stop("S2", {"status": "failed", "summary": "x"})
    with pytest.raises(ValueError):                                # "not run" is a smoke-mode status only
        D.check_or_stop("S6", {"status": "not run on smoke data: no column list"})


def test_list_prints_every_row_without_gpu_or_writes(monkeypatch, capsys):
    monkeypatch.setattr(D, "status_of", lambda name: "pending")
    D.print_list()
    out = capsys.readouterr().out
    for n in list(D.zspec_map()) + list(D.fspec_map()):
        assert n in out


# ----------------------------------------------------------------------------------------------------------------------
# convergence and divergence (PREREG 4.1)
# ----------------------------------------------------------------------------------------------------------------------
def _hist(vals, every=250):
    return [{"step": every * (i + 1), "val": v, "skipped_loss": 0, "skipped_grad": 0} for i, v in enumerate(vals)]


def test_convergence_from_window_means():
    flat = [18.0 + 1e-6 * i for i in range(24)]
    c = D.convergence(_hist(flat))
    assert c["available"] and c["converged"] and c["steps_a"] == [5250, 5500, 5750, 6000]
    assert c["steps_b"] == [4250, 4500, 4750, 5000]
    moving = list(np.linspace(18.01, 18.0, 24))
    c = D.convergence(_hist(moving))
    assert c["available"] and not c["converged"] and c["move"] == pytest.approx(4 * (0.01 / 23), rel=1e-9)
    assert not D.convergence(_hist(flat[:6]))["available"]
    assert D.convergence(_hist([18.0] * 8, every=15), window=60)["available"]


def test_divergence_criteria():
    ok = _hist([18.2, 18.1, 18.1])
    assert D.divergence_check(ok, [18.0]) == ([], [])
    crit, _ = D.divergence_check(_hist([18.2, float("nan")]), [])
    assert crit == ["last validation mean not finite"]
    crit, _ = D.divergence_check(_hist([18.0, 19.5]), [18.0])
    assert crit and crit[0].startswith("blow-up")
    h = _hist([18.0, 18.0])
    h[-1]["skipped_loss"] = 200
    crit, _ = D.divergence_check(h, [])
    assert crit and crit[0].startswith("frozen")


# ----------------------------------------------------------------------------------------------------------------------
# the rules of PREREG 4 on constructed arrays
# ----------------------------------------------------------------------------------------------------------------------
def _d(mean, sd, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    x = (x - x.mean()) / x.std(ddof=1)
    return mean + sd * x


def test_counts_rule():
    yes = R.rule_counts(_d(-8e-4, 0.01), _d(-4e-4, 0.01, seed=1), _d(-6e-4, 0.01, seed=2))
    assert yes["counts"] and yes["chain0_ok"] and yes["chain1_ok"] and yes["mean_ok"]
    assert not R.rule_counts(_d(-4e-4, 0.01), _d(-4e-4, 0.01, seed=1), _d(-6e-4, 0.01))["counts"]    # chain 0 < 5
    assert not R.rule_counts(_d(-8e-4, 0.1), _d(-4e-4, 0.01), _d(-6e-4, 0.01))["counts"]             # not 3 SE
    assert not R.rule_counts(_d(-8e-4, 0.01), _d(-2e-4, 0.01), _d(-6e-4, 0.01))["counts"]            # chain 1
    assert not R.rule_counts(_d(-8e-4, 0.01), _d(+4e-4, 0.01), _d(-6e-4, 0.01))["counts"]            # sign
    assert not R.rule_counts(_d(-8e-4, 0.01), _d(-4e-4, 0.01), _d(-4e-4, 0.01))["counts"]            # mean


def test_three_valued_guards():
    dR = _d(-10e-4, 0.002)
    g = R.rule_g_bulk(_d(-8e-4, 0.002, seed=1), dR)                 # most of the gain in the bulk
    assert g["verdict"] == "passed"
    g = R.rule_g_bulk(_d(-1e-4, 0.002, seed=1), dR)                 # little of it in the bulk, resolved
    assert g["verdict"] == "failed"
    assert R.rule_g_bulk(_d(-5e-4, 0.2, seed=1), dR)["verdict"] == "undecided"
    assert R.rule_g_bulk(_d(-8e-4, 0.01), _d(+1e-4, 0.002))["verdict"] == "no report-metric gain to guard"
    assert R.rule_g_k(dR, _d(-9e-4, 0.002, seed=3))["verdict"] == "passed"
    assert R.rule_g_k(dR, None)["verdict"].startswith("not evaluated")
    r = R.rule_g_region(dR, _d(-1e-4, 0.002, seed=4), "flagged*")
    assert r["verdict"] == "passed" and r["share_of_gain"] == pytest.approx(0.1, rel=1e-6)
    assert R.rule_g_region(dR, _d(-9e-4, 0.002, seed=4), "flagged*")["verdict"] == "failed"
    assert R.combine(["passed", "passed", "passed"]) == "passed"
    assert R.combine(["passed", "failed", "undecided"]) == "failed"
    assert R.combine(["passed", "undecided"]) == "undecided - Gate 2c"


def test_x1_x2_on_the_distance_to_the_threshold():
    start = np.abs(_d(0.002, 0.0005, seed=5))
    x1 = R.rule_x1(start * 9.0, start)
    assert x1["verdict"] == "failed"
    assert R.rule_x1(start * 1.0, start)["verdict"] == "passed"
    near = R.rule_x1(start * 1.1 + _d(0, 0.01, seed=6), start)
    assert near["verdict"] == "undecided"
    assert R.rule_x2(_d(-12e-4, 0.002))["verdict"] == "failed"
    assert R.rule_x2(_d(0.0, 0.002))["verdict"] == "passed"
    assert R.rule_x2(_d(-1.1e-4, 0.05))["verdict"] == "undecided"


def test_finalist_rule_one_se_over_two_chains_and_candidate_set():
    base = _d(18.0, 1.0, seed=9)
    n0 = {0: base - 6e-4, 1: base - 6e-4}
    f0 = {0: n0[0] + _d(1e-8, 1e-5, seed=1), 1: n0[1] + _d(1e-8, 1e-5, seed=2)}       # within one paired SE of N
    t2 = {0: base - 20e-4, 1: base - 20e-4}
    sel = R.finalist_select({"Theta0-N": n0, "Theta0-F": f0}, {"Theta0-N": 3841, "Theta0-F": 104})
    assert sel["finalist"] == "Theta0-F" and set(sel["eligible_on_both"]) == {"Theta0-N", "Theta0-F"}
    sel = R.finalist_select({"Theta0-N": n0, "Theta0-F": f0, "Theta2": t2},
                            {"Theta0-N": 3841, "Theta0-F": 104, "Theta2": 4466})
    assert sel["finalist"] == "Theta2" and sel["eligible_on_both"] == ["Theta2"]
    one = R.finalist_select({"Theta0-N": {0: base - 20e-4, 1: base - 6e-4}, "Theta2": {0: base - 6e-4, 1: base - 20e-4}},
                            {"Theta0-N": 3841, "Theta2": 4466})
    assert one["finalist"] is None and "user" in one["statement"]
    assert R.finalist_select({}, {})["finalist"] is None
    for bad in ("Theta3", "T3_s0", "Theta1-diag", "G_N_c0"):
        with pytest.raises(ValueError):
            R.finalist_select({bad: n0}, {bad: 1})


def test_report_fixed_texts():
    assert R.REPORT_CAPTION.startswith("For a model that knows θ the report metric is not a proper score")
    assert R.GEOM_TITLE.startswith("Zero-training 3-D geometry acceptance arm") and "not comparable" in R.GEOM_TITLE
    assert R.CANDIDATES == ("Theta0-N", "Theta0-F", "Theta2")


# ----------------------------------------------------------------------------------------------------------------------
# S8 (i)-(iii) through the driver's own function, on synthetic tables
# ----------------------------------------------------------------------------------------------------------------------
def test_s8_synthetic_through_the_driver():
    import test_conditioned as TC
    t = TC.synthetic_tables(n=512, seed=4)
    out = D.s8_synthetic(t, "cpu")
    assert out["i_front_acceptance_bit_identical"] and out["iii_aux_takes_theta_only"]
    assert set(out["ii_maps_bit_identical"]) == {"T0", "T1d", "T1n", "T0h64", "T0h256", "Tx", "theta2", "theta3"}
    assert all(out["ii_maps_bit_identical"].values())
