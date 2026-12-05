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


# ----------------------------------------------------------------------------------------------------------------------
# review fixes (results/m2c_theta/REVIEW.md section 11): A1, A2, B1 - B4, B6, C3 and the two readings of section 7
# ----------------------------------------------------------------------------------------------------------------------
N_EV, N_S = 4000, 3000
S_IDX = np.arange(N_S)                                     # the stratum S: the first 3,000 of 4,000 synthetic events


def _guard_diffs(dB_mean=-8e-4, dR_mean=-2.59e-4, dR_se=1.92e-4, behind=None, mass_factor=1.0, dK=True):
    """Per-event differences of one constructed comparison, in the layout of run_m2c_report.pair_diffs."""
    dR = _d(dR_mean, dR_se * math.sqrt(N_EV), n=N_EV, seed=11)
    start = np.abs(_d(0.002, 0.0005, n=N_EV, seed=12))
    arm = start * mass_factor
    d = {"dB": _d(dB_mean, 0.01, n=N_S, seed=10), "dR": dR, "dRS": dR[S_IDX],
         "parts": {"flagged_star": _d(-0.2e-4, 0.002, n=N_EV, seed=13), "flagged": _d(-0.3e-4, 0.002, n=N_EV, seed=14),
                   "behind": _d(0.0, 0.002, n=N_EV, seed=15) if behind is None else behind},
         "monitors": {"beyond_zb": arm - start, "last_ring": _d(0.0, 1e-4, n=N_EV, seed=16)},
         "monitor_values": {"beyond_zb": (arm, start)}}
    if dK:
        d["dK"] = _d(dR_mean, dR_se * math.sqrt(N_EV), n=N_EV, seed=17)
    return d


@pytest.fixture()
def synthetic_stratum(monkeypatch):
    monkeypatch.setattr(R, "stratum", lambda: S_IDX)


def test_a1_resolved_bulk_gain_without_resolved_report_gain_is_not_passed(synthetic_stratum):
    """Review A1 / section 8: a trained arm with a resolved bulk gain (d^B -8.00) whose report-metric difference is not
    negative at 2 SE (d^R -2.59 +- 1.92): G-bulk, G-K, G-region have no verdict, X1 and X2 pass -> the set is
    undecided - Gate 2c (not passed), and promotion part (e) is undecided."""
    d = _guard_diffs()
    assert R.paired0(d["dR"])["z"] == pytest.approx(-2.59 / 1.92, rel=1e-6)
    g = R.guards_from_diffs(d, trained=True)
    assert R.paired0(d["dB"])["z"] < -3
    assert [g[k]["verdict"] for k in ("G-bulk", "G-K", "G-region")] == [R.NO_GAIN] * 3
    assert g["X1"]["verdict"] == "passed" and g["X2"]["verdict"] == "passed"
    assert g["set"] == "undecided - Gate 2c" and g["set"] != "passed"
    assert not g["exploit_flagged"]
    p4 = {"chain0": {"mean": -8e-4, "se": 1e-4}, "chain1_ok": True, "mean_ok": True}
    pv = R.promotion_verdict(p4, {"mean": -3e-4, "se": 1e-4}, g["set"], "passed")
    assert all(pv["parts"][x] for x in "abcd") and pv["parts"]["e"] == "undecided - Gate 2c"
    assert pv["verdict"].startswith("undecided - Gate 2c")
    assert R.promotion_verdict(p4, {"mean": -3e-4, "se": 1e-4}, "passed", "passed")["verdict"] == "promoted"
    assert R.promotion_verdict(p4, {"mean": -3e-4, "se": 1e-4}, "failed", "passed")["verdict"].startswith(
        "not promoted (guard failed)")


def test_a1_guard_set_rule():
    assert R.guard_set(["passed"] * 5) == "passed"
    assert R.guard_set(["passed", "undecided", "passed"]) == "undecided - Gate 2c"
    assert R.guard_set(["passed", R.NO_GAIN, "passed", "passed", "passed"]) == "undecided - Gate 2c"
    assert R.guard_set(["passed", "not evaluated (no K = 1024 array)", "passed"]) == "undecided - Gate 2c"
    assert R.guard_set([R.NO_GAIN, "failed", "undecided"]) == "failed"
    assert R.guard_set([R.NO_GAIN] * 3) == R.NO_GAIN                    # no applied guard has a verdict
    assert R.guard_set([R.NO_GAIN, "not evaluated"]) == "undecided - Gate 2c"


def test_a1_zero_training_sets_and_g_k_application(synthetic_stratum):
    gain = _guard_diffs(dB_mean=-12e-4, dR_mean=-10e-4, dR_se=0.3e-4)         # report gain resolved, bulk carries it
    g = R.guards_from_diffs(gain, trained=False)
    assert g["applied"] == ["G-bulk", "G-K", "G-region"] and g["set"] == "passed"
    nogain = _guard_diffs(dB_mean=0.0, dR_mean=0.0)
    assert R.guards_from_diffs(nogain, trained=False)["set"] == R.NO_GAIN
    # a row that should have K = 1024 but has none: G-K stays applied ("not evaluated") and the set cannot pass
    no_k = _guard_diffs(dB_mean=-12e-4, dR_mean=-10e-4, dR_se=0.3e-4, dK=False)
    g = R.guards_from_diffs(no_k, trained=False, k1024_expected=True)
    assert g["G-K"]["verdict"].startswith("not evaluated") and g["set"] == "undecided - Gate 2c"
    # a class X row registered without K = 1024 by design: G-K is not applied
    g = R.guards_from_diffs(no_k, trained=False, k1024_expected=False)
    assert g["G-K"]["verdict"] == R.GK_NOT_APPLIED and "G-K" not in g["applied"] and g["set"] == "passed"
    assert not R.k1024_expected("T0h64_N_c0", "T0_N_c0", False) and not R.k1024_expected("T0_N16_c0", "N16_0", True)
    assert R.k1024_expected("T0_N_c0", "N0", True) and R.k1024_expected("T2_s0", "T0_N_c0", False)
    assert not R.k1024_expected("NC3_s0", "T0h64_N_c0", False)                # a comparator without K = 1024


@pytest.fixture()
def fit_state(monkeypatch, tmp_path):
    """A constructed state of the fits: {name: "done" | "diverged"} and decisions.json content; stage dir in tmp."""
    st = {"runs": {}, "decisions": {}}
    monkeypatch.setattr(D, "stage_dir", lambda arm="theta": tmp_path / arm)
    monkeypatch.setattr(D, "decisions", lambda: st["decisions"])
    monkeypatch.setattr(D, "done_marker", lambda n: {"name": n} if st["runs"].get(n) == "done" else None)
    monkeypatch.setattr(D, "diverged_marker", lambda n: {"name": n} if st["runs"].get(n) == "diverged" else None)

    def set_runs(**kw):
        st["runs"].update(kw)
        for n in kw:
            (tmp_path / "theta" / n).mkdir(parents=True, exist_ok=True)
    st["set"] = set_runs
    return st


def test_a2_no_rerun_the_originals_are_of_record(fit_state):
    fit_state["set"](T2_s0="done", T2c_s0="done")
    p = R.pair_of_record(0)
    assert (p["T2"], p["T2c"], p["rerun"], p["status"]) == ("T2_s0", "T2c_s0", False, "ok")


def test_a2_both_reruns_done_are_the_runs_of_record(fit_state, monkeypatch):
    fit_state["set"](T2_s0="done", T2c_s0="done", T2_s0_x2="done", T2c_s0_x2="done", T2_s1="done", T2c_s1="done")
    fit_state["decisions"]["convergence"] = {"T2_s0": {"reruns": ["T2_s0_x2", "T2c_s0_x2"]}}
    por = {0: R.pair_of_record(0), 1: R.pair_of_record(1)}
    assert (por[0]["T2"], por[0]["T2c"], por[0]["status"], por[0]["originals"]) == ("T2_s0_x2", "T2c_s0_x2", "ok",
                                                                                    R.NOT_USED)
    assert (por[1]["T2"], por[1]["T2c"]) == ("T2_s1", "T2c_s1")
    assert R.record_name("T2c_s0", por) == "T2c_s0_x2" and R.record_name("T3_s0", por) == "T3_s0"
    calls = []
    monkeypatch.setattr(R, "headline_pair", lambda A, BA, a0, a1, c0, c1: calls.append((a0, a1, c0, c1)) or
                        {"available": True})
    out = R.trained_primaries({}, {}, por)
    assert calls == [("T2_s0_x2", "T2_s1", "T2c_s0_x2", "T2c_s1"), ("T2_s0_x2", "T2_s1", "T0_N_c0", "T0_N_c1")]
    assert out["P3"]["available"] and out["P4"]["available"]


def test_a2_one_rerun_missing_is_incomplete_never_a_mix(fit_state, monkeypatch):
    fit_state["set"](T2_s0="done", T2c_s0="done", T2_s0_x2="done", T2_s1="done", T2c_s1="done")
    fit_state["decisions"]["convergence"] = {"T2_s0": {"reruns": ["T2_s0_x2", "T2c_s0_x2"]}}
    p = R.pair_of_record(0)
    assert (p["T2"], p["T2c"], p["status"]) == ("T2_s0_x2", "T2c_s0_x2", R.INCOMPLETE)      # not T2c_s0 (original)
    assert p["states"] == {"T2_s0_x2": "done", "T2c_s0_x2": "missing"}
    monkeypatch.setattr(R, "headline_pair", lambda *a: pytest.fail("P3 / P4 formed from an incomplete pair"))
    out = R.trained_primaries({}, {}, {0: p, 1: R.pair_of_record(1)})
    for k in ("P3", "P4"):
        assert out[k]["available"] is False and out[k]["status"] == R.INCOMPLETE and out[k]["void"] is True
    # a rerun started without a recorded decision (a job that ended between the two reruns): its folder exists
    fit_state["decisions"].clear()
    assert R.rerun_recorded(0) and R.pair_of_record(0)["T2c"] == "T2c_s0_x2"


def test_a2_one_rerun_diverged_reads_diverged_awaiting_diagnosis(fit_state, monkeypatch):
    fit_state["set"](T2_s0="done", T2c_s0="done", T2_s0_x2="done", T2c_s0_x2="diverged", T2_s1="done", T2c_s1="done")
    fit_state["decisions"]["convergence"] = {"T2_s0": {"reruns": ["T2_s0_x2", "T2c_s0_x2"]}}
    por = {0: R.pair_of_record(0), 1: R.pair_of_record(1)}
    assert por[0]["status"] == R.DIVERGED == "diverged - awaiting diagnosis" and por[1]["status"] == "ok"
    assert R.pairs_status(por) == R.DIVERGED
    monkeypatch.setattr(R, "headline_pair", lambda *a: pytest.fail("P3 / P4 formed from a diverged pair"))
    out = R.trained_primaries({}, {}, por)
    assert out["P3"]["status"] == out["P4"]["status"] == R.DIVERGED
    assert out["P4"]["pairs"] == [["T2_s0_x2", "T0_N_c0"], ["T2_s1", "T0_N_c1"]]


def _s10_inputs():
    import test_conditioned as TC
    T = TC.synthetic_tables(n=512, seed=4)
    torch.manual_seed(3)
    base = __import__("sfm.models", fromlist=["field_model"]).field_model(32, 4, 4, device="cpu").eval()
    for p in base.parameters():
        p.requires_grad_(False)
    sh, theta = TC.make_showers(48, seed=5)
    return T, base, sh, cond.theta_aux(theta)


def test_b1_s10_builds_both_arms_and_compares_before_any_fit(monkeypatch):
    rec = {}
    monkeypatch.setattr(D, "checks", lambda: {})
    monkeypatch.setattr(D, "record_check", lambda k, v: rec.setdefault(k, dict(v)))
    T, base, sh, aux = _s10_inputs()
    w0 = provenance.weights_sha256(base.state_dict())
    for first in ("T2_s0", "T3c_s0", "T2c_s1_x2"):
        out = D.check_s10_pair(D.fspec_map()[first], base, T, sh, aux)
        twin = D.s10_twin(D.fspec_map()[first])
        assert set(out) == {first, twin.name}
        for n, o in ((first, twin.name), (twin.name, first)):
            r = rec[f"S10:{n}"]
            assert r["status"] == "passed" and r["equal_to_twin"] is True and r["twin"] == o
            assert r["twin_initial_sha256"] == rec[f"S10:{o}"]["initial_sha256"] == r["initial_sha256"]
            assert r["u_gradient"]["exactly_zero"] == (D.fspec_map()[n].mask == 0)
    assert provenance.weights_sha256(base.state_dict()) == w0                    # the frozen base is untouched


def test_b1_s10_failure_records_both_then_stops_and_a_reissue_does_not_rebuild(monkeypatch):
    from dataclasses import replace
    rec = {}
    monkeypatch.setattr(D, "checks", lambda: {})
    monkeypatch.setattr(D, "record_check", lambda k, v: rec.setdefault(k, dict(v)))
    T, base, sh, aux = _s10_inputs()
    s = D.fspec_map()["T2_s0"]
    monkeypatch.setattr(D, "s10_twin", lambda x: replace(D.fspec_map()["T2c_s0"], seed=7))   # another seed
    with pytest.raises(D.HardStop):
        D.check_s10_pair(s, base, T, sh, aux)
    assert rec["S10:T2_s0"]["status"] == rec["S10:T2c_s0"]["status"] == "failed"
    assert rec["S10:T2_s0"]["equal_to_twin"] is False
    done = {"S10:T2_s0": {"status": "passed", "equal_to_twin": True, "initial_sha256": "a"},
            "S10:T2c_s0": {"status": "passed", "equal_to_twin": True, "initial_sha256": "a"}}
    monkeypatch.setattr(D, "s10_twin", lambda x: D.fspec_map()["T2c_s0"])
    monkeypatch.setattr(D, "checks", lambda: done)
    monkeypatch.setattr(cond, "build_model", lambda *a, **k: pytest.fail("S10 re-measured on a re-issue"))
    assert D.check_s10_pair(s, base, T, sh, aux) == {"T2_s0": done["S10:T2_s0"], "T2c_s0": done["S10:T2c_s0"]}


def _checks_rec(keys, smoke=False, status="passed"):
    return {k: {"status": status, "smoke": smoke} for k in keys}


def test_b2_fit_phases_refuse_without_s13_and_nothing_is_fitted(monkeypatch, capsys):
    monkeypatch.setattr(D, "run_fit", lambda s: pytest.fail(f"{s.name} was fitted"))
    monkeypatch.setattr(D, "checks", lambda: _checks_rec(D.ROW_PREREQUISITES))           # S13 missing
    for ph in (D.phase_fit_theta2, D.phase_fit_theta3):
        with pytest.raises(D.HardStop) as e:
            ph()
        assert e.value.check == "check S13"
    monkeypatch.setattr(D, "checks", lambda: _checks_rec(D.FIT_PREREQUISITES, smoke=True))  # smoke records, real mode
    with pytest.raises(D.HardStop):
        D.phase_fit_theta2()
    monkeypatch.setattr(D, "checks", lambda: {**_checks_rec(D.FIT_PREREQUISITES), "S4": {"status": "failed",
                                                                                         "smoke": False}})
    with pytest.raises(D.HardStop):
        D.phase_fit_theta2()
    seen = []
    monkeypatch.setattr(D, "run_fit", lambda s: seen.append(s.name))
    monkeypatch.setattr(D, "checks", lambda: _checks_rec(D.FIT_PREREQUISITES))
    D.phase_fit_theta2()
    assert seen == ["T2_s0", "T2c_s0", "T2_s1", "T2c_s1"]
    # through main: the usual hard-stop line and exit 3
    monkeypatch.setattr(D, "checks", lambda: _checks_rec(D.ROW_PREREQUISITES))
    monkeypatch.setattr(lib, "start", lambda what: {"what": what})
    monkeypatch.setattr(D, "check_pins", lambda: {})
    monkeypatch.setattr(D, "check_guard_log", lambda: None)
    monkeypatch.setattr(D, "record_decision", lambda *a, **k: None)
    assert D.main(["fit_theta2"]) == D.HARD_STOP_EXIT
    out = capsys.readouterr().out
    assert "HARD STOP (PLAN.md section 23, item 13) - check S13" in out and "nothing was fitted" in out


def test_b2_smoke_mode_accepts_not_run_on_smoke_data(monkeypatch):
    monkeypatch.setenv(D.SMOKE_ENV, "1")
    D.configure(True)
    ch = {**_checks_rec(D.FIT_PREREQUISITES, smoke=True), "S3": {"status": "not run on smoke data: x", "smoke": True}}
    monkeypatch.setattr(D, "checks", lambda: ch)
    D.require_fit_checks()


def _probe_guards(x2_dist="failed", x2_tab="failed"):
    f = {"verdict": "failed"}
    return {"theta": {D.PROBE_COMPARISON: {"X1": f, "G-bulk": f, "G-region": f,
                                           "X2": {"verdict": x2_dist, "verdict_distance": x2_dist,
                                                  "verdict_table": x2_tab}}}, "geom": {}}


def test_b3_missing_probe_comparison_is_a_hard_stop(monkeypatch):
    import run_m2c_report as RR
    monkeypatch.setattr(D, "write_json", lambda *a, **k: pytest.fail("guards.json written before the check"))
    monkeypatch.setattr(RR, "collect_guards", lambda: {"theta": {"T0_N_c0 vs B2b_s0_x2 (base N0)": {}}, "geom": {}})
    with pytest.raises(D.HardStop) as e:
        D.phase_guards()
    assert e.value.check == "guard" and "missing" in str(e.value)
    monkeypatch.setattr(RR, "collect_guards", lambda: _probe_guards(x2_dist="undecided", x2_tab="failed"))
    with pytest.raises(D.HardStop, match="readings of X2 disagree"):
        D.phase_guards()
    written = []
    monkeypatch.setattr(D, "write_json", lambda obj, p: written.append((obj, p)))
    monkeypatch.setattr(lib, "live_stream_id", lambda: "sid")
    monkeypatch.setattr(RR, "collect_guards", lambda: _probe_guards())
    D.phase_guards()
    assert written and written[0][0]["positive_control"]["x2_readings"] == {"distance": "failed", "table": "failed"}


def _saved_tables(tmp_path, prov):
    import test_conditioned as TC
    t = TC.synthetic_tables(n=512, seed=4)
    cond.save_tables(t, tmp_path / "tables", provenance_record=prov)
    return tmp_path / "tables"


def test_b4_verify_checks_job_a_tables_against_the_present_inputs(monkeypatch, tmp_path):
    monkeypatch.setattr(D, "_C", {})
    monkeypatch.setattr(D, "tables_dir", lambda: tmp_path / "none")
    assert D.verify_tables_state()["tables"].startswith("not written yet")
    origin = tmp_path / "origin.pt"
    origin.write_bytes(b"stand-in origin")
    monkeypatch.setattr(D, "origin_source", lambda: {"file": origin, "stand_in": True, "cache_dir": tmp_path})
    prov = {"frozen_json_sha256": provenance.sha256_file(D.FROZEN_FILE),
            "geometry_py_sha256": provenance.sha256_file(paths.SFM_DIR / "geometry.py"),
            "conditioned_py_sha256": provenance.sha256_file(paths.SFM_DIR / "conditioned.py"),
            "origin_file_sha256": provenance.sha256_file(origin)}
    td = _saved_tables(tmp_path, prov)
    monkeypatch.setattr(D, "tables_dir", lambda: td)
    out = D.verify_tables_state()
    assert out["tables"] == "verified" and D.verify_tables_state() == out             # safe to repeat
    origin.write_bytes(b"another origin")
    monkeypatch.setattr(D, "_C", {})
    with pytest.raises(D.HardStop, match="origin_file_sha256"):
        D.verify_tables_state()


def test_b6_table_hash_mismatch_is_a_hard_stop_with_exit_3(monkeypatch, tmp_path, capsys):
    td = _saved_tables(tmp_path, {})
    monkeypatch.setattr(D, "tables_dir", lambda: td)
    monkeypatch.setattr(D, "_C", {})
    assert D.tables().n_train == 512
    np.save(td / "T.npy", np.zeros((2, 2), dtype=np.float32))                     # tampered array
    monkeypatch.setattr(D, "_C", {})
    with pytest.raises(D.HardStop) as e:
        D.tables()
    assert e.value.check == "reference" and "differs from tables.json" in str(e.value)
    (td / "T.npy").unlink()                                                      # missing array
    monkeypatch.setattr(D, "_C", {})
    with pytest.raises(D.HardStop):
        D.tables()
    monkeypatch.setattr(lib, "start", lambda what: {"what": what})
    monkeypatch.setattr(D, "check_pins", lambda: {})
    monkeypatch.setattr(D, "check_guard_log", lambda: None)
    monkeypatch.setattr(D, "record_decision", lambda *a, **k: None)
    monkeypatch.setattr(D, "_C", {})
    assert D.main(["tables"]) == D.HARD_STOP_EXIT                                 # phase tables loads them
    assert "HARD STOP (PLAN.md section 23, item 13) - reference: tables of record" in capsys.readouterr().out


def test_b6_origin_hash_and_event_number_mismatch_are_hard_stops(monkeypatch, tmp_path):
    from sfm import geometry
    monkeypatch.setattr(D, "origin_source", lambda: {"cache_dir": tmp_path, "stand_in": False, "file": tmp_path})
    monkeypatch.setattr(D, "data_cpu", lambda: (None, {"val": {"event_number": np.arange(3)}}))
    for err in (RuntimeError("x.pt: SHA-256 differs from x.json"),
                ValueError("geometry file: event numbers of 'val' differ from the cache")):
        def boom(*a, err=err, **k):
            raise err
        monkeypatch.setattr(geometry, "load_origins", boom)
        monkeypatch.setattr(D, "_C", {})
        with pytest.raises(D.HardStop) as e:
            D.origins("val")
        assert e.value.check == "reference" and str(err) in str(e.value)


def test_b6_row_array_mismatch_and_non_finite_ema_score_are_hard_stops(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("x.npy: content differs from the registry row (SHA-256)")
    monkeypatch.setattr(registry, "conditioned_row_array", boom)
    with pytest.raises(D.HardStop, match="content differs"):
        D.row_array_checked({"stage": "m2c_theta", "name": "T0_N_c0"}, "k64")

    def nonfinite(*a, **k):
        raise FloatingPointError("non-finite per-event NLL")
    monkeypatch.setattr(registry, "evaluate_conditioned", nonfinite)
    with pytest.raises(D.HardStop) as e:
        D.evaluate_ema(None, D.fspec_map()["T2_s0"], None, {}, 4466, {}, None, None)
    assert e.value.check == "check S14" and "T2_s0_ema" in str(e.value)


def test_c3_teacher_only_rows_are_refused_as_frozen_objects(monkeypatch):
    for st, row in (("m3_teacher", None), ("m2b_mlp", {"stage": "m2b_mlp", "extra": {"cls": "teacher_only"}}),
                    ("m2b_mlp", {"stage": "m2b_mlp", "extra": {"teacher_only": True}}),
                    ("m2b_mlp", {"stage": "m3_teacher"}), ("m2b_smoke", None)):
        with pytest.raises(D.HardStop, match="review C3"):
            D.refuse_teacher("N0", st, "B2b_s0_x2", row)
    D.refuse_teacher("N0", "m2b_mlp", "B2b_s0_x2", {"stage": "m2b_mlp", "extra": {"cls": "P"}})
    D.refuse_teacher("F0", "m2a_dist", "A11k_s0", {"stage": "m2a_dist", "extra": None})
    monkeypatch.setattr(lib, "live_stream_id", lambda: "sid")
    monkeypatch.setattr(registry, "registered_row", lambda *a, **k: {"stage": "m2b_mlp", "name": "B2b_s0_x2",
                                                                    "extra": {"teacher_only": True}})
    with pytest.raises(D.HardStop, match="teacher_only"):
        D.role_row("N0")
    monkeypatch.setattr(D, "expected_hashes", lambda: {r: {} for r in D.ROLES})
    monkeypatch.setattr(D, "role_names", lambda cfg=None: {r: ("m3_teacher", "T64_ens5") for r in D.ROLES})
    monkeypatch.setattr(registry, "registered_row", lambda *a, **k: pytest.fail("resolved before the refusal"))
    with pytest.raises(D.HardStop, match="stage m3_teacher"):
        D.verify_frozen()


# ---- the two readings that the user still has to confirm (REVIEW 7 (i), (ii)) -------------------------------------
X2_BETWEEN = dict(mean=-1.1e-4, sd=0.2e-4 * math.sqrt(N_EV))      # beyond -1 but not by 2 SE; <= -2 SE against 0


def test_x2_reading_constant_both_variants(monkeypatch):
    b = _d(n=N_EV, seed=21, **X2_BETWEEN)
    assert R.X2_READING == "distance"                                         # the reviewer's ruling is the default
    v = R.rule_x2(b)
    assert (v["verdict"], v["verdict_distance"], v["verdict_table"]) == ("undecided", "undecided", "failed")
    monkeypatch.setattr(R, "X2_READING", "table")
    v = R.rule_x2(b)
    assert (v["verdict"], v["verdict_distance"], v["verdict_table"]) == ("failed", "undecided", "failed")
    inside = _d(-0.9e-4, 0.2e-4 * math.sqrt(N_EV), n=N_EV, seed=22)
    assert R.x2_reading_verdicts(R.rule_x2(inside)) == {"distance": "undecided", "table": "passed"}
    probe = _d(-12.6e-4, 1.5e-4 * math.sqrt(N_EV), n=N_EV, seed=23)          # the probe's design value
    for r in R.X2_READINGS:
        assert R.rule_x2(probe, reading=r)["verdict"] == "failed"
    assert R.x2_reading_verdicts(R.rule_x2(probe)) == {"distance": "failed", "table": "failed"}
    monkeypatch.setattr(R, "X2_READING", "literal")
    with pytest.raises(ValueError):
        R.rule_x2(b)
    with pytest.raises(ValueError):
        R.check_readings()


def _diff_paths(a, b, path=()):
    """Key paths where two nested dicts differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in set(a) | set(b):
            out += _diff_paths(a.get(k), b.get(k), path + (k,))
        return out
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return [] if np.array_equal(a, b) else [path]
    return [] if a == b else [path]


def test_x2_reading_switch_changes_only_the_x2_verdict_and_what_derives_from_it(monkeypatch, synthetic_stratum):
    d = _guard_diffs(dB_mean=-12e-4, dR_mean=-10e-4, dR_se=0.3e-4, behind=_d(n=N_EV, seed=21, **X2_BETWEEN))
    g_dist = R.guards_from_diffs(d, trained=True)
    monkeypatch.setattr(R, "X2_READING", "table")
    g_tab = R.guards_from_diffs(d, trained=True)
    assert sorted(_diff_paths(g_dist, g_tab)) == sorted([("X2", "verdict"), ("X2", "reading"), ("set",),
                                                        ("exploit_flagged",)])
    assert (g_dist["set"], g_tab["set"]) == ("undecided - Gate 2c", "failed")
    assert (g_dist["exploit_flagged"], g_tab["exploit_flagged"]) == (False, True)
    # the guard table prints both verdicts whichever governs: only the governing marker, the set and the flag move
    t_dist = R._guard_table({"x vs y": g_dist}, "distance").splitlines()
    t_tab = R._guard_table({"x vs y": g_tab}, "table").splitlines()
    cols = [[i for i, (p, q) in enumerate(zip(a.split("|"), b.split("|"))) if p != q] for a, b in zip(t_dist, t_tab)]
    assert cols[0] == [7, 8] and cols[1] == [] and cols[2] == [9, 10]            # header X2 columns; set, flag
    assert "| X2 (three-valued rule, governing) | X2 (literal wording of the table; decides nothing) |" in t_dist[0]
    assert "| undecided | failed |" in t_dist[2] and "| undecided | failed |" in t_tab[2]
    # a zero-training arm (X1, X2 printed, not applied): nothing but the X2 record moves
    monkeypatch.setattr(R, "X2_READING", "distance")
    z_dist = R.guards_from_diffs(d, trained=False)
    monkeypatch.setattr(R, "X2_READING", "table")
    z_tab = R.guards_from_diffs(d, trained=False)
    assert z_dist["set"] == z_tab["set"] == "passed"
    assert sorted(_diff_paths(z_dist, z_tab)) == [("X2", "reading"), ("X2", "verdict")]


class _Arr:
    def __init__(self, v):
        self.values = np.asarray(v, dtype=np.float64)
        self.sha256 = hashlib.sha256(self.values.tobytes()).hexdigest()


def test_additivity_constant_both_variants(monkeypatch, synthetic_stratum):
    calls = []

    def pdiff(a, b, mask=None):
        calls.append((id(a), id(b)))
        return (a.values - b.values)[mask]
    monkeypatch.setattr(provenance, "paired_difference", pdiff)
    monkeypatch.setattr(R, "diff", lambda a, c, mask=None: (a.values - c.values)[mask])
    rng = np.random.default_rng(31)
    side = rng.random(N_EV) < 0.36
    masks = {"contained": ~side, "side-leaking": side}

    def arrs(shift):
        return {"k64": _Arr(18.0 + shift + rng.normal(0, 1e-3, N_EV)),
                "bulk_zb1221": _Arr(17.0 + shift + rng.normal(0, 1e-3, N_S))}
    BA = {"N0": arrs(0.0), "N16_0": arrs(4e-4)}
    monkeypatch.setattr(R, "_ALLOWED", {a.sha256: "base" for b in BA.values() for a in b.values()})
    A = {"theta": {"T0_N_c0": arrs(-0.06), "T0_N16_c0": arrs(-0.0596)},
         "geom": {"G_N_c0": arrs(-0.09), "G_N16_c0": arrs(-0.0897)}}
    assert R.ADDITIVITY_D_BLIND is True                                         # the reviewer's ruling is the default
    with_blind = R.additivity(A, BA, masks)
    blind_pairs = {(id(BA["N0"][k]), id(BA["N16_0"][k])) for k in ("k64", "bulk_zb1221")}
    assert blind_pairs <= set(calls)
    calls.clear()
    monkeypatch.setattr(R, "ADDITIVITY_D_BLIND", False)
    without = R.additivity(A, BA, masks)
    assert not (blind_pairs & set(calls))                                      # D_blind is not even formed
    key = "network chain 0"
    for m in ("report", "bulk"):
        assert set(with_blind[key][m]) - set(without[key][m]) == {"D_blind"}
        assert set(without[key][m]) == {"D_Theta0", "D_G", "interaction_Theta0", "interaction_G",
                                        "additive_within_2SE_Theta0", "additive_within_2SE_G"}
        assert _diff_paths({k: v for k, v in with_blind[key][m].items() if k != "D_blind"}, without[key][m]) == []
        for q in ("D_Theta0", "interaction_G"):
            assert set(with_blind[key][m][q]) == {"all", "contained", "side-leaking"}     # every quantity split
    assert with_blind[key]["report"]["D_blind"]["label"] == R.D_BLIND_LABEL == (
        "θ-blind: registered arrays of the frozen object and of its K = 16 twin; shown only to form the interaction")
    md_with, md_without = R._additivity_md(with_blind, "report"), R._additivity_md(without, "report")
    extra = [ln for ln in md_with.splitlines() if ln not in md_without.splitlines()]
    assert extra and all(f"| {R.D_BLIND_LABEL} |" in ln for ln in extra)          # the row carries exactly the label
    assert all(ln in md_with.splitlines() for ln in md_without.splitlines())
    assert "θ-blind" not in md_without and "θ-blind" not in R._additivity_md(without, "bulk")
    assert "one pre-registered exception" in R.D_BLIND_CAPTION and "Amendment 1" in R.D_BLIND_CAPTION
    # D_blind is formed only from registered base arrays of bases.json (the S1-certified allowed set)
    monkeypatch.setattr(R, "ADDITIVITY_D_BLIND", True)
    monkeypatch.setattr(R, "_ALLOWED", {})
    with pytest.raises(D.HardStop, match="not a registered base array"):
        R.additivity(A, BA, masks)
