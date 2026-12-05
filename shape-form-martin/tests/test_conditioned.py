"""Tests of sfm.conditioned, the conditioned paths of sfm.train / sfm.provenance / sfm.registry (M2C; PREREG 10.3).

CPU only, synthetic data (no split file of the campaign is opened; no GPU is used: run with CUDA_VISIBLE_DEVICES="",
where common.DEVICE is the CPU). Every write goes to tmp_path.
"""
import copy
import json
import math

import numpy as np
import pytest
import torch
import torch.nn as nn

import common as C
from sfm import conditioned as cond
from sfm import geometry, metric, models, provenance, registry, train
from sfm.machine import MachineTag

pytestmark = pytest.mark.skipif(torch.device(C.DEVICE).type != "cpu",
                                reason="CPU tests: run with CUDA_VISIBLE_DEVICES='' (common builds its grid on DEVICE)")
BOX = (48.6, 48.6, 20.5)


# ----------------------------------------------------------------------------------------------------------------------
# fixtures
# ----------------------------------------------------------------------------------------------------------------------
def synthetic_theta(n, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.uniform(math.cos(0.628), math.cos(0.0524), n)                 # uniform in cos(theta), as the sample is
    return np.arccos(c)


def synthetic_tables(n=512, seed=1) -> cond.ThetaTables:
    rng = np.random.default_rng(seed)
    th = synthetic_theta(n, seed)
    tb = cond.TableBuilder(th)
    for s in range(0, n, 64):
        idx = np.arange(s, min(s + 64, n))
        A = {k: torch.from_numpy(rng.integers(0, 257, (len(idx), C.N_Z, C.N_R)).astype(np.float32) / 256)
             for k in list(cond.TRAIN_VARIANTS) + list(cond.LINE_VARIANTS)}
        tb.add(idx, A)
    t = tb.finish()
    t.record = {"arrays_sha256": {"T": provenance.sha256_array(t.T.numpy()),
                                  "v_nodes": provenance.sha256_array(t.v_nodes),
                                  "abar_FS": provenance.sha256_array(t.abar["FS"].numpy())}}
    return t


@pytest.fixture(scope="module")
def tables():
    return synthetic_tables()


@pytest.fixture(scope="module")
def base():
    torch.manual_seed(3)
    net = models.field_model(32, 4, 4, device="cpu").eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def make_showers(n_ev, seed, hits=(20, 60), zb=None, theta=None):
    rng = np.random.default_rng(seed)
    cnt = rng.integers(hits[0], hits[1], n_ev)
    H = int(cnt.sum())
    theta = rng.uniform(0.06, 0.6, n_ev) if theta is None else np.asarray(theta, dtype=np.float64)
    phi = rng.uniform(-np.pi, np.pi, n_ev)
    p = np.exp(rng.uniform(np.log(0.3), np.log(20.0), n_ev)).astype(np.float32)
    owner = np.repeat(np.arange(n_ev), cnt)
    z = np.clip(rng.gamma(2.0, 120.0, H) - 30.0, -199.0, 1449.0)
    r = np.clip(rng.exponential(40.0, H), 0.0, 699.0)
    a = rng.uniform(0, 2 * np.pi, H)
    xyz = np.stack([r * np.cos(a), r * np.sin(a), z], 1).astype(np.float32)
    e = rng.exponential(1.0, H)
    w = (e / np.bincount(owner, weights=e)[owner]).astype(np.float32)
    zbv = (1221.0 / np.cos(theta)) if zb is None else np.asarray(zb, dtype=np.float64)
    ev = {"p": torch.tensor(p), "bin": torch.tensor(np.floor(p).astype(np.int64)),
          "zb": torch.tensor(zbv, dtype=torch.float32), "R": torch.tensor(C.rotation(theta, phi)),
          "evis": torch.ones(n_ev)}
    ev["lnp"] = torch.log(ev["p"])
    return C.Showers(ev, torch.tensor(np.concatenate([[0], np.cumsum(cnt)])), torch.tensor(xyz), torch.tensor(w),
                     torch.tensor(BOX, dtype=torch.float32)), theta


# ----------------------------------------------------------------------------------------------------------------------
# PREREG 1.4: bins, edges, counts, interpolation, recombination
# ----------------------------------------------------------------------------------------------------------------------
def test_edges_and_equal_counts_on_a_synthetic_sample():
    th = synthetic_theta(128 * 5 + 3, seed=7)
    e = cond.theta_edges(th, 128)
    assert e.shape == (129,) and e[0] == th.min() and e[-1] == th.max()
    assert np.array_equal(e, np.quantile(th, np.arange(129) / 128))
    b = cond.theta_bins(th, e)
    cnt = np.bincount(b, minlength=128)
    assert cnt.min() >= 5 and cnt.max() <= 6 and cnt.sum() == len(th)
    assert b[np.argmin(th)] == 0 and b[np.argmax(th)] == 127
    assert np.array_equal(cond.theta_bins(np.array([-1.0, 9.0]), e), [0, 127])     # clipped outside


def test_template_interpolation_nodes_linear_and_constant_outside():
    rng = np.random.default_rng(2)
    T = torch.from_numpy(rng.uniform(0, 1, (128, C.N_Z, C.N_R)).astype(np.float32))
    v = np.sort(-np.cos(synthetic_theta(128, seed=5)))
    th_nodes = np.arccos(-v)
    got = cond.theta_template(th_nodes, T, v)
    torch.testing.assert_close(got, T, rtol=0, atol=2e-6)
    j = 40
    vm = 0.5 * (v[j] + v[j + 1])
    mid = cond.theta_template(np.array([np.arccos(-vm)]), T, v)[0]
    torch.testing.assert_close(mid, (0.5 * (T[j].double() + T[j + 1].double())).float(), rtol=0, atol=2e-6)
    q = 0.25
    vq = v[j] + q * (v[j + 1] - v[j])
    lin = cond.theta_template(np.array([np.arccos(-vq)]), T, v)[0]
    torch.testing.assert_close(lin, ((1 - q) * T[j].double() + q * T[j + 1].double()).float(), rtol=0, atol=2e-6)
    lo = cond.theta_template(np.array([0.5 * th_nodes.min()]), T, v)[0]          # below the first node position
    hi = cond.theta_template(np.array([th_nodes.max() + 0.05]), T, v)[0]         # above the last one
    assert torch.equal(lo, T[0]) and torch.equal(hi, T[-1])


def test_recombination_identity_counts_and_means(tables):
    t = tables
    recomb = (torch.as_tensor(t.counts, dtype=torch.float64)[:, None, None] * t.T.double()).sum(0) / t.n_train
    assert float((recomb - t.abar["FS"].double()).abs().max()) <= 1e-6
    assert t.counts.sum() == t.n_train and t.counts.min() >= 4 and t.counts.max() <= 4
    assert np.all(np.diff(t.v_nodes) > 0)
    for nb in cond.HARD_BINS:
        h = t.hard[nb]
        assert h["T"].shape == (nb, C.N_Z, C.N_R) and h["counts"].sum() == t.n_train
        rc = (torch.as_tensor(h["counts"], dtype=torch.float64)[:, None, None] * h["T"].double()).sum(0) / t.n_train
        assert float((rc - t.abar["FS"].double()).abs().max()) <= 1e-6


def test_table_builder_refuses_double_or_missing_events():
    th = synthetic_theta(256)
    tb = cond.TableBuilder(th)
    A = {k: torch.zeros(2, C.N_Z, C.N_R) for k in list(cond.TRAIN_VARIANTS) + list(cond.LINE_VARIANTS)}
    tb.add([0, 1], A)
    with pytest.raises(ValueError):
        tb.add([1, 2], A)
    with pytest.raises(ValueError):
        tb.finish()


def test_save_and_load_tables_hash_checked(tables, tmp_path):
    t = copy.copy(tables)
    t.val_counts = {"FS": np.random.default_rng(0).integers(0, 257, (3, C.N_Z, C.N_R)).astype(np.uint16)}
    rec = cond.save_tables(t, tmp_path / "tables", provenance_record={"origin_file_sha256": "x"})
    back = cond.load_tables(tmp_path / "tables")
    assert torch.equal(back.T, t.T) and np.array_equal(back.v_nodes, t.v_nodes)
    assert np.array_equal(back.val_counts["FS"], t.val_counts["FS"])
    assert rec["counts"] == [int(x) for x in t.counts]
    assert cond.save_tables(t, tmp_path / "tables", provenance_record={})["arrays_sha256"] == rec["arrays_sha256"]
    t2 = copy.copy(t)
    t2.T = t.T + 1.0
    with pytest.raises(FileExistsError):                          # never overwritten
        cond.save_tables(t2, tmp_path / "tables", provenance_record={})
    np.save(tmp_path / "tables" / "v_nodes.npy", t.v_nodes + 1.0)
    with pytest.raises(RuntimeError):                             # content differs from the record
        cond.load_tables(tmp_path / "tables")


def test_node_counts_roundtrip_is_bit_identical():
    R = torch.as_tensor(C.rotation(np.array([0.2, 0.5]), np.array([0.3, -1.0])))
    o = torch.tensor([[0.0, 0.0, 3662.4], [-2000.0, 1500.0, 3703.4]], dtype=torch.float64)
    A = geometry.acceptance(R, o, geometry.Volume("stepped"), {"FS": ("front", "side")}, nsub=2, nphi=64)["FS"]
    k = cond.node_counts(A)
    assert k.dtype == np.uint16 and k.max() <= 256
    assert torch.equal(cond.from_node_counts(k), A)
    with pytest.raises(ValueError):
        cond.node_counts(A + 1e-3)


# ----------------------------------------------------------------------------------------------------------------------
# PREREG 1.5: apply_acceptance paths and the shared pre-softmax function
# ----------------------------------------------------------------------------------------------------------------------
def test_factor_pre_equals_apply_acceptance_bit_for_bit():
    g = torch.Generator().manual_seed(0)
    logP = torch.log_softmax(torch.randn(3, C.N_Z * C.N_R, generator=g), 1).reshape(3, C.N_Z, C.N_R)
    A = torch.rand(3, C.N_Z, C.N_R, generator=g)
    tpl = torch.rand(C.N_Z, C.N_R, generator=g)
    assert torch.equal(cond.renorm(cond.factor_pre(logP, A, tpl)), geometry.apply_acceptance(logP, A, 1e-3, tpl))
    assert torch.equal(cond.renorm(cond.factor_pre(logP, A, None)), geometry.apply_acceptance(logP, A, 1e-3, None))
    # unit factor: one more log_softmax, equal within float rounding, not necessarily bit for bit
    one = torch.ones(C.N_Z, C.N_R)
    u = cond.renorm(cond.factor_pre(logP, one.expand_as(logP), one))
    assert float((u - logP).abs().max()) < 1e-5
    # floor: where both are below f the cell keeps its log P (up to the renormalisation constant)
    Az = torch.full_like(A, 1e-5)
    tz = torch.full_like(tpl, 1e-6)
    assert torch.equal(cond.factor_pre(logP, Az, tz), logP + math.log(1e-3) - math.log(1e-3))
    # ratio against naive: they differ by - ln max(template, f) per cell before the softmax
    d = cond.factor_pre(logP, A, tpl) - cond.factor_pre(logP, A, None)
    torch.testing.assert_close(d, -torch.log(tpl.clamp_min(1e-3)).expand_as(d), rtol=0, atol=1e-6)


def test_shared_theta0_function_gives_theta0_theta2_theta3_bit_for_bit(tables, base):
    lnp = torch.log(torch.tensor([0.5, 3.0, 17.0]))
    th = torch.tensor([0.08, 0.31, 0.6], dtype=torch.float64)
    with torch.inference_mode():
        t0 = cond.theta0_map(base(lnp), tables.template(th), tables.abar["FS"])
        for kind in ("theta2", "theta3"):
            for mask in (0, 1):
                torch.manual_seed(11)
                m = cond.build_model(kind, base, tables, mask).eval()
                assert torch.equal(m(lnp, th), t0), (kind, mask)
    assert torch.equal(cond.theta0_map(base(lnp), tables.template(th), tables.abar["FS"]),
                       geometry.apply_acceptance(base(lnp), tables.template(th), 1e-3, tables.abar["FS"]))


# ----------------------------------------------------------------------------------------------------------------------
# PREREG 2.2: the trained arms
# ----------------------------------------------------------------------------------------------------------------------
def test_parameter_counts_625_and_3873(tables, base):
    t2 = cond.build_model("theta2", base, tables, 1)
    t2c = cond.build_model("theta2", base, tables, 0)
    assert tuple(t2.n_params()) == (3841, 625, 0) and int(t2.n_params()) == 4466
    assert tuple(t2c.n_params()) == (3841, 625, 16)
    assert sum(p.numel() for p in t2.parameters() if p.requires_grad) == 625
    t3 = cond.build_model("theta3", base, tables, 1)
    t3c = cond.build_model("theta3", base, tables, 0)
    assert tuple(t3.n_params()) == (0, 3873, 0) and int(t3.n_params()) == 3873
    assert tuple(t3c.n_params()) == (0, 3873, 32)
    assert models.count_params(t2) == 4466 and models.count_params(t3) == 3873
    with pytest.raises(ValueError):
        cond.build_model("theta2", base, tables, True)


def test_same_seed_same_initial_weights_for_both_masks(tables, base):
    def init(kind, mask):
        train.seed_everything(5)
        m = cond.build_model(kind, base, tables, mask)
        return provenance.weights_sha256({k: p for k, p in m.named_parameters() if p.requires_grad})
    assert init("theta2", 1) == init("theta2", 0)
    assert init("theta3", 1) == init("theta3", 0)


def _batch_loss(m, b, th):
    nll, _ = metric.event_nll(m(b.lnp, th), b, b_box(), 8, torch.Generator().manual_seed(1))
    return nll.mean()


def b_box():
    return torch.tensor(BOX)


def test_mask_zero_gives_zero_gradient_on_the_u_weights(tables, base):
    sh, theta = make_showers(6, seed=4)
    b = sh.batch(torch.arange(6))
    th = torch.as_tensor(theta, dtype=torch.float64)
    for kind in ("theta2", "theta3"):
        g = {}
        for mask in (0, 1):
            torch.manual_seed(2)
            m = cond.build_model(kind, base, tables, mask)
            if kind == "theta2":
                with torch.no_grad():
                    m.psi[-1].weight.fill_(0.01)             # at init the output layer is zero (all gradients vanish)
            m.zero_grad()
            _batch_loss(m, b, th).backward()
            gu = m.psi[0].weight.grad[:, -1] if kind == "theta2" else m.w_u.grad
            g[mask] = gu.clone()
        assert torch.count_nonzero(g[0]) == 0, kind
        assert torch.count_nonzero(g[1]) > 0, kind


def test_theta2_optimiser_step_does_not_move_the_base(tables, base):
    sh, theta = make_showers(6, seed=5)
    b = sh.batch(torch.arange(6))
    th = torch.as_tensor(theta, dtype=torch.float64)
    m = cond.build_model("theta2", base, tables, 1)
    w0 = provenance.weights_sha256(m.base.state_dict())
    psi0 = provenance.weights_sha256(m.psi.state_dict())
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    m.train()
    assert not m.base.training                                    # the frozen finalist stays in eval mode
    for _ in range(2):
        opt.zero_grad()
        _batch_loss(m, b, th).backward()
        opt.step()
    assert provenance.weights_sha256(m.base.state_dict()) == w0
    assert provenance.weights_sha256(m.psi.state_dict()) != psi0


def test_theta3_trains_a_copy_and_never_the_frozen_object(tables, base):
    w0 = provenance.weights_sha256(base.state_dict())
    sh, theta = make_showers(4, seed=6)
    b = sh.batch(torch.arange(4))
    m = cond.build_model("theta3", base, tables, 1)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    opt.zero_grad()
    _batch_loss(m, b, torch.as_tensor(theta, dtype=torch.float64)).backward()
    opt.step()
    assert provenance.weights_sha256(base.state_dict()) == w0
    assert provenance.weights_sha256(m.net.state_dict()) != w0


def test_aux_is_required_and_registry_evaluate_refuses_conditioned_models(tables, base):
    m = cond.build_model("theta2", base, tables, 1)
    with pytest.raises(TypeError):
        m(torch.zeros(2))
    assert cond.needs_aux(m) and not cond.needs_aux(base)

    class TwoArgs(nn.Module):                                    # needs aux by its signature alone
        def forward(self, lnp, aux):
            return lnp
    assert cond.needs_aux(TwoArgs())
    for model, stage in ((m, "m2b_mlp"), (TwoArgs(), "m2b_mlp"), (base, "m2c_theta"), (base, "m2c_geom_smoke")):
        with pytest.raises(registry.ConditionedRefused):          # refused before any start-up or data access
            registry.evaluate(model, "x", stage, val_set=None)


def test_load_model_roundtrip_and_refusals(tables, base, tmp_path):
    torch.manual_seed(0)
    m = cond.build_model("theta2", base, tables, 0)
    with torch.no_grad():
        m.psi[-1].weight.fill_(0.02)
    spec = {**m.spec(), "base_weights_sha256": provenance.weights_sha256(base.state_dict())}
    f = tmp_path / "model.pt"
    torch.save({"state": m.state_dict(), "ema_state": m.state_dict(), "meta": {"m2c_model": spec}}, f)
    back = cond.load_model(f, base, tables, expect_spec={"kind": "theta2", "mask": 0})
    assert provenance.weights_sha256(back.state_dict()) == provenance.weights_sha256(m.state_dict())
    with pytest.raises(ValueError):
        cond.load_model(f, base, tables, expect_spec={"mask": 1})
    other = copy.deepcopy(base)
    with torch.no_grad():
        next(other.parameters()).add_(1.0)
    with pytest.raises(ValueError):
        cond.load_model(f, other, tables)


# ----------------------------------------------------------------------------------------------------------------------
# PREREG S8: inputs and tags
# ----------------------------------------------------------------------------------------------------------------------
def test_s8_front_acceptance_depends_on_theta_only():
    R = torch.as_tensor(C.rotation(np.array([0.3, 0.3]), np.array([0.4, -2.2])))
    o = torch.tensor([[150.0, -300.0, 3662.4], [-900.0, 1200.0, 3744.4]], dtype=torch.float64)
    A = geometry.acceptance(R, o, geometry.Volume("stepped"), {"F": ("front",)}, nsub=2, nphi=64)["F"]
    assert torch.equal(A[0], A[1])


def test_s8_theta_aux_takes_theta_only():
    import inspect
    assert list(inspect.signature(cond.theta_aux).parameters) == ["theta"]
    a = cond.theta_aux([0.1, 0.2])
    assert a.dtype == torch.float64 and torch.equal(a, torch.tensor([0.1, 0.2], dtype=torch.float64))
    with pytest.raises(ValueError):
        cond.theta_aux(np.zeros((2, 2)))


def _tag(machine, inputs=None, subset="all"):
    return provenance.points_tag(grid=1056, K=64, split_fingerprint="abc", subset=subset, inputs=inputs)


def test_s8_tags_and_check_pairable():
    m = MachineTag.from_fields({"gpu_name": "cpu", "launch_grid": None})
    a = np.arange(5, dtype=np.float32)
    blind = provenance.TaggedArray.make(a, _tag(m), m)
    theta = provenance.TaggedArray.make(a + 1, _tag(m, "p,theta"), m)
    geom = provenance.TaggedArray.make(a + 2, _tag(m, "p,theta,phi,origin"), m)
    assert "inputs" not in _tag(m) and _tag(m, "p") == _tag(m)                # theta-blind tags unchanged
    assert provenance.inputs_of(blind) == "p" and provenance.inputs_of(theta) == "p,theta"
    for x, y in ((theta, blind), (blind, geom), (geom, blind)):
        with pytest.raises(provenance.CrossBoundaryRefused):
            provenance.check_pairable(x, y)
        with pytest.raises(provenance.MixedTags):
            provenance.paired_delta(x, y)
    provenance.check_pairable(theta, geom)                         # conditioned arrays pair with each other
    assert provenance.paired_delta(geom, theta).mean == pytest.approx(1.0)
    provenance.check_pairable(blind, provenance.TaggedArray.make(a * 2, _tag(m), m))     # unchanged theta-blind path
    with pytest.raises(ValueError):
        _tag(m, "theta")


def test_cross_boundary_delta_only_with_an_allowed_base():
    m = MachineTag.from_fields({"gpu_name": "cpu", "launch_grid": None})
    rng = np.random.default_rng(0)
    base = provenance.TaggedArray.make(rng.normal(18, 1, 50).astype(np.float32), _tag(m), m)
    arm = provenance.TaggedArray.make((base.values - 0.01).astype(np.float32), _tag(m, "p,theta"), m)
    allowed = {base.sha256: "N0:k64"}
    p, d = provenance.cross_boundary_delta(arm, base, allowed_bases=allowed, return_difference=True)
    assert p.mean == pytest.approx(-0.01, abs=1e-6) and d.shape == (50,)
    with pytest.raises(provenance.CrossBoundaryRefused):
        provenance.cross_boundary_delta(arm, base, allowed_bases={})
    with pytest.raises(provenance.CrossBoundaryRefused):
        provenance.cross_boundary_delta(base, base, allowed_bases=allowed)
    with pytest.raises(provenance.CrossBoundaryRefused):
        provenance.cross_boundary_delta(arm, arm, allowed_bases={arm.sha256: "x"})
    other = provenance.TaggedArray.make(base.values, _tag(m, subset="zb >= 1221 mm"), m)
    with pytest.raises(provenance.MixedTags):
        provenance.cross_boundary_delta(arm, other, allowed_bases={other.sha256: "x"})


def test_registry_refuses_conditioned_rows_in_theta_blind_entry_points(tmp_path):
    row = {"stage": "m2c_theta", "name": "T0_N_c0", "conditioned": True, "inputs": "p,theta",
           "stream": {"stream_id": "s@m", "machine_id": "m", "points": {}}, "k": 3841, "C": None,
           "val_nll_path": "x.npy", "val_nll_sha256": "0"}
    blind = {"stage": "m2b_mlp", "name": "B2b_s0", "stream": {"stream_id": "s@m"}}
    assert registry.is_conditioned_row(row) and not registry.is_conditioned_row(blind)
    assert registry.is_conditioned_row({"stage": "m2b_mlp", "inputs": "p,theta"})
    with pytest.raises(registry.ConditionedRefused):
        registry.row_array(row, tmp_path)
    with pytest.raises(registry.ConditionedRefused):
        registry.select_1se(rows=[row], results_dir=tmp_path)
    with pytest.raises(registry.ConditionedRefused):
        registry.registered_row("m2c_theta", "T0_N_c0", stream_id="s@m", path=tmp_path / "r.jsonl")
    with pytest.raises(registry.ConditionedRefused):
        registry.registered_row("m2b_mlp", "B2b_s0", stream_id="s@m", path=tmp_path / "r.jsonl", conditioned=True)
    with pytest.raises(registry.ConditionedRefused):
        registry.conditioned_row_array(blind)
    reg = tmp_path / "reg.jsonl"
    reg.write_text(json.dumps(row) + "\n" + json.dumps({**blind, "k": 1, "C": None, "n_events": 1, "val_mean": 1.0})
                   + "\n")
    assert registry.registered_row("m2c_theta", "T0_N_c0", stream_id="s@m", path=reg, conditioned=True) == row
    assert list(registry.table(reg)["name"]) == ["B2b_s0"]                    # theta-blind table: no conditioned row
    with pytest.raises(registry.ConditionedRefused):
        registry.table(reg, stage="m2c_theta")
    with pytest.raises(registry.ConditionedRefused):                           # theta-blind label -> refused
        registry.evaluate_conditioned(lambda b, i: None, "x", "m2c_theta", None, inputs="p", base={}, tables={},
                                      k=1)
    with pytest.raises(registry.ConditionedRefused):                           # geometry label in the theta stage
        registry.evaluate_conditioned(lambda b, i: None, "x", "m2c_theta", None, inputs="p,theta,phi,origin",
                                      base={}, tables={}, k=1)
    with pytest.raises(registry.ConditionedRefused):
        registry.evaluate_conditioned(lambda b, i: None, "x", "m2b_mlp", None, inputs="p,theta", base={}, tables={},
                                      k=1)


# ----------------------------------------------------------------------------------------------------------------------
# PREREG B5: train.fit with aux
# ----------------------------------------------------------------------------------------------------------------------
class IgnoresAux(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, lnp, aux):
        return self.net(lnp)


def _cfg(tmp_path, name, steps=6):
    return train.FitConfig(steps=steps, lr=3e-3, lr_end=3e-4, batch=16, k_train=4, k_val=8, eval_every=3,
                           ema_decay=0.9, seed=0, name=name, out_dir=str(tmp_path / name), ckpt_every=3)


def test_fit_with_ignored_aux_equals_fit_without_aux(tmp_path, monkeypatch):
    monkeypatch.setenv("SFM_ALLOW_CPU", "1")
    tr, th_tr = make_showers(40, seed=10)
    va, th_va = make_showers(20, seed=11)
    torch.manual_seed(0)
    net = models.field_model(8, 2, 2, device="cpu")
    a, b = copy.deepcopy(net), copy.deepcopy(net)
    ra = train.fit(a, tr, va, _cfg(tmp_path, "plain"), log=None)
    aux = {"train": cond.theta_aux(th_tr), "val": cond.theta_aux(th_va)}
    mb = IgnoresAux(b)
    rb = train.fit(mb, tr, va, _cfg(tmp_path, "aux"), log=None, aux=aux)
    assert provenance.weights_sha256(a.state_dict()) == provenance.weights_sha256(mb.net.state_dict())
    assert [h["val"] for h in ra.history] == [h["val"] for h in rb.history]
    assert [h["val_ema"] for h in ra.history] == [h["val_ema"] for h in rb.history]
    assert [h["train_nll"] for h in ra.history] == [h["train_nll"] for h in rb.history]
    done_a = json.loads((tmp_path / "plain" / train.DONE_FILE).read_text())
    done_b = json.loads((tmp_path / "aux" / train.DONE_FILE).read_text())
    assert "aux" not in done_a and done_b["aux"]["train_sha256"] and done_b["aux"]["val_shape"] == [20]
    # a finished conditioned run is returned only with the same per-event inputs, a theta-blind one never with any
    with pytest.raises(train.ConfigMismatch):
        train.fit(IgnoresAux(copy.deepcopy(net)), tr, va, _cfg(tmp_path, "aux"), log=None,
                  aux={"train": aux["train"] + 1e-3, "val": aux["val"]})
    with pytest.raises(train.ConfigMismatch):
        train.fit(copy.deepcopy(net), tr, va, _cfg(tmp_path, "aux"), log=None)
    with pytest.raises(train.ConfigMismatch):
        train.fit(IgnoresAux(copy.deepcopy(net)), tr, va, _cfg(tmp_path, "plain"), log=None, aux=aux)
    with pytest.raises(ValueError):
        train.fit(IgnoresAux(copy.deepcopy(net)), tr, va, _cfg(tmp_path, "bad"), log=None,
                  aux={"train": aux["train"][:3], "val": aux["val"]})


def test_val_nll_with_aux_uses_the_batches_of_the_theta_blind_loop():
    va, th = make_showers(30, seed=12)
    torch.manual_seed(1)
    net = models.field_model(8, 2, 2, device="cpu").eval()
    a = train.val_nll(net, va, 8, 12345, 7)
    b = train.val_nll(IgnoresAux(net), va, 8, 12345, 7, aux=cond.theta_aux(th))
    assert np.array_equal(a, b)


def test_fit_trains_theta2_with_aux_and_keeps_the_base(tables, base, tmp_path, monkeypatch):
    monkeypatch.setenv("SFM_ALLOW_CPU", "1")
    tr, th_tr = make_showers(32, seed=13)
    va, th_va = make_showers(16, seed=14)
    train.seed_everything(0)
    m = cond.build_model("theta2", base, tables, 1)
    w0 = provenance.weights_sha256(base.state_dict())
    res = train.fit(m, tr, va, _cfg(tmp_path, "t2", steps=4), log=None,
                    aux={"train": cond.theta_aux(th_tr), "val": cond.theta_aux(th_va)})
    assert provenance.weights_sha256(m.base.state_dict()) == w0
    assert res.step == 4 and all(math.isfinite(h["val"]) for h in res.history)


# ----------------------------------------------------------------------------------------------------------------------
# scoring path, the probe, permutations
# ----------------------------------------------------------------------------------------------------------------------
def test_score_maps_reproduces_metric_test_nll_bit_for_bit(base):
    sh, _ = make_showers(40, seed=20)
    fn = lambda b, idx: base(b.lnp)                                                              # noqa: E731
    r = cond.score_maps(fn, sh, K=16, batch=8, keep_hits=True, monitors=True)
    assert np.array_equal(r["nll"], metric.test_nll(base, sh, K=16, batch=8, deterministic_sum=True))
    r1k = cond.score_maps(fn, sh, K=64, batch=8, chunk=16)
    assert np.array_equal(r1k["nll"], metric.test_nll(base, sh, K=64, batch=8, chunk=16, deterministic_sum=True))
    idx = np.array([1, 4, 9, 22, 30])
    sub = sh.subset(torch.as_tensor(idx))
    seen = []
    rb = cond.score_maps(lambda b, i: (seen.append(i), base(b.lnp))[1], sub, idx, K=16, batch=2,
                         bulk=metric.Bulk(short="clip"))
    assert np.array_equal(np.concatenate(seen), idx)
    assert np.array_equal(rb["nll"], metric.test_nll(base, sub, K=16, batch=2, bulk=metric.Bulk(short="clip"),
                                                     deterministic_sum=True), equal_nan=True)
    masks = cond.hit_class_masks(sh, torch.full((C.N_Z, C.N_R), 0.5))
    t = cond.hit_terms(r["hit"], r["weight_sum"], r["log_mass"], masks)
    assert np.abs(t["flagged"] + t["inner"] + t["normalisation"] - r["nll"]).max() < 1e-4
    assert not (masks["flagged_star"] & ~masks["flagged"]).any()
    assert np.array_equal(masks["flagged"], masks["flagged_star"] | masks["low_abar"])
    zb = sh.ev["zb"].numpy().astype(np.float64)
    assert np.array_equal(masks["behind"], sh.xyz[:, 2].numpy().astype(np.float64) >= zb[masks["_ev"]])
    assert set(r["monitors"]) == set(cond.MONITORS)


def test_probe_on_a_synthetic_map_bulk_unchanged_report_lower_by_ln10_times_energy_behind(tables, base):
    edge = float(C.Z_EDGES[111])                                  # z_b at a z-bin edge; probe boundary at the same edge
    theta = math.acos(cond.PROBE_Z_COS / edge)
    sh, _ = make_showers(3, seed=21, zb=[edge] * 3, theta=[theta] * 3)
    sh.box = torch.tensor([0.5, 0.5, 0.5])                       # fold points never leave their grid cell
    z = sh.xyz[:, 2].clone()
    zc = C.ZC
    iz = ((z - C.Z_MIN) / C.DZ).floor().long().clamp(0, C.N_Z - 1)
    iz[::4] = torch.randint(111, C.N_Z, (len(iz[::4]),), generator=torch.Generator().manual_seed(0))   # some behind
    sh.xyz[:, 2] = zc[iz]                                         # hits at cell centres
    th = torch.full((3,), theta, dtype=torch.float64)

    def t0(b, idx):
        return cond.theta0_map(base(b.lnp), tables.template(th[torch.as_tensor(idx)]), tables.abar["FS"])

    def tx(b, idx):
        i = torch.as_tensor(idx)
        return cond.renorm(cond.probe_pre(base(b.lnp), tables.template(th[i]), tables.abar["FS"], th[i]))
    r0 = cond.score_maps(t0, sh, K=8, batch=3)["nll"].astype(np.float64)
    r1 = cond.score_maps(tx, sh, K=8, batch=3)["nll"].astype(np.float64)
    behind = (sh.xyz[:, 2] >= edge).numpy()
    ev = np.repeat(np.arange(3), np.diff(sh.off.numpy()))
    w_behind = np.bincount(ev, weights=sh.w.numpy().astype(np.float64) * behind, minlength=3)
    assert w_behind.max() > 0.01
    np.testing.assert_allclose(r1 - r0, -math.log(10.0) * w_behind, atol=2e-5)
    bulk = metric.Bulk(short="raise")
    b0 = cond.score_maps(t0, sh, K=8, batch=3, bulk=bulk)["nll"]
    b1 = cond.score_maps(tx, sh, K=8, batch=3, bulk=bulk)["nll"]
    assert np.abs(b1.astype(np.float64) - b0).max() < 1e-5


def test_permutations_are_fixed_and_stay_inside_quintiles():
    th = synthetic_theta(1000, seed=30)
    p = cond.permutations(th)
    q = cond.permutations(th)
    assert np.array_equal(p["pi1"], q["pi1"]) and np.array_equal(p["pi2"], q["pi2"])
    assert sorted(p["pi1"]) == list(range(1000)) and sorted(p["pi2"]) == list(range(1000))
    assert np.array_equal(p["quintile_class"][p["pi2"]], p["quintile_class"])
    assert p["fixed_points"]["pi2"] == int((p["pi2"] == np.arange(1000)).sum())
    assert p["quintile_classes_equal_to_audit_linspace"] in (True, False)
    rng = np.random.default_rng(20261126)
    assert np.array_equal(p["pi1"], rng.permutation(1000))


def test_gate_values_and_u_input():
    g = cond.gate_values("cpu")
    zc = C.ZC.cpu()
    assert g.dtype == torch.float32 and g.shape == (C.N_Z,)
    assert float(g[zc >= 450].max()) < 0.05 and float(g[zc >= 1150].max()) < 1e-7 and float(g[0]) > 0.9999
    th = torch.tensor([0.0524, 0.6283], dtype=torch.float64)
    u = cond.u_input(th, 1)
    torch.testing.assert_close(u, (10 * (1 / torch.cos(th) - 1.1)).float())
    assert torch.equal(cond.u_input(th, 0), torch.zeros(2))
