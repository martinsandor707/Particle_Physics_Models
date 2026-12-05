"""sfm.sr.refit on synthetic showers: model construction, recovery of known constants through ``sfm.train.fit``, the
audit of the refitted equation, controls C1 / C2, trajectory substitution, and the guards.

``common.py`` builds its grid on ``common.DEVICE`` (CUDA when available), so everything that evaluates a model runs
once in a child process with ``CUDA_VISIBLE_DEVICES=""`` (``_cpu_suite``), as in ``tests/test_train.py``. No real
data, no registry, no likelihood of a real candidate equation.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
MARTIN = HERE.parent
TRUE_EQ = "0.8 * tanh((zt * 1.5) + -1.5)"
START_EQ = "0.5 * tanh((zt * 1.0) + -1.0)"


class BaseMap(nn.Module):
    """A fixed smooth baseline: Gaussian in depth (moving with ln p), exponential in r. No parameters."""

    def forward(self, lnp):
        import common as C
        z0 = 250.0 + 60.0 * lnp[:, None, None]
        logit = -0.5 * ((C.ZZ[None] - z0) / 260.0) ** 2 - C.RR[None] / 80.0
        return F.log_softmax(logit.reshape(len(lnp), -1), 1).reshape(len(lnp), C.N_Z, C.N_R)

    def n_params(self):
        return 0


def sample_showers(model, n_ev, hits, seed, box=1e-3):
    """Events whose hits are drawn from ``model``'s own map (uniform inside the cell), axis along z, no truncation,
    equal hit weights, and a cell box so small that the fold does nothing: the NLL is then a proper likelihood whose
    maximum is at the generating constants."""
    import common as C
    g = torch.Generator().manual_seed(seed)
    lnp = torch.log(torch.tensor(0.3)) + torch.rand(n_ev, generator=g) * (math.log(15.0) - math.log(0.3))
    with torch.no_grad():
        P = model(lnp).exp().reshape(n_ev, -1).double()
    cell = torch.multinomial(P, hits, replacement=True, generator=g)                  # (E, hits)
    iz, ir = cell // C.N_R, cell % C.N_R
    z = C.Z_EDGES[iz] + torch.rand(iz.shape, generator=g) * C.DZ
    r1, r2 = C.R_EDGES[ir], C.R_EDGES[ir + 1]
    r = torch.sqrt(r1 ** 2 + torch.rand(ir.shape, generator=g) * (r2 ** 2 - r1 ** 2))
    a = torch.rand(ir.shape, generator=g) * 2 * math.pi
    xyz = torch.stack([r * torch.cos(a), r * torch.sin(a), z], -1).reshape(-1, 3).float()
    p = torch.exp(lnp)
    ev = {"p": p, "bin": p.floor().long(), "zb": torch.full((n_ev,), 5000.0),
          "R": torch.tensor(C.rotation(np.zeros(n_ev), np.zeros(n_ev))), "evis": torch.ones(n_ev), "lnp": lnp}
    return C.Showers(ev, torch.arange(n_ev + 1) * hits, xyz, torch.full((n_ev * hits,), 1.0 / hits),
                     torch.tensor([box, box, box], dtype=torch.float32))


def _cpu_suite(out_json: str, tmp: str) -> None:
    import common as C
    from sfm import train
    from sfm.families.params import PolyProvider
    from sfm.sr import audit as A
    from sfm.sr import refit as R
    from sfm.sr import translate as T

    assert C.DEVICE.type == "cpu", "the CPU suite must run without CUDA"
    tmp = Path(tmp)
    rep = {}
    base = BaseMap()
    truth = R.CorrectedModel(base, R.expression_correction(TRUE_EQ))
    rep["freeze_default"] = truth.freeze_base
    tr, va = sample_showers(truth, 500, 300, 1), sample_showers(truth, 120, 300, 2)

    # construction ---------------------------------------------------------------------------------------------------
    m = R.CorrectedModel(BaseMap(), R.expression_correction(START_EQ))
    lnp = torch.tensor([0.0, 1.0, 2.5])
    with torch.no_grad():
        logP = m(lnp)
        f = m.f(lnp)
    want = torch.log_softmax((base(lnp).double() + f).reshape(3, -1), 1).reshape(3, C.N_Z, C.N_R)
    rep["construct"] = {"shape": list(logP.shape), "dtype": str(logP.dtype), "sum": logP.exp().sum((1, 2)).tolist(),
                        "max_diff": float((logP.double() - want).abs().max()), "k": m.n_params(),
                        "params": [n for n, p in m.named_parameters() if p.requires_grad],
                        "c_dtype": str(m.correction.c.dtype),
                        "x": m.x(lnp).tolist(), "x_ref": [float(v) for v in __import__("sfm.sr.operators", fromlist=["x"]).x_of_p(np.exp(lnp.numpy()))],
                        "f_ref_diff": float((f[1] - torch.tensor(T.evaluate(T.parse(START_EQ), zt=(C.ZZ.double() / 260.0).numpy(),
                                                                            rh=(C.RR.double() / 21.9).numpy(), x=0.0))).abs().max())}

    # recovery of the constants -----------------------------------------------------------------------------------
    nll0 = float(np.mean(train.val_nll(m, va, 1)))
    nll_true = float(np.mean(train.val_nll(truth, va, 1)))
    cfg = train.FitConfig(steps=300, lr=0.05, lr_end=0.003, batch=64, k_train=1, k_val=1, eval_every=150,
                          name="sr_synth", out_dir=str(tmp / "sr"))
    refused = None
    try:
        R.fit_candidate(m, tr, va, cfg, label="x")
    except R.RefitNotAllowed as err:
        refused = str(err)
    import test_sr_checks as TC
    # reference record of a synthetic baseline r^-3.2 exp(-z/100 mm): rule "<= -2", depth slope -0.01 / mm. The
    # model's baseline is refitted jointly by default (freeze_base=False), so the model side needs its own table.
    zz, rr = np.meshgrid(TC.Z, TC.RN, indexing="ij")
    lrho = np.stack([-3.2 * np.log(rr) - zz / 100.0] * 7)
    steep = TC.K.decide_tail_criterion(lrho, TC.Z, TC.RN, TC.MOM, TC.Z90, baseline_hash="hash-of-steep",
                                       label="synthetic reference, fast depth decay")
    calls = []

    def table_of_refitted_baseline(base_model):
        calls.append(type(base_model).__name__)
        return TC.K.decide_tail_criterion(lrho, TC.Z, TC.RN, TC.MOM, TC.Z90, baseline_hash="refitted",
                                          label="refitted baseline", reference_kind=TC.K.MEASURED_KIND)
    out = R.fit_candidate(m, tr, va, cfg, label="synthetic recovery", synthetic=True, log=None, finalist=True,
                          tail_criterion=steep, baseline_hash="hash-of-steep",
                          tail_table_fn=table_of_refitted_baseline)
    # the same refitted equation: without a table of the jointly refitted baseline; and against a reference that
    # decays more slowly in depth (-0.004 / mm), where the equation's rise makes the model rise
    blind = A.certify_finalist(m.current_expr(), tail_criterion=steep, baseline_hash="hash-of-steep",
                               baseline_frozen=m.freeze_base)
    slow = A.certify_finalist(m.current_expr(), tail_criterion=TC.record("steep"), baseline_hash="hash-of-steep",
                              baseline_frozen=True)
    old_arg = None
    try:
        R.fit_candidate(m, tr, va, cfg, label="x", synthetic=True, log=None, baseline_tail={"dlnr": -3.0})
    except ValueError as err:
        old_arg = str(err)
    rep["recovery"] = {"refused_without_flag": refused, "c": m.correction.c.tolist(), "nll0": nll0,
                       "nll_true": nll_true, "nll_fit": float(np.mean(train.val_nll(m, va, 1))),
                       "out": {k: v for k, v in out.items() if k not in ("audit_refit", "finalist")},
                       "old_arg": old_arg, "steep_hash": steep["record_hash"], "table_calls": calls,
                       "blind": {"certified": blind["certified"], "reasons": blind["reasons"]},
                       "slow": {"certified": slow["certified"], "audit_certified": slow["audit_certified"],
                                "reasons": slow["reasons"], "depth": slow["tail"]["depth"]},
                       "finalist": {"certified": out["finalist"]["certified"], "reasons": out["finalist"]["reasons"],
                                    "tail": out["finalist"]["tail"], "baseline_hash": out["finalist"]["baseline_hash"],
                                    "reference": out["finalist"]["reference"],
                                    "tail_criterion_hash": out["finalist"]["tail_criterion_hash"],
                                    "status": out["finalist"]["audit"]["magnitude"]["status"],
                                    "stage": out["finalist"]["audit"]["stage"],
                                    "require_certified": out["finalist"]["audit"]["require_certified"]},
                       "audit_status": [out["audit_refit"]["domain"]["status"], out["audit_refit"]["magnitude"]["status"]],
                       "summary": R.refit_summary(out), "grad_check": R.check_gradients(m, tr)}
    json.dumps(out)

    # controls (S1: tanh(polynomial) governs; the plain polynomial is a diagnostic row) ------------------------------
    c2 = R.control_c2(base, 3)                              # the default IS the registered, bounded control
    with torch.no_grad():
        d0 = float((c2(lnp) - base(lnp)).abs().max())
        zt, rh, xx = c2.zt, c2.rh, torch.tensor([-0.7, 0.1, 0.9], dtype=torch.float64)[:, None, None]
        box = __import__("sfm.sr.operators", fromlist=["x"]).data_box()
        u = 2.0 * (zt - box["zt"][0]) / (box["zt"][1] - box["zt"][0]) - 1.0
        v = 2.0 * torch.sqrt(rh) / math.sqrt(box["rh"][1]) - 1.0
        coef = torch.tensor([0.3, -0.2, 0.1, 0.05, -0.4, 0.25, 0.15], dtype=torch.float64)
        probe_plain, probe = R.PolyControl(7, bounded=False), R.PolyControl(7)
        probe_plain.c.copy_(coef)
        probe.c.copy_(coef)
        direct = sum(cj * u ** a * v ** b * xx ** c for cj, (a, b, c) in zip(coef, probe.exponents))
        tree_diff = float((probe_plain(zt, rh, xx) - direct).abs().max())
        tanh_diff = float((probe(zt, rh, xx) - torch.tanh(direct)).abs().max())
        uv_range = [float(u.min()), float(u.max()), float(v.min()), float(v.max())]
    c2_nll_start = float(np.mean(train.val_nll(c2, va, 1)))
    c2cfg = dict(steps=120, lr=0.05, lr_end=0.003, batch=64, k_train=1, k_val=1, eval_every=60)
    out2 = R.fit_candidate(c2, tr, va, train.FitConfig(**c2cfg, name="c2", out_dir=str(tmp / "c2")),
                           label="C2", synthetic=True, log=None, role="control")
    plain = R.control_c2(base, 3, bounded=False)
    refused_plain = None
    try:
        R.fit_candidate(plain, tr, va, train.FitConfig(**c2cfg, name="c2p", out_dir=str(tmp / "c2p_refused")),
                        label="C2 plain", synthetic=True, log=None, role="control")
    except ValueError as err:
        refused_plain = str(err)
    refused_candidate = None
    try:
        R.fit_candidate(R.control_c2(base, 3), tr, va, train.FitConfig(**c2cfg, name="c2x", out_dir=str(tmp / "c2x")),
                        label="C2 as candidate", synthetic=True, log=None)
    except ValueError as err:
        refused_candidate = str(err)
    out2p = R.fit_candidate(plain, tr, va, train.FitConfig(**c2cfg, name="c2p", out_dir=str(tmp / "c2p")),
                            label="C2 plain", synthetic=True, log=None, role="diagnostic")
    json.dumps(out2), json.dumps(out2p)
    report = R.c2_report(out2, out2p)
    mixups = []
    for g_, d_ in ((out2p, None), (out2, out2), (out, None)):
        try:
            R.c2_report(g_, d_)
            mixups.append("no error")
        except ValueError as err:
            mixups.append(str(err))
    after = R.audit_control(c2)
    wild = R.PolyControl(3, bounded=False)                  # a polynomial that fits the data box and leaves the bound
    with torch.no_grad():
        wild.c.copy_(torch.tensor([0.9, 0.0, 0.6], dtype=torch.float64))
    wild_rep = R.audit_control(wild)
    bounded = R.control_c2(base, 5)
    with torch.no_grad():
        d0b = float((bounded(lnp) - base(lnp)).abs().max())
        bounded.correction.c.copy_(torch.tensor([3.0, -2.0, 1.5, 4.0, -2.5], dtype=torch.float64))
    bounded_rep = R.audit_control(bounded)
    rep["c2"] = {"tree_diff": tree_diff, "tanh_diff": tanh_diff, "uv_range": uv_range, "nll_start": c2_nll_start,
                 "default_bounded": [c2.correction.bounded, R.PolyControl(2).bounded, c2.correction.governing],
                 "out": {k: v for k, v in out2.items() if k not in ("audit_refit", "clip_log")},
                 "out_plain": {k: v for k, v in out2p.items() if k not in ("audit_refit", "clip_log")},
                 "nll_plain": float(np.mean(train.val_nll(plain, va, 1))),
                 "refused_plain": refused_plain, "refused_candidate": refused_candidate, "report": report,
                 "mixups": mixups, "after": {k: v for k, v in after.items() if k != "audit"},
                 "c_fit": c2.correction.c.tolist(), "wild": wild_rep["verdict"], "wild_label": wild_rep["label"],
                 "bounded_zero_start_diff": d0b, "bounded": bounded_rep["verdict"], "bounded_label": bounded_rep["label"],
                 "bounded_k": bounded.n_correction(), "label": after["label"],
                 "labels": [R.C2_GOVERNING_LABEL, R.C2_DIAGNOSTIC_LABEL]}

    class Trainable(nn.Module):
        def __init__(self):
            super().__init__()
            self.s = nn.Parameter(torch.tensor(80.0), requires_grad=False)

        def forward(self, lnp):
            z0 = 250.0 + 60.0 * lnp[:, None, None]
            logit = -0.5 * ((C.ZZ[None] - z0) / 260.0) ** 2 - C.RR[None] / self.s
            return F.log_softmax(logit.reshape(len(lnp), -1), 1).reshape(len(lnp), C.N_Z, C.N_R)

    b1 = Trainable()
    c1 = R.control_c1(b1)
    rep["controls"] = {"c2_zero_start_diff": d0, "c2_k": c2.n_params(), "c2_exponents": c2.correction.exponents,
                       "c2_nll_fit": float(np.mean(train.val_nll(c2, va, 1))),
                       "c2_expr": T.to_string(c2.current_expr()), "c1_trainable": [p.requires_grad for p in c1.parameters()],
                       "c1_is_copy": c1 is not b1 and not b1.s.requires_grad}

    # strict mode ------------------------------------------------------------------------------------------------------
    bad = R.CorrectedModel(BaseMap(), R.expression_correction("0.1 * log(zt)"))
    try:
        bad(lnp)
        rep["strict"] = "no error"
    except FloatingPointError as err:
        rep["strict"] = str(err)
    loose = R.CorrectedModel(BaseMap(), R.expression_correction("0.1 * log(zt)"), strict=False)
    rep["loose_has_nan"] = bool(torch.isnan(loose(lnp)).any())
    rep["sqa_grad"] = R.check_gradients(R.CorrectedModel(BaseMap(), R.expression_correction("0.3 * sqa(rh - 0.2)")), tr)
    rep["pole_audit"] = A.audit("0.1 * log(zt)").domain["status"]

    # numerical hygiene (user confirmation 1) --------------------------------------------------------------------------
    g = R.expression_correction("0.5 * tanh(zt - 2.0) + 1.0e4 * x + 7.0")
    plain = R.CorrectedModel(BaseMap(), R.expression_correction("0.5 * tanh(zt - 2.0)"))
    gauge = R.CorrectedModel(BaseMap(), g)
    raw = R.CorrectedModel(BaseMap(), R.expression_correction("0.5 * tanh(zt - 2.0) + 1.0e4 * x + 7.0",
                                                              strip_gauge=False))
    with torch.no_grad():
        same = float((gauge(lnp) - plain(lnp)).abs().max())
        unstripped = float((raw(lnp) - plain(lnp)).abs().max())      # float64 inside: still the same model
    pure = None
    try:
        R.expression_correction("3.0 * x + exp(x)")
    except ValueError as err:
        pure = str(err)
    f32 = None
    try:
        R.CorrectedModel(BaseMap(), R.expression_correction("0.5 * tanh(zt)", dtype=torch.float32))(lnp)
    except TypeError as err:
        f32 = str(err)
    r5 = float(C.RR.double()[0, 5] / 21.9)                  # sqa(rh - r5) is exactly 0 on ring 5: a cusp on the grid
    cusp = R.CorrectedModel(BaseMap(), R.expression_correction(f"0.3 * sqa(rh - {r5!r}) + 0.2 * sqa(zt * 0.0)"))
    with torch.no_grad():
        zero_cells = int((cusp.rh - r5 == 0).sum())
    rep["hygiene"] = {"k": gauge.n_correction(), "dropped": g.dropped_gauge_terms, "same": same,
                      "unstripped": unstripped, "pure": pure, "float32": f32, "zero_cells": zero_cells,
                      "cusp_grad": R.check_gradients(cusp, tr)}

    # S3: a stripped gauge term is traceable from the pre-refit audit to the post-refit record, and never in k ----------
    gauge_eq = "0.5 * tanh((zt * 1.0) + -1.0) + 3.0 * x + 7.0"
    pre = A.audit(gauge_eq, stage=R.STAGE_BEFORE).to_json()
    gm = R.CorrectedModel(BaseMap(), R.expression_correction(gauge_eq))
    gout = R.fit_candidate(gm, tr, va, train.FitConfig(steps=8, lr=0.02, lr_end=0.01, batch=64, k_train=1, k_val=1,
                                                       eval_every=8, name="gauge", out_dir=str(tmp / "gauge")),
                           label="gauge trace", synthetic=True, log=None, pre_refit_audit=pre)
    other = A.audit("0.5 * tanh((zt * 1.0) + -1.0) + 2.0 * x", stage=R.STAGE_BEFORE).to_json()
    gm2 = R.CorrectedModel(BaseMap(), R.expression_correction(gauge_eq))
    gout2 = R.fit_candidate(gm2, tr, va, train.FitConfig(steps=2, lr=0.02, lr_end=0.01, batch=64, k_train=1, k_val=1,
                                                         eval_every=2, name="gauge2", out_dir=str(tmp / "gauge2")),
                            label="gauge mismatch", synthetic=True, log=None, pre_refit_audit=other)
    rep["trace"] = {"pre": {k: pre[k] for k in ("k", "k_as_written", "k_stripped", "stripped_gauge_terms", "stage")},
                    "n_param_elements": int(sum(p.numel() for p in gm.parameters() if p.requires_grad)),
                    "c": gm.correction.c.tolist(), "module_records": gm.correction.stripped_gauge_terms,
                    "out": {k: gout[k] for k in ("k", "k_equation", "k_as_written", "stripped_gauge_terms",
                                                  "dropped_gauge_terms", "expr_refit", "warnings")},
                    "audit_refit": {k: gout["audit_refit"][k] for k in ("k", "k_as_written", "k_stripped", "stage",
                                                                         "stripped_gauge_terms", "equation")},
                    "refit_constants": T.constants(T.from_dict(gout["expr_refit_dict"])),
                    "mismatch_warnings": gout2["warnings"], "summary": R.refit_summary(gout)}

    # S5: clip counts per constant and per step; a constant sitting on a cusp ---------------------------------------
    n = 200
    alt = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    seq = {}
    grads = np.stack([1e3 * alt, np.full(n, 1e-2)], 1)                      # constant 0 bounces with huge gradients
    vals = np.stack([1.0 + 1e-3 * alt, 2.0 + 1e-4 * np.arange(n)], 1)
    norm = np.sqrt((grads ** 2).sum(1))
    seq["bouncing_on_cusp"] = R.clip_statistics(norm, grads, vals, 5.0, in_cusp=[True, False], start_values=[1.0, 2.0])
    seq["bouncing_no_cusp"] = R.clip_statistics(norm, grads, vals, 5.0, in_cusp=[False, False], start_values=[1.0, 2.0])
    g2 = np.stack([np.full(n, 50.0), np.full(n, 1e-2)], 1)                  # large gradient, steady progress
    v2 = np.stack([1.0 - 1e-3 * np.arange(1, n + 1), np.full(n, 2.0)], 1)
    seq["moving"] = R.clip_statistics(np.sqrt((g2 ** 2).sum(1)), g2, v2, 5.0, in_cusp=[True, False], start_values=[1.0, 2.0])
    seq["quiet"] = R.clip_statistics(np.full(n, 0.3), 0.2 * grads / 1e3, vals, 5.0, in_cusp=[True, False])
    g3 = grads.copy()
    g3[10:] = 1e-3 * alt[10:, None]
    seq["short_burst"] = R.clip_statistics(np.sqrt((g3 ** 2).sum(1)), g3, vals, 5.0, in_cusp=[True, False])
    n3 = norm.copy()
    n3[5], n3[6] = np.nan, np.inf
    seq["nonfinite"] = R.clip_statistics(n3, grads, vals, 5.0, in_cusp=[True, False])
    g4 = np.stack([1e3 * alt, 2e3 * np.ones(n)], 1)                         # clipped, but another parameter drives
    seq["other_drives"] = R.clip_statistics(np.sqrt((g4 ** 2).sum(1)), g4, vals, 5.0, in_cusp=[True, False])
    rep["clip_unit"] = {k: {"flags": v["flags"], "n_clipped": v["n_clipped"], "n_steps": v["n_steps"],
                            "n_no_backward": v["n_no_backward"], "n_nonfinite_gradient": v["n_nonfinite_gradient"],
                            "per_constant": v["per_constant"], "per_step_len": len(v["per_step"]["clipped"]),
                            "driven_first": v["per_step"]["driven_by"][:3], "definitions": sorted(v["definitions"])}
                        for k, v in seq.items()}
    rep["inside_sqa"] = [R.constants_inside_sqa(T.parse(s)) for s in
                         ("0.6 * sqa(zt - 1.2)", "0.5 * tanh((zt * 1.0) + -1.0)", "sqa((rh * 0.3) + x) * 2.0 + 1.5 * zt")]
    zk = float(C.ZZ.double()[40, 0] / 260.0)                 # a grid row: the likelihood has a kink at c = zk
    dzt = float((C.ZZ.double()[41, 0] - C.ZZ.double()[40, 0]) / 260.0)
    cusp_truth = R.CorrectedModel(BaseMap(), R.expression_correction(f"0.6 * sqa(zt - {zk!r})"))
    ctr, cva = sample_showers(cusp_truth, 400, 300, 11), sample_showers(cusp_truth, 80, 300, 12)
    mid_truth = R.CorrectedModel(BaseMap(), R.expression_correction(f"0.6 * sqa(zt - {zk + dzt / 2!r})"))
    mtr, mva = sample_showers(mid_truth, 400, 300, 11), sample_showers(mid_truth, 80, 300, 12)
    cusp = {}
    for name, clip, eq, dtr, dva in (
            ("tight_clip", 1e-4, f"0.6 * sqa(zt - {zk + 0.004!r})", ctr, cva),
            ("default_clip", 5.0, f"0.6 * sqa(zt - {zk + 0.004!r})", ctr, cva),          # parks 0.003 above the row
            ("contour_between_rows", 5.0, f"0.6 * sqa(zt - {zk + dzt / 2 + 0.004!r})", mtr, mva),   # optimum mid-row
            ("no_cusp_in_grid", 5.0, "0.5 * sqa(zt + 2.0)", ctr, cva),
            ("sqa_of_rh", 5.0, "0.05 * sqa(rh) + 0.4 * tanh(zt - 1.0)", ctr, cva)):      # no constant inside
        cm = R.CorrectedModel(BaseMap(), R.expression_correction(eq))
        co = R.fit_candidate(cm, dtr, dva, train.FitConfig(steps=160, lr=0.004, lr_end=0.0004, batch=64, k_train=1,
                                                           k_val=1, eval_every=80, clip=clip, name=name,
                                                           out_dir=str(tmp / name)),
                             label=name, synthetic=True, log=None)
        json.dumps(co)
        cusp[name] = {"review": co["requires_fable_review"], "review_reasons": co["fable_review_reasons"],
                      "audit_passed": co["audit_passed"], "audit_certified": co["audit_certified"],
                      "registered": co["registered"], "material_keys": sorted(co["review_material"]),
                      "material_n": [len(co["review_material"]["step"]), len(co["review_material"]["constants"]),
                                     len(co["review_material"]["loss_history"])],
                      "flags": co["clip_log"]["flags"], "n_clipped": co["clip_log"]["n_clipped"],
                      "n_steps": co["clip_log"]["n_steps"], "max_norm": co["clip_log"]["max_norm"],
                      "per_constant": co["clip_log"]["per_constant"], "cusp_stalled": co["cusp_stalled"],
                      "by_clipping": co["cusp_stalled_by_clipping"], "by_hover": co["cusp_stalled_by_hover"],
                      "hover": co["cusp_hover"], "warnings": co["warnings"],
                      "c": cm.correction.c.tolist(), "zk": zk, "dzt": dzt, "summary": R.refit_summary(co),
                      "per_step_clipped_sum": int(sum(co["clip_log"]["per_step"]["clipped"]))}
    rep["cusp"] = cusp
    rep["recovery_clip"] = {"flags": out["clip_log"]["flags"], "n_clipped": out["clip_log"]["n_clipped"],
                            "n_steps": out["clip_log"]["n_steps"], "hover": out["cusp_hover"],
                            "cusp_stalled": out["cusp_stalled"]}
    # the classification on constructed histories (40 steps; the window is the last 10)
    rows = (C.ZZ.double()[:, :1] / 260.0).numpy()            # (128, 1) depth rows
    rings0 = np.concatenate([[0.0], (C.RR.double()[0, 1:] / 21.9).numpy()])[None, :]      # r = 0 on the axis
    one = np.ones(40)
    hov = {}
    e1 = T.parse("0.3 * sqa(rh) + 0.2 * tanh(zt * 1.0)")
    hov["sqa_rh_at_r0"] = R.cusp_hover_statistics(e1, np.stack([0.3 * one, 0.2 * one, one], 1), rows, rings0)
    e2 = T.parse(f"0.6 * sqa(zt - {zk!r})")
    flip = zk + 1e-3 * np.where(np.arange(40) % 2 == 0, 1.0, -1.0)           # back and forth across the row
    hov["sign_flipping"] = R.cusp_hover_statistics(e2, np.stack([0.6 * one, flip], 1), rows, rings0)
    hov["parked_exactly"] = R.cusp_hover_statistics(e2, np.stack([0.6 * one, zk * one], 1), rows, rings0)
    sweep = zk + dzt * np.linspace(-1.6, 1.6, 40)                            # a contour moving steadily through cells
    hov["contour_sweeping"] = R.cusp_hover_statistics(e2, np.stack([0.6 * one, sweep], 1), rows, rings0)
    jitter = zk + 0.0025 + 2e-4 * np.sin(np.arange(40) * 2.1)                # stagnating 0.05 row spacings from a row
    hov["stagnating_near_zero"] = R.cusp_hover_statistics(e2, np.stack([0.6 * one, jitter], 1), rows, rings0)
    far = zk + dzt / 2 + 2e-4 * np.sin(np.arange(40) * 2.1)                  # the same jitter, mid-way between rows
    hov["stagnating_between_rows"] = R.cusp_hover_statistics(e2, np.stack([0.6 * one, far], 1), rows, rings0)
    hov["dead_zero"] = R.cusp_hover_statistics(T.parse("0.6 * sqa(zt * 0.0)"), np.stack([0.6 * one, 0.0 * one], 1),
                                               rows, rings0)
    rep["hover_unit"] = hov
    rep["hover_constants"] = [R.CUSP_EPS_REL, R.HOVER_STAGNATION]

    # S4: the tail criterion of a closed-form baseline; PREVIEW on the legacy formula (not the baseline of record) ------
    rep["legacy"] = None
    ck = __import__("sfm.paths", fromlist=["x"]).PION_RESULTS_DIR / "new3_std_n3.pt"
    if ck.exists():
        import hashlib
        from sfm.families import build_variant, load_legacy_core
        core, _logA = load_legacy_core("cpu")
        std = build_variant("legacy_centre", core, None, device="cpu", dtype=torch.float64)
        ext = build_variant("legacy_centre", core, None, device="cpu", dtype=torch.float64,
                            grid=R.extended_ring_grid(std.grid))
        h = hashlib.sha256(ck.read_bytes()).hexdigest()
        label = "LEGACY component formula (preview) - not the refitted baseline of record"
        rec = R.tail_criterion_for_baseline(std, ext, baseline_hash=h, label=label, reference_kind="legacy_preview")
        cd = R.continued_log_density(std, ext, torch.log(torch.tensor([1.0, 20.0], dtype=torch.float64)))
        wrong = None
        try:
            other_model = build_variant("legacy_centre", core, None, device="cpu", dtype=torch.float64,
                                        grid=R.extended_ring_grid(std.grid))
            with torch.no_grad():
                other_model.provider.coef.mul_(1.05)
            R.tail_criterion_for_baseline(std, other_model, baseline_hash=h, label=label)
        except ValueError as err:
            wrong = str(err)
        (tmp / "legacy_tail_criterion.json").write_text(json.dumps(rec))
        import os as _os
        if _os.environ.get("SFM_SR_PREVIEW_OUT"):
            Path(_os.environ["SFM_SR_PREVIEW_OUT"]).write_text(json.dumps(rec))
        from sfm.sr import checks as K
        K.verify_tail_criterion(rec, h)
        certs = {eq: A.certify_finalist(eq, tail_criterion=rec, baseline_hash=h, baseline_frozen=True, stage2=True)
                 for eq in ("-0.3 * tanh(zt - 2.0) - 0.1 * l1p(rh)", "-0.3 * tanh(zt - 2.0) + 0.1 * l1p(rh)",
                            "0.3 * tanh((zt - 2.8) * 3.0) - 0.1 * l1p(rh)",
                            "-0.104 * zt - 0.0064 * sin(zt * 16.3) - 0.1 * l1p(rh)")}
        # C1 against the reference with delta = 0: the legacy model against itself, and a perturbed copy as "C1"
        c1_same = R.c1_against_reference(std, ext, rec, baseline_hash=h, c1_hash="c1-identical", stage2=True)
        pert_std = build_variant("legacy_centre", core, None, device="cpu", dtype=torch.float64)
        pert_ext = build_variant("legacy_centre", core, None, device="cpu", dtype=torch.float64,
                                 grid=R.extended_ring_grid(std.grid))
        with torch.no_grad():
            for mdl in (pert_std, pert_ext):
                mdl.provider.coef.mul_(1.02)
        c1_pert = R.c1_against_reference(pert_std, pert_ext, rec, baseline_hash=h, c1_hash="c1-perturbed")
        # fallback (PLAN section 20): the legacy formula as the Track A baseline for PySR - what the sr modules need
        from sfm.sr import targets as TG
        from test_train import make_showers
        cm = build_variant("legacy_centre", core, _logA, device="cpu")       # float32, with the acceptance template
        few = make_showers(24, 5, torch.device("cpu"))
        fs = TG.fisher_scores(cm, few, [0, 1, 2], K=2, batch=12)
        corr = R.CorrectedModel(cm, R.expression_correction("0.1 * tanh(zt - 1.0)"))
        with torch.no_grad():
            lp = corr(few.ev["lnp"][:4])
        sub = R.SubstitutedProvider(cm.provider, {cm.provider.names[0]: "0.3 * tanh(x * 2.0)"})
        raw_legacy = __import__("sfm.legacy", fromlist=["x"]).shapelab.build_final(
            __import__("sfm.legacy", fromlist=["x"]).C, "pion", str(ck.parent), 0.0, 1.0, metric="std")[0]
        fallback = {"fisher_shape": list(fs["fisher"].shape), "fisher_finite": bool(np.isfinite(fs["fisher"]).all()),
                    "fisher_positive": bool((fs["fisher"].mean(0) > 0).all()),
                    "corrected_shape": list(lp.shape), "corrected_finite": bool(torch.isfinite(lp).all()),
                    "corrected_sum": float(lp.exp().sum((1, 2)).mean()), "k_total": corr.n_params(),
                    "k_equation": corr.n_correction(), "provider_names": len(cm.provider.names),
                    "substituted_k": [cm.provider.n_params(), sub.n_params()],
                    "has_components": hasattr(cm, "components") and hasattr(cm, "grid"),
                    "raw_legacy_has_components": hasattr(raw_legacy, "components"),
                    "raw_legacy_has_provider": hasattr(raw_legacy, "provider"),
                    "raw_legacy_type": type(raw_legacy).__name__}
        rep["legacy"] = {"record": {k: rec[k] for k in ("label", "baseline_hash", "criterion", "record_hash",
                                                         "covers_r_max", "note", "momenta_GeV", "density", "n_depths",
                                                         "z_range_mm", "reference_kind", "schema")},
                         "bytes": len(json.dumps(rec)),
                         "r_range": [rec["r_nodes_mm"][0], rec["r_nodes_mm"][-1]], "n_r": len(rec["r_nodes_mm"]),
                         "radial": {k: rec["radial"][k] for k in ("baseline_max", "baseline_max_at",
                                                                  "baseline_max_per_momentum", "fraction_above_limit",
                                                                  "baseline_satisfies_limit", "baseline_monotone")},
                         "radial_sign_changes_per_momentum": np.array(rec["radial"]["sign_changes"]).sum(1).tolist(),
                         "depth_sign_changes_per_momentum": np.array(rec["depth"]["sign_changes"]).sum(1).tolist(),
                         "depth": {k: rec["depth"][k] for k in ("z90_mm", "baseline_max", "baseline_max_at",
                                                                 "baseline_falls_everywhere", "n_rising_cells",
                                                                 "baseline_max_per_momentum", "rising_regions")},
                         "match_error": cd["match_error"], "shape": list(cd["log_rho"].shape),
                         "r_max": float(cd["r_mm"][-1]), "wrong_model": wrong, "text": K.format_tail_criterion(rec),
                         "depth_rising_stretches_per_momentum": np.array(rec["depth"]["rising_stretches"]).sum(1).tolist(),
                         "certify": {eq: {"certified": c["certified"], "reasons": c["reasons"],
                                          "audit_certified": c["audit_certified"],
                                          "radial": c["tail"]["radial"]["passed"], "depth": c["tail"]["depth"]["passed"],
                                          "depth_absolute": c["tail"]["depth"]["would_pass_absolute_rule"],
                                          "sign": c["tail"]["sign_changes"]["passed"],
                                          "sign_depth": c["tail"]["sign_changes"]["depth"],
                                          "stretches": c["tail"]["rising_stretches"]["depth"],
                                          "stretches_enforced": c["tail"]["rising_stretches"]["enforced"],
                                          "stretch_text": c["tail"]["rising_stretches"]["text"],
                                          "sign_text": c["tail"]["sign_changes"]["text"]}
                                     for eq, c in certs.items()},
                         "c1_same": {k: c1_same[k] for k in ("passed", "reasons", "text", "tested_baseline_hash")},
                         "c1_same_points": [c1_same["depth"]["n_reference_rising"], c1_same["depth"]["n_violations"]],
                         "c1_pert": {"passed": c1_pert["passed"], "n_reasons": len(c1_pert["reasons"]),
                                     "kind": c1_pert["table"]["reference_kind"], "text": c1_pert["text"],
                                     "depth_violations": c1_pert["depth"]["n_violations"],
                                     "radial_violations": c1_pert["radial"]["n_violations"]},
                         "fallback": fallback}

    # trajectory substitution -------------------------------------------------------------------------------------
    prov = PolyProvider(["a", "b"], {"a": 3, "b": 1}, init={"a": [0.1, 0.2, 0.3, 0.4], "b": [1.0, -0.5]})
    sub = R.SubstitutedProvider(prov, {"a": "0.3 * tanh(x * 2.0)"})
    raw0, raw1 = prov(lnp), sub(lnp)
    x = prov.x(lnp)
    rep["subst"] = {"k_before": prov.n_params(), "k_after": sub.n_params(),
                    "a_diff": float((raw1[:, 0] - 0.3 * torch.tanh(2.0 * x)).abs().max()),
                    "b_diff": float((raw1[:, 1] - raw0[:, 1]).abs().max()),
                    "exprs": {k: T.to_string(v) for k, v in sub.current_exprs().items()}}
    try:
        R.register_refit(out)
        rep["register"] = "no error"
    except NotImplementedError as err:
        rep["register"] = str(err)
    rep["registry_imported"] = "sfm.registry" in sys.modules
    rep["monomials"] = {str(k): R.c2_monomials(k) for k in (1, 3, 5, 7, 20, 40)}
    try:
        R.PolyControl(0)
        rep["poly0"] = "no error"
    except ValueError as err:
        rep["poly0"] = str(err)

    # training K of anchor-paired refits (Gate 1, Track A, finding B1) ---------------------------------------------
    from sfm.sr import anchor as AN
    kp = {}
    anchor_rec = {"k_train": 4, "fit_config": {"steps": 4000, "lr": 0.003, "lr_end": 0.0002, "batch": 64,
                                               "k_train": 4, "fold": "iid", "k_val": 1, "eval_every": 500,
                                               "selection": "last", "ema_decay": None, "smooth": 0.0,
                                               "weight_decay": 0.0, "seed": 0, "name": "anchor", "clip": 5.0,
                                               "val_seed": 12345, "val_batch": 128, "fold_rng": "dedicated",
                                               "deterministic": False}}
    pcfg = AN.paired_fit_config(anchor_rec, name="sr_pair", steps=6, lr=0.01, lr_end=0.001, seed=3,
                                out_dir=str(tmp / "sr_pair"), eval_every=3)
    kp["paired_cfg"] = {"k_train": pcfg.k_train, "batch": pcfg.batch, "steps": pcfg.steps, "seed": pcfg.seed,
                        "name": pcfg.name, "fold": pcfg.fold, "selection": pcfg.selection}
    for key, kw in (("override_k", {"k_train": 16}), ("override_fold", {"fold": "stratified"})):
        try:
            AN.paired_fit_config(anchor_rec, name="x", steps=1, lr=0.01, lr_end=0.001, **kw)
            kp[key] = "no error"
        except TypeError as err:
            kp[key] = str(err)
    fresh = lambda: R.CorrectedModel(BaseMap(), R.expression_correction(START_EQ))   # noqa: E731
    wrong = train.FitConfig(steps=6, lr=0.01, lr_end=0.001, batch=64, k_train=1, k_val=1, eval_every=3,
                            name="sr_wrong_k", out_dir=str(tmp / "sr_wrong_k"))
    try:
        R.fit_candidate(fresh(), tr, va, wrong, label="x", synthetic=True, log=None, anchor_k_train=4)
        kp["mismatch"] = "no error"
    except R.KMismatch as err:
        kp["mismatch"] = str(err)
    kp["nothing_trained_on_mismatch"] = not (tmp / "sr_wrong_k").exists()
    ok = R.fit_candidate(fresh(), tr, va, pcfg, label="paired", synthetic=True, log=None, anchor_k_train=4)
    kp["paired"] = {"k_pairing": ok["k_pairing"], "comparable": ok["comparable_with_anchor"],
                    "summary": R.refit_summary(ok), "warnings": ok["warnings"]}
    ctl = R.fit_candidate(fresh(), tr, va, wrong, label="k1 arm", synthetic=True, log=None, anchor_k_train=4,
                          k_matched_control="C1_k1")
    kp["matched_control"] = {"k_pairing": ctl["k_pairing"], "comparable": ctl["comparable_with_anchor"],
                             "warnings": ctl["warnings"], "summary": R.refit_summary(ctl)}
    os.environ[R.ENV_ALLOW] = "1"                           # as on the machine of record: the anchor's K is mandatory
    try:
        R.fit_candidate(fresh(), tr, va, wrong, label="x", log=None)
        kp["real_without_anchor_k"] = "no error"
    except R.KMismatch as err:
        kp["real_without_anchor_k"] = str(err)
    finally:
        os.environ.pop(R.ENV_ALLOW, None)
    kp["legacy_call"] = out.get("k_pairing")                # the synthetic recovery above: no anchor given
    rep["k_pairing"] = kp

    # fixed (dead) rows --------------------------------------------------------------------------------------------
    from sfm.families.params import PolyProvider as PP

    class Sh(nn.Module):
        def __init__(self):
            super().__init__()
            self.names = ["mu", "dead", "w"]
            self.provider = None
            self.set_provider(PP(self.names, {"mu": 1, "dead": 0, "w": 0},
                                 init={"mu": [1.0, 0.3], "dead": [13.9], "w": [0.0]}))

        def set_provider(self, prov):
            self.provider = prov
            return self

        def n_params(self):
            return int(self.provider.n_params())

        def forward(self, lnp):
            raw = self.provider(lnp)
            z0 = 260.0 * raw[:, 0, None, None]
            wd = 260.0 * torch.exp(raw[:, 2, None, None] + 1e-5 * raw[:, 1, None, None])   # "dead": 1e-5 leverage
            logit = -0.5 * ((C.ZZ[None] - z0) / wd) ** 2 - C.RR[None] / 80.0
            return F.log_softmax(logit.reshape(len(lnp), -1), 1).reshape(len(lnp), C.N_Z, C.N_R)

    def drift(fixed):
        torch.manual_seed(0)
        mod = Sh()
        if fixed:
            R.fix_rows(mod, ["dead"])
        c0 = mod.provider.coef.detach().clone()
        cfg_d = train.FitConfig(steps=40, lr=0.01, lr_end=0.001, batch=64, k_train=1, k_val=1, eval_every=20,
                                name="sr_dead" + ("_fixed" if fixed else ""),
                                out_dir=str(tmp / ("sr_dead" + ("_fixed" if fixed else ""))))
        train.fit(mod, tr, va, cfg_d, log=None)
        d = (mod.provider.coef.detach() - c0).abs()
        return {"dead": float(d[1, 0]), "mu": float(d[0].max()), "k": mod.n_params(),
                "names": list(mod.provider.names),
                "n_fixed": mod.provider.n_fixed() if fixed else 0,
                "wrapped": type(mod.provider).__name__}
    rep["fixed_rows"] = {"free": drift(False), "fixed": drift(True)}
    try:
        R.fix_rows(Sh(), ["nope"])
        rep["fixed_rows"]["unknown"] = "no error"
    except KeyError as err:
        rep["fixed_rows"]["unknown"] = str(err)
    Path(out_json).write_text(json.dumps(rep))


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sr_refit")
    out = tmp / "report.json"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", SFM_ALLOW_CPU="1")   # CPU unit test
    env.pop("SFM_SR_REFIT_ALLOWED", None)
    code = (f"import sys; sys.dont_write_bytecode = True; sys.path[:0] = [{str(MARTIN / 'src')!r}, {str(MARTIN)!r}, "
            f"{str(HERE)!r}]; import test_sr_refit as M; M._cpu_suite({str(out)!r}, {str(tmp)!r})")
    proc = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-6000:]
    return json.loads(out.read_text())


def test_model_construction(suite):
    r = suite["construct"]
    assert suite["freeze_default"] is False                           # PLAN: all constants trainable
    assert r["shape"] == [3, 128, 32] and r["dtype"] == "torch.float32" and r["c_dtype"] == "torch.float64"
    assert all(abs(s - 1.0) < 1e-5 for s in r["sum"]) and r["max_diff"] < 1e-5
    assert r["k"] == 3 and r["params"] == ["correction.c"]            # all constants of the equation, nothing else
    assert np.allclose(r["x"], r["x_ref"], atol=1e-6) and r["f_ref_diff"] < 1e-12


def test_constants_are_recovered(suite):
    r = suite["recovery"]
    assert "H200" in r["refused_without_flag"]                         # no refit on the laptop without the flag
    c = r["c"]
    assert c[0] == pytest.approx(0.8, abs=0.06) and c[1] == pytest.approx(1.5, abs=0.15) \
        and c[2] == pytest.approx(-1.5, abs=0.15), c
    assert r["nll_fit"] < r["nll0"] - 1e-3 and abs(r["nll_fit"] - r["nll_true"]) < 2e-3, r
    assert r["out"]["fit"]["skipped_loss"] == 0 and r["out"]["fit"]["skipped_grad"] == 0
    assert r["out"]["k"] == 3 and r["out"]["registered"] is False and r["out"]["synthetic"] is True
    assert r["grad_check"] == {"loss_finite": True, "gradients_finite": True, "unused_parameters": 0,
                               "n_parameters": 1}


def test_refitted_equation_is_audited_again(suite):
    r = suite["recovery"]
    assert r["out"]["audit_passed"] is True and r["audit_status"] == ["safe", "certified"]
    assert r["out"]["expr_start"] == "0.5 * tanh((zt * 1.0) + -1.0)"
    from sfm.sr import translate as T
    e = T.from_dict(r["out"]["expr_refit_dict"])
    assert T.constants(e) == pytest.approx(r["c"]) and T.to_string(e) == r["out"]["expr_refit"]
    assert "audit_refit=PASS" in r["summary"]


def test_controls(suite):
    r = suite["controls"]
    assert r["c2_zero_start_diff"] < 5e-6 and r["c2_k"] == 3            # zero start: the baseline (float32 rounding)
    assert r["c2_exponents"] == [[1, 0, 0], [0, 1, 0], [2, 0, 0]]
    assert r["c2_nll_fit"] < suite["c2"]["nll_start"] - 1e-3            # the control does fit something
    assert r["c2_nll_fit"] > suite["recovery"]["nll_fit"]              # 3 polynomial constants do not reach the truth
    assert r["c2_expr"].startswith("tanh(") and "sqa(rh)" in r["c2_expr"] and "zt" in r["c2_expr"]
    assert r["c1_trainable"] == [True] and r["c1_is_copy"]


def test_registered_c2_is_tanh_of_the_polynomial(suite):
    """User decision S1 (PLAN 17.11): tanh(polynomial) is the governing C2 everywhere; the plain polynomial is an
    optional diagnostic row with its audit verdict printed beside it."""
    r = suite["c2"]
    assert r["default_bounded"] == [True, True, True]                   # control_c2 and PolyControl default
    assert r["tree_diff"] < 1e-12 and r["tanh_diff"] < 1e-12            # f = tanh(sum c u^a v^b x^c)
    u0, u1, v0, v1 = r["uv_range"]
    assert -1.0 < u0 < -0.98 and 0.98 < u1 < 1.0 and -1.0 < v0 < v1 < 1.0   # rescaled to [-1, 1] on the data box
    gov, dia = r["out"], r["out_plain"]
    assert gov["role"] == "control" and gov["governing"] is True and gov["control_label"] == r["labels"][0]
    assert gov["k"] == 3 and gov["k_equation"] == 3 and gov["registered"] is False
    v = gov["audit_verdict"]
    assert v["passed"] and v["certified"] and v["magnitude"] == "certified" and v["H_upper"] <= 1.0 + 1e-9
    assert not v["violates_extended_box_bound"] and gov["audit_passed"] is True and gov["expr_refit"].startswith("tanh(")
    assert r["after"]["verdict"] == v and r["after"]["k"] == 3 and r["label"] == r["labels"][0]
    # the plain polynomial: refused as the governing control, accepted as a diagnostic row, verdict beside it
    assert "role='diagnostic'" in r["refused_plain"] and "not a candidate" in r["refused_candidate"]
    assert dia["role"] == "diagnostic" and dia["governing"] is False and dia["control_label"] == r["labels"][1]
    assert dia["audit_verdict"]["domain"] == "safe" and not dia["expr_refit"].startswith("tanh(")
    assert dia["audit_verdict"]["violates_extended_box_bound"] is True  # on this problem it leaves the bound
    rep = r["report"]
    assert rep["governing"]["used_for"] == "Delta(SR) - Delta(C2)" and rep["governing"]["audit_passed"]
    assert rep["diagnostic"]["used_for"].startswith("nothing") and rep["diagnostic"]["violates_extended_box_bound"]
    assert rep["warnings"] == [] and len(rep["text"].splitlines()) == 2
    assert "governing" in rep["text"].splitlines()[0] and "diagnostic" in rep["text"].splitlines()[1]
    assert "audit: FAIL" in rep["text"].splitlines()[1] and "audit: pass" in rep["text"].splitlines()[0]
    assert all("must come from" in m for m in r["mixups"])              # roles cannot be swapped in the report
    # by form: any coefficients pass; an unbounded polynomial with moderate coefficients does not
    b, w = r["bounded"], r["wild"]
    assert b["passed"] and b["certified"] and b["H_upper"] <= 1.0 + 1e-9 and r["bounded_k"] == 5
    assert r["bounded_zero_start_diff"] < 5e-6 and r["bounded_label"] == r["labels"][0]
    assert w["magnitude"] == "failed" and w["violates_extended_box_bound"] and r["wild_label"] == r["labels"][1]
    assert "registered control" in r["labels"][0] and "not used for Delta(SR) - Delta(C2)" in r["labels"][1]


def test_finalist_certificate_is_computed_on_the_refitted_constants(suite):
    """User confirmation 2 and decision S4: the proven bound, the domain check and the tail check (under the
    criterion record of the baseline, bound to its hash) are re-run after the refit."""
    r = suite["recovery"]
    f = r["finalist"]
    assert r["out"]["finalist_certified"] is True and f["certified"] and f["reasons"] == []
    assert f["status"] == "certified" and f["require_certified"] is True and f["stage"] == "after refit"
    assert f["tail"]["evaluated"] and f["tail"]["passed"] and f["tail"]["radial"]["passed"] and f["tail"]["depth"]["passed"]
    assert f["tail"]["radial"]["rule"] == "loglog_slope_le_limit" and f["baseline_hash"] == "hash-of-steep"
    assert f["tail"]["depth"]["rule"] == "inherit_reference" and f["tail"]["sign_changes"]["enforced"] is False
    assert f["tail_criterion_hash"] == r["steep_hash"] and "superseded" in r["old_arg"]
    # the baseline was refitted jointly: the model side came from the table of the refitted baseline, the bound
    # from the fixed reference
    assert r["table_calls"] == ["BaseMap"] and "table of the refitted baseline" in f["tail"]["model_side"]
    assert f["reference"]["kind"] == "track_a_finalist" and f["reference"]["measured_table"] is not None
    assert not r["blind"]["certified"] and "no slope table of the refitted baseline" in " ".join(r["blind"]["reasons"])
    assert r["out"]["audit_certified"] is True and r["out"]["audit_verdict"]["certified"] is True
    from sfm.sr import translate as T
    e = T.from_dict(r["out"]["expr_refit_dict"])                        # the certificate is of THESE constants
    assert T.constants(e) == pytest.approx(r["c"]) and T.constants(e) != [0.5, 1.0, -1.0]
    assert "finalist_certified=True" in r["summary"] and "certified=True" in r["summary"]
    # the same refitted constants against a reference that falls more slowly in depth: the correction's rise
    # (0.8 * 1.5 / 260 = 0.0046 / mm at z' = 263 mm, beyond z_90 at low momentum) beats -0.004 / mm, so the model
    # rises where the reference falls -> no certificate
    s = r["slow"]
    assert not s["certified"] and s["audit_certified"] and "depth tail" in s["reasons"][0]
    assert s["depth"]["worst"]["bound"] == 0.0 and s["depth"]["worst"]["reference"] == pytest.approx(-0.004)
    assert s["depth"]["model_max_dz_per_mm"] == pytest.approx(-0.004 + r["c"][0] * r["c"][1] / 260.0, abs=2e-4)


def test_stripped_gauge_term_is_traceable_end_to_end_and_never_in_k(suite):
    """User decision S3: constants of stripped pure-x terms are neither trained nor counted; every stripped term is
    logged with its text, constants and stage - before the refit, before translation, after the refit."""
    r = suite["trace"]
    pre = r["pre"]
    assert pre["stage"] == "before refit" and pre["k"] == 3 and pre["k_as_written"] == 5 and pre["k_stripped"] == 2
    assert [t["term"] for t in pre["stripped_gauge_terms"]] == ["+ 3.0 * x", "+ 7.0"]
    assert [t["constants"] for t in pre["stripped_gauge_terms"]] == [[3.0], [7.0]]
    # the model: three trainable numbers, none of them 3.0 or 7.0
    assert r["n_param_elements"] == 3 and len(r["c"]) == 3 and 3.0 not in r["c"] and 7.0 not in r["c"]
    assert [m["stage"] for m in r["module_records"]] == ["before translation"] * 2
    out = r["out"]
    assert out["k"] == 3 and out["k_equation"] == 3 and out["k_as_written"] == 5 and out["warnings"] == []
    assert out["dropped_gauge_terms"] == ["+ 3.0 * x", "+ 7.0"]
    stages = [t["stage"] for t in out["stripped_gauge_terms"]]
    assert stages == ["before refit", "before refit", "before translation", "before translation"]
    assert [t["term"] for t in out["stripped_gauge_terms"]] == ["+ 3.0 * x", "+ 7.0"] * 2
    assert all(t["constants"] in ([3.0], [7.0]) for t in out["stripped_gauge_terms"])
    # the post-refit audit record carries the same trail, counts k without them, and finds nothing new to strip
    a = r["audit_refit"]
    assert a["stage"] == "after refit" and a["k"] == 3 and a["k_stripped"] == 0 and a["k_as_written"] == 3
    assert a["stripped_gauge_terms"] == out["stripped_gauge_terms"]
    assert " x" not in a["equation"] and "7.0" not in a["equation"] and a["equation"] == out["expr_refit"]
    assert len(r["refit_constants"]) == 3 and r["refit_constants"] == pytest.approx(r["c"])
    assert "stripped_gauge_terms=4" in r["summary"]
    assert any("differ from those of the pre-refit audit" in w for w in r["mismatch_warnings"])


def test_clip_counts_per_constant_and_per_step(suite):
    """User decision S5: the definitions, on synthetic gradient histories."""
    u = suite["clip_unit"]
    assert u["bouncing_on_cusp"]["definitions"] == ["clipped step", "cusp-stalled (run)", "driven by constant i",
                                                    "persistent (constant i)", "stalled (constant i)"]
    b = u["bouncing_on_cusp"]
    assert b["n_clipped"] == b["n_steps"] == b["per_step_len"] == 200 and b["driven_first"] == [[0], [0], [0]]
    c0, c1 = b["per_constant"]
    assert c0["n_driven"] == 200 and c0["longest_driven_run"] == 200 and c0["persistent"] and c0["stalled"]
    assert c0["net_over_path"] < 0.02 and c0["gradient_sign_flip_fraction_when_driven"] == 1.0
    assert c1["n_driven"] == 0 and not c1["persistent"] and not c1["stalled"]
    assert b["flags"] == {"persistent_clipping": True, "stalled": True, "cusp_stalled": True}
    assert u["bouncing_no_cusp"]["flags"] == {"persistent_clipping": True, "stalled": True, "cusp_stalled": False}
    m = u["moving"]                                                      # clipped all the way, but making progress
    assert m["flags"] == {"persistent_clipping": True, "stalled": False, "cusp_stalled": False}
    assert m["per_constant"][0]["net_over_path"] == pytest.approx(1.0)
    assert u["quiet"]["flags"] == {"persistent_clipping": False, "stalled": False, "cusp_stalled": False}
    assert u["quiet"]["n_clipped"] == 0
    s = u["short_burst"]                                                 # ten clipped steps are not persistent
    assert s["n_clipped"] == 10 and s["per_constant"][0]["longest_driven_run"] == 10 and not s["flags"]["persistent_clipping"]
    nf = u["nonfinite"]
    assert nf["n_no_backward"] == 1 and nf["n_nonfinite_gradient"] == 1 and nf["n_clipped"] == 198
    o = u["other_drives"]                                                # clipped, but not because of the cusp constant
    assert o["n_clipped"] == 200 and o["per_constant"][0]["n_driven"] == 0 and o["per_constant"][1]["n_driven"] == 200
    assert not o["flags"]["cusp_stalled"]
    assert suite["inside_sqa"] == [[False, True], [False, False, False], [True, False, False]]


def test_constant_parked_on_a_cusp_is_flagged_at_the_default_clip_norm(suite):
    """A fit whose optimum lies next to a kink of the gridded likelihood (truth 0.6 sqa(zt - z_k), z_k a grid row).
    The flag = persistent clipping OR the clip-independent classification "optimisation-stalling"."""
    c = suite["cusp"]
    d = c["default_clip"]                                                # the harness's clip norm 5: never clipped
    assert d["n_clipped"] == 0 and d["max_norm"] < 1.0 and not d["by_clipping"]
    assert d["by_hover"] is True and d["cusp_stalled"] is True           # ... and flagged all the same
    node = d["hover"]["nodes"][0]
    assert node["classification"] == "optimisation-stalling" and node["constants_inside"] == [1]
    assert "stagnation near u = 0" in node["reasons"][0] and node["share_of_steps_near_zero"] >= 0.5
    assert node["constants"][0]["stagnating"] and node["constants"][0]["net_over_path"] <= 0.5
    assert 0.0 < node["min_abs_u"] < node["eps"] == pytest.approx(1e-3 * node["scale_p90_abs_u"])
    assert node["min_abs_u_in_cell_gaps"] < 0.1 and node["median_gap_between_cell_values"] == pytest.approx(d["dzt"], rel=1e-6)
    assert node["fraction_exact_zero"] == 0.0 and 0.0 < node["fraction_near_zero"] < 0.02     # reported separately
    assert node["zero_locus"] == "contour" and node["cells_sign_flipping"] == 0
    assert abs(d["c"][1] - d["zk"]) < 0.01 and "cusp-stalled" in d["warnings"][0] and "cusp_stalled=True" in d["summary"]
    t = c["tight_clip"]                                                  # clip norm inside the range of the gradients
    assert t["n_clipped"] == t["n_steps"] == t["per_step_clipped_sum"] == 160 and t["by_clipping"] and t["cusp_stalled"]
    a_, c_ = t["per_constant"]
    assert c_["inside_sqa_argument"] and not a_["inside_sqa_argument"]
    assert c_["persistent"] and c_["stalled"] and c_["n_driven"] > 80 and c_["net_over_path"] < 0.25


def test_cusp_flag_is_a_review_trigger_not_a_rejection(suite):
    """PLAN section 20, item 7: a flagged candidate keeps its audit verdict; it carries ``requires_fable_review``
    with the reason and the material for the review (parameter traces, loss history)."""
    c = suite["cusp"]
    for name in ("default_clip", "tight_clip"):
        d = c[name]
        assert d["cusp_stalled"] and d["review"] is True and len(d["review_reasons"]) >= 1
        assert d["audit_passed"] is True and d["audit_certified"] is True and d["registered"] is False   # untouched
        assert "REQUIRES_FABLE_REVIEW (diagnostic trigger, not a rejection)" in d["summary"]
        assert d["material_keys"] == ["constant_gradients", "constants", "gradient_norm", "loss_history", "note", "step"]
        assert d["material_n"][0] == d["material_n"][1] == 160 and d["material_n"][2] == 2
    assert "cusp-stall flag (clip-independent)" in c["default_clip"]["review_reasons"][0]
    assert any("cusp-stall flag (clipping)" in x for x in c["tight_clip"]["review_reasons"])
    for name in ("contour_between_rows", "no_cusp_in_grid", "sqa_of_rh"):
        assert c[name]["review"] is False and c[name]["review_reasons"] == [] and "REQUIRES" not in c[name]["summary"]
    src = (MARTIN / "src" / "sfm" / "sr" / "audit.py").read_text() + (MARTIN / "src" / "sfm" / "sr" / "checks.py").read_text()
    assert "cusp_stalled" not in src and "requires_fable_review" not in src   # no audit or check reads the flag


def test_structural_zeros_are_reported_not_flagged(suite):
    """sqa(rho) towards r = 0, a zero contour of sqa(zeta - c) between rows, an argument without a zero."""
    c = suite["cusp"]
    m = c["contour_between_rows"]                                        # the optimum lies mid-way between two rows
    node = m["hover"]["nodes"][0]
    assert m["cusp_stalled"] is False and not m["by_hover"] and m["warnings"] == []
    assert node["classification"] == "structural-spatial" and node["zero_locus"] == "contour"
    assert node["min_abs_u_in_cell_gaps"] > 0.3 and node["fraction_near_zero"] == 0.0 and node["min_abs_u"] > node["eps"]
    assert "no constant inside the argument stalls there" in node["reasons"][0]
    n = c["no_cusp_in_grid"]                                             # sqa(zt + 2): positive on the whole grid
    assert n["hover"]["nodes"][0]["classification"] == "no zero" and n["cusp_stalled"] is False and n["n_clipped"] == 0
    assert n["hover"]["nodes"][0]["min_abs_u"] > 1.0
    s = c["sqa_of_rh"]                                                   # a real fit with sqa(rh): nothing to flag
    assert s["cusp_stalled"] is False and s["hover"]["nodes"][0]["constants_inside"] == []
    assert s["hover"]["nodes"][0]["classification"] in ("no zero", "structural-spatial")
    r = suite["recovery_clip"]                                           # the smooth recovery run: no sqa at all
    assert r["n_steps"] == 300 and r["n_clipped"] == 0 and r["cusp_stalled"] is False and r["hover"]["nodes"] == []


def test_cusp_classification_on_constructed_histories(suite):
    h = suite["hover_unit"]
    assert suite["hover_constants"] == [1e-3, 0.5]
    a = h["sqa_rh_at_r0"]["nodes"][0]                                    # sqa(rho) evaluated AT r = 0
    assert a["fraction_exact_zero"] == pytest.approx(1 / 32) and a["zero_locus"] == "exact zeros"
    assert a["classification"] == "structural-spatial" and not h["sqa_rh_at_r0"]["stalling"]
    assert a["constants_inside"] == [] and "no trainable constant inside" in a["reasons"][0]
    f = h["sign_flipping"]["nodes"][0]                                   # the contour driven back and forth
    assert f["classification"] == "optimisation-stalling" and f["cells_sign_flipping"] == 32 * 5
    assert "late-step sign-flipping" in f["reasons"][0] and h["sign_flipping"]["stalling"]
    p_ = h["parked_exactly"]["nodes"][0]                                 # the constant exactly on a row value
    assert p_["classification"] == "optimisation-stalling" and p_["cells_parked_exactly"] == 32 * 5
    assert p_["fraction_exact_zero"] == pytest.approx(1 / 128) and "parked exactly on u = 0" in " ".join(p_["reasons"])
    s = h["contour_sweeping"]["nodes"][0]                                # moving steadily: every cell crossed once
    assert s["classification"] == "structural-spatial" and s["cells_sign_flipping"] == 0
    assert s["constants"][0]["net_over_path"] == pytest.approx(1.0) and not h["contour_sweeping"]["stalling"]
    g = h["stagnating_near_zero"]["nodes"][0]                            # jitter 0.05 row spacings from a row
    assert g["classification"] == "optimisation-stalling" and "stagnation near u = 0" in g["reasons"][0]
    assert g["fraction_exact_zero"] == 0.0 and g["fraction_near_zero"] == pytest.approx(1 / 128)
    b = h["stagnating_between_rows"]["nodes"][0]                         # the same jitter half a spacing away
    assert b["classification"] == "structural-spatial" and b["fraction_near_zero"] == 0.0
    z = h["dead_zero"]["nodes"][0]                                       # sqa(0 * zt): u = 0 everywhere, dead constant
    assert z["fraction_exact_zero"] == 1.0 and z["classification"] == "optimisation-stalling"


def test_tail_criterion_of_the_legacy_formula_preview(suite):
    """PREVIEW ONLY: the reference of record is the Track A finalist on the H200. Here the machinery is run on the
    legacy component formula, read-only: which rules follow, where the formula itself rises in depth beyond z_90,
    and which component does it."""
    r = suite["legacy"]
    if r is None:
        pytest.skip("legacy formula checkpoint not present")
    rec = r["record"]
    assert "LEGACY" in rec["label"] and rec["reference_kind"] == "legacy_preview" and rec["schema"].endswith("/2")
    assert len(rec["baseline_hash"]) == 64 and rec["covers_r_max"] and rec["momenta_GeV"] == [0.05, 0.1, 1.0, 5.0, 20.0, 30.0, 50.0]
    assert r["match_error"] < 1e-9 and "before the acceptance template" in rec["note"]   # exact continuation
    assert r["shape"] == [2, 128, 56] and 1400.0 < r["r_max"] < 1500.0 and r["r_range"][0] < 200.0 < r["r_range"][1]
    assert "does not continue the baseline" in r["wrong_model"] and r["bytes"] < 3_000_000
    ra = r["radial"]
    assert not ra["baseline_satisfies_limit"] and ra["baseline_monotone"] and -2.0 < ra["baseline_max"] < 0.0
    assert rec["criterion"]["radial"] == "monotone_and_no_flattening" and rec["criterion"]["depth"] == "inherit_reference"
    assert "rising_stretches(model) <= rising_stretches(reference)" in rec["criterion"]["stage2"]
    de = r["depth"]
    assert not de["baseline_falls_everywhere"] and de["n_rising_cells"] > 100 and len(de["z90_mm"]) == 7
    reg = {g["p_GeV"]: g for g in de["rising_regions"]}
    assert reg[0.05]["n_cells"] == 0 and reg[0.1]["n_cells"] == 0
    # which component, checkable against the physics: the track's Bragg rise before its range end at 1 GeV, the
    # end blob in the last row at 5 GeV, the widening shower beyond the grid radius at 20 GeV and above
    assert reg[1.0]["attribution"]["removed_by"] == ["track"] and 700.0 < reg[1.0]["z_range_mm"][0] < 770.0
    assert 700.0 < reg[1.0]["attribution"]["track_range_mm"] < 800.0 and reg[1.0]["r_range_mm"][1] < 250.0
    assert reg[5.0]["attribution"]["removed_by"] == ["end"] and reg[5.0]["z_range_mm"][0] > 1400.0
    for pm in (20.0, 30.0, 50.0):
        assert reg[pm]["attribution"]["removed_by"] == ["shower"] and reg[pm]["r_range_mm"][0] > 600.0
        assert reg[pm]["max_slope_per_100mm"] < 0.05
    assert reg[1.0]["attribution"]["energy_in_rising_cells_inside_grid"] < 2e-3
    assert "removed by leaving out: ['track']" in r["text"] and "3-D density" in r["text"]
    cert = r["certify"]
    falls, flat, rises, wiggle = (cert[k] for k in ("-0.3 * tanh(zt - 2.0) - 0.1 * l1p(rh)",
                                                      "-0.3 * tanh(zt - 2.0) + 0.1 * l1p(rh)",
                                                      "0.3 * tanh((zt - 2.8) * 3.0) - 0.1 * l1p(rh)",
                                                      "-0.104 * zt - 0.0064 * sin(zt * 16.3) - 0.1 * l1p(rh)"))
    # Stage 2 as decided (PLAN section 20, item 6): rising stretches per depth profile are enforced. The purely
    # falling correction that had more SIGN CHANGES than the reference in 6 of 392 profiles now passes:
    assert falls["certified"] and falls["radial"] and falls["depth"] and falls["stretches_enforced"]
    assert falls["stretches"]["n_profiles_exceeding"] == 0 and falls["stretches"]["n_profiles"] == 392
    assert falls["stretches"]["model_total"] <= falls["stretches"]["reference_total"] == sum(r["depth_rising_stretches_per_momentum"])
    sd = falls["sign_depth"]                                             # the diagnostic still shows them
    assert sd["n_profiles_exceeding"] == 6 and sd["model_total"] < sd["reference_total"] and not falls["sign"]
    assert "decides nothing" in falls["sign_text"] and "REQUIRED" in falls["stretch_text"]
    assert not falls["depth_absolute"]                                   # the absolute depth rule could never pass
    assert not flat["certified"] and not flat["radial"] and flat["depth"]
    assert not rises["certified"] and not rises["depth"]                 # rises where the reference falls or less
    # an oscillation inside the rising shoulders of the baseline (its slope is never positive): the audit and the
    # slope rules are met, the rising-stretch condition is not
    assert wiggle["audit_certified"] and wiggle["depth"] and wiggle["radial"] and not wiggle["certified"]
    assert wiggle["stretches"]["n_profiles_exceeding"] > 0 and "rising stretches (depth)" in " ".join(wiggle["reasons"])


def test_c1_is_tested_against_the_reference_with_a_zero_correction(suite):
    """PLAN section 20, item 4: one call, ``refit.c1_against_reference``."""
    r = suite["legacy"]
    if r is None:
        pytest.skip("legacy formula checkpoint not present")
    same = r["c1_same"]                                                  # the reference against itself: inherits all
    assert same["passed"] and same["reasons"] == [] and same["tested_baseline_hash"] == "c1-identical"
    assert r["c1_same_points"][0] == r["depth"]["n_rising_cells"] and r["c1_same_points"][1] == 0
    assert same["text"].splitlines()[0].endswith("PASS") and "rising stretches" not in same["text"].splitlines()[0]
    pert = r["c1_pert"]                                                  # all coefficients scaled by 1.02: another model
    assert pert["kind"] == "refitted_baseline" and isinstance(pert["passed"], bool)
    assert pert["passed"] == (pert["n_reasons"] == 0) and "C1 against the reference" in pert["text"]
    assert pert["passed"] == (pert["depth_violations"] == 0 and pert["radial_violations"] == 0)


def test_legacy_formula_as_fallback_baseline(suite):
    """PLAN section 20: if the Track A Stage-2 model does not pass Gate 1, the legacy formula is the baseline for
    PySR. Everything in sfm.sr works with it THROUGH ``sfm.families.build_variant("legacy_centre", ...)`` (the same
    map, with ``components``, ``grid`` and a swappable ``provider``); the object that ``sfm.legacy`` builds has
    none of the three and can only serve as the ``base`` of a ``CorrectedModel``."""
    r = suite["legacy"]
    if r is None:
        pytest.skip("legacy formula checkpoint not present")
    f = r["fallback"]
    assert f["has_components"] and f["provider_names"] > 20
    assert f["fisher_shape"] == [24, 3] and f["fisher_finite"] and f["fisher_positive"]      # targets.fisher_scores
    assert f["corrected_shape"] == [4, 128, 32] and f["corrected_finite"] and abs(f["corrected_sum"] - 1.0) < 1e-4
    assert f["k_equation"] == 2 and f["k_total"] == f["substituted_k"][0] + 2                # baseline k + equation k
    assert f["substituted_k"][0] == 101 and f["substituted_k"][1] < 101 + 2                  # legacy k = 101
    assert f["raw_legacy_has_components"] is False and f["raw_legacy_has_provider"] is False


def test_gauge_terms_are_stripped_and_float64_is_enforced(suite):
    """User confirmation 1: no float32 cancellation from a pure-x gauge term in the refit."""
    r = suite["hygiene"]
    assert r["k"] == 2 and r["dropped"] == ["+ 10000.0 * x", "+ 7.0"]   # k = 2 of 4: gauge constants not counted
    assert r["same"] == 0.0 and r["unstripped"] < 1e-5                  # the model is the same; float64 inside
    assert "does not change the model" in r["pure"] and "float64" in r["float32"]
    assert r["zero_cells"] == 128                                       # an exact zero of the sqa argument on the grid
    assert r["cusp_grad"]["loss_finite"] and r["cusp_grad"]["gradients_finite"]


def test_c2_monomials_exclude_what_the_softmax_cannot_see(suite):
    for k, mono in suite["monomials"].items():
        mono = [tuple(m) for m in mono]
        assert len(mono) == int(k) == len(set(mono))
        assert all(a + b >= 1 for a, b, c in mono)                     # no constant, no pure power of x
        deg = [a + b + c for a, b, c in mono]
        assert deg == sorted(deg)                                      # graded
    assert suite["monomials"]["5"] == [[1, 0, 0], [0, 1, 0], [2, 0, 0], [1, 1, 0], [1, 0, 1]]
    assert "k must be" in suite["poly0"]


def test_no_clamps_and_strict_mode(suite):
    assert "not finite" in suite["strict"] and suite["loose_has_nan"] is True
    assert suite["pole_audit"] == "unsafe_proven"                      # and the audit would have stopped it before
    assert suite["sqa_grad"]["gradients_finite"] is True
    src = (MARTIN / "src" / "sfm" / "sr" / "refit.py").read_text()
    code = "\n".join(line.split("#")[0] for line in src.split('"""')[2::2] for line in line.split("\n"))
    assert "nan_to_num(" not in code and ".clamp(" not in code and "clamp_min(" not in code


def test_trajectory_substitution(suite):
    r = suite["subst"]
    assert r["k_before"] == 6 and r["k_after"] == 6 - 4 + 2
    assert r["a_diff"] < 1e-6 and r["b_diff"] == 0.0 and list(r["exprs"]) == ["a"]


def test_registration_is_a_stub_and_registry_is_not_imported(suite):
    assert "stub" in suite["register"] and suite["registry_imported"] is False
    src = (MARTIN / "src" / "sfm" / "sr" / "refit.py").read_text()
    assert "import registry" not in src and "from .. import registry" not in src and "sfm.registry import" not in src


def test_refits_compared_with_the_anchor_are_trained_at_the_anchors_k(suite):
    """Gate 1, Track A, finding B1: the configuration of an anchor-paired refit takes its K from the anchor; another
    K is refused before anything is trained, unless a K-matched control is named - and then the result says that it
    is not comparable with the anchor. Outside synthetic tests the anchor's K is mandatory."""
    r = suite["k_pairing"]
    assert r["paired_cfg"] == {"k_train": 4, "batch": 64, "steps": 6, "seed": 3, "name": "sr_pair", "fold": "iid",
                               "selection": "last"}
    assert "recipe fields come from the anchor" in r["override_k"] and "cannot be set" in r["override_fold"]
    assert "k_train = 1" in r["mismatch"] and "k_train = 4" in r["mismatch"] and r["nothing_trained_on_mismatch"]
    p = r["paired"]
    assert p["comparable"] is True and p["k_pairing"]["k_train"] == 4 == p["k_pairing"]["anchor_k_train"]
    assert p["k_pairing"]["k_matched_control"] is None and "k_train=4 (anchor 4)" in p["summary"]
    assert not any("K-matched" in w for w in p["warnings"])
    c = r["matched_control"]
    assert c["comparable"] is False and c["k_pairing"]["k_matched_control"] == "C1_k1"
    assert any("comparable with its K-matched control 'C1_k1' only" in w for w in c["warnings"])
    assert "paired with C1_k1" in c["summary"]
    assert "anchor_k_train is required" in r["real_without_anchor_k"]
    assert r["legacy_call"]["anchor_k_train"] is None and r["legacy_call"]["comparable_with_anchor"] is None


def test_dead_rows_are_fixed_in_a_refit(suite):
    """Gate 1, finding B3 / B5: a row without leverage drifts under Adam (steps of the size of the learning rate
    from rounding-level gradients); ``refit.fix_rows`` keeps it at its value, exactly, and changes nothing else."""
    r = suite["fixed_rows"]
    assert r["free"]["dead"] > 1e-3                          # it does drift when left free ...
    assert r["fixed"]["dead"] == 0.0 and r["fixed"]["mu"] > 1e-4          # ... and not when fixed; the rest still fits
    assert r["fixed"]["k"] == r["free"]["k"] == 4 and r["fixed"]["n_fixed"] == 1
    assert r["fixed"]["names"] == ["mu", "dead", "w"] and r["fixed"]["wrapped"] == "FixedRows"
    assert "nope" in r["unknown"]
