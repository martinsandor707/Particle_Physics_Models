"""Export the regression targets of the PySR stage (PLAN.md section 7; design: ``src/sfm/sr/STATUS.md`` section 17).

ON THE MACHINE OF RECORD, from the clone root, through the launcher (output root outside the clone, machine tag,
file-access guard, 10 GB GPU-memory cap, 4 CPU threads - all from ``sfm.machine.startup`` and ``scripts/launch.sh``):

    SFM_OUT_ROOT=<out> SFM_USER_CACHE=<cache> shape-form-martin/scripts/launch.sh sr_targets \
        .venv/bin/python -B shape-form-martin/scripts/sr_targets.py --name pilot_v1 --teacher k64_pair \
        --anchor-run m2a_dist/A11k_s0 \
        --anchor-sha256 e0b97597155ae6d0cb93097cd8bcf4a270cf56007919fb2d968c9f03ebb6db65

What it reads: the anchor's ``model.pt`` (SHA-256 checked BEFORE it is unpickled; ``sfm.sr.anchor``), the teacher's
and the noise ensemble's member checkpoints, the acceptance template the anchor carries, and the TRAINING split of
the train/validation cache. It never loads the validation or the test split, opens no Parquet file, computes no
likelihood of any equation and WRITES NO REGISTRY ROW (``sfm.registry`` is not imported).

What it writes, under ``<out>/shape-form-martin/results/machines/<machine id>/runs/m3_sr/targets/<name>/``:
    residual.npz            target (iii): rows, Horvitz-Thompson weights, n_eff per slice, masks (schema of
                            ``sfm.sr.targets``; read by ``sfm.sr.search.load_target``)
    residual_null.npz       the same rows and weights with y := the seed-null (control C3)
    trajectory.npz          target (i): the SEARCHED rows only, weights = event fraction x Fisher diagonal at the
                            anchor's training K, no point below the lower momentum cut
    tail_criterion.json     the anchor's tail-slope reference record (``refit.tail_criterion_for_baseline``,
                            reference_kind "track_a_finalist", bound to the anchor's hash)
    fisher.npz              binned full Fisher matrices and the per-point diagonals (evidence for the row table)
    teacher_comparison.json (with --compare-teachers) map statistics of the alternative teachers and of the recipe
                            field (K = 64 fine-tune minus its K = 16 twin); maps only, no likelihood
    targets.json            metadata: SHA-256 of every input and output, the anchor's record (k_train), the teacher
                            definition and K check, slices, response, masks and counts, n_eff per slice, the row
                            table of target (i), the verification of decision S4 (does the unmodified anchor satisfy
                            the radial log-log slope <= -2 from 200 to 1500 mm), every location where the anchor's
                            depth slope is positive beyond z_90, machine tag, caps, guard state, git state, timings
    DONE.json               written last
An existing ``<name>`` is never overwritten (choose another name).

Duration and memory. Measured in the TEST COPY on the machine of record class, on stand-in inputs with the same
amount of work (``scripts/sr_smoke_inputs.py``; all 69,783 training events, 43 raw rows, K = 64): 186 s and 188 s in
total - response over 19.4 M hits 4.8 s, Fisher matrices 180 s (86 map evaluations per batch of 128, float64),
everything else under 2 s; peak GPU memory 0.81 GB (cap 10 GB), peak host memory 1.84 GB; one GPU job
(``sfm.gpulock``). Expected for the frozen finalist (44 rows, detector-frame halo, replication seed, teacher
comparison): 3 to 5 minutes. On a laptop CPU (4 threads) the response takes about a minute and the Fisher matrices
about 6 events per second.

DRY RUN (design evidence on a laptop CPU, never a number of record): ``--dry-run --dry-out <dir outside the
repository>`` with ``SFM_ALLOW_CPU=1`` in the environment; ``--max-events`` / ``--fisher-events`` subsample the
training events (seeded), ``--reuse-fisher <fisher.npz>`` takes the matrices of an earlier dry run on the same
events, ``--records-machine <id> --records-in repo`` reads a machine directory that was copied back into the working
copy. Every file of a dry run says ``"dry_run": true``; ``scripts/sr_pilot.py make-spec`` refuses such an export.

    CUDA_VISIBLE_DEVICES="" SFM_ALLOW_CPU=1 uv run python -B shape-form-martin/scripts/sr_targets.py --dry-run \
        --dry-out <scratch>/pilot_dry --records-machine <machine id> --records-in repo --fisher-events 4096
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from sfm import data as sfm_data  # noqa: E402
from sfm import gpulock, machine, paths, provenance, train  # noqa: E402
from sfm.sr import anchor as AN  # noqa: E402
from sfm.sr import operators as O  # noqa: E402
from sfm.sr import refit as RF  # noqa: E402
from sfm.sr import targets as TG  # noqa: E402

common = train.C
SCHEMA = "sfm.sr.targets_export/1"
STAGE = "m3_sr"
DEFAULT_REPLICA_RUN = "m2a_dist/A11k_s1"          # used only with the default anchor (seed columns of the row table)
DEFAULT_RECIPE_PAIRS = [("m2b_mlp/B2b_s0_x2", "m2b_mlp/B2a_s0_x2"), ("m2b_mlp/B2b_s1", "m2b_mlp/B2a_s1")]
T0 = time.time()


def log(msg: str) -> None:
    print(f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} [{time.time() - T0:7.1f}s] {msg}", flush=True)


def write_json(obj, path: Path) -> None:
    train.atomic_write_json(obj, path)


def _json(o):
    if isinstance(o, dict):
        return {str(k): _json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return _json(o.tolist())
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return paths.portable(o)
    return o


# ----------------------------------------------------------------------------------------------------------------------
# inputs
# ----------------------------------------------------------------------------------------------------------------------
def expand_members(run: str, runs_dir: Path, dev) -> list:
    """[(model, record)] of the independent maps behind ``run``: a plain run is one map; an ensemble run stands for
    its member runs, each loaded from its own checkpoint (hash compared with the one the ensemble recorded)."""
    f = AN.run_checkpoint(run, runs_dir)
    if not f.exists():
        raise FileNotFoundError(f"teacher run {run!r}: no checkpoint at {paths.portable(f)}")
    obj = torch.load(f, map_location="cpu", weights_only=False)
    meta = obj.get("meta") or {}
    spec = meta.get("model") or {}
    del obj
    if spec.get("factory") != "ensemble":
        return [AN.load_run_checked(run, runs_dir, dev)]
    kw = spec.get("kwargs") or {}
    if kw.get("include_mlp_std") or kw.get("log_weights") or kw.get("trainable_weights"):
        raise ValueError(f"{run}: only uniform ensembles of finished runs can serve as teacher or noise ensemble")
    recorded = meta.get("members") or {}
    out = []
    for m in kw.get("members") or []:
        want = (recorded.get(m) or {}).get("sha256")
        model, rec = AN.load_run_checked(m, runs_dir, dev, sha256=want)
        rec["member_of"] = run
        rec["hash_recorded_by_the_ensemble"] = want
        out.append((model, rec))
    if not out:
        raise ValueError(f"{run}: an ensemble without members")
    return out


def load_teacher(defn: dict, runs_dir: Path, dev, anchor_k: int) -> dict:
    members, noise = [], []
    for run in defn["members"]:
        members += expand_members(run, runs_dir, dev)
    for run in defn["noise"] or []:
        noise += expand_members(run, runs_dir, dev)
    ks = sorted({r["k_train"] for _, r in members})
    if ks != [defn["k_train"]]:
        raise ValueError(f"teacher {defn['name']!r}: its definition says k_train = {defn['k_train']}, the member "
                         f"checkpoints say {ks}")
    names = [r["run"] for _, r in members]
    if set(names) & {r["run"] for _, r in noise}:
        raise ValueError("a run is both a teacher member and a noise member")
    pairs = []
    for hi, lo in defn.get("shift") or []:                  # the recipe field: a K-shifted run minus its twin
        (mh, rh), (ml, rl) = AN.load_run_checked(hi, runs_dir, dev), AN.load_run_checked(lo, runs_dir, dev)
        if rh["k_train"] != defn["shift_to_k"] or rl["k_train"] != defn["k_train"]:
            raise ValueError(f"shift pair ({hi}, {lo}): trained at K = {rh['k_train']} and {rl['k_train']}, the "
                             f"definition says {defn['shift_to_k']} and {defn['k_train']}")
        pairs.append((mh, ml, rh, rl))
    k_eff = defn["k_effective"]
    rec = {"definition": defn, "members": [r for _, r in members], "noise_members": [r for _, r in noise],
           "n_members": len(members), "n_noise_members": len(noise),
           "noise_k_train": sorted({r["k_train"] for _, r in noise}),
           "shift_pairs": [{"to": rh, "from": rl} for _, _, rh, rl in pairs],
           "k_train": defn["k_train"], "k_effective": k_eff, "anchor_k_train": int(anchor_k),
           "teacher_k_matches_anchor": bool(k_eff == int(anchor_k)),
           "k_matched_by": ("training" if not pairs else "a transferred recipe field (first order; an assumption)")}
    if not rec["teacher_k_matches_anchor"]:
        rec["warning"] = (f"TRAINING-K MISMATCH: teacher trained at K = {defn['k_train']}, anchor at K = "
                          f"{anchor_k}. The residual contains the difference of the two training recipes "
                          "(STATUS.md section 17a); a refit at the anchor's K will not follow it.")
    return {"models": [m for m, _ in members], "noise_models": [m for m, _ in noise],
            "shift_models": [(mh, ml) for mh, ml, _, _ in pairs], "record": rec}


def recipe_shift(teacher: dict, slice_p) -> "np.ndarray | None":
    """(S, NZ, NR) mean over the pairs of ln rho(K-shifted run) - ln rho(its twin), or None without a shift."""
    if not teacher["shift_models"]:
        return None
    return np.mean([TG.slice_log_density(mh, slice_p) - TG.slice_log_density(ml, slice_p)
                    for mh, ml in teacher["shift_models"]], axis=0)


def poly_arrays(model):
    """(names, degrees, coef (P, D + 1) float64) of a polynomial provider, or None."""
    prov = getattr(model, "provider", None)
    if prov is None or not hasattr(prov, "coef") or not hasattr(prov, "mask"):
        return None
    mask = prov.mask.detach().cpu().double().numpy()
    coef = (prov.coef.detach().cpu().double() * prov.mask.detach().cpu().double()).numpy()
    return list(prov.names), (mask.sum(1) - 1).astype(int), coef


def core_models_float64(anchor, anchor_rec):
    """The anchor's core (its mixture of components BEFORE the acceptance template and without the detector-frame
    halo, which exists on the standard grid only) in float64 on the standard grid and on the grid extended to
    1500 mm - the pair ``refit.tail_criterion_for_baseline`` needs."""
    from sfm.families import build_variant
    from sfm.models import dist_factory

    kw = dict(anchor_rec.get("kwargs") or {})
    if anchor_rec.get("factory") != "component":
        raise ValueError("the tail record needs a component model (factory 'component')")
    core, _ = dist_factory.legacy_core()
    args = dict(shower_long=kw.get("shower_long", "plateau"), shower_long_kw=kw.get("shower_long_kw"),
                far=bool(kw.get("far", True)))
    sl = kw.get("shower_lat")
    if sl is not None:
        args["shower_lat"] = tuple(sl) if isinstance(sl, (list, tuple)) else sl
    variant = kw.get("variant", "survival_exact")

    def build(grid=None):
        prov = copy.deepcopy(anchor.provider).cpu()
        m = build_variant(variant, core, None, device="cpu", dtype=torch.float64, provider=prov, grid=grid, **args)
        return m.eval().requires_grad_(False)
    std = build()
    ext = build(RF.extended_ring_grid(std.grid))
    return std, ext


def full_map_tail_diagnostic(anchor, momenta, z90) -> dict:
    """Grid-only diagnostic of the FULL anchor map (core x acceptance template mixed with the detector-frame halo):
    not part of the reference record, which is the density before the template. Per momentum: the largest radial
    log-log slope of rho for r in [200, 700) mm, the number of (depth, radius) cells beyond z_90 where rho rises
    with depth, and the detector-halo share of the mass at r >= 200 mm."""
    dev = next(anchor.parameters()).device
    lnp = torch.log(torch.tensor(list(momenta), dtype=torch.float32, device=dev))
    with torch.inference_mode():
        logp = anchor(lnp).double().cpu()
        halo = None
        if getattr(anchor, "det_halo", None) is not None:
            th = anchor.theta(lnp)
            ld = th["logit_dh"].double().cpu()[:, None, None]
            halo = (torch.nn.functional.logsigmoid(ld) + anchor.det_halo().double().cpu()[None]).numpy()
    lrho = (logp - common.LOG_VOL.double().cpu()[None]).numpy()
    z, r = common.ZC.double().cpu().numpy(), common.RC.double().cpu().numpy()
    jr = np.flatnonzero(r >= 200.0)
    # only where the acceptance template is above the mask value of target (iii): elsewhere the slopes are the
    # template's (its floor of 1e-6 at the detector faces gives jumps of many nat between neighbouring cells)
    acc = torch.exp(anchor.logA.detach().double().cpu()).numpy() > TG.RESIDUAL_MASK_DEFAULTS["a_min"] \
        if hasattr(anchor, "logA") else np.ones(lrho.shape[1:], bool)
    out = []
    for j, p in enumerate(momenta):
        sl = np.diff(lrho[j][:, jr], axis=1) / np.diff(np.log(r[jr]))[None, :]
        ok_r = acc[:, jr][:, 1:] & acc[:, jr][:, :-1] & np.isfinite(sl)
        k = np.flatnonzero(z[:-1] > z90[j])
        dz = np.diff(lrho[j], axis=0)[k] / np.diff(z)[k, None]
        ok_z = acc[k] & acc[k + 1] & np.isfinite(dz)
        row = {"p_GeV": float(p), "cells": "acceptance template > 0.05 in both neighbours",
               "largest_radial_loglog_slope_200_700mm": float(sl[ok_r].max()) if ok_r.any() else None,
               "share_of_radial_slopes_above_minus2": float(np.mean(sl[ok_r] > -2.0)) if ok_r.any() else None,
               "rising_depth_cells_beyond_z90": int(np.sum(ok_z & (dz > 1e-5))),
               "largest_depth_slope_beyond_z90_per_100mm": float(100.0 * dz[ok_z].max()) if ok_z.any() else None,
               "depth_cells_beyond_z90": int(ok_z.sum())}
        if halo is not None:
            pm = np.exp(logp[j].numpy())
            row["detector_halo_share_of_mass_r_ge_200mm"] = float(np.exp(halo[j])[:, jr].sum() / pm[:, jr].sum())
            row["detector_halo_share_of_mass"] = float(np.exp(halo[j]).sum())
        out.append(row)
    return {"note": "full map on the standard grid (with the acceptance template and the detector-frame halo); a "
                    "diagnostic beside the reference record, which is the density before the template and "
                    "without the detector-frame halo", "per_momentum": out}


# ----------------------------------------------------------------------------------------------------------------------
# the export
# ----------------------------------------------------------------------------------------------------------------------
def run(a, out_dir: Path, tag, dev) -> dict:
    meta = {"schema": SCHEMA, "name": a.name, "dry_run": bool(a.dry_run),
            "not_of_record": bool(a.dry_run), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "machine": tag.to_dict(), "host_id": machine.host_id(), "caps": machine.caps(),
            "git": machine.git_state(), "pristine_mode": paths.pristine_mode(), "env": machine.env_record(),
            "registry_rows_written": 0, "splits_loaded": ["train"], "timings_s": {}, "files": {}}
    from sfm import guard
    meta["file_access_guard_active"] = guard.active()
    runs_dir = AN.machine_runs_dir(a.records_machine, a.records_in)
    meta["records"] = {"machine_id": runs_dir.parent.name, "in": a.records_in, "runs_dir": paths.portable(runs_dir)}
    if not a.dry_run and runs_dir.parent.name != tag.id:
        raise SystemExit(f"targets of record are built on the machine of record from its own runs: records of "
                         f"{runs_dir.parent.name}, live machine {tag.id} (use --dry-run for anything else)")

    # ---- anchor ------------------------------------------------------------------------------------------------
    ref = AN.AnchorRef(a.anchor_run, a.anchor_sha256)
    anchor, arec = AN.load_anchor(ref, runs_dir=runs_dir, device=dev)
    k_anchor = int(arec["k_train"])
    meta["anchor"] = arec
    log(f"anchor {ref.label()}: {arec['factory']}, k = {arec['n_params']}, trained at K = {k_anchor} on "
        f"{arec['trained_on']}")
    replica = None
    rep_run = a.replica_run or (DEFAULT_REPLICA_RUN if (a.anchor_run == AN.DEFAULT_ANCHOR_RUN and
                                                        not a.no_replica) else None)
    if rep_run:
        replica, rrec = AN.load_run_checked(rep_run, runs_dir, dev)
        rrec["role"] = "replication seed (seed columns of the row table only)"
        meta["replica"] = rrec

    # ---- teacher -----------------------------------------------------------------------------------------------
    if a.teacher.startswith("@"):                           # a definition file; "@out:<path>" = under the output root
        tf = a.teacher[1:]
        tf = paths.OUT_ROOT / tf[len("out:"):] if tf.startswith("out:") else Path(tf)
        defn = TG.resolve_teacher(json.loads(tf.read_text()))
        meta["teacher_definition_file"] = {"path": paths.portable(tf), "sha256": provenance.sha256_file(tf)}
    else:
        defn = TG.resolve_teacher(a.teacher)
    teacher = load_teacher(defn, runs_dir, dev, k_anchor)
    meta["teacher"] = teacher["record"]
    log(f"teacher {defn['name']}: {teacher['record']['n_members']} member(s) trained at K = {defn['k_train']}"
        + (f", shifted to K = {defn['shift_to_k']} by the recipe field of {len(defn['shift'])} pair(s)"
           if defn["shift"] else "") + f"; noise ensemble: {teacher['record']['n_noise_members']} member(s)"
        + ("" if teacher["record"]["teacher_k_matches_anchor"] else "   *** " + teacher["record"]["warning"]))

    # ---- training split (never validation, never test) -----------------------------------------------------------
    t = time.time()
    cache_file = sfm_data.cache_files()["trainval"]
    sets, _ = sfm_data.load_sets(("train",), device=dev)
    tr = sets["train"]
    del sets
    n_all = len(tr)
    meta["data"] = {"split": "train", "cache_file": paths.portable(cache_file),
                    "cache_sha256": provenance.sha256_file(cache_file), "events": n_all, "hits": int(len(tr.w)),
                    "p_min_GeV": float(tr.ev["p"].min()), "p_max_GeV": float(tr.ev["p"].max())}
    rng = np.random.default_rng([int(a.seed), 20261128])
    if a.max_events and a.max_events < n_all:
        idx = np.sort(rng.choice(n_all, int(a.max_events), replace=False))
        tr = tr.subset(idx)
        meta["data"]["subsampled_to_events"] = int(len(tr))
    p_ev = tr.ev["p"].detach().cpu().numpy().astype(np.float64)
    meta["timings_s"]["load"] = time.time() - t
    log(f"training split: {len(tr)} of {n_all} events, {len(tr.w)} hits on {dev}")

    # ---- slices and maps ---------------------------------------------------------------------------------------
    sid, slice_p = TG.event_slices(p_ev, a.n_slices)
    z_mm, r_mm = common.ZC.double().cpu().numpy(), common.RC.double().cpu().numpy()
    lb = TG.slice_log_density(anchor, slice_p)
    lt = np.stack([TG.slice_log_density(m, slice_p) for m in teacher["models"]])
    shift = recipe_shift(teacher, slice_p)
    if shift is not None:
        lt = lt + shift[None]
    ln = np.stack([TG.slice_log_density(m, slice_p) for m in teacher["noise_models"]]) \
        if teacher["noise_models"] else None
    a_bar = torch.exp(anchor.logA.detach().double().cpu()).numpy() if hasattr(anchor, "logA") else None
    meta["slices"] = [{"slice": s, "p_median_GeV": float(slice_p[s]), "x": float(O.x_of_p(slice_p[s])),
                       "events": int((sid == s).sum()), "p_lo_GeV": float(p_ev[sid == s].min()),
                       "p_hi_GeV": float(p_ev[sid == s].max())} for s in range(a.n_slices)]
    meta["acceptance_template"] = "the anchor's own (exp of its logA buffer)" if a_bar is not None else None

    # ---- response ----------------------------------------------------------------------------------------------
    t = time.time()
    est = TG.estimate_response(tr, sid, a.n_slices, K=a.k_response, seed=a.seed)
    meta["timings_s"]["response"] = time.time() - t
    meta["response"] = {"K": a.k_response, "seed": a.seed, "nnz": est["nnz"], "events_per_slice": est["n_events"],
                        "note": "K sets the Monte Carlo noise of the response only (a linear operator: no Jensen "
                                "term); the folded maps are the K -> infinity limit of the detector fold"}
    log(f"response at K = {a.k_response}: {est['nnz']} non-zero (slice, centre cell, cell) entries, "
        f"{meta['timings_s']['response']:.1f} s")

    # ---- target (iii) ------------------------------------------------------------------------------------------
    n_null = lt.shape[0] if ln is None else ln.shape[0]
    halves = TG.teacher_noise_halves(n_null) if n_null >= 2 else None
    res = TG.build_residual_target(
        lt, lb, slice_p, est["energy_w"], est["n_hits"], z_mm, r_mm, response=est["R"], a_bar=a_bar,
        n_per_slice=a.n_per_slice, gamma=a.gamma, halves=halves, seed=a.seed, noise_log_rho=ln,
        noise_m_eff=defn["m_eff"],
        meta={"export": a.name, "dry_run": bool(a.dry_run), "anchor": {"run": ref.run, "sha256": ref.sha256,
                                                                      "k_train": k_anchor},
              "teacher": {"name": defn["name"], "k_train": defn["k_train"], "k_effective": defn["k_effective"],
                          "shift": defn["shift"], "members": [r["run"] for r in teacher["record"]["members"]],
                          "k_matches_anchor": teacher["record"]["teacher_k_matches_anchor"]},
              "response_K": a.k_response})
    f_res = TG.save_target(out_dir / "residual.npz", res)
    summ = TG.residual_summary(res)
    meta["residual"] = {"file": "residual.npz", "rows": int(len(res["y"])), "summary": summ,
                        "meta": json.loads(str(res["meta_json"])), "n_eff": TG.n_eff_report(res)}
    print(TG.format_n_eff(res), flush=True)
    log(f"target (iii): {len(res['y'])} rows; null loss {summ['null_loss']:.4e} (about {summ['kl_equivalent_e4']:.1f}"
        f"e-4 nat as a KL); seed-null / null = {summ['seed_null_over_null']}")
    files = {"residual.npz": f_res}
    if "y_null" in res:
        null = dict(res)
        null["y"] = res["y_null"]
        null["kind"] = np.array("residual_seed_null")
        files["residual_null.npz"] = TG.save_target(out_dir / "residual_null.npz", null)

    if a.compare_teachers:
        t = time.time()
        meta["teacher_comparison"] = compare_teachers(a, runs_dir, dev, slice_p, lb, est, z_mm, r_mm, a_bar, k_anchor)
        write_json(_json(meta["teacher_comparison"]), out_dir / "teacher_comparison.json")
        files["teacher_comparison.json"] = out_dir / "teacher_comparison.json"
        meta["timings_s"]["compare_teachers"] = time.time() - t

    # ---- target (i) --------------------------------------------------------------------------------------------
    pa = poly_arrays(anchor)
    if pa is None:
        meta["trajectory"] = {"written": False, "reason": "the anchor's provider is not a polynomial provider"}
    else:
        names, deg, coef = pa
        x_cut = float(O.x_of_p(a.p_cut))
        fsub = tr
        if a.fisher_events and a.fisher_events < len(tr):
            fsub = tr.subset(np.sort(rng.choice(len(tr), int(a.fisher_events), replace=False)))
        x_f = O.x_of_p(fsub.ev["p"].detach().cpu().numpy().astype(np.float64))
        tb = TG.trajectory_bins(x_f, a.traj_points, x_min=x_cut)
        t = time.time()
        last = [0.0]

        def prog(done, total):
            if time.time() - last[0] > 60:
                last[0] = time.time()
                log(f"  Fisher: {done} / {total} events")
        reused = None
        if a.reuse_fisher:                                  # dry run only: the matrices of an earlier dry run
            with np.load(a.reuse_fisher, allow_pickle=False) as z:
                old = {k: z[k] for k in z.files}
            if [str(v) for v in old["names"]] != names or int(old["K"]) != k_anchor or \
                    not np.allclose(old["x"], tb["x"]) or not np.allclose(old["coef"], coef):
                raise SystemExit("--reuse-fisher: the stored matrices belong to another anchor, K or event sample")
            fs = {"fisher_binned": old["fisher_full"] * old["bin_events"][:, None, None],
                  "bin_events": old["bin_events"], "fisher": None}
            reused = {"sha256": provenance.sha256_file(Path(a.reuse_fisher))}
        else:
            fs = TG.fisher_scores(anchor, fsub, list(range(len(names))), K=k_anchor, seed=a.seed,
                                  batch=a.fisher_batch, bin_of_event=tb["bin"], n_bins=a.traj_points, progress=prog)
        meta["timings_s"]["fisher"] = time.time() - t
        F_full = fs["fisher_binned"] / np.maximum(fs["bin_events"], 1.0)[:, None, None]
        rcoef = None
        if replica is not None:
            rp = poly_arrays(replica)
            if rp is not None and rp[0] == names and np.array_equal(rp[1], deg):
                rcoef = rp[2]
        rule = TG.ROW_RULE_STRICT if a.row_rule == "strict" else TG.ROW_RULE
        table = TG.classify_trajectory_rows(names, deg, coef, tb["x"], tb["n"], F_full, replica_coef=rcoef, rule=rule)
        table["alternative_rule"] = {
            "name": "default" if a.row_rule == "strict" else "strict",
            "searched": TG.classify_trajectory_rows(
                names, deg, coef, tb["x"], tb["n"], F_full,
                rule=TG.ROW_RULE if a.row_rule == "strict" else TG.ROW_RULE_STRICT)["searched"]}
        print(TG.format_row_table(table), flush=True)
        below = tb["bin"] < 0
        if reused is not None:
            Fd_below = old["fisher_diag_below_cut"]
        else:
            Fd_below = fs["fisher"][below].mean(0) if below.any() else np.zeros(len(names))
        info_below = (below.mean() * Fd_below)
        info_above = (tb["n"][:, None] * np.einsum("gjj->gj", F_full)).sum(0)
        searched = table["searched"]
        cols = [names.index(n) for n in searched]
        pw = np.arange(coef.shape[1])
        Y = (tb["x"][:, None] ** pw[None, :]) @ coef.T
        np.savez(out_dir / "fisher.npz", names=np.array(names), degrees=deg, coef=coef, x=tb["x"], n=tb["n"],
                 edges=tb["edges"], fisher_full=F_full, bin_events=fs["bin_events"], K=np.array(k_anchor),
                 fisher_diag_below_cut=Fd_below, n_below_cut=np.array(tb["n_below_cut"]))
        files["fisher.npz"] = out_dir / "fisher.npz"
        tmeta = {"written": bool(searched), "file": "trajectory.npz" if searched else None,
                 "row_rule": a.row_rule, "fisher_reused_from_an_earlier_dry_run": reused,
                 "fixed_rows_for_every_anchor_paired_refit": table["dead"],
                 "K_fisher": k_anchor, "K_fisher_is_the_anchors_k_train": True, "events_used": int(len(fsub)),
                 "p_cut_GeV": a.p_cut, "x_cut": x_cut, "events_below_cut": tb["n_below_cut"],
                 "n_points": a.traj_points, "x_points": tb["x"], "event_fraction": tb["n"],
                 "event_fraction_covered": float(tb["n"].sum()), "rows": table,
                 "information_below_the_cut": {
                     "note": "share of each row's diagonal information sum_e F_e,jj that comes from the events "
                             "below the cut (not in the weights)",
                     "share": {n: float(info_below[j] / max(info_below[j] + info_above[j], 1e-300))
                               for j, n in enumerate(names)}}}
        if searched:
            tt = TG.build_trajectory_target(
                tb["x"], Y[:, cols], tb["n"], np.einsum("gjj->gj", F_full)[:, cols], searched, x_min=x_cut,
                meta={"export": a.name, "dry_run": bool(a.dry_run),
                      "anchor": {"run": ref.run, "sha256": ref.sha256, "k_train": k_anchor},
                      "K_fisher": k_anchor, "p_cut_GeV": a.p_cut, "kept_polynomial": table["kept_polynomial"],
                      "constant": table["constant"], "dead": table["dead"], "nearly_flat": table["nearly_flat"],
                      "weakly_identified": table["weakly_identified"], "rule": table["rule"]})
            files["trajectory.npz"] = TG.save_target(out_dir / "trajectory.npz", tt)
            tmeta["null_loss_per_output"] = dict(zip(searched, TG.null_loss(tt)))
            tmeta["nat_factor"] = dict(zip(searched, np.asarray(tt["nat_factor"]).tolist()))
        meta["trajectory"] = tmeta
        log(f"target (i): {len(searched)} searched rows of {int((deg >= 1).sum())} momentum-dependent rows (rule "
            f"'{a.row_rule}'; the other rule would search {len(table['alternative_rule']['searched'])}); Fisher at "
            f"K = {k_anchor} on {len(fsub)} events in {meta['timings_s']['fisher']:.1f} s; {tb['n_below_cut']} events "
            f"below {a.p_cut} GeV carry no weight")

    # ---- tail record of the anchor (S4 verification, rising locations) -------------------------------------------
    t = time.time()
    try:
        std, ext = core_models_float64(anchor, arec)
        rec = RF.tail_criterion_for_baseline(std, ext, baseline_hash=ref.sha256, reference_kind="track_a_finalist",
                                             label=f"{ref.run} (frozen Track A finalist before any PySR refit)",
                                             max_match_error=a.tail_match_tol)
        write_json(rec, out_dir / "tail_criterion.json")
        files["tail_criterion.json"] = out_dir / "tail_criterion.json"
        ra, de = rec["radial"], rec["depth"]
        from sfm.sr import checks as CK
        print(CK.format_tail_criterion(rec), flush=True)
        meta["tail"] = {
            "file": "tail_criterion.json", "record_hash": rec["record_hash"],
            "reference_kind": rec.get("reference_kind"), "baseline_hash": ref.sha256,
            "density": "the anchor's core before the acceptance template, without the detector-frame halo, "
                       "continued to 1500 mm (refit.continued_log_density)",
            "momenta_GeV": rec["momenta_GeV"], "covers_r_max": rec.get("covers_r_max"),
            "S4_verification": {
                "question": "does the unmodified anchor (delta = 0) satisfy d ln rho / d ln r <= -2 for r from 200 "
                            "to 1500 mm?",
                "satisfied": bool(ra["baseline_satisfies_limit"]), "largest_slope": ra["baseline_max"],
                "monotone": bool(ra["baseline_monotone"]), "radial_rule_in_force": rec["criterion"]["radial"],
                "largest_slope_at": ra["baseline_max_at"], "fraction_of_points_above_minus2": ra["fraction_above_limit"],
                "largest_slope_per_momentum": ra["baseline_max_per_momentum"]},
            "depth_rule_in_force": rec["criterion"]["depth"], "z90_mm": de["z90_mm"],
            "largest_depth_slope_per_momentum_per_100mm": [100.0 * v for v in de["baseline_max_per_momentum"]],
            "rising_stretches_per_momentum": [int(np.sum(v)) for v in de["rising_stretches"]],
            "n_rising_cells_beyond_z90": de["n_rising_cells"],
            "rising_regions": de["rising_regions"],
            "rising_cells": "every (momentum index, depth interval, radius index, slope) is listed in "
                            "tail_criterion.json -> depth.rising_cells",
            "full_map_diagnostic": full_map_tail_diagnostic(anchor, rec["momenta_GeV"], de["z90_mm"])}
        log(f"tail record: radial rule in force '{rec['criterion']['radial']}' (anchor satisfies <= -2: "
            f"{ra['baseline_satisfies_limit']}, largest slope {ra['baseline_max']}); the anchor rises with depth "
            f"beyond z_90 in {de['n_rising_cells']} cells")
    except Exception as err:                                                   # noqa: BLE001  recorded, then raised
        meta["tail"] = {"error": f"{type(err).__name__}: {err}"}
        if not a.dry_run:
            raise
        log(f"tail record FAILED in the dry run: {type(err).__name__}: {err}")
    meta["timings_s"]["tail"] = time.time() - t

    # ---- bookkeeping -----------------------------------------------------------------------------------------------
    meta["files"] = {k: {"sha256": provenance.sha256_file(v), "bytes": v.stat().st_size} for k, v in files.items()}
    meta["timings_s"]["total"] = time.time() - T0
    meta["peak_host_memory_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    meta["peak_gpu_memory_gb"] = (torch.cuda.max_memory_allocated() / 2 ** 30) if dev.type == "cuda" else None
    meta["guard_refusals"] = guard.state().get("refusals")
    return meta


def compare_teachers(a, runs_dir, dev, slice_p, lb, est, z_mm, r_mm, a_bar, k_anchor) -> dict:
    """Design evidence for STATUS.md section 17a (maps only): for each teacher that exists, the size of its folded
    residual against the anchor; the size of the training-recipe term (K = 64 fine-tune minus its K = 16 twin) and
    its overlap with each residual; the seed noise of one network from the independent members."""
    mask = TG.population_mask(est["energy_w"], est["n_hits"], z_mm, r_mm, a_bar)
    W, R = est["energy_w"], est["R"]
    out = {"note": "energy-weighted, slice-centred variances over the masked cell population (no sampling, no seed "
                   "mask); x_e4 = 1e4 * variance / 2 = size in the units of the NLL tables if the loss is 2 KL. "
                   "Map statistics on training-split weights; no likelihood.", "teachers": {}}

    def maps(run):
        return [TG.slice_log_density(m, slice_p) for m, _ in expand_members(run, runs_dir, dev)]

    def prob_mean(ms):
        from scipy.special import logsumexp
        return logsumexp(np.stack(ms), axis=0) - math.log(len(ms))
    fields = {}
    for name in ("k64_pair", "k64_single", "k16_ens5", "k16_ens5_to_k64"):
        try:
            d = TG.resolve_teacher(name)
            ms = [m for run in d["members"] for m in maps(run)]
            if d["shift"]:
                sh = np.mean([maps(hi)[0] - maps(lo)[0] for hi, lo in d["shift"]], axis=0)
                ms = [m + sh for m in ms]
        except FileNotFoundError as err:
            out["teachers"][name] = {"missing": str(err)}
            continue
        u = TG.folded_log_ratio(prob_mean(ms), lb, R)
        fields[name] = u
        st = TG.map_statistics(u, u, W, mask)
        out["teachers"][name] = {"k_train": d["k_train"], "k_effective": d["k_effective"],
                                 "k_matches_anchor": d["k_effective"] == k_anchor,
                                 "members": len(ms), "residual_variance": st["var_u"], "residual_e4": st["u_e4"],
                                 "per_slice_variance": [r["var_u"] for r in st["per_slice"]]}
    # the recipe term: K = 64 fine-tune minus its K = 16 twin (same start, seed and schedule)
    kap = []
    for hi, lo in DEFAULT_RECIPE_PAIRS:
        try:
            kap.append(TG.folded_log_ratio(maps(hi)[0], maps(lo)[0], R))
        except FileNotFoundError:
            pass
    if kap:
        k_mean = np.mean(kap, axis=0)
        st = TG.map_statistics(k_mean, k_mean, W, mask)
        rec = {"pairs": [list(p) for p in DEFAULT_RECIPE_PAIRS][:len(kap)], "variance": st["var_u"],
               "e4": st["u_e4"], "per_slice_variance": [r["var_u"] for r in st["per_slice"]]}
        if len(kap) == 2:
            d = TG.map_statistics(kap[0], kap[1], W, mask)
            rec["correlation_between_the_two_pairs"] = d["correlation"]
            rec["variance_of_each_pair"] = [d["var_u"], d["var_v"]]
        for name, u in fields.items():
            c = TG.map_statistics(u, k_mean, W, mask)
            rec[f"overlap_with_{name}"] = {"covariance": c["cov"], "correlation": c["correlation"],
                                           "projection_coefficient": c["cov"] / c["var_v"] if c["var_v"] > 0 else None}
        for one, two in (("k16_ens5", "k64_pair"), ("k16_ens5_to_k64", "k64_pair")):
            if one in fields and two in fields:
                dd = fields[one] - fields[two]
                c = TG.map_statistics(dd, k_mean, W, mask)
                rec[f"{one}_minus_{two}"] = {
                    "variance": c["var_u"], "e4": c["u_e4"], "correlation_with_recipe_term": c["correlation"],
                    "projection_on_recipe_term": c["cov"] / c["var_v"] if c["var_v"] > 0 else None}
        out["recipe_term_K64_minus_K16"] = rec
    # seed noise of one independent network (the five K = 16 members)
    try:
        ms = maps("m2b_mlp/E5_s2")
        f = [TG.folded_log_ratio(m, lb, R) for m in ms]
        mean = np.mean(f, axis=0)
        v = [TG.map_statistics(x - mean, x - mean, W, mask)["var_u"] for x in f]
        m_ = len(f)
        single = float(np.mean(v)) * m_ / (m_ - 1)
        out["seed_noise"] = {"from": "the five independent K = 16 members (folded)", "single_network_variance": single,
                             "single_network_e4": 1e4 * single / 2, "mean_of_five_variance": single / m_,
                             "note": "variance of one member about the infinite-ensemble mean, slice-centred"}
        if "k64_pair" in fields:
            try:
                pm = maps("m2b_mlp/B2b_s0_x2") + maps("m2b_mlp/B2b_s1")
                d = TG.folded_log_ratio(pm[0], pm[1], R)
                out["seed_noise"]["k64_pair_member_difference_variance"] = TG.map_statistics(d, d, W, mask)["var_u"]
                out["seed_noise"]["k64_pair_note"] = ("the two K = 64 networks share their start (mlp_std): their "
                                                      "difference shows fine-tune noise only, a quarter of it is "
                                                      "the noise of their mean from that source")
            except FileNotFoundError:
                pass
    except FileNotFoundError as err:
        out["seed_noise"] = {"missing": str(err)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="pilot_v1", help="name of the export (a new directory; never overwritten)")
    ap.add_argument("--anchor-run", default=AN.DEFAULT_ANCHOR_RUN, help="'<stage>/<name>' of the anchor")
    ap.add_argument("--anchor-sha256", default=AN.DEFAULT_ANCHOR_SHA256, help="SHA-256 of the anchor's model.pt")
    ap.add_argument("--replica-run", default=None, help="replication seed of the anchor (row table only)")
    ap.add_argument("--no-replica", action="store_true")
    ap.add_argument("--teacher", default="k64_pair",
                    help=f"teacher of target (iii): one of {sorted(TG.TEACHER_PRESETS)}, or @<file.json> "
                         "(@out:<path> = relative to the output root)")
    ap.add_argument("--n-slices", type=int, default=12)
    ap.add_argument("--n-per-slice", type=int, default=650)
    ap.add_argument("--gamma", type=float, default=0.5, help="size measure omega^gamma of the cell sample")
    ap.add_argument("--k-response", type=int, default=64, help="fold points per hit for the response estimate")
    ap.add_argument("--traj-points", type=int, default=40)
    ap.add_argument("--p-cut", type=float, default=TG.TRAJECTORY_P_CUT, help="lower momentum cut of target (i), GeV")
    ap.add_argument("--fisher-batch", type=int, default=128)
    ap.add_argument("--row-rule", choices=("default", "strict"), default="default",
                    help="row rule of target (i): targets.ROW_RULE or ROW_RULE_STRICT (STATUS.md section 17b)")
    ap.add_argument("--reuse-fisher", default=None, help="dry run: fisher.npz of an earlier dry run (same events)")
    ap.add_argument("--tail-match-tol", type=float, default=1e-4,
                    help="largest |ln P| difference on the shared rings between the anchor's core and its "
                         "continuation to 1500 mm (recorded in the tail record's note)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compare-teachers", action="store_true", help="also write the teacher comparison (maps only)")
    ap.add_argument("--records-machine", default=None, help="machine id whose runs are read (default: this machine)")
    ap.add_argument("--records-in", choices=("out", "repo"), default="out")
    ap.add_argument("--dry-run", action="store_true", help="design evidence only: CPU allowed, subsampling allowed")
    ap.add_argument("--dry-out", default=None, help="output directory of a dry run (outside the repository)")
    ap.add_argument("--max-events", type=int, default=None, help="dry run: subsample the training events")
    ap.add_argument("--fisher-events", type=int, default=None, help="dry run: events used for the Fisher matrices")
    a = ap.parse_args(argv)

    if not a.dry_run and (a.dry_out or a.max_events or a.fisher_events or a.reuse_fisher or a.records_in != "out"):
        ap.error("--dry-out, --max-events, --fisher-events, --reuse-fisher and --records-in repo belong to --dry-run")
    if a.dry_run and not a.dry_out:
        ap.error("--dry-run needs --dry-out <directory outside the repository>")
    if not all(c.isalnum() or c in "._-" for c in a.name) or a.name.startswith("."):
        ap.error("--name must be a simple name")
    tag = machine.startup("sr_targets", allow_cpu_env=a.dry_run)
    dev = common.DEVICE
    if dev.type != "cuda" and not a.dry_run:
        raise SystemExit("targets of record are built on the GPU of the machine of record")
    if a.dry_run:
        out_dir = Path(a.dry_out).resolve()
        if paths._inside(out_dir, paths.REPO_ROOT):
            raise SystemExit("a dry run writes outside the repository")
        if dev.type != "cuda":
            torch.set_num_threads(int(os.environ.get("SFM_CPU_THREADS", "4")))
    else:
        out_dir = Path(machine.machine_dir_live()) / "runs" / STAGE / "targets" / a.name
    paths.check_output_path(out_dir)
    if (out_dir / "DONE.json").exists() or (out_dir.exists() and any(out_dir.iterdir())):
        raise SystemExit(f"{paths.portable(out_dir)} exists and is not empty: an export is never overwritten, "
                         "choose another --name")
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"[sr_targets] machine {tag.id}; device {dev}; caps {machine.caps()}; output {paths.portable(out_dir)}; "
        f"dry run: {a.dry_run}")

    def job():
        if dev.type == "cuda":
            machine.check_free_memory("sr_targets")
        return run(a, out_dir, tag, dev)
    if dev.type == "cuda":
        with gpulock.gpu_lock(f"sr_targets {a.name}", log=log):
            meta = job()
    else:
        meta = job()
    write_json(_json(meta), out_dir / "targets.json")
    write_json({"name": a.name, "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "dry_run": bool(a.dry_run), "machine_id": tag.id,
                "targets_json_sha256": provenance.sha256_file(out_dir / "targets.json"),
                "files": _json(meta["files"]), "registry_rows_written": 0}, out_dir / "DONE.json")
    log(f"done: {paths.portable(out_dir)} ({meta['timings_s']['total']:.0f} s, peak host memory "
        f"{meta['peak_host_memory_gb']:.2f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
