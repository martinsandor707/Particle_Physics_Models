"""Paperwork of the one-seed PySR pilot (PLAN.md section 7, step P; Gate 2-pilot). THIS SCRIPT NEVER STARTS JULIA
AND NEVER IMPORTS PYSR: it writes the run spec, audits a finished front, and assembles the evidence index.

    uv run python -B shape-form-martin/scripts/sr_pilot.py make-spec --targets <export dir> --out <spec.toml>
    uv run python -B shape-form-martin/scripts/sr_pilot.py audit     --seed-dir <.../seed0>
    uv run python -B shape-form-martin/scripts/sr_pilot.py evidence  --seed-dir <.../seed0> --targets <export dir>

The search itself is ``scripts/sr_run.py <spec.toml>`` and needs the user's explicit permission at that time
(PLAN.md section 34); the post-processing is ``scripts/sr_post.py <spec.toml> --float32``.

make-spec   (``--trajectory``: the 2-minute multi-output acceptance test on ``trajectory.npz`` instead)
            checks the exported target (``targets.json`` / ``DONE.json`` of ``scripts/sr_targets.py``: file hashes,
            the anchor, the teacher's K against the anchor's, n_eff per slice) and writes the TOML spec of the pilot:
            target (iii), Stage-1 vocabulary and gauge loss from ``operators.search_config``, size cap 30, one seed,
            20 threads, a budget of 15 minutes in four chunks of 3.75 minutes (four chunks are the fewest on which
            the plateau rule is defined). A dry-run target is refused unless ``--allow-dry-run-target`` is given
            (then the spec says so in its description and its step is "P_pilot_dry").
audit       laptop, no data, no likelihood: the extended-box audit (``sfm.sr.audit.audit``) of every member of the
            front that ``sr_post.py`` left after its scan and gauge de-duplication - domain, magnitude (half-swing,
            limit 1 nat), raw limit, float64 and FLOAT32 rounding bounds, stripped gauge terms - and, for the k of
            each member, the audit verdict of the registered control C2 = tanh(polynomial) BY FORM (at its zero
            start and at coefficients of size 10: bounded for any coefficients). The verdict of the FITTED control
            belongs to the refit on the machine of record. Output: <seed dir>/post/audit_chunkNNN.json.
evidence    one JSON index of what Gate 2-pilot checks, each item with the file it was read from and a status
            "present" / "MISSING": <seed dir>/post/gate2_pilot_evidence.json. It decides nothing.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from sfm.sr import operators as O  # noqa: E402
from sfm.sr import search as S  # noqa: E402  (standard library + numpy; PySR is imported lazily and never here)

PILOT = {"threads": 20, "budget_minutes": 15.0, "chunk_minutes": 3.75, "min_chunk_seconds": 60, "seeds": [0],
         "tiers": [12, 20, 30], "stage": "stage1", "ndim": 3, "loss": "gauge"}
MIN_N_EFF = 100.0          # a slice below this is reported by make-spec (the loss bias is of relative order 1/n_eff)


def _read(path: Path):
    return json.loads(Path(path).read_text())


def check_targets(tdir: Path, allow_dry: bool = False) -> dict:
    """Read and verify an export of ``scripts/sr_targets.py``; returns the facts the spec and the gate need."""
    tdir = Path(tdir)
    done, meta = _read(tdir / "DONE.json"), _read(tdir / "targets.json")
    if S.sha256_file(tdir / "targets.json") != done["targets_json_sha256"]:
        raise SystemExit("targets.json does not have the SHA-256 recorded in DONE.json")
    for name, rec in meta["files"].items():
        if S.sha256_file(tdir / name) != rec["sha256"]:
            raise SystemExit(f"{name}: SHA-256 differs from targets.json")
    if meta.get("dry_run") and not allow_dry:
        raise SystemExit("this is a DRY-RUN export (design evidence, subsampled, not built on the machine of "
                         "record); the pilot runs on a target of record (or pass --allow-dry-run-target)")
    if meta.get("registry_rows_written") != 0:
        raise SystemExit("the export claims registry rows: not an export of sr_targets.py")
    tgt = S.load_target(tdir / "residual.npz")
    x = tgt.X
    rows = meta["residual"]["n_eff"]
    facts = {"name": meta["name"], "dry_run": bool(meta.get("dry_run")),
             "machine_id": meta["machine"]["id"], "anchor": {k: meta["anchor"][k] for k in ("run", "sha256", "k_train")},
             "teacher": {"name": meta["teacher"]["definition"]["name"], "k_train": meta["teacher"]["k_train"],
                         "k_effective": meta["teacher"].get("k_effective", meta["teacher"]["k_train"]),
                         "k_matched_by": meta["teacher"].get("k_matched_by"),
                         "k_matches_anchor": meta["teacher"]["teacher_k_matches_anchor"],
                         "members": [m["run"] for m in meta["teacher"]["members"]]},
             "residual_sha256": tgt.sha256, "rows": int(len(tgt.y)), "n_slices": len(rows),
             "input_ranges": {n: [float(x[:, i].min()), float(x[:, i].max())] for i, n in enumerate(tgt.variable_names)},
             "y_rms": float(math.sqrt(meta["residual"]["summary"]["null_loss"])),
             "y_max_abs": max(r["max_abs_y"] for r in meta["residual"]["summary"]["slices"]),
             "null_loss": meta["residual"]["summary"]["null_loss"],
             "seed_null_over_null": meta["residual"]["summary"]["seed_null_over_null"],
             "n_eff_min": min(r["n_eff"] for r in rows), "n_eff": [r["n_eff"] for r in rows],
             "slices_below_min_n_eff": [r["slice"] for r in rows if r["n_eff"] < MIN_N_EFF],
             "has_seed_null": "residual_null.npz" in meta["files"]}
    return facts


def spec_text(facts: dict, data_path: str, output_root: str, target_name: str) -> str:
    step = "P_pilot_dry" if facts["dry_run"] else "P_pilot"
    desc = (f"PLAN 7 step P: one-seed pilot on target (iii), export {facts['name']} "
            f"(anchor {facts['anchor']['run']}@{facts['anchor']['sha256'][:12]}, K = {facts['anchor']['k_train']}; "
            f"teacher {facts['teacher']['name']}, K = {facts['teacher']['k_effective']}"
            + ("" if facts["teacher"]["k_effective"] == facts["teacher"]["k_train"]
               else f" by a recipe shift from {facts['teacher']['k_train']}") + "); Stage-1 vocabulary, gauge loss, "
            f"size cap {O.MAXSIZE_ND}" + ("; DRY-RUN TARGET, NOT OF RECORD" if facts["dry_run"] else ""))
    return "\n".join([
        f"description = {json.dumps(desc)}",
        f'step = "{step}"',
        f'target = "{target_name}"',
        f"data = {json.dumps(data_path)}",
        *([f"output_root = {json.dumps(output_root)}"] if output_root else []),   # default: results/m3_sr (PLAN 7)
        f"seeds = {PILOT['seeds']}",
        f"threads = {PILOT['threads']}",
        f"budget_minutes = {PILOT['budget_minutes']}",
        f"chunk_minutes = {PILOT['chunk_minutes']}",
        f"min_chunk_seconds = {PILOT['min_chunk_seconds']}",
        f"tiers = {PILOT['tiers']}",
        "",
        "[search_config]",
        f'kwargs = {{ stage = "{PILOT["stage"]}", ndim = {PILOT["ndim"]}, loss = "{PILOT["loss"]}" }}',
        ""])


TRAJ_SMOKE = {"budget_minutes": 2.0, "chunk_minutes": 1.0, "min_chunk_seconds": 20, "tiers": [6, 12, 18]}


def trajectory_spec_text(facts: dict, data_path: str, output_root, guesses: list, n_out: int) -> str:
    """The short multi-output smoke test of PLAN section 7 on the real trajectory target: weights (N, n_out) and
    guesses as list[list[str]] must be accepted and give one hall of fame per output. Not a search of record."""
    step = "P_pilot_dry" if facts["dry_run"] else "P_pilot"
    desc = (f"PLAN 7 step P: multi-output smoke test on target (i), export {facts['name']}, {n_out} outputs, "
            f"size cap {O.MAXSIZE_1D}; acceptance test only, not a search of record"
            + ("; DRY-RUN TARGET" if facts["dry_run"] else ""))
    return "\n".join([
        f"description = {json.dumps(desc)}", f'step = "{step}"', 'target = "trajectory_smoke"',
        f"data = {json.dumps(data_path)}",
        *([f"output_root = {json.dumps(output_root)}"] if output_root else []),
        f"seeds = {PILOT['seeds']}", f"threads = {PILOT['threads']}",
        f"budget_minutes = {TRAJ_SMOKE['budget_minutes']}", f"chunk_minutes = {TRAJ_SMOKE['chunk_minutes']}",
        f"min_chunk_seconds = {TRAJ_SMOKE['min_chunk_seconds']}", f"tiers = {TRAJ_SMOKE['tiers']}",
        f"guesses = {json.dumps(guesses)}", "", "[search_config]",
        'kwargs = { stage = "stage1", ndim = 1, loss = "wl2" }', ""])


def cmd_make_spec(a) -> int:
    facts = check_targets(Path(a.targets), a.allow_dry_run_target)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; a spec is never overwritten")
    if a.trajectory:
        import os
        tdir = Path(a.targets).resolve()
        tgt = S.load_target(tdir / "trajectory.npz")
        if S.sha256_file(tdir / "trajectory.npz") != _read(tdir / "targets.json")["files"]["trajectory.npz"]["sha256"]:
            raise SystemExit("trajectory.npz: SHA-256 differs from targets.json")
        guesses = json.loads(str(tgt.arrays["guesses_json"]))
        out.parent.mkdir(parents=True, exist_ok=True)
        here = out.parent.resolve()
        root = Path(os.path.relpath(Path(a.output_root).resolve(), here)).as_posix() if a.output_root else None
        out.write_text(trajectory_spec_text(facts, Path(os.path.relpath(tdir / "trajectory.npz", here)).as_posix(),
                                            root, guesses, tgt.nout))
        spec = S.parse_spec(S.resolve_search_config(S.load_spec_file(out)))
        print(json.dumps({"spec": str(out), "step": spec.step, "target": spec.target, "maxsize": spec.maxsize,
                          "threads": spec.threads, "budget_min": spec.budget_s / 60, "n_outputs": tgt.nout,
                          "outputs": [str(v) for v in tgt.arrays["output_names"]]}, indent=1))
        return 0
    import os
    tdir = Path(a.targets).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    here = out.parent.resolve()
    # paths RELATIVE to the spec file (the runner resolves them against its directory): a spec may be tracked, and
    # no absolute path belongs in a tracked file
    data = Path(os.path.relpath(tdir / ("residual_null.npz" if a.seed_null else "residual.npz"), here)).as_posix()
    target = (a.target_name or f"residual_{facts['teacher']['name']}") + ("_seednull" if a.seed_null else "")
    root = Path(os.path.relpath(Path(a.output_root).resolve(), here)).as_posix() if a.output_root else None
    out.write_text(spec_text(facts, data, root, target))
    spec = S.parse_spec(S.resolve_search_config(S.load_spec_file(out)))          # no Julia: parse and resolve only
    print(json.dumps({"spec": str(out), "step": spec.step, "target": spec.target, "maxsize": spec.maxsize,
                      "threads": spec.threads, "budget_min": spec.budget_s / 60, "chunk_min": spec.chunk_s / 60,
                      "populations": spec.resolved_populations(), "seed_dir": str(spec.seed_dir(0)),
                      "target_facts": facts}, indent=1))
    if not facts["teacher"]["k_matches_anchor"]:
        print("WARNING: the teacher's training K differs from the anchor's (STATUS.md section 17a).", file=sys.stderr)
    if facts["slices_below_min_n_eff"]:
        print(f"NOTE: slices {facts['slices_below_min_n_eff']} have n_eff < {MIN_N_EFF:g}.", file=sys.stderr)
    return 0


# ----------------------------------------------------------------------------------------------------------------------
def _latest_post(seed_dir: Path) -> Path:
    files = sorted((Path(seed_dir) / S.POST_DIR).glob("post_chunk*.json"))
    if not files:
        raise SystemExit(f"{seed_dir}: no post/post_chunkNNN.json (run scripts/sr_post.py first)")
    return files[-1]


def audit_front(seed_dir: Path, max_boxes=None) -> dict:
    """The extended-box audit of the front after scan and de-duplication, and the by-form verdict of C2 per k.
    NumPy only (``sfm.sr.audit``, ``sfm.sr.translate``); no data, no likelihood, no torch."""
    from sfm.sr import audit as A
    from sfm.sr import translate as T

    post_file = _latest_post(seed_dir)
    post = _read(post_file)
    tname = post.get("template")
    out = {"post_file": post_file.name, "chunks_completed": post["chunks_completed"], "limit_nat": 1.0,
           "gauge": "oscillation", "raw_limit_nat": A.RAW_LIMIT_NAT, "rounding_tol_nat": A.ROUNDING_TOL_NAT,
           "members": [], "c2_by_form": {}}
    kw = {} if max_boxes is None else {"magnitude_kw": {"max_boxes": int(max_boxes)}}
    for outp in post["outputs"]:
        for m in outp["summary"]["front_after_scan_and_dedup"]:
            eq = m["equation"]
            expr = T.parse_template_string(tname, eq) if tname else T.parse(eq, O.VARIABLE_NAMES)
            rep = A.audit(expr, stage="before refit", **kw)
            rj = rep.to_json()
            num = rj.get("numerics") or {}
            out["members"].append({
                "output": outp["output"], "complexity": m["complexity"],
                "effective_complexity": m["effective_complexity"], "loss": m["loss"], "equation": eq,
                "expr_hash": T.expr_hash(expr), "k": rj.get("k"), "k_as_written": rj.get("k_as_written"),
                "passed": bool(rep.passed), "certified": bool(rep.certified),
                "domain": rj["domain"]["status"], "magnitude": rj["magnitude"]["status"],
                "H_lower": rj["magnitude"].get("sup_lower"), "H_upper": rj["magnitude"].get("sup_upper"),
                "delta_eff_bound": rj["magnitude"].get("delta_eff_bound"),
                "raw": (num.get("raw") or {}).get("status"),
                "rounding_bound_float64_nat": (num.get("rounding") or {}).get("float64"),
                "rounding_bound_float32_nat": (num.get("rounding") or {}).get("float32"),
                "float32_safe": num.get("float32_safe"), "float32_tol_nat": num.get("float32_tol"),
                "stripped_gauge_terms": rj.get("stripped_gauge_terms"), "summary": rep.summary()})
    ks = sorted({m["k"] for m in out["members"] if m["k"]})
    try:
        from sfm.sr import refit as RF                           # torch side; only the control's TREE is used
        for k in ks:
            verdicts = []
            for scale in (0.0, 10.0):
                tree = RF.c2_tree(int(k), bounded=True, coefficients=[scale] * int(k))
                r = A.audit(tree).to_json()
                verdicts.append({"coefficients": scale, "passed": r["passed"], "certified": r["certified"],
                                 "magnitude": r["magnitude"]["status"], "H_upper": r["magnitude"].get("sup_upper")})
            out["c2_by_form"][str(k)] = {"control": "tanh(tensor polynomial), k constants (registered C2)",
                                         "verdicts": verdicts,
                                         "note": "by form; the verdict of the FITTED control comes with the refit "
                                                 "on the machine of record"}
    except Exception as err:                                      # noqa: BLE001
        out["c2_by_form"] = {"error": f"{type(err).__name__}: {err}"}
    out["summary"] = {"n_members": len(out["members"]), "n_passed": sum(m["passed"] for m in out["members"]),
                      "n_certified": sum(m["certified"] for m in out["members"]),
                      "n_float32_safe": sum(bool(m["float32_safe"]) for m in out["members"]),
                      "largest_float32_bound_nat": max([m["rounding_bound_float32_nat"] or 0.0
                                                        for m in out["members"]], default=None),
                      "members_with_stripped_gauge_terms": sum(bool(m["stripped_gauge_terms"])
                                                               for m in out["members"])}
    return out


def cmd_audit(a) -> int:
    seed_dir = Path(a.seed_dir)
    doc = audit_front(seed_dir, a.max_boxes)
    f = seed_dir / S.POST_DIR / f"audit_chunk{int(doc['chunks_completed']) - 1:03d}.json"
    S.atomic_write_json(f, doc)
    print(json.dumps(doc["summary"], indent=1))
    for m in doc["members"]:
        print(f"  C = {m['complexity']:2d}  {m['summary']}")
    print(f"written: {f}")
    return 0


# ----------------------------------------------------------------------------------------------------------------------
def cmd_evidence(a) -> int:
    seed_dir = Path(a.seed_dir)
    facts = check_targets(Path(a.targets), allow_dry=True)
    tmeta = _read(Path(a.targets) / "targets.json")
    prog = S.read_json(seed_dir / S.PROGRESS_FILE) or {}
    snap = S.read_json(seed_dir / S.SPEC_SNAPSHOT) or {}
    post_dir = seed_dir / S.POST_DIR
    posts = sorted(post_dir.glob("post_chunk*.json"))
    audits = sorted(post_dir.glob("audit_chunk*.json"))
    post = _read(posts[-1]) if posts else None
    aud = _read(audits[-1]) if audits else None
    plateau = S.read_json(post_dir / S.POST_PLATEAU_FILE)
    events = []
    ef = seed_dir / S.EVENTS_FILE
    if ef.exists():
        events = [json.loads(line) for line in ef.read_text().splitlines() if line.strip()]
    chunks = prog.get("history") or prog.get("chunks") or []
    restores, aborted = prog.get("restores") or [], prog.get("aborted_chunks") or []

    def item(ok, source, **data):
        return {"status": "present" if ok else "MISSING", "source": source, **data}
    summ = post["outputs"][0]["summary"] if post else {}
    kinds = [e.get("kind") for e in events]
    ev = {
        "target_scaling": item(True, "targets.json, residual.npz", input_ranges=facts["input_ranges"],
                               y_rms_nat=facts["y_rms"], y_max_abs_nat=facts["y_max_abs"],
                               null_loss=facts["null_loss"], seed_null_over_null=facts["seed_null_over_null"]),
        "gauge": item(True, "residual.npz (meta_json)", note="y has Horvitz-Thompson-weighted mean zero per slice; "
                      "rows of a slice contiguous with one x; loss = within-slice weighted variance",
                      loss_recomputed_max_rel_diff=summ.get("loss_max_rel_diff"),
                      members_with_gauge_terms=summ.get("members_with_gauge_terms"),
                      gauge_duplicates=summ.get("n_gauge_duplicates")),
        "weights_and_n_eff": item(True, "targets.json -> residual.n_eff", n_eff=facts["n_eff"],
                                  n_eff_min=facts["n_eff_min"], table=tmeta["residual"]["n_eff"]),
        "teacher_and_anchor_K": item(True, "targets.json", anchor=facts["anchor"], teacher=facts["teacher"]),
        "nesting_constraints": item(post is not None, posts[-1].name if posts else None,
                                    n_members=summ.get("n_members"), n_violating=summ.get("n_violating"),
                                    violating=summ.get("violating")),
        "custom_operators_and_loss_accepted": item(bool(chunks), S.PROGRESS_FILE + ", " + S.SPEC_SNAPSHOT,
                                                   operators=(snap.get("operators") or {}).get("unary_operators"),
                                                   loss_keys=sorted((snap.get("loss") or {}))),
        "translator_round_trip": item(post is not None, posts[-1].name if posts else None,
                                      max_abs_diff=summ.get("round_trip_max_diff"),
                                      all_passed=summ.get("round_trip_all_passed"), rule=1e-5,
                                      complexity_all_ok=summ.get("complexity_all_ok")),
        "convergence_per_tier": item(bool(chunks), S.PROGRESS_FILE + ", post/" + S.POST_PLATEAU_FILE,
                                     tier_best_after_scan_and_dedup=summ.get("tier_best_after_scan_and_dedup"),
                                     plateau=plateau, chunks_completed=prog.get("chunks_completed")),
        "thread_use": item(bool(prog.get("julia")), S.PROGRESS_FILE, julia=prog.get("julia"),
                           threads_history=prog.get("threads_history"), threads_requested=snap.get("threads"),
                           evaluation_rates="Julia prints 'Expressions evaluated per second' to " + S.LOG_FILE),
        "kill_and_resume": item(bool(aborted) and bool(restores) and
                                all(r.get("same_as_chunk_end") for r in restores),
                                S.PROGRESS_FILE + " (aborted_chunks, restores), " + S.EVENTS_FILE,
                                aborted_chunks=aborted, restores=restores, fallback_used=prog.get("fallback_used"),
                                event_kinds=kinds, note="a SIGKILL in the middle of chunk 2 and a restart of the "
                                "same command: the restored state must equal the end of chunk 1 "
                                "(same_as_chunk_end = true), the aborted chunk must be detected and its front "
                                "salvaged, and no fallback restart may have been needed"),
        "torch_free_search": item(bool(chunks), S.PROGRESS_FILE,
                                  torch_in_process=[c.get("torch_in_process") for c in chunks]),
        "audit_of_the_front_and_float32_bound": item(aud is not None, audits[-1].name if audits else None,
                                                     summary=(aud or {}).get("summary")),
        "c2_audit_verdict": item(aud is not None and "error" not in (aud or {}).get("c2_by_form", {}),
                                 audits[-1].name if audits else None, by_form=(aud or {}).get("c2_by_form"),
                                 note="by form on the laptop; the fitted verdict is produced with the refit on "
                                      "the machine of record (k_train = the anchor's)"),
        "finite_gradients_at_zero": item(True, "tests/test_sr_operators.py, tests/test_sr_refit.py",
                                         note="every total operator is back-propagated at +0.0 and -0.0 in float32 "
                                              "and float64 by the unit tests; quote the test run of the pilot "
                                              "commit"),
        "ppow_members_removed": item(post is not None, posts[-1].name if posts else None,
                                     violating=[v for v in (summ.get("violating") or [])
                                                if "ppow" in json.dumps(v)]),
    }
    doc = {"at": S.utc_now(), "seed_dir": str(seed_dir), "targets": facts, "items": ev,
           "missing": [k for k, v in ev.items() if v["status"] != "present"],
           "note": "an index for Gate 2-pilot; it decides nothing and contains no likelihood"}
    f = post_dir / "gate2_pilot_evidence.json"
    post_dir.mkdir(parents=True, exist_ok=True)
    S.atomic_write_json(f, doc)
    print(json.dumps({"written": str(f), "missing": doc["missing"]}, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-spec")
    m.add_argument("--targets", required=True, help="export directory of scripts/sr_targets.py")
    m.add_argument("--out", required=True, help="spec file to write (.toml)")
    m.add_argument("--output-root", default=None,
                   help="where the search writes <step>/<target>/seed<k>/ (default: the runner's, results/m3_sr)")
    m.add_argument("--target-name", default=None)
    m.add_argument("--seed-null", action="store_true", help="spec for the seed-null target (control C3)")
    m.add_argument("--trajectory", action="store_true",
                   help="spec of the 2-minute multi-output smoke test on trajectory.npz (PLAN 7, Gate 2-pilot)")
    m.add_argument("--allow-dry-run-target", action="store_true")
    m.set_defaults(fn=cmd_make_spec)
    u = sub.add_parser("audit")
    u.add_argument("--seed-dir", required=True)
    u.add_argument("--max-boxes", type=int, default=None, help="budget of the magnitude bound (default: the audit's)")
    u.set_defaults(fn=cmd_audit)
    e = sub.add_parser("evidence")
    e.add_argument("--seed-dir", required=True)
    e.add_argument("--targets", required=True)
    e.set_defaults(fn=cmd_evidence)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
