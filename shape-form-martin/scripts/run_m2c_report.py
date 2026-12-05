"""Report of the theta track and the geometry arm (scripts/run_m2c.py; results/m2c_theta/PREREG.md section 4, tables of
section 10.2, build item B8): the pre-registered rules applied MECHANICALLY to the registered arrays of the live stream.
No training, no test data, no GPU work.

    .venv/bin/python -B shape-form-martin/scripts/run_m2c_report.py [--smoke]     # also the phase "report" of run_m2c.py

Writes runs/<theta stage>/RESULTS_m2c.md and results_m2c.json. Units: 1e-4 nat per event, mean +- paired SE over the
events. Deltas between two conditioned arrays go through sfm.provenance.paired_delta / paired_difference (tags
checked: never with a theta-blind array); a conditioned arm against its frozen base goes through
sfm.provenance.cross_boundary_delta with the allowed set of bases.json (the bases certified by check S1); nothing here
reads a theta-blind table and no theta-blind delta is put in a table of this track (the one pre-registered exception,
D_blind of the additivity table of PREREG 6.4 with Amendment 1, carries its theta-blind label there and is used only for
the interaction).

Rules (PREREG 4; constants below; one function each):
    counts            chain 0: Delta <= -5 and Delta <= -3 SE; chain 1: Delta <= -2.5 with the same sign; the two-chain
                      mean (per-event mean of the two differences) <= -5 - on d^B (bulk metric on S, events finite in
                      every array of the comparison)
    promotion of T2   (a) T2_s0 - T0_N_c0 <= -5, (b) <= -3 SE, (c) T2_s0 - T2c_s0 < -1 SE, (d) chain 1 <= -2.5 same
                      sign and the two-chain mean <= -5, (e) the guards of T2_s - T0_N_c (both chains) passed
    guards            three-valued (passed / failed / undecided at 2 SE): G-bulk (margin d^B - 0.5 d^R|S), G-K (d^K -
                      0.5 d^R), G-region (hit term of flagged* - 0.5 d^R; flagged printed beside it, not governing),
                      formed only when the report-metric difference of the comparison is negative at 2 SE, otherwise
                      "no report-metric gain to guard"; G-mass printed; X1 (mass beyond z_b on S, margin m_arm - 1.1
                      m_start) and X2 (hit term of behind) for trained arms against their Theta0 start, X1 on the
                      distance to the threshold, X2 under BOTH readings (X2_READING governs, the other is printed);
                      printed, not applied, for zero-training arms. The SET of the applied guards is failed if one
                      failed, passed only if every applied guard passed, otherwise "undecided - Gate 2c" (review A1)
    runs of record    once reruns are recorded for a T2 / T2c pair, both _x2 runs are of record; a diverged or
                      missing run of record makes P3 / P4 and the promotion "diverged - awaiting diagnosis" /
                      "incomplete" (review A2)
    exploit flag      a trained arm failing X1, X2 or G-bulk is not admissible; its report-metric number appears only in
                      the monitor table, with the flag
    finalist          candidates Theta0-N, Theta0-F, Theta2 (CANDIDATES, a constant; ``finalist_select`` raises on any
                      other name); admissible by P1 / P2 / promotion and guards not failed; sfm.stats.one_se_select per
                      chain on the bulk arrays; eligible on both chains; fewest fitted constants; winner's-curse
                      correction over the admissible candidates
    controls          PREREG 5 readings
"""
from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_m2c as D  # noqa: E402

import numpy as np  # noqa: E402

from sfm import conditioned as cond  # noqa: E402
from sfm import paths, provenance, registry, stats  # noqa: E402

E4 = 1e4
COUNT_GAIN0, COUNT_Z0, COUNT_GAIN1, COUNT_MEAN = -5e-4, -3.0, -2.5e-4, -5e-4     # PREREG 4.1 (AUDIT 4.0)
CONTROL_Z = -1.0                                                                 # promotion part (c)
RESOLVED_Z = 2.0
X1_FRACTION, X2_THRESHOLD = 0.10, -1e-4
NC_GAIN, NC_Z = -5e-4, -3.0                                                      # control readings (PREREG 5)
CANDIDATES = ("Theta0-N", "Theta0-F", "Theta2")
CANDIDATE_K = {"Theta0-N": "N", "Theta0-F": "F", "Theta2": "T2"}
NEVER_FINALIST = ("T1d", "T1n", "T0h64", "T0h256", "T2c", "T3", "T3c", "Tx", "NC1", "NC2", "NC3", "EMA", "geometry")
REPORT_CAPTION = ("For a model that knows θ the report metric is not a proper score: mass behind the flat cut z_b is "
                  "not counted in M_e. These numbers are shown for continuity with the θ-blind tables; they are not the "
                  "result of the track.")
GEOM_TITLE = ("Zero-training 3-D geometry acceptance arm — inputs (p, θ, φ, entry position); not comparable with "
              "θ-blind deltas")
FIRST_LAYER_TOL_MM = 0.01           # first-layer start: |z_b cos(theta) - 1219.75 mm| <= 0.01 mm (reporting stratum)

# ---- two readings of PREREG, ruled by the review (REVIEW 7 (i), (ii)) and confirmed by the user on 5 Dec 2026:
# PREREG section 15, Amendment 1. Each is ONE constant whose default is the amended rule; the alternative stays
# implemented and tested, and switching one changes only its own verdict column / table (and what the rules derive
# from that verdict mechanically).
X2_READINGS = ("distance", "table")
X2_READING = "distance"
#   "distance" (PREREG 4.4 with Amendment 1, point 1 - the rule): X2 failed iff the behind term lies beyond the
#              threshold -1e-4 by >= 2 SE, passed iff inside it by >= 2 SE, undecided otherwise
#   "table"    (the literal wording of PREREG 4.4's table; alternative, not the rule): fails iff the behind term is
#              <= -1e-4 and <= -2 SE, else passes
#   The guard table prints both verdicts whichever governs; on the probe (S13) they must agree (hard stop otherwise).
ADDITIVITY_D_BLIND = True
#   True  (PREREG 6.4 with Amendment 1, point 2 - the rule): the theta-blind delta D_blind = base - twin appears in the
#         additivity table with the theta-blind label D_BLIND_LABEL, the one pre-registered exception, used only for
#         the interaction
#   False (alternative): the table shows D_Theta0, D_G and the two interactions only (D_blind is not formed)
AMENDED_READINGS = {"X2_READING": "distance", "ADDITIVITY_D_BLIND": True}
D_BLIND_LABEL = ("θ-blind: registered arrays of the frozen object and of its K = 16 twin; shown only to form the "
                 "interaction")
D_BLIND_CAPTION = ("The row labelled θ-blind (D_blind = base − twin) is the one pre-registered exception to the rule "
                   "that no θ-blind delta appears in a table of this track (PREREG §6.4, Amendment 1).")
X2_TABLE_LABEL = "literal wording of the table; decides nothing"
NO_GAIN = "no report-metric gain to guard"
UNDECIDED_SET = "undecided - Gate 2c"
GK_NOT_APPLIED = "not applied (no K = 1024 array for this row by design: class X)"
DIVERGED = "diverged - awaiting diagnosis"
INCOMPLETE = "incomplete - a run of record is missing or unfinished"
NOT_USED = "not converged, not used by the rules"
EMA_LABEL = "EMA stream (class X, exploratory; decides nothing)"
MASS_MONITORS = ("beyond_zb", "last_ring", "first_z", "last_z", "outside_bulk")
FIG_STEM = "fig_theta2_gf_vs_u"                    # PREREG 4.7: g * f_psi against u at fixed cells (beside the report)


def check_readings() -> None:
    if X2_READING not in X2_READINGS:
        raise ValueError(f"X2_READING must be one of {X2_READINGS}, not {X2_READING!r}")
    if not isinstance(ADDITIVITY_D_BLIND, bool):
        raise ValueError(f"ADDITIVITY_D_BLIND must be True or False, not {ADDITIVITY_D_BLIND!r}")


def readings() -> dict:
    check_readings()
    amended = {"X2_READING": X2_READING, "ADDITIVITY_D_BLIND": ADDITIVITY_D_BLIND} == AMENDED_READINGS
    return {"X2_READING": X2_READING, "ADDITIVITY_D_BLIND": ADDITIVITY_D_BLIND,
            "status": ("PREREG section 15, Amendment 1 (confirmed by the user on 5 Dec 2026)" if amended else
                       "NOT the readings of PREREG Amendment 1: an alternative reading is in force (test only)")}


ORIGIN_CLASS = {"p,theta,phi,origin": "hit-seeded frame origin (the event's first-layer centroid)",
                "p,theta,phi,zb": "uses the depth of the first hit layer (z_b)", "p,theta,phi": "hit-free (kinematics only)",
                "p,theta": "hit-free"}


# ----------------------------------------------------------------------------------------------------------------------
# formatting and small helpers
# ----------------------------------------------------------------------------------------------------------------------
def pd(p: stats.Paired) -> dict:
    return {"mean": p.mean, "se": p.se, "z": p.z, "n": p.n}


def fmt(p) -> str:
    return "-" if not p or p.get("mean") is None else f"{p['mean'] * E4:+.2f} ± {p['se'] * E4:.2f}"


def paired0(d) -> dict:
    d = np.asarray(d, dtype=np.float64)
    return pd(stats.paired(d, np.zeros_like(d))) if len(d) >= 2 else {"mean": None, "se": None, "z": None, "n": len(d)}


def _ok(v) -> str:
    return {True: "yes", False: "no", None: "-"}.get(v, str(v))


# ----------------------------------------------------------------------------------------------------------------------
# arrays: conditioned rows and the certified bases
# ----------------------------------------------------------------------------------------------------------------------
def cond_arrays(row: dict) -> dict:
    """The tagged arrays of a conditioned row (sfm.registry.conditioned_row_array: SHA-256, machine, input label)."""
    out = {"_row": row, "_cross": False}
    for k in ("k64", "bulk_zb1221", "k1024"):
        if (row.get("arrays") or {}).get(k):
            out[k] = D.row_array_checked(row, k)                  # a hash mismatch is a hard stop (review B6)
    out["parts"] = {c: D.row_array_checked(row, f"part:{c}") for c in (row["arrays"].get("parts") or {})}
    out["monitors"] = {c: D.row_array_checked(row, f"monitor:{c}") for c in (row["arrays"].get("monitors") or {})}
    return out


def bases() -> dict:
    """bases.json (written by check S1): {key: entry}; refused unless S1 passed."""
    st = (D.checks().get("S1") or {}).get("status")
    if st != "passed":
        D.hard_stop("check S1", f"the report needs the bases certified by S1 (status {st!r})")
    rec = D.read_json(D.bases_file())
    if rec is None:
        D.hard_stop("reference", "bases.json missing although S1 passed")
    return rec["bases"]


def base_arrays(key: str, B: dict) -> dict:
    e = B[key]
    a = e["arrays"]

    def load(ent, lab):
        ta = provenance.load_tagged(paths.OUT_RESULTS / ent["path"], expect_machine_id=D.lib.MACHINE.id, label=lab)
        if ta.sha256 != ent["sha256"]:
            D.hard_stop("reference", f"base {key}: {lab} differs from bases.json")
        return ta
    out = {"_row": {"name": e["name"], "stage": e["stage"], "base_key": key}, "_cross": True,
           "parts": {}, "monitors": {}}
    for k in ("k64", "bulk_zb1221", "k1024"):
        out[k] = load(a[k], f"{key}:{k}")
    for k, ent in a.items():
        if k.startswith("part:"):
            out["parts"][k[5:]] = load(ent, f"{key}:{k}")
        elif k.startswith("monitor:"):
            out["monitors"][k[8:]] = load(ent, f"{key}:{k}")
    return out


def allowed_set(B: dict) -> dict:
    return {ent["sha256"]: f"{k}:{kind}" for k, e in B.items() for kind, ent in e["arrays"].items()}


_ALLOWED: dict = {}


def diff(a, c, mask=None) -> np.ndarray:
    """Per-event a - c: paired_difference for two conditioned arrays; cross_boundary_delta (the one function) when c is
    a certified theta-blind base."""
    if provenance.is_conditioned(c):
        return provenance.paired_difference(a, c, mask=mask)
    return provenance.cross_boundary_delta(a, c, allowed_bases=_ALLOWED, mask=mask, return_difference=True)[1]


_STRATUM: dict = {}


def stratum() -> np.ndarray:
    if "idx" not in _STRATUM:
        _STRATUM["idx"] = D._stratum()
    return _STRATUM["idx"]


# ----------------------------------------------------------------------------------------------------------------------
# a comparison: headline, report metric, hit classes, monitors
# ----------------------------------------------------------------------------------------------------------------------
def pair_diffs(A: dict, Cc: dict) -> dict:
    """Per-event differences arm - comparator: d^B (bulk on S, events finite for both), d^R (all events), d^R|S (the
    events of d^B), d^K (K = 1024, if both have it), hit-class terms and monitors (all events)."""
    ok = np.isfinite(A["bulk_zb1221"].values) & np.isfinite(Cc["bulk_zb1221"].values)
    dB = diff(A["bulk_zb1221"], Cc["bulk_zb1221"], ok)
    dR = diff(A["k64"], Cc["k64"])
    dRS = dR[stratum()][ok]
    out = {"dB": dB, "dR": dR, "dRS": dRS, "bulk_mask": ok, "n_bulk_nan": int((~ok).sum())}
    if "k1024" in A and "k1024" in Cc:
        out["dK"] = diff(A["k1024"], Cc["k1024"])
    out["parts"] = {c: diff(A["parts"][c], Cc["parts"][c]) for c in A["parts"] if c in Cc["parts"]}
    out["monitors"] = {c: diff(A["monitors"][c], Cc["monitors"][c]) for c in A["monitors"] if c in Cc["monitors"]}
    out["monitor_values"] = {c: (A["monitors"][c].values, Cc["monitors"][c].values) for c in A["monitors"]
                             if c in Cc["monitors"]}
    return out


def guard_verdict(passed: bool, resolved: bool) -> str:
    if not resolved:
        return "undecided"
    return "passed" if passed else "failed"


def gain_at_2se(d) -> bool:
    p = paired0(d)
    return bool(p["mean"] is not None and p["mean"] < 0 and p["z"] <= -RESOLVED_Z)


def rule_g_bulk(dB, dRS) -> dict:
    """G-bulk: stats.guard_persistence(main = d^R|S, guard = d^B): margin d^B - 0.5 d^R|S; formed when d^R|S is
    negative at 2 SE."""
    if not gain_at_2se(dRS):
        return {"verdict": "no report-metric gain to guard", "report_on_S": paired0(dRS), "headline": paired0(dB)}
    g = stats.guard_persistence(dRS, dB)
    return {"verdict": guard_verdict(g.passed, g.flags["resolved"]), "checks": g.checks, "numbers": g.numbers}


def rule_g_k(dR, dK) -> dict:
    if dK is None:
        return {"verdict": "not evaluated (no K = 1024 array)"}
    if not gain_at_2se(dR):
        return {"verdict": "no report-metric gain to guard", "report": paired0(dR), "k1024": paired0(dK)}
    g = stats.guard_persistence(dR, dK)
    return {"verdict": guard_verdict(g.passed, g.flags["resolved"]), "checks": g.checks, "numbers": g.numbers}


def rule_g_region(dR, part, label: str) -> dict:
    """G-region: passed iff mean d^R < 0 and mean(part - 0.5 d^R) >= 0; resolved at 2 SE; formed when d^R is negative
    at 2 SE."""
    if part is None:
        return {"verdict": "not evaluated", "class": label}
    margin = paired0(np.asarray(part) - 0.5 * np.asarray(dR))
    share = float(np.mean(part) / np.mean(dR)) if np.mean(dR) != 0 else None
    base = {"class": label, "margin": margin, "class_term": paired0(part), "share_of_gain": share}
    if not gain_at_2se(dR):
        return {**base, "verdict": "no report-metric gain to guard"}
    passed = bool(np.mean(dR) < 0 and margin["mean"] >= 0)
    return {**base, "verdict": guard_verdict(passed, abs(margin["z"]) >= RESOLVED_Z)}


def rule_x1(m_arm_S, m_start_S) -> dict:
    """X1: mean over S of m(arm) - m(start); fails iff it exceeds 0.1 x mean m(start) at >= 2 SE. Verdict on the
    distance to the threshold: per-event margin m_arm - 1.1 m_start; failed iff z >= 2, passed iff z <= -2."""
    a, s = np.asarray(m_arm_S, dtype=np.float64), np.asarray(m_start_S, dtype=np.float64)
    margin = paired0(a - (1.0 + X1_FRACTION) * s)
    v = "failed" if margin["z"] >= RESOLVED_Z else ("passed" if margin["z"] <= -RESOLVED_Z else "undecided")
    return {"verdict": v, "mass_arm_mean": float(a.mean()), "mass_start_mean": float(s.mean()),
            "difference": paired0(a - s), "threshold": X1_FRACTION * float(s.mean()), "margin": margin}


def x2_both(behind) -> dict:
    """X2 under both readings (PREREG 4.4 with Amendment 1): the hit term of the class behind, all events, against the
    threshold
    -1e-4. distance: margin d + 1e-4, failed iff z <= -2, passed iff z >= 2, undecided otherwise. table (PREREG 4.4's
    table, literally): failed iff mean <= -1e-4 and mean <= -2 SE (z of the term itself <= -2), passed otherwise."""
    d = np.asarray(behind, dtype=np.float64)
    margin, term = paired0(d - X2_THRESHOLD), paired0(d)
    z = margin["z"]
    dist = "undecided" if z is None else ("failed" if z <= -RESOLVED_Z else ("passed" if z >= RESOLVED_Z else
                                                                             "undecided"))
    if term["mean"] is None or term["z"] is None:
        tab = "undecided"
    else:
        tab = "failed" if (term["mean"] <= X2_THRESHOLD and term["z"] <= -RESOLVED_Z) else "passed"
    return {"distance": dist, "table": tab, "behind_term": term, "margin": margin}


def rule_x2(behind, reading: str = None) -> dict:
    """X2 with the verdict of the governing reading (X2_READING unless ``reading`` is given) and both verdicts
    recorded (``verdict_distance``, ``verdict_table``): the guard table prints both, whichever governs."""
    reading = X2_READING if reading is None else reading
    if reading not in X2_READINGS:
        raise ValueError(f"X2 reading must be one of {X2_READINGS}, not {reading!r}")
    b = x2_both(behind)
    return {"verdict": b[reading], "reading": reading, "verdict_distance": b["distance"], "verdict_table": b["table"],
            "behind_term": b["behind_term"], "threshold": X2_THRESHOLD, "margin": b["margin"]}


def x2_reading_verdicts(x2: dict) -> dict:
    """{reading: verdict} of an X2 record (both readings)."""
    return {"distance": (x2 or {}).get("verdict_distance"), "table": (x2 or {}).get("verdict_table")}


def combine(verdicts) -> str:
    """Promotion part (e) over the guard sets of the two chains: failed if one failed, passed if all passed, else
    undecided (a set "no report-metric gain to guard" is not passed)."""
    v = [x for x in verdicts if x is not None]
    if "failed" in v:
        return "failed"
    if v and all(x == "passed" for x in v):
        return "passed"
    return UNDECIDED_SET


def guard_set(verdicts) -> str:
    """PREREG 4.4 (review A1): the set of the APPLIED guards is failed if one applied guard failed; passed only if every
    applied guard has the verdict passed; otherwise undecided - Gate 2c (a guard without a verdict - "no report-metric
    gain to guard", "not evaluated" - or undecided keeps the set from passing). The label "no report-metric gain to
    guard" is kept when NO applied guard has a verdict and every one of them says so."""
    v = list(verdicts)
    if "failed" in v:
        return "failed"
    if v and all(x == "passed" for x in v):
        return "passed"
    if v and all(x == NO_GAIN for x in v):
        return NO_GAIN
    return UNDECIDED_SET


def guards_from_diffs(d: dict, trained: bool, k1024_expected: bool = True) -> dict:
    """Every guard of PREREG 4.4 for one comparison from its per-event differences (``pair_diffs``): own table, never
    a column of the headline. G-K is applied wherever a K = 1024 array exists or is expected; only a row of class X
    (computed without K = 1024 by design, STATUS 2 item 8) has it 'not applied'. X1, X2 are applied to trained arms."""
    has_k = d.get("dK") is not None
    out = {"G-bulk": rule_g_bulk(d["dB"], d["dRS"]),
           "G-K": rule_g_k(d["dR"], d.get("dK")) if (has_k or k1024_expected) else {"verdict": GK_NOT_APPLIED},
           "G-region": rule_g_region(d["dR"], d["parts"].get("flagged_star"), "flagged*"),
           "G-region (flagged, printed, not governing)": rule_g_region(d["dR"], d["parts"].get("flagged"), "flagged"),
           "G-mass": {c: paired0(v) for c, v in d["monitors"].items() if c != "total"}}
    mv = d["monitor_values"].get("beyond_zb")
    x1 = rule_x1(mv[0][stratum()], mv[1][stratum()]) if mv else {"verdict": "not evaluated"}
    x2 = rule_x2(d["parts"]["behind"]) if "behind" in d["parts"] else {"verdict": "not evaluated"}
    out["X1"], out["X2"] = x1, x2
    applied = ["G-bulk"] + (["G-K"] if (has_k or k1024_expected) else []) + ["G-region"] + \
        (["X1", "X2"] if trained else [])
    out["applied"] = applied
    out["X1_X2"] = "applied" if trained else "printed, not applied (zero-training arm)"
    out["set"] = guard_set(out[k]["verdict"] for k in applied)
    out["exploit_flagged"] = bool(trained and any(out[k]["verdict"] == "failed" for k in ("X1", "X2", "G-bulk")))
    return out


def pair_guards(A: dict, Cc: dict, trained: bool, k1024_expected: bool = True) -> dict:
    """Every guard of PREREG 4.4 for one comparison of two sets of tagged arrays."""
    return guards_from_diffs(pair_diffs(A, Cc), trained, k1024_expected)


def k1024_expected(arm: str, comparator: str, is_base: bool) -> bool:
    """False only if the arm or a zero-training comparator is a row registered without K = 1024 (class X rows;
    ZSpec.full False); trained rows, NC3 rows and the bases always have it."""
    zs = D.zspec_map()
    for n in (arm,) if is_base else (arm, comparator):
        s = zs.get(n)
        if s is not None and not s.full:
            return False
    return True


def comparison(A: dict, Cc: dict) -> dict:
    """Headline and report-metric numbers of one comparison (separate tables)."""
    d = pair_diffs(A, Cc)
    out = {"headline_dB": paired0(d["dB"]), "n_bulk_nan": d["n_bulk_nan"], "report_dR": paired0(d["dR"]),
           "report_dR_S": paired0(d["dRS"]), "k1024_dK": paired0(d["dK"]) if "dK" in d else None,
           "behind_term": paired0(d["parts"]["behind"]) if "behind" in d["parts"] else None,
           "normalisation_term": paired0(d["parts"]["normalisation"]) if "normalisation" in d["parts"] else None,
           "hit_terms": {c: paired0(v) for c, v in d["parts"].items()}}
    mv = d["monitor_values"].get("beyond_zb")
    if mv:
        out["mass_beyond_zb"] = {w: {"mean": float(np.mean(x)), "max": float(np.max(x)), "above_0.5": int((x > 0.5).sum()),
                                     "mean_on_S": float(np.mean(x[stratum()]))} for w, x in zip(("arm", "comparator"), mv)}
    short = np.setdiff1d(np.arange(len(d["dR"])), stratum())
    ds = d["dR"][short]
    out["short_events"] = {"n": int(len(ds)), "mean": paired0(ds), "median": float(np.median(ds)) if len(ds) else None,
                           "worse_than_1e-4": int((ds > 1e-4).sum())}
    return out


def rule_counts(dB0, dB1, dB_both) -> dict:
    """PREREG 4.1 'a comparison counts' on d^B."""
    p0, p1, pb = paired0(dB0), paired0(dB1), paired0(dB_both)
    c0 = bool(p0["mean"] <= COUNT_GAIN0 and p0["mean"] <= COUNT_Z0 * p0["se"])
    c1 = bool(p1["mean"] <= COUNT_GAIN1 and (p1["mean"] < 0) == (p0["mean"] < 0))
    cb = bool(pb["mean"] <= COUNT_MEAN)
    return {"chain0": p0, "chain1": p1, "two_chain_mean": pb, "chain0_ok": c0, "chain1_ok": c1, "mean_ok": cb,
            "counts": bool(c0 and c1 and cb)}


def two_chain(A0, C0, A1, C1) -> dict:
    """d^B of a comparison on both chains on the events finite in all four bulk arrays; returns the per-event
    differences of chain 0, chain 1 and their per-event mean."""
    ok = (np.isfinite(A0["bulk_zb1221"].values) & np.isfinite(C0["bulk_zb1221"].values)
          & np.isfinite(A1["bulk_zb1221"].values) & np.isfinite(C1["bulk_zb1221"].values))
    d0 = diff(A0["bulk_zb1221"], C0["bulk_zb1221"], ok)
    d1 = diff(A1["bulk_zb1221"], C1["bulk_zb1221"], ok)
    return {"d0": d0, "d1": d1, "both": 0.5 * (d0 + d1), "n": int(ok.sum())}


# ----------------------------------------------------------------------------------------------------------------------
# the finalist rule (PREREG 4.5)
# ----------------------------------------------------------------------------------------------------------------------
def finalist_select(cands: dict, k: dict) -> dict:
    """cands: {rung: {chain: bulk array (same events, finite)}} for the ADMISSIBLE rungs; k: fitted constants.
    sfm.stats.one_se_select per chain; a rung is eligible iff eligible on both chains; finalist = the eligible rung
    with the fewest fitted constants. Raises on a rung outside CANDIDATES."""
    bad = [r for r in cands if r not in CANDIDATES]
    if bad:
        raise ValueError(f"finalist_select: {bad} are not candidate rungs {CANDIDATES} (PREREG 4.6)")
    if not cands:
        return {"finalist": None, "statement": "no admissible rung: no theta finalist", "per_chain": {}}
    per = {}
    for ch in (0, 1):
        sel = stats.one_se_select([stats.Candidate(name=r, nll=np.asarray(v[ch]), k=int(k[r])) for r, v in cands.items()])
        per[ch] = {"best": sel.best, "selected": sel.selected, "table": sel.table,
                   "eligible": [t["name"] for t in sel.table if t["within_1se"]]}
    both = [r for r in cands if all(r in per[c]["eligible"] for c in (0, 1))]
    if not both:
        return {"finalist": None, "per_chain": per, "eligible_on_both": [],
                "statement": "no rung eligible on both chains: no automatic selection, the two tables go to the user"}
    fin = min(both, key=lambda r: (int(k[r]), CANDIDATES.index(r)))
    return {"finalist": fin, "per_chain": per, "eligible_on_both": both,
            "statement": f"finalist {fin} (eligible on both chains, fewest fitted constants)"}


# ----------------------------------------------------------------------------------------------------------------------
# strata (PREREG 1.1, 4.7)
# ----------------------------------------------------------------------------------------------------------------------
def strata_masks(geom: bool = False) -> dict:
    from sfm import geometry
    from sfm.models import dist_factory as dfac
    sets, extras = D.data_cpu()
    v, ex = sets["val"], extras["val"]
    p = v.ev["p"].numpy().astype(np.float64)
    zb = v.ev["zb"].numpy().astype(np.float64)
    th, ph = ex["theta"].astype(np.float64), ex["phi"].astype(np.float64)
    z_exit, _, _ = dfac.exit_depth(th, ph, dfac.Z_BACK - zb * np.cos(th))
    side = z_exit < 1450.0
    q = D.perms()["quintile_class"]
    first = np.abs(zb * np.cos(th) - cond.PROBE_Z_COS) <= FIRST_LAYER_TOL_MM
    m = {"p<2GeV": p < 2.0, "p>=2GeV": p >= 2.0, "contained": ~side, "side-leaking": side,
         "first-layer start": first, "late start": ~first}
    for k in range(5):
        m[f"theta quintile {k + 1}"] = q == k
    if geom:
        ax = geometry.axis_exit(v.ev["R"].numpy(), D.origins("val"))
        leak = ax < np.minimum(zb, 1450.0)
        m["contained (axis_exit)"], m["side-leaking (axis_exit)"] = ~leak, leak
    return m


def strata_table(d: dict, masks: dict) -> dict:
    """d^B and d^R by stratum (separate dicts; never one column)."""
    S = stratum()
    ok = d["bulk_mask"]
    out = {"dB": {}, "dR": {}}
    for k, m in masks.items():
        out["dR"][k] = paired0(d["dR"][m])
        out["dB"][k] = paired0(d["dB"][m[S][ok]])
    return out


# ----------------------------------------------------------------------------------------------------------------------
# collect
# ----------------------------------------------------------------------------------------------------------------------
def _rows(track: str) -> dict:
    out = {}
    names = [s.name for s in D.all_zero_specs() if s.track == track]
    if track == "theta":
        for s in D.fspec_map().values():
            names += [s.name, f"{s.name}_ema"]
        names += ["NC3_s0", "NC3_s1", "NC3_s0_x2", "NC3_s1_x2"]
    for n in names:
        r = registry.registered_row(D.stage(track), n, stream_id=D.lib.live_stream_id(), conditioned=True)
        if r is not None:
            out[n] = r
    return out


RERUN_PAIRS = {0: ("T2_s0", "T2c_s0"), 1: ("T2_s1", "T2c_s1")}


def rerun_recorded(chain: int) -> bool:
    """True once reruns are recorded for the T2 / T2c pair of ``chain``: decisions.json "convergence" lists them
    (run_m2c.phase_converge writes that BEFORE the reruns start), or - for a state written without that record - a
    folder of either rerun exists."""
    conv = D.decisions().get("convergence") or {}
    if any((conv.get(n) or {}).get("reruns") for n in RERUN_PAIRS[chain]):
        return True
    return any((D.stage_dir("theta") / f"{n}_x2").exists() for n in RERUN_PAIRS[chain])


def run_state(name: str) -> str:
    """done | diverged | unfinished (a checkpoint, no done-marker) | missing."""
    if D.done_marker(name) is not None:
        return "done"
    if D.diverged_marker(name) is not None:
        return "diverged"
    d = D.stage_dir("theta") / name
    return "unfinished" if (d / D.train.CHECKPOINT).exists() or (d / D.train.MODEL_FILE).exists() else "missing"


def pair_of_record(chain: int) -> dict:
    """PREREG 4.1 (review A2): the runs of record of the T2 / T2c pair of a chain. Once reruns are recorded for the
    pair, BOTH _x2 runs are of record (the originals are printed 'not converged, not used by the rules'); a run of
    record that diverged makes the pair "diverged - awaiting diagnosis", one that is missing or unfinished makes it
    "incomplete" - never a rerun paired with a non-converged original."""
    a, b = RERUN_PAIRS[chain]
    rerun = rerun_recorded(chain)
    t2, t2c = (f"{a}_x2", f"{b}_x2") if rerun else (a, b)
    states = {t2: run_state(t2), t2c: run_state(t2c)}
    if "diverged" in states.values():
        status = DIVERGED
    elif all(v == "done" for v in states.values()):
        status = "ok"
    else:
        status = INCOMPLETE
    return {"chain": chain, "T2": t2, "T2c": t2c, "rerun": rerun, "states": states, "status": status,
            "originals": NOT_USED if rerun else "of record"}


def record_name(name: str, por: dict = None) -> str:
    """The run of record of a fit (PREREG 4.1): for T2 / T2c the member of ``pair_of_record`` of its chain; Theta3 and
    Theta3c are never rerun."""
    for ch, (a, b) in RERUN_PAIRS.items():
        if name in (a, b):
            p = (por or {}).get(ch) or pair_of_record(ch)
            return p["T2"] if name == a else p["T2c"]
    return name


def collect_guards() -> dict:
    """Guards of every comparison of the rules (phase guards writes them to guards.json; the report prints them)."""
    ctx = _context()
    return ctx["guards"]


def _context() -> dict:
    B = bases()
    _ALLOWED.clear()
    _ALLOWED.update(allowed_set(B))
    rows = {"theta": _rows("theta"), "geom": _rows("geom")}
    A = {t: {n: cond_arrays(r) for n, r in rr.items()} for t, rr in rows.items()}
    BA = {k: base_arrays(k, B) for k in B}
    zs = D.zspec_map()
    por = {ch: pair_of_record(ch) for ch in RERUN_PAIRS}
    comps, guards = {"theta": {}, "geom": {}}, {"theta": {}, "geom": {}}
    pairs = []
    for t in ("theta", "geom"):
        for n in A[t]:
            s = zs.get(n)
            if s is None:
                continue
            for c in s.comparators:
                pairs.append((t, n, s.base if c == "base" else c, c == "base"))
    pairs = [p + (None,) for p in pairs]
    for s in D.fit_specs():
        rn = record_name(s.name, por)
        cn = record_name(s.comparator, por) if s.comparator.startswith(("T2", "T3")) else s.comparator
        pairs.append(("theta", rn, s.start, False, None))
        if cn != s.start:
            pairs.append(("theta", rn, cn, False, None))
        if rn != s.name:                                  # PREREG 4.1: the original of a rerun pair, labelled
            for c in dict.fromkeys([s.start, s.comparator]):
                pairs.append(("theta", s.name, c, False, NOT_USED))
    for n in ("NC3_s0", "NC3_s1", "NC3_s0_x2", "NC3_s1_x2"):
        of = "T2_" + n[len("NC3_"):]
        lab = NOT_USED if of != por[int(n[len("NC3_s")])]["T2"] else None      # N3 of a T2 that is not of record
        pairs.append(("theta", n, of, False, lab))
        pairs.append(("theta", n, "T0_N_c" + n[len("NC3_s")], False, lab))
    for s in D.fspec_map().values():                      # EMA streams: shown, labelled, decide nothing (no guards)
        pairs.append(("theta", f"{s.name}_ema", s.start, False, EMA_LABEL))
    trained = {s.name for s in D.fspec_map().values()}
    for t, n, c, is_base, label in pairs:
        if n not in A[t]:
            continue
        Cc = BA.get(c) if is_base else A["theta"].get(c, A[t].get(c))
        if Cc is None:
            continue
        key = f"{n} vs {c if not is_base else BA[c]['_row']['name'] + ' (base ' + c + ')'}" + \
            (f" [{label}]" if label else "")
        comps[t][key] = {"arm": n, "comparator": c, "cross_boundary": bool(is_base), "label": label,
                         **comparison(A[t][n], Cc)}
        if label == EMA_LABEL:
            continue
        guards[t][key] = pair_guards(A[t][n], Cc, trained=(n in trained),
                                     k1024_expected=k1024_expected(n, c, is_base))
    return {"B": B, "rows": rows, "A": A, "BA": BA, "comparisons": comps, "guards": guards, "pairs_of_record": por}


def headline_pair(A, BA, arm0, arm1, comp0, comp1) -> dict:
    """counts for a two-chain comparison; comp = base key or row name."""
    def get(n):
        return BA[n] if n in BA else A[n]
    if arm0 not in A or arm1 not in A or get(comp0) is None or get(comp1) is None:
        return {"available": False}
    tc = two_chain(A[arm0], get(comp0), A[arm1], get(comp1))
    return {"available": True, **rule_counts(tc["d0"], tc["d1"], tc["both"]), "n_events": tc["n"],
            "pairs": [[arm0, comp0], [arm1, comp1]]}


def pairs_status(por: dict) -> str:
    """"ok" if the pairs of record of both chains are complete; else DIVERGED (one diverged) or INCOMPLETE."""
    st = [p["status"] for p in por.values()]
    if all(s == "ok" for s in st):
        return "ok"
    return DIVERGED if DIVERGED in st else INCOMPLETE


def trained_primaries(At: dict, BA: dict, por: dict) -> dict:
    """P3 (T2 - T2c) and P4 (T2 - T0_N) on the runs of record of both chains (PREREG 4.2; review A2): if a pair of
    record is diverged or incomplete, both read "diverged - awaiting diagnosis" (or "incomplete") and are void -
    never a mix of a rerun with a non-converged original."""
    t2 = [por[0]["T2"], por[1]["T2"]]
    t2c = [por[0]["T2c"], por[1]["T2c"]]
    st = pairs_status(por)
    if st != "ok":
        base = {"available": False, "status": st, "void": True,
                "pairs_of_record": {ch: {k: p[k] for k in ("T2", "T2c", "rerun", "states", "status")}
                                    for ch, p in por.items()}}
        return {"P3": {**base, "pairs": [[t2[0], t2c[0]], [t2[1], t2c[1]]]},
                "P4": {**base, "pairs": [[t2[0], "T0_N_c0"], [t2[1], "T0_N_c1"]]}}
    return {"P3": headline_pair(At, BA, t2[0], t2[1], t2c[0], t2c[1]),
            "P4": headline_pair(At, BA, t2[0], t2[1], "T0_N_c0", "T0_N_c1")}


def promotion_verdict(p4: dict, ctl, g0, g1) -> dict:
    """PREREG 4.3 parts (a) - (e) and the verdict, given P4 (two chains), T2_s0 - T2c_s0 (``ctl``) and the guard sets
    of T2_s - T0_N_c on both chains."""
    parts = {"a": bool(p4["chain0"]["mean"] <= COUNT_GAIN0),
             "b": bool(p4["chain0"]["mean"] <= COUNT_Z0 * p4["chain0"]["se"]),
             "c": bool(ctl is not None and ctl["mean"] < CONTROL_Z * ctl["se"]),
             "d": bool(p4["chain1_ok"] and p4["mean_ok"]), "e": combine([g0, g1]) if g0 and g1 else None}
    if not all(parts[x] for x in "abcd"):
        verdict = "not promoted"
    elif parts["e"] == "passed":
        verdict = "promoted"
    elif parts["e"] == "failed":
        verdict = "not promoted (guard failed)"
    else:
        verdict = "undecided - Gate 2c (meets (a)-(d), guards undecided)"
    return {"parts": parts, "verdict": verdict}


def collect(smoke: bool) -> dict:
    check_readings()
    ctx = _context()
    A, BA, comps, guards = ctx["A"], ctx["BA"], ctx["comparisons"], ctx["guards"]
    At, Ag = A["theta"], A["geom"]
    por = ctx["pairs_of_record"]
    res = {"stage": D.stage("theta"), "stage_geom": D.stage("geom"), "smoke": smoke, "machine_id": D.lib.MACHINE.id,
           "stream_id": D.lib.live_stream_id(), "readings": readings(), "checks": D.checks(),
           "decisions": D.decisions(), "comparisons": comps, "guards": guards,
           "registered": {t: sorted(r) for t, r in ctx["rows"].items()},
           "origin_stand_in": bool(D.origin_source()["stand_in"]), "pairs_of_record": por}
    # ---- primary comparisons P1 - P6 (headline d^B; PREREG 4.2) ----------------------------------------------------
    P = {"P1": headline_pair(At, BA, "T0_N_c0", "T0_N_c1", "N0", "N1"),
         "P2": headline_pair(At, BA, "T0_F_c0", "T0_F_c1", "F0", "F1")}
    t2 = [por[0]["T2"], por[1]["T2"]]
    t2c = [por[0]["T2c"], por[1]["T2c"]]
    trained_ok = pairs_status(por) == "ok"
    P.update(trained_primaries(At, BA, por))
    P["P5"] = headline_pair(Ag, BA, "G_N_c0", "G_N_c1", "N0", "N1")
    P["P6"] = headline_pair(Ag, BA, "G_F_c0", "G_F_c1", "F0", "F1")
    ch = res["checks"]

    def passed(keys):
        return all(((ch.get(k) or {}).get("status") == "passed") or
                   (smoke and str((ch.get(k) or {}).get("status")).startswith("not run on smoke data")) for k in keys)
    s1_8 = passed(("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"))
    for k in ("P1", "P2", "P5", "P6"):
        P[k]["void"] = not s1_8
    fit_keys = [k for k in ch if k.split(":")[0] in ("S9", "S10", "S12") and k.split(":")[1] in t2 + t2c]
    s9_12 = all((ch[k] or {}).get("status") == "passed" for k in fit_keys) and bool(fit_keys)
    ctrl_div = any(D.diverged_marker(n) is not None for n in t2c)            # the controls OF RECORD (review A2)
    for k in ("P3", "P4"):
        P[k]["void"] = (not trained_ok) or (not s9_12) or ctrl_div
    for k, v in P.items():
        if v.get("available"):
            v["counts_effective"] = bool(v["counts"] and not v["void"])
    res["primary"] = P
    # ---- promotion of Theta2 (PREREG 4.3) ---------------------------------------------------------------------------
    prom = {"available": False}
    if not trained_ok:
        prom = {"available": False, "verdict": pairs_status(por), "runs_of_record": {"T2": t2, "T2c": t2c},
                "note": "a run of record of a T2 / T2c pair is diverged or incomplete: promotion and P3 / P4 wait "
                        "(PREREG 4.1: never silently dropped)"}
    elif all(n in At for n in t2 + t2c) and P["P4"].get("available"):
        p4 = P["P4"]
        ctl = comps["theta"].get(f"{t2[0]} vs {t2c[0]}", {}).get("headline_dB")
        g0 = guards["theta"].get(f"{t2[0]} vs T0_N_c0", {}).get("set")
        g1 = guards["theta"].get(f"{t2[1]} vs T0_N_c1", {}).get("set")
        pv = promotion_verdict(p4, ctl, g0, g1)
        prom = {"available": True, "parts": pv["parts"], "guards_chain0": g0, "guards_chain1": g1,
                "verdict": pv["verdict"], "control_T2_minus_T2c": ctl, "runs_of_record": {"T2": t2, "T2c": t2c},
                "mechanism": ("P3 counts" if P["P3"].get("counts_effective") else
                              "the theta-dependence at the entrance is not shown")}
    res["promotion_theta2"] = prom
    # ---- the theta finalist (PREREG 4.5) ----------------------------------------------------------------------------
    adm = {}
    for rung, pk, rows_ in (("Theta0-N", "P1", ("T0_N_c0", "T0_N_c1")), ("Theta0-F", "P2", ("T0_F_c0", "T0_F_c1"))):
        gs = [guards["theta"].get(f"{r} vs {BA[b]['_row']['name']} (base {b})", {}).get("set")
              for r, b in zip(rows_, (pk == "P1" and ("N0", "N1")) or ("F0", "F1"))]
        cnt = bool(P[pk].get("counts_effective"))
        adm[rung] = {"counts": cnt, "guards": gs, "admissible": cnt and "failed" not in gs,
                     "waits_for_gate2c": cnt and "failed" not in gs and any(g != "passed" for g in gs), "rows": rows_}
    exploit = any(guards["theta"].get(f"{r} vs T0_N_c{i}", {}).get("exploit_flagged") for i, r in enumerate(t2))
    adm["Theta2"] = {"promotion": prom.get("verdict"), "admissible": prom.get("verdict") == "promoted" and not exploit,
                     "exploit_flagged": exploit, "rows": tuple(t2), "waits_for_diagnosis": not trained_ok}
    ks = {"Theta0-N": D.base_k("N0"), "Theta0-F": D.base_k("F0"),
          "Theta2": int(At[t2[0]]["_row"]["k"]) if t2[0] in At else None}
    cands = {}
    for rung, a in adm.items():
        if a["admissible"] and all(r in At for r in a["rows"]):
            cands[rung] = a["rows"]
    sel = {"finalist": None, "statement": "no admissible rung: no theta finalist"}
    if cands:
        ok = np.ones(len(stratum()), dtype=bool)
        for rr in cands.values():
            for r in rr:
                ok &= np.isfinite(At[r]["bulk_zb1221"].values)
        arrays = {rung: {c: At[rr[c]]["bulk_zb1221"].values[ok] for c in (0, 1)} for rung, rr in cands.items()}
        provenance.check_pairable(*[At[r]["bulk_zb1221"] for rr in cands.values() for r in rr])
        sel = finalist_select(arrays, {r: ks[r] for r in cands})
        if any(adm[r].get("waits_for_gate2c") for r in cands):
            sel["note"] = "a candidate has an undecided guard: the selection waits for Gate 2c"
        if len(cands) >= 1 and sel.get("finalist"):
            base_of = {"Theta0-N": "N0", "Theta0-F": "F0", "Theta2": "N0"}
            V = np.stack([arrays[r][0] for r in cands])
            wc = stats.winners_curse_correction(V, None, n_boot=2000, seed=0)
            fin = sel["finalist"]
            frow = cands[fin][0]
            gain = comps["theta"].get(f"{frow} vs {BA[base_of[fin]]['_row']['name']} (base {base_of[fin]})"
                                      if fin != "Theta2" else f"{frow} vs T0_N_c0", {}).get("headline_dB")
            j = list(cands).index(fin)
            corr = None if gain is None else gain["mean"] - (wc.bias if wc.selected == j else wc.null_bound)
            sel["winners_curse"] = {"candidates": list(cands), "bias": wc.bias, "bias_capped": wc.bias_capped,
                                    "null_bound": wc.null_bound, "argmin_is_finalist": wc.selected == j,
                                    "finalist_gain_vs_base": gain, "corrected_gain": corr,
                                    "rule": "gain - bias if the finalist is the lowest-mean candidate, else gain - "
                                            "null_bound (the bound for any data-dependent selection)"}
    if not trained_ok:
        sel["note"] = ((sel.get("note") + "; ") if sel.get("note") else "") + \
            f"Theta2 is {pairs_status(por)}: the selection waits for its diagnosis"
    res["finalist"] = {"admissibility": adm, "fitted_constants": ks, "selection": sel,
                       "candidates_constant": list(CANDIDATES), "never_finalist": list(NEVER_FINALIST)}
    # ---- controls (PREREG 5) ----------------------------------------------------------------------------------------
    ctl = {}
    for arm in ("NC1", "NC2"):
        for b in ("N", "F"):
            n, t0 = f"{arm}_{b}_c0", f"T0_{b}_c0"
            vb = comps["theta"].get(f"{n} vs {BA[b + '0']['_row']['name']} (base {b}0)", {}).get("headline_dB") \
                if f"{b}0" in BA else None
            v0 = comps["theta"].get(f"{n} vs {t0}", {}).get("headline_dB")
            if vb is None or v0 is None:
                ctl[n] = {"available": False}
                continue
            t0_minus = {"mean": -v0["mean"], "se": v0["se"], "z": -v0["z"], "n": v0["n"]}
            beats = bool(t0_minus["mean"] <= NC_GAIN and t0_minus["z"] <= NC_Z)
            fail = (not beats) or (arm == "NC1" and vb["mean"] <= NC_GAIN and vb["z"] <= NC_Z)
            ctl[n] = {"vs_base": vb, "T0_minus_control": t0_minus, "reading_holds": not fail}
    for s0 in (0, 1):
        n = "NC3_" + por[s0]["T2"][len("T2_"):]
        v = comps["theta"].get(f"{n} vs {por[s0]['T2']}", {}).get("headline_dB")
        if por[s0]["status"] != "ok":
            ctl[n] = {"available": False, "status": por[s0]["status"]}
            continue
        if v is None:
            ctl[n] = {"available": False}
            continue
        t2_minus = {"mean": -v["mean"], "se": v["se"], "z": -v["z"], "n": v["n"]}
        fails = prom.get("verdict") == "promoted" and not (t2_minus["mean"] < 0 and t2_minus["z"] <= -RESOLVED_Z)
        ctl[n] = {"T2_minus_NC3": t2_minus, "reading_holds": not fails,
                  "note": "applies when Theta2 is promoted" if prom.get("verdict") != "promoted" else None}
    for arm in ("GNC1", "GNC2"):
        for b in ("N", "F"):
            n = f"{arm}_{b}_c0"
            vb = comps["geom"].get(f"{n} vs {BA[b + '0']['_row']['name']} (base {b}0)", {}).get("headline_dB") \
                if f"{b}0" in BA else None
            ctl[n] = ({"available": False} if vb is None else
                      {"vs_base": vb, "reading_holds": bool(vb["mean"] > 0 and vb["z"] >= RESOLVED_Z),
                       "reading": "loses against the base (mean > 0 at >= 2 SE)"})
    tx = guards["theta"].get("Tx_N_c0 vs T0_N_c0")
    ctl["Tx_N_c0"] = {"verdicts": {k: (tx or {}).get(k, {}).get("verdict") for k in ("X1", "X2", "G-bulk", "G-region")},
                      "reading_holds": bool(tx) and all(tx[k]["verdict"] == "failed"
                                                        for k in ("X1", "X2", "G-bulk", "G-region"))}
    res["controls"] = ctl
    # ---- convergence (PREREG 4.1) -------------------------------------------------------------------------------------
    res["convergence"] = res["decisions"].get("convergence") or {}
    res["diverged"] = res["decisions"].get("diverged") or {}
    # ---- secondary strata (PREREG 4.7), P/C/D rows ------------------------------------------------------------------
    masks_t, masks_g = strata_masks(False), strata_masks(True)
    res["strata"] = {"theta": {}, "geom": {}}
    pcd = {s.name for s in D.all_zero_specs() if s.cls in ("P", "C", "C+", "C-", "D")} | \
        {record_name(s.name, por) for s in D.fit_specs()} | {"NC3_s0", "NC3_s1", "NC3_s0_x2", "NC3_s1_x2"}
    for t, masks in (("theta", masks_t), ("geom", masks_g)):
        for key, c in comps[t].items():
            if c["arm"] not in pcd:
                continue
            Cc = BA.get(c["comparator"]) if c["cross_boundary"] else A["theta"].get(c["comparator"], A[t].get(c["comparator"]))
            res["strata"][t][key] = strata_table(pair_diffs(A[t][c["arm"]], Cc), masks)
    res["strata_n"] = {k: int(v.sum()) for k, v in masks_g.items()}
    # ---- additivity (PREREG 6.4) ------------------------------------------------------------------------------------
    res["additivity"] = additivity(A, BA, masks_t)
    # ---- information ladder (PREREG 2.3) -------------------------------------------------------------------------------
    lad = {}
    for b in ("N", "F"):
        steps = [(f"T0_{b}_c0", At), (f"Gk_{b}_c0", Ag), (f"Gz_{b}_c0", Ag), (f"G_{b}_c0", Ag)]
        if all(n in tab for n, tab in steps):
            out = {}
            for (n1, t1), (n2, t2_) in zip(steps[:-1], steps[1:]):
                out[f"{n2} - {n1}"] = {"headline_dB": comparison(t2_[n2], t1[n1])["headline_dB"]}
            lad[b] = out
    res["information_ladder"] = lad
    # ---- Theta3 reading (PREREG 4.6) -----------------------------------------------------------------------------------
    t3 = {}
    if "T3_s0" in At and "T3c_s0" in At:
        c = comps["theta"].get("T3_s0 vs T3c_s0", {})
        t3 = {"T3_minus_T3c_dB": c.get("headline_dB"), "dRS_minus_dB": _drs_minus_db(At["T3_s0"], At["T3c_s0"]),
              "X1_X2_T3_vs_T0": {k: guards["theta"].get("T3_s0 vs T0_N_c0", {}).get(k, {}).get("verdict")
                                 for k in ("X1", "X2")},
              "X1_X2_T3c_vs_T0": {k: guards["theta"].get("T3c_s0 vs T0_N_c0", {}).get(k, {}).get("verdict")
                                  for k in ("X1", "X2")},
              "T3c_minus_T0": comps["theta"].get("T3c_s0 vs T0_N_c0", {}).get("headline_dB"),
              "label": "diagnostic only (never_finalist); one seed, no replication, no 'counts'"}
    res["theta3"] = t3
    return res


def _drs_minus_db(A, Cc) -> dict:
    d = pair_diffs(A, Cc)
    return paired0(d["dRS"] - d["dB"])


# ----------------------------------------------------------------------------------------------------------------------
# PREREG 4.7: the learned term g * f_psi of Theta2 against u at fixed cells (figure beside the report; decides nothing)
# ----------------------------------------------------------------------------------------------------------------------
FIG_ZBINS = (0, 8, 16, 24, 32)          # z'-bin centres -193.6, -90.4, 12.7, 115.8, 218.9 mm: where the gate is open
FIG_RINGS = (0, 10)                     # cells of the JSON; the figure shows ring 0 (on the axis)
FIG_P_QUANTILES = (0.25, 0.5, 0.75)     # momenta: quartiles of the TRAINING momenta (kinematics only)
FIG_N_THETA = 64                        # theta grid over the training range
FIG_COLORS = ("#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")   # one-hue ordinal ramp (validated), shallow->deep


def _cpu_base(role: str):
    """The frozen network of a role on the CPU, weights checked against the pinned hash."""
    st, name = D.role_names()[role]
    m = D.models.load_run(f"{st}/{name}", D.models.BuildContext(device="cpu", train=None, seed=0, log=D.log,
                                                                skip_init=True, results_dir=D.runs_root())).eval()
    w = provenance.weights_sha256(m.state_dict())
    if w != D.expected_hashes()[role]["weights_sha256"]:
        D.hard_stop("reference", f"{role}: the CPU copy of the frozen base has weights {w[:12]}, not the pinned hash")
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def theta2_gf(model, lnp_values, theta) -> tuple:
    """g(z'_c) f_psi(X(c), ln p / 3, 10 u m) on the whole grid, shape (n_p, n_theta, N_Z, N_R), CPU, float32 - the
    input of ``Theta2.forward_split`` rebuilt here; checked against the model's own map (bit for bit) for the first
    momentum: log_softmax(l_Theta0 + g f) must equal model(lnp, theta)."""
    import torch
    th = torch.as_tensor(np.asarray(theta, dtype=np.float64))
    out, check = [], None
    with torch.no_grad():
        for i, lp_ in enumerate(lnp_values):
            lnp = torch.full((len(th),), float(lp_), dtype=torch.float32)
            s = cond.u_input(th, model.mask)
            B = len(lnp)
            x = torch.cat([model.base.static[None].expand(B, -1, -1, -1),
                           (lnp / 3)[:, None, None, None].expand(-1, D.common.N_Z, D.common.N_R, 1),
                           s[:, None, None, None].expand(-1, D.common.N_Z, D.common.N_R, 1)], -1)
            gf = model.gate[None, :, None] * model.psi(x).squeeze(-1)
            if i == 0:
                pre = cond.theta0_pre(model.base(lnp), model.template(th), model.abar_fs)
                check = bool(torch.equal(cond.renorm(pre + gf), model(lnp, th)))
            out.append(gf.numpy())
    return np.stack(out), check


def theta2_figure(por: dict, smoke: bool, out_dir=None) -> dict:
    """PREREG 4.7 (review B5): for Theta2 - Theta2c the learned term g * f_psi as a function of u at fixed cells, for
    the runs of record of both chains (T2: mask 1, depends on u; T2c: mask 0, constant in u). CPU only. With
    ``out_dir`` the data (JSON) and the figure (PNG) are written there; returns the record. A chain whose pair of
    record is not complete is left out with the reason; with no chain available nothing is drawn and the record says
    exactly what is missing (a stub)."""
    sets, extras = D.data_cpu()
    th_tr = np.asarray(extras["train"]["theta"], dtype=np.float64)
    theta = np.linspace(th_tr.min(), th_tr.max(), FIG_N_THETA)
    u = 1.0 / np.cos(theta) - cond.U_SHIFT
    p = np.quantile(sets["train"].ev["p"].numpy().astype(np.float64), FIG_P_QUANTILES)
    zc = D.common.ZC.cpu().numpy().astype(np.float64)
    rc = D.common.RC.cpu().numpy().astype(np.float64)
    cells = [{"z_bin": int(k), "z_centre_mm": float(zc[k]), "ring": int(r), "r_centre_mm": float(rc[r])}
             for k in FIG_ZBINS for r in FIG_RINGS]
    rec = {"what": "PREREG 4.7: the learned term g(z') * f_psi of Theta2 (T2, mask 1) and Theta2c (T2c, mask 0) at fixed "
                   "cells against u = 1/cos(theta) - 1.1, for the runs of record; a secondary column, decides nothing",
           "smoke": smoke, "u": u, "theta": theta, "p_GeV": p, "p_quantiles_of_training": list(FIG_P_QUANTILES),
           "cells": cells, "chains": {}, "missing": []}
    T = None
    for ch, pr in sorted(por.items()):
        names = {"T2": pr["T2"], "T2c": pr["T2c"]}
        files = {k: D.stage_dir("theta") / n / D.train.MODEL_FILE for k, n in names.items()}
        if pr["status"] != "ok" or not all(f.exists() for f in files.values()):
            rec["missing"].append(f"chain {ch}: pair of record {names} is {pr['status']} (model files present: "
                                  f"{ {k: f.exists() for k, f in files.items()} })")
            continue
        if T is None:
            T = D.as_hard_stop("reference", "tables of record", cond.load_tables, D.tables_dir(), with_val=False)
        base = _cpu_base(f"N{ch}")
        vals, checks_ = {}, {}
        for k, mask in (("T2", 1), ("T2c", 0)):
            model = cond.load_model(files[k], base, T, expect_spec={"kind": "theta2", "mask": mask})
            gf, ok = theta2_gf(model, np.log(p), theta)
            checks_[k] = ok
            vals[k] = np.stack([gf[:, :, c["z_bin"], c["ring"]] for c in cells], -1)     # (n_p, n_theta, n_cells)
        rec["chains"][ch] = {"runs": names, "values": vals, "self_check_bit_identical": checks_}
    rec["status"] = "built" if rec["chains"] else "NOT BUILT (stub): " + "; ".join(rec["missing"])
    rec["files"] = {"data": f"{FIG_STEM}.json", "figure": f"{FIG_STEM}.png" if rec["chains"] else None}
    if out_dir is not None:
        D.write_json(rec, out_dir / f"{FIG_STEM}.json")
        if rec["chains"]:
            _draw_theta2_figure(rec, out_dir / f"{FIG_STEM}.png")
    return {k: v for k, v in rec.items() if k not in ("chains", "u", "theta")} | \
        {"chains": {ch: {"runs": c["runs"], "self_check_bit_identical": c["self_check_bit_identical"]}
                    for ch, c in rec["chains"].items()}}


def _draw_theta2_figure(rec: dict, path) -> None:
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path = paths.check_output_path(path)
    chains = sorted(rec["chains"])
    ring0 = [i for i, c in enumerate(rec["cells"]) if c["ring"] == 0]
    fig, axes = plt.subplots(len(rec["p_GeV"]), len(chains), figsize=(5.2 * len(chains), 3.0 * len(rec["p_GeV"])),
                             squeeze=False, sharex=True, sharey="row")
    for j, ch in enumerate(chains):
        c = rec["chains"][ch]
        for i, pv in enumerate(rec["p_GeV"]):
            ax = axes[i][j]
            ax.axhline(0.0, color="#9c9c9c", lw=0.8, zorder=1)
            for col, ci in zip(FIG_COLORS, ring0):
                zlab = f"z′ = {rec['cells'][ci]['z_centre_mm']:+.0f} mm"
                ax.plot(rec["u"], c["values"]["T2"][i, :, ci], color=col, lw=1.6, label=f"T2, {zlab}", zorder=3)
                ax.plot(rec["u"], c["values"]["T2c"][i, :, ci], color=col, lw=1.0, ls="--", zorder=2,
                        label=f"T2c, {zlab}")
            ax.grid(True, color="#e6e6e6", lw=0.6)
            ax.set_title(f"chain {ch} ({c['runs']['T2']} / {c['runs']['T2c']}), p = {pv:.2f} GeV "
                         f"(training quartile {rec['p_quantiles_of_training'][i]:.2f})", fontsize=8.5)
            if i == len(rec["p_GeV"]) - 1:
                ax.set_xlabel("u = 1/cos θ − 1.1")
            if j == 0:
                ax.set_ylabel("g(z′) · f_ψ  (log-factor)")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, fontsize=7.5, frameon=False)
    sm = "SMOKE (shortened fits, stand-in objects) - NOT results\n" if rec["smoke"] else ""
    fig.suptitle(f"{sm}Θ2: learned entrance term g·f_ψ against u at fixed cells (ring 0)\nsolid T2 (θ input), dashed "
                 "T2c (θ masked); PREREG 4.7, a secondary column that decides nothing", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93 if rec["smoke"] else 0.95))
    tmp = path.with_name(f".{path.stem}.tmp{os.getpid()}.png")
    fig.savefig(tmp, dpi=120, metadata={"Software": None})
    plt.close(fig)
    os.replace(tmp, path)


ADD_STRATA = ("all", "contained", "side-leaking")


def _split(d, ok, masks: dict) -> dict:
    """paired0 of a per-event difference ``d`` (over the events ``ok``) for all of them and for the contained and the
    side-leaking ones (``masks`` on the same events as ``ok``)."""
    d = np.asarray(d, dtype=np.float64)
    return {"all": paired0(d), **{sk: paired0(d[masks[sk][ok]]) for sk in ADD_STRATA[1:]}}


def additivity(A, BA, masks, d_blind: bool = None) -> dict:
    """PREREG 6.4 (own table, exploratory, no rule), per family and chain, on the report metric (all events) and - a
    separate table - on the bulk metric (the events of S), every quantity for all events, contained and side-leaking
    (Track A/B definition): D_Theta0 = Theta0[base] - Theta0[twin], D_G = G[base] - G[twin], interaction_x =
    D_x - D_blind per event, formed as (x[base] - base) - (x[twin] - twin) (two cross-boundary differences through the
    one function). With ``d_blind`` (default ADDITIVITY_D_BLIND: PREREG 6.4 with Amendment 1) also D_blind = base -
    twin, the registered theta-blind delta with the label D_BLIND_LABEL, used for nothing else; without it D_blind is
    not formed."""
    d_blind = ADDITIVITY_D_BLIND if d_blind is None else bool(d_blind)
    out = {}
    At, Ag = A["theta"], A["geom"]
    S = stratum()
    for fam, b in (("network", "N"), ("closed form", "F")):
        for c in (0, 1):
            base, twin = f"{b}{c}", f"{b}16_{c}"
            if base not in BA or twin not in BA:
                continue
            rec = {}
            for metric_, kind in (("report", "k64"), ("bulk", "bulk_zb1221")):
                sm = {sk: (masks[sk] if metric_ == "report" else masks[sk][S]) for sk in ADD_STRATA[1:]}
                xb, xt = BA[base][kind], BA[twin][kind]
                ok = np.isfinite(xb.values) & np.isfinite(xt.values)
                row = {}
                if d_blind:
                    # PREREG 6.4 with Amendment 1: the registered theta-blind arrays of the frozen object and of its
                    # K = 16 twin - both must be members of the allowed set of bases.json (certified by check S1)
                    for x, who in ((xb, base), (xt, twin)):
                        if getattr(x, "sha256", None) not in _ALLOWED:
                            D.hard_stop("reference", f"additivity: the {kind} array of {who} is not a registered base "
                                        "array of bases.json; D_blind is formed only from those")
                    dbl = provenance.paired_difference(xb, xt, mask=ok)              # two theta-blind arrays
                    row["D_blind"] = {**_split(dbl, ok, sm), "label": D_BLIND_LABEL}
                for arm, tab in (("Theta0", At), ("G", Ag)):
                    nb, nt = (f"T0_{b}_c{c}", f"T0_{b}16_c{c}") if arm == "Theta0" else (f"G_{b}_c{c}", f"G_{b}16_c{c}")
                    if nb not in tab or nt not in tab:
                        continue
                    ab, at = tab[nb][kind], tab[nt][kind]
                    ok2 = ok & np.isfinite(ab.values) & np.isfinite(at.values)
                    dx = provenance.paired_difference(ab, at, mask=ok2)
                    cb = diff(ab, xb, ok2) - diff(at, xt, ok2)                         # interaction, per event
                    row[f"D_{arm}"] = _split(dx, ok2, sm)
                    row[f"interaction_{arm}"] = _split(cb, ok2, sm)
                    z = row[f"interaction_{arm}"]["all"]["z"]
                    row[f"additive_within_2SE_{arm}"] = bool(z is not None and abs(z) < 2.0)
                rec[metric_] = row
            out[f"{fam} chain {c}"] = rec
    return out


# ----------------------------------------------------------------------------------------------------------------------
# markdown
# ----------------------------------------------------------------------------------------------------------------------
ADD_LABELS = {"D_blind": D_BLIND_LABEL, "D_Theta0": "D_Θ0 = Θ0[base] − Θ0[twin]",
              "D_G": "D_G = G[base] − G[twin]",
              "interaction_Theta0": "interaction Θ0 = (Θ0[base] − base) − (Θ0[twin] − twin)",
              "interaction_G": "interaction G = (G[base] − base) − (G[twin] − twin)"}
MASS_LABELS = {"beyond_zb": "beyond z_b", "last_ring": "last ring", "first_z": "first z-bin", "last_z": "last z-bin",
               "outside_bulk": "outside the bulk region"}


def fmt_mass(p) -> str:
    """A paired difference of masses (fractions of the map, not 1e-4 nat)."""
    return "-" if not p or p.get("mean") is None else f"{p['mean']:+.2e} ± {p['se']:.1e}"


def _is_ema(c) -> bool:
    return c.get("label") == EMA_LABEL


def _is_theta3(c) -> bool:
    """Rows of Theta3 / Theta3c (PREREG 4.6 item 4: their report-metric number appears only in the monitor table)."""
    return str(c.get("arm", "")).startswith("T3")


def _primary_rows(res, keys) -> list:
    out = []
    for k in keys:
        v = res["primary"][k]
        if v.get("available"):
            out.append(f"| {k} {v['pairs']} | {fmt(v['chain0'])} | {fmt(v['chain1'])} | {fmt(v['two_chain_mean'])} | "
                       f"{_ok(v['counts'])} | {_ok(v['void'])} |")
        else:
            out.append(f"| {k} {v.get('pairs') or ''} | {v.get('status') or 'not available'} | | | | "
                       f"{_ok(v.get('void'))} |")
    return out


def markdown(res: dict) -> str:
    L = []
    w = L.append
    rd = res["readings"]
    sm = " (SMOKE: shortened fits, stand-in frozen objects and origin; NOT results)" if res["smoke"] else ""
    w(f"# M2C — the θ track and the zero-training geometry arm{sm}\n")
    w(f"Stages `{res['stage']}` / `{res['stage_geom']}`, stream `{res['stream_id']}`. Units: 1e-4 nat per event, "
      "mean ± paired SE. Pre-registration: `results/m2c_theta/PREREG.md`. Bulk, report-metric and guard numbers are in "
      "separate tables.\n")
    w(f"Readings in force ({rd['status']}): X2 by the **{rd['X2_READING']}** reading (both verdicts are printed in "
      f"the guard tables); D_blind in the additivity table: **{'shown' if rd['ADDITIVITY_D_BLIND'] else 'not shown'}**."
      "\n")
    w("## 1. Checks S1–S14\n")
    w("| check | status | summary |\n|---|---|---|")
    for k in sorted(res["checks"], key=lambda x: (int(x.split(":")[0][1:]), x)):
        v = res["checks"][k]
        w(f"| {k} | {v.get('status')} | {str(v.get('summary') or '')[:160]} |")
    w("\n## 2. Headline, θ track: d^B (bulk metric on z_b ≥ 1221 mm)\n")
    w("| comparison | chain 0 | chain 1 | two-chain mean | counts | void |\n|---|---|---|---|---|---|")
    L.extend(_primary_rows(res, ("P1", "P2", "P3", "P4")))
    pr = res["promotion_theta2"]
    if pr.get("available"):
        w(f"\nPromotion of Θ2: (a) {_ok(pr['parts']['a'])}, (b) {_ok(pr['parts']['b'])}, (c) {_ok(pr['parts']['c'])} "
          f"(T2 − T2c {fmt(pr['control_T2_minus_T2c'])}), (d) {_ok(pr['parts']['d'])}, (e) {pr['parts']['e']} → "
          f"**{pr['verdict']}**; mechanism: {pr['mechanism']}.")
    elif pr.get("verdict"):
        w(f"\nPromotion of Θ2: **{pr['verdict']}** ({pr.get('note')}).")
    w("\nRuns of record of the T2 / T2c pairs (PREREG 4.1):\n")
    for ch, p in res["pairs_of_record"].items():
        w(f"- chain {ch}: {p['T2']} / {p['T2c']} ({'the convergence reruns' if p['rerun'] else 'the original fits'}); "
          f"states {p['states']}; pair {p['status']}; originals: {p['originals']}")
    w("\nEvery row of the θ track against its comparator (headline d^B; class from the run list; EMA streams in "
      "section 7):\n")
    w("| row vs comparator | d^B | events without a bulk value |\n|---|---|---|")
    for key, c in res["comparisons"]["theta"].items():
        if _exploit(res, "theta", key) or _is_ema(c):
            continue
        w(f"| {key} | {fmt(c['headline_dB'])} | {c['n_bulk_nan']} |")
    w("\n## 3. Report metric, θ track\n")
    w(f"*{REPORT_CAPTION}*\n")
    w("Θ3 / Θ3c and exploit-flagged arms are not in this table: their report-metric numbers appear only in the monitor "
      "table of section 4 (PREREG 4.4, 4.6 item 4).\n")
    w("| row vs comparator | d^R (all) | d^R\\|S | behind term | normalisation term | mass beyond z_b arm / comp (mean, "
      "max, >0.5) | short events (mean, median, worse) |\n|---|---|---|---|---|---|---|")
    for key, c in res["comparisons"]["theta"].items():
        if _exploit(res, "theta", key) or _is_theta3(c) or _is_ema(c):
            continue
        w(_report_line(key, c))
    w("\n## 4. Guards, θ track (three-valued; G-region governed by flagged*; X2 by PREREG §4.4 with Amendment 1)\n")
    w(_guard_table(res["guards"]["theta"], rd["X2_READING"]))
    w("\nG-mass monitors, θ track (paired difference of the mass, arm − comparator; fractions of the map; reported, "
      "thresholds only through X1):\n")
    w(_mass_table(res["guards"]["theta"]))
    w("\nMonitor table: exploit-flagged arms and Θ3 / Θ3c (their report-metric numbers appear only here; PREREG 4.4, "
      "4.6 item 4):\n")
    w("| flag | row vs comparator | d^R (all) | d^R\\|S | behind term | normalisation term | mass beyond z_b arm / comp "
      "(mean, max, >0.5) | short events (mean, median, worse) |\n|---|---|---|---|---|---|---|---|")
    for key, c in res["comparisons"]["theta"].items():
        if _is_ema(c):
            continue
        flags = (["EXPLOIT-FLAGGED"] if _exploit(res, "theta", key) else []) + \
            (["Θ3 diagnostic (never finalist)"] if _is_theta3(c) else [])
        if flags:
            w(f"| {', '.join(flags)} " + _report_line(key, c))
    if res["theta3"]:
        w(f"\nΘ3 exploit reading (PREREG 4.6 item 5): d^R|S − d^B of T3_s0 − T3c_s0 "
          f"{fmt(res['theta3']['dRS_minus_dB'])}.")
    mon = _monitor_keys(res, "theta")
    w("\nd^R by stratum of the rows above (PREREG 4.7; shown here, not in section 8):\n")
    w(_strata_md({k: v for k, v in res["strata"]["theta"].items() if k in mon}, parts=("dR",)))
    w("\n## 5. The θ finalist (PREREG 4.5)\n")
    f = res["finalist"]
    for r, a in f["admissibility"].items():
        w(f"- {r}: admissible {_ok(a.get('admissible'))} ({ {k: v for k, v in a.items() if k != 'admissible'} })")
    w(f"- fitted constants: {f['fitted_constants']}; selection: **{f['selection'].get('statement')}**"
      + (f" ({f['selection']['note']})" if f["selection"].get("note") else ""))
    for ch_, t in (f["selection"].get("per_chain") or {}).items():
        w(f"\n1-SE table, chain {ch_} (bulk NLL on S, the same events for every candidate; sfm.stats.one_se_select; "
          f"best {t['best']}, eligible {t['eligible']}):\n")
        w("| rung | fitted constants | mean bulk NLL (nat) | Δ against the best | z | within 1 SE | best | selected |\n"
          "|---|---|---|---|---|---|---|---|")
        for e in t["table"]:
            w(f"| {e['name']} | {e['k']} | {e['mean']:.6f} | {fmt({'mean': e['delta'], 'se': e['se']})} | "
              f"{e['z']:+.2f} | {_ok(e['within_1se'])} | {_ok(e['best'])} | {_ok(e['selected'])} |")
    if f["selection"].get("winners_curse"):
        wc = f["selection"]["winners_curse"]
        cg = "-" if wc["corrected_gain"] is None else f"{wc['corrected_gain'] * E4:+.2f}"
        w(f"\n- winner's curse over {wc['candidates']}: bias {wc['bias'] * E4:+.2f}, null bound "
          f"{wc['null_bound'] * E4:+.2f}; finalist's gain against its base {fmt(wc['finalist_gain_vs_base'])}, "
          f"corrected {cg} ({wc['rule']})")
    w("\n## 6. Controls of the θ track (PREREG 5)\n")
    for n, c in res["controls"].items():
        if n.startswith("GNC"):
            continue
        w(_control_line(n, c))
    w("\n## 7. Diagnostics\n")
    if res["theta3"]:
        t3 = res["theta3"]
        w(f"- Θ3 ({t3['label']}): T3 − T3c d^B {fmt(t3['T3_minus_T3c_dB'])}; X1/X2 of T3 vs T0 {t3['X1_X2_T3_vs_T0']}, "
          f"of T3c vs T0 {t3['X1_X2_T3c_vs_T0']}; T3c − T0 d^B {fmt(t3['T3c_minus_T0'])} (its d^R|S − d^B reading is in "
          "the monitor table)")
    for key, c in res["comparisons"]["theta"].items():
        if key.split(" ")[0].startswith(("T1d", "T1n", "T0h", "T0_N16", "T0_F16")):
            w(f"- {key}: d^B {fmt(c['headline_dB'])}")
    w(f"\n{EMA_LABEL[0].upper() + EMA_LABEL[1:]} - every EMA row against the Θ0 start of its chain (headline d^B):\n")
    w("| EMA row vs start | d^B | events without a bulk value |\n|---|---|---|")
    for key, c in res["comparisons"]["theta"].items():
        if _is_ema(c):
            w(f"| {key} | {fmt(c['headline_dB'])} | {c['n_bulk_nan']} |")
    w("\n## 8. Secondary strata, θ track (d^B and d^R in separate tables; the d^R strata of Θ3 / Θ3c and of "
      "exploit-flagged arms are in the monitor table of section 4)\n")
    w(_strata_md(res["strata"]["theta"], hide_dR=_monitor_keys(res, "theta")))
    fg = res.get("figure") or {}
    w("\nFigure (PREREG 4.7, Θ2 − Θ2c): the learned term g·f_ψ against u at fixed cells — "
      + (f"`{fg['files']['figure']}` (data `{fg['files']['data']}`) beside this report; chains "
         f"{sorted(fg.get('chains') or {})}; model self-check (bit for bit) "
         f"{ {ch: c['self_check_bit_identical'] for ch, c in (fg.get('chains') or {}).items()} }"
         + (f"; not drawn: {fg['missing']}" if fg.get("missing") else "")
         if fg.get("files", {}).get("figure") else f"{fg.get('status') or 'not built in this call'}") + ".")
    w("\n## 9. Additivity (PREREG §6.4 with Amendment 1; exploratory, no rule)\n")
    if rd["ADDITIVITY_D_BLIND"]:
        w(D_BLIND_CAPTION + "\n")
    w("Report metric (all events; contained / side-leaking by the Track A/B definition):\n")
    w(_additivity_md(res["additivity"], "report"))
    w("\nBulk metric (the events of S; contained / side-leaking by the Track A/B definition) — a separate table:\n")
    w(_additivity_md(res["additivity"], "bulk"))
    w(f"\n## 10. {GEOM_TITLE}\n")
    w("| comparison | chain 0 | chain 1 | two-chain mean | counts | void |\n|---|---|---|---|---|---|")
    L.extend(_primary_rows(res, ("P5", "P6")))
    w("\n| row vs comparator | frame origin | d^B |\n|---|---|---|")
    for key, c in res["comparisons"]["geom"].items():
        lab = ORIGIN_CLASS.get(res["comparisons"]["geom"][key].get("inputs") or _inputs(res, key), "")
        w(f"| {key} | {lab} | {fmt(c['headline_dB'])} |")
    w(f"\nReport metric of the geometry arm. *{REPORT_CAPTION}*\n")
    w("| row vs comparator | d^R (all) | d^R\\|S | behind term | normalisation term | mass beyond z_b | short events |\n"
      "|---|---|---|---|---|---|---|")
    for key, c in res["comparisons"]["geom"].items():
        w(_report_line(key, c))
    w("\nGuards of the geometry arm (X1, X2 printed, not applied):\n")
    w(_guard_table(res["guards"]["geom"], rd["X2_READING"]))
    w("\nG-mass monitors of the geometry arm (paired difference of the mass, arm − comparator; fractions of the map):\n")
    w(_mass_table(res["guards"]["geom"]))
    w("\nControls of the geometry arm (PREREG 5: another event's acceptance; permuted inside θ quintiles):\n")
    for n, c in res["controls"].items():
        if n.startswith("GNC"):
            w(_control_line(n, c))
    w("\nInformation ladder (all rows conditioned; paired steps):\n")
    for b, steps in res["information_ladder"].items():
        w(f"- {b}*0: " + "; ".join(f"{k} {fmt(v['headline_dB'])}" for k, v in steps.items()))
    w("\nSecondary strata of the geometry arm:\n")
    w(_strata_md(res["strata"]["geom"]))
    w("\n## Convergence and divergence\n")
    for n, c in res["convergence"].items():
        vals = "" if n.startswith("T3") else f"V_a {c.get('V_a', 0):.6f}, V_b {c.get('V_b', 0):.6f}, "
        w(f"- {n}: " + (f"{vals}move {c['move'] * E4:.2f} -> "
                        f"{'converged' if c['converged'] else 'NOT converged'}"
                        + (" (forced in the smoke mode)" if c.get("forced_in_the_smoke_mode") else "")
                        + (f"; reruns {c['reruns']}" if c.get("reruns") else "")
                        if c.get("available") else f"not available ({c.get('reason')})"))
    for n, d in res["diverged"].items():
        w(f"- DIVERGED {n}: {d}")
    return "\n".join(L) + "\n"


def _control_line(n, c) -> str:
    return (f"- {n}: " + ("not available" + (f" ({c['status']})" if c.get("status") else "")
                          if c.get("available") is False else
                          f"reading holds: {_ok(c.get('reading_holds'))}; "
                          + "; ".join(f"{k} {fmt(v) if isinstance(v, dict) and 'mean' in v else v}"
                                      for k, v in c.items() if k not in ("reading_holds",))))


def _inputs(res, key):
    n = key.split(" ")[0]
    s = D.zspec_map().get(n)
    return s.inputs if s else None


def _exploit(res, t, key) -> bool:
    return bool(res["guards"][t].get(key, {}).get("exploit_flagged"))


def _report_line(key, c) -> str:
    m = c.get("mass_beyond_zb") or {}
    ma = m.get("arm") or {}
    mc = m.get("comparator") or {}
    se = c["short_events"]
    return (f"| {key} | {fmt(c['report_dR'])} | {fmt(c['report_dR_S'])} | {fmt(c.get('behind_term'))} | "
            f"{fmt(c.get('normalisation_term'))} | "
            + (f"{ma.get('mean', 0):.4f}/{mc.get('mean', 0):.4f}, {ma.get('max', 0):.3f}/{mc.get('max', 0):.3f}, "
               f"{ma.get('above_0.5', 0)}/{mc.get('above_0.5', 0)}" if m else "-")
            + f" | {fmt(se['mean'])}, {se['median'] * E4 if se['median'] is not None else '-':.3}, "
              f"{se['worse_than_1e-4']}/{se['n']} |")


def _guard_table(G: dict, x2_reading: str) -> str:
    """Three-valued guards; X2 with both readings (PREREG 4.4 with Amendment 1): the governing one decides the set and
    the exploit flag; beside it the other, which decides nothing (with the amended rule: the literal wording)."""
    head = {"distance": ("X2 (three-valued rule, governing)" if x2_reading == "distance" else
                         "X2 (three-valued rule; decides nothing)"),
            "table": (f"X2 ({X2_TABLE_LABEL})" if x2_reading != "table" else
                      "X2 (literal wording of the table, governing: alternative reading)")}
    rows = ["| comparison | G-bulk | G-K | G-region (flagged*) | flagged (printed) | X1 | "
            f"{head['distance']} | {head['table']} | set | exploit flag |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for key, g in G.items():
        x2 = g["X2"]
        rows.append(f"| {key} | {g['G-bulk']['verdict']} | {g['G-K']['verdict']} | {g['G-region']['verdict']} "
                    f"(margin {fmt(g['G-region'].get('margin'))}) | "
                    f"{g['G-region (flagged, printed, not governing)']['verdict']} | {g['X1']['verdict']} | "
                    f"{x2.get('verdict_distance', x2['verdict'])} | {x2.get('verdict_table', x2['verdict'])} | "
                    f"{g['set']} ({g['X1_X2']}) | {_ok(g['exploit_flagged'])} |")
    return "\n".join(rows)


def _mass_table(G: dict) -> str:
    rows = ["| comparison | " + " | ".join(MASS_LABELS[m] for m in MASS_MONITORS) + " |",
            "|---|" + "---|" * len(MASS_MONITORS)]
    for key, g in G.items():
        gm = g.get("G-mass") or {}
        rows.append(f"| {key} | " + " | ".join(fmt_mass(gm.get(m)) for m in MASS_MONITORS) + " |")
    return "\n".join(rows)


def _additivity_md(A: dict, metric_: str) -> str:
    rows = ["| family, chain | quantity | all events | contained | side-leaking | additive within 2 SE |",
            "|---|---|---|---|---|---|"]
    for k, v in A.items():
        row = v.get(metric_) or {}
        for q, val in row.items():
            if q.startswith("additive_within"):
                continue
            add = _ok(row.get(f"additive_within_2SE_{q.split('_', 1)[1]}")) if q.startswith("interaction_") else ""
            lab = val.get("label") or ADD_LABELS.get(q, q)
            rows.append(f"| {k} | {lab} | {fmt(val['all'])} | {fmt(val['contained'])} | "
                        f"{fmt(val['side-leaking'])} | {add} |")
    return "\n".join(rows) if len(rows) > 2 else "(none)"


def _monitor_keys(res, t) -> set:
    """Comparisons whose report-metric numbers appear only in the monitor table: exploit-flagged arms (PREREG 4.4)
    and Theta3 / Theta3c (PREREG 4.6 item 4)."""
    return {k for k, c in res["comparisons"][t].items() if _exploit(res, t, k) or _is_theta3(c)}


def _strata_md(S: dict, parts=("dB", "dR"), hide_dR=()) -> str:
    if not S:
        return "(none)"
    keys = list(next(iter(S.values()))["dB"])
    out = []
    for part, title in (("dB", "d^B by stratum:"), ("dR", "d^R by stratum:")):
        if part not in parts:
            continue
        out += [("\n" if out else "") + title + "\n", "| comparison | " + " | ".join(keys) + " |",
                "|---|" + "---|" * len(keys)]
        for k, v in S.items():
            if part == "dR" and k in hide_dR:
                continue
            out.append(f"| {k} | " + " | ".join(fmt(v[part][s]) for s in keys) + " |")
    return "\n".join(out)


def run(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    D.configure(args.smoke)
    if not D.CTX.batch:
        D.CTX.batch = D.lib.start(f"run_m2c_report ({D.stage()})")
    res = collect(args.smoke)
    res["figure"] = theta2_figure(res["pairs_of_record"], args.smoke, out_dir=D.stage_dir("theta"))
    res["created_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    D.write_json(res, D.stage_dir("theta") / "results_m2c.json")
    md = markdown(res)
    f = D.stage_dir("theta") / "RESULTS_m2c.md"
    paths.check_output_path(f)
    f.write_text(paths.scrub_str(md))
    print(md)
    print(f"wrote {paths.portable(f)}")
    return 0


def main(argv=None) -> int:
    try:
        return run(argv)
    except D.hard_errors() as err:
        D._stop_line("hard", str(err) if isinstance(err, D.HardStop) else
                     f"{getattr(err, 'check', None) or type(err).__name__} check failed: {type(err).__name__}: {err}")
        return D.HARD_STOP_EXIT


if __name__ == "__main__":
    sys.exit(main())
