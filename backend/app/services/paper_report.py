"""Cumulative (whole-paper) report: aggregate per-claim verdicts.

Each confirmed claim contributes the verdict of its latest
verdict-bearing run (status ``completed`` or ``not_reproducible`` with a
verdict). Claims whose newest activity is queued/running, or whose runs
only failed/were cancelled, or that have never run, count as *pending*;
an older verdict still counts while a re-run is in flight.

Overall verdict rule (also documented in README.md). Let R/P/N/X be the
numbers of confirmed claims whose latest verdict is Replicated /
Partially Replicated / Not Replicated / Not Reproducible (pending
claims do not vote):

- no verdicts at all                       -> Pending
- all verdicts Replicated                  -> Replicated
- all verdicts Not Reproducible            -> Not Reproducible
- all verdicts Not Replicated              -> Not Replicated
- R > 0 and N > 0                          -> Mixed
- N > 0 and R == 0: P > N -> Partially Replicated,
                    N > P -> Not Replicated,
                    P == N -> Mixed
- otherwise (only R/P/X verdicts, with at least one P or X)
                                           -> Partially Replicated

In-progress rule: with ``done`` verdict-bearing claims out of
``total`` confirmed, ``done < total`` means the verdict is still in
progress. Below half done (or none done) the overall verdict stays
Pending and the verdict computed from the finished claims is reported
separately as ``provisional_verdict`` (null when none are done); at
half or more done the computed verdict becomes the overall verdict,
labelled in progress, until every confirmed claim has a verdict.
``verdict_label`` carries the display form, e.g.
``Pending · in progress (4/47 done)`` or
``Partially Replicated · in progress (3/4 done)``; when nothing is
confirmed or everything is done, ``in_progress`` is false,
``provisional_verdict`` is null, and the label is the overall verdict.

A verdict run that completed fewer seeds than its config requested
(e.g. 2 of 5, the rest failed/timed out) is flagged partial on its
per-claim entry (``seeds_completed``/``seeds_expected``/
``partial_seeds``), in the Markdown table, and in the one-liner; its
mean/CI/deviation rest on the completed seeds only.  Legacy runs
whose config records no seeds are never flagged.

Deviation is reported in percentage points for ratio metrics only
(|reproduced mean - claimed| x 100, both normalised to canonical
fractions).  Non-ratio claims (e.g. RMSE) have no meaningful "points"
scale -- whatever unit label a legacy row carries -- so their
``deviation_points`` is null and they are excluded from
``mean_deviation_points``.
"""
from ..models import Claim, Run
from ..serializers import paper_dict
from .verdict import (NOT_REPLICATED, NOT_REPRODUCIBLE, PARTIALLY, REPLICATED,
                      seed_completion)

PENDING = "Pending"
MIXED = "Mixed"

RULE = (
    "Overall verdict aggregates the latest verdict-bearing run of each "
    "confirmed claim (pending claims do not vote): no verdicts -> Pending; "
    "all Replicated -> Replicated; all Not Reproducible -> Not "
    "Reproducible; all Not Replicated -> Not Replicated; any Replicated "
    "together with any Not Replicated -> Mixed; Not Replicated present "
    "with no Replicated -> Partially Replicated if partially-replicated "
    "claims outnumber not-replicated ones, Not Replicated if the reverse, "
    "Mixed if equal; any other mix of Replicated / Partially Replicated / "
    "Not Reproducible -> Partially Replicated. While confirmed claims "
    "remain pending the verdict is in progress: below half done the "
    "overall verdict stays Pending and the verdict computed from the "
    "finished claims is reported as provisional; at half or more done "
    "the computed verdict is shown, labelled in progress, until all "
    "confirmed claims have verdicts."
)

_VERDICT_STATUSES = ("completed", "not_reproducible")
_ACTIVE_STATUSES = ("queued", "running")
_KNOWN_VERDICTS = (REPLICATED, PARTIALLY, NOT_REPLICATED, NOT_REPRODUCIBLE)


def overall_verdict(replicated=0, partially=0, not_replicated=0,
                    not_reproducible=0) -> str:
    """Apply the documented aggregate rule to verdict counts."""
    r, p, n, x = replicated, partially, not_replicated, not_reproducible
    total = r + p + n + x
    if total == 0:
        return PENDING
    if r == total:
        return REPLICATED
    if x == total:
        return NOT_REPRODUCIBLE
    if n == total:
        return NOT_REPLICATED
    if r > 0 and n > 0:
        return MIXED
    if n > 0:  # and r == 0 here
        if p > n:
            return PARTIALLY
        if n > p:
            return NOT_REPLICATED
        return MIXED
    # Only R/P/X remain, and not all-R / all-X (handled above), so at
    # least one partial or not-reproducible verdict is present.
    return PARTIALLY


def _claimed_fraction(claim, run):
    """Canonical claimed value: fraction for ratio metrics, raw else.

    A run's stored claimed_value goes through the same canonicalisation
    as the claim row, so a pre-rule percent magnitude (94.07) compares
    as 0.9407; an implausible value yields None, never the raw number
    dressed up as a fraction.
    """
    from .claim_values import claimed_fraction
    if run is not None and run.get("claimed_value") is not None:
        return claimed_fraction(run["claimed_value"], claim.get("unit"),
                                claim.get("metric", "accuracy"),
                                claim.get("source_text", ""))
    value = claim.get("reported_value")
    if value is None:
        return None
    return claimed_fraction(value, claim.get("unit"),
                            claim.get("metric", "accuracy"),
                            claim.get("source_text", ""))


def _canonical_fraction_value(value):
    """Reproduced mean as a canonical fraction, or None.

    Percent magnitudes (1 < mean <= 100, from pre-rule runs) convert;
    anything else outside [-1, 1] is not a fraction and has no
    percentage-point deviation.  Booleans/non-finite are rejected.
    """
    import math
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        v = float(value)
    except OverflowError:
        return None
    if not math.isfinite(v):
        return None
    if 1.0 < abs(v) <= 100.0:
        v /= 100.0
    return v if -1.0 <= v <= 1.0 else None


def _deviation_points(claim, run):
    """|mean - claimed| in percentage points; None unless ratio metric.

    The metric decides, not the unit label: an RMSE row mislabelled
    "percent" still has no points scale.
    """
    from .claim_values import is_ratio_metric
    if run is None or run.get("mean") is None:
        return None
    if not is_ratio_metric(claim.get("metric")):
        return None
    claimed = _claimed_fraction(claim, run)
    mean = _canonical_fraction_value(run["mean"])
    if claimed is None or mean is None or not (0.0 <= claimed <= 1.0):
        return None
    return abs(mean - claimed) * 100.0


def _claim_entry(claim, runs):
    """Normalise one confirmed claim + its runs into a report row."""
    # Canonical value/unit, like the claim serializer: pre-rule rows
    # (0.9407 labelled "percent") must display as 0.9407 fraction here
    # too, not pair the canonical claimed_value with the raw unit.
    from .claim_values import canonical_claim
    claim = canonical_claim({
        "metric": claim.get("metric"),
        "reported_value": claim.get("reported_value"),
        "unit": claim.get("unit"),
        "source_text": claim.get("source_text") or "",
        **{k: claim.get(k) for k in
           ("id", "dataset", "method", "confirmed")},
    })
    runs = sorted(runs, key=lambda r: r["id"])
    verdict_run = None
    for run in runs:
        if run.get("status") in _VERDICT_STATUSES \
                and run.get("verdict") in _KNOWN_VERDICTS:
            verdict_run = run  # ascending id: last match is latest
    active = [r for r in runs if r.get("status") in _ACTIVE_STATUSES]
    shown = verdict_run or (active[-1] if active else (runs[-1] if runs else None))
    # Seed completion of the verdict-bearing run only: a re-run still
    # in flight must not flag (or unflag) the verdict on display.
    seeds = (seed_completion(verdict_run.get("results") or [],
                             verdict_run.get("config"))
             if verdict_run else {"seeds_completed": 0,
                                  "seeds_expected": None,
                                  "partial_seeds": False})
    return {
        "claim_id": claim["id"],
        "dataset": claim.get("dataset") or "",
        "method": claim.get("method") or "",
        "metric": claim.get("metric") or "",
        "reported_value": claim.get("reported_value"),
        "unit": claim.get("unit") or "fraction",
        "confirmed": bool(claim.get("confirmed")),
        "status": shown["status"] if shown else "pending",
        "verdict": verdict_run["verdict"] if verdict_run else None,
        "run_id": shown["id"] if shown else None,
        "claimed_value": _claimed_fraction(claim, verdict_run or shown),
        "mean": verdict_run.get("mean") if verdict_run else None,
        "std": verdict_run.get("std") if verdict_run else None,
        "ci_low": verdict_run.get("ci_low") if verdict_run else None,
        "ci_high": verdict_run.get("ci_high") if verdict_run else None,
        **seeds,
        "deviation_points": _deviation_points(claim, verdict_run),
        "_active": bool(active),
    }


def aggregate(claims, runs_by_claim):
    """Aggregate confirmed claims (dicts) + runs grouped by claim id.

    Returns counts/progress/overall/one-liner/mean deviation and the
    per-claim rows. Pure: no database access, so the rule is unit
    testable and list views can batch-load rows for many papers.
    """
    confirmed = [c for c in claims if c.get("confirmed")]
    entries = [_claim_entry(c, runs_by_claim.get(c["id"], []))
               for c in confirmed]
    counts = {
        "replicated": sum(1 for e in entries if e["verdict"] == REPLICATED),
        "partially_replicated": sum(1 for e in entries
                                    if e["verdict"] == PARTIALLY),
        "not_replicated": sum(1 for e in entries
                              if e["verdict"] == NOT_REPLICATED),
        "not_reproducible": sum(1 for e in entries
                                if e["verdict"] == NOT_REPRODUCIBLE),
        "pending": sum(1 for e in entries if e["verdict"] is None),
        "total_confirmed": len(entries),
    }
    deviations = [e["deviation_points"] for e in entries
                  if e["deviation_points"] is not None]
    mean_deviation = (sum(deviations) / len(deviations)) if deviations else None
    progress = {
        "done": len(entries) - counts["pending"],
        "total": len(entries),
        "active": sum(1 for e in entries if e["_active"]),
    }
    computed = overall_verdict(counts["replicated"],
                               counts["partially_replicated"],
                               counts["not_replicated"],
                               counts["not_reproducible"])
    done, total = progress["done"], progress["total"]
    if total == 0 or done == total:
        overall, provisional, in_progress = computed, None, False
        verdict_label = overall
    elif done == 0 or done / total < 0.5:
        overall, in_progress = PENDING, True
        provisional = computed if done else None
        verdict_label = f"Pending · in progress ({done}/{total} done)"
    else:
        overall, provisional, in_progress = computed, computed, True
        verdict_label = f"{computed} · in progress ({done}/{total} done)"
    for e in entries:
        del e["_active"]
    return {
        "overall_verdict": overall,
        "in_progress": in_progress,
        "provisional_verdict": provisional,
        "verdict_label": verdict_label,
        "one_liner": _one_liner(
            counts, mean_deviation,
            partial_claims=sum(1 for e in entries if e["partial_seeds"])),
        "rule": RULE,
        "counts": counts,
        "progress": progress,
        "mean_deviation_points": mean_deviation,
        "claims": entries,
    }


def _one_liner(counts, mean_deviation, partial_claims=0) -> str:
    total = counts["total_confirmed"]
    if total == 0:
        return "No confirmed claims yet"
    noun = "claim" if total == 1 else "claims"
    line = f"{counts['replicated']} of {total} {noun} replicated"
    if mean_deviation is not None:
        line += f"; mean deviation {mean_deviation:.1f} points"
    if counts["pending"]:
        line += f"; {counts['pending']} pending"
    if partial_claims:
        noun = "claim" if partial_claims == 1 else "claims"
        line += f"; ⚠ {partial_claims} {noun} on partial seeds"
    return line


# ------------------------------------------------------------------ DB side
_CLAIM_COLS = (Claim.id, Claim.paper_id, Claim.dataset, Claim.method,
               Claim.metric, Claim.reported_value, Claim.unit,
               Claim.confirmed, Claim.source_text)
_RUN_COLS = (Run.id, Run.claim_id, Run.status, Run.verdict,
             Run.claimed_value, Run.mean, Run.std, Run.ci_low, Run.ci_high,
             # Small JSON blobs (per-seed values; sanitised config) so
             # partial-seed flagging needs no extra query; logs and
             # paper full text still never load here.
             Run.results, Run.config)


def _load(db, paper_ids):
    """Batch-load claims + runs for papers (2 queries, no N+1).

    Only the columns the aggregate needs are selected, so run logs and
    paper full text never load for list views.
    """
    claims_by_paper = {pid: [] for pid in paper_ids}
    if not paper_ids:
        return claims_by_paper, {}
    claim_rows = (db.query(*_CLAIM_COLS)
                  .filter(Claim.paper_id.in_(paper_ids))
                  .order_by(Claim.id).all())
    claims = [dict(row._mapping) for row in claim_rows]
    for claim in claims:
        claims_by_paper.setdefault(claim["paper_id"], []).append(claim)
    # All claims (not just confirmed): summaries also report total /
    # active run counts for delete + bulk-cancel UI. aggregate() only
    # reads runs of confirmed claims, so verdicts are unaffected.
    claim_ids = [c["id"] for c in claims]
    runs_by_claim = {}
    if claim_ids:
        run_rows = (db.query(*_RUN_COLS)
                    .filter(Run.claim_id.in_(claim_ids))
                    .order_by(Run.id).all())
        for row in run_rows:
            run = dict(row._mapping)
            runs_by_claim.setdefault(run["claim_id"], []).append(run)
    return claims_by_paper, runs_by_claim


def paper_summaries(db, papers):
    """{paper_id: enrichment} for list/detail views, batch-loaded."""
    claims_by_paper, runs_by_claim = _load(db, [p.id for p in papers])
    summaries = {}
    for paper in papers:
        claims = claims_by_paper.get(paper.id, [])
        agg = aggregate(claims, runs_by_claim)
        paper_runs = [r for c in claims
                      for r in runs_by_claim.get(c["id"], [])]
        summaries[paper.id] = {
            "claims_count": len(claims),
            "runs_count": len(paper_runs),
            "active_runs": sum(1 for r in paper_runs
                               if r.get("status") in _ACTIVE_STATUSES),
            "confirmed_count": agg["counts"]["total_confirmed"],
            # Null (not "Pending") when nothing is confirmed yet, so the
            # UI can distinguish "not started" from "awaiting verdicts".
            "overall_verdict": (agg["overall_verdict"]
                                if agg["counts"]["total_confirmed"] else None),
            "in_progress": agg["in_progress"],
            "verdict_label": (agg["verdict_label"]
                              if agg["counts"]["total_confirmed"] else None),
            "provisional_verdict": agg["provisional_verdict"],
            "progress": agg["progress"],
            "one_liner": agg["one_liner"],
        }
    return summaries


def build_paper_report(db, paper) -> dict:
    claims_by_paper, runs_by_claim = _load(db, [paper.id])
    agg = aggregate(claims_by_paper.get(paper.id, []), runs_by_claim)
    return {"paper": paper_dict(paper), **agg}


def _fmt(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def paper_report_markdown(report: dict) -> str:
    paper, counts = report["paper"], report["counts"]
    label = report.get("verdict_label") or report["overall_verdict"]
    lines = [
        f"# Cumulative Replication Report — {paper['title']}",
        "",
        f"## Overall verdict: {label}",
        "",
    ]
    provisional = report.get("provisional_verdict")
    if report["overall_verdict"] == PENDING and provisional \
            and provisional != PENDING:
        progress = report.get("progress") or {}
        lines += [
            (f"Provisional verdict from completed claims: {provisional} "
             f"({progress.get('done', 0)} of {progress.get('total', 0)} "
             "confirmed claims done; final verdict pending)."),
            "",
        ]
    lines += [
        report["one_liner"] + ".",
        "",
        (f"Confirmed claims: {counts['total_confirmed']} · "
         f"Replicated: {counts['replicated']} · "
         f"Partially Replicated: {counts['partially_replicated']} · "
         f"Not Replicated: {counts['not_replicated']} · "
         f"Not Reproducible: {counts['not_reproducible']} · "
         f"Pending: {counts['pending']}"),
    ]
    if report["mean_deviation_points"] is not None:
        partial = sum(1 for e in report["claims"]
                      if e.get("partial_seeds"))
        lines.append(f"Mean deviation: "
                     f"{report['mean_deviation_points']:.1f} percentage points "
                     "(ratio-metric claims only"
                     + (f"; includes {partial} partial-seed "
                        f"{'claim' if partial == 1 else 'claims'}"
                        if partial else "")
                     + ").")
    lines += ["", "## Per-claim results", "",
              "| Claim | Dataset | Method | Metric | Claimed | Reproduced "
              "mean | Deviation (points) | Status | Verdict |",
              "|---|---|---|---|---|---|---|---|---|"]
    for e in report["claims"]:
        def cell(text):
            return str(text or "—").replace("|", "\\|")
        claimed = _fmt(e["claimed_value"])
        if e["claimed_value"] is not None and e.get("unit"):
            claimed += f" {e['unit']}"
        mean = _fmt(e["mean"])
        if e.get("partial_seeds"):
            mean += (f" ⚠ Partial: {e['seeds_completed']} of "
                     f"{e['seeds_expected']} seeds completed")
        lines.append(
            f"| {e['claim_id']} | {cell(e['dataset'])} | {cell(e['method'])} "
            f"| {cell(e['metric'])} | {claimed} "
            f"| {mean} | {_fmt(e['deviation_points'], 1)} "
            f"| {e['status']} | {e['verdict'] or 'Pending'} |")
    if not report["claims"]:
        lines.append("| — | No confirmed claims yet | | | | | | | |")
    lines += ["", "## How the overall verdict is decided", "",
              report["rule"], "",
              "_AI assisted reading, searching and coding; every verdict "
              "comes only from executed experiments and statistics._", ""]
    return "\n".join(lines)
