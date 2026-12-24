#!/usr/bin/env python3
"""Offline benchmark harness for Research Replication Engine.

Runs claim extraction over every fixture in ``fixtures.json`` and, for
fixtures marked ``replicate: true``, executes a reimplementation of the
headline claim across several seeds and grades it with the backend verdict
engine. No network is used: LLM extraction keys are cleared (unless
``--allow-llm`` is passed) and replicable fixtures use scikit-learn bundled
datasets.

Usage:
    python benchmark/run_benchmark.py [--seeds 0,1,2] [--json out.json]
                                      [--fixtures benchmark/fixtures.json]
                                      [--timeout 120] [--strict]

Exit code is 0 when every fixture passes, 1 when any fixture fails, and 2
when the harness itself cannot run (bad fixtures file, backend import error).

Backend integration is deliberately defensive because the backend services
are evolving: the harness prefers ``app.services.pipeline
.execute_claim_replication`` when it exists with a compatible signature and
otherwise calls ``extraction.extract_claims``,
``reimplementation.generate_experiment(claim, experiment="reimplement")``,
``runner.run_experiment`` and ``verdict.judge`` directly. If the
"reimplement" experiment kind is unavailable it falls back to the "demo"
experiment and marks the fixture *degraded* (the reproduced number then
comes from the demo experiment, not from the claimed dataset/method).
``--strict`` makes degraded fixtures fail.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
DEFAULT_FIXTURES = Path(__file__).resolve().parent / "fixtures.json"

GRADED_VERDICTS = {"Replicated", "Partially Replicated", "Not Replicated"}
VERDICT_ABBREV = {
    "Replicated": "Repl",
    "Partially Replicated": "Partial",
    "Not Replicated": "NotRepl",
    "Not Reproducible": "NotReprod",
}
VALUE_TOLERANCE = 0.011  # fraction units; == 1.1 percentage points


class ClaimLike(SimpleNamespace):
    """Claim object supporting both attribute and dict-style access.

    Backend services have used attribute access (``claim.method``); accepting
    ``claim["method"]`` / ``claim.get(...)`` too keeps the harness working if
    a service switches to plain dicts.
    """

    def __getitem__(self, key):
        return getattr(self, key)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def keys(self):
        return list(vars(self).keys())


def get_field(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def normalise_metric(metric) -> str:
    m = str(metric or "").strip().lower().replace("_", "-").replace(" ", "-")
    aliases = {"f1": "f1-score", "f1macro": "f1-macro", "rocauc": "roc-auc"}
    return aliases.get(m, m)


def to_fraction(value, unit) -> float:
    v = float(value)
    if str(unit or "").lower() == "percent" or v > 1.0:
        return v / 100.0
    return v


def load_fixtures(path: Path) -> list:
    data = json.loads(path.read_text(encoding="utf-8"))
    fixtures = data["fixtures"] if isinstance(data, dict) else data
    if not isinstance(fixtures, list) or not fixtures:
        raise ValueError(f"No fixtures found in {path}")
    return fixtures


def load_services(allow_llm: bool):
    """Import backend services directly (no HTTP, no database)."""
    if not allow_llm:
        # Benchmark must be offline and reproducible: force heuristic
        # extraction even if the shell happens to carry an LLM key. This has
        # to happen before app.config reads the environment.
        os.environ["LLM_API_KEY"] = ""
        os.environ["OPENAI_API_KEY"] = ""
    sys.path.insert(0, str(BACKEND_DIR))
    from app.services.extraction import extract_claims
    from app.services.reimplementation import generate_experiment
    from app.services.runner import run_experiment
    from app.services.verdict import judge

    pipeline_fn = None
    try:
        from app.services.pipeline import execute_claim_replication

        pipeline_fn = execute_claim_replication
    except Exception:
        pipeline_fn = None  # older backend: direct service calls below
    return SimpleNamespace(
        extract_claims=extract_claims,
        generate_experiment=generate_experiment,
        run_experiment=run_experiment,
        judge=judge,
        execute_claim_replication=pipeline_fn,
    )


def run_extraction(services, text: str):
    """Return (claims_as_dicts, method_label)."""
    result = services.extract_claims(text)
    method = "unknown"
    claims = result
    if isinstance(result, tuple) and len(result) == 2:
        claims, method = result
    elif isinstance(result, dict):
        method = result.get("method", method)
        claims = result.get("claims", [])
    normalised = []
    for c in claims or []:
        normalised.append({
            "dataset": get_field(c, "dataset", "") or "",
            "method": get_field(c, "method", "") or "",
            "metric": normalise_metric(get_field(c, "metric", "")),
            "reported_value": float(get_field(c, "reported_value")),
            "unit": get_field(c, "unit", "fraction") or "fraction",
        })
    return normalised, str(method)


def score_extraction(expected_claims, extracted):
    """Greedy one-to-one match on metric + value within tolerance."""
    used = [False] * len(extracted)
    matched = 0
    details = []
    for exp in expected_claims:
        exp_metric = normalise_metric(exp["metric"])
        exp_value = to_fraction(exp["reported_value"], exp.get("unit"))
        hit = None
        for i, got in enumerate(extracted):
            if used[i] or got["metric"] != exp_metric:
                continue
            if abs(to_fraction(got["reported_value"], got["unit"]) - exp_value) <= VALUE_TOLERANCE + 1e-9:
                hit = i
                break
        if hit is not None:
            used[hit] = True
            matched += 1
        details.append({"expected": exp, "matched": hit is not None,
                        "extracted": extracted[hit] if hit is not None else None})
    return matched, details


def build_claim(fixture) -> ClaimLike:
    spec = fixture["claim_to_replicate"]
    return ClaimLike(
        id=None,
        paper_id=None,
        dataset=spec.get("dataset", ""),
        method=spec.get("method", ""),
        metric=normalise_metric(spec.get("metric", "accuracy")),
        reported_value=float(spec["reported_value"]),
        unit=spec.get("unit", "fraction"),
        conditions=spec.get("conditions", ""),
        confidence=1.0,
        confirmed=True,
        source_text=fixture.get("text", ""),
    )


def parse_values(results) -> list:
    values = []
    for r in results or []:
        v = get_field(r, "value", r) if not isinstance(r, (int, float)) else r
        try:
            values.append(float(v))
        except (TypeError, ValueError):
            continue
    return values


def parse_outcome(services, claimed: float, outcome, values):
    """Normalise a judge/pipeline result to (verdict, mean, std)."""
    verdict = get_field(outcome, "verdict")
    mean = get_field(outcome, "mean")
    std = get_field(outcome, "std")
    if verdict is None and values:
        judged = services.judge(claimed, values)
        verdict = get_field(judged, "verdict")
        mean = get_field(judged, "mean")
        std = get_field(judged, "std")
    if mean is None and values:
        mean = statistics.fmean(values)
        std = statistics.stdev(values) if len(values) > 1 else 0.0
    return verdict, mean, std


def try_pipeline(services, claim, seeds, timeout):
    """Use pipeline.execute_claim_replication if present and compatible.

    Returns a result dict, or None to fall through to direct service calls.
    Signatures requiring a database/session are skipped: the benchmark is
    HTTP- and DB-free by design.
    """
    fn = services.execute_claim_replication
    if fn is None:
        return None
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return None
    kwargs = {}
    for name, param in params.items():
        if name in ("claim", "claim_dict", "claim_obj"):
            kwargs[name] = claim
        elif name == "seeds":
            kwargs[name] = seeds
        elif name in ("mode", "experiment", "experiment_kind"):
            kwargs[name] = "reimplement"
        elif name == "timeout":
            kwargs[name] = timeout
        elif param.default is inspect.Parameter.empty and param.kind not in (
                inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            return None  # e.g. needs db/session: not usable offline here
    if not any(k in kwargs for k in ("claim", "claim_dict", "claim_obj")):
        return None
    outcome = fn(**kwargs)
    values = parse_values(get_field(outcome, "values") or get_field(outcome, "results"))
    claimed = to_fraction(claim.reported_value, claim.unit)
    verdict, mean, std = parse_outcome(services, claimed, outcome, values)
    if verdict is None:
        return None
    experiment = get_field(outcome, "experiment") or get_field(outcome, "mode") or "reimplement"
    return {"verdict": verdict, "mean": mean, "std": std, "values": values,
            "experiment": experiment, "degraded": experiment == "demo",
            "assumptions": get_field(outcome, "assumptions") or [], "error": None}


def _call_generate(services, claim, kind):
    try:
        params = inspect.signature(services.generate_experiment).parameters
    except (TypeError, ValueError):
        params = {}
    if "experiment" in params:
        return services.generate_experiment(claim, experiment=kind)
    return services.generate_experiment(claim, kind)


def generate_script(services, claim):
    """Return (script, assumptions, experiment_kind, degraded_reason)."""
    try:
        result = _call_generate(services, claim, "reimplement")
        kind, reason = "reimplement", None
    except Exception as exc:  # not yet upgraded / unknown dataset or method
        reason = f"generate_experiment('reimplement') failed: {exc}"
        result = _call_generate(services, claim, "demo")
        kind = "demo"
    if isinstance(result, tuple) and len(result) == 2:
        script, assumptions = result
    elif isinstance(result, dict):
        script = result.get("script") or result.get("source") or result.get("code")
        assumptions = result.get("assumptions") or []
    else:
        script, assumptions = result, []
    if not script:
        raise RuntimeError(f"generate_experiment({kind!r}) returned no script")
    return script, list(assumptions or []), kind, reason


def replicate_claim(services, claim, seeds, timeout):
    claimed = to_fraction(claim.reported_value, claim.unit)
    try:
        pipelined = try_pipeline(services, claim, seeds, timeout)
    except Exception:
        pipelined = None  # fall through to the direct service path
    if pipelined is not None:
        return pipelined
    script, assumptions, kind, reason = generate_script(services, claim)
    try:
        results = services.run_experiment(script, seeds, timeout=timeout)
    except TypeError:
        results = services.run_experiment(script, seeds, timeout)
    values = parse_values(results)
    outcome = services.judge(claimed, values)
    verdict, mean, std = parse_outcome(services, claimed, outcome, values)
    return {"verdict": verdict or "Not Reproducible", "mean": mean, "std": std,
            "values": values, "experiment": kind,
            "degraded": kind != "reimplement",
            "assumptions": assumptions, "error": reason}


def run_fixture(services, fixture, seeds, timeout, strict):
    started = time.perf_counter()
    expected_claims = fixture.get("expected_claims", [])
    row = {
        "id": fixture.get("id", "<unnamed>"),
        "title": fixture.get("title", ""),
        "replicate": bool(fixture.get("replicate", True)),
        "expected_verdict_in": fixture.get("expected_verdict_in", []),
        "extraction_matched": 0,
        "extraction_total": len(expected_claims),
        "extraction_method": None,
        "extracted_claims": [],
        "claimed": None,
        "mean": None,
        "std": None,
        "values": [],
        "verdict": None,
        "experiment": None,
        "degraded": False,
        "assumptions": [],
        "error": None,
        "elapsed_seconds": None,
        "passed": False,
    }
    spec = fixture.get("claim_to_replicate") or {}
    if spec:
        row["claimed"] = to_fraction(spec["reported_value"], spec.get("unit"))

    try:
        extracted, method = run_extraction(services, fixture["text"])
        row["extracted_claims"] = extracted
        row["extraction_method"] = method
        matched, details = score_extraction(expected_claims, extracted)
        row["extraction_matched"] = matched
        row["extraction_details"] = details
    except Exception as exc:
        row["error"] = f"extraction failed: {exc}"

    if row["replicate"]:
        try:
            outcome = replicate_claim(services, build_claim(fixture), seeds, timeout)
            row.update({k: outcome[k] for k in
                        ("verdict", "mean", "std", "values", "experiment",
                         "degraded", "assumptions")})
            if outcome.get("error"):
                row["error"] = outcome["error"]
        except Exception as exc:
            row["verdict"] = "Not Reproducible"
            row["error"] = f"replication failed: {exc}"
    else:
        row["verdict"] = "Not Reproducible"  # extraction-only: never executed

    row["elapsed_seconds"] = time.perf_counter() - started
    extraction_ok = row["extraction_matched"] == row["extraction_total"] and row["extraction_total"] > 0
    verdict_ok = (not row["replicate"]) or row["verdict"] in row["expected_verdict_in"]
    row["passed"] = bool(extraction_ok and verdict_ok and not (strict and row["degraded"]))
    return row


def summarise(rows):
    total_expected = sum(r["extraction_total"] for r in rows)
    total_matched = sum(r["extraction_matched"] for r in rows)
    replicable = [r for r in rows if r["replicate"]]
    graded = [r for r in replicable if r["verdict"] in GRADED_VERDICTS]
    agreed = [r for r in replicable if r["verdict"] in r["expected_verdict_in"]]
    times = [r["elapsed_seconds"] for r in replicable if r["elapsed_seconds"] is not None]
    return {
        "fixtures": len(rows),
        "passed": sum(1 for r in rows if r["passed"]),
        "extraction_accuracy": (total_matched / total_expected) if total_expected else None,
        "extraction_matched": total_matched,
        "extraction_total": total_expected,
        "replicable_fixtures": len(replicable),
        "graded_verdict_rate": (len(graded) / len(replicable)) if replicable else None,
        "verdict_agreement": (len(agreed) / len(replicable)) if replicable else None,
        "median_time_to_verdict_seconds": statistics.median(times) if times else None,
        "degraded_fixtures": sum(1 for r in rows if r["degraded"]),
    }


def pct(value):
    return "n/a" if value is None else f"{value * 100:.1f}%"


def print_table(rows, summary, seeds):
    print(f"Research Replication Engine benchmark "
          f"({summary['fixtures']} fixtures, seeds={','.join(map(str, seeds))})")
    header = (f"{'fixture':<34} {'extr':>6} {'claimed':>8} {'reproduced':>15} "
              f"{'verdict':<23} {'expected':<24} result")
    print(header)
    print("-" * len(header))
    for r in rows:
        extr = f"{r['extraction_matched']}/{r['extraction_total']}"
        claimed = "—" if r["claimed"] is None else f"{r['claimed']:.3f}"
        if r["mean"] is None:
            reproduced = "—"
        else:
            reproduced = f"{r['mean']:.4f}±{(r['std'] or 0.0):.4f}"
        verdict = r["verdict"] or "—"
        if not r["replicate"]:
            verdict += " (extr-only)"
        expected = "/".join(VERDICT_ABBREV.get(v, v) for v in r["expected_verdict_in"])
        result = "PASS" if r["passed"] else "FAIL"
        if r["degraded"]:
            result += "*"
        print(f"{r['id']:<34} {extr:>6} {claimed:>8} {reproduced:>15} "
              f"{verdict:<23} {expected:<24} {result}")
    print("-" * len(header))
    median = summary["median_time_to_verdict_seconds"]
    print(f"Extraction accuracy:      {pct(summary['extraction_accuracy'])} "
          f"({summary['extraction_matched']}/{summary['extraction_total']} claims)")
    print(f"Graded verdict rate:      {pct(summary['graded_verdict_rate'])} "
          f"of {summary['replicable_fixtures']} replicable fixtures")
    print(f"Verdict agreement:        {pct(summary['verdict_agreement'])} "
          f"of {summary['replicable_fixtures']} replicable fixtures")
    print(f"Median time-to-verdict:   "
          f"{'n/a' if median is None else f'{median:.2f}s'}")
    print(f"Fixtures passed:          {summary['passed']}/{summary['fixtures']}")
    if summary["degraded_fixtures"]:
        print(f"* {summary['degraded_fixtures']} fixture(s) degraded: the "
              "'reimplement' experiment was unavailable, so the demo "
              "experiment produced the reproduced value. Verdicts for those "
              "fixtures do not yet test the claimed dataset/method "
              "(use --strict to fail on degraded fixtures).")
    for r in rows:
        if r["error"]:
            print(f"  note[{r['id']}]: {r['error']}")


def parse_seeds(raw: str):
    seeds = [int(s.strip()) for s in raw.split(",") if s.strip() != ""]
    if not seeds:
        raise argparse.ArgumentTypeError("--seeds must list at least one integer seed")
    return seeds


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=parse_seeds, default=[0, 1, 2],
                        help="comma-separated seeds (default: 0,1,2)")
    parser.add_argument("--json", type=Path, default=None,
                        help="also write full results as JSON to this path")
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES,
                        help="fixtures file (default: benchmark/fixtures.json)")
    parser.add_argument("--timeout", type=int, default=120,
                        help="per-seed experiment timeout in seconds (default: 120)")
    parser.add_argument("--strict", action="store_true",
                        help="fail fixtures that fell back to the demo experiment")
    parser.add_argument("--allow-llm", action="store_true",
                        help="do not clear LLM keys (extraction may use the network)")
    args = parser.parse_args(argv)

    try:
        fixtures = load_fixtures(args.fixtures)
        services = load_services(allow_llm=args.allow_llm)
    except Exception as exc:
        print(f"benchmark cannot run: {exc}", file=sys.stderr)
        return 2

    rows = [run_fixture(services, f, args.seeds, args.timeout, args.strict)
            for f in fixtures]
    summary = summarise(rows)
    print_table(rows, summary, args.seeds)

    if args.json:
        payload = {"seeds": args.seeds, "strict": args.strict,
                   "summary": summary, "fixtures": rows}
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.json}")

    return 0 if summary["passed"] == summary["fixtures"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
