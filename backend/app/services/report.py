"""Evidence report generation (JSON dict + Markdown)."""
from .redaction import redact_obj, redact_url, redact_url_text
from .verdict import seed_completion


def build_report(paper, claim, run, artifacts) -> dict:
    seeds = seed_completion(run.results or [],
                            getattr(run, "config", None))
    return {
        "paper": {"id": paper.id, "title": paper.title, "arxiv_id": paper.arxiv_id,
                  "source": paper.source},
        "claim": {"dataset": claim.dataset, "method": claim.method,
                  "metric": claim.metric, "reported_value": claim.reported_value,
                  "unit": claim.unit, "confirmed": claim.confirmed},
        "artifacts": [{"kind": a.kind, "source": a.source, "title": a.title,
                       "url": redact_url(a.url)} for a in artifacts],
        "run": {"id": run.id, "status": run.status, "verdict": run.verdict,
                "mode": getattr(run, "mode", "") or getattr(run, "experiment", ""),
                "config": redact_obj(getattr(run, "config", {}) or {}),
                "logs": redact_url_text(getattr(run, "logs", "") or ""),
                "claimed_value": run.claimed_value, "mean": run.mean,
                "std": run.std, "ci_low": run.ci_low, "ci_high": run.ci_high,
                **seeds,
                "results": run.results or [],
                "assumptions": redact_obj(run.assumptions or []),
                "environment": redact_obj(run.environment or {}),
                "notes": redact_url_text(run.notes) if run.notes else run.notes},
    }


def _partial_flag(run: dict) -> str:
    """'⚠ Partial: X of Y seeds completed', or '' when not partial.

    Falls back to deriving the counts from results/config so report
    dicts built before the seed fields existed still flag correctly.
    """
    if "partial_seeds" in run:
        seeds = run
    else:
        seeds = seed_completion(run.get("results") or [],
                                run.get("config"))
    if not seeds.get("partial_seeds"):
        return ""
    return (f"⚠ Partial: {seeds['seeds_completed']} of "
            f"{seeds['seeds_expected']} seeds completed")


def report_markdown(report: dict) -> str:
    p, c, r = report["paper"], report["claim"], report["run"]
    flag = _partial_flag(r)
    lines = [
        f"# Replication Report — {p['title']}", "",
        f"**Verdict: {r['verdict']}**" + (f" — {flag}" if flag else ""), "",
        "## Claim",
        f"- Dataset: {c['dataset'] or 'unspecified'}",
        f"- Method: {c['method'] or 'unspecified'}",
        f"- Metric: {c['metric']} = {c['reported_value']} ({c['unit']})",
        f"- Human-confirmed: {'yes' if c['confirmed'] else 'no'}", "",
        "## Reproduced results",
    ]
    if r["results"]:
        lines += [f"- Seed {x['seed']}: {x['value']:.4f}" for x in r["results"]]
        if r.get("mean") is not None:
            std = r.get("std")
            summary = f"Mean {r['mean']:.4f}"
            if std is not None:
                summary += f" ± {std:.4f}"
            # A single run has no confidence interval (ci is null);
            # say so instead of crashing on formatting None.
            if r.get("ci_low") is not None and r.get("ci_high") is not None:
                summary += (f" (95% CI {r['ci_low']:.4f}–"
                            f"{r['ci_high']:.4f})")
            elif len(r["results"]) == 1:
                summary += " (single run; no confidence interval)"
            if flag:
                summary += f" — {flag}"
            lines += ["", summary]
    else:
        lines.append("- No successful runs."
                     + (f" {flag}." if flag else ""))
    lines += ["", "## Assumptions logged during reimplementation"]
    lines += [f"- {a}" for a in r["assumptions"]] or ["- None."]
    lines += ["", "## Artifacts found"]
    lines += [f"- [{a['kind']}] {a['title']} ({a['source']}) {a['url']}"
              for a in report["artifacts"]] or ["- None found."]
    env = r.get("environment") or {}
    if env:
        lines += ["", "## Pinned environment", "```dockerfile",
                  env.get("dockerfile", "").strip(), "```", "```",
                  env.get("requirements", "").strip(), "```"]
    lines += ["", f"Mode: {r.get('mode', '')}", f"Notes: {r['notes']}", ""]
    if r.get("logs"):
        lines += ["## Execution logs", "```", r["logs"][-4000:], "```", ""]
    lines += [
              "_AI assisted reading, searching and coding; the verdict comes "
              "only from executed experiments and statistics._"]
    return "\n".join(lines) + "\n"
