"""API serialisation.  Repo/dataset URLs are credential-redacted on
the way out as defence in depth: rows stored before redaction (or by
any path that missed it) must not echo embedded tokens."""
from datetime import timezone

from .services.redaction import redact_obj, redact_url, redact_url_text
from .services.verdict import seed_completion


def _iso(value):
    """ISO-8601 with an explicit UTC offset.

    SQLite returns naive datetimes for rows written as aware UTC;
    emitting them bare makes browsers parse them as local time.
    Naive values are therefore labelled UTC (+00:00), aware values
    are normalised to UTC.
    """
    if not value:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)
    return value.isoformat()


def paper_dict(p, with_claims=False):
    d = {"id": p.id, "title": p.title, "arxiv_id": p.arxiv_id, "source": p.source,
         "abstract": p.abstract or "", "created_at": _iso(p.created_at)}
    if with_claims:
        d["claims"] = [claim_dict(c) for c in p.claims]
    return d


def claim_dict(c):
    # Normalise on read: pre-canonicalisation rows (e.g. 0.9407 labelled
    # "percent") display in the canonical fraction form.
    from .services.claim_values import canonical_claim
    canon = canonical_claim({"metric": c.metric,
                             "reported_value": c.reported_value,
                             "unit": c.unit,
                             "source_text": c.source_text or ""})
    return {"id": c.id, "paper_id": c.paper_id, "dataset": c.dataset,
            "method": c.method, "metric": canon["metric"],
            "reported_value": canon["reported_value"], "unit": canon["unit"],
            "conditions": c.conditions, "confidence": c.confidence,
            "confirmed": c.confirmed, "source_text": c.source_text}


def artifact_dict(a):
    return {"id": a.id, "kind": a.kind, "source": a.source, "title": a.title,
            "url": redact_url(a.url), "description": a.description,
            "meta": redact_obj(a.meta or {})}


def run_dict(r):
    return {"id": r.id, "claim_id": r.claim_id, "status": r.status,
            "experiment": r.experiment, "mode": getattr(r, "mode", None) or r.experiment,
            "verdict": r.verdict, "claimed_value": r.claimed_value,
            "mean": r.mean, "std": r.std, "ci_low": r.ci_low, "ci_high": r.ci_high,
            **seed_completion(r.results or [], getattr(r, "config", None)),
            "results": r.results or [],
            "assumptions": redact_obj(r.assumptions or []),
            "environment": redact_obj(r.environment or {}),
            "config": redact_obj(r.config or {}),
            "progress": r.progress or {},
            "logs": redact_url_text(r.logs or ""),
            "notes": redact_url_text(r.notes) if r.notes else r.notes, "created_at": _iso(r.created_at),
            "started_at": _iso(getattr(r, "started_at", None)),
            "finished_at": _iso(getattr(r, "finished_at", None))}
