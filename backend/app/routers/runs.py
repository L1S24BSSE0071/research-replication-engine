import copy
import threading

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse, PlainTextResponse
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..database import get_db
from ..models import Claim, Paper, Run
from ..schemas import (MAX_ID, DemoRunRequest, PathId, RunCreate,
                       RunRetryRequest)
from ..serializers import claim_dict, paper_dict, run_dict
from ..services import jobqueue
from ..services.demo import DEMO_TEXT, DEMO_TITLE
from ..services.extraction import extract_claims
from ..services.pipeline import (ACTIVE_RUN_STATUSES, cancel_runs,
                                 create_run_record, execute_run,
                                 execute_run_record, normalise_mode)
from ..services.report import build_report, report_markdown

router = APIRouter(tags=["runs"])

# Serialises the check-for-active-run + create-run phase of retry so
# two concurrent retries cannot queue the same claim twice.
_retry_lock = threading.Lock()


def _active_run(db, claim_id):
    return (db.query(Run)
            .filter(Run.claim_id == claim_id,
                    Run.status.in_(ACTIVE_RUN_STATUSES))
            .order_by(Run.id.desc()).first())


def _conflict(claim_id, active=None):
    detail = f"Claim {claim_id} already has an active run"
    if active is not None:
        detail += f" (run {active.id} is {active.status})"
    return HTTPException(
        409, detail + "; cancel it or wait for it to finish before "
                      "starting another.")


def _submit_or_429(db, run):
    """Queue a freshly created run; on a full queue terminalise it
    (so it does not block its claim as a phantom active run) and
    surface 429."""
    run_id = run.id
    try:
        jobqueue.submit(run_id, lambda: execute_run_record(run_id))
    except jobqueue.QueueFull as exc:
        db.rollback()
        row = db.get(Run, run_id)
        if row is not None and row.status in ACTIVE_RUN_STATUSES:
            row.status = "failed"
            row.finished_at = datetime.now(timezone.utc)
            row.notes = f"Not queued: {exc}"
            row.logs = f"[queue] {exc}"
            progress = dict(row.progress or {})
            progress["percent"] = 100
            progress["current_seed"] = None
            row.progress = progress
            db.commit()
        raise HTTPException(429, str(exc))


@router.post("/runs", status_code=201)
def create_run(body: RunCreate, db: Session = Depends(get_db)):
    claim = db.get(Claim, body.claim_id)
    if not claim:
        raise HTTPException(404, "Claim not found")
    if not body.seeds:
        raise HTTPException(422, "At least one seed is required.")
    try:
        mode = normalise_mode(body.mode, body.experiment)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    config = {"seeds": body.seeds, "timeout_seconds": body.timeout_seconds,
              "use_docker": body.use_docker, "allow_network": body.allow_network,
              "entrypoint": body.entrypoint, "repo_url": body.repo_url,
              "dataset_url": body.dataset_url}
    with _retry_lock:
        active = _active_run(db, claim.id)
        if active is not None:
            raise _conflict(claim.id, active)
        try:
            run = create_run_record(db, claim, body.seeds, mode=mode,
                                    config=config)
        except IntegrityError:
            # Lost a race past the pre-check (another process): the
            # partial unique index is the real guard.
            raise _conflict(claim.id, _active_run(db, claim.id))
    if body.async_run:
        _submit_or_429(db, run)
        db.expire_all()
        return run_dict(db.get(Run, run.id))
    execute_run_record(run.id)
    db.expire_all()
    return run_dict(db.get(Run, run.id))


@router.get("/runs")
def list_runs(claim_id: int = Query(None, ge=1, le=MAX_ID),
              limit: int = Query(100, ge=1, le=200),
              offset: int = Query(0, ge=0, le=10_000_000),
              db: Session = Depends(get_db)):
    """Newest-first runs, paginated (default limit 100 as before);
    the pre-pagination total is in X-Total-Count."""
    query = db.query(Run).order_by(Run.id.desc())
    if claim_id is not None:
        query = query.filter(Run.claim_id == claim_id)
    total = query.count()
    page = query.offset(offset).limit(limit).all()
    return JSONResponse(content=[run_dict(r) for r in page],
                        headers={"X-Total-Count": str(total)})


@router.get("/runs/{run_id}")
def get_run(run_id: PathId, db: Session = Depends(get_db)):
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "Run not found")
    return run_dict(run)


@router.post("/runs/cancel-all")
def cancel_all_runs(db: Session = Depends(get_db)):
    """Cancel every queued/running run across all papers."""
    runs = (db.query(Run)
            .filter(Run.status.in_(("queued", "running")))
            .order_by(Run.id).all())
    return cancel_runs(db, runs)


def _retry_seeds(run, config):
    """Seeds to clone: stored config first, then the seeds that
    actually produced results, then the POST /runs default."""
    for candidate in (config.get("seeds"),
                      [r.get("seed") for r in (run.results or [])
                       if isinstance(r, dict)]):
        if isinstance(candidate, list) and candidate and all(
                isinstance(s, int) and not isinstance(s, bool)
                for s in candidate):
            return list(candidate)
    return [0, 1, 2, 3, 4]


@router.post("/runs/{run_id}/retry", status_code=201)
def retry_run(run_id: PathId, body: RunRetryRequest = RunRetryRequest(),
              db: Session = Depends(get_db)):
    """Retry a finished run: clone its mode + stored config (seeds,
    timeout, docker/network flags, entrypoint/repo/dataset overrides)
    into a new queued run for the same claim, through the same
    creation path as POST /runs.

    409 when the claim already has a queued/running run (including
    when the run being retried is itself still active) instead of
    silently queueing a duplicate; the detail names the active run.
    """
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "Run not found")
    claim = db.get(Claim, run.claim_id)
    if not claim:
        raise HTTPException(404, "Claim not found")
    config = copy.deepcopy(run.config or {})
    seeds = _retry_seeds(run, config)
    config["seeds"] = seeds
    try:
        mode = normalise_mode(run.mode or run.experiment or "auto")
    except ValueError:
        mode = "auto"
    with _retry_lock:
        active = (db.query(Run)
                  .filter(Run.claim_id == claim.id,
                          Run.status.in_(ACTIVE_RUN_STATUSES))
                  .order_by(Run.id.desc()).first())
        if active is not None:
            raise HTTPException(
                409, f"Claim {claim.id} already has an active run "
                     f"(run {active.id} is {active.status}); "
                     "cancel it or wait for it to finish before "
                     "retrying.")
        try:
            new_run = create_run_record(db, claim, seeds, mode=mode,
                                        config=config)
        except IntegrityError:
            raise _conflict(claim.id, _active_run(db, claim.id))
    if body.async_run:
        _submit_or_429(db, new_run)
    else:
        execute_run_record(new_run.id)
    db.expire_all()
    return {**run_dict(db.get(Run, new_run.id)),
            "retried_from_run_id": run_id}


@router.post("/runs/{run_id}/cancel")
def cancel_run(run_id: PathId, db: Session = Depends(get_db)):
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "Run not found")
    cancel_runs(db, [run])
    db.expire_all()
    row = db.get(Run, run_id)
    if row is None:
        raise HTTPException(404, "Run not found")
    return run_dict(row)


def _report(db, run_id):
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "Run not found")
    claim = run.claim
    return build_report(claim.paper, claim, run, claim.artifacts)


@router.get("/reports/{run_id}")
def get_report(run_id: PathId, db: Session = Depends(get_db)):
    return _report(db, run_id)


@router.get("/reports/{run_id}/markdown", response_class=PlainTextResponse)
def get_report_markdown(run_id: PathId, db: Session = Depends(get_db)):
    return report_markdown(_report(db, run_id))


@router.get("/demo/paper")
def demo_paper():
    return {"title": DEMO_TITLE, "text": DEMO_TEXT}


@router.post("/demo/run")
def demo_run(body: DemoRunRequest, db: Session = Depends(get_db)):
    """Sample-paper shortcut through the same general pipeline."""
    paper = Paper(title=DEMO_TITLE, source="sample",
                  abstract=DEMO_TEXT[:1000], full_text=DEMO_TEXT)
    db.add(paper)
    db.commit()
    db.refresh(paper)
    found, _ = extract_claims(DEMO_TEXT)
    if not found:
        raise HTTPException(500, "Sample claim extraction failed")
    item = found[0]
    if body.claimed_value is not None:
        item = {**item, "reported_value": body.claimed_value, "unit": "fraction"}
    claim = Claim(paper_id=paper.id, confirmed=True, **item)
    db.add(claim)
    db.commit()
    db.refresh(claim)
    run = execute_run(db, claim, body.seeds or [0, 1, 2, 3, 4], "sample")
    report = build_report(paper, claim, run, [])
    return {"paper": paper_dict(paper), "claims": [claim_dict(claim)],
            "run": run_dict(run), "report_markdown": report_markdown(report)}
