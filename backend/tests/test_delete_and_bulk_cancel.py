"""Delete paper (cascade + active runs) and bulk-cancel runs."""

from app.database import SessionLocal
from app.models import Artifact, Claim, Paper, Run
from app.routers import papers as papers_router
from app.services import pipeline as pipeline_svc
from test_batch_and_paper_report import insert_run, make_paper


def _add_artifact(claim_id, title="repo"):
    db = SessionLocal()
    try:
        art = Artifact(claim_id=claim_id, kind="code", source="GitHub",
                       title=title, url=f"https://example.org/{title}",
                       description="", meta={})
        db.add(art)
        db.commit()
        return art.id
    finally:
        db.close()


def _run_row(run_id):
    db = SessionLocal()
    try:
        run = db.get(Run, run_id)
        if run is None:
            return None
        return {"status": run.status,
                "cancel_requested": bool(run.cancel_requested),
                "finished_at": run.finished_at}
    finally:
        db.close()


def test_delete_paper_cascades_and_cancels_active(client, tmp_path,
                                                  monkeypatch):
    monkeypatch.setattr(papers_router.settings, "workspace_dir",
                        str(tmp_path))
    paper_id, claim_ids = make_paper(client, [{}, {"confirmed": False}],
                                     title="Delete me")
    other_id, other_claims = make_paper(client, [{}], title="Keep me")
    _add_artifact(claim_ids[0])
    _add_artifact(claim_ids[1], "data")
    queued = insert_run(claim_ids[0], status="queued", verdict="",
                        mean=None)
    running = insert_run(claim_ids[1], status="running", verdict="",
                         mean=None)
    done = insert_run(claim_ids[1], status="completed")
    keep_run = insert_run(other_claims[0], status="queued", verdict="",
                          mean=None)
    for run_id in (queued, running, done):
        workdir = tmp_path / f"run-{run_id}"
        workdir.mkdir()
        (workdir / "experiment.py").write_text("print(1)\n")

    # Summaries expose the counts the delete/cancel UI needs.
    listed = {p["id"]: p for p in client.get("/papers").json()}
    assert listed[paper_id]["runs_count"] == 3
    assert listed[paper_id]["active_runs"] == 2

    r = client.delete(f"/papers/{paper_id}")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["deleted"] is True
    assert body["title"] == "Delete me"
    assert body["claims_deleted"] == 2
    assert body["artifacts_deleted"] == 2
    assert body["runs_deleted"] == 3
    assert body["active_runs_cancelled"] == 2
    assert body["cancelled_now"] == 1  # the queued one, immediately
    assert body["workspaces_removed"] == 3
    for run_id in (queued, running, done):
        assert not (tmp_path / f"run-{run_id}").exists()

    assert client.get(f"/papers/{paper_id}").status_code == 404
    assert client.delete(f"/papers/{paper_id}").status_code == 404
    db = SessionLocal()
    try:
        assert db.get(Paper, paper_id) is None
        assert db.query(Claim).filter(
            Claim.paper_id == paper_id).count() == 0
        assert db.query(Artifact).filter(
            Artifact.claim_id.in_(claim_ids)).count() == 0
        assert db.query(Run).filter(
            Run.claim_id.in_(claim_ids)).count() == 0
        # The other paper and its run are untouched.
        assert db.get(Paper, other_id) is not None
    finally:
        db.close()
    assert _run_row(keep_run)["status"] == "queued"
    assert _run_row(keep_run)["cancel_requested"] is False
    # Clean up the survivor's active run for later tests.
    client.post(f"/papers/{other_id}/cancel-all")


def test_delete_unknown_paper_404(client):
    assert client.delete("/papers/999999").status_code == 404


def test_worker_treats_deleted_run_as_cancelled(client):
    paper_id, claim_ids = make_paper(client, [{}])
    run_id = insert_run(claim_ids[0], status="running", verdict="",
                        mean=None)
    assert client.delete(f"/papers/{paper_id}").status_code == 200
    # Missing row == cancellation, and executing a deleted run is a no-op.
    assert pipeline_svc._cancel_requested(None, run_id) is True
    assert pipeline_svc._run_exists(run_id) is False
    pipeline_svc.execute_run_record(run_id)  # must not raise / resurrect
    assert _run_row(run_id) is None


def test_cancel_all_paper_runs_counts_and_idempotent(client):
    paper_id, claim_ids = make_paper(client, [{}, {}])
    other_id, other_claims = make_paper(client, [{}], title="Other")
    queued = insert_run(claim_ids[0], status="queued", verdict="",
                        mean=None)
    running = insert_run(claim_ids[1], status="running", verdict="",
                         mean=None)
    done = insert_run(claim_ids[1], status="completed")
    other_run = insert_run(other_claims[0], status="running", verdict="",
                           mean=None)

    r = client.post(f"/papers/{paper_id}/cancel-all")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["paper_id"] == paper_id
    assert body["active_runs"] == 2
    assert body["cancellation_requested"] == 2
    assert body["already_requested"] == 0
    assert body["cancelled_now"] == 1
    assert body["still_active"] == 1
    assert sorted(body["run_ids"]) == sorted([queued, running])

    assert _run_row(queued)["status"] == "cancelled"
    assert _run_row(queued)["finished_at"] is not None
    assert _run_row(running)["status"] == "running"
    assert _run_row(running)["cancel_requested"] is True
    assert _run_row(done)["cancel_requested"] is False
    assert _run_row(other_run)["cancel_requested"] is False

    # Idempotent: nothing newly requested the second time; the running
    # run is reported as already requested, not double-counted.
    r = client.post(f"/papers/{paper_id}/cancel-all")
    body = r.json()
    assert body["active_runs"] == 1
    assert body["cancellation_requested"] == 0
    assert body["already_requested"] == 1
    assert body["cancelled_now"] == 0

    assert client.post("/papers/999999/cancel-all").status_code == 404
    client.post(f"/papers/{other_id}/cancel-all")


def test_cancel_all_global(client):
    # Clear any active runs left by earlier tests, then create our own.
    client.post("/runs/cancel-all")
    paper_id, claim_ids = make_paper(client, [{}, {}])
    queued = insert_run(claim_ids[0], status="queued", verdict="",
                        mean=None)
    running = insert_run(claim_ids[1], status="running", verdict="",
                         mean=None)

    r = client.post("/runs/cancel-all")
    assert r.status_code == 200, r.text
    body = r.json()
    # Earlier tests may leave still-running (already cancel-requested)
    # runs in the shared session DB, so assert on our runs specifically.
    assert {queued, running} <= set(body["run_ids"])
    assert {queued, running} <= set(body["newly_requested_run_ids"])
    assert queued in body["cancelled_run_ids"]
    assert running in body["still_active_run_ids"]
    assert _run_row(queued)["status"] == "cancelled"
    assert _run_row(running)["cancel_requested"] is True

    # Second call: nothing is newly requested; our running run is
    # reported as already requested instead of double-counted.
    body = client.post("/runs/cancel-all").json()
    assert body["cancellation_requested"] == 0
    assert running in body["still_active_run_ids"]
    assert body["already_requested"] >= 1
