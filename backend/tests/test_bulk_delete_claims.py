"""Bulk delete all claims of one paper + report unit normalisation."""

from app.database import SessionLocal
from app.models import Artifact, Claim, Paper, Run
from app.routers import papers as papers_router
from test_batch_and_paper_report import insert_run, make_paper
from test_delete_and_bulk_cancel import _add_artifact, _run_row


def test_delete_all_claims_requires_confirm(client):
    paper_id, claim_ids = make_paper(client, [{}, {}])
    for url in (f"/papers/{paper_id}/claims",
                f"/papers/{paper_id}/claims?confirm=false"):
        r = client.delete(url)
        assert r.status_code == 422, r.text
    # Nothing was deleted.
    db = SessionLocal()
    try:
        assert db.query(Claim).filter(
            Claim.paper_id == paper_id).count() == len(claim_ids)
    finally:
        db.close()


def test_delete_all_claims_unknown_paper_404(client):
    assert client.delete(
        "/papers/999999/claims?confirm=true").status_code == 404


def test_delete_all_claims_cascades_and_isolates(client, tmp_path,
                                                  monkeypatch):
    monkeypatch.setattr(papers_router.settings, "workspace_dir",
                        str(tmp_path))
    paper_id, claim_ids = make_paper(
        client, [{}, {"confirmed": False}, {}], title="Bulk delete me")
    other_id, other_claims = make_paper(client, [{}], title="Keep me")
    _add_artifact(claim_ids[0])
    _add_artifact(claim_ids[2], "data")
    queued = insert_run(claim_ids[0], status="queued", verdict="",
                        mean=None)
    running = insert_run(claim_ids[1], status="running", verdict="",
                         mean=None)
    done = insert_run(claim_ids[2], status="completed")
    keep_run = insert_run(other_claims[0], status="queued", verdict="",
                          mean=None)
    for run_id in (queued, running, done):
        workdir = tmp_path / f"run-{run_id}"
        workdir.mkdir()
        (workdir / "experiment.py").write_text("print(1)\n")

    r = client.delete(f"/papers/{paper_id}/claims?confirm=true")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["deleted"] is True
    assert body["paper_id"] == paper_id
    assert body["title"] == "Bulk delete me"
    assert body["claims_deleted"] == 3
    assert body["artifacts_deleted"] == 2
    assert body["runs_deleted"] == 3
    assert body["active_runs_cancelled"] == 2
    assert body["cancelled_now"] == 1  # the queued one, immediately
    assert body["workspaces_removed"] == 3
    for run_id in (queued, running, done):
        assert not (tmp_path / f"run-{run_id}").exists()
        assert _run_row(run_id) is None

    # The paper survives with zero claims; report agrees.
    paper = client.get(f"/papers/{paper_id}")
    assert paper.status_code == 200
    assert paper.json()["claims"] == []
    report = client.get(f"/papers/{paper_id}/report").json()
    assert report["claims"] == []
    assert report["counts"]["total_confirmed"] == 0

    db = SessionLocal()
    try:
        assert db.get(Paper, paper_id) is not None
        assert db.query(Claim).filter(
            Claim.paper_id == paper_id).count() == 0
        assert db.query(Artifact).filter(
            Artifact.claim_id.in_(claim_ids)).count() == 0
        assert db.query(Run).filter(
            Run.claim_id.in_(claim_ids)).count() == 0
        # The other paper, its claim and its run are untouched.
        assert db.get(Paper, other_id) is not None
        assert db.query(Claim).filter(
            Claim.paper_id == other_id).count() == 1
    finally:
        db.close()
    assert _run_row(keep_run)["status"] == "queued"
    assert _run_row(keep_run)["cancel_requested"] is False

    # Idempotent on an already-empty paper.
    r = client.delete(f"/papers/{paper_id}/claims?confirm=true")
    assert r.status_code == 200
    assert r.json()["claims_deleted"] == 0
    client.post(f"/papers/{other_id}/cancel-all")


def test_report_normalises_legacy_percent_unit(client):
    """Pre-canonical rows (0.9407 labelled "percent") display as
    0.9407 fraction in the cumulative report table and markdown."""
    paper_id, _ = make_paper(client, [], title="Legacy units")
    db = SessionLocal()
    try:
        claim = Claim(
            paper_id=paper_id, dataset="Breast Cancer Wisconsin",
            method="Random Forest", metric="accuracy",
            reported_value=0.9407, unit="percent", confirmed=True,
            source_text="Random Forest achieved 94.07% accuracy.")
        db.add(claim)
        db.commit()
        db.refresh(claim)
        claim_id = claim.id
    finally:
        db.close()
    insert_run(claim_id, status="completed", verdict="Replicated",
               mean=0.9608, claimed=0.9407)

    report = client.get(f"/papers/{paper_id}/report").json()
    assert len(report["claims"]) == 1
    row = report["claims"][0]
    assert row["reported_value"] == 0.9407
    assert row["unit"] == "fraction"
    assert row["claimed_value"] == 0.9407
    assert row["deviation_points"] is not None

    markdown = client.get(f"/papers/{paper_id}/report/markdown").text
    assert "0.9407 fraction" in markdown
    assert "0.9407 percent" not in markdown
