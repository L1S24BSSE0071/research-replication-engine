"""Bulk claim actions: confirm-all / unconfirm-all / hunt-all."""
from app.database import SessionLocal
from app.models import Artifact
from app.services import pipeline as pipeline_svc
from test_batch_and_paper_report import make_paper


def _artifact(title):
    return {"source": "GitHub", "kind": "code", "title": title,
            "url": f"https://example.org/{title}", "description": "",
            "meta": {"relevance": 80}}


def test_confirm_all_and_unconfirm_all(client):
    paper_id, claim_ids = make_paper(
        client, [{}, {"confirmed": False}, {"confirmed": False}])

    r = client.post(f"/papers/{paper_id}/claims/confirm-all")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["total_claims"] == 3
    assert body["changed"] == 2
    assert body["confirmed_count"] == 3
    assert [c["id"] for c in body["claims"]] == claim_ids
    assert all(c["confirmed"] for c in body["claims"])

    # Idempotent: confirming again changes nothing.
    r = client.post(f"/papers/{paper_id}/claims/confirm-all")
    assert r.json()["changed"] == 0
    assert r.json()["confirmed_count"] == 3

    r = client.post(f"/papers/{paper_id}/claims/unconfirm-all")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["changed"] == 3
    assert body["confirmed_count"] == 0
    assert not any(c["confirmed"] for c in body["claims"])

    paper = client.get(f"/papers/{paper_id}").json()
    assert paper["confirmed_count"] == 0


def test_bulk_actions_unknown_paper_404(client):
    assert client.post("/papers/999999/claims/confirm-all").status_code == 404
    assert client.post(
        "/papers/999999/claims/unconfirm-all").status_code == 404
    assert client.post("/papers/999999/hunt-all",
                       json={}).status_code == 404


def test_hunt_all_auto_scope_confirmed_and_replaces(client, monkeypatch):
    paper_id, claim_ids = make_paper(
        client, [{}, {}, {"confirmed": False}])
    calls = []

    def fake_hunt(title, claim, authors=None):
        calls.append(claim.id)
        return [_artifact(f"repo-{claim.id}")], ["GitHub: 1 candidate(s)."]

    monkeypatch.setattr(pipeline_svc.artifacts_svc, "hunt_artifacts",
                        fake_hunt)
    r = client.post(f"/papers/{paper_id}/hunt-all", json={})
    assert r.status_code == 200, r.text
    body = r.json()
    # auto scope: confirmed claims exist, so only they are hunted.
    assert body["scope"] == "confirmed"
    assert body["hunted_claims"] == 2
    assert body["total_artifacts"] == 2
    assert body["failed_claims"] == 0
    assert sorted(calls) == sorted(claim_ids[:2])
    assert [c["claim_id"] for c in body["claims"]] == claim_ids[:2]
    assert all(c["artifact_count"] == 1 for c in body["claims"])

    # Re-hunt replaces instead of duplicating stored artifacts.
    r = client.post(f"/papers/{paper_id}/hunt-all", json={"scope": "all"})
    assert r.json()["scope"] == "all"
    assert r.json()["hunted_claims"] == 3
    db = SessionLocal()
    try:
        for claim_id in claim_ids:
            rows = (db.query(Artifact)
                    .filter(Artifact.claim_id == claim_id).all())
            assert len(rows) == 1
    finally:
        db.close()


def test_hunt_all_auto_scope_falls_back_to_all(client, monkeypatch):
    paper_id, claim_ids = make_paper(
        client, [{"confirmed": False}, {"confirmed": False}])
    monkeypatch.setattr(
        pipeline_svc.artifacts_svc, "hunt_artifacts",
        lambda title, claim, authors=None: ([], ["no sources"]))
    r = client.post(f"/papers/{paper_id}/hunt-all", json={"scope": "auto"})
    assert r.status_code == 200, r.text
    assert r.json()["scope"] == "all"
    assert r.json()["hunted_claims"] == 2
    assert r.json()["total_artifacts"] == 0


def test_hunt_all_per_claim_failure_does_not_kill_batch(client, monkeypatch):
    paper_id, claim_ids = make_paper(client, [{}, {}, {}])

    def flaky_hunt(title, claim, authors=None):
        if claim.id == claim_ids[1]:
            raise RuntimeError("source exploded")
        return [_artifact(f"ok-{claim.id}")], []

    monkeypatch.setattr(pipeline_svc.artifacts_svc, "hunt_artifacts",
                        flaky_hunt)
    r = client.post(f"/papers/{paper_id}/hunt-all", json={})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["hunted_claims"] == 3
    assert body["failed_claims"] == 1
    assert body["total_artifacts"] == 2
    failed = [c for c in body["claims"] if c["error"]]
    assert [c["claim_id"] for c in failed] == [claim_ids[1]]
    assert "source exploded" in failed[0]["error"]


def test_hunt_all_validation(client):
    paper_id, _ = make_paper(client, [{"confirmed": False}])
    r = client.post(f"/papers/{paper_id}/hunt-all",
                    json={"scope": "confirmed"})
    assert r.status_code == 422
    r = client.post(f"/papers/{paper_id}/hunt-all",
                    json={"scope": "everything"})
    assert r.status_code == 422
