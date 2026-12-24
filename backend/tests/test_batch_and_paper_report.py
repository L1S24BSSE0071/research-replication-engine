"""Batch run-all, cumulative paper report, list enrichment, and the
artifact-hunting improvements (queries, code search, dedupe, relevance).
"""
from types import SimpleNamespace

import pytest

from app.database import SessionLocal
from app.models import Artifact, Claim, Paper, Run
from app.routers import papers as papers_router
from app.services import artifacts as artifacts_svc
from app.services import pipeline as pipeline_svc
from app.services.artifacts import dedupe_artifacts, filter_relevant
from app.services.paper_report import overall_verdict


# ------------------------------------------------------------------ helpers
def make_paper(client, claims, title="Batch paper"):
    r = client.post("/papers", json={"title": title,
                                     "text": "Some paper text."})
    assert r.status_code == 201, r.text
    paper_id = r.json()["id"]
    claim_ids = []
    for claim in claims:
        body = {"dataset": "Iris", "method": "Logistic Regression",
                "metric": "accuracy", "reported_value": 0.97,
                "unit": "fraction", "confirmed": True}
        body.update(claim)
        r = client.post(f"/papers/{paper_id}/claims", json=body)
        assert r.status_code == 201, r.text
        claim_ids.append(r.json()["id"])
    return paper_id, claim_ids


def insert_run(claim_id, status="completed", verdict="Replicated",
               mean=0.96, claimed=0.97):
    db = SessionLocal()
    try:
        run = Run(claim_id=claim_id, status=status, verdict=verdict,
                  mode="reimplement", claimed_value=claimed, mean=mean,
                  std=0.01, ci_low=(mean - 0.01 if mean is not None else None),
                  ci_high=(mean + 0.01 if mean is not None else None),
                  results=[], assumptions=[], environment={}, config={},
                  progress={}, logs="", notes="")
        db.add(run)
        db.commit()
        db.refresh(run)
        return run.id
    finally:
        db.close()


# ------------------------------------------------------------------ run-all
def test_run_all_queues_confirmed_only_and_skips_active(client, monkeypatch):
    paper_id, claim_ids = make_paper(client, [
        {}, {}, {"confirmed": False}, {}])
    active_run_id = insert_run(claim_ids[3], status="running", verdict="",
                               mean=None)
    submitted = []
    monkeypatch.setattr(papers_router.jobqueue, "submit",
                        lambda run_id, fn: submitted.append(run_id))
    r = client.post(f"/papers/{paper_id}/run-all",
                    json={"seeds": [0, 1], "mode": "reimplement"})
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["paper_id"] == paper_id
    assert body["total_confirmed"] == 3
    assert [run["claim_id"] for run in body["queued"]] == claim_ids[:2]
    assert all(run["status"] == "queued" for run in body["queued"])
    assert submitted == [run["id"] for run in body["queued"]]
    assert len(body["skipped"]) == 1
    skipped = body["skipped"][0]
    assert skipped["claim_id"] == claim_ids[3]
    assert skipped["run_id"] == active_run_id
    assert "already running" in skipped["reason"]
    assert body["progress"] == {"done": 0, "total": 3, "active": 3}


def test_run_all_sync_executes_sequentially(client, monkeypatch):
    paper_id, claim_ids = make_paper(client, [{}, {}])
    executed = []

    def fake_execute(run_id):
        executed.append(run_id)
        db = SessionLocal()
        try:
            run = db.get(Run, run_id)
            run.status = "completed"
            run.verdict = "Replicated"
            run.mean = 0.965
            db.commit()
        finally:
            db.close()

    monkeypatch.setattr(papers_router, "execute_run_record", fake_execute)
    r = client.post(f"/papers/{paper_id}/run-all",
                    json={"seeds": [0], "mode": "reimplement",
                          "async_run": False})
    assert r.status_code == 201, r.text
    body = r.json()
    assert len(body["queued"]) == 2 and body["skipped"] == []
    assert executed == [run["id"] for run in body["queued"]]
    assert all(run["status"] == "completed" for run in body["queued"])
    assert body["progress"] == {"done": 2, "total": 2, "active": 0}


def test_run_all_validation(client):
    paper_id, _ = make_paper(client, [{"confirmed": False}])
    r = client.post(f"/papers/{paper_id}/run-all", json={"seeds": [0]})
    assert r.status_code == 422  # no confirmed claims
    paper_id, _ = make_paper(client, [{}])
    assert client.post(f"/papers/{paper_id}/run-all",
                       json={"seeds": []}).status_code == 422
    assert client.post(f"/papers/{paper_id}/run-all",
                       json={"seeds": [0], "mode": "bogus"}).status_code == 422
    assert client.post("/papers/999999/run-all",
                       json={"seeds": [0]}).status_code == 404


# ------------------------------------------------------------- aggregate rule
@pytest.mark.parametrize("counts,expected", [
    ((0, 0, 0, 0), "Pending"),
    ((3, 0, 0, 0), "Replicated"),
    ((0, 0, 0, 2), "Not Reproducible"),
    ((0, 0, 2, 0), "Not Replicated"),
    ((1, 0, 1, 0), "Mixed"),               # replicated + not replicated
    ((2, 1, 1, 1), "Mixed"),
    ((0, 2, 1, 0), "Partially Replicated"),  # partial > not-replicated
    ((0, 1, 2, 0), "Not Replicated"),        # not-replicated > partial
    ((0, 1, 1, 0), "Mixed"),                 # equal
    ((0, 2, 1, 3), "Partially Replicated"),
    ((1, 1, 0, 0), "Partially Replicated"),  # replicated + partial
    ((1, 0, 0, 1), "Partially Replicated"),  # replicated + not reproducible
    ((0, 2, 0, 0), "Partially Replicated"),  # partial only
    ((0, 1, 0, 1), "Partially Replicated"),
])
def test_overall_verdict_rule(counts, expected):
    assert overall_verdict(*counts) == expected


# ------------------------------------------------------------------- report
def test_paper_report_and_markdown(client):
    paper_id, claim_ids = make_paper(client, [
        {}, {"reported_value": 95.0, "unit": "percent"}, {}, {},
        {"confirmed": False}])
    insert_run(claim_ids[0], verdict="Replicated", mean=0.96, claimed=0.97)
    insert_run(claim_ids[1], verdict="Partially Replicated", mean=0.90,
               claimed=0.95)
    insert_run(claim_ids[2], verdict="Not Replicated", mean=0.80,
               claimed=0.97)
    # claim_ids[3] never ran -> pending; unconfirmed claim excluded.
    r = client.get(f"/papers/{paper_id}/report")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["paper"]["id"] == paper_id
    assert body["overall_verdict"] == "Mixed"  # replicated + not replicated
    assert body["counts"] == {"replicated": 1, "partially_replicated": 1,
                              "not_replicated": 1, "not_reproducible": 0,
                              "pending": 1, "total_confirmed": 4}
    assert body["progress"] == {"done": 3, "total": 4, "active": 0}
    # Deviations: 1.0, 5.0, 17.0 points -> mean 23/3.
    assert body["mean_deviation_points"] == pytest.approx(23 / 3)
    assert body["one_liner"].startswith("1 of 4 claims replicated")
    assert "mean deviation 7.7 points" in body["one_liner"]
    assert "Mixed" in body["rule"]
    assert len(body["claims"]) == 4
    first = body["claims"][0]
    assert first["claim_id"] == claim_ids[0]
    assert first["verdict"] == "Replicated" and first["status"] == "completed"
    assert first["deviation_points"] == pytest.approx(1.0)
    assert first["mean"] == pytest.approx(0.96)
    pending = body["claims"][3]
    assert pending["verdict"] is None and pending["status"] == "pending"
    assert pending["run_id"] is None and pending["deviation_points"] is None

    r = client.get(f"/papers/{paper_id}/report/markdown")
    assert r.status_code == 200
    assert "text/markdown" in r.headers["content-type"]
    assert "Overall verdict: Mixed" in r.text
    assert body["one_liner"] in r.text
    assert "| Claim |" in r.text and "Not Replicated" in r.text
    assert "How the overall verdict is decided" in r.text
    assert client.get("/papers/999999/report").status_code == 404
    assert client.get("/papers/999999/report/markdown").status_code == 404


def test_paper_report_latest_verdict_wins_and_raw_units(client):
    paper_id, claim_ids = make_paper(client, [
        {}, {"metric": "rmse", "reported_value": 2.5, "unit": "raw"}])
    insert_run(claim_ids[0], verdict="Not Replicated", mean=0.80)
    insert_run(claim_ids[0], verdict="Replicated", mean=0.965)
    insert_run(claim_ids[0], status="running", verdict="", mean=None)
    insert_run(claim_ids[1], verdict="Replicated", mean=2.6, claimed=2.5)
    body = client.get(f"/papers/{paper_id}/report").json()
    assert body["overall_verdict"] == "Replicated"
    assert body["progress"] == {"done": 2, "total": 2, "active": 1}
    # Raw-unit claim excluded from the points mean (only claim 0: 0.5).
    assert body["mean_deviation_points"] == pytest.approx(0.5)
    assert body["claims"][1]["deviation_points"] is None
    assert body["one_liner"].startswith("2 of 2 claims replicated")


def test_paper_list_and_detail_enrichment(client):
    paper_id, claim_ids = make_paper(client, [{}, {}, {"confirmed": False}])
    insert_run(claim_ids[0], verdict="Replicated", mean=0.96)
    insert_run(claim_ids[1], verdict="Replicated", mean=0.97)
    detail = client.get(f"/papers/{paper_id}").json()
    assert detail["claims_count"] == 3
    assert detail["confirmed_count"] == 2
    assert detail["overall_verdict"] == "Replicated"
    assert detail["one_liner"].startswith("2 of 2 claims replicated")
    assert detail["claims"]  # existing fields kept
    listed = [p for p in client.get("/papers").json() if p["id"] == paper_id]
    assert len(listed) == 1
    assert listed[0]["claims_count"] == 3
    assert listed[0]["confirmed_count"] == 2
    assert listed[0]["overall_verdict"] == "Replicated"
    assert listed[0]["one_liner"] == detail["one_liner"]

    empty_id, _ = make_paper(client, [{"confirmed": False}])
    detail = client.get(f"/papers/{empty_id}").json()
    assert detail["confirmed_count"] == 0
    assert detail["overall_verdict"] is None
    assert detail["one_liner"] == "No confirmed claims yet"


# ---------------------------------------------------------------- artifacts
def _artifact(kind, source, title, url, description=""):
    return {"kind": kind, "source": source, "title": title, "url": url,
            "description": description, "meta": {}}


def test_dedupe_by_normalised_url_and_title_similarity():
    artifacts = [
        _artifact("code", "GitHub", "alice/iris-classifier",
                  "https://github.com/Alice/Iris-Classifier"),
        # Same repo via mirror URL spelling -> URL duplicate.
        _artifact("code", "Papers With Code", "alice/iris-classifier",
                  "http://www.github.com/alice/iris-classifier.git/"),
        # Near-identical title, different URL, higher relevance
        # (description overlaps dataset+method) -> replaces the first.
        _artifact("code", "GitHub", "alice iris classifier",
                  "https://github.com/bob/iris-classifier-copy",
                  description="Iris Logistic Regression implementation"),
        # Same title but a different kind is a different artifact.
        _artifact("dataset", "UCI", "alice iris classifier",
                  "https://archive.ics.uci.edu/dataset/53"),
        # Genuinely different title -> kept.
        _artifact("code", "GitHub", "carol/wine-quality",
                  "https://github.com/carol/wine-quality"),
    ]
    kept = dedupe_artifacts(artifacts, "Iris", "Iris study",
                            "Logistic Regression")
    assert [a["url"] for a in kept] == [
        "https://github.com/bob/iris-classifier-copy",
        "https://archive.ics.uci.edu/dataset/53",
        "https://github.com/carol/wine-quality"]


def test_filter_relevant_percent_and_author_overlap():
    artifacts = [
        _artifact("model", "Hugging Face", "someone/random-forest",
                  "https://huggingface.co/someone/random-forest"),
        _artifact("dataset", "Hugging Face", "someone/wdbc",
                  "https://huggingface.co/datasets/someone/wdbc"),
        _artifact("code", "GitHub", "smith/wdbc-rf",
                  "https://github.com/smith/wdbc-rf",
                  description="Random Forest on WDBC by Smith"),
    ]
    kept, dropped = filter_relevant(
        artifacts, "Breast Cancer Wisconsin",
        "Breast cancer classification", "Random Forest",
        authors=["Jane Smith"])
    titles = [a["title"] for a in kept]
    assert "someone/random-forest" not in titles  # method-only model dropped
    assert dropped == 1
    for a in kept:
        assert 0 <= a["meta"]["relevance"] <= 100
        assert isinstance(a["meta"]["relevance_score"], int)
    by_title = {a["title"]: a for a in kept}
    # Alias match (WDBC) counts as dataset relevance; author+method
    # overlap ranks the code artifact highest.
    assert by_title["someone/wdbc"]["meta"]["relevance"] > 0
    assert kept[0]["title"] == "smith/wdbc-rf"
    assert (by_title["smith/wdbc-rf"]["meta"]["relevance"]
            > by_title["someone/wdbc"]["meta"]["relevance"])


def _mock_all_sources(monkeypatch, github=None):
    monkeypatch.setattr(artifacts_svc, "_github_search",
                        github or (lambda q: []))
    monkeypatch.setattr(artifacts_svc, "_papers_with_code_search",
                        lambda q: [])
    monkeypatch.setattr(artifacts_svc, "_hf_search", lambda kind, q: [])
    monkeypatch.setattr(artifacts_svc, "_uci_search", lambda q: [])
    monkeypatch.setattr(artifacts_svc.settings, "kaggle_username", "")
    monkeypatch.setattr(artifacts_svc.settings, "kaggle_key", "")


def _claim(dataset="WDBC", method="Random Forest"):
    return SimpleNamespace(dataset=dataset, method=method,
                           metric="accuracy", reported_value=0.94,
                           unit="fraction", conditions="")


def test_hunt_queries_quoted_title_and_aliases(monkeypatch):
    monkeypatch.setattr(artifacts_svc.settings, "github_token", "")
    github_queries, pwc_queries = [], []
    _mock_all_sources(monkeypatch,
                      github=lambda q: github_queries.append(q) or [])
    monkeypatch.setattr(artifacts_svc, "_papers_with_code_search",
                        lambda q: pwc_queries.append(q) or [])
    title = "Breast Cancer Classification with Random Forest"
    artifacts_svc.hunt_artifacts(title, _claim())
    assert f'"{title}"' in github_queries          # quoted paper title
    assert "Random Forest Breast Cancer Wisconsin" in github_queries
    assert pwc_queries == [f'"{title}"']           # quoted for PwC too


def test_code_search_skipped_without_token(monkeypatch):
    monkeypatch.setattr(artifacts_svc.settings, "github_token", "")
    with pytest.raises(RuntimeError, match="GITHUB_TOKEN"):
        artifacts_svc._github_code_search("wdbc")
    _mock_all_sources(monkeypatch)
    _, notes = artifacts_svc.hunt_artifacts("Some Paper Title", _claim())
    assert any("GitHub code search: skipped" in n for n in notes)


def test_code_search_used_with_token(monkeypatch):
    monkeypatch.setattr(artifacts_svc.settings, "github_token", "test-token")
    calls = []

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"items": [{
                "name": "train.py", "path": "src/train.py",
                "html_url": "https://github.com/alice/wdbc/blob/main/src/train.py",
                "repository": {"full_name": "alice/wdbc"},
                "text_matches": [{"fragment": "load WDBC dataset"}]}]}

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append((url, params, headers))
        return FakeResponse()

    monkeypatch.setattr(artifacts_svc.httpx, "get", fake_get)
    found = artifacts_svc._github_code_search("wdbc Random Forest")
    assert calls[0][0] == "https://api.github.com/search/code"
    assert calls[0][2]["Authorization"] == "Bearer test-token"
    assert found[0]["title"] == "alice/wdbc"
    assert found[0]["kind"] == "code" and found[0]["meta"]["code_search"]

    # And a full hunt includes code-search hits when the token is set.
    _mock_all_sources(monkeypatch)
    monkeypatch.setattr(artifacts_svc, "_github_code_search",
                        lambda q: [_artifact(
                            "code", "GitHub", "alice/wdbc",
                            "https://github.com/alice/wdbc/blob/main/train.py",
                            description="WDBC Random Forest")])
    found, notes = artifacts_svc.hunt_artifacts(
        "Breast Cancer Classification", _claim())
    assert any(a["url"].endswith("train.py") for a in found)
    assert not any("code search: skipped" in n for n in notes)


def test_hunt_and_store_replaces_on_rehunt(client, monkeypatch):
    paper_id, claim_ids = make_paper(client, [{}])
    db = SessionLocal()
    try:
        paper = db.get(Paper, paper_id)
        claim = db.get(Claim, claim_ids[0])
        db.add(Artifact(claim_id=claim.id, kind="code", source="GitHub",
                        title="old/repo", url="https://github.com/old/repo",
                        description="", meta={}))
        db.commit()

        monkeypatch.setattr(
            pipeline_svc.artifacts_svc, "hunt_artifacts",
            lambda title, c, authors=None: (
                [_artifact("code", "GitHub", "new/repo",
                           "https://github.com/new/repo")], ["note"]))
        stored, notes = pipeline_svc.hunt_and_store(db, paper, claim)
        assert [a.title for a in stored] == ["new/repo"]
        assert any("Replaced 1" in n for n in notes)
        # Second identical hunt: still one row, no duplicates pile up.
        stored, _ = pipeline_svc.hunt_and_store(db, paper, claim)
        assert len(stored) == 1
        rows = db.query(Artifact).filter(
            Artifact.claim_id == claim.id).all()
        assert [r.title for r in rows] == ["new/repo"]

        # Empty re-hunt keeps what is already stored.
        monkeypatch.setattr(
            pipeline_svc.artifacts_svc, "hunt_artifacts",
            lambda title, c, authors=None: ([], ["offline"]))
        stored, notes = pipeline_svc.hunt_and_store(db, paper, claim)
        assert [a.title for a in stored] == ["new/repo"]
        assert any("kept 1" in n for n in notes)
    finally:
        db.close()
