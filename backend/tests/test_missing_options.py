"""Missing-options set: delete claim, retry run, paper search/filter/
sort, JSON export, masked settings status, guarded clear-all.

The session DB is shared with the other test files, so assertions
either use unique title markers to isolate seeded papers or check
membership/predicates instead of exact global counts. The clear-all
test runs last in this file and leaves an empty DB behind.
"""
from app import main as main_module
from app.database import SessionLocal
from app.models import Artifact, Claim, Paper, Run
from app.routers import papers as papers_router
from app.routers import runs as runs_router

MARKER = "ZqxMissingOptions"
VMARKER = MARKER + "VerdictSet"


def make_paper(client, claims, title):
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
               mean=0.96, config=None, results=None, mode="reimplement"):
    db = SessionLocal()
    try:
        run = Run(claim_id=claim_id, status=status, verdict=verdict,
                  mode=mode, experiment=mode, claimed_value=0.97,
                  mean=mean, std=0.01 if mean is not None else None,
                  ci_low=(mean - 0.01 if mean is not None else None),
                  ci_high=(mean + 0.01 if mean is not None else None),
                  results=results or [], assumptions=[], environment={},
                  config=config or {}, progress={}, logs="secret-log",
                  notes="")
        db.add(run)
        db.commit()
        db.refresh(run)
        return run.id
    finally:
        db.close()


def add_artifact(claim_id, title="repo"):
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


# ------------------------------------------------------------ delete claim
def test_delete_claim_cascades_and_cancels_active(client, tmp_path,
                                                  monkeypatch):
    monkeypatch.setattr(papers_router.settings, "workspace_dir",
                        str(tmp_path))
    paper_id, claim_ids = make_paper(
        client, [{}, {}], title=f"{MARKER} delete claim")
    target, survivor = claim_ids
    add_artifact(target)
    add_artifact(target, "data")
    add_artifact(survivor, "keep")
    queued = insert_run(target, status="queued", verdict="", mean=None)
    done = insert_run(target, results=[{"seed": 0, "value": 0.96},
                                       {"seed": 1, "value": 0.95}])
    keep_run = insert_run(survivor)
    for run_id in (queued, done, keep_run):
        workdir = tmp_path / f"run-{run_id}"
        workdir.mkdir()
        (workdir / "experiment.py").write_text("print(1)\n")

    r = client.delete(f"/claims/{target}")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["deleted"] is True
    assert body["claim_id"] == target
    assert body["paper_id"] == paper_id
    assert body["artifacts_deleted"] == 2
    assert body["runs_deleted"] == 2
    assert body["seed_results_deleted"] == 2
    assert body["active_runs_cancelled"] == 1
    assert body["cancelled_now"] == 1  # the queued one, immediately
    assert body["workspaces_removed"] == 2
    for run_id in (queued, done):
        assert not (tmp_path / f"run-{run_id}").exists()
    assert (tmp_path / f"run-{keep_run}").exists()

    db = SessionLocal()
    try:
        assert db.get(Claim, target) is None
        assert db.get(Claim, survivor) is not None
        assert db.get(Paper, paper_id) is not None
        assert db.query(Artifact).filter(
            Artifact.claim_id == target).count() == 0
        assert db.query(Run).filter(
            Run.claim_id == target).count() == 0
        assert db.get(Run, keep_run) is not None
    finally:
        db.close()
    # Paper survives with only the other claim.
    detail = client.get(f"/papers/{paper_id}").json()
    assert [c["id"] for c in detail["claims"]] == [survivor]
    assert client.delete(f"/claims/{target}").status_code == 404


def test_delete_unknown_claim_404(client):
    assert client.delete("/claims/999999").status_code == 404


# ------------------------------------------------------------------- retry
def test_retry_clones_config_and_queues(client, monkeypatch):
    _, claim_ids = make_paper(client, [{}], title=f"{MARKER} retry")
    config = {"seeds": [7, 8], "timeout_seconds": 123,
              "use_docker": True, "allow_network": True,
              "entrypoint": "train.py",
              "repo_url": "https://example.org/repo.git",
              "dataset_url": "https://example.org/data.csv"}
    failed = insert_run(claim_ids[0], status="failed", verdict="",
                        mean=None, config=config, mode="author")
    submitted = []
    monkeypatch.setattr(runs_router.jobqueue, "submit",
                        lambda run_id, fn: submitted.append(run_id))

    r = client.post(f"/runs/{failed}/retry", json={})
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["id"] != failed
    assert body["retried_from_run_id"] == failed
    assert body["claim_id"] == claim_ids[0]
    assert body["status"] == "queued"
    assert body["mode"] == "author"
    assert {k: body["config"][k] for k in config} == config
    assert body["config"]["claim_snapshot"]["claim_id"] == claim_ids[0]
    assert submitted == [body["id"]]

    # The freshly queued retry is active, so another retry conflicts.
    r = client.post(f"/runs/{failed}/retry", json={})
    assert r.status_code == 409, r.text
    assert str(body["id"]) in r.json()["detail"]

    # Cancel the queued retry; retrying the original works again.
    assert client.post(f"/runs/{body['id']}/cancel").status_code == 200
    r = client.post(f"/runs/{failed}/retry")  # no body at all
    assert r.status_code == 201, r.text
    client.post(f"/runs/{r.json()['id']}/cancel")


def test_retry_completed_sync_and_seed_fallback(client, monkeypatch):
    _, claim_ids = make_paper(client, [{}],
                              title=f"{MARKER} retry completed")
    # No stored config: seeds fall back to the recorded seed results.
    done = insert_run(claim_ids[0],
                      results=[{"seed": 3, "value": 0.96},
                               {"seed": 4, "value": 0.95}])
    executed = []

    def fake_execute(run_id):
        executed.append(run_id)
        db = SessionLocal()
        try:
            run = db.get(Run, run_id)
            run.status = "completed"
            run.verdict = "Replicated"
            db.commit()
        finally:
            db.close()

    monkeypatch.setattr(runs_router, "execute_run_record", fake_execute)
    r = client.post(f"/runs/{done}/retry", json={"async_run": False})
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["status"] == "completed"
    assert body["config"]["seeds"] == [3, 4]
    assert executed == [body["id"]]


def test_retry_active_run_409_and_unknown_404(client):
    _, claim_ids = make_paper(client, [{}], title=f"{MARKER} retry 409")
    running = insert_run(claim_ids[0], status="running", verdict="",
                         mean=None)
    r = client.post(f"/runs/{running}/retry", json={})
    assert r.status_code == 409, r.text
    assert str(running) in r.json()["detail"]
    assert client.post("/runs/999999/retry",
                       json={}).status_code == 404
    client.post(f"/runs/{running}/cancel")


# ------------------------------------------------------- search/filter/sort
def _seed_verdict_papers(client):
    """One paper per overall-verdict state, all sharing VMARKER."""
    ids = {}
    ids["replicated"], claims = make_paper(
        client, [{}], title=f"{VMARKER} Bravo replicated")
    insert_run(claims[0], verdict="Replicated")
    ids["not_replicated"], claims = make_paper(
        client, [{}], title=f"{VMARKER} Alpha not replicated")
    insert_run(claims[0], verdict="Not Replicated", mean=0.80)
    ids["pending"], _ = make_paper(
        client, [{}], title=f"{VMARKER} Charlie pending")
    ids["not_started"], _ = make_paper(
        client, [{"confirmed": False}],
        title=f"{VMARKER} Delta not started")
    # Half done (1/2): computed verdict shown, still in progress.
    ids["half"], claims = make_paper(
        client, [{}, {}], title=f"{VMARKER} Echo half done")
    insert_run(claims[0], verdict="Replicated")
    # Below half done (1/3): overall stays Pending, provisional set.
    ids["below_half"], claims = make_paper(
        client, [{}, {}, {}], title=f"{VMARKER} Foxtrot below half")
    insert_run(claims[0], verdict="Replicated")
    return ids


def test_list_papers_search_filter_sort(client):
    ids = _seed_verdict_papers(client)
    seeded = set(ids.values())

    # q: title contains, case-insensitive, isolates the seeded set.
    r = client.get("/papers", params={"q": VMARKER.lower()})
    assert r.status_code == 200, r.text
    assert {p["id"] for p in r.json()} >= seeded
    assert all(VMARKER.lower() in p["title"].lower() for p in r.json())
    r = client.get("/papers", params={"q": f"{VMARKER} Bravo"})
    assert [p["id"] for p in r.json()] == [ids["replicated"]]
    # LIKE wildcards in q are literal, not patterns.
    r = client.get("/papers", params={"q": "%"})
    assert all("%" in p["title"] for p in r.json())

    def filtered(verdict):
        r = client.get("/papers",
                       params={"q": VMARKER, "verdict": verdict})
        assert r.status_code == 200, r.text
        return {p["id"] for p in r.json()}

    # Exact computed-verdict matches; half-done already displays
    # Replicated, below-half is still Pending (provisional only).
    assert filtered("Replicated") == {ids["replicated"], ids["half"]}
    assert filtered("partially_replicated") == set()
    assert filtered("Not Replicated") == {ids["not_replicated"]}
    # Pending covers confirmed-but-unfinished and not-started papers.
    assert filtered("Pending") == {ids["pending"], ids["not_started"],
                                   ids["below_half"]}
    assert filtered("not-started") == {ids["not_started"]}
    assert filtered("in-progress") == {ids["pending"], ids["half"],
                                       ids["below_half"]}

    # Sorts, isolated by the marker.
    def sorted_ids(**params):
        r = client.get("/papers", params={"q": VMARKER, **params})
        assert r.status_code == 200, r.text
        return [p["id"] for p in r.json() if p["id"] in seeded]

    by_creation = [ids[k] for k in ("replicated", "not_replicated",
                                    "pending", "not_started", "half",
                                    "below_half")]
    assert sorted_ids() == by_creation[::-1]           # default newest
    assert sorted_ids(sort="newest") == by_creation[::-1]
    assert sorted_ids(sort="oldest") == by_creation
    assert sorted_ids(sort="newest", order="asc") == by_creation
    assert sorted_ids(sort="title") == [
        ids["not_replicated"], ids["replicated"], ids["pending"],
        ids["not_started"], ids["half"], ids["below_half"]]
    assert sorted_ids(sort="title", order="desc") == \
        sorted_ids(sort="title")[::-1]
    # Verdict best-first; ties newest first; not-started last.
    assert sorted_ids(sort="verdict") == [
        ids["half"], ids["replicated"], ids["not_replicated"],
        ids["below_half"], ids["pending"], ids["not_started"]]
    assert sorted_ids(sort="verdict", order="desc")[0] == \
        ids["not_started"]


def test_list_papers_invalid_params_422(client):
    for params in ({"sort": "bogus"}, {"order": "sideways"},
                   {"verdict": "Sort Of Replicated"}):
        r = client.get("/papers", params=params)
        assert r.status_code == 422, (params, r.text)


# ------------------------------------------------------------------ export
def test_export_paper_json_bundle(client):
    paper_id, claim_ids = make_paper(
        client, [{}, {"confirmed": False}],
        title=f"{MARKER} Export Me Please")
    add_artifact(claim_ids[0], "export-repo")
    run_id = insert_run(claim_ids[0],
                        results=[{"seed": 0, "value": 0.96}])

    r = client.get(f"/papers/{paper_id}/export")
    assert r.status_code == 200, r.text
    disposition = r.headers["content-disposition"]
    assert disposition.startswith("attachment;")
    assert f"paper-{paper_id}-" in disposition
    assert disposition.rstrip('"').endswith("-export.json")
    assert "application/json" in r.headers["content-type"]

    bundle = r.json()
    assert bundle["export_version"] == 1
    assert bundle["exported_at"]
    assert bundle["paper"]["id"] == paper_id
    assert bundle["paper"]["full_text"] == "Some paper text."
    assert bundle["summary"]["overall_verdict"] == "Replicated"
    assert [c["id"] for c in bundle["claims"]] == claim_ids
    assert bundle["claims"][0]["run_ids"] == [run_id]
    assert bundle["claims"][0]["artifacts"][0]["title"] == "export-repo"
    assert len(bundle["artifacts"]) == 1
    assert bundle["artifacts"][0]["claim_id"] == claim_ids[0]
    assert [run["id"] for run in bundle["runs"]] == [run_id]
    run_summary = bundle["runs"][0]
    assert run_summary["verdict"] == "Replicated"
    assert run_summary["results"] == [{"seed": 0, "value": 0.96}]
    assert "logs" not in run_summary  # summary, not the raw run row
    assert bundle["report"]["overall_verdict"] == "Replicated"
    assert bundle["report"]["paper"]["id"] == paper_id

    assert client.get("/papers/999999/export").status_code == 404


# ---------------------------------------------------------- settings status
def test_settings_status_masks_secrets(client, monkeypatch):
    secrets = {
        "llm_api_key": "fake-llm-secret-value",
        "github_token": "fake-github-secret-value",
        "kaggle_username": "fake-kaggle-user",
        "kaggle_key": "fake-kaggle-secret-value",
        "hf_token": "fake-hf-secret-value",
        "api_key": "fake-api-secret-value",
    }
    for field, value in secrets.items():
        monkeypatch.setattr(main_module.settings, field, value)
    # Credentials embedded in the base URL must not leak either.
    monkeypatch.setattr(
        main_module.settings, "llm_base_url",
        "https://someuser:somepass@llm.example.org:8443/v1")
    monkeypatch.setattr(main_module.settings, "llm_model", "test-model")
    monkeypatch.setattr(main_module.settings, "run_timeout_seconds", 42)
    monkeypatch.setattr(main_module.settings, "max_parallel_seeds", 5)
    monkeypatch.setattr(main_module.settings, "use_docker", True)
    monkeypatch.setattr(main_module.settings,
                        "allow_network_default", True)

    # api_key is set above, so reads require it too.
    r = client.get("/settings/status",
                   headers={"X-API-Key": "fake-api-secret-value"})
    assert r.status_code == 200, r.text
    for value in list(secrets.values()) + ["someuser", "somepass"]:
        assert value not in r.text
    body = r.json()
    assert body["llm"] == {"configured": True,
                           "provider_host": "llm.example.org",
                           "model": "test-model",
                           "api_key_set": True}
    assert body["providers"] == {"github_token_set": True,
                                 "kaggle_username_set": True,
                                 "kaggle_key_set": True,
                                 "kaggle_configured": True,
                                 "hf_token_set": True}
    assert body["capabilities"]["llm"] is True
    assert body["capabilities"]["auth_required"] is True
    assert "docker" in body["capabilities"]
    assert "ocr" in body["capabilities"]
    assert "queue" in body["capabilities"]
    assert body["auth"] == {"api_key_set": True}
    assert body["execution"]["timeout_seconds"] == 42
    assert body["execution"]["max_parallel_seeds"] == 5
    assert body["execution"]["use_docker"] is True
    assert body["execution"]["allow_network"] is True


def test_settings_status_unconfigured(client, monkeypatch):
    for field in ("llm_api_key", "github_token", "kaggle_username",
                  "kaggle_key", "hf_token", "api_key"):
        monkeypatch.setattr(main_module.settings, field, "")
    body = client.get("/settings/status").json()
    assert body["llm"]["configured"] is False
    assert body["llm"]["api_key_set"] is False
    assert body["llm"]["provider_host"]  # default host still reported
    assert body["providers"]["kaggle_configured"] is False
    assert body["auth"] == {"api_key_set": False}


# --------------------------------------------------------------- clear all
# Runs last: it empties the shared session DB.
def test_delete_all_papers_requires_confirm(client, tmp_path,
                                            monkeypatch):
    monkeypatch.setattr(papers_router.settings, "workspace_dir",
                        str(tmp_path))
    paper_id, claim_ids = make_paper(
        client, [{}], title=f"{MARKER} clear all one")
    other_id, other_claims = make_paper(
        client, [{}], title=f"{MARKER} clear all two")
    add_artifact(claim_ids[0], "clear-repo")
    queued = insert_run(claim_ids[0], status="queued", verdict="",
                        mean=None)
    done = insert_run(other_claims[0],
                      results=[{"seed": 0, "value": 0.96}])
    for run_id in (queued, done):
        workdir = tmp_path / f"run-{run_id}"
        workdir.mkdir()
        (workdir / "experiment.py").write_text("print(1)\n")

    # No confirm / confirm=false: 422 and nothing is deleted.
    assert client.delete("/papers").status_code == 422
    assert client.delete("/papers",
                         params={"confirm": "false"}).status_code == 422
    assert client.get(f"/papers/{paper_id}").status_code == 200

    r = client.delete("/papers", params={"confirm": "true"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["deleted"] is True
    # Shared DB holds leftovers from earlier tests: counts cover at
    # least the papers seeded here.
    assert body["papers_deleted"] >= 2
    assert body["claims_deleted"] >= 2
    assert body["artifacts_deleted"] >= 1
    assert body["runs_deleted"] >= 2
    assert body["seed_results_deleted"] >= 1
    assert body["active_runs_cancelled"] >= 1
    assert body["cancelled_now"] >= 1
    assert body["workspaces_removed"] >= 2
    assert not (tmp_path / f"run-{queued}").exists()
    assert not (tmp_path / f"run-{done}").exists()

    assert client.get("/papers").json() == []
    assert client.get(f"/papers/{paper_id}").status_code == 404
    assert client.get(f"/papers/{other_id}").status_code == 404
    db = SessionLocal()
    try:
        assert db.query(Paper).count() == 0
        assert db.query(Claim).count() == 0
        assert db.query(Artifact).count() == 0
        assert db.query(Run).count() == 0
    finally:
        db.close()

    # Clearing an already-empty DB is a no-op success.
    r = client.delete("/papers", params={"confirm": "true"})
    assert r.status_code == 200, r.text
    assert r.json()["papers_deleted"] == 0
