"""Adversarial concurrency / hardening regressions.

Covers claim snapshots, CAS run claiming, one-active-run-per-claim,
queue depth + failure marking, conditional cancel, cancel-between-
stages, terminal-persist retry, migration idempotence, serializer
timezones, import hardening, implausible ratio claims, huge ids,
runs pagination, seed/timeout bounds, config clamps and heartbeat
timestamps.
"""
import json
import threading
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from app import config as config_module
from app import database as database_module
from app.config import Settings, settings
from app.database import SessionLocal, engine
from app.models import Artifact, Claim, Paper, Run
from app.routers import papers as papers_router
from app.schemas import RunCreate
from app.serializers import run_dict
from app.services import jobqueue
from app.services import pipeline as pipeline_svc
from app.services.pipeline import (cancel_runs, create_run_record,
                                   execute_run_record)

MARKER = "adversarial-concurrency"


def make_paper_claim(client, title=f"{MARKER} paper", **claim_kwargs):
    r = client.post("/papers", json={
        "title": title, "text": "Random Forest accuracy of 0.9 on Iris."})
    assert r.status_code == 201, r.text
    paper_id = r.json()["id"]
    body = {"dataset": "Iris", "method": "Random Forest",
            "metric": "accuracy", "reported_value": 0.9,
            "unit": "fraction", "conditions": "80/20 split",
            "confirmed": True}
    body.update(claim_kwargs)
    r = client.post(f"/papers/{paper_id}/claims", json=body)
    assert r.status_code == 201, r.text
    return paper_id, r.json()["id"]


def delete_paper(client, paper_id):
    client.post(f"/papers/{paper_id}/cancel-all")
    client.delete(f"/papers/{paper_id}")


def insert_run(claim_id, status="completed", **kwargs):
    db = SessionLocal()
    try:
        fields = {"mode": "auto", "experiment": "auto",
                  "config": {"seeds": [0]}, "progress": {}}
        fields.update(kwargs)
        run = Run(claim_id=claim_id, status=status, **fields)
        db.add(run)
        db.commit()
        db.refresh(run)
        return run.id
    finally:
        db.close()


def fetch_run(run_id):
    db = SessionLocal()
    try:
        run = db.get(Run, run_id)
        if run is None:
            return None
        return SimpleNamespace(
            id=run.id, status=run.status, verdict=run.verdict,
            claimed_value=run.claimed_value, config=dict(run.config or {}),
            logs=run.logs or "", notes=run.notes or "",
            progress=dict(run.progress or {}),
            cancel_requested=bool(run.cancel_requested),
            started_at=run.started_at, finished_at=run.finished_at)
    finally:
        db.close()


# ------------------------------------------------------------- snapshot
def test_run_snapshot_freezes_claim_and_artifacts(client, tmp_path,
                                                  monkeypatch):
    monkeypatch.setattr(settings, "workspace_dir", str(tmp_path))
    paper_id, claim_id = make_paper_claim(client)
    try:
        db = SessionLocal()
        try:
            db.add(Artifact(
                claim_id=claim_id, kind="code", source="GitHub",
                title="repo",
                url="https://user:secret@example.org/repo.git",
                description="", meta={}))
            db.commit()
            claim = db.get(Claim, claim_id)
            run = create_run_record(db, claim, [0], mode="reimplement",
                                    config={"seeds": [0]})
            run_id = run.id
            snapshot = run.config["claim_snapshot"]
            assert snapshot["dataset"] == "Iris"
            assert snapshot["method"] == "Random Forest"
            assert snapshot["metric"] == "accuracy"
            assert snapshot["conditions"] == "80/20 split"
            assert snapshot["claimed_value"] == pytest.approx(0.9)
            assert "secret" not in snapshot["artifacts"][0]["url"]
            # Edit the live claim + artifact after queueing.
            claim.dataset = "MNIST"
            claim.method = "SVM"
            claim.reported_value = 0.5
            claim.conditions = "changed"
            artifact = db.query(Artifact).filter(
                Artifact.claim_id == claim_id).one()
            artifact.url = "https://example.org/other.git"
            db.commit()
        finally:
            db.close()

        seen = {}

        def fake_generate(claim, mode, dataset_path=None, paper_text=""):
            seen["dataset"] = claim.dataset
            seen["method"] = claim.method
            seen["metric"] = claim.metric
            seen["conditions"] = claim.conditions
            seen["artifact_url"] = claim.artifacts[0].url
            return "print(0.9)", []

        def fake_detailed(script, seeds, **kwargs):
            seen["run_metric"] = kwargs["metric"]
            return {"results": [{"seed": 0, "value": 0.9}],
                    "executor": "local", "logs": "", "notes": []}

        monkeypatch.setattr(pipeline_svc, "generate_experiment",
                            fake_generate)
        monkeypatch.setattr(pipeline_svc, "run_experiment_detailed",
                            fake_detailed)
        execute_run_record(run_id)
        row = fetch_run(run_id)
        assert seen["dataset"] == "Iris"
        assert seen["method"] == "Random Forest"
        assert seen["conditions"] == "80/20 split"
        assert "other.git" not in seen["artifact_url"]
        assert row.status == "completed"
        assert row.claimed_value == pytest.approx(0.9)
        assert row.verdict == "Replicated"
    finally:
        delete_paper(client, paper_id)


# ------------------------------------------------------------------ CAS
def test_cas_claiming_only_queued_once(client):
    paper_id, claim_id = make_paper_claim(client)
    try:
        run_id = insert_run(claim_id, status="queued")
        db = SessionLocal()
        try:
            assert pipeline_svc._claim_run(db, run_id) is True
            assert pipeline_svc._claim_run(db, run_id) is False
        finally:
            db.close()
        # Already running: execute is a no-op.
        execute_run_record(run_id)
        assert fetch_run(run_id).status == "running"
        # Terminal: never re-executed.
        db = SessionLocal()
        try:
            run = db.get(Run, run_id)
            run.status = "completed"
            run.verdict = "Replicated"
            db.commit()
        finally:
            db.close()
        execute_run_record(run_id)
        row = fetch_run(run_id)
        assert row.status == "completed"
        assert row.verdict == "Replicated"
        # Queued + cancel-requested settles as cancelled, never starts.
        run_id2 = insert_run(claim_id, status="queued",
                             cancel_requested=True)
        execute_run_record(run_id2)
        assert fetch_run(run_id2).status == "cancelled"
    finally:
        delete_paper(client, paper_id)


# ------------------------------------------------------- one active run
def test_one_active_run_per_claim(client, monkeypatch):
    paper_id, claim_id = make_paper_claim(client)
    try:
        active_id = insert_run(claim_id, status="queued")
        # Database partial unique index.
        db = SessionLocal()
        try:
            db.add(Run(claim_id=claim_id, status="running", mode="auto",
                       config={}, progress={}))
            with pytest.raises(IntegrityError):
                db.commit()
            db.rollback()
            # Terminal runs are unconstrained.
            db.add(Run(claim_id=claim_id, status="completed",
                       mode="auto", config={}, progress={}))
            db.commit()
        finally:
            db.close()
        # POST /runs -> 409 naming the active run.
        r = client.post("/runs", json={"claim_id": claim_id,
                                       "seeds": [0], "async_run": True})
        assert r.status_code == 409, r.text
        assert str(active_id) in r.json()["detail"]
        # Retry of the active run itself -> 409.
        r = client.post(f"/runs/{active_id}/retry", json={})
        assert r.status_code == 409, r.text
        # Run-all skips the busy claim instead of queueing a second.
        monkeypatch.setattr(papers_router.jobqueue, "submit",
                            lambda run_id, fn: None)
        r = client.post(f"/papers/{paper_id}/run-all",
                        json={"seeds": [0], "async_run": True})
        assert r.status_code == 201, r.text
        assert r.json()["queued"] == []
        assert r.json()["skipped"][0]["claim_id"] == claim_id
    finally:
        delete_paper(client, paper_id)


def test_migration_indexes_idempotent_and_backfills_mode(client):
    paper_id, claim_id = make_paper_claim(client)
    try:
        run_id = insert_run(claim_id, status="completed")
        db = SessionLocal()
        try:
            run = db.get(Run, run_id)
            run.mode = "auto"
            run.experiment = "author"
            db.commit()
        finally:
            db.close()
        database_module._migrate_additive()
        database_module._migrate_additive()  # duplicate-column tolerant
        names = {i["name"] for i in inspect(engine).get_indexes("runs")}
        assert "uq_runs_one_active_per_claim" in names
        db = SessionLocal()
        try:
            assert db.get(Run, run_id).mode == "author"
        finally:
            db.close()
    finally:
        delete_paper(client, paper_id)


# ---------------------------------------------------------------- queue
def test_queue_depth_cap_and_429(client, monkeypatch):
    paper_id, claim_id = make_paper_claim(client)
    release = threading.Event()
    try:
        cap = jobqueue.queue_depth() + 1
        monkeypatch.setattr(settings, "queue_max_depth", cap)
        jobqueue.submit(999_999_001, lambda: release.wait(10))
        with pytest.raises(jobqueue.QueueFull):
            jobqueue.submit(999_999_002, lambda: None)
        r = client.post("/runs", json={"claim_id": claim_id,
                                       "seeds": [0], "async_run": True})
        assert r.status_code == 429, r.text
        # The just-created run was terminalised, not left active.
        db = SessionLocal()
        try:
            runs = db.query(Run).filter(Run.claim_id == claim_id).all()
            assert runs and all(
                run.status not in ("queued", "running") for run in runs)
        finally:
            db.close()
    finally:
        release.set()
        delete_paper(client, paper_id)


def test_queue_future_exception_marks_run_failed(client):
    paper_id, claim_id = make_paper_claim(client)
    try:
        run_id = insert_run(claim_id, status="queued")

        def boom():
            raise RuntimeError("kaboom")

        jobqueue.submit(run_id, boom)
        deadline = time.time() + 10
        row = fetch_run(run_id)
        while row.status in ("queued", "running") \
                and time.time() < deadline:
            time.sleep(0.05)
            row = fetch_run(run_id)
        assert row.status == "failed"
        assert "kaboom" in row.logs
        assert row.finished_at is not None
    finally:
        delete_paper(client, paper_id)


def test_config_clamps_and_invalid_env(monkeypatch):
    assert Settings(queue_workers=999).queue_workers == 16
    assert Settings(queue_workers=0).queue_workers == 1
    assert Settings(queue_workers="junk").queue_workers == 2
    assert Settings(max_parallel_seeds=999).max_parallel_seeds == 16
    assert Settings(max_parallel_seeds=float("inf")).max_parallel_seeds == 3
    assert Settings(queue_max_depth=0).queue_max_depth == 1
    monkeypatch.setenv("RRE_QUEUE_WORKERS", "not-a-number")
    assert config_module._env_int("RRE_QUEUE_WORKERS", 2, 1, 16) == 2
    monkeypatch.setenv("RRE_QUEUE_WORKERS", "1000")
    assert config_module._env_int("RRE_QUEUE_WORKERS", 2, 1, 16) == 16
    monkeypatch.setenv("RRE_DB_CONNECT_RETRY_SECONDS", "inf")
    assert config_module._env_float(
        "RRE_DB_CONNECT_RETRY_SECONDS", 1.0, 0.0, 60.0) == 1.0


# ---------------------------------------------------------------- cancel
def test_cancel_runs_tolerates_stale_and_deleted(client):
    paper_id, claim_id = make_paper_claim(client)
    try:
        run_id = insert_run(claim_id, status="queued")
        stale_db = SessionLocal()
        try:
            stale = stale_db.get(Run, run_id)
            assert stale.status == "queued"
            db = SessionLocal()
            try:
                run = db.get(Run, run_id)
                run.status = "completed"
                db.commit()
            finally:
                db.close()
            summary = cancel_runs(stale_db, [stale])
            assert summary["active_runs"] == 0
            assert fetch_run(run_id).status == "completed"
            # Deleted row: also a no-op, not StaleDataError.
            run_id2 = insert_run(claim_id, status="queued")
            stale2 = stale_db.get(Run, run_id2)
            db = SessionLocal()
            try:
                db.delete(db.get(Run, run_id2))
                db.commit()
            finally:
                db.close()
            summary = cancel_runs(stale_db, [stale2])
            assert summary["active_runs"] == 0
        finally:
            stale_db.close()
    finally:
        delete_paper(client, paper_id)


def test_cancel_between_stages_yields_cancelled(client, tmp_path,
                                                monkeypatch):
    monkeypatch.setattr(settings, "workspace_dir", str(tmp_path))
    paper_id, claim_id = make_paper_claim(client)
    try:
        db = SessionLocal()
        try:
            claim = db.get(Claim, claim_id)
            run = create_run_record(db, claim, [0], mode="reimplement",
                                    config={"seeds": [0]})
            run_id = run.id
        finally:
            db.close()

        def fake_generate(claim, mode, dataset_path=None, paper_text=""):
            other = SessionLocal()
            try:
                row = other.get(Run, run_id)
                row.cancel_requested = True
                other.commit()
            finally:
                other.close()
            return "print(0.9)", []

        monkeypatch.setattr(pipeline_svc, "generate_experiment",
                            fake_generate)
        execute_run_record(run_id)
        row = fetch_run(run_id)
        assert row.status == "cancelled"
        assert row.verdict != "Not Reproducible"
    finally:
        delete_paper(client, paper_id)


# ------------------------------------------------------- tracker persist
def test_terminal_persist_retries_and_only_swallows_deleted(client):
    paper_id, claim_id = make_paper_claim(client)
    try:
        run_id = insert_run(claim_id, status="running")
        db = SessionLocal()
        try:
            run = db.get(Run, run_id)
            tracker = pipeline_svc._StageTracker(db, run, [0])
            run.status = "completed"
            run.verdict = "Replicated"
            real_commit = db.commit
            calls = {"n": 0}

            def flaky_commit():
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("database is locked")
                return real_commit()

            db.commit = flaky_commit
            tracker.finish("completed")
            db.commit = real_commit
            assert calls["n"] >= 2
        finally:
            db.close()
        row = fetch_run(run_id)
        assert row.status == "completed"
        assert row.verdict == "Replicated"
        assert row.progress["percent"] == 100

        # Persistent failure with the row present must surface.
        run_id2 = insert_run(claim_id, status="running")
        db = SessionLocal()
        try:
            run = db.get(Run, run_id2)
            tracker = pipeline_svc._StageTracker(db, run, [0])
            run.status = "completed"
            db.commit = lambda: (_ for _ in ()).throw(
                RuntimeError("disk full"))
            with pytest.raises(RuntimeError):
                tracker.finish("completed")
        finally:
            db.rollback()
            db.close()

        # Deleted row: swallowed, never resurrects.
        db = SessionLocal()
        try:
            run = db.get(Run, run_id2)
            tracker = pipeline_svc._StageTracker(db, run, [0])
            other = SessionLocal()
            try:
                other.delete(other.get(Run, run_id2))
                other.commit()
            finally:
                other.close()
            run.status = "completed"
            tracker.finish("completed")  # must not raise
        finally:
            db.close()
        assert fetch_run(run_id2) is None
    finally:
        delete_paper(client, paper_id)


# ------------------------------------------------------------- heartbeat
@pytest.mark.parametrize("last_activity", [
    (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat(),
    (datetime.now(timezone.utc) - timedelta(hours=2)).replace(
        tzinfo=None).isoformat(),
    "not-a-timestamp",
])
def test_heartbeat_naive_future_and_garbage(client, monkeypatch,
                                            last_activity):
    monkeypatch.setattr(pipeline_svc, "_HEARTBEAT_SECONDS", 0.05)
    paper_id, claim_id = make_paper_claim(client)
    try:
        run_id = insert_run(
            claim_id, status="running",
            progress={"stage": "running",
                      "last_activity_at": last_activity})
        db = SessionLocal()
        try:
            tracker = pipeline_svc._StageTracker(
                db, db.get(Run, run_id), [0])
        finally:
            db.close()
        stop = threading.Event()
        thread = threading.Thread(
            target=pipeline_svc._heartbeat_loop,
            args=(tracker, run_id, stop), daemon=True)
        thread.start()
        try:
            deadline = time.time() + 5
            refreshed = None
            while time.time() < deadline:
                value = fetch_run(run_id).progress.get("last_activity_at")
                if value and value != last_activity:
                    refreshed = value
                    break
                time.sleep(0.05)
            assert refreshed is not None
            parsed = datetime.fromisoformat(refreshed)
            assert parsed.tzinfo is not None
            assert abs((datetime.now(timezone.utc) - parsed)
                       .total_seconds()) < 60
        finally:
            stop.set()
            thread.join(timeout=2)
    finally:
        delete_paper(client, paper_id)


# ------------------------------------------------------------ serializer
def test_serializer_naive_datetime_gets_utc_suffix():
    naive = datetime(2026, 12, 24, 12, 0, 0)
    run = SimpleNamespace(
        id=1, claim_id=2, status="completed", experiment="auto",
        mode="auto", verdict="Replicated", claimed_value=0.9, mean=0.9,
        std=0.0, ci_low=0.9, ci_high=0.9, results=[], assumptions=[],
        environment={}, config={}, progress={}, logs="", notes="",
        created_at=naive, started_at=naive, finished_at=None)
    d = run_dict(run)
    assert d["created_at"] == "2026-12-24T12:00:00+00:00"
    assert d["started_at"].endswith("+00:00")
    assert d["finished_at"] is None


# ---------------------------------------------------------------- import
def _bundle(**overrides):
    bundle = {
        "export_version": 1,
        "paper": {"title": f"{MARKER} import", "source": "url",
                  "abstract": "", "full_text": "text"},
        "claims": [{"id": 1, "dataset": "Iris", "method": "RF",
                    "metric": "accuracy", "reported_value": 0.9,
                    "unit": "fraction", "confirmed": True,
                    "artifacts": [{"kind": "code", "source": "GitHub",
                                   "title": "repo",
                                   "url": "https://example.org/repo"}]}],
        "artifacts": [],
    }
    bundle.update(overrides)
    return bundle


def _import(client, bundle=None, raw=None):
    if raw is not None:
        return client.post("/papers/import", content=raw,
                           headers={"Content-Type": "application/json"})
    return client.post("/papers/import", json=bundle)


def test_import_mixed_nested_and_top_level_artifacts(client):
    bundle = _bundle()
    bundle["claims"].append(
        {"id": 2, "dataset": "Iris", "method": "SVM",
         "metric": "accuracy", "reported_value": 0.8,
         "unit": "fraction", "confirmed": True})
    bundle["artifacts"] = [
        {"claim_id": 1, "kind": "code", "source": "GitHub",
         "title": "dup", "url": "https://example.org/dup"},
        {"claim_id": 2, "kind": "dataset", "source": "HF",
         "title": "data", "url": "https://example.org/data"}]
    r = _import(client, bundle)
    assert r.status_code == 201, r.text
    body = r.json()
    try:
        assert body["source"] == "url"
        assert body["imported_claims"] == 2
        # Claim 1 nested (1), claim 2 from top level (1); no double.
        assert body["imported_artifacts"] == 2
        exported = client.get(f"/papers/{body['id']}/export").json()
        counts = [len(c["artifacts"]) for c in exported["claims"]]
        assert counts == [1, 1]
    finally:
        delete_paper(client, body["id"])


@pytest.mark.parametrize("raw", [
    '{"export_version": 1, "paper": {"title": "x"}, "claims": '
    '[{"reported_value": NaN}]}',
    '{"export_version": 1, "paper": {"title": "x"}, "claims": '
    '[{"reported_value": Infinity}]}',
    '{"export_version": 1, "paper": {"title": "x"}, "claims": '
    '[{"reported_value": 1' + "0" * 100 + '}]}',
    '{"export_version": 1, "paper": {"title": "x"}, "claims": '
    '[{"reported_value": 1e999}]}',
])
def test_import_rejects_non_finite_and_huge_numbers(client, raw):
    assert _import(client, raw=raw).status_code == 422


def test_import_strict_shape_url_whitelist_and_depth(client):
    assert _import(client, _bundle(claims={"a": 1})).status_code == 422
    bundle = _bundle()
    del bundle["claims"]
    assert _import(client, bundle).status_code == 422
    assert _import(client, _bundle(claims=None)).status_code == 422
    assert _import(client, _bundle(artifacts={"a": 1})).status_code == 422
    bundle = _bundle()
    bundle["claims"][0]["artifacts"] = {"a": 1}
    assert _import(client, bundle).status_code == 422
    for bad_url in ("javascript:alert(1)", "file:///etc/passwd",
                    "data:text/html,x", "ftp://example.org/x",
                    "//example.org/x"):
        bundle = _bundle()
        bundle["claims"][0]["artifacts"][0]["url"] = bad_url
        assert _import(client, bundle).status_code == 422, bad_url
    # Deeply nested meta -> clean 422, not RecursionError/500.
    meta = current = {}
    for _ in range(80):
        current["a"] = {}
        current = current["a"]
    bundle = _bundle()
    bundle["claims"][0]["artifacts"][0]["meta"] = meta
    assert _import(client, bundle).status_code == 422
    # Implausible ratio value in a bundle.
    bundle = _bundle()
    bundle["claims"][0]["reported_value"] = 150
    assert _import(client, bundle).status_code == 422


# --------------------------------------------------------- ratio claims
def test_implausible_ratio_claim_create_and_patch(client):
    paper_id, claim_id = make_paper_claim(client)
    try:
        for value in (150, -0.1, 0):
            r = client.post(f"/papers/{paper_id}/claims", json={
                "dataset": "Iris", "method": "RF", "metric": "accuracy",
                "reported_value": value, "unit": "fraction"})
            assert r.status_code == 422, (value, r.text)
        # Percent magnitude is plausible and canonicalises.
        r = client.post(f"/papers/{paper_id}/claims", json={
            "dataset": "Iris", "method": "RF", "metric": "accuracy",
            "reported_value": 94.07, "unit": "percent"})
        assert r.status_code == 201, r.text
        assert r.json()["reported_value"] == pytest.approx(0.9407)
        # Non-ratio metrics keep raw magnitudes.
        r = client.post(f"/papers/{paper_id}/claims", json={
            "dataset": "Housing", "method": "RF", "metric": "rmse",
            "reported_value": 12.5, "unit": "raw"})
        assert r.status_code == 201, r.text
        # Patch to an implausible value is rejected, claim unchanged.
        r = client.patch(f"/claims/{claim_id}",
                         json={"reported_value": 150})
        assert r.status_code == 422, r.text
        paper = client.get(f"/papers/{paper_id}").json()
        claim = [c for c in paper["claims"] if c["id"] == claim_id][0]
        assert claim["reported_value"] == pytest.approx(0.9)
    finally:
        delete_paper(client, paper_id)


# ------------------------------------------------------------ ids/pages
def test_huge_path_and_body_ids_bounded(client):
    huge = "9" * 30
    assert client.get(f"/papers/{huge}").status_code == 422
    assert client.get(f"/runs/{huge}").status_code == 422
    assert client.get(f"/reports/{huge}").status_code == 422
    assert client.patch(f"/claims/{huge}",
                        json={"confirmed": True}).status_code == 422
    r = client.post("/runs", json={"claim_id": 10 ** 30})
    assert r.status_code == 422, r.text
    assert client.get("/runs?claim_id=" + huge).status_code == 422
    assert client.get("/papers?offset=" + huge).status_code == 422


def test_runs_list_pagination(client):
    paper_id, claim_id = make_paper_claim(client)
    try:
        ids = [insert_run(claim_id) for _ in range(3)]
        r = client.get(f"/runs?claim_id={claim_id}&limit=2&offset=0")
        assert r.status_code == 200, r.text
        assert r.headers["X-Total-Count"] == "3"
        page1 = [run["id"] for run in r.json()]
        assert page1 == sorted(ids, reverse=True)[:2]
        r = client.get(f"/runs?claim_id={claim_id}&limit=2&offset=2")
        assert r.headers["X-Total-Count"] == "3"
        assert [run["id"] for run in r.json()] == [min(ids)]
        assert client.get("/runs?limit=0").status_code == 422
        assert client.get("/runs?limit=201").status_code == 422
        assert client.get("/runs?offset=-1").status_code == 422
    finally:
        delete_paper(client, paper_id)


def test_seed_and_timeout_bounds():
    assert RunCreate(claim_id=1,
                     seeds=[-2 ** 31, 2 ** 31 - 1]).seeds == \
        [-2 ** 31, 2 ** 31 - 1]
    for kwargs in ({"seeds": [2 ** 31]}, {"seeds": [True]},
                   {"timeout_seconds": float("inf")},
                   {"timeout_seconds": float("nan")},
                   {"timeout_seconds": True}):
        with pytest.raises(ValidationError):
            RunCreate(claim_id=1, **kwargs)
    # Stored-config sanitisation is inf/overflow safe too.
    config = pipeline_svc._sanitise_config(
        {"seeds": [0, 2 ** 31, True], "timeout_seconds": float("inf"),
         "max_parallel_seeds": 9999}, [0])
    assert config["seeds"] == [0]
    assert config["timeout_seconds"] is None
    assert config["max_parallel_seeds"] == 16


def test_compose_hardening_present():
    import pathlib
    compose = (pathlib.Path(__file__).resolve().parents[2]
               / "docker-compose.yml").read_text()
    assert compose.count("restart: unless-stopped") == 3
    assert "healthcheck:" in compose
    assert "/health" in compose
    assert "rre-workspaces:/app/workspaces" in compose
    assert "RRE_QUEUE_MAX_DEPTH" in compose
    assert "REDIS_URL" in compose
    assert "condition: service_healthy" in compose
