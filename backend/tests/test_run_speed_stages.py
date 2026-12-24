"""Run speed + stage visibility: template-first generation, experiment
cache, parallel seeds, Docker image reuse, preflight, progress payload.
"""
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app.database import SessionLocal, init_db
from app.models import Claim, Paper, Run
from app.services import llm as llm_svc
from app.services import pipeline as pipeline_svc
from app.services import reimplementation as reimpl_svc
from app.services import runner as runner_svc
from app.services.author_code import run_author_code
from app.services.pipeline import (create_run_record, execute_run_record)
from app.services.reimplementation import (clear_experiment_cache,
                                           generate_experiment)
from app.services.runner import (ExecutionInfraError, docker_deps_tag,
                                 docker_image_tag,
                                 run_experiment_detailed)

LLM_SCRIPT = (
    "import argparse, json\n"
    "p = argparse.ArgumentParser(); p.add_argument('--seed', type=int)\n"
    "a = p.parse_args()\n"
    "print(json.dumps({'seed': a.seed, 'metric': 'accuracy', 'value': 0.91}))\n")


def claim(dataset="Iris", method="Logistic Regression", metric="accuracy",
          value=0.97, conditions=""):
    return SimpleNamespace(dataset=dataset, method=method, metric=metric,
                           reported_value=value, unit="fraction",
                           conditions=conditions)


@pytest.fixture(autouse=True)
def _clear_cache():
    clear_experiment_cache()
    yield
    clear_experiment_cache()


def _mock_llm(monkeypatch, script=LLM_SCRIPT):
    calls = []

    def fake_chat(prompt, system="", timeout=90.0):
        calls.append(prompt)
        return script

    monkeypatch.setattr(llm_svc, "llm_available", lambda: True)
    monkeypatch.setattr(llm_svc, "chat", fake_chat)
    return calls


# --------------------------------------------------------- template-first
def test_template_first_skips_llm(monkeypatch):
    calls = _mock_llm(monkeypatch)
    script, assumptions = generate_experiment(claim(), "reimplement")
    assert calls == []  # LLM never consulted
    assert "load_iris" in script
    assert ("Template matched dataset+method; LLM code generation "
            "skipped for speed.") in assumptions


def test_template_first_with_dataset_path_skips_llm(monkeypatch, tmp_path):
    calls = _mock_llm(monkeypatch)
    csv = tmp_path / "data.csv"
    csv.write_text("a,label\n1,0\n2,1\n")
    _script, assumptions = generate_experiment(
        claim("Custom CSV", "Random Forest"), "auto",
        dataset_path=str(csv))
    assert calls == []
    assert any("skipped for speed" in a for a in assumptions)


def test_unknown_dataset_uses_llm(monkeypatch):
    calls = _mock_llm(monkeypatch)
    script, assumptions = generate_experiment(
        claim("Obscure Private Cohort XYZ", "Random Forest"), "reimplement")
    assert len(calls) == 1
    assert "0.91" in script
    assert any("LLM" in a for a in assumptions)


def test_unmatched_method_prefers_llm(monkeypatch):
    calls = _mock_llm(monkeypatch)
    _script, _assumptions = generate_experiment(
        claim("Iris", "Quantum Kernel Machine"), "reimplement")
    assert len(calls) == 1


def test_unmatched_method_without_llm_uses_baseline_template(monkeypatch):
    monkeypatch.setattr(llm_svc, "llm_available", lambda: False)
    script, assumptions = generate_experiment(
        claim("Iris", "Quantum Kernel Machine"), "reimplement")
    assert "RandomForestClassifier" in script
    assert any("approximated" in a for a in assumptions)


def test_kind_llm_forces_llm_even_when_template_matches(monkeypatch):
    calls = _mock_llm(monkeypatch)
    generate_experiment(claim(), "llm")
    assert len(calls) == 1


def test_registry_dataset_without_loader_falls_through_to_llm(monkeypatch):
    calls = _mock_llm(monkeypatch)
    _script, assumptions = generate_experiment(
        claim("ImageNet", "Random Forest"), "reimplement")
    assert len(calls) == 1
    assert any("Template could not generate" in a for a in assumptions)


# ------------------------------------------------------------------- cache
def test_experiment_cache_hit_skips_regeneration(monkeypatch):
    _mock_llm(monkeypatch)
    script1, assumptions1 = generate_experiment(claim(), "reimplement")

    def boom(*args, **kwargs):
        raise AssertionError("regenerated despite cache")

    monkeypatch.setattr(reimpl_svc, "generate_template_experiment", boom)
    script2, assumptions2 = generate_experiment(claim(), "reimplement")
    assert script2 == script1
    assert assumptions2 == assumptions1
    assumptions2.append("mutated by caller")
    _script3, assumptions3 = generate_experiment(claim(), "reimplement")
    assert "mutated by caller" not in assumptions3  # copies handed out


def test_llm_experiment_cached(monkeypatch):
    calls = _mock_llm(monkeypatch)
    generate_experiment(claim("Obscure Private Cohort XYZ"), "reimplement")
    generate_experiment(claim("Obscure Private Cohort XYZ"), "reimplement")
    assert len(calls) == 1


# ----------------------------------------------------------- parallel seeds
SLEEP_SCRIPT = (
    "import argparse, json, time\n"
    "p = argparse.ArgumentParser(); p.add_argument('--seed', type=int)\n"
    "a = p.parse_args()\n"
    "open('out.txt', 'w').write(str(a.seed))\n"
    "time.sleep(0.3)\n"
    "value = 0.9 + int(open('out.txt').read()) / 100.0\n"
    "print(json.dumps({'seed': a.seed, 'metric': 'accuracy',"
    " 'value': value}))\n")


def test_parallel_seeds_fast_ordered_and_isolated():
    snapshots, log_lines = [], []

    def on_progress(done, seed, stage, seed_statuses=None, log_line=None):
        snapshots.append((done, seed, stage,
                          [dict(s) for s in seed_statuses or []]))
        if log_line:
            log_lines.append(log_line)

    start = time.perf_counter()
    detailed = run_experiment_detailed(
        SLEEP_SCRIPT, [2, 0, 1], timeout=60, metric="accuracy",
        on_progress=on_progress)
    elapsed = time.perf_counter() - start
    # Sequential floor is 0.9s of sleep alone; parallel (bound 3) ~0.4s.
    assert elapsed < 0.8, elapsed
    # Input order preserved; per-seed cwd isolation (out.txt race would
    # corrupt values if seeds shared a working directory).
    assert detailed["results"] == [{"seed": 2, "value": 0.92},
                                    {"seed": 0, "value": 0.9},
                                    {"seed": 1, "value": 0.91}]
    assert [s["status"] for s in detailed["seed_statuses"]] == ["done"] * 3
    assert snapshots[0][2] == "building environment"
    assert any(s["status"] == "running"
               for _d, _seed, _stage, statuses in snapshots
               for s in statuses)
    assert snapshots[-1][0] == 3
    assert sum("[seed " in line for line in log_lines) == 3
    # Logs grouped in seed input order.
    assert detailed["logs"].index("[seed 2]") < \
        detailed["logs"].index("[seed 0]") < \
        detailed["logs"].index("[seed 1]")


def test_parallel_author_code_seeds(tmp_path, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "allow_local_repos", True)
    repo = tmp_path / "author-repo"
    repo.mkdir()
    (repo / "train.py").write_text(
        "import argparse, json, time\n"
        "p = argparse.ArgumentParser(); p.add_argument('--seed', type=int)\n"
        "a = p.parse_args()\n"
        "open('checkpoint.txt', 'w').write(str(a.seed))\n"
        "time.sleep(0.3)\n"
        "value = 0.9 + int(open('checkpoint.txt').read()) / 100.0\n"
        "print(json.dumps({'seed': a.seed, 'metric': 'accuracy',"
        " 'value': value}))\n")
    workdir = tmp_path / "work"
    start = time.perf_counter()
    detailed = run_author_code(str(repo), [0, 1, 2], str(workdir),
                               timeout=60, metric="accuracy")
    elapsed = time.perf_counter() - start
    assert elapsed < 0.9, elapsed
    assert [r["value"] for r in detailed["results"]] == [0.9, 0.91, 0.92]
    # Per-seed copies cleaned up; cloned repo untouched by seed writes.
    assert not list(workdir.glob("author-seed-*"))
    assert not (workdir / "author-repo" / "checkpoint.txt").exists()


# ------------------------------------------------------------------- docker
def test_docker_deps_tag_ignores_script():
    # The deps image is shared across claims: same requirements ->
    # same tag whatever the script; the per-script tag still
    # distinguishes experiments layered on it.
    deps = docker_deps_tag("FROM python:3.12-slim\n", "scikit-learn\n")
    assert deps == docker_deps_tag("FROM python:3.12-slim\n",
                                   "scikit-learn\n")
    assert re.fullmatch(r"rre-deps-[0-9a-f]{16}", deps)
    assert deps != docker_deps_tag("FROM python:3.12-slim\n", "numpy\n")
    tag = docker_image_tag(deps, "print(1)\n")
    assert tag == docker_image_tag(deps, "print(1)\n")
    assert re.fullmatch(r"rre-experiment-[0-9a-f]{16}", tag)
    assert tag != docker_image_tag(deps, "print(2)\n")


class _FakeBuildProc:
    """docker build Popen stand-in (finished, captured output)."""

    def __init__(self, returncode=0, stdout=b"", stderr=b""):
        import io
        self.returncode = returncode
        self.stdout = io.BytesIO(stdout)
        self.stderr = io.BytesIO(stderr)
        self.stdin = io.BytesIO()
        self.pid = 999999

    def poll(self):
        return self.returncode

    def kill(self):
        pass


def test_docker_cached_images_skip_build(monkeypatch, tmp_path):
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(runner_svc.subprocess, "run", fake_run)
    monkeypatch.setattr(
        runner_svc.subprocess, "Popen",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("build must be skipped when cached")))
    logs, events = [], []
    results, _statuses, failed = runner_svc._docker_run(
        str(tmp_path), [], 60, False, "accuracy",
        lambda done, seed, stage, seed_statuses=None, log_line=None:
            events.append((stage, log_line)),
        None, logs, dockerfile="FROM python:3.12-slim\n",
        requirements="scikit-learn\n", script_source="print(1)\n")
    assert results == [] and failed is None
    # deps image + experiment image, both inspect-only.
    assert [c[:3] for c in calls] == [["docker", "image", "inspect"]] * 2
    assert sum("reusing cached" in line for line in logs) == 2
    assert events[0][0] == "building environment"


def test_docker_build_failure_is_infra_error(monkeypatch, tmp_path):
    def fake_run(argv, **kwargs):
        return SimpleNamespace(returncode=1, stdout="",
                               stderr="Error: No such image")

    monkeypatch.setattr(runner_svc.subprocess, "run", fake_run)
    monkeypatch.setattr(
        runner_svc.subprocess, "Popen",
        lambda *a, **k: _FakeBuildProc(1, stderr=b"pip exploded\n"))
    logs = []
    with pytest.raises(ExecutionInfraError) as caught:
        runner_svc._docker_run(
            str(tmp_path), [0], 60, False, "accuracy", None, None, logs,
            dockerfile="FROM python:3.12-slim\n", requirements="",
            script_source="print(1)\n")
    assert caught.value.stage == "building"
    assert "pip exploded" in str(caught.value)  # build log tail
    assert any("build log tail" in line for line in logs)


# ------------------------------------------------------- stage visibility
def _make_run(seeds, mode="reimplement", config=None,
              dataset="Iris", method="Logistic Regression"):
    init_db()
    db = SessionLocal()
    try:
        paper = Paper(title="Stage visibility test", source="text")
        db.add(paper)
        db.commit()
        claim_row = Claim(paper_id=paper.id, dataset=dataset, method=method,
                          metric="accuracy", reported_value=0.97,
                          unit="fraction", conditions="", confirmed=True)
        db.add(claim_row)
        db.commit()
        db.refresh(claim_row)
        run = create_run_record(db, claim_row, seeds, mode=mode,
                                config=config)
        return run.id, dict(run.progress)
    finally:
        db.close()


def _fetch_run(run_id):
    db = SessionLocal()
    try:
        run = db.get(Run, run_id)
        return SimpleNamespace(
            status=run.status, verdict=run.verdict, notes=run.notes,
            progress=dict(run.progress or {}), results=list(run.results or []),
            logs=run.logs or "", assumptions=list(run.assumptions or []))
    finally:
        db.close()


def test_stage_payload_shape_end_to_end(monkeypatch):
    monkeypatch.setattr(llm_svc, "llm_available", lambda: False)
    run_id, queued = _make_run([0, 1, 2])
    # Queued payload at creation.
    assert queued["stage"] == "queued"
    assert queued["stage_label"] == "Queued"
    assert queued["percent"] == 2
    assert queued["completed_seeds"] == 0 and queued["total_seeds"] == 3
    assert queued["current_seed"] is None
    assert [s["key"] for s in queued["stages"]] == [
        "queued", "hunting", "generating", "building", "running", "verdict"]
    assert [s["label"] for s in queued["stages"]] == [
        "Queued", "Hunting artifacts", "Generating experiment",
        "Building environment", "Running seeds", "Verdict"]
    assert queued["stages"][0]["status"] == "active"
    assert all(s["status"] == "pending" for s in queued["stages"][1:])
    assert queued["seed_statuses"] == [
        {"seed": s, "status": "pending", "value": None} for s in (0, 1, 2)]
    datetime.fromisoformat(queued["last_activity_at"])
    datetime.fromisoformat(queued["stage_started_at"])

    execute_run_record(run_id)
    run = _fetch_run(run_id)
    assert run.status == "completed", run.logs
    progress = run.progress
    assert set(progress) == {
        "stage", "stage_label", "percent", "completed_seeds",
        "total_seeds", "current_seed", "last_activity_at",
        "stage_started_at", "stages", "seed_statuses"}
    assert progress["stage"] == "verdict"
    assert progress["stage_label"] == "Verdict"
    assert progress["percent"] == 100
    assert progress["completed_seeds"] == 3
    assert progress["current_seed"] is None
    assert [s["status"] for s in progress["stages"]] == ["done"] * 6
    for stage in progress["stages"]:
        assert set(stage) == {"key", "label", "status", "started_at",
                              "finished_at"}
        assert datetime.fromisoformat(stage["started_at"]) <= \
            datetime.fromisoformat(stage["finished_at"])
    assert [s["status"] for s in progress["seed_statuses"]] == ["done"] * 3
    assert [s["value"] for s in progress["seed_statuses"]] == \
        [r["value"] for r in run.results]
    assert [r["seed"] for r in run.results] == [0, 1, 2]
    # Incremental stage/seed logs, each seed chunk exactly once.
    for label in ("Hunting artifacts", "Generating experiment",
                  "Building environment", "Running seeds", "Verdict"):
        assert f"[stage] {label}" in run.logs
    assert run.logs.count("[seed 0]") == 1
    assert "[pipeline] preflight checks passed" in run.logs


def test_stage_percent_weights():
    run_id, _queued = _make_run([0, 1])
    db = SessionLocal()
    try:
        run = db.get(Run, run_id)
        tracker = pipeline_svc._StageTracker(db, run, [0, 1])
        percents = []
        for key in ("hunting", "generating", "building"):
            tracker.transition(key)
            percents.append(run.progress["percent"])
        assert percents == [10, 25, 40]
        tracker.on_progress(
            1, 0, "running",
            seed_statuses=[{"seed": 0, "status": "done", "value": 0.9},
                           {"seed": 1, "status": "running", "value": None}])
        # Running scales 40 -> 95 by seeds finished: 1/2 -> 68.
        assert run.progress["percent"] == 68
        assert run.progress["stage"] == "running"
        assert run.progress["current_seed"] == 1
        assert run.results == [{"seed": 0, "value": 0.9}]  # live results
        tracker.finish("completed")
        assert run.progress["percent"] == 100
        assert run.progress["stage"] == "verdict"
    finally:
        db.close()


def test_preflight_unknown_dataset_fails_fast(monkeypatch):
    monkeypatch.setattr(llm_svc, "llm_available", lambda: False)
    run_id, _queued = _make_run([0], dataset="Secret Hospital XYZ",
                                method="CNN")
    execute_run_record(run_id)
    run = _fetch_run(run_id)
    assert run.status == "not_reproducible"
    assert "Secret Hospital XYZ" in run.notes
    assert run.progress["percent"] == 100
    statuses = {s["key"]: s["status"] for s in run.progress["stages"]}
    assert statuses["queued"] == "failed"
    assert statuses["hunting"] == "skipped"
    assert "[stage] Hunting artifacts" not in run.logs


def test_preflight_author_without_repo_fails_fast():
    run_id, _queued = _make_run([0], mode="author")
    execute_run_record(run_id)
    run = _fetch_run(run_id)
    assert run.status == "not_reproducible"
    assert "Author mode needs a repository" in run.notes
    assert run.progress["percent"] == 100


def test_heartbeat_refreshes_last_activity(monkeypatch):
    monkeypatch.setattr(pipeline_svc, "_HEARTBEAT_SECONDS", 0.05)
    run_id, _queued = _make_run([0])
    db = SessionLocal()
    try:
        run = db.get(Run, run_id)
        run.status = "running"
        stale = (datetime.now(timezone.utc)
                 - timedelta(seconds=60)).isoformat()
        progress = dict(run.progress)
        progress["last_activity_at"] = stale
        run.progress = progress
        db.commit()
        tracker = pipeline_svc._StageTracker(db, run, [0])
    finally:
        db.close()
    stop = threading.Event()
    thread = threading.Thread(
        target=pipeline_svc._heartbeat_loop, args=(tracker, run_id, stop),
        daemon=True)
    thread.start()
    try:
        deadline = time.time() + 5
        refreshed = stale
        while time.time() < deadline:
            refreshed = _fetch_run(run_id).progress["last_activity_at"]
            if refreshed != stale:
                break
            time.sleep(0.05)
        assert refreshed != stale
        age = (datetime.now(timezone.utc)
               - datetime.fromisoformat(refreshed)).total_seconds()
        assert age < 5
    finally:
        stop.set()
        thread.join(timeout=2)
    assert not thread.is_alive()
