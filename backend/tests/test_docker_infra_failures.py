"""Docker infrastructure failures must never become a verdict.

Live failure (NSL-KDD rerun): the experiment image tag hashed the
script, so each claim rebuilt the full pip environment; concurrent
claims thrashed each other and one build hit the timeout -- which
was inherited from the scaled per-seed timeout (1200s = exactly
20m00s) -- and the run was recorded Not Reproducible, blaming the
paper for a broken build.  Fixes pinned here:

- deps image tagged by requirements alone, shared across scripts,
  built once under a per-tag lock even for concurrent runs;
- pip cache mount in the deps Dockerfile, dropped with a
  classic-builder (DOCKER_BUILDKIT=0) fallback when the docker
  CLI has no buildx plugin (live Run #70: the CLI copied into the
  backend image ships without buildx, so forcing BuildKit failed
  every build instantly);
- build budget separate from the per-seed timeout;
- build timeout/failure, daemon down, base-image pull failure and
  every-seed docker-CLI death raise ExecutionInfraError, and the
  pipeline ends such runs ``failed`` with an empty verdict, the
  build log tail and retry guidance in the notes.
"""
import io
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from app.config import settings
from app.database import SessionLocal, init_db
from app.models import Claim, Paper
from app.services import llm as llm_svc
from app.services import pipeline as pipeline_svc
from app.services import runner as runner_svc
from app.services.environment import (build_environment,
                                      deps_dockerfile, dockerfile)
from app.services.pipeline import create_run_record, execute_run_record
from app.services.runner import ExecutionInfraError

DOCKERFILE = dockerfile()
REQUIREMENTS = "scikit-learn==1.5.0\nnumpy==2.0.0\n"


class _CapturingStdin(io.BytesIO):
    """BytesIO whose close() keeps the fed Dockerfile readable."""

    def close(self):
        pass


class FakeBuildProc:
    """docker build Popen stand-in."""

    def __init__(self, returncode=0, stdout=b"", stderr=b"",
                 hang=False, on_start=None):
        self.returncode = None if hang else returncode
        self._final = returncode
        self.stdout = io.BytesIO(stdout)
        self.stderr = io.BytesIO(stderr)
        self.stdin = _CapturingStdin()
        self.pid = 999999  # nonexistent: _kill falls back to kill()
        if on_start:
            on_start()

    def poll(self):
        return self.returncode

    def kill(self):
        self.returncode = -9


def _fake_docker(monkeypatch, built=None, build_proc=None,
                 inspect_error=None, buildx=True, captured=None):
    """Fake daemon: inspect consults *built*; build records tags.

    *buildx* answers the `docker buildx version` probe; *captured*,
    when given, collects (tag, env, proc) per build so tests can
    read the Dockerfile fed on stdin after the run.
    """
    built = set() if built is None else built
    builds = []
    # The probe result is cached per process; reset so each test's
    # fake answers it.
    monkeypatch.setattr(runner_svc, "_BUILDX_AVAILABLE", None)

    def fake_run(argv, **kwargs):
        if argv[1:3] == ["buildx", "version"]:
            if buildx:
                return SimpleNamespace(
                    returncode=0,
                    stdout="github.com/docker/buildx v0.17.1\n",
                    stderr="")
            return SimpleNamespace(
                returncode=1, stdout="",
                stderr="docker: 'buildx' is not a docker command.\n")
        if inspect_error is not None:
            raise inspect_error
        tag = argv[3]
        if tag in built:
            return SimpleNamespace(returncode=0, stdout="[]", stderr="")
        return SimpleNamespace(returncode=1, stdout="",
                               stderr="Error: No such image: " + tag)

    def fake_popen(argv, **kwargs):
        tag = argv[argv.index("-t") + 1]
        builds.append(tag)
        proc = build_proc() if callable(build_proc) else FakeBuildProc()
        if captured is not None:
            captured.append((tag, kwargs.get("env") or {}, proc))
        if proc.returncode == 0:
            built.add(tag)
        return proc

    monkeypatch.setattr(runner_svc.subprocess, "run", fake_run)
    monkeypatch.setattr(runner_svc.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(settings, "experiment_base_image", "")
    return built, builds


def _docker_run(tmp_path, script="print(1)\n", seeds=(0,), logs=None,
                timeout=60):
    return runner_svc._docker_run(
        str(tmp_path), list(seeds), timeout, False, "accuracy",
        None, None, logs if logs is not None else [],
        dockerfile=DOCKERFILE, requirements=REQUIREMENTS,
        script_source=script)


# ------------------------------------------------------------ image shape
def test_deps_dockerfile_has_pip_cache_mount_and_no_script():
    deps = deps_dockerfile()
    assert "--mount=type=cache,target=/root/.cache/pip" in deps
    assert "--no-cache-dir" not in deps
    assert "experiment.py" not in deps
    # Standalone record Dockerfile keeps deps + script.
    assert "COPY experiment.py ." in dockerfile()
    env = build_environment()
    assert env["deps_dockerfile"] == deps


def test_build_with_buildx_keeps_cache_mount(monkeypatch, tmp_path):
    captured = []
    _fake_docker(monkeypatch, buildx=True, captured=captured)
    monkeypatch.setattr(runner_svc, "_docker_seed",
                        lambda *a, **k: (0.9, "[seed] ok"))
    logs = []
    _docker_run(tmp_path, logs=logs)
    deps_tag, env, proc = captured[0]
    assert deps_tag.startswith("rre-deps-")
    assert env["DOCKER_BUILDKIT"] == "1"
    fed = proc.stdin.getvalue().decode()
    assert "--mount=type=cache,target=/root/.cache/pip" in fed
    assert "--no-cache-dir" not in fed
    assert not any("classic builder" in line for line in logs)


def test_build_without_buildx_uses_classic_builder(monkeypatch,
                                                    tmp_path):
    # Live Run #70: backend image's docker CLI has no buildx, so
    # DOCKER_BUILDKIT=1 + cache mount failed rc=1 instantly.
    captured = []
    _fake_docker(monkeypatch, buildx=False, captured=captured)
    monkeypatch.setattr(runner_svc, "_docker_seed",
                        lambda *a, **k: (0.9, "[seed] ok"))
    logs = []
    results, _s, failed = _docker_run(tmp_path, logs=logs)
    assert results == [{"seed": 0, "value": 0.9}] and failed is None
    assert len(captured) == 2  # deps + experiment, both classic
    for _tag, env, proc in captured:
        assert env["DOCKER_BUILDKIT"] == "0"
        assert "--mount" not in proc.stdin.getvalue().decode()
    deps_fed = captured[0][2].stdin.getvalue().decode()
    assert "pip install --no-cache-dir -r requirements.txt" in deps_fed
    assert any("buildx not available" in line for line in logs)


def test_buildx_probe_cached_once(monkeypatch, tmp_path):
    probes = []
    real_fake = _fake_docker(monkeypatch, buildx=False)
    fake_run = runner_svc.subprocess.run

    def counting_run(argv, **kwargs):
        if argv[1:3] == ["buildx", "version"]:
            probes.append(argv)
        return fake_run(argv, **kwargs)

    monkeypatch.setattr(runner_svc.subprocess, "run", counting_run)
    monkeypatch.setattr(runner_svc, "_docker_seed",
                        lambda *a, **k: (0.9, "[seed] ok"))
    _docker_run(tmp_path, "print(1)\n")   # deps + experiment builds
    _docker_run(tmp_path, "print(2)\n")   # another experiment build
    assert len(probes) == 1
    assert real_fake[1]  # builds happened


def test_buildx_broken_despite_probe_retries_classic(monkeypatch,
                                                      tmp_path):
    # Probe passes but the build itself reports buildx missing:
    # retry once classic instead of failing the run.
    attempts = []

    def build_proc():
        attempts.append(1)
        if len(attempts) == 1:
            return FakeBuildProc(
                1, stderr=b"ERROR: BuildKit is enabled but the "
                          b"buildx component is missing or broken.\n")
        return FakeBuildProc()

    captured = []
    _fake_docker(monkeypatch, buildx=True, build_proc=build_proc,
                 captured=captured)
    monkeypatch.setattr(runner_svc, "_docker_seed",
                        lambda *a, **k: (0.9, "[seed] ok"))
    logs = []
    results, _s, failed = _docker_run(tmp_path, logs=logs)
    assert results == [{"seed": 0, "value": 0.9}] and failed is None
    # deps BuildKit attempt, deps classic retry, experiment classic.
    assert [env["DOCKER_BUILDKIT"] for _t, env, _p in captured] == \
        ["1", "0", "0"]
    assert "--mount" not in captured[1][2].stdin.getvalue().decode()
    assert any("retrying with the classic builder" in line
               for line in logs)
    # The broken-plugin finding is cached for later builds.
    assert runner_svc._BUILDX_AVAILABLE is False


def test_strip_buildkit_syntax_variants():
    text = ("# syntax=docker/dockerfile:1\n"
            "FROM python:3.12-slim\n"
            "COPY --chown=1000:1000 --link requirements.txt .\n"
            "RUN --mount=type=cache,target=/root/.cache/pip "
            "--network=none pip install -r requirements.txt\n"
            "COPY --from=docker:27-cli /usr/local/bin/docker "
            "/usr/local/bin/docker\n")
    stripped = runner_svc._strip_buildkit_syntax(text)
    assert "# syntax=" not in stripped
    assert "--mount" not in stripped and "--network" not in stripped
    assert "--link" not in stripped
    # Classic-legal flags survive.
    assert "COPY --chown=1000:1000 requirements.txt ." in stripped
    assert "COPY --from=docker:27-cli" in stripped
    assert "pip install --no-cache-dir -r requirements.txt" in stripped


def test_deps_built_once_across_scripts(monkeypatch, tmp_path):
    built, builds = _fake_docker(monkeypatch)
    monkeypatch.setattr(runner_svc, "_docker_seed",
                        lambda *a, **k: (0.9, "[seed] ok"))
    results, _s, failed = _docker_run(tmp_path, "print(1)\n")
    assert results == [{"seed": 0, "value": 0.9}] and failed is None
    assert len(builds) == 2  # deps + experiment
    # A different script (another claim) reuses the deps image:
    # only its thin experiment layer builds.
    _docker_run(tmp_path, "print(2)\n")
    assert len(builds) == 3
    assert builds[0].startswith("rre-deps-")
    assert builds[1].startswith("rre-experiment-")
    assert builds[2].startswith("rre-experiment-")
    # Same script again: everything cached, no builds at all.
    _docker_run(tmp_path, "print(2)\n")
    assert len(builds) == 3


def test_concurrent_runs_build_deps_once(monkeypatch, tmp_path):
    built, builds = _fake_docker(
        monkeypatch,
        build_proc=lambda: FakeBuildProc(
            on_start=lambda: time.sleep(0.1)))
    monkeypatch.setattr(runner_svc, "_docker_seed",
                        lambda *a, **k: (0.9, "[seed] ok"))
    errors = []

    def run(script):
        try:
            _docker_run(tmp_path, script)
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(f"print({i})\n",))
               for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    deps_builds = [b for b in builds if b.startswith("rre-deps-")]
    assert len(deps_builds) == 1, builds


def test_prebuilt_base_image_reused_when_present(monkeypatch, tmp_path):
    built, builds = _fake_docker(monkeypatch, built={"rre-backend:latest"})
    monkeypatch.setattr(settings, "experiment_base_image",
                        "rre-backend:latest")
    monkeypatch.setattr(runner_svc, "_docker_seed",
                        lambda *a, **k: (0.9, "[seed] ok"))
    logs = []
    _docker_run(tmp_path, logs=logs)
    assert any("layering deps on prebuilt base" in line for line in logs)
    # Deps tag differs from the slim-based one (FROM is hashed).
    slim_tag = runner_svc.docker_deps_tag(
        runner_svc._derive_deps_dockerfile(DOCKERFILE), REQUIREMENTS)
    assert builds[0] != slim_tag


def test_prebuilt_base_image_absent_falls_back(monkeypatch, tmp_path):
    _built, builds = _fake_docker(monkeypatch)
    monkeypatch.setattr(settings, "experiment_base_image",
                        "rre-backend:latest")
    monkeypatch.setattr(runner_svc, "_docker_seed",
                        lambda *a, **k: (0.9, "[seed] ok"))
    logs = []
    _docker_run(tmp_path, logs=logs)
    assert any("not on this daemon" in line for line in logs)
    assert builds[0] == runner_svc.docker_deps_tag(
        runner_svc._derive_deps_dockerfile(DOCKERFILE), REQUIREMENTS)


# ------------------------------------------------------- infra failures
def test_build_timeout_is_infra_with_log_tail(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "docker_build_timeout_seconds", 1)
    _fake_docker(monkeypatch, build_proc=lambda: FakeBuildProc(
        hang=True, stderr=b"Downloading scikit-learn...\n"))
    logs = []
    with pytest.raises(ExecutionInfraError) as caught:
        # Seed timeout is huge (scaled heavy dataset); the build
        # budget must not inherit it.
        _docker_run(tmp_path, logs=logs, timeout=1200)
    exc = caught.value
    assert exc.stage == "building"
    assert "timed out after 1s" in str(exc)
    assert "RRE_DOCKER_BUILD_TIMEOUT_SECONDS" in str(exc)
    assert "Downloading scikit-learn" in str(exc)  # log tail
    assert "not a finding about the paper" in str(exc)


def test_build_pull_failure_is_infra_with_guidance(monkeypatch, tmp_path):
    _fake_docker(monkeypatch, build_proc=lambda: FakeBuildProc(
        1, stderr=b"failed to resolve reference "
                  b"docker.io/library/python:3.12-slim: i/o timeout\n"))
    with pytest.raises(ExecutionInfraError) as caught:
        _docker_run(tmp_path)
    assert "Base image pull failed" in str(caught.value)
    assert "docker pull python:3.12-slim" in str(caught.value)
    assert "i/o timeout" in str(caught.value)


def test_daemon_down_at_inspect_is_infra(monkeypatch, tmp_path):
    def fake_run(argv, **kwargs):
        return SimpleNamespace(
            returncode=1, stdout="",
            stderr="Cannot connect to the Docker daemon at "
                   "unix:///var/run/docker.sock. Is the docker "
                   "daemon running?")

    monkeypatch.setattr(runner_svc.subprocess, "run", fake_run)
    monkeypatch.setattr(settings, "experiment_base_image", "")
    with pytest.raises(ExecutionInfraError) as caught:
        _docker_run(tmp_path)
    assert "daemon unreachable" in str(caught.value).lower()
    assert "Docker is running" in str(caught.value)


def test_daemon_inspect_timeout_is_infra(monkeypatch, tmp_path):
    _fake_docker(monkeypatch, inspect_error=subprocess.TimeoutExpired(
        cmd="docker image inspect", timeout=60))
    with pytest.raises(ExecutionInfraError, match="did not answer"):
        _docker_run(tmp_path)


def test_all_seeds_dying_in_docker_cli_is_infra(monkeypatch, tmp_path):
    _fake_docker(monkeypatch, built=set())

    def dead_seed(*a, **k):
        raise ExecutionInfraError(
            "Docker could not run seed 0 (docker CLI rc=125): "
            "Cannot connect to the Docker daemon", stage="running")

    monkeypatch.setattr(runner_svc, "_docker_seed", dead_seed)
    with pytest.raises(ExecutionInfraError) as caught:
        _docker_run(tmp_path, seeds=(0, 1))
    assert caught.value.stage == "running"


def test_some_seeds_succeeding_is_not_infra(monkeypatch, tmp_path):
    _fake_docker(monkeypatch)

    def flaky(tag, seed, *a, **k):
        if seed == 0:
            raise ExecutionInfraError("daemon blip", stage="running")
        return 0.9, "[seed] ok"

    monkeypatch.setattr(runner_svc, "_docker_seed", flaky)
    results, _s, failed = _docker_run(tmp_path, seeds=(0, 1))
    assert results == [{"seed": 1, "value": 0.9}] and failed is None


def test_docker_seed_cli_rc125_is_infra(monkeypatch):
    monkeypatch.setattr(
        runner_svc.subprocess, "Popen",
        lambda *a, **k: FakeBuildProc(
            125, stderr=b"docker: Error response from daemon: "
                        b"Cannot connect to the Docker daemon\n"))
    with pytest.raises(ExecutionInfraError) as caught:
        runner_svc._docker_seed("rre-experiment-x", 0, 60, False,
                                "accuracy", None)
    assert caught.value.stage == "running"
    assert "rc=125" in str(caught.value)


# ------------------------------------------------------------- pipeline
def _make_docker_run():
    init_db()
    db = SessionLocal()
    try:
        paper = Paper(title="Docker infra failure test", source="text")
        db.add(paper)
        db.commit()
        claim_row = Claim(paper_id=paper.id, dataset="Iris",
                          method="Logistic Regression",
                          metric="accuracy", reported_value=0.97,
                          unit="fraction", conditions="",
                          confirmed=True)
        db.add(claim_row)
        db.commit()
        db.refresh(claim_row)
        run = create_run_record(db, claim_row, [0, 1],
                                mode="reimplement",
                                config={"use_docker": True})
        return run.id
    finally:
        db.close()


def _fetch_run(run_id):
    from app.models import Run
    db = SessionLocal()
    try:
        run = db.get(Run, run_id)
        return SimpleNamespace(
            status=run.status, verdict=run.verdict, notes=run.notes or "",
            progress=dict(run.progress or {}),
            results=list(run.results or []), logs=run.logs or "")
    finally:
        db.close()


def test_run_record_build_timeout_failed_no_verdict(monkeypatch,
                                                    tmp_path):
    # Full chain: daemon up at preflight, build hangs past its own
    # budget -> failed, empty verdict, tail + guidance in notes.
    monkeypatch.setattr(llm_svc, "llm_available", lambda: False)
    monkeypatch.setattr(pipeline_svc, "docker_available",
                        lambda: True)
    monkeypatch.setattr(settings, "docker_build_timeout_seconds", 1)
    _fake_docker(monkeypatch, build_proc=lambda: FakeBuildProc(
        hang=True, stderr=b"Downloading numpy...\n"))
    run_id = _make_docker_run()
    execute_run_record(run_id)
    run = _fetch_run(run_id)
    assert run.status == "failed", run.logs
    assert not run.verdict
    assert run.verdict != "Not Reproducible"
    assert "No verdict was issued" in run.notes
    assert "timed out" in run.notes
    assert "Downloading numpy" in run.notes  # build log tail
    assert "Re-run" in run.notes
    assert run.results == []
    stages = {s["key"]: s["status"] for s in run.progress["stages"]}
    assert stages["building"] == "failed"
    assert stages["running"] == "skipped"
    assert stages["verdict"] == "skipped"
