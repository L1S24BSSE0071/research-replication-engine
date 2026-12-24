"""Backend hardening: auth/CSRF, SSRF, repo policy, Docker seed kill,
startup recovery, bounds, SQLite pragmas, URL redaction, DB retry."""
import json
import os
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, OperationalError

from app import main as main_mod
from app.config import settings
from app.database import (SessionLocal, engine, init_db,
                          recover_interrupted_runs)
from app.main import app
from app.models import Artifact, Claim, Paper, Run
from app.schemas import ClaimCreate, RunCreate
from app.serializers import artifact_dict, run_dict
from app.services import author_code, datasets, ingestion, runner
from app.services.pipeline import create_run_record, store_hunt_results
from app.services.redaction import redact_url
from app.services.report import build_report
from app.services.runner import parse_metric_output
from app.services.verdict import judge

MARKER = "ZqxHardening"
PUBLIC_IP = "93.184.216.34"


@pytest.fixture(scope="module", autouse=True)
def _tables_exist():
    # Direct SessionLocal tests must not depend on another test file
    # having created the schema first.
    init_db()


def raw_client():
    """Client without the shared X-Requested-With header."""
    return TestClient(app)


def make_claim(db, title=f"{MARKER} paper"):
    paper = Paper(title=title, source="text", full_text="accuracy 0.9")
    db.add(paper)
    db.commit()
    claim = Claim(paper_id=paper.id, dataset="Iris", method="LR",
                  metric="accuracy", reported_value=0.9, unit="fraction",
                  confirmed=True)
    db.add(claim)
    db.commit()
    db.refresh(claim)
    return paper, claim


# --------------------------------------------------------------- auth/CSRF
def test_csrf_mutating_requires_requested_with_or_api_key(monkeypatch):
    monkeypatch.setattr(settings, "api_key", "")
    client = raw_client()
    body = {"title": f"{MARKER} csrf", "text": "accuracy of 0.9 on Iris"}
    assert client.post("/papers", json=body).status_code == 403
    assert client.delete("/papers/999999").status_code == 403
    assert client.patch("/papers/999999",
                        json={"title": "x"}).status_code == 403
    ok = client.post("/papers", json=body,
                     headers={"X-Requested-With": "anything"})
    assert ok.status_code == 201, ok.text
    # Reads are not CSRF-guarded.
    assert client.get("/papers").status_code == 200


def test_api_key_required_for_all_but_health_and_root(monkeypatch):
    monkeypatch.setattr(settings, "api_key", "hardening-key")
    client = raw_client()
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200
    for path in ("/papers", "/runs", "/settings/status", "/docs",
                 "/openapi.json"):
        assert client.get(path).status_code == 401, path
        assert client.get(
            path, headers={"X-API-Key": "hardening-key"}
        ).status_code == 200, path
    # Wrong key + CSRF header is still 401; valid key alone (no
    # X-Requested-With) satisfies the CSRF guard for mutations.
    body = {"title": f"{MARKER} auth", "text": "accuracy of 0.9 on Iris"}
    assert client.post("/papers", json=body, headers={
        "X-API-Key": "wrong", "X-Requested-With": "x"}).status_code == 401
    assert client.post("/papers", json=body, headers={
        "X-API-Key": "hardening-key"}).status_code == 201


def test_api_key_compared_in_constant_time(monkeypatch):
    monkeypatch.setattr(settings, "api_key", "hardening-key")
    calls = []
    real = main_mod.hmac.compare_digest

    def recording(a, b):
        calls.append((a, b))
        return real(a, b)

    monkeypatch.setattr(main_mod.hmac, "compare_digest", recording)
    raw_client().get("/papers", headers={"X-API-Key": "hardening-key"})
    assert calls == [(b"hardening-key", b"hardening-key")]


# ------------------------------------------------------------------- SSRF
class FakeNet:
    def __init__(self, routes, dns=None):
        self.routes = routes
        self.dns = dns or {}
        self.requests = []

    def resolver(self, hostname, port):
        return self.dns.get(hostname, [PUBLIC_IP])

    def handler(self, request):
        self.requests.append(request)
        route = self.routes.get(request.url.path)
        if route is None:
            return httpx.Response(404, content=b"not here")
        return route(request) if callable(route) else route


@pytest.fixture
def fake_net(monkeypatch):
    def install(routes, dns=None):
        net = FakeNet(routes, dns)
        monkeypatch.setattr(ingestion, "resolve_hostname", net.resolver)
        monkeypatch.setattr(
            ingestion, "_default_transport",
            lambda: httpx.MockTransport(net.handler))
        return net
    return install


def test_dataset_url_ssrf_blocks(fake_net, tmp_path):
    net = fake_net({"/data.csv": httpx.Response(200, content=b"a,b\n1,2\n")},
                   dns={"evil.example.test": ["127.0.0.1"]})
    with pytest.raises(ValueError):
        datasets.download_url_dataset(
            "https://evil.example.test/data.csv", str(tmp_path))
    assert net.requests == []
    with pytest.raises(ValueError):
        datasets.download_url_dataset(
            "http://169.254.169.254/latest/meta-data/", str(tmp_path))
    with pytest.raises(ValueError):  # embedded credentials refused
        datasets.download_url_dataset(
            "https://user:pass@data.example.test/data.csv", str(tmp_path))
    with pytest.raises(ValueError):  # non-http scheme refused
        datasets.download_url_dataset(
            "file:///etc/passwd", str(tmp_path))


def test_dataset_url_redirect_to_private_blocked(fake_net, tmp_path):
    net = fake_net(
        {"/start.csv": httpx.Response(
            302, headers={"location": "https://internal.example.test/x.csv"})},
        dns={"internal.example.test": ["10.0.0.5"]})
    with pytest.raises(ValueError):
        datasets.download_url_dataset(
            "https://data.example.test/start.csv", str(tmp_path))
    assert len(net.requests) == 1  # redirect hop never fetched


def test_dataset_url_success_size_cap_and_redaction(fake_net, tmp_path,
                                                     monkeypatch):
    fake_net({"/data.csv": httpx.Response(200, content=b"a,b\n1,2\n")})
    info = datasets.download_url_dataset(
        "https://data.example.test/data.csv?token=sekrit&v=2",
        str(tmp_path))
    assert (tmp_path / "data.csv").read_bytes() == b"a,b\n1,2\n"
    assert info["url"] == "https://data.example.test/data.csv?v=2"
    monkeypatch.setattr(settings, "max_dataset_mb", 0.000001)
    with pytest.raises(ValueError, match="size cap"):
        datasets.download_url_dataset(
            "https://data.example.test/data.csv", str(tmp_path))


@pytest.mark.parametrize("bad", [
    "../etc/passwd", "org/name/extra", "org//name", "-org/name",
    "org/name?x=1", "org/na me", "https://evil.test/x", "", "org/..",
    "org/name.", ".hidden/name",
])
def test_hf_dataset_id_validation(bad):
    with pytest.raises(ValueError):
        datasets.validate_hf_dataset_id(bad)


def test_hf_download_validated_and_token_not_forwarded(fake_net, tmp_path,
                                                       monkeypatch):
    monkeypatch.setattr(settings, "hf_token", "hf-test-token")
    api = {"siblings": [{"rfilename": "../evil.csv"},
                        {"rfilename": "data/train.csv"}]}
    net = fake_net({
        "/api/datasets/org/name": httpx.Response(200, json=api),
        "/datasets/org/name/resolve/main/data/train.csv": httpx.Response(
            302, headers={"location": "https://cdn.example.test/file.csv"}),
        "/file.csv": httpx.Response(200, content=b"x,y\n3,4\n"),
    })
    info = datasets.download_hf_dataset("org/name", str(tmp_path))
    assert info["hf_file"] == "data/train.csv"
    assert open(info["path"], "rb").read() == b"x,y\n3,4\n"
    auth = [r.headers.get("authorization") for r in net.requests]
    # Token on the two huggingface.co first hops, never to the CDN.
    assert auth == ["Bearer hf-test-token", "Bearer hf-test-token", None]


# -------------------------------------------------------------- repo policy
def test_repo_source_policy(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "allow_local_repos", False)
    monkeypatch.setattr(ingestion, "resolve_hostname",
                        lambda host, port: [PUBLIC_IP])
    assert author_code.validate_repo_source(
        "https://github.com/org/repo.git") == "https"
    for blocked in ("http://github.com/org/repo.git",
                    "git@github.com:org/repo.git",
                    "ssh://git@github.com/org/repo.git",
                    "git://github.com/org/repo.git",
                    "file:///etc/passwd",
                    str(tmp_path),
                    "--upload-pack=touch /tmp/pwned"):
        with pytest.raises(ValueError):
            author_code.validate_repo_source(blocked)
    monkeypatch.setattr(ingestion, "resolve_hostname",
                        lambda host, port: ["192.168.1.10"])
    with pytest.raises(ValueError):  # https to a private host: SSRF
        author_code.validate_repo_source("https://internal.test/repo.git")
    with pytest.raises(ValueError):
        author_code.validate_repo_source("https://127.0.0.1/repo.git")

    monkeypatch.setattr(settings, "allow_local_repos", True)
    assert author_code.validate_repo_source(
        "git@github.com:org/repo.git") == "ssh"
    assert author_code.validate_repo_source(str(tmp_path)) == "local"
    with pytest.raises(ValueError):  # ext:: never, even when opted in
        author_code.validate_repo_source("ext::sh -c id")


def test_clone_repo_https_pinned_and_redacted(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "allow_local_repos", False)
    monkeypatch.setattr(ingestion, "resolve_hostname",
                        lambda host, port: [PUBLIC_IP])
    calls = {}

    def fake_run(argv, **kwargs):
        calls["argv"], calls["kwargs"] = argv, kwargs
        os.makedirs(argv[-1])
        with open(os.path.join(argv[-1], "train.py"), "w") as fh:
            fh.write("print(1)\n")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(author_code.subprocess, "run", fake_run)
    info = author_code.clone_repo(
        "https://oauth2:sekrit@github.com/org/repo.git?token=sekrit",
        str(tmp_path / "dest"))
    assert "protocol.allow=never" in calls["argv"]
    assert "protocol.https.allow=always" in calls["argv"]
    assert "--" in calls["argv"]
    assert calls["kwargs"]["env"]["GIT_TERMINAL_PROMPT"] == "0"
    assert info["source"] == "https://github.com/org/repo.git"


def test_local_copy_skips_symlinks_and_caps_during_copy(monkeypatch,
                                                        tmp_path):
    monkeypatch.setattr(settings, "allow_local_repos", True)
    src = tmp_path / "src"
    src.mkdir()
    (src / "train.py").write_text("print(1)\n")
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n")
    os.symlink(outside, src / "leaked.txt")
    os.symlink(tmp_path, src / "leaked-dir")
    dest = tmp_path / "dest"
    author_code.clone_repo(str(src), str(dest))
    assert (dest / "train.py").exists()
    assert not (dest / "leaked.txt").exists()
    assert not (dest / "leaked-dir").exists()

    (src / "big.bin").write_bytes(b"x" * 4096)
    monkeypatch.setattr(settings, "max_repo_mb", 0.000001)
    with pytest.raises(ValueError, match="size cap"):
        author_code.clone_repo(str(src), str(tmp_path / "dest2"))
    assert not (tmp_path / "dest2").exists()  # partial copy removed


def test_entrypoint_override_confined(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "train.py").write_text("import argparse\n")
    outside = tmp_path / "outside.py"
    outside.write_text("print('pwned')\n")
    os.symlink(outside, repo / "link.py")
    os.symlink(tmp_path, repo / "linkdir")

    entry, _ = author_code.detect_entrypoint(str(repo), "scripts/train.py")
    assert entry == os.path.join("scripts", "train.py")
    for bad in ("../outside.py", str(outside), "link.py",
                "linkdir/outside.py", "scripts/../../outside.py",
                "missing.py"):
        with pytest.raises(ValueError):
            author_code.detect_entrypoint(str(repo), bad)


# ------------------------------------------------------------------- docker
def test_docker_seed_hardening_and_kill(monkeypatch):
    recorded = {}

    class FakeProc:
        pid = 424242
        returncode = -9

        def __init__(self, argv, **kwargs):
            recorded["argv"], recorded["kwargs"] = argv, kwargs
            self.calls = 0

        def communicate(self, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise runner.subprocess.TimeoutExpired("docker", timeout)
            return "out", "err"

        def kill(self):
            recorded["proc_killed"] = True

    monkeypatch.setattr(runner.subprocess, "Popen", FakeProc)
    kills = []
    monkeypatch.setattr(
        runner.subprocess, "run",
        lambda argv, **kw: kills.append(argv) or SimpleNamespace(
            returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(runner, "_kill",
                        lambda proc: recorded.setdefault("group_kill", True))
    value, log = runner._docker_seed(
        "rre-experiment-x", 3, 60, False, "accuracy",
        should_cancel=lambda: True)
    argv = recorded["argv"]
    assert argv[:3] == ["docker", "run", "--rm"]
    assert "--cap-drop" in argv and argv[argv.index("--cap-drop") + 1] == "ALL"
    assert "no-new-privileges:true" in argv
    assert "--pids-limit" in argv
    name = argv[argv.index("--name") + 1]
    assert name.startswith("rre-seed-") and name.endswith("-3")
    if os.name == "posix":
        assert recorded["kwargs"]["start_new_session"] is True
    # Cancel stops the named container, then the CLI's process group.
    assert kills == [["docker", "kill", name]]
    assert recorded["group_kill"] is True
    assert value is None and "cancelled" in log


def test_kill_never_signals_own_process_group(monkeypatch):
    signalled = []
    monkeypatch.setattr(runner.os, "killpg",
                        lambda pgid, sig: signalled.append(pgid))
    proc = SimpleNamespace(pid=os.getpid(), kill=lambda: signalled.append("kill"))
    runner._kill(proc)
    assert signalled == ["kill"]  # fell back to proc.kill(), no killpg


# ---------------------------------------------------------- startup recovery
def test_recover_interrupted_runs():
    db = SessionLocal()
    try:
        paper, claim = make_claim(db, f"{MARKER} recovery")
        runs = {}
        for status in ("queued", "running", "completed"):
            _p, status_claim = make_claim(db, f"{MARKER} recovery {status}")
            run = Run(claim_id=status_claim.id, status=status, mode="auto",
                      config={"seeds": [0]}, progress={"percent": 10})
            db.add(run)
            db.commit()
            db.refresh(run)
            runs[status] = run.id
        recovered = recover_interrupted_runs(db)
        assert recovered >= 2
        db.expire_all()
        for status in ("queued", "running"):
            run = db.get(Run, runs[status])
            assert run.status == "failed"
            assert "restart" in run.notes
            assert run.finished_at is not None
        assert db.get(Run, runs["completed"]).status == "completed"
        db.delete(db.get(Paper, paper.id))
        db.commit()
    finally:
        db.close()


# ------------------------------------------------------------------- bounds
def test_schema_bounds_and_seed_dedupe():
    assert RunCreate(claim_id=1, seeds=[2, 0, 2, 0, 5]).seeds == [2, 0, 5]
    with pytest.raises(ValidationError):
        RunCreate(claim_id=1, seeds=list(range(21)))
    with pytest.raises(ValidationError):
        RunCreate(claim_id=1, timeout_seconds=3601)
    with pytest.raises(ValidationError):
        RunCreate(claim_id=1, timeout_seconds=0)
    with pytest.raises(ValidationError):
        RunCreate(claim_id=1, repo_url="https://x.test/" + "a" * 3000)
    with pytest.raises(ValidationError):
        ClaimCreate(reported_value=float("nan"))
    with pytest.raises(ValidationError):
        ClaimCreate(reported_value=float("inf"))
    with pytest.raises(ValidationError):
        ClaimCreate(reported_value=0.9, dataset="x" * 257)
    with pytest.raises(ValidationError):
        ClaimCreate(reported_value=0.9, conditions="x" * 5001)


def test_api_rejects_non_finite_claim_value(client):
    paper = client.post("/papers", json={
        "title": f"{MARKER} finite", "text": "accuracy of 0.9 on Iris"})
    paper_id = paper.json()["id"]
    for raw in ('{"reported_value": NaN}', '{"reported_value": Infinity}'):
        r = client.post(f"/papers/{paper_id}/claims", content=raw,
                        headers={"Content-Type": "application/json"})
        assert r.status_code == 422, r.text


def test_stored_config_bounds_and_dedupe():
    db = SessionLocal()
    try:
        paper, claim = make_claim(db, f"{MARKER} bounds")
        run = create_run_record(
            db, claim, [1, 1, 2, 2, 3], mode="auto",
            config={"seeds": [1, 1, 2], "timeout_seconds": 99999})
        assert run.config["seeds"] == [1, 2]
        assert run.config["timeout_seconds"] == 3600
        assert run.progress["total_seeds"] == 2
        db.delete(db.get(Paper, paper.id))
        db.commit()
    finally:
        db.close()


def test_metric_parser_non_ratio_and_finite():
    assert parse_metric_output("RMSE: 12.5", "rmse") == 12.5
    assert parse_metric_output("MAE = 3.25", "mae") == 3.25
    assert parse_metric_output("mse: 150.0", "mse") == 150.0
    assert parse_metric_output("rmse: 12.5%", "rmse") == 12.5
    assert parse_metric_output("Accuracy = 93.2%") == pytest.approx(0.932)
    assert parse_metric_output("accuracy: 93.2") == pytest.approx(0.932)
    assert parse_metric_output(
        '{"seed": 0, "metric": "rmse", "value": 12.5}', "rmse") == 12.5
    assert parse_metric_output(
        '{"seed": 0, "metric": "accuracy", "value": NaN}') is None
    assert parse_metric_output(
        '{"seed": 0, "metric": "accuracy", "value": Infinity}') is None


def test_verdict_rejects_non_finite():
    out = judge(0.9, [float("nan"), float("inf")])
    assert out["verdict"] == "Not Reproducible" and out["mean"] is None
    out = judge(float("nan"), [0.9, 0.91])
    assert out["verdict"] == "Not Reproducible"
    out = judge(0.9, [0.9, float("nan"), 0.92])
    assert out["n"] == 2


# ------------------------------------------------------------------- sqlite
def test_sqlite_pragmas_and_fk_enforcement():
    with engine.connect() as conn:
        assert conn.execute(text("PRAGMA foreign_keys")).scalar() == 1
        assert conn.execute(text("PRAGMA journal_mode")).scalar() == "wal"
        assert conn.execute(text("PRAGMA busy_timeout")).scalar() == 5000
    db = SessionLocal()
    try:
        db.add(Claim(paper_id=999_999_999, dataset="x", method="y",
                     metric="accuracy", reported_value=0.5))
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()
    finally:
        db.close()


# ---------------------------------------------------------------- redaction
@pytest.mark.parametrize("raw,expected", [
    ("https://user:pass@github.com/org/repo.git",
     "https://github.com/org/repo.git"),
    ("https://oauth2:tok@github.com/org/repo.git?token=tok&v=1#frag",
     "https://github.com/org/repo.git?v=1"),
    ("https://data.test/f.csv?X-Amz-Signature=abc&X-Amz-Credential=d&k=2",
     "https://data.test/f.csv?k=2"),
    ("https://data.test/f.csv?api_key=abc&author=smith",
     "https://data.test/f.csv?author=smith"),
    ("git@github.com:org/repo.git", "git@github.com:org/repo.git"),
    ("sekrit@github.com:org/repo.git", "github.com:org/repo.git"),
    ("/local/path/repo", "/local/path/repo"),
])
def test_redact_url(raw, expected):
    assert redact_url(raw) == expected


def test_credentials_redacted_in_storage_and_serialisation():
    db = SessionLocal()
    try:
        paper, claim = make_claim(db, f"{MARKER} redaction")
        run = create_run_record(db, claim, [0], mode="author", config={
            "seeds": [0],
            "repo_url": "https://user:sekrit@github.com/org/repo.git"
                        "?token=sekrit",
            "dataset_url": "https://data.test/f.csv?sig=sekrit&v=1"})
        assert "sekrit" not in json.dumps(run.config)
        assert "sekrit" not in json.dumps(run_dict(run))

        stored, _notes = store_hunt_results(db, claim, [{
            "kind": "code", "source": "GitHub", "title": "org/repo",
            "url": "https://user:sekrit@github.com/org/repo",
            "description": "",
            "meta": {"clone_url":
                     "https://user:sekrit@github.com/org/repo.git"}}], [])
        assert "sekrit" not in stored[0].url
        assert "sekrit" not in json.dumps(stored[0].meta)
        assert "sekrit" not in json.dumps(artifact_dict(stored[0]))

        # Legacy row written before redaction: serialisers/reports
        # must still not echo the credential.
        legacy = Artifact(
            claim_id=claim.id, kind="dataset", source="x", title="t",
            url="https://user:sekrit@data.test/f.csv?token=sekrit",
            description="", meta={})
        db.add(legacy)
        run.logs = "cloning https://user:sekrit@github.com/org/repo.git"
        run.assumptions = ["from https://data.test/f.csv?token=sekrit"]
        db.commit()
        assert "sekrit" not in json.dumps(run_dict(run))
        report = build_report(paper, claim, run, [legacy])
        assert "sekrit" not in json.dumps(report)
        db.delete(db.get(Paper, paper.id))
        db.commit()
    finally:
        db.close()


# ------------------------------------------------------------------ DB retry
def test_init_db_retries_then_succeeds(monkeypatch):
    import app.database as database

    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise OperationalError("SELECT 1", {}, Exception("db down"))

    monkeypatch.setattr(database, "_init_db_once", flaky)
    init_db(retries=5, retry_seconds=0)
    assert attempts["n"] == 3


def test_init_db_reraises_after_retries(monkeypatch):
    import app.database as database

    def always_down():
        raise OperationalError("SELECT 1", {}, Exception("db down"))

    monkeypatch.setattr(database, "_init_db_once", always_down)
    with pytest.raises(OperationalError):
        init_db(retries=3, retry_seconds=0)
