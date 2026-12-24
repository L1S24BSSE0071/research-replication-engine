"""LLM/API infrastructure failures must never become a verdict.

A retired model (HTTP 404), bad key (401/403), rate limit (429),
timeout, connection failure, or malformed/non-JSON/oversized
provider response during code generation says nothing about the
paper: extraction falls back to heuristics, code generation falls
back to the template where one can generate, and a run that can do
neither ends ``failed`` with no verdict. Not Reproducible stays
reserved for missing artifacts/data/method.
"""
from types import SimpleNamespace

import httpx
import pytest

from app.config import settings
from app.database import SessionLocal, init_db
from app.models import Claim, Paper, Run
from app.services import llm as llm_svc
from app.services.pipeline import create_run_record, execute_run_record
from app.services.reimplementation import (clear_experiment_cache,
                                           generate_experiment)


@pytest.fixture(autouse=True)
def _clear_cache():
    clear_experiment_cache()
    yield
    clear_experiment_cache()


def claim(dataset="Iris", method="Logistic Regression", metric="accuracy",
          value=0.97, conditions=""):
    return SimpleNamespace(dataset=dataset, method=method, metric=metric,
                           reported_value=value, unit="fraction",
                           conditions=conditions)


class _FakeStream:
    """httpx.stream stand-in: optionally raises on raise_for_status."""

    def __init__(self, body=b"", content_type="application/json",
                 status=200):
        self._body = body
        self.headers = {"content-type": content_type}
        self._status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        if self._status >= 400:
            request = httpx.Request(
                "POST", "https://provider.example/v1/chat/completions")
            response = httpx.Response(
                self._status, request=request,
                content=b"provider error body that must not leak")
            raise httpx.HTTPStatusError(
                f"HTTP {self._status}", request=request,
                response=response)

    def iter_bytes(self, size):
        for i in range(0, len(self._body), size):
            yield self._body[i:i + size]


def _mock_provider(monkeypatch, stream=None, model="gemini-2.0-flash"):
    monkeypatch.setattr(settings, "llm_api_key", "test-key")
    monkeypatch.setattr(settings, "llm_model", model)
    if stream is not None:
        monkeypatch.setattr(llm_svc.httpx, "stream",
                            lambda *a, **k: stream)


# ------------------------------------------------------- chat classification
@pytest.mark.parametrize("status,hint", [
    (404, "retired"),
    (401, "LLM_API_KEY"),
    (403, "LLM_API_KEY"),
    (429, "rate limit"),
    (500, "server error"),
])
def test_chat_http_errors_are_typed_infra(monkeypatch, status, hint):
    _mock_provider(monkeypatch, _FakeStream(status=status))
    with pytest.raises(llm_svc.LLMInfraError) as caught:
        llm_svc.chat("prompt")
    exc = caught.value
    assert exc.status_code == status
    assert exc.model == "gemini-2.0-flash"
    assert f"HTTP {status}" in str(exc)
    assert "gemini-2.0-flash" in str(exc)
    assert hint in str(exc)
    if status == 404:
        assert "LLM_MODEL" in str(exc)
        assert "gemini-2.5-flash" in str(exc)
    # Provider body / request URL never leak into run notes.
    assert "must not leak" not in str(exc)
    assert "provider.example" not in str(exc)


@pytest.mark.parametrize("make_exc,hint", [
    (lambda req: httpx.ConnectTimeout("slow", request=req), "timed out"),
    (lambda req: httpx.ReadTimeout("slow", request=req), "timed out"),
    (lambda req: httpx.ConnectError("refused", request=req),
     "could not connect"),
])
def test_chat_transport_errors_are_typed_infra(monkeypatch, make_exc, hint):
    _mock_provider(monkeypatch)
    request = httpx.Request("POST", "https://provider.example/v1/x")

    def boom(*args, **kwargs):
        raise make_exc(request)

    monkeypatch.setattr(llm_svc.httpx, "stream", boom)
    with pytest.raises(llm_svc.LLMInfraError) as caught:
        llm_svc.chat("prompt")
    assert caught.value.status_code is None
    assert hint in str(caught.value)


@pytest.mark.parametrize("body,content_type", [
    (b"not json", "application/json"),
    (b'{"choices": []}', "application/json"),
    (b'{"choices": [{"message": {"content": 42}}]}', "application/json"),
    (b"<html>login</html>", "text/html"),
])
def test_chat_malformed_responses_are_typed_infra(
        monkeypatch, body, content_type):
    _mock_provider(monkeypatch, _FakeStream(body, content_type))
    with pytest.raises(llm_svc.LLMInfraError):
        llm_svc.chat("prompt")


def test_chat_oversized_response_is_typed_infra(monkeypatch):
    monkeypatch.setattr(llm_svc, "MAX_RESPONSE_BYTES", 64)
    _mock_provider(monkeypatch, _FakeStream(b"x" * 4096))
    with pytest.raises(llm_svc.LLMInfraError, match="exceeds"):
        llm_svc.chat("prompt")


def test_chat_without_key_is_typed_infra(monkeypatch):
    monkeypatch.setattr(settings, "llm_api_key", "")
    with pytest.raises(llm_svc.LLMInfraError, match="LLM_API_KEY"):
        llm_svc.chat("prompt")


# ------------------------------------------------------- generate_experiment
def test_unknown_dataset_llm_404_raises_infra_not_value_error(monkeypatch):
    # Full chain: provider 404 -> typed error out of generate, even
    # though the template fallback also cannot generate (unknown
    # dataset). The template's ValueError must not mask the 404.
    _mock_provider(monkeypatch, _FakeStream(status=404))
    monkeypatch.setattr(llm_svc, "llm_available", lambda: True)
    with pytest.raises(llm_svc.LLMInfraError) as caught:
        generate_experiment(claim("Obscure Private Cohort XYZ",
                                  "Random Forest"), "reimplement")
    assert caught.value.status_code == 404
    assert "retired" in str(caught.value)
    assert "Template fallback also unavailable" in str(caught.value)
    assert "Obscure Private Cohort XYZ" in str(caught.value)


def test_template_fallback_still_attempted_on_infra_failure(monkeypatch):
    # Known dataset + unmatched method: LLM preferred, infra fails,
    # template baseline still generates and records why.
    monkeypatch.setattr(llm_svc, "llm_available", lambda: True)

    def fake_chat(prompt, system="", timeout=90.0):
        raise llm_svc.LLMInfraError(
            "LLM request failed (HTTP 429) for model 'm': rate limit.",
            status_code=429, model="m")

    monkeypatch.setattr(llm_svc, "chat", fake_chat)
    script, assumptions = generate_experiment(
        claim("Iris", "Quantum Kernel Machine"), "reimplement")
    assert "load_iris" in script
    assert any("HTTP 429" in a and "template" in a.lower()
               for a in assumptions)


def test_no_loader_dataset_llm_infra_failure_propagates(monkeypatch):
    # Template-first branch: registry dataset without a built-in
    # loader (ImageNet) falls through to the LLM; its infra failure
    # propagates typed instead of becoming a finding.
    monkeypatch.setattr(llm_svc, "llm_available", lambda: True)

    def fake_chat(prompt, system="", timeout=90.0):
        raise llm_svc.LLMInfraError(
            "LLM request failed (HTTP 401) for model 'm': check key.",
            status_code=401, model="m")

    monkeypatch.setattr(llm_svc, "chat", fake_chat)
    with pytest.raises(llm_svc.LLMInfraError) as caught:
        generate_experiment(claim("ImageNet", "Random Forest"),
                            "reimplement")
    assert caught.value.status_code == 401


def test_llm_garbage_plus_unknown_dataset_stays_value_error(monkeypatch):
    # LLM answered but produced invalid code (not an infra failure)
    # and the dataset is unknown: missing data is the finding.
    monkeypatch.setattr(llm_svc, "llm_available", lambda: True)
    monkeypatch.setattr(
        llm_svc, "chat",
        lambda prompt, system="", timeout=90.0: "not python {{{")
    with pytest.raises(ValueError, match="not in the registry"):
        generate_experiment(claim("Obscure Private Cohort XYZ",
                                  "Random Forest"), "reimplement")


# ------------------------------------------------------------- pipeline runs
def _make_run(dataset="Obscure Private Cohort XYZ", method="Random Forest"):
    init_db()
    db = SessionLocal()
    try:
        paper = Paper(title="LLM infra failure test", source="text")
        db.add(paper)
        db.commit()
        claim_row = Claim(paper_id=paper.id, dataset=dataset,
                          method=method, metric="accuracy",
                          reported_value=0.97, unit="fraction",
                          conditions="", confirmed=True)
        db.add(claim_row)
        db.commit()
        db.refresh(claim_row)
        run = create_run_record(db, claim_row, [0], mode="reimplement")
        return run.id
    finally:
        db.close()


def _fetch_run(run_id):
    db = SessionLocal()
    try:
        run = db.get(Run, run_id)
        return SimpleNamespace(
            status=run.status, verdict=run.verdict, notes=run.notes or "",
            progress=dict(run.progress or {}),
            results=list(run.results or []), logs=run.logs or "")
    finally:
        db.close()


@pytest.mark.parametrize("status", [404, 429])
def test_run_record_llm_infra_failure_is_failed_no_verdict(
        monkeypatch, status):
    _mock_provider(monkeypatch, _FakeStream(status=status))
    monkeypatch.setattr(llm_svc, "llm_available", lambda: True)
    run_id = _make_run()
    execute_run_record(run_id)
    run = _fetch_run(run_id)
    assert run.status == "failed", run.logs
    assert not run.verdict  # no verdict issued (empty, like other
    # failed paths; frontend renders "Run failed", retry offered)
    assert run.verdict != "Not Reproducible"
    assert f"HTTP {status}" in run.notes
    assert "No verdict was issued" in run.notes
    assert run.results == []
    assert run.progress["percent"] == 100
    stages = {s["key"]: s["status"] for s in run.progress["stages"]}
    assert stages["generating"] == "failed"
    assert stages["verdict"] == "skipped"


def test_run_record_missing_data_without_llm_stays_not_reproducible(
        monkeypatch):
    # Contrast: no LLM configured + unknown dataset is a genuine
    # missing-data finding and keeps its Not Reproducible verdict.
    monkeypatch.setattr(llm_svc, "llm_available", lambda: False)
    run_id = _make_run()
    execute_run_record(run_id)
    run = _fetch_run(run_id)
    assert run.status == "not_reproducible"
    assert run.verdict == "Not Reproducible"
    assert "Obscure Private Cohort XYZ" in run.notes
