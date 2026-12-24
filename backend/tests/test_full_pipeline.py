"""Full-pipeline tests: general reimplementation, author code, async
queue, mocked LLM/artifacts, OCR routing, sandboxing, auth."""
import os
import time
from types import SimpleNamespace

import pytest

from app.services import artifacts as artifacts_svc
from app.services import ingestion
from app.services import llm as llm_svc
from app.services.datasets import lookup_dataset
from app.services.pipeline import execute_claim_replication
from app.services.reimplementation import (generate_experiment,
                                           validate_experiment_code)
from app.services.runner import (docker_available, parse_metric_output,
                                 run_experiment_detailed)


def claim(dataset="Iris", method="Logistic Regression", metric="accuracy",
          value=0.97, unit="fraction", conditions=""):
    return SimpleNamespace(dataset=dataset, method=method, metric=metric,
                           reported_value=value, unit=unit,
                           conditions=conditions)


# ---------------------------------------------------------- generation
@pytest.mark.parametrize("dataset,method,metric", [
    ("Iris", "Logistic Regression", "accuracy"),
    ("Digits", "SVM", "f1-macro"),
    ("Wine", "k-NN", "accuracy"),
    ("Breast Cancer Wisconsin", "Gradient Boosting", "precision"),
    ("Diabetes", "Linear Regression", "rmse"),
    ("20 Newsgroups", "Naive Bayes", "accuracy"),
    ("CIFAR-10", "CNN", "accuracy"),
])
def test_template_generation_matrix(dataset, method, metric):
    script, assumptions = generate_experiment(
        claim(dataset, method, metric), "reimplement")
    assert validate_experiment_code(script) == []
    assert assumptions


def test_unknown_dataset_raises_clear_error():
    with pytest.raises(ValueError, match="not in the registry"):
        generate_experiment(claim("Some Private Hospital Data"), "reimplement")


def test_dataset_registry_aliases():
    assert lookup_dataset("Breast Cancer Wisconsin")["key"] == "breast cancer"
    assert lookup_dataset("CIFAR10")["key"] == "cifar-10"
    assert lookup_dataset("unknown-xyz") is None


def test_synthetic_non_demo_paper_flow_executes_and_verdicts():
    """Synthetic paper claim -> generated experiment -> seeds -> verdict."""
    outcome = execute_claim_replication(
        claim("Iris", "Logistic Regression", "accuracy", 0.97),
        seeds=[0, 1, 2], mode="reimplement")
    assert len(outcome["results"]) == 3
    assert outcome["verdict"] in ("Replicated", "Partially Replicated")
    assert outcome["mean"] > 0.9


def test_inflated_synthetic_claim_flagged():
    outcome = execute_claim_replication(
        claim("Iris", "Logistic Regression", "accuracy", 0.999),
        seeds=[0, 1], mode="reimplement")
    assert outcome["verdict"] in ("Partially Replicated", "Not Replicated")


def test_csv_dataset_reimplementation(tmp_path):
    pytest.importorskip("pandas")
    import numpy as np
    rng = np.random.RandomState(0)
    X = rng.randn(200, 4)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    csv = tmp_path / "data.csv"
    lines = ["a,b,c,d,label"] + [
        ",".join(f"{v:.4f}" for v in row) + f",{label}"
        for row, label in zip(X, y)]
    csv.write_text("\n".join(lines))
    script, _ = generate_experiment(
        claim("Custom CSV", "Random Forest", "accuracy", 0.9),
        "reimplement", dataset_path=str(csv))
    detailed = run_experiment_detailed(script, [0, 1], timeout=120,
                                       metric="accuracy")
    assert len(detailed["results"]) == 2
    assert detailed["results"][0]["value"] > 0.8


# ------------------------------------------------------------- sandbox
def test_network_blocked_by_default():
    script = (
        "import argparse, json, socket\n"
        "p = argparse.ArgumentParser(); p.add_argument('--seed', type=int)\n"
        "a = p.parse_args()\n"
        "socket.create_connection(('example.com', 80), timeout=5)\n"
        "print(json.dumps({'seed': a.seed, 'metric': 'accuracy', 'value': 1.0}))\n")
    detailed = run_experiment_detailed(script, [0], timeout=30,
                                       allow_network=False)
    assert detailed["results"] == []
    assert "Network access is disabled" in detailed["logs"]


def test_docker_request_falls_back_honestly_without_daemon():
    script, _ = generate_experiment(claim(), "reimplement")
    detailed = run_experiment_detailed(
        script, [0], timeout=120, use_docker=True,
        dockerfile="FROM python:3.12-slim\n", requirements="scikit-learn\n")
    if docker_available():
        assert detailed["executor"] == "docker"
    else:
        assert detailed["executor"] == "local-subprocess"
        assert any("Docker requested but no daemon" in n
                   for n in detailed["notes"])
        assert len(detailed["results"]) == 1


def test_parse_metric_output_variants():
    assert parse_metric_output('{"seed":0,"metric":"accuracy","value":0.93}') == 0.93
    assert parse_metric_output("epoch 3 accuracy: 0.91\naccuracy: 0.93") == 0.93
    assert parse_metric_output("Accuracy = 93.2%") == pytest.approx(0.932)
    assert parse_metric_output("no metrics here") is None


# ------------------------------------------------------------------ LLM
def test_llm_code_generation_with_repair(monkeypatch):
    calls = []

    def fake_chat(prompt, system="", timeout=90.0):
        calls.append(prompt)
        if len(calls) == 1:
            return "this is not python at all {{{"
        return ("```python\nimport argparse, json\n"
                "p = argparse.ArgumentParser(); p.add_argument('--seed', type=int)\n"
                "a = p.parse_args()\n"
                "print(json.dumps({'seed': a.seed, 'metric': 'accuracy',"
                " 'value': 0.95}))\n```")

    monkeypatch.setattr(llm_svc, "chat", fake_chat)
    monkeypatch.setattr(llm_svc, "llm_available", lambda: True)
    script, assumptions = generate_experiment(claim(), "llm")
    assert validate_experiment_code(script) == []
    assert len(calls) == 2  # one repair retry
    assert any("LLM" in a for a in assumptions)


def test_llm_extraction_mocked(monkeypatch):
    from app.services.extraction import extract_claims
    monkeypatch.setattr(llm_svc, "llm_available", lambda: True)
    monkeypatch.setattr(
        llm_svc, "chat",
        lambda prompt, system="", timeout=90.0:
        '[{"dataset":"Iris","method":"SVM","metric":"accuracy",'
        '"reported_value":96.5,"unit":"percent","conditions":"5-fold"}]')
    claims, method = extract_claims("paper text")
    assert method == "llm"
    assert claims[0]["reported_value"] == 0.965  # canonical fraction
    assert claims[0]["unit"] == "fraction"
    assert claims[0]["dataset"] == "Iris"


# ------------------------------------------------------------- artifacts
def test_artifact_hunt_all_sources_mocked(monkeypatch):
    monkeypatch.setattr(artifacts_svc, "_github_search", lambda q: [
        {"kind": "code", "source": "GitHub", "title": "a/b",
         "url": "https://github.com/a/b", "description": "", "meta": {}}])
    monkeypatch.setattr(artifacts_svc, "_papers_with_code_search", lambda q: [
        {"kind": "code", "source": "Papers With Code", "title": "a/b",
         "url": "https://github.com/a/b", "description": "", "meta": {}}])
    monkeypatch.setattr(artifacts_svc, "_hf_search", lambda kind, q: [
        {"kind": "dataset" if kind == "datasets" else "model",
         "source": "Hugging Face", "title": "x/iris-dataset",
         "url": f"https://huggingface.co/{kind}/x/y",
         "description": "", "meta": {}}])
    monkeypatch.setattr(artifacts_svc, "_uci_search", lambda q: [
        {"kind": "dataset", "source": "UCI", "title": "Iris",
         "url": "https://archive.ics.uci.edu/dataset/53",
         "description": "", "meta": {}}])
    # Kaggle left uncredentialled: must degrade to a note.
    monkeypatch.setattr(artifacts_svc.settings, "kaggle_username", "")
    monkeypatch.setattr(artifacts_svc.settings, "kaggle_key", "")
    found, notes = artifacts_svc.hunt_artifacts("Paper", claim())
    sources = {a["source"] for a in found}
    assert {"GitHub", "Hugging Face", "UCI"} <= sources
    assert len([a for a in found if a["url"] == "https://github.com/a/b"]) == 1
    assert any("Kaggle: skipped" in n for n in notes)


def test_artifact_hunt_runs_sources_concurrently_in_order(monkeypatch):
    """Optimization: independent sources overlap; order/notes unchanged."""
    def slow(source):
        def _search(*args):
            time.sleep(0.25)
            return [{"kind": "dataset", "source": source, "title": f"iris {source}",
                     "url": f"https://example.org/{source}", "description": "",
                     "meta": {}}]
        return _search
    monkeypatch.setattr(artifacts_svc, "_github_search", slow("GitHub"))
    monkeypatch.setattr(artifacts_svc, "_papers_with_code_search",
                        slow("Papers With Code"))
    monkeypatch.setattr(artifacts_svc, "_hf_search",
                        lambda kind, q: slow(f"HF-{kind}")())
    monkeypatch.setattr(artifacts_svc, "_uci_search", slow("UCI"))
    monkeypatch.setattr(artifacts_svc.settings, "kaggle_username", "")
    monkeypatch.setattr(artifacts_svc.settings, "kaggle_key", "")
    start = time.perf_counter()
    found, notes = artifacts_svc.hunt_artifacts("Paper", claim())
    elapsed = time.perf_counter() - start
    # 5 sleeping sources: sequential would take >=1.25s.
    assert elapsed < 0.9
    assert [a["source"] for a in found] == [
        "GitHub", "Papers With Code", "HF-datasets", "HF-models", "UCI"]
    assert notes[0].startswith("GitHub:")


# ------------------------------------------------------------------- OCR
def test_scanned_pdf_routes_to_ocr_or_clear_error(monkeypatch):
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    doc.new_page()
    data = doc.tobytes()
    if ingestion.ocr_available():
        monkeypatch.setattr(ingestion, "_ocr_pdf",
                            lambda d: "OCR recovered accuracy of 0.95 text")
        text, method = ingestion.extract_pdf_text_detailed(data)
        assert method == "ocr" and "0.95" in text
    else:
        with pytest.raises(ValueError, match="Tesseract"):
            ingestion.extract_pdf_text(data)


# ------------------------------------------------------------------- API
def _make_claim(client, text="Logistic Regression achieves accuracy of "
                             "0.97 on the Iris dataset."):
    paper = client.post("/papers", json={"title": "Synthetic", "text": text}).json()
    claims = client.post(f"/papers/{paper['id']}/extract-claims").json()["claims"]
    assert claims
    claim_id = claims[0]["id"]
    client.patch(f"/claims/{claim_id}", json={"confirmed": True})
    return paper["id"], claim_id


def test_api_full_flow_sync_reimplement(client):
    _pid, claim_id = _make_claim(client)
    r = client.post("/runs", json={"claim_id": claim_id, "seeds": [0, 1],
                                   "mode": "reimplement", "async_run": False})
    assert r.status_code == 201, r.text
    run = r.json()
    assert run["status"] == "completed"
    assert run["mode"] == "reimplement"
    assert run["verdict"] in ("Replicated", "Partially Replicated")
    assert run["progress"]["completed_seeds"] == 2
    assert run["logs"]
    listed = client.get(f"/runs?claim_id={claim_id}").json()
    assert any(x["id"] == run["id"] for x in listed)


def test_api_async_run_polling(client):
    _pid, claim_id = _make_claim(client)
    r = client.post("/runs", json={"claim_id": claim_id, "seeds": [0],
                                   "mode": "reimplement", "async_run": True})
    assert r.status_code == 201
    run_id = r.json()["id"]
    deadline = time.time() + 90
    run = r.json()
    while run["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(0.5)
        run = client.get(f"/runs/{run_id}").json()
    assert run["status"] == "completed", run
    assert run["verdict"]


def test_api_author_code_local_repo(client, tmp_path, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "allow_local_repos", True)
    repo = tmp_path / "author-repo"
    repo.mkdir()
    (repo / "requirements.txt").write_text("scikit-learn\n")
    (repo / "train.py").write_text(
        "import argparse\n"
        "p = argparse.ArgumentParser(); p.add_argument('--seed', type=int, default=0)\n"
        "a = p.parse_args()\n"
        "from sklearn.datasets import load_iris\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "from sklearn.model_selection import train_test_split\n"
        "from sklearn.metrics import accuracy_score\n"
        "X, y = load_iris(return_X_y=True)\n"
        "Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,\n"
        "    random_state=a.seed, stratify=y)\n"
        "m = LogisticRegression(max_iter=1000).fit(Xtr, ytr)\n"
        "print(f'accuracy: {accuracy_score(yte, m.predict(Xte)):.4f}')\n")
    _pid, claim_id = _make_claim(client)
    r = client.post("/runs", json={
        "claim_id": claim_id, "seeds": [0, 1], "mode": "author",
        "repo_url": str(repo), "async_run": False})
    assert r.status_code == 201, r.text
    run = r.json()
    assert run["status"] == "completed", run["logs"]
    assert run["mode"] == "author"
    assert len(run["results"]) == 2
    assert any("Author code" in a for a in run["assumptions"])


def test_api_cancel_running_author_run(client, tmp_path, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "allow_local_repos", True)
    repo = tmp_path / "slow-repo"
    repo.mkdir()
    (repo / "train.py").write_text(
        "import argparse, time\n"
        "p = argparse.ArgumentParser(); p.add_argument('--seed', type=int, default=0)\n"
        "p.parse_args(); time.sleep(30)\n"
        "print('accuracy: 0.99')\n")
    _pid, claim_id = _make_claim(client)
    r = client.post("/runs", json={
        "claim_id": claim_id, "seeds": [0, 1, 2], "mode": "author",
        "repo_url": str(repo), "async_run": True, "timeout_seconds": 60})
    run_id = r.json()["id"]
    time.sleep(2)
    client.post(f"/runs/{run_id}/cancel")
    deadline = time.time() + 30
    run = client.get(f"/runs/{run_id}").json()
    while run["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(0.5)
        run = client.get(f"/runs/{run_id}").json()
    assert run["status"] == "cancelled", run


def test_api_unknown_dataset_not_reproducible(client):
    paper = client.post("/papers", json={
        "title": "Private", "text": "Our model achieves accuracy of 0.99 "
                                    "on the Secret Hospital dataset."}).json()
    claim = client.post(f"/papers/{paper['id']}/claims", json={
        "dataset": "Secret Hospital", "method": "CNN", "metric": "accuracy",
        "reported_value": 0.99, "unit": "fraction"}).json()
    run = client.post("/runs", json={
        "claim_id": claim["id"], "seeds": [0], "mode": "reimplement",
        "async_run": False}).json()
    assert run["status"] == "not_reproducible"
    assert run["verdict"] == "Not Reproducible"
    assert "Secret Hospital" in run["notes"]


def test_api_claim_edit_and_manual_add(client):
    paper_id, claim_id = _make_claim(client)
    edited = client.patch(f"/claims/{claim_id}", json={
        "dataset": "Iris", "method": "SVM", "reported_value": 0.96}).json()
    assert edited["method"] == "SVM" and edited["reported_value"] == 0.96
    added = client.post(f"/papers/{paper_id}/claims", json={
        "dataset": "Wine", "method": "k-NN", "metric": "accuracy",
        "reported_value": 95.0, "unit": "percent"})
    assert added.status_code == 201
    assert client.get(f"/claims/{claim_id}/artifacts").json() == {"artifacts": []}


def test_health_capabilities_and_auth(client, monkeypatch):
    health = client.get("/health").json()
    assert set(health["capabilities"]) >= {"docker", "ocr", "llm", "queue"}
    from app import main as main_mod
    monkeypatch.setattr(main_mod.settings, "api_key", "test-key")
    assert client.post("/papers", json={"text": "x"}).status_code == 401
    ok = client.post("/papers", json={"text": "accuracy of 0.9 on Iris"},
                     headers={"X-API-Key": "test-key"})
    assert ok.status_code == 201
    # Reads require the key too; only GET / and GET /health are public.
    assert client.get("/papers").status_code == 401
    assert client.get("/papers", headers={"X-API-Key": "test-key"}).status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200
