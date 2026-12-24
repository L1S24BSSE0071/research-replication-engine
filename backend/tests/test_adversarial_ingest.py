"""Adversarial-input hardening: ingestion caps, LLM response bounds,
artifact payload guards, clone/copy caps, redaction expansion, and
the request body-size middleware."""
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from app.config import settings
from app.services import artifacts as artifacts_svc
from app.services import author_code, ingestion
from app.services import llm as llm_svc
from app.services.datasets import lookup_dataset
from app.services.redaction import (redact_obj, redact_url,
                                    redact_url_text, safe_error_text,
                                    strip_paths)
from app.services.reimplementation import (_metric_code,
                                           generate_template_experiment,
                                           validate_experiment_code)


def _pdf_bytes(pages=1, text="Deep Learning for Iris Classification"):
    import fitz
    doc = fitz.open()
    for _ in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


# --------------------------------------------------------------- ingestion
def test_pdf_page_cap():
    with pytest.raises(ValueError, match="pages"):
        ingestion.extract_pdf_text_detailed(
            _pdf_bytes(pages=ingestion.MAX_PDF_PAGES + 1))


def test_pdf_extracted_text_cap(monkeypatch):
    monkeypatch.setattr(ingestion, "MAX_EXTRACTED_TEXT_CHARS", 10)
    with pytest.raises(ValueError, match="characters"):
        ingestion.extract_pdf_text_detailed(_pdf_bytes())


def test_ocr_dpi_pixel_cap():
    huge_page = SimpleNamespace(
        rect=SimpleNamespace(width=72 * 100, height=72 * 100))
    dpi = ingestion._ocr_dpi(huge_page)
    assert (100 * dpi) ** 2 <= ingestion.MAX_OCR_PIXELS_PER_PAGE * 1.01
    normal_page = SimpleNamespace(
        rect=SimpleNamespace(width=612, height=792))
    assert ingestion._ocr_dpi(normal_page) == 200


def test_ocr_timeout_and_downscale(monkeypatch):
    calls = {}

    class FakeImage:
        width = height = 10_000  # 100 MP, over the cap

        def resize(self, size):
            calls["resized_to"] = size
            img = FakeImage()
            img.width, img.height = size
            return img

        def close(self):
            calls["closed"] = True

    fake_pil = SimpleNamespace(
        Image=SimpleNamespace(open=lambda buf: FakeImage()))

    def fake_ocr(image, lang=None, timeout=None):
        calls["timeout"] = timeout
        raise RuntimeError("tesseract timed out")

    monkeypatch.setitem(sys.modules, "pytesseract",
                        SimpleNamespace(image_to_string=fake_ocr))
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    pix = SimpleNamespace(tobytes=lambda fmt: b"png")
    page = SimpleNamespace(rect=SimpleNamespace(width=612, height=792),
                           get_pixmap=lambda dpi: pix)
    with pytest.raises(ValueError, match="OCR timed out"):
        ingestion._ocr_pdf([page])
    assert calls["timeout"] == ingestion.OCR_PAGE_TIMEOUT_SECONDS
    resized = calls["resized_to"]
    assert resized[0] * resized[1] <= ingestion.MAX_OCR_PIXELS_PER_PAGE


def test_title_candidates_truncated_before_heuristics():
    title = ingestion.clean_title("Neural Networks " * 100_000)
    assert title is not None and len(title) <= 512
    text = "A Study of Neural Networks\nAbstract\n" \
        + "filler line\n" * 100_000
    assert ingestion.title_from_text(text) == \
        "A Study of Neural Networks"


# --------------------------------------------------------------------- llm
class _FakeStream:
    def __init__(self, body, content_type="application/json"):
        self._body = body
        self.headers = {"content-type": content_type}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    def iter_bytes(self, size):
        for i in range(0, len(self._body), size):
            yield self._body[i:i + size]


def _mock_llm_stream(monkeypatch, body, content_type="application/json"):
    monkeypatch.setattr(settings, "llm_api_key", "test-key")
    monkeypatch.setattr(
        llm_svc.httpx, "stream",
        lambda *a, **k: _FakeStream(body, content_type))


def test_llm_chat_ok_and_content_type_validation(monkeypatch):
    payload = json.dumps({"choices": [{"message": {"content": "hi"}}]})
    _mock_llm_stream(monkeypatch, payload.encode(),
                     "application/json; charset=utf-8")
    assert llm_svc.chat("prompt") == "hi"

    _mock_llm_stream(monkeypatch, b"<html>login</html>", "text/html")
    with pytest.raises(RuntimeError, match="non-JSON"):
        llm_svc.chat("prompt")


def test_llm_chat_response_size_cap(monkeypatch):
    monkeypatch.setattr(llm_svc, "MAX_RESPONSE_BYTES", 64)
    _mock_llm_stream(monkeypatch, b"x" * 4096)
    with pytest.raises(RuntimeError, match="exceeds"):
        llm_svc.chat("prompt")


def test_llm_chat_malformed_payload(monkeypatch):
    for body in (b"not json", b'{"choices": []}',
                 b'{"choices": [{"message": {"content": 42}}]}'):
        _mock_llm_stream(monkeypatch, body)
        with pytest.raises(RuntimeError):
            llm_svc.chat("prompt")


@pytest.mark.parametrize("raw,expected", [
    ("```python\nprint(1)\n```", "print(1)"),
    ("Here is the code:\n```py\nprint(1)\n```\nDone.", "print(1)"),
    ("~~~json\n{\"a\": 1}\n~~~", '{"a": 1}'),
    ("````python\nx = '```'\n````", "x = '```'"),
    ("```Python\r\nprint(1)\r\n```", "print(1)"),
    ("  ```python\nprint(1)", "print(1)"),          # unclosed fence
    ("```\n```\n```python\nprint(2)\n```", "print(2)"),
    ("no fences ``` here", "no fences ``` here"),   # untouched
    ('[{"dataset": "Iris"}]', '[{"dataset": "Iris"}]'),
])
def test_strip_code_fences_robust(raw, expected):
    assert llm_svc.strip_code_fences(raw) == expected


# ---------------------------------------------------------- reimplementation
def test_validate_experiment_code_size_and_recursion():
    assert validate_experiment_code("x = 1\n" * 100_000)
    nested = "x = " + "[" * 5000 + "]" * 5000
    assert validate_experiment_code(nested)  # problems, not a crash
    assert validate_experiment_code(None)
    assert validate_experiment_code("")


def test_validate_experiment_code_ast_contract_not_substrings():
    comment_only = (
        "# --seed json.dumps {\"seed\": 1, \"metric\": 'a', \"value\": 1}\n"
        "print('hello')\n")
    assert validate_experiment_code(comment_only)
    docstring_only = (
        '"""--seed json.dumps seed metric value"""\nprint(1)\n')
    assert validate_experiment_code(docstring_only)
    valid = (
        "import argparse, json\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--seed', type=int)\n"
        "a = p.parse_args()\n"
        "print(json.dumps({'seed': a.seed, 'metric': 'accuracy',"
        " 'value': 0.9}))\n")
    assert validate_experiment_code(valid) == []


def test_metric_name_allowlisted_in_generated_code():
    _code, name = _metric_code('f1"; import os; evil("', "classification")
    # Bare f1 defaults to macro averaging (see reimplementation).
    assert name == "f1-macro"
    claim = SimpleNamespace(
        dataset="Iris", method="SVM",
        metric='f1-macro"; import os #', reported_value=0.9,
        unit="fraction", conditions="")
    script, _assumptions = generate_template_experiment(claim)
    assert validate_experiment_code(script) == []
    assert "import os #" not in script
    assert "'f1-macro'" in script


# --------------------------------------------------------------- artifacts
def _claim(dataset="WDBC", method="Random Forest"):
    return SimpleNamespace(dataset=dataset, method=method,
                           metric="accuracy", reported_value=0.94,
                           unit="fraction", conditions="")


def test_artifacts_malformed_candidates_coerced_and_truncated():
    raw = [
        None, "junk", 42, {},
        {"kind": 7, "source": None, "title": "x" * 5000,
         "url": "https://example.test/" + "y" * 5000,
         "description": "d" * 5000,
         "meta": {"nested": {"a": 1}, "stars": 3,
                  "clone_url": "https://example.test/r.git"}},
        {"kind": "dataset", "source": "UCI", "title": 123,
         "url": "https://example.test/d", "description": None,
         "meta": "not-a-dict"},
    ]
    kept = artifacts_svc.dedupe_artifacts(raw, "WDBC", "Paper", "RF")
    assert len(kept) == 2
    assert len(kept[0]["title"]) <= 300
    assert len(kept[0]["url"]) <= 2048
    assert len(kept[0]["description"]) <= 1000
    assert "nested" not in kept[0]["meta"]
    assert kept[1]["title"] == "123" and kept[1]["meta"]["relevance"] >= 0
    filtered, dropped = artifacts_svc.filter_relevant(
        raw, "WDBC", "Paper", "RF")
    assert dropped >= 4  # malformed entries counted, never raised


def test_artifacts_empty_queries_skip_sources(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("source called with an empty query")

    for name in ("_github_search", "_github_code_search",
                 "_papers_with_code_search", "_hf_search",
                 "_kaggle_search", "_uci_search"):
        monkeypatch.setattr(artifacts_svc, name, boom)
    found, notes = artifacts_svc.hunt_artifacts(
        "", _claim(dataset="", method=""))
    assert found == []
    assert any("skipped (no usable query)" in n for n in notes)
    assert artifacts_svc._queries("", _claim(dataset="", method="")) == {
        "github": [], "github_code": "", "pwc": "", "dataset": "",
        "model": ""}


def test_artifacts_partial_failure_notes(monkeypatch):
    notes = []

    def flaky(query):
        if query == "bad":
            raise RuntimeError("boom")
        return [{"kind": "code", "source": "GitHub", "title": "a/b",
                 "url": "https://example.test/a/b", "description": "",
                 "meta": {}}]

    merged = artifacts_svc._search_many(flaky, ["good", "bad"],
                                        notes=notes)
    assert len(merged) == 1
    assert any("partial:" in n and "1 of 2" in n for n in notes)


def test_artifacts_malformed_source_payloads(monkeypatch):
    class FakeResponse:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self._payload

    payloads = iter([
        {"items": "not-a-list"},                       # GitHub repos
        [{"id": 42}, {"id": "../evil"}, "junk",
         {"id": "org/iris", "downloads": 5}],          # HF
        {"not": "a list"},                             # Kaggle
        {"data": [{"name": 9, "id": None}, "junk"]},   # UCI
    ])
    monkeypatch.setattr(settings, "kaggle_username", "u")
    monkeypatch.setattr(settings, "kaggle_key", "k")
    monkeypatch.setattr(artifacts_svc.httpx, "get",
                        lambda *a, **k: FakeResponse(next(payloads)))
    assert artifacts_svc._github_search("q") == []
    hf = artifacts_svc._hf_search("datasets", "iris")
    assert [a["title"] for a in hf] == ["org/iris"]
    assert artifacts_svc._kaggle_search("q") == []
    uci = artifacts_svc._uci_search("q")
    assert uci[0]["title"] == "9" and uci[0]["url"] == ""


# ------------------------------------------------------------- author code
def test_copy_entry_and_depth_caps(monkeypatch, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for i in range(10):
        (src / f"f{i}.py").write_text("print(1)\n")
    monkeypatch.setattr(author_code, "MAX_COPY_ENTRIES", 5)
    with pytest.raises(ValueError, match="file-count cap"):
        author_code._safe_copytree(str(src), str(tmp_path / "d1"),
                                   10 ** 9)
    assert not (tmp_path / "d1").exists()

    monkeypatch.setattr(author_code, "MAX_COPY_ENTRIES", 20_000)
    deep = tmp_path / "deep"
    path = deep
    for _ in range(author_code.MAX_COPY_DEPTH + 5):
        path = path / "d"
    path.mkdir(parents=True)
    (path / "train.py").write_text("print(1)\n")
    with pytest.raises(ValueError, match="depth cap"):
        author_code._safe_copytree(str(deep), str(tmp_path / "d2"),
                                   10 ** 9)


def test_entrypoint_walk_prunes_deep_trees(tmp_path):
    repo = tmp_path / "repo"
    deep = repo / "a" / "b" / "c" / "d"
    deep.mkdir(parents=True)
    (deep / "train.py").write_text("import argparse\n")
    entry, _ = author_code.detect_entrypoint(str(repo))
    assert entry is None  # beyond the pruned depth, never visited
    (repo / "a" / "b" / "c" / "train.py").write_text("import argparse\n")
    entry, _ = author_code.detect_entrypoint(str(repo))
    assert entry == os.path.join("a", "b", "c", "train.py")


def test_clone_monitor_kills_oversized_and_bounds_stderr(tmp_path):
    dest = tmp_path / "dest"
    dest.mkdir()
    writer = (
        "import os, time\n"
        f"open({str(dest / 'big.bin')!r}, 'wb').write(b'x' * 100000)\n"
        "time.sleep(30)\n")
    proc = subprocess.run(
        [sys.executable, "-c", author_code._CLONE_MONITOR,
         "1000", "50000", "30", str(dest), "--",
         sys.executable, "-c", writer],
        capture_output=True, text=True, timeout=30)
    assert proc.returncode == 125  # cap exceeded, git killed

    flood = "import sys; sys.stderr.write('e' * 1000000); sys.exit(3)"
    proc = subprocess.run(
        [sys.executable, "-c", author_code._CLONE_MONITOR,
         "100000000", "50000", "30", str(dest), "--",
         sys.executable, "-c", flood],
        capture_output=True, text=True, timeout=30)
    assert proc.returncode == 3
    assert len(proc.stdout) <= 4000  # stderr tail capped


# ---------------------------------------------------------------- datasets
def test_lookup_dataset_empty_and_fragment():
    assert lookup_dataset("") is None
    assert lookup_dataset(None) is None
    assert lookup_dataset("i") is None
    assert lookup_dataset("Iris")["key"] == "iris"


# --------------------------------------------------------------- redaction
@pytest.mark.parametrize("raw,expected", [
    ("https://h.test/f?sessionid=abc&v=1", "https://h.test/f?v=1"),
    ("https://h.test/f?session_id=abc&v=1", "https://h.test/f?v=1"),
    ("https://h.test/cb?code=oauthcode&state=xyz",
     "https://h.test/cb?state=xyz"),
    ("https://h.test/f?bearer=abc&v=1", "https://h.test/f?v=1"),
    ("https://h.test/f?accessToken=abc&v=1", "https://h.test/f?v=1"),
    ("https://h.test/f?error_code=404&v=1",
     "https://h.test/f?error_code=404&v=1"),
])
def test_redact_url_expanded_params(raw, expected):
    assert redact_url(raw) == expected


def test_redact_free_text_scp_bearer_and_kv():
    text = ("cloning sekrit@github.com:org/repo.git with "
            "Authorization: Bearer abcdefgh12345678 and "
            "api_key=sekrit123 done; git@github.com:org/ok.git kept")
    out = redact_url_text(text)
    assert "sekrit" not in out
    assert "abcdefgh12345678" not in out
    assert "github.com:org/repo.git" in out
    assert "git@github.com:org/ok.git" in out


def test_redact_obj_credential_keys_recursive():
    payload = {
        "config": {"api_key": "sekrit", "nested": [
            {"session_id": "abc", "keep": "yes"},
            {"authorization": {"value": "sekrit2"}}]},
        "api_key_set": True,
        "auth": {"required": True},
        "repo_url": "https://user:sekrit@github.com/org/repo.git",
    }
    out = redact_obj(payload)
    dumped = json.dumps(out)
    assert "sekrit" not in dumped and '"abc"' not in dumped
    assert out["config"]["nested"][0]["keep"] == "yes"
    assert out["api_key_set"] is True
    assert out["auth"] == {"required": True}
    # Pathological nesting truncates instead of recursing forever.
    deep = current = {}
    for _ in range(200):
        current["child"] = {}
        current = current["child"]
    assert redact_obj(deep) is not None


def test_strip_paths_and_safe_error_text():
    assert strip_paths("failed /home/alice/repo/train.py now") == \
        "failed train.py now"
    assert strip_paths(r"failed C:\Users\alice\repo\train.py now") == \
        "failed train.py now"
    out = safe_error_text(
        "boom https://user:sekrit@h.test/f?token=abc "
        "at /srv/app/worker.py " + "x" * 1000)
    assert "sekrit" not in out and "/srv" not in out
    assert len(out) <= 501


# -------------------------------------------------------------------- main
def test_body_size_middleware_413(client, monkeypatch):
    import app.main as main_module
    monkeypatch.setattr(main_module, "_max_body_bytes", lambda: 1024)
    resp = client.post("/papers", content=b"x" * 2048,
                       headers={"Content-Type": "application/json"})
    assert resp.status_code == 413
    # Chunked (no Content-Length) bodies are counted while streaming.
    resp = client.post(
        "/papers",
        content=(chunk for chunk in [b"x" * 600, b"y" * 600]),
        headers={"Content-Type": "application/json"})
    assert resp.status_code == 413
    # A body within the cap reaches the application (422, not 413).
    resp = client.post("/papers", json={"title": "x"})
    assert resp.status_code != 413
