"""Second pre-push audit (backend): upload security, duplicate
detection, CORS allow-list, export-bundle import, list pagination,
and .env.example completeness.

The session DB is shared with the other test files, so seeded papers
use unique markers and assertions isolate by title search / ids.
"""
import os

import fitz
import pytest

from app.config import DEFAULT_CORS_ORIGINS, _env_list, settings
from app.database import SessionLocal
from app.models import Artifact, Run
from app.routers import papers as papers_router

MARKER = "ZqxSecondAudit"


def make_pdf(title, body):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), body, fontsize=11)
    doc.set_metadata({"title": title})
    data = doc.tobytes()
    doc.close()
    return data


def upload(client, data, filename="paper.pdf"):
    return client.post("/papers/upload",
                       files={"file": (filename, data, "application/pdf")})


def create_text(client, title, text):
    r = client.post("/papers", json={"title": title, "text": text})
    assert r.status_code == 201, r.text
    return r.json()


# ------------------------------------------------------------ upload security
def test_upload_empty_file_422(client):
    r = upload(client, b"")
    assert r.status_code == 422, r.text
    assert "empty" in r.json()["detail"]


def test_upload_non_pdf_bytes_422_whatever_filename(client):
    r = upload(client, b"this is plain text, not a pdf at all",
               filename="totally-a-paper.pdf")
    assert r.status_code == 422, r.text
    assert "%PDF" in r.json()["detail"]


def test_upload_over_size_cap_413(client, monkeypatch):
    monkeypatch.setattr(settings, "max_upload_mb", 1)
    big = b"%PDF-1.4\n" + b"x" * (1024 * 1024 + 1)
    r = upload(client, big)
    assert r.status_code == 413, r.text
    assert "1 MB" in r.json()["detail"]
    assert "RRE_MAX_UPLOAD_MB" in r.json()["detail"]


def test_upload_filename_never_used_as_path(client):
    pdf = make_pdf(f"{MARKER} Traversal Title Study",
                   f"{MARKER} traversal body text for extraction.")
    r = upload(client, pdf, filename="../../evil.pdf")
    assert r.status_code == 201, r.text
    assert r.json()["title"] == f"{MARKER} Traversal Title Study"
    assert "/" not in r.json()["title"]
    assert not os.path.exists(os.path.join(os.getcwd(), "evil.pdf"))


# ------------------------------------------------------------ duplicates
def test_duplicate_same_content_text(client):
    text = f"{MARKER} identical body about widget accuracy results."
    first = create_text(client, f"{MARKER} Content One", text)
    assert first["duplicate_warning"] is None
    # Same content (case/whitespace variants normalise away), new title.
    second = create_text(client, f"{MARKER} Content Two",
                         "  " + text.upper().replace(" ", "  ") + "\n")
    warning = second["duplicate_warning"]
    assert warning["reason"] == "same_content"
    assert warning["existing_paper_id"] == first["id"]
    assert warning["existing_title"] == f"{MARKER} Content One"
    assert second["id"] != first["id"]  # still created


def test_duplicate_same_title_only(client):
    first = create_text(client, f"{MARKER} Title Match: A Study!",
                        f"{MARKER} first distinct body alpha.")
    second = create_text(client, f"{MARKER.lower()} title match a study",
                         f"{MARKER} second distinct body beta.")
    warning = second["duplicate_warning"]
    assert warning["reason"] == "same_title"
    assert warning["existing_paper_id"] == first["id"]


def test_duplicate_generic_title_never_matches(client):
    create_text(client, "Untitled paper", f"{MARKER} generic body one.")
    second = create_text(client, "Untitled paper",
                         f"{MARKER} generic body two, different.")
    assert second["duplicate_warning"] is None


def test_duplicate_same_arxiv_id(client, monkeypatch):
    calls = {"n": 0}

    def fake_fetch(arxiv_id):
        calls["n"] += 1
        return {"title": f"{MARKER} Arxiv Paper",
                "arxiv_id": f"2401.00001v{calls['n']}",
                "abstract": "abstract",
                # Text differs per version: arXiv id is the match.
                "full_text": f"{MARKER} arxiv body version {calls['n']}."}

    monkeypatch.setattr(papers_router.ingestion, "fetch_arxiv", fake_fetch)
    r = client.post("/papers", json={"arxiv_id": "2401.00001"})
    assert r.status_code == 201, r.text
    first = r.json()
    assert first["duplicate_warning"] is None
    r = client.post("/papers", json={"arxiv_id": "2401.00001"})
    assert r.status_code == 201, r.text
    warning = r.json()["duplicate_warning"]
    assert warning["reason"] == "same_arxiv_id"
    assert warning["existing_paper_id"] == first["id"]


def test_duplicate_on_upload(client):
    pdf = make_pdf(f"{MARKER} Uploaded Duplicate Study",
                   f"{MARKER} uploaded body about gadget scores.")
    first = upload(client, pdf)
    assert first.status_code == 201, first.text
    assert first.json()["duplicate_warning"] is None
    second = upload(client, pdf, filename="copy-of-it.pdf")
    assert second.status_code == 201, second.text
    warning = second.json()["duplicate_warning"]
    assert warning["reason"] == "same_content"
    assert warning["existing_paper_id"] == first.json()["id"]
    assert second.json()["id"] != first.json()["id"]


def test_duplicate_text_excerpt_vs_full_pdf_journal_header_title(client):
    # Live case: the paper was first submitted as a text excerpt
    # under its real title (no DOI in the excerpt), then ingested
    # from the full PDF, whose detected title was the journal
    # header. Neither title nor content matches exactly, but the
    # real title is on the PDF's first page.
    excerpt = (
        "Abstract. This study examines whether an ensemble of "
        "decision trees can separate the three iris species using "
        "only sepal and petal measurements recorded for one hundred "
        "fifty flowers. The dataset was divided into stratified "
        "training and testing portions so that every species "
        "remained represented in both portions during evaluation. "
        "A random forest classifier with one hundred trees reached "
        "an accuracy of 0.97 on the held out testing portion, "
        "while a single decision tree reached 0.93 under the same "
        "split. Petal length contributed the strongest signal, "
        "followed closely by petal width, whereas sepal width "
        "contributed very little to the final predictions made by "
        "the ensemble model.")
    first = create_text(
        client, "Classification of Iris Flower by Random Forest "
                "Algorithm", excerpt)
    assert first["duplicate_warning"] is None
    full_text = (
        "Annals of Artificial Intelligence Research\n"
        "doi: 10.54569/aair.1018444\n"
        "Classification of Iris Flower by Random\n"
        "Forest Algorithm\n"
        "Abstract. This study examines whether an ensemble of "
        "decision trees can separate the three iris species using "
        "only sepal and petal measurements recorded for 150 "
        "flowers. The dataset was divided into stratified training "
        "and testing portions so that every species remained "
        "represented in both portions during evaluation. A random "
        "forest classifier with one hundred trees reached an "
        "accuracy of 97 percent on the held out testing portion, "
        "while a single decision tree reached 93 percent under "
        "the same split. Petal length contributed the strongest "
        "signal, followed closely by petal width, whereas sepal "
        "width contributed very little to the final predictions "
        "made by the ensemble model.\n"
        "Introduction. Automated identification of plant species "
        "from a small number of morphological measurements is a "
        "long standing benchmark problem, and the iris dataset "
        "remains a standard teaching example because its classes "
        "are compact, its features are interpretable, and its "
        "size allows exhaustive validation strategies that would "
        "be impractical on larger collections of specimens.\n"
        "Methods. Each tree was grown on a bootstrap sample of "
        "the training flowers, considering a random subset of "
        "features at every split, and the forest prediction was "
        "the majority vote across all trees in the ensemble.\n"
        "Conclusion. The ensemble outperformed the single tree "
        "while remaining simple to train, and petal measurements "
        "alone carried nearly all of the discriminative "
        "information needed to separate the three species.\n"
        "References. Fisher, R. A. The use of multiple "
        "measurements in taxonomic problems.")
    second = create_text(
        client, "Annals of Artificial Intelligence Research",
        full_text)
    warning = second["duplicate_warning"]
    assert warning["reason"] == "title_in_text"
    assert warning["existing_paper_id"] == first["id"]
    assert warning["existing_title"] == (
        "Classification of Iris Flower by Random Forest Algorithm")
    assert second["id"] != first["id"]  # still created


def test_duplicate_same_doi_in_head(client):
    first = create_text(
        client, f"{MARKER} Doi Identity Study of Widget Calibration",
        f"{MARKER} widget calibration abstract. "
        "doi: 10.54569/aair.9999999")
    assert first["duplicate_warning"] is None
    # Same DOI, different title and body, spelled as a doi.org URL
    # in upper case with sentence punctuation after it.
    second = create_text(
        client, f"{MARKER} Calibrating Widgets, a Replication Note",
        f"{MARKER} unrelated wording about gadget tuning. "
        "Available at https://doi.org/10.54569/AAIR.9999999.")
    warning = second["duplicate_warning"]
    assert warning["reason"] == "same_doi"
    assert warning["existing_paper_id"] == first["id"]


def test_duplicate_excerpt_contained_in_full_text(client):
    # No shared title phrase at all: the excerpt's sentences inside
    # a much longer text are the only signal.
    excerpt = (
        f"{MARKER} calibration drift was measured for low cost "
        "air sensors deployed beside a reference station over "
        "ninety days of continuous outdoor operation. Humidity "
        "explained most of the drift observed during the second "
        "month, while temperature swings explained the remainder "
        "of the error recorded by the cheapest sensor units. A "
        "weekly correction using the reference readings reduced "
        "the mean absolute error from eleven units to three "
        "units across every deployed device in the network.")
    first = create_text(
        client, f"{MARKER} Calibration Drift in Low Cost Air Sensors",
        excerpt)
    assert first["duplicate_warning"] is None
    full_text = (
        "Proceedings of the International Conference on Examples\n"
        "Introduction. Municipal air quality monitoring increasingly "
        "relies on dense networks of inexpensive sensing devices, "
        "whose readings are only useful while their calibration "
        "remains trustworthy over months of unattended operation "
        "in changing weather conditions across the city.\n"
        + excerpt + "\n"
        "Discussion. Operators should therefore budget for "
        "periodic co-location with a reference instrument, "
        "because uncorrected drift quickly overwhelms the "
        "spatial signal that dense networks are deployed to "
        "capture in the first place.")
    second = create_text(
        client,
        "Proceedings of the International Conference on Examples",
        full_text)
    warning = second["duplicate_warning"]
    assert warning["reason"] == "overlapping_text"
    assert warning["existing_paper_id"] == first["id"]


def test_duplicate_similar_title_subset(client):
    first = create_text(
        client,
        f"{MARKER} Residual Networks for Flower Image Classification",
        f"{MARKER} residual body alpha, entirely its own wording.")
    second = create_text(
        client,
        f"{MARKER} Residual Networks for Flower Image "
        "Classification Revisited",
        f"{MARKER} residual body beta, nothing shared here either.")
    warning = second["duplicate_warning"]
    assert warning["reason"] == "similar_title"
    assert warning["existing_paper_id"] == first["id"]


def test_duplicate_citing_paper_is_not_a_duplicate(client):
    # A different, long paper that merely cites the iris paper:
    # its exact title and DOI appear only in the references, well
    # past the head window, so neither may match.
    filler = ("Greenhouse sensors recorded humidity temperature "
              "light intensity and soil moisture every fifteen "
              "minutes throughout the growing season in each "
              "monitored bay. ") * 55
    text = (f"{MARKER} survey abstract about greenhouse sensor "
            "networks and irrigation scheduling for tomato "
            "growers. " + filler +
            "References. Classification of Iris Flower by Random "
            "Forest Algorithm. doi: 10.54569/aair.1018444")
    paper = create_text(
        client, f"{MARKER} Survey of Greenhouse Sensor Networks",
        text)
    assert paper["duplicate_warning"] is None


def test_duplicate_same_topic_and_generic_short_texts_no_match(client):
    # Same topic, every distinctive title word in the head, but
    # different sentences and results: not a duplicate.
    paper = create_text(
        client, f"{MARKER} Bagged Trees Revisited for Species "
                "Recognition",
        "We revisit flower species recognition with bagged "
        "trees. Random forest ensembles and a competing "
        "algorithm were trained on iris measurements, and "
        "classification errors concentrated between versicolor "
        "and virginica specimens. Cross validation gave 0.94 "
        "mean accuracy across ten folds, lower than the value "
        "reported in earlier work on this benchmark. Feature "
        "rankings placed petal dimensions first, though the "
        "margin over sepal dimensions was narrower than "
        "expected from the published analysis.")
    assert paper["duplicate_warning"] is None
    # Short generic boilerplate under short generic titles.
    first = create_text(
        client, "Machine Learning",
        "The model was trained on the training set and evaluated "
        "on the test set. Accuracy and precision were reported "
        "for each class.")
    assert first["duplicate_warning"] is None
    second = create_text(
        client, "Deep Learning",
        "The model was trained on the training data and "
        "evaluated on the test data. Accuracy and recall were "
        "reported for each class.")
    assert second["duplicate_warning"] is None


# ------------------------------------------------------------ CORS
def test_cors_defaults_are_localhost_allowlist():
    assert settings.cors_origins == DEFAULT_CORS_ORIGINS
    assert "*" not in settings.cors_origins
    assert "http://localhost:5173" in settings.cors_origins


def test_cors_env_list_parsing(monkeypatch):
    monkeypatch.setenv("RRE_CORS_ORIGINS",
                       " https://a.example ,https://b.example,, ")
    assert _env_list("RRE_CORS_ORIGINS", DEFAULT_CORS_ORIGINS) == [
        "https://a.example", "https://b.example"]
    monkeypatch.delenv("RRE_CORS_ORIGINS")
    assert _env_list("RRE_CORS_ORIGINS", DEFAULT_CORS_ORIGINS) == \
        DEFAULT_CORS_ORIGINS


def test_cors_preflight_allows_frontend_rejects_other_origin(client):
    r = client.options("/papers", headers={
        "Origin": "http://localhost:5173",
        "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == \
        "http://localhost:5173"
    r = client.options("/papers", headers={
        "Origin": "https://evil.example",
        "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") != \
        "https://evil.example"
    r = client.get("/papers", headers={"Origin": "http://127.0.0.1:5173"})
    assert r.headers.get("access-control-allow-origin") == \
        "http://127.0.0.1:5173"
    assert "x-total-count" in \
        r.headers.get("access-control-expose-headers", "").lower()


# ------------------------------------------------------------ import
def seed_exportable(client, title):
    paper = create_text(client, title,
                        f"{MARKER} exportable body for {title}.")
    r = client.post(f"/papers/{paper['id']}/claims", json={
        "dataset": "Iris", "method": "Logistic Regression",
        "metric": "accuracy", "reported_value": 0.97,
        "unit": "fraction", "confirmed": True})
    assert r.status_code == 201, r.text
    claim_id = r.json()["id"]
    db = SessionLocal()
    try:
        db.add(Artifact(claim_id=claim_id, kind="code", source="GitHub",
                        title="export-repo",
                        url="https://example.org/export-repo",
                        description="", meta={"stars": 3}))
        db.add(Run(claim_id=claim_id, status="completed",
                   verdict="Replicated", mode="reimplement",
                   experiment="reimplement", claimed_value=0.97,
                   mean=0.96, results=[{"seed": 0, "value": 0.96}],
                   assumptions=[], environment={}, config={}, progress={},
                   logs="", notes=""))
        db.commit()
    finally:
        db.close()
    r = client.get(f"/papers/{paper['id']}/export")
    assert r.status_code == 200, r.text
    return paper, claim_id, r.json()


def test_import_roundtrip_restores_paper_claims_artifacts_not_runs(client):
    paper, _claim_id, bundle = seed_exportable(
        client, f"{MARKER} Import Roundtrip Study")
    r = client.post("/papers/import", json=bundle)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["id"] != paper["id"]
    assert body["title"] == paper["title"]
    assert body["imported_claims"] == 1
    # Nested + top-level artifacts in the bundle are the same row:
    # imported once, not twice.
    assert body["imported_artifacts"] == 1
    assert body["runs_restored"] == 0
    assert "not restored" in body["import_note"]
    assert body["duplicate_warning"]["reason"] == "same_content"
    assert body["duplicate_warning"]["existing_paper_id"] == paper["id"]

    assert len(body["claims"]) == 1
    new_claim = body["claims"][0]
    assert new_claim["dataset"] == "Iris"
    assert new_claim["reported_value"] == 0.97
    assert new_claim["confirmed"] is True
    r = client.get(f"/claims/{new_claim['id']}/artifacts")
    artifacts = r.json()["artifacts"]
    assert [a["title"] for a in artifacts] == ["export-repo"]
    assert artifacts[0]["meta"] == {"stars": 3}
    db = SessionLocal()
    try:
        assert db.query(Run).filter(
            Run.claim_id == new_claim["id"]).count() == 0
    finally:
        db.close()


def test_import_top_level_artifacts_fallback(client):
    _paper, _claim_id, bundle = seed_exportable(
        client, f"{MARKER} Import Top Level Study")
    for claim in bundle["claims"]:
        claim.pop("artifacts", None)
    r = client.post("/papers/import", json=bundle)
    assert r.status_code == 201, r.text
    assert r.json()["imported_artifacts"] == 1


@pytest.mark.parametrize("payload", [
    {"export_version": 2, "paper": {"title": "x"}, "claims": []},
    {"paper": {"title": "x"}, "claims": []},
    {"export_version": 1, "claims": []},
    {"export_version": 1, "paper": {"title": "  "}, "claims": []},
    {"export_version": 1, "paper": {"title": "x"}, "claims": "nope"},
    {"export_version": 1, "paper": {"title": "x"},
     "claims": [{"dataset": "Iris"}]},  # no reported_value
    {"export_version": 1, "paper": {"title": "x"},
     "claims": [{"reported_value": "high"}]},
    {"export_version": 1, "paper": {"title": "x"},
     "claims": [{"reported_value": 0.9, "confirmed": "yes"}]},
    {"export_version": 1, "paper": {"title": "x"},
     "claims": [{"reported_value": 0.9,
                 "artifacts": [{"title": "r", "meta": "junk"}]}]},
    ["not", "an", "object"],
])
def test_import_junk_bundles_422(client, payload):
    r = client.post("/papers/import", json=payload)
    assert r.status_code == 422, r.text


def test_import_non_json_and_empty_body_422(client):
    r = client.post("/papers/import", content=b"not json {",
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 422, r.text
    r = client.post("/papers/import", content=b"",
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 422, r.text


def test_import_over_size_cap_413(client, monkeypatch):
    monkeypatch.setattr(settings, "max_upload_mb", 0.000001)
    r = client.post("/papers/import", json={
        "export_version": 1,
        "paper": {"title": f"{MARKER} Too Big", "full_text": "x" * 500},
        "claims": []})
    assert r.status_code == 413, r.text


def test_import_requires_api_key_when_configured(client, monkeypatch):
    monkeypatch.setattr(settings, "api_key", "second-audit-test-key")
    bundle = {"export_version": 1,
              "paper": {"title": f"{MARKER} Auth Import Study",
                        "full_text": f"{MARKER} auth import body."},
              "claims": []}
    r = client.post("/papers/import", json=bundle)
    assert r.status_code == 401, r.text
    r = client.post("/papers/import", json=bundle,
                    headers={"X-API-Key": "second-audit-test-key"})
    assert r.status_code == 201, r.text
    assert r.json()["imported_claims"] == 0


# ------------------------------------------------------------ pagination
def test_list_pagination_limit_offset_and_total_header(client):
    ids = [create_text(client, f"{MARKER} Page Item {i}",
                       f"{MARKER} page body {i}.")["id"]
           for i in range(3)]
    params = {"q": f"{MARKER} Page Item", "sort": "oldest"}

    r = client.get("/papers", params=params)
    assert r.status_code == 200, r.text
    assert [p["id"] for p in r.json()] == ids  # default: all, as before
    assert r.headers["x-total-count"] == "3"

    r = client.get("/papers", params={**params, "limit": 2})
    assert [p["id"] for p in r.json()] == ids[:2]
    assert r.headers["x-total-count"] == "3"

    r = client.get("/papers", params={**params, "limit": 2, "offset": 2})
    assert [p["id"] for p in r.json()] == ids[2:]
    assert r.headers["x-total-count"] == "3"

    r = client.get("/papers", params={**params, "offset": 99})
    assert r.json() == []
    assert r.headers["x-total-count"] == "3"


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 201},
                                    {"offset": -1}])
def test_list_pagination_invalid_params_422(client, params):
    assert client.get("/papers", params=params).status_code == 422


# ------------------------------------------------------------ config docs
def test_env_example_documents_all_settings():
    path = os.path.join(os.path.dirname(__file__), "..", "..",
                        ".env.example")
    with open(path) as fh:
        text = fh.read()
    for name in ("RRE_MAX_REPO_MB", "RRE_CPU_SECONDS_LIMIT",
                 "RRE_MAX_PARALLEL_SEEDS", "RRE_QUEUE_WORKERS",
                 "RRE_OCR_LANGUAGE", "RRE_MAX_UPLOAD_MB",
                 "RRE_CORS_ORIGINS"):
        assert name in text, name
    assert settings.max_upload_mb == 25
