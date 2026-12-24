from app.services.demo import DEMO_TEXT
from app.services.extraction import extract_claims, extract_claims_heuristic
from app.services.ingestion import normalise_arxiv_id


def test_heuristic_extracts_demo_claim():
    claims = extract_claims_heuristic(DEMO_TEXT)
    assert claims
    top = claims[0]
    assert top["metric"] == "accuracy"
    assert top["reported_value"] == 0.97
    assert top["dataset"] == "Breast Cancer Wisconsin"
    assert top["method"] == "Random Forest"


def test_heuristic_percent_claim():
    claims = extract_claims_heuristic(
        "Our CNN reaches 94.2% accuracy on CIFAR-10, with an F1-score of 0.91.")
    values = {(c["metric"], c["reported_value"], c["unit"]) for c in claims}
    assert ("accuracy", 0.942, "fraction") in values  # canonical form
    assert ("f1-score", 0.91, "fraction") in values


def test_heuristic_dedupes_and_ignores_noise():
    text = "accuracy of 0.90. Later, accuracy of 0.90 again. No metrics here."
    assert len(extract_claims_heuristic(text)) == 1
    assert extract_claims_heuristic("A purely theoretical paper.") == []


def test_extract_claims_falls_back_without_key(monkeypatch):
    from app.services import extraction
    monkeypatch.setattr(extraction.settings, "llm_api_key", "")
    claims, method = extract_claims(DEMO_TEXT)
    assert method == "heuristic" and claims


def test_arxiv_id_normalisation():
    assert normalise_arxiv_id("https://arxiv.org/abs/1706.03762v5") == "1706.03762"
    assert normalise_arxiv_id("1706.03762") == "1706.03762"
