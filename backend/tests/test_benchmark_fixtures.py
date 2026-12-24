"""Schema/consistency checks for benchmark/fixtures.json.

Fast and offline: this only validates the fixture file so CI catches a
malformed benchmark set. It never executes an experiment; running the
benchmark itself is benchmark/run_benchmark.py.
"""
import json
from pathlib import Path

FIXTURES_PATH = Path(__file__).resolve().parents[2] / "benchmark" / "fixtures.json"

ALLOWED_VERDICTS = {
    "Replicated",
    "Partially Replicated",
    "Not Replicated",
    "Not Reproducible",
}
ALLOWED_UNITS = {"fraction", "percent", "raw"}
# Datasets/methods the engine can reimplement offline (scikit-learn bundled).
OFFLINE_DATASETS = {"Breast Cancer Wisconsin", "Iris", "Digits", "Wine"}
OFFLINE_METHODS = {
    "Random Forest",
    "Logistic Regression",
    "SVM",
    "k-NN",
    "Gradient Boosting",
    "Naive Bayes",
}


def load_fixtures():
    data = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))
    fixtures = data["fixtures"] if isinstance(data, dict) else data
    assert isinstance(fixtures, list)
    return fixtures


def assert_claim_shape(claim):
    assert isinstance(claim, dict)
    assert isinstance(claim["metric"], str) and claim["metric"].strip()
    assert isinstance(claim["reported_value"], (int, float))
    assert not isinstance(claim["reported_value"], bool)
    assert claim["unit"] in ALLOWED_UNITS
    if claim["unit"] == "fraction":
        assert 0 < claim["reported_value"] <= 1
    if claim["unit"] == "percent":
        assert 0 < claim["reported_value"] <= 100
    for optional in ("dataset", "method"):
        if optional in claim:
            assert isinstance(claim[optional], str) and claim[optional].strip()


def test_fixtures_file_has_at_least_eight_fixtures():
    assert len(load_fixtures()) >= 8


def test_fixture_schema_and_unique_ids():
    fixtures = load_fixtures()
    ids = [f["id"] for f in fixtures]
    assert len(ids) == len(set(ids)), "fixture ids must be unique"
    for fixture in fixtures:
        assert isinstance(fixture["id"], str) and fixture["id"].strip()
        assert isinstance(fixture["title"], str) and fixture["title"].strip()
        assert isinstance(fixture["text"], str) and len(fixture["text"]) >= 80
        assert isinstance(fixture["expected_claims"], list)
        assert fixture["expected_claims"], "each fixture needs expected claims"
        for claim in fixture["expected_claims"]:
            assert_claim_shape(claim)
        assert_claim_shape(fixture["claim_to_replicate"])
        assert isinstance(fixture["replicate"], bool)
        expected = fixture["expected_verdict_in"]
        assert isinstance(expected, list) and expected
        assert set(expected) <= ALLOWED_VERDICTS


def test_claim_to_replicate_is_an_expected_claim():
    for fixture in load_fixtures():
        target = fixture["claim_to_replicate"]
        assert any(
            claim["metric"] == target["metric"]
            and claim["reported_value"] == target["reported_value"]
            and claim["unit"] == target["unit"]
            for claim in fixture["expected_claims"]
        ), f"{fixture['id']}: claim_to_replicate must appear in expected_claims"


def test_replicable_fixtures_are_offline_runnable():
    for fixture in load_fixtures():
        if not fixture["replicate"]:
            continue
        target = fixture["claim_to_replicate"]
        assert target["dataset"] in OFFLINE_DATASETS, fixture["id"]
        assert target["method"] in OFFLINE_METHODS, fixture["id"]
        assert target["unit"] == "fraction", fixture["id"]


def test_benchmark_composition():
    fixtures = load_fixtures()
    inflated = [
        f for f in fixtures
        if f["replicate"] and f["claim_to_replicate"]["reported_value"] >= 0.999
    ]
    assert len(inflated) >= 2, "need at least two inflated-claim fixtures"
    for fixture in inflated:
        assert "Replicated" not in fixture["expected_verdict_in"], fixture["id"]
        assert set(fixture["expected_verdict_in"]) <= {
            "Partially Replicated", "Not Replicated"}

    extraction_only = [f for f in fixtures if not f["replicate"]]
    assert extraction_only, "need at least one extraction-only fixture"
    assert any(
        claim["unit"] == "percent"
        for fixture in extraction_only
        for claim in fixture["expected_claims"]
    ), "extraction-only fixtures should exercise percent claims"

    realistic = [
        f for f in fixtures
        if f["replicate"] and f["claim_to_replicate"]["reported_value"] < 0.999
    ]
    assert len(realistic) >= 4
    for fixture in realistic:
        assert "Replicated" in fixture["expected_verdict_in"], fixture["id"]
