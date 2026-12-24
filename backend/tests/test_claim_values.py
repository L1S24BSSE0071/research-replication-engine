"""Canonical value/unit normalisation + junk filtering.

Regression cases are the exact claims observed live on the user's
Breast Cancer Wisconsin paper: 0.9407 "percent", SVM 0.8/0.8744
"percent", Random Forest 1 "fraction", and two 0.17 "percent" rows.
"""
from app.services.claim_values import (canonical_claim, claimed_fraction,
                                       junk_reason, normalise_value)
from app.services.extraction import dedupe_and_rank, extract_claims_heuristic

BASE = {"dataset": "Breast Cancer Wisconsin", "metric": "accuracy",
        "conditions": "", "confidence": 0.85,
        "source_text": "Extracted by LLM; confirm before running."}


def test_observed_live_claims_collapse_to_canonical_headlines():
    observed = [
        dict(BASE, method="Random Forest", reported_value=0.9407,
             unit="percent",
             source_text="Random Forest achieved the highest accuracy "
                         "at 94.07%"),
        dict(BASE, method="SVM", reported_value=0.8, unit="percent"),
        dict(BASE, method="SVM", reported_value=0.8744, unit="percent"),
        dict(BASE, method="Random Forest", reported_value=1,
             unit="fraction"),
        dict(BASE, method="SVM", reported_value=0.17, unit="percent"),
        dict(BASE, method="", reported_value=0.17, unit="percent"),
    ]
    out = dedupe_and_rank(observed)
    # Perfect-score and 0.17 table junk dropped; duplicate SVM rows
    # (same method/metric/dataset, no distinguishing conditions)
    # collapse to one; everything stored as canonical fraction.
    assert [(c["method"], c["reported_value"], c["unit"]) for c in out] == [
        ("Random Forest", 0.9407, "fraction"),
        ("SVM", 0.8, "fraction"),
    ]


def test_normalise_printed_forms():
    assert normalise_value("accuracy", 94.07, "percent") == (0.9407, "fraction")
    assert normalise_value("accuracy", 0.9407, "fraction") == (0.9407, "fraction")
    # Label/magnitude mismatch, source printed the percent form.
    assert normalise_value("accuracy", 0.9407, "percent",
                           "accuracy at 94.07%") == (0.9407, "fraction")
    # Percent magnitude mislabelled as fraction.
    assert normalise_value("accuracy", 94.07, "fraction") == (0.9407, "fraction")
    # Genuine sub-1% value: source sentence carries the printed form.
    assert normalise_value("error-rate", 0.94, "percent",
                           "error rate of 0.94%") == (0.0094, "fraction")
    # Non-ratio metrics keep raw value/unit.
    assert normalise_value("rmse", 12.5, "raw") == (12.5, "raw")
    assert normalise_value("accuracy", 140, "percent") is None


def test_backward_compat_compare_old_rows():
    # Rows stored before canonicalisation compare correctly.
    assert claimed_fraction(0.9407, "percent", "accuracy",
                            "accuracy at 94.07%") == 0.9407
    assert claimed_fraction(94.07, "percent", "accuracy") == 0.9407
    canon = canonical_claim({"metric": "Accuracy", "reported_value": 94.07,
                             "unit": "%", "source_text": ""})
    assert canon == {"metric": "accuracy", "reported_value": 0.9407,
                     "unit": "fraction", "source_text": ""}


def test_junk_filters_and_explicit_headlines():
    assert junk_reason(dict(BASE, method="RF", reported_value=1.0,
                            unit="fraction"))
    assert junk_reason(dict(BASE, method="RF", reported_value=0.17,
                            unit="fraction"))
    # Explicit headline statements survive, even perfect/low ones.
    assert junk_reason(dict(
        BASE, method="RF", reported_value=1.0, unit="fraction",
        source_text="Random Forest achieved an accuracy of 100% on the "
                    "training set")) is None
    assert junk_reason(dict(
        BASE, method="RF", reported_value=0.17, unit="fraction",
        source_text="The model reached an accuracy of 0.17, barely above "
                    "chance")) is None
    # Error rate is lower-is-better: small values are plausible.
    assert junk_reason(dict(BASE, method="RF", metric="error-rate",
                            reported_value=0.05, unit="fraction")) is None


def test_distinct_conditions_and_datasets_survive():
    claims = [
        dict(BASE, method="SVM", reported_value=0.90, unit="fraction",
             conditions="80/20 split"),
        dict(BASE, method="SVM", reported_value=0.87, unit="fraction",
             conditions="10-fold cross-validation"),
        dict(BASE, method="SVM", reported_value=0.98, unit="fraction",
             dataset="Iris", conditions="80/20 split"),
    ]
    assert len(dedupe_and_rank(claims)) == 3


def test_methodless_accuracy_low_confidence():
    out = dedupe_and_rank([dict(BASE, method="", reported_value=0.9,
                                unit="fraction")])
    assert out and out[0]["confidence"] <= 0.4


def test_heuristic_percent_stored_as_fraction():
    claims = extract_claims_heuristic(
        "Our CNN reaches 94.2% accuracy on CIFAR-10, with an F1-score "
        "of 0.91.")
    values = {(c["metric"], c["reported_value"], c["unit"]) for c in claims}
    assert ("accuracy", 0.942, "fraction") in values
    assert ("f1-score", 0.91, "fraction") in values
