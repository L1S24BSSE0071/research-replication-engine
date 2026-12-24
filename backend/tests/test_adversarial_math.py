"""Adversarial math/parsing regressions.

Each case is an input that previously produced a wrong verdict, a
wrong number, or an exception: wide-CI false replications, normal
1.96 intervals on 2 seeds, bool-as-number, float overflow, percent
magnitudes in JSON, suffix numbers captured as values (BLEU-4 -> 4),
leading-decimal/exponent tokens, tiny values rounded to zero, and
percentage-point deviation for non-ratio metrics.
"""
import math
import time
from types import SimpleNamespace

import pytest

from app.services.claim_values import (is_ratio_metric, junk_reason,
                                       normalise_value)
from app.services.extraction import dedupe_and_rank, extract_claims_heuristic
from app.services.paper_report import aggregate
from app.services.report import build_report, report_markdown
from app.services.runner import _TailCapture, parse_metric_output, run_experiment
from app.services.verdict import (NOT_REPLICATED, NOT_REPRODUCIBLE, PARTIALLY,
                                  REPLICATED, judge, summarise, t_critical_95)


# ------------------------------------------------------------------ verdict
def test_wide_ci_alone_does_not_replicate():
    # Mean 0.80 vs claim 0.90 (11% off) but the df=1 interval is huge
    # and covers the claim: not a replication.
    out = judge(0.90, [0.10, 1.50])
    assert out["ci_low"] <= 0.90 <= out["ci_high"]
    assert out["verdict"] == NOT_REPLICATED
    assert "too far away" in out["reason"]


def test_in_ci_within_partial_band_replicates():
    # Mean 0.86 vs claim 0.90: outside the 2% band, inside the 6%
    # partial band and inside the CI.
    out = judge(0.90, [0.82, 0.90])
    assert out["verdict"] == REPLICATED
    assert "confidence interval" in out["reason"]


def test_t_critical_by_degrees_of_freedom():
    assert t_critical_95(1) == pytest.approx(12.706)
    assert t_critical_95(2) == pytest.approx(4.303)
    assert t_critical_95(4) == pytest.approx(2.776)
    assert t_critical_95(30) == pytest.approx(2.042)
    assert 1.96 < t_critical_95(120) < 1.99
    # Two seeds: half-width uses t(df=1), not 1.96.
    s = summarise([0.0, 1.0])
    half = 12.706 * s["std"] / math.sqrt(2)
    assert s["ci_high"] - s["mean"] == pytest.approx(half)


def test_single_run_has_no_ci():
    s = summarise([0.5])
    assert s["mean"] == 0.5 and s["ci_low"] is None and s["ci_high"] is None
    out = judge(0.5, [0.5])
    assert out["verdict"] == REPLICATED
    assert out["ci_low"] is None and "single run" in out["reason"]


def test_tolerance_boundary_epsilon():
    # Exactly on the 2% edge in decimal; binary rounding must not fail it.
    assert judge(1.0, [1.02, 1.02])["verdict"] == REPLICATED
    assert judge(1.0, [1.06, 1.06])["verdict"] == PARTIALLY
    # Genuinely past the edge still fails the tighter band.
    assert judge(1.0, [1.0201, 1.0201])["verdict"] == PARTIALLY


def test_partial_wording_is_direction_aware():
    below = judge(0.90, [0.855, 0.855])
    assert below["verdict"] == PARTIALLY and "optimistic" in below["reason"]
    above = judge(0.90, [0.945, 0.945])
    assert above["verdict"] == PARTIALLY
    assert "exceeds" in above["reason"] and "optimistic" not in above["reason"]


@pytest.mark.parametrize("claimed", [True, False, "0.9", None, [0.9],
                                     float("nan"), float("inf"), 10 ** 400])
def test_non_number_claimed_is_not_reproducible(claimed):
    assert judge(claimed, [0.9, 0.91])["verdict"] == NOT_REPRODUCIBLE


def test_bool_and_string_values_are_not_runs():
    assert judge(0.9, [True, True])["verdict"] == NOT_REPRODUCIBLE
    assert judge(0.9, ["0.9", None, float("nan")])["verdict"] \
        == NOT_REPRODUCIBLE
    assert judge(1.0, [True, 1.0, 1.0])["n"] == 2


def test_extreme_finite_values_never_raise():
    assert judge(1e308, [1e308, 1e308])["verdict"] == REPLICATED
    assert judge(-1e308, [1e308, 1e308])["verdict"] == NOT_REPLICATED
    out = judge(0.9, [1.7e308, -1.7e308])
    assert out["verdict"] == NOT_REPLICATED
    assert all(math.isfinite(out[k])
               for k in ("mean", "std", "ci_low", "ci_high"))
    s = summarise([1e308, 1e308])
    assert s["mean"] == 1e308 and s["std"] == 0.0
    assert judge(0.9, [10 ** 400])["verdict"] == NOT_REPRODUCIBLE


# ------------------------------------------------------------------- runner
@pytest.mark.parametrize("stdout,metric,expected", [
    ("accuracy: .93", "accuracy", 0.93),
    ("accuracy: 9.32e1%", "accuracy", 0.932),
    ("accuracy: 9.32e-1", "accuracy", 0.932),
    ("accuracy: +93.2%", "accuracy", 0.932),
    ("accuracy: -0.5", "accuracy", -0.5),
    ("accuracy - 0.93", "accuracy", 0.93),
    ("accuracy of .93", "", 0.93),
    ("rmse: 1.2e3", "rmse", 1200.0),
    ("mae: -.5e-2", "mae", -0.005),
    ("f1_score: .91", "f1-score", 0.91),
    ("error rate: 5.9%", "error-rate", 0.059),
    ("BLEU-4: 0.32", "bleu-4", 0.32),
    ("mAP@0.5: 0.42", "map@0.5", 0.42),
])
def test_parse_numeric_grammar(stdout, metric, expected):
    assert parse_metric_output(stdout, metric) == pytest.approx(expected)


@pytest.mark.parametrize("stdout,metric", [
    ("inaccuracy: 0.5", "accuracy"),      # word-boundary metric name
    ("accuracyy: 0.5", "accuracy"),
    ("BLEU-4: 0.32", "bleu"),             # suffix 4 is not the value
    ("mAP@0.5: 0.42", "map"),             # IoU threshold is not the value
    ("accuracy: nan", "accuracy"),
    ("accuracy: inf", "accuracy"),
])
def test_parse_rejects_false_matches(stdout, metric):
    assert parse_metric_output(stdout, metric) is None


def test_parse_json_percent_conversion_and_bool_rejection():
    assert parse_metric_output(
        '{"metric": "accuracy", "value": 93.2}', "accuracy") \
        == pytest.approx(0.932)
    assert parse_metric_output(
        '{"metric": "accuracy", "value": "93.2%"}', "accuracy") \
        == pytest.approx(0.932)
    # Non-ratio JSON values keep raw magnitude.
    assert parse_metric_output(
        '{"metric": "rmse", "value": 12.5}', "rmse") == 12.5
    # JSON true is not 1.0; an earlier valid line still counts.
    assert parse_metric_output(
        '{"metric": "accuracy", "value": true}', "accuracy") is None
    assert parse_metric_output(
        '{"value": 0.9}\n{"metric": "accuracy", "value": true}',
        "accuracy") == pytest.approx(0.9)
    # A different metric's JSON line is not this claim's result.
    assert parse_metric_output(
        '{"metric": "rmse", "value": 12.5}\naccuracy: 0.9',
        "accuracy") == pytest.approx(0.9)


def test_tail_capture_is_bounded():
    cap = _TailCapture(limit=100)
    cap.append(b"x" * 500)
    cap.append(b"accuracy: 0.93")
    text = cap.text()
    assert len(text) <= 100 and text.endswith("accuracy: 0.93")


def test_runner_bounded_output_and_timeout():
    script = ("print('x' * 2_000_000)\n"
              "print('{\"metric\": \"accuracy\", \"value\": 93.2}')\n")
    results = run_experiment(script, [0], timeout=60, metric="accuracy")
    assert results == [{"seed": 0, "value": pytest.approx(0.932)}]

    start = time.monotonic()
    assert run_experiment("import time; time.sleep(30)", [0],
                          timeout=1) == []
    assert time.monotonic() - start < 10


def test_runner_grandchild_holding_pipe_does_not_hang():
    script = ("import subprocess, sys\n"
              "subprocess.Popen([sys.executable, '-c',"
              " 'import time; time.sleep(5)'])\n"
              "print('{\"metric\": \"accuracy\", \"value\": 0.9}')\n")
    start = time.monotonic()
    results = run_experiment(script, [0], timeout=30, metric="accuracy")
    assert results and results[0]["value"] == pytest.approx(0.9)
    assert time.monotonic() - start < 4.5


# --------------------------------------------------------------- extraction
@pytest.mark.parametrize("text,metric,value", [
    ("Our SVM achieved an accuracy of .9407 on the test set.",
     "accuracy", 0.9407),
    ("Our SVM achieved an accuracy of 9.407e-1 on the test set.",
     "accuracy", 0.9407),
    ("Our model reached .94% error rate on the test set.",
     "error-rate", 0.0094),
    ("The Transformer achieved a BLEU-4 score of .32 on the test set.",
     "bleu-4", 0.32),
    ("Our detector achieved mAP@0.5 of .42 on the test set.",
     "map@0.5", 0.42),
    ("Our SVM achieved an accuracy of 0% on the test set.",
     "accuracy", 0.0),
    ("Our model achieved an RMSE of 1.2e3 on the test set.",
     "rmse", 1200.0),
])
def test_heuristic_number_tokens(text, metric, value):
    claims = extract_claims_heuristic(text)
    assert [(c["metric"], c["reported_value"]) for c in claims] \
        == [(metric, pytest.approx(value))]


def test_dedupe_cap_guard():
    claim = {"metric": "accuracy", "reported_value": 0.9,
             "unit": "fraction", "method": "SVM", "dataset": "",
             "conditions": "", "confidence": 0.8,
             "source_text": "SVM achieved an accuracy of 0.9"}
    assert dedupe_and_rank([dict(claim)], cap=-1) == []
    assert dedupe_and_rank([dict(claim)], cap=0) == []
    assert len(dedupe_and_rank([dict(claim)], cap=None)) == 1
    assert len(dedupe_and_rank([dict(claim)], cap="lots")) == 1
    assert dedupe_and_rank(None) == []


# -------------------------------------------------------------- claim values
def test_percent_leading_decimal_in_source():
    assert normalise_value("error-rate", 0.94, "percent",
                           "error rate of .94%") == (0.0094, "fraction")
    assert normalise_value("accuracy", 0.9407, "percent",
                           "accuracy of 9.407e1%") == (0.9407, "fraction")


def test_tiny_values_are_preserved():
    assert normalise_value("error-rate", 1e-7, "fraction") \
        == (1e-7, "fraction")
    assert normalise_value("error-rate", 0.0001, "percent",
                           "error rate of 0.0001%") == (1e-6, "fraction")
    value, _ = normalise_value("accuracy", 0.123456789, "fraction")
    assert value == pytest.approx(0.123456789)


def test_ratio_variants_and_exact_zero():
    assert is_ratio_metric("BLEU-4") and is_ratio_metric("mAP@0.5")
    assert is_ratio_metric("mAP@0.5:0.95") and is_ratio_metric("ROUGE-L")
    assert not is_ratio_metric("rmse") and not is_ratio_metric("mapping")
    assert normalise_value("bleu-4", 32, "percent") == (0.32, "fraction")
    assert normalise_value("map@0.5", 0.42, "fraction") == (0.42, "fraction")
    assert normalise_value("accuracy", 0, "percent") == (0.0, "fraction")
    assert normalise_value("error-rate", 0, "fraction") == (0.0, "fraction")
    assert normalise_value("accuracy", True, "fraction") is None
    # Exact 0 survives as an explicit headline, not as method-less junk.
    assert junk_reason({"metric": "accuracy", "reported_value": 0.0,
                        "method": "SVM",
                        "source_text": "SVM achieved an accuracy of 0%"}) \
        is None
    assert junk_reason({"metric": "accuracy", "reported_value": 0.0,
                        "method": "", "source_text": ""})


def test_non_ratio_unit_forced_raw():
    assert normalise_value("rmse", 12.5, "percent") == (12.5, "raw")
    assert normalise_value("rmse", 0.5, "fraction") == (0.5, "raw")


# ------------------------------------------------------------- paper report
def _aggregate_one(claim, run):
    claim = {"id": 1, "confirmed": True, "dataset": "", "method": "SVM",
             "source_text": "", **claim}
    run = {"id": 1, "status": "completed", "verdict": REPLICATED,
           "std": 0.01, "ci_low": None, "ci_high": None, **run}
    return aggregate([claim], {1: [run]})


def test_deviation_points_only_for_ratio_metrics():
    # RMSE mislabelled "percent" still has no percentage points.
    agg = _aggregate_one(
        {"metric": "rmse", "reported_value": 12.0, "unit": "percent"},
        {"claimed_value": 12.0, "mean": 10.0})
    assert agg["claims"][0]["unit"] == "raw"
    assert agg["claims"][0]["deviation_points"] is None
    assert agg["mean_deviation_points"] is None

    # Ratio claim: claimed and mean both canonicalised to fractions
    # (pre-rule percent magnitudes on either side).
    agg = _aggregate_one(
        {"metric": "accuracy", "reported_value": 94.07, "unit": "percent"},
        {"claimed_value": 94.07, "mean": 93.07})
    assert agg["claims"][0]["deviation_points"] == pytest.approx(1.0)

    agg = _aggregate_one(
        {"metric": "bleu-4", "reported_value": 0.32, "unit": "fraction"},
        {"claimed_value": 0.32, "mean": 0.30})
    assert agg["claims"][0]["deviation_points"] == pytest.approx(2.0)


def test_report_markdown_single_run_no_ci():
    paper = SimpleNamespace(id=1, title="Demo", arxiv_id=None, source="demo")
    claim = SimpleNamespace(dataset="Iris", method="SVM", metric="accuracy",
                            reported_value=0.9, unit="fraction",
                            confirmed=True)
    run = SimpleNamespace(id=1, status="completed", verdict=REPLICATED,
                          claimed_value=0.9, mean=0.9, std=0.0,
                          ci_low=None, ci_high=None,
                          results=[{"seed": 0, "value": 0.9}],
                          assumptions=[], environment={}, notes="ok")
    md = report_markdown(build_report(paper, claim, run, []))
    assert "single run; no confidence interval" in md


def test_llm_extraction_skips_malformed_items(monkeypatch):
    import json as _json
    from app.services import extraction as ex
    payload = _json.dumps([
        None, "junk", {"reported_value": "0.9"},
        {"reported_value": True},
        {"dataset": ["x"], "method": "SVM", "metric": "accuracy",
         "reported_value": 0.93, "unit": "fraction",
         "source_text": "SVM accuracy was 0.93."},
    ])
    monkeypatch.setattr(ex.llm_svc, "chat", lambda *a, **k: payload)
    claims = ex.extract_claims_llm("SVM accuracy was 0.93 on Iris.")
    assert len(claims) == 1 and claims[0]["method"] == "SVM"
    assert claims[0]["dataset"] == ""  # non-string coerced to empty, not repr


def test_heuristic_extraction_scales_near_linearly():
    import time
    from app.services.extraction import extract_claims_heuristic
    sentence = "Random Forest achieved 94.07% accuracy on the Iris dataset. "
    small = sentence * 500
    large = sentence * 2000
    t0 = time.perf_counter(); extract_claims_heuristic(small)
    t_small = time.perf_counter() - t0
    t0 = time.perf_counter(); extract_claims_heuristic(large)
    t_large = time.perf_counter() - t0
    assert t_large < max(8 * t_small, t_small + 2.0)
