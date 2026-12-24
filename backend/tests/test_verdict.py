from app.services.verdict import (NOT_REPLICATED, NOT_REPRODUCIBLE, PARTIALLY,
                                  REPLICATED, judge, summarise)


def test_replicated_within_tolerance():
    out = judge(0.97, [0.965, 0.972, 0.968, 0.970, 0.966])
    assert out["verdict"] == REPLICATED
    assert out["ci_low"] <= out["mean"] <= out["ci_high"]


def test_partially_replicated_optimistic_headline():
    out = judge(0.942, [0.891, 0.885, 0.897, 0.889, 0.893])
    assert out["verdict"] == PARTIALLY


def test_not_replicated_far_off():
    assert judge(0.99, [0.70, 0.71, 0.69])["verdict"] == NOT_REPLICATED


def test_not_reproducible_without_runs():
    out = judge(0.9, [])
    assert out["verdict"] == NOT_REPRODUCIBLE and out["mean"] is None


def test_summarise_single_value():
    s = summarise([0.5])
    assert s["mean"] == 0.5 and s["std"] == 0.0 and s["ci_low"] is None and s["ci_high"] is None
