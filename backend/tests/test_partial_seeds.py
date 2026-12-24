"""Partial-seed flagging: a run that completed fewer seeds than its
config requested (e.g. NSL-KDD 2 of 5) must say so wherever its
mean/CI/verdict is shown, in verdict, report, paper report, and the
run serializer.  Legacy runs with no recorded seeds never flag.
"""
from types import SimpleNamespace

import pytest

from app.database import SessionLocal
from app.models import Run
from app.serializers import run_dict
from app.services.paper_report import aggregate, paper_report_markdown
from app.services.report import build_report, report_markdown
from app.services.verdict import REPLICATED, judge, seed_completion

PARTIAL_2_OF_5 = "PARTIAL: based on 2 of 5 seeds (3 failed/timed out); " \
                 "mean/CI use completed seeds only"
FLAG_2_OF_5 = "⚠ Partial: 2 of 5 seeds completed"


# ------------------------------------------------------------------ judge
def test_judge_partial_seeds_flagged_prominently():
    out = judge(0.99, [0.988, 0.992], expected_seeds=5)
    assert out["verdict"] == REPLICATED  # verdict still computed
    assert out["seeds_completed"] == 2
    assert out["seeds_expected"] == 5
    assert out["partial_seeds"] is True
    assert PARTIAL_2_OF_5 in out["reason"]


def test_judge_full_seeds_not_flagged():
    out = judge(0.99, [0.988, 0.992, 0.990, 0.991, 0.989],
                expected_seeds=5)
    assert (out["seeds_completed"], out["seeds_expected"],
            out["partial_seeds"]) == (5, 5, False)
    assert "PARTIAL" not in out["reason"]


def test_judge_without_expected_seeds_back_compat_defaults():
    out = judge(0.99, [0.988, 0.992])
    assert (out["seeds_completed"], out["seeds_expected"],
            out["partial_seeds"]) == (2, None, False)
    assert "PARTIAL" not in out["reason"]


def test_judge_expected_seeds_accepts_seed_list():
    out = judge(0.99, [0.988, 0.992], expected_seeds=[0, 1, 2, 3, 4])
    assert out["seeds_expected"] == 5 and out["partial_seeds"] is True
    assert PARTIAL_2_OF_5 in out["reason"]


def test_judge_no_completed_seeds_still_flagged():
    out = judge(0.99, [], expected_seeds=5)
    assert out["mean"] is None
    assert (out["seeds_completed"], out["seeds_expected"],
            out["partial_seeds"]) == (0, 5, True)
    assert "PARTIAL: based on 0 of 5 seeds (5 failed/timed out)" \
        in out["reason"]


@pytest.mark.parametrize("expected", [0, -3, "5", True, 2.5, []])
def test_judge_unusable_expected_seeds_never_flags(expected):
    out = judge(0.99, [0.988, 0.992], expected_seeds=expected)
    assert out["seeds_expected"] is None
    assert out["partial_seeds"] is False
    assert "PARTIAL" not in out["reason"]


def test_seed_completion_derivation():
    results = [{"seed": 0, "value": 0.99}, {"seed": 1, "value": 0.98}]
    assert seed_completion(results, {"seeds": [0, 1, 2, 3, 4]}) == {
        "seeds_completed": 2, "seeds_expected": 5, "partial_seeds": True}
    assert seed_completion(results, {"seeds": 2})["partial_seeds"] is False
    for config in ({}, None, {"seeds": []}, {"seeds": "many"}):
        out = seed_completion(results, config)
        assert out["seeds_completed"] == 2
        assert out["seeds_expected"] is None
        assert out["partial_seeds"] is False


# ----------------------------------------------------------------- report
def _report_run(**overrides):
    run = SimpleNamespace(
        id=1, status="completed", verdict="Replicated", mode="reimplement",
        config={"seeds": [0, 1, 2, 3, 4]}, logs="", claimed_value=0.99,
        mean=0.990, std=0.003, ci_low=0.963, ci_high=1.017,
        results=[{"seed": 0, "value": 0.988},
                 {"seed": 1, "value": 0.992}],
        assumptions=[], environment={}, notes="ok")
    for key, value in overrides.items():
        setattr(run, key, value)
    return run


def _build(run):
    paper = SimpleNamespace(id=1, title="NSL-KDD paper", arxiv_id=None,
                            source="text")
    claim = SimpleNamespace(dataset="NSL-KDD", method="Random Forest",
                            metric="accuracy", reported_value=0.99,
                            unit="fraction", confirmed=True)
    return build_report(paper, claim, run, [])


def test_report_partial_flagged_on_verdict_and_summary():
    report = _build(_report_run())
    run = report["run"]
    assert (run["seeds_completed"], run["seeds_expected"],
            run["partial_seeds"]) == (2, 5, True)
    md = report_markdown(report)
    assert f"**Verdict: Replicated** — {FLAG_2_OF_5}" in md
    summary = [line for line in md.splitlines()
               if line.startswith("Mean ")][0]
    assert "95% CI" in summary and FLAG_2_OF_5 in summary


def test_report_full_and_legacy_runs_not_flagged():
    full = _report_run(results=[{"seed": s, "value": 0.99}
                                for s in range(5)])
    report = _build(full)
    assert report["run"]["partial_seeds"] is False
    assert "Partial" not in report_markdown(report)

    legacy = _report_run()
    del legacy.config  # pre-config rows / bare namespaces
    report = _build(legacy)
    assert report["run"]["seeds_completed"] == 2
    assert report["run"]["seeds_expected"] is None
    assert report["run"]["partial_seeds"] is False
    assert "Partial" not in report_markdown(report)


def test_report_zero_completed_seeds_flagged():
    report = _build(_report_run(results=[], mean=None, std=None,
                                ci_low=None, ci_high=None,
                                verdict="Not Reproducible"))
    assert report["run"]["partial_seeds"] is True
    md = report_markdown(report)
    assert "⚠ Partial: 0 of 5 seeds completed" in md


# ------------------------------------------------------------- serializer
def _serializer_run(**overrides):
    run = SimpleNamespace(
        id=1, claim_id=1, status="completed", experiment="reimplement",
        mode="reimplement", verdict="Replicated", claimed_value=0.99,
        mean=0.990, std=0.003, ci_low=0.963, ci_high=1.017,
        results=[{"seed": 0, "value": 0.988},
                 {"seed": 1, "value": 0.992}],
        assumptions=[], environment={}, config={"seeds": [0, 1, 2, 3, 4]},
        progress={}, logs="", notes="ok", created_at=None,
        started_at=None, finished_at=None)
    for key, value in overrides.items():
        setattr(run, key, value)
    return run


def test_run_dict_partial_full_and_legacy():
    out = run_dict(_serializer_run())
    assert (out["seeds_completed"], out["seeds_expected"],
            out["partial_seeds"]) == (2, 5, True)

    out = run_dict(_serializer_run(
        results=[{"seed": s, "value": 0.99} for s in range(5)]))
    assert (out["seeds_completed"], out["partial_seeds"]) == (5, False)

    out = run_dict(_serializer_run(config={}))
    assert out["seeds_expected"] is None
    assert out["partial_seeds"] is False


# ------------------------------------------------------------ paper report
def _claim(claim_id=1):
    return {"id": claim_id, "confirmed": True, "dataset": "NSL-KDD",
            "method": "Random Forest", "metric": "accuracy",
            "reported_value": 0.99, "unit": "fraction", "source_text": ""}


def _verdict_run(run_id=1, results=None, config=None, **overrides):
    run = {"id": run_id, "status": "completed", "verdict": REPLICATED,
           "claimed_value": 0.99, "mean": 0.990, "std": 0.003,
           "ci_low": 0.963, "ci_high": 1.017,
           "results": [{"seed": 0, "value": 0.988},
                       {"seed": 1, "value": 0.992}]
           if results is None else results,
           "config": {"seeds": [0, 1, 2, 3, 4]} if config is None else config}
    run.update(overrides)
    return run


def _paper_markdown(agg):
    return paper_report_markdown(
        {"paper": {"title": "NSL-KDD paper"}, **agg})


def test_paper_report_partial_entry_one_liner_and_table():
    agg = aggregate([_claim()], {1: [_verdict_run()]})
    entry = agg["claims"][0]
    assert (entry["seeds_completed"], entry["seeds_expected"],
            entry["partial_seeds"]) == (2, 5, True)
    assert agg["one_liner"].endswith("; ⚠ 1 claim on partial seeds")
    md = _paper_markdown(agg)
    assert agg["one_liner"] in md
    assert f"0.9900 {FLAG_2_OF_5}" in md  # mean cell in the table
    assert "includes 1 partial-seed claim" in md  # mean-deviation line


def test_paper_report_full_and_legacy_not_flagged():
    full = _verdict_run(results=[{"seed": s, "value": 0.99}
                                 for s in range(5)])
    agg = aggregate([_claim()], {1: [full]})
    assert agg["claims"][0]["partial_seeds"] is False
    assert "partial" not in agg["one_liner"]
    assert "⚠ Partial" not in _paper_markdown(agg)

    legacy = _verdict_run()
    del legacy["results"], legacy["config"]  # rows loaded without them
    agg = aggregate([_claim()], {1: [legacy]})
    entry = agg["claims"][0]
    assert (entry["seeds_completed"], entry["seeds_expected"],
            entry["partial_seeds"]) == (0, None, False)
    assert "partial" not in agg["one_liner"]


def test_paper_report_flag_follows_verdict_run_not_rerun():
    # Partial verdict + full-looking re-run in flight: still flagged.
    rerun = _verdict_run(run_id=2, status="running", verdict="",
                         mean=None)
    agg = aggregate([_claim()], {1: [_verdict_run(), rerun]})
    assert agg["claims"][0]["partial_seeds"] is True

    # Full verdict + partial re-run in flight: not flagged.
    full = _verdict_run(results=[{"seed": s, "value": 0.99}
                                 for s in range(5)])
    agg = aggregate([_claim()], {1: [full, rerun]})
    assert agg["claims"][0]["partial_seeds"] is False
    assert "partial" not in agg["one_liner"]


def test_paper_report_endpoint_loads_results_and_config(client):
    paper_id = client.post(
        "/papers", json={"title": "Partial seeds paper",
                         "text": "Some paper text."}).json()["id"]
    claim_id = client.post(
        f"/papers/{paper_id}/claims",
        json={"dataset": "NSL-KDD", "method": "Random Forest",
              "metric": "accuracy", "reported_value": 0.99,
              "unit": "fraction", "confirmed": True}).json()["id"]
    db = SessionLocal()
    try:
        db.add(Run(claim_id=claim_id, status="completed",
                   verdict="Replicated", mode="reimplement",
                   claimed_value=0.99, mean=0.990, std=0.003,
                   ci_low=0.963, ci_high=1.017,
                   results=[{"seed": 0, "value": 0.988},
                            {"seed": 1, "value": 0.992}],
                   assumptions=[], environment={},
                   config={"seeds": [0, 1, 2, 3, 4]},
                   progress={}, logs="", notes=""))
        db.commit()
    finally:
        db.close()

    body = client.get(f"/papers/{paper_id}/report").json()
    entry = body["claims"][0]
    assert (entry["seeds_completed"], entry["seeds_expected"],
            entry["partial_seeds"]) == (2, 5, True)
    assert "⚠ 1 claim on partial seeds" in body["one_liner"]
    md = client.get(f"/papers/{paper_id}/report/markdown").text
    assert FLAG_2_OF_5 in md
