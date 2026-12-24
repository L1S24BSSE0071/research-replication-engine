from types import SimpleNamespace

from app.services.environment import build_environment, pinned_requirements
from app.services.reimplementation import generate_experiment
from app.services.report import build_report, report_markdown
from app.services.runner import run_experiment


def test_demo_experiment_runs_across_seeds():
    script, assumptions = generate_experiment(None, "demo")
    assert assumptions
    results = run_experiment(script, [0, 1, 2], timeout=60)
    assert len(results) == 3
    assert all(0.85 < r["value"] <= 1.0 for r in results)


def test_runner_survives_crashing_script():
    assert run_experiment("raise SystemExit(3)", [0], timeout=30) == []


def test_environment_is_pinned():
    env = build_environment()
    assert "FROM python:3.12-slim" in env["dockerfile"]
    assert "scikit-learn==" in pinned_requirements()


def test_report_markdown_contains_verdict_and_assumptions():
    paper = SimpleNamespace(id=1, title="Demo", arxiv_id=None, source="demo")
    claim = SimpleNamespace(dataset="Breast Cancer Wisconsin", method="Random Forest",
                            metric="accuracy", reported_value=0.97, unit="fraction",
                            confirmed=True)
    run = SimpleNamespace(id=1, status="completed", verdict="Replicated",
                          claimed_value=0.97, mean=0.968, std=0.004,
                          ci_low=0.964, ci_high=0.972,
                          results=[{"seed": 0, "value": 0.968}],
                          assumptions=["Split assumed 75/25."],
                          environment=build_environment(), notes="Matches.")
    md = report_markdown(build_report(paper, claim, run, []))
    assert "Verdict: Replicated" in md
    assert "Split assumed 75/25." in md
    assert "executed experiments and statistics" in md
