"""Heavy-dataset execution fixes.

Context: a live NSL-KDD Docker run finished only 2/5 seeds -- flat
300s per-seed timeout, every container re-downloading the 19 MB
dataset, and RF templates fitting 300 trees on 125,973 x ~122.
Pins: shared dataset cache (Docker volume + env, local shared dir),
row-scaled timeouts applied only without an explicit config timeout,
and n_estimators=100 tree templates.
"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.config import settings  # noqa: E402
from app.services import pipeline, runner  # noqa: E402
from app.services.datasets import (  # noqa: E402
    lookup_dataset,
    scaled_seed_timeout,
)
from app.services.reimplementation import (  # noqa: E402
    generate_template_experiment,
    resolve_method,
)


# ------------------------------------------------------- timeout scaling
def test_registry_rows_metadata():
    assert lookup_dataset("NSL-KDD")["approx_rows"] == 125973
    assert lookup_dataset("MNIST")["approx_rows"] == 70000
    assert lookup_dataset("KDD Cup 99")["approx_rows"] == 494021
    assert lookup_dataset("CIFAR-10")["approx_rows"] == 60000
    assert lookup_dataset("20 Newsgroups")["approx_rows"] == 18846
    assert lookup_dataset("California Housing")["approx_rows"] == 20640
    assert lookup_dataset("Iris")["approx_rows"] == 150


def test_scaled_seed_timeout_tiers():
    assert scaled_seed_timeout(300, "Iris") == 300            # <=20k x1
    assert scaled_seed_timeout(300, "20 Newsgroups") == 300   # 18,846 x1
    assert scaled_seed_timeout(300, "California Housing") == 600   # x2
    assert scaled_seed_timeout(300, "MNIST") == 600           # 70k x2
    assert scaled_seed_timeout(300, "NSL-KDD") == 1200        # x4
    assert scaled_seed_timeout(300, "KDD Cup 99") == 1800     # x6
    assert scaled_seed_timeout(300, "ImageNet") == 1800       # x6


def test_scaled_seed_timeout_cap_and_floor():
    assert scaled_seed_timeout(400, "KDD Cup 99") == 1800  # capped
    assert scaled_seed_timeout(2000, "Iris") == 2000       # never below base
    assert scaled_seed_timeout(2000, "NSL-KDD") == 2000    # cap < base: base wins
    assert scaled_seed_timeout(300, "unknown-xyz") == 300
    assert scaled_seed_timeout(300, "") == 300
    assert scaled_seed_timeout(300, None) == 300


def test_pipeline_explicit_timeout_not_overridden(monkeypatch):
    monkeypatch.setattr(settings, "run_timeout_seconds", 300)
    timeout, note = pipeline._resolve_seed_timeout(
        {"timeout_seconds": 300}, "NSL-KDD")
    assert timeout == 300 and note is None
    timeout, note = pipeline._resolve_seed_timeout(
        {"timeout_seconds": 45}, "KDD Cup 99")
    assert timeout == 45 and note is None


def test_pipeline_default_timeout_scales_with_note(monkeypatch):
    monkeypatch.setattr(settings, "run_timeout_seconds", 300)
    timeout, note = pipeline._resolve_seed_timeout({}, "NSL-KDD")
    assert timeout == 1200
    assert "1200s" in note and "NSL-KDD" in note
    assert "125,973" in note
    timeout, note = pipeline._resolve_seed_timeout(
        {"timeout_seconds": None}, "Iris")
    assert timeout == 300 and note is None


# --------------------------------------------------------- docker cache
def test_docker_seed_mounts_shared_dataset_cache(monkeypatch):
    recorded = {}

    class FakeProc:
        pid = 424243
        returncode = 0
        stdout = None
        stderr = None

        def __init__(self, argv, **kwargs):
            recorded["argv"] = argv

        def communicate(self, timeout=None):
            return '{"seed": 0, "metric": "accuracy", "value": 0.9}', ""

        def kill(self):
            pass

    monkeypatch.setattr(runner.subprocess, "Popen", FakeProc)
    value, _log = runner._docker_seed(
        "rre-experiment-x", 0, 60, True, "accuracy",
        should_cancel=lambda: False)
    assert value == 0.9
    argv = recorded["argv"]
    assert argv[argv.index("-v") + 1] == \
        "rre-dataset-cache:/rre-dataset-cache"
    assert "SCIKIT_LEARN_DATA=/rre-dataset-cache" in argv
    assert "RRE_DATASET_CACHE=/rre-dataset-cache" in argv
    # Cache args must precede the image tag (docker run options).
    assert argv.index("-v") < argv.index("rre-experiment-x")


# ---------------------------------------------------------- local cache
def test_local_env_cache_shared_across_seeds_and_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "workspace_dir", str(tmp_path / "ws"))
    run_a = tmp_path / "ws" / "run-1"
    run_b = tmp_path / "ws" / "run-2"
    env_a = runner._scrubbed_env(str(run_a), True, 0,
                                 cwd=str(run_a / "seed-0-0"))
    env_b = runner._scrubbed_env(str(run_b), True, 1,
                                 cwd=str(run_b / "seed-0-1"))
    # Same cache for different runs/seeds, outside both per-run dirs.
    assert env_a["SCIKIT_LEARN_DATA"] == env_b["SCIKIT_LEARN_DATA"]
    assert env_a["RRE_DATASET_CACHE"] == env_a["SCIKIT_LEARN_DATA"]
    assert os.path.isdir(env_a["SCIKIT_LEARN_DATA"])
    assert str(run_a) not in env_a["SCIKIT_LEARN_DATA"]
    # HOME/TMPDIR keep their per-run/per-seed isolation.
    assert env_a["HOME"] == str(run_a)
    assert env_a["TMPDIR"] == str(run_a / "seed-0-0")


def test_local_cache_dir_under_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "workspace_dir", str(tmp_path))
    assert runner.dataset_cache_dir() == str(tmp_path / "dataset-cache")
    assert (tmp_path / "dataset-cache").is_dir()


# ------------------------------------------------------------ tree count
def test_tree_templates_use_100_estimators():
    for method, task in [("Random Forest", "classification"),
                         ("Random Forest", "regression"),
                         ("Extra Trees", "classification"),
                         ("Extra Trees", "regression"),
                         ("XGBoost", "classification"),
                         ("XGBoost", "regression"),
                         ("some unmatched method", "classification"),
                         ("some unmatched method", "regression")]:
        code = resolve_method(method, task)["code"]
        assert "n_estimators=100" in code, (method, task)
        assert "n_estimators=300" not in code, (method, task)


def test_tree_count_recorded_in_assumptions():
    claim = SimpleNamespace(
        dataset="NSL-KDD", method="Random Forest", metric="accuracy",
        conditions="", source_text="")
    script, assumptions = generate_template_experiment(claim)
    assert "n_estimators=100" in script
    assert any("n_estimators=100" in a for a in assumptions)


def test_cifar_template_uses_shared_cache_root():
    claim = SimpleNamespace(
        dataset="CIFAR-10", method="CNN", metric="accuracy",
        conditions="", source_text="")
    script, _assumptions = generate_template_experiment(claim)
    assert "RRE_DATASET_CACHE" in script
    assert '"./data"' in script  # standalone fallback retained


def test_local_cpu_limit_covers_scaled_timeout(monkeypatch):
    monkeypatch.setattr(settings, "cpu_seconds_limit", 600)
    assert runner._cpu_seconds_limit(300) == 600
    assert runner._cpu_seconds_limit(1200) == 1260
    assert runner._cpu_seconds_limit(None) == 600
