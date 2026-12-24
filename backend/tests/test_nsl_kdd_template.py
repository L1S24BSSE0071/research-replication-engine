"""NSL-KDD template loader + metric averaging mapping.

Live context: an NSL-KDD Random Forest claim pair -- precision 0.9982
(support-weighted) and F1-score 0.6689 (macro-F1) -- could not run at
all (registry loader was None) and, once running, bare "f1-score"
mapped to weighted F1 (~0.998 reproduced), judging the claim against
the wrong quantity. These tests pin the loader (pinned mirror,
SHA-256 + size cap, cache reuse, one-hot categoricals, multiclass
attack label, difficulty dropped) and the averaging resolution:
explicit macro/weighted/micro in the metric name or claim
conditions/source text wins; bare f1 defaults to macro, bare
precision/recall to weighted.
"""
import hashlib
import io
import json
import os
import subprocess
import sys
import urllib.request
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.services.datasets import (  # noqa: E402
    NSL_KDD_TRAIN_SHA256,
    NSL_KDD_TRAIN_URL,
    lookup_dataset,
)
from app.services.reimplementation import (  # noqa: E402
    _metric_code,
    generate_template_experiment,
    validate_experiment_code,
)
from app.services.runner import parse_metric_output  # noqa: E402

# ---------------------------------------------------------------- loader


def _synthetic_kdd(rows_per_class=40):
    """43-column KDDTrain+-shaped text: 41 features, label, difficulty."""
    lines = []
    classes = [("normal", "tcp", "http", "SF"),
               ("neptune", "tcp", "private", "S0"),
               ("satan", "udp", "domain_u", "SF")]
    for label, protocol, service, flag in classes:
        for i in range(rows_per_class):
            features = [str(i % 7), protocol, service, flag] + \
                [str((i + j) % 5) for j in range(37)]
            assert len(features) == 41
            lines.append(",".join(features + [label, "20"]))
    return ("\n".join(lines) + "\n").encode()


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def _loader_with_synthetic_sha(data: bytes) -> str:
    loader = lookup_dataset("NSL-KDD")["loader_code"]
    return loader.replace(NSL_KDD_TRAIN_SHA256,
                          hashlib.sha256(data).hexdigest())


def test_nsl_kdd_registry_loader_is_pinned_and_verified():
    info = lookup_dataset("NSL-KDD")
    assert info["key"] == "nsl-kdd"
    assert info["loader_code"] is not None
    assert info["needs_network"] is True
    assert lookup_dataset("NSL KDD")["key"] == "nsl-kdd"
    # Immutable commit pin, not a moving branch; checksum embedded.
    assert "/master/" not in NSL_KDD_TRAIN_URL
    assert NSL_KDD_TRAIN_URL in info["loader_code"]
    assert NSL_KDD_TRAIN_SHA256 in info["loader_code"]


def test_nsl_kdd_loader_downloads_caches_and_encodes(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    data = _synthetic_kdd()
    monkeypatch.setenv("SCIKIT_LEARN_DATA", str(tmp_path))
    calls = []

    def fake_urlopen(request, timeout=None):
        calls.append(request.full_url)
        return _FakeResponse(data)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    namespace = {}
    exec(_loader_with_synthetic_sha(data), namespace)  # noqa: S102
    X, y = namespace["X"], namespace["y"]
    # 38 numeric + 2 protocol + 3 service + 2 flag one-hots; the
    # difficulty column is not a feature.
    assert X.shape == (120, 45)
    assert sorted(set(y.tolist())) == [0, 1, 2]  # multiclass attack label
    cached = tmp_path / "nsl-kdd" / "KDDTrain+.txt"
    assert cached.read_bytes() == data
    assert calls == [NSL_KDD_TRAIN_URL]

    # Second load reuses the verified cache: no network needed.
    def blocked_urlopen(request, timeout=None):
        raise OSError("network access is disabled")

    monkeypatch.setattr(urllib.request, "urlopen", blocked_urlopen)
    namespace = {}
    exec(_loader_with_synthetic_sha(data), namespace)  # noqa: S102
    assert namespace["X"].shape == (120, 45)


def test_nsl_kdd_loader_rejects_checksum_mismatch(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    monkeypatch.setenv("SCIKIT_LEARN_DATA", str(tmp_path))
    monkeypatch.setattr(
        urllib.request, "urlopen",
        lambda request, timeout=None: _FakeResponse(b"not the dataset"))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        exec(lookup_dataset("NSL-KDD")["loader_code"], {})  # noqa: S102
    # Unverified bytes are never left where the cache is read from.
    assert not (tmp_path / "nsl-kdd" / "KDDTrain+.txt").exists()


def test_nsl_kdd_loader_size_cap_and_network_hint(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    monkeypatch.setenv("SCIKIT_LEARN_DATA", str(tmp_path))
    loader = lookup_dataset("NSL-KDD")["loader_code"].replace(
        "64 * 1024 * 1024", "1024")
    monkeypatch.setattr(
        urllib.request, "urlopen",
        lambda request, timeout=None: _FakeResponse(b"x" * 4096))
    with pytest.raises(RuntimeError, match="size cap"):
        exec(loader, {})  # noqa: S102

    def blocked_urlopen(request, timeout=None):
        raise OSError("Network access is disabled for this replication run")

    monkeypatch.setattr(urllib.request, "urlopen", blocked_urlopen)
    with pytest.raises(RuntimeError, match="Allow network access"):
        exec(lookup_dataset("NSL-KDD")["loader_code"], {})  # noqa: S102


# ------------------------------------------------------- metric averaging


@pytest.mark.parametrize("metric,context,expected", [
    # Bare defaults: f1 -> macro, precision/recall -> weighted.
    ("f1-score", (), "f1-macro"),
    ("f1", (), "f1-macro"),
    ("F1 Score", (), "f1-macro"),
    ("precision", (), "precision-weighted"),
    ("recall", (), "recall-weighted"),
    # Explicit average in the metric name wins.
    ("f1-weighted", (), "f1-weighted"),
    ("weighted f1", (), "f1-weighted"),
    ("f1-macro", (), "f1-macro"),
    ("f1-micro", (), "f1-micro"),
    ("precision-macro", (), "precision-macro"),
    ("macro-recall", (), "recall-macro"),
    # Explicit average in conditions/source text wins over the default.
    ("f1-score", ("weighted F1 reported", ""), "f1-weighted"),
    ("f1-score", ("", "The weighted-average F1-score was 0.99."),
     "f1-weighted"),
    ("precision", ("", "Macro-averaged precision of 0.98 confirms it."),
     "precision-macro"),
    ("recall", ("macro avg row of the classification report", ""),
     "recall-macro"),
    ("f1-score", ("average='micro'", ""), "f1-micro"),
    # An average tied to a different metric is never borrowed: the
    # NSL-KDD pair in one sentence keeps precision weighted and the
    # bare f1-score at its macro default.
    ("precision", ("", "precision 0.9982, macro F1 0.6689"),
     "precision-weighted"),
    ("f1-score", ("", "weighted precision 0.9982, F1-score 0.6689"),
     "f1-macro"),
    # Conditions are searched before source text.
    ("f1-score", ("weighted F1", "macro F1"), "f1-weighted"),
])
def test_metric_averaging_resolution(metric, context, expected):
    code, name = _metric_code(metric, "classification", context)
    assert name == expected
    average = expected.rsplit("-", 1)[1]
    assert f"average='{average}'" in code


def _claim(metric, conditions="", source_text=""):
    return SimpleNamespace(
        dataset="NSL-KDD", method="Random Forest", metric=metric,
        conditions=conditions, source_text=source_text,
        reported_value=0.6689, unit="fraction")


def test_generated_nsl_kdd_f1_script_uses_macro_and_logs_assumptions():
    script, assumptions = generate_template_experiment(_claim("f1-score"))
    assert validate_experiment_code(script) == []
    assert "KDDTrain+.txt" in script
    assert "average='macro'" in script
    assert "'f1-macro'" in script
    assert any("NSL-KDD loader" in a and "SHA-256" in a
               for a in assumptions)
    assert any("f1 computed as macro" in a for a in assumptions)
    assert any("stratified" in a for a in assumptions)


def test_generated_nsl_kdd_precision_script_uses_weighted():
    script, assumptions = generate_template_experiment(
        _claim("precision",
               source_text="precision 0.9982, macro F1 0.6689"))
    assert "average='weighted'" in script
    assert "'precision-weighted'" in script
    assert any("precision computed as weighted" in a for a in assumptions)


def test_generated_script_executes_end_to_end_on_synthetic_nsl_kdd(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    data = _synthetic_kdd(rows_per_class=60)
    script, _ = generate_template_experiment(_claim("f1-score"))
    # Point the embedded checksum at the synthetic file and pre-seed
    # the cache, so the run needs no network (as a cached rerun).
    script = script.replace(NSL_KDD_TRAIN_SHA256,
                            hashlib.sha256(data).hexdigest())
    cache_dir = tmp_path / "sklearn-data" / "nsl-kdd"
    cache_dir.mkdir(parents=True)
    (cache_dir / "KDDTrain+.txt").write_bytes(data)
    experiment = tmp_path / "experiment.py"
    experiment.write_text(script)
    env = {**os.environ, "HOME": str(tmp_path),
           "SCIKIT_LEARN_DATA": str(tmp_path / "sklearn-data")}
    proc = subprocess.run(
        [sys.executable, str(experiment), "--seed", "0"],
        capture_output=True, text=True, timeout=180, env=env)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["metric"] == "f1-macro"
    assert 0.0 <= payload["value"] <= 1.0
    # The runner accepts the canonical variant for the bare claim name.
    assert parse_metric_output(proc.stdout, "f1-score") == \
        pytest.approx(payload["value"])


# ------------------------------------------------------------ runner match


@pytest.mark.parametrize("stdout,metric,expected", [
    # Bare claim accepts the canonical averaging variant the
    # generated script prints (previously f1-weighted output for an
    # f1-score claim parsed to None: the seed silently failed).
    ('{"seed": 0, "metric": "f1-macro", "value": 0.6689}',
     "f1-score", 0.6689),
    ('{"seed": 0, "metric": "f1-weighted", "value": 0.9979}',
     "f1-score", 0.9979),
    ('{"seed": 0, "metric": "precision-weighted", "value": 0.9982}',
     "precision", 0.9982),
    ('{"seed": 0, "metric": "recall-macro", "value": 0.72}',
     "recall", 0.72),
    # Explicit-average claim accepts only that average.
    ('{"seed": 0, "metric": "f1-macro", "value": 0.6689}',
     "f1-macro", 0.6689),
    ('{"seed": 0, "metric": "f1-weighted", "value": 0.9979}',
     "f1-macro", None),
    ('{"seed": 0, "metric": "f1-micro", "value": 0.9979}',
     "f1-macro", None),
    ('{"seed": 0, "metric": "precision-weighted", "value": 0.9982}',
     "precision-macro", None),
])
def test_parse_metric_output_averaging_variants(stdout, metric, expected):
    result = parse_metric_output(stdout, metric)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)
