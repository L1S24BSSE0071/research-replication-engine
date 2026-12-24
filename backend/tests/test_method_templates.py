"""Method-template mapping: ANN must be a real MLP, distinct from SVM.

Regression context: a live Iris run gave SVM and ANN identical reproduced
stats. Investigation showed both templates were already distinct and the
identical numbers were a small-test-set coincidence (38 samples, both
classifiers erring on the same points), but nothing pinned the mapping.
These tests pin estimator types, aliases, scaling, and word-boundary
matching so a future alias edit cannot silently merge methods.
"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.services.reimplementation import (  # noqa: E402
    generate_template_experiment,
    resolve_method,
)

ANN_ALIASES = [
    "ANN",
    "ann",
    "Artificial neural network",
    "artificial neural networks (ANN)",
    "MLP",
    "MLPClassifier",
    "multilayer perceptron",
    "neural network",
    "feedforward neural network",
    "deep neural network",
]

SVM_ALIASES = ["SVM", "SVC", "support vector machine", "support vector classifier"]


def _estimator_type(code):
    namespace = {"seed": 1}
    exec(code, namespace)  # noqa: S102 - our own template code
    return type(namespace["model"]).__name__


def test_ann_aliases_map_to_mlp_classifier():
    for alias in ANN_ALIASES:
        resolved = resolve_method(alias, "classification")
        assert resolved["matched"], alias
        assert "MLP" in resolved["display"], alias
        assert _estimator_type(resolved["code"]) == "MLPClassifier", alias
        assert resolved["scaling"] is True, alias


def test_svm_aliases_map_to_svc():
    for alias in SVM_ALIASES:
        resolved = resolve_method(alias, "classification")
        assert resolved["matched"], alias
        assert _estimator_type(resolved["code"]) == "SVC", alias
        assert resolved["scaling"] is True, alias


def test_ann_and_svm_estimators_differ():
    ann = resolve_method("ANN", "classification")
    svm = resolve_method("SVM", "classification")
    assert _estimator_type(ann["code"]) != _estimator_type(svm["code"])
    assert ann["code"] != svm["code"]


def test_ann_regression_maps_to_mlp_regressor():
    resolved = resolve_method("ANN", "regression")
    assert _estimator_type(resolved["code"]) == "MLPRegressor"


def test_short_aliases_match_whole_words_only():
    # "ann" inside another word must not resolve to the ANN template.
    for method in ["channel-wise attention", "random guessing"]:
        resolved = resolve_method(method, "classification")
        assert "MLP" not in resolved["display"], method


def _claim(method):
    return SimpleNamespace(dataset="Iris", method=method, metric="accuracy",
                           conditions="", reported_value=0.97, unit="fraction")


def test_generated_ann_script_uses_scaled_mlp_not_svc():
    script, assumptions = generate_template_experiment(_claim("ANN"))
    assert "MLPClassifier" in script
    assert "StandardScaler" in script
    assert "SVC" not in script
    assert any("MLP" in a for a in assumptions)


def test_generated_svm_script_uses_scaled_svc_not_mlp():
    script, _ = generate_template_experiment(_claim("SVM"))
    assert "SVC" in script
    assert "StandardScaler" in script
    assert "MLPClassifier" not in script
