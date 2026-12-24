"""Reimplementation: generate a runnable experiment from a claim.

Two generators, both producing scripts that honour the metric contract
(`--seed N` in, one JSON line {"seed","metric","value"} out):

1. Template generator (no API key needed): dataset registry loaders
   (scikit-learn bundled/fetch datasets, CSV/Parquet files, CIFAR via
   torchvision when installed) x method templates (Random Forest, SVM,
   Logistic Regression, k-NN, Gradient Boosting/XGBoost, Naive Bayes,
   MLP, regressors...) x metric computation.
2. LLM generator (when LLM_API_KEY set): the model writes the experiment
   from the claim + paper text; output is syntax- and contract-validated
   with one repair retry, falling back to the template generator.

Template-first: when the dataset is known (registry loader or supplied
file) and the method has a template, the template is used and the LLM is
skipped entirely (seconds vs. a slow, variable LLM round-trip). The LLM
is only consulted when the template cannot generate faithfully: unknown
dataset, unmatched method (template would be a baseline approximation),
or a registry dataset with no built-in loader. kind="llm" forces the LLM.
Generated experiments are cached in-process per claim shape.

Every choice the paper left unspecified is recorded in the assumptions log.
"""
import ast
import hashlib
import os
import re
import threading

from . import llm as llm_svc
from .datasets import lookup_dataset

# ---------------------------------------------------------------- methods
# key fragments -> (display, classifier code, regressor code, needs_scaling)
# Tree ensembles use n_estimators=100: the scikit-learn/XGBoost default
# and the value papers most often report when they report one at all.
# The previous 300 tripled fit time on heavy datasets (NSL-KDD:
# 125,973 x ~122) for a negligible accuracy change and timed seeds out.
# n_jobs is left at its default (1): seeds already run up to 3-way
# parallel in 2-CPU containers, so per-model thread parallelism would
# mostly oversubscribe the host and multiply memory copies.
_METHODS = [
    (("random forest", "randomforest"),
     "Random Forest",
     "from sklearn.ensemble import RandomForestClassifier\n"
     "model = RandomForestClassifier(n_estimators=100, random_state=seed)",
     "from sklearn.ensemble import RandomForestRegressor\n"
     "model = RandomForestRegressor(n_estimators=100, random_state=seed)", False),
    (("extra trees", "extratrees"),
     "Extra Trees",
     "from sklearn.ensemble import ExtraTreesClassifier\n"
     "model = ExtraTreesClassifier(n_estimators=100, random_state=seed)",
     "from sklearn.ensemble import ExtraTreesRegressor\n"
     "model = ExtraTreesRegressor(n_estimators=100, random_state=seed)", False),
    (("xgboost", "xgb"),
     "XGBoost (HistGradientBoosting fallback)",
     "try:\n    from xgboost import XGBClassifier\n"
     "    model = XGBClassifier(n_estimators=100, random_state=seed,\n"
     "                          eval_metric='logloss')\n"
     "except ImportError:\n"
     "    from sklearn.ensemble import HistGradientBoostingClassifier\n"
     "    model = HistGradientBoostingClassifier(random_state=seed)",
     "try:\n    from xgboost import XGBRegressor\n"
     "    model = XGBRegressor(n_estimators=100, random_state=seed)\n"
     "except ImportError:\n"
     "    from sklearn.ensemble import HistGradientBoostingRegressor\n"
     "    model = HistGradientBoostingRegressor(random_state=seed)", False),
    (("gradient boosting", "gbm", "lightgbm", "catboost"),
     "Gradient Boosting",
     "from sklearn.ensemble import HistGradientBoostingClassifier\n"
     "model = HistGradientBoostingClassifier(random_state=seed)",
     "from sklearn.ensemble import HistGradientBoostingRegressor\n"
     "model = HistGradientBoostingRegressor(random_state=seed)", False),
    (("svm", "svc", "support vector"),
     "SVM (RBF)",
     "from sklearn.svm import SVC\nmodel = SVC(C=1.0, gamma='scale', random_state=seed)",
     "from sklearn.svm import SVR\nmodel = SVR(C=1.0, gamma='scale')", True),
    (("logistic regression", "logreg"),
     "Logistic Regression",
     "from sklearn.linear_model import LogisticRegression\n"
     "model = LogisticRegression(max_iter=1000, random_state=seed)",
     "from sklearn.linear_model import Ridge\nmodel = Ridge(random_state=seed)", True),
    (("k-nn", "knn", "k nearest", "k-nearest"),
     "k-NN (k=5)",
     "from sklearn.neighbors import KNeighborsClassifier\n"
     "model = KNeighborsClassifier(n_neighbors=5)",
     "from sklearn.neighbors import KNeighborsRegressor\n"
     "model = KNeighborsRegressor(n_neighbors=5)", True),
    (("naive bayes", "naïve bayes"),
     "Naive Bayes",
     "from sklearn.naive_bayes import GaussianNB\nmodel = GaussianNB()",
     "from sklearn.linear_model import Ridge\nmodel = Ridge(random_state=seed)", False),
    (("decision tree",),
     "Decision Tree",
     "from sklearn.tree import DecisionTreeClassifier\n"
     "model = DecisionTreeClassifier(random_state=seed)",
     "from sklearn.tree import DecisionTreeRegressor\n"
     "model = DecisionTreeRegressor(random_state=seed)", False),
    (("mlp", "mlpclassifier", "neural network", "neural net", "ann",
      "artificial neural", "multilayer perceptron", "feedforward",
      "deep neural"),
     "MLP (ANN)",
     "from sklearn.neural_network import MLPClassifier\n"
     "model = MLPClassifier(hidden_layer_sizes=(128,), max_iter=500,\n"
     "                      random_state=seed)",
     "from sklearn.neural_network import MLPRegressor\n"
     "model = MLPRegressor(hidden_layer_sizes=(128,), max_iter=500,\n"
     "                     random_state=seed)", True),
    (("linear regression",),
     "Linear Regression",
     "from sklearn.linear_model import LogisticRegression\n"
     "model = LogisticRegression(max_iter=1000, random_state=seed)",
     "from sklearn.linear_model import LinearRegression\nmodel = LinearRegression()", True),
    (("ridge",),
     "Ridge",
     "from sklearn.linear_model import RidgeClassifier\nmodel = RidgeClassifier()",
     "from sklearn.linear_model import Ridge\nmodel = Ridge(random_state=seed)", True),
]

_REGRESSION_METRICS = {"rmse", "mae", "mse", "r2", "r-squared"}


def _fragment_matches(fragment: str, low: str) -> bool:
    # Short aliases (ann, svm, mlp, knn...) must match as whole words so
    # e.g. "channel" never resolves to ANN and "ann" inside another word
    # cannot hijack the method. Longer phrases match as substrings.
    if len(fragment) <= 4 and fragment.isalpha():
        return re.search(rf"\b{re.escape(fragment)}\b", low) is not None
    return fragment in low


def resolve_method(method: str, task: str):
    low = (method or "").lower()
    for fragments, display, clf, reg, scaling in _METHODS:
        if any(_fragment_matches(f, low) for f in fragments):
            code = reg if task == "regression" else clf
            return {"display": display, "code": code, "scaling": scaling,
                    "matched": True}
    # Default: strong general baseline, logged as an assumption.
    if task == "regression":
        code = ("from sklearn.ensemble import RandomForestRegressor\n"
                "model = RandomForestRegressor(n_estimators=100, random_state=seed)")
    else:
        code = ("from sklearn.ensemble import RandomForestClassifier\n"
                "model = RandomForestClassifier(n_estimators=100, random_state=seed)")
    return {"display": "Random Forest (default baseline)", "code": code,
            "scaling": False, "matched": False}


# The metric name is interpolated into generated code, so it is
# allowlist-canonicalised here and never echoed raw: an adversarial
# claim metric such as 'f1"; import os; ...' must not become code.
_ALLOWED_METRIC_NAMES = {
    "accuracy", "error-rate", "f1", "f1-macro", "f1-weighted",
    "f1-micro", "precision", "precision-macro", "precision-weighted",
    "precision-micro", "recall", "recall-macro", "recall-weighted",
    "recall-micro", "auc", "rmse", "mae", "mse", "r2",
}

_AVERAGES = ("macro", "weighted", "micro")
# Bare-metric averaging defaults when neither the metric name nor the
# claim conditions/source text state an averaging mode:
# - F1: macro. A headline "F1-score" for a (usually multiclass) task
#   conventionally means the unweighted per-class mean (macro-F1);
#   support-weighted F1 is normally labelled "weighted F1" precisely
#   because it is the less standard headline. Live case: an NSL-KDD
#   claim of F1-score 0.6689 is macro-F1 (weighted F1 reproduces at
#   ~0.998, macro at ~0.72), so the old weighted default judged it
#   against the wrong quantity entirely.
# - Precision/recall: weighted. A single precision/recall figure
#   quoted from a classification report is most often its
#   "weighted avg" row (live case: NSL-KDD precision 0.9982 is the
#   weighted value; macro precision reproduces at ~0.74).
# Either default is overridden by an explicit macro/weighted/micro in
# the metric name, or stated in the claim conditions/source text, and
# the choice is recorded in the assumptions log either way.
_DEFAULT_AVERAGE = {"f1": "macro", "precision": "weighted",
                    "recall": "weighted"}


def _safe_metric_name(metric_name: str) -> str:
    """Canonical allowlisted metric name, else 'accuracy'."""
    name = str(metric_name or "").strip().lower()[:64]
    return name if name in _ALLOWED_METRIC_NAMES else "accuracy"


def _averaging_hint(family: str, texts) -> str:
    """Explicit averaging mode stated in claim conditions/source text.

    ``texts`` is searched in order (conditions before source text).
    Averaging words tied to this metric family ("macro-averaged
    precision", "F1 (weighted)", "weighted F1-score") win over generic
    phrasing ("macro avg" classification-report row, "average='macro'",
    "macro-averaged metrics"), and a mode tied to a *different* metric
    in the same sentence ("precision 0.9982, macro F1 0.6689") is never
    borrowed for this one. Returns "" when nothing explicit is stated.
    """
    fam = r"f1(?:[-\s]?score)?" if family == "f1" else family
    tied = [
        rf"\b(macro|weighted|micro)[-\s]+(?:averaged?\s+)?{fam}\b",
        rf"\b{fam}[-\s]+(?:score[-\s]+)?\(?(macro|weighted|micro)\b",
    ]
    generic = [
        r"\b(macro|weighted|micro)[-\s]+(?:avg|average|averaged)\b",
        r"\baverage\s*=\s*['\"]?(macro|weighted|micro)\b",
    ]
    cleaned = [str(t or "")[:4000].lower() for t in texts]
    for patterns in (tied, generic):
        for text in cleaned:
            for pattern in patterns:
                match = re.search(pattern, text)
                if match:
                    return match.group(1)
    return ""


def _resolve_metric(metric: str, task: str, context=()) -> tuple:
    """Return (code computing `value`, canonical metric_name, note).

    ``metric_name`` is always an allowlisted canonical name (see
    ``_ALLOWED_METRIC_NAMES``), never the raw claim string. ``context``
    is claim text that may state an averaging mode (conditions,
    source_text); ``note`` explains the averaging choice for the
    assumptions log ("" when the metric has no averaging choice).
    """
    m = str(metric or "accuracy")[:128].lower()
    m = re.sub(r"[^a-z0-9\-]", "", m.replace(" ", "-").replace("_", "-"))
    m = re.sub(r"-+", "-", m).strip("-")
    if m in ("accuracy", "acc"):
        return ("from sklearn.metrics import accuracy_score\n"
                "value = accuracy_score(y_test, pred)"), "accuracy", ""
    if m in ("error-rate", "error"):
        return ("from sklearn.metrics import accuracy_score\n"
                "value = 1.0 - accuracy_score(y_test, pred)"), \
            "error-rate", ""
    tokens = m.split("-") if m else []
    family = next((f for f in ("f1", "precision", "recall")
                   if f in tokens
                   or (f == "f1" and any(t.startswith("f1")
                                         for t in tokens))), None)
    if family is not None:
        explicit = next((t for t in tokens if t in _AVERAGES), "")
        hint = "" if explicit else _averaging_hint(family, context)
        avg = explicit or hint or _DEFAULT_AVERAGE[family]
        if explicit:
            why = f"explicit '{avg}' in the claimed metric name"
        elif hint:
            why = (f"explicit '{avg}' averaging stated in the claim "
                   "conditions/source text")
        else:
            why = (f"bare '{family}' defaults to {avg} averaging; an "
                   "explicit macro/weighted/micro in the metric, "
                   "conditions or source text would override")
        note = f"Metric averaging: {family} computed as {avg} ({why})."
        return (f"from sklearn.metrics import {family}_score\n"
                f"value = {family}_score(y_test, pred, average='{avg}', "
                "zero_division=0)"), f"{family}-{avg}", note
    if m in ("auc", "roc-auc", "auroc"):
        return ("from sklearn.metrics import roc_auc_score\n"
                "value = roc_auc_score(y_test, proba, multi_class='ovr', average='weighted')"), "auc", ""
    if m == "rmse":
        return ("import numpy as np\nfrom sklearn.metrics import mean_squared_error\n"
                "value = float(np.sqrt(mean_squared_error(y_test, pred)))"), "rmse", ""
    if m == "mae":
        return ("from sklearn.metrics import mean_absolute_error\n"
                "value = mean_absolute_error(y_test, pred)"), "mae", ""
    if m == "mse":
        return ("from sklearn.metrics import mean_squared_error\n"
                "value = mean_squared_error(y_test, pred)"), "mse", ""
    if m in ("r2", "r-squared"):
        return ("from sklearn.metrics import r2_score\n"
                "value = r2_score(y_test, pred)"), "r2", ""
    # Unknown metric: fall back to accuracy / RMSE and say so via assumptions.
    if task == "regression":
        return _resolve_metric("rmse", task)[0], "rmse", ""
    return _resolve_metric("accuracy", task)[0], "accuracy", ""


def _metric_code(metric: str, task: str, context=()) -> tuple:
    """Return (code computing `value` from y_test/pred/proba, metric_name)."""
    code, name, _note = _resolve_metric(metric, task, context)
    return code, name

def _test_size(conditions: str) -> float:
    conditions = str(conditions or "")[:10_000]
    m = re.search(r"(\d{1,2})\s*%\s*(?:test|held[- ]out)", conditions, re.I)
    if m:
        pct = int(m.group(1))
        if 5 <= pct <= 50:
            return pct / 100.0
    m = re.search(r"test_size\s*=\s*(0\.\d+)", conditions)
    if m:
        return float(m.group(1))
    return 0.25


def _csv_loader_code(path: str) -> str:
    return f'''
import pandas as pd
_df = pd.read_csv({path!r}) if {path!r}.lower().endswith(".csv") else pd.read_parquet({path!r})
_target = next((c for c in _df.columns
                if str(c).strip().lower() in ("target", "label", "class", "y", "outcome")),
               _df.columns[-1])
_y = _df[_target]
_X = _df.drop(columns=[_target])
_X = _X.drop(columns=[c for c in _X.columns
                      if str(c).strip().lower() in ("id", "index", "unnamed: 0")],
             errors="ignore")
X = pd.get_dummies(_X, drop_first=True).fillna(0).to_numpy(dtype=float)
if _y.dtype == object or str(_y.dtype) == "category":
    from sklearn.preprocessing import LabelEncoder
    y = LabelEncoder().fit_transform(_y.astype(str))
else:
    y = _y.to_numpy()
'''.strip()


def _cifar_code(claim, metric_name: str) -> str:
    metric_name = _safe_metric_name(metric_name)
    variant = "CIFAR100" if "100" in str(claim.dataset or "")[:128] \
        else "CIFAR10"
    return f'''"""Auto-generated replication experiment: {variant} CNN (torchvision)."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    import os
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
    torch.manual_seed(args.seed)
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    # Shared dataset cache (runner sets RRE_DATASET_CACHE) so seeds do
    # not each re-download CIFAR into their per-seed cwd.
    _root = os.environ.get("RRE_DATASET_CACHE") or "./data"
    train = datasets.{variant}(_root, train=True, download=True, transform=tf)
    test = datasets.{variant}(_root, train=False, download=True, transform=tf)
    classes = 100 if "{variant}" == "CIFAR100" else 10
    net = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 8 * 8, 128), nn.ReLU(),
        nn.Linear(128, classes))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(train, batch_size=128, shuffle=True)
    for _epoch in range(5):
        net.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            opt.step()
    net.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in DataLoader(test, batch_size=256):
            correct += (net(xb).argmax(1) == yb).sum().item()
            total += len(yb)
    print(json.dumps({{"seed": args.seed, "metric": {metric_name!r},
                        "value": correct / total}}))


if __name__ == "__main__":
    main()
'''


def generate_template_experiment(claim, dataset_path: str = None) -> tuple:
    """Return (script, assumptions). Raises ValueError if not generatable."""
    assumptions = ["Author code was not used; experiment reimplemented from the claim."]
    metric_raw = str(claim.metric or "accuracy")[:128].lower()
    # Conditions/source text may state the metric averaging mode
    # (macro/weighted/micro) the metric name itself omits.
    metric_context = (str(getattr(claim, "conditions", "") or ""),
                      str(getattr(claim, "source_text", "") or ""))
    task = "regression" if metric_raw.replace(" ", "-") in _REGRESSION_METRICS \
        else "classification"

    if dataset_path:
        loader = _csv_loader_code(dataset_path)
        dataset_display = f"supplied dataset file ({dataset_path.rsplit('/', 1)[-1]})"
        assumptions.append(
            "Dataset supplied as file; target column auto-detected "
            "(target/label/class/y or last column), categoricals one-hot encoded.")
    else:
        info = lookup_dataset(claim.dataset or "")
        if info is None:
            raise ValueError(
                f"Dataset {claim.dataset!r} is not in the registry and no "
                "dataset_url/file was supplied; cannot reimplement without data.")
        dataset_display = info["display"]
        task = info["task"] if info["task"] in ("classification", "regression") else task
        if info["loader_code"] is None:
            if info["key"] in ("cifar-10", "cifar-100"):
                _code, metric_name, metric_note = _resolve_metric(
                    metric_raw, "classification", metric_context)
                if metric_note:
                    assumptions.append(metric_note)
                assumptions += [
                    f"Dataset: {dataset_display} via torchvision (download on first run).",
                    "Small 2-conv CNN, 5 epochs, Adam lr=1e-3; paper architecture "
                    "approximated (exact architecture not machine-readable).",
                    "Requires torch+torchvision in the execution environment."]
                return _cifar_code(claim, metric_name), assumptions
            raise ValueError(
                f"Dataset {dataset_display} needs author code or a supplied "
                "dataset file/URL; no built-in loader (licence/size).")
        loader = info["loader_code"]
        assumptions.append(f"Dataset: {dataset_display} (registry loader"
                           + (", downloaded on first run" if info["needs_network"]
                              else ", bundled/offline") + ").")
        if info["key"] == "nsl-kdd":
            assumptions.append(
                "NSL-KDD loader: full KDDTrain+ file (125,973 rows) from a "
                "commit-pinned public mirror (UNB no longer serves it; "
                "redistribution with citation is permitted), SHA-256 "
                "verified and cached in the scikit-learn data home; the "
                "first download needs 'Allow network access' enabled, "
                "later runs reuse the cache. Multiclass attack-type "
                "label (normal + 22 attack types), difficulty column "
                "dropped, protocol_type/service/flag one-hot encoded.")
        if info["task"] == "text-classification":
            task = "text-classification"

    method = resolve_method(claim.method or "", task)
    if not method["matched"]:
        assumptions.append(
            f"Claimed method {claim.method!r} has no template; approximated "
            f"with {method['display']}.")
    else:
        assumptions.append(f"Method template: {method['display']} "
                           "(default hyperparameters; paper values not parsed).")
    if "n_estimators=100" in method["code"]:
        assumptions.append(
            "Tree ensemble size n_estimators=100 (library default; "
            "the paper's tree count was not parsed).")
    metric_code, metric_name, metric_note = _resolve_metric(
        metric_raw, task, metric_context)
    if metric_name != metric_raw.replace(" ", "-").replace("_", "-"):
        assumptions.append(f"Metric {metric_raw!r} approximated as {metric_name}.")
    if metric_note:
        assumptions.append(metric_note)
    test_size = _test_size(claim.conditions or "")
    assumptions.append(f"Train/test split {int((1-test_size)*100)}/{int(test_size*100)}"
                       + (" stratified" if task != "regression" else "")
                       + "; seed varies the split and model randomness.")

    if task == "text-classification":
        body = f'''
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
{method["code"]}
model = Pipeline([("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2))),
                  ("clf", model)])
'''
        assumptions.append("Text pipeline: TF-IDF (20k features, 1-2 grams) + classifier.")
    elif method["scaling"]:
        body = f'''
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
{method["code"]}
model = Pipeline([("scale", StandardScaler()), ("clf", model)])
'''
        assumptions.append("Features standardised (method is scale-sensitive).")
    else:
        body = "\n" + method["code"] + "\n"

    stratify = ", stratify=y" if task != "regression" else ""
    proba_line = ""
    if metric_name == "auc":
        proba_line = ("    proba = model.predict_proba(X_test)\n"
                      "    if proba.ndim == 2 and proba.shape[1] == 2:\n"
                      "        proba = proba[:, 1]\n")
    # dataset_display can carry a supplied filename; keep the
    # generated docstring free of quotes/newlines that could break
    # out of it into code.
    safe_display = re.sub(r"[^A-Za-z0-9 ._\-()]", "",
                          str(dataset_display))[:120]
    script = f'''"""Auto-generated replication experiment.

Claim: {method["display"]} on {safe_display}, metric {metric_name}.
Contract: --seed N in, one JSON line {{"seed","metric","value"}} out.
"""
import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    seed = args.seed
{chr(10).join("    " + line if line.strip() else line for line in loader.splitlines())}
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size={test_size}, random_state=seed{stratify})
{chr(10).join("    " + line if line.strip() else line for line in body.strip().splitlines())}
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
{proba_line}{chr(10).join("    " + line if line.strip() else line for line in metric_code.splitlines())}
    print(json.dumps({{"seed": seed, "metric": {metric_name!r},
                        "value": float(value)}}))


if __name__ == "__main__":
    main()
'''
    errors = validate_experiment_code(script)
    if errors:
        raise ValueError(f"Generated experiment failed validation: {errors}")
    return script, assumptions


# ------------------------------------------------------------- validation
MAX_EXPERIMENT_CODE_CHARS = 256_000


def validate_experiment_code(source: str) -> list:
    """Syntax + metric-contract checks. Returns list of problems.

    The contract is checked on the AST, not by substring: a comment
    or docstring mentioning ``--seed``/``json.dumps``/``"value"``
    does not satisfy it.  Required, as real code: ``--seed`` handling
    (an ``add_argument("--seed", ...)`` call or a ``"--seed"`` string
    constant compared/parsed elsewhere), a ``json.dumps``/``json.dump``
    call (or a ``from json import dumps`` call), a ``print`` call, and
    ``seed``/``metric``/``value`` keys in a dict literal, ``dict(...)``
    call, or subscript assignment.  Oversized source and parser
    recursion bombs are reported, never raised.
    """
    if not isinstance(source, str) or not source.strip():
        return ["experiment code is empty"]
    if len(source) > MAX_EXPERIMENT_CODE_CHARS:
        return [f"experiment code exceeds {MAX_EXPERIMENT_CODE_CHARS} "
                "characters"]
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error: {exc}"]
    except (RecursionError, MemoryError, ValueError) as exc:
        return [f"unparseable experiment code: {type(exc).__name__}"]

    problems = []
    try:
        # Docstrings are Constants too; exclude them so prose cannot
        # satisfy the contract.
        docstring_ids = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef,
                                 ast.AsyncFunctionDef, ast.ClassDef)) \
                    and node.body and isinstance(node.body[0], ast.Expr) \
                    and isinstance(node.body[0].value, ast.Constant) \
                    and isinstance(node.body[0].value.value, str):
                docstring_ids.add(id(node.body[0].value))

        seed_handling = json_output = print_call = False
        output_keys = set()
        json_imported_names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "json":
                json_imported_names.update(
                    alias.asname or alias.name for alias in node.names)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) \
                    and node.value == "--seed" \
                    and id(node) not in docstring_ids:
                seed_handling = True
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) \
                        and func.attr in ("dumps", "dump") \
                        and isinstance(func.value, ast.Name) \
                        and func.value.id == "json":
                    json_output = True
                elif isinstance(func, ast.Name) \
                        and func.id in json_imported_names \
                        and func.id in ("dumps", "dump"):
                    json_output = True
                elif isinstance(func, ast.Name) and func.id == "print":
                    print_call = True
                elif isinstance(func, ast.Name) and func.id == "dict":
                    output_keys.update(
                        kw.arg for kw in node.keywords if kw.arg)
            elif isinstance(node, ast.Dict):
                output_keys.update(
                    key.value for key in node.keys
                    if isinstance(key, ast.Constant)
                    and isinstance(key.value, str))
            elif isinstance(node, ast.Subscript) \
                    and isinstance(node.ctx, ast.Store) \
                    and isinstance(node.slice, ast.Constant) \
                    and isinstance(node.slice.value, str):
                output_keys.add(node.slice.value)
    except (RecursionError, MemoryError) as exc:
        return [f"unparseable experiment code: {type(exc).__name__}"]

    if not seed_handling:
        problems.append("missing --seed argument handling")
    if not json_output:
        problems.append("missing JSON metric output (json.dumps)")
    if not print_call:
        problems.append("missing print of the JSON metric line")
    for key in ("seed", "metric", "value"):
        if key not in output_keys:
            problems.append(f'missing "{key}" key in metric output')
    return problems


# ------------------------------------------------------------------- LLM
def generate_llm_experiment(claim, paper_text: str = "") -> tuple:
    """LLM-written experiment with validation + one repair retry."""
    prompt = (
        "Write a self-contained Python experiment script that replicates "
        "this research claim and measures the metric.\n"
        f"Dataset: {str(claim.dataset or '')[:200]}\n"
        f"Method: {str(claim.method or '')[:200]}\n"
        f"Metric: {str(claim.metric or '')[:128]} "
        f"(claimed {claim.reported_value} "
        f"{str(claim.unit or '')[:32]})\n"
        f"Conditions: {str(claim.conditions or '')[:1000]}\n"
        "Contract: argparse --seed (int); print exactly one JSON line "
        '{"seed": int, "metric": str, "value": float} as the last line. '
        "Use scikit-learn / public datasets where possible; download data "
        "only from public URLs. No plotting, no input(). Return ONLY code.\n\n"
        "Paper excerpt:\n" + (paper_text or "")[:8000])
    source = llm_svc.strip_code_fences(llm_svc.chat(prompt, timeout=120.0))
    problems = validate_experiment_code(source)
    if problems:
        repair = (prompt + "\n\nYour previous code had these problems: "
                  + "; ".join(problems)
                  + "\nPrevious code:\n" + source[:6000]
                  + "\nReturn corrected code only.")
        source = llm_svc.strip_code_fences(llm_svc.chat(repair, timeout=120.0))
        problems = validate_experiment_code(source)
        if problems:
            raise ValueError(f"LLM experiment failed validation: {problems}")
    assumptions = [
        "Experiment code generated by LLM from the claim and paper text; "
        "syntax- and contract-validated before execution.",
        "LLM choices (preprocessing, hyperparameters) are approximations of "
        "the paper where details were unspecified.",
    ]
    return source, assumptions


# ------------------------------------------------------------ entry points
_TEMPLATE_FIRST_NOTE = ("Template matched dataset+method; LLM code "
                        "generation skipped for speed.")

# In-process cache: repeated runs of the same claim shape (retries, seed
# sweeps, benchmark reruns) reuse the generated script instead of paying
# template/LLM generation again. Keyed by claim shape + generation route
# so a forced-LLM request never receives a cached template (or vice
# versa). Values are (script, assumptions tuple); copies are handed out.
_EXPERIMENT_CACHE = {}
_EXPERIMENT_CACHE_LOCK = threading.Lock()
_EXPERIMENT_CACHE_MAX = 128


def _cache_key(claim, route, dataset_path, paper_text):
    paper_hash = (hashlib.sha256((paper_text or "").encode()).hexdigest()[:16]
                  if route == "llm" else "")
    return (route,
            (getattr(claim, "dataset", "") or "").strip().lower(),
            (getattr(claim, "method", "") or "").strip().lower(),
            (getattr(claim, "metric", "") or "").strip().lower(),
            (getattr(claim, "conditions", "") or "").strip().lower(),
            # Source text can state the metric averaging mode, so it
            # is part of the claim shape a cached script depends on.
            (getattr(claim, "source_text", "") or "").strip().lower(),
            # Full path, not just basename: the script embeds the path,
            # so same-basename files in different dirs must not collide.
            os.path.abspath(dataset_path) if dataset_path else "",
            paper_hash)


def _cache_get(key):
    with _EXPERIMENT_CACHE_LOCK:
        hit = _EXPERIMENT_CACHE.get(key)
    if hit is None:
        return None
    script, assumptions = hit
    return script, list(assumptions)


def _cache_put(key, script, assumptions):
    with _EXPERIMENT_CACHE_LOCK:
        if len(_EXPERIMENT_CACHE) >= _EXPERIMENT_CACHE_MAX:
            _EXPERIMENT_CACHE.clear()
        _EXPERIMENT_CACHE[key] = (script, tuple(assumptions))
    return script, list(assumptions)


def clear_experiment_cache():
    with _EXPERIMENT_CACHE_LOCK:
        _EXPERIMENT_CACHE.clear()


def _template_first_applicable(claim, dataset_path) -> bool:
    """Known dataset (registry or supplied file) + matched method template."""
    if not dataset_path and lookup_dataset(claim.dataset or "") is None:
        return False
    metric_raw = str(claim.metric or "accuracy")[:128].lower() \
        .replace(" ", "-")
    task = "regression" if metric_raw in _REGRESSION_METRICS else "classification"
    return resolve_method(claim.method or "", task)["matched"]


def generate_experiment(claim, experiment: str = "reimplement",
                        dataset_path: str = None, paper_text: str = "",
                        prefer_llm: bool = True) -> tuple:
    """Return (script, assumptions) for experiment kind.

    Kinds: demo/sample (built-in sample claim template), template,
    llm (forces LLM), reimplement/auto (template-first: template when
    dataset+method match, else LLM when available, else template).

    Raises ValueError when no generator can produce an experiment
    for lack of data/method (a Not Reproducible finding), and
    llm.LLMInfraError when the LLM provider/config/transport failed
    and no template fallback could generate (an infrastructure
    failure -- callers must not issue a verdict for it).
    """
    kind = (experiment or "reimplement").lower()
    if kind in ("demo", "sample"):
        from .demo import sample_claim
        return generate_template_experiment(sample_claim(), dataset_path=None)

    if kind == "llm":
        key = _cache_key(claim, "llm", dataset_path, paper_text)
        hit = _cache_get(key)
        if hit:
            return hit
        script, assumptions = generate_llm_experiment(claim, paper_text)
        return _cache_put(key, script, assumptions)

    if kind in ("reimplement", "auto") and prefer_llm \
            and _template_first_applicable(claim, dataset_path):
        key = _cache_key(claim, "template-first", dataset_path, paper_text)
        hit = _cache_get(key)
        if hit:
            return hit
        try:
            script, assumptions = generate_template_experiment(
                claim, dataset_path)
        except ValueError:
            # Registry dataset with no built-in loader (e.g. ImageNet):
            # template cannot generate, so the LLM gets its turn. An
            # LLMInfraError from here propagates typed: the template
            # already proved it cannot generate, so there is no
            # fallback left and the pipeline ends the run failed
            # (no verdict), never Not Reproducible.
            if not llm_svc.llm_available():
                raise
            script, assumptions = generate_llm_experiment(claim, paper_text)
            assumptions.insert(0, "Template could not generate this "
                                  "dataset; LLM code generation used.")
            return _cache_put(key, script, assumptions)
        assumptions.insert(0, _TEMPLATE_FIRST_NOTE)
        return _cache_put(key, script, assumptions)

    if kind in ("reimplement", "auto") and prefer_llm \
            and llm_svc.llm_available():
        # Unknown dataset or unmatched method: LLM preferred (template
        # would raise, or approximate the method with a baseline).
        key = _cache_key(claim, "llm", dataset_path, paper_text)
        hit = _cache_get(key)
        if hit:
            return hit
        try:
            script, assumptions = generate_llm_experiment(claim, paper_text)
        except llm_svc.LLMInfraError as exc:
            # Provider/config/transport failure (retired model, bad
            # key, rate limit, timeout, malformed response...): the
            # template still gets its turn where it can generate
            # (known dataset, baseline method). Where it cannot
            # (unknown dataset / no loader), re-raise the infra
            # error -- masking it behind the template's ValueError
            # would turn a broken LLM setup into a Not
            # Reproducible verdict about the paper.
            try:
                script, assumptions = generate_template_experiment(
                    claim, dataset_path)
            except ValueError as template_exc:
                raise llm_svc.LLMInfraError(
                    f"{exc} Template fallback also unavailable: "
                    f"{template_exc}",
                    status_code=exc.status_code,
                    model=exc.model) from exc
            # Not cached: a later run may succeed with the LLM.
            assumptions.insert(
                0, f"LLM code generation failed ({exc}); template "
                   "reimplementation used instead.")
            return script, assumptions
        except Exception:
            # LLM output failed validation etc.: template fallback,
            # and if the template cannot generate either, its
            # ValueError (missing data/method) is the finding.
            # Not cached: a later run may succeed with the LLM.
            script, assumptions = generate_template_experiment(
                claim, dataset_path)
            assumptions.insert(0, "LLM code generation failed; template "
                                  "reimplementation used instead.")
            return script, assumptions
        return _cache_put(key, script, assumptions)

    key = _cache_key(claim, "template", dataset_path, paper_text)
    hit = _cache_get(key)
    if hit:
        return hit
    script, assumptions = generate_template_experiment(claim, dataset_path)
    return _cache_put(key, script, assumptions)
