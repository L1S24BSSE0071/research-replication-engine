from app.services.artifacts import filter_relevant
from app.services.extraction import (dedupe_and_rank, extract_claims_heuristic,
                                     paper_context)

PAPER = (
    "Comparative analysis of classifiers for breast cancer classification "
    "using the Wisconsin Breast Cancer Dataset. The dataset contains 569 "
    "records. We used an 80/20 train/test split. "
    "The results show that Random Forest achieved the highest accuracy at "
    "94.07%, outperforming SVM with 90.06% accuracy and KNN with 90.00% "
    "accuracy. Random Forest accuracy was 94.07% in the table as well. "
    "Later, accuracy of 0.9407 was reported again for Random Forest."
)


def test_dataset_carried_from_paper_context():
    claims = extract_claims_heuristic(PAPER)
    assert claims
    assert all(c["dataset"] == "Breast Cancer Wisconsin" for c in claims)
    assert all("80/20" in c["conditions"] for c in claims)


def test_dataset_never_invented():
    claims = extract_claims_heuristic(
        "Our method achieved an accuracy of 91.5% on the held-out set.")
    assert claims and claims[0]["dataset"] == ""


def test_paper_context_uses_title():
    ctx = paper_context("accuracy of 0.9 was reached.",
                        title="Intrusion detection on NSL-KDD")
    assert ctx["dataset"] == "NSL-KDD"


def test_dedupe_percent_and_fraction_and_cap():
    claims = [{"dataset": "Iris", "method": "Random Forest",
               "metric": "accuracy", "reported_value": 94.07,
               "unit": "percent", "conditions": "", "confidence": 0.6},
              {"dataset": "", "method": "Random Forest",
               "metric": "accuracy", "reported_value": 0.9407,
               "unit": "fraction", "conditions": "", "confidence": 0.6}]
    out = dedupe_and_rank(claims)
    assert len(out) == 1 and out[0]["dataset"] == "Iris"

    many = [{"dataset": "", "method": f"M{i}", "metric": "accuracy",
             "reported_value": 50 + i, "unit": "percent", "conditions": "",
             "confidence": 0.6} for i in range(35)]
    assert len(dedupe_and_rank(many)) == 15


def test_artifact_filter_drops_method_only_models():
    artifacts = [
        {"kind": "model", "source": "Hugging Face",
         "title": "ptigrero/RandomForestProdCredito", "description": "",
         "url": "https://huggingface.co/ptigrero/RandomForestProdCredito",
         "meta": {}},
        {"kind": "model", "source": "Hugging Face",
         "title": "someone/breast-cancer-wisconsin-rf", "description": "",
         "url": "https://huggingface.co/someone/breast-cancer-wisconsin-rf",
         "meta": {}},
        {"kind": "code", "source": "GitHub", "title": "x/random-forest",
         "description": "", "url": "https://github.com/x/random-forest",
         "meta": {}},
    ]
    kept, dropped = filter_relevant(
        artifacts, "Breast Cancer Wisconsin",
        "Breast cancer classification with Random Forest", "Random Forest")
    titles = [a["title"] for a in kept]
    assert "ptigrero/RandomForestProdCredito" not in titles
    assert "someone/breast-cancer-wisconsin-rf" in titles
    assert dropped == 1
    # Relevant artifact ranks first.
    assert kept[0]["title"] == "someone/breast-cancer-wisconsin-rf"


def test_artifact_filter_caps_per_source():
    artifacts = [
        {"kind": "dataset", "source": "Kaggle",
         "title": f"user/breast-cancer-{i}", "description": "",
         "url": f"https://kaggle.com/user/breast-cancer-{i}", "meta": {}}
        for i in range(20)]
    kept, dropped = filter_relevant(artifacts, "Breast Cancer Wisconsin",
                                    "Breast cancer study", "Random Forest")
    assert len(kept) == 8 and dropped == 12
