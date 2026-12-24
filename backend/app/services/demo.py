"""Built-in sample paper (small 'try a sample' option, not the product)."""
from types import SimpleNamespace

DEMO_TITLE = "Random Forests for Breast Cancer Diagnosis (Sample Paper)"
DEMO_TEXT = (
    "Abstract. We evaluate a Random Forest classifier on the Breast Cancer "
    "Wisconsin dataset. Our method achieves an accuracy of 0.97 on a held-out "
    "test set, outperforming logistic regression baselines. The dataset "
    "contains 569 samples with 30 numeric features derived from digitised "
    "fine-needle aspirate images. We used a stratified train/test split. "
    "Code and the exact preprocessing pipeline were not released."
)


def sample_claim():
    return SimpleNamespace(
        dataset="Breast Cancer Wisconsin", method="Random Forest",
        metric="accuracy", reported_value=0.97, unit="fraction",
        conditions="stratified train/test split")
