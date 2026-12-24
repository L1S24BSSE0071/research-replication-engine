"""Headline discrimination: related-work/table values must not slip
through as the paper's own claims, and a claim needs a method attributed
in its sentence or nearby context.

Regression cases are the exact live examples: the cited KNN literature
value that became an "SVM 0.8" claim, a method-less 0.17 accuracy row,
and a method-less 0.97 whose ANN was named in the prior clause -- while
the genuine Breast Cancer Wisconsin headlines (Random Forest 94.07%,
SVM 90.06%, KNN 90%) and Random Forest 97% on Iris must survive.
"""
import json

from app.services import extraction
from app.services.claim_values import adjust_confidence, junk_reason
from app.services.extraction import (dedupe_and_rank, extract_claims_heuristic,
                                     extract_claims_llm)

LITERATURE = (
    "KNN combined with feature selection techniques for land sale price "
    "prediction, reported improved accuracy in breast cancer "
    "classification, achieving up to 80% accuracy [16]. The use of "
    "backward elimination in SVM classification resulted in fewer "
    "features.")

GENUINE_PAPER = (
    "Comparative analysis of classifiers for breast cancer classification "
    "using the Wisconsin Breast Cancer Dataset. The dataset contains 569 "
    "records. We used an 80/20 train/test split. "
    "The results show that Random Forest achieved the highest accuracy at "
    "94.07%, outperforming SVM with 90.06% accuracy and KNN with 90.00% "
    "accuracy.")


def _claim(**over):
    base = {"dataset": "Breast Cancer Wisconsin", "method": "SVM",
            "metric": "accuracy", "reported_value": 0.8, "unit": "fraction",
            "conditions": "", "confidence": 0.85,
            "source_text": "SVM achieved an accuracy of 0.8."}
    base.update(over)
    return base


def test_cited_literature_value_dropped_heuristic():
    # The 80% is KNN's cited result; SVM only appears in the NEXT
    # sentence and must not be borrowed as its method.
    assert extract_claims_heuristic(LITERATURE) == []


def test_cited_literature_value_dropped_llm_claim():
    # Same sentence as the LLM returned it: method SVM, value 0.8.
    out = dedupe_and_rank([_claim(source_text=LITERATURE)])
    assert out == []
    assert "related-work" in junk_reason(_claim(source_text=LITERATURE))


def test_related_work_phrasing_variants_dropped():
    for source in (
            "Previous studies reported an accuracy of 80% [3].",
            "Prior work achieved 80% accuracy on this dataset.",
            "Smith et al. reported 80% accuracy for KNN [16].",
            "In the literature, accuracy of up to 80% has been reported."):
        assert dedupe_and_rank([_claim(source_text=source)]) == [], source


def test_own_result_contrasted_with_cited_value_kept():
    # One sentence, two values: the cited 80% is dropped, the authors'
    # own 90.06% (own-work marker before the value) is kept.
    claims = extract_claims_heuristic(
        "Previous work reported 80% accuracy with KNN [16], but our SVM "
        "achieved 90.06% accuracy on the Wisconsin Breast Cancer Dataset.")
    assert [(c["method"], c["reported_value"]) for c in claims] == [
        ("SVM", 0.9006)]


def test_own_result_mentioning_previous_work_kept():
    claims = extract_claims_heuristic(
        "Unlike previous work, our Random Forest achieved 94.07% accuracy "
        "on the Wisconsin Breast Cancer Dataset.")
    assert [(c["method"], c["reported_value"]) for c in claims] == [
        ("Random Forest", 0.9407)]


def test_citation_for_dataset_or_method_does_not_drop_own_result():
    for text, method, value in (
            ("On the Wisconsin Breast Cancer Dataset [12], Random Forest "
             "achieved 94.07% accuracy.", "Random Forest", 0.9407),
            ("Using SVM [16], we achieved 90.06% accuracy on the "
             "Wisconsin Breast Cancer Dataset.", "SVM", 0.9006)):
        claims = extract_claims_heuristic(text)
        assert [(c["method"], c["reported_value"]) for c in claims] == [
            (method, value)], text


def test_achieving_up_to_without_citation_penalised_not_dropped():
    claims = extract_claims_heuristic(
        "KNN achieved up to 80% accuracy in breast cancer classification.")
    assert len(claims) == 1
    assert claims[0]["confidence"] < 0.6
    assert "extraction note" in claims[0]["source_text"]


def test_methodless_implausible_value_dropped():
    # The live method-less 0.17 accuracy row, stated with a headline verb.
    out = dedupe_and_rank([_claim(
        method="", reported_value=0.17,
        source_text="The model reached an accuracy of 0.17 on the "
                    "test set.")])
    assert out == []
    assert extract_claims_heuristic(
        "The model reached an accuracy of 0.17 on the test set.") == []


def test_methodless_plausible_value_kept_at_very_low_confidence():
    out = dedupe_and_rank([
        _claim(method="", reported_value=0.97, dataset="Iris",
               source_text="An accuracy of 0.97 was achieved on the "
                           "test set."),
        _claim(method="Random Forest", reported_value=0.97, dataset="Iris",
               source_text="Random Forest achieved an accuracy of 0.97 "
                           "on the Iris dataset.")])
    # Genuine attributed claim ranks first; the unattributed copy is kept
    # only at very low confidence with the reason recorded in source_text
    # (the claim schema has no dedicated field for it).
    assert out[0]["method"] == "Random Forest"
    assert out[1]["method"] == "" and out[1]["confidence"] <= 0.25
    assert "no method attributed" in out[1]["source_text"]


def test_method_not_borrowed_from_next_sentence():
    claims = extract_claims_heuristic(
        "Accuracy reached 80% in the first experiments. SVM was then "
        "tuned with backward elimination.")
    assert claims and claims[0]["method"] == ""
    assert claims[0]["confidence"] <= 0.25


def test_ann_named_in_prior_sentence_attributed():
    claims = extract_claims_heuristic(
        "An ANN was trained on the Iris dataset. It achieved an accuracy "
        "of 0.97 on the test set.")
    assert [(c["method"], c["reported_value"], c["dataset"])
            for c in claims] == [("ANN", 0.97, "Iris")]


def test_ann_named_in_prior_clause_attributed_for_llm_claim():
    # LLM left method empty although its source sentence names the ANN.
    out = dedupe_and_rank([_claim(
        method="", reported_value=0.97, dataset="Iris",
        source_text="The ANN classifier was evaluated, achieving an "
                    "accuracy of 0.97.")])
    assert out[0]["method"] == "ANN"
    assert out[0]["confidence"] > 0.25


def test_value_continuing_related_work_sentence_dropped():
    assert extract_claims_heuristic(
        "Smith et al. reported results for SVM on this task [16]. "
        "The accuracy was 80%.") == []


def test_genuine_breast_cancer_headlines_kept_with_own_methods():
    claims = extract_claims_heuristic(GENUINE_PAPER)
    assert [(c["method"], c["reported_value"]) for c in claims] == [
        ("Random Forest", 0.9407), ("SVM", 0.9006), ("KNN", 0.9)]
    assert all(c["dataset"] == "Breast Cancer Wisconsin" for c in claims)
    assert all(c["confidence"] >= 0.5 for c in claims)


def test_genuine_iris_headline_kept():
    claims = extract_claims_heuristic(
        "Random Forest achieved 97% accuracy on the Iris dataset.")
    assert [(c["method"], c["reported_value"], c["dataset"])
            for c in claims] == [("Random Forest", 0.97, "Iris")]


# Live full-PDF structure: a section per model, the method named in the
# heading/opening prose/table caption, then bare table rows separated
# by blank lines. Sentence+previous-sentence attribution left the ANN
# accuracy and a duplicate AUC method-less at confidence 0.25, because
# the ANN prose value sits two sentences after its mention and the
# table rows sit several rows below the caption.
PER_MODEL_SECTIONS = """
Classification of the Iris dataset was performed with three models.

4.1 Random Forest
The trained Random Forest model was tested on the held-out test set. It achieved an accuracy of approximately 97%. Table 2. Evaluation results of Random Forest are shown below.

Sensitivity 0.97

AUC 0.97

Accuracy 0.97

4.2 SVM
The trained SVM model was tested on the held-out test set. It achieved an accuracy of approximately 93%. Table 3. Evaluation results of SVM are shown below.

Sensitivity 0.93

AUC 0.95

Accuracy 0.93

4.3 ANN
The trained ANN model was tested on the held-out test set. The confusion matrix for the test predictions is shown in the figure. Most test samples were classified correctly. An accuracy of approximately 97% was obtained. Table 4. Evaluation results of ANN are shown below.

Sensitivity 0.97

Specificity 0.98

AUC 0.97

Accuracy 0.97
"""


def test_per_model_sections_and_tables_attribute_each_value():
    claims = extract_claims_heuristic(PER_MODEL_SECTIONS)
    # Exactly the six headlines: no method-less ANN accuracy, no
    # duplicate method-less AUC, and no table row attributed to the
    # next section's model.
    assert {(c["method"], c["metric"], c["reported_value"])
            for c in claims} == {
        ("Random Forest", "accuracy", 0.97),
        ("Random Forest", "auc", 0.97),
        ("SVM", "accuracy", 0.93),
        ("SVM", "auc", 0.95),
        ("ANN", "accuracy", 0.97),
        ("ANN", "auc", 0.97)}
    assert all(c["method"] and c["confidence"] > 0.25 for c in claims)
    assert all(c["dataset"] == "Iris" for c in claims)


def test_table_caption_attributes_rows_below_it():
    claims = extract_claims_heuristic(
        "Table 4. Evaluation results of ANN on the Iris dataset are "
        "shown below.\n\nSensitivity 0.97\n\nSpecificity 0.98\n\n"
        "AUC 0.97\n\nAccuracy 0.97\n")
    assert {(c["method"], c["metric"], c["reported_value"])
            for c in claims} == {("ANN", "auc", 0.97),
                                 ("ANN", "accuracy", 0.97)}
    assert all(c["confidence"] > 0.25 for c in claims)


def test_last_table_row_not_attributed_to_next_section_heading():
    # PDF order glues the next heading onto the last table row's
    # sentence (single newlines, no blank line): the row belongs to
    # the Random Forest table above it, not to the ANN section below.
    claims = extract_claims_heuristic(
        "Table 2. Evaluation results of Random Forest on the Iris "
        "dataset are shown below.\n\nSensitivity 0.97\n\nAUC 0.97\n\n"
        "Accuracy 0.97\n4.3 ANN\nThe trained ANN model was tested on "
        "the held-out test set.")
    assert {(c["method"], c["metric"], c["reported_value"])
            for c in claims} == {("Random Forest", "auc", 0.97),
                                 ("Random Forest", "accuracy", 0.97)}


def test_context_attribution_blocked_by_new_section_heading():
    claims = extract_claims_heuristic(
        "The trained ANN model was tested on the Iris dataset. It "
        "achieved an accuracy of 97%.\n\n5. Conclusion\n\nAccuracy "
        "reached 96% on the held-out set.")
    assert [(c["method"], c["reported_value"]) for c in claims] == [
        ("ANN", 0.97), ("", 0.96)]
    assert claims[1]["confidence"] <= 0.25


def test_context_attribution_not_borrowed_from_related_work():
    # The nearest preceding mention is a cited literature SVM two
    # sentences back: it is a barrier, not a source, so the value
    # stays method-less rather than becoming an SVM headline.
    claims = extract_claims_heuristic(
        "Smith et al. reported results for SVM on this task [16]. "
        "The classifier was evaluated on the test set. The accuracy "
        "was 80%.")
    assert claims and claims[0]["method"] == ""
    assert claims[0]["confidence"] <= 0.25
    # The authors taking over in their own voice rescues attribution.
    claims = extract_claims_heuristic(
        "Smith et al. reported results for SVM on this task [16]. "
        "We trained the classifier on the Iris dataset. The accuracy "
        "was 97%.")
    assert [(c["method"], c["reported_value"]) for c in claims] == [
        ("SVM", 0.97)]


def test_confidence_penalty_note_is_idempotent():
    claim = adjust_confidence(_claim(
        method="", reported_value=0.97,
        source_text="An accuracy of 0.97 was achieved."))
    once = claim["source_text"]
    claim = adjust_confidence(claim)
    assert claim["source_text"] == once
    assert claim["confidence"] <= 0.25


def test_llm_prompt_and_filtering(monkeypatch):
    captured = {}

    def fake_chat(prompt, timeout=None):
        captured["prompt"] = prompt
        return json.dumps([
            # Flagged literature value: filtered on own_result.
            {"dataset": "Breast Cancer Wisconsin", "method": "KNN",
             "metric": "accuracy", "reported_value": 80, "unit": "percent",
             "conditions": "", "dataset_inferred": False,
             "own_result": False,
             "source_text": "reported improved accuracy, achieving up "
                            "to 80% accuracy [16]."},
            # Unflagged literature value: caught by the post-filter.
            {"dataset": "Breast Cancer Wisconsin", "method": "SVM",
             "metric": "accuracy", "reported_value": 0.8, "unit": "fraction",
             "conditions": "", "dataset_inferred": False,
             "own_result": True, "source_text": LITERATURE},
            # Genuine headline.
            {"dataset": "Breast Cancer Wisconsin",
             "method": "Random Forest", "metric": "accuracy",
             "reported_value": 94.07, "unit": "percent", "conditions": "",
             "dataset_inferred": False, "own_result": True,
             "source_text": "Random Forest achieved the highest accuracy "
                            "at 94.07%."},
            # Method only in the prior clause of the source sentence.
            {"dataset": "Iris", "method": "", "metric": "accuracy",
             "reported_value": 0.97, "unit": "fraction", "conditions": "",
             "dataset_inferred": False, "own_result": True,
             "source_text": "The ANN classifier was evaluated, achieving "
                            "an accuracy of 0.97."},
        ])

    monkeypatch.setattr(extraction.llm_svc, "chat", fake_chat)
    claims = extract_claims_llm(GENUINE_PAPER)
    assert [(c["method"], c["reported_value"]) for c in claims] == [
        ("Random Forest", 0.9407), ("ANN", 0.97)]
    prompt = captured["prompt"]
    assert "own_result" in prompt
    assert "related-work" in prompt and "[16]" in prompt
    assert "never borrow a" in prompt
