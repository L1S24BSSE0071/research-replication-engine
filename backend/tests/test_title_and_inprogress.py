"""Paper title extraction (metadata / page-1 font / text / filename),
PATCH /papers/{id}, and the in-progress cumulative verdict.
"""
import fitz
import pytest

from app.database import SessionLocal
from app.models import Run
from app.services.ingestion import (clean_title, extract_pdf_title,
                                    title_from_text)
from app.services.paper_report import aggregate

BODY = [
    ("This paper studies classification accuracy on benchmark datasets", 300, 10),
    ("and reports results across several models with repeated seeds.", 318, 10),
    ("Further experiments confirm the trend under different conditions.", 336, 10),
]


def make_pdf(metadata_title=None, lines=()):
    doc = fitz.open()
    page = doc.new_page()
    for text, y, size in lines:
        page.insert_text((72, y), text, fontsize=size)
    if metadata_title is not None:
        doc.set_metadata({"title": metadata_title})
    data = doc.tobytes()
    doc.close()
    return data


def make_pdf_pages(metadata_title=None, pages=()):
    """Multi-page variant: pages is a list of (text, y, size) lists."""
    doc = fitz.open()
    for lines in pages:
        page = doc.new_page()
        for text, y, size in lines:
            page.insert_text((72, y), text, fontsize=size)
    if metadata_title is not None:
        doc.set_metadata({"title": metadata_title})
    data = doc.tobytes()
    doc.close()
    return data


# Live regression: the journal running head below (also copied into
# the PDF metadata title) beat the real, larger-font title.
RUNNING_HEADER = "Bayrakçı et al. / AAIR vol 2(2022) 7-14"
REAL_TITLE = "Classification of Iris Flower by Random Forest Algorithm"


# ---------------------------------------------------------------- clean_title
@pytest.mark.parametrize("candidate", [
    "IJEM-V15-N4-3",                      # filename/manuscript code
    "IJEM V15 N4 3",                      # same code, spaces for hyphens
    "https://example.com/some-paper",     # URL
    "www.example.com/paper",
    "untitled",
    "Untitled Paper",
    "12345",                              # mostly digits
    "42",                                 # page number
    "Deep",                               # single token
    "10.1234/abcd.2024.1",                # DOI
    "doi: 10.1234/abcd.2024.1",
    "International Journal of Engineering, Vol. 15, Issue 4",
    "Proceedings of the International Conference on Examples",
    "Microsoft Word - IJEM-V15-N4-3",     # wrapper around junk
    "",
    None,
])
def test_clean_title_rejects_junk(candidate):
    assert clean_title(candidate) is None


def test_clean_title_keeps_real_titles_and_strips_word_prefix():
    assert clean_title("Deep Learning for Iris Classification") == \
        "Deep Learning for Iris Classification"
    assert clean_title(
        "Microsoft Word - Deep Learning for Iris Classification.docx") == \
        "Deep Learning for Iris Classification"
    assert clean_title("  Attention   Mechanisms\nfor Sequences ") == \
        "Attention Mechanisms for Sequences"


# ------------------------------------------------------------- extract title
def test_big_title_wins_over_junk_metadata_and_code_filename():
    pdf = make_pdf("IJEM-V15-N4-3", [
        ("International Journal of Engineering and Management", 60, 9),
        ("Deep Learning Approaches for", 110, 20),
        ("Iris Flower Classification", 140, 20),
        ("Jane Smith, John Doe", 175, 11),
        ("Abstract", 205, 11),
    ] + BODY)
    assert extract_pdf_title(pdf, "IJEM-V15-N4-3.pdf") == \
        "Deep Learning Approaches for Iris Flower Classification"


def test_good_metadata_title_wins():
    pdf = make_pdf("Attention Mechanisms for Sequence Modelling",
                   [("Some Other Heading Here", 110, 20)] + BODY)
    assert extract_pdf_title(pdf, "IJEM-V15-N4-3.pdf") == \
        "Attention Mechanisms for Sequence Modelling"


def test_microsoft_word_metadata_prefix_stripped():
    pdf = make_pdf(
        "Microsoft Word - Deep Learning for Iris Classification.docx", BODY)
    assert extract_pdf_title(pdf, "IJEM-V15-N4-3.pdf") == \
        "Deep Learning for Iris Classification"


def test_no_title_anywhere_falls_back_to_cleaned_filename_only():
    pdf = make_pdf("", [("Abstract", 100, 10)] + BODY)
    assert extract_pdf_title(pdf, "IJEM-V15-N4-3.pdf") is None
    assert extract_pdf_title(pdf, "deep_learning_iris_study.pdf") == \
        "deep learning iris study"
    assert extract_pdf_title(b"not a pdf", "IJEM-V15-N4-3.pdf") is None


def test_title_from_text_skips_headers_and_stops_at_authors():
    text = ("International Journal of Examples\n"
            "Vol. 3, Issue 2\n"
            "A Study of Neural Networks\n"
            "for Image Classification\n"
            "Jane Smith, John Doe\n"
            "Abstract\nWe study neural networks.")
    assert title_from_text(text) == \
        "A Study of Neural Networks for Image Classification"
    # Abstract first: following prose is not a title.
    assert title_from_text("Abstract\nWe study neural networks for "
                           "image classification tasks in depth.") is None


# ------------------------------------------------------------ running heads
@pytest.mark.parametrize("candidate", [
    RUNNING_HEADER,                       # author et al. / journal vol/pages
    "AAIR vol 2(2022) 7-14",              # same head without the authors
    "Smith et al., JMLR 24 (2023), pp. 1-25",
    "Nature 615 (2023) 123-130",          # journal volume (year) pages
    "AAIR 2022;2:7-14",                   # journal year;volume:pages
    "Bayrakçı et al.",                    # bare attribution fragment
    "Smith et al. (2022)",
])
def test_clean_title_rejects_running_headers(candidate):
    assert clean_title(candidate) is None


@pytest.mark.parametrize("candidate", [
    # Legitimate titles mentioning et al. / a year / a volume: the
    # words after the citation cluster are a real subtitle.
    "Revisiting Smith et al. (2022): A Replication of Iris Flower "
    "Classification",
    "What Smith et al. Taught Us About Iris Classification in 2022",
    "Iris Classification in 2022: A Random Forest Study",
    "Smith et al. Revisited: Iris Classification with Random Forests",
    "Deep Learning Volume 2: Advances in Iris Classification Methods",
])
def test_clean_title_keeps_legitimate_et_al_and_year_titles(candidate):
    assert clean_title(candidate) == candidate


def test_running_header_metadata_and_page_top_lose_to_larger_title():
    pdf = make_pdf_pages(RUNNING_HEADER, [
        [(RUNNING_HEADER, 36, 9),
         (REAL_TITLE, 110, 16),
         ("Jane Smith, John Doe", 145, 11),
         ("Abstract", 175, 11)] + BODY,
        [(RUNNING_HEADER, 36, 9)] + BODY,
        [(RUNNING_HEADER, 36, 9)] + BODY,
    ])
    assert extract_pdf_title(pdf, "iris.pdf") == REAL_TITLE


def test_title_from_text_skips_running_header():
    text = (f"{RUNNING_HEADER}\n{REAL_TITLE}\n"
            "Jane Smith, John Doe\nAbstract\nWe classify iris flowers.")
    assert title_from_text(text) == REAL_TITLE
    # Header split across two extracted lines is skipped too.
    split = ("Bayrakçı et al.\nAAIR vol 2(2022) 7-14\n"
             f"{REAL_TITLE}\nJane Smith, John Doe\nAbstract\n"
             "We classify iris flowers.")
    assert title_from_text(split) == REAL_TITLE


def test_repeated_short_title_header_loses_to_real_title():
    # No citation metadata to pattern-match: only the repetition in
    # the top margin (and the metadata copy of it) marks this short
    # title as the running head rather than the paper title.
    header = "Iris Flower Classification"
    pdf = make_pdf_pages(header, [
        [(header, 36, 9),
         (REAL_TITLE, 110, 16),
         ("Jane Smith, John Doe", 145, 11),
         ("Abstract", 175, 11)] + BODY,
        [(header, 36, 9)] + BODY,
        [(header, 36, 9)] + BODY,
    ])
    assert extract_pdf_title(pdf, "iris.pdf") == REAL_TITLE


def test_repeated_header_skipped_when_title_not_prominent():
    # Title set in body size: the font heuristic abstains, so the
    # text heuristic must skip the repeated running head itself.
    header = "Iris Flower Classification"
    pdf = make_pdf_pages("", [
        [(header, 36, 10),
         (REAL_TITLE, 110, 10),
         ("Jane Smith, John Doe", 140, 10),
         ("Abstract", 170, 10)] + BODY,
        [(header, 36, 10)] + BODY,
    ])
    assert extract_pdf_title(pdf, "iris.pdf") == REAL_TITLE


def test_real_title_repeated_as_running_head_still_wins():
    # Metadata holds the real title; it recurs as the running head
    # on later pages but is not page 1's top-margin line.
    pdf = make_pdf_pages(REAL_TITLE, [
        [(RUNNING_HEADER, 36, 9),
         (REAL_TITLE, 110, 16),
         ("Jane Smith, John Doe", 145, 11),
         ("Abstract", 175, 11)] + BODY,
        [(REAL_TITLE, 36, 9)] + BODY,
    ])
    assert extract_pdf_title(pdf, "iris.pdf") == REAL_TITLE


def test_junk_largest_block_falls_through_to_title_block():
    # A big journal masthead abbreviation is not a title; the next
    # prominent block (the real title) should win instead of giving
    # up to the filename.
    pdf = make_pdf("", [
        ("AAIR", 60, 24),
        (REAL_TITLE, 110, 16),
        ("Jane Smith, John Doe", 145, 11),
        ("Abstract", 175, 11),
    ] + BODY)
    assert extract_pdf_title(pdf, "iris.pdf") == REAL_TITLE


# ------------------------------------------------------------------ API side
def upload(client, pdf, filename):
    r = client.post("/papers/upload",
                    files={"file": (filename, pdf, "application/pdf")})
    assert r.status_code == 201, r.text
    return r.json()


def test_upload_uses_extracted_title_not_filename_code(client):
    pdf = make_pdf("IJEM-V15-N4-3", [
        ("Deep Learning Approaches for", 110, 20),
        ("Iris Flower Classification", 140, 20),
        ("Jane Smith, John Doe", 175, 11),
        ("Abstract", 205, 11),
    ] + BODY)
    body = upload(client, pdf, "IJEM-V15-N4-3.pdf")
    assert body["title"] == \
        "Deep Learning Approaches for Iris Flower Classification"
    assert body["source"] == "pdf" and body["claims"] == []


def test_upload_without_any_title_is_untitled(client):
    pdf = make_pdf("", [("Abstract", 100, 10)] + BODY)
    assert upload(client, pdf, "IJEM-V15-N4-3.pdf")["title"] == \
        "Untitled paper"


def test_create_paper_from_text_extracts_title(client):
    text = ("A Study of Neural Networks\n"
            "for Image Classification\n"
            "Jane Smith, John Doe\n"
            "Abstract\nWe study neural networks.")
    r = client.post("/papers", json={"text": text})
    assert r.status_code == 201, r.text
    assert r.json()["title"] == \
        "A Study of Neural Networks for Image Classification"
    r = client.post("/papers", json={"text": "Abstract\nWe study things "
                                     "in considerable depth here."})
    assert r.json()["title"] == "Untitled paper"
    # An explicit title still wins.
    r = client.post("/papers", json={"title": "My Own Title", "text": text})
    assert r.json()["title"] == "My Own Title"


def test_patch_paper_title(client):
    r = client.post("/papers", json={"title": "Old Title",
                                     "text": "Some paper text."})
    paper_id = r.json()["id"]
    r = client.patch(f"/papers/{paper_id}",
                     json={"title": "  A   Better Title  "})
    assert r.status_code == 200, r.text
    assert r.json()["title"] == "A Better Title"
    assert r.json()["claims"] == []
    assert client.get(f"/papers/{paper_id}").json()["title"] == \
        "A Better Title"
    assert client.patch(f"/papers/{paper_id}",
                        json={"title": ""}).status_code == 422
    assert client.patch(f"/papers/{paper_id}",
                        json={"title": "   "}).status_code == 422
    assert client.patch(f"/papers/{paper_id}",
                        json={"title": "x" * 513}).status_code == 422
    assert client.patch("/papers/999999",
                        json={"title": "Nope"}).status_code == 404


# ------------------------------------------------------- in-progress verdict
def aggregate_of(verdicts, total=None, active=0):
    """verdicts: list of verdict-or-None per confirmed claim."""
    claims, runs = [], {}
    for i, verdict in enumerate(verdicts, start=1):
        claims.append({"id": i, "confirmed": True, "dataset": "Iris",
                       "method": "RF", "metric": "accuracy",
                       "reported_value": 0.97, "unit": "fraction"})
        if verdict:
            runs[i] = [{"id": i, "status": "completed", "verdict": verdict,
                        "claimed_value": 0.97, "mean": 0.96, "std": 0.01,
                        "ci_low": 0.95, "ci_high": 0.97}]
    for j in range(active):
        claim_id = len(verdicts) - j
        runs.setdefault(claim_id, []).append(
            {"id": 1000 + j, "status": "running", "verdict": "",
             "claimed_value": None, "mean": None, "std": None,
             "ci_low": None, "ci_high": None})
    return aggregate(claims, runs)


def test_in_progress_below_half_stays_pending_with_provisional():
    agg = aggregate_of(["Replicated"] * 4 + [None] * 43)
    assert agg["overall_verdict"] == "Pending"
    assert agg["in_progress"] is True
    assert agg["provisional_verdict"] == "Replicated"
    assert agg["verdict_label"] == "Pending · in progress (4/47 done)"
    assert agg["progress"] == {"done": 4, "total": 47, "active": 0}
    assert "in progress" in agg["rule"]


def test_in_progress_at_or_above_half_shows_computed_labelled():
    agg = aggregate_of(["Replicated", "Replicated",
                        "Partially Replicated", None])
    assert agg["overall_verdict"] == "Partially Replicated"
    assert agg["in_progress"] is True
    assert agg["provisional_verdict"] == "Partially Replicated"
    assert agg["verdict_label"] == \
        "Partially Replicated · in progress (3/4 done)"
    half = aggregate_of(["Replicated", "Replicated", None, None])
    assert half["overall_verdict"] == "Replicated"
    assert half["verdict_label"] == "Replicated · in progress (2/4 done)"


def test_complete_and_empty_are_not_in_progress():
    agg = aggregate_of(["Replicated", "Replicated"])
    assert agg["overall_verdict"] == "Replicated"
    assert agg["in_progress"] is False
    assert agg["provisional_verdict"] is None
    assert agg["verdict_label"] == "Replicated"
    empty = aggregate_of([])
    assert empty["overall_verdict"] == "Pending"
    assert empty["in_progress"] is False
    assert empty["provisional_verdict"] is None
    assert empty["verdict_label"] == "Pending"
    assert empty["progress"] == {"done": 0, "total": 0, "active": 0}


def test_none_done_is_pending_in_progress_without_provisional():
    agg = aggregate_of([None, None, None], active=1)
    assert agg["overall_verdict"] == "Pending"
    assert agg["in_progress"] is True
    assert agg["provisional_verdict"] is None
    assert agg["verdict_label"] == "Pending · in progress (0/3 done)"
    assert agg["progress"] == {"done": 0, "total": 3, "active": 1}


# ------------------------------------------------- summaries + markdown (API)
def make_paper_with_runs(client, verdicts):
    r = client.post("/papers", json={"title": "Progress paper",
                                     "text": "Some paper text."})
    paper_id = r.json()["id"]
    claim_ids = []
    for _ in verdicts:
        r = client.post(f"/papers/{paper_id}/claims", json={
            "dataset": "Iris", "method": "Random Forest",
            "metric": "accuracy", "reported_value": 0.97,
            "unit": "fraction", "confirmed": True})
        claim_ids.append(r.json()["id"])
    db = SessionLocal()
    try:
        for claim_id, verdict in zip(claim_ids, verdicts):
            if verdict:
                db.add(Run(claim_id=claim_id, status="completed",
                           verdict=verdict, mode="reimplement",
                           claimed_value=0.97, mean=0.96, std=0.01,
                           ci_low=0.95, ci_high=0.97, results=[],
                           assumptions=[], environment={}, config={},
                           progress={}, logs="", notes=""))
        db.commit()
    finally:
        db.close()
    return paper_id


def test_summaries_and_markdown_carry_in_progress_fields(client):
    paper_id = make_paper_with_runs(
        client, ["Replicated", None, None, None])
    detail = client.get(f"/papers/{paper_id}").json()
    assert detail["overall_verdict"] == "Pending"
    assert detail["in_progress"] is True
    assert detail["verdict_label"] == "Pending · in progress (1/4 done)"
    assert detail["provisional_verdict"] == "Replicated"
    assert detail["progress"] == {"done": 1, "total": 4, "active": 0}
    listed = [p for p in client.get("/papers").json()
              if p["id"] == paper_id][0]
    assert listed["verdict_label"] == detail["verdict_label"]
    assert listed["in_progress"] is True
    assert listed["progress"] == detail["progress"]

    report = client.get(f"/papers/{paper_id}/report").json()
    assert report["verdict_label"] == "Pending · in progress (1/4 done)"
    markdown = client.get(f"/papers/{paper_id}/report/markdown").text
    assert "Overall verdict: Pending · in progress (1/4 done)" in markdown
    assert "Provisional verdict from completed claims: Replicated" \
        in markdown

    # No confirmed claims: overall/label stay null ("not started").
    r = client.post("/papers", json={"title": "Empty paper",
                                     "text": "Some paper text."})
    empty = client.get(f"/papers/{r.json()['id']}").json()
    assert empty["overall_verdict"] is None
    assert empty["verdict_label"] is None
    assert empty["in_progress"] is False
    assert empty["provisional_verdict"] is None
    assert empty["progress"] == {"done": 0, "total": 0, "active": 0}
