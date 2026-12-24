import hashlib
import json
import math
import os
import re
import shutil
import threading
from datetime import datetime, timezone
from urllib.parse import urlsplit

from fastapi import (APIRouter, Depends, File, HTTPException, Query, Request,
                     UploadFile)
from fastapi.responses import JSONResponse, PlainTextResponse
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, defer

from ..config import settings
from ..database import get_db
from ..models import Artifact, Claim, Paper, Run
from ..schemas import (MAX_ID, ClaimCreate, ClaimPatch, HuntAllRequest,
                       PaperCreate, PaperFromUrlRequest, PaperPatch,
                       PathId, RunAllRequest)
from ..serializers import artifact_dict, claim_dict, paper_dict, run_dict
from ..services import ingestion, jobqueue
from ..services.claim_values import (canonical_claim, is_ratio_metric,
                                     normalise_value)
from ..services.extraction import extract_claims
from ..services.redaction import redact_obj, redact_url
from ..services.paper_report import (build_paper_report,
                                     paper_report_markdown, paper_summaries)
from ..services.pipeline import (cancel_runs, create_run_record,
                                 execute_run_record, hunt_all_claims,
                                 hunt_and_store, normalise_mode)

router = APIRouter(tags=["papers"])

# Serialises the check-for-active-run + create-run phase of run-all so
# two concurrent batch requests cannot queue the same claim twice.
_run_all_lock = threading.Lock()

_CHUNK_BYTES = 64 * 1024


def _max_upload_bytes():
    return int(float(settings.max_upload_mb) * 1024 * 1024)


def _too_large(what="Upload"):
    mb = float(settings.max_upload_mb)
    return HTTPException(
        413, f"{what} exceeds the maximum size of {mb:g} MB "
             f"(RRE_MAX_UPLOAD_MB). Split the file or raise "
             f"RRE_MAX_UPLOAD_MB and retry.")


def _validate_ratio_claim(metric, value, unit, source_text=""):
    """Reject implausible ratio-metric values (accuracy 150, -0.1, 0)
    with 422 instead of storing a claim no run can ever replicate.
    Percent magnitudes (94.07) are plausible and canonicalise to a
    fraction; non-ratio metrics (RMSE 12.5) are unrestricted."""
    if not is_ratio_metric(metric):
        return
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        number = float("nan")
    # Exact 0 is only plausible for lower-is-better error rate; a 0
    # accuracy/F1 headline is junk, not a claim.
    zero_ok = str(metric or "").strip().lower().replace("_", "-") \
        in ("error-rate", "errorrate")
    if isinstance(value, bool) or not math.isfinite(number) \
            or number < 0 or number > 100 \
            or (number == 0 and not zero_ok) \
            or normalise_value(metric, value, unit,
                               source_text or "") is None:
        raise HTTPException(
            422, f"Implausible value {value!r} for ratio metric "
                 f"{metric!r}: expected a fraction in (0, 1] or a "
                 "percent in (0, 100].")


# ------------------------------------------------------- duplicate check
_GENERIC_TITLES = {"", "untitled", "untitled paper"}
# A paper's own title/DOI sits on its first page; a *cited* paper's
# title/DOI sits in the references, far later. Head-only matching for
# those signals keeps citing papers from looking like duplicates.
_HEAD_TOKENS = 400
_DOI_HEAD_CHARS = 6000
_TITLE_STOPWORDS = {"a", "an", "the", "of", "for", "and", "or", "in",
                    "on", "to", "by", "with", "using", "via", "from",
                    "at", "as", "is", "are"}
# Titles detected as a journal/conference header name the venue, not
# the paper, so they never identify a paper by title alone (DOI,
# content and text-overlap matches still apply to such papers).
_JOURNAL_MARKERS = {"journal", "annals", "proceedings", "conference",
                    "transactions", "bulletin", "magazine"}
_DOI_RE = re.compile(r"10\s*\.\s*\d{4,9}\s*/\s*[^\s\"'<>\\]+")
_SHINGLE_SIZE = 5


def _normalise_text(text):
    return " ".join((text or "").casefold().split())


def _content_hash(text):
    normalised = _normalise_text(text)
    if not normalised:
        return None
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


def _phrase_tokens(text):
    return re.sub(r"[^a-z0-9]+", " ", (text or "").casefold()).split()


def _normalise_title(title):
    normalised = " ".join(_phrase_tokens(title))
    return "" if normalised in _GENERIC_TITLES else normalised


def _normalise_arxiv_id(arxiv_id):
    value = (arxiv_id or "").strip().casefold()
    value = re.sub(r"^arxiv:\s*", "", value)
    value = re.sub(r"v\d+$", "", value)  # version suffix is not identity
    return value


def _extract_dois(text):
    dois = set()
    for match in _DOI_RE.finditer(text or ""):
        # PDF extraction may split a DOI with spaces around "." / "/".
        doi = re.sub(r"\s+", "", match.group(0)).casefold()
        doi = doi.rstrip(".,;:!?")
        # Drop closing brackets that belong to the surrounding prose,
        # keeping balanced ones that are part of the DOI itself.
        while doi and doi[-1] in ")]}" and \
                doi.count(doi[-1]) > doi.count(
                    {")": "(", "]": "[", "}": "{"}[doi[-1]]):
            doi = doi[:-1].rstrip(".,;:!?")
        suffix = doi.split("/", 1)[1] if "/" in doi else ""
        if suffix and any(c.isalnum() for c in suffix):
            dois.add(doi)
    return dois


def _head_dois(title, text):
    return _extract_dois(title) \
        | _extract_dois((text or "")[:_DOI_HEAD_CHARS])


def _distinctive_tokens(normalised_title):
    return {token for token in normalised_title.split()
            if len(token) >= 3 and token not in _TITLE_STOPWORDS}


def _is_journal_header(normalised_title):
    return bool(set(normalised_title.split()) & _JOURNAL_MARKERS)


def _title_needle(normalised_title):
    """The title as a phrase worth searching for in another paper's
    head, or "" when it is too short/generic (or a journal header)
    for its mere appearance to mean "same paper"."""
    if len(normalised_title.split()) < 4 \
            or len(normalised_title) < 20 \
            or len(_distinctive_tokens(normalised_title)) < 3 \
            or _is_journal_header(normalised_title):
        return ""
    return normalised_title


def _shingles(tokens):
    return {tuple(tokens[i:i + _SHINGLE_SIZE])
            for i in range(len(tokens) - _SHINGLE_SIZE + 1)}


def _title_tokens_in_head(normalised_title, head_token_set):
    """Most of the title's distinctive words appear in the other
    text's head (title reworded/reordered by extraction). Weak on
    its own -- a same-topic abstract shares these words -- so the
    caller only uses it corroborated by text overlap."""
    distinctive = _distinctive_tokens(normalised_title)
    if len(distinctive) < 4 or _is_journal_header(normalised_title):
        return False
    return len(distinctive & head_token_set) / len(distinctive) >= 0.85


def _similar_title(one, other):
    """One title's words are a subset of the other's (subtitle
    dropped/added), with enough distinctive words that a different
    paper sharing the subset is implausible."""
    if not one or not other or one == other \
            or _is_journal_header(one) or _is_journal_header(other):
        return False
    one_tokens, other_tokens = set(one.split()), set(other.split())
    smaller, larger = sorted((one_tokens, other_tokens), key=len)
    return len(smaller) >= 5 and smaller <= larger \
        and len(_distinctive_tokens(" ".join(smaller))) >= 4


def find_duplicate(db, title, arxiv_id, full_text):
    """Best duplicate match among existing papers, or None.

    Computed on the fly (no schema change). Priority: arXiv id and
    DOI (explicit identity; DOIs are read from the title and the
    head of the text only, so a cited paper's DOI in the references
    does not match), identical content, identical title, one
    paper's title appearing in the head of the other's text (the
    excerpt-vs-full-PDF case, where the PDF's detected title may be
    a journal header while the real title is in its first page),
    strong word-shingle containment of the shorter text in the
    longer (an abstract/results excerpt inside the full text),
    title words in the head corroborated by moderate overlap, and
    finally subset titles. Generic/journal-header titles and short
    or generic texts never match on the weaker signals.
    Personal scale: hashing stored texts per create is fine.
    """
    wanted_arxiv = _normalise_arxiv_id(arxiv_id)
    wanted_hash = _content_hash(full_text)
    wanted_title = _normalise_title(title)
    wanted_dois = _head_dois(title, full_text)
    if not (wanted_arxiv or wanted_hash or wanted_title or wanted_dois):
        return None
    wanted_tokens = _phrase_tokens(full_text)
    wanted_head = " " + " ".join(wanted_tokens[:_HEAD_TOKENS]) + " "
    wanted_head_set = set(wanted_tokens[:_HEAD_TOKENS])
    wanted_shingles = _shingles(wanted_tokens)
    wanted_needle = _title_needle(wanted_title)
    matches = {}

    def record(reason, paper_id, existing_title):
        matches.setdefault(reason, (paper_id, existing_title))

    rows = (db.query(Paper.id, Paper.title, Paper.arxiv_id,
                     Paper.full_text)
            .order_by(Paper.id).all())
    for paper_id, existing_title, existing_arxiv, existing_text in rows:
        existing_norm = _normalise_title(existing_title)
        if wanted_arxiv and "same_arxiv_id" not in matches \
                and _normalise_arxiv_id(existing_arxiv) == wanted_arxiv:
            record("same_arxiv_id", paper_id, existing_title)
        if wanted_dois and "same_doi" not in matches \
                and wanted_dois & _head_dois(existing_title,
                                             existing_text):
            record("same_doi", paper_id, existing_title)
        if wanted_hash and "same_content" not in matches \
                and _content_hash(existing_text) == wanted_hash:
            record("same_content", paper_id, existing_title)
        if wanted_title and "same_title" not in matches \
                and existing_norm == wanted_title \
                and not _is_journal_header(wanted_title):
            record("same_title", paper_id, existing_title)
        if "title_in_text" not in matches:
            existing_needle = _title_needle(existing_norm)
            existing_head = " " + " ".join(
                _phrase_tokens((existing_text or "")[:_DOI_HEAD_CHARS])
                [:_HEAD_TOKENS]) + " "
            if (existing_needle
                    and f" {existing_needle} " in wanted_head) \
                    or (wanted_needle
                        and f" {wanted_needle} " in existing_head):
                record("title_in_text", paper_id, existing_title)
        # Shingle containment is the expensive check; skip it once a
        # stronger reason is already in hand.
        stronger = {"same_arxiv_id", "same_doi", "same_content",
                    "same_title", "title_in_text", "overlapping_text"}
        if not stronger & set(matches) and len(wanted_shingles) >= 15:
            existing_tokens = _phrase_tokens(existing_text)
            existing_shingles = _shingles(existing_tokens)
            smaller = min(len(wanted_shingles), len(existing_shingles))
            shared = len(wanted_shingles & existing_shingles)
            containment = shared / smaller if smaller else 0.0
            if smaller >= 25 and shared >= 20 and containment >= 0.60:
                record("overlapping_text", paper_id, existing_title)
            elif smaller >= 15 and shared >= 8 and containment >= 0.35 \
                    and (_title_tokens_in_head(existing_norm,
                                               wanted_head_set)
                         or _title_tokens_in_head(
                             wanted_title,
                             set(existing_tokens[:_HEAD_TOKENS]))):
                record("title_and_text_overlap", paper_id, existing_title)
        if "similar_title" not in matches \
                and _similar_title(wanted_title, existing_norm):
            record("similar_title", paper_id, existing_title)
    for reason in ("same_arxiv_id", "same_doi", "same_content",
                   "same_title", "title_in_text", "overlapping_text",
                   "title_and_text_overlap", "similar_title"):
        if reason in matches:
            paper_id, existing_title = matches[reason]
            return {"existing_paper_id": paper_id,
                    "existing_title": existing_title, "reason": reason}
    return None


@router.post("/papers", status_code=201)
def create_paper(body: PaperCreate, db: Session = Depends(get_db)):
    if body.arxiv_id:
        try:
            data = ingestion.fetch_arxiv(body.arxiv_id)
        except Exception as exc:
            raise HTTPException(502, f"arXiv fetch failed: {exc}")
        paper = Paper(title=body.title or data["title"], arxiv_id=data["arxiv_id"],
                      source="arxiv", abstract=data["abstract"],
                      full_text=body.text or data["full_text"])
    elif body.text:
        title = (body.title or "").strip() \
            or ingestion.title_from_text(body.text) or "Untitled paper"
        paper = Paper(title=title, source="text",
                      abstract=body.text[:1000], full_text=body.text)
    else:
        raise HTTPException(422, "Provide arxiv_id or text.")
    # Duplicate check runs against existing papers only; the new paper
    # is still created either way, with a warning when it matches.
    duplicate = find_duplicate(db, paper.title, paper.arxiv_id,
                               paper.full_text)
    db.add(paper)
    db.commit()
    db.refresh(paper)
    result = paper_dict(paper, with_claims=True)
    result["duplicate_warning"] = duplicate
    return result


@router.post("/papers/upload", status_code=201)
async def upload_paper(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Upload a PDF paper.

    Security: the body is read in chunks under the RRE_MAX_UPLOAD_MB
    cap (413 when exceeded, without buffering an unbounded file),
    empty files and non-PDF bytes (missing %PDF magic, whatever the
    filename claims) are 422, and the client filename is never used
    as a filesystem path — it only feeds cleaned title fallback.
    """
    cap = _max_upload_bytes()
    if file.size is not None and file.size > cap:
        raise _too_large("PDF upload")
    chunks, total = [], 0
    while True:
        chunk = await file.read(_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > cap:
            raise _too_large("PDF upload")
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(422, "Uploaded file is empty.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(
            422, "Uploaded file is not a PDF (missing %PDF header).")
    try:
        text, method = ingestion.extract_pdf_text_detailed(data)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    title = ingestion.extract_pdf_title(data, file.filename) \
        or "Untitled paper"
    paper = Paper(title=title, source="pdf", abstract=text[:1000], full_text=text)
    duplicate = find_duplicate(db, paper.title, paper.arxiv_id,
                               paper.full_text)
    db.add(paper)
    db.commit()
    db.refresh(paper)
    result = paper_dict(paper, with_claims=True)
    result["ingestion_method"] = method
    result["duplicate_warning"] = duplicate
    return result


@router.post("/papers/from-url", status_code=201)
def create_paper_from_url(body: PaperFromUrlRequest,
                          db: Session = Depends(get_db)):
    """Create a paper by fetching a public PDF/HTML URL.

    Body: {"url": "https://...", "title": optional override}.
    Response mirrors upload: the paper dict (source="url") plus
    ingestion_method ("text"/"ocr" for PDFs, "html" for pages),
    source_url (final URL after redirects), content_type, and
    duplicate_warning (same check as create/upload; the paper is
    still created when it matches). An arXiv abs/pdf URL also sets
    arxiv_id. Errors: 422 for a malformed/non-http(s)/credentialed
    URL, a host resolving to a non-public address (SSRF guard,
    re-checked on every redirect hop), an unsupported content type,
    an HTML page with too little readable text or an immediate
    meta-refresh redirect (a redirect/interstitial/login hop, not
    the paper; the in-page target is never followed), or an
    unparseable PDF; 413 over the RRE_MAX_UPLOAD_MB cap
    (default 25 MB, enforced while streaming); 502 when the remote
    fetch itself fails. When RRE_API_KEY is set, the auth middleware
    requires X-API-Key for this POST like any other.
    """
    try:
        data = ingestion.ingest_url(body.url,
                                    max_bytes=_max_upload_bytes())
    except ingestion.UrlFetchError as exc:
        raise HTTPException(exc.status_code, str(exc))
    except ValueError as exc:  # PDF parse failure, like upload
        raise HTTPException(422, str(exc))
    title = (body.title or data["title"] or "Untitled paper")[:512]
    paper = Paper(title=title, arxiv_id=data["arxiv_id"], source="url",
                  abstract=data["abstract"], full_text=data["text"])
    duplicate = find_duplicate(db, paper.title, paper.arxiv_id,
                               paper.full_text)
    db.add(paper)
    db.commit()
    db.refresh(paper)
    result = paper_dict(paper, with_claims=True)
    result["ingestion_method"] = data["method"]
    result["source_url"] = redact_url(data["source_url"])
    result["content_type"] = data["content_type"]
    result["duplicate_warning"] = duplicate
    return result


# ------------------------------------------------------------ import
_MAX_IMPORT_CLAIMS = 2000
_MAX_IMPORT_ARTIFACTS = 10000
_MAX_IMPORT_DEPTH = 50
_MAX_IMPORT_NODES = 500_000


def _import_error(message):
    return HTTPException(422, f"Invalid export bundle: {message}")


def _imp_str(value, field, max_length=None, default=""):
    if value is None:
        return default
    if not isinstance(value, str):
        raise _import_error(f"{field} must be a string.")
    return value[:max_length] if max_length else value


def _imp_number(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _import_error(f"{field} must be a finite number.")
    if isinstance(value, int) and abs(value) > 10 ** 18:
        raise _import_error(f"{field} is too large.")
    if not math.isfinite(value):
        raise _import_error(f"{field} must be a finite number.")
    return float(value)


def _reject_json_constant(name):
    # json.loads accepts NaN/Infinity/-Infinity by default; an export
    # bundle must not smuggle non-finite values past validation.
    raise ValueError(f"non-finite JSON constant {name}")


def _parse_import_int(text):
    digits = text.lstrip("-")
    if len(digits) > 18:
        raise ValueError("integer literal too large")
    return int(text)


def _parse_import_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite number literal")
    return value


def _check_import_depth(bundle):
    """Iterative depth/node guard: deeply nested meta/artifacts must
    be a clean 422, not a RecursionError in validation/redaction."""
    stack = [(bundle, 0)]
    nodes = 0
    while stack:
        node, depth = stack.pop()
        nodes += 1
        if nodes > _MAX_IMPORT_NODES:
            raise _import_error("bundle has too many values.")
        if depth > _MAX_IMPORT_DEPTH:
            raise _import_error(
                f"bundle nesting exceeds {_MAX_IMPORT_DEPTH} levels.")
        if isinstance(node, dict):
            stack.extend((v, depth + 1) for v in node.values())
        elif isinstance(node, list):
            stack.extend((v, depth + 1) for v in node)


def _validate_import_url(url, where):
    """Artifact URLs are whitelisted to http(s) with a host: an
    imported bundle must not plant javascript:/file:/data: URLs
    that later render as links or feed the author-code cloner."""
    if not url:
        return url
    try:
        parts = urlsplit(url)
    except ValueError:
        raise _import_error(f"{where}.url is not a valid URL.")
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        raise _import_error(
            f"{where}.url must be an http(s) URL.")
    return url


def _parse_import_artifact(raw, where):
    if not isinstance(raw, dict):
        raise _import_error(f"{where} must be an object.")
    meta = raw.get("meta")
    if meta is None:
        meta = {}
    if not isinstance(meta, dict):
        raise _import_error(f"{where}.meta must be an object.")
    kind = _imp_str(raw.get("kind"), f"{where}.kind", 32, "code") or "code"
    if kind not in ("code", "dataset", "model"):
        kind = "code"
    url = _validate_import_url(
        _imp_str(raw.get("url"), f"{where}.url", 1024), where)
    return Artifact(
        kind=kind,
        source=_imp_str(raw.get("source"), f"{where}.source", 64),
        title=_imp_str(raw.get("title"), f"{where}.title", 512),
        url=redact_url(url),
        description=_imp_str(raw.get("description"),
                             f"{where}.description"),
        meta=redact_obj(meta))


@router.post("/papers/import", status_code=201)
async def import_paper(request: Request, db: Session = Depends(get_db)):
    """Recreate a paper from a GET /papers/{id}/export bundle
    (export_version 1): paper + claims + artifacts.

    Runs and the cumulative report are NOT restored (runs_restored is
    always 0) — re-running claims is how verdicts are re-earned. The
    body is size-capped like an upload (RRE_MAX_UPLOAD_MB, 413) and
    shape-validated (422 on junk). When RRE_API_KEY is set, the auth
    middleware requires X-API-Key for this POST like any other.
    """
    cap = _max_upload_bytes()
    chunks, total = [], 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > cap:
            raise _too_large("Import bundle")
        chunks.append(chunk)
    raw_body = b"".join(chunks)
    if not raw_body.strip():
        raise _import_error("request body is empty.")
    try:
        # parse_constant rejects NaN/Infinity, parse_int/parse_float
        # reject huge/non-finite literals before they reach float()
        # conversions or the database.
        bundle = json.loads(raw_body, parse_constant=_reject_json_constant,
                            parse_int=_parse_import_int,
                            parse_float=_parse_import_float)
    except RecursionError:
        raise _import_error("bundle nesting is too deep.")
    except (ValueError, UnicodeDecodeError):
        raise _import_error("request body is not valid JSON.")
    if not isinstance(bundle, dict):
        raise _import_error("top level must be a JSON object.")
    _check_import_depth(bundle)
    version = bundle.get("export_version")
    if not isinstance(version, int) or isinstance(version, bool) \
            or version != 1:
        raise _import_error("export_version must be 1.")
    raw_paper = bundle.get("paper")
    if not isinstance(raw_paper, dict):
        raise _import_error("paper must be an object.")
    title = _imp_str(raw_paper.get("title"), "paper.title", 512).strip()
    if not title:
        raise _import_error("paper.title must be a non-empty string.")
    source = _imp_str(raw_paper.get("source"), "paper.source", 32, "text")
    if source not in ("text", "arxiv", "pdf", "sample", "url"):
        source = "text"
    arxiv_id = raw_paper.get("arxiv_id")
    if arxiv_id is not None and not isinstance(arxiv_id, str):
        raise _import_error("paper.arxiv_id must be a string or null.")
    paper = Paper(
        title=title, arxiv_id=(arxiv_id or None) and arxiv_id[:64],
        source=source,
        abstract=_imp_str(raw_paper.get("abstract"), "paper.abstract"),
        full_text=_imp_str(raw_paper.get("full_text"), "paper.full_text"))

    # Strict shape: a missing/null/dict claims field is a malformed
    # bundle, not an empty paper.
    raw_claims = bundle.get("claims")
    if not isinstance(raw_claims, list):
        raise _import_error("claims must be a list.")
    if len(raw_claims) > _MAX_IMPORT_CLAIMS:
        raise _import_error(
            f"claims has {len(raw_claims)} entries; "
            f"the limit is {_MAX_IMPORT_CLAIMS}.")
    # Artifacts live nested per claim in the export AND in a top-level
    # list (same rows). Resolution is PER CLAIM: a claim with nested
    # artifacts uses them; a claim without (mixed bundles, hand-edited
    # exports) falls back to the top-level list keyed by the bundle's
    # original claim ids. The top-level list is shape-validated
    # whenever present, even if every claim also nests its copies.
    top_level = {}
    if "artifacts" in bundle:
        raw_artifacts = bundle["artifacts"]
        if not isinstance(raw_artifacts, list):
            raise _import_error("artifacts must be a list.")
        if len(raw_artifacts) > _MAX_IMPORT_ARTIFACTS:
            raise _import_error(
                f"bundle has more than {_MAX_IMPORT_ARTIFACTS} artifacts.")
        for index, raw in enumerate(raw_artifacts):
            if not isinstance(raw, dict):
                raise _import_error(f"artifacts[{index}] must be an object.")
            top_level.setdefault(raw.get("claim_id"), []).append(
                (f"artifacts[{index}]", raw))

    claims_with_artifacts = []
    artifact_total = 0
    for index, raw in enumerate(raw_claims):
        where = f"claims[{index}]"
        if not isinstance(raw, dict):
            raise _import_error(f"{where} must be an object.")
        if "reported_value" not in raw:
            raise _import_error(f"{where}.reported_value is required.")
        confirmed = raw.get("confirmed", False)
        if not isinstance(confirmed, bool):
            raise _import_error(f"{where}.confirmed must be a boolean.")
        confidence = raw.get("confidence", 0.5)
        claim = Claim(
            dataset=_imp_str(raw.get("dataset"), f"{where}.dataset", 256),
            method=_imp_str(raw.get("method"), f"{where}.method", 256),
            metric=_imp_str(raw.get("metric"), f"{where}.metric", 128,
                            "accuracy") or "accuracy",
            reported_value=_imp_number(raw["reported_value"],
                                       f"{where}.reported_value"),
            unit=_imp_str(raw.get("unit"), f"{where}.unit", 16,
                          "fraction") or "fraction",
            conditions=_imp_str(raw.get("conditions"),
                                f"{where}.conditions"),
            confidence=min(1.0, max(0.0, _imp_number(
                confidence, f"{where}.confidence"))),
            confirmed=confirmed,
            source_text=_imp_str(raw.get("source_text"),
                                 f"{where}.source_text"))
        try:
            _validate_ratio_claim(claim.metric, claim.reported_value,
                                  claim.unit, claim.source_text)
        except HTTPException:
            raise _import_error(
                f"{where}.reported_value {claim.reported_value!r} is "
                f"implausible for ratio metric {claim.metric!r}.")
        _canon = canonical_claim({"metric": claim.metric,
                                  "reported_value": claim.reported_value,
                                  "unit": claim.unit,
                                  "source_text": claim.source_text})
        claim.metric, claim.reported_value, claim.unit = (
            _canon["metric"], _canon["reported_value"], _canon["unit"])
        if "artifacts" in raw and not isinstance(raw["artifacts"], list):
            raise _import_error(f"{where}.artifacts must be a list.")
        raw_arts = raw.get("artifacts") or []
        if raw_arts:
            pairs = [(f"{where}.artifacts[{i}]", a)
                     for i, a in enumerate(raw_arts)]
        else:
            pairs = top_level.get(raw.get("id"), [])
        artifacts = [_parse_import_artifact(a, w) for w, a in pairs]
        artifact_total += len(artifacts)
        if artifact_total > _MAX_IMPORT_ARTIFACTS:
            raise _import_error(
                f"bundle has more than {_MAX_IMPORT_ARTIFACTS} artifacts.")
        claims_with_artifacts.append((claim, artifacts))

    duplicate = find_duplicate(db, paper.title, paper.arxiv_id,
                               paper.full_text)
    try:
        db.add(paper)
        db.flush()
        for claim, artifacts in claims_with_artifacts:
            claim.paper_id = paper.id
            db.add(claim)
            db.flush()
            for artifact in artifacts:
                artifact.claim_id = claim.id
                db.add(artifact)
        db.commit()
    except Exception:
        db.rollback()
        raise
    db.refresh(paper)
    result = paper_dict(paper, with_claims=True)
    result["imported_claims"] = len(claims_with_artifacts)
    result["imported_artifacts"] = artifact_total
    result["runs_restored"] = 0
    result["import_note"] = ("Paper, claims and artifacts imported; "
                             "runs and report were not restored.")
    result["duplicate_warning"] = duplicate
    return result


# Overall-verdict values a list filter can ask for, keyed by their
# normalised form (lowercase, "_" / "-" treated as spaces). "Pending"
# and "in progress" are computed states, not stored verdicts: see
# paper_report.aggregate / paper_summaries.
_VERDICT_FILTERS = {
    "replicated": "Replicated",
    "partially replicated": "Partially Replicated",
    "not replicated": "Not Replicated",
    "not reproducible": "Not Reproducible",
    "mixed": "Mixed",
    "pending": "Pending",
    "in progress": "in_progress",
    "not started": "not_started",
}

# Best-first ranking for sort=verdict (papers with no confirmed claims,
# whose overall_verdict is null, sort last).
_VERDICT_RANK = {"Replicated": 0, "Partially Replicated": 1, "Mixed": 2,
                 "Not Replicated": 3, "Not Reproducible": 4, "Pending": 5,
                 None: 6}

_SORTS = ("newest", "oldest", "title", "verdict")


def _verdict_matches(item, wanted):
    if wanted == "in_progress":
        return bool(item.get("in_progress"))
    if wanted == "not_started":
        return item.get("overall_verdict") is None
    if wanted == "Pending":
        # Not-started papers (no confirmed claims, overall null) are
        # still awaiting any verdict, so they count as pending here;
        # use verdict=not-started to select only those.
        return item.get("overall_verdict") in ("Pending", None)
    # Exact match on the computed overall verdict. A paper still in
    # progress below half done therefore matches "Pending", not its
    # provisional verdict; at/above half done it matches the computed
    # verdict it already displays.
    return item.get("overall_verdict") == wanted


@router.get("/papers")
def list_papers(q: str = Query(None), verdict: str = Query(None),
                sort: str = Query("newest"), order: str = Query(None),
                limit: int = Query(None, ge=1, le=200),
                offset: int = Query(0, ge=0, le=10_000_000),
                db: Session = Depends(get_db)):
    """List papers, newest first by default (unchanged behaviour).

    Optional params: ``q`` filters to titles containing it
    (case-insensitive); ``verdict`` filters on the computed overall
    verdict (Replicated / Partially Replicated / Not Replicated /
    Not Reproducible / Mixed / Pending, plus the computed states
    in-progress and not-started; slug forms like
    ``partially_replicated`` are accepted); ``sort`` is one of
    newest / oldest / title / verdict (verdict sorts best-first:
    Replicated, Partially Replicated, Mixed, Not Replicated, Not
    Reproducible, Pending, not-started); ``order`` (asc/desc)
    overrides the sort's natural direction. ``limit`` (1-200) and
    ``offset`` paginate after filtering/sorting; without ``limit``
    every match is returned as before. The response stays a bare
    list; the pre-pagination match count is in X-Total-Count.
    """
    sort = (sort or "newest").strip().lower()
    if sort not in _SORTS:
        raise HTTPException(
            422, f"sort must be one of {', '.join(_SORTS)}.")
    if order is not None:
        order = order.strip().lower()
        if order not in ("asc", "desc"):
            raise HTTPException(422, "order must be 'asc' or 'desc'.")
    wanted = None
    if verdict is not None and verdict.strip():
        key = " ".join(verdict.strip().lower()
                       .replace("_", " ").replace("-", " ").split())
        if key not in _VERDICT_FILTERS:
            raise HTTPException(
                422, "verdict must be one of: "
                + ", ".join(sorted(set(_VERDICT_FILTERS.values())
                                   - {"in_progress", "not_started"}))
                + ", in-progress, not-started.")
        wanted = _VERDICT_FILTERS[key]
    query = db.query(Paper).options(defer(Paper.full_text))
    if q and q.strip():
        escaped = (q.strip().replace("\\", "\\\\")
                   .replace("%", "\\%").replace("_", "\\_"))
        query = query.filter(Paper.title.ilike(f"%{escaped}%",
                                               escape="\\"))
    papers = query.order_by(Paper.id.desc()).all()
    summaries = paper_summaries(db, papers)
    items = [{**paper_dict(p), **summaries[p.id]} for p in papers]
    if wanted is not None:
        items = [item for item in items if _verdict_matches(item, wanted)]
    if sort in ("newest", "oldest"):
        descending = (order == "desc") if order else sort == "newest"
        items.sort(key=lambda item: item["id"], reverse=descending)
    elif sort == "title":
        items.sort(key=lambda item: ((item["title"] or "").casefold(),
                                     item["id"]),
                   reverse=(order == "desc"))
    else:  # verdict, best first unless order=desc
        items.sort(key=lambda item: (
            _VERDICT_RANK.get(item.get("overall_verdict"), 6),
            -item["id"]),
            reverse=(order == "desc"))
    total = len(items)
    page = items[offset:offset + limit] if limit is not None \
        else items[offset:]
    return JSONResponse(content=page,
                        headers={"X-Total-Count": str(total)})


@router.get("/papers/{paper_id}")
def get_paper(paper_id: PathId, db: Session = Depends(get_db)):
    paper = db.get(Paper, paper_id)
    if not paper:
        raise HTTPException(404, "Paper not found")
    return {**paper_dict(paper, with_claims=True),
            **paper_summaries(db, [paper])[paper.id]}


@router.patch("/papers/{paper_id}")
def patch_paper(paper_id: PathId, body: PaperPatch,
                db: Session = Depends(get_db)):
    """Rename a paper (e.g. fix an extracted title)."""
    paper = db.get(Paper, paper_id)
    if not paper:
        raise HTTPException(404, "Paper not found")
    paper.title = body.title
    db.commit()
    db.refresh(paper)
    return paper_dict(paper, with_claims=True)


def _paper_runs(db, paper_id):
    return (db.query(Run).join(Claim, Run.claim_id == Claim.id)
            .filter(Claim.paper_id == paper_id)
            .order_by(Run.id).all())


def _remove_run_workspaces(run_ids):
    """Delete on-disk run workspaces (best effort, path-safe)."""
    removed = 0
    base = os.path.realpath(settings.workspace_dir)
    for run_id in run_ids:
        path = os.path.realpath(os.path.join(base, f"run-{int(run_id)}"))
        if os.path.dirname(path) != base or not os.path.isdir(path):
            continue
        try:
            shutil.rmtree(path)
            removed += 1
        except OSError:
            pass  # a still-running worker may hold files; DB row is gone
    return removed


@router.delete("/papers/{paper_id}")
def delete_paper(paper_id: PathId, db: Session = Depends(get_db)):
    """Delete a paper with all claims, artifacts and runs.

    Active runs are cancelled first (queued ones immediately, running
    ones via cancel_requested; the worker also treats a deleted run
    row as a cancellation, so it stops at the next boundary). The
    ORM cascade removes claims -> artifacts/runs, and each run's
    workspace directory is cleaned up best-effort.
    """
    paper = db.get(Paper, paper_id)
    if not paper:
        raise HTTPException(404, "Paper not found")
    title = paper.title
    claims = (db.query(Claim).filter(Claim.paper_id == paper.id).all())
    claim_ids = [c.id for c in claims]
    artifacts_count = (db.query(Artifact)
                       .filter(Artifact.claim_id.in_(claim_ids)).count()
                       if claim_ids else 0)
    runs = _paper_runs(db, paper.id)
    run_ids = [r.id for r in runs]
    cancel_summary = cancel_runs(db, runs)
    db.delete(paper)
    db.commit()
    workspaces_removed = _remove_run_workspaces(run_ids)
    return {"deleted": True, "paper_id": paper_id, "title": title,
            "claims_deleted": len(claims),
            "artifacts_deleted": artifacts_count,
            "runs_deleted": len(runs),
            "active_runs_cancelled": cancel_summary["cancellation_requested"]
            + cancel_summary["already_requested"],
            "cancelled_now": cancel_summary["cancelled_now"],
            "workspaces_removed": workspaces_removed}


def _seed_results_count(runs):
    return sum(len(r.results) for r in runs
               if isinstance(r.results, list))


@router.delete("/papers")
def delete_all_papers(confirm: bool = Query(False),
                      db: Session = Depends(get_db)):
    """Delete EVERY paper (claims, artifacts, runs cascade).

    Guarded: requires ``?confirm=true``; anything else is a 422 and
    deletes nothing. Active runs are cancelled first, exactly like
    the per-paper delete, and run workspaces are cleaned up
    best-effort. (When RRE_API_KEY is set, the auth middleware also
    requires the key for this DELETE.)
    """
    if confirm is not True:
        raise HTTPException(
            422, "Refusing to delete all papers without explicit "
                 "confirmation: pass ?confirm=true.")
    papers = (db.query(Paper).options(defer(Paper.full_text))
              .order_by(Paper.id).all())
    claims_count = db.query(Claim).count()
    artifacts_count = db.query(Artifact).count()
    runs = db.query(Run).order_by(Run.id).all()
    run_ids = [r.id for r in runs]
    seed_results = _seed_results_count(runs)
    cancel_summary = cancel_runs(db, runs)
    for paper in papers:
        db.delete(paper)
    db.commit()
    workspaces_removed = _remove_run_workspaces(run_ids)
    return {"deleted": True,
            "papers_deleted": len(papers),
            "claims_deleted": claims_count,
            "artifacts_deleted": artifacts_count,
            "runs_deleted": len(runs),
            "seed_results_deleted": seed_results,
            "active_runs_cancelled":
                cancel_summary["cancellation_requested"]
                + cancel_summary["already_requested"],
            "cancelled_now": cancel_summary["cancelled_now"],
            "workspaces_removed": workspaces_removed}


@router.post("/papers/{paper_id}/cancel-all")
def cancel_all_paper_runs(paper_id: PathId, db: Session = Depends(get_db)):
    """Cancel every queued/running run belonging to this paper."""
    paper = db.get(Paper, paper_id)
    if not paper:
        raise HTTPException(404, "Paper not found")
    summary = cancel_runs(db, _paper_runs(db, paper.id))
    return {"paper_id": paper.id, **summary}


@router.post("/papers/{paper_id}/run-all", status_code=201)
def run_all(paper_id: PathId, body: RunAllRequest, db: Session = Depends(get_db)):
    """Queue a replication run for every confirmed claim of the paper.

    Claims that already have a queued/running run are skipped (the
    active run is reported) instead of being queued twice.
    """
    paper = db.get(Paper, paper_id)
    if not paper:
        raise HTTPException(404, "Paper not found")
    if not body.seeds:
        raise HTTPException(422, "At least one seed is required.")
    try:
        mode = normalise_mode(body.mode)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    confirmed = (db.query(Claim)
                 .filter(Claim.paper_id == paper.id,
                         Claim.confirmed.is_(True))
                 .order_by(Claim.id).all())
    if not confirmed:
        raise HTTPException(422, "Paper has no confirmed claims to run.")
    config = {"seeds": body.seeds, "timeout_seconds": body.timeout_seconds,
              "use_docker": body.use_docker,
              "allow_network": body.allow_network,
              "entrypoint": body.entrypoint, "repo_url": body.repo_url,
              "dataset_url": body.dataset_url}
    queued_ids, skipped = [], []
    with _run_all_lock:
        for claim in confirmed:
            active = (db.query(Run)
                      .filter(Run.claim_id == claim.id,
                              Run.status.in_(("queued", "running")))
                      .order_by(Run.id.desc()).first())
            if active is not None:
                skipped.append({
                    "claim_id": claim.id,
                    "reason": f"Claim already running (run {active.id} "
                              f"is {active.status}); skipped.",
                    "run_id": active.id})
                continue
            try:
                run = create_run_record(db, claim, body.seeds, mode=mode,
                                        config=dict(config))
            except IntegrityError:
                # Another process won the race past the pre-check;
                # the partial unique index held. Skip like an
                # already-active claim instead of failing the batch.
                active = (db.query(Run)
                          .filter(Run.claim_id == claim.id,
                                  Run.status.in_(("queued", "running")))
                          .order_by(Run.id.desc()).first())
                skipped.append({
                    "claim_id": claim.id,
                    "reason": "Claim already has an active run; skipped.",
                    "run_id": active.id if active else None})
                continue
            queued_ids.append(run.id)
    if body.async_run:
        submitted_ids = []
        queue_full = []
        for run_id in queued_ids:
            try:
                jobqueue.submit(
                    run_id,
                    lambda run_id=run_id: execute_run_record(run_id))
                submitted_ids.append(run_id)
            except jobqueue.QueueFull as exc:
                # Terminalise the just-created run so it does not
                # block its claim, and report it as skipped.
                db.rollback()
                row = db.get(Run, run_id)
                claim_id = row.claim_id if row else None
                if row is not None and row.status in ("queued", "running"):
                    row.status = "failed"
                    row.finished_at = datetime.now(timezone.utc)
                    row.notes = f"Not queued: {exc}"
                    row.logs = f"[queue] {exc}"
                    progress = dict(row.progress or {})
                    progress["percent"] = 100
                    progress["current_seed"] = None
                    row.progress = progress
                    db.commit()
                queue_full.append(run_id)
                skipped.append({"claim_id": claim_id,
                                "reason": f"Run queue is full; skipped. {exc}",
                                "run_id": run_id})
        if queue_full and not submitted_ids:
            raise HTTPException(
                429, "Run queue is full; retry once active runs finish.")
        queued_ids = submitted_ids
    else:
        for run_id in queued_ids:
            execute_run_record(run_id)
    db.expire_all()
    queued = [run_dict(db.get(Run, run_id)) for run_id in queued_ids]
    progress = build_paper_report(db, db.get(Paper, paper_id))["progress"]
    return {"paper_id": paper_id, "total_confirmed": len(confirmed),
            "queued": queued, "skipped": skipped, "progress": progress}


@router.get("/papers/{paper_id}/report")
def get_paper_report(paper_id: PathId, db: Session = Depends(get_db)):
    paper = db.get(Paper, paper_id)
    if not paper:
        raise HTTPException(404, "Paper not found")
    return build_paper_report(db, paper)


@router.get("/papers/{paper_id}/report/markdown",
            response_class=PlainTextResponse)
def get_paper_report_markdown(paper_id: PathId, db: Session = Depends(get_db)):
    paper = db.get(Paper, paper_id)
    if not paper:
        raise HTTPException(404, "Paper not found")
    return PlainTextResponse(
        paper_report_markdown(build_paper_report(db, paper)),
        media_type="text/markdown")


def _run_summary(run):
    """Run fields for the export bundle (logs/environment omitted)."""
    d = run_dict(run)
    return {key: d[key] for key in (
        "id", "claim_id", "status", "mode", "verdict", "claimed_value",
        "mean", "std", "ci_low", "ci_high", "results", "assumptions",
        "config", "progress", "notes", "created_at", "started_at",
        "finished_at")}


@router.get("/papers/{paper_id}/export")
def export_paper(paper_id: PathId, db: Session = Depends(get_db)):
    """Downloadable JSON bundle: paper, claims, artifacts, run
    summaries and the cumulative report, in one self-contained file.
    (The markdown cumulative report stays at /report/markdown.)"""
    paper = db.get(Paper, paper_id)
    if not paper:
        raise HTTPException(404, "Paper not found")
    claims = (db.query(Claim).filter(Claim.paper_id == paper.id)
              .order_by(Claim.id).all())
    claim_ids = [c.id for c in claims]
    artifacts = (db.query(Artifact)
                 .filter(Artifact.claim_id.in_(claim_ids))
                 .order_by(Artifact.id).all()) if claim_ids else []
    runs = _paper_runs(db, paper.id)
    artifacts_by_claim = {}
    for artifact in artifacts:
        artifacts_by_claim.setdefault(artifact.claim_id, []).append(
            {**artifact_dict(artifact), "claim_id": artifact.claim_id})
    run_ids_by_claim = {}
    for run in runs:
        run_ids_by_claim.setdefault(run.claim_id, []).append(run.id)
    slug = re.sub(r"[^a-z0-9]+", "-", (paper.title or "").lower())
    slug = slug.strip("-")[:60].strip("-")
    filename = f"paper-{paper.id}" + (f"-{slug}" if slug else "") \
        + "-export.json"
    bundle = {
        "export_version": 1,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "paper": {**paper_dict(paper), "full_text": paper.full_text or ""},
        "summary": paper_summaries(db, [paper])[paper.id],
        "claims": [{**claim_dict(c),
                    "artifacts": artifacts_by_claim.get(c.id, []),
                    "run_ids": run_ids_by_claim.get(c.id, [])}
                   for c in claims],
        "artifacts": [{**artifact_dict(a), "claim_id": a.claim_id}
                      for a in artifacts],
        "runs": [_run_summary(r) for r in runs],
        "report": build_paper_report(db, paper),
    }
    return JSONResponse(
        content=bundle,
        headers={"Content-Disposition":
                 f'attachment; filename="{filename}"'})


@router.post("/papers/{paper_id}/extract-claims")
def extract(paper_id: PathId, db: Session = Depends(get_db)):
    paper = db.get(Paper, paper_id)
    if not paper:
        raise HTTPException(404, "Paper not found")
    found, method = extract_claims(paper.full_text or paper.abstract or "",
                                   title=paper.title or "",
                                   abstract=paper.abstract or "")
    claims = []
    for item in found:
        claim = Claim(paper_id=paper.id, **item)
        db.add(claim)
        claims.append(claim)
    db.commit()
    for c in claims:
        db.refresh(c)
    return {"method": method, "claims": [claim_dict(c) for c in claims]}


@router.post("/papers/{paper_id}/claims", status_code=201)
def add_claim(paper_id: PathId, body: ClaimCreate, db: Session = Depends(get_db)):
    paper = db.get(Paper, paper_id)
    if not paper:
        raise HTTPException(404, "Paper not found")
    _validate_ratio_claim(body.metric, body.reported_value, body.unit)
    data = canonical_claim(body.model_dump())
    claim = Claim(paper_id=paper.id, confidence=1.0,
                  source_text="Added manually by user.", **data)
    db.add(claim)
    db.commit()
    db.refresh(claim)
    return claim_dict(claim)


def _paper_claims(db, paper_id):
    paper = db.get(Paper, paper_id)
    if not paper:
        raise HTTPException(404, "Paper not found")
    claims = (db.query(Claim).filter(Claim.paper_id == paper.id)
              .order_by(Claim.id).all())
    return paper, claims


def _set_all_confirmed(paper_id, confirmed, db):
    paper, claims = _paper_claims(db, paper_id)
    changed = 0
    for claim in claims:
        if bool(claim.confirmed) != confirmed:
            claim.confirmed = confirmed
            changed += 1
    db.commit()
    for claim in claims:
        db.refresh(claim)
    return {"paper_id": paper.id, "confirmed": confirmed,
            "total_claims": len(claims), "changed": changed,
            "confirmed_count": sum(1 for c in claims if c.confirmed),
            "claims": [claim_dict(c) for c in claims]}


@router.post("/papers/{paper_id}/claims/confirm-all")
def confirm_all(paper_id: PathId, db: Session = Depends(get_db)):
    """Confirm every claim of the paper in one call.

    Already-confirmed claims are left as they are; ``changed`` reports
    how many actually flipped.
    """
    return _set_all_confirmed(paper_id, True, db)


@router.post("/papers/{paper_id}/claims/unconfirm-all")
def unconfirm_all(paper_id: PathId, db: Session = Depends(get_db)):
    """Un-confirm every claim of the paper in one call."""
    return _set_all_confirmed(paper_id, False, db)


@router.delete("/papers/{paper_id}/claims")
def delete_all_claims(paper_id: PathId, confirm: bool = Query(False),
                      db: Session = Depends(get_db)):
    """Delete EVERY claim of one paper (paper itself is kept).

    Guarded like clear-all-papers: requires ``?confirm=true``;
    anything else is a 422 and deletes nothing. Active runs are
    cancelled first (queued immediately, running via
    cancel_requested; the worker also treats a deleted run row as a
    cancellation), the ORM cascade removes artifacts/runs (seed
    results live on the run rows), and run workspace directories are
    cleaned up best-effort. Other papers are untouched.
    """
    if confirm is not True:
        raise HTTPException(
            422, "Refusing to delete all claims without explicit "
                 "confirmation: pass ?confirm=true.")
    paper, claims = _paper_claims(db, paper_id)
    claim_ids = [c.id for c in claims]
    artifacts_count = (db.query(Artifact)
                       .filter(Artifact.claim_id.in_(claim_ids)).count()
                       if claim_ids else 0)
    runs = _paper_runs(db, paper.id)
    run_ids = [r.id for r in runs]
    seed_results = _seed_results_count(runs)
    cancel_summary = cancel_runs(db, runs)
    for claim in claims:
        db.delete(claim)
    db.commit()
    workspaces_removed = _remove_run_workspaces(run_ids)
    return {"deleted": True, "paper_id": paper.id, "title": paper.title,
            "claims_deleted": len(claims),
            "artifacts_deleted": artifacts_count,
            "runs_deleted": len(runs),
            "seed_results_deleted": seed_results,
            "active_runs_cancelled":
                cancel_summary["cancellation_requested"]
                + cancel_summary["already_requested"],
            "cancelled_now": cancel_summary["cancelled_now"],
            "workspaces_removed": workspaces_removed}


@router.post("/papers/{paper_id}/hunt-all")
def hunt_all(paper_id: PathId, body: HuntAllRequest = HuntAllRequest(),
             db: Session = Depends(get_db)):
    """Hunt artifacts for many claims at once.

    scope "auto" (default) hunts confirmed claims when at least one is
    confirmed, otherwise every claim; "confirmed" and "all" force the
    set. Hunts run concurrently (bounded) and replace each claim's
    stored artifacts, exactly like the per-claim re-hunt. One claim's
    failure is reported in its entry and never kills the batch.
    """
    scope = (body.scope or "auto").lower()
    if scope not in ("auto", "confirmed", "all"):
        raise HTTPException(
            422, "scope must be 'auto', 'confirmed', or 'all'.")
    paper, claims = _paper_claims(db, paper_id)
    confirmed = [c for c in claims if c.confirmed]
    if scope == "all":
        targets, effective = claims, "all"
    elif scope == "confirmed":
        targets, effective = confirmed, "confirmed"
    else:
        targets = confirmed or claims
        effective = "confirmed" if confirmed else "all"
    if not targets:
        raise HTTPException(
            422, "No claims to hunt for (scope "
                 f"'{effective}' matched none).")
    results = hunt_all_claims(db, paper, targets)
    per_claim = [{
        "claim_id": r["claim_id"],
        "artifact_count": len(r["artifacts"]),
        "artifacts": [artifact_dict(a) for a in r["artifacts"]],
        "notes": r["notes"],
        "error": r["error"],
    } for r in results]
    return {"paper_id": paper.id, "scope": effective,
            "total_claims": len(claims),
            "hunted_claims": len(per_claim),
            "total_artifacts": sum(c["artifact_count"] for c in per_claim),
            "failed_claims": sum(1 for c in per_claim if c["error"]),
            "claims": per_claim}


@router.delete("/claims/{claim_id}")
def delete_claim(claim_id: PathId, db: Session = Depends(get_db)):
    """Delete one claim with its artifacts, runs and seed results.

    Mirrors the paper delete: active runs are cancelled first
    (queued immediately, running via cancel_requested; the worker
    treats the deleted run row as a cancellation), the ORM cascade
    removes artifacts/runs (seed results live on the run rows), and
    run workspace directories are cleaned up best-effort. The paper
    and its other claims are untouched.
    """
    claim = db.get(Claim, claim_id)
    if not claim:
        raise HTTPException(404, "Claim not found")
    paper_id = claim.paper_id
    artifacts_count = (db.query(Artifact)
                       .filter(Artifact.claim_id == claim.id).count())
    runs = (db.query(Run).filter(Run.claim_id == claim.id)
            .order_by(Run.id).all())
    run_ids = [r.id for r in runs]
    seed_results = _seed_results_count(runs)
    cancel_summary = cancel_runs(db, runs)
    db.delete(claim)
    db.commit()
    workspaces_removed = _remove_run_workspaces(run_ids)
    return {"deleted": True, "claim_id": claim_id, "paper_id": paper_id,
            "artifacts_deleted": artifacts_count,
            "runs_deleted": len(runs),
            "seed_results_deleted": seed_results,
            "active_runs_cancelled":
                cancel_summary["cancellation_requested"]
                + cancel_summary["already_requested"],
            "cancelled_now": cancel_summary["cancelled_now"],
            "workspaces_removed": workspaces_removed}


@router.patch("/claims/{claim_id}")
def patch_claim(claim_id: PathId, body: ClaimPatch, db: Session = Depends(get_db)):
    claim = db.get(Claim, claim_id)
    if not claim:
        raise HTTPException(404, "Claim not found")
    patch = {field: value for field, value in
             body.model_dump(exclude_unset=True).items()
             if value is not None}
    if {"metric", "reported_value", "unit"} & set(patch):
        _validate_ratio_claim(
            patch.get("metric", claim.metric),
            patch.get("reported_value", claim.reported_value),
            patch.get("unit", claim.unit),
            claim.source_text or "")
    for field, value in patch.items():
        setattr(claim, field, value)
    canon = canonical_claim({"metric": claim.metric,
                             "reported_value": claim.reported_value,
                             "unit": claim.unit,
                             "source_text": claim.source_text or ""})
    claim.metric = canon["metric"]
    claim.reported_value = canon["reported_value"]
    claim.unit = canon["unit"]
    db.commit()
    db.refresh(claim)
    return claim_dict(claim)


@router.post("/claims/{claim_id}/hunt-artifacts")
def hunt(claim_id: PathId, db: Session = Depends(get_db)):
    claim = db.get(Claim, claim_id)
    if not claim:
        raise HTTPException(404, "Claim not found")
    stored, notes = hunt_and_store(db, claim.paper, claim)
    return {"artifacts": [artifact_dict(a) for a in stored], "notes": notes}


@router.get("/claims/{claim_id}/artifacts")
def list_artifacts(claim_id: PathId, db: Session = Depends(get_db)):
    claim = db.get(Claim, claim_id)
    if not claim:
        raise HTTPException(404, "Claim not found")
    return {"artifacts": [artifact_dict(a) for a in claim.artifacts]}
