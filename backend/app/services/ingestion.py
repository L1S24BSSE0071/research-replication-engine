"""Paper ingestion: PDF text extraction (with OCR fallback), paper
title extraction, and arXiv fetch.

Title extraction order (``extract_pdf_title``): meaningful PDF
metadata title, then the largest-font prominent lines at the top of
page 1, then a first-lines text heuristic, then a cleaned filename.
Junk candidates (filename codes such as ``IJEM-V15-N4-3``, URLs, DOI
lines, journal/conference headers, running heads such as
``Bayrakçı et al. / AAIR vol 2(2022) 7-14`` (including a top-margin
line repeated on later pages), ``Microsoft Word - ...`` wrappers,
"untitled", page numbers, mostly digits/punctuation, single tokens)
are rejected at every step so a later, better source can win.
"""
import ipaddress
import re
import shutil
import socket
import statistics
import time
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

from ..config import settings
from .redaction import safe_error_text

ARXIV_API = "http://export.arxiv.org/api/query"
_NS = {"atom": "http://www.w3.org/2005/Atom"}
# Below this many extractable characters per page, treat as scanned.
_SCANNED_CHARS_PER_PAGE = 40
# Adversarial-input caps: a small compressed PDF can expand to
# thousands of pages / tens of millions of characters (or, via OCR,
# gigapixel page renders).  Papers beyond these bounds are refused
# with a clear error instead of exhausting worker memory/CPU.
MAX_PDF_PAGES = 500
MAX_EXTRACTED_TEXT_CHARS = 5_000_000
MAX_OCR_PIXELS_PER_PAGE = 25_000_000
OCR_PAGE_TIMEOUT_SECONDS = 60
_OCR_TARGET_DPI = 200


def ocr_available() -> bool:
    if not shutil.which("tesseract"):
        return False
    try:
        import pytesseract  # noqa: F401
        from PIL import Image  # noqa: F401
        return True
    except ImportError:
        return False


def _ocr_dpi(page) -> int:
    """Render DPI for one page, lowered so the pixmap stays under
    the per-page pixel cap (a huge page box at 200 dpi would
    otherwise allocate gigabytes)."""
    rect = page.rect
    width_in = max(rect.width, 1) / 72.0
    height_in = max(rect.height, 1) / 72.0
    pixels_at_target = (width_in * _OCR_TARGET_DPI) * \
        (height_in * _OCR_TARGET_DPI)
    if pixels_at_target <= MAX_OCR_PIXELS_PER_PAGE:
        return _OCR_TARGET_DPI
    scale = (MAX_OCR_PIXELS_PER_PAGE / pixels_at_target) ** 0.5
    return max(36, int(_OCR_TARGET_DPI * scale))


def _ocr_pdf(doc) -> str:
    import io

    import pytesseract
    from PIL import Image

    pages, total = [], 0
    for page in doc:
        pix = page.get_pixmap(dpi=_ocr_dpi(page))
        image = Image.open(io.BytesIO(pix.tobytes("png")))
        try:
            # Belt and braces: if the render still exceeds the cap
            # (rounding, odd page boxes), downscale before OCR.
            if image.width * image.height > MAX_OCR_PIXELS_PER_PAGE:
                scale = (MAX_OCR_PIXELS_PER_PAGE
                         / (image.width * image.height)) ** 0.5
                image = image.resize(
                    (max(1, int(image.width * scale)),
                     max(1, int(image.height * scale))))
            try:
                page_text = pytesseract.image_to_string(
                    image, lang=settings.ocr_language,
                    timeout=OCR_PAGE_TIMEOUT_SECONDS)
            except RuntimeError as exc:
                # pytesseract raises RuntimeError on tesseract timeout.
                raise ValueError(
                    "OCR timed out on a page of this PDF "
                    f"({OCR_PAGE_TIMEOUT_SECONDS}s limit); the scan "
                    "may be corrupt or extremely dense.") from exc
        finally:
            image.close()
        total += len(page_text) + 1
        if total > MAX_EXTRACTED_TEXT_CHARS:
            raise ValueError(
                "OCR text exceeds the maximum of "
                f"{MAX_EXTRACTED_TEXT_CHARS} characters.")
        pages.append(page_text)
    return "\n".join(pages).strip()


def extract_pdf_text(data: bytes) -> str:
    """Extract text from PDF bytes. Scanned PDFs route through OCR when
    Tesseract + pytesseract + Pillow are installed; otherwise a clear
    error explains what to install."""
    text, _method = extract_pdf_text_detailed(data)
    return text


def extract_pdf_text_detailed(data: bytes) -> tuple:
    """Return (text, method) where method is 'text' or 'ocr'."""
    import fitz  # PyMuPDF

    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ValueError(
            f"Could not parse PDF: {safe_error_text(exc)}") from exc
    try:
        if len(doc) > MAX_PDF_PAGES:
            raise ValueError(
                f"PDF has {len(doc)} pages, exceeding the maximum "
                f"of {MAX_PDF_PAGES} pages.")
        pages, total = [], 0
        for page in doc:
            page_text = page.get_text()
            total += len(page_text) + 1
            if total > MAX_EXTRACTED_TEXT_CHARS:
                raise ValueError(
                    "Extracted PDF text exceeds the maximum of "
                    f"{MAX_EXTRACTED_TEXT_CHARS} characters.")
            pages.append(page_text)
        text = "\n".join(pages).strip()
        scanned = len(doc) > 0 and \
            len(text) < _SCANNED_CHARS_PER_PAGE * len(doc)
        if scanned:
            if ocr_available():
                ocr_text = _ocr_pdf(doc)
                if ocr_text:
                    return ocr_text, "ocr"
                raise ValueError(
                    "OCR ran but produced no text from this PDF.")
            raise ValueError(
                "PDF appears to be scanned images with no extractable "
                "text. Install Tesseract OCR plus the optional Python "
                "packages (pip install pytesseract Pillow) to enable "
                "OCR ingestion, or upload a text-based PDF.")
        if not text:
            raise ValueError("PDF contained no extractable text.")
        return text, "text"
    finally:
        doc.close()


# ------------------------------------------------------------ title extraction
_MAX_TITLE_LEN = 512
# Candidates are truncated before any heuristic runs: metadata / page
# text / filenames are attacker-controlled and a megabyte-long
# "title" must not be regex-scanned and tokenised whole.  Real titles
# fit far inside this; output is capped at _MAX_TITLE_LEN anyway.
_MAX_TITLE_CANDIDATE_CHARS = 4096
_MAX_TITLE_LINE_CHARS = 1000
_MAX_TITLE_LINES = 200
_WORD_PREFIX_RE = re.compile(
    r"^(?:microsoft\s+(?:word|powerpoint)|untitled\s+document)\s*[-–—:]\s*(.+)$",
    re.IGNORECASE)
_EXTENSION_RE = re.compile(r"\.(?:pdf|docx?|tex|txt|rtf)$", re.IGNORECASE)
_URL_RE = re.compile(r"(?:https?://|www\.|\bdoi\.org\b)", re.IGNORECASE)
_DOI_RE = re.compile(r"(?:^|\bdoi\s*[:\s]\s*)10\.\d{4,}/\S+", re.IGNORECASE)
_JUNK_TITLES = {
    "untitled", "untitled paper", "untitled document", "no title",
    "title", "paper title", "manuscript title", "insert title here",
    "title of paper", "title of the paper", "unknown", "document",
    "paper", "manuscript", "article", "research paper", "abstract",
    "microsoft word", "microsoft powerpoint",
}
_HEADER_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in (
        r"^(?:the\s+)?(?:international\s+|national\s+)?journal\b",
        r"\bjournal\s+of\b.*\b(?:vol|volume|issue|issn)\b",
        r"^(?:proceedings|conference\s+proceedings)\b",
        r"\bproceedings\s+of\s+the\b",
        r"^(?:ieee|acm|springer|elsevier)\b.*\b(?:transactions|conference|"
        r"proceedings|journal)\b",
        r"\btransactions\s+on\b.*\b(?:vol|volume)\b",
        r"\bissn\b", r"\bisbn\b", r"©", r"\bcopyright\b",
        r"\ball\s+rights\s+reserved\b",
        r"^(?:received|accepted|published|available\s+online|revised)\b",
        r"\bvol(?:ume)?\.?\s*\d+.*\b(?:no|issue)\.?\s*\d+",
        r"^(?:research|original|review|case)\s+article$",
        r"^(?:abstract|keywords?|key\s+words)\s*[:.]?$",
        r"^page\s+\d+(?:\s+of\s+\d+)?$",
        r"^\d{1,4}$",
        r"^\d+\s*[-–—]\s*\d+$",
    )]
_AFFILIATION_RE = re.compile(
    r"\b(?:university|department|institute|college|school\s+of|faculty|"
    r"laborator(?:y|ies)|corresponding\s+author|e-?mail)\b", re.IGNORECASE)
_ABSTRACT_START_RE = re.compile(
    r"^(?:abstract|keywords?|key\s+words)\b\s*[:.\-–—]?", re.IGNORECASE)
_CONTINUATION_ENDINGS = {
    "and", "of", "for", "the", "in", "on", "with", "to", "a", "an",
    "via", "using", "by", "from", "towards", "toward", "into", "over",
    "under", "between", "among", ":", ",", "-", "–", "—",
}


# Running heads carry citation metadata instead of a title, e.g.
# "Bayrakçı et al. / AAIR vol 2(2022) 7-14".  The checks below require
# that metadata (vol/year/page range, or an "et al." attribution with
# only a short journal tail) so legitimate titles that merely mention
# "et al." or a year ("Revisiting Smith et al. (2022): A Replication
# of ...") are kept: there the words after the citation cluster are
# a real subtitle, not a page range.
_ET_AL_RE = re.compile(r"\bet\s+al\.?\b", re.IGNORECASE)
_VOL_RE = re.compile(r"\bvol(?:ume)?\.?\s*\d+", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_PAGE_RANGE_RE = re.compile(r"\b\d{1,5}\s*[-–—]\s*\d{1,5}\b")
_ISSUE_RE = re.compile(r"\b(?:no|issue|iss)\.?\s*\d+", re.IGNORECASE)
_PP_RE = re.compile(r"\bpp\.?\s*\d+", re.IGNORECASE)
_CITATION_WORDS = {"pp", "p", "vol", "volume", "no", "issue", "iss",
                   "et", "al", "ed", "eds"}
_JOURNAL_CITATION_RES = [re.compile(p) for p in (
    # AAIR 2 (2022) 7-14 / Nature 615 (2023) 123-130
    r"(?:[A-Z][\w.&'’-]*\s+){0,4}\d{1,4}\s*\(\s*(?:19|20)\d{2}\s*\)"
    r"\s*[:.,]?\s*(?:pp\.?\s*)?\d{1,5}\s*[-–—]\s*\d{1,5}\.?",
    # AAIR 2022;2:7-14 / Nature 2023;615:123-130
    r"(?:[A-Z][\w.&'’-]*\s+){1,4}(?:19|20)\d{2}\s*;\s*\d{1,4}\s*:"
    r"\s*\d{1,5}\s*[-–—]\s*\d{1,5}\.?",
)]


def _citation_tail_words(text: str, start: int) -> int:
    """Alphabetic non-citation words in ``text[start:]``; a running
    head has almost none after its vol/year/page cluster, while a
    real title continues with subtitle words."""
    count = 0
    for token in text[start:].split():
        word = token.strip(".,;:()[]/|-–—").lower()
        if word and any(ch.isalpha() for ch in word) \
                and word not in _CITATION_WORDS:
            count += 1
    return count


def _is_running_header(text: str) -> bool:
    tokens = text.split()
    if not tokens or len(tokens) > 16:
        return False
    if any(p.fullmatch(text) for p in _JOURNAL_CITATION_RES):
        return True
    et_al = _ET_AL_RE.search(text)
    vol = _VOL_RE.search(text)
    year = _YEAR_RE.search(text)
    pages = _PAGE_RANGE_RE.search(text) or _PP_RE.search(text)
    # AAIR vol 2(2022) 7-14, with or without a leading "Author et al. /".
    if vol and (year or pages or _ISSUE_RE.search(text)) \
            and _citation_tail_words(text, vol.end()) <= 2:
        return True
    # Smith et al., JMLR 24 (2023), pp. 1-25 (no explicit "vol").
    if et_al and year and pages \
            and _citation_tail_words(text, pages.end()) <= 2:
        return True
    if et_al:
        # Author et al. / <short journal tail> is a running head even
        # without vol/pages; a longer tail is a real subtitle.
        slash = re.search(r"\bet\s+al\.?\s*[/|]\s*(.+)$", text,
                          re.IGNORECASE)
        if slash and len(tokens) <= 14 \
                and _citation_tail_words(slash.group(1), 0) <= 4:
            return True
        # A bare attribution fragment, possibly split from the rest
        # of the header onto its own line: "Bayrakçı et al. (2022)".
        if len(tokens) <= 7 and re.search(
                r"\bet\s+al\.?\s*(?:\(\s*(?:19|20)\d{2}\s*\)"
                r"|,\s*(?:19|20)\d{2})?\s*[.,:]?\s*$",
                text, re.IGNORECASE):
            return True
    return False


def _normalise_header_line(text) -> str:
    """Normal form for comparing top-margin lines across pages.
    A leading/trailing standalone page number is dropped because it
    rides along with running heads and changes from page to page."""
    tokens = " ".join(str(text).lower().split()) \
        .strip(" .,;:|/-–—").split()
    if tokens and tokens[0].isdigit():
        tokens.pop(0)
    if tokens and tokens[-1].isdigit():
        tokens.pop()
    return " ".join(tokens).strip(" .,;:|/-–—")


def _is_header_line(text: str) -> bool:
    return _is_running_header(text) \
        or any(p.search(text) for p in _HEADER_PATTERNS)


def _looks_like_code(text: str) -> bool:
    """Filename/manuscript codes: IJEM-V15-N4-3, IJEM V15 N4 3, MS-2024-011."""
    tokens = text.split()
    if len(tokens) == 1:
        return True  # single token: code or fragment, never a title here
    code_tokens = sum(
        1 for t in tokens
        if re.fullmatch(r"[A-Za-z]{1,6}\d+[A-Za-z0-9\-]*", t)
        or re.fullmatch(r"\d+[A-Za-z0-9\-]*", t)
        or re.fullmatch(r"[A-Z]{2,6}", t))
    has_digit = any(ch.isdigit() for ch in text)
    return has_digit and code_tokens >= max(2, (len(tokens) + 1) // 2) \
        and len(tokens) <= 6


def clean_title(candidate) -> str | None:
    """Normalise a title candidate; return None when it is junk.

    Strips ``Microsoft Word - `` wrappers and file extensions, then
    rejects URLs, DOI/journal-header lines, placeholders, filename
    codes, single tokens, and mostly-digit/punctuation strings.
    """
    if not candidate:
        return None
    text = " ".join(
        str(candidate)[:_MAX_TITLE_CANDIDATE_CHARS].split()
    ).strip(" \t\"'“”‘’")
    text = text.rstrip(",;")
    if not text:
        return None
    word_prefix = _WORD_PREFIX_RE.match(text)
    if word_prefix:
        return clean_title(word_prefix.group(1))
    text = _EXTENSION_RE.sub("", text).strip()
    if _URL_RE.search(text) or _DOI_RE.search(text) or "@" in text:
        return None
    if text.lower().rstrip(".") in _JUNK_TITLES:
        return None
    if "template" in text.lower() and len(text.split()) <= 6:
        return None
    if _is_header_line(text):
        return None
    if len(text) < 8 or len(text.split()) < 2:
        return None
    letters = sum(ch.isalpha() for ch in text)
    non_space = sum(not ch.isspace() for ch in text)
    digits = sum(ch.isdigit() for ch in text)
    if letters == 0 or letters / non_space < 0.55 or digits > letters:
        return None
    if _looks_like_code(text):
        return None
    if len(text) > _MAX_TITLE_LEN:
        text = text[:_MAX_TITLE_LEN].rsplit(" ", 1)[0].rstrip(",;:")
    return text or None


def _looks_like_authors(line: str) -> bool:
    """Heuristic author/affiliation line (stops title collection)."""
    line = str(line)[:_MAX_TITLE_LINE_CHARS]
    if "@" in line or _AFFILIATION_RE.search(line):
        return True
    # "Jane Smith, John Doe and Priya Patel" / with superscript digits.
    cleaned = re.sub(r"[\d\*†‡]+", "", line)
    if re.fullmatch(
            r"(?:[A-Z][\w.'-]+(?:\s+[A-Z][\w.'-]+){0,3})"
            r"(?:\s*,\s*[A-Z][\w.'-]+(?:\s+[A-Z][\w.'-]+){0,3})+"
            r"(?:\s+and\s+[A-Z][\w.'-]+(?:\s+[A-Z][\w.'-]+){0,3})?",
            cleaned.strip()):
        return True
    return bool(re.search(r"\band\b", line)) and bool(
        re.fullmatch(r"(?:[A-Z][\w.'-]+\s*){2,8}", cleaned.strip()))


def _join_title_lines(lines) -> str:
    joined = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if joined.endswith("-") and line[:1].islower():
            joined = joined[:-1] + line  # de-hyphenate a line break
        elif joined:
            joined += " " + line
        else:
            joined = line
    return joined


def title_from_text(text, repeated_lines=None) -> str | None:
    """Heuristic title from the first lines of extracted paper text.

    Skips journal headers / running heads / DOI / page-number lines,
    takes the first plausible title line plus strong continuation
    lines, and stops before authors, affiliations, or the abstract.
    Returns None when the abstract starts before any plausible title
    (the lines after it are abstract prose, not a title).

    ``repeated_lines`` holds normalised top-margin lines repeated on
    later pages (running heads); only their first occurrence is
    skipped, so a real title identical to its running head can still
    win from its own line below the header.
    """
    if not text:
        return None
    # Only the head of the paper can hold the title; never splitlines
    # a multi-megabyte body just to read its first lines.
    head = str(text)[:200_000]
    lines = [ln.strip()[:_MAX_TITLE_LINE_CHARS]
             for ln in head.splitlines()[:60]]
    title_lines = []
    repeated = set(repeated_lines or ())
    for line in lines:
        if not line:
            if title_lines:
                break
            continue
        if not title_lines and repeated:
            normalised = _normalise_header_line(line)
            if normalised in repeated:
                repeated.discard(normalised)
                continue
        if _ABSTRACT_START_RE.match(line):
            break
        if not title_lines:
            if (_is_header_line(line) or _URL_RE.search(line)
                    or _DOI_RE.search(line) or _looks_like_authors(line)
                    or len(line) > 200):
                continue
            # A lone fragment can still start a multi-line title, so
            # accept the line provisionally and validate the join.
            if sum(ch.isalpha() for ch in line) < 3:
                continue
            title_lines.append(line)
            continue
        # Continuation of an in-progress title.
        if len(title_lines) >= 4 or _is_header_line(line) \
                or _looks_like_authors(line) or len(line) > 200:
            break
        previous = title_lines[-1]
        last_word = previous.rstrip(",;:").split()[-1].lower() \
            if previous.split() else ""
        strong = (previous.endswith(("-", ",", ":"))
                  or last_word in _CONTINUATION_ENDINGS
                  or line[:1].islower())
        title_case = sum(1 for w in line.split()
                         if w[:1].isupper()) >= max(1, len(line.split()) // 2)
        if strong or (title_case and not previous.endswith(".")
                      and clean_title(_join_title_lines(title_lines)) is None):
            title_lines.append(line)
        else:
            break
    if not title_lines:
        return None
    return clean_title(_join_title_lines(title_lines))


def _page_lines(page) -> list:
    """Text lines of one page as {text, size, y}, top to bottom."""
    lines = []
    for block in page.get_text("dict").get("blocks", []):
        if len(lines) >= _MAX_TITLE_LINES:
            break
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            if len(lines) >= _MAX_TITLE_LINES:
                break
            spans = [s for s in line.get("spans", [])[:100]
                     if str(s.get("text", "")).strip()]
            if not spans:
                continue
            text = " ".join("".join(
                str(s["text"])[:_MAX_TITLE_LINE_CHARS]
                for s in spans).split())[:_MAX_TITLE_LINE_CHARS]
            if not text:
                continue
            lines.append({
                "text": text,
                "size": max(s.get("size", 0) for s in spans),
                "y": line["bbox"][1],
            })
    lines.sort(key=lambda ln: (round(ln["y"], 1), ln["text"]))
    return lines


# Top-margin zone where running heads live, and how many pages to
# scan for them (a running head repeats from page 2 on; scanning the
# whole paper would waste time on long documents).
_HEADER_ZONE_FRACTION = 0.10
_MAX_HEADER_SCAN_PAGES = 12


def _repeated_header_lines(doc) -> tuple:
    """(repeated, first_page_top) normalised top-margin lines.

    ``repeated`` collects lines from the top margin of pages after
    the first: a line repeated there is a running head, whatever it
    says. ``first_page_top`` is the same zone on page 1, used to
    tell a metadata title copied from the running head apart from a
    real title that merely recurs as the running head later.
    """
    repeated, first_page_top = set(), set()
    for index in range(min(len(doc), _MAX_HEADER_SCAN_PAGES)):
        page = doc[index]
        zone = _HEADER_ZONE_FRACTION * (page.rect.height or 1)
        top = {_normalise_header_line(ln["text"])
               for ln in _page_lines(page) if ln["y"] < zone}
        top.discard("")
        if index == 0:
            first_page_top = top
        else:
            repeated |= top
    return repeated, first_page_top


def _title_from_first_page(page, repeated_lines=None) -> str | None:
    """Largest-font prominent lines near the top of page 1.

    Prominent blocks are tried largest-font first; a block that
    cleans to junk (a journal masthead, a code) falls through to the
    next block instead of giving up. Top-margin lines repeated on
    later pages are running heads and are excluded, unless the line
    is itself in the largest-font block (a real title recurring as
    the running head).
    """
    page_height = page.rect.height or 1
    lines = _page_lines(page)
    if not lines:
        return None
    repeated = set(repeated_lines or ())
    sized = [ln["size"] for ln in lines if len(ln["text"]) > 20]
    body_size = statistics.median(sized) if sized else \
        statistics.median([ln["size"] for ln in lines])

    def eligible(ln):
        return (ln["y"] < 0.6 * page_height
                and not _is_header_line(ln["text"])
                and not _URL_RE.search(ln["text"])
                and not _DOI_RE.search(ln["text"])
                and not _ABSTRACT_START_RE.match(ln["text"])
                and not _looks_like_authors(ln["text"])
                and sum(ch.isalpha() for ch in ln["text"]) >= 3)

    candidates = [ln for ln in lines if eligible(ln)]
    if not candidates:
        return None
    max_size = max(ln["size"] for ln in candidates)
    if max_size < body_size + 1.0:
        return None  # nothing stands out; let the text heuristic decide

    def repeated_header(ln):
        return (ln["y"] < _HEADER_ZONE_FRACTION * page_height
                and _normalise_header_line(ln["text"]) in repeated
                and ln["size"] < max_size - 0.5)

    starts = [i for i, ln in enumerate(lines)
              if eligible(ln) and not repeated_header(ln)
              and ln["size"] >= body_size + 1.0]
    starts.sort(key=lambda i: (-lines[i]["size"], lines[i]["y"]))
    for start in starts[:10]:
        start_size = lines[start]["size"]
        collected, last_y = [], None
        for ln in lines[start:]:
            if len(collected) >= 5:
                break
            if _ABSTRACT_START_RE.match(ln["text"]) \
                    or _looks_like_authors(ln["text"]) \
                    or _is_header_line(ln["text"]) \
                    or repeated_header(ln):
                break
            if ln["size"] < max(body_size + 0.5, start_size * 0.65):
                break  # dropped to body/author size: title block ended
            if last_y is not None \
                    and ln["y"] - last_y > max(36.0, 2.4 * ln["size"]):
                break
            if not eligible(ln):
                break
            collected.append(ln["text"])
            last_y = ln["y"]
        for count in range(len(collected), 0, -1):
            title = clean_title(_join_title_lines(collected[:count]))
            if title:
                return title
    return None


def _title_from_filename(filename) -> str | None:
    if not filename:
        return None
    base = re.split(r"[/\\]",
                    str(filename)[:_MAX_TITLE_CANDIDATE_CHARS])[-1]
    base = _EXTENSION_RE.sub("", base)
    base = re.sub(r"\(\d+\)\s*$", "", base)
    return clean_title(base.replace("_", " ").replace("-", " "))


def extract_pdf_title(data: bytes, filename=None) -> str | None:
    """Best title for a PDF: metadata, page-1 prominent lines, text
    heuristic, then cleaned filename. None when nothing plausible
    remains (callers fall back to "Untitled paper"). Never raises."""
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=data, filetype="pdf")
    except Exception:
        return _title_from_filename(filename)
    try:
        try:
            repeated, first_page_top = _repeated_header_lines(doc)
        except Exception:
            repeated, first_page_top = set(), set()
        title = clean_title((doc.metadata or {}).get("title"))
        # A metadata title that is also page 1's top-margin line and
        # repeats on later pages was copied from the running head,
        # not from the title block; let page 1 decide instead.  (A
        # real title recurring as the running head only on later
        # pages is not in first_page_top, so it still wins here.)
        if title and not (
                _normalise_header_line(title) in repeated
                and _normalise_header_line(title) in first_page_top):
            return title
        if len(doc):
            title = _title_from_first_page(doc[0], repeated)
            if title:
                return title
            title = title_from_text(doc[0].get_text(), repeated)
            if title:
                return title
    except Exception:
        pass
    finally:
        doc.close()
    return _title_from_filename(filename)


def normalise_arxiv_id(raw: str) -> str:
    raw = raw.strip()
    m = re.search(r"(\d{4}\.\d{4,5})(v\d+)?", raw)
    if m:
        return m.group(1)
    m = re.search(r"([a-z\-]+/\d{7})", raw)
    if m:
        return m.group(1)
    raise ValueError(f"Could not parse an arXiv id from: {raw!r}")


def fetch_arxiv(arxiv_id: str) -> dict:
    """Fetch title/abstract for an arXiv id. Raises httpx errors when offline."""
    aid = normalise_arxiv_id(arxiv_id)
    chunks, total = [], 0
    with httpx.stream("GET", ARXIV_API, params={"id_list": aid},
                      timeout=20.0) as resp:
        resp.raise_for_status()
        for chunk in resp.iter_bytes(64 * 1024):
            total += len(chunk)
            if total > 5 * 1024 * 1024:
                raise ValueError("arXiv API response exceeds 5 MB.")
            chunks.append(chunk)
    root = ET.fromstring(b"".join(chunks))
    entry = root.find("atom:entry", _NS)
    if entry is None:
        raise ValueError(f"No arXiv entry found for {aid}")
    title = " ".join((entry.findtext("atom:title", "", _NS) or "")
                     .split())[:_MAX_TITLE_LEN]
    abstract = " ".join((entry.findtext("atom:summary", "", _NS) or "")
                        .split())[:MAX_EXTRACTED_TEXT_CHARS]
    return {"arxiv_id": aid, "title": title or f"arXiv:{aid}",
            "abstract": abstract, "full_text": abstract}


# ------------------------------------------------------------ URL ingest
# SSRF-safe fetch of a user-supplied paper URL (PDF or HTML page).
#
# Defences, applied to the initial URL and re-applied to every
# redirect hop (redirects are followed manually, never by httpx):
#   * http/https only, no embedded credentials, no localhost names;
#   * the host is resolved first and EVERY resolved address must be
#     a globally routable public IP (private / loopback / link-local
#     / reserved / multicast / unspecified / CGNAT / documentation
#     ranges are refused, including IPv4-mapped/6to4/Teredo forms);
#   * the TCP connection is pinned to a validated IP (the Host
#     header and TLS SNI still carry the original hostname), so a
#     DNS answer cannot change between validation and connect
#     (rebinding), and proxy environment variables are ignored;
#   * at most URL_MAX_REDIRECTS redirects, an overall timeout, and a
#     streaming size cap that aborts as soon as it is exceeded
#     (the cap counts decoded bytes, so gzip cannot smuggle more).
#
# ``resolver`` and ``transport`` are injectable for tests: resolver
# maps (hostname, port) -> iterable of IP strings (default
# ``resolve_hostname``, monkeypatchable), transport is an httpx
# transport (default ``_default_transport()``, monkeypatchable).
URL_FETCH_TIMEOUT_SECONDS = 20.0
URL_MAX_REDIRECTS = 5
_URL_CHUNK_BYTES = 64 * 1024
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_HTML_MEDIA_TYPES = {"text/html", "application/xhtml+xml"}
# Minimum readable text for an HTML page fetched by URL.  Paste and
# PDF upload have essentially no minimum (any non-empty pasted text;
# a PDF only needs extractable text) because the user supplied the
# content directly, so its intent is clear.  A fetched page is
# different: redirect/interstitial/login hops (live case: a
# "Transferring to the website..." page with a line of Persian)
# return a few dozen readable characters and used to create junk
# papers.  500 characters is roughly 80-100 words -- far above an
# interstitial, still well under a real abstract (typically
# 800-2000 characters), so a genuine landing page with an abstract
# passes.  The PDF branch is unaffected.
MIN_HTML_READABLE_CHARS = 500
# A meta refresh this fast means a browser would leave the page
# before showing it: the fetched document is a hop, not content,
# however much boilerplate text it carries.  Slower refreshes
# (session keep-alive, canonical-after-a-pause) do not by
# themselves reject a page that carries a real abstract.
_META_REFRESH_INTERSTITIAL_MAX_DELAY = 2.0
# Script text is only scanned for redirect assignments, so cap how
# much of it is retained (pages can carry megabytes of JS).
_MAX_SCRIPT_SCAN_CHARS = 65_536
_JS_REDIRECT_RES = [re.compile(p) for p in (
    r"(?:\b(?:window|document|top|self|parent)\s*\.\s*)?"
    r"\blocation(?:\s*\.\s*href)?\s*=\s*(['\"])([^'\"]*)\1",
    r"(?:\b(?:window|document|top|self|parent)\s*\.\s*)?"
    r"\blocation\s*\.\s*(?:replace|assign)\s*\(\s*(['\"])([^'\"]*)\1",
)]


class UrlFetchError(Exception):
    """URL ingest failure; ``status_code`` is what the router returns
    (422 invalid/blocked/unsupported, 413 too large, 502 upstream)."""

    def __init__(self, message, status_code=502):
        super().__init__(message)
        self.status_code = status_code


def _blocked(message="URL host resolves to a non-public address; "
                     "refusing to fetch it."):
    return UrlFetchError(message, status_code=422)


def _check_public_ip(value):
    """Parse ``value`` and require a globally routable public IP."""
    try:
        ip = ipaddress.ip_address(str(value).strip())
    except ValueError:
        raise UrlFetchError(
            "URL host could not be resolved to a valid address.")
    # Embedded-IPv4 forms must not smuggle a private address past the
    # IPv6 checks (e.g. ::ffff:127.0.0.1, 2002:7f00:1::).
    embedded = []
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            embedded.append(ip.ipv4_mapped)
        if ip.sixtofour is not None:
            embedded.append(ip.sixtofour)
        if ip.teredo is not None:
            embedded.append(ip.teredo[0])
    for candidate in [ip] + embedded:
        if (not candidate.is_global or candidate.is_private
                or candidate.is_loopback or candidate.is_link_local
                or candidate.is_reserved or candidate.is_multicast
                or candidate.is_unspecified):
            raise _blocked()
    return ip


def resolve_hostname(hostname, port):
    """Default DNS resolver: hostname -> list of IP strings.

    Kept as a module-level function so tests can monkeypatch it.
    Obfuscated numeric hosts (0x7f000001, 2130706433, 127.1) are
    resolved by getaddrinfo too, so they are validated as the
    addresses they really denote.
    """
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError) as exc:
        raise UrlFetchError(
            f"Could not resolve URL host: {safe_error_text(exc)}")
    addresses = []
    for info in infos:
        address = info[4][0]
        if address not in addresses:
            addresses.append(address)
    if not addresses:
        raise UrlFetchError("Could not resolve URL host.")
    return addresses


def _default_transport():
    """httpx transport for URL fetches (None = httpx default).

    Module-level so tests can monkeypatch in an httpx.MockTransport.
    """
    return None


def _numeric_ipv4(hostname):
    """Parse inet_aton-style numeric hosts (127.1, 2130706433,
    0x7f000001, 0177.0.0.1) to an IPv4Address, or None when the host
    is a real name. Raises UrlFetchError(422) for numeric-looking
    hosts that are out of range, so they never reach DNS."""
    parts = hostname.split(".")
    if len(parts) > 4:
        if all(re.fullmatch(r"0[xX][0-9a-fA-F]+|\d+", p) for p in parts):
            raise UrlFetchError("URL host is malformed.", status_code=422)
        return None
    values = []
    for part in parts:
        if re.fullmatch(r"0[xX][0-9a-fA-F]+", part):
            values.append(int(part, 16))
        elif re.fullmatch(r"0[0-7]*", part):
            values.append(int(part, 8) if part else 0)
        elif re.fullmatch(r"[1-9]\d*", part):
            values.append(int(part, 10))
        elif re.fullmatch(r"\d+", part):
            # Leading zero with 8/9: ambiguous octal/decimal, refuse.
            raise UrlFetchError("URL host is malformed.", status_code=422)
        else:
            return None
    head, last = values[:-1], values[-1]
    if any(value > 255 for value in head) \
            or last >= 256 ** (5 - len(values)):
        raise UrlFetchError("URL host is malformed.", status_code=422)
    address = last
    for index, value in enumerate(head):
        address += value << (24 - 8 * index)
    return ipaddress.IPv4Address(address)


def _parse_fetch_url(raw_url):
    """Validate one URL hop; return its normalised parts.

    Raises UrlFetchError(422) for anything that is not a plain
    http/https URL without credentials.
    """
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise UrlFetchError("Provide a URL to fetch.", status_code=422)
    url = raw_url.strip()
    if len(url) > 2048 or any(ch.isspace() or ord(ch) < 0x20
                              or ch == "\\" for ch in url):
        raise UrlFetchError("URL is malformed.", status_code=422)
    try:
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        hostname = parts.hostname
        explicit_port = parts.port  # raises on a bad/out-of-range port
    except ValueError:
        raise UrlFetchError("URL is malformed.", status_code=422)
    if scheme not in ("http", "https"):
        raise UrlFetchError(
            "Only http:// and https:// URLs can be fetched.",
            status_code=422)
    if parts.username is not None or parts.password is not None:
        raise UrlFetchError(
            "URLs with embedded credentials are not accepted.",
            status_code=422)
    if not hostname:
        raise UrlFetchError("URL has no host.", status_code=422)
    hostname = hostname.rstrip(".").lower()
    if hostname == "localhost" or hostname.endswith(".localhost"):
        raise _blocked("Fetching localhost URLs is not allowed.")
    if explicit_port is not None and not 1 <= explicit_port <= 65535:
        raise UrlFetchError("URL port is invalid.", status_code=422)
    try:
        literal_ip = ipaddress.ip_address(hostname)
    except ValueError:
        # Shorthand numeric forms (127.1, 0x7f000001) are IP literals
        # too; validate them here instead of trusting DNS to do it.
        literal_ip = _numeric_ipv4(hostname)
    if literal_ip is not None:
        _check_public_ip(literal_ip)
        ascii_hostname = str(literal_ip)
        host_for_url = f"[{ascii_hostname}]" \
            if ":" in ascii_hostname else ascii_hostname
    else:
        if any(not label for label in hostname.split(".")):
            raise UrlFetchError("URL host is malformed.", status_code=422)
        try:
            ascii_hostname = hostname.encode("idna").decode("ascii")
        except (UnicodeError, ValueError):
            raise UrlFetchError("URL host is malformed.", status_code=422)
        host_for_url = ascii_hostname
    netloc = host_for_url + (f":{explicit_port}"
                             if explicit_port is not None else "")
    logical_url = urlunsplit(
        (scheme, netloc, parts.path or "/", parts.query, ""))
    return {
        "url": logical_url,
        "scheme": scheme,
        "hostname": ascii_hostname,
        "port": explicit_port or (443 if scheme == "https" else 80),
        "explicit_port": explicit_port,
        "is_ip_literal": literal_ip is not None,
    }


def fetch_url_bytes(url, *, max_bytes, timeout_seconds=None,
                    max_redirects=URL_MAX_REDIRECTS, resolver=None,
                    transport=None, extra_headers=None):
    """Fetch ``url`` SSRF-safely; return {data, content_type,
    final_url, status_code}. Raises UrlFetchError on any refusal or
    upstream failure. See the section comment for the defences.

    ``extra_headers`` (e.g. an Authorization header for a Hugging Face
    download) is sent on the first request only, never forwarded
    across a redirect, so a redirect to another host cannot leak it.
    Host/User-Agent/Accept cannot be overridden through it.
    """
    if timeout_seconds is None:
        timeout_seconds = URL_FETCH_TIMEOUT_SECONDS
    deadline = time.monotonic() + timeout_seconds
    current_url = url
    redirects = 0
    while True:
        parsed = _parse_fetch_url(current_url)
        if parsed["is_ip_literal"]:
            addresses = [parsed["hostname"]]
        else:
            resolve = resolver if resolver is not None else resolve_hostname
            try:
                addresses = list(resolve(parsed["hostname"],
                                         parsed["port"]))
            except UrlFetchError:
                raise
            except Exception as exc:
                raise UrlFetchError(
                    "Could not resolve URL host: "
                    f"{safe_error_text(exc)}")
            if not addresses:
                raise UrlFetchError("Could not resolve URL host.")
        # Every answer must be public; one private address in the set
        # poisons the whole name (no picking the "good" one).
        ips = [_check_public_ip(address) for address in addresses]

        host_header = parsed["hostname"]
        if parsed["is_ip_literal"] and ":" in host_header:
            host_header = f"[{host_header}]"
        if parsed["explicit_port"] is not None:
            host_header += f":{parsed['explicit_port']}"
        headers = {
            "User-Agent": "research-replication-engine/1.0 "
                          "(paper URL ingest)",
            "Accept": "application/pdf, text/html;q=0.9, */*;q=0.1",
            "Host": host_header,
        }
        if extra_headers and redirects == 0:
            for name, value in extra_headers.items():
                if name.lower() not in ("host", "user-agent", "accept"):
                    headers[name] = value
        extensions = {}
        if parsed["scheme"] == "https" and not parsed["is_ip_literal"]:
            extensions["sni_hostname"] = parsed["hostname"]

        next_url = None
        last_connect_error = None
        client_kwargs = {"trust_env": False, "follow_redirects": False}
        chosen_transport = transport if transport is not None \
            else _default_transport()
        if chosen_transport is not None:
            client_kwargs["transport"] = chosen_transport
        with httpx.Client(**client_kwargs) as client:
            for ip in ips:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise UrlFetchError(
                        f"URL fetch timed out after "
                        f"{timeout_seconds:g} seconds.")
                # Pin the connection to the validated IP; Host/SNI
                # above still name the original host.
                request_url = httpx.URL(parsed["url"]).copy_with(
                    host=str(ip))
                try:
                    with client.stream(
                            "GET", request_url, headers=headers,
                            extensions=extensions,
                            timeout=httpx.Timeout(remaining)) as resp:
                        if resp.status_code in _REDIRECT_STATUSES:
                            location = resp.headers.get("location")
                            if not location:
                                raise UrlFetchError(
                                    "URL fetch failed: redirect without "
                                    "a Location header.")
                            if redirects >= max_redirects:
                                raise UrlFetchError(
                                    f"URL fetch failed: more than "
                                    f"{max_redirects} redirects.")
                            redirects += 1
                            next_url = urljoin(parsed["url"], location)
                            break
                        if not 200 <= resp.status_code < 300:
                            raise UrlFetchError(
                                f"URL fetch failed: HTTP "
                                f"{resp.status_code} from the remote "
                                f"server.")
                        declared = resp.headers.get("content-length")
                        if declared and not resp.headers.get(
                                "content-encoding"):
                            try:
                                if int(declared) > max_bytes:
                                    raise UrlFetchError(
                                        _too_large_message(max_bytes),
                                        status_code=413)
                            except ValueError:
                                pass  # junk header; streaming cap decides
                        chunks, total = [], 0
                        for chunk in resp.iter_bytes(_URL_CHUNK_BYTES):
                            if time.monotonic() > deadline:
                                raise UrlFetchError(
                                    f"URL fetch timed out after "
                                    f"{timeout_seconds:g} seconds.")
                            total += len(chunk)
                            if total > max_bytes:
                                raise UrlFetchError(
                                    _too_large_message(max_bytes),
                                    status_code=413)
                            chunks.append(chunk)
                        return {
                            "data": b"".join(chunks),
                            "content_type":
                                resp.headers.get("content-type", ""),
                            "final_url": parsed["url"],
                            "status_code": resp.status_code,
                        }
                except httpx.TimeoutException:
                    raise UrlFetchError(
                        f"URL fetch timed out after "
                        f"{timeout_seconds:g} seconds.")
                except httpx.ConnectError as exc:
                    last_connect_error = exc
                    continue  # try the next validated address
                except httpx.HTTPError as exc:
                    raise UrlFetchError(
                        f"URL fetch failed: {safe_error_text(exc)}")
        if next_url is not None:
            current_url = next_url
            continue
        raise UrlFetchError(
            f"URL fetch failed: could not connect "
            f"({last_connect_error}).")


def _too_large_message(max_bytes):
    mb = max_bytes / (1024 * 1024)
    return (f"Fetched file exceeds the maximum size of {mb:g} MB. "
            f"Download it and upload the PDF instead, or raise "
            f"RRE_MAX_UPLOAD_MB and retry.")


# ------------------------------------------------------------ HTML text
_SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe", "head",
              "nav", "footer", "aside", "form", "button", "select",
              "textarea", "input", "object", "embed", "canvas",
              "video", "audio", "map"}
_BLOCK_TAGS = {"p", "div", "section", "article", "main", "header",
               "h1", "h2", "h3", "h4", "h5", "h6", "li", "ul", "ol",
               "table", "tr", "blockquote", "pre", "figure",
               "figcaption", "br", "hr", "dd", "dt"}


def _parse_meta_refresh(content):
    """Parse a meta-refresh content value ("0; url=/next") into
    (delay_seconds_or_None, target_or_None)."""
    match = re.match(r"\s*(\d+(?:\.\d*)?)\s*(?:[;,]\s*(.*))?$",
                     str(content or ""), re.DOTALL)
    if not match:
        return None, None
    delay = float(match.group(1))
    target = (match.group(2) or "").strip()
    target = re.sub(r"^url\s*=\s*", "", target, flags=re.IGNORECASE)
    target = target.strip().strip("\"'")
    return delay, target or None


def _usable_redirect_target(target):
    """A redirect target worth naming as an interstitial hop:
    non-empty, no whitespace/control characters, and not a fragment
    or non-navigational scheme."""
    if not target:
        return None
    target = str(target).strip()
    if not target or len(target) > 2048 or target.startswith("#") \
            or any(ch.isspace() or ord(ch) < 0x20 for ch in target) \
            or re.match(r"(?:javascript|data|mailto|tel):", target,
                        re.IGNORECASE):
        return None
    return target


def _js_redirect_target(script_text):
    """First literal location assignment / replace / assign target
    in the page's scripts, or None. Conditional redirects cannot be
    told apart from unconditional ones statically, so callers only
    treat this as an interstitial signal when the page also carries
    too little readable text to be the paper."""
    best = None
    for pattern in _JS_REDIRECT_RES:
        for match in pattern.finditer(script_text):
            target = _usable_redirect_target(match.group(2))
            if target and (best is None or match.start() < best[0]):
                best = (match.start(), target)
            break  # only each pattern's first usable target competes
    return best[1] if best else None


def _redirect_interstitial(parser, final_url):
    """{kind, delay, target} when the page forwards elsewhere via
    meta refresh or a script redirect, else None. A refresh back to
    the same URL (a reload) is not a hop and is ignored. The target
    is used only to classify the page; it is never echoed to the
    user (it may carry tokens) and never followed -- following an
    untrusted in-page target would restart the fetch timeout/size
    budget and can land on login/captcha loops, so the user is
    asked for the direct link instead."""
    def elsewhere(target):
        target = _usable_redirect_target(target)
        if not target:
            return None
        resolved = urljoin(final_url, target).split("#")[0]
        if resolved == (final_url or "").split("#")[0]:
            return None
        return target

    if parser.meta_refresh is not None:
        delay, target = parser.meta_refresh
        target = elsewhere(target)
        if target:
            return {"kind": "meta", "delay": delay, "target": target}
    target = elsewhere(
        _js_redirect_target("".join(parser.script_parts)))
    if target:
        return {"kind": "js", "delay": None, "target": target}
    return None


class _ReadableTextParser(HTMLParser):
    """Readable-text extraction: title/og:title/first h1 plus body
    text with scripts, styles and page chrome (nav/footer/aside/
    forms) dropped. When a <main>/<article> carries substantial
    text it wins over the whole page. Meta-refresh and script
    redirect targets are also captured (bounded) so the caller can
    recognise a redirect interstitial; script text itself never
    reaches the readable text."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.main_parts = []
        self.title_parts = []
        self.h1_parts = []
        self.og_title = None
        # (delay_seconds_or_None, target_or_None) of the first
        # <meta http-equiv="refresh">, if any.
        self.meta_refresh = None
        self.script_parts = []
        self._script_chars = 0
        self._in_script = False
        self._skip_depth = 0
        self._main_depth = 0
        self._in_title = False
        self._in_h1 = False
        self._h1_done = False

    def _emit(self, text):
        self.parts.append(text)
        if self._main_depth:
            self.main_parts.append(text)

    def handle_starttag(self, tag, attrs):
        if tag == "meta":
            attr = dict(attrs)
            if (attr.get("property") or "").lower() == "og:title" \
                    and attr.get("content"):
                self.og_title = attr["content"]
            if (attr.get("http-equiv") or "").strip().lower() \
                    == "refresh" and self.meta_refresh is None:
                self.meta_refresh = _parse_meta_refresh(
                    attr.get("content") or "")
            return
        if tag == "title":
            self._in_title = True
            return
        if tag == "script":
            self._in_script = True
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag in ("main", "article"):
            self._main_depth += 1
        if tag == "h1" and not self._h1_done:
            self._in_h1 = True
        if tag in _BLOCK_TAGS:
            self._emit("\n")

    def handle_startendtag(self, tag, attrs):
        if tag == "meta":
            self.handle_starttag(tag, attrs)
        elif not self._skip_depth and tag in _BLOCK_TAGS:
            self._emit("\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
            return
        if tag == "script":
            self._in_script = False
        if tag in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if tag in ("main", "article"):
            self._main_depth = max(0, self._main_depth - 1)
        if tag == "h1" and self._in_h1:
            self._in_h1 = False
            self._h1_done = True
        if tag in _BLOCK_TAGS:
            self._emit("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title_parts.append(data)
            return
        if self._in_script:
            # Retained only for redirect detection, never as text.
            if self._script_chars < _MAX_SCRIPT_SCAN_CHARS:
                chunk = data[:_MAX_SCRIPT_SCAN_CHARS
                             - self._script_chars]
                self.script_parts.append(chunk)
                self._script_chars += len(chunk)
            return
        if self._skip_depth:
            return
        if self._in_h1:
            self.h1_parts.append(data)
        self._emit(data)


def _normalise_extracted_text(parts):
    lines = []
    for line in "".join(parts).splitlines():
        line = " ".join(line.split())
        if line:
            lines.append(line)
    return "\n".join(lines)


def extract_html_text(data: bytes, content_type: str = ""):
    """Return (title_or_None, readable_text) for an HTML document."""
    title, text, _redirect = _extract_html(data, content_type)
    return title, text


def _extract_html(data: bytes, content_type: str = "",
                  final_url: str = ""):
    """Return (title_or_None, readable_text, redirect_or_None);
    see ``_redirect_interstitial`` for the redirect shape."""
    charset = None
    match = re.search(r"charset=([\w.\-]+)", content_type or "",
                      re.IGNORECASE)
    if match:
        charset = match.group(1)
    else:
        sniff = re.search(rb"charset=[\"']?([\w.\-]+)", data[:4096],
                          re.IGNORECASE)
        if sniff:
            charset = sniff.group(1).decode("ascii", "ignore")
    try:
        document = data.decode(charset or "utf-8", errors="replace")
    except (LookupError, ValueError):
        document = data.decode("utf-8", errors="replace")
    parser = _ReadableTextParser()
    try:
        parser.feed(document)
        parser.close()
    except Exception as exc:
        raise UrlFetchError(
            f"Could not parse HTML page: {safe_error_text(exc)}",
                            status_code=422)
    text = _normalise_extracted_text(parser.parts)
    main_text = _normalise_extracted_text(parser.main_parts)
    if len(main_text) >= 200:
        text = main_text
    if len(text) > MAX_EXTRACTED_TEXT_CHARS:
        raise UrlFetchError(
            "Extracted page text exceeds the maximum of "
            f"{MAX_EXTRACTED_TEXT_CHARS} characters.", status_code=422)
    title = None
    for candidate in (parser.og_title,
                      "".join(parser.title_parts)[
                          :_MAX_TITLE_CANDIDATE_CHARS],
                      "".join(parser.h1_parts)[
                          :_MAX_TITLE_CANDIDATE_CHARS]):
        title = clean_title(candidate)
        if title:
            break
    return title, text, _redirect_interstitial(parser, final_url)


def _arxiv_id_from_url(final_url):
    parts = urlsplit(final_url)
    if (parts.hostname or "") not in ("arxiv.org", "www.arxiv.org",
                                      "export.arxiv.org"):
        return None
    match = re.match(r"^/(?:abs|pdf)/(.+?)(?:\.pdf)?$", parts.path or "")
    if not match:
        return None
    try:
        return normalise_arxiv_id(match.group(1))
    except ValueError:
        return None


def ingest_url(url, *, max_bytes, timeout_seconds=None,
               resolver=None, transport=None):
    """Fetch a paper URL and extract its text.

    PDF bytes (by %PDF magic, whatever the declared content type)
    go through the same extraction/title pipeline as an upload;
    HTML pages yield readable text + page title, but a page with
    under MIN_HTML_READABLE_CHARS of readable text -- or one that
    meta-refreshes elsewhere almost immediately -- is rejected as
    a redirect/interstitial/login hop rather than ingested as a
    junk paper; anything else is a 422. Returns {title, text,
    abstract, method, source_url, content_type, arxiv_id} where
    method is 'text'/'ocr' for PDFs
    (mirroring upload) or 'html'. PDF parse failures raise
    ValueError, exactly like the upload path.
    """
    fetched = fetch_url_bytes(url, max_bytes=max_bytes,
                              timeout_seconds=timeout_seconds,
                              resolver=resolver, transport=transport)
    data = fetched["data"]
    content_type = fetched["content_type"] or ""
    media_type = content_type.split(";")[0].strip().lower()
    final_url = fetched["final_url"]
    if data.startswith(b"%PDF"):
        text, method = extract_pdf_text_detailed(data)
        filename = urlsplit(final_url).path.rsplit("/", 1)[-1]
        title = extract_pdf_title(data, filename) \
            or title_from_text(text)
    elif media_type in _HTML_MEDIA_TYPES:
        title, text, redirect = _extract_html(
            data, content_type, final_url=final_url)
        readable = len(text.strip())
        remedy = ("Supply a direct PDF link (or the destination "
                  "URL) or upload the PDF instead.")
        if redirect and redirect["kind"] == "meta" \
                and redirect["delay"] is not None \
                and redirect["delay"] \
                <= _META_REFRESH_INTERSTITIAL_MAX_DELAY:
            # A browser would never show this page; it is a hop
            # even when padded with boilerplate text.  The target
            # is not followed (see _redirect_interstitial).
            raise UrlFetchError(
                "The fetched page is a redirect/interstitial page: "
                "it forwards to another URL almost immediately "
                "(meta refresh), so it does not contain the paper. "
                + remedy, status_code=422)
        if readable < MIN_HTML_READABLE_CHARS:
            if redirect:
                raise UrlFetchError(
                    "The fetched page is a redirect/interstitial "
                    "page: it forwards to another URL and returned "
                    f"only {readable} characters of readable text, "
                    "so it does not contain the paper. " + remedy,
                    status_code=422)
            raise UrlFetchError(
                f"The fetched page returned only {readable} "
                f"characters of readable text (minimum "
                f"{MIN_HTML_READABLE_CHARS} for an HTML paper "
                "page). It may be a redirect, interstitial, or "
                "login page rather than the paper itself. "
                + remedy, status_code=422)
        title = title or title_from_text(text)
        method = "html"
    elif media_type == "application/pdf":
        raise UrlFetchError(
            "Fetched file claims to be a PDF but is missing the "
            "%PDF header.", status_code=422)
    else:
        raise UrlFetchError(
            f"Unsupported content type "
            f"{media_type or '(missing)'}: only PDF and HTML paper "
            f"URLs can be ingested.", status_code=422)
    return {
        "title": title,
        "text": text,
        "abstract": text[:1000],
        "method": method,
        "source_url": final_url,
        "content_type": media_type or None,
        "arxiv_id": _arxiv_id_from_url(final_url),
    }
