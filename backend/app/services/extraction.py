"""Claim extraction: LLM when a key is configured, heuristic regex otherwise.

AI is the worker, never the judge: extraction only *proposes* claims, which a
human confirms before any verdict is computed from executed experiments.

Paper-level context (title/abstract/intro) is carried into claims whose own
sentence does not name the dataset or conditions -- but only when that
dataset/condition is actually named somewhere in the paper, never invented.
Claims are de-duplicated, ranked (headline claims first) and capped so a
small paper does not produce dozens of near-identical rows.

Headline discrimination (claim_values): cited related-work values are
dropped, and a claim needs a method attributed in its source sentence,
the immediately preceding one, or the nearest preceding section/table
context (a per-model heading or table caption a few sentences/rows
back) -- otherwise it survives only at very low confidence with the
reason noted in source_text. A method named only in a later sentence
is never borrowed.
"""
import bisect
import json
import math
import re

from ..config import settings  # noqa: F401  (kept for tests/config)
from . import llm as llm_svc
from .claim_values import (adjust_confidence, canonical_claim, is_ratio_metric,
                           junk_reason, looks_table_sourced, own_work_marker,
                           related_work_reason, value_position)

# Suffixed variants first: "BLEU-4"/"mAP@0.5" must win over the base
# name, or the suffix number (4, 0.5) is captured as the claim value.
METRICS = ["f1-macro", "f1-score", "f1 score", "accuracy", "precision", "recall",
           "auc", "roc-auc", "bleu-4", "bleu", "rouge-l", "rouge", "rmse",
           "mae", "mse", "error rate", "map@0.5:0.95", "map@0.5", "map"]
# Canonical dataset name -> aliases as they appear in papers. Includes the
# dataset-registry names (services/datasets.py) plus common benchmarks.
_DATASET_ALIASES = {
    "Breast Cancer Wisconsin": ["breast cancer wisconsin", "wisconsin breast cancer",
                                "wisconsin diagnostic breast cancer", "wbcd", "wdbc"],
    "CIFAR-10": ["cifar-10", "cifar10", "cifar 10"],
    "CIFAR-100": ["cifar-100", "cifar100", "cifar 100"],
    "MNIST": ["mnist"],
    "Fashion-MNIST": ["fashion-mnist", "fashion mnist"],
    "ImageNet": ["imagenet"],
    "IMDB": ["imdb"],
    "SST-2": ["sst-2"],
    "SQuAD": ["squad"],
    "GLUE": ["glue"],
    "KDD Cup 99": ["kdd cup 99", "kddcup99", "kdd cup 1999"],
    "NSL-KDD": ["nsl-kdd", "nsl kdd"],
    "Iris": ["iris dataset", "iris flower", "iris data"],
    "Digits": ["digits dataset", "sklearn digits"],
    "Wine": ["wine dataset"],
    "Diabetes": ["diabetes dataset"],
    "20 Newsgroups": ["20 newsgroups", "20newsgroups"],
    "AG News": ["ag news"],
    "California Housing": ["california housing"],
    "Titanic": ["titanic dataset"],
    "UCI Adult": ["adult dataset", "uci adult", "census income"],
}
# Public alias: artifact hunting reuses this table for query expansion.
DATASET_ALIASES = _DATASET_ALIASES
_METHOD_HINTS = ["Random Forest", "Extra Trees", "Gradient Boosting",
                 "XGBoost", "LightGBM", "CatBoost", "AdaBoost", "SVM",
                 "Support Vector Machine", "Logistic Regression",
                 "Linear Regression", "Naive Bayes", "Decision Tree",
                 "k-NN", "KNN", "k-Nearest Neighbors", "k-Nearest Neighbours",
                 "ANN", "Artificial Neural Network", "Neural Network",
                 "MLP", "Multilayer Perceptron", "Multi-Layer Perceptron",
                 "CNN", "Convolutional Neural Network", "RNN", "LSTM", "GRU",
                 "BERT", "ResNet-18", "ResNet-50", "Vision Transformer",
                 "Transformer"]


def _hint_pattern(hint: str):
    # Whole-word matching ("ann" must not fire inside "channel", "bert"
    # not inside "Albert"); spaces in a hint match any whitespace/hyphen
    # run, as PDF text wraps method names across lines.
    body = re.escape(hint).replace(r"\ ", r"[\s\-]+")
    return re.compile(r"(?<![A-Za-z0-9])" + body + r"s?(?![A-Za-z0-9])",
                      re.IGNORECASE)


_METHOD_PATTERNS = [(h, _hint_pattern(h)) for h in _METHOD_HINTS]


def method_mentions(text: str) -> list:
    """[(start, end, method)] for known methods named in *text*.

    Non-overlapping, in text order; the longest hint wins an overlap
    ("Artificial Neural Network" over the "Neural Network" inside it).
    """
    found = []
    for hint, pat in _METHOD_PATTERNS:
        for m in pat.finditer(text or ""):
            found.append((m.start(), m.end(), hint))
    found.sort(key=lambda t: (t[0], -(t[1] - t[0])))
    mentions, occupied_until = [], -1
    for start, end, hint in found:
        if start >= occupied_until:
            mentions.append((start, end, hint))
            occupied_until = end
    return mentions


_METRIC_ALT = "|".join(re.escape(m) for m in METRICS)
# Number token: leading-decimal (".94") and exponent ("9.4e-1",
# "1.2e3") forms included; the old \d{1,3}(\.\d+)? read ".94" as 94
# and "1.2e3" as 1.2.  No sign: a negative headline ratio/error is
# not a claim, and "-0.93" in prose is usually a range/difference.
_NUMBER_TOKEN = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
# The whitespace before "%"/"percent" is spaces/tabs only, never \s*:
# \s* ate the blank line after a table row ("Accuracy 0.97\n\n"), so
# the row's sentence span bled into the next row/section heading and
# the claim could borrow the NEXT model's name. The reverse form
# ("97%\naccuracy") still allows one PDF line wrap before the metric.
_CLAIM_PATTERN = re.compile(
    r"(?:(?P<metric>" + _METRIC_ALT + r")\b[^.\n]{0,60}?"
    r"(?<![\w.-])(?P<value>" + _NUMBER_TOKEN + r")(?!\d|\.\d)"
    r"[ \t]*(?P<pct>%|percent)?"
    r"|(?<![\w.-])(?P<value2>" + _NUMBER_TOKEN + r")(?!\d|\.\d)"
    r"[ \t]*(?P<pct2>%|percent)(?:[ \t]+|\n[ \t]*)"
    r"(?P<metric2>" + _METRIC_ALT + r")\b)",
    re.IGNORECASE)

MAX_CLAIMS = 15

_CONDITION_PATTERNS = [
    re.compile(r"\b\d{1,3}\s*/\s*\d{1,3}\s+(?:train(?:ing)?\s*/\s*test|split)\b", re.I),
    re.compile(r"\b\d{1,3}\s*%\s+(?:training|train)\b[^.\n]{0,40}?\b\d{1,3}\s*%\s+(?:testing|test)\b", re.I),
    re.compile(r"\b\d+\s*[- ]?fold\s+cross[- ]validation\b", re.I),
    re.compile(r"\b\d+\s+epochs?\b", re.I),
    re.compile(r"\btrain(?:ing)?\s*/\s*test\s+split\s+of\s+\d{1,3}\s*/\s*\d{1,3}\b", re.I),
]


# Sentence boundary: terminal punctuation followed by a capitalised next
# sentence (so decimals like 94.07 and "et al. reported" do not split), or
# a blank line. Single newlines are PDF line wraps, not boundaries.
_SENTENCE_BOUNDARY = re.compile(r"[.!?]+(?=\s+[A-Z(\[]|\s*$)|\n\s*\n")
_AGENTIVE = re.compile(r"^\W*(?:by|using|with|via|for|from)\b", re.I)


def _sentence_span(text: str, start: int, end: int, boundaries=None):
    """(sent_start, sent_end, prev_sentence) for the sentence holding a match.

    ``boundaries`` is a precomputed [(start, end)] list of boundary
    matches; without it every call rescans from offset 0, making
    extraction quadratic on large papers."""
    if boundaries is None:
        boundaries = [(b.start(), b.end())
                      for b in _SENTENCE_BOUNDARY.finditer(text)]
    ends = [e for _s, e in boundaries]
    idx = bisect.bisect_right(ends, start)
    sent_start = ends[idx - 1] if idx else 0
    prev_start = ends[idx - 2] if idx >= 2 else 0
    while sent_start < len(text) and text[sent_start].isspace():
        sent_start += 1
    starts = [st for st, _e in boundaries]
    j = bisect.bisect_left(starts, end)
    sent_end = boundaries[j][1] if j < len(boundaries) else len(text)
    prev = " ".join(text[prev_start:sent_start].split())
    return sent_start, sent_end, prev


# A heading line marks a new section: attribution context must not
# cross it, and a method named in the NEXT section's heading must not
# be borrowed for the previous section's last table row. Narrow on
# purpose -- numbered headings, known section titles, or a digit-free
# all-caps line ("RESULTS"); a table row ("AUC 0.97") is none of these,
# and neither is a table caption ("Table 4. Evaluation results of ANN").
_NUMBERED_HEADING = re.compile(r"\d+(?:\.\d+)*\.?\s+[A-Z][^\n]*")
_SECTION_HEADING = re.compile(
    r"(?:\d+(?:\.\d+)*\.?\s+)?(?:abstract|introduction|related work|"
    r"background|methodology|methods|experiments?|results?(?: and "
    r"discussion)?|discussion|conclusion|references|acknowledg\w*)"
    r"\s*:?", re.IGNORECASE)


def _is_heading_line(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 90:
        return False
    if _SECTION_HEADING.fullmatch(line):
        return True
    if _NUMBERED_HEADING.fullmatch(line) and \
            not re.search(r"[.!?]\s", line):
        return True
    letters = [ch for ch in line if ch.isalpha()]
    return len(letters) >= 4 and not any(ch.isdigit() for ch in line) \
        and all(ch.isupper() for ch in letters)


# Bounds for section/table context attribution: a per-model heading or
# table caption sits within a few sentences/table rows of its values;
# anything farther back is a different topic, not context.
_CONTEXT_MAX_CHARS = 2000
_CONTEXT_MAX_BOUNDARIES = 16


def _context_method(text: str, claim_start: int, claim_sentence: str,
                    value: float, boundaries) -> str:
    """Method from the nearest preceding section/table context, or ''.

    Papers with a section per model state the method once -- in the
    heading, the opening prose ("The trained ANN model was tested...")
    or the table caption ("Table 4. Evaluation results of ANN") --
    and then print bare values several sentences/table rows later,
    which sentence+previous-sentence attribution misses (the live
    method-less ANN accuracy/AUC rows). The nearest preceding mention
    within a bounded window is that context, unless a heading line
    (new section) or related-work phrasing intervenes: a cited
    literature mention is a barrier, never a source, unless the
    authors' own-work marker rescues it, mirroring the
    previous-sentence rule. Nothing after the claim is consulted.
    """
    window_start = max(0, claim_start - _CONTEXT_MAX_CHARS)
    mentions = [t for t in method_mentions(text[window_start:claim_start])
                if t[0] > 0 or window_start == 0]
    if not mentions:
        return ""
    rel_start, rel_end, hint = mentions[-1]
    mention_start, mention_end = window_start + rel_start, \
        window_start + rel_end
    if claim_start - mention_end > _CONTEXT_MAX_CHARS:
        return ""
    lo = bisect.bisect_left(boundaries, mention_end, key=lambda b: b[0])
    hi = bisect.bisect_left(boundaries, claim_start, key=lambda b: b[0])
    if hi - lo > _CONTEXT_MAX_BOUNDARIES:
        return ""
    intervening = text[mention_end:claim_start]
    # Interior lines only: the first/last fragments are the remainders
    # of the mention's and the claim's own lines.
    if any(_is_heading_line(line)
           for line in intervening.split("\n")[1:-1]):
        return ""
    sent_start, sent_end, _ = _sentence_span(
        text, mention_start, mention_end, boundaries)
    mention_sentence = text[sent_start:sent_end]
    if not own_work_marker(intervening) and \
            not own_work_marker(claim_sentence):
        for context in (mention_sentence, intervening):
            if related_work_reason({"source_text": context,
                                    "reported_value": value}):
                return ""
    return hint


def _attribute_method(sentence: str, match_start: int, match_end: int,
                      prev_sentence: str):
    """(method, from_prev_sentence) for a claim inside *sentence*.

    Nearest attribution wins, not hint-list order: in "Random Forest
    achieved 94.07%, outperforming SVM with 90.06% accuracy and KNN with
    90% accuracy" each value belongs to the method just before it.
    Order: method inside the match ("accuracy of SVM was ..."), nearest
    preceding in the sentence, agentive following ("... by Random
    Forest"), last method of the immediately preceding sentence (the
    "An ANN was trained. It achieved 97% accuracy." pattern), then a
    close bare following mention. A method in a later sentence is never
    borrowed -- that is how a cited KNN value became an "SVM" claim --
    and neither is one in the next section's heading when PDF line
    order glues it onto this sentence ("Accuracy 0.97\n4.3 ANN\n..."):
    that row belongs to the preceding section/table context, which the
    caller consults when this returns no method.
    """
    mentions = method_mentions(sentence)
    inside = [t for t in mentions if match_start <= t[0] < match_end]
    if inside:
        return inside[-1][2], False
    preceding = [t for t in mentions if t[1] <= match_start]
    if preceding:
        return preceding[-1][2], False
    following = [t for t in mentions if t[0] >= match_end]
    for start, _, hint in following:
        if start - match_end <= 40 and \
                _AGENTIVE.match(sentence[match_end:start]):
            return hint, False
    prev_mentions = method_mentions(prev_sentence)
    if prev_mentions:
        return prev_mentions[-1][2], True
    if following and following[0][0] - match_end <= 60:
        start = following[0][0]
        line_start = sentence.rfind("\n", 0, start) + 1
        line_end = sentence.find("\n", start)
        line = sentence[line_start:line_end if line_end >= 0
                        else len(sentence)]
        if line_start <= match_end or not _is_heading_line(line):
            return following[0][2], False
    return "", False


def _dataset_in(text: str) -> str:
    """Canonical dataset named in *text*, most-mentioned wins ('' if none)."""
    low = text.lower()
    best, best_count = "", 0
    for canonical, aliases in _DATASET_ALIASES.items():
        count = sum(low.count(a) for a in aliases)
        if count > best_count:
            best, best_count = canonical, count
    return best


def paper_context(text: str, title: str = "", abstract: str = "") -> dict:
    """Dataset/conditions stated at paper level (title, abstract, intro).

    Only values literally named in the paper are returned; nothing is
    inferred from the topic alone.
    """
    head = "\n".join(x for x in [title, abstract, text[:4000]] if x)
    dataset = _dataset_in(head)
    if not dataset:
        # Fall back to the whole text only when one dataset clearly dominates.
        whole = _dataset_in(text)
        if whole and text.lower().count(whole.lower().split()[0]) >= 3:
            dataset = whole
    conditions = ""
    for pat in _CONDITION_PATTERNS:
        m = pat.search(head)
        if m:
            conditions = " ".join(m.group(0).split())
            break
    return {"dataset": dataset, "conditions": conditions}


def _infer_method_from_source(claim: dict) -> dict:
    """Fill an empty method from the source sentence, if it names one.

    The LLM sometimes leaves method empty although its own source
    sentence names it ("The ANN classifier was evaluated, achieving an
    accuracy of 0.97"). The mention nearest before the printed value
    wins; a small confidence penalty marks the attribution as inferred.
    Still method-less afterwards means genuinely unattributed and is
    demoted by adjust_confidence.
    """
    if (claim.get("method") or "").strip():
        return claim
    src = claim.get("source_text") or ""
    mentions = method_mentions(src)
    if not mentions:
        return claim
    pos = value_position(src, claim)
    if pos is None:
        chosen = mentions[0][2]
    else:
        preceding = [t for t in mentions if t[1] <= pos]
        chosen = preceding[-1][2] if preceding else mentions[0][2]
    claim["method"] = chosen
    claim["confidence"] = round(
        max(0.3, float(claim.get("confidence", 0.5) or 0.5) - 0.05), 3)
    return claim


def dedupe_and_rank(claims: list, cap: int = MAX_CLAIMS) -> list:
    """Canonicalise values, drop non-headline junk, dedupe, rank, cap.

    Values are normalised to the canonical fraction form (claim_values).
    Same method+metric+dataset+conditions collapses to ONE claim -- the
    headline copy (explicit source sentence, filled fields, confidence)
    wins over table rows; distinct values survive only when their
    conditions actually differ.
    """
    # Cap guard: a negative cap must mean "keep none", not Python's
    # ranked[:-1] "keep all but last"; a non-integer cap falls back
    # to the default instead of raising on the slice.
    if isinstance(cap, bool) or cap is None:
        cap = MAX_CLAIMS
    else:
        try:
            cap = max(0, int(cap))
        except (TypeError, ValueError, OverflowError):
            cap = MAX_CLAIMS
    cleaned = []
    for c in claims or []:
        c = adjust_confidence(_infer_method_from_source(canonical_claim(c)))
        if junk_reason(c) is None:
            cleaned.append(c)
    kept = []  # [score, first_idx, claim]
    for idx, c in enumerate(cleaned):
        score = (not looks_table_sourced(c), bool(c.get("dataset")),
                 bool(c.get("method")), bool(c.get("conditions")),
                 c.get("confidence", 0), -idx)
        match = None
        for entry in kept:
            other = entry[2]
            if (other.get("method") or "").strip().lower() != \
                    (c.get("method") or "").strip().lower():
                continue
            if other.get("metric") != c.get("metric"):
                continue
            # Distinct datasets/conditions stay distinct; an empty field
            # is compatible with a filled one (same claim, poorer copy).
            for field in ("dataset", "conditions"):
                a = " ".join((other.get(field) or "").lower().split())
                b = " ".join((c.get(field) or "").lower().split())
                if a and b and a != b:
                    break
            else:
                match = entry
                break
        if match is None:
            kept.append([score, idx, c])
        elif score > match[0]:
            match[0], match[2] = score, c
    unique = [entry[2] for entry in sorted(kept, key=lambda e: e[1])]

    def rank(item):
        idx, c = item
        return (
            -(c.get("confidence", 0)),
            0 if c.get("dataset") else 1,
            0 if c.get("method") else 1,
            idx,  # earlier in the paper (abstract/results) first
        )

    ranked = [c for _, c in sorted(enumerate(unique), key=rank)]
    return ranked[:cap]


class _ReverseMatch:
    """Adapt a '94.2% accuracy' match to the forward-pattern group names."""
    def __init__(self, m):
        self._m = m
    def group(self, name):
        return {"metric": self._m.group("metric2"),
                "value": self._m.group("value2"),
                "pct": self._m.group("pct2")}[name]
    def start(self):
        return self._m.start()
    def end(self):
        return self._m.end()


def extract_claims_heuristic(text: str, title: str = "", abstract: str = "") -> list:
    ctx = paper_context(text, title, abstract)
    boundaries = [(b.start(), b.end())
                  for b in _SENTENCE_BOUNDARY.finditer(text)]
    claims = []
    for m in _CLAIM_PATTERN.finditer(text):
        if len(claims) >= 500:  # bound work on claim-dense huge papers
            break
        if m.group("metric2"):
            m = _ReverseMatch(m)
        metric = m.group("metric").lower().replace(" ", "-")
        value = float(m.group("value"))
        unit = "percent" if m.group("pct") else "fraction"
        # Exact 0 is a real claim; the <=100 ceiling is a ratio-scale
        # rule only (an RMSE of 1.2e3 is a legitimate raw value).
        if not math.isfinite(value):  # e.g. an "RMSE of 1e999" token
            continue
        if value < 0 or (is_ratio_metric(metric) and value > 100):
            continue
        # Source is the claim's own sentence, not a fixed-width window:
        # a window borrowed the next sentence's method and let cited
        # literature values pass as headline claims. Nearby context is
        # used only for attribution (method/dataset), never as evidence.
        sent_start, sent_end, prev_sentence = _sentence_span(
            text, m.start(), m.end(), boundaries)
        sentence = text[sent_start:sent_end]
        method, from_prev = _attribute_method(
            sentence, m.start() - sent_start, m.end() - sent_start,
            prev_sentence)
        if from_prev and not own_work_marker(sentence) and \
                related_work_reason({"source_text": prev_sentence,
                                     "reported_value": value}):
            continue  # value continues a cited related-work sentence
        from_context = from_prev
        if not method:
            # Section/table context: the method named in this model's
            # heading, opening prose or table caption, a few
            # sentences/table rows back (see _context_method).
            method = _context_method(text, m.start(), sentence, value,
                                     boundaries)
            from_context = bool(method)
        dataset = _dataset_in(sentence) or _dataset_in(prev_sentence) \
            or ctx["dataset"]
        inferred = bool(dataset) and not _dataset_in(sentence)
        source = " ".join(sentence.split())
        if len(source) > 500:  # keep the evidence around the value
            rel = m.start() - sent_start
            source = " ".join(
                sentence[max(0, rel - 250):rel + 250].split())
        claims.append({
            "dataset": dataset,
            "method": method,
            "metric": metric, "reported_value": value, "unit": unit,
            "conditions": ctx["conditions"],
            # Slightly lower confidence when the dataset was carried over
            # from context rather than the claim sentence, or the method
            # was attributed from nearby context rather than the claim
            # sentence itself.
            "confidence": round(0.6 - 0.05 * inferred
                                - 0.05 * from_context, 3),
            "source_text": source,
        })
    return dedupe_and_rank(claims)


def extract_claims_llm(text: str, title: str = "", abstract: str = "") -> list:
    ctx = paper_context(text, title, abstract)
    prompt = (
        "Extract the headline quantitative experimental claims from this paper "
        "(main results only, not every number in tables or references; at most "
        f"{MAX_CLAIMS}). Return ONLY a JSON array; each item: "
        "{\"dataset\": str, \"method\": str, \"metric\": str, "
        "\"reported_value\": number, \"unit\": \"percent\"|\"fraction\"|\"raw\", "
        "\"conditions\": str, \"dataset_inferred\": bool, "
        "\"own_result\": bool, \"source_text\": str}. "
        "Copy \"reported_value\" and \"unit\" EXACTLY as printed in the "
        "paper (94.07 with unit \"percent\" for 94.07%; 0.9407 with unit "
        "\"fraction\" for 0.9407) -- never convert between percent and "
        "fraction yourself. \"source_text\" is the exact sentence the "
        "claim comes from, including any citation markers such as [16] "
        "exactly as printed. Skip table cells such as support counts, "
        "per-class rows and perfect 1.00/100% cells unless the text "
        "states them as a headline result. "
        "ONLY the authors' own experimental results are headline claims. "
        "Exclude related-work and literature values: results attributed "
        "to previous/prior/earlier work or studies, \"reported by\" or "
        "\"et al.\", or carrying a citation marker such as [16] -- e.g. "
        "\"reported improved accuracy ..., achieving up to 80% accuracy "
        "[16]\" is somebody else's result, even on the same dataset or "
        "with the same method, so omit it (or set \"own_result\": false; "
        "set it true only for the authors' own results). "
        "\"method\" must be the method the value is attributed to in the "
        "claim sentence itself or the immediately preceding sentence/"
        "clause (e.g. an ANN named in the prior clause); never borrow a "
        "method from a later sentence or from a cited study, and omit "
        "the claim if no method is attributed nearby. If the method is "
        "in the preceding sentence, include both sentences in "
        "\"source_text\". "
        "Fill \"dataset\" and \"conditions\" from the paper title/abstract/intro "
        "when the claim sentence itself does not name them, and set "
        "\"dataset_inferred\": true in that case. Only use a dataset or "
        "condition that is explicitly named somewhere in the paper; never "
        "invent one -- leave the field empty if it is not stated. No prose.\n\n"
        f"Title: {title}\nAbstract: {abstract}\n\n" + text[:12000])
    content = llm_svc.strip_code_fences(llm_svc.chat(prompt, timeout=60.0))
    items = json.loads(content)
    if isinstance(items, dict):  # tolerate {"claims": [...]} wrappers
        items = items.get("claims") or items.get("items") or []
    if not isinstance(items, list):
        raise ValueError("LLM extraction did not return a JSON array")

    def _clean(value, cap):
        if not isinstance(value, str):
            return ""
        # Drop lone surrogates/control chars that would poison SQLite/JSON.
        value = "".join(ch for ch in value
                        if not (0xD800 <= ord(ch) <= 0xDFFF)
                        and (ch in "\n\t" or ord(ch) >= 0x20))
        return value.strip()[:cap]

    claims = []
    for it in items[:100]:  # one malformed item must not poison the rest
        if not isinstance(it, dict) or it.get("own_result") is False:
            continue
        raw_value = it.get("reported_value")
        if isinstance(raw_value, bool) or \
                not isinstance(raw_value, (int, float)) or \
                not math.isfinite(raw_value):
            continue
        dataset = _clean(it.get("dataset"), 256)
        inferred = bool(it.get("dataset_inferred"))
        if not dataset and ctx["dataset"]:
            dataset, inferred = ctx["dataset"], True
        unit = it.get("unit") if it.get("unit") in \
            ("percent", "fraction", "raw") else "raw"
        claims.append({
            "dataset": dataset, "method": _clean(it.get("method"), 256),
            "metric": (_clean(it.get("metric"), 128) or "accuracy").lower(),
            "reported_value": float(raw_value),
            "unit": unit,
            "conditions": _clean(it.get("conditions"), 512)
                          or ctx["conditions"],
            "confidence": 0.7 if inferred else 0.85,
            "source_text": _clean(it.get("source_text"), 2000)
                           or "Extracted by LLM; confirm before running.",
        })
    if not claims and items:
        raise ValueError("LLM extraction returned no usable claims")
    return dedupe_and_rank(claims)


def extract_claims(text: str, title: str = "", abstract: str = "") -> tuple:
    """Return (claims, method_used). Falls back to heuristics without a key."""
    if llm_svc.llm_available():
        try:
            return extract_claims_llm(text, title, abstract), "llm"
        except Exception:
            pass  # never let extraction hard-fail the pipeline
    return extract_claims_heuristic(text, title, abstract), "heuristic"
