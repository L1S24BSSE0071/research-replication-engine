"""Canonical claim values: one representation, deterministic conversion.

Canonical rule: ratio metrics (accuracy, precision, recall, F1, AUC, mAP,
error rate, BLEU/ROUGE) are ALWAYS stored as a fraction in [0, 1] with
unit "fraction", no matter how the paper printed them (94.07%, 0.9407).
Non-ratio metrics (RMSE, MAE, MSE, ...) keep their raw value/unit.

Conversion is deterministic code, never LLM arithmetic. The LLM/heuristic
report the value and unit exactly as printed plus the source sentence;
``normalise_value`` reconciles the three, using the source text as evidence
when the label and the magnitude disagree (the observed failure mode:
value 0.9407 labelled "percent" for a paper that printed 94.07%).

Existing rows written before this rule are normalised on read/compare via
``claimed_fraction`` / ``canonical_claim`` so old claims keep working.
"""
import math
import re

RATIO_METRICS = {
    "accuracy", "precision", "precision-macro", "precision-weighted",
    "precision-micro", "recall", "recall-macro", "recall-weighted",
    "recall-micro", "f1", "f1-score", "f1-macro",
    "f1-micro", "f1-weighted", "auc", "roc-auc", "map", "error-rate",
    "bleu", "rouge", "specificity", "sensitivity", "iou", "dice",
}
# Suffixed ratio variants as printed in papers: BLEU-4, ROUGE-L,
# mAP@0.5, mAP@0.5:0.95, AP@0.5.  The suffix names the variant, the
# value is still a fraction in [0, 1].
_RATIO_VARIANT = re.compile(
    r"^(?:bleu|rouge|map|ap)(?:[-@].+)?$")
# Metrics where a tiny value is a plausible headline (lower is better),
# exempt from the <0.3 junk filter.
_LOW_OK_METRICS = {"error-rate"}

_METRIC_ALIASES = {"f1": "f1-score", "f1score": "f1-score",
                   "f1macro": "f1-macro", "rocauc": "roc-auc",
                   "errorrate": "error-rate"}
_UNIT_ALIASES = {"%": "percent", "percent": "percent",
                 "percentage": "percent", "pct": "percent",
                 "fraction": "fraction", "ratio": "fraction",
                 "proportion": "fraction", "raw": "raw", "": "raw"}

# Printed percents incl. leading-decimal (".94%") and exponent
# ("9.407e1%") forms; the lookbehind keeps a longer number's tail
# (the "94%" inside "1.94%" is not a second printed percent).
_PCT_IN_TEXT = re.compile(
    r"(?<![\d.])((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(?:%|percent\b)",
    re.I)
_HEADLINE_WORDS = re.compile(
    r"\b(achiev\w*|reach\w*|attain\w*|obtain\w*|highest|best|overall|"
    r"outperform\w*|report\w*|accuracy of|score of)\b", re.I)
_TABLE_WORDS = re.compile(
    r"\b(table|support|weighted avg|macro avg|confusion matrix)\b", re.I)

# --- Headline discrimination: related work vs the authors' own result ---
# A cited literature value ("...achieving up to 80% accuracy [16]") is not
# this paper's headline claim, however plausible the number looks. There is
# no schema field for the reason, so penalties are recorded in the existing
# fields: confidence is lowered and a bracketed note is appended to
# source_text (see _append_note); dropped claims return their reason from
# junk_reason. Analysis always ignores a previously appended note so the
# filter is idempotent.
_CITATION = re.compile(
    r"\[\d+(?:\s*[-,–]\s*\d+)*\]"
    r"|\([A-Z][A-Za-z'’.-]+(?:\s+et\s+al\.?)?,?\s+(?:19|20)\d{2}[a-z]?\)")
# Phrases that attribute a result to somebody else's work.
_RELATED_STRONG = re.compile(
    r"\b(?:previous|prior|earlier|existing|past)\s+"
    r"(?:work|works|study|studies|research|literature|methods?|approaches|"
    r"models?|results?)\b"
    r"|\brelated\s+work\b"
    r"|\bin\s+the\s+literature\b"
    r"|\bliterature\s+(?:review|survey|reports?|shows?)\b"
    r"|\breported\s+by\b"
    r"|\bet\s+al\.?\b"
    r"|\bstate[- ]of[- ]the[- ]art\s+(?:methods?|models?|approaches)\b",
    re.I)
# Weaker literature flavour: only damning together with a citation marker.
_RELATED_WEAK = re.compile(
    r"\bachiev\w*\s+up\s+to\b|\bup\s+to\s+\d"
    r"|\breported\b|\bhas\s+been\s+shown\b|\bhave\s+been\s+reported\b",
    re.I)
# Subset penalised even without a citation; bare "reported" is common in
# own-results prose and only counts together with a citation marker.
_LITERATURE_FLAVOUR = re.compile(
    r"\bachiev\w*\s+up\s+to\b|\bup\s+to\s+\d|\bhas\s+been\s+shown\b", re.I)
# The authors talking about their own experiment rescues a claim that
# merely mentions/cites other work on the way to its own number.
_OWN_WORK = re.compile(
    r"\b(?:our|we)\b|\bthis\s+(?:paper|study|work)\b"
    r"|\bin\s+this\s+(?:paper|study|work)\b"
    r"|\bproposed\s+(?:method|model|approach|system|classifier)\b",
    re.I)
_NOTE_MARKER = "[extraction note:"


def _source_without_note(claim: dict) -> str:
    src = claim.get("source_text") or ""
    idx = src.find(_NOTE_MARKER)
    return src[:idx].rstrip() if idx >= 0 else src


def _append_note(claim: dict, note: str) -> None:
    src = (claim.get("source_text") or "").rstrip()
    if note in src:
        return
    claim["source_text"] = f"{src} {_NOTE_MARKER} {note}]" if src \
        else f"{_NOTE_MARKER} {note}]"


def own_work_marker(text: str) -> bool:
    """True when *text* has the authors talking about their own work."""
    return bool(_OWN_WORK.search(text or ""))


def value_position(src: str, claim: dict):
    """Offset where the claim's printed value occurs in *src*, or None."""
    v = claim.get("reported_value")
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        if not math.isfinite(v):
            return None
    except OverflowError:
        return None
    forms = {f"{v:g}", f"{v * 100:g}", f"{v:.2f}", f"{v:.4f}",
             f"{v * 100:.2f}", f"{v * 100:.1f}", repr(float(v))}
    # Most specific printed form first, not part of a longer number:
    # value 0.9 must locate "90.00%", not the "90" inside "90.06%".
    for form in sorted(forms, key=len, reverse=True):
        m = re.search(r"(?<![\d.])" + re.escape(form) + r"(?!\d|\.\d)", src)
        if m:
            return m.start()
    return None


def related_work_reason(claim: dict):
    """Why this claim is a cited literature result, or None to keep it.

    Dropped: a citation marker together with related-work phrasing, or
    strong related-work phrasing on its own -- unless the sentence is the
    authors stating their own result ("our SVM achieved ..."), in which
    case the own-work marker must precede the value when a citation is
    present ("previous work [16] reported 80%, our model reached 90%":
    the 80% belongs to the cited clause, the 90% to the authors).
    """
    src = _source_without_note(claim)
    if not src:
        return None
    strong = bool(_RELATED_STRONG.search(src))
    weak = bool(_RELATED_WEAK.search(src))
    cited = bool(_CITATION.search(src))
    if not strong and not (cited and weak):
        return None
    own = _OWN_WORK.search(src)
    if own:
        if not cited:
            return None  # "unlike previous work, our model reached ..."
        pos = value_position(src, claim)
        if pos is None or own.start() < pos:
            return None
    if cited:
        return "cited related-work result, not this paper's headline claim"
    return "related-work result, not this paper's headline claim"


def normalise_metric(metric) -> str:
    m = str(metric or "").strip().lower().replace("_", "-")
    m = re.sub(r"\s*@\s*", "@", m)
    m = re.sub(r"\s+", "-", m)
    # "bleu4" / "rouge2" are BLEU-4 / ROUGE-2 without the hyphen.
    m = re.sub(r"^(bleu|rouge)(\d+)$", r"\1-\2", m)
    return _METRIC_ALIASES.get(m.replace("-", ""), m) if m else m


def is_ratio_metric(metric) -> bool:
    m = normalise_metric(metric)
    return m in RATIO_METRICS or bool(_RATIO_VARIANT.match(m))


def _printed_percents(source_text: str):
    return [float(x) for x in _PCT_IN_TEXT.findall(source_text or "")]


def _significant(v: float) -> float:
    """Round to 12 significant digits, never to zero.

    round(v, 6) silently destroyed tiny-but-real values (an error rate
    of 1e-7, or 0.0001% -> 1e-6, became exactly 0.0); significant-digit
    rounding still cleans 94.07/100 to 0.9407 while preserving them.
    """
    return float(f"{v:.12g}") if v else 0.0


def _matches(printed: float, v: float) -> bool:
    """Printed percent *printed* equals extractor value *v*.

    Tolerance scales with magnitude: the old flat 0.0005 made every
    tiny printed percent "match" every tiny value.
    """
    tol = min(0.0005, max(1e-12, 0.01 * abs(printed)))
    return abs(printed - v) <= tol


def normalise_value(metric, value, unit, source_text=""):
    """Return (canonical_value, canonical_unit) or None if implausible."""
    if isinstance(value, bool):
        return None  # True is not a perfect score
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(v):
        return None  # NaN/Inf is never a claim value
    unit = _UNIT_ALIASES.get(str(unit or "").strip().lower(), "raw")
    if not is_ratio_metric(metric):
        # Non-ratio metrics have no percent/fraction scale: the unit is
        # forced to "raw" whatever label arrived, so downstream code
        # never treats an RMSE as a percentage-point quantity.
        return (v, "raw")
    if v < 0 or v > 100:
        return None
    if v == 0:
        return (0.0, "fraction")  # exact 0 is a real claim (0% error)
    printed = _printed_percents(source_text)
    if v > 1:
        # 94.07 whatever the label says: a percent magnitude.
        return (_significant(v / 100.0), "fraction")
    # v <= 1 from here.
    if any(p > 1 and _matches(p / 100.0, v) for p in printed):
        return (_significant(v), "fraction")  # source printed 94.07%
    if any(_matches(p, v) for p in printed):
        # Source printed 0.94% (or .94%): v is the percent number.
        return (_significant(v / 100.0), "fraction")
    if unit == "percent":
        # Label/magnitude mismatch with no source evidence: an extractor
        # converted 94.07% -> 0.9407 but kept the "percent" label. A real
        # sub-1% ratio headline is far rarer; genuine small percents carry
        # their "%" in the source sentence and are handled above.
        return (_significant(v), "fraction")
    return (_significant(v), "fraction")


def canonical_claim(claim: dict) -> dict:
    """Copy of *claim* dict with metric/value/unit canonicalised."""
    out = dict(claim)
    out["metric"] = normalise_metric(out.get("metric"))
    norm = normalise_value(out["metric"], out.get("reported_value"),
                           out.get("unit"), out.get("source_text", ""))
    if norm is not None:
        out["reported_value"], out["unit"] = norm
    return out


def claimed_fraction(value, unit, metric="accuracy", source_text=""):
    """Canonical fraction for compare/verdict, incl. pre-rule rows."""
    norm = normalise_value(metric, value, unit, source_text)
    return norm[0] if norm else None


def looks_table_sourced(claim: dict) -> bool:
    src = _source_without_note(claim)
    if _TABLE_WORDS.search(src):
        return True
    # Dense numeric rows (classification-report tables) have many bare
    # decimals and few sentence words.
    numbers = re.findall(r"\d+\.\d+", src)
    words = re.findall(r"[A-Za-z]{3,}", src)
    return len(numbers) >= 5 and len(words) < 12


def _explicitly_stated(claim: dict) -> bool:
    """Source sentence names the metric with a headline verb, not a table."""
    src = _source_without_note(claim)
    if not src or looks_table_sourced(claim):
        return False
    metric = re.escape(normalise_metric(claim.get("metric"))) \
        .replace(r"\-", "[- ]")
    return bool(metric and re.search(metric, src, re.I)
                and _HEADLINE_WORDS.search(src))


def junk_reason(claim: dict):
    """Why this extracted claim is not a headline claim, or None to keep.

    Covers table junk, cited related-work values and implausible
    method-less values. Applied only to extraction output; manually
    added/edited claims are the user's explicit choice and are never
    filtered.
    """
    related = related_work_reason(claim)
    if related:
        return related
    metric = normalise_metric(claim.get("metric"))
    raw = claim.get("reported_value")
    if isinstance(raw, bool) or (raw is not None
                                  and not isinstance(raw, (int, float))):
        return "non-numeric claim value"
    try:
        finite = raw is not None and math.isfinite(raw)
    except OverflowError:  # huge int
        finite = False
    if raw is not None and not finite:
        return "non-finite claim value"
    if not is_ratio_metric(metric):
        return None
    v = raw
    # Exact 0 is allowed (0% error rate); it still faces the low-value
    # headline check below like any other small ratio.
    if v is None or not finite or v < 0 or v > 1:
        return "implausible ratio value"
    # An implausible value with no method attributed anywhere (the live
    # method-less 0.17 accuracy row) is not a replicable headline claim,
    # even when a sentence states it with a headline verb. Extraction
    # fills the method from the source sentence/nearby context first
    # (extraction.dedupe_and_rank), so a named method rescues it; a
    # genuinely intended low score can still be added manually.
    attributed = bool((claim.get("method") or "").strip())
    if v >= 0.9995 and (not attributed or not _explicitly_stated(claim)):
        return "perfect score without a headline statement (table cell?)"
    if v < 0.3 and metric not in _LOW_OK_METRICS \
            and (not attributed or not _explicitly_stated(claim)):
        return "implausibly low ratio value without a headline statement"
    return None


def adjust_confidence(claim: dict) -> dict:
    """Penalise table/related-work/method-less claims; cap, never raise.

    Method attribution is required for a headline claim: extraction first
    tries to fill the method from the source sentence or nearby context,
    so a claim still method-less here is kept only at very low confidence
    (it may be the authors' unnamed "our method") with the reason noted
    in source_text. Literature-flavoured phrasing that was not damning
    enough to drop in junk_reason (no citation marker) is penalised the
    same way; a bare citation marker costs a little confidence, as the
    authors' own result rarely needs one.
    """
    conf = float(claim.get("confidence", 0.5) or 0.5)
    if looks_table_sourced(claim):
        conf -= 0.2
    src = _source_without_note(claim)
    if src and not _OWN_WORK.search(src):
        if _LITERATURE_FLAVOUR.search(src) \
                or _RELATED_STRONG.search(src):
            conf -= 0.25
            _append_note(claim, "literature-style phrasing in source "
                                "sentence; confirm this is the authors' "
                                "own result")
        elif _CITATION.search(src):
            conf -= 0.1
    if not (claim.get("method") or "").strip():
        conf = min(conf, 0.25)
        _append_note(claim, "no method attributed in source sentence or "
                            "nearby context; confirm method before running")
    claim["confidence"] = round(max(0.1, min(conf, 0.95)), 3)
    return claim
