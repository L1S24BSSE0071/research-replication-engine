"""Artifact hunting across GitHub, Hugging Face, Papers With Code,
Kaggle and the UCI Machine Learning Repository.

Every source is best-effort: offline, rate-limited or uncredentialled
sources degrade to a note, never an exception, so the pipeline still
reaches a graded verdict.

Queries are claim-aware: the quoted paper title (GitHub repositories +
Papers With Code), method+dataset, and dataset aliases from the
extraction alias table (e.g. "WDBC" -> "Breast Cancer Wisconsin").
GitHub *code* search runs only when GITHUB_TOKEN is configured (the
code-search API requires auth) and is skipped with a note otherwise.

Candidates are de-duplicated across sources by normalised URL and by
title similarity (token Jaccard >= 0.85 within the same kind), keeping
the higher-relevance copy. Relevance is scored 0-100 percent in
``meta["relevance"]`` (raw weighted overlap kept as
``meta["relevance_score"]``) from dataset/alias, paper-title, method
(code/paper kinds only) and author token overlap.
"""
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

import httpx

from ..config import settings
from .datasets import validate_hf_dataset_id
from .extraction import DATASET_ALIASES
from .redaction import safe_error_text


_STOPWORDS = {"the", "a", "an", "for", "with", "using", "based", "and", "of",
              "on", "in", "to", "from", "by", "model", "models", "dataset",
              "data", "classification", "detection", "prediction", "system",
              "approach", "method", "learning", "machine", "deep", "neural"}
MAX_PER_SOURCE = 8
TITLE_SIMILARITY_THRESHOLD = 0.85
# Field caps for untrusted source payloads: titles/URLs/descriptions
# are stored and echoed by the API, so a hostile or broken source
# must not be able to park megabyte strings in artifact rows.
_MAX_TITLE_CHARS = 300
_MAX_URL_CHARS = 2048
_MAX_DESCRIPTION_CHARS = 1000
_MAX_KIND_CHARS = 50
_MAX_META_KEYS = 20
_MAX_META_VALUE_CHARS = 1000
_MAX_QUERY_CHARS = 512


def _text(value, limit: int) -> str:
    """Coerce an untrusted payload field to a truncated string."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value[:limit]
    if isinstance(value, (int, float, bool)):
        return str(value)[:limit]
    return ""


def _coerce_meta(meta) -> dict:
    if not isinstance(meta, dict):
        return {}
    out = {}
    for key, value in list(meta.items())[:_MAX_META_KEYS]:
        if not isinstance(key, str):
            continue
        if isinstance(value, str):
            out[key[:100]] = value[:_MAX_META_VALUE_CHARS]
        elif isinstance(value, (int, float, bool)) or value is None:
            out[key[:100]] = value
        # Nested containers are dropped: meta is flat display data.
    return out


def _coerce_artifact(raw):
    """Normalise one candidate, or None when it is not usable.

    Sources are third-party APIs; every field is type-coerced and
    truncated here so dedupe/filter/store never see a non-dict, a
    numeric title, or an unbounded description.
    """
    if not isinstance(raw, dict):
        return None
    title = _text(raw.get("title"), _MAX_TITLE_CHARS).strip()
    url = _text(raw.get("url"), _MAX_URL_CHARS).strip()
    if not title and not url:
        return None
    return {
        "kind": _text(raw.get("kind"), _MAX_KIND_CHARS).strip()
                or "code",
        "source": _text(raw.get("source"), _MAX_KIND_CHARS).strip(),
        "title": title,
        "url": url,
        "description": _text(raw.get("description"),
                             _MAX_DESCRIPTION_CHARS),
        "meta": _coerce_meta(raw.get("meta")),
    }


def _coerce_artifacts(raw_list):
    """(coerced list, malformed count) for a source's raw result."""
    if not isinstance(raw_list, (list, tuple)):
        return [], 1 if raw_list is not None else 0
    kept, malformed = [], 0
    for raw in raw_list:
        artifact = _coerce_artifact(raw)
        if artifact is None:
            malformed += 1
        else:
            kept.append(artifact)
    return kept, malformed


def _payload_items(payload, key=None) -> list:
    """List-of-dicts from an untrusted JSON payload, else []."""
    data = payload.get(key) if key and isinstance(payload, dict) \
        else payload
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict)]


def _tokens(text: str) -> set:
    return {t for t in re.split(r"[^a-z0-9]+",
                                _text(text, 10_000).lower())
            if len(t) > 2 and t not in _STOPWORDS}


def _author_tokens(authors) -> set:
    """Author name tokens (accepts a string or an iterable of names)."""
    if not authors:
        return set()
    if isinstance(authors, str):
        authors = re.split(r"[,;]|\band\b", authors[:2000])
    elif not isinstance(authors, (list, tuple, set)):
        return set()
    tokens = set()
    for name in list(authors)[:50]:
        tokens |= _tokens(_text(name, 200))
    return tokens


def dataset_aliases(dataset: str) -> list:
    """[canonical, *aliases] for a dataset name/alias, else [dataset]."""
    raw = _text(dataset, 200).strip()
    if not raw:
        return []
    low = raw.lower()
    for canonical, aliases in DATASET_ALIASES.items():
        names = [canonical] + list(aliases)
        if low in (n.lower() for n in names) or \
                any(a.lower() in low for a in aliases if len(a) > 3):
            seen, out = set(), []
            for name in names:
                if name.lower() not in seen:
                    seen.add(name.lower())
                    out.append(name)
            return out
    return [raw]


def _dataset_token_sets(dataset: str) -> list:
    return [s for s in (_tokens(name) for name in dataset_aliases(dataset)) if s]


def _relevance(artifact, dataset: str, paper_title: str, method: str,
               authors=None) -> int:
    """Raw weighted overlap; method-only matches score 0 for model/dataset.

    Dataset aliases count as dataset overlap, and author-name overlap
    counts for every kind (an author's own model/dataset is relevant).
    """
    hay = _tokens(_text(artifact.get("title"), _MAX_TITLE_CHARS)
                  + " " + _text(artifact.get("description"),
                                _MAX_DESCRIPTION_CHARS))
    dataset_hits = set()
    for token_set in _dataset_token_sets(dataset):
        dataset_hits |= hay & token_set
    score = 3 * len(dataset_hits) + 2 * len(hay & _tokens(paper_title))
    score += 2 * len(hay & _author_tokens(authors))
    if artifact.get("kind") in ("code", "paper"):
        score += len(hay & _tokens(method))
    return score


def relevance_percent(artifact, dataset: str, paper_title: str, method: str,
                      authors=None) -> int:
    """0-100 relevance: weighted coverage of dataset/title/method/authors.

    Dataset (best-matching alias) 45, paper title 30, method 15
    (code/paper kinds only), authors 10; renormalised over the
    components that actually apply to this claim/artifact.
    """
    hay = _tokens(_text(artifact.get("title"), _MAX_TITLE_CHARS)
                  + " " + _text(artifact.get("description"),
                                _MAX_DESCRIPTION_CHARS))
    earned = applicable = 0.0
    token_sets = _dataset_token_sets(dataset)
    if token_sets:
        applicable += 45
        earned += 45 * max(len(hay & s) / len(s) for s in token_sets)
    title_tokens = _tokens(paper_title)
    if title_tokens:
        applicable += 30
        earned += 30 * len(hay & title_tokens) / len(title_tokens)
    method_tokens = _tokens(method)
    if method_tokens and artifact.get("kind") in ("code", "paper"):
        applicable += 15
        earned += 15 * len(hay & method_tokens) / len(method_tokens)
    author_tokens = _author_tokens(authors)
    if author_tokens:
        applicable += 10
        earned += 10 * len(hay & author_tokens) / len(author_tokens)
    if not applicable:
        return 0
    return int(round(100 * earned / applicable))


def _scored(artifact, dataset, paper_title, method, authors=None):
    """Copy of artifact with meta.relevance (percent) + relevance_score."""
    a = _coerce_artifact(artifact) or {
        "kind": "code", "source": "", "title": "", "url": "",
        "description": "", "meta": {}}
    a["meta"]["relevance"] = relevance_percent(a, dataset, paper_title,
                                               method, authors)
    a["meta"]["relevance_score"] = _relevance(a, dataset, paper_title,
                                              method, authors)
    return a


def filter_relevant(artifacts, dataset: str, paper_title: str, method: str,
                    authors=None):
    """Drop generic method-only model/dataset matches, sort, cap per source.

    A model/dataset artifact must overlap the claim dataset (or an
    alias), the paper title, or an author name; matching only the
    method name (e.g. any "Random Forest" model on Hugging Face) is
    noise. Code/paper artifacts are kept but ranked. Kept artifacts
    carry ``meta["relevance"]`` as a 0-100 percent and the raw overlap
    as ``meta["relevance_score"]``. Returns (kept, dropped_count).
    """
    scored, dropped = [], 0
    coerced, malformed = _coerce_artifacts(artifacts)
    dropped += malformed
    for a in coerced:
        raw = _relevance(a, dataset, paper_title, method, authors)
        if a.get("kind") in ("model", "dataset") and raw == 0:
            dropped += 1
            continue
        scored.append(_scored(a, dataset, paper_title, method, authors))
    # Percent first, raw overlap breaks ties; stable, so source order
    # (GitHub before mirrors) breaks remaining ties.
    scored.sort(key=lambda a: (-a["meta"]["relevance"],
                               -a["meta"]["relevance_score"]))
    kept, per_source = [], {}
    for a in scored:
        source = a.get("source", "")
        if per_source.get(source, 0) >= MAX_PER_SOURCE:
            dropped += 1
            continue
        per_source[source] = per_source.get(source, 0) + 1
        kept.append(a)
    return kept, dropped


def _normalised_url(url: str) -> str:
    raw = _text(url, _MAX_URL_CHARS).strip().lower()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw if "://" in raw else "//" + raw)
    except ValueError:
        return raw
    host = parts.netloc.removeprefix("www.")
    path = parts.path.rstrip("/")
    if path.endswith(".git"):
        path = path[:-4]
    return f"{host}{path}"


def _title_tokens(title: str) -> set:
    # No stopword/length filtering here: "iris-datasets" vs "iris-models"
    # must stay distinguishable for similarity purposes.
    return {t for t in re.split(
        r"[^a-z0-9]+", _text(title, _MAX_TITLE_CHARS).lower()) if t}


def _title_similarity(a: str, b: str) -> float:
    ta, tb = _title_tokens(a), _title_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def dedupe_artifacts(artifacts, dataset: str = "", paper_title: str = "",
                     method: str = "", authors=None) -> list:
    """De-duplicate by normalised URL, then title similarity.

    Title-similarity duplicates (token Jaccard >= 0.85) only collapse
    within the same kind — a dataset and a model sharing a name are
    different artifacts. The higher-relevance copy wins (first copy
    wins ties) and keeps the earlier position in the list.
    """
    kept = []
    coerced, _malformed = _coerce_artifacts(artifacts)
    for artifact in coerced:
        candidate = _scored(artifact, dataset, paper_title, method, authors)
        url_key = _normalised_url(candidate.get("url", ""))
        duplicate_of = None
        for idx, existing in enumerate(kept):
            if url_key and url_key == _normalised_url(existing.get("url", "")):
                duplicate_of = idx
                break
            if candidate.get("kind") == existing.get("kind") and \
                    _title_similarity(candidate.get("title", ""),
                                      existing.get("title", "")) \
                    >= TITLE_SIMILARITY_THRESHOLD:
                duplicate_of = idx
                break
        if duplicate_of is None:
            kept.append(candidate)
        elif candidate["meta"]["relevance"] > \
                kept[duplicate_of]["meta"]["relevance"]:
            kept[duplicate_of] = candidate
    return kept


def _github_headers() -> dict:
    headers = {"Accept": "application/vnd.github+json"}
    if settings.github_token:
        headers["Authorization"] = f"Bearer {settings.github_token}"
    return headers


def _github_search(query: str) -> list:
    resp = httpx.get("https://api.github.com/search/repositories",
                     params={"q": query, "per_page": 10},
                     headers=_github_headers(), timeout=15.0)
    resp.raise_for_status()
    return [{"kind": "code", "source": "GitHub",
             "title": _text(r.get("full_name"), _MAX_TITLE_CHARS),
             "url": _text(r.get("html_url"), _MAX_URL_CHARS),
             "description": _text(r.get("description"),
                                  _MAX_DESCRIPTION_CHARS),
             "meta": {"stars": r.get("stargazers_count"),
                      "language": _text(r.get("language"), 50) or None,
                      "clone_url": _text(r.get("clone_url"),
                                         _MAX_URL_CHARS) or None}}
            for r in _payload_items(resp.json(), "items")[:10]]


def _github_code_search(query: str) -> list:
    """GitHub code search; requires auth, so skipped without a token."""
    if not settings.github_token:
        raise RuntimeError("GITHUB_TOKEN not configured")
    resp = httpx.get("https://api.github.com/search/code",
                     params={"q": query, "per_page": 10},
                     headers=_github_headers(), timeout=15.0)
    resp.raise_for_status()
    artifacts = []
    for item in _payload_items(resp.json(), "items")[:10]:
        repository = item.get("repository")
        repo = _text(repository.get("full_name"), _MAX_TITLE_CHARS) \
            if isinstance(repository, dict) else ""
        matches = item.get("text_matches")
        fragments = [_text(m.get("fragment"), 300)
                     for m in matches[:5] if isinstance(m, dict)] \
            if isinstance(matches, list) else []
        artifacts.append({
            "kind": "code", "source": "GitHub",
            "title": repo or _text(item.get("name"), _MAX_TITLE_CHARS),
            "url": _text(item.get("html_url"), _MAX_URL_CHARS),
            "description": " ".join(fragments)[:300]
                           or _text(item.get("path"), 300),
            "meta": {"code_search": True,
                     "path": _text(item.get("path"), 500) or None,
                     "repo": repo}})
    return artifacts


def _search_many(search_fn, queries, notes=None) -> list:
    """Run one source's query variants concurrently, merge in order.

    A failing variant only loses that variant; the source fails only
    when every variant fails (first error re-raised for the note).
    Partial failures are appended to ``notes`` (when given) with
    their status instead of vanishing silently.  No queries is a
    clean empty result, never a search for "".
    """
    queries = list(dict.fromkeys(
        q for q in (queries or [])
        if isinstance(q, str) and q.strip()))
    if not queries:
        return []
    if len(queries) == 1:
        result = search_fn(queries[0])
        return list(result) if isinstance(result, (list, tuple)) else []
    with ThreadPoolExecutor(max_workers=len(queries)) as pool:
        futures = [pool.submit(search_fn, q) for q in queries]
    merged, errors = [], []
    for future in futures:
        try:
            result = future.result()
            if isinstance(result, (list, tuple)):
                merged.extend(result)
            elif result is not None:
                errors.append(ValueError("malformed source result"))
        except Exception as exc:  # per-variant degradation
            errors.append(exc)
    if errors and len(errors) == len(futures):
        raise errors[0]
    if errors and notes is not None:
        notes.append(
            f"partial: {len(errors)} of {len(futures)} query "
            f"variant(s) failed ({type(errors[0]).__name__}); "
            "results from the rest kept.")
    return merged


def _hf_search(kind: str, query: str) -> list:
    headers = {}
    if settings.hf_token:
        headers["Authorization"] = f"Bearer {settings.hf_token}"
    resp = httpx.get(f"https://huggingface.co/api/{kind}",
                     params={"search": query, "limit": 10}, headers=headers,
                     timeout=15.0)
    resp.raise_for_status()
    results = []
    for r in _payload_items(resp.json())[:10]:
        if not isinstance(r.get("id"), str):
            continue
        try:
            # The id becomes a download URL later; never store one
            # that fails validation (traversal / URL syntax).
            repo_id = validate_hf_dataset_id(r["id"][:200])
        except ValueError:
            continue
        results.append({
            "kind": "dataset" if kind == "datasets" else "model",
            "source": "Hugging Face", "title": repo_id,
            "url": f"https://huggingface.co/"
                   f"{'datasets/' if kind == 'datasets' else ''}{repo_id}",
            "description": "", "meta": {"downloads": r.get("downloads")}})
    return results


def _papers_with_code_search(query: str) -> list:
    """Papers With Code public API: papers + linked repositories."""
    resp = httpx.get("https://paperswithcode.com/api/v1/papers/",
                     params={"q": query}, timeout=15.0)
    resp.raise_for_status()
    results = _payload_items(resp.json(), "results")[:3]
    artifacts, repo_failures = [], 0
    for paper in results:
        artifacts.append({
            "kind": "paper", "source": "Papers With Code",
            "title": _text(paper.get("title"), _MAX_TITLE_CHARS),
            "url": _text(paper.get("url_abs") or paper.get("url_pdf"),
                         _MAX_URL_CHARS),
            "description": _text(paper.get("abstract"), 300),
            "meta": {"pwc_id": paper.get("id")
                     if isinstance(paper.get("id"), (int, str)) else None}})
        paper_id = paper.get("id")
        if not isinstance(paper_id, (int, str)) \
                or not str(paper_id).strip():
            continue
        try:
            repos = httpx.get(
                "https://paperswithcode.com/api/v1/papers/"
                f"{paper_id}/repositories/",
                timeout=15.0)
            repos.raise_for_status()
            for repo in _payload_items(repos.json(), "results")[:3]:
                repo_url = _text(repo.get("url"), _MAX_URL_CHARS)
                parts = [p for p in repo_url.rstrip("/").split("/")
                         if p]
                artifacts.append({
                    "kind": "code", "source": "Papers With Code",
                    "title": "/".join(parts[-2:]) if parts else "",
                    "url": repo_url,
                    "description": "Official/community implementation "
                                   "linked from Papers With Code.",
                    "meta": {"stars": repo.get("stars"),
                             "is_official": repo.get("is_official")}})
        except Exception:
            repo_failures += 1
            continue
    if repo_failures:
        # (artifacts, notes) form: hunt_artifacts surfaces the
        # partial failure instead of silently losing linked repos.
        return artifacts, [
            f"partial: repository lookup failed for "
            f"{repo_failures} paper(s); paper candidates kept."]
    return artifacts


def _kaggle_search(query: str) -> list:
    if not (settings.kaggle_username and settings.kaggle_key):
        raise RuntimeError("KAGGLE_USERNAME/KAGGLE_KEY not configured")
    resp = httpx.get("https://www.kaggle.com/api/v1/datasets/list",
                     params={"search": query},
                     auth=(settings.kaggle_username, settings.kaggle_key),
                     timeout=15.0)
    resp.raise_for_status()
    return [{"kind": "dataset", "source": "Kaggle",
             "title": _text(d.get("ref"), _MAX_TITLE_CHARS),
             "url": _text(d.get("url"), _MAX_URL_CHARS),
             "description": _text(d.get("subtitle"), 300),
             "meta": {"size_bytes": d.get("totalBytes")}}
            for d in _payload_items(resp.json())[:5]]


def _uci_search(query: str) -> list:
    resp = httpx.get("https://archive.ics.uci.edu/api/datasets",
                     params={"search": query}, timeout=15.0)
    resp.raise_for_status()
    data = _payload_items(resp.json(), "data")[:5]
    artifacts = []
    for d in data:
        uci_id = d.get("id")
        artifacts.append({
            "kind": "dataset", "source": "UCI",
            "title": _text(d.get("name"), _MAX_TITLE_CHARS),
            "url": (f"https://archive.ics.uci.edu/dataset/{uci_id}"
                    if isinstance(uci_id, (int, str))
                    and str(uci_id).strip() else ""),
            "description": _text(d.get("abstract"), 300),
            "meta": {"uci_id": uci_id
                     if isinstance(uci_id, (int, str)) else None,
                     "num_instances": d.get("numInstances")}})
    return artifacts


def _queries(paper_title: str, claim, authors=None) -> dict:
    """Claim-aware query variants per source.

    All inputs are coerced/truncated (a malformed claim must not
    crash the hunt), and when nothing usable remains every query is
    empty -- callers skip those sources rather than searching for "".
    """
    title = _text(paper_title, _MAX_QUERY_CHARS).strip()
    quoted_title = f'"{title}"' if len(_tokens(title)) >= 2 else title
    aliases = dataset_aliases(getattr(claim, "dataset", ""))
    canonical = aliases[0] if aliases else ""
    # Shortest alias (e.g. WDBC) is the most distinctive code-search term.
    short_alias = min(aliases, key=len) if aliases else ""
    method = _text(getattr(claim, "method", ""), 200).strip()
    author_names = []
    if isinstance(authors, str) and authors.strip():
        author_names = [authors[:200].strip()]
    elif isinstance(authors, (list, tuple)):
        author_names = [_text(a, 200).strip() for a in list(authors)[:10]
                        if _text(a, 200).strip()]
    github = [quoted_title,
              " ".join(x for x in [method, canonical] if x),
              " ".join(x for x in [method, short_alias] if x)
              if short_alias and short_alias != canonical else "",
              " ".join(x for x in [author_names[0], canonical] if x)
              if author_names else ""]
    return {
        "github": [q[:_MAX_QUERY_CHARS]
                   for q in dict.fromkeys(github) if q.strip()],
        "github_code": (" ".join(
            x for x in [short_alias or canonical, method] if x)
            or title)[:_MAX_QUERY_CHARS],
        "pwc": (quoted_title or canonical)[:_MAX_QUERY_CHARS],
        "dataset": (canonical or title)[:_MAX_QUERY_CHARS],
        # Never hunt models by method name alone: that returns every
        # generic "Random Forest" model. Anchor on the dataset, else
        # title keywords.
        "model": ((" ".join(x for x in [canonical, method] if x)
                   if canonical
                   else " ".join(sorted(_tokens(title))[:6]) or title)
                  )[:_MAX_QUERY_CHARS],
    }


def hunt_artifacts(paper_title: str, claim, authors=None) -> tuple:
    """Return (artifacts, notes). ``authors`` is optional (str or list).

    Never raises on malformed source payloads or a malformed claim:
    candidates are coerced/truncated, malformed entries are dropped
    with a status note, partial source failures keep their surviving
    results, and dedupe/filter failures degrade to the coerced list.
    Sources with no usable query are skipped, not searched for "".
    """
    artifacts, notes = [], []
    queries = _queries(paper_title, claim, authors)
    dataset = _text(getattr(claim, "dataset", ""), 200)
    method = _text(getattr(claim, "method", ""), 200)
    title = _text(paper_title, _MAX_QUERY_CHARS)

    def _github():
        partial = []
        found = _search_many(_github_search, queries["github"],
                             notes=partial)
        if queries["github_code"]:
            try:
                code_found = _github_code_search(queries["github_code"])
                if isinstance(code_found, (list, tuple)):
                    found = found + list(code_found)
            except RuntimeError:
                pass  # no token: noted once below, as before
            except Exception as exc:
                partial.append(
                    f"partial: code search failed "
                    f"({type(exc).__name__}); repository results kept.")
        return found, partial

    # (label, query-is-usable, fn); fn returns a list of candidates
    # or an (candidates, partial-notes) tuple.
    sources = [
        ("GitHub", bool(queries["github"]), _github),
        ("Papers With Code", bool(queries["pwc"]),
         lambda: _papers_with_code_search(queries["pwc"])),
        ("Hugging Face datasets", bool(queries["dataset"]),
         lambda: _hf_search("datasets", queries["dataset"])),
        ("Hugging Face models", bool(queries["model"]),
         lambda: _hf_search("models", queries["model"])),
        ("Kaggle", bool(queries["dataset"]),
         lambda: _kaggle_search(queries["dataset"])),
        ("UCI", bool(queries["dataset"]),
         lambda: _uci_search(queries["dataset"])),
    ]
    # Sources are independent network calls: run them concurrently, but
    # collect results in the original source order so notes/de-duplication
    # priority (GitHub before mirrors) are unchanged.
    def _run(item):
        label, usable, fn = item
        if not usable:
            return label, None, "no-query"
        try:
            return label, fn(), None
        except Exception as exc:  # per-source degradation, as before
            return label, None, exc
    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        results = list(pool.map(_run, sources))
    for label, found, exc in results:
        if exc == "no-query":
            notes.append(f"{label}: skipped (no usable query).")
        elif exc is None:
            partial = []
            if isinstance(found, tuple) and len(found) == 2:
                found, partial = found
            coerced, malformed = _coerce_artifacts(found)
            artifacts.extend(coerced)
            status = f"{label}: {len(coerced)} candidate(s)"
            if malformed:
                status += f" ({malformed} malformed dropped)"
            notes.append(status + ".")
            for note in partial or []:
                notes.append(f"{label}: {note}")
        elif isinstance(exc, RuntimeError):
            notes.append(f"{label}: skipped "
                         f"({safe_error_text(exc, limit=200)}).")
        else:
            notes.append(f"{label}: unavailable ({type(exc).__name__}); skipped.")
    if not settings.github_token:
        notes.append("GitHub code search: skipped "
                     "(GITHUB_TOKEN not configured).")
    try:
        unique = dedupe_artifacts(artifacts, dataset, title,
                                  method, authors)
    except Exception as exc:  # dedupe must never sink the hunt
        notes.append(f"De-duplication failed ({type(exc).__name__}); "
                     "candidates kept as found.")
        unique = artifacts
    if len(unique) < len(artifacts):
        notes.append(f"De-duplicated {len(artifacts) - len(unique)} "
                     "candidate(s) across sources (URL / title similarity).")
    try:
        unique, dropped = filter_relevant(unique, dataset, title,
                                          method, authors)
    except Exception as exc:  # filter must never sink the hunt
        notes.append(f"Relevance filtering failed "
                     f"({type(exc).__name__}); candidates kept "
                     "unfiltered.")
        dropped = 0
    if dropped:
        notes.append(f"Filtered {dropped} low-relevance candidate(s) "
                     "(method-only matches / per-source cap).")
    if not any(a.get("kind") == "code" for a in unique):
        notes.append("No author code found: reimplementation path will be used, "
                     "with every assumption logged.")
    return unique, notes
