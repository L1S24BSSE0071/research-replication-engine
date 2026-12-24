"""OpenAI-compatible LLM client shared by extraction and code generation.

AI is the worker, never the judge: the LLM reads papers and writes code;
verdicts come only from executed experiments. Every caller must have a
non-LLM fallback so the engine works with zero API keys.

The provider response is untrusted input (a misconfigured or hostile
endpoint must not be able to OOM the worker or smuggle HTML error
pages into the claim/code parsers): the body is streamed under a size
cap, a declared non-JSON content type is refused, and the
choices/message/content shape is validated before anything is
returned.
"""
import json
import re

import httpx

from ..config import settings
from .redaction import safe_error_text

# A chat completion carrying generated code / extracted claims is far
# below this; anything larger is a broken or hostile endpoint.
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_CONTENT_CHARS = 1_000_000
_JSON_MEDIA_TYPES = {"application/json", "text/json"}


class LLMInfraError(RuntimeError):
    """The LLM provider/config/transport failed -- not the paper.

    Raised for HTTP errors (e.g. 404 for a retired model, 401/403
    auth, 429 rate limit), timeouts, connection failures, and
    malformed / non-JSON / oversized provider responses. Callers
    must not turn this into a verdict about the claim: extraction
    falls back to heuristics, code generation falls back to the
    template where one can generate, and a run that can do neither
    ends ``failed`` with no verdict (see pipeline.py). It subclasses
    RuntimeError so existing broad fallbacks keep working.
    """

    def __init__(self, message, *, status_code=None, model=None):
        super().__init__(message)
        self.status_code = status_code
        self.model = model


def _model_label() -> str:
    # Operator-configured, echoed in run notes/logs: keep it short
    # and single-line whatever ended up in LLM_MODEL.
    model = "".join(ch for ch in str(settings.llm_model or "")
                    if ch.isprintable()).strip()[:128]
    return model or "(unset)"


def _status_hint(status: int) -> str:
    if status == 404:
        return ("the model may be retired or unavailable at this "
                "endpoint (e.g. gemini-2.0-flash is retired; use "
                "gemini-2.5-flash) -- update LLM_MODEL to a current "
                "model and check LLM_BASE_URL")
    if status in (401, 403):
        return ("authentication/authorization failed -- check "
                "LLM_API_KEY (valid, unexpired, permitted for this "
                "model) and LLM_BASE_URL")
    if status == 429:
        return ("rate limit or quota exceeded -- retry later, or "
                "check the provider quota/billing for LLM_API_KEY")
    if status in (408, 504):
        return "the provider timed out -- retry later"
    if status >= 500:
        return "the provider returned a server error -- retry later"
    if status == 400:
        return ("the provider rejected the request -- check LLM_MODEL "
                "is a valid chat model at LLM_BASE_URL")
    return "check LLM_MODEL, LLM_BASE_URL and LLM_API_KEY"


def _http_status_error(exc: httpx.HTTPStatusError) -> LLMInfraError:
    status = None
    try:
        status = int(exc.response.status_code)
    except (AttributeError, TypeError, ValueError):
        pass
    model = _model_label()
    if status is None:
        message = (f"LLM request failed for model {model!r}: "
                   "check LLM_MODEL, LLM_BASE_URL and LLM_API_KEY.")
    else:
        # Deliberately no response body / request URL: bodies can be
        # huge HTML error pages and URLs can carry credentials.
        message = (f"LLM request failed (HTTP {status}) for model "
                   f"{model!r}: {_status_hint(status)}.")
    return LLMInfraError(message, status_code=status, model=model)


def _transport_error(exc: Exception) -> LLMInfraError:
    model = _model_label()
    if isinstance(exc, httpx.TimeoutException):
        detail = ("timed out -- retry later, or check the provider / "
                  "network; a slower model may need a longer timeout")
    elif isinstance(exc, httpx.ConnectError):
        detail = ("could not connect -- check LLM_BASE_URL and that "
                  "the provider (or local server, e.g. Ollama) is "
                  "reachable")
    elif isinstance(exc, httpx.InvalidURL):
        detail = "LLM_BASE_URL is not a valid URL -- fix it in .env"
    else:
        detail = (f"transport/protocol error "
                  f"({type(exc).__name__}) -- check LLM_BASE_URL and "
                  "retry later")
    return LLMInfraError(
        f"LLM request failed for model {model!r}: {detail}.",
        model=model)


def llm_available() -> bool:
    return bool(settings.llm_api_key)


def _check_content_type(headers) -> None:
    declared = ""
    try:
        declared = headers.get("content-type", "") or ""
    except AttributeError:
        declared = ""
    media_type = declared.split(";")[0].strip().lower()
    # A missing header is tolerated (some local OpenAI-compatible
    # servers omit it; the JSON parse below still gates the body),
    # but a declared non-JSON type -- an HTML login/error page, say --
    # is refused outright.
    if media_type and media_type not in _JSON_MEDIA_TYPES \
            and not media_type.endswith("+json"):
        raise LLMInfraError(
            f"LLM endpoint returned non-JSON content type "
            f"{media_type!r} for model {_model_label()!r}; refusing "
            "to parse it -- check LLM_BASE_URL points at an "
            "OpenAI-compatible API.",
            model=_model_label())


def _extract_content(payload) -> str:
    try:
        choices = payload["choices"]
        content = choices[0]["message"]["content"]
    except (TypeError, KeyError, IndexError) as exc:
        raise LLMInfraError(
            "LLM endpoint returned a malformed chat completion "
            f"(missing choices[0].message.content) for model "
            f"{_model_label()!r} -- check LLM_BASE_URL / LLM_MODEL.",
            model=_model_label()) from exc
    if not isinstance(content, str):
        raise LLMInfraError(
            "LLM endpoint returned non-text message content for "
            f"model {_model_label()!r}.",
            model=_model_label())
    if len(content) > MAX_CONTENT_CHARS:
        raise LLMInfraError(
            f"LLM response content exceeds {MAX_CONTENT_CHARS} "
            f"characters for model {_model_label()!r}; refusing it.",
            model=_model_label())
    return content


def chat(prompt: str, system: str = "", timeout: float = 90.0) -> str:
    """One chat completion.

    Every provider/config/transport/protocol failure raises
    LLMInfraError (never a raw httpx error), so callers can tell
    "the LLM infrastructure failed" apart from a finding about the
    paper and must not issue a verdict for it.
    """
    if not llm_available():
        raise LLMInfraError(
            "LLM_API_KEY is not configured; set it (with LLM_BASE_URL "
            "/ LLM_MODEL) or run without an LLM (heuristic extraction "
            "+ template reimplementation).",
            model=_model_label())
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    chunks, total = [], 0
    try:
        with httpx.stream(
                "POST",
                f"{settings.llm_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                json={"model": settings.llm_model, "messages": messages,
                      "temperature": 0},
                timeout=timeout) as resp:
            resp.raise_for_status()
            _check_content_type(resp.headers)
            for chunk in resp.iter_bytes(64 * 1024):
                total += len(chunk)
                if total > MAX_RESPONSE_BYTES:
                    raise LLMInfraError(
                        f"LLM response exceeds "
                        f"{MAX_RESPONSE_BYTES // (1024 * 1024)} MB for "
                        f"model {_model_label()!r}; refusing it.",
                        model=_model_label())
                chunks.append(chunk)
    except httpx.HTTPStatusError as exc:
        raise _http_status_error(exc) from exc
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        # Timeout / connect / network / protocol / decoding errors.
        # LLMInfraError raised above is not an httpx error and
        # passes through untouched.
        raise _transport_error(exc) from exc
    try:
        payload = json.loads(b"".join(chunks).decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise LLMInfraError(
            "LLM endpoint returned invalid JSON for model "
            f"{_model_label()!r}: {safe_error_text(exc, limit=200)}",
            model=_model_label()) from exc
    return _extract_content(payload)


_FENCE_OPEN = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})[ \t]*[\w.+-]*[ \t]*$")


def strip_code_fences(text: str) -> str:
    """Return the first fenced block's body, or the text unchanged.

    Handles leading prose before the fence, language tags (any, not
    just python/json), ``~~~`` fences, longer backtick runs, CRLF,
    indented fences, and a missing closing fence (body runs to end
    of text).  Unfenced text is returned stripped but otherwise
    untouched -- stray backticks inside code/JSON are never eaten.
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    idx = 0
    while idx < len(lines):
        opening = _FENCE_OPEN.match(lines[idx])
        if not opening:
            idx += 1
            continue
        marker = opening.group(1)
        # Closing fence: same character, at least as long, no info
        # string (per CommonMark a closing fence carries no language).
        closing = re.compile(
            r"^[ \t]{0,3}" + re.escape(marker[0])
            + "{" + str(len(marker)) + r",}[ \t]*$")
        body = []
        end = idx + 1
        while end < len(lines) and not closing.match(lines[end]):
            body.append(lines[end])
            end += 1
        stripped = "\n".join(body).strip()
        if stripped:
            return stripped
        # Empty block: resume scanning after its closing fence so
        # the closer is not mistaken for a new opening fence.
        idx = end + 1
    return text.strip()
