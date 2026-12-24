"""Credential redaction for repo/dataset URLs and free text.

URLs supplied for a run (or found by artifact hunting / import) are
persisted in run config and artifact rows and serialised back through
the API, reports and exports.  Embedded credentials must never make
that round trip: userinfo is stripped and sensitive query parameters
(tokens, signatures, API keys, session ids, OAuth codes, ...) are
removed, as is the fragment (which can carry an OAuth token).
Non-sensitive query parameters and the path are preserved so the URL
stays recognisable -- and, for a public repo/dataset, still usable.

Free text (logs, exception messages, assumptions) gets the same URL
treatment plus scp-like ``user@host:path`` user stripping, ``Bearer``
token and ``key=value`` secret masking, and filesystem-path stripping
(``strip_paths`` / ``safe_error_text``) so an exception echoing
``/home/<user>/...`` or ``C:\\Users\\...`` does not leak the layout.

Trade-off, deliberately: a private repo/dataset that *only* works
with credentials embedded in its URL will no longer authenticate once
stored.  That is the safe default; credentials belong in server-side
configuration (e.g. HF_TOKEN), not in a database row echoed by the API.
"""
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

# Query-parameter / dict-key name segments that mark a value as a
# credential.  Matching is per segment (split on [-_] and camelCase
# humps) so "access_token", "accessToken" and "x-amz-signature" match
# while "author" (contains "auth" only as a substring) does not.
_SENSITIVE_SEGMENTS = {
    "token", "secret", "password", "passwd", "pwd", "passphrase",
    "credential", "credentials", "signature", "sig", "auth",
    "authorization", "apikey", "key", "session", "cookie", "private",
    "access", "bearer", "jwt", "csrf", "xsrf", "otp", "sessionid",
}
# Whole-name matches: names whose segments alone would over- or
# under-match.  "code" is exact-only (OAuth authorization code) so
# "error_code"/"status_code" survive; "pass" is exact-only so a
# "pass_rate" metric survives.
_SENSITIVE_EXACT = {
    "api_key", "apikey", "access_token", "refresh_token", "id_token",
    "client_secret", "x-amz-signature", "x-amz-credential",
    "x-amz-security-token", "x-goog-signature", "x-goog-credential",
    "awsaccesskeyid", "googleaccessid", "sig", "signature",
    "sessionid", "session_id", "code", "bearer", "pass",
    "accesstoken", "refreshtoken", "idtoken", "clientsecret",
    "privatekey", "secretkey", "accesskey", "authtoken",
    "authorization", "cookie", "set-cookie",
}
# Boolean presence flags ("api_key_set": true) report *that* a secret
# exists, never its value; redacting them would break status payloads.
_PRESENCE_SUFFIXES = ("_set", "_present", "_configured", "_required")

# scp-like SSH syntax: [user@]host:path -- "git" is a fixed public
# username, not a credential, and stripping it would break clones.
_SCP_LIKE = re.compile(r"^([^@/:]+)@([^/:]+):(.+)$")
# scp-like token embedded in free text.  Requires a path-ish tail
# (contains "/" or ends ".git") so "user@host: note" prose survives.
_SCP_IN_TEXT = re.compile(
    r"(?<![\w.\-])([A-Za-z0-9._\-]+)@([A-Za-z0-9.\-]+):"
    r"([^\s'\"<>\]\)]*[/.][^\s'\"<>\]\)]*)")
_URL_IN_TEXT = re.compile(r"(?:https?|ssh|git)://[^\s'\"<>\]\)]+")
_BEARER_IN_TEXT = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._\-+/=]{8,}")
_SECRET_KV_IN_TEXT = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|id[_-]?token|"
    r"client[_-]?secret|password|passwd|secret|token|authorization|"
    r"session[_-]?id|cookie)\b(\s*[:=]\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;'\"]+)")
_URL_KEYS = {"url", "repo_url", "dataset_url", "clone_url", "source_url",
             "source"}
_MAX_REDACT_DEPTH = 50
REDACTED = "[redacted]"


def _name_segments(name: str) -> list:
    # Split camelCase humps first ("accessToken" -> "access Token"),
    # then [-_] separators.
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name or "")
    return [s for s in re.split(r"[-_\s]", spaced.lower()) if s]


def _is_sensitive_param(name: str) -> bool:
    lowered = (name or "").strip().lower()
    if lowered in _SENSITIVE_EXACT:
        return True
    if lowered.endswith(_PRESENCE_SUFFIXES):
        return False
    segments = _name_segments(name or "")
    return any(segment in _SENSITIVE_SEGMENTS for segment in segments)


def _is_credential_key(name) -> bool:
    if not isinstance(name, str):
        return False
    lowered = name.strip().lower()
    if lowered.endswith(_PRESENCE_SUFFIXES):
        return False
    return _is_sensitive_param(name)


def redact_url(value):
    """Return *value* with URL credentials removed (non-URLs unchanged)."""
    if not isinstance(value, str) or not value.strip():
        return value
    url = value.strip()
    scp = _SCP_LIKE.match(url)
    if scp and "://" not in url:
        user, host, path = scp.groups()
        return url if user == "git" else f"{host}:{path}"
    try:
        parts = urlsplit(url)
        # Accessing .port validates it; a malformed port means this is
        # not a URL we can safely rebuild -- fall through to regex.
        port = parts.port
    except ValueError:
        return re.sub(r"://[^/@\s]+@", "://", url)
    if not parts.scheme or not parts.netloc:
        return value  # local path or bare string: nothing to strip
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = host + (f":{port}" if port is not None else "")
    query = urlencode([
        (name, val) for name, val in parse_qsl(parts.query,
                                                keep_blank_values=True)
        if not _is_sensitive_param(name)])
    return urlunsplit((parts.scheme, netloc, parts.path, query, ""))


def redact_url_text(text):
    """Redact credentials embedded in free text (logs, assumptions).

    Covers scheme URLs, scp-like ``user@host:path`` tokens, ``Bearer``
    tokens, and ``secret_key=value`` style pairs.
    """
    if not isinstance(text, str) or not text:
        return text

    def _replace_url(match):
        raw = match.group(0)
        trailing = ""
        while raw and raw[-1] in ".,;":
            trailing = raw[-1] + trailing
            raw = raw[:-1]
        return redact_url(raw) + trailing

    def _replace_scp(match):
        user, host, path = match.groups()
        if user == "git":
            return match.group(0)
        return f"{host}:{path}"

    out = _URL_IN_TEXT.sub(_replace_url, text)
    out = _SCP_IN_TEXT.sub(_replace_scp, out)
    out = _BEARER_IN_TEXT.sub(r"\1 " + REDACTED, out)
    out = _SECRET_KV_IN_TEXT.sub(
        lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", out)
    return out


# Absolute filesystem paths in exception/log text.  Only the basename
# survives (enough to recognise the file, not the operator's layout).
_WINDOWS_PATH = re.compile(
    r"(?<![\w])[A-Za-z]:\\(?:[^\\\s'\"]+\\)*[^\\\s'\"]*")
_UNIX_PATH = re.compile(
    r"(?<![\w:/.\-])/(?:[\w.\-]+/)+[\w.\-]*")
_HOME_PATH = re.compile(r"(?<![\w])~/(?:[\w.\-]+/)*[\w.\-]*")


def strip_paths(text):
    """Replace absolute filesystem paths in *text* with basenames."""
    if not isinstance(text, str) or not text:
        return text

    def _basename(match):
        raw = match.group(0).rstrip("/\\")
        base = re.split(r"[/\\]", raw)[-1]
        return base or "[path]"

    out = _WINDOWS_PATH.sub(_basename, text)
    out = _HOME_PATH.sub(_basename, out)
    out = _UNIX_PATH.sub(_basename, out)
    return out


def safe_error_text(text, limit: int = 500) -> str:
    """Exception text safe to surface: credentials redacted, absolute
    paths stripped to basenames, length capped."""
    out = strip_paths(redact_url_text(str(text or "")))
    out = " ".join(out.split())
    if len(out) > limit:
        out = out[:limit].rstrip() + "…"
    return out


def redact_obj(value, _depth: int = 0):
    """Deep-copy *value* redacting credential keys and URLs in strings.

    A dict value under a credential-named key (``api_key``, ``token``,
    ``session_id``, ``authorization``, ...) is replaced wholesale --
    recursively, at any depth -- unless it is a boolean/None presence
    flag.  URL-named keys and URLs embedded in any string are
    URL-redacted.  Nesting beyond a depth cap is truncated rather
    than recursing into a RecursionError (or a reference cycle).
    """
    if _depth > _MAX_REDACT_DEPTH:
        return "[truncated]"
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if _is_credential_key(key) and not isinstance(
                    item, (bool, type(None))):
                # Masked wholesale, containers included -- a nested
                # {"api_key": {"value": ...}} must not slip through.
                # The one exception is a pure flag mapping such as
                # {"auth": {"required": true}}, which carries no
                # secret and whose shape callers may rely on.
                if isinstance(item, dict) and item and all(
                        isinstance(v, (bool, type(None)))
                        for v in item.values()):
                    out[key] = redact_obj(item, _depth + 1)
                else:
                    out[key] = REDACTED
            elif key in _URL_KEYS and isinstance(item, str):
                out[key] = redact_url(item)
            else:
                out[key] = redact_obj(item, _depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [redact_obj(item, _depth + 1) for item in value]
    if isinstance(value, str):
        return redact_url_text(value)
    return value
