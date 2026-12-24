import hmac
import math
from contextlib import asynccontextmanager
from urllib.parse import urlparse

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import __version__
from .config import settings
from .database import init_db, recover_interrupted_runs
from .routers import papers, runs
from .services import jobqueue, llm as llm_svc
from .services.ingestion import ocr_available
from .services.runner import docker_available


@asynccontextmanager
async def lifespan(_app):
    init_db()
    # Runs queued/running in a previous process will never be picked
    # up by this process's in-process queue; fail them with a note
    # instead of leaving them stuck (and blocking retries) forever.
    recover_interrupted_runs()
    yield


app = FastAPI(
    title="Research Replication Engine",
    version=__version__,
    lifespan=lifespan,
    description="Submit a computational paper; get an evidence-backed verdict "
                "on whether its claimed result actually reproduces. AI reads, "
                "searches and codes — execution and statistics decide.")


def _max_body_bytes() -> int:
    """Request-body cap: 30 MB floor, scaled with the upload cap.

    The upload/import endpoints accept files up to
    RRE_MAX_UPLOAD_MB (25 MB by default) plus multipart overhead, so
    the body cap must sit above that; when an operator raises the
    upload cap the body cap follows instead of silently breaking
    uploads.  Everything else (JSON bodies) is far below either.
    """
    upload_cap = int(float(settings.max_upload_mb) * 1024 * 1024)
    return max(30 * 1024 * 1024, upload_cap + 5 * 1024 * 1024)


class BodySizeLimitMiddleware:
    """Pure-ASGI request-body size cap (413 when exceeded).

    A declared Content-Length over the cap is refused before any
    body is read; chunked/undeclared bodies are counted as they
    arrive and refused the moment they pass the cap, so no endpoint
    (JSON, upload, or import) can be made to buffer an unbounded
    request.  Bodies within the cap are buffered (at most the cap)
    and replayed to the application unchanged.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or scope.get("method") not in (
                "POST", "PUT", "PATCH", "DELETE"):
            await self.app(scope, receive, send)
            return
        cap = _max_body_bytes()
        headers = {name.decode("latin-1").lower():
                   value.decode("latin-1")
                   for name, value in scope.get("headers", [])}
        declared = headers.get("content-length")
        if declared is not None:
            try:
                if int(declared) > cap:
                    await self._reject(send, cap)
                    return
            except ValueError:
                pass  # malformed header: the streaming count decides
        chunks, total, disconnected = [], 0, False
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                disconnected = True
                break
            if message["type"] != "http.request":
                continue
            chunk = message.get("body", b"")
            total += len(chunk)
            if total > cap:
                await self._reject(send, cap)
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        replayed = False

        async def replay():
            nonlocal replayed
            if not replayed:
                replayed = True
                if disconnected:
                    return {"type": "http.disconnect"}
                return {"type": "http.request",
                        "body": b"".join(chunks), "more_body": False}
            return {"type": "http.disconnect"}

        await self.app(scope, replay, send)

    @staticmethod
    async def _reject(send, cap):
        body = (b'{"detail": "Request body exceeds the maximum size '
                b'of ' + f"{cap // (1024 * 1024)}".encode()
                + b' MB."}')
        await send({
            "type": "http.response.start", "status": 413,
            "headers": [(b"content-type", b"application/json"),
                        (b"content-length",
                         str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


# Added before CORS/auth so execution order is auth -> CORS -> body
# cap -> routes: unauthenticated/CSRF-refused requests are rejected
# before their bodies are read, and 413s still carry CORS headers.
app.add_middleware(BodySizeLimitMiddleware)

# CORS is an allow-list, not "*": by default only the local frontend
# (Vite dev server / docker-compose, http://localhost:5173) may call
# the API from a browser. Override with RRE_CORS_ORIGINS (comma list).
# X-Total-Count is exposed so the frontend can read pagination totals.
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                   allow_methods=["*"], allow_headers=["*"],
                   expose_headers=["X-Total-Count"])


_MUTATING_METHODS = ("POST", "PATCH", "PUT", "DELETE")
_PUBLIC_GET_PATHS = ("/", "/health")


def _valid_api_key(request: Request) -> bool:
    """Constant-time X-API-Key check against RRE_API_KEY."""
    if not settings.api_key:
        return False
    presented = request.headers.get("x-api-key") or ""
    return hmac.compare_digest(
        presented.encode("utf-8", "replace"),
        str(settings.api_key).encode("utf-8", "replace"))


@app.middleware("http")
async def api_key_auth(request: Request, call_next):
    """API-key auth + CSRF guard.

    Auth: when RRE_API_KEY is set, every endpoint except GET / and
    GET /health requires a matching X-API-Key (reads included -- run
    logs, reports and exports are not public just because they are
    GETs).  OPTIONS is exempt so CORS preflight, which carries no
    credentials or data, still reaches the CORS middleware.

    CSRF: mutating requests must carry an X-Requested-With header
    (any value) or a valid API key.  A cross-site "simple" form/fetch
    POST cannot set custom headers without a CORS preflight the
    allow-list will refuse, so drive-by requests from other origins
    are blocked even when no API key is configured.
    """
    if request.method == "OPTIONS":
        return await call_next(request)
    valid_key = _valid_api_key(request)
    if settings.api_key and not valid_key and not (
            request.method == "GET"
            and request.url.path in _PUBLIC_GET_PATHS):
        return JSONResponse(status_code=401,
                            content={"detail": "Missing or invalid X-API-Key"})
    if request.method in _MUTATING_METHODS and not valid_key and not (
            request.headers.get("x-requested-with") or "").strip():
        return JSONResponse(
            status_code=403,
            content={"detail": "Mutating requests require an "
                               "X-Requested-With header (or a valid "
                               "X-API-Key)."})
    return await call_next(request)


def _json_safe(value):
    """Make validation-error details JSON-serialisable: a rejected
    NaN/Infinity input is echoed in the error detail, and strict JSON
    encoding would turn the 422 into a 500."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_request: Request,
                                   exc: RequestValidationError):
    return JSONResponse(status_code=422,
                        content={"detail": jsonable_encoder(_json_safe(exc.errors()))})


app.include_router(papers.router)
app.include_router(runs.router)


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__,
            "capabilities": {
                "docker": docker_available(),
                "ocr": ocr_available(),
                "llm": llm_svc.llm_available(),
                "queue": jobqueue.queue_backend(),
                "auth_required": bool(settings.api_key),
            }}


@app.get("/settings/status")
def settings_status():
    """Configured providers + execution defaults, secrets masked.

    Only booleans report whether a key/token is set; no secret value
    (or credential-bearing URL) ever leaves this endpoint. The LLM
    provider is reported as host + model only.
    """
    host = urlparse(settings.llm_base_url or "").hostname
    return {
        "version": __version__,
        "llm": {
            "configured": llm_svc.llm_available(),
            "provider_host": host,
            "model": settings.llm_model,
            "api_key_set": bool(settings.llm_api_key),
        },
        "providers": {
            "github_token_set": bool(settings.github_token),
            "kaggle_username_set": bool(settings.kaggle_username),
            "kaggle_key_set": bool(settings.kaggle_key),
            "kaggle_configured": bool(settings.kaggle_username
                                      and settings.kaggle_key),
            "hf_token_set": bool(settings.hf_token),
        },
        "capabilities": {
            "docker": docker_available(),
            "ocr": ocr_available(),
            "llm": llm_svc.llm_available(),
            "queue": jobqueue.queue_backend(),
            "auth_required": bool(settings.api_key),
        },
        "auth": {"api_key_set": bool(settings.api_key)},
        "execution": {
            "timeout_seconds": settings.run_timeout_seconds,
            "max_parallel_seeds": settings.max_parallel_seeds,
            "use_docker": bool(settings.use_docker),
            "allow_network": bool(settings.allow_network_default),
            "queue_workers": settings.queue_workers,
        },
    }


@app.get("/")
def root():
    return {"name": "Research Replication Engine", "version": __version__,
            "docs": "/docs",
            "workflow": "POST /papers -> extract-claims -> PATCH /claims/{id} "
                        "-> hunt-artifacts -> POST /runs -> GET /reports/{id}"}
