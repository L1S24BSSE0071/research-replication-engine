import math
import os
from dataclasses import dataclass, field


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _clamp_int(value, default, minimum, maximum):
    """Coerce *value* to an int in [minimum, maximum].

    Invalid values (non-numeric strings, bools, NaN/Inf, None) fall
    back to *default* instead of crashing import/startup; finite
    out-of-range values are clamped.
    """
    try:
        if isinstance(value, bool) or value is None:
            raise ValueError
        number = float(value)
        if not math.isfinite(number):
            raise ValueError
        return max(minimum, min(int(number), maximum))
    except (TypeError, ValueError, OverflowError):
        return default


def _clamp_float(value, default, minimum, maximum):
    try:
        if isinstance(value, bool) or value is None:
            raise ValueError
        number = float(value)
        if not math.isfinite(number):
            raise ValueError
        return max(minimum, min(number, maximum))
    except (TypeError, ValueError, OverflowError):
        return default


def _env_int(name, default, minimum, maximum):
    raw = os.getenv(name)
    if raw is None:
        return default
    return _clamp_int(raw.strip(), default, minimum, maximum)


def _env_float(name, default, minimum, maximum):
    raw = os.getenv(name)
    if raw is None:
        return default
    return _clamp_float(raw.strip(), default, minimum, maximum)


# Browser origins allowed by CORS when RRE_CORS_ORIGINS is unset: the
# Vite dev server / docker-compose frontend on localhost only (never
# "*" by default). Set RRE_CORS_ORIGINS to a comma-separated list to
# serve the frontend from elsewhere.
DEFAULT_CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]


def _env_list(name: str, default):
    raw = os.getenv(name)
    if raw is None:
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass
class Settings:
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./rre.db")
    # LLM (OpenAI-compatible). Empty key => heuristic/template paths.
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    # Artifact hunting credentials (all optional, graceful degradation).
    github_token: str = os.getenv("GITHUB_TOKEN", "")
    kaggle_username: str = os.getenv("KAGGLE_USERNAME", "")
    kaggle_key: str = os.getenv("KAGGLE_KEY", "")
    hf_token: str = os.getenv("HF_TOKEN", "")
    # Execution. Every numeric setting is clamped with an invalid-env
    # fallback: a typo in .env must never crash startup or queue
    # unbounded work.
    run_timeout_seconds: int = _env_int("RUN_TIMEOUT_SECONDS", 300, 1, 3600)
    workspace_dir: str = os.getenv("RRE_WORKSPACE", "./workspaces")
    use_docker: bool = _env_bool("RRE_USE_DOCKER", False)
    # Experiment image build budget, deliberately separate from the
    # per-seed timeout: a heavy dataset scales the seed timeout to
    # 1200s+, and inheriting that for `docker build` left a hung
    # build burning 20 minutes before failing (live NSL-KDD run).
    docker_build_timeout_seconds: int = _env_int(
        "RRE_DOCKER_BUILD_TIMEOUT_SECONDS", 900, 30, 3600)
    # Optional prebuilt image whose installed packages the experiment
    # deps image layers on (e.g. the backend image itself, which
    # already carries the pinned scikit-learn/numpy/pandas, so the
    # deps build becomes a no-download pip check).  Used only when
    # the image already exists on the daemon; otherwise the runner
    # falls back to python:3.12-slim.  Compose sets this to the
    # backend image; unset it to keep experiment containers free of
    # backend code.
    experiment_base_image: str = os.getenv(
        "RRE_EXPERIMENT_BASE_IMAGE", "")
    allow_network_default: bool = _env_bool("RRE_ALLOW_NETWORK", False)
    max_dataset_mb: int = _env_int("RRE_MAX_DATASET_MB", 200, 1, 100000)
    max_repo_mb: int = _env_int("RRE_MAX_REPO_MB", 500, 1, 100000)
    memory_limit_mb: int = _env_int("RRE_MEMORY_LIMIT_MB", 2048, 64, 1048576)
    cpu_seconds_limit: int = _env_int("RRE_CPU_SECONDS_LIMIT", 600, 1, 86400)
    # Seeds run concurrently (bounded; each seed is its own subprocess /
    # container with its own working directory).
    max_parallel_seeds: int = _env_int("RRE_MAX_PARALLEL_SEEDS", 3, 1, 16)
    # Async queue: in-process thread pool by default; REDIS_URL enables the
    # Redis-backed queue when the `redis` package is installed.
    redis_url: str = os.getenv("REDIS_URL", "")
    queue_workers: int = _env_int("RRE_QUEUE_WORKERS", 2, 1, 16)
    # Hard cap on queued+running jobs; submit() raises QueueFull past
    # this so one client cannot pile up unbounded pending runs.
    queue_max_depth: int = _env_int("RRE_QUEUE_MAX_DEPTH", 100, 1, 10000)
    # Optional API-key auth: when set, every endpoint except GET / and
    # GET /health requires X-API-Key (constant-time compared).
    api_key: str = os.getenv("RRE_API_KEY", "")
    ocr_language: str = os.getenv("RRE_OCR_LANGUAGE", "eng")
    # Uploads: hard cap on PDF upload (and JSON import bundle) size.
    max_upload_mb: int = _env_int("RRE_MAX_UPLOAD_MB", 25, 1, 10000)
    # CORS allow-list (comma-separated origins in RRE_CORS_ORIGINS).
    # Author-code sources: https clone URLs only by default. SSH /
    # git:// URLs and local filesystem paths are accepted only when
    # RRE_ALLOW_LOCAL_REPOS=1 (trusted single-user deployments).
    allow_local_repos: bool = _env_bool("RRE_ALLOW_LOCAL_REPOS", False)
    # Startup DB connect retry (docker-compose race: the database may
    # not accept connections yet when the backend starts).
    db_connect_retries: int = _env_int("RRE_DB_CONNECT_RETRIES", 10, 0, 100)
    db_connect_retry_seconds: float = _env_float(
        "RRE_DB_CONNECT_RETRY_SECONDS", 1.0, 0.0, 60.0)
    cors_origins: list = field(
        default_factory=lambda: _env_list("RRE_CORS_ORIGINS",
                                          DEFAULT_CORS_ORIGINS))

    def __post_init__(self):
        # Direct construction (tests, embeddings) gets the same clamps
        # as env parsing.
        self.run_timeout_seconds = _clamp_int(
            self.run_timeout_seconds, 300, 1, 3600)
        self.docker_build_timeout_seconds = _clamp_int(
            self.docker_build_timeout_seconds, 900, 30, 3600)
        self.max_dataset_mb = _clamp_int(self.max_dataset_mb, 200, 1, 100000)
        self.max_repo_mb = _clamp_int(self.max_repo_mb, 500, 1, 100000)
        self.memory_limit_mb = _clamp_int(
            self.memory_limit_mb, 2048, 64, 1048576)
        self.cpu_seconds_limit = _clamp_int(
            self.cpu_seconds_limit, 600, 1, 86400)
        self.max_parallel_seeds = _clamp_int(
            self.max_parallel_seeds, 3, 1, 16)
        self.queue_workers = _clamp_int(self.queue_workers, 2, 1, 16)
        self.queue_max_depth = _clamp_int(self.queue_max_depth, 100, 1, 10000)
        self.max_upload_mb = _clamp_int(self.max_upload_mb, 25, 1, 10000)
        self.db_connect_retries = _clamp_int(
            self.db_connect_retries, 10, 0, 100)
        self.db_connect_retry_seconds = _clamp_float(
            self.db_connect_retry_seconds, 1.0, 0.0, 60.0)


settings = Settings()
