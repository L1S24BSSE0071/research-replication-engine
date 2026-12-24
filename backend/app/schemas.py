"""Request schemas with hard bounds.

Every free-form field is length-capped, seed lists are count-capped
and de-duplicated, per-seed timeouts are capped, and claim/metric
values must be finite (NaN/Inf would otherwise poison verdicts and
JSON serialisation).  Bounds are generous for legitimate use; they
exist so one request cannot queue unbounded work or store unbounded
text.
"""
from typing import Annotated, List, Optional

from pydantic import BaseModel, Field, field_validator

MAX_SEEDS = 20
MAX_TIMEOUT_SECONDS = 3600
MAX_PAPER_TEXT_CHARS = 5_000_000
MAX_URL_CHARS = 2048

# A seed is handed to experiment code / numpy-style RNGs: keep it in
# signed 32-bit range so every consumer accepts it.
Seed = Annotated[int, Field(ge=-2_147_483_648, le=2_147_483_647)]
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
# Path/query ids: bounded to signed 32-bit so a huge id is a clean
# 422 instead of an OverflowError from the DB driver (SQLite binds
# Python ints beyond int64 with an exception, Postgres int4 columns
# reject them outright).
MAX_ID = 2_147_483_647
PathId = Annotated[int, Field(ge=1, le=MAX_ID)]
BodyId = Annotated[int, Field(ge=1, le=MAX_ID)]


def _dedupe_seeds(value):
    """De-duplicate seeds preserving order (a repeated seed is the
    same experiment twice, and would double-count in statistics)."""
    if value is None:
        return value
    return list(dict.fromkeys(int(seed) for seed in value))


class _SeededRequest(BaseModel):
    seeds: List[Seed] = Field(
        default_factory=lambda: [0, 1, 2, 3, 4], max_length=MAX_SEEDS)

    @field_validator("seeds", mode="before")
    @classmethod
    def _seeds_are_ints(cls, value):
        if isinstance(value, list):
            for seed in value:
                if isinstance(seed, bool) or not isinstance(seed, int):
                    raise ValueError("seeds must be integers")
        return value

    @field_validator("seeds")
    @classmethod
    def _seeds_deduped(cls, value):
        return _dedupe_seeds(value)


class PaperCreate(BaseModel):
    title: Optional[str] = Field(None, max_length=512)
    arxiv_id: Optional[str] = Field(None, max_length=64)
    text: Optional[str] = Field(None, max_length=MAX_PAPER_TEXT_CHARS)


class PaperFromUrlRequest(BaseModel):
    """POST /papers/from-url body: a public PDF/HTML paper URL, with
    an optional title override (otherwise the fetched title wins)."""
    url: str = Field(..., min_length=1, max_length=MAX_URL_CHARS)
    title: Optional[str] = Field(None, max_length=512)

    @field_validator("url")
    @classmethod
    def _url_stripped(cls, value):
        value = str(value).strip()
        if not value:
            raise ValueError("url must not be empty")
        return value

    @field_validator("title")
    @classmethod
    def _title_normalised(cls, value):
        if value is None:
            return None
        value = " ".join(str(value).split())
        return value or None


class PaperPatch(BaseModel):
    title: str = Field(..., max_length=512)

    @field_validator("title")
    @classmethod
    def _title_non_empty(cls, value):
        value = " ".join(str(value).split())
        if not value:
            raise ValueError("title must not be empty")
        return value


class ClaimCreate(BaseModel):
    dataset: str = Field("", max_length=256)
    method: str = Field("", max_length=256)
    metric: str = Field("accuracy", max_length=128)
    reported_value: FiniteFloat
    unit: str = Field("fraction", max_length=16)
    conditions: str = Field("", max_length=5000)
    confirmed: bool = True


class ClaimPatch(BaseModel):
    confirmed: Optional[bool] = None
    dataset: Optional[str] = Field(None, max_length=256)
    method: Optional[str] = Field(None, max_length=256)
    metric: Optional[str] = Field(None, max_length=128)
    reported_value: Optional[FiniteFloat] = None
    unit: Optional[str] = Field(None, max_length=16)
    conditions: Optional[str] = Field(None, max_length=5000)


class _RunOptions(_SeededRequest):
    mode: str = Field("auto", max_length=32)
    timeout_seconds: Optional[int] = Field(
        None, gt=0, le=MAX_TIMEOUT_SECONDS)
    use_docker: Optional[bool] = None
    allow_network: Optional[bool] = None
    async_run: bool = True
    entrypoint: Optional[str] = Field(None, max_length=512)
    # Author-code repo override: https git URL by default; SSH/local
    # paths only when RRE_ALLOW_LOCAL_REPOS=1 (see author_code).
    repo_url: Optional[str] = Field(None, max_length=MAX_URL_CHARS)
    dataset_url: Optional[str] = Field(None, max_length=MAX_URL_CHARS)

    @field_validator("timeout_seconds", mode="before")
    @classmethod
    def _timeout_is_finite_int(cls, value):
        # JSON cannot carry Inf/NaN through strict parsers, but
        # Python callers (and lax JSON) can: reject bools and
        # non-finite / non-integral floats instead of letting int
        # coercion raise OverflowError or silently truncate.
        if value is None:
            return value
        if isinstance(value, bool):
            raise ValueError("timeout_seconds must be an integer")
        if isinstance(value, float):
            import math
            if not math.isfinite(value) or not value.is_integer():
                raise ValueError("timeout_seconds must be a finite integer")
            return int(value)
        return value


class RunCreate(_RunOptions):
    claim_id: BodyId
    # auto: author code if found, else reimplement. author/reimplement/sample force a path.
    experiment: Optional[str] = Field(
        None, max_length=32)  # legacy alias (demo|auto|author|reimplement)


class RunAllRequest(_RunOptions):
    """Batch-run every confirmed claim of a paper with shared settings."""


class RunRetryRequest(BaseModel):
    """Retry a run with its stored config cloned. Queued by default,
    exactly like POST /runs; async_run=false executes synchronously."""
    async_run: bool = True


class HuntAllRequest(BaseModel):
    """Bulk artifact hunt. scope: auto (confirmed claims if any are
    confirmed, else every claim), confirmed, or all."""
    scope: str = Field("auto", max_length=32)


class DemoRunRequest(_SeededRequest):
    claimed_value: Optional[FiniteFloat] = None
