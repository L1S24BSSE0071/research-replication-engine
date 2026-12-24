"""Async job queue for replication runs.

Default: in-process ThreadPoolExecutor (no external services, works in
tests and single-node deployments). When REDIS_URL is set and the
`redis` package is installed, jobs are also published to a Redis list
for external workers; execution still happens in-process unless a
separate worker consumes them, so status polling/cancellation semantics
are identical either way. This keeps the default deployment zero-dependency
while giving a clean scale-out seam.

Hardening: worker count is clamped to 1..16, the pending+running
depth is capped (RRE_QUEUE_MAX_DEPTH; submit raises QueueFull past
it), and a job that raises unexpectedly marks its run failed instead
of leaving it queued/running forever.
"""
import json
import logging
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from ..config import settings

_log = logging.getLogger(__name__)

_executor = None
_lock = threading.Lock()
_submit_lock = threading.Lock()
_futures = {}


class QueueFull(RuntimeError):
    """Raised by submit() when the queue depth cap is reached."""


def _clamped(value, default, minimum, maximum):
    try:
        if isinstance(value, bool) or value is None:
            raise ValueError
        number = float(value)
        if not math.isfinite(number):
            raise ValueError
        return max(minimum, min(int(number), maximum))
    except (TypeError, ValueError, OverflowError):
        return default


def _worker_count() -> int:
    return _clamped(getattr(settings, "queue_workers", 2), 2, 1, 16)


def _max_depth() -> int:
    return _clamped(getattr(settings, "queue_max_depth", 100), 100, 1, 10000)


def _get_executor() -> ThreadPoolExecutor:
    global _executor
    with _lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(
                max_workers=_worker_count(),
                thread_name_prefix="rre-run")
        return _executor


def queue_backend() -> str:
    if settings.redis_url:
        try:
            import redis  # noqa: F401
            return "redis+in-process"
        except ImportError:
            return "in-process (REDIS_URL set but redis package missing)"
    return "in-process"


def queue_depth() -> int:
    with _lock:
        return sum(1 for f in _futures.values() if not f.done())


def _publish_redis(run_id: int):
    if not settings.redis_url:
        return
    try:
        import redis
        client = redis.Redis.from_url(settings.redis_url, socket_timeout=2)
        client.rpush("rre:runs", json.dumps({"run_id": run_id}))
    except Exception:
        pass  # queue publishing must never break run creation


def _mark_run_failed(run_id: int, exc: BaseException) -> None:
    """Terminal-state a run whose job raised outside the pipeline's
    own error handling, so it cannot sit queued/running forever and
    block the claim. A run that already reached a terminal state
    (or was deleted) is left alone."""
    try:
        from ..database import SessionLocal
        from ..models import Run

        db = SessionLocal()
        try:
            run = db.get(Run, run_id)
            if run is None or run.status not in ("queued", "running"):
                return
            note = (f"Run failed with an unexpected error: "
                    f"{type(exc).__name__}: {exc}")
            run.status = "failed"
            run.cancel_requested = False
            run.finished_at = datetime.now(timezone.utc)
            run.notes = f"{run.notes}\n{note}".strip() if run.notes else note
            run.logs = (f"{run.logs}\n[queue] {note}".strip()
                        if run.logs else f"[queue] {note}")
            progress = dict(run.progress or {})
            progress["percent"] = 100
            progress["current_seed"] = None
            progress["last_activity_at"] = \
                datetime.now(timezone.utc).isoformat()
            run.progress = progress
            db.commit()
        finally:
            db.close()
    except Exception:
        _log.exception("could not mark run %s failed after job error",
                       run_id)


def _on_done(run_id: int, future) -> None:
    with _lock:
        if _futures.get(run_id) is future:
            _futures.pop(run_id, None)
    if future.cancelled():
        return
    exc = future.exception()
    if exc is not None:
        _log.exception("queued job for run %s raised", run_id,
                       exc_info=exc)
        _mark_run_failed(run_id, exc)


def submit(run_id: int, fn):
    """Schedule fn() for run_id in the background.

    Raises QueueFull when queued+running jobs reach the depth cap;
    callers turn that into HTTP 429 and terminal-state the run they
    just created so it does not block its claim.
    """
    # Serialise check-and-register so concurrent submitters cannot
    # both pass the depth check and overshoot the cap.
    with _submit_lock:
        with _lock:
            depth = sum(1 for f in _futures.values() if not f.done())
            if depth >= _max_depth():
                raise QueueFull(
                    f"Run queue is full ({depth} queued/running, cap "
                    f"{_max_depth()}); retry once active runs finish.")
        _publish_redis(run_id)
        future = _get_executor().submit(fn)
        with _lock:
            _futures[run_id] = future
        future.add_done_callback(lambda f: _on_done(run_id, f))
        return future


def is_active(run_id: int) -> bool:
    with _lock:
        future = _futures.get(run_id)
    return bool(future and not future.done())
