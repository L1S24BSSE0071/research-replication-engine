"""Pipeline orchestration: claim -> artifacts -> code -> run -> verdict.

Modes:
- auto: author code when a repository is known/found, else reimplement;
  author failure falls back to reimplementation with the reason logged.
- author: clone and run the authors' experiment.
- reimplement: template-first reimplementation (LLM only when the
  template cannot generate faithfully; see reimplementation.py).
- sample: built-in sample claim (small try-it option).

Stage visibility: every run persists a progress dict (see _StageTracker)
with weighted percent, per-stage status/timestamps, per-seed statuses,
and last_activity_at (kept fresh by a heartbeat thread during long
stages). Logs and per-seed results are persisted incrementally as seeds
finish, so polling clients see live progress instead of a black box.

AI reads, searches and codes; execution and statistics decide the verdict.
"""
import logging
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from types import SimpleNamespace

from ..config import settings
from ..database import SessionLocal
from sqlalchemy import or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm.exc import StaleDataError

from ..models import Artifact, Run
from . import artifacts as artifacts_svc
from .claim_values import claimed_fraction as _canonical_fraction
from . import jobqueue
from . import llm as llm_svc
from ..schemas import MAX_SEEDS, MAX_TIMEOUT_SECONDS
from .author_code import run_author_code, validate_repo_source
from .redaction import redact_obj, redact_url
from .datasets import (download_hf_dataset, download_url_dataset,
                       lookup_dataset, scaled_seed_timeout)
from .environment import build_environment
from .reimplementation import generate_experiment
from .runner import (ExecutionInfraError, docker_available,
                     run_experiment_detailed)
from .verdict import judge

VALID_MODES = ("auto", "author", "reimplement", "sample")

# Stage contract shared with the frontend: keys/labels in order, weighted
# percent (running scales 40->95 by seeds finished; verdict/terminal 100).
STAGES = [("queued", "Queued"),
          ("hunting", "Hunting artifacts"),
          ("generating", "Generating experiment"),
          ("building", "Building environment"),
          ("running", "Running seeds"),
          ("verdict", "Verdict")]
_STAGE_LABELS = dict(STAGES)
_STAGE_ORDER = {key: i for i, (key, _label) in enumerate(STAGES)}
_STAGE_PERCENT = {"queued": 2, "hunting": 10, "generating": 25,
                  "building": 40, "verdict": 100}
_STAGE_ALIASES = {
    "queued": "queued",
    "hunting": "hunting",
    "obtaining author code": "hunting",
    "preparing dataset": "hunting",
    "generating": "generating",
    "generating experiment": "generating",
    "building": "building",
    "building environment": "building",
    "running": "running",
    "running (docker)": "running",
    "running author code": "running",
    "running seeds": "running",
    "verdict": "verdict",
    "judging": "verdict",
}
_HEARTBEAT_SECONDS = 5.0
_log = logging.getLogger(__name__)


class _RunCancelled(Exception):
    """Internal: cancellation observed at a stage boundary."""


def claimed_fraction(claim) -> float:
    """Canonical fraction, incl. pre-canonicalisation rows (0.9407
    labelled "percent" for a printed 94.07% compares as 0.9407)."""
    value = _canonical_fraction(claim.reported_value, claim.unit,
                                claim.metric, getattr(claim, "source_text", "") or "")
    return claim.reported_value if value is None else value


def normalise_mode(mode: str = None, experiment: str = None) -> str:
    raw = (experiment or mode or "auto").lower()
    if raw == "demo":
        raw = "sample"
    if raw not in VALID_MODES:
        raise ValueError(f"Unknown mode {raw!r}; expected one of {VALID_MODES}")
    return raw


def _now():
    return datetime.now(timezone.utc)


def _iso_now():
    return _now().isoformat()


def initial_progress(seeds) -> dict:
    """Progress payload for a freshly queued run (frontend contract)."""
    now = _iso_now()
    return {
        "stage": "queued",
        "stage_label": _STAGE_LABELS["queued"],
        "percent": _STAGE_PERCENT["queued"],
        "completed_seeds": 0,
        "total_seeds": len(seeds),
        "current_seed": None,
        "last_activity_at": now,
        "stage_started_at": now,
        "stages": [{"key": key, "label": label,
                    "status": "active" if key == "queued" else "pending",
                    "started_at": now if key == "queued" else None,
                    "finished_at": None}
                   for key, label in STAGES],
        "seed_statuses": [{"seed": int(seed), "status": "pending",
                           "value": None} for seed in seeds],
    }


def _sanitise_seeds(seeds):
    """De-duplicate (order-preserving) and cap a seed list, wherever
    it came from (request schema, stored config being retried, or a
    direct internal caller)."""
    cleaned = []
    for seed in seeds or []:
        if isinstance(seed, bool) or not isinstance(seed, int):
            continue
        if not -2_147_483_648 <= seed <= 2_147_483_647:
            continue  # int32 bounds, same as the request schema
        if seed not in cleaned:
            cleaned.append(seed)
    return cleaned[:MAX_SEEDS]


def _sanitise_config(config, seeds):
    """Bounds + credential redaction applied to every stored run
    config, so a retry can never resurrect an over-cap timeout, a
    duplicate seed, or a credential-bearing repo/dataset URL."""
    config = dict(config or {})
    config["seeds"] = _sanitise_seeds(config.get("seeds") or seeds)
    timeout = config.get("timeout_seconds")
    if timeout is not None:
        try:
            if isinstance(timeout, bool):
                raise ValueError
            number = float(timeout)
            if not math.isfinite(number):
                raise ValueError
            config["timeout_seconds"] = max(
                1, min(int(number), MAX_TIMEOUT_SECONDS))
        except (TypeError, ValueError, OverflowError):
            config["timeout_seconds"] = None
    parallel = config.get("max_parallel_seeds")
    if parallel is not None:
        try:
            if isinstance(parallel, bool):
                raise ValueError
            number = float(parallel)
            if not math.isfinite(number):
                raise ValueError
            config["max_parallel_seeds"] = max(1, min(int(number), 16))
        except (TypeError, ValueError, OverflowError):
            config["max_parallel_seeds"] = None
    for key in ("repo_url", "dataset_url"):
        if config.get(key):
            config[key] = redact_url(str(config[key]).strip())
    snapshot = config.get("claim_snapshot")
    if isinstance(snapshot, dict):
        # A snapshot cloned by retry must not resurrect credentialed
        # artifact URLs either.
        config["claim_snapshot"] = redact_obj(snapshot)
    return config


def _claim_snapshot(claim) -> dict:
    """Immutable copy of everything execution/judging reads from the
    claim, stored in run.config at creation. Editing (or re-hunting)
    the claim afterwards must not change what an already-queued run
    executes or the value it is judged against."""
    artifacts = []
    for artifact in (getattr(claim, "artifacts", None) or []):
        artifacts.append({
            "kind": getattr(artifact, "kind", "") or "",
            "source": getattr(artifact, "source", "") or "",
            "title": getattr(artifact, "title", "") or "",
            "url": redact_url(getattr(artifact, "url", "") or ""),
        })
    return {
        "claim_id": getattr(claim, "id", None),
        "dataset": claim.dataset or "",
        "method": claim.method or "",
        "metric": claim.metric or "accuracy",
        "conditions": claim.conditions or "",
        "reported_value": claim.reported_value,
        "unit": claim.unit or "fraction",
        "source_text": getattr(claim, "source_text", "") or "",
        "claimed_value": claimed_fraction(claim),
        "artifacts": artifacts,
    }


def _snapshot_claim(run, claim, config):
    """Rebuild the claim view a run executes against: the stored
    snapshot when present/valid, else the live claim (legacy runs
    created before snapshots existed). Returns (claim_view, claimed).
    """
    snapshot = (config or {}).get("claim_snapshot")
    if not isinstance(snapshot, dict):
        return claim, claimed_fraction(claim)
    try:
        reported = float(snapshot.get("reported_value"))
        if isinstance(snapshot.get("reported_value"), bool) \
                or not math.isfinite(reported):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        return claim, claimed_fraction(claim)
    artifacts = []
    for raw in snapshot.get("artifacts") or []:
        if isinstance(raw, dict):
            artifacts.append(SimpleNamespace(
                kind=str(raw.get("kind") or ""),
                source=str(raw.get("source") or ""),
                title=str(raw.get("title") or ""),
                url=str(raw.get("url") or "")))
    view = SimpleNamespace(
        id=snapshot.get("claim_id") or getattr(claim, "id", None),
        dataset=str(snapshot.get("dataset") or ""),
        method=str(snapshot.get("method") or ""),
        metric=str(snapshot.get("metric") or "accuracy"),
        conditions=str(snapshot.get("conditions") or ""),
        reported_value=reported,
        unit=str(snapshot.get("unit") or "fraction"),
        source_text=str(snapshot.get("source_text") or ""),
        artifacts=artifacts,
        paper=getattr(claim, "paper", None),
    )
    claimed = snapshot.get("claimed_value")
    try:
        claimed = float(claimed)
        if isinstance(snapshot.get("claimed_value"), bool) \
                or not math.isfinite(claimed):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        claimed = claimed_fraction(view)
    # run.claimed_value was frozen at creation from the same snapshot.
    if run is not None and run.claimed_value is not None:
        try:
            frozen = float(run.claimed_value)
            if math.isfinite(frozen):
                claimed = frozen
        except (TypeError, ValueError, OverflowError):
            pass
    return view, claimed


def create_run_record(db, claim, seeds, mode="auto", config=None) -> Run:
    seeds = _sanitise_seeds(seeds)
    config = _sanitise_config(config, seeds)
    seeds = config["seeds"]
    # Snapshot the claim into the run config. A retry clones the
    # original run's config (snapshot included) and re-executes that
    # exact claim; every other creation path snapshots the live claim.
    if not isinstance(config.get("claim_snapshot"), dict):
        config["claim_snapshot"] = _claim_snapshot(claim)
    _view, claimed = _snapshot_claim(None, claim, config)
    run = Run(claim_id=claim.id, status="queued", experiment=mode, mode=mode,
              claimed_value=claimed, config=config,
              progress=initial_progress(list(seeds)))
    db.add(run)
    try:
        db.commit()
    except IntegrityError:
        # One-active-run-per-claim partial unique index (or an FK
        # race): leave the session usable and let the caller map
        # this to 409 / skip.
        db.rollback()
        raise
    db.refresh(run)
    return run


ACTIVE_RUN_STATUSES = ("queued", "running")


def cancel_runs(db, runs) -> dict:
    """Request cancellation for every queued/running run in ``runs``.

    Queued runs that no worker has picked up are cancelled immediately;
    running runs (and queued runs a worker already holds) get
    ``cancel_requested`` set and stop at the next seed/stage boundary,
    exactly like the single-run cancel endpoint. Idempotent: runs that
    already had cancellation requested are reported separately instead
    of being counted as newly cancelled again. Commits before returning.

    All writes are conditional UPDATEs keyed on the current status,
    re-read fresh from the database: the caller's ORM objects may be
    stale (a worker may have claimed/finished/deleted the run since
    they were loaded), and a stale object must neither resurrect a
    terminal run nor crash the batch with StaleDataError.
    """
    run_ids = []
    for run in runs or []:
        run_id = getattr(run, "id", None)
        if isinstance(run_id, int) and not isinstance(run_id, bool) \
                and run_id not in run_ids:
            run_ids.append(run_id)
    newly, already, cancelled_now, still_active, active_ids = [], [], [], [], []
    for attempt in range(3):
        newly, already, cancelled_now, still_active, active_ids = \
            [], [], [], [], []
        try:
            for run_id in run_ids:
                row = (db.query(Run.status, Run.cancel_requested)
                       .filter(Run.id == run_id).first())
                if row is None or row[0] not in ACTIVE_RUN_STATUSES:
                    continue  # deleted or already terminal: not active
                status, was_requested = row[0], bool(row[1])
                active_ids.append(run_id)
                (already if was_requested else newly).append(run_id)
                if status == "queued" and not jobqueue.is_active(run_id):
                    updated = (db.query(Run)
                               .filter(Run.id == run_id,
                                       Run.status == "queued")
                               .update({Run.cancel_requested: True,
                                        Run.status: "cancelled",
                                        Run.finished_at: _now()},
                                       synchronize_session=False))
                    if updated:
                        cancelled_now.append(run_id)
                        continue
                    # Lost the race: a worker claimed it (or it
                    # finished). Re-read and fall through to the
                    # flag-only path if it is still active.
                    row = (db.query(Run.status, Run.cancel_requested)
                           .filter(Run.id == run_id).first())
                    if row is None or row[0] not in ACTIVE_RUN_STATUSES:
                        active_ids.remove(run_id)
                        (already if was_requested else newly).remove(run_id)
                        continue
                updated = (db.query(Run)
                           .filter(Run.id == run_id,
                                   Run.status.in_(ACTIVE_RUN_STATUSES))
                           .update({Run.cancel_requested: True},
                                   synchronize_session=False))
                if updated:
                    still_active.append(run_id)
                else:
                    active_ids.remove(run_id)
                    (already if was_requested else newly).remove(run_id)
            db.commit()
            break
        except StaleDataError:
            # A concurrent delete/update invalidated a row mid-batch:
            # roll back and retry from fresh state; on the last
            # attempt, report whatever is still true rather than 500.
            db.rollback()
            if attempt == 2:
                _log.warning("cancel_runs: stale data persisted after "
                             "retries for runs %s", run_ids)
                newly, already, cancelled_now, still_active, active_ids = \
                    [], [], [], [], []
    # Caller-held ORM objects may now be stale; expire so any later
    # attribute access re-reads the conditional-update result.
    try:
        db.expire_all()
    except Exception:
        pass
    return {
        "active_runs": len(active_ids),
        "cancellation_requested": len(newly),
        "already_requested": len(already),
        "cancelled_now": len(cancelled_now),
        "still_active": len(still_active),
        "run_ids": active_ids,
        "newly_requested_run_ids": newly,
        "cancelled_run_ids": cancelled_now,
        "still_active_run_ids": still_active,
    }


class _StageTracker:
    """Owns run.progress / incremental logs / incremental results.

    Every transition and seed update persists immediately. All mutation
    is under one lock; runner/author progress callbacks are already
    serialised, and the heartbeat shares this lock so it can never
    clobber a fresher progress payload.
    """

    def __init__(self, db, run, seeds):
        self.db = db
        self.run = run
        # Plain int: after a mid-flight delete + rollback, touching
        # run.id itself raises ObjectDeletedError.
        self.run_id = run.id
        self.seeds = list(seeds)
        self.lock = threading.RLock()
        self.log_lines = (run.logs or "").splitlines() if run.logs else []
        progress = run.progress or {}
        stages = progress.get("stages")
        if (isinstance(stages, list)
                and [s.get("key") for s in stages if isinstance(s, dict)]
                == [key for key, _ in STAGES]):
            self.stages = [dict(s) for s in stages]
        else:
            self.stages = initial_progress(self.seeds)["stages"]
        statuses = progress.get("seed_statuses")
        if (isinstance(statuses, list) and len(statuses) == len(self.seeds)
                and all(isinstance(s, dict) for s in statuses)):
            self.seed_statuses = [dict(s) for s in statuses]
        else:
            self.seed_statuses = initial_progress(self.seeds)["seed_statuses"]
        stage = progress.get("stage")
        self.stage = stage if stage in _STAGE_LABELS else "queued"
        self.completed = int(progress.get("completed_seeds") or 0)
        self.current_seed = progress.get("current_seed")
        self._percent_max = int(progress.get("percent") or 0)
        self._terminal = False
        self._last_activity_at = progress.get("last_activity_at") or _iso_now()

    # ------------------------------------------------------------ payload
    def _percent(self):
        if self._terminal or self.stage == "verdict":
            percent = 100
        elif self.stage == "running":
            total = len(self.seeds)
            fraction = (self.completed / total) if total else 1.0
            percent = int(round(40 + 55 * min(fraction, 1.0)))
        else:
            percent = _STAGE_PERCENT[self.stage]
        self._percent_max = max(self._percent_max, percent)
        return self._percent_max

    def _payload(self):
        entry = self.stages[_STAGE_ORDER[self.stage]]
        return {
            "stage": self.stage,
            "stage_label": _STAGE_LABELS[self.stage],
            "percent": self._percent(),
            "completed_seeds": self.completed,
            "total_seeds": len(self.seeds),
            "current_seed": self.current_seed,
            "last_activity_at": self._last_activity_at,
            "stage_started_at": entry.get("started_at"),
            "stages": [dict(s) for s in self.stages],
            "seed_statuses": [dict(s) for s in self.seed_statuses],
        }

    # Run fields a terminal persist must not lose to a rollback:
    # finish() is called after status/verdict/notes/... are set on
    # the ORM object, and a failed commit expires them.
    _TERMINAL_FIELDS = ("status", "mode", "experiment", "verdict",
                        "claimed_value", "mean", "std", "ci_low",
                        "ci_high", "assumptions", "environment",
                        "notes", "cancel_requested", "started_at",
                        "finished_at")

    def persist(self, terminal=False):
        with self.lock:
            self._last_activity_at = _iso_now()
            progress = self._payload()
            results = [
                {"seed": s["seed"], "value": s["value"]}
                for s in self.seed_statuses if s["status"] == "done"]
            logs = "\n".join(self.log_lines)[-50000:] \
                if self.log_lines else None
            captured = {}
            if terminal:
                for field_name in self._TERMINAL_FIELDS:
                    try:
                        captured[field_name] = getattr(self.run, field_name)
                    except Exception:
                        pass
            attempts = 3 if terminal else 1
            for attempt in range(1, attempts + 1):
                self.run.progress = progress
                self.run.results = results
                if logs is not None:
                    self.run.logs = logs
                for field_name, value in captured.items():
                    setattr(self.run, field_name, value)
                try:
                    self.db.commit()
                    return
                except Exception:
                    self.db.rollback()
                    if not _run_exists(self.run_id):
                        # The run (or its paper) was deleted while the
                        # worker was running; persistence must not
                        # crash the worker or resurrect the row.
                        # This is the ONLY swallowed terminal failure.
                        return
                    if attempt >= attempts:
                        if terminal:
                            # The verdict is computed but unpersisted:
                            # surface it so the queue marks the run
                            # failed instead of leaving it "running"
                            # with a silently lost result.
                            raise
                        _log.warning(
                            "progress persist failed for run %s",
                            self.run_id, exc_info=True)
                        return
                    # Transient failure (e.g. database is locked):
                    # re-apply the captured terminal state and retry.

    # ---------------------------------------------------------- mutations
    def _transition_locked(self, key):
        if key == self.stage and \
                self.stages[_STAGE_ORDER[key]]["status"] == "active":
            return False
        now = _iso_now()
        for entry in self.stages:
            order = _STAGE_ORDER[entry["key"]]
            if order < _STAGE_ORDER[key]:
                if entry["status"] == "active":
                    entry.update(status="done", finished_at=now)
                elif entry["status"] == "pending":
                    entry.update(status="skipped", finished_at=now)
        entry = self.stages[_STAGE_ORDER[key]]
        entry.update(status="active",
                     started_at=entry.get("started_at") or now,
                     finished_at=None)
        self.stage = key
        self.log_lines.append(f"[stage] {_STAGE_LABELS[key]}")
        return True

    def transition(self, key):
        with self.lock:
            self._transition_locked(key)
            self.persist()

    def append_log(self, line):
        if not line:
            return
        with self.lock:
            self.log_lines.append(str(line).rstrip("\n"))
            self.persist()

    def mark_stage_failed(self, key):
        """Record a stage failure (e.g. Docker build) before the verdict."""
        with self.lock:
            now = _iso_now()
            for entry in self.stages:
                if entry["key"] == key:
                    entry.update(status="failed", finished_at=now)
                elif (_STAGE_ORDER[key] < _STAGE_ORDER[entry["key"]]
                      < _STAGE_ORDER["verdict"]
                      and entry["status"] == "pending"):
                    entry.update(status="skipped", finished_at=now)
            self.persist()

    def on_progress(self, done, seed, stage, seed_statuses=None,
                    log_line=None):
        """Runner/author callback: stage strings map to stage keys."""
        with self.lock:
            if seed_statuses:
                by_seed = {s["seed"]: s for s in seed_statuses}
                self.seed_statuses = [
                    dict(by_seed.get(int(s), {"seed": int(s),
                                              "status": "pending",
                                              "value": None}))
                    for s in self.seeds]
                self.completed = sum(
                    1 for s in self.seed_statuses
                    if s["status"] in ("done", "failed"))
            else:
                self.completed = int(done or 0)
            running = [s["seed"] for s in self.seed_statuses
                       if s["status"] == "running"]
            if running:
                self.current_seed = running[0]
            elif seed is not None and self.completed < len(self.seeds):
                self.current_seed = seed
            else:
                self.current_seed = None
            key = _STAGE_ALIASES.get((stage or "").strip().lower())
            if key:
                self._transition_locked(key)
            if log_line:
                self.log_lines.append(str(log_line).rstrip("\n"))
            self.persist()

    def finish(self, terminal_status):
        """Terminal payload: percent 100, stage statuses resolved."""
        with self.lock:
            now = _iso_now()
            self._terminal = True
            self.current_seed = None
            self.completed = sum(
                1 for s in self.seed_statuses
                if s["status"] in ("done", "failed"))
            if terminal_status == "completed" or self.stage == "verdict":
                # Judging happened (or the run completed): verdict is
                # done even when the outcome is cancelled/not
                # reproducible; an earlier failed stage stays failed.
                for entry in self.stages:
                    if entry["status"] == "active":
                        entry.update(status="done", finished_at=now)
                    elif entry["status"] == "pending":
                        entry.update(status="skipped", finished_at=now)
                verdict = self.stages[_STAGE_ORDER["verdict"]]
                if verdict["status"] == "skipped":
                    verdict.update(status="done", started_at=now,
                                   finished_at=now)
                self.stage = "verdict"
            else:
                for entry in self.stages:
                    if entry["status"] == "active":
                        entry.update(status="failed", finished_at=now)
                    elif entry["status"] == "pending":
                        entry.update(status="skipped", finished_at=now)
            self.persist(terminal=True)


def _set_progress(db, run, completed, seed, stage):
    """Back-compat helper: full stage payload from a legacy stage string."""
    seeds = (run.config or {}).get("seeds", [])
    tracker = _StageTracker(db, run, seeds)
    key = _STAGE_ALIASES.get((stage or "").strip().lower())
    if key:
        tracker.on_progress(completed, seed, stage)
    else:
        tracker.finish(stage)


def _heartbeat_loop(tracker, run_id, stop_event):
    """Keep last_activity_at fresh during long stages (own DB session).

    Shares the tracker lock and only touches progress.last_activity_at,
    and only when it is actually stale, so it never clobbers fresher
    stage/seed state persisted by the worker.
    """
    while not stop_event.wait(_HEARTBEAT_SECONDS):
        try:
            with tracker.lock:
                db = SessionLocal()
                try:
                    row = db.get(Run, run_id)
                    if row is None or row.status not in ("queued", "running"):
                        return
                    progress = dict(row.progress or {})
                    last = progress.get("last_activity_at")
                    if last:
                        try:
                            parsed = datetime.fromisoformat(
                                str(last).replace("Z", "+00:00"))
                            if parsed.tzinfo is None:
                                # Naive timestamps are UTC (SQLite
                                # round-trip); comparing them against
                                # an aware now() would raise.
                                parsed = parsed.replace(
                                    tzinfo=timezone.utc)
                            age = (_now() - parsed).total_seconds()
                        except (ValueError, TypeError):
                            age = _HEARTBEAT_SECONDS
                        # A future timestamp (clock skew / corrupt
                        # row) is not "fresh forever": refresh it so
                        # staleness checks see real activity.
                        if 0 <= age < _HEARTBEAT_SECONDS - 1:
                            continue
                    progress["last_activity_at"] = _iso_now()
                    row.progress = progress
                    tracker._last_activity_at = progress["last_activity_at"]
                    db.commit()
                finally:
                    db.close()
        except Exception:
            continue  # heartbeat must never kill the run


def _cancel_requested(db, run_id) -> bool:
    # Separate session: expiring the worker session would discard
    # uncommitted run state (mode, assumptions) mid-execution.
    check = SessionLocal()
    try:
        row = check.get(Run, run_id)
        # A missing row means the run/paper was deleted mid-flight:
        # treat that as a cancellation so the worker stops promptly.
        return row is None or bool(row.cancel_requested)
    finally:
        check.close()


def _run_exists(run_id) -> bool:
    check = SessionLocal()
    try:
        return check.get(Run, run_id) is not None
    finally:
        check.close()


def _author_repo_url(claim, config):
    if config.get("repo_url"):
        return config["repo_url"]
    for artifact in claim.artifacts:
        if artifact.kind == "code" and artifact.url:
            return artifact.url
    return None


def _preflight(claim, config, mode, seeds, use_docker, repo_url):
    """Fail fast before hunting/generating work begins.

    Returns the one docker_available() result (None when Docker will not
    be used) so the runner does not probe the daemon a second time.
    Raises ValueError with a clear reason for impossible runs.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {VALID_MODES}")
    if not seeds:
        raise ValueError("Run configuration has no seeds; supply at least one seed.")
    timeout = config.get("timeout_seconds")
    if timeout is not None and not 0 < int(timeout) <= MAX_TIMEOUT_SECONDS:
        raise ValueError(
            f"timeout_seconds must be between 1 and "
            f"{MAX_TIMEOUT_SECONDS}.")
    if len(seeds) > MAX_SEEDS:
        raise ValueError(f"At most {MAX_SEEDS} seeds per run.")
    if mode == "author":
        if not repo_url:
            raise ValueError(
                "Author mode needs a repository: hunt artifacts first "
                "or supply repo_url in the run configuration.")
        # https-only by default; SSH/local only with
        # RRE_ALLOW_LOCAL_REPOS=1 (see author_code.validate_repo_source).
        validate_repo_source(repo_url)
    # Dataset feasibility only hard-fails when reimplementation is the
    # certain path; in auto+repo the author path may still succeed.
    if mode == "reimplement" or (mode == "auto" and not repo_url):
        info = lookup_dataset(claim.dataset or "")
        has_hf = any(a.kind == "dataset" and a.source == "Hugging Face"
                     for a in claim.artifacts)
        if not config.get("dataset_url") and not has_hf \
                and not llm_svc.llm_available():
            if info is None:
                raise ValueError(
                    f"Dataset {claim.dataset!r} is not in the registry and "
                    "no dataset_url/file was supplied and no LLM is "
                    "configured; cannot reimplement without data.")
            if info["loader_code"] is None and \
                    info["key"] not in ("cifar-10", "cifar-100"):
                raise ValueError(
                    f"Dataset {info['display']} needs author code or a "
                    "supplied dataset file/URL; no built-in loader "
                    "(licence/size) and no LLM is configured.")
    if use_docker and mode != "author":
        return docker_available()
    return None


def _resolve_seed_timeout(config, dataset_name):
    """(per-seed timeout seconds, scaling note or None).

    An explicit config timeout is honoured exactly.  Otherwise the
    settings default is the base and heavy registry datasets scale it
    up (datasets.scaled_seed_timeout), so e.g. NSL-KDD gets 4x the
    default instead of timing out mid-fit; the note records the
    scaling for the assumptions log.  Applies to author-code runs too:
    the claim's dataset is known either way, and author training on
    126k rows is no faster than template training.
    """
    timeout = (config or {}).get("timeout_seconds")
    if timeout:
        return int(timeout), None
    try:
        base = int(float(settings.run_timeout_seconds))
        if not math.isfinite(float(settings.run_timeout_seconds)):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        base = 300
    base = max(1, min(base, MAX_TIMEOUT_SECONDS))
    scaled = scaled_seed_timeout(base, dataset_name)
    if scaled <= base:
        return base, None
    info = lookup_dataset(dataset_name or "")
    note = (f"Per-seed timeout scaled from the {base}s default to "
            f"{scaled}s for {info['display'] if info else dataset_name} "
            f"(~{info['approx_rows']:,} rows); set timeout_seconds "
            "explicitly to override.")
    return scaled, note


def _prepare_dataset(claim, config, workdir, append_log, assumptions):
    """Return local dataset path or None (registry loader / no data)."""
    data_dir = os.path.join(workdir, "data")
    if config.get("dataset_url"):
        info = download_url_dataset(config["dataset_url"], data_dir)
        append_log(f"[data] downloaded {info['filename']} "
                   f"({info['bytes']} bytes, sha256 {info['sha256'][:16]}...)")
        assumptions.append(
            f"Dataset downloaded from {redact_url(config['dataset_url'])} "
            f"(sha256 {info['sha256']}).")
        return info["path"]
    if lookup_dataset(claim.dataset or "") is None:
        for artifact in claim.artifacts:
            if artifact.kind == "dataset" and artifact.source == "Hugging Face":
                try:
                    info = download_hf_dataset(artifact.title, data_dir)
                    append_log(f"[data] Hugging Face dataset {artifact.title} "
                               f"file {info['hf_file']} downloaded")
                    assumptions.append(
                        f"Dataset from Hugging Face {artifact.title} "
                        f"({info['hf_file']}, sha256 {info['sha256']}).")
                    return info["path"]
                except Exception as exc:
                    append_log(f"[data] HF download failed: {exc}")
    return None


def _claim_run(db, run_id) -> bool:
    """Atomically claim a queued run (CAS queued -> running).

    Exactly one caller wins: a duplicate submit, a retry race, or a
    second process executing the same run id gets rowcount 0 and
    returns without touching it. Terminal (and already-running)
    runs are never re-executed. A queued run with cancellation
    already requested is terminalised as cancelled instead.
    """
    claimed = (db.query(Run)
               .filter(Run.id == run_id, Run.status == "queued",
                       or_(Run.cancel_requested.is_(False),
                           Run.cancel_requested.is_(None)))
               .update({Run.status: "running", Run.started_at: _now()},
                       synchronize_session=False))
    db.commit()
    if claimed:
        return True
    # Not claimable: if it is queued-but-cancel-requested, settle it
    # as cancelled (also conditional, so a racing claim wins cleanly).
    (db.query(Run)
     .filter(Run.id == run_id, Run.status == "queued",
             Run.cancel_requested.is_(True))
     .update({Run.status: "cancelled", Run.finished_at: _now()},
             synchronize_session=False))
    db.commit()
    return False


def execute_run_record(run_id: int) -> None:
    """Execute a queued run (called by the job queue or synchronously)."""
    db = SessionLocal()
    stop_heartbeat = None
    heartbeat = None
    try:
        if not _claim_run(db, run_id):
            return
        run = db.get(Run, run_id)
        if run is None:
            return
        live_claim = run.claim
        config = _sanitise_config(run.config or {},
                                  (run.config or {}).get("seeds"))
        # Execute and judge from the creation-time snapshot, not the
        # live claim: edits/re-hunts after queueing must not change
        # this run. Legacy runs without a snapshot use the live claim.
        claim, claimed = _snapshot_claim(run, live_claim, config)
        seeds = config["seeds"] or [0, 1, 2, 3, 4]
        mode = run.mode or "auto"
        timeout, timeout_note = _resolve_seed_timeout(
            config, claim.dataset or "")
        allow_network = bool(config.get("allow_network")
                             if config.get("allow_network") is not None
                             else settings.allow_network_default)
        use_docker = bool(config.get("use_docker")
                          if config.get("use_docker") is not None
                          else settings.use_docker)
        max_parallel = config.get("max_parallel_seeds")
        if max_parallel is None:
            try:
                parallel = float(settings.max_parallel_seeds)
                max_parallel = (max(1, min(int(parallel), 16))
                                if math.isfinite(parallel) else 3)
            except (TypeError, ValueError, OverflowError):
                max_parallel = 3

        assumptions = [timeout_note] if timeout_note else []
        workdir = os.path.join(settings.workspace_dir, f"run-{run.id}")
        os.makedirs(workdir, exist_ok=True)
        tracker = _StageTracker(db, run, seeds)
        # Capture the id as a plain int: seed worker threads poll
        # cancellation concurrently, and touching the ORM object (whose
        # attributes expire on every tracker commit) from those threads
        # corrupts the shared session.
        run_id_value = run.id
        should_cancel = lambda: _cancel_requested(db, run_id_value)  # noqa: E731

        def check_cancel(stage):
            if should_cancel():
                raise _RunCancelled(
                    f"cancelled before the {stage} stage")

        stop_heartbeat = threading.Event()
        heartbeat = threading.Thread(
            target=_heartbeat_loop, args=(tracker, run_id_value, stop_heartbeat),
            daemon=True, name=f"rre-heartbeat-{run_id_value}")
        heartbeat.start()

        detailed = None
        try:
            check_cancel("hunting")
            repo_url = _author_repo_url(claim, config)
            docker_checked = _preflight(claim, config, mode, seeds,
                                        use_docker, repo_url)
            tracker.append_log("[pipeline] preflight checks passed")
            if timeout_note:
                tracker.append_log(f"[pipeline] {timeout_note}")
            check_cancel("hunting")
            if mode in ("auto", "author") and repo_url:
                tracker.transition("hunting")
                try:
                    detailed = run_author_code(
                        repo_url, seeds, workdir, timeout=timeout,
                        allow_network=allow_network,
                        entrypoint=config.get("entrypoint"),
                        metric=claim.metric, on_progress=tracker.on_progress,
                        should_cancel=should_cancel,
                        max_parallel=max_parallel)
                    assumptions += detailed.pop("assumptions", [])
                    run.mode = "author"
                except Exception as exc:
                    if mode == "author" or should_cancel():
                        raise
                    tracker.append_log(
                        f"[pipeline] author-code path failed ({exc}); "
                        "falling back to reimplementation.")
                    assumptions.append(
                        "Author code was found but could not be executed "
                        f"({exc}); reimplementation used instead.")
                    detailed = None
            if detailed is None:
                check_cancel("generating")
                if mode == "sample":
                    tracker.transition("generating")
                    dataset_path = None
                else:
                    tracker.transition("hunting")
                    dataset_path = _prepare_dataset(
                        claim, config, workdir, tracker.append_log,
                        assumptions)
                    check_cancel("generating")
                    tracker.transition("generating")
                paper_text = ""
                if claim.paper is not None:
                    paper_text = claim.paper.full_text or claim.paper.abstract or ""
                script, gen_assumptions = generate_experiment(
                    claim, "sample" if mode == "sample" else "reimplement",
                    dataset_path=dataset_path, paper_text=paper_text)
                assumptions += gen_assumptions
                if mode != "sample":
                    run.mode = "reimplement"
                check_cancel("building")
                tracker.transition("building")
                extra = ["torch", "torchvision"] if "torchvision" in script else []
                env = build_environment(extra_packages=extra)
                check_cancel("running")
                detailed = run_experiment_detailed(
                    script, seeds, timeout=timeout, workdir=workdir,
                    use_docker=use_docker, allow_network=allow_network,
                    metric=claim.metric, on_progress=tracker.on_progress,
                    should_cancel=should_cancel,
                    dockerfile=env["dockerfile"],
                    deps_dockerfile=env.get("deps_dockerfile"),
                    requirements=env["requirements"],
                    max_parallel=max_parallel,
                    docker_checked_available=docker_checked)
                run.environment = {**env, "executor": detailed["executor"]}
                assumptions += detailed.get("notes", [])
        except Exception as exc:
            if not _run_exists(run_id_value):
                return  # paper/run deleted mid-flight; nothing to record
            if isinstance(exc, _RunCancelled) or should_cancel():
                # Cancellation wins over whatever else went wrong at
                # the same boundary: the user asked to stop, so the
                # outcome is cancelled, not a failure verdict.
                run.status = "cancelled"
                run.notes = "Run cancelled before it finished."
                run.assumptions = assumptions
                run.finished_at = _now()
                tracker.log_lines.append(f"[pipeline] {exc}")
                tracker.finish("cancelled")
                return
            if isinstance(exc, llm_svc.LLMInfraError):
                # LLM provider/config/transport failure during code
                # generation (retired model 404, bad key, rate
                # limit, timeout, malformed response...). That says
                # nothing about the paper, so no verdict is issued:
                # the run ends "failed" (existing terminal status;
                # frontend/paper-report already treat it as
                # verdict-less and retryable), verdict left empty
                # like every other failed path. Not Reproducible is
                # reserved for missing artifacts/data/method below.
                run.status = "failed"
                run.verdict = ""
                run.notes = (
                    "Run failed before a verdict could be issued: "
                    f"{exc} No verdict was issued -- an LLM "
                    "infrastructure failure is not evidence about "
                    "the paper. Fix the LLM configuration (or unset "
                    "LLM_API_KEY to use template reimplementation) "
                    "and re-run.")
                run.assumptions = assumptions
                run.finished_at = _now()
                tracker.log_lines.append(f"[pipeline] {exc}")
                tracker.finish("failed")
                return
            if isinstance(exc, ExecutionInfraError):
                # Docker build timeout/failure, daemon unreachable,
                # base-image pull failure, every seed dying in the
                # docker CLI... (live NSL-KDD run: build hit the
                # 20-minute timeout and the paper was blamed).  Same
                # class as the LLM infra failures above: the run
                # ends "failed", verdict empty, notes carry the
                # build log tail + retry guidance from the runner.
                run.status = "failed"
                run.verdict = ""
                run.notes = (
                    "Run failed before a verdict could be issued: "
                    f"{exc} No verdict was issued -- an execution "
                    "infrastructure failure is not evidence about "
                    "the paper. Re-run once the environment problem "
                    "is fixed (Re-run with same config).")
                run.assumptions = assumptions
                run.finished_at = _now()
                tracker.log_lines.append(f"[pipeline] {exc}")
                if exc.stage in _STAGE_ORDER:
                    tracker.mark_stage_failed(exc.stage)
                tracker.finish("failed")
                return
            # Missing artifacts/data/code is a finding, not a crash: the
            # claim receives a Not Reproducible verdict with the reason.
            run.status = "not_reproducible"
            run.verdict = "Not Reproducible"
            run.notes = f"Could not execute a reproduction: {exc}"
            run.assumptions = assumptions
            run.finished_at = _now()
            tracker.log_lines.append(f"[pipeline] {exc}")
            tracker.finish("not_reproducible")
            return

        if not _run_exists(run_id_value):
            return  # paper/run deleted mid-flight; nothing to record
        # Seed/stage logs were persisted incrementally via the tracker;
        # detailed["logs"] holds the same chunks grouped by seed.
        if detailed.get("failed_stage"):
            tracker.mark_stage_failed(detailed["failed_stage"])
            if not detailed["results"]:
                # A failed execution stage with zero seed results is
                # infrastructure, never a Not Reproducible verdict.
                run.status = "failed"
                run.verdict = ""
                run.results = []
                run.assumptions = assumptions
                run.notes = (
                    "Run failed before a verdict could be issued: "
                    f"the {detailed['failed_stage']} stage failed and "
                    "no seed produced a result. No verdict was "
                    "issued -- an execution infrastructure failure "
                    "is not evidence about the paper. Re-run once "
                    "the environment problem is fixed.")
                run.finished_at = _now()
                tracker.finish("failed")
                return
        tracker.transition("verdict")
        results = detailed["results"]
        outcome = judge(claimed, [r["value"] for r in results],
                        expected_seeds=len(seeds))
        cancelled = _cancel_requested(db, run_id_value)
        run.results = results
        run.assumptions = assumptions
        if not run.environment:
            run.environment = build_environment(executor=detailed["executor"])
        run.verdict = outcome["verdict"]
        run.mean, run.std = outcome["mean"], outcome["std"]
        run.ci_low, run.ci_high = outcome["ci_low"], outcome["ci_high"]
        run.notes = outcome["reason"]
        run.status = "cancelled" if cancelled and len(results) < len(seeds) \
            else ("completed" if results else "not_reproducible")
        run.finished_at = _now()
        tracker.log_lines.append(
            f"[verdict] {outcome['verdict']}: {outcome['reason']}")
        tracker.finish(run.status)
    finally:
        if stop_heartbeat is not None:
            stop_heartbeat.set()
        if heartbeat is not None:
            heartbeat.join(timeout=2)
        db.close()


def execute_run(db, claim, seeds, experiment="auto", config=None) -> Run:
    """Synchronous execution (back-compat + async_run=false)."""
    mode = normalise_mode(experiment=experiment)
    run = create_run_record(db, claim, seeds, mode=mode, config=config)
    execute_run_record(run.id)
    db.expire_all()
    return db.get(Run, run.id)


def execute_claim_replication(claim, seeds, mode="reimplement",
                              timeout=300) -> dict:
    """DB-free replication for the benchmark harness / scripts."""
    script, assumptions = generate_experiment(claim, mode)
    detailed = run_experiment_detailed(script, seeds, timeout=timeout,
                                       metric=claim.metric)
    claimed = claimed_fraction(claim)
    outcome = judge(claimed, [r["value"] for r in detailed["results"]],
                    expected_seeds=len(seeds))
    return {"results": detailed["results"], "assumptions": assumptions,
            "logs": detailed["logs"], "executor": detailed["executor"],
            **outcome}


def hunt_and_store(db, paper, claim, authors=None):
    """Hunt artifacts for a claim and store them, replacing prior finds.

    Re-hunting replaces the claim's stored artifacts instead of piling
    up duplicates. If a re-hunt finds nothing (e.g. every source is
    offline), the previously stored artifacts are kept and returned.
    """
    if authors is None:
        authors = getattr(paper, "authors", None)
    found, notes = artifacts_svc.hunt_artifacts(paper.title, claim,
                                                authors=authors)
    return store_hunt_results(db, claim, found, notes)


def store_hunt_results(db, claim, found, notes):
    """Persist one claim's hunt results, replacing prior finds.

    Split from hunt_and_store so hunt-all can fetch concurrently
    (network-bound) and store serially on the request's DB session.
    """
    notes = list(notes)
    existing = (db.query(Artifact).filter(Artifact.claim_id == claim.id)
                .order_by(Artifact.id).all())
    if not found and existing:
        notes.append(f"Re-hunt found nothing; kept {len(existing)} "
                     "previously stored artifact(s).")
        return existing, notes
    if existing:
        notes.append(f"Replaced {len(existing)} previously stored "
                     "artifact(s) with the new hunt results.")
        for row in existing:
            db.delete(row)
    stored = []
    for a in found:
        # Never persist credential-bearing artifact URLs.
        a = {**a, "url": redact_url(a.get("url") or ""),
             "meta": redact_obj(a.get("meta") or {})}
        row = Artifact(claim_id=claim.id, **a)
        db.add(row)
        stored.append(row)
    db.commit()
    for row in stored:
        db.refresh(row)
    return stored, notes


def hunt_all_claims(db, paper, claims, authors=None, max_workers=4):
    """Hunt artifacts for many claims at once.

    The network-bound hunt phase runs concurrently (bounded by
    max_workers; each hunt already parallelises its sources), then
    results are stored serially on this session with the same
    replace-on-rehunt semantics as hunt_and_store. A failure for one
    claim is reported in its entry and never kills the batch.
    Returns a list of {claim_id, artifacts, notes, error} in claim order.
    """
    if authors is None:
        authors = getattr(paper, "authors", None)
    # Snapshot the fields the hunter reads so worker threads never touch
    # ORM objects bound to this session.
    snapshots = [SimpleNamespace(id=c.id, dataset=c.dataset,
                                 method=c.method) for c in claims]

    def _hunt(snapshot):
        return artifacts_svc.hunt_artifacts(paper.title, snapshot,
                                            authors=authors)

    if snapshots:
        workers = max(1, min(max_workers, len(snapshots)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_hunt, s) for s in snapshots]
            outcomes = []
            for future in futures:
                try:
                    outcomes.append((future.result(), None))
                except Exception as exc:  # per-claim degradation
                    outcomes.append((None, exc))
    else:
        outcomes = []

    results = []
    for claim, (outcome, error) in zip(claims, outcomes):
        if error is not None:
            db.rollback()
            results.append({"claim_id": claim.id, "artifacts": [],
                            "notes": [], "error": str(error)})
            continue
        found, notes = outcome
        try:
            stored, notes = store_hunt_results(db, claim, found, notes)
            results.append({"claim_id": claim.id, "artifacts": stored,
                            "notes": notes, "error": None})
        except Exception as exc:
            db.rollback()
            results.append({"claim_id": claim.id, "artifacts": [],
                            "notes": list(notes), "error": str(exc)})
    return results
