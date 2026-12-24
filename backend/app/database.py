import logging
import math
import time
from datetime import datetime, timezone

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError
from sqlalchemy.orm import declarative_base, sessionmaker

from .config import settings

_is_sqlite = settings.database_url.startswith("sqlite")
connect_args = {"check_same_thread": False} if _is_sqlite else {}
engine = create_engine(settings.database_url, connect_args=connect_args,
                       pool_pre_ping=not _is_sqlite)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()

if _is_sqlite:
    @event.listens_for(engine, "connect")
    def _sqlite_pragmas(dbapi_connection, _record):
        """Per-connection SQLite settings.

        foreign_keys: SQLite ignores FK constraints unless asked, so
        orphaned claims/runs/artifacts could otherwise be written.
        journal_mode=WAL + busy_timeout: the API, queue workers and
        heartbeat threads write concurrently; WAL lets readers proceed
        during a write and busy_timeout makes writers wait briefly
        instead of failing with "database is locked".
        """
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.execute("PRAGMA synchronous=NORMAL")
        finally:
            cursor.close()

# Lightweight additive migration for databases created by earlier versions:
# create_all() never adds columns to existing tables, so add any missing
# ones here. Only additive, nullable/defaulted columns are listed.
_ADDITIVE_COLUMNS = {
    "artifacts": {"meta": "JSON DEFAULT '{}'"},
    "runs": {
        "mode": "VARCHAR(32) DEFAULT 'auto'",
        "config": "JSON DEFAULT '{}'",
        "progress": "JSON DEFAULT '{}'",
        "logs": "TEXT DEFAULT ''",
        "cancel_requested": "BOOLEAN DEFAULT FALSE",
        "started_at": "TIMESTAMP",
        "finished_at": "TIMESTAMP",
    },
}


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# Indexes create_all() will not add to pre-existing tables. Raw
# CREATE INDEX IF NOT EXISTS works on both SQLite and Postgres;
# the partial unique index mirrors models.Run.__table_args__ (one
# active run per claim).
_ADDITIVE_INDEXES = (
    ("claims", "CREATE INDEX IF NOT EXISTS ix_claims_paper_id "
               "ON claims (paper_id)"),
    ("artifacts", "CREATE INDEX IF NOT EXISTS ix_artifacts_claim_id "
                  "ON artifacts (claim_id)"),
    ("runs", "CREATE INDEX IF NOT EXISTS ix_runs_claim_id "
             "ON runs (claim_id)"),
    ("runs", "CREATE INDEX IF NOT EXISTS ix_runs_status "
             "ON runs (status)"),
    ("runs", "CREATE UNIQUE INDEX IF NOT EXISTS "
             "uq_runs_one_active_per_claim ON runs (claim_id) "
             "WHERE status IN ('queued', 'running')"),
)

_log = logging.getLogger(__name__)


def _is_duplicate_column(exc) -> bool:
    message = str(getattr(exc, "orig", exc)).lower()
    return ("duplicate column" in message or "already exists" in message
            or "duplicate_column" in message)


def _migrate_additive():
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    with engine.begin() as conn:
        for table, columns in _ADDITIVE_COLUMNS.items():
            if table not in tables:
                continue
            existing = {c["name"] for c in inspector.get_columns(table)}
            for name, ddl in columns.items():
                if name in existing:
                    continue
                # Savepoint per column: a concurrent migrator may add
                # the same column between inspect and ALTER (and on
                # Postgres a failed statement otherwise poisons the
                # whole transaction). Duplicate-column is success.
                try:
                    with conn.begin_nested():
                        conn.execute(text(
                            f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"))
                except SQLAlchemyError as exc:
                    if not _is_duplicate_column(exc):
                        raise
        # Backfill mode from the legacy experiment alias: rows written
        # before `mode` existed carry the real value only there, and
        # the additive default ('auto') would otherwise shadow it.
        if "runs" in tables:
            columns = {c["name"] for c in inspector.get_columns("runs")}
            # `mode` may have just been added above.
            columns |= set(_ADDITIVE_COLUMNS["runs"])
            if {"mode", "experiment"} <= columns:
                conn.execute(text(
                    "UPDATE runs SET mode = CASE "
                    "WHEN experiment = 'demo' THEN 'sample' "
                    "ELSE experiment END "
                    "WHERE (mode IS NULL OR mode = '' OR mode = 'auto') "
                    "AND experiment IS NOT NULL AND experiment <> '' "
                    "AND experiment <> 'auto'"))
                conn.execute(text(
                    "UPDATE runs SET experiment = mode "
                    "WHERE (experiment IS NULL OR experiment = '') "
                    "AND mode IS NOT NULL AND mode <> ''"))
        for table, ddl in _ADDITIVE_INDEXES:
            if table not in tables:
                continue
            try:
                with conn.begin_nested():
                    conn.execute(text(ddl))
            except IntegrityError:
                # Pre-existing duplicate active runs for one claim:
                # do not crash startup (or delete user runs) over it.
                # The index is retried on every startup and lands
                # once the duplicates reach a terminal state; the
                # router pre-checks still guard new runs meanwhile.
                _log.warning(
                    "could not create %s: duplicate active runs exist; "
                    "will retry on next startup", ddl.split("EXISTS ", 1)[-1].split()[0])


def _init_db_once():
    from . import models  # noqa: F401
    Base.metadata.create_all(bind=engine)
    _migrate_additive()


def init_db(retries=None, retry_seconds=None):
    """Create/migrate tables, retrying while the DB comes up.

    Under docker-compose the backend can start before Postgres accepts
    connections; a single failed connect would crash-loop the service
    until the database happened to win the race.  Retry OperationalError
    with a capped linear backoff (RRE_DB_CONNECT_RETRIES /
    RRE_DB_CONNECT_RETRY_SECONDS), then re-raise the last error.
    """
    if retries is None:
        retries = getattr(settings, "db_connect_retries", 10)
    if retry_seconds is None:
        retry_seconds = getattr(settings, "db_connect_retry_seconds", 1.0)
    try:
        attempts = int(retries)
        if isinstance(retries, bool) or not math.isfinite(float(retries)):
            attempts = 10
    except (TypeError, ValueError, OverflowError):
        attempts = 10
    attempts = max(1, min(attempts, 100))
    try:
        retry_seconds = float(retry_seconds)
        if not math.isfinite(retry_seconds):
            retry_seconds = 1.0
    except (TypeError, ValueError, OverflowError):
        retry_seconds = 1.0
    retry_seconds = max(0.0, min(retry_seconds, 60.0))
    for attempt in range(1, attempts + 1):
        try:
            _init_db_once()
            return
        except OperationalError:
            if attempt >= attempts:
                raise
            engine.dispose()  # drop half-open pooled connections
            time.sleep(min(float(retry_seconds) * attempt, 10.0))


RECOVERY_NOTE = ("Run interrupted by a server restart before it finished; "
                 "marked failed on startup. Retry the run to execute it "
                 "again.")


def recover_interrupted_runs(db=None) -> int:
    """Fail queued/running runs left over from a previous process.

    The job queue is in-process, so after a restart nothing will ever
    pick those runs up again: without this they would sit in
    queued/running forever and block retries (409) and batch runs.
    Called once from the app lifespan, never during normal operation.
    Returns how many runs were recovered.
    """
    from .models import Run

    own_session = db is None
    if own_session:
        db = SessionLocal()
    try:
        stale = (db.query(Run)
                 .filter(Run.status.in_(("queued", "running")))
                 .order_by(Run.id).all())
        now = datetime.now(timezone.utc)
        for run in stale:
            run.status = "failed"
            run.cancel_requested = False
            run.finished_at = now
            run.notes = (f"{run.notes}\n{RECOVERY_NOTE}".strip()
                         if run.notes else RECOVERY_NOTE)
            run.logs = (f"{run.logs}\n[recovery] {RECOVERY_NOTE}".strip()
                        if run.logs else f"[recovery] {RECOVERY_NOTE}")
            progress = dict(run.progress or {})
            progress["percent"] = 100
            progress["current_seed"] = None
            progress["last_activity_at"] = now.isoformat()
            run.progress = progress
        if stale:
            db.commit()
        return len(stale)
    finally:
        if own_session:
            db.close()
