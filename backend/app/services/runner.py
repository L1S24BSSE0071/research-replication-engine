"""Execution runner: sandboxed subprocess or Docker, per seed.

Local sandbox: separate process group (killable on timeout/cancel),
CPU/memory rlimits on POSIX, scrubbed environment, optional network
blocking via a sitecustomize socket guard, hard timeout, captured logs.
Docker path (when a daemon is reachable): builds the pinned image from
the generated Dockerfile/requirements and runs each seed in a container
with --network none unless network is explicitly allowed.

Seeds run concurrently, bounded by settings.max_parallel_seeds (default
3): local seeds each get their own cwd/guard dir under the workdir,
Docker seeds are separate containers, author-code seeds get per-seed
repo copies (see author_code). Results and logs are returned grouped in
seed input order regardless of completion order. Docker images are
built in two layers: a deps image tagged by requirements alone
(shared across runs/claims, pip cache mount when buildx is
available -- classic-builder fallback without it otherwise,
per-tag build lock so concurrent runs build it once) and a thin
per-script image on top.
Both are kept for reuse (never removed), so repeat runs skip the
build.  Infrastructure failures (build timeout/failure, daemon
unreachable, base-image pull failure, every seed dying in the
docker CLI) raise ExecutionInfraError: they say nothing about the
paper and must end the run failed with no verdict, never as a
Not Reproducible finding.

Dataset cache: seeds/runs share one cache so fetch_*/NSL-KDD/CIFAR
downloads happen once, not per seed.  Docker seeds mount the named
volume rre-dataset-cache; local seeds get SCIKIT_LEARN_DATA (honoured
by sklearn.datasets.get_data_home, hence by the NSL-KDD loader and
fetch_* loaders) plus RRE_DATASET_CACHE (read by the CIFAR template)
pointing at a directory under settings.workspace_dir.  The cache is
writable by experiment code -- the NSL-KDD loader's per-load SHA-256
check protects that dataset; fetch_* loaders trust their cache as
before, so treat the volume/dir as experiment-writable state, not as
trusted input for anything else.

Progress callback contract:
    on_progress(done, seed, stage, seed_statuses=None, log_line=None)
``done`` = seeds finished (done+failed), ``stage`` is a stage string
("building environment", "running", "running (docker)",
"running author code", "obtaining author code", ...),
``seed_statuses`` is a snapshot [{seed, status, value}] with status in
pending|running|done|failed, and ``log_line`` is a log chunk to persist
incrementally. Callbacks are serialised (never concurrent) so a DB
session behind the callback is safe. Legacy 3-arg callbacks still work.

Metric contract: the experiment prints a JSON line
{"seed": int, "metric": str, "value": float}; the last parseable such
line wins. Author code that prints e.g. "accuracy: 0.93" is also parsed.
"""
import hashlib
import math
import inspect
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from ..config import settings
from .claim_values import is_ratio_metric, normalise_metric

_NETBLOCK = '''
import socket as _socket
_orig = _socket.socket
class _Blocked(_orig):
    def connect(self, *a, **k):
        raise OSError("Network access is disabled for this replication run "
                      "(allow_network=false)")
    def connect_ex(self, *a, **k):
        raise OSError("Network access is disabled for this replication run "
                      "(allow_network=false)")
_socket.socket = _Blocked
'''


def docker_available() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        proc = subprocess.run(["docker", "info"], capture_output=True,
                              text=True, timeout=10)
        return proc.returncode == 0
    except Exception:
        return False


class ExecutionInfraError(Exception):
    """Execution infrastructure failed; no verdict may be issued.

    Docker build timeout/failure, daemon unreachable mid-run, base
    image pull failure, or every seed dying inside the docker CLI:
    none of these is evidence about the paper, so the pipeline ends
    the run ``failed`` with an empty verdict (same class as the LLM
    infra failures).  ``stage`` names the pipeline stage that was
    active ("building" / "running") for the stage timeline.
    """

    def __init__(self, message, stage="building"):
        super().__init__(message)
        self.stage = stage


def _content_tag(prefix, *parts) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update((part or "").encode("utf-8"))
        digest.update(b"\0")
    return prefix + digest.hexdigest()[:16]


def docker_deps_tag(deps_dockerfile: str, requirements: str) -> str:
    """Tag for the shared dependencies image.

    Keyed by the deps Dockerfile + requirements ONLY -- never the
    experiment script.  The old tag hashed the script too, so every
    claim (and every template tweak, e.g. 300->100 trees) missed
    the cache and concurrent claims each ran a full pip install of
    scikit-learn/numpy/pandas at the same time; one such build hit
    the 20-minute timeout live.  Same requirements -> same deps
    image, built once, reused by every later run.
    """
    return _content_tag("rre-deps-", deps_dockerfile, requirements)


def docker_image_tag(deps_tag: str, script_source: str) -> str:
    """Tag for the thin per-script image layered on the deps image."""
    return _content_tag("rre-experiment-", deps_tag, script_source)


# Numeric grammar for author-code output: optional sign, leading-dot
# decimals (".93"), trailing-dot ("93."), and exponents ("9.32e1",
# "1.2e-3") -- the old \d+(\.\d+)? captured "93" out of ".93" and
# "1.2" out of "1.2e3".
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def _convert_value(value, metric_name, pct=False):
    """Finite float for *value*, percent-converted for ratio metrics.

    Booleans are rejected (JSON true is not a reproduced 1.0), as are
    non-numbers and non-finite values.  Percent conversion applies
    only to ratio metrics: "accuracy = 93.2%" and a bare ratio value
    with magnitude above 1 mean 0.932, but RMSE/MAE/MSE (and any other
    non-ratio metric) keep their raw magnitude -- an RMSE of 12.5 is
    12.5, not 0.125.
    """
    if isinstance(value, bool):
        return None
    pct = bool(pct)
    if isinstance(value, str):
        text = value.strip()
        if text.endswith("%"):
            pct, text = True, text[:-1].strip()
        if not re.fullmatch(_NUMBER, text):
            return None
        value = text
    if not isinstance(value, (int, float, str)):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(out):
        return None
    if is_ratio_metric(metric_name) and (pct or abs(out) > 1.0):
        out /= 100.0
    return out if math.isfinite(out) else None


def _metric_family_and_average(name: str):
    """(family, explicit average) for f1/precision/recall variants."""
    normalised = normalise_metric(name)
    tokens = normalised.split("-") if normalised else []
    family = next((f for f in ("f1", "precision", "recall")
                   if f in tokens
                   or (f == "f1" and any(t.startswith("f1")
                                         for t in tokens))), None)
    average = next((t for t in tokens
                    if t in ("macro", "weighted", "micro")), "")
    return family, average


def _metric_matches(payload_metric: str, claim_metric: str) -> bool:
    """Whether a JSON metric line is the claimed metric's result.

    Generated experiments print the canonical averaging variant they
    computed (``f1-macro``, ``precision-weighted``) while the claim
    usually names the bare family (``f1-score``, ``precision``): a
    bare claim accepts any averaging variant of its family.  A claim
    that explicitly states an average (``f1-macro``) accepts only that
    average, so a weighted-F1 line is never judged as macro-F1.
    """
    if normalise_metric(payload_metric) == normalise_metric(claim_metric):
        return True
    payload_family, payload_avg = _metric_family_and_average(payload_metric)
    claim_family, claim_avg = _metric_family_and_average(claim_metric)
    if payload_family is None or payload_family != claim_family:
        return False
    return not claim_avg or payload_avg == claim_avg


def parse_metric_output(stdout: str, metric: str = ""):
    """Extract metric value from experiment stdout, or None.

    Only finite values count (a NaN/Inf "result" is a failed seed,
    never a number that reaches the verdict).  The JSON contract line
    wins over free-text "accuracy: 0.93" output; both paths apply the
    same ratio percent conversion (see _convert_value).
    """
    for line in reversed((stdout or "").strip().splitlines()):
        line = line.strip()
        try:
            payload = json.loads(line)
        except (ValueError, TypeError):
            continue
        if not isinstance(payload, dict) or "value" not in payload:
            continue
        payload_metric = payload.get("metric")
        if metric and isinstance(payload_metric, str) and payload_metric \
                and not _metric_matches(payload_metric, metric):
            continue  # a different metric's JSON line is not this result
        value = _convert_value(payload["value"],
                               metric or payload_metric or "")
        if value is not None:
            return value
    # Fallback: "accuracy: 0.93" / "accuracy = 93.2%" style author output.
    # JSON lines naming a different metric are removed first, so the
    # text patterns cannot resurrect a value the JSON pass rejected
    # (e.g. capture a "f1-micro" line's value for an "f1-macro" claim
    # via the bare "f1" pattern).
    fallback_text = stdout or ""
    if metric:
        kept = []
        for line in fallback_text.splitlines():
            try:
                payload = json.loads(line.strip())
            except (ValueError, TypeError):
                payload = None
            if isinstance(payload, dict) \
                    and isinstance(payload.get("metric"), str) \
                    and payload["metric"] \
                    and not _metric_matches(payload["metric"], metric):
                continue
            kept.append(line)
        fallback_text = "\n".join(kept)
    names = [metric] if metric else []
    names += ["accuracy", "f1", "precision", "recall", "auc",
              "rmse", "mae", "mse"]
    for name in dict.fromkeys(n for n in names if n):
        # Word-boundary metric name: "inaccuracy"/"accuracyy" must not
        # match "accuracy", and a variant suffix ("BLEU-4", "mAP@0.5")
        # must not let the base name capture the suffix number (4, 0.5)
        # as the value.  Hyphens/underscores/spaces inside the name are
        # interchangeable ("f1-score" ~ "f1_score" ~ "f1 score").
        name_pat = r"[-_ ]".join(
            re.escape(part) for part in re.split(r"[-_ ]", name.strip()))
        pattern = re.compile(
            r"(?<![A-Za-z0-9_])" + name_pat +
            r"(?![A-Za-z0-9_]|[-@]\d)"
            # Separator (" of ", " = ", " (test): ") may not swallow a
            # digit, nor the sign/dot that starts the number itself.
            r"(?:(?![+-](?:\d|\.\d)|\.\d)[^\d\n]){0,20}?"
            r"(" + _NUMBER + r")(?!\d|\.\d)"
            r"(?:\s*(%|percent\b))?",
            re.IGNORECASE)
        matches = pattern.findall(fallback_text)
        for raw, pct in reversed(matches):
            value = _convert_value(raw, name, pct=bool(pct))
            if value is not None:
                return value
    return None


def _cpu_seconds_limit(timeout=None) -> int:
    """RLIMIT_CPU for a seed: never below its wall-clock timeout.

    The settings default (600s) would otherwise kill a local seed
    whose timeout was scaled up for a heavy dataset (e.g. NSL-KDD at
    1200s) long before the wall-clock deadline -- single-threaded
    fits burn ~1 CPU-second per wall second.  The bound stays
    proportional to the already-authorised per-seed timeout.
    """
    cpu = int(settings.cpu_seconds_limit)
    if timeout:
        cpu = max(cpu, int(timeout) + 60)
    return cpu


def _limits_preexec(timeout=None):
    try:
        import resource
        cpu = _cpu_seconds_limit(timeout)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 5))
        mem = settings.memory_limit_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
    except Exception:
        pass
    os.setsid()


# Shared dataset cache (see module docstring).  Docker: named volume
# mounted at DATASET_CACHE_MOUNT in every seed container.  Local: a
# directory under settings.workspace_dir, i.e. outside the per-run
# workdir, so it survives across seeds *and* runs (author-code seeds
# pass their per-seed repo copy as workdir, so deriving the cache
# from workdir would not share anything there).
DATASET_CACHE_VOLUME = "rre-dataset-cache"
DATASET_CACHE_MOUNT = "/rre-dataset-cache"


def dataset_cache_dir() -> str:
    """Local shared dataset-cache directory (created on demand)."""
    path = os.path.abspath(os.path.join(settings.workspace_dir,
                                        "dataset-cache"))
    os.makedirs(path, exist_ok=True)
    return path


def _scrubbed_env(workdir: str, allow_network: bool, seed: int,
                  cwd: str = None) -> dict:
    # HOME stays at the run workdir; the dataset cache is shared via
    # SCIKIT_LEARN_DATA / RRE_DATASET_CACHE (module docstring).  If the
    # shared dir cannot be created (read-only workspace), fall back to
    # a per-workdir cache rather than failing the seed.
    run_dir = cwd or workdir
    try:
        cache_dir = dataset_cache_dir()
    except OSError:
        cache_dir = os.path.join(workdir, "dataset-cache")
        os.makedirs(cache_dir, exist_ok=True)
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": workdir,
        "SCIKIT_LEARN_DATA": cache_dir,
        "RRE_DATASET_CACHE": cache_dir,
        "TMPDIR": run_dir,
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "RRE_SEED": str(seed),
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    }
    if not allow_network:
        env["PYTHONPATH"] = os.path.join(run_dir, "_rre_guard")
    return env


# Retained stdout/stderr tail per seed.  Output is drained continuously
# (a chatty experiment cannot deadlock on a full pipe or grow server
# memory without bound); the metric line is printed last, so the tail
# is what parsing needs.  Logs only ever keep the last ~1.5k chars.
_CAPTURE_LIMIT = 1_000_000
_KILL_GRACE_SECONDS = 10.0


class _TailCapture:
    """Thread-safe bounded tail of a byte stream."""

    def __init__(self, limit=_CAPTURE_LIMIT):
        self._limit = limit
        self._chunks = deque()
        self._size = 0
        self._lock = threading.Lock()

    def append(self, chunk: bytes):
        with self._lock:
            self._chunks.append(chunk)
            self._size += len(chunk)
            while self._size > self._limit and len(self._chunks) > 1:
                self._size -= len(self._chunks.popleft())
            if self._size > self._limit:  # one oversized chunk
                only = self._chunks[0][-self._limit:]
                self._chunks[0] = only
                self._size = len(only)

    def text(self) -> str:
        with self._lock:
            data = b"".join(self._chunks)
        return data.decode("utf-8", errors="replace")


def _drain(stream, capture: _TailCapture):
    try:
        while True:
            chunk = stream.read1(65536)
            if not chunk:
                return
            capture.append(chunk)
    except Exception:
        return


def _wait_bounded(proc, timeout, should_cancel, kill):
    """Wait for *proc* with bounded capture and bounded post-kill waits.

    Returns (returncode, stdout, stderr, timed_out, cancelled).  The
    old communicate() calls were unbounded twice over: they buffered
    all output in memory, and the post-kill communicate() could hang
    forever if a grandchild escaped the process group while holding
    the stdout pipe open.  Here every wait has a deadline; output
    captured so far is returned even if a pipe never closes.
    """
    if getattr(proc, "stdout", None) is None \
            or getattr(proc, "stderr", None) is None \
            or not hasattr(proc, "poll"):
        # No pipes to drain (test doubles): poll communicate(), but
        # keep the post-kill wait bounded all the same.
        def _decode(x):
            return x.decode("utf-8", "replace") \
                if isinstance(x, bytes) else (x or "")

        def _bounded_communicate():
            try:
                out, err = proc.communicate(
                    timeout=_KILL_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                return "", ""
            return _decode(out), _decode(err)

        deadline = time.monotonic() + max(float(timeout), 0.0)
        while True:
            try:
                out, err = proc.communicate(
                    timeout=min(1.0, max(deadline - time.monotonic(),
                                         0.01)))
                return proc.returncode, _decode(out), _decode(err), \
                    False, False
            except subprocess.TimeoutExpired:
                if should_cancel and should_cancel():
                    kill(proc)
                    out, err = _bounded_communicate()
                    return proc.returncode, out, err, False, True
                if time.monotonic() >= deadline:
                    kill(proc)
                    out, err = _bounded_communicate()
                    return proc.returncode, out, err, True, False
    out_cap, err_cap = _TailCapture(), _TailCapture()
    threads = [threading.Thread(target=_drain, args=(stream, cap),
                                daemon=True)
               for stream, cap in ((proc.stdout, out_cap),
                                   (proc.stderr, err_cap)) if stream]
    for t in threads:
        t.start()
    deadline = time.monotonic() + max(float(timeout), 0.0)
    timed_out = cancelled = False
    while proc.poll() is None:
        now = time.monotonic()
        if should_cancel and should_cancel():
            cancelled = True
            break
        if now >= deadline:
            timed_out = True
            break
        time.sleep(min(0.1, max(deadline - now, 0.01)))
    if timed_out or cancelled:
        kill(proc)
        grace_deadline = time.monotonic() + _KILL_GRACE_SECONDS
        while proc.poll() is None and time.monotonic() < grace_deadline:
            time.sleep(0.05)
    # Bounded join: a surviving grandchild holding a pipe must not
    # stall the seed (or the server) past this point.
    join_deadline = time.monotonic() + 2.0
    for t in threads:
        t.join(timeout=max(join_deadline - time.monotonic(), 0.0))
    return (proc.returncode, out_cap.text(), err_cap.text(),
            timed_out, cancelled)


def _run_local(argv, workdir, timeout, allow_network, seed, should_cancel,
               cwd=None):
    """Run one seed locally; return (returncode, stdout, stderr, timed_out).

    ``cwd`` is the per-seed working directory (defaults to workdir); the
    network guard lives inside it, so concurrent seeds never race on it.
    """
    run_dir = cwd or workdir
    os.makedirs(run_dir, exist_ok=True)
    if not allow_network:
        guard_dir = os.path.join(run_dir, "_rre_guard")
        os.makedirs(guard_dir, exist_ok=True)
        with open(os.path.join(guard_dir, "sitecustomize.py"), "w") as fh:
            fh.write(_NETBLOCK)
    proc = subprocess.Popen(
        argv, cwd=run_dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env=_scrubbed_env(workdir, allow_network, seed, cwd),
        preexec_fn=(lambda: _limits_preexec(timeout))
        if os.name == "posix" else None)
    try:
        rc, out, err, timed_out, cancelled = _wait_bounded(
            proc, timeout, should_cancel, _kill)
        if cancelled:
            err += "\n[cancelled]"
        return rc, out, err, timed_out
    except Exception:
        _kill(proc)
        raise


def _kill(proc):
    """Kill *proc* and, only when it leads its own process group
    (start_new_session / setsid), that group.  Never signal a group
    we share: if the child somehow runs in our own group, killing
    the group would kill the server itself."""
    try:
        if os.name == "posix":
            pgid = os.getpgid(proc.pid)
            if pgid == proc.pid and pgid != os.getpgrp():
                os.killpg(pgid, signal.SIGKILL)
                return
        proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _kill_docker(proc, container_name):
    """Stop the seed's container, then kill only the docker CLI's
    own process group.  Killing the CLI alone leaves the container
    running (it is not a child of the CLI), so the named container
    is stopped explicitly first."""
    try:
        subprocess.run(["docker", "kill", container_name],
                       capture_output=True, text=True, timeout=15)
    except Exception:
        pass
    _kill(proc)


# ---------------------------------------------------------- progress emit
def emit_progress(on_progress, done, seed, stage, seed_statuses=None,
                  log_line=None):
    """Call on_progress with the extended contract (3-arg legacy safe)."""
    if on_progress is None:
        return
    try:
        params = inspect.signature(on_progress).parameters
        extended = ("seed_statuses" in params or "log_line" in params
                    or any(p.kind == inspect.Parameter.VAR_KEYWORD
                           for p in params.values()))
    except (TypeError, ValueError):
        extended = True
    if extended:
        on_progress(done, seed, stage, seed_statuses=seed_statuses,
                    log_line=log_line)
    else:
        on_progress(done, seed, stage)


def initial_seed_statuses(seeds):
    return [{"seed": int(seed), "status": "pending", "value": None}
            for seed in seeds]


def _max_parallel(max_parallel, count):
    if max_parallel is None:
        max_parallel = getattr(settings, "max_parallel_seeds", 3)
    return max(1, min(int(max_parallel), max(count, 1)))


def run_seeds_parallel(seeds, run_one, stage, on_progress=None,
                       should_cancel=None, max_parallel=None,
                       cancel_log_prefix="[runner]"):
    """Run ``run_one(index, seed) -> (value|None, log_text)`` concurrently.

    Bounded by max_parallel (default settings.max_parallel_seeds=3).
    Returns (results, seed_logs, seed_statuses): results [{seed, value}]
    for successful seeds and per-seed log chunks, both in seed input
    order. Progress callbacks are serialised under a lock. Seeds that
    never start because of cancellation stay "pending".
    """
    seeds = list(seeds)
    statuses = initial_seed_statuses(seeds)
    results_by_index = {}
    logs_by_index = {}
    lock = threading.Lock()
    finished = [0]

    def snapshot():
        return [dict(s) for s in statuses]

    def emit(seed, log_line=None):
        # Caller holds lock (or is the only thread): serialised callbacks.
        emit_progress(on_progress, finished[0], seed, stage,
                      seed_statuses=snapshot(), log_line=log_line)

    def worker(index, seed):
        if should_cancel and should_cancel():
            with lock:
                logs_by_index[index] = (
                    f"{cancel_log_prefix} cancelled before seed {seed}")
                emit(seed, log_line=logs_by_index[index])
            return
        with lock:
            statuses[index]["status"] = "running"
            emit(seed)
        try:
            value, log_text = run_one(index, seed)
        except Exception as exc:  # one seed failing must not kill the rest
            value, log_text = None, f"[seed {seed}] runner error: {exc}"
        with lock:
            logs_by_index[index] = log_text
            if value is not None:
                statuses[index].update(status="done", value=value)
                results_by_index[index] = {"seed": int(seed), "value": value}
            else:
                statuses[index].update(status="failed", value=None)
            finished[0] += 1
            emit(seed, log_line=log_text)

    if seeds:
        workers = _max_parallel(max_parallel, len(seeds))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda pair: worker(*pair), enumerate(seeds)))
    results = [results_by_index[i] for i in sorted(results_by_index)]
    seed_logs = [logs_by_index[i] for i in sorted(logs_by_index)]
    return results, seed_logs, snapshot()


# ------------------------------------------------------------------ docker
# Fork-bomb / runaway-process ceiling inside a seed container.
DOCKER_PIDS_LIMIT = 256

# Per-image build locks: concurrent runs needing the same deps (or
# script) image serialise on the tag, so exactly one of them builds
# and the rest find it cached on re-inspect.  Without this, three
# claims run at once each started a full pip install of the same
# requirements and thrashed each other into the build timeout.
_BUILD_LOCKS = {}
_BUILD_LOCKS_GUARD = threading.Lock()


def _build_lock(tag):
    with _BUILD_LOCKS_GUARD:
        return _BUILD_LOCKS.setdefault(tag, threading.Lock())


# BuildKit needs the buildx CLI plugin; the docker CLI copied into
# the backend image (docker:27-cli) ships without it, so forcing
# DOCKER_BUILDKIT=1 there failed every build instantly: "ERROR:
# BuildKit is enabled but the buildx component is missing or
# broken" (live Run #70).  Probe `docker buildx version` once per
# process, lazily at the first real build (cached images need no
# builder at all); without buildx, build with the classic builder
# and a Dockerfile stripped of BuildKit-only syntax.
_BUILDX_AVAILABLE = None
_BUILDX_LOCK = threading.Lock()


def _buildx_available():
    """True iff `docker buildx version` works; probed once, cached."""
    global _BUILDX_AVAILABLE
    with _BUILDX_LOCK:
        if _BUILDX_AVAILABLE is None:
            try:
                proc = subprocess.run(
                    ["docker", "buildx", "version"],
                    capture_output=True, text=True, timeout=30)
                _BUILDX_AVAILABLE = proc.returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                _BUILDX_AVAILABLE = False
        return _BUILDX_AVAILABLE


# BuildKit-only Dockerfile syntax this codebase can emit (audited:
# the pip cache mount in environment.deps_dockerfile is the only
# instance; COPY --from in backend/Dockerfile is classic-builder
# legal, and no heredocs / # syntax= directives are generated).
# Stripping is generic over the flag forms so a future mount or
# --network/--security/--device/--link/--exclude flag degrades to
# a classic build instead of failing on a buildx-less CLI.
_BUILDKIT_FLAG_RE = re.compile(
    r"^(\s*(?:RUN|COPY|ADD)\s+(?:--[\w-]+(?:=\S+)?\s+)*?)"
    r"--(?:mount|network|security|device|link|exclude)"
    r"(?:=\S+)?\s+",
    re.IGNORECASE)


def _strip_buildkit_syntax(dockerfile_text):
    """Classic-builder variant of a generated Dockerfile.

    Drops the `# syntax=` parser directive and BuildKit-only
    instruction flags.  A pip install that lost its cache mount
    gets --no-cache-dir so wheels do not bloat the image layer.
    """
    out_lines = []
    for line in (dockerfile_text or "").splitlines():
        if re.match(r"\s*#\s*syntax\s*=", line, re.IGNORECASE):
            continue
        stripped_mount = False
        while True:
            new_line, count = _BUILDKIT_FLAG_RE.subn(r"\1", line)
            if not count:
                break
            stripped_mount = True
            line = new_line
        if stripped_mount and "--no-cache-dir" not in line:
            line = re.sub(r"\bpip3?\s+install\b",
                          lambda m: m.group(0) + " --no-cache-dir",
                          line, count=1)
        out_lines.append(line)
    return "\n".join(out_lines) + "\n"


# Docker CLI / daemon failure signatures: the experiment never ran,
# so these are infrastructure failures, not paper findings.
_DAEMON_ERROR_PATTERNS = (
    "cannot connect to the docker daemon",
    "error during connect",
    "permission denied while trying to connect",
    "is the docker daemon running",
    "docker daemon is not running",
)
_BUILDX_ERROR_PATTERNS = (
    "buildx component is missing",
    "buildx is not installed",
    "unknown command: docker buildx",
    "docker: 'buildx' is not a docker command",
)
_PULL_ERROR_PATTERNS = (
    "failed to resolve reference",
    "manifest unknown",
    "pull access denied",
    "repository does not exist",
    "error pulling image",
    "failed to pull",
    "i/o timeout",
    "tls handshake timeout",
    "temporary failure in name resolution",
    "network is unreachable",
)


def _classify_docker_error(text):
    """'daemon' | 'pull' | 'buildx' | None for docker CLI text."""
    lowered = (text or "").lower()
    if any(p in lowered for p in _BUILDX_ERROR_PATTERNS):
        return "buildx"
    if any(p in lowered for p in _DAEMON_ERROR_PATTERNS):
        return "daemon"
    if any(p in lowered for p in _PULL_ERROR_PATTERNS):
        return "pull"
    return None


def _docker_guidance(kind):
    if kind == "daemon":
        return ("Check that Docker is running (Docker Desktop / the "
                "docker daemon) and re-run.")
    if kind == "buildx":
        return ("The docker CLI has no working buildx plugin; the "
                "classic-builder fallback was already attempted. "
                "Install docker-buildx-plugin (or use a docker CLI "
                "that bundles it) and re-run.")
    if kind == "pull":
        return ("Check network access to the image registry (or "
                "pre-pull the base image with `docker pull "
                "python:3.12-slim`) and re-run.")
    return ("Check the build log tail above, fix the environment "
            "problem, and re-run; completed layers stay cached, so "
            "the retry resumes instead of starting over.")


def _log_tail(*texts, limit=1500):
    joined = "\n".join(t for t in texts if t and t.strip())
    return joined[-limit:] if joined else "(no build output captured)"


def _docker_seed(tag, seed, timeout, allow_network, metric, should_cancel):
    # Named container: timeout/cancel must be able to stop the
    # container itself, not just the docker CLI client.  Hardening:
    # no Linux capabilities, no privilege escalation via setuid
    # binaries, bounded process count, memory/CPU caps, and no
    # network unless explicitly allowed.
    container_name = f"rre-seed-{uuid.uuid4().hex[:12]}-{int(seed)}"
    argv = ["docker", "run", "--rm", "--name", container_name,
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges:true",
            "--pids-limit", str(DOCKER_PIDS_LIMIT),
            "--network", "bridge" if allow_network else "none",
            # Shared dataset cache across seeds/runs (module
            # docstring): without it every container re-downloads
            # e.g. NSL-KDD's 19 MB before fitting anything.
            "-v", f"{DATASET_CACHE_VOLUME}:{DATASET_CACHE_MOUNT}",
            "-e", f"SCIKIT_LEARN_DATA={DATASET_CACHE_MOUNT}",
            "-e", f"RRE_DATASET_CACHE={DATASET_CACHE_MOUNT}",
            "--memory", f"{settings.memory_limit_mb}m",
            "--cpus", "2", tag, "--seed", str(seed)]
    popen_kwargs = {"stdout": subprocess.PIPE,
                    "stderr": subprocess.PIPE}
    if os.name == "posix":
        # Own session/process group: _kill can then signal exactly
        # this seed's CLI tree and nothing of the server's.
        popen_kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(argv, **popen_kwargs)
    except OSError as exc:
        raise ExecutionInfraError(
            f"Could not start the docker CLI for seed {seed}: {exc}. "
            + _docker_guidance("daemon"), stage="running")
    rc, out, err, timed_out, cancelled = _wait_bounded(
        proc, timeout, should_cancel,
        lambda p: _kill_docker(p, container_name))
    if cancelled:
        err += "\n[cancelled]"
    log = (f"[seed {seed}] rc={rc}" + (" TIMEOUT" if timed_out else "")
           + f"\n{(out or '')[-1000:]}\n{(err or '')[-1000:]}")
    # Docker CLI exit codes 125/126/127 mean the container never
    # ran (daemon/run error, command not executable/found in the
    # image); daemon-connect signatures say the same in words.
    # Either way the experiment produced no evidence.
    if not cancelled and (rc in (125, 126, 127)
                          or _classify_docker_error(err) == "daemon"):
        raise ExecutionInfraError(
            f"Docker could not run seed {seed} (docker CLI rc={rc}): "
            + _log_tail(err, limit=800) + " "
            + _docker_guidance("daemon"), stage="running")
    value = parse_metric_output(out, metric) if rc == 0 else None
    if value is None and rc == 0:
        log += f"\n[seed {seed}] no metric found in output"
    return value, log


def _derive_deps_dockerfile(dockerfile):
    """Deps-only Dockerfile from the standalone one.

    Drops the script copy + entrypoint lines; everything else
    (base image, requirements copy, pip install with cache mount)
    is the shared layer.  Only ever applied to Dockerfiles this
    codebase generated (environment.dockerfile).
    """
    kept = []
    for line in (dockerfile or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("COPY experiment.py") \
                or stripped.startswith("ENTRYPOINT") \
                or stripped.startswith("CMD"):
            continue
        kept.append(line)
    text = "\n".join(kept).strip() + "\n"
    return text


def _with_base_image(deps_dockerfile_text, base_image):
    """Swap the FROM line for a prebuilt base (backend image reuse)."""
    lines = deps_dockerfile_text.splitlines()
    for i, line in enumerate(lines):
        if line.strip().upper().startswith("FROM "):
            lines[i] = f"FROM {base_image}"
            break
    return "\n".join(lines) + "\n"


def _image_exists(tag):
    """True/False, or raise ExecutionInfraError if the daemon is gone.

    `docker image inspect` exits non-zero both for "no such image"
    and for "daemon unreachable"; only the stderr signature tells
    them apart, and treating a dead daemon as a cache miss just
    moves the failure into a long build.
    """
    try:
        proc = subprocess.run(["docker", "image", "inspect", tag],
                              capture_output=True, text=True, timeout=60)
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise ExecutionInfraError(
            f"Docker daemon did not answer `docker image inspect "
            f"{tag}`: {exc}. " + _docker_guidance("daemon"))
    if proc.returncode == 0:
        return True
    if _classify_docker_error(proc.stderr) == "daemon":
        raise ExecutionInfraError(
            "Docker daemon unreachable during image check: "
            + _log_tail(proc.stderr, limit=800) + " "
            + _docker_guidance("daemon"))
    return False


def _docker_build(tag, dockerfile_text, workdir, logs, emit,
                  should_cancel, what):
    """Build *tag* from *dockerfile_text* (stdin) or reuse it.

    Serialised per tag across concurrent runs; the build budget is
    settings.docker_build_timeout_seconds, independent of the
    per-seed timeout.  Every failure mode -- timeout, daemon down,
    base-image pull failure, pip failure -- raises
    ExecutionInfraError carrying the build log tail and retry
    guidance; none of them may become a verdict.
    """
    global _BUILDX_AVAILABLE
    with _build_lock(tag):
        if _image_exists(tag):
            line = f"[docker] reusing cached {what} image {tag} (build skipped)"
            logs.append(line)
            emit(0, None, "building environment", log_line=line)
            return
        build_timeout = int(settings.docker_build_timeout_seconds)
        use_buildkit = _buildx_available()
        if not use_buildkit:
            line = ("[docker] buildx not available; building with "
                    "the classic builder (DOCKER_BUILDKIT=0, "
                    "BuildKit-only Dockerfile syntax dropped)")
            logs.append(line)
            emit(0, None, "building environment", log_line=line)
        line = (f"[docker] building {what} image {tag} "
                f"(timeout {build_timeout}s) ...")
        logs.append(line)
        emit(0, None, "building environment", log_line=line)

        def _attempt(buildkit):
            text = dockerfile_text if buildkit else \
                _strip_buildkit_syntax(dockerfile_text)
            env = dict(os.environ,
                       DOCKER_BUILDKIT="1" if buildkit else "0")
            popen_kwargs = {"stdin": subprocess.PIPE,
                            "stdout": subprocess.PIPE,
                            "stderr": subprocess.PIPE, "env": env}
            if os.name == "posix":
                popen_kwargs["start_new_session"] = True
            try:
                proc = subprocess.Popen(
                    ["docker", "build", "-t", tag, "-f", "-", workdir],
                    **popen_kwargs)
            except OSError as exc:
                raise ExecutionInfraError(
                    f"Could not start the docker CLI to build {what} "
                    f"image {tag}: {exc}. "
                    + _docker_guidance("daemon"))

            def _feed_dockerfile():
                try:
                    proc.stdin.write(text.encode("utf-8"))
                    proc.stdin.close()
                except (BrokenPipeError, OSError, ValueError):
                    pass

            threading.Thread(target=_feed_dockerfile,
                             daemon=True).start()
            return _wait_bounded(proc, build_timeout, should_cancel,
                                 _kill)

        rc, out, err, timed_out, cancelled = _attempt(use_buildkit)
        if use_buildkit and rc != 0 and not timed_out \
                and not cancelled \
                and _classify_docker_error(err + out) == "buildx":
            # Probe said buildx works but the build disagrees
            # (broken plugin): remember that and retry once with
            # the classic builder instead of failing the run.
            with _BUILDX_LOCK:
                _BUILDX_AVAILABLE = False
            line = ("[docker] buildx reported missing/broken "
                    "despite the probe; retrying with the classic "
                    "builder (DOCKER_BUILDKIT=0)")
            logs.append(line)
            emit(0, None, "building environment", log_line=line)
            rc, out, err, timed_out, cancelled = _attempt(False)
        tail = _log_tail(out, err)
        if cancelled:
            line = f"[docker] build of {what} image {tag} cancelled"
            logs.append(line)
            emit(0, None, "building environment", log_line=line)
            # Pipeline maps a cancel-requested run to "cancelled"
            # before it looks at the exception type.
            raise ExecutionInfraError(line + ".", stage="building")
        if timed_out:
            line = (f"[docker] build of {what} image {tag} timed out "
                    f"after {build_timeout}s; build log tail:\n{tail}")
            logs.append(line)
            emit(0, None, "building environment", log_line=line)
            raise ExecutionInfraError(
                f"Docker build of the {what} image timed out after "
                f"{build_timeout}s (RRE_DOCKER_BUILD_TIMEOUT_SECONDS). "
                "This is an infrastructure failure, not a finding "
                "about the paper. " + _docker_guidance(None)
                + f"\nBuild log tail:\n{tail}")
        if rc != 0:
            kind = _classify_docker_error(err) \
                or _classify_docker_error(out)
            what_failed = {
                "daemon": "Docker daemon unreachable during build",
                "pull": "Base image pull failed during build",
                "buildx": "Docker buildx plugin missing/broken",
            }.get(kind, f"Docker build of the {what} image failed")
            line = (f"[docker] {what_failed} (rc={rc}); "
                    f"build log tail:\n{tail}")
            logs.append(line)
            emit(0, None, "building environment", log_line=line)
            raise ExecutionInfraError(
                f"{what_failed} (rc={rc}). This is an infrastructure "
                "failure, not a finding about the paper. "
                + _docker_guidance(kind)
                + f"\nBuild log tail:\n{tail}")
        line = f"[docker] built {what} image {tag}"
        logs.append(line)
        emit(0, None, "building environment", log_line=line)


def _docker_run(workdir, seeds, timeout, allow_network, metric,
                on_progress, should_cancel, logs, dockerfile=None,
                requirements=None, script_source="", max_parallel=None,
                deps_dockerfile=None):
    """Build (or reuse) deps + script images; run seeds in containers.

    Returns (results, seed_statuses, failed_stage|None).
    Infrastructure failures raise ExecutionInfraError instead of
    returning empty results: empty results used to be judged
    Not Reproducible, blaming the paper for a broken build.
    """
    statuses = initial_seed_statuses(seeds)

    def emit(done, seed, stage, log_line=None, snapshot=None):
        emit_progress(on_progress, done, seed, stage,
                      seed_statuses=snapshot or [dict(s) for s in statuses],
                      log_line=log_line)

    deps_text = deps_dockerfile or _derive_deps_dockerfile(dockerfile)
    # Prefer layering on an image that already carries the pinned
    # packages (compose points this at the backend image): the pip
    # step then finds everything satisfied and downloads nothing.
    # Only when that image is already on the daemon -- never pull
    # it, and fall back to the slim base when it is absent.
    base_image = (getattr(settings, "experiment_base_image", "")
                  or "").strip()
    if base_image:
        if _image_exists(base_image):
            deps_text = _with_base_image(deps_text, base_image)
            line = (f"[docker] layering deps on prebuilt base "
                    f"{base_image} (packages already installed)")
            logs.append(line)
            emit(0, None, "building environment", log_line=line)
        else:
            line = (f"[docker] prebuilt base {base_image} not on "
                    "this daemon; building deps from python:3.12-slim")
            logs.append(line)
            emit(0, None, "building environment", log_line=line)
    deps_tag = docker_deps_tag(deps_text, requirements)
    _docker_build(deps_tag, deps_text, workdir, logs, emit,
                  should_cancel, "deps")
    tag = docker_image_tag(deps_tag, script_source)
    script_text = (
        f"FROM {deps_tag}\n"
        "WORKDIR /experiment\n"
        "COPY experiment.py .\n"
        'ENTRYPOINT ["python", "experiment.py"]\n'
        'CMD ["--seed", "0"]\n')
    _docker_build(tag, script_text, workdir, logs, emit,
                  should_cancel, "experiment")

    infra_errors = []
    infra_lock = threading.Lock()

    def run_one(_i, seed):
        try:
            return _docker_seed(tag, seed, timeout, allow_network,
                                metric, should_cancel)
        except ExecutionInfraError as exc:
            with infra_lock:
                infra_errors.append(exc)
            return None, f"[seed {seed}] docker infrastructure error: {exc}"

    results, seed_logs, statuses = run_seeds_parallel(
        seeds, run_one, "running (docker)", on_progress=on_progress,
        should_cancel=should_cancel, max_parallel=max_parallel,
        cancel_log_prefix="[docker]")
    logs.extend(seed_logs)
    if not results and infra_errors \
            and len(infra_errors) >= len(seeds) \
            and not (should_cancel and should_cancel()):
        # Every seed died in the docker CLI: no experiment ran.
        raise infra_errors[0]
    return results, statuses, None


def run_experiment_detailed(script_source: str, seeds, timeout: int = 300,
                            workdir: str = None, use_docker: bool = False,
                            allow_network: bool = False, metric: str = "",
                            on_progress=None, should_cancel=None,
                            dockerfile: str = None, requirements: str = None,
                            deps_dockerfile: str = None,
                            extra_files: dict = None, max_parallel=None,
                            docker_checked_available: bool = None) -> dict:
    """Execute experiment across seeds. Returns results/logs/executor/notes.

    ``docker_checked_available`` lets the pipeline pass its one preflight
    docker check instead of probing the daemon again here.
    Infrastructure failures raise ExecutionInfraError (no verdict).
    """
    logs, notes = [], []
    seeds = list(seeds)
    own_tmp = workdir is None
    workdir = os.path.abspath(workdir) if workdir else tempfile.mkdtemp(prefix="rre-run-")
    os.makedirs(workdir, exist_ok=True)
    try:
        with open(os.path.join(workdir, "experiment.py"), "w", encoding="utf-8") as fh:
            fh.write(script_source)
        if dockerfile:
            with open(os.path.join(workdir, "Dockerfile"), "w") as fh:
                fh.write(dockerfile)
        if requirements is not None or dockerfile:
            # The deps Dockerfile COPYs requirements.txt; an absent
            # file would fail the build for a non-reason.
            with open(os.path.join(workdir, "requirements.txt"), "w") as fh:
                fh.write(requirements or "")
        for name, content in (extra_files or {}).items():
            path = os.path.join(workdir, name)
            os.makedirs(os.path.dirname(path) or workdir, exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(content)

        executor = "local-subprocess"
        if use_docker:
            available = (docker_available()
                         if docker_checked_available is None
                         else docker_checked_available)
            if available and dockerfile:
                executor = "docker"
                results, statuses, failed_stage = _docker_run(
                    workdir, seeds, timeout, allow_network, metric,
                    on_progress, should_cancel, logs, dockerfile=dockerfile,
                    requirements=requirements, script_source=script_source,
                    max_parallel=max_parallel,
                    deps_dockerfile=deps_dockerfile)
                return {"results": results, "logs": "\n".join(logs),
                        "executor": executor, "notes": notes,
                        "workdir": workdir, "seed_statuses": statuses,
                        "failed_stage": failed_stage}
            notes.append("Docker requested but no daemon reachable; "
                         "ran in local sandboxed subprocess instead.")
            logs.append("[runner] " + notes[-1])
            emit_progress(on_progress, 0, None, "building environment",
                          seed_statuses=initial_seed_statuses(seeds),
                          log_line=logs[-1])

        spawn_errors = []
        spawn_lock = threading.Lock()

        def run_one(index, seed):
            # Per-seed cwd: experiment.py stays shared/read-only in the
            # workdir; writes, TMPDIR and the network guard are isolated.
            seed_dir = os.path.join(workdir, f"seed-{index}-{seed}")
            os.makedirs(seed_dir, exist_ok=True)
            for name in (extra_files or {}):
                src = os.path.join(workdir, name)
                dst = os.path.join(seed_dir, name)
                os.makedirs(os.path.dirname(dst) or seed_dir, exist_ok=True)
                shutil.copyfile(src, dst)
            try:
                rc, out, err, timed_out = _run_local(
                    [sys.executable, os.path.join(workdir, "experiment.py"),
                     "--seed", str(seed)],
                    workdir, timeout, allow_network, seed, should_cancel,
                    cwd=seed_dir)
            except OSError as exc:
                # The interpreter itself could not start: infra, not
                # a paper finding (see ExecutionInfraError).
                with spawn_lock:
                    spawn_errors.append(exc)
                return None, f"[seed {seed}] could not start experiment: {exc}"
            log = (f"[seed {seed}] rc={rc}"
                   + (" TIMEOUT" if timed_out else "")
                   + f"\n{out[-1500:]}\n{err[-1500:]}")
            value = parse_metric_output(out, metric) if rc == 0 else None
            if value is None and rc == 0:
                log += f"\n[seed {seed}] no metric found in output"
            return value, log

        # Signal the building stage even for local runs so stage
        # visibility/percent advance before the first seed starts.
        emit_progress(on_progress, 0, None, "building environment",
                      seed_statuses=initial_seed_statuses(seeds))
        results, seed_logs, statuses = run_seeds_parallel(
            seeds, run_one, "running", on_progress=on_progress,
            should_cancel=should_cancel, max_parallel=max_parallel)
        logs.extend(seed_logs)
        if not results and spawn_errors \
                and len(spawn_errors) >= len(seeds) \
                and not (should_cancel and should_cancel()):
            raise ExecutionInfraError(
                "Could not start the experiment interpreter for any "
                f"seed: {spawn_errors[0]}. This is an infrastructure "
                "failure, not a finding about the paper; check the "
                "backend environment and re-run.", stage="running")
        return {"results": results, "logs": "\n".join(logs),
                "executor": executor, "notes": notes, "workdir": workdir,
                "seed_statuses": statuses, "failed_stage": None}
    finally:
        if own_tmp:
            shutil.rmtree(workdir, ignore_errors=True)


def run_experiment(script_source: str, seeds, timeout: int = 300, **kwargs) -> list:
    """Back-compat wrapper: [{seed, value}] for successful seeds."""
    return run_experiment_detailed(script_source, seeds, timeout=timeout,
                                   **kwargs)["results"]
