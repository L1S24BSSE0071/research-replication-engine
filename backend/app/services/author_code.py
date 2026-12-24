"""Author-code path: clone a found repository and run its experiment.

Detection: requirements.txt / pyproject.toml / setup.py / environment.yml
for dependencies; entrypoint candidates (train.py, main.py, run.py,
experiment.py, evaluate.py, scripts/*.py...) scored by name and by
argparse/seed handling. The entrypoint is invoked per seed with
`--seed N` when it appears to accept it, else with RRE_SEED env only.
Metric values are parsed from stdout (JSON contract or "accuracy: 0.93").

Source policy: https clone URLs only by default, and the host must
resolve exclusively to public IPs (no cloning from loopback/LAN/
metadata addresses).  SSH (git@host:path, ssh://), git:// and local
filesystem paths are accepted only when RRE_ALLOW_LOCAL_REPOS=1 --
they reach the operator's own machine/keys, so they are a trusted
single-user opt-in, never something a remote caller can choose.
Local copies and per-seed copies skip symlinks entirely and enforce
the repo size cap while copying, and an entrypoint override must
resolve to a real file inside the repo (no ".." escape, no symlink).

Honest limit: arbitrary research repos often need manual entrypoint /
argument configuration; the run config accepts entrypoint and repo_url
overrides, and failures are reported with captured logs rather than
silently graded.
"""
import os
import re
import shutil
import subprocess
import sys
from urllib.parse import urlsplit

from ..config import settings
from . import ingestion
from .redaction import redact_url, redact_url_text, safe_error_text
from .runner import (_run_local, emit_progress, initial_seed_statuses,
                     parse_metric_output, run_seeds_parallel)

_ENTRYPOINT_NAMES = ["train.py", "main.py", "run.py", "experiment.py",
                     "evaluate.py", "eval.py", "test.py", "reproduce.py",
                     "run_experiment.py", "model.py"]
_COPY_IGNORE = {".git", "__pycache__", "node_modules", ".venv"}
_SCP_LIKE = re.compile(r"^(?:[^@/:]+@)?([^/:]+):(.+)$")
_LOCAL_HINT = ("SSH and local repository paths are disabled; use an "
               "https:// clone URL, or set RRE_ALLOW_LOCAL_REPOS=1 on "
               "the server to allow them.")
# Adversarial-repo caps, enforced *while* copying/cloning (not after
# the disk is already full): total entries and directory depth for
# copies, entry count for clones, and a bounded stderr tail.
MAX_COPY_ENTRIES = 20_000
MAX_COPY_DEPTH = 40
MAX_CLONE_ENTRIES = 50_000
_MAX_CLONE_STDERR_CHARS = 4_000


def _allow_local() -> bool:
    return bool(getattr(settings, "allow_local_repos", False))


def _check_public_host(hostname, port):
    """Require every resolved address of *hostname* to be public."""
    if not hostname or hostname == "localhost" \
            or hostname.endswith(".localhost"):
        raise ValueError(
            "Repository host is not a public address; refusing to clone.")
    try:
        addresses = ingestion.resolve_hostname(hostname, port)
        for address in addresses:
            ingestion._check_public_ip(address)
    except ingestion.UrlFetchError as exc:
        raise ValueError(
            "Repository host does not resolve to a public address; "
            "refusing to clone.") from exc


def validate_repo_source(repo_url: str) -> str:
    """Validate a repo source; return its kind.

    Kinds: "https" (always allowed, public host required),
    "ssh"/"git"/"local" (only with RRE_ALLOW_LOCAL_REPOS=1).
    Raises ValueError with a caller-safe, credential-free message.
    """
    source = (repo_url or "").strip()
    if not source or len(source) > 2048 or source.startswith("-") \
            or any(ch.isspace() or ord(ch) < 0x20 for ch in source):
        raise ValueError(f"Unsupported repository URL: "
                         f"{redact_url(source)!r}")
    lowered = source.lower()
    if lowered.startswith("https://"):
        try:
            parts = urlsplit(source)
            port = parts.port
        except ValueError:
            raise ValueError("Unsupported repository URL (malformed).")
        if not parts.hostname or not parts.path.strip("/"):
            raise ValueError("Unsupported repository URL: an https "
                             "clone URL with a host and path is required.")
        if not _allow_local():
            _check_public_host(parts.hostname, port or 443)
        return "https"
    if lowered.startswith(("ssh://", "git://")):
        if not _allow_local():
            raise ValueError(_LOCAL_HINT)
        parts = urlsplit(source)
        if not parts.hostname or not parts.path.strip("/"):
            raise ValueError("Unsupported repository URL (malformed).")
        return "ssh" if lowered.startswith("ssh://") else "git"
    if "://" in source:
        # http://, file://, ext:: and every other transport: never.
        raise ValueError(
            "Unsupported repository URL: only https:// clone URLs are "
            "accepted by default. " + _LOCAL_HINT)
    if _SCP_LIKE.match(source) and not os.path.exists(source):
        # git@github.com:org/repo.git (a Windows drive path C:\... is
        # an existing local path, handled below, not scp syntax).
        if not _allow_local():
            raise ValueError(_LOCAL_HINT)
        return "ssh"
    # Anything else is treated as a local filesystem path.
    if not _allow_local():
        raise ValueError(_LOCAL_HINT)
    if not os.path.isdir(source):
        raise ValueError(
            "Local repository path is not a directory: "
            f"{safe_error_text(source)!r}")
    return "local"


def _safe_copytree(src: str, dest: str, max_bytes: int) -> int:
    """Copy *src* to *dest* skipping symlinks, enforcing caps
    *during* the copy: total bytes, total entries (files + dirs, so
    a many-tiny-files repo cannot exhaust inodes), and directory
    depth.  Returns bytes copied; removes the partial destination
    and raises ValueError when a cap is exceeded."""
    src_real = os.path.realpath(src)
    dest_real = os.path.realpath(dest)
    if dest_real == src_real or dest_real.startswith(src_real + os.sep):
        raise ValueError("Copy destination is inside the source tree.")
    total = 0
    entries = 0
    os.makedirs(dest, exist_ok=True)
    try:
        for root, dirs, files in os.walk(src):
            # Never descend into symlinked or ignored directories.
            dirs[:] = [d for d in dirs if d not in _COPY_IGNORE
                       and not os.path.islink(os.path.join(root, d))]
            rel_root = os.path.relpath(root, src)
            depth = 0 if rel_root == "." \
                else rel_root.count(os.sep) + 1
            if depth > MAX_COPY_DEPTH:
                raise ValueError(
                    f"Repository exceeds depth cap "
                    f"({MAX_COPY_DEPTH} levels)")
            entries += len(dirs) + len(files)
            if entries > MAX_COPY_ENTRIES:
                raise ValueError(
                    f"Repository exceeds file-count cap "
                    f"({MAX_COPY_ENTRIES} entries)")
            target_root = dest if rel_root == "." \
                else os.path.join(dest, rel_root)
            os.makedirs(target_root, exist_ok=True)
            for name in files:
                if name in _COPY_IGNORE:
                    continue
                src_path = os.path.join(root, name)
                if os.path.islink(src_path) or not os.path.isfile(src_path):
                    continue  # symlinks and special files never copied
                with open(src_path, "rb") as fin, \
                        open(os.path.join(target_root, name), "wb") as fout:
                    while True:
                        chunk = fin.read(1024 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > max_bytes:
                            raise ValueError(
                                f"Repository exceeds size cap "
                                f"({settings.max_repo_mb} MB)")
                        fout.write(chunk)
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    return total


# Monitored-clone wrapper, run as a child Python process: it spawns
# git with stdout discarded and stderr redirected to a temp file
# (bounded output -- a hostile server cannot flood worker memory
# with progress/error text), polls the destination tree while git
# runs, and kills the whole git process group as soon as the size
# or entry-count cap is exceeded or the timeout passes, instead of
# discovering an oversized clone only after it filled the disk.
# Exit codes: git's own, 124 = timeout, 125 = cap exceeded.  The
# capped stderr tail is relayed on stdout for the failure message.
_CLONE_MONITOR = r"""
import os, signal, subprocess, sys, tempfile, time
cap = int(sys.argv[1]); max_entries = int(sys.argv[2])
timeout = float(sys.argv[3]); dest = sys.argv[4]
argv = sys.argv[6:]
err = tempfile.TemporaryFile()
proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=err,
                        start_new_session=True)
deadline = time.monotonic() + timeout
status = None
while True:
    rc = proc.poll()
    if rc is not None:
        status = rc
        break
    if time.monotonic() > deadline:
        status = 124
        break
    total = entries = 0
    over = False
    for root, dirs, files in os.walk(dest):
        entries += len(dirs) + len(files)
        if entries > max_entries:
            over = True
            break
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
            if total > cap:
                over = True
                break
        if over:
            break
    if over:
        status = 125
        break
    time.sleep(0.5)
if status in (124, 125):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        proc.kill()
    proc.wait()
err.seek(0, 2)
err.seek(max(0, err.tell() - 4000))
sys.stdout.write(err.read().decode("utf-8", "replace"))
sys.exit(status)
"""


def clone_repo(repo_url: str, dest: str, timeout: int = 300) -> dict:
    """Clone (or copy, for allowed local paths) a repo into dest."""
    kind = validate_repo_source(repo_url)
    source = repo_url.strip()
    cap = int(settings.max_repo_mb * 1024 * 1024)
    if kind == "local":
        if os.path.exists(dest):
            shutil.rmtree(dest)
        size = _safe_copytree(source, dest, cap)
        return {"source": redact_url(source), "kind": "local-copy",
                "size_mb": round(size / 1e6, 1)}
    # Pin git to the one transport that was validated: a redirect or
    # submodule-style trick must not switch to ext::/file/ssh.  The
    # "--" plus the leading-dash rejection in validate_repo_source
    # keep the URL from being parsed as a git option.
    protocol = {"https": "https", "ssh": "ssh", "git": "git"}[kind]
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0",
           "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": os.devnull}
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _CLONE_MONITOR,
             str(cap), str(MAX_CLONE_ENTRIES), str(timeout), dest,
             "--", "git", "-c", "protocol.allow=never",
             "-c", f"protocol.{protocol}.allow=always",
             "clone", "--depth", "1", "--no-recurse-submodules",
             "--", source, dest],
            capture_output=True, text=True,
            timeout=timeout + 30, env=env)
    except subprocess.TimeoutExpired as exc:
        shutil.rmtree(dest, ignore_errors=True)
        raise ValueError(f"git clone timed out after {timeout}s") from exc
    if proc.returncode == 124:
        shutil.rmtree(dest, ignore_errors=True)
        raise ValueError(f"git clone timed out after {timeout}s")
    if proc.returncode == 125:
        shutil.rmtree(dest, ignore_errors=True)
        raise ValueError(
            f"Repository exceeds size/file-count cap "
            f"({settings.max_repo_mb} MB / {MAX_CLONE_ENTRIES} "
            "entries); clone aborted.")
    if proc.returncode != 0:
        shutil.rmtree(dest, ignore_errors=True)
        detail = safe_error_text(
            redact_url_text((proc.stdout or "")[-_MAX_CLONE_STDERR_CHARS:]))
        raise ValueError(f"git clone failed: {detail}")
    # Post-clone verification (a fast clone can finish between
    # monitor polls): same caps, counted with early exit.
    size = entries = 0
    for root, dirs, files in os.walk(dest):
        dirs[:] = [d for d in dirs
                   if not os.path.islink(os.path.join(root, d))]
        entries += len(dirs) + len(files)
        if entries > MAX_CLONE_ENTRIES:
            shutil.rmtree(dest, ignore_errors=True)
            raise ValueError(
                f"Repository exceeds file-count cap "
                f"({MAX_CLONE_ENTRIES} entries)")
        for name in files:
            path = os.path.join(root, name)
            if not os.path.islink(path):
                try:
                    size += os.path.getsize(path)
                except OSError:
                    continue
            if size > cap:
                shutil.rmtree(dest, ignore_errors=True)
                raise ValueError(
                    f"Repository exceeds size cap "
                    f"({size / 1e6:.0f} MB > {settings.max_repo_mb} MB)")
    return {"source": redact_url(source), "kind": "git-clone",
            "size_mb": round(size / 1e6, 1)}


def _confined_entrypoint(repo_dir: str, override: str) -> str:
    """Resolve an entrypoint override inside *repo_dir*.

    Rejects absolute paths, ".." escapes and any symlink component:
    the file that runs must be a real file inside the cloned repo.
    Returns the repo-relative path.
    """
    if os.path.isabs(override):
        raise ValueError("Entrypoint override must be a path inside "
                         "the repository.")
    repo_real = os.path.realpath(repo_dir)
    candidate = os.path.normpath(os.path.join(repo_real, override))
    if os.path.commonpath([repo_real, candidate]) != repo_real \
            or candidate == repo_real:
        raise ValueError("Entrypoint override escapes the repository.")
    # Reject symlinks at every component below the repo root.
    current = repo_real
    for part in os.path.relpath(candidate, repo_real).split(os.sep):
        current = os.path.join(current, part)
        if os.path.islink(current):
            raise ValueError("Entrypoint override must not be or pass "
                             "through a symlink.")
    if not os.path.isfile(candidate):
        raise ValueError("Entrypoint override not found in repo: "
                         f"{safe_error_text(override)}")
    if os.path.realpath(candidate) != candidate:
        raise ValueError("Entrypoint override escapes the repository.")
    return os.path.relpath(candidate, repo_real)


def detect_entrypoint(repo_dir: str, override: str = None):
    """Return (relative_entrypoint, accepts_seed_flag) or (None, False)."""
    if override:
        entry = _confined_entrypoint(repo_dir, override)
        return entry, _accepts_seed(os.path.join(repo_dir, entry))
    candidates = []
    visited = 0
    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__",
                                                "node_modules", ".venv", "tests")
                   and not os.path.islink(os.path.join(root, d))]
        depth = 0 if os.path.relpath(root, repo_dir) == "." else \
            os.path.relpath(root, repo_dir).count(os.sep) + 1
        if depth >= 3:
            dirs[:] = []  # prune: entrypoints live within 3 levels
        visited += len(dirs) + len(files)
        if visited > MAX_COPY_ENTRIES:
            break  # huge tree: score what was seen, stop walking
        for name in files:
            if not name.endswith(".py") \
                    or os.path.islink(os.path.join(root, name)):
                continue
            rel = os.path.relpath(os.path.join(root, name), repo_dir)
            score = 0
            if name in _ENTRYPOINT_NAMES:
                score += 10 - _ENTRYPOINT_NAMES.index(name)
            if depth == 0:
                score += 3
            if "seed" in name or "repro" in name:
                score += 2
            if score:
                candidates.append((score, rel))
    if not candidates:
        return None, False
    candidates.sort(reverse=True)
    best = candidates[0][1]
    return best, _accepts_seed(os.path.join(repo_dir, best))


def _accepts_seed(path: str) -> bool:
    try:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            text = fh.read(200_000)
    except OSError:
        return False
    return "--seed" in text or "add_argument" in text and "seed" in text


def detect_requirements(repo_dir: str):
    for name in ("requirements.txt", "requirements/base.txt",
                 "pyproject.toml", "setup.py", "environment.yml",
                 "Pipfile"):
        path = os.path.join(repo_dir, name)
        if os.path.isfile(path) and not os.path.islink(path):
            return name
    return None


def run_author_code(repo_url: str, seeds, workdir: str, timeout: int = 300,
                    allow_network: bool = False, entrypoint: str = None,
                    metric: str = "", on_progress=None,
                    should_cancel=None, max_parallel=None) -> dict:
    """Clone + run author experiment across seeds. Returns detailed dict.

    Seeds run concurrently (bounded, default 3). With more than one seed
    each seed gets its own copy of the repo (excluding .git/caches) as
    its cwd, because author code commonly writes checkpoints/outputs
    into the repo tree; copies are removed afterwards. A single seed
    runs in the cloned repo directly. Clone caching across runs is
    deliberately not done: a stale clone would silently test old code.
    """
    logs, assumptions = [], []
    seeds = list(seeds)
    workdir = os.path.abspath(workdir)
    repo_dir = os.path.join(workdir, "author-repo")
    os.makedirs(workdir, exist_ok=True)

    def hunt_log(line):
        logs.append(line)
        emit_progress(on_progress, 0, None, "obtaining author code",
                      seed_statuses=initial_seed_statuses(seeds),
                      log_line=line)

    info = clone_repo(repo_url, repo_dir)
    hunt_log(f"[author] obtained code via {info['kind']} from "
             f"{redact_url(repo_url)}")
    assumptions.append(f"Author code obtained from {redact_url(repo_url)} "
                       f"({info['kind']}).")

    req = detect_requirements(repo_dir)
    if req:
        hunt_log(f"[author] dependency file detected: {req} "
                 "(not auto-installed into the host environment; "
                 "Docker mode installs pinned deps in the image)")
        assumptions.append(f"Author dependency file: {req}.")
    else:
        assumptions.append("No dependency file found in author repo; "
                           "ran with the engine environment.")

    entry, accepts_seed = detect_entrypoint(repo_dir, entrypoint)
    if entry is None:
        raise ValueError("No experiment entrypoint detected in author repo "
                         "(looked for train.py/main.py/run.py/...). "
                         "Supply entrypoint in the run configuration.")
    hunt_log(f"[author] entrypoint: {entry} "
             f"({'--seed flag' if accepts_seed else 'RRE_SEED env only'})")
    assumptions.append(f"Entrypoint {entry} "
                       + ("invoked with --seed per run." if accepts_seed
                          else "does not expose --seed; seed passed via "
                               "RRE_SEED env var only, so per-seed variation "
                               "depends on the author code."))

    import sys

    def run_one(index, seed):
        seed_dir = repo_dir
        if len(seeds) > 1:
            seed_dir = os.path.join(workdir, f"author-seed-{index}-{seed}")
            if os.path.exists(seed_dir):
                shutil.rmtree(seed_dir)
            _safe_copytree(repo_dir, seed_dir,
                           settings.max_repo_mb * 1024 * 1024)
        try:
            argv = [sys.executable, os.path.join(seed_dir, entry)]
            if accepts_seed:
                argv += ["--seed", str(seed)]
            rc, out, err, timed_out = _run_local(
                argv, seed_dir, timeout, allow_network, seed, should_cancel)
        finally:
            if seed_dir != repo_dir:
                shutil.rmtree(seed_dir, ignore_errors=True)
        log = (f"[seed {seed}] rc={rc}" + (" TIMEOUT" if timed_out else "")
               + f"\n{out[-1500:]}\n{err[-1500:]}")
        value = parse_metric_output(out, metric) if rc == 0 else None
        if value is None and rc == 0:
            log += f"\n[seed {seed}] no metric parsed from author output"
        return value, log

    results, seed_logs, statuses = run_seeds_parallel(
        seeds, run_one, "running author code", on_progress=on_progress,
        should_cancel=should_cancel, max_parallel=max_parallel,
        cancel_log_prefix="[author]")
    logs.extend(seed_logs)
    return {"results": results, "logs": "\n".join(logs),
            "executor": "author-code-subprocess", "assumptions": assumptions,
            "entrypoint": entry, "requirements_file": req, "repo": info,
            "seed_statuses": statuses, "failed_stage": None}
