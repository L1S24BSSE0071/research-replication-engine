"""Dataset registry and downloaders.

Known public datasets map to loader code the generated experiment embeds.
Unknown datasets can still run when the user supplies a CSV URL (downloaded
here with size cap + SHA-256 recorded) or a Hugging Face dataset id.
"""
import hashlib
import json
import os
import re
from urllib.parse import quote, urlsplit

from ..config import settings
from .ingestion import UrlFetchError, fetch_url_bytes
from .redaction import redact_url, safe_error_text

# NSL-KDD: the original UNB/CIC download page no longer serves the
# files ("this dataset is no longer available"), but UNB explicitly
# permits redistribution/mirroring with citation.  The loader therefore
# fetches KDDTrain+.txt (125,973 rows, attack-type labels + difficulty)
# from a public GitHub mirror pinned to an immutable commit, and
# verifies size cap + SHA-256 before use, so the mirror cannot silently
# substitute different data.  The checksum below was cross-checked
# against a second independent mirror (identical bytes).
# Citation: Tavallaee et al., "A Detailed Analysis of the KDD CUP 99
# Data Set", IEEE CISDA 2009; dataset page https://www.unb.ca/cic/datasets/nsl.html
NSL_KDD_TRAIN_URL = (
    "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/"
    "9d544d0eb9b87d7e2f43ff65733bdb644631d12f/KDDTrain%2B.txt")
NSL_KDD_TRAIN_SHA256 = \
    "1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95"
NSL_KDD_TRAIN_BYTES = 19_109_424

# Loader code runs inside the generated experiment script (sandboxed,
# network off unless the run allows it), so the download happens there
# on first use and is cached under the scikit-learn data home -- the
# same cache the fetch_* loaders use.  The runner points
# SCIKIT_LEARN_DATA at a cache shared across seeds and runs (a named
# Docker volume, or a directory under the workspace locally), so only
# the first download needs network access.  That cache is writable by
# experiment code; the SHA-256 check below (re-verified on every load)
# is what protects this dataset from a poisoned cache entry, while
# sklearn fetch_* loaders trust their cache as they always have.  Downloads go to a unique temp file
# in the cache dir and are atomically renamed after the size cap and
# SHA-256 check pass, so parallel seeds cannot observe a partial file.
_NSL_KDD_LOADER = '''
import hashlib as _hashlib
import os as _os
import tempfile as _tempfile
import urllib.request as _urlrequest

import pandas as _pd
from sklearn.datasets import get_data_home as _get_data_home
from sklearn.preprocessing import LabelEncoder as _LabelEncoder

_NSL_URL = "__NSL_URL__"
_NSL_SHA256 = "__NSL_SHA256__"
_NSL_MAX_BYTES = 64 * 1024 * 1024
_NSL_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty"]


def _nsl_sha256(_path):
    _digest = _hashlib.sha256()
    with open(_path, "rb") as _fh:
        for _chunk in iter(lambda: _fh.read(1024 * 1024), b""):
            _digest.update(_chunk)
    return _digest.hexdigest()


def _nsl_kdd_train_path():
    _cache_dir = _os.path.join(_get_data_home(), "nsl-kdd")
    _os.makedirs(_cache_dir, exist_ok=True)
    _dest = _os.path.join(_cache_dir, "KDDTrain+.txt")
    if _os.path.isfile(_dest) and _nsl_sha256(_dest) == _NSL_SHA256:
        return _dest
    _fd, _tmp = _tempfile.mkstemp(dir=_cache_dir, prefix=".KDDTrain+",
                                  suffix=".part")
    try:
        _digest = _hashlib.sha256()
        _total = 0
        _request = _urlrequest.Request(
            _NSL_URL, headers={"User-Agent": "research-replication-engine"})
        with _urlrequest.urlopen(_request, timeout=120) as _resp, \\
                _os.fdopen(_fd, "wb") as _fh:
            _fd = None
            while True:
                _chunk = _resp.read(1024 * 1024)
                if not _chunk:
                    break
                _total += len(_chunk)
                if _total > _NSL_MAX_BYTES:
                    raise RuntimeError(
                        "NSL-KDD download exceeds the "
                        f"{_NSL_MAX_BYTES // (1024 * 1024)} MB size cap")
                _digest.update(_chunk)
                _fh.write(_chunk)
        if _digest.hexdigest() != _NSL_SHA256:
            raise RuntimeError(
                "NSL-KDD KDDTrain+.txt SHA-256 mismatch "
                f"(got {_digest.hexdigest()}, expected {_NSL_SHA256}); "
                "refusing to use unverified data")
        try:
            _os.chmod(_tmp, 0o644)  # mkstemp creates 0o600
        except OSError:
            pass
        _os.replace(_tmp, _dest)
        _tmp = None
        return _dest
    except Exception as _exc:
        raise RuntimeError(
            "NSL-KDD KDDTrain+.txt is not in the local cache and could "
            f"not be downloaded from {_NSL_URL} ({_exc}). Enable "
            "'Allow network access' for the run so the first download "
            f"can populate the cache at {_dest}; later runs reuse it."
        ) from _exc
    finally:
        if _fd is not None:
            _os.close(_fd)
        if _tmp is not None and _os.path.exists(_tmp):
            _os.remove(_tmp)


_df = _pd.read_csv(_nsl_kdd_train_path(), header=None,
                   names=_NSL_COLUMNS)
if _df.shape[1] != len(_NSL_COLUMNS) or _df.empty:
    raise RuntimeError(
        f"NSL-KDD KDDTrain+.txt parsed to unexpected shape {_df.shape}")
# Multiclass attack-type label (normal + 22 attack types); the
# difficulty column is a per-record score, not a feature, so it is
# dropped. protocol_type/service/flag are one-hot encoded.
y = _LabelEncoder().fit_transform(_df["label"].astype(str))
X = _pd.get_dummies(
    _df.drop(columns=["label", "difficulty"]),
    columns=["protocol_type", "service", "flag"]).to_numpy(dtype=float)
'''.strip().replace("__NSL_URL__", NSL_KDD_TRAIN_URL) \
    .replace("__NSL_SHA256__", NSL_KDD_TRAIN_SHA256)

# key -> (display name, task, loader code producing X, y, needs_network,
#         approx_rows)  approx_rows is the full registry dataset size,
# used only to scale per-seed timeouts (see scaled_seed_timeout).
# Loader code runs inside the generated experiment script.
REGISTRY = {
    "breast cancer": ("Breast Cancer Wisconsin", "classification",
                      "from sklearn.datasets import load_breast_cancer\n"
                      "X, y = load_breast_cancer(return_X_y=True)", False, 569),
    "iris": ("Iris", "classification",
             "from sklearn.datasets import load_iris\n"
             "X, y = load_iris(return_X_y=True)", False, 150),
    "digits": ("Digits", "classification",
               "from sklearn.datasets import load_digits\n"
               "X, y = load_digits(return_X_y=True)", False, 1797),
    "wine": ("Wine", "classification",
             "from sklearn.datasets import load_wine\n"
             "X, y = load_wine(return_X_y=True)", False, 178),
    "diabetes": ("Diabetes", "regression",
                 "from sklearn.datasets import load_diabetes\n"
                 "X, y = load_diabetes(return_X_y=True)", False, 442),
    "20 newsgroups": ("20 Newsgroups", "text-classification",
                      "from sklearn.datasets import fetch_20newsgroups\n"
                      "_d = fetch_20newsgroups(subset='all')\n"
                      "X, y = _d.data, _d.target", True, 18846),
    "mnist": ("MNIST", "classification",
              "from sklearn.datasets import fetch_openml\n"
              "_d = fetch_openml('mnist_784', version=1, as_frame=False)\n"
              "X, y = _d.data, _d.target.astype(int)", True, 70000),
    "cifar-10": ("CIFAR-10", "image-classification", None, True, 60000),
    "cifar-100": ("CIFAR-100", "image-classification", None, True, 60000),
    "imagenet": ("ImageNet", "image-classification", None, True, 1281167),
    "imdb": ("IMDB", "text-classification", None, True, 50000),
    "nsl-kdd": ("NSL-KDD", "classification", _NSL_KDD_LOADER, True, 125973),
    "kdd cup 99": ("KDD Cup 99", "classification",
                   "from sklearn.datasets import fetch_kddcup99\n"
                   "_d = fetch_kddcup99(as_frame=False)\n"
                   "X, y = _d.data, _d.target", True, 494021),
    "california housing": ("California Housing", "regression",
                           "from sklearn.datasets import fetch_california_housing\n"
                           "X, y = fetch_california_housing(return_X_y=True)", True, 20640),
}

_ALIASES = {
    "breast cancer wisconsin": "breast cancer",
    "wisconsin breast cancer": "breast cancer",
    "cifar10": "cifar-10", "cifar 10": "cifar-10",
    "cifar100": "cifar-100", "cifar 100": "cifar-100",
    "20newsgroups": "20 newsgroups", "newsgroups": "20 newsgroups",
    "kddcup99": "kdd cup 99", "kdd cup99": "kdd cup 99",
    "nslkdd": "nsl-kdd", "nsl kdd": "nsl-kdd",
    "sklearn digits": "digits", "uci digits": "digits",
}


def normalise_dataset_name(name: str) -> str:
    key = re.sub(r"\s+", " ",
                 str(name or "")[:200].strip().lower())
    key = key.replace(" dataset", "").strip()
    return _ALIASES.get(key, key)


def lookup_dataset(name: str):
    """Return registry dict or None."""
    key = normalise_dataset_name(name)
    if not key:
        return None  # "" is a substring of every key; never match it
    if key in REGISTRY:
        display, task, loader, network, rows = REGISTRY[key]
        return {"key": key, "display": display, "task": task,
                "loader_code": loader, "needs_network": network,
                "approx_rows": rows}
    for reg_key, (display, task, loader, network, rows) in REGISTRY.items():
        # Substring matching needs a meaningful fragment both ways,
        # so "i" does not resolve to Iris.
        if len(key) >= 3 and (reg_key in key or key in reg_key):
            return {"key": reg_key, "display": display, "task": task,
                    "loader_code": loader, "needs_network": network,
                    "approx_rows": rows}
    return None


# Per-seed timeout scaling for heavy registry datasets.  A flat 300s
# default is ample for Iris-sized data but starves e.g. NSL-KDD
# (125,973 rows x ~122 one-hot features): a live Docker run finished
# only 2/5 seeds, each also re-downloading the dataset before the
# shared cache existed.  Tiers are deliberately coarse -- rows are a
# proxy for fit cost, not a model of it.
MAX_SCALED_SEED_TIMEOUT = 1800


def scaled_seed_timeout(base, dataset_name) -> int:
    """Per-seed timeout for *dataset_name*, scaled from *base* seconds.

    <=20k rows x1, <=70k x2, <=150k x4, above that x6; capped at
    MAX_SCALED_SEED_TIMEOUT and never below *base*.  Unknown datasets
    (supplied files, HF, author data of unknown size) keep *base*.
    Callers apply this only when the user set no explicit timeout.
    """
    try:
        base = int(float(base))
    except (TypeError, ValueError, OverflowError):
        base = 300
    base = max(base, 1)
    info = lookup_dataset(dataset_name or "")
    rows = info["approx_rows"] if info else 0
    if rows <= 20_000:
        factor = 1
    elif rows <= 70_000:
        factor = 2
    elif rows <= 150_000:
        factor = 4
    else:
        factor = 6
    return max(base, min(MAX_SCALED_SEED_TIMEOUT, base * factor))


# Hugging Face repo ids: "name" or "org/name", each segment starting
# alphanumeric and containing only [A-Za-z0-9._-].  Anything else
# (path traversal, URL syntax, whitespace, "..") is refused before it
# is interpolated into a huggingface.co URL.
_HF_SEGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")


def validate_hf_dataset_id(dataset_id: str) -> str:
    """Return the validated HF dataset id or raise ValueError."""
    if not isinstance(dataset_id, str) or len(dataset_id) > 200:
        raise ValueError(
            f"Invalid Hugging Face dataset id: "
            f"{safe_error_text(dataset_id)!r}")
    candidate = dataset_id.strip()
    segments = candidate.split("/")
    if (len(segments) > 2 or ".." in candidate
            or any(not _HF_SEGMENT.match(segment)
                   or segment.endswith((".", "-"))
                   for segment in segments)):
        raise ValueError("Invalid Hugging Face dataset id: "
                         f"{safe_error_text(dataset_id)!r}")
    return candidate


def download_url_dataset(url: str, dest_dir: str, headers=None) -> dict:
    """Download a dataset file through the SSRF-safe URL fetcher.

    Same protections as paper URL ingest (ingestion.fetch_url_bytes):
    http/https only, no embedded credentials, every resolved address
    (initial URL and each redirect hop) must be a public IP, the
    connection is pinned to the validated IP, redirects are capped,
    and the size cap aborts the download as soon as it is exceeded.
    The recorded URL is credential-redacted.
    """
    os.makedirs(dest_dir, exist_ok=True)
    cap = settings.max_dataset_mb * 1024 * 1024
    try:
        fetched = fetch_url_bytes(url, max_bytes=cap, timeout_seconds=60.0,
                                  extra_headers=headers)
    except UrlFetchError as exc:
        if exc.status_code == 413:
            raise ValueError(
                f"Dataset exceeds size cap of "
                f"{settings.max_dataset_mb} MB") from exc
        raise ValueError(safe_error_text(exc)) from exc
    data = fetched["data"]
    filename = re.sub(
        r"[^A-Za-z0-9._-]", "_",
        urlsplit(fetched["final_url"]).path.rstrip("/").rsplit("/", 1)[-1]
        or "dataset.csv")
    if filename in (".", "..") or "." not in filename:
        filename = (filename.strip(".") or "dataset") + ".csv"
    if len(filename) > 200:  # keep stem + extension, cap the name
        stem, dot, ext = filename.rpartition(".")
        filename = stem[:190] + dot + ext[:9]
    dest = os.path.join(dest_dir, filename)
    # Filename is sanitised above; assert confinement anyway so a
    # future sanitiser change cannot become a path escape.
    if os.path.commonpath([os.path.abspath(dest_dir),
                           os.path.abspath(dest)]) != \
            os.path.abspath(dest_dir):
        raise ValueError("Dataset filename escapes the destination.")
    with open(dest, "wb") as fh:
        fh.write(data)
    return {"path": dest, "filename": filename, "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "url": redact_url(url)}


def download_hf_dataset(dataset_id: str, dest_dir: str) -> dict:
    """Download the first CSV/Parquet file of a Hugging Face dataset repo."""
    dataset_id = validate_hf_dataset_id(dataset_id)
    headers = {}
    if settings.hf_token:
        headers["Authorization"] = f"Bearer {settings.hf_token}"
    try:
        fetched = fetch_url_bytes(
            f"https://huggingface.co/api/datasets/{dataset_id}",
            max_bytes=5 * 1024 * 1024, timeout_seconds=30.0,
            extra_headers=headers or None)
    except UrlFetchError as exc:
        raise ValueError("Hugging Face lookup failed: "
                         f"{safe_error_text(exc)}") from exc
    try:
        payload = json.loads(fetched["data"].decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(
            "Hugging Face lookup returned invalid JSON.") from exc
    raw_siblings = payload.get("siblings") \
        if isinstance(payload, dict) else None
    siblings = [s.get("rfilename", "")
                for s in (raw_siblings[:1000]
                          if isinstance(raw_siblings, list) else [])
                if isinstance(s, dict)]
    candidates = []
    for name in siblings:
        # A sibling name is interpolated into the resolve URL: refuse
        # absolute/traversal/oversized names rather than trusting
        # the API reply.
        if (not isinstance(name, str) or not name
                or len(name) > 500
                or name.startswith(("/", "\\"))
                or ".." in name.split("/")):
            continue
        if name.lower().endswith((".csv", ".parquet")):
            candidates.append(name)
    if not candidates:
        raise ValueError(
            f"Hugging Face dataset {dataset_id!r} has no CSV/Parquet file to "
            "download directly; supply a dataset_url instead.")
    chosen = sorted(candidates, key=lambda s: (0 if "train" in s.lower() else 1, s))[0]
    quoted = "/".join(quote(segment, safe="") for segment in chosen.split("/"))
    url = f"https://huggingface.co/datasets/{dataset_id}/resolve/main/{quoted}"
    info = download_url_dataset(url, dest_dir, headers=headers or None)
    info["hf_dataset"] = dataset_id
    info["hf_file"] = chosen
    return info
