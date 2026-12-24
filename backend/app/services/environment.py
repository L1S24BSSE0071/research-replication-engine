"""Environment reconstruction: pinned Dockerfile + requirements for a run."""
import importlib.metadata as md

_BASE_PACKAGES = ["scikit-learn", "numpy", "pandas"]


def pinned_requirements(extra_packages=None) -> str:
    lines = []
    for pkg in list(_BASE_PACKAGES) + list(extra_packages or []):
        if any(line.lower().startswith(pkg.lower() + "==") for line in lines):
            continue
        try:
            lines.append(f"{pkg}=={md.version(pkg)}")
        except md.PackageNotFoundError:
            lines.append(pkg)
    return "\n".join(lines) + "\n"


def deps_dockerfile(extra_packages=None) -> str:
    """Dependencies-only image: the expensive pip layer, no script.

    The runner tags this image by requirements alone and reuses it
    across runs/claims, so the pip install happens once per
    requirements set instead of once per experiment script.  The
    BuildKit cache mount keeps downloaded wheels between builds
    (the old --no-cache-dir threw them away, so every cache-miss
    build re-downloaded scikit-learn/numpy/pandas in full).  On a
    docker CLI without the buildx plugin the runner strips the
    mount (and restores --no-cache-dir) and builds classic.
    """
    return (
        "FROM python:3.12-slim\n"
        "WORKDIR /experiment\n"
        "COPY requirements.txt .\n"
        "RUN --mount=type=cache,target=/root/.cache/pip "
        "pip install -r requirements.txt\n"
    )


def dockerfile(extra_packages=None) -> str:
    """Standalone pinned Dockerfile (deps + script) for the record.

    The runner builds this in two layers (deps image, then a thin
    script layer on top) for caching; the combined text stays the
    human-readable reproduction recipe shown in reports.
    """
    return (
        deps_dockerfile(extra_packages)
        + "COPY experiment.py .\n"
        'ENTRYPOINT ["python", "experiment.py"]\n'
        'CMD ["--seed", "0"]\n'
    )


def build_environment(extra_packages=None, executor: str = "") -> dict:
    return {"dockerfile": dockerfile(extra_packages),
            "deps_dockerfile": deps_dockerfile(extra_packages),
            "requirements": pinned_requirements(extra_packages),
            "base_image": "python:3.12-slim",
            "executor": executor}
