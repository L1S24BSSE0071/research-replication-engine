# Architecture

## Principle: AI is the worker, never the judge

The LLM (when configured) does three jobs: reading papers into structured
claims, searching for artifacts, and drafting reimplementation code. It never
decides whether a paper is true. Verdicts come only from executed experiments
compared with the claim by statistics (95% CI + relative tolerance bands).
A generated paper can fool a reader; it cannot fool a re-run.

## Pipeline stages

| Stage | Module | Notes |
|---|---|---|
| Ingestion | `services/ingestion.py` | PyMuPDF PDF text; scanned PDFs route through Tesseract OCR when installed; arXiv API metadata; paper-URL ingest (`POST /papers/from-url`: direct PDF link or HTML landing page reduced to text + title) behind an SSRF guard — public http/https only, private/loopback/link-local blocked after DNS resolution and on every redirect, 25 MB cap, PDF magic-byte check |
| Claim extraction | `services/extraction.py` | LLM (OpenAI-compatible) with heuristic regex fallback; works with zero keys. Headline discrimination drops/penalises related-work and method-less values so other papers' numbers do not pose as this paper's claims |
| Claim values | `services/claim_values.py` | Canonical units (ratio metrics always fraction 0–1), deterministic percent/fraction reconciliation from source text, table-junk filtering, duplicate collapse, related-work detection |
| Human confirmation | `PATCH /claims/{id}` | Confirm/edit claims, or add manually; extraction errors cannot silently contaminate verdicts |
| Artifact hunting | `services/artifacts.py` | GitHub, Papers With Code, Hugging Face, Kaggle, UCI; every source best-effort/offline-safe |
| Datasets | `services/datasets.py` | Registry of public datasets + URL/HF downloaders with size caps and SHA-256 |
| Author code | `services/author_code.py` | Clone found repo, detect entrypoint/dependencies, run per seed, parse metric from stdout |
| Reimplementation | `services/reimplementation.py` | **Template-first**: registry dataset + templated method generates immediately and skips the LLM; LLM code generation (validated, repair retry) only for unknown datasets/methods, falling back to templates. Assumptions logged either way |
| Environment | `services/environment.py` | Pinned Dockerfile + requirements per run |
| Execution | `services/runner.py` | Sandboxed subprocess (limits, network guard, timeout, cancellation) or Docker container when a daemon is reachable |
| Job queue | `services/jobqueue.py` | Async runs with progress/logs/cancel; in-process default, Redis publishing optional |
| Verdict | `services/verdict.py` | Replicated / Partially / Not Replicated / Not Reproducible |
| Report | `services/report.py` | Markdown + JSON evidence report per run |
| Whole-paper report | `services/paper_report.py` | Cumulative verdict + one-liner + per-claim table across a paper's confirmed claims, with honest in-progress labelling |
| LLM client | `services/llm.py` | OpenAI-compatible chat client; availability/config reporting with secrets masked. Provider/config/transport failures (HTTP 404 retired model — e.g. `gemini-2.0-flash`, use `gemini-2.5-flash` — 401/403 auth, 429 rate limit, timeout, malformed/non-JSON/oversized response) raise typed `LLMInfraError` with a fix hint |
| Sample paper | `services/demo.py` | Built-in sample title/text behind `GET /demo/paper` + `POST /demo/run`; a pipeline check, not a separate path |
| Orchestration | `services/pipeline.py` | auto/author/reimplement/sample modes; author failure falls back to reimplementation |
| Benchmark | `benchmark/run_benchmark.py` | Offline KPI harness: extraction accuracy, verdict rate/agreement, time-to-verdict |

## Run modes

- **auto** — author code when a repository is known/found, else
  reimplementation; author failure falls back with the reason logged.
- **author** — clone and run the authors' experiment (entrypoint/repo
  overrides supported).
- **reimplement** — template-first: a registry dataset with a templated
  method runs immediately (no LLM call); LLM code generation is used
  only when the template cannot generate faithfully (unknown dataset
  or unmatched method), with template fallback. If the LLM
  infrastructure fails and no template can generate, the run ends
  `failed` with no verdict (retryable after fixing the LLM config);
  *Not Reproducible* is reserved for missing artifacts/data/method.
- **sample** — built-in sample claim, a small try-it option only.

## Metric contract

Every experiment (author, generated, or template) is measured the same way:
invoked per seed (`--seed N` and/or `RRE_SEED`), and its stdout is parsed
for a JSON line `{"seed", "metric", "value"}` or an `accuracy: 0.93`-style
line. No parseable metric = no result for that seed, with logs preserved.

## Data model

`Paper 1—n Claim 1—n Artifact`, `Claim 1—n Run`. Runs store config,
progress, per-seed results, assumptions, logs, the pinned environment and
the verdict, so every report is reproducible from the database alone.
SQLite by default; PostgreSQL via `DATABASE_URL` (docker-compose provides
it). Additive column migration runs at startup for older databases.

## Verdict statistics

For reproduced values across seeds: mean, sample std, 95% CI
(mean ± 1.96·std/√n). Relative difference to the claim ≤ 2% (or claim inside
the CI) → Replicated; ≤ 6% → Partially Replicated; otherwise Not
Replicated. Zero successful runs → Not Reproducible with missing items noted.

## Security posture

Experiment code is untrusted: it runs in a separate process group with
CPU/memory rlimits, a scrubbed environment, network blocked by default
(socket guard locally, `--network none` in Docker), hard timeouts and
cancellation. Dataset/repo downloads are size-capped, paper-URL ingest
is SSRF-guarded, and uploads are size-capped and magic-byte checked.
Docker Compose binds every published port to `127.0.0.1` only, and its
default database password is local-only. Optional `RRE_API_KEY` auth
guards mutating endpoints, which must also carry an `X-Requested-With`
header (a cross-site form cannot set one, blocking simple drive-by
POSTs to a local instance); CORS is an allow-list, never `*`.
Author mode executes a third-party repository inside that sandbox —
a trust decision, not a safe default for arbitrary repos, and
`RRE_ALLOW_LOCAL_REPOS` (local filesystem paths) is off by default.
For multi-tenant hosting, run with Docker execution and per-tenant
isolation — the local sandbox is defence-in-depth, not a hard
security boundary.

## Known limitations

- Arbitrary author repositories may need manual entrypoint/argument
  configuration; dependency files are detected but not auto-installed into
  the host environment (Docker mode installs pinned deps in the image).
- Template reimplementation covers the dataset registry and common
  methods (template-first; the LLM is only consulted beyond that);
  unknown datasets/methods need a dataset URL, HF dataset, author
  code, or an LLM key — otherwise *Not Reproducible* with the gap named.
- Image datasets beyond CIFAR (e.g. ImageNet) need author code or supplied
  data (licence/size); large-model training is out of scope.
- OCR quality depends on scan quality and installed Tesseract language data.
