# Research Replication Engine

[![CI](https://github.com/L1S24BSSE0071/research-replication-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/L1S24BSSE0071/research-replication-engine/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18-61dafb.svg)](https://react.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-1.2.0-informational.svg)](CHANGELOG.md)

**Submit a computational research paper. Get an evidence-backed verdict on whether its claimed result actually holds.**

An individual portfolio project by **Zohaib Akmal** — designed, built and maintained solo as a full-stack + ML engineering showcase (FastAPI, React, Docker, LLM integration, statistical verdicts).

AI tools have made it almost free to generate a convincing-looking paper in an afternoon — complete with tables and accuracy numbers that may never have been measured. Checking those claims by hand takes days per paper, so almost nobody checks. The Research Replication Engine automates the check: it extracts a paper's quantitative claims, hunts for the author's code and data, reimplements the experiment when code is missing (logging every assumption), re-runs it across multiple seeds in a pinned environment, and issues a graded verdict.

> **AI is the worker, never the judge.** The LLM reads, searches and codes. The verdict comes only from executed experiments and statistics — invented numbers cannot survive a re-run.

## Screenshots

<!-- TODO(owner): capture these exact screenshots from your running
     instance (full browser width, no mockups, no API keys/settings
     card visible), save under docs/screenshots/, then uncomment the
     image block below and delete the placeholder sentence:
     1. dashboard.png — dashboard: hero, capability pills, verdict
        donut, paper cards with verdicts/one-liners
     2. paper.png     — NSL-KDD paper page: cumulative Mixed verdict,
        per-claim table, confirmed claim list
     3. run.png       — a completed run page: stage timeline,
        claimed vs reproduced mean ± std + CI, per-seed results
     4. dark-mode.png — dashboard in dark mode (same view as 1)
     Optional 5. submit.png — Submit page showing the four tabs
     (Paste text / arXiv ID / Upload PDF / Paper URL). -->
<!--
![Dashboard](docs/screenshots/dashboard.png)
![Paper page with cumulative verdict](docs/screenshots/paper.png)
![Run timeline](docs/screenshots/run.png)
![Dark mode](docs/screenshots/dark-mode.png)
-->
_Screenshots from a live instance are on the way — run it locally below
to see the dashboard, cumulative verdicts and run timeline._

## Verdicts

| Verdict | Meaning |
|---|---|
| ✅ Replicated | Reproduced mean matches the claim within tolerance / 95% CI |
| 🟡 Partially Replicated | Method works, but the headline number appears optimistic |
| ❌ Not Replicated | Reproduced result is far from the claim |
| 🚫 Not Reproducible | Missing code/data/environment — the report lists exactly what is missing |

### Whole-paper (cumulative) verdict

`POST /papers/{id}/run-all` queues a run for every confirmed claim of a
paper at once (claims already queued/running are skipped, not duplicated),
and `GET /papers/{id}/report` (plus `/report/markdown`) aggregates the
latest verdict-bearing run of each confirmed claim into one overall
verdict with a one-liner such as *"3 of 4 claims replicated; mean
deviation 1.2 points"* (deviation in percentage points for
percent/fraction claims; raw-unit claims are excluded from that mean).

Claim values are stored canonically: ratio metrics (accuracy, precision,
recall, F1, AUC, ...) always as a fraction in [0, 1] with unit
`fraction`, however the paper printed them (94.07% and 0.9407 are the
same claim). Conversion is deterministic code reconciling the printed
value, unit label and source sentence -- never LLM arithmetic -- and
older rows are normalised on read/compare. Extraction drops table junk
(perfect 1.00/100% cells and implausibly low ratio values with no
headline statement) and collapses duplicate method+metric+dataset
claims unless their conditions differ.
Pending claims (never run, queued/running, failed or cancelled) do not
vote. The aggregate rule:

- no verdicts yet → **Pending**
- all Replicated → **Replicated**; all Not Reproducible → **Not
  Reproducible**; all Not Replicated → **Not Replicated**
- any Replicated together with any Not Replicated → **Mixed**
- Not Replicated present with no Replicated → **Partially Replicated**
  if partially-replicated claims outnumber not-replicated ones, **Not
  Replicated** if the reverse, **Mixed** if equal
- any other mix of Replicated / Partially Replicated / Not Reproducible
  → **Partially Replicated**

While some confirmed claims are still pending, the verdict is labelled
honestly as in progress (`in_progress`, `verdict_label`,
`provisional_verdict`, `progress {done,total,active}`): below half done
the overall verdict stays **Pending** with the provisional verdict from
completed claims reported separately; at half or more done the computed
verdict shows with an "· in progress (done/total done)" suffix. The
dashboard donut counts in-progress papers as Pending.

Paper list/detail responses also carry `claims_count`, `confirmed_count`,
`overall_verdict` (null until a claim is confirmed) and `one_liner`.
PDF uploads take their title from PDF metadata or the largest-font
first-page lines (filename codes such as `IJEM-V15-N4-3` are rejected);
the title can be corrected with `PATCH /papers/{id}` or the inline edit
on the paper page. Claim cards collapse to summary rows with
search/filter and show-more, so long claim lists stay navigable.

## How it works

```mermaid
flowchart LR
    A[Paper: PDF / URL / arXiv / text] --> B[Ingestion<br/>PyMuPDF, arXiv API]
    B --> C[Claim extraction<br/>LLM or heuristic]
    C --> D{Human confirms<br/>/ edits claims}
    D --> E[Artifact hunting<br/>GitHub, PwC, HF, Kaggle, UCI]
    E --> F{Author code<br/>found?}
    F -->|yes| F1[Clone + run<br/>author experiment]
    F -->|no| F2[Reimplement<br/>LLM or templates]
    F1 --> G[Pinned environment<br/>Dockerfile + requirements]
    F2 --> G
    G --> H[Async multi-seed execution<br/>sandbox or Docker]
    H --> I[Statistical verdict<br/>CI + tolerance bands]
    I --> J[Evidence report<br/>Markdown / JSON]
```

1. **Ingestion** — upload a PDF (PyMuPDF; scanned PDFs route through Tesseract OCR when installed), paste a paper URL (direct PDF link or landing page; SSRF-guarded fetch — public http/https only, redirects re-validated, 25 MB cap, HTML reduced to text + title), paste an arXiv id/link (arXiv API), or paste text.
2. **Claim extraction** — an OpenAI-compatible LLM extracts structured claims (dataset, method, metric, reported value) when `LLM_API_KEY` is set; otherwise a built-in heuristic extractor runs. Both paths apply headline discrimination: values from related-work/literature sentences (citation markers, "reported by", "previous work", "achieving up to" in a literature context) and method-less values are dropped or heavily penalised, so other people's numbers do not pose as this paper's claims. Claims are **confirmed/edited by a human** (or added manually) so extraction errors cannot contaminate verdicts.
3. **Artifact hunting** — GitHub (repositories, plus code search when `GITHUB_TOKEN` is set), Papers With Code (papers + linked repos), Hugging Face datasets/models, Kaggle (with credentials) and UCI, queried with the quoted paper title, method+dataset, and dataset aliases (e.g. WDBC ↔ Breast Cancer Wisconsin). Candidates are de-duplicated across sources by normalised URL and title similarity, scored 0–100% relevance (`meta.relevance`, raw overlap in `meta.relevance_score`), and re-hunting replaces a claim's stored artifacts instead of duplicating them. Every source degrades gracefully offline or uncredentialled.
4. **Execution paths** — *author mode* clones the found repository, detects its entrypoint/dependencies and runs it per seed; *reimplement mode* generates the experiment **template-first**: when the dataset is in the registry (scikit-learn bundled/fetch datasets, CSV/Parquet files, CIFAR via torchvision) and the method has a template, the template is used immediately and LLM code generation is skipped for speed; the LLM (syntax/contract validation + repair retry) is used only for unknown datasets/methods. Generated experiments are cached in-process per claim configuration. *Auto mode* tries author code first and falls back to reimplementation with the reason logged. Every assumption is recorded.
5. **Environment reconstruction** — a pinned `Dockerfile` + `requirements.txt` is generated for every run; with a Docker daemon reachable, seeds execute inside a container (`--network none` by default) whose image is tagged by content hash and reused across runs instead of rebuilt; otherwise seeds run in sandboxed subprocesses (process-group kill, CPU/memory limits, scrubbed environment, network blocking, hard timeout).
   Heavy registry datasets (e.g. NSL-KDD, 125,973 rows) share one dataset cache across seeds and runs (named Docker volume `rre-dataset-cache`; a shared cache directory for local runs), the default per-seed timeout scales with dataset size (300s base, up to a 1800s cap; an explicit `timeout_seconds` always wins), and ensemble templates use the library-default 100 trees — papers rarely specify a tree count, and 300 tripled fit time on heavy datasets without changing verdicts. A verdict based on fewer seeds than configured is flagged **Partial: X of Y seeds** wherever its mean/CI appears.
6. **Async runs** — runs execute on a job queue (in-process by default, Redis publishing optional) with seeds running in parallel (bounded, `RRE_MAX_PARALLEL_SEEDS`, default 3), cancellation, and a live stage timeline (Queued → Hunting → Generating → Building → Running seeds → Verdict) with per-stage timestamps, weighted progress percent, per-seed status chips, heartbeat (`last_activity_at`) and incrementally persisted logs/results, so a run never looks stuck. Reproduced values are compared with the claim using a 95% confidence interval and relative tolerance bands.
7. **Evidence report** — Markdown/JSON report with per-seed results, assumptions, artifacts, logs and the pinned environment.
8. **Benchmark harness** — `benchmark/run_benchmark.py` evaluates extraction accuracy, graded-verdict rate, verdict agreement and time-to-verdict on offline fixtures.

## Results so far

Honest, small-n numbers from actually running the engine — not a
benchmark claim:

| Check | Result |
|---|---|
| Backend test suite | 575 tests passing (extraction, claim values, verdicts, runner, URL ingest, bulk actions, API); CI on Python 3.11/3.12 + frontend build |
| Offline benchmark harness | Green on the shipped fixtures (extraction accuracy, graded-verdict rate, verdict agreement, median time-to-verdict — see [`benchmark/README.md`](benchmark/README.md)) |
| Live run: Breast Cancer Wisconsin comparative paper (Docker Compose, 5 seeds/claim) | Overall **Not Replicated** — reproduced accuracies came out *higher* than claimed, mean deviation **5.31 points** |
| Live run: Iris Random Forest paper | Overall **Replicated** — 3/3 claims, mean deviation **1.9 points** |
| Live run: NSL-KDD Random Forest intrusion-detection paper | Overall **Mixed** — **2/3 claims replicated** (accuracy 0.9985→0.9983, weighted precision 0.9982→0.9982), macro-F1 reproduced *higher* than claimed (0.6689→0.7849); mean deviation **3.9 points** |

Three live papers is a smoke test of the whole pipeline, not evidence
about papers in general. The Breast Cancer and NSL-KDD results are the
interesting ones: the engine did not rubber-stamp plausible-looking
tables, and the deviation direction (reproduced > claimed) is reported
as-is rather than rounded into a pass. Three papers, three different
overall verdicts — Replicated, Not Replicated, Mixed.

## Quickstart

### Option A — backend in 2 minutes (no API keys)

```bash
git clone https://github.com/L1S24BSSE0071/research-replication-engine.git
cd research-replication-engine/backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Then run the full workflow on any paper — submit, extract, confirm, hunt, replicate:

```bash
# 1. submit a paper (text, arXiv id, PDF upload, or paper URL)
curl -X POST http://localhost:8000/papers -H "Content-Type: application/json" \
  -d '{"title":"My paper","text":"Logistic Regression achieves accuracy of 0.97 on the Iris dataset."}'
# 2. extract + confirm claims, 3. hunt artifacts, 4. start an async run
curl -X POST http://localhost:8000/papers/1/extract-claims
curl -X PATCH http://localhost:8000/claims/1 -H "Content-Type: application/json" -d '{"confirmed":true}'
curl -X POST http://localhost:8000/claims/1/hunt-artifacts
curl -X POST http://localhost:8000/runs -H "Content-Type: application/json" \
  -d '{"claim_id":1,"seeds":[0,1,2,3,4],"mode":"auto"}'
# 5. poll the run, then fetch the evidence report
curl http://localhost:8000/runs/1
curl http://localhost:8000/reports/1/markdown
```

A small built-in sample paper is also available (`POST /demo/run`) for a first look, but it is only a sample — the pipeline above is the product.

### Option B — full stack with frontend

```bash
# terminal 1: backend (as above — it leaves you in backend/)
# terminal 2, from the repository root:
cd research-replication-engine/frontend   # or: cd ../frontend from backend/
npm install
npm run dev        # http://localhost:5173
```

The frontend talks to `http://localhost:8000` by default. To point it
elsewhere, set `VITE_API_BASE` in **`frontend/.env`** (see
`frontend/.env.example`) — it is a frontend-only, build/dev-server
setting; the backend ignores it and a `VITE_API_BASE` in the root
`.env` does nothing.

### Option C — Docker Compose (backend + frontend + PostgreSQL)

```bash
# from the repository root (not backend/):
cd research-replication-engine
docker compose up --build
# frontend http://localhost:5173 · API http://localhost:8000/docs
```

All Compose ports (5432, 8000, 5173) are bound to `127.0.0.1` only,
and the backend waits for the database healthcheck before starting.

The dashboard's capability pills reflect what the backend can reach:

- **OCR** works out of the box in Compose — the backend image includes
  Tesseract + pytesseract/Pillow, so scanned PDFs are OCR'd.
- **LLM** is off until you set a key. Copy `.env.example` to `.env`,
  uncomment one provider block (free options: Groq, Google Gemini —
  `gemini-2.5-flash`; `gemini-2.0-flash` is retired and now returns
  HTTP 404 — or local Ollama) and paste your key, then
  `docker compose up --build`. With no key, heuristic extraction and
  template reimplementation run instead — fully functional, zero cost.
  If the LLM endpoint itself fails during code generation (retired
  model, bad key, rate limit, timeout), the run ends **failed** with
  the reason in its notes and *no verdict* — an infrastructure failure
  is never reported as Not Reproducible; fix the LLM config and re-run.
- **Docker** execution is opt-in. The backend image ships the Docker
  CLI client, but by default it cannot reach your host daemon, so runs
  use the sandboxed subprocess executor. To enable container runs, copy
  `docker-compose.override.example.yml` to
  `docker-compose.override.yml` and rebuild. **Security note:** that
  file mounts `/var/run/docker.sock`, which gives the backend
  effectively root-level control over the host Docker daemon — only do
  this on your own machine, and delete the override when you don't
  need Docker runs. Experiment images are built in two cached
  layers — a deps image tagged by requirements alone (shared across
  runs/claims, pip cache mount, built once even when runs start
  together; under Compose it layers on the backend image, which
  already carries the pinned packages) plus a thin per-script layer.
  If the docker CLI has no buildx plugin (the CLI copied into the
  backend image does not), builds fall back to the classic builder
  with the cache mount dropped instead of failing.
  The build budget (`RRE_DOCKER_BUILD_TIMEOUT_SECONDS`, default
  900s) is separate from the per-seed timeout, and a build
  timeout/failure, unreachable daemon or base-image pull failure
  ends the run **failed** with the build log tail and retry guidance
  in its notes and *no verdict* — never Not Reproducible.

## API overview

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Service name/version, docs link and the workflow in one line |
| GET | `/health` | Status + capabilities (docker/ocr/llm/queue) |
| GET | `/settings/status` | Configured providers (masked — booleans/host/model only, never secret values) + execution defaults |
| POST | `/papers` | Create paper from `arxiv_id` or `text` (response carries `duplicate_warning`: null, or `{existing_paper_id, existing_title, reason}` when an existing paper matches by arXiv id / identical content / title — the paper is still created) |
| POST | `/papers/from-url` | Ingest from a paper URL `{url, title?}`: direct PDF link or landing page. SSRF-guarded (http/https only, no embedded credentials, private/loopback/link-local addresses blocked incl. after DNS resolution and on each of max 5 redirects), 25 MB streaming cap (413), PDF magic-byte check, HTML reduced to readable text + title (a page with under 500 readable characters, or an immediate meta-refresh redirect, is rejected 422 as a redirect/interstitial/login hop — supply a direct PDF link or upload instead), other content types 422; response carries `duplicate_warning` like `POST /papers` |
| POST | `/papers/upload` | Upload a PDF (OCR fallback for scans; title from metadata/first page, not filename). Size-capped by `RRE_MAX_UPLOAD_MB` (default 25 MB, 413 over the cap); empty or non-PDF (`%PDF` magic) files are 422; response carries `duplicate_warning` like `POST /papers` |
| GET | `/papers`, `/papers/{id}` | List / fetch papers (with claims; enriched with `claims_count`, `confirmed_count`, `overall_verdict`, `verdict_label`, `in_progress`, `provisional_verdict`, `progress`, `one_liner`). List supports `?q=` title search, `?verdict=` filter (incl. `Pending`, `in-progress`, `not-started`), `?sort=newest\|oldest\|title\|verdict`, and `?limit=` (1-200) / `?offset=` pagination (default: all matches; match count in the `X-Total-Count` header) |
| DELETE | `/papers?confirm=true` | Clear ALL papers/claims/artifacts/runs (guarded: `confirm=true` required, active runs cancelled first) |
| GET | `/papers/{id}/export` | Downloadable JSON bundle: paper, claims, artifacts, run summaries, cumulative report |
| POST | `/papers/import` | Recreate a paper from an export bundle (`export_version` 1): paper + claims + artifacts; runs/report are not restored (`runs_restored: 0`). Same size cap as uploads; invalid bundles are 422 |
| PATCH | `/papers/{id}` | Rename a paper (`{title}`) |
| DELETE | `/papers/{id}` | Delete a paper with all claims/artifacts/runs (active runs cancelled first, run workspaces cleaned; returns deletion counts) |
| POST | `/papers/{id}/cancel-all` | Cancel every queued/running run of one paper (queued stop immediately, running stop at the next boundary; idempotent summary) |
| POST | `/papers/{id}/run-all` | Queue runs for all confirmed claims (skips claims already queued/running; async by default) |
| GET | `/papers/{id}/report` · `/papers/{id}/report/markdown` | Cumulative whole-paper report (overall verdict, one-liner, per-claim table) |
| POST | `/papers/{id}/extract-claims` | Extract quantitative claims |
| POST | `/papers/{id}/claims` | Add a claim manually |
| POST | `/papers/{id}/claims/confirm-all` · `/papers/{id}/claims/unconfirm-all` | Confirm / un-confirm every claim at once (returns changed + confirmed counts) |
| DELETE | `/papers/{id}/claims?confirm=true` | Delete every claim of one paper, paper kept (guarded: 422 without `confirm=true`; cascade, active runs cancelled first, workspaces cleaned; returns deletion counts) |
| PATCH | `/claims/{id}` | Confirm / edit a claim |
| DELETE | `/claims/{id}` | Delete one claim with its artifacts/runs (active runs cancelled first; returns deletion counts) |
| POST | `/claims/{id}/hunt-artifacts` | Search GitHub, PwC, HF, Kaggle, UCI |
| POST | `/papers/{id}/hunt-all` | Hunt artifacts for all claims at once (`scope`: `auto` = confirmed if any, else all; `confirmed`; `all`; bounded concurrency, per-claim failures reported) |
| GET | `/claims/{id}/artifacts` | List found artifacts |
| POST | `/runs` | Start replication run (`mode`: auto/author/reimplement/sample, seeds, timeout, docker/network toggles, repo/entrypoint/dataset overrides; async by default) |
| GET | `/runs`, `/runs/{id}` | List / poll runs (progress, logs, verdict) |
| POST | `/runs/{id}/cancel` | Cancel a queued/running run |
| POST | `/runs/{id}/retry` | Re-run with the same config (clones mode/seeds/toggles/overrides; 409 if the claim already has an active run) |
| POST | `/runs/cancel-all` | Cancel every queued/running run across all papers (same idempotent summary) |
| GET | `/reports/{run_id}` · `/reports/{run_id}/markdown` | Evidence report |
| GET | `/demo/paper` | Built-in sample paper (`{title, text}`) used by the sample flow |
| POST | `/demo/run` | Sample-paper shortcut through the same general pipeline |

Interactive docs at `http://localhost:8000/docs`.

## Scope

**In scope:** computational / machine-learning papers with public datasets and quantitative claims (accuracy, F1, AUC, RMSE, …) — the fastest-growing, easiest-to-fake category, and the only one where verification by re-execution is possible.

**Out of scope:** large-model (GPT-scale) training, private-data papers, and non-computational research (lab, clinical, survey, theory). Papers lacking artifacts still receive a *Not Reproducible* verdict listing what is missing — that report itself exposes weak papers.

## Project structure

```
research-replication-engine/
├── backend/            # FastAPI app
│   ├── app/
│   │   ├── routers/    # papers, claims, runs, reports
│   │   └── services/   # ingestion+OCR, extraction, artifacts, datasets,
│   │                   # author-code, reimplementation, environment,
│   │                   # sandboxed/Docker runner, job queue, verdict,
│   │                   # report, pipeline, LLM client
│   └── tests/          # pytest suite
├── frontend/           # React + Vite UI (full workflow)
├── benchmark/          # offline KPI harness + fixtures
├── docs/               # architecture, demo script
└── docker-compose.yml
```

## Configuration

Copy `.env.example` to `.env`. Everything is optional — with no keys the engine uses heuristic extraction, template reimplementation and the in-process queue. Key settings: `LLM_API_KEY`/`LLM_BASE_URL`/`LLM_MODEL` (any OpenAI-compatible endpoint) for LLM extraction + code generation; `DATABASE_URL` for PostgreSQL (SQLite by default); `GITHUB_TOKEN`, `KAGGLE_USERNAME`/`KAGGLE_KEY`, `HF_TOKEN` for artifact hunting; `RRE_USE_DOCKER=1` for container execution; `RRE_ALLOW_NETWORK=1` to let experiments use the network (blocked by default); `REDIS_URL` for Redis job publishing; `RRE_API_KEY` to require an `X-API-Key` header on mutating endpoints. Optional Python packages (OCR, Redis, torch, xgboost) are in `backend/requirements-optional.txt`. `RRE_MAX_UPLOAD_MB` caps PDF uploads and import bundles (default 25); `RRE_CORS_ORIGINS` is the browser CORS allow-list (comma-separated, default the local frontend at `http://localhost:5173` and `http://127.0.0.1:5173` — set it if you serve the frontend elsewhere). Execution limits: `RRE_MAX_REPO_MB`, `RRE_CPU_SECONDS_LIMIT`, `RRE_MAX_PARALLEL_SEEDS`, `RRE_QUEUE_WORKERS`, `RRE_OCR_LANGUAGE`, `RRE_WORKSPACE` (all passed through by docker-compose too). `RRE_ALLOW_LOCAL_REPOS=1` additionally allows author-mode runs from local filesystem repo paths — off by default, only for code you already trust. Note `VITE_API_BASE` does **not** belong in the root `.env`: it is read by the frontend dev server/build from `frontend/.env`, the backend ignores it, and docker-compose sets it explicitly for the frontend service. Under Compose, `DATABASE_URL` is likewise hardcoded to the compose database service, so a root-`.env` value is ignored there.

## Security

This is a local, single-user tool that executes other people's code
by design. Treat it accordingly:

- **Localhost by default.** Docker Compose binds every published port
  (PostgreSQL 5432, API 8000, frontend 5173) to `127.0.0.1` only, and
  the default database password in `docker-compose.yml` is a
  local-only convenience. Do not widen the bindings or reuse that
  password on a shared/public host.
- **API key + CSRF guard.** Set `RRE_API_KEY` to require an
  `X-API-Key` header on mutating endpoints (reads stay open).
  Mutating requests must also carry an `X-Requested-With` header,
  which a cross-site HTML form cannot set — that blocks simple
  drive-by POSTs from other websites to your local instance. CORS is
  an allow-list (local frontend by default), never `*`.
- **The sandbox is not a hard boundary.** Without Docker, experiment
  code runs in a subprocess with process-group kill, CPU/memory
  limits, a scrubbed environment, network blocking and a hard
  timeout — defence-in-depth, not isolation you should bet a
  multi-tenant host on. For untrusted code at scale, use Docker
  execution (`--network none` by default) and per-tenant isolation.
  Note the opt-in Docker-socket override gives the backend
  effectively root-level control of the host Docker daemon (see
  Quickstart, Option C).
- **Author code is a trust decision.** Author mode clones and runs a
  repository you point it at (or one artifact hunting found). That is
  arbitrary code execution inside the sandbox above: review the repo
  first, keep network off unless the experiment truly needs it, and
  only enable `RRE_ALLOW_LOCAL_REPOS` for local paths you trust.
- **Ingest guards.** Paper-URL fetching is SSRF-guarded (public
  http/https only, private/loopback/link-local blocked after DNS
  resolution and on every redirect, size-capped); uploads are
  size-capped and PDF magic-byte checked; dataset/repo downloads are
  size-capped.
- **Exposing it beyond localhost** needs your own reverse proxy with
  TLS and real authentication in front, a changed database password,
  and `RRE_API_KEY` set — none of that is built in.

## Limitations (honest)

- Arbitrary author repositories may need manual `entrypoint`/`repo_url` configuration; dependency files are detected but not auto-installed into the host (Docker mode installs pinned deps in the image).
- Template reimplementation covers the dataset registry (scikit-learn bundled/fetch sets, supplied CSV/Parquet, CIFAR via torchvision) and common methods; unknown datasets need a `dataset_url`, an HF dataset, author code, or an LLM key — otherwise the verdict is *Not Reproducible* with the missing piece named.
- Large-model training, private-data and non-computational papers are out of scope by design.

The frontend ships light and dark themes: the header toggle follows
`prefers-color-scheme` until you choose, then persists your choice.

## Tests

```bash
# from the repository root:
cd backend
pip install -r requirements-dev.txt
python -m pytest tests -q
cd .. && python benchmark/run_benchmark.py   # offline KPI harness
```

## Author

**Zohaib Akmal** — individual project, built for my portfolio/resume.
I designed and implemented the full system end to end: ingestion and
claim extraction, artifact hunting, Docker environment reconstruction,
multi-seed execution and statistical verdict logic, the React frontend,
reporting, and the benchmark harness.

## License

[MIT](LICENSE)
