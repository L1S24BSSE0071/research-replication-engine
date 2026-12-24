# Research Replication Engine — Frontend

React + Vite (plain JavaScript) frontend for the Research Replication Engine,
an individual portfolio project by Zohaib Akmal.

The full workflow: submit a computational/ML paper (pasted text, arXiv ID,
PDF upload, or a **Paper URL** — a direct PDF link or landing page the
backend fetches SSRF-safely), extract its quantitative claims, edit and
confirm them (individually or in bulk), hunt for artifacts, configure a
multi-seed replication run (mode, seeds, timeout, Docker, network,
repo/entrypoint/dataset), watch it run live on a stage timeline, and get a
graded verdict: **Replicated / Partially Replicated / Not Replicated /
Not Reproducible**, plus a cumulative whole-paper verdict. AI is the
worker, never the judge — the re-run numbers decide.

Extras: **dark mode** (header toggle; follows `prefers-color-scheme` until
you choose, then persists the choice — the light navy/teal identity is the
default), a dashboard with verdict donut, paper search/filter/sort,
settings & providers card (masked), keyboard shortcuts and loading
skeletons, and a **sample mode** ("Try a sample paper" on the dashboard,
backed by `GET /demo/paper` + `POST /demo/run`; the run form's *Sample*
mode value is `demo`, aliased to the backend's `sample`) for checking the
pipeline end to end. The sample is a warm-up, not the main flow.

## Run locally

```bash
cd frontend        # from the repository root
npm install        # or: npm ci  (lockfile-exact, as in CI)
npm run dev        # http://localhost:5173
```

The backend (FastAPI) is expected at `http://localhost:8000` by default. To
point elsewhere, copy `frontend/.env.example` to `frontend/.env` and set
`VITE_API_BASE` there — it is a frontend-only setting read by Vite at
dev-server start / build time. A `VITE_API_BASE` in the repository-root
`.env` is **not** read by the frontend (and the backend ignores it);
docker-compose sets it explicitly for its frontend service. If the backend
is offline, pages show a clear "backend unreachable" error instead of
breaking, and the dashboard shows the backend's health and capabilities
(Docker, OCR, LLM, queue) from `GET /health` and configured providers
(masked) from `GET /settings/status`.

## Build

```bash
npm run build      # output in dist/
npm run preview    # serve the production build locally
```

## Pages

| Route | Purpose |
| --- | --- |
| `/` | Dashboard: hero + workflow overview, verdict donut, backend health/capabilities, settings & providers, paper search/filter/sort, bulk clear-all, sample-paper link |
| `/submit` | Submit a paper — **Paste text / arXiv ID / Upload PDF / Paper URL** tabs, with duplicate-paper warning |
| `/papers/:id` | Paper detail: cumulative verdict + one-liner, extract claims, edit + confirm each claim (or confirm/unconfirm/delete all), add claims manually, hunt artifacts per claim or for all claims, run all confirmed claims, cancel all runs, export/import JSON, previous runs |
| `/runs/:id` | Run detail: live stage timeline (Queued → Hunting → Generating → Building → Running seeds → Verdict) with progress, per-seed chips and cancel/retry, logs, verdict banner, claimed vs reproduced mean ± std, CI, per-seed chart/table, assumptions, environment, config, Markdown report preview/download |

## Backend API used

`GET /health` · `GET /settings/status` ·
`POST /papers` · `POST /papers/upload` · `POST /papers/from-url` ·
`GET /papers` (search/filter/sort/pagination) · `GET /papers/{id}` ·
`PATCH /papers/{id}` · `DELETE /papers/{id}` · `DELETE /papers?confirm=true` ·
`GET /papers/{id}/export` · `POST /papers/import` ·
`POST /papers/{id}/extract-claims` · `POST /papers/{id}/claims` ·
`POST /papers/{id}/claims/confirm-all` ·
`POST /papers/{id}/claims/unconfirm-all` ·
`DELETE /papers/{id}/claims?confirm=true` ·
`POST /papers/{id}/hunt-all` · `POST /papers/{id}/run-all` ·
`POST /papers/{id}/cancel-all` ·
`GET /papers/{id}/report` · `GET /papers/{id}/report/markdown` ·
`PATCH /claims/{id}` · `DELETE /claims/{id}` ·
`POST /claims/{id}/hunt-artifacts` · `GET /claims/{id}/artifacts` ·
`POST /runs` (modes: `auto` / `author` / `reimplement` / `demo` sample,
async by default) · `GET /runs/{id}` · `GET /runs?claim_id=` ·
`POST /runs/{id}/cancel` · `POST /runs/{id}/retry` ·
`POST /runs/cancel-all` ·
`GET /reports/{run_id}` · `GET /reports/{run_id}/markdown` ·
`GET /demo/paper` · `POST /demo/run` (sample only)

All calls go through `src/api.js`, which sets `X-Requested-With` on
requests (the backend's CSRF guard for mutating endpoints) and surfaces
backend errors as readable messages.

## Structure

```
src/
  api.js                      fetch helper + endpoint wrappers (VITE_API_BASE), status/mode helpers
  App.jsx                     layout, header/footer, routes, dark-mode theme toggle
  styles.css                  navy/slate + teal design system, light + dark themes
  components/ui.jsx           verdict/status badges, capability pills, error/empty/loading states
  components/illustrations.jsx hand-drawn inline SVG icons + hero/empty-state illustrations (no image assets)
  pages/                      Dashboard, Submit, PaperDetail, RunDetail
```

Dependencies are kept minimal: `react`, `react-dom`, `react-router-dom`, with `vite` and
`@vitejs/plugin-react` as dev dependencies. `vite.config.js` also defines an optional `/api`
dev proxy to `localhost:8000`.
