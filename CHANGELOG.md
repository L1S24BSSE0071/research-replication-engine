# Changelog

## v1.2.0 — 2026-12-24

Hardening release from live-testing a third paper (NSL-KDD) end to
end: infrastructure failures can no longer masquerade as verdicts,
and heavy datasets complete all seeds.

### Added

- **NSL-KDD template loader** — NSL-KDD claims now reimplement from
  the full KDDTrain+ file (125,973 rows) instead of failing with "no
  built-in loader". UNB no longer serves the dataset but permits
  redistribution with citation, so the generated experiment downloads
  it on first run from a commit-pinned public mirror, verifies a
  64 MB size cap and SHA-256, and caches it in the scikit-learn data
  home (first download needs "Allow network access"; later runs
  reuse the cache). Multiclass attack-type label, difficulty column
  dropped, `protocol_type`/`service`/`flag` one-hot encoded.
- **Metric averaging resolution** — explicit macro/weighted/micro in
  the metric name or claim conditions/source text now wins for
  F1/precision/recall (including `precision-macro`/`recall-macro`
  variants); bare `f1`/`f1-score` defaults to macro averaging and
  bare precision/recall to weighted, recorded in the assumptions
  log. The runner also accepts the canonical averaging variant a
  generated script prints (`f1-macro`, `precision-weighted`) for a
  bare-family claim, which previously parsed to no result for
  `f1-weighted` output.

### Fixed

- **Docker builds work without buildx** — the docker CLI copied
  into the backend image has no buildx plugin, so forcing
  BuildKit (for the pip cache mount) failed every build instantly
  ("BuildKit is enabled but the buildx component is missing or
  broken", live Run #70). The runner now probes
  `docker buildx version` once; without buildx it builds with the
  classic builder (`DOCKER_BUILDKIT=0`, cache mount dropped,
  `--no-cache-dir` restored), and a build that still reports
  buildx missing/broken is retried classic once.
- **Docker build timeout no longer blames the paper** — the
  experiment image tag hashed the script, so every claim rebuilt the
  full pip environment and concurrent claims thrashed each other;
  live, one NSL-KDD build hit the timeout inherited from the scaled
  per-seed budget (exactly 20m00s) and the run was recorded Not
  Reproducible. Images now build in two layers: a deps image tagged
  by requirements alone (shared across runs/claims, pip cache mount,
  per-tag build lock, layered on the backend image under Compose
  when present) and a thin per-script layer. The build budget is
  separate (`RRE_DOCKER_BUILD_TIMEOUT_SECONDS`, default 900s), and
  build timeout/failure, daemon-unreachable, base-image pull
  failure, or every seed dying in the docker CLI ends the run
  **failed** with an empty verdict, the build log tail and retry
  guidance in the notes.
- **Paper URL ingest** — an HTML page that is really a
  redirect/interstitial/login hop (live case: a "Transferring to
  the website..." page) no longer creates a junk paper. Fetched
  HTML must yield at least 500 readable characters, and an
  immediate meta-refresh redirect is rejected however much
  boilerplate the page carries; both return 422 advising a direct
  PDF link or an upload. The in-page redirect target is never
  followed, landing pages with a real abstract still pass, and
  the PDF path is unchanged.

### Fixed / hardened (docs & config)

- **Docker Compose** — every published port (PostgreSQL, API,
  frontend) now binds to `127.0.0.1` only; the database has a
  `pg_isready` healthcheck and the backend waits for
  `service_healthy`; missing execution env vars are passed through
  (`RRE_MAX_REPO_MB`, `RRE_CPU_SECONDS_LIMIT`,
  `RRE_MAX_PARALLEL_SEEDS`, `RRE_QUEUE_WORKERS`, `RRE_OCR_LANGUAGE`,
  `RRE_WORKSPACE`, `RRE_ALLOW_LOCAL_REPOS`); the hardcoded
  `DATABASE_URL` and local-only default password are called out in
  comments.
- **CI** — `npm ci` (lockfile-exact) with npm caching,
  `permissions: contents: read`, and concurrency cancellation of
  superseded runs.
- **Docs** — README API table corrected (`unconfirm-all` path,
  `GET /`, `GET /demo/paper`), results-so-far and security sections
  added, quickstart working-directory and `VITE_API_BASE`
  (frontend-only) confusion fixed; architecture, frontend and
  benchmark docs and the demo script brought up to date with the
  current feature set. `.env.example` documents
  `RRE_ALLOW_LOCAL_REPOS` and the `VITE_API_BASE` note.

- **Heavy datasets complete all seeds** — shared dataset cache across
  Docker seeds/runs (named volume) and local runs, per-seed timeout
  scaled by dataset size (NSL-KDD: 1200s; explicit timeouts honoured
  exactly), ensemble templates at the library-default 100 trees, and
  **Partial: X of Y seeds** flags wherever a mean/CI from incomplete
  seeds appears (run page, paper report, dashboard, Markdown).
- **LLM infrastructure failures fail without a verdict** — retired
  model (404), bad key, rate limit, timeout or malformed response
  during code generation ends the run **failed** with fix guidance,
  never Not Reproducible (live case: retired `gemini-2.0-flash`;
  docs now point at `gemini-2.5-flash`). Template fallback is still
  attempted first.
- **Title/attribution/duplicate fixes from live URL ingest** —
  journal running headers rejected as titles, ANN section/table
  attribution, duplicate detection by DOI / title-in-text / text
  overlap with a warning instead of silent duplication.
- **UI polish** — aligned paper-header actions, human source labels
  (Pasted text / PDF upload / arXiv / Paper URL / Sample paper).

### Verified live

Third paper end to end (Docker Compose, 5 seeds/claim): NSL-KDD
Random Forest paper → overall **Mixed**, 2/3 claims replicated
(accuracy and weighted precision essentially exact; macro-F1
reproduced higher than claimed), mean deviation 3.9 points.
575 backend tests, benchmark harness green.

## v1.1.0 — 2026-12-24

First release since the initial v1.0.0, collecting the live-use fixes and
features added while running the engine on real papers.

### Added

- **Paper URL ingest** — submit a direct PDF link or a paper landing page
  (`POST /papers/from-url`, new "Paper URL" tab). SSRF-guarded: public
  http/https addresses only (private/loopback/link-local blocked, including
  after DNS resolution and on every redirect), 25 MB cap, content-type and
  PDF magic-byte checks. HTML pages are reduced to readable text + title.
- **Dark mode** — header theme toggle, respects `prefers-color-scheme`,
  persisted across visits; light theme and navy/teal identity unchanged.
- **Bulk actions everywhere** — confirm/unconfirm all claims, hunt
  artifacts for all claims, run all confirmed claims, cancel all running
  runs (per paper and global), delete all claims (typed-DELETE confirm),
  delete paper, clear all papers (typed-DELETE confirm).
- **Cumulative whole-paper report** — overall verdict + one-liner +
  per-claim table (JSON and Markdown), honest in-progress labelling while
  claims are still pending, copy-one-liner and JSON export/import.
- **Live run visibility** — stage timeline (Queued → Hunting → Generating
  → Building → Running seeds → Verdict), progress percent, per-seed chips,
  heartbeat, incremental logs; template-first generation and parallel
  seeds make registry dataset+method runs start in seconds.
- **Dashboard** — hero, verdict donut, paper search/filter/sort,
  settings & providers card (masked), keyboard shortcuts, skeletons.

### Fixed / hardened

- **Canonical claim values** — ratio metrics always stored as fraction
  0–1 however printed; deterministic percent/fraction reconciliation;
  older rows normalised on read/compare and in reports.
- **Extraction quality** — dataset/conditions auto-fill from paper
  context, duplicate collapse, table-junk filtering, and headline
  discrimination: related-work/literature values (citation markers +
  "reported by / previous work / achieving up to" phrasing) and
  method-less values are dropped or heavily penalised instead of
  masquerading as the paper's own claims.
- **ANN template pinned** — ANN/MLP/neural-network aliases resolve to a
  scaled `MLPClassifier`, distinct from SVM's `SVC`, with whole-word
  alias matching (a live run's identical SVM/ANN stats were investigated
  and traced to a small-test-set coincidence; tests now pin the mapping).
- **Paper titles** from PDF metadata / largest-font first-page lines;
  filename codes rejected; inline rename.
- **Upload/duplicate safety** — 25 MB cap, PDF magic-byte validation,
  duplicate detection (content hash / arXiv id / title) with a warning
  instead of silent duplication; CORS allow-list.
- **Capability fixes** — OCR (Tesseract) in the backend image, opt-in
  Docker socket override for container runs, LLM provider passthrough
  (Groq/Gemini/Ollama examples), full-width responsive frontend.

### Verified live

End-to-end on the author's machine (Docker Compose): Breast Cancer
Wisconsin comparative paper → overall **Not Replicated** (reproduced
accuracies higher than claimed, mean deviation 5.31 pts); Iris Random
Forest paper → overall **Replicated** (3/3 claims, mean deviation
1.9 pts). 272 backend tests, benchmark harness green.

## v1.0.0 — 2026-12-23

Initial release: ingestion (PDF/arXiv/text, OCR routing), LLM-or-heuristic
claim extraction with human confirmation, artifact hunting (GitHub,
Papers With Code, Hugging Face, Kaggle, UCI), author-code and
reimplementation execution, async multi-seed runs (sandbox/Docker),
statistical verdicts, evidence reports, React frontend, benchmark harness.
