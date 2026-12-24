# Research Replication Engine v1.1.0

Submit a computational research paper and get an evidence-backed verdict
on whether its claimed result reproduces. AI is the worker, never the
judge: the LLM reads, searches and codes; executed experiments and
statistics decide the verdict.

v1.1.0 collects everything learned from running the engine live on real
papers since v1.0.0.

## Highlights

- **Paper URL ingest** — paste a PDF link or landing page; SSRF-guarded
  fetching (public addresses only, redirect re-validation, 25 MB cap),
  PDF and HTML handled.
- **Dark mode** with system-preference detection and persistence.
- **Bulk workflow** — confirm/hunt/run/cancel/delete claims in bulk,
  cumulative whole-paper verdict with one-liner, JSON export/import.
- **Live run timeline** — stages, progress, per-seed status, heartbeat;
  template-first generation + parallel seeds for fast starts.
- **Extraction hardening** — canonical fraction values, dataset
  auto-fill, duplicate collapse, and headline discrimination so
  related-work numbers no longer pose as the paper's own claims.
- **ANN ≠ SVM, pinned by tests** — ANN aliases run a scaled
  MLPClassifier; whole-word alias matching.
- Upload caps, PDF validation, duplicate warnings, CORS allow-list,
  OCR in the Compose image, opt-in Docker execution.

## Verified live

- Breast Cancer Wisconsin comparative paper: **Not Replicated** —
  reproduced accuracies came out higher than claimed (mean deviation
  5.31 points).
- Iris Random Forest paper: **Replicated** — 3/3 claims, mean deviation
  1.9 points.

## Run it

```bash
docker compose up --build
# frontend http://localhost:5173 · API http://localhost:8000/docs
```

No API keys required: heuristic extraction and template
reimplementation run fully offline; add a free Groq/Gemini key or local
Ollama for LLM extraction. See README for configuration and the Docker
socket security note.

Full detail in [CHANGELOG.md](../CHANGELOG.md). MIT licensed.
