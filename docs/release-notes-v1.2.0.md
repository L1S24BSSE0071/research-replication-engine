# Research Replication Engine v1.2.0

Submit a computational research paper and get an evidence-backed verdict
on whether its claimed result reproduces. AI is the worker, never the
judge: the LLM reads, searches and codes; executed experiments and
statistics decide the verdict.

v1.2.0 is the hardening release from live-testing a third paper
(NSL-KDD) end to end. The theme: **infrastructure failures can never
masquerade as verdicts**, and heavy datasets finish all their seeds.

## Highlights

- **Infra ≠ verdict, everywhere** — LLM endpoint failures (retired
  model, bad key, rate limit, timeout), Docker build timeout/failure,
  unreachable daemon, and base-image pull failures all end the run
  **failed** with the reason, log tail and retry guidance — never
  Not Reproducible.
- **NSL-KDD template** — full KDDTrain+ (125,973 rows) reimplementation
  with commit-pinned mirror download, size cap + SHA-256 verification,
  and macro/weighted metric-averaging resolution.
- **Heavy datasets complete** — shared dataset cache across Docker
  seeds/runs, per-seed timeout scaled by dataset size, 100-tree
  library-default ensembles, and **Partial: X of Y seeds** flags
  wherever an incomplete-seed mean/CI appears.
- **Docker builds that just work** — shared deps image built once
  (per-tag lock, layered on the backend image under Compose so pip
  downloads nothing), separate build budget, and a classic-builder
  fallback when the Docker CLI has no buildx.
- **URL ingest polish** — redirect/interstitial pages rejected instead
  of creating junk papers; journal running headers rejected as
  titles; duplicate detection by DOI/title/text overlap.
- **UI polish** — aligned header actions, human source labels
  (Pasted text / PDF upload / arXiv / Paper URL).

## Verified live

Three real papers, three different overall verdicts (Docker Compose,
5 seeds/claim):

- Breast Cancer Wisconsin comparative paper: **Not Replicated** —
  reproduced accuracies higher than claimed (mean deviation 5.31 pts).
- Iris Random Forest paper: **Replicated** — 3/3 claims, mean
  deviation 1.9 pts.
- NSL-KDD Random Forest paper: **Mixed** — 2/3 claims replicated
  (accuracy 0.9985→0.9983, weighted precision 0.9982→0.9982;
  macro-F1 reproduced higher than claimed), mean deviation 3.9 pts.

575 backend tests passing; offline benchmark harness green
(extraction 100%, verdict agreement 100%).

## Run it

```bash
git clone https://github.com/L1S24BSSE0071/research-replication-engine.git
cd research-replication-engine
docker compose up --build
# frontend http://localhost:5173 · API http://localhost:8000/docs
```

No API keys required: heuristic extraction and template
reimplementation run fully offline; add a free Groq/Gemini key
(`gemini-2.5-flash`) or local Ollama for LLM extraction. See README
for configuration and the Docker socket security note.

Full detail in [CHANGELOG.md](../CHANGELOG.md). MIT licensed.
