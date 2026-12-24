# Benchmark harness

Offline benchmark for the Research Replication Engine: it measures whether
the engine (1) extracts the quantitative claims a paper actually makes and
(2) reaches a correct graded verdict when it reimplements and reruns the
headline claim.

## Why this exists

I use this harness to keep the engine honest as it changes: it reports
extraction accuracy, the share of claims that reach a graded verdict,
verdict agreement against expected outcomes, and median time-to-verdict,
all offline and reproducible in CI. Growing the fixture set toward
**15–25 papers** (mixing synthetic fixtures with real paper excerpts) is
my coverage goal for it; today it ships the synthetic set below.

- `fixtures.json` — the benchmark set. It currently ships 11 synthetic,
  paper-style fixtures so the harness runs anywhere, offline, in seconds:
  - 7 realistic claims the engine can replicate offline with scikit-learn
    bundled datasets (Breast Cancer Wisconsin, Iris, Digits, Wine) and
    common methods (Random Forest, Logistic Regression, SVM, k-NN,
    Gradient Boosting, Naive Bayes), with plausible accuracy values
    (e.g. Random Forest on Breast Cancer ≈ 0.96, SVM on Digits ≈ 0.98);
  - 2 inflated claims (reported accuracy 0.999) that must grade
    *Partially Replicated* or *Not Replicated*, never *Replicated* — these
    guard against a verdict engine that rubber-stamps everything;
  - 2 extraction-only fixtures with percent claims (CIFAR-10 / SST-2
    style, `replicate: false`) whose datasets cannot be rerun offline;
    they score extraction only.
- `run_benchmark.py` — the runner. It imports the backend services
  directly (`backend/app/services/...`), with no HTTP server and no
  database, and prints a per-fixture table plus the summary KPIs.

As real papers are added (see below), the set grows toward that
15–25 paper coverage goal and the synthetic fixtures can be retired or
kept as regression tests.

## How to run

From the repository root, with the project virtualenv (or any Python that
has the backend requirements, including scikit-learn, installed):

```bash
.venv/bin/python benchmark/run_benchmark.py                 # seeds 0,1,2
.venv/bin/python benchmark/run_benchmark.py --seeds 0,1,2,3,4
.venv/bin/python benchmark/run_benchmark.py --json benchmark-results.json
.venv/bin/python benchmark/run_benchmark.py --strict        # degraded = fail
```

Options: `--seeds` (comma-separated), `--json PATH` (full machine-readable
results), `--fixtures PATH`, `--timeout SECONDS` (per-seed experiment
timeout, default 120), `--strict`, `--allow-llm`.

Exit code: `0` if every fixture passes, `1` if any fixture fails (the table
is still printed), `2` if the harness itself cannot run.

The run is offline by default: LLM API keys are cleared before the backend
is imported, so claim extraction uses the heuristic extractor, and every
replicable fixture uses a dataset bundled with scikit-learn. Pass
`--allow-llm` only when you deliberately want to benchmark LLM extraction
(that mode may use the network and is not reproducible run-to-run).

### Degraded mode

For each replicable fixture the harness asks the backend for a real
reimplementation (`generate_experiment(claim, experiment="reimplement")`,
or `pipeline.execute_claim_replication` when that exists with a compatible,
database-free signature), runs it across the seeds, and grades the values
with `verdict.judge`. If the backend cannot yet generate a reimplementation
for the claimed dataset/method, the harness falls back to the backend's
`demo` experiment and marks the fixture **degraded** (`PASS*`/`FAIL*` in the
table, `degraded: true` in JSON). A degraded reproduced value comes from
the demo experiment, not from the claimed dataset/method, so degraded
verdicts do not yet measure replication quality — they only prove the
extraction → run → judge plumbing works. Use `--strict` in CI once the
general reimplementation path is expected to cover every replicable
fixture.

## KPI definitions

- **Extraction accuracy** — matched expected claims ÷ total expected
  claims across all fixtures. A claim matches when an extracted claim has
  the same metric (normalised, e.g. `f1 score` → `f1-score`) and a value
  within 0.011 in fraction units (1.1 percentage points; percent and
  fraction forms are compared after conversion, so `94.2%` matches
  `0.942`). Matching is one-to-one: one extracted claim cannot satisfy two
  expected claims. Dataset/method are recorded in the fixtures for future
  scoring but do not affect the match yet.
- **Graded verdict rate** — share of replicable fixtures whose verdict is
  one of *Replicated*, *Partially Replicated*, or *Not Replicated* (as
  opposed to *Not Reproducible*, which means no successful rerun).
  Extraction-only fixtures are excluded from the denominator.
- **Verdict agreement** — share of replicable fixtures whose verdict falls
  inside the fixture's `expected_verdict_in` band. Bands are generous where
  legitimate split/preprocessing choices move the reproduced value
  (typically *Replicated* or *Partially Replicated* for honest claims) and
  strict for inflated claims (*Partially*/*Not Replicated* only).
- **Median time-to-verdict** — median wall-clock seconds per replicable
  fixture from starting extraction to producing the verdict, across all
  seeds. The median (not the mean) keeps one slow experiment from hiding
  the typical latency.
- **Fixture pass** — all expected claims extracted **and** (for replicable
  fixtures) verdict inside the expected band; under `--strict`, also not
  degraded. Extraction-only fixtures pass on extraction alone.

## Adding a real paper

Append an object to the `fixtures` array in `fixtures.json`:

```json
{
  "id": "short-unique-slug",
  "title": "Paper title (source/year)",
  "text": "Abstract or results paragraph containing the quantitative claims, copied verbatim.",
  "expected_claims": [
    {"metric": "accuracy", "reported_value": 0.93, "unit": "fraction",
     "dataset": "Dataset name", "method": "Method name"}
  ],
  "claim_to_replicate": {"dataset": "Dataset name", "method": "Method name",
                         "metric": "accuracy", "reported_value": 0.93,
                         "unit": "fraction"},
  "replicate": true,
  "expected_verdict_in": ["Replicated", "Partially Replicated"]
}
```

Guidelines:

- `text` should be the paper's own wording (abstract/results), so
  extraction is measured against real prose, not text written to please
  the extractor. Keep it to the paragraph(s) carrying the claims.
- `expected_claims` lists every quantitative claim a careful reader would
  extract from that text — including secondary metrics — with `unit` as
  `"fraction"`, `"percent"`, or `"raw"` exactly as reported.
- `claim_to_replicate` is the single headline claim to rerun; it should
  also appear in `expected_claims`. Prefer claims whose dataset is public
  and whose method the engine can reimplement; otherwise set
  `"replicate": false` (extraction-only) rather than forcing a rerun that
  cannot be faithful.
- Set `expected_verdict_in` from evidence, not hope: if the paper's number
  is known-good, allow *Replicated*/*Partially Replicated*; if it is known
  or suspected inflated, expect *Partially*/*Not Replicated*; if the
  artifacts needed to rerun it are missing, expect *Not Reproducible*.
  Record the reasoning in the pull request that adds the fixture.
- Aim for a mix across the set: honest claims, inflated claims,
  percent and fraction reporting, and at least a few papers whose claims
  cannot be rerun (missing data/code) so *Not Reproducible* is exercised.
- `backend/tests/test_benchmark_fixtures.py` validates the schema and
  consistency of `fixtures.json` in CI (fast; it does not execute any
  experiment), so a malformed fixture fails the build instead of the
  benchmark run.
