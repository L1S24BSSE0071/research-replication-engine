# Demo script (5 minutes)

My solo walkthrough of the engine. The product is the general pipeline;
the sample paper is only a warm-up if I need one.

1. **The problem (30s).** AI makes generating a convincing-looking paper
   almost free; checking one by hand still takes days, so nobody checks.
   My rule for the engine: AI is the worker, never the judge — it reads,
   searches and codes, then I re-run the experiment and statistics decide.
2. **Submit a real paper (1m).** I paste a paper URL (Paper URL tab —
   direct PDF link or landing page, fetched SSRF-safely), or upload a PDF
   / paste an arXiv ID / paste text. I extract claims and show the human
   confirmation step: I edit/confirm claims myself (bulk confirm-all if
   extraction is clean), because extraction errors must not contaminate
   verdicts. I point out headline discrimination dropping related-work
   numbers that are not this paper's claims.
3. **Hunt artifacts (45s).** I hunt for all claims at once and point at
   the GitHub / Papers With Code / Hugging Face / Kaggle / UCI results,
   relevance scores, and the graceful notes for unavailable sources.
4. **Replicate (1.5m).** I run all confirmed claims and show the live
   stage timeline (Queued → Hunting → Generating → Building → Running
   seeds → Verdict), per-seed chips, logs and logged assumptions.
   Template-first generation means registry dataset+method runs start in
   seconds; author code runs when it exists. I show the per-claim
   verdicts with CI, then the cumulative whole-paper verdict and its
   one-liner. My two live reference runs: Breast Cancer Wisconsin came
   out **Not Replicated** (reproduced higher than claimed, mean deviation
   5.31 points) and an Iris Random Forest paper **Replicated** (3/3,
   1.9 points) — it does not rubber-stamp.
5. **Flag a fake (30s).** I edit a claim to an inflated value (e.g. 0.999)
   and re-run: Partially/Not Replicated. Invented numbers cannot survive
   a re-run.
6. **Evidence + KPIs (45s).** I download the Markdown report (assumptions,
   pinned environment, logs) and the whole-paper report, then show
   `benchmark/run_benchmark.py` output: extraction accuracy,
   graded-verdict rate, verdict agreement, median time-to-verdict, and
   the 313 backend tests behind it. Quick dark-mode toggle if the room
   projector is washed out.

Fallback if the network is down: everything except artifact hunting,
paper-URL ingest and dataset downloads works offline (heuristic
extraction, template reimplementation on bundled datasets, and the
built-in sample paper via "Try a sample paper").
