// API helper for the Research Replication Engine backend (FastAPI).
// Base URL comes from VITE_API_BASE, defaulting to http://localhost:8000.
//
// Contract implemented here:
//   GET  /health -> {status, version, capabilities:{docker, ocr, llm, queue}}
//   POST /papers {title?, arxiv_id?, text?}        POST /papers/upload (multipart file)
//   GET  /papers                                    GET  /papers/{id} (with claims)
//   PATCH /papers/{id} {title} -> updated paper (inline title edit)
//   Paper list/detail/report verdict fields (all may be absent on old
//   payloads, so the UI derives fallbacks — see paperVerdictState below):
//     overall_verdict, verdict_label (e.g. 'Pending · in progress (4/47 done)'
//     or 'Partially Replicated · in progress (3/4 done)'), in_progress (bool),
//     provisional_verdict (string|null), one_liner,
//     progress {done, total, active}
//   POST /papers/{id}/extract-claims -> {method, claims[]}
//   POST /papers/{id}/claims {dataset, method, metric, reported_value, unit, conditions}
//   PATCH /claims/{id} {confirmed?, dataset?, method?, metric?, reported_value?, unit?, conditions?}
//   POST /claims/{id}/hunt-artifacts -> {artifacts[], notes[]}
//   GET  /claims/{id}/artifacts -> {artifacts[]}
//   POST /runs {claim_id, seeds, mode, timeout_seconds?, use_docker?, allow_network?,
//               async_run?, entrypoint?, repo_url?, dataset_url?}
//   GET  /runs/{id}   GET /runs?claim_id=   POST /runs/{id}/cancel
//   Run detail may carry run.progress for the live view:
//     {stage, stage_label, percent, completed_seeds, total_seeds,
//      current_seed, last_activity_at, stage_started_at,
//      stages:[{key, label, status: done|active|pending|skipped|failed,
//               started_at, finished_at}],
//      seed_statuses:[{seed, status: pending|running|done|failed, value}]}
//     Stage keys, in order: queued, hunting, generating, building,
//     running, verdict. percent is the weighted overall progress; when it
//     is absent the UI falls back to completed/total seeds.
//   POST /papers/{id}/run-all {seeds, mode, timeout_seconds?, use_docker?, allow_network?}
//        -> {paper_id, total_confirmed, queued[], skipped[{claim_id, reason, run_id}],
//            progress:{done, total, active}}
//   GET  /papers/{id}/report -> cumulative verdict over confirmed claims
//        (overall_verdict, verdict_label, in_progress, provisional_verdict,
//         one_liner, rule, counts, progress, claims[])
//   GET  /papers/{id}/report/markdown -> cumulative report as Markdown
//   POST /papers/{id}/claims/confirm-all -> {changed, confirmed_count, claims[]}
//   POST /papers/{id}/claims/unconfirm-all -> same shape
//   DELETE /papers/{id}/claims?confirm=true -> delete every claim of
//        one paper (paper kept; cascade + active runs cancelled first;
//        returns deletion counts; 422 without confirm=true)
//   POST /papers/{id}/hunt-all {scope: auto|confirmed|all}
//        -> {scope, hunted_claims, total_artifacts, failed_claims,
//            claims[{claim_id, artifact_count, artifacts[], notes[], error}]}
//   DELETE /papers/{id} -> {deleted, paper_id, title, claims_deleted,
//        artifacts_deleted, runs_deleted, active_runs_cancelled,
//        cancelled_now, workspaces_removed} (cascade; active runs are
//        cancelled first)
//   POST /papers/{id}/cancel-all -> bulk-cancel summary for one paper:
//        {paper_id, active_runs, cancellation_requested,
//         already_requested, cancelled_now, still_active, run_ids[]}
//   POST /runs/cancel-all -> same summary across all papers
//   GET /papers items also carry runs_count and active_runs
//   GET  /papers items include claims_count, confirmed_count,
//        overall_verdict, one_liner; artifact meta.relevance is 0-100 (%)
//   GET  /reports/{run_id}   GET /reports/{run_id}/markdown
//   POST /demo/run {claimed_value?, seeds?}   (sample paper only)
//   DELETE /claims/{id} -> delete one claim (with its artifacts/runs)
//   POST /runs/{id}/retry -> 201 new run with the same config;
//        409 when the claim already has an active run
//   GET  /papers?q=&verdict=&sort=newest|oldest|title (dashboard filters;
//        the UI also filters/sorts client-side in case params are ignored)
//   GET  /papers/{id}/export -> full paper export as JSON (download)
//   POST /papers/import {…export bundle…} -> the imported paper (the JSON
//        bundle from GET /papers/{id}/export, sent back verbatim)
//   POST /papers/upload is capped at 25 MB; larger files get HTTP 413.
//        The UI validates the size before uploading (MAX_UPLOAD_BYTES).
//   POST /papers, POST /papers/upload and POST /papers/import may include
//        duplicate_warning {existing_paper_id, existing_title, reason}
//        when the new paper looks like one already submitted. The paper
//        is still created; the UI surfaces the warning with links to
//        both papers instead of navigating away silently.
//   GET  /papers also accepts limit/offset for paging.
//   GET  /settings/status -> {llm:{configured, base_url_host, model},
//        tokens:{github, kaggle, huggingface} (booleans only — masked),
//        docker, ocr, queue,
//        execution:{timeout_seconds, max_parallel_seeds, use_docker,
//                   allow_network}} (UI renders defensively)
//   DELETE /papers?confirm=true -> clear every paper

// Upload cap enforced by the backend (HTTP 413 above this). Mirrored
// client-side so an oversized PDF fails fast with a clear message
// instead of after a long upload. The same cap is applied to imported
// JSON bundles in the UI.
export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;

export function formatBytes(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n < 0) return '—';
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${Math.round(n / 1024).toLocaleString()} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

export const API_BASE = (import.meta.env.VITE_API_BASE || 'http://localhost:8000').replace(/\/$/, '');

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    // No HTTP status means the request never reached the backend.
    this.offline = status == null;
  }
}

// A response body can only be consumed once: read it as text first,
// then try to parse that text as JSON. (Calling res.json() and falling
// back to res.text() on failure always throws "body already used" for
// non-JSON error pages, losing the backend's actual message.)
async function parseError(res) {
  let text = '';
  try {
    text = await res.text();
  } catch {
    return '';
  }
  if (!text.trim()) return '';
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    // Plain-text / HTML error body — surface it as-is (bounded, so a
    // proxy error page cannot flood the alert box).
    return text.trim().slice(0, 500);
  }
  let detail = data?.detail ?? data?.message ?? data?.error ?? '';
  if (Array.isArray(detail)) {
    detail = detail
      .map((d) => {
        if (typeof d === 'string') return d;
        const where = Array.isArray(d.loc) ? d.loc.filter((p) => p !== 'body').join('.') : '';
        return [where, d.msg].filter(Boolean).join(': ') || JSON.stringify(d);
      })
      .join('; ');
  } else if (detail && typeof detail === 'object') {
    detail = JSON.stringify(detail);
  }
  // Cap every shape (string, validation array, object) the same way the
  // plain-text path above is capped: a huge backend detail must not
  // flood the alert box or push the retry action off screen.
  const detailText = typeof detail === 'string' ? detail : String(detail ?? '');
  return detailText.trim().slice(0, 500);
}

// Every request carries X-Requested-With (lets the backend distinguish
// API calls from top-level navigations) and, when the user has stored
// one under localStorage 'rre-api-key', X-API-Key. Caller headers win
// on conflicts except for those two, which are always set here.
function buildHeaders(callerHeaders) {
  const headers = new Headers(callerHeaders || {});
  headers.set('X-Requested-With', 'fetch');
  try {
    const apiKey = window.localStorage.getItem('rre-api-key');
    if (apiKey && apiKey.trim()) headers.set('X-API-Key', apiKey.trim());
  } catch {
    // Storage unavailable (private mode etc.) — send without the key.
  }
  return headers;
}

// Default per-request timeout. Slow endpoints (uploads, extraction,
// artifact hunts, URL ingestion) pass a longer timeoutMs explicitly.
export const DEFAULT_TIMEOUT_MS = 30000;
const LONG_TIMEOUT_MS = 120000;

async function request(path, options = {}) {
  const { timeoutMs = DEFAULT_TIMEOUT_MS, signal: callerSignal, headers, ...rest } = options;
  const controller = new AbortController();
  let timedOut = false;
  let timer = null;
  if (timeoutMs != null && timeoutMs > 0) {
    timer = setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, timeoutMs);
  }
  // Forward a caller-supplied abort into the same controller so the
  // timeout and the caller share one signal.
  const onCallerAbort = () => controller.abort(callerSignal.reason);
  if (callerSignal) {
    if (callerSignal.aborted) controller.abort(callerSignal.reason);
    else callerSignal.addEventListener('abort', onCallerAbort, { once: true });
  }
  try {
    let res;
    try {
      res = await fetch(`${API_BASE}${path}`, {
        ...rest,
        headers: buildHeaders(headers),
        signal: controller.signal,
      });
    } catch (e) {
      if (timedOut) {
        throw new ApiError(
          `The backend at ${API_BASE} did not respond within ${Math.round(timeoutMs / 1000)} seconds. ` +
          'It may still be working — check again in a moment, then retry.'
        );
      }
      // Caller-initiated abort: propagate untouched so callers doing
      // request sequencing can ignore it instead of showing an error.
      if (callerSignal?.aborted) throw e;
      throw new ApiError(
        `Cannot reach the backend at ${API_BASE}. Is it running? Start the FastAPI server, then try again.`
      );
    }
    if (!res.ok) {
      const detail = await parseError(res);
      throw new ApiError(detail || `Request failed (${res.status} ${res.statusText}).`, res.status);
    }
    if (res.status === 204) return null;
    const type = res.headers.get('content-type') || '';
    // Read as text first so a malformed JSON body surfaces as an
    // ApiError (with status) instead of a raw SyntaxError that callers
    // cannot distinguish from a programming bug.
    let body;
    try {
      body = await res.text();
    } catch (e) {
      if (timedOut) {
        throw new ApiError(
          `The backend at ${API_BASE} did not respond within ${Math.round(timeoutMs / 1000)} seconds. ` +
          'It may still be working — check again in a moment, then retry.'
        );
      }
      if (callerSignal?.aborted) throw e;
      throw new ApiError(
        `Cannot reach the backend at ${API_BASE}. Is it running? Start the FastAPI server, then try again.`,
        res.status
      );
    }
    if (!type.includes('application/json')) return body;
    if (!body.trim()) return null;
    try {
      return JSON.parse(body);
    } catch {
      throw new ApiError(
        'The backend returned invalid JSON, so its response could not be read. ' +
        'Check that the API server is healthy, then retry.',
        res.status
      );
    }
  } finally {
    if (timer) clearTimeout(timer);
    if (callerSignal) callerSignal.removeEventListener('abort', onCallerAbort);
  }
}

function jsonRequest(method, path, body, timeoutMs) {
  return request(path, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body ?? {}),
    ...(timeoutMs ? { timeoutMs } : {}),
  });
}

const jsonPost = (path, body, timeoutMs) => jsonRequest('POST', path, body, timeoutMs);
const enc = encodeURIComponent;

// Drop undefined / null / empty-string fields so optional inputs the user
// left blank are not sent to the backend as explicit nulls.
function clean(obj) {
  return Object.fromEntries(
    Object.entries(obj).filter(([, v]) => v !== undefined && v !== null && v !== '')
  );
}

export const api = {
  health: () => request('/health'),

  // ---- settings ----
  // Masked provider/execution status; tokens are booleans, never values.
  settingsStatus: () => request('/settings/status'),

  // ---- papers ----
  // Optional {q, verdict, sort} dashboard filters. Empty values are
  // dropped so an unfiltered call stays a plain GET /papers.
  listPapers: ({ q, verdict, sort, limit, offset } = {}) => {
    const params = new URLSearchParams(clean({ q, verdict, sort, limit, offset }));
    const query = params.toString();
    return request(query ? `/papers?${query}` : '/papers');
  },
  // DELETE /papers?confirm=true — clear every paper (strong UI confirm).
  deleteAllPapers: () => request('/papers?confirm=true', { method: 'DELETE' }),
  // GET /papers/{id}/export — full JSON export, saved as a download.
  exportPaper: (paperId) => request(`/papers/${enc(paperId)}/export`),
  // POST /papers/import — re-import an exported JSON bundle verbatim.
  // Resolves to the created paper, possibly with duplicate_warning
  // {existing_paper_id, existing_title, reason} (paper still created).
  importPaper: (bundle) => jsonPost('/papers/import', bundle, LONG_TIMEOUT_MS),
  getPaper: (id) => request(`/papers/${enc(id)}`),
  // PATCH /papers/{id} {title} -> the updated paper.
  patchPaper: (id, fields) => jsonRequest('PATCH', `/papers/${enc(id)}`, fields),
  // Both create and upload resolve to the new paper, possibly carrying
  // duplicate_warning {existing_paper_id, existing_title, reason}.
  createPaper: ({ title, arxiv_id, text }) =>
    jsonPost('/papers', clean({ title, arxiv_id, text }), LONG_TIMEOUT_MS),
  // POST /papers/from-url {url, title?} — backend fetches a PDF link or
  // landing page (SSRF-guarded, 25 MB cap) and ingests it like an upload.
  createPaperFromUrl: ({ url, title }) =>
    jsonPost('/papers/from-url', clean({ url, title }), LONG_TIMEOUT_MS),
  uploadPaper: (file) => {
    const form = new FormData();
    form.append('file', file);
    return request('/papers/upload', { method: 'POST', body: form, timeoutMs: LONG_TIMEOUT_MS });
  },
  extractClaims: (paperId) =>
    jsonPost(`/papers/${enc(paperId)}/extract-claims`, {}, LONG_TIMEOUT_MS),
  runAllClaims: (paperId, payload) =>
    jsonPost(`/papers/${enc(paperId)}/run-all`, clean(payload || {})),
  getPaperReport: (paperId) => request(`/papers/${enc(paperId)}/report`),
  getPaperReportMarkdown: (paperId) => request(`/papers/${enc(paperId)}/report/markdown`),
  addClaim: (paperId, claim) => jsonPost(`/papers/${enc(paperId)}/claims`, clean(claim)),
  confirmAllClaims: (paperId) => jsonPost(`/papers/${enc(paperId)}/claims/confirm-all`, {}),
  unconfirmAllClaims: (paperId) => jsonPost(`/papers/${enc(paperId)}/claims/unconfirm-all`, {}),
  // DELETE /papers/{id}/claims?confirm=true — delete all claims of one
  // paper (strong UI confirm: type DELETE, like clear-all-papers).
  deleteAllClaims: (paperId) =>
    request(`/papers/${enc(paperId)}/claims?confirm=true`, { method: 'DELETE' }),
  huntAllClaims: (paperId, scope = 'auto') =>
    jsonPost(`/papers/${enc(paperId)}/hunt-all`, { scope }, LONG_TIMEOUT_MS),
  deletePaper: (paperId) => request(`/papers/${enc(paperId)}`, { method: 'DELETE' }),
  cancelAllPaperRuns: (paperId) => jsonPost(`/papers/${enc(paperId)}/cancel-all`, {}),

  // ---- claims & artifacts ----
  patchClaim: (claimId, fields) => jsonRequest('PATCH', `/claims/${enc(claimId)}`, fields),
  deleteClaim: (claimId) => request(`/claims/${enc(claimId)}`, { method: 'DELETE' }),
  confirmClaim: (claimId, confirmed) => jsonRequest('PATCH', `/claims/${enc(claimId)}`, { confirmed }),
  huntArtifacts: (claimId) =>
    jsonPost(`/claims/${enc(claimId)}/hunt-artifacts`, {}, LONG_TIMEOUT_MS),
  listArtifacts: (claimId) => request(`/claims/${enc(claimId)}/artifacts`),

  // ---- runs ----
  createRun: (payload) => jsonPost('/runs', clean(payload)),
  getRun: (id) => request(`/runs/${enc(id)}`),
  listRuns: (claimId) =>
    request(claimId == null ? '/runs' : `/runs?claim_id=${enc(claimId)}`),
  cancelRun: (id) => jsonPost(`/runs/${enc(id)}/cancel`, {}),
  // Re-run a finished run with the same config -> 201 new run;
  // 409 when the claim already has an active run.
  retryRun: (id) => jsonPost(`/runs/${enc(id)}/retry`, {}),
  cancelAllRuns: () => jsonPost('/runs/cancel-all', {}),

  // ---- reports ----
  getReport: (runId) => request(`/reports/${enc(runId)}`),
  getReportMarkdown: (runId) => request(`/reports/${enc(runId)}/markdown`),

  // ---- sample paper (small "try a sample" option, not the main flow) ----
  demoRun: ({ claimed_value, seeds } = {}) =>
    jsonPost('/demo/run', clean({ claimed_value, seeds }), LONG_TIMEOUT_MS),
};

// ---- run status / mode helpers ----

export const ACTIVE_STATUSES = ['queued', 'running'];
export const TERMINAL_STATUSES = ['completed', 'failed', 'cancelled', 'not_reproducible'];

export function isActiveRun(run) {
  return ACTIVE_STATUSES.includes(String(run?.status || '').toLowerCase());
}

export function isTerminalRun(run) {
  return TERMINAL_STATUSES.includes(String(run?.status || '').toLowerCase());
}

export const RUN_MODES = [
  {
    value: 'auto',
    label: 'Auto',
    hint: 'The engine picks the best available route: author code if it was found, otherwise a reimplementation.',
  },
  {
    value: 'author',
    label: 'Author code',
    hint: 'Run the authors’ own repository. Provide a repo URL (and entrypoint if it is not obvious).',
  },
  {
    value: 'reimplement',
    label: 'Reimplement',
    hint: 'Rebuild the experiment from the paper’s described method and the confirmed claim.',
  },
  {
    value: 'demo',
    label: 'Sample',
    hint: 'Built-in sample experiment — only for checking the pipeline end to end, not a real replication.',
  },
];

export function modeLabel(mode) {
  return RUN_MODES.find((m) => m.value === mode)?.label || humanize(mode) || 'Auto';
}

// Paper.source values written by the backend (routers/papers.py, runs.py):
// text | arxiv | pdf | url | sample. Never show the raw token in the UI.
const PAPER_SOURCE_LABELS = {
  text: 'Pasted text',
  pdf: 'PDF upload',
  arxiv: 'arXiv',
  url: 'Paper URL',
  sample: 'Sample paper',
};

export function paperSourceLabel(source) {
  if (!source) return '';
  return PAPER_SOURCE_LABELS[String(source).toLowerCase()] || humanize(source);
}

export function humanize(value) {
  if (!value) return '';
  return String(value)
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

// ---- formatting helpers ----

export function fmtNum(value, digits = 4) {
  if (value === null || value === undefined || value === '') return '—';
  const n = Number(value);
  if (!Number.isFinite(n)) return '—';
  if (n === 0) return '0';
  const abs = Math.abs(n);
  // Very large / very small magnitudes: fixed notation would either
  // flood the cell with digits or round a real value down to "0".
  // Significant-digit (exponential) form keeps the value honest.
  if (abs >= 1e15 || abs < 1e-9) {
    return n.toPrecision(Math.max(1, digits)).replace(/\.?0+e/, 'e');
  }
  if (Number.isInteger(n)) return String(n);
  // `digits` is decimal places for ordinary magnitudes (0.9407, 5.31),
  // but guarantee at least four significant digits so a small value
  // like 0.0000123 is not displayed as 0.
  const decimalsForSig = Math.ceil(-Math.log10(abs)) + 3;
  const decimals = Math.min(12, Math.max(digits, decimalsForSig));
  return String(Number(n.toFixed(decimals)));
}

// Search matching that ignores case and diacritics, so "cafe" finds
// "Café" and "resume" finds "résumé" (and vice versa). NFD splits
// accented letters into base + combining mark; the marks are dropped.
// A few letters have no decomposition, so map them explicitly.
const SEARCH_FOLD = {
  'ß': 'ss', 'æ': 'ae', 'œ': 'oe', 'ø': 'o', 'đ': 'd', 'ð': 'd',
  'ł': 'l', 'þ': 'th', 'ı': 'i',
};
export function normalizeSearchText(value) {
  return String(value ?? '')
    .normalize('NFD')
    .replace(/\p{M}+/gu, '')
    .toLowerCase()
    .replace(/[ßæœøđðłþı]/g, (c) => SEARCH_FOLD[c] || c);
}

export function fmtDate(value) {
  if (!value) return '—';
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return String(value);
  return d.toLocaleString(undefined, {
    year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit',
  });
}

export function verdictKey(verdict) {
  const v = String(verdict || '').toLowerCase().replace(/[\s-]+/g, '_');
  if (!v) return 'unknown';
  if (v === 'mixed' || v.includes('mixed')) return 'mixed';
  if (v === 'pending' || v.includes('pending')) return 'pending';
  if (v.includes('partial')) return 'partial';
  if (v.includes('not_reproduc')) return 'not-reproducible';
  if (v.includes('not_replic')) return 'not-replicated';
  if (v.includes('replicated')) return 'replicated';
  return 'unknown';
}

export function verdictLabel(verdict) {
  if (!verdict) return 'Pending';
  return humanize(verdict);
}

// Normalize the verdict fields shared by paper list items, paper detail and
// the cumulative report. New payloads carry verdict_label / in_progress /
// provisional_verdict / progress {done,total,active}; old payloads may have
// only overall_verdict (+ progress), so derive an honest in-progress label
// from active runs instead of presenting a partial verdict as final.
export function paperVerdictState(source) {
  const progress = source?.progress && typeof source.progress === 'object' ? source.progress : null;
  const done = progress?.done == null ? null : Number(progress.done);
  const total = progress?.total == null ? null : Number(progress.total);
  const activeCount = progress?.active == null ? null : Number(progress.active);
  const backendLabel = typeof source?.verdict_label === 'string' && source.verdict_label.trim()
    ? source.verdict_label.trim()
    : null;
  const inProgress = source?.in_progress === true
    || (activeCount != null && activeCount > 0)
    || (backendLabel != null && /in progress/i.test(backendLabel));
  let label = backendLabel;
  if (!label) {
    label = verdictLabel(source?.overall_verdict);
    if (inProgress) {
      label += done != null && total != null && total > 0
        ? ` · in progress (${done}/${total} done)`
        : ' · in progress';
    }
  }
  const provisional = typeof source?.provisional_verdict === 'string' && source.provisional_verdict.trim()
    ? source.provisional_verdict.trim()
    : null;
  return {
    overallVerdict: source?.overall_verdict || 'Pending',
    label,
    inProgress,
    provisionalVerdict: provisional,
    progress: progress ? { done, total, active: activeCount } : null,
  };
}

// Partial-seed honesty: a terminal run may have completed fewer seeds
// than configured (e.g. 2 of 5), yet still show a mean/CI/verdict
// computed from the completed seeds only. That must be flagged wherever
// the mean or verdict is shown, never presented as a full-seed result.
// Preferred source is the API fields seeds_completed / seeds_expected /
// partial_seeds; older payloads are derived from results.length vs
// config.seeds.length (progress counts as a last resort). Accepts a run
// object, a cumulative-report claim row, or either with the run nested
// under run/latest_run. Returns {completed, expected, partial: true}
// (counts may be null when only the partial_seeds flag is known), or
// null when the seeds are complete or partiality cannot be determined.
// Callers gate on terminal/not-active and on a mean actually being shown.
function seedCount(value) {
  if (value == null || value === '') return null;
  const n = Number(value);
  return Number.isFinite(n) && n >= 0 ? Math.round(n) : null;
}

export function partialSeedInfo(source) {
  if (!source || typeof source !== 'object') return null;
  const candidates = [source, source.run, source.latest_run, source.latestRun]
    .filter((c) => c && typeof c === 'object');
  for (const c of candidates) {
    let completed = seedCount(c.seeds_completed ?? c.completed_seeds);
    let expected = seedCount(c.seeds_expected ?? c.expected_seeds ?? c.total_seeds);
    if (completed == null && Array.isArray(c.results)) completed = c.results.length;
    if (expected == null && Array.isArray(c.config?.seeds)) expected = c.config.seeds.length;
    if (completed == null) completed = seedCount(c.progress?.completed_seeds);
    if (expected == null) expected = seedCount(c.progress?.total_seeds);
    if (completed != null && expected != null && expected > 0) {
      return completed < expected ? { completed, expected, partial: true } : null;
    }
    if (c.partial_seeds === true) return { completed, expected, partial: true };
  }
  return null;
}

// Paper-level variant for list/dashboard payloads: the partial fields may
// sit on the paper itself, or on per-claim rows (claims / report.claims)
// whose reproduced mean is shown. Returns partialSeedInfo plus `claims`,
// the number of partial claims when that is known (>1 hides the counts,
// which would otherwise describe only one of them).
export function paperPartialSeedInfo(paper) {
  if (!paper || typeof paper !== 'object') return null;
  const direct = partialSeedInfo(paper);
  if (direct) return { ...direct, claims: null };
  const rows = [
    ...(Array.isArray(paper.claims) ? paper.claims : []),
    ...(Array.isArray(paper.report?.claims) ? paper.report.claims : []),
    ...(Array.isArray(paper.cumulative_report?.claims) ? paper.cumulative_report.claims : []),
  ];
  const partialRows = rows
    .filter((row) => row && (row.mean ?? row.run?.mean ?? row.latest_run?.mean) != null)
    .map((row) => partialSeedInfo(row))
    .filter(Boolean);
  if (partialRows.length === 0) return null;
  if (partialRows.length === 1) return { ...partialRows[0], claims: 1 };
  return { completed: null, expected: null, partial: true, claims: partialRows.length };
}

// Normalize a backend field that may be a string, an array of strings,
// or missing, into an array of strings.
export function asList(value) {
  if (Array.isArray(value)) return value.map((v) => (typeof v === 'string' ? v : JSON.stringify(v)));
  if (typeof value === 'string' && value.trim()) return [value];
  return [];
}
