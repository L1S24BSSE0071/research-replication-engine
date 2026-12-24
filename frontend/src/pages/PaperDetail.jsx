import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import {
  api, asList, fmtDate, fmtNum, humanize, isActiveRun, modeLabel,
  normalizeSearchText, paperSourceLabel, paperVerdictState, partialSeedInfo, RUN_MODES,
  verdictKey, verdictLabel,
} from '../api.js';
import {
  ConfirmDialog, downloadBlob, ErrorBox, Loading, EmptyState,
  PartialSeedsBadge, StatusBadge, UncontrolledDetails, VerdictBadge,
} from '../components/ui.jsx';
import { ArtifactIcon, Icon, Spinner, VerdictIcon } from '../components/illustrations.jsx';

const CLAIM_FIELDS = [
  { key: 'dataset', label: 'Dataset', placeholder: 'e.g. CIFAR-10' },
  { key: 'method', label: 'Method', placeholder: 'e.g. ResNet-50 + augmentation' },
  { key: 'metric', label: 'Metric', placeholder: 'e.g. accuracy' },
  { key: 'reported_value', label: 'Reported value', placeholder: 'e.g. 0.924 or 92.4', numeric: true },
  { key: 'unit', label: 'Unit', placeholder: 'fraction or % (stored as fraction)' },
  { key: 'conditions', label: 'Conditions', placeholder: 'e.g. test split, 200 epochs', wide: true },
];

function draftFromClaim(claim) {
  return Object.fromEntries(
    CLAIM_FIELDS.map(({ key }) => [key, claim[key] == null ? '' : String(claim[key])])
  );
}

function draftToPayload(draft) {
  const payload = {};
  for (const { key, numeric } of CLAIM_FIELDS) {
    const value = String(draft[key] ?? '').trim();
    payload[key] = numeric ? (value === '' ? null : Number(value)) : value;
  }
  return payload;
}

function validateDraft(draft) {
  if (!String(draft.method ?? '').trim()) {
    return 'Method is required — name the method that produced the reported value.';
  }
  if (!String(draft.metric ?? '').trim()) {
    return 'Metric is required — name what was measured (e.g. accuracy).';
  }
  const value = String(draft.reported_value ?? '').trim();
  // Number.isFinite, not just NaN: "1e999" parses to Infinity, which
  // would poison the verdict comparison and JSON serialisation.
  if (value === '' || !Number.isFinite(Number(value))) {
    return 'Reported value must be a finite number — it is the claim the re-run is checked against.';
  }
  return null;
}

// ---------------------------------------------------------------- artifacts

function groupArtifacts(artifacts) {
  const groups = new Map();
  for (const artifact of artifacts) {
    const kind = artifact.kind || 'other';
    if (!groups.has(kind)) groups.set(kind, []);
    groups.get(kind).push(artifact);
  }
  return [...groups.entries()];
}

function relevancePct(artifact) {
  const raw = artifact.meta?.relevance ?? artifact.relevance;
  if (raw == null || Number.isNaN(Number(raw))) return null;
  // Backend contract: meta.relevance is a 0-100 percent.
  return Math.max(0, Math.min(100, Math.round(Number(raw))));
}

const ARTIFACT_PREVIEW = 5;

// Artifact URLs come from hunted third-party sources: only ever link
// http(s) URLs without embedded credentials. Anything else
// (javascript:, data:, file:, credential-bearing) renders as text.
function safeArtifactHref(url) {
  if (!url || typeof url !== 'string') return null;
  try {
    const parsed = new URL(url.trim());
    if (!['http:', 'https:'].includes(parsed.protocol)) return null;
    if (parsed.username || parsed.password) return null;
    return parsed.href;
  } catch {
    return null;
  }
}

function ArtifactGroup({ kind, items }) {
  const [expanded, setExpanded] = useState(false);
  const sorted = [...items].sort(
    (a, b) => (relevancePct(b) ?? -1) - (relevancePct(a) ?? -1)
  );
  const visible = expanded ? sorted : sorted.slice(0, ARTIFACT_PREVIEW);
  const hidden = sorted.length - visible.length;
  return (
    <div className="artifact-group">
      <h4>
        <ArtifactIcon kind={kind} size={16} /> {humanize(kind)}{' '}
        <span className="muted">({items.length})</span>
      </h4>
      <ul className="artifact-list">
        {visible.map((a, i) => {
          const relevance = relevancePct(a);
          const href = safeArtifactHref(a.url);
          return (
            <li key={a.id ?? `${a.url || a.title}-${i}`}>
              <div className="artifact-head">
                <span className="artifact-source-icon">
                  <ArtifactIcon kind={a.kind} source={a.source} size={17} />
                </span>
                <div className="meta" style={{ margin: 0 }}>
                  {a.source && <span className="tag">{a.source}</span>}
                  {a.kind && <span>{humanize(a.kind)}</span>}
                </div>
                {relevance != null && (
                  <span
                    className="relevance"
                    title={`Relevance to this claim: ${relevance}%`}
                    aria-label={`Relevance ${relevance} percent`}
                  >
                    <span className="relevance-bar" aria-hidden="true">
                      <span className="relevance-fill" style={{ width: `${relevance}%` }} />
                    </span>
                    <span className="relevance-badge">{relevance}% relevant</span>
                  </span>
                )}
              </div>
              {href ? (
                <a href={href} target="_blank" rel="noreferrer" dir="auto">{a.title || a.url}</a>
              ) : (
                <strong dir="auto">{a.title || 'Untitled artifact'}</strong>
              )}
              {a.url && a.title && <div className="muted small artifact-url" dir="auto">{a.url}</div>}
              {a.description && (
                <p className="muted small" dir="auto" style={{ margin: '4px 0 0' }}>{a.description}</p>
              )}
            </li>
          );
        })}
      </ul>
      {sorted.length > ARTIFACT_PREVIEW && (
        <button
          type="button"
          className="link-button artifact-toggle"
          onClick={() => setExpanded((v) => !v)}
          aria-expanded={expanded}
        >
          {expanded ? 'Show fewer' : `Show ${hidden} more`}
        </button>
      )}
    </div>
  );
}

function ArtifactList({ hunt }) {
  if (!hunt) return null;
  const { artifacts, notes } = hunt;
  return (
    <div className="artifact-block">
      {notes.length > 0 && (
        <ul className="hunt-notes">
          {notes.map((note, i) => <li key={i} dir="auto">{note}</li>)}
        </ul>
      )}
      {artifacts.length === 0 ? (
        <p className="muted small">
          No artifacts found for this claim yet. Missing code or data is itself a finding —
          a run may still end as Not Reproducible, with the gap recorded in the report.
        </p>
      ) : (
        groupArtifacts(artifacts).map(([kind, items]) => (
          <ArtifactGroup key={kind} kind={kind} items={items} />
        ))
      )}
    </div>
  );
}

// ---------------------------------------------------------------- run config

// Bounds mirror the backend schemas: at most 20 seeds, each a signed
// 32-bit integer (experiment code / numpy-style RNGs reject wider
// values), timeout capped at 3600s. Validating here turns a backend
// 422 into a message next to the field that caused it.
const MAX_SEEDS = 20;
const SEED_MIN = -2147483648;
const SEED_MAX = 2147483647;
const MAX_TIMEOUT_SECONDS = 3600;

function parseSeeds(countText, listText) {
  const list = listText.trim();
  if (list) {
    const parts = list.split(/[\s,]+/).filter(Boolean);
    const seeds = parts.map((p) => Number(p));
    if (seeds.some((seed) => !Number.isSafeInteger(seed))) {
      return { error: 'Seed list must be whole numbers separated by commas, e.g. 1, 2, 3, 42.' };
    }
    if (seeds.some((seed) => seed < SEED_MIN || seed > SEED_MAX)) {
      return { error: `Each seed must be between ${SEED_MIN} and ${SEED_MAX}.` };
    }
    const unique = [...new Set(seeds)];
    if (unique.length === 0 || unique.length > MAX_SEEDS) {
      return { error: `Use between 1 and ${MAX_SEEDS} seeds.` };
    }
    return { seeds: unique };
  }
  const count = Number(countText);
  if (!Number.isSafeInteger(count) || count < 1 || count > MAX_SEEDS) {
    return { error: `Seed count must be a whole number between 1 and ${MAX_SEEDS}.` };
  }
  return { seeds: Array.from({ length: count }, (_, i) => i + 1) };
}

// Returns {timeoutSeconds} (undefined = backend default) or {error}.
function parseTimeout(timeoutText) {
  if (timeoutText.trim() === '') return { timeoutSeconds: undefined };
  const timeoutSeconds = Number(timeoutText);
  if (!Number.isSafeInteger(timeoutSeconds) || timeoutSeconds <= 0
    || timeoutSeconds > MAX_TIMEOUT_SECONDS) {
    return {
      error: `Timeout must be a whole number of seconds between 1 and ${MAX_TIMEOUT_SECONDS}, or left blank for the backend default.`,
    };
  }
  return { timeoutSeconds };
}

// http(s) only, and no embedded credentials: a repo/dataset URL like
// https://user:token@host would leak the credential into logs,
// stored run config and the report.
function validateSourceUrl(label, value) {
  const trimmed = value.trim();
  if (!trimmed) return null;
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    return `${label} must be a valid http:// or https:// URL.`;
  }
  if (!['http:', 'https:'].includes(parsed.protocol)) {
    return `${label} must start with http:// or https://.`;
  }
  if (parsed.username || parsed.password) {
    return `${label} must not contain embedded credentials — remove the user:password@ part.`;
  }
  return null;
}

function RunConfig({ claim, dirty, onError }) {
  const navigate = useNavigate();
  const [mode, setMode] = useState('auto');
  const [seedCount, setSeedCount] = useState('5');
  const [seedList, setSeedList] = useState('');
  const [timeoutText, setTimeoutText] = useState('');
  const [useDocker, setUseDocker] = useState(true);
  const [allowNetwork, setAllowNetwork] = useState(false);
  const [repoUrl, setRepoUrl] = useState('');
  const [entrypoint, setEntrypoint] = useState('');
  const [datasetUrl, setDatasetUrl] = useState('');
  const [starting, setStarting] = useState(false);

  const modeInfo = RUN_MODES.find((m) => m.value === mode);

  async function startRun() {
    onError(null);
    if (!claim.confirmed) return onError(new Error('Confirm the claim before starting a replication run.'));
    if (dirty) return onError(new Error('Save your claim edits first, so the run checks the claim exactly as shown.'));

    const { seeds, error: seedError } = parseSeeds(seedCount, seedList);
    if (seedError) return onError(new Error(seedError));

    const { timeoutSeconds, error: timeoutError } = parseTimeout(timeoutText);
    if (timeoutError) return onError(new Error(timeoutError));
    for (const [label, value] of [['Repo URL', repoUrl], ['Dataset URL', datasetUrl]]) {
      const urlError = validateSourceUrl(label, value);
      if (urlError) return onError(new Error(urlError));
    }

    setStarting(true);
    try {
      const run = await api.createRun({
        claim_id: claim.id,
        seeds,
        mode,
        async_run: true,
        timeout_seconds: timeoutSeconds,
        use_docker: useDocker,
        allow_network: allowNetwork,
        repo_url: repoUrl.trim() || undefined,
        entrypoint: entrypoint.trim() || undefined,
        dataset_url: datasetUrl.trim() || undefined,
      });
      if (run?.id == null) throw new Error('The backend started the run but returned no run ID.');
      navigate(`/runs/${run.id}`);
    } catch (e) {
      onError(e);
      setStarting(false);
    }
  }

  return (
    <div className="run-config">
      <h4>Configure replication run</h4>
      <div className="form-grid">
        <label className="field">
          Mode
          <select value={mode} onChange={(e) => setMode(e.target.value)}>
            {RUN_MODES.map((m) => (
              <option key={m.value} value={m.value}>{m.label}</option>
            ))}
          </select>
          <span className="hint">{modeInfo?.hint}</span>
        </label>
        <label className="field">
          Number of seeds
          <input
            type="number" min="1" max={MAX_SEEDS} step="1"
            value={seedCount}
            onChange={(e) => setSeedCount(e.target.value)}
            disabled={seedList.trim() !== ''}
          />
          <span className="hint">Runs seeds 1…N. More seeds, tighter confidence interval.</span>
        </label>
        <label className="field">
          Or explicit seed list <span className="muted" style={{ fontWeight: 400 }}>(optional)</span>
          <input
            type="text"
            value={seedList}
            onChange={(e) => setSeedList(e.target.value)}
            placeholder="1, 2, 3, 42"
          />
          <span className="hint">Overrides the seed count when filled in.</span>
        </label>
        <label className="field">
          Timeout (seconds) <span className="muted" style={{ fontWeight: 400 }}>(optional)</span>
          <input
            type="number" min="1" max={MAX_TIMEOUT_SECONDS} step="1"
            value={timeoutText}
            onChange={(e) => setTimeoutText(e.target.value)}
            placeholder="backend default"
          />
          <span className="hint">Per-run wall-clock limit before the run is stopped.</span>
        </label>
      </div>

      <div className="toggle-row">
        <label className="toggle-field">
          <span className="switch">
            <input type="checkbox" checked={useDocker} onChange={(e) => setUseDocker(e.target.checked)} />
            <span className="track" />
          </span>
          <span>
            Run in Docker
            <span className="hint">Isolated environment; falls back gracefully if Docker is unavailable.</span>
          </span>
        </label>
        <label className="toggle-field">
          <span className="switch">
            <input type="checkbox" checked={allowNetwork} onChange={(e) => setAllowNetwork(e.target.checked)} />
            <span className="track" />
          </span>
          <span>
            Allow network access
            <span className="hint">Needed to clone repos or download datasets during the run.</span>
          </span>
        </label>
      </div>

      {/* Uncontrolled: opens by default in author mode (key remounts
          when the mode flips), but the user's own toggling is never
          overridden by a re-render. */}
      <UncontrolledDetails
        className="advanced"
        key={mode === 'author' ? 'author-sources' : 'sources'}
        defaultOpen={mode === 'author'}
      >
        <summary>Code &amp; data sources (optional)</summary>
        <div className="form-grid" style={{ marginTop: 12 }}>
          <label className="field">
            Repository URL
            <input
              type="text" value={repoUrl} onChange={(e) => setRepoUrl(e.target.value)}
              placeholder="https://github.com/owner/repo"
            />
            <span className="hint">
              {mode === 'author'
                ? 'Author-code mode runs this repo; leave blank to use a repo found by the artifact hunt.'
                : 'Overrides any repository found by the artifact hunt.'}
            </span>
          </label>
          <label className="field">
            Entrypoint
            <input
              type="text" value={entrypoint} onChange={(e) => setEntrypoint(e.target.value)}
              placeholder="e.g. train.py --seed {seed}"
            />
            <span className="hint">Command or script that runs one seed of the experiment.</span>
          </label>
          <label className="field">
            Dataset URL
            <input
              type="text" value={datasetUrl} onChange={(e) => setDatasetUrl(e.target.value)}
              placeholder="https://…/dataset.zip"
            />
            <span className="hint">Direct download for the dataset, if the hunt did not find one.</span>
          </label>
        </div>
      </UncontrolledDetails>

      <div className="btn-row">
        <button
          type="button"
          className="btn"
          onClick={startRun}
          disabled={starting || !claim.confirmed}
          title={claim.confirmed ? 'Launch the re-run and watch it live' : 'Confirm the claim first'}
        >
          {starting ? 'Starting run…' : 'Start replication run'}
        </button>
        {!claim.confirmed && <span className="muted small">Confirm this claim to enable replication.</span>}
        {claim.confirmed && dirty && <span className="muted small">Unsaved claim edits — save before running.</span>}
      </div>
    </div>
  );
}

// ------------------------------------------------- batch run + paper report

const REPORT_POLL_MS = 3000;

// A cumulative-report row whose reproduced mean rests on fewer seeds
// than configured (terminal verdict run, partial seeds) must be flagged
// next to that mean/verdict. Rows may carry seeds_completed /
// seeds_expected / partial_seeds directly, or a nested run/results/config
// to derive them from; older rows carry neither and simply show no flag.
function reportClaimPartialSeeds(claim) {
  if (!claim || claim.mean == null) return null;
  if (['queued', 'running'].includes(String(claim.status || '').toLowerCase())) return null;
  return partialSeedInfo(claim);
}

const COUNT_CHIPS = [
  { key: 'replicated', label: 'Replicated', verdict: 'Replicated' },
  { key: 'partially_replicated', label: 'Partially Replicated', verdict: 'Partially Replicated' },
  { key: 'mixed', label: 'Mixed', verdict: 'Mixed' },
  { key: 'not_replicated', label: 'Not Replicated', verdict: 'Not Replicated' },
  { key: 'not_reproducible', label: 'Not Reproducible', verdict: 'Not Reproducible' },
  { key: 'pending', label: 'Pending', verdict: 'Pending' },
];

function BatchAndReport({ paperId, confirmedCount, initialActiveRuns = 0, onReportClaims, reportRevision = 0 }) {
  const [report, setReport] = useState(null);
  const [reportError, setReportError] = useState(null);
  const [reportLoading, setReportLoading] = useState(true);
  const [mode, setMode] = useState('auto');
  const [seedCount, setSeedCount] = useState('5');
  const [seedList, setSeedList] = useState('');
  const [timeoutText, setTimeoutText] = useState('');
  const [useDocker, setUseDocker] = useState(true);
  const [allowNetwork, setAllowNetwork] = useState(false);
  const [starting, setStarting] = useState(false);
  const [batchResult, setBatchResult] = useState(null);
  const [batchError, setBatchError] = useState(null);
  const [batchPolling, setBatchPolling] = useState(false);
  const [downloading, setDownloading] = useState(false);
  const [downloadError, setDownloadError] = useState(null);
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState(null);
  const [copyState, setCopyState] = useState(null); // 'copied' | 'failed'
  const copyTimer = useRef(null);
  const [cancelAllOpen, setCancelAllOpen] = useState(false);
  const [cancellingAll, setCancellingAll] = useState(false);
  const [cancelAllError, setCancelAllError] = useState(null);
  const [cancelResult, setCancelResult] = useState(null);
  const pollFailures = useRef(0);
  const [pollHalted, setPollHalted] = useState(false);
  // Single-flight + sequence guard: overlapping refreshes (poll tick,
  // manual Refresh, claim-edit invalidation) coalesce into one request
  // at a time; an invalidation landing mid-flight queues exactly one
  // follow-up, and only the newest response may write state.
  const fetchInFlightRef = useRef(null);
  const fetchQueuedRef = useRef(false);
  const fetchSeqRef = useRef(0);
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);

  const fetchReportOnce = useCallback(async () => {
    const seq = ++fetchSeqRef.current;
    const isCurrent = () => mountedRef.current && seq === fetchSeqRef.current;
    try {
      const data = await api.getPaperReport(paperId);
      if (!isCurrent()) return null;
      setReport(data);
      // Lift per-claim verdicts to the page so collapsed claim rows can
      // show the latest verdict without a second report fetch.
      if (onReportClaims) {
        onReportClaims(Array.isArray(data?.claims) ? data.claims : []);
      }
      setReportError(null);
      const progress = data?.progress || {};
      pollFailures.current = 0;
      setPollHalted(false);
      // Stop batch polling once nothing is active and everything is done.
      // (total must be > 0 so a transient empty report right after queueing
      // does not stop polling before the runs register.)
      if ((progress.active ?? 0) === 0 && progress.total > 0 && (progress.done ?? 0) >= progress.total) {
        setBatchPolling(false);
      }
      return data;
    } catch (e) {
      if (!isCurrent()) return null;
      // Graceful: a failing report endpoint must not break the page,
      // and the last-good report stays on screen.
      setReportError(e);
      pollFailures.current += 1;
      // Stop polling after repeated failures instead of hammering a
      // dead backend forever; Refresh (or a new batch) resumes it.
      if (pollFailures.current >= 10) {
        setBatchPolling(false);
        setPollHalted(true);
      }
      return null;
    } finally {
      if (isCurrent()) setReportLoading(false);
    }
  }, [paperId, onReportClaims]);

  const fetchReport = useCallback((queueIfBusy = true) => {
    if (fetchInFlightRef.current) {
      // Coalesce: one follow-up fetch after the current one settles,
      // so an invalidation during a fetch is never lost and requests
      // never overlap. Poll ticks pass queueIfBusy=false — the next
      // tick is their retry, queueing would turn polling into
      // back-to-back requests whenever a fetch outlasts the interval.
      if (queueIfBusy) fetchQueuedRef.current = true;
      return fetchInFlightRef.current;
    }
    const run = (async () => {
      let result = await fetchReportOnce();
      while (fetchQueuedRef.current && mountedRef.current) {
        fetchQueuedRef.current = false;
        result = await fetchReportOnce();
      }
      return result;
    })();
    fetchInFlightRef.current = run;
    run.finally(() => {
      if (fetchInFlightRef.current === run) fetchInFlightRef.current = null;
    });
    return run;
  }, [fetchReportOnce]);

  // Manual refresh / new batch: clear the failure halt so polling can
  // resume if runs are still active.
  const refreshReport = useCallback(() => {
    pollFailures.current = 0;
    setPollHalted(false);
    return fetchReport();
  }, [fetchReport]);

  useEffect(() => { fetchReport(); }, [fetchReport]);

  // Invalidation: the page bumps reportRevision whenever claims change
  // in a way the report reflects — edit, confirm/unconfirm, add,
  // delete, bulk replace, re-extract (which may rewrite existing
  // claims without changing any count). Skip the initial value; the
  // mount fetch above already covers it.
  const prevRevision = useRef(reportRevision);
  useEffect(() => {
    if (prevRevision.current === reportRevision) return;
    prevRevision.current = reportRevision;
    fetchReport();
  }, [reportRevision, fetchReport]);

  // Poll the report endpoint while runs are active; cleaned up on unmount,
  // as soon as progress shows nothing active, and after repeated failures
  // (pollHalted — note `active` alone must not keep the interval alive).
  const active = report?.progress?.active ?? batchResult?.progress?.active ?? 0;
  useEffect(() => {
    if (pollHalted || !(active > 0 || batchPolling)) return undefined;
    const timer = setInterval(() => fetchReport(false), REPORT_POLL_MS);
    return () => clearInterval(timer);
  }, [active, batchPolling, pollHalted, fetchReport]);

  async function runAll() {
    setBatchError(null);
    setBatchResult(null);
    const { seeds, error: seedError } = parseSeeds(seedCount, seedList);
    if (seedError) return setBatchError(new Error(seedError));
    const { timeoutSeconds, error: timeoutError } = parseTimeout(timeoutText);
    if (timeoutError) return setBatchError(new Error(timeoutError));
    setStarting(true);
    try {
      const result = await api.runAllClaims(paperId, {
        seeds,
        mode,
        timeout_seconds: timeoutSeconds,
        use_docker: useDocker,
        allow_network: allowNetwork,
      });
      setBatchResult(result);
      if ((result?.queued?.length || 0) > 0 || (result?.progress?.active || 0) > 0) {
        setBatchPolling(true);
      }
      await refreshReport();
    } catch (e) {
      setBatchError(e);
    } finally {
      setStarting(false);
    }
  }

  async function cancelAll() {
    setCancellingAll(true);
    setCancelAllError(null);
    try {
      const result = await api.cancelAllPaperRuns(paperId);
      setCancelResult(result);
      setCancelAllOpen(false);
      // Keep polling so the progress bar / verdict settle visibly as
      // running runs stop at their next boundary.
      setBatchPolling(true);
      await refreshReport();
    } catch (e) {
      setCancelAllError(e);
    } finally {
      setCancellingAll(false);
    }
  }

  async function downloadMarkdown() {
    setDownloading(true);
    setDownloadError(null);
    try {
      const markdown = await api.getPaperReportMarkdown(paperId);
      const text = typeof markdown === 'string' ? markdown : JSON.stringify(markdown, null, 2);
      downloadBlob(
        new Blob([text], { type: 'text/markdown;charset=utf-8' }),
        `cumulative-report-paper-${paperId}.md`
      );
    } catch (e) {
      setDownloadError(e);
    } finally {
      setDownloading(false);
    }
  }

  // Full JSON export of the paper (claims, artifacts, runs, verdicts).
  async function exportJson() {
    setExporting(true);
    setExportError(null);
    try {
      const data = await api.exportPaper(paperId);
      const text = typeof data === 'string' ? data : JSON.stringify(data, null, 2);
      downloadBlob(
        new Blob([text], { type: 'application/json;charset=utf-8' }),
        `paper-${paperId}-export.json`
      );
    } catch (e) {
      setExportError(e);
    } finally {
      setExporting(false);
    }
  }

  // Copy the cumulative verdict one-liner; textarea fallback for
  // non-secure contexts where navigator.clipboard is unavailable.
  async function copyOneLiner() {
    const text = report?.one_liner
      || (report ? paperVerdictState(report).label : '');
    if (!text) return;
    let copied = false;
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(text);
        copied = true;
      }
    } catch {
      copied = false;
    }
    if (!copied) {
      const ta = document.createElement('textarea');
      try {
        ta.value = text;
        ta.setAttribute('readonly', '');
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        copied = document.execCommand('copy');
      } catch {
        copied = false;
      } finally {
        // Always remove the helper node, even if select/copy threw.
        ta.remove();
      }
    }
    setCopyState(copied ? 'copied' : 'failed');
    if (copyTimer.current) clearTimeout(copyTimer.current);
    copyTimer.current = setTimeout(() => setCopyState(null), 2500);
  }

  useEffect(() => () => {
    if (copyTimer.current) clearTimeout(copyTimer.current);
  }, []);

  const progress = report?.progress || batchResult?.progress || null;
  const counts = report?.counts || {};
  const reportClaims = Array.isArray(report?.claims) ? report.claims : [];
  // In-progress honesty: headline is the backend verdict_label (derived
  // from progress on old payloads), and styling stays "pending" until the
  // verdict is final — a provisional result must not look settled.
  const verdictState = paperVerdictState(
    report ? { ...report, progress: report.progress || batchResult?.progress } : null
  );
  const rawOverallKey = verdictKey(report?.overall_verdict);
  const overallKey = verdictState.inProgress ? 'pending' : rawOverallKey;
  const showProvisional = Boolean(verdictState.provisionalVerdict)
    && (rawOverallKey === 'pending' || rawOverallKey === 'unknown');
  const batchModes = RUN_MODES.filter((m) => m.value !== 'demo');

  return (
    <>
      <section className="card batch-panel">
        <div className="section-head">
          <h2 style={{ margin: 0 }}>
            <Icon name="play" size={20} /> Run all confirmed claims
          </h2>
          <span className="tag tag-teal">
            {confirmedCount} confirmed claim{confirmedCount === 1 ? '' : 's'}
          </span>
        </div>
        <p className="muted small">
          One shared configuration for every confirmed claim on this paper. Claims that
          already have an active run are skipped, not duplicated.
        </p>
        <div className="batch-controls">
          <label className="field">
            Mode
            <select value={mode} onChange={(e) => setMode(e.target.value)}>
              {batchModes.map((m) => (
                <option key={m.value} value={m.value}>{m.label}</option>
              ))}
            </select>
          </label>
          <label className="field">
            Seeds
            <input
              type="number" min="1" max={MAX_SEEDS} step="1"
              value={seedCount}
              onChange={(e) => setSeedCount(e.target.value)}
              disabled={seedList.trim() !== ''}
            />
          </label>
          <label className="field">
            Seed list <span className="muted" style={{ fontWeight: 400 }}>(optional)</span>
            <input
              type="text" value={seedList}
              onChange={(e) => setSeedList(e.target.value)}
              placeholder="1, 2, 3, 42"
            />
          </label>
          <label className="field">
            Timeout (s) <span className="muted" style={{ fontWeight: 400 }}>(optional)</span>
            <input
              type="number" min="1" max={MAX_TIMEOUT_SECONDS} step="1"
              value={timeoutText}
              onChange={(e) => setTimeoutText(e.target.value)}
              placeholder="backend default"
            />
          </label>
          <label className="toggle-field batch-toggle">
            <span className="switch">
              <input type="checkbox" checked={useDocker} onChange={(e) => setUseDocker(e.target.checked)} />
              <span className="track" />
            </span>
            <span>Docker</span>
          </label>
          <label className="toggle-field batch-toggle">
            <span className="switch">
              <input type="checkbox" checked={allowNetwork} onChange={(e) => setAllowNetwork(e.target.checked)} />
              <span className="track" />
            </span>
            <span>Network</span>
          </label>
          <div className="batch-actions">
          <button
            type="button"
            className="btn batch-btn batch-run-btn"
            onClick={runAll}
            disabled={starting || confirmedCount === 0}
            title={confirmedCount === 0 ? 'Confirm at least one claim first' : 'Queue a run for every confirmed claim'}
          >
            {starting ? <Spinner size={16} /> : <Icon name="play" size={16} />}
            {starting ? 'Queueing…' : 'Run all'}
          </button>
          <button
            type="button"
            className="btn btn-danger-ghost batch-btn"
            onClick={() => { setCancelAllError(null); setCancelAllOpen(true); }}
            disabled={cancellingAll || (active === 0 && initialActiveRuns === 0 && !batchPolling)}
            title={(active === 0 && initialActiveRuns === 0 && !batchPolling)
              ? 'No queued or running tests for this paper right now'
              : 'Cancel every queued/running test for this paper'}
          >
            <Icon name="stop" size={16} />
            Cancel all running{active > 0 ? ` (${active})` : ''}
          </button>
          </div>
        </div>
        {cancelResult && (
          <p className="muted small cancel-all-note" role="status">
            Cancellation requested for {cancelResult.cancellation_requested ?? 0} run(s)
            {cancelResult.cancelled_now
              ? `; ${cancelResult.cancelled_now} queued run(s) cancelled immediately`
              : ''}
            {cancelResult.still_active
              ? `; ${cancelResult.still_active} running run(s) will stop at the next boundary`
              : ''}
            .
          </p>
        )}
        <ConfirmDialog
          open={cancelAllOpen}
          title="Cancel all running tests?"
          confirmLabel="Cancel all runs"
          cancelLabel="Keep running"
          busy={cancellingAll}
          error={cancelAllError}
          onCancel={() => setCancelAllOpen(false)}
          onConfirm={cancelAll}
        >
          <p>
            Every queued/running test for this paper will be cancelled. Queued runs
            stop immediately; running runs stop at the next seed/stage boundary and
            keep whatever partial results they already have.
          </p>
        </ConfirmDialog>
        {confirmedCount === 0 && (
          <p className="muted small">Confirm at least one claim below to enable the batch run.</p>
        )}
        <ErrorBox error={batchError} />
        {batchResult && (
          <div className="batch-result" role="status">
            <p style={{ margin: '0 0 6px' }}>
              <strong>{batchResult.queued?.length || 0} queued</strong>
              {' · '}{batchResult.skipped?.length || 0} skipped
              {' · '}{batchResult.total_confirmed ?? confirmedCount} confirmed claim
              {(batchResult.total_confirmed ?? confirmedCount) === 1 ? '' : 's'} total
            </p>
            {(batchResult.queued?.length || 0) > 0 && (
              <ul className="run-list">
                {batchResult.queued.map((run, i) => (
                  <li key={run.id ?? i}>
                    {run.id != null ? <Link to={`/runs/${run.id}`}>Run #{run.id}</Link> : <span>Queued run</span>}
                    {run.claim_id != null && <span className="muted small">claim #{run.claim_id}</span>}
                    {run.status && <StatusBadge status={run.status} />}
                  </li>
                ))}
              </ul>
            )}
            {(batchResult.skipped?.length || 0) > 0 && (
              <ul className="plain-list batch-skipped">
                {batchResult.skipped.map((skip, i) => (
                  <li key={`${skip.claim_id}-${i}`}>
                    Claim #{skip.claim_id} skipped — {skip.reason || 'already has an active run'}
                    {skip.run_id != null && (
                      <> (<Link to={`/runs/${skip.run_id}`}>run #{skip.run_id}</Link>)</>
                    )}
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
        {progress && progress.total > 0 && (
          <div className="batch-progress">
            <div
              className="progress-track progress-track-light"
              role="progressbar"
              aria-valuenow={progress.done ?? 0}
              aria-valuemin="0"
              aria-valuemax={progress.total}
              aria-label="Batch run progress"
            >
              <div
                className="progress-fill"
                style={{ width: `${Math.min(100, Math.round(((progress.done ?? 0) / progress.total) * 100))}%` }}
              />
            </div>
            <span className="muted small">
              {progress.done ?? 0}/{progress.total} done
              {(progress.active ?? 0) > 0 && (
                <> · {progress.active} active <Spinner size={13} /></>
              )}
            </span>
          </div>
        )}
      </section>

      <section className={`card report-card report-card-${overallKey}`}>
        <div className="section-head">
          <h2 style={{ margin: 0 }}>
            <Icon name="verdict" size={20} /> Cumulative paper report
          </h2>
          <div className="btn-row" style={{ marginTop: 0 }}>
            <button type="button" className="btn btn-small btn-ghost" onClick={refreshReport}>
              <Icon name="refresh" size={14} /> Refresh
            </button>
            <button
              type="button"
              className="btn btn-small btn-ghost"
              onClick={copyOneLiner}
              disabled={!report}
              title={report?.one_liner
                ? `Copy: ${report.one_liner}`
                : 'Copy the cumulative verdict one-liner'}
            >
              <Icon name={copyState === 'copied' ? 'check' : 'copy'} size={14} />
              {copyState === 'copied' ? 'Copied!' : copyState === 'failed' ? 'Copy failed' : 'Copy one-liner'}
            </button>
            <button
              type="button"
              className="btn btn-small btn-ghost"
              onClick={exportJson}
              disabled={exporting}
              title="Download this paper (claims, artifacts, runs, verdicts) as JSON"
            >
              {exporting ? <Spinner size={14} /> : <Icon name="download" size={14} />}
              {exporting ? 'Exporting…' : 'Export JSON'}
            </button>
            <button
              type="button"
              className="btn btn-small"
              onClick={downloadMarkdown}
              disabled={downloading || !report}
            >
              {downloading ? <Spinner size={14} /> : <Icon name="download" size={14} />}
              {downloading ? 'Preparing…' : 'Download cumulative Markdown'}
            </button>
          </div>
        </div>

        {reportLoading && !report && <Loading label="Loading cumulative report…" />}
        {!report && reportError && (
          <p className="muted small report-unavailable" role="note">
            Cumulative report unavailable right now ({reportError.message}) — the rest of
            this page still works. Use Refresh to try again.
          </p>
        )}
        {report && reportError && (
          <p className="muted small report-unavailable" role="note">
            Showing the last loaded report; the latest refresh failed ({reportError.message}).
            {pollHalted && ' Live polling has paused after repeated failures — use Refresh to resume.'}
          </p>
        )}
        <ErrorBox error={downloadError} onRetry={downloadMarkdown} />
        <ErrorBox error={exportError} onRetry={exportJson} />
        {copyState === 'failed' && (
          <p className="muted small" role="alert">
            Clipboard copy was blocked by the browser — select the one-liner
            text below and copy it manually.
          </p>
        )}

        {report && (
          <>
            <div className="report-verdict">
              <span className={`report-verdict-icon report-verdict-icon-${overallKey}`}>
                {verdictState.inProgress
                  ? <Spinner size={30} />
                  : <VerdictIcon verdict={report.overall_verdict} size={30} />}
              </span>
              <div>
                <div className={`report-verdict-word report-verdict-word-${overallKey}`}>
                  {verdictState.label}
                </div>
                {showProvisional && (
                  <p className="report-provisional">
                    Provisional so far: {verdictLabel(verdictState.provisionalVerdict)}{' '}
                    based on done claims — this can still change as the remaining
                    claims finish.
                  </p>
                )}
                {verdictState.progress?.total > 0 && (
                  <p className="report-progress-line">
                    Progress: {verdictState.progress.done ?? 0}/{verdictState.progress.total}{' '}
                    claims done
                    {verdictState.progress.active > 0 && (
                      <> · {verdictState.progress.active} active</>
                    )}
                  </p>
                )}
                {report.one_liner && <p className="report-one-liner" dir="auto">{report.one_liner}</p>}
              </div>
            </div>

            <div className="count-chips" aria-label="Claim verdict counts">
              {COUNT_CHIPS.filter(
                (chip) => chip.key !== 'mixed' || counts.mixed != null
              ).map((chip) => (
                <span key={chip.key} className={`count-chip count-chip-${verdictKey(chip.verdict)}`}>
                  <VerdictIcon verdict={chip.verdict} size={13} />
                  {chip.label} <strong>{counts[chip.key] ?? 0}</strong>
                </span>
              ))}
              <span className="count-chip">
                Total confirmed <strong>{counts.total_confirmed ?? confirmedCount}</strong>
              </span>
              {report.mean_deviation_points != null && (
                <span className="count-chip">
                  Mean deviation <strong>{fmtNum(report.mean_deviation_points, 2)} pts</strong>
                </span>
              )}
            </div>

            {report.rule && <p className="muted small report-rule" dir="auto">{report.rule}</p>}

            {reportClaims.length === 0 ? (
              <p className="muted small">
                No confirmed claims in the cumulative report yet — confirm a claim below,
                then run it (or run all confirmed claims) to build the verdict.
              </p>
            ) : (
              <div className="table-wrap">
                <table className="report-table">
                  <thead>
                    <tr>
                      <th>Claim</th>
                      <th>Reported</th>
                      <th>Reproduced mean ± std</th>
                      <th>CI</th>
                      <th>Deviation</th>
                      <th>Verdict</th>
                      <th>Run</th>
                    </tr>
                  </thead>
                  <tbody>
                    {reportClaims.map((claim) => (
                      <tr key={claim.claim_id}>
                        <td>
                          <strong dir="auto">
                            {[claim.method, claim.metric].filter(Boolean).join(' · ') || `Claim #${claim.claim_id}`}
                          </strong>
                          <div className="muted small" dir="auto">
                            {[claim.dataset, `#${claim.claim_id}`].filter(Boolean).join(' · ')}
                            {claim.status && ` · ${humanize(claim.status)}`}
                          </div>
                        </td>
                        <td>
                          {fmtNum(claim.claimed_value ?? claim.reported_value)}
                          {claim.unit ? ` ${claim.unit}` : ''}
                        </td>
                        <td>
                          {claim.mean == null
                            ? '—'
                            : `${fmtNum(claim.mean)} ± ${fmtNum(claim.std)}${claim.unit ? ` ${claim.unit}` : ''}`}
                          {reportClaimPartialSeeds(claim) && (
                            <div>
                              <PartialSeedsBadge info={reportClaimPartialSeeds(claim)} />
                            </div>
                          )}
                        </td>
                        <td>
                          {claim.ci_low == null || claim.ci_high == null
                            ? '—'
                            : `[${fmtNum(claim.ci_low)}, ${fmtNum(claim.ci_high)}]`}
                        </td>
                        <td>
                          {claim.deviation_points == null
                            ? '—'
                            : `${fmtNum(claim.deviation_points, 2)} pts`}
                        </td>
                        <td><VerdictBadge verdict={claim.verdict || 'Pending'} /></td>
                        <td>
                          {claim.run_id != null
                            ? <Link to={`/runs/${claim.run_id}`}>Run #{claim.run_id}</Link>
                            : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </>
        )}
      </section>
    </>
  );
}

// ---------------------------------------------------------------- claim card

function ClaimCard({
  claim, index, onClaimUpdated, onClaimDeleted, bulkHunt,
  expanded, onToggleExpand, verdictInfo, hidden,
}) {
  const [draft, setDraft] = useState(() => draftFromClaim(claim));
  const [busy, setBusy] = useState(null); // 'save' | 'confirm' | 'hunt'
  const [error, setError] = useState(null);
  const [notice, setNotice] = useState(null);
  const [hunt, setHunt] = useState(null);
  const [runs, setRuns] = useState(null);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState(null);
  // The full card body (edit form, artifacts, run config) mounts on first
  // expand and then stays mounted while collapsed/filtered out, so unsaved
  // draft edits and run-config choices are never lost by collapsing,
  // searching, filtering, sorting, or paging. Claim objects themselves
  // live in the parent; only this local state needs protecting.
  const [everExpanded, setEverExpanded] = useState(false);
  const prevClaimDraft = useRef(draftFromClaim(claim));

  useEffect(() => {
    if (expanded) setEverExpanded(true);
  }, [expanded]);

  const dirty = useMemo(
    () => CLAIM_FIELDS.some(({ key }) => draft[key] !== (claim[key] == null ? '' : String(claim[key]))),
    [draft, claim]
  );

  // If the claim is refreshed from the backend (e.g. re-extraction) and the
  // user has not typed over the old values, adopt the fresh ones.
  useEffect(() => {
    const fresh = draftFromClaim(claim);
    setDraft((current) => {
      const untouched = CLAIM_FIELDS.every(({ key }) => current[key] === prevClaimDraft.current[key]);
      return untouched ? fresh : current;
    });
    prevClaimDraft.current = fresh;
  }, [claim]);

  // Previously hunted artifacts and earlier runs for this claim, if any.
  // Fetched lazily on first expand so a 47-claim paper does not fire two
  // requests per claim on page load. Failures are silent here: the
  // hunt/run actions surface real errors.
  useEffect(() => {
    if (!everExpanded) return undefined;
    let cancelled = false;
    api.listArtifacts(claim.id)
      .then((data) => {
        const artifacts = Array.isArray(data) ? data : data.artifacts || [];
        if (!cancelled && artifacts.length > 0) {
          setHunt((prev) => prev || { artifacts, notes: [] });
        }
      })
      .catch(() => {});
    api.listRuns(claim.id)
      .then((data) => {
        if (!cancelled) setRuns(Array.isArray(data) ? data : data.runs || []);
      })
      .catch(() => { if (!cancelled) setRuns([]); });
    return () => { cancelled = true; };
  }, [claim.id, everExpanded]);

  // A bulk "hunt artifacts for all" refreshes this card's artifact list
  // in place, without visiting the claim.
  useEffect(() => {
    if (bulkHunt) setHunt(bulkHunt);
  }, [bulkHunt]);

  async function saveClaim(extra = {}) {
    const problem = validateDraft(draft);
    if (problem) throw new Error(problem);
    const updated = await api.patchClaim(claim.id, { ...draftToPayload(draft), ...extra });
    onClaimUpdated(updated && updated.id != null ? { ...claim, ...updated } : { ...claim, ...draftToPayload(draft), ...extra });
    return updated;
  }

  async function handleSave() {
    setBusy('save');
    setError(null);
    setNotice(null);
    try {
      await saveClaim();
      setNotice('Claim saved.');
    } catch (e) {
      setError(e);
    } finally {
      setBusy(null);
    }
  }

  async function toggleConfirmed(confirmed) {
    setBusy('confirm');
    setError(null);
    setNotice(null);
    try {
      // Confirming with unsaved edits saves them in the same PATCH, so the
      // confirmed claim is exactly what is on screen.
      if (dirty) {
        await saveClaim({ confirmed });
      } else {
        const updated = await api.confirmClaim(claim.id, confirmed);
        onClaimUpdated(updated && updated.id != null ? { ...claim, ...updated } : { ...claim, confirmed });
      }
      setNotice(confirmed ? 'Claim confirmed — ready to hunt artifacts and run.' : 'Claim un-confirmed.');
    } catch (e) {
      setError(e);
    } finally {
      setBusy(null);
    }
  }

  async function huntArtifacts() {
    setBusy('hunt');
    setError(null);
    try {
      const data = await api.huntArtifacts(claim.id);
      setHunt({
        artifacts: Array.isArray(data) ? data : data.artifacts || [],
        notes: asList(data?.notes),
      });
    } catch (e) {
      setError(e);
    } finally {
      setBusy(null);
    }
  }

  async function confirmDeleteClaim() {
    setDeleting(true);
    setDeleteError(null);
    try {
      await api.deleteClaim(claim.id);
      setDeleteOpen(false);
      if (onClaimDeleted) onClaimDeleted(claim);
    } catch (e) {
      setDeleteError(e);
    } finally {
      setDeleting(false);
    }
  }

  const bodyId = `claim-body-${claim.id}`;
  const summaryTitle = [claim.method, claim.metric].filter(Boolean).join(' · ')
    || 'Untitled claim';

  return (
    <article
      className={`claim-card ${claim.confirmed ? 'claim-confirmed' : ''} ${expanded ? 'claim-expanded' : 'claim-collapsed'}`}
      hidden={hidden}
    >
      <div className="claim-summary">
        <button
          type="button"
          className="claim-summary-btn"
          onClick={() => onToggleExpand(claim.id)}
          aria-expanded={expanded}
          aria-controls={bodyId}
          title={expanded ? 'Collapse this claim' : 'Expand to edit, hunt artifacts and run'}
        >
          <svg
            className={`claim-chevron ${expanded ? 'claim-chevron-open' : ''}`}
            width="16" height="16" viewBox="0 0 24 24" fill="none"
            stroke="currentColor" strokeWidth="2.2"
            strokeLinecap="round" strokeLinejoin="round"
            aria-hidden="true" focusable="false"
          >
            <path d="m9 5 7 7-7 7" />
          </svg>
          <span className="claim-summary-main">
            <span className="claim-summary-title">
              <strong>Claim {index + 1}</strong>
              <span className="muted small">#{claim.id}</span>
              <span className="claim-summary-method" dir="auto">{summaryTitle}</span>
            </span>
            <span className="claim-summary-meta muted small" dir="auto">
              {claim.dataset || 'No dataset'}
              {claim.conditions ? ` · ${claim.conditions}` : ''}
            </span>
          </span>
          <span className="claim-summary-value">
            {fmtNum(claim.reported_value)}
            {claim.unit ? <span className="muted small"> {claim.unit}</span> : null}
          </span>
          {claim.confidence != null && (
            <span className="tag" title="Extraction confidence">
              conf. {fmtNum(claim.confidence, 2)}
            </span>
          )}
          {dirty && <span className="tag tag-unsaved">Unsaved edits</span>}
          {verdictInfo?.verdict && <VerdictBadge verdict={verdictInfo.verdict} />}
          {reportClaimPartialSeeds(verdictInfo) && (
            <PartialSeedsBadge info={reportClaimPartialSeeds(verdictInfo)} />
          )}
          {claim.confirmed
            ? <span className="tag tag-teal">Confirmed</span>
            : <span className="tag">Unconfirmed</span>}
        </button>
        <label className="toggle-field toggle-inline claim-summary-toggle">
          <span className="small" style={{ fontWeight: 600 }}>Confirmed</span>
          <span className="switch">
            <input
              type="checkbox"
              checked={Boolean(claim.confirmed)}
              disabled={busy === 'confirm'}
              onChange={(e) => toggleConfirmed(e.target.checked)}
              aria-label={`Confirm claim ${claim.id}`}
            />
            <span className="track" />
          </span>
        </label>
        <button
          type="button"
          className="btn btn-small btn-danger-ghost claim-delete-btn"
          onClick={() => { setDeleteError(null); setDeleteOpen(true); }}
          aria-label={`Delete claim ${index + 1}`}
          title="Delete this claim (with its artifacts and runs)"
        >
          <Icon name="trash" size={14} /> Delete
        </button>
      </div>
      <ConfirmDialog
        open={deleteOpen}
        title="Delete this claim?"
        confirmLabel="Delete claim"
        danger
        busy={deleting}
        error={deleteError}
        onCancel={() => setDeleteOpen(false)}
        onConfirm={confirmDeleteClaim}
      >
        <p>
          <strong>Claim {index + 1}</strong> ({summaryTitle}
          {claim.dataset ? ` on ${claim.dataset}` : ''}) will be permanently
          deleted, together with its hunted artifacts and replication runs.
        </p>
        <p>This cannot be undone.</p>
      </ConfirmDialog>

      {/* Outside the collapsible body: confirming from the collapsed
          row must show its error/notice without expanding the claim. */}
      {notice && (
        <div className="alert alert-info" role="status" style={{ marginTop: 12 }}>{notice}</div>
      )}
      <ErrorBox error={error} />

      {everExpanded && (
      <div className="claim-body" id={bodyId} hidden={!expanded}>
      <div className="claim-head">
        <h3>
          Claim {index + 1}
          <span className="muted small"> · #{claim.id}</span>
          {claim.confidence != null && (
            <span className="tag" style={{ marginLeft: 10 }}>
              extraction confidence {fmtNum(claim.confidence, 2)}
            </span>
          )}
          {claim.confirmed
            ? <span className="tag tag-teal" style={{ marginLeft: 8 }}>Confirmed</span>
            : <span className="tag" style={{ marginLeft: 8 }}>Unconfirmed</span>}
        </h3>
        <label className="toggle-field toggle-inline">
          <span className="small" style={{ fontWeight: 600 }}>Confirmed</span>
          <span className="switch">
            <input
              type="checkbox"
              checked={Boolean(claim.confirmed)}
              disabled={busy === 'confirm'}
              onChange={(e) => toggleConfirmed(e.target.checked)}
              aria-label={`Confirm claim ${claim.id}`}
            />
            <span className="track" />
          </span>
        </label>
      </div>

      {claim.source_text && <p className="source-text" dir="auto">“{claim.source_text}”</p>}

      <div className="form-grid">
        {CLAIM_FIELDS.map(({ key, label, placeholder, numeric, wide }) => (
          <label key={key} className={`field ${wide ? 'field-wide' : ''}`}>
            {label}
            <input
              type={numeric ? 'number' : 'text'}
              step={numeric ? 'any' : undefined}
              dir={numeric ? undefined : 'auto'}
              value={draft[key]}
              placeholder={placeholder}
              onChange={(e) => setDraft((d) => ({ ...d, [key]: e.target.value }))}
            />
          </label>
        ))}
      </div>

      <div className="btn-row" style={{ marginTop: 2 }}>
        <button type="button" className="btn btn-small btn-secondary" onClick={handleSave} disabled={busy === 'save' || !dirty}>
          {busy === 'save' ? 'Saving…' : dirty ? 'Save claim edits' : 'Saved'}
        </button>
        <button type="button" className="btn btn-small btn-ghost" onClick={huntArtifacts} disabled={busy === 'hunt'}>
          {busy === 'hunt' ? 'Hunting artifacts…' : hunt ? 'Re-hunt artifacts' : 'Hunt artifacts'}
        </button>
        {dirty && <span className="muted small">Unsaved edits</span>}
      </div>

      <ArtifactList hunt={hunt} />

      <RunConfig claim={claim} dirty={dirty} onError={setError} />

      {runs && runs.length > 0 && (
        <div className="previous-runs">
          <h4>Previous runs</h4>
          <ul className="run-list">
            {[...runs].reverse().map((run) => (
              <li key={run.id}>
                <Link to={`/runs/${run.id}`}>Run #{run.id}</Link>
                <StatusBadge status={run.status} />
                {run.verdict && <VerdictBadge verdict={run.verdict} />}
                {run.mean != null && !isActiveRun(run) && partialSeedInfo(run) && (
                  <PartialSeedsBadge info={partialSeedInfo(run)} />
                )}
                <span className="muted small">
                  {modeLabel(run.mode || run.config?.mode)} · {fmtDate(run.created_at)}
                  {run.mean != null && ` · mean ${fmtNum(run.mean)}`}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
      </div>
      )}
    </article>
  );
}

// ------------------------------------------------------------ bulk actions

function BulkClaimActions({
  paperId, paperTitle, claims, onClaimsReplaced, onBulkHunt,
  onAllClaimsDeleted,
}) {
  const [busy, setBusy] = useState(null); // 'confirm' | 'unconfirm' | 'hunt'
  const [error, setError] = useState(null);
  const [summary, setSummary] = useState(null);
  const [deleteAllOpen, setDeleteAllOpen] = useState(false);
  const [deleteAllText, setDeleteAllText] = useState('');
  const [deletingAll, setDeletingAll] = useState(false);
  const [deleteAllError, setDeleteAllError] = useState(null);

  const total = claims.length;
  const confirmed = claims.filter((c) => c.confirmed).length;
  if (total === 0) return null;

  async function setAllConfirmed(value) {
    setBusy(value ? 'confirm' : 'unconfirm');
    setError(null);
    setSummary(null);
    try {
      const result = value
        ? await api.confirmAllClaims(paperId)
        : await api.unconfirmAllClaims(paperId);
      if (Array.isArray(result?.claims)) onClaimsReplaced(result.claims);
      const changed = result?.changed ?? 0;
      setSummary(
        value
          ? `Confirmed ${result?.confirmed_count ?? total} of ${total} claims` +
            (changed ? ` (${changed} newly confirmed).` : ' (all were already confirmed).')
          : `Un-confirmed ${changed} claim${changed === 1 ? '' : 's'}; ` +
            `${result?.confirmed_count ?? 0} still confirmed.`
      );
    } catch (e) {
      setError(e);
    } finally {
      setBusy(null);
    }
  }

  async function huntAll() {
    setBusy('hunt');
    setError(null);
    setSummary(null);
    try {
      const result = await api.huntAllClaims(paperId, 'auto');
      const perClaim = Array.isArray(result?.claims) ? result.claims : [];
      const byClaimId = {};
      for (const entry of perClaim) {
        byClaimId[entry.claim_id] = {
          artifacts: Array.isArray(entry.artifacts) ? entry.artifacts : [],
          notes: [
            ...asList(entry.notes),
            ...(entry.error ? [`Hunt failed for this claim: ${entry.error}`] : []),
          ],
        };
      }
      onBulkHunt(byClaimId);
      const hunted = result?.hunted_claims ?? perClaim.length;
      const artifacts = result?.total_artifacts ?? 0;
      const failed = result?.failed_claims ?? 0;
      setSummary(
        `Hunted artifacts for ${hunted} claim${hunted === 1 ? '' : 's'} ` +
        `(${result?.scope === 'confirmed' ? 'confirmed claims' : 'all claims'}): ` +
        `${artifacts} artifact${artifacts === 1 ? '' : 's'} stored` +
        (failed ? `; ${failed} claim${failed === 1 ? '' : 's'} failed — see its card.` : '.')
      );
    } catch (e) {
      setError(e);
    } finally {
      setBusy(null);
    }
  }

  async function deleteAllClaims() {
    setDeletingAll(true);
    setDeleteAllError(null);
    try {
      const result = await api.deleteAllClaims(paperId);
      setDeleteAllOpen(false);
      setDeleteAllText('');
      // The bar unmounts once claims hit zero, so the result notice is
      // owned by the page (which also clears list/report state).
      if (onAllClaimsDeleted) onAllClaimsDeleted(result);
    } catch (e) {
      setDeleteAllError(e);
    } finally {
      setDeletingAll(false);
    }
  }

  return (
    <div className="bulk-actions">
      <div className="btn-row" style={{ marginTop: 0 }}>
        <strong className="small">Bulk actions</strong>
        <button
          type="button"
          className="btn btn-small"
          onClick={() => setAllConfirmed(true)}
          disabled={busy !== null || confirmed === total}
          title={confirmed === total ? 'Every claim is already confirmed' : 'Confirm every claim on this paper'}
        >
          {busy === 'confirm' ? <Spinner size={14} /> : <Icon name="check" size={14} />}
          {busy === 'confirm' ? 'Confirming…' : `Confirm all (${total})`}
        </button>
        <button
          type="button"
          className="btn btn-small btn-ghost"
          onClick={() => setAllConfirmed(false)}
          disabled={busy !== null || confirmed === 0}
          title={confirmed === 0 ? 'No confirmed claims' : 'Un-confirm every claim on this paper'}
        >
          {busy === 'unconfirm' ? 'Un-confirming…' : 'Unconfirm all'}
        </button>
        <button
          type="button"
          className="btn btn-small btn-secondary"
          onClick={huntAll}
          disabled={busy !== null}
          title={confirmed > 0
            ? 'Hunt artifacts for every confirmed claim'
            : 'Hunt artifacts for every claim'}
        >
          {busy === 'hunt' ? <Spinner size={14} /> : <Icon name="hunt" size={14} />}
          {busy === 'hunt'
            ? 'Hunting for all…'
            : `Hunt artifacts for all${confirmed > 0 ? ` confirmed (${confirmed})` : ` (${total})`}`}
        </button>
        <button
          type="button"
          className="btn btn-small btn-danger-ghost"
          onClick={() => {
            setDeleteAllError(null);
            setDeleteAllText('');
            setDeleteAllOpen(true);
          }}
          disabled={busy !== null || deletingAll}
          title="Delete every claim on this paper (with artifacts and runs)"
        >
          <Icon name="trash" size={14} />
          {`Delete all claims (${total})`}
        </button>
        <span className="muted small">
          {confirmed} of {total} confirmed — per-claim controls below still work.
        </span>
      </div>
      {summary && <div className="alert alert-info" role="status" dir="auto" style={{ marginTop: 10 }}>{summary}</div>}
      <ErrorBox error={error} />
      <ConfirmDialog
        open={deleteAllOpen}
        title="Delete ALL claims?"
        confirmLabel={`Delete all ${total} claims`}
        cancelLabel="Keep claims"
        danger
        busy={deletingAll}
        error={deleteAllError}
        confirmDisabled={deleteAllText.trim() !== 'DELETE'}
        onCancel={() => { setDeleteAllOpen(false); setDeleteAllText(''); }}
        onConfirm={deleteAllClaims}
      >
        <p>
          All {total} claim{total === 1 ? '' : 's'} of{' '}
          <strong dir="auto">{paperTitle || `Paper #${paperId}`}</strong> will be
          permanently deleted, together with their hunted artifacts,
          replication runs, verdicts and reports. The paper itself is
          kept. Active runs will be cancelled as part of the deletion.
        </p>
        <p><strong>This cannot be undone.</strong> Type <strong>DELETE</strong> to confirm.</p>
        <label className="field" style={{ marginBottom: 0 }}>
          Type DELETE to confirm
          <input
            type="text"
            value={deleteAllText}
            onChange={(e) => setDeleteAllText(e.target.value)}
            placeholder="DELETE"
            autoComplete="off"
            aria-label="Type DELETE to confirm deleting all claims"
          />
        </label>
      </ConfirmDialog>
    </div>
  );
}

// ------------------------------------------------- claim list search/filter

const CLAIM_PAGE_SIZE = 10;

const CLAIM_FILTERS = [
  { key: 'all', label: 'All' },
  { key: 'confirmed', label: 'Confirmed' },
  { key: 'unconfirmed', label: 'Unconfirmed' },
  { key: 'verdict', label: 'With verdict' },
  { key: 'pending', label: 'Pending' },
];

const CLAIM_SORTS = [
  { key: 'original', label: 'Original order' },
  { key: 'confidence-desc', label: 'Confidence: high to low' },
  { key: 'confidence-asc', label: 'Confidence: low to high' },
  { key: 'value-desc', label: 'Reported value: high to low' },
  { key: 'value-asc', label: 'Reported value: low to high' },
];

// A claim counts as "with verdict" only once the cumulative report holds a
// settled verdict for it; no report entry (e.g. unconfirmed) or a Pending
// entry means it is still pending.
function hasFinalVerdict(verdictInfo) {
  if (!verdictInfo?.verdict) return false;
  const key = verdictKey(verdictInfo.verdict);
  return key !== 'pending' && key !== 'unknown';
}

function claimMatchesFilter(claim, filter, verdictInfo) {
  if (filter === 'confirmed') return Boolean(claim.confirmed);
  if (filter === 'unconfirmed') return !claim.confirmed;
  if (filter === 'verdict') return hasFinalVerdict(verdictInfo);
  if (filter === 'pending') return !hasFinalVerdict(verdictInfo);
  return true;
}

function claimMatchesQuery(claim, query) {
  const tokens = normalizeSearchText(query).trim().split(/\s+/).filter(Boolean);
  if (tokens.length === 0) return true;
  const haystack = normalizeSearchText(
    [
      claim.method, claim.dataset, claim.metric, claim.unit, claim.conditions,
      claim.source_text, claim.reported_value, `#${claim.id}`, claim.id,
    ]
      .filter((v) => v != null && v !== '')
      .join(' ')
  );
  return tokens.every((token) => haystack.includes(token));
}

function sortClaims(claims, sort) {
  if (sort === 'original') return claims;
  const field = sort.startsWith('confidence') ? 'confidence' : 'reported_value';
  const direction = sort.endsWith('-asc') ? 1 : -1;
  return [...claims].sort((a, b) => {
    const av = a[field] == null || Number.isNaN(Number(a[field])) ? null : Number(a[field]);
    const bv = b[field] == null || Number.isNaN(Number(b[field])) ? null : Number(b[field]);
    if (av == null && bv == null) return 0;
    if (av == null) return 1; // missing values always sort last
    if (bv == null) return -1;
    return (av - bv) * direction;
  });
}

function ClaimListToolbar({
  query, onQuery, filter, onFilter, sort, onSort, counts,
  shown, filteredCount, total, onExpandAll, onCollapseAll,
  anyExpanded, allFilteredExpanded,
}) {
  return (
    <div className="claim-toolbar-controls">
      <div className="claim-toolbar-row">
        <label className="claim-search">
          <span className="small" style={{ fontWeight: 600 }}>Search claims</span>
          <input
            type="search"
            value={query}
            onChange={(e) => onQuery(e.target.value)}
            placeholder="Method, dataset, metric or value…"
            aria-label="Search claims by method, dataset, metric or value"
          />
        </label>
        <label className="claim-sort">
          <span className="small" style={{ fontWeight: 600 }}>Sort</span>
          <select value={sort} onChange={(e) => onSort(e.target.value)} aria-label="Sort claims">
            {CLAIM_SORTS.map((s) => (
              <option key={s.key} value={s.key}>{s.label}</option>
            ))}
          </select>
        </label>
        <div className="btn-row claim-expand-row" style={{ marginTop: 0 }}>
          <button
            type="button"
            className="btn btn-small btn-ghost"
            onClick={onExpandAll}
            disabled={filteredCount === 0 || allFilteredExpanded}
            title="Expand every claim matching the current search/filter and show them all"
          >
            Expand all
          </button>
          <button
            type="button"
            className="btn btn-small btn-ghost"
            onClick={onCollapseAll}
            disabled={!anyExpanded}
            title="Collapse every expanded claim"
          >
            Collapse all
          </button>
        </div>
      </div>
      <div className="claim-toolbar-row">
        <div className="filter-chips" role="group" aria-label="Filter claims">
          {CLAIM_FILTERS.map((f) => (
            <button
              key={f.key}
              type="button"
              className={`filter-chip ${filter === f.key ? 'filter-chip-active' : ''}`}
              onClick={() => onFilter(f.key)}
              aria-pressed={filter === f.key}
            >
              {f.label} <strong>{counts[f.key] ?? 0}</strong>
            </button>
          ))}
        </div>
        <span className="muted small" role="status">
          Showing {shown} of {filteredCount} claims
          {filteredCount !== total && ` (${total} total on this paper)`}
        </span>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- add claim

function AddClaimForm({ paperId, onAdded }) {
  const [open, setOpen] = useState(false);
  const [draft, setDraft] = useState(() =>
    Object.fromEntries(CLAIM_FIELDS.map(({ key }) => [key, '']))
  );
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  async function submit(e) {
    e.preventDefault();
    setError(null);
    const problem = validateDraft(draft);
    if (problem) return setError(new Error(problem));
    setBusy(true);
    try {
      const claim = await api.addClaim(paperId, draftToPayload(draft));
      if (claim?.id == null) throw new Error('The backend added the claim but returned no ID.');
      onAdded(claim);
      setDraft(Object.fromEntries(CLAIM_FIELDS.map(({ key }) => [key, ''])));
      setOpen(false);
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  if (!open) {
    return (
      <div className="btn-row">
        <button type="button" className="btn btn-ghost" onClick={() => setOpen(true)}>
          Add a claim manually
        </button>
        <span className="muted small">
          Extraction missed one? Enter it by hand — it goes through the same
          confirm, hunt and run steps.
        </span>
      </div>
    );
  }

  return (
    <form className="add-claim" onSubmit={submit}>
      <h3>Add a claim manually</h3>
      <ErrorBox error={error} />
      <div className="form-grid">
        {CLAIM_FIELDS.map(({ key, label, placeholder, numeric, wide }) => (
          <label key={key} className={`field ${wide ? 'field-wide' : ''}`}>
            {label}
            <input
              type={numeric ? 'number' : 'text'}
              step={numeric ? 'any' : undefined}
              dir={numeric ? undefined : 'auto'}
              value={draft[key]}
              placeholder={placeholder}
              onChange={(e) => setDraft((d) => ({ ...d, [key]: e.target.value }))}
            />
          </label>
        ))}
      </div>
      <div className="btn-row" style={{ marginTop: 2 }}>
        <button type="submit" className="btn" disabled={busy}>
          {busy ? 'Adding…' : 'Add claim'}
        </button>
        <button type="button" className="btn btn-ghost" onClick={() => setOpen(false)} disabled={busy}>
          Cancel
        </button>
      </div>
    </form>
  );
}

// ---------------------------------------------------------------- page

export default function PaperDetail() {
  const { id } = useParams();
  const navigate = useNavigate();
  const [paper, setPaper] = useState(null);
  const [claims, setClaims] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [extracting, setExtracting] = useState(false);
  const [notice, setNotice] = useState(null);
  const [bulkHunts, setBulkHunts] = useState({});
  // Claim list UX: nothing auto-expands — with dozens of extracted claims
  // the summary rows are the scannable view, and the user opens the claims
  // they want to work on (or uses Expand all / search / filters).
  const [expandedClaimIds, setExpandedClaimIds] = useState(() => new Set());
  const [claimQuery, setClaimQuery] = useState('');
  const [claimFilter, setClaimFilter] = useState('all');
  const [claimSort, setClaimSort] = useState('original');
  const [visibleClaimCount, setVisibleClaimCount] = useState(CLAIM_PAGE_SIZE);
  // Latest per-claim verdicts from the cumulative report (lifted up from
  // BatchAndReport, which owns fetching/polling it): claim_id -> report row.
  const [reportVerdicts, setReportVerdicts] = useState({});
  // Bumped on every claim mutation so BatchAndReport refetches the
  // cumulative report even when counts do not change (claim edit,
  // re-extract rewriting existing claims).
  const [reportRevision, setReportRevision] = useState(0);
  const invalidateReport = useCallback(() => setReportRevision((v) => v + 1), []);
  const [editingTitle, setEditingTitle] = useState(false);
  const [titleDraft, setTitleDraft] = useState('');
  const [savingTitle, setSavingTitle] = useState(false);
  const [titleError, setTitleError] = useState(null);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.getPaper(id);
      setPaper(data);
      setClaims(Array.isArray(data.claims) ? data.claims : []);
    } catch (e) {
      setError(e);
    } finally {
      setLoading(false);
    }
  }, [id]);

  useEffect(() => { load(); }, [load]);

  // Refine the tab title once the paper is known (App sets the
  // generic "Paper #id" title on navigation).
  useEffect(() => {
    if (paper?.title) {
      document.title = `${paper.title} · Research Replication Engine`;
    }
  }, [paper?.title]);

  async function extractClaims() {
    setExtracting(true);
    setError(null);
    setNotice(null);
    try {
      const data = await api.extractClaims(id);
      const extracted = Array.isArray(data) ? data : data.claims || [];
      const method = !Array.isArray(data) && data.method ? ` (${humanize(data.method)})` : '';
      if (extracted.length > 0) {
        // Merge by ID so manually added claims are not wiped by a re-extract.
        setClaims((prev) => {
          const byId = new Map(prev.map((c) => [c.id, c]));
          for (const claim of extracted) byId.set(claim.id, { ...byId.get(claim.id), ...claim });
          return [...byId.values()];
        });
        setNotice(
          `Extracted ${extracted.length} claim${extracted.length === 1 ? '' : 's'}${method}. ` +
          'Edit anything extraction got wrong, then confirm the claims worth replicating.'
        );
      } else {
        setNotice(
          `No quantitative claims were found in this paper${method}. ` +
          'You can add one manually below if the paper reports a number extraction missed.'
        );
      }
      // Re-extraction may have rewritten existing claims (same IDs,
      // same counts) — the cumulative report must not keep serving
      // verdicts computed from the pre-extract claim values.
      invalidateReport();
    } catch (e) {
      setError(e);
    } finally {
      setExtracting(false);
    }
  }

  async function confirmDeletePaper() {
    setDeleting(true);
    setDeleteError(null);
    try {
      await api.deletePaper(id);
      navigate('/');
    } catch (e) {
      setDeleteError(e);
      setDeleting(false);
    }
  }

  const updateClaim = useCallback((updated) => {
    setClaims((prev) => prev.map((c) => (c.id === updated.id ? updated : c)));
    invalidateReport();
  }, [invalidateReport]);

  const handleClaimDeleted = useCallback((deleted) => {
    setClaims((prev) => prev.filter((c) => c.id !== deleted.id));
    setExpandedClaimIds((prev) => {
      const next = new Set(prev);
      next.delete(deleted.id);
      return next;
    });
    setBulkHunts((prev) => {
      const next = { ...prev };
      delete next[deleted.id];
      return next;
    });
    setNotice(
      `Claim #${deleted.id} deleted. The cumulative report refreshes to match.`
    );
    invalidateReport();
  }, [invalidateReport]);

  const handleAllClaimsDeleted = useCallback((result) => {
    setClaims([]);
    setExpandedClaimIds(new Set());
    setBulkHunts({});
    setReportVerdicts({});
    const deleted = result?.claims_deleted ?? 0;
    const runs = result?.runs_deleted ?? 0;
    const cancelled = result?.active_runs_cancelled ?? 0;
    setNotice(
      `Deleted all ${deleted} claim${deleted === 1 ? '' : 's'}` +
      (runs ? ` and ${runs} run${runs === 1 ? '' : 's'}` : '') +
      (cancelled ? ` (${cancelled} active run${cancelled === 1 ? '' : 's'} cancelled)` : '') +
      '. The cumulative report refreshes to match — re-extract or add a claim to start again.'
    );
    invalidateReport();
  }, [invalidateReport]);

  const handleReportClaims = useCallback((reportClaims) => {
    setReportVerdicts((prev) => {
      const next = {};
      for (const row of reportClaims) {
        if (row?.claim_id != null) next[row.claim_id] = row;
      }
      // The report polls every few seconds while runs are active; keep the
      // previous object when nothing verdict-relevant changed so the claim
      // list does not re-render on every poll.
      const prevKeys = Object.keys(prev);
      const nextKeys = Object.keys(next);
      const unchanged = prevKeys.length === nextKeys.length && nextKeys.every((key) => {
        const a = prev[key];
        const b = next[key];
        return a && a.verdict === b.verdict && a.status === b.status && a.run_id === b.run_id;
      });
      return unchanged ? prev : next;
    });
  }, []);

  const toggleClaimExpanded = useCallback((claimId) => {
    setExpandedClaimIds((prev) => {
      const next = new Set(prev);
      if (next.has(claimId)) next.delete(claimId);
      else next.add(claimId);
      return next;
    });
  }, []);

  // Changing what matches resets paging back to the first page.
  function changeClaimQuery(value) {
    setClaimQuery(value);
    setVisibleClaimCount(CLAIM_PAGE_SIZE);
  }
  function changeClaimFilter(value) {
    setClaimFilter(value);
    setVisibleClaimCount(CLAIM_PAGE_SIZE);
  }
  function changeClaimSort(value) {
    setClaimSort(value);
    setVisibleClaimCount(CLAIM_PAGE_SIZE);
  }

  function startEditingTitle() {
    setTitleDraft(paper?.title || '');
    setTitleError(null);
    setEditingTitle(true);
  }

  function cancelEditingTitle() {
    setEditingTitle(false);
    setTitleError(null);
  }

  async function saveTitle(e) {
    e.preventDefault();
    const title = titleDraft.trim();
    if (!title) {
      setTitleError(new Error('Title cannot be empty.'));
      return;
    }
    if (title === (paper?.title || '')) {
      setEditingTitle(false);
      return;
    }
    setSavingTitle(true);
    setTitleError(null);
    try {
      const updated = await api.patchPaper(id, { title });
      setPaper((prev) => {
        if (!prev) return prev;
        // Merge only fields the backend actually returned so a partial
        // paper payload cannot blank out abstract/text/claims held here.
        const merged = { ...prev };
        if (updated && typeof updated === 'object') {
          for (const [key, value] of Object.entries(updated)) {
            if (value !== null && value !== undefined) merged[key] = value;
          }
        }
        merged.title = updated?.title || title;
        return merged;
      });
      setEditingTitle(false);
      setNotice('Paper title updated.');
    } catch (err) {
      setTitleError(err);
    } finally {
      setSavingTitle(false);
    }
  }

  if (loading) return <Loading label="Loading paper…" />;

  if (!paper) {
    return (
      <>
        <h1>Paper not available</h1>
        <ErrorBox error={error} onRetry={load} />
        <Link className="btn btn-ghost" to="/">Back to dashboard</Link>
      </>
    );
  }

  const confirmedCount = claims.filter((c) => c.confirmed).length;
  const paperText = paper.text || paper.full_text || '';

  const originalIndexById = new Map(claims.map((claim, i) => [claim.id, i]));
  const filterCounts = {
    all: claims.length,
    confirmed: confirmedCount,
    unconfirmed: claims.length - confirmedCount,
    verdict: claims.filter((c) => hasFinalVerdict(reportVerdicts[c.id])).length,
    pending: claims.filter((c) => !hasFinalVerdict(reportVerdicts[c.id])).length,
  };
  const filteredClaims = sortClaims(
    claims.filter(
      (claim) => claimMatchesFilter(claim, claimFilter, reportVerdicts[claim.id])
        && claimMatchesQuery(claim, claimQuery)
    ),
    claimSort
  );
  const shownClaimCount = Math.min(visibleClaimCount, filteredClaims.length);
  const visibleClaimIds = new Set(
    filteredClaims.slice(0, shownClaimCount).map((claim) => claim.id)
  );
  // Render every claim in sorted order and hide the ones filtered/paged
  // out, instead of unmounting them: a card's unsaved edits and run-config
  // state live inside the card, and searching must not throw them away.
  const orderedClaims = sortClaims(claims, claimSort);
  const allFilteredExpanded = filteredClaims.length > 0
    && filteredClaims.every((claim) => expandedClaimIds.has(claim.id));

  function expandAllFiltered() {
    setExpandedClaimIds((prev) => {
      const next = new Set(prev);
      for (const claim of filteredClaims) next.add(claim.id);
      return next;
    });
    // Expanding claims that paging hides would look like nothing happened.
    setVisibleClaimCount(Math.max(CLAIM_PAGE_SIZE, filteredClaims.length));
  }

  return (
    <>
      <p className="small"><Link to="/">← Dashboard</Link></p>
      {editingTitle ? (
        <form className="title-edit" onSubmit={saveTitle}>
          <label className="title-edit-label" htmlFor="paper-title-input">Paper title</label>
          <div className="title-edit-row">
            <input
              id="paper-title-input"
              type="text"
              value={titleDraft}
              dir="auto"
            onChange={(e) => setTitleDraft(e.target.value)}
              onKeyDown={(e) => { if (e.key === 'Escape') cancelEditingTitle(); }}
              placeholder={`Paper #${paper.id}`}
              autoFocus
              disabled={savingTitle}
            />
            <button type="submit" className="btn" disabled={savingTitle || !titleDraft.trim()}>
              {savingTitle ? <Spinner size={15} /> : <Icon name="check" size={15} />}
              {savingTitle ? 'Saving…' : 'Save'}
            </button>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={cancelEditingTitle}
              disabled={savingTitle}
            >
              Cancel
            </button>
          </div>
          <ErrorBox error={titleError} />
        </form>
      ) : (
        <div className="paper-title-row">
          <h1 dir="auto">{paper.title || `Paper #${paper.id}`}</h1>
          <div className="paper-title-actions">
          <button
            type="button"
            className="btn btn-small btn-ghost"
            onClick={startEditingTitle}
            aria-label="Edit paper title"
            title="Edit paper title"
          >
            <Icon name="edit" size={14} /> Edit title
          </button>
          <button
            type="button"
            className="btn btn-small btn-danger-ghost"
            onClick={() => { setDeleteError(null); setDeleteOpen(true); }}
          >
            <Icon name="trash" size={14} /> Delete paper
          </button>
          </div>
        </div>
      )}
      <ConfirmDialog
        open={deleteOpen}
        title="Delete this paper?"
        confirmLabel="Delete paper"
        danger
        busy={deleting}
        error={deleteError}
        onCancel={() => setDeleteOpen(false)}
        onConfirm={confirmDeletePaper}
      >
        <p>
          <strong dir="auto">{paper.title || `Paper #${paper.id}`}</strong> will be permanently
          deleted, together with its {claims.length} claim(s) and{' '}
          {paper.runs_count ?? 0} run(s) — including artifacts, verdicts and reports.
        </p>
        {(paper.active_runs ?? 0) > 0 && (
          <p>
            {paper.active_runs} run(s) are still queued/running; they will be
            cancelled as part of the deletion.
          </p>
        )}
        <p>This cannot be undone.</p>
      </ConfirmDialog>
      <div className="meta" style={{ marginBottom: 18 }}>
        {paper.source && <span className="tag">{paperSourceLabel(paper.source)}</span>}
        {paper.arxiv_id && <span>arXiv: <strong>{paper.arxiv_id}</strong></span>}
        <span>Submitted {fmtDate(paper.created_at)}</span>
        <span>Paper ID <strong>{paper.id}</strong></span>
        <span>{claims.length} claim{claims.length === 1 ? '' : 's'} · {confirmedCount} confirmed</span>
      </div>

      {notice && <div className="alert alert-info">{notice}</div>}
      <ErrorBox error={error} onRetry={load} />

      {(paper.abstract || paperText) && (
        <section className="card">
          {paper.abstract && (
            <>
              <h2>Abstract</h2>
              <p style={{ margin: 0 }} dir="auto">{paper.abstract}</p>
            </>
          )}
          {paperText && (
            <details style={{ marginTop: paper.abstract ? 12 : 0 }}>
              <summary>Paper text held by the backend ({paperText.length.toLocaleString()} characters)</summary>
              <pre className="report" dir="auto">{paperText}</pre>
            </details>
          )}
        </section>
      )}

      <BatchAndReport
        key={paper.id}
        paperId={paper.id}
        confirmedCount={confirmedCount}
        initialActiveRuns={paper.active_runs ?? 0}
        onReportClaims={handleReportClaims}
        reportRevision={reportRevision}
      />

      <section className="card card-accent">
        <div className="section-head">
          <h2 style={{ margin: 0 }}>
            Quantitative claims{' '}
            {claims.length > 0 && (
              <span className="muted small">({confirmedCount} of {claims.length} confirmed)</span>
            )}
          </h2>
          <button type="button" className="btn" onClick={extractClaims} disabled={extracting}>
            {extracting ? 'Extracting…' : claims.length ? 'Re-extract claims' : 'Extract claims'}
          </button>
        </div>
        <p className="muted small">
          Steps 2–4 of the workflow, per claim: edit and confirm the claim, hunt for the
          artifacts behind it, then configure and start the replication run. Confirmation
          is the human checkpoint — extraction proposes, you dispose.
        </p>

        {claims.length > 0 && (
          <div className="claim-toolbar">
            <BulkClaimActions
              paperId={paper.id}
              paperTitle={paper.title}
              claims={claims}
              onClaimsReplaced={(fresh) => { setClaims(fresh); invalidateReport(); }}
              onBulkHunt={(byClaimId) => setBulkHunts((prev) => ({ ...prev, ...byClaimId }))}
              onAllClaimsDeleted={handleAllClaimsDeleted}
            />
            <ClaimListToolbar
              query={claimQuery}
              onQuery={changeClaimQuery}
              filter={claimFilter}
              onFilter={changeClaimFilter}
              sort={claimSort}
              onSort={changeClaimSort}
              counts={filterCounts}
              shown={shownClaimCount}
              filteredCount={filteredClaims.length}
              total={claims.length}
              onExpandAll={expandAllFiltered}
              onCollapseAll={() => setExpandedClaimIds(new Set())}
              anyExpanded={expandedClaimIds.size > 0}
              allFilteredExpanded={allFilteredExpanded}
            />
          </div>
        )}

        {claims.length === 0 ? (
          <EmptyState title="No claims yet">
            <p>Use “Extract claims” to pull quantitative claims out of this paper, or add one manually below.</p>
          </EmptyState>
        ) : (
          <>
            {filteredClaims.length === 0 && (
              <EmptyState title="No claims match">
                <p>
                  No claim matches the current search/filter. Clear the search
                  or pick “All” to see every claim again — nothing was deleted.
                </p>
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() => { changeClaimQuery(''); changeClaimFilter('all'); }}
                >
                  Clear search &amp; filter
                </button>
              </EmptyState>
            )}
            {orderedClaims.map((claim) => (
              <ClaimCard
                key={claim.id}
                claim={claim}
                index={originalIndexById.get(claim.id) ?? 0}
                onClaimUpdated={updateClaim}
                onClaimDeleted={handleClaimDeleted}
                bulkHunt={bulkHunts[claim.id]}
                expanded={expandedClaimIds.has(claim.id)}
                onToggleExpand={toggleClaimExpanded}
                verdictInfo={reportVerdicts[claim.id]}
                hidden={!visibleClaimIds.has(claim.id)}
              />
            ))}
            {filteredClaims.length > shownClaimCount && (
              <div className="btn-row claim-show-more">
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() => setVisibleClaimCount((n) => n + CLAIM_PAGE_SIZE)}
                >
                  Show {Math.min(CLAIM_PAGE_SIZE, filteredClaims.length - shownClaimCount)} more
                  {' '}({filteredClaims.length - shownClaimCount} remaining)
                </button>
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() => setVisibleClaimCount(filteredClaims.length)}
                >
                  Show all {filteredClaims.length}
                </button>
              </div>
            )}
          </>
        )}

        <AddClaimForm
          paperId={paper.id}
          onAdded={(claim) => {
            setClaims((prev) => [...prev, claim]);
            invalidateReport();
            // Land the user on the claim they just added, expanded, even if
            // a search/filter/paging would otherwise hide it.
            setClaimQuery('');
            setClaimFilter('all');
            setVisibleClaimCount((n) => Math.max(n, claims.length + 1));
            setExpandedClaimIds((prev) => new Set(prev).add(claim.id));
            setNotice('Claim added. Confirm it when it reads exactly as the paper reports it.');
          }}
        />
      </section>
    </>
  );
}
