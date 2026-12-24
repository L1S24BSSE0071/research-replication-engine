import { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import {
  api, asList, fmtDate, fmtNum, humanize, isActiveRun, modeLabel,
  partialSeedInfo, verdictKey, verdictLabel,
} from '../api.js';
import {
  downloadBlob, ErrorBox, Loading, PartialSeedsBadge, StatusBadge,
  UncontrolledDetails,
} from '../components/ui.jsx';
import { Icon, Spinner, VerdictIcon } from '../components/illustrations.jsx';

const VERDICT_SUB = {
  replicated: 'The reproduced result matches the claimed value within tolerance.',
  partial: 'The reproduced result is in the right direction but materially off the claimed value.',
  'not-replicated': 'The reproduced result does not match the claimed value.',
  'not-reproducible': 'The experiment could not be re-run — missing artifacts, data, or method detail. The report records what was missing.',
  mixed: 'Some claims replicated and others did not.',
  pending: 'Verdict pending or not yet issued.',
  unknown: 'Verdict pending or not yet issued.',
};

const POLL_MS = 1500;

function durationText(run) {
  if (!run.started_at || !run.finished_at) return null;
  const seconds = Math.round((new Date(run.finished_at) - new Date(run.started_at)) / 1000);
  if (Number.isNaN(seconds) || seconds < 0) return null;
  if (seconds < 60) return `${seconds}s`;
  return `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
}

// ---------------------------------------------------------- live progress
// Backend contract (run.progress): {stage, stage_label, percent,
// completed_seeds, total_seeds, current_seed, last_activity_at,
// stage_started_at, stages:[{key,label,status,started_at,finished_at}],
// seed_statuses:[{seed,status,value}]}. Everything below degrades to
// derived values when an older payload omits some of it.

const STAGE_DEFS = [
  { key: 'queued', label: 'Queued', icon: 'queue' },
  { key: 'hunting', label: 'Hunting artifacts', icon: 'hunt' },
  { key: 'generating', label: 'Generating code', icon: 'llm' },
  { key: 'building', label: 'Building environment', icon: 'box' },
  { key: 'running', label: 'Running seeds', icon: 'flask' },
  { key: 'verdict', label: 'Verdict', icon: 'verdict' },
];

const LOG_TAIL_LINES = 200;
const HEARTBEAT_WARN_SECONDS = 30;

function parseTime(value) {
  if (value == null || value === '') return null;
  if (typeof value === 'number') {
    // Epoch seconds vs milliseconds, defensively.
    return value < 1e12 ? value * 1000 : value;
  }
  const t = new Date(value).getTime();
  return Number.isNaN(t) ? null : t;
}

function fmtElapsed(ms) {
  if (ms == null || Number.isNaN(ms) || ms < 0) return null;
  const seconds = Math.floor(ms / 1000);
  if (seconds < 60) return `${seconds}s`;
  const minutes = Math.floor(seconds / 60);
  const rest = String(seconds % 60).padStart(2, '0');
  if (minutes < 60) return `${minutes}m ${rest}s`;
  return `${Math.floor(minutes / 60)}h ${String(minutes % 60).padStart(2, '0')}m ${rest}s`;
}

function fmtClock(value) {
  const t = parseTime(value);
  if (t == null) return null;
  return new Date(t).toLocaleTimeString(undefined, {
    hour: '2-digit', minute: '2-digit', second: '2-digit',
  });
}

function normalizeStageStatus(status) {
  const s = String(status || '').toLowerCase();
  if (['done', 'completed', 'complete', 'succeeded', 'success', 'finished'].includes(s)) return 'done';
  if (['active', 'running', 'in_progress', 'in progress', 'current'].includes(s)) return 'active';
  if (['failed', 'error', 'errored'].includes(s)) return 'failed';
  if (['skipped', 'skip', 'not_applicable', 'n/a'].includes(s)) return 'skipped';
  return 'pending';
}

function normalizeStages(progress, run) {
  const backendStages = Array.isArray(progress?.stages) ? progress.stages : [];
  const byKey = new Map(
    backendStages
      .filter((s) => s && s.key)
      .map((s) => [String(s.key).toLowerCase(), s])
  );
  const status = String(run?.status || '').toLowerCase();
  const active = isActiveRun(run);
  const currentKey = String(progress?.stage || '').toLowerCase();
  const currentIndex = STAGE_DEFS.findIndex((d) => d.key === currentKey);

  return STAGE_DEFS.map((def, i) => {
    const raw = byKey.get(def.key);
    let stageStatus;
    if (raw?.status) {
      stageStatus = normalizeStageStatus(raw.status);
    } else if (status === 'completed' || status === 'not_reproducible') {
      // A finished run walked the whole pipeline; not_reproducible still
      // issued its verdict, so the verdict stage counts as done.
      stageStatus = 'done';
    } else if (currentIndex >= 0) {
      if (i < currentIndex) stageStatus = 'done';
      else if (i === currentIndex) {
        stageStatus = active ? 'active' : status === 'failed' ? 'failed' : 'skipped';
      } else {
        stageStatus = active ? 'pending' : 'skipped';
      }
    } else if (active) {
      const fallbackIndex = status === 'queued' ? 0 : 4; // queued / running seeds
      stageStatus = i < fallbackIndex ? 'done' : i === fallbackIndex ? 'active' : 'pending';
    } else {
      stageStatus = 'pending';
    }
    // A stale "active" stage on a terminal run must not spin forever.
    if (stageStatus === 'active' && !active) {
      stageStatus = status === 'completed' || status === 'not_reproducible'
        ? 'done'
        : status === 'failed' ? 'failed' : 'skipped';
    }
    return {
      ...def,
      label: raw?.label || (def.key === currentKey && progress?.stage_label) || def.label,
      status: stageStatus,
      startedAt: raw?.started_at
        || (def.key === currentKey ? progress?.stage_started_at : null)
        || null,
      finishedAt: raw?.finished_at || null,
    };
  });
}

function normalizeSeedStatuses(progress, run, results) {
  const resultBySeed = new Map(results.map((r) => [String(r.seed), r]));
  const backend = Array.isArray(progress?.seed_statuses) ? progress.seed_statuses : [];
  if (backend.length > 0) {
    return backend
      .filter((s) => s && s.seed != null)
      .map((s) => {
        const raw = String(s.status || '').toLowerCase();
        const seedStatus = ['done', 'completed', 'complete', 'succeeded'].includes(raw)
          ? 'done'
          : ['running', 'active', 'in_progress'].includes(raw)
            ? 'running'
            : ['failed', 'error', 'errored'].includes(raw)
              ? 'failed'
              : 'pending';
        return {
          seed: s.seed,
          // Same stale-state guard as stages: no running seed on a dead run.
          status: seedStatus === 'running' && !isActiveRun(run)
            ? (String(run?.status || '').toLowerCase() === 'failed' ? 'failed' : 'pending')
            : seedStatus,
          value: s.value ?? resultBySeed.get(String(s.seed))?.value ?? null,
        };
      });
  }
  // Fallback for old payloads: config seeds + finished results + current seed.
  const configSeeds = Array.isArray(run?.config?.seeds) ? run.config.seeds : [];
  const seeds = configSeeds.length > 0 ? configSeeds : results.map((r) => r.seed);
  return seeds.map((seed) => {
    const result = resultBySeed.get(String(seed));
    if (result) return { seed, status: 'done', value: result.value ?? null };
    if (isActiveRun(run) && progress?.current_seed != null
      && String(progress.current_seed) === String(seed)) {
      return { seed, status: 'running', value: null };
    }
    return { seed, status: 'pending', value: null };
  });
}

function StageTimeline({ stages, now }) {
  return (
    <ol className="stage-timeline" aria-label="Run stage timeline">
      {stages.map((stage) => {
        const started = parseTime(stage.startedAt);
        const finished = parseTime(stage.finishedAt);
        const elapsed = started != null
          ? fmtElapsed((finished ?? (stage.status === 'active' ? now : null)) - started)
          : null;
        return (
          <li key={stage.key} className={`stage stage-${stage.status}`}>
            <span className="stage-node" aria-hidden="true">
              {stage.status === 'done' ? (
                <Icon name="check" size={16} />
              ) : stage.status === 'active' ? (
                <Spinner size={17} />
              ) : stage.status === 'failed' ? (
                <Icon name="x" size={15} />
              ) : stage.status === 'skipped' ? (
                <Icon name="skip" size={15} />
              ) : (
                <Icon name={stage.icon} size={16} />
              )}
            </span>
            <span className="stage-label">{stage.label}</span>
            <span className="stage-status">{humanize(stage.status)}</span>
            <span className="stage-times">
              {started != null && <span>Started {fmtClock(started)}</span>}
              {finished != null && <span>Finished {fmtClock(finished)}</span>}
              {elapsed && (
                <span className="stage-elapsed">
                  {stage.status === 'active' ? `Running for ${elapsed}` : `Took ${elapsed}`}
                </span>
              )}
              {started == null && stage.status === 'pending' && <span>Not started</span>}
              {started == null && stage.status === 'skipped' && <span>Skipped</span>}
            </span>
          </li>
        );
      })}
    </ol>
  );
}

function SeedChips({ seedStatuses }) {
  if (seedStatuses.length === 0) return null;
  return (
    <div className="seed-chips" aria-label="Per-seed status">
      {seedStatuses.map(({ seed, status, value }) => (
        <span
          key={seed}
          className={`seed-chip seed-chip-${status}`}
          title={`Seed ${seed}: ${status}${status === 'done' && value != null ? ` (${fmtNum(value)})` : ''}`}
        >
          {status === 'running' ? (
            <Spinner size={13} />
          ) : status === 'done' ? (
            <Icon name="check" size={13} />
          ) : status === 'failed' ? (
            <Icon name="x" size={13} />
          ) : (
            <Icon name="clock" size={13} />
          )}
          Seed {seed}
          <span className="seed-chip-state">
            {status === 'done' && value != null ? fmtNum(value) : humanize(status)}
          </span>
        </span>
      ))}
    </div>
  );
}

function KeyValueTable({ data, emptyText }) {
  const entries = data && typeof data === 'object' && !Array.isArray(data)
    ? Object.entries(data).filter(([, v]) => v !== null && v !== undefined && v !== '')
    : [];
  if (entries.length === 0) return <p className="muted">{emptyText}</p>;
  return (
    <div className="table-wrap">
    <table className="kv-table">
      <tbody>
        {entries.map(([key, value]) => (
          <tr key={key}>
            <th scope="row">{humanize(key)}</th>
            <td dir="auto">
              {typeof value === 'boolean'
                ? (value ? 'Yes' : 'No')
                : Array.isArray(value)
                  ? value.join(', ')
                  : typeof value === 'object'
                    ? JSON.stringify(value)
                    : String(value)}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
    </div>
  );
}

export default function RunDetail() {
  const { id } = useParams();
  const navigate = useNavigate();
  const [run, setRun] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [pollError, setPollError] = useState(null);
  const [cancelling, setCancelling] = useState(false);
  const [cancelError, setCancelError] = useState(null);
  const [retrying, setRetrying] = useState(false);
  const [retryError, setRetryError] = useState(null);
  const [downloading, setDownloading] = useState(false);
  const [downloadError, setDownloadError] = useState(null);
  const [reportPreview, setReportPreview] = useState(null);
  // Bumped per preview fetch so the preview <details> remounts open
  // for fresh content without fighting the user's toggling between fetches.
  const [previewVersion, setPreviewVersion] = useState(0);
  const [previewing, setPreviewing] = useState(false);
  const [now, setNow] = useState(() => Date.now());
  const [logPinned, setLogPinned] = useState(true);
  const logsRef = useRef(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setRun(await api.getRun(id));
      setPollError(null);
    } catch (e) {
      setError(e);
    } finally {
      setLoading(false);
    }
  }, [id]);

  useEffect(() => { load(); }, [load]);

  // Tab title: App sets "Run #id" on navigation; add the live status
  // once known so a background tab shows whether the run finished.
  useEffect(() => {
    if (run?.id != null) {
      const statusText = run.status ? ` (${humanize(run.status)})` : '';
      document.title = `Run #${run.id}${statusText} · Research Replication Engine`;
    }
  }, [run?.id, run?.status]);

  // Live polling while the run is queued/running; stops at any terminal
  // status (completed / failed / cancelled / not_reproducible).
  const active = isActiveRun(run);
  // Once the run is terminal, a stale poll error must not linger over
  // the final state.
  useEffect(() => {
    if (run && !active) setPollError(null);
  }, [run, active]);
  useEffect(() => {
    if (!active) return undefined;
    let cancelled = false;
    let timer = null;
    const poll = async () => {
      try {
        const fresh = await api.getRun(id);
        if (cancelled) return;
        setRun(fresh);
        setPollError(null);
        if (isActiveRun(fresh)) timer = setTimeout(poll, POLL_MS);
      } catch (e) {
        if (cancelled) return;
        setPollError(e);
        // 404 (run deleted) / 401 (session no longer authorised) will
        // not fix themselves by retrying — stop polling and say so.
        // Transient failures keep the last known state and keep polling.
        if (e?.status === 404 || e?.status === 401) return;
        timer = setTimeout(poll, POLL_MS);
      }
    };
    timer = setTimeout(poll, POLL_MS);
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [id, active]);

  // 1s tick driving the elapsed timers and heartbeat while the run is live.
  useEffect(() => {
    if (!active) return undefined;
    setNow(Date.now());
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [active]);

  // Live log tail: keep the <pre> scrolled to the bottom while the run is
  // active, but only while the reader is pinned near the bottom — scrolling
  // up to read earlier lines must not be fought.
  const rawLogs = typeof run?.logs === 'string' ? run.logs : asList(run?.logs).join('\n');
  useEffect(() => {
    if (!active || !logPinned) return;
    const el = logsRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [rawLogs, active, logPinned]);

  async function cancelRun() {
    setCancelling(true);
    setCancelError(null);
    try {
      const updated = await api.cancelRun(id);
      if (updated && updated.id != null) {
        setRun(updated);
      } else {
        setRun(await api.getRun(id));
      }
    } catch (e) {
      setCancelError(e);
    } finally {
      setCancelling(false);
    }
  }

  // Re-run a finished run with the exact same config; the backend queues
  // a new run (201) or refuses with 409 while the claim has an active run.
  async function retryRun() {
    setRetrying(true);
    setRetryError(null);
    try {
      const result = await api.retryRun(id);
      const newRun = result?.run || result;
      if (newRun?.id != null && String(newRun.id) !== String(id)) {
        navigate(`/runs/${newRun.id}`);
        return;
      }
      throw new Error('The re-run was queued but the backend returned no new run ID.');
    } catch (e) {
      setRetryError(
        e?.status === 409
          ? new Error(
              `Cannot re-run yet: ${e.message || 'this claim already has an active run.'} ` +
              'Wait for it to finish (or cancel it), then try again.'
            )
          : e
      );
      setRetrying(false);
    }
  }

  async function fetchMarkdown() {
    const markdown = await api.getReportMarkdown(id);
    return typeof markdown === 'string' ? markdown : JSON.stringify(markdown, null, 2);
  }

  async function downloadReport() {
    setDownloading(true);
    setDownloadError(null);
    try {
      const text = reportPreview ?? (await fetchMarkdown());
      downloadBlob(
        new Blob([text], { type: 'text/markdown;charset=utf-8' }),
        `replication-report-run-${id}.md`
      );
    } catch (e) {
      setDownloadError(e);
    } finally {
      setDownloading(false);
    }
  }

  async function previewReport() {
    setPreviewing(true);
    setDownloadError(null);
    try {
      setReportPreview(await fetchMarkdown());
      setPreviewVersion((v) => v + 1);
    } catch (e) {
      setDownloadError(e);
    } finally {
      setPreviewing(false);
    }
  }

  if (loading) return <Loading label="Loading run…" />;

  if (!run) {
    return (
      <>
        <h1>Run not available</h1>
        <ErrorBox error={error} onRetry={load} />
        <Link className="btn btn-ghost" to="/">Back to dashboard</Link>
      </>
    );
  }

  const status = String(run.status || '').toLowerCase();
  const results = Array.isArray(run.results) ? run.results : [];
  const values = results.map((r) => Number(r.value)).filter((v) => !Number.isNaN(v));
  const claimed = run.claimed_value == null ? null : Number(run.claimed_value);
  const mean = run.mean == null ? null : Number(run.mean);

  // Chart scale that also works for negative values.
  const scaleValues = [...values, ...(claimed == null ? [] : [claimed])];
  const scaleMin = Math.min(0, ...scaleValues);
  const scaleMax = Math.max(0, ...scaleValues);
  const scaleRange = (scaleMax - scaleMin) * 1.1 || 1;
  const pctOf = (v) => Math.max(0, Math.min(100, ((Number(v) - scaleMin) / scaleRange) * 100));

  const progress = run.progress || {};
  const totalSeeds = progress.total_seeds
    ?? (Array.isArray(run.config?.seeds) ? run.config.seeds.length : null)
    ?? (results.length || null);
  const completedSeeds = progress.completed_seeds ?? results.length;
  // Weighted overall percent from the backend; seed fraction as fallback.
  const backendPct = progress.percent == null || Number.isNaN(Number(progress.percent))
    ? null
    : Math.max(0, Math.min(100, Math.round(Number(progress.percent))));
  const seedPct = totalSeeds ? Math.min(100, Math.round((completedSeeds / totalSeeds) * 100)) : null;
  const progressPct = backendPct ?? seedPct;

  const stages = normalizeStages(progress, run);
  const activeStage = stages.find((s) => s.status === 'active') || null;
  const stageLabel = progress.stage_label
    || activeStage?.label
    || (progress.stage ? humanize(progress.stage) : null);
  const seedStatuses = normalizeSeedStatuses(progress, run, results);

  // Ticking elapsed: whole run (from start, or creation while queued) and
  // the current stage.
  const runStartedAt = parseTime(run.started_at) ?? parseTime(run.created_at);
  const runFinishedAt = parseTime(run.finished_at);
  const runElapsed = runStartedAt == null
    ? null
    : fmtElapsed((runFinishedAt ?? (active ? now : null)) - runStartedAt);
  const stageStartedAt = parseTime(progress.stage_started_at)
    ?? parseTime(activeStage?.startedAt);
  const stageElapsed = active && stageStartedAt != null
    ? fmtElapsed(now - stageStartedAt)
    : null;

  // Heartbeat: how long since the backend last reported activity.
  const lastActivityAt = parseTime(progress.last_activity_at) ?? parseTime(run.updated_at);
  const heartbeatSeconds = lastActivityAt == null
    ? null
    : Math.max(0, Math.floor((now - lastActivityAt) / 1000));
  const heartbeatStale = active && heartbeatSeconds != null
    && heartbeatSeconds > HEARTBEAT_WARN_SECONDS;
  const heartbeatText = heartbeatSeconds == null
    ? 'Last activity unknown'
    : `Last activity ${fmtElapsed(heartbeatSeconds * 1000)} ago`;

  const verdict = run.verdict || (status === 'not_reproducible' ? 'not_reproducible' : null);
  const key = verdictKey(verdict);
  const notes = asList(run.notes);
  const assumptions = asList(run.assumptions);
  const logs = rawLogs;
  const logLines = logs ? logs.replace(/\n+$/, '').split('\n') : [];
  const logTail = logLines.slice(-LOG_TAIL_LINES).join('\n');
  const logTruncated = logLines.length > LOG_TAIL_LINES;
  const relDiff = claimed != null && mean != null && claimed !== 0
    ? ((mean - claimed) / Math.abs(claimed)) * 100
    : null;
  // Terminal run that completed fewer seeds than configured: the mean/CI
  // (and the verdict drawn from them) rest on the completed seeds only,
  // so flag it prominently instead of presenting a full-seed result.
  const partialSeeds = !active && mean != null && Number.isFinite(mean)
    ? partialSeedInfo(run)
    : null;
  const partialSeedsText = partialSeeds
    ? partialSeeds.completed != null && partialSeeds.expected != null
      ? `Partial: ${partialSeeds.completed} of ${partialSeeds.expected} seeds completed — mean/CI from completed seeds only.`
      : 'Partial seeds — mean/CI from completed seeds only.'
    : null;
  const duration = durationText(run);

  const banner = active
    ? {
        className: 'verdict-unknown',
        word: status === 'queued' ? 'Queued' : 'Running',
        sub: stageLabel
          ? `Stage: ${stageLabel}${progress.current_seed != null ? ` · seed ${progress.current_seed}` : ''}. This page updates live.`
          : 'The experiment is re-running across seeds. This page updates live; the verdict comes from the numbers.',
      }
    : status === 'failed'
      ? {
          className: 'verdict-not-replicated',
          word: 'Run failed',
          sub: 'The re-run errored before producing a verdict. Check the logs and notes below, fix the cause, then re-run with the same config or start a new run from the paper page.',
        }
      : status === 'cancelled'
        ? {
            className: 'verdict-not-reproducible',
            word: 'Run cancelled',
            sub: 'This run was cancelled before it finished, so no verdict was issued. Partial per-seed results, if any, are shown below.',
          }
        : {
            className: `verdict-${key}`,
            word: verdictLabel(verdict),
            sub: VERDICT_SUB[key],
          };

  return (
    <>
      <p className="small">
        <Link to="/">← Dashboard</Link>
        {run.paper_id != null && (
          <> · <Link to={`/papers/${run.paper_id}`}>Paper #{run.paper_id}</Link></>
        )}
      </p>
      <h1 className="page-title"><Icon name="flask" size={28} /> Replication run #{run.id}</h1>
      <div className="meta" style={{ marginBottom: 18 }}>
        <StatusBadge status={run.status} />
        {run.claim_id != null && <span>Claim ID <strong>{run.claim_id}</strong></span>}
        <span>Mode <strong>{modeLabel(run.mode || run.config?.mode)}</strong></span>
        {run.experiment && <span>Experiment <strong>{humanize(run.experiment)}</strong></span>}
        <span>Created {fmtDate(run.created_at)}</span>
        {run.started_at && <span>Started {fmtDate(run.started_at)}</span>}
        {run.finished_at && <span>Finished {fmtDate(run.finished_at)}</span>}
        {duration && <span>Duration <strong>{duration}</strong></span>}
        {active && runElapsed && (
          <span>
            {status === 'queued' ? 'Waiting for' : 'Elapsed'} <strong>{runElapsed}</strong>
          </span>
        )}
        <span>{results.length} seed result{results.length === 1 ? '' : 's'}</span>
      </div>

      {pollError && (
        <div className="alert alert-warn" role="alert">
          <span dir="auto">
            {pollError.status === 404 || pollError.status === 401 ? (
              <>
                <strong>Live updates stopped.</strong> {pollError.message}{' '}
                {pollError.status === 404
                  ? 'This run may have been deleted.'
                  : 'Your session may no longer be authorised.'}{' '}
                Showing the last known state; reload the page to check again.
              </>
            ) : (
              <>
                <strong>Live updates interrupted.</strong> {pollError.message} Showing the last
                known state and still retrying.
              </>
            )}
          </span>
        </div>
      )}
      <ErrorBox error={cancelError} onRetry={active ? cancelRun : undefined} />
      <ErrorBox error={retryError} />
      <ErrorBox error={downloadError} onRetry={downloadReport} />

      <div className={`verdict-banner ${banner.className}`}>
        <div className="verdict-word">
          {active ? <Spinner size={28} /> : <VerdictIcon verdict={verdict || banner.word} size={30} />}
          {banner.word}
        </div>
        <div className="verdict-sub">{banner.sub}</div>
        {!active && ['failed', 'cancelled', 'completed', 'not_reproducible'].includes(status) && (
          <div className="btn-row banner-actions">
            <button
              type="button"
              className="btn btn-ghost btn-small"
              onClick={retryRun}
              disabled={retrying}
              title="Queue a new run for this claim with the exact same configuration"
            >
              {retrying ? <Spinner size={14} /> : <Icon name="refresh" size={14} />}
              {retrying ? 'Queueing re-run…' : 'Re-run with same config'}
            </button>
          </div>
        )}
        {active && (
          <div className="progress-block">
            <div
              className="progress-track"
              role="progressbar"
              aria-valuenow={progressPct ?? undefined}
              aria-valuemin="0"
              aria-valuemax="100"
              aria-label="Overall run progress"
            >
              <div
                className={`progress-fill ${progressPct == null ? 'progress-indeterminate' : ''}`}
                style={progressPct == null ? undefined : { width: `${progressPct}%` }}
              />
            </div>
            <div className="progress-label">
              {progressPct != null && <strong>{progressPct}% overall · </strong>}
              {totalSeeds
                ? `${completedSeeds} of ${totalSeeds} seeds complete`
                : 'Waiting for the first seed to complete'}
              {progress.current_seed != null && ` · current seed ${progress.current_seed}`}
              {stageLabel && ` · ${stageLabel}`}
            </div>
            <div className="live-meta">
              {runElapsed && (
                <span className="live-chip">
                  <Icon name="clock" size={14} />
                  {status === 'queued' ? 'Waiting' : 'Elapsed'} {runElapsed}
                </span>
              )}
              {stageElapsed && (
                <span className="live-chip">
                  <Icon name="activity" size={14} />
                  {stageLabel || 'Current stage'} for {stageElapsed}
                </span>
              )}
              <span
                className={`live-chip heartbeat ${heartbeatStale ? 'heartbeat-warn' : ''}`}
                role={heartbeatStale ? 'alert' : undefined}
                title={lastActivityAt != null ? `Last backend activity at ${fmtClock(lastActivityAt)}` : undefined}
              >
                <Icon name={heartbeatStale ? 'alert' : 'activity'} size={14} />
                {heartbeatText}
                {heartbeatStale && ' — no update for over 30s; a long step may still be running'}
              </span>
            </div>
            <button type="button" className="btn btn-ghost btn-small" onClick={cancelRun} disabled={cancelling}>
              {cancelling ? 'Cancelling…' : 'Cancel run'}
            </button>
          </div>
        )}
      </div>

      {partialSeeds && (
        <div className="alert alert-warn partial-seeds-alert" role="alert">
          <Icon name="alert" size={18} />
          <span>
            {partialSeedsText} The verdict above is based on fewer seeds than
            configured — re-run to get the full seed set before relying on it.
          </span>
        </div>
      )}

      <section className="card timeline-card">
        <div className="section-head">
          <h2 className="section-title" style={{ margin: 0 }}>
            <Icon name="activity" size={20} /> {active ? 'Live run progress' : 'Run timeline'}
          </h2>
          <div className="timeline-summary">
            {runElapsed && (
              <span>
                {active
                  ? `${status === 'queued' ? 'Waiting' : 'Elapsed'} ${runElapsed}`
                  : `Total ${runElapsed}`}
              </span>
            )}
            {active && stageElapsed && (
              <span>{stageLabel || 'Current stage'} for {stageElapsed}</span>
            )}
            {active && (
              <span className={`heartbeat heartbeat-light ${heartbeatStale ? 'heartbeat-warn' : ''}`}>
                <Icon name={heartbeatStale ? 'alert' : 'activity'} size={14} />
                {heartbeatText}
                {heartbeatStale && ' — may be stuck on a long step'}
              </span>
            )}
          </div>
        </div>
        <StageTimeline stages={stages} now={now} />
      </section>

      <section className="card">
        <h2 className="section-title"><Icon name="chart" size={20} /> Claimed vs reproduced</h2>
        {mean == null && !active ? (
          <p className="muted">
            No reproduced mean for this run
            {status === 'not_reproducible' || key === 'not-reproducible'
              ? ' — the experiment could not be re-run, so there is nothing to compare against the claim.'
              : '.'}{' '}
            The claimed value was <strong>{fmtNum(run.claimed_value)}</strong>.
          </p>
        ) : (
          <div className="compare">
            <div className="box">
              <div className="cap">Claimed value</div>
              <div className="big">{fmtNum(run.claimed_value)}</div>
              <div className="muted small">As reported in the paper</div>
            </div>
            <div className="box">
              <div className="cap">Reproduced mean ± std</div>
              <div className="big">
                {mean == null ? '…' : `${fmtNum(run.mean)} ± ${fmtNum(run.std)}`}
              </div>
              <div className="muted small">
                Across {results.length} seed{results.length === 1 ? '' : 's'}
                {relDiff != null && ` · ${relDiff >= 0 ? '+' : ''}${fmtNum(relDiff, 2)}% vs claim`}
              </div>
              {partialSeeds && (
                <div><PartialSeedsBadge info={partialSeeds} /></div>
              )}
            </div>
            <div className="box">
              <div className="cap">Confidence interval</div>
              <div className="big" style={{ fontSize: 24 }}>
                {run.ci_low == null || run.ci_high == null
                  ? '—'
                  : `[${fmtNum(run.ci_low)}, ${fmtNum(run.ci_high)}]`}
              </div>
              <div className="muted small">
                {claimed != null && run.ci_low != null && run.ci_high != null
                  ? claimed >= Number(run.ci_low) && claimed <= Number(run.ci_high)
                    ? 'Claimed value falls inside the interval'
                    : 'Claimed value falls outside the interval'
                  : 'Interval for the reproduced mean'}
              </div>
              {partialSeeds && (
                <div><PartialSeedsBadge info={partialSeeds} /></div>
              )}
            </div>
          </div>
        )}
        {notes.length > 0 && (
          <ul className="hunt-notes" style={{ marginTop: 16 }}>
            {notes.map((note, i) => <li key={i} dir="auto">{note}</li>)}
          </ul>
        )}
      </section>

      <section className="card">
        <h2 className="section-title"><Icon name="layers" size={20} /> Per-seed results</h2>
        <SeedChips seedStatuses={seedStatuses} />
        {results.length === 0 ? (
          <p className="muted">
            {active
              ? 'No seed has finished yet — results will appear here as they complete.'
              : 'No per-seed results were recorded for this run.'}
          </p>
        ) : (
          <>
            <div className="seed-chart" aria-label="Bar chart of reproduced value per seed">
              {results.map((r, i) => (
                <div className="seed-row" key={`${r.seed}-${i}`}>
                  <span>Seed {r.seed}</span>
                  <div className="seed-bar-track">
                    <div className="seed-bar" style={{ width: `${pctOf(r.value)}%` }} />
                    {claimed != null && (
                      <div
                        className="seed-bar-claimed"
                        style={{ left: `${pctOf(claimed)}%` }}
                        title={`Claimed: ${fmtNum(claimed)}`}
                      />
                    )}
                  </div>
                  <strong>{fmtNum(r.value)}</strong>
                </div>
              ))}
            </div>
            <div className="chart-legend">
              <span><span className="legend-swatch" style={{ background: 'var(--teal-600)' }} />Reproduced value</span>
              {claimed != null && (
                <span><span className="legend-swatch" style={{ background: 'var(--navy-900)', width: 4 }} />Claimed value ({fmtNum(run.claimed_value)})</span>
              )}
            </div>

            <div className="table-wrap" style={{ marginTop: 18 }}>
              <table>
                <thead>
                  <tr><th>Seed</th><th>Reproduced value</th><th>Difference from claim</th></tr>
                </thead>
                <tbody>
                  {results.map((r, i) => (
                    <tr key={`${r.seed}-${i}`}>
                      <td>{r.seed}</td>
                      <td>{fmtNum(r.value)}</td>
                      <td>{claimed == null ? '—' : fmtNum(Number(r.value) - claimed)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </section>

      <section className="card">
        <h2 className="section-title"><Icon name="code" size={20} /> Run logs</h2>
        {/* Logs details is uncontrolled: starts open while live/failed,
            then the reader owns it — polling never snaps it shut. */}
        {logs ? (
          <UncontrolledDetails key={id} defaultOpen={active || status === 'failed'}>
            <summary>{active ? 'Live logs (updates while running)' : 'Show logs'}</summary>
            <div className="logs-toolbar">
              <span className="muted small">
                {logTruncated
                  ? `Showing the last ${LOG_TAIL_LINES} of ${logLines.length.toLocaleString()} lines.`
                  : `${logLines.length.toLocaleString()} line${logLines.length === 1 ? '' : 's'}.`}
                {active && (logPinned
                  ? ' Auto-scrolling to the latest line — scroll up to pause.'
                  : ' Auto-scroll paused while you read earlier lines.')}
              </span>
              {active && !logPinned && (
                <button
                  type="button"
                  className="btn btn-small btn-ghost"
                  onClick={() => {
                    setLogPinned(true);
                    const el = logsRef.current;
                    if (el) el.scrollTop = el.scrollHeight;
                  }}
                >
                  Jump to latest
                </button>
              )}
            </div>
            <pre
              dir="auto"
              className="report logs"
              ref={logsRef}
              onScroll={(e) => {
                const el = e.currentTarget;
                const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
                setLogPinned((prev) => (prev === nearBottom ? prev : nearBottom));
              }}
            >
              {logTail}
            </pre>
          </UncontrolledDetails>
        ) : (
          <p className="muted">No logs were recorded for this run{active ? ' yet' : ''}.</p>
        )}
      </section>

      <div className="grid grid-2">
        <section className="card">
          <h2 className="section-title"><Icon name="confirm" size={20} /> Assumptions</h2>
          {assumptions.length > 0 ? (
            <ul className="plain-list">
              {assumptions.map((a, i) => <li key={i} dir="auto">{a}</li>)}
            </ul>
          ) : (
            <p className="muted">No assumptions were recorded for this run.</p>
          )}
          <p className="muted small">
            Every reconstruction choice is listed here so the verdict can be audited —
            the numbers, not the AI, decide the outcome.
          </p>
        </section>

        <section className="card">
          <h2 className="section-title"><Icon name="server" size={20} /> Environment</h2>
          <KeyValueTable
            data={run.environment}
            emptyText="No environment details were recorded for this run."
          />
        </section>

        <section className="card">
          <h2 className="section-title"><Icon name="configure" size={20} /> Run configuration</h2>
          <KeyValueTable
            data={run.config}
            emptyText="No configuration was recorded for this run."
          />
        </section>

        <section className="card card-accent">
          <h2 className="section-title"><Icon name="verdict" size={20} /> Report</h2>
          <p className="muted">
            The full replication report as Markdown: claim, artifacts, per-seed numbers,
            assumptions, environment and verdict.
            {active && ' Available once the run finishes.'}
          </p>
          <div className="btn-row">
            <button
              type="button"
              className="btn btn-large"
              onClick={downloadReport}
              disabled={downloading || active}
            >
              {downloading ? (<><Spinner size={16} /> Preparing…</>) : (<><Icon name="download" size={16} /> Download Markdown report</>)}
            </button>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={previewReport}
              disabled={previewing || active}
            >
              {previewing ? 'Loading…' : reportPreview ? 'Refresh preview' : 'Preview report'}
            </button>
          </div>
          {reportPreview && (
            <UncontrolledDetails key={previewVersion} defaultOpen style={{ marginTop: 14 }}>
              <summary>Report preview (Markdown)</summary>
              <pre className="report" dir="auto">{reportPreview}</pre>
            </UncontrolledDetails>
          )}
          <div className="btn-row">
            {run.paper_id != null && (
              <Link className="btn btn-ghost" to={`/papers/${run.paper_id}`}>Back to paper</Link>
            )}
            <Link className="btn btn-ghost" to="/submit">Submit another paper</Link>
            <Link className="btn btn-ghost" to="/">Dashboard</Link>
          </div>
        </section>
      </div>
    </>
  );
}
