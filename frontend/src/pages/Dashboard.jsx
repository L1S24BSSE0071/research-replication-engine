import { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { api, fmtDate, formatBytes, humanize, MAX_UPLOAD_BYTES, normalizeSearchText, paperPartialSeedInfo, paperSourceLabel, paperVerdictState, verdictKey } from '../api.js';
import { CapabilityPill, ConfirmDialog, DuplicateWarning, ErrorBox, InfoDialog, Loading, EmptyState, PartialSeedsBadge, VerdictBadge } from '../components/ui.jsx';
import { HeroIllustration, Icon, PipelineIcon, Spinner } from '../components/illustrations.jsx';

const WORKFLOW = [
  {
    title: 'Submit a paper',
    body: 'Paste text, give an arXiv ID, or upload a PDF of a computational / ML paper whose result is a number produced by code on data.',
  },
  {
    title: 'Confirm claims',
    body: 'Quantitative claims (dataset, method, metric, reported value, conditions) are extracted, then edited and confirmed by a human — extraction proposes, you dispose.',
  },
  {
    title: 'Hunt artifacts',
    body: 'The engine searches for the code, data and models behind each claim and records what it found, and what is missing.',
  },
  {
    title: 'Configure the run',
    body: 'Choose author code or reimplementation, the seeds, timeout, Docker isolation and network access, then launch the re-run.',
  },
  {
    title: 'Read the verdict',
    body: 'Replicated, Partially Replicated, Not Replicated or Not Reproducible — decided by the reproduced numbers across seeds, with a full report.',
  },
];

function claimCount(paper) {
  if (Array.isArray(paper.claims)) return paper.claims.length;
  if (paper.claims_count != null) return paper.claims_count;
  if (paper.claim_count != null) return paper.claim_count;
  return null;
}

function confirmedCount(paper) {
  if (paper.confirmed_count != null) return paper.confirmed_count;
  if (Array.isArray(paper.claims)) return paper.claims.filter((c) => c.confirmed).length;
  return null;
}

// Segment colours are CSS variables (--donut-* in styles.css) so the donut
// brightens appropriately in dark mode.
const VERDICT_SEGMENTS = [
  { key: 'replicated', label: 'Replicated', color: 'var(--donut-replicated)' },
  { key: 'partial', label: 'Partially Replicated', color: 'var(--donut-partial)' },
  { key: 'mixed', label: 'Mixed', color: 'var(--donut-mixed)' },
  { key: 'not-replicated', label: 'Not Replicated', color: 'var(--donut-not-replicated)' },
  { key: 'not-reproducible', label: 'Not Reproducible', color: 'var(--donut-not-reproducible)' },
  { key: 'pending', label: 'Pending', color: 'var(--donut-pending)' },
];

// Donut of papers' overall verdicts, drawn as SVG stroke segments.
// Honesty rule: a paper whose runs are still in progress counts as Pending
// here, never as its provisional verdict.
function VerdictDonut({ papers }) {
  const counts = Object.fromEntries(VERDICT_SEGMENTS.map((seg) => [seg.key, 0]));
  let inProgressCount = 0;
  for (const paper of papers) {
    const state = paperVerdictState(paper);
    if (state.inProgress) {
      inProgressCount += 1;
      counts.pending += 1;
      continue;
    }
    const key = verdictKey(paper.overall_verdict);
    counts[key === 'unknown' ? 'pending' : key] += 1;
  }
  const total = papers.length;
  const radius = 42;
  const circumference = 2 * Math.PI * radius;
  let offset = 0;
  const segments = VERDICT_SEGMENTS.filter((seg) => counts[seg.key] > 0).map((seg) => {
    const fraction = total ? counts[seg.key] / total : 0;
    const dash = fraction * circumference;
    const segEl = { ...seg, count: counts[seg.key], dash, offset };
    offset += dash;
    return segEl;
  });
  return (
    <div className="donut-wrap">
      <svg
        className="donut"
        viewBox="0 0 110 110"
        role="img"
        aria-label={
          total === 0
            ? 'No papers yet, so no verdict distribution'
            : `Verdict distribution across ${total} papers: ` +
              segments.map((seg) => `${seg.count} ${seg.label}`).join(', ')
        }
      >
        <circle cx="55" cy="55" r={radius} fill="none" stroke="var(--donut-track)" strokeWidth="15" />
        {segments.map((seg) => (
          <circle
            key={seg.key}
            cx="55"
            cy="55"
            r={radius}
            fill="none"
            stroke={seg.color}
            strokeWidth="15"
            strokeDasharray={`${Math.max(seg.dash - 2, 0.5)} ${circumference - seg.dash + 2}`}
            strokeDashoffset={-seg.offset}
            transform="rotate(-90 55 55)"
          />
        ))}
        <text x="55" y="52" textAnchor="middle" className="donut-total">{total}</text>
        <text x="55" y="68" textAnchor="middle" className="donut-caption">
          paper{total === 1 ? '' : 's'}
        </text>
      </svg>
      <ul className="donut-legend">
        {VERDICT_SEGMENTS.map((seg) => (
          <li key={seg.key} className={counts[seg.key] === 0 ? 'donut-legend-zero' : ''}>
            <span className="legend-swatch" style={{ background: seg.color }} />
            {seg.label}
            <strong>{counts[seg.key]}</strong>
          </li>
        ))}
      </ul>
      {inProgressCount > 0 && (
        <p className="donut-note">
          {inProgressCount} paper{inProgressCount === 1 ? ' is' : 's are'} still in
          progress and count{inProgressCount === 1 ? 's' : ''} as Pending above —
          provisional verdicts are not counted until every claim finishes.
        </p>
      )}
    </div>
  );
}

// ------------------------------------------------- paper search/filter/sort

const PAPER_VERDICT_FILTERS = [
  { value: '', label: 'All verdicts' },
  { value: 'Replicated', label: 'Replicated' },
  { value: 'Partially Replicated', label: 'Partially Replicated' },
  { value: 'Mixed', label: 'Mixed' },
  { value: 'Not Replicated', label: 'Not Replicated' },
  { value: 'Not Reproducible', label: 'Not Reproducible' },
  { value: 'Pending', label: 'Pending' },
];

const PAPER_SORTS = [
  { value: 'newest', label: 'Newest first' },
  { value: 'oldest', label: 'Oldest first' },
  { value: 'title', label: 'Title A–Z' },
];

// Client-side paper filtering. Search matching is diacritic-insensitive
// (normalizeSearchText), so `q` is applied here rather than sent to the
// backend; verdict/sort are sent and re-checked here as a no-op mirror.
function applyPaperFilters(papers, { q, verdict, sort }) {
  const tokens = normalizeSearchText(q).trim().split(/\s+/).filter(Boolean);
  const wantedKey = verdict ? verdictKey(verdict) : null;
  const filtered = papers.filter((paper) => {
    if (wantedKey) {
      // Match the backend: exact overall verdict (missing = Pending), and
      // a paper still in progress also counts as Pending.
      const state = paperVerdictState(paper);
      const key = verdictKey(paper.overall_verdict);
      const normalized = key === 'unknown' ? 'pending' : key;
      if (normalized !== wantedKey && !(state.inProgress && wantedKey === 'pending')) {
        return false;
      }
    }
    if (tokens.length === 0) return true;
    const haystack = normalizeSearchText(
      [paper.title, paper.arxiv_id, paper.source, paperSourceLabel(paper.source), paper.one_liner, `#${paper.id}`]
        .filter((v) => v != null && v !== '')
        .join(' ')
    );
    return tokens.every((token) => haystack.includes(token));
  });
  const timeOf = (paper) => {
    const t = new Date(paper.created_at).getTime();
    return Number.isNaN(t) ? null : t;
  };
  const byRecency = (a, b) => {
    const ta = timeOf(a);
    const tb = timeOf(b);
    if (ta != null && tb != null && ta !== tb) return ta - tb;
    return (Number(a.id) || 0) - (Number(b.id) || 0);
  };
  if (sort === 'title') {
    return [...filtered].sort((a, b) =>
      String(a.title || `Paper #${a.id}`).localeCompare(
        String(b.title || `Paper #${b.id}`), undefined, { sensitivity: 'base' }
      ) || byRecency(a, b));
  }
  return [...filtered].sort((a, b) => (sort === 'oldest' ? byRecency(a, b) : byRecency(b, a)));
}

// ------------------------------------------- settings / provider status
// GET /settings/status, rendered defensively: every field may be missing,
// a boolean, a string, or a small object depending on backend version.
// Token values are never rendered — only set / not set — even if a backend
// mistakenly returned a string instead of a boolean.

function isPlainObject(value) {
  return value != null && typeof value === 'object' && !Array.isArray(value);
}

// A capability may arrive as true/false, 'available'/'none', or
// {available|configured|enabled: bool, status: '...'}.
function capabilityState(value) {
  if (value === undefined || value === null) return { known: false, on: false, text: 'unknown' };
  if (typeof value === 'boolean') return { known: true, on: value, text: value ? 'available' : 'unavailable' };
  if (typeof value === 'string') {
    const v = value.trim().toLowerCase();
    if (!v || v === 'none' || v === 'off' || v === 'disabled' || v === 'unavailable') {
      return { known: true, on: false, text: 'unavailable' };
    }
    return { known: true, on: true, text: value };
  }
  if (isPlainObject(value)) {
    for (const key of ['available', 'configured', 'enabled', 'ok']) {
      if (typeof value[key] === 'boolean') {
        return { known: true, on: value[key], text: value[key] ? 'available' : 'unavailable' };
      }
    }
    if (typeof value.status === 'string' && value.status.trim()) return capabilityState(value.status);
    if (typeof value.mode === 'string' && value.mode.trim()) return capabilityState(value.mode);
  }
  return { known: false, on: false, text: 'unknown' };
}

function tokenState(value) {
  if (value === undefined || value === null) return 'unknown';
  if (typeof value === 'boolean') return value ? 'set' : 'not set';
  if (isPlainObject(value)) {
    for (const key of ['configured', 'set', 'present', 'available']) {
      if (typeof value[key] === 'boolean') return value[key] ? 'set' : 'not set';
    }
    return 'unknown';
  }
  // A non-empty string would be a leaked secret — mask it, never show it.
  return String(value).trim() ? 'set' : 'not set';
}

// Host only, never a full URL with path/credentials.
function hostOf(value) {
  if (!value || typeof value !== 'string') return null;
  try {
    return new URL(value).host || null;
  } catch {
    return value.replace(/^https?:\/\//i, '').split('/')[0] || null;
  }
}

function settingValueText(key, value) {
  if (value === undefined || value === null || value === '') return '—';
  if (/token|key|secret|password/i.test(key)) return tokenState(value);
  if (typeof value === 'boolean') return value ? 'Yes' : 'No';
  if (Array.isArray(value)) return value.map((v) => settingValueText(key, v)).join(', ') || '—';
  if (isPlainObject(value)) {
    const state = capabilityState(value);
    return state.known ? state.text : '—';
  }
  return String(value);
}

function SettingsGroup({ title, rows }) {
  const visible = rows.filter((row) => row.value !== undefined);
  if (visible.length === 0) return null;
  return (
    <div className="settings-group">
      <h3>{title}</h3>
      <dl className="settings-list">
        {visible.map((row) => (
          <div key={row.label} className="settings-row">
            <dt>{row.label}</dt>
            <dd>
              {row.state && (
                <span
                  className={`settings-dot ${row.state === 'on' ? 'settings-dot-on' : row.state === 'off' ? 'settings-dot-off' : ''}`}
                  aria-hidden="true"
                />
              )}
              {row.value}
            </dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

function SettingsStatus({ settings, error, loading }) {
  // Unwrap {settings: {...}} / {status: {...}} / {data: {...}} envelopes.
  let root = settings;
  if (isPlainObject(root)) {
    for (const key of ['settings', 'status', 'data']) {
      if (isPlainObject(root[key]) && !root.llm && !root.tokens && !root.execution) {
        root = root[key];
        break;
      }
    }
  }
  const llm = isPlainObject(root?.llm) ? root.llm : null;
  const llmState = capabilityState(
    llm ? (llm.configured ?? llm.available ?? llm.enabled) : root?.llm
  );
  const tokens = isPlainObject(root?.tokens) ? root.tokens
    : isPlainObject(root?.providers) ? root.providers : {};
  const execution = isPlainObject(root?.execution) ? root.execution : {};
  const caps = isPlainObject(root?.capabilities) ? root.capabilities : {};
  const cap = (name) => capabilityState(root?.[name] ?? caps[name]);

  // Contract shape: tokens {github, kaggle, huggingface} booleans.
  // Variant shape: providers {github_token_set, kaggle_configured,
  // hf_token_set, ...}. Either way only set / not set is shown.
  const tokenAliases = [
    ['GitHub', ['github', 'github_token_set', 'github_token']],
    ['Kaggle', ['kaggle', 'kaggle_configured', 'kaggle_key_set']],
    ['Hugging Face', ['huggingface', 'hf_token_set', 'hf_token', 'huggingface_token_set']],
  ];
  const consumedTokenKeys = new Set();
  const tokenRows = tokenAliases.map(([label, keys]) => {
    const key = keys.find((k) => tokens[k] !== undefined);
    keys.forEach((k) => consumedTokenKeys.add(k));
    const value = tokenState(key ? tokens[key] : undefined);
    return { label, value, state: value === 'set' ? 'on' : value === 'not set' ? 'off' : 'unknown' };
  }).concat(
    Object.keys(tokens)
      .filter((name) => !consumedTokenKeys.has(name))
      .map((name) => {
        const value = tokenState(tokens[name]);
        return {
          label: humanize(name.replace(/_(set|configured)$/, '')),
          value,
          state: value === 'set' ? 'on' : value === 'not set' ? 'off' : 'unknown',
        };
      })
  );
  if (typeof root?.auth?.api_key_set === 'boolean') {
    tokenRows.push({
      label: 'API key (auth)',
      value: root.auth.api_key_set ? 'set' : 'not set',
      state: root.auth.api_key_set ? 'on' : 'off',
    });
  }

  const knownExecution = ['timeout_seconds', 'max_parallel_seeds', 'use_docker', 'allow_network'];
  const executionRows = knownExecution
    .filter((key) => execution[key] !== undefined)
    .map((key) => ({
      label: humanize(key),
      value: key === 'timeout_seconds' && execution[key] != null
        ? `${execution[key]} s`
        : settingValueText(key, execution[key]),
    }))
    .concat(
      Object.keys(execution)
        .filter((key) => !knownExecution.includes(key))
        .map((key) => ({ label: humanize(key), value: settingValueText(key, execution[key]) }))
    );

  // Anything else the backend reports, shown generically (secrets masked).
  const knownTop = ['llm', 'tokens', 'providers', 'auth', 'execution', 'capabilities', 'docker', 'ocr', 'queue'];
  const extraRows = isPlainObject(root)
    ? Object.keys(root)
        .filter((key) => !knownTop.includes(key))
        .map((key) => ({ label: humanize(key), value: settingValueText(key, root[key]) }))
    : [];

  return (
    <section className="card settings-card" aria-label="Settings and provider status">
      <div className="section-head">
        <h2 style={{ margin: 0 }}>
          <Icon name="settings" size={20} /> Settings &amp; providers
        </h2>
        <span className="tag tag-teal">masked — values never shown</span>
      </div>
      {loading && !settings && <Loading label="Loading settings status…" />}
      {!loading && error && !settings && (
        <p className="muted small" role="note" style={{ margin: 0 }}>
          Settings status unavailable right now ({error.message}) — the rest of the
          dashboard still works. This section fills in once the backend serves
          <code> GET /settings/status</code>.
        </p>
      )}
      {error && settings && (
        <p className="muted small" role="note" style={{ margin: '0 0 10px' }}>
          Showing the last loaded settings; the latest refresh failed ({error.message}).
        </p>
      )}
      {settings && (
        <div className="settings-grid">
          <SettingsGroup
            title="LLM"
            rows={[
              { label: 'Configured', value: llmState.known ? (llmState.on ? 'Yes' : 'No') : 'unknown', state: llmState.known ? (llmState.on ? 'on' : 'off') : 'unknown' },
              { label: 'Model', value: llm?.model || undefined },
              { label: 'Host', value: hostOf(llm?.base_url_host || llm?.provider_host || llm?.host || llm?.base_url) || undefined },
              ...(typeof llm?.api_key_set === 'boolean'
                ? [{ label: 'API key', value: llm.api_key_set ? 'set' : 'not set', state: llm.api_key_set ? 'on' : 'off' }]
                : []),
            ]}
          />
          <SettingsGroup title="Tokens" rows={tokenRows} />
          <SettingsGroup
            title="Capabilities"
            rows={['docker', 'ocr', 'queue'].map((name) => {
              const state = cap(name);
              return {
                label: humanize(name),
                value: state.text,
                state: state.known ? (state.on ? 'on' : 'off') : 'unknown',
              };
            })}
          />
          <SettingsGroup title="Execution defaults" rows={executionRows} />
          <SettingsGroup title="Other" rows={extraRows} />
        </div>
      )}
    </section>
  );
}

// Pulse placeholder cards while the paper list loads, shaped like the
// real paper cards so the layout does not jump when data arrives.
function PaperListSkeleton() {
  return (
    <>
      <p className="sr-only" role="status">Loading papers…</p>
      <ul className="paper-cards" aria-hidden="true">
        {[0, 1, 2, 3, 4, 5].map((i) => (
          <li key={i} className="paper-card skeleton-card">
            <div className="skeleton-line skeleton-line-short" />
            <div className="skeleton-line skeleton-line-title" />
            <div className="skeleton-line" />
            <div className="skeleton-line skeleton-line-short" />
          </li>
        ))}
      </ul>
    </>
  );
}

export default function Dashboard() {
  const navigate = useNavigate();
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState(null);
  // True until the first /health answer lands, so the stat card shows
  // "Checking…" instead of a premature "Offline".
  const [healthLoading, setHealthLoading] = useState(true);
  // `papers` is the filtered/sorted list on screen; `allPapers` is the
  // unfiltered set behind the stat cards and verdict donut, so searching
  // never makes the totals shrink.
  const [papers, setPapers] = useState(null);
  const [allPapers, setAllPapers] = useState(null);
  const [papersError, setPapersError] = useState(null);
  const [papersLoading, setPapersLoading] = useState(false);
  const [paperQuery, setPaperQuery] = useState('');
  const [paperVerdict, setPaperVerdict] = useState('');
  const [paperSort, setPaperSort] = useState('newest');
  const [settings, setSettings] = useState(null);
  const [settingsError, setSettingsError] = useState(null);
  const [settingsLoading, setSettingsLoading] = useState(true);
  const [sampleRunning, setSampleRunning] = useState(false);
  const [sampleError, setSampleError] = useState(null);
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState(null);
  const [clearAllOpen, setClearAllOpen] = useState(false);
  const [clearAllText, setClearAllText] = useState('');
  const [clearingAll, setClearingAll] = useState(false);
  const [clearAllError, setClearAllError] = useState(null);
  const [cancelAllOpen, setCancelAllOpen] = useState(false);
  const [cancellingAll, setCancellingAll] = useState(false);
  const [cancelAllError, setCancelAllError] = useState(null);
  const [notice, setNotice] = useState(null);
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState(null);
  // {paper, warning} after a successful bundle import.
  const [importResult, setImportResult] = useState(null);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const searchRef = useRef(null);

  // Request sequencing: only the latest papers request may write
  // state, so a slow earlier search can never overwrite newer results
  // (or clear the loading flag while the newest request is in flight).
  const papersRequestRef = useRef(0);
  // Mutation epoch: bumped by every local mutation (delete, clear-all,
  // import, cancel-all). A read that started before the mutation must
  // not write its now-stale snapshot afterwards — that is how a deleted
  // paper used to resurrect when a slow search landed after the delete.
  const mutationEpochRef = useRef(0);
  const bumpMutationEpoch = useCallback(() => { mutationEpochRef.current += 1; }, []);
  const fetchPapers = useCallback(async ({ q, verdict, sort }) => {
    const seq = ++papersRequestRef.current;
    const epoch = mutationEpochRef.current;
    setPapersLoading(true);
    try {
      // `q` is deliberately not sent to the backend: matching is
      // diacritic-insensitive client-side (normalizeSearchText), which
      // a server substring filter cannot guarantee. Verdict/sort still
      // go to the server and are re-checked locally below.
      const data = await api.listPapers({
        verdict: verdict || undefined,
        sort,
      });
      if (seq !== papersRequestRef.current || epoch !== mutationEpochRef.current) return;
      const list = Array.isArray(data) ? data : data.papers || [];
      setPapers(applyPaperFilters(list, { q, verdict, sort }));
      setPapersError(null);
    } catch (e) {
      if (seq !== papersRequestRef.current || epoch !== mutationEpochRef.current) return;
      // Keep the last-good list on a transient failure; only a
      // never-loaded list falls back to empty (so the error, not a
      // skeleton, is what the user sees).
      setPapers((prev) => prev ?? []);
      setPapersError(e);
    } finally {
      if (seq === papersRequestRef.current) setPapersLoading(false);
    }
  }, []);

  const filtersRef = useRef({ q: '', verdict: '', sort: 'newest' });
  filtersRef.current = { q: paperQuery, verdict: paperVerdict, sort: paperSort };

  // Same sequencing for whole-dashboard reloads (retry, import,
  // cancel-all): a stale load must not clobber fresher health,
  // settings or totals.
  const loadRequestRef = useRef(0);
  const load = useCallback(async () => {
    const seq = ++loadRequestRef.current;
    const epoch = mutationEpochRef.current;
    const isLatest = () => seq === loadRequestRef.current;
    setHealthLoading(true);
    api.health()
      .then((data) => { if (isLatest()) { setHealth(data); setHealthError(null); } })
      // Last-good health/settings stay on screen through a transient
      // failure; the error is reported alongside, not instead of them.
      .catch((e) => { if (isLatest()) setHealthError(e); })
      .finally(() => { if (isLatest()) setHealthLoading(false); });
    setSettingsLoading(true);
    api.settingsStatus()
      .then((data) => { if (isLatest()) { setSettings(data); setSettingsError(null); } })
      .catch((e) => { if (isLatest()) setSettingsError(e); })
      .finally(() => { if (isLatest()) setSettingsLoading(false); });
    try {
      const data = await api.listPapers();
      if (isLatest() && epoch === mutationEpochRef.current) {
        setAllPapers(Array.isArray(data) ? data : data.papers || []);
      }
    } catch {
      if (isLatest() && epoch === mutationEpochRef.current) {
        setAllPapers((prev) => prev ?? []);
      }
    }
    // Manual retry respects the current controls (via ref); filter
    // changes refetch through the debounced effect below instead.
    await fetchPapers(filtersRef.current);
  }, [fetchPapers]);

  useEffect(() => { load(); }, [load]);

  // Search / verdict / sort: debounced so typing does not fire a request
  // per keystroke. The first run is skipped — load() already fetched.
  const filtersMounted = useRef(false);
  useEffect(() => {
    if (!filtersMounted.current) {
      filtersMounted.current = true;
      return undefined;
    }
    const timer = setTimeout(
      () => fetchPapers({ q: paperQuery, verdict: paperVerdict, sort: paperSort }),
      300
    );
    return () => clearTimeout(timer);
  }, [paperQuery, paperVerdict, paperSort, fetchPapers]);

  // Keyboard shortcuts: "/" focuses paper search, "?" opens the
  // shortcuts help. Ignored while typing in a field or with modifiers,
  // so they never fight form input or browser shortcuts.
  const anyModalOpen = deleteTarget != null || clearAllOpen
    || cancelAllOpen || shortcutsOpen;
  useEffect(() => {
    function onKeyDown(e) {
      // While a dialog is open the shortcuts are inert — "/" must not
      // pull focus out of the modal, "?" must not stack dialogs.
      if (anyModalOpen) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target;
      const typing = target && (
        target.tagName === 'INPUT' || target.tagName === 'TEXTAREA'
        || target.tagName === 'SELECT' || target.isContentEditable
      );
      if (typing) return;
      if (e.key === '/') {
        e.preventDefault();
        searchRef.current?.focus();
        searchRef.current?.select();
      } else if (e.key === '?') {
        e.preventDefault();
        setShortcutsOpen(true);
      }
    }
    document.addEventListener('keydown', onKeyDown);
    return () => document.removeEventListener('keydown', onKeyDown);
  }, [anyModalOpen]);

  const filtersActive = paperQuery.trim() !== '' || paperVerdict !== '' || paperSort !== 'newest';
  function clearPaperFilters() {
    setPaperQuery('');
    setPaperVerdict('');
    setPaperSort('newest');
  }

  // Small sample option only: run the built-in sample paper and open its run.
  async function trySample() {
    setSampleRunning(true);
    setSampleError(null);
    try {
      const result = await api.demoRun({ seeds: [1, 2, 3, 4, 5] });
      const run = result?.run || result;
      if (run?.id != null) {
        navigate(`/runs/${run.id}`);
        return;
      }
      if (result?.paper?.id != null) {
        navigate(`/papers/${result.paper.id}`);
        return;
      }
      throw new Error('The sample run started but the backend returned no run ID.');
    } catch (e) {
      setSampleError(e);
      setSampleRunning(false);
    }
  }

  // Import a previously exported paper bundle (GET /papers/{id}/export
  // JSON) via POST /papers/import. Validated client-side first so a
  // wrong/oversized file fails with a clear message, not a round trip.
  async function importBundleFile(file) {
    if (!file) return;
    setImportError(null);
    setImportResult(null);
    if (!/\.json$/i.test(file.name) && file.type !== 'application/json') {
      setImportError(new Error(`"${file.name}" is not a JSON file. Choose an exported paper bundle (.json).`));
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setImportError(new Error(
        `"${file.name}" is ${formatBytes(file.size)} — over the 25 MB import limit.`
      ));
      return;
    }
    let bundle;
    try {
      bundle = JSON.parse(await file.text());
    } catch {
      setImportError(new Error(`"${file.name}" is not valid JSON. Choose a paper bundle exported from this app.`));
      return;
    }
    if (!bundle || typeof bundle !== 'object' || Array.isArray(bundle)
      || (!bundle.paper && !bundle.title && !Array.isArray(bundle.claims))) {
      setImportError(new Error(
        `"${file.name}" does not look like an exported paper bundle ` +
        '(expected a JSON object with a paper and its claims).'
      ));
      return;
    }
    setImporting(true);
    try {
      const result = await api.importPaper(bundle);
      bumpMutationEpoch();
      const paper = result?.paper ?? result;
      const warning = result?.duplicate_warning ?? paper?.duplicate_warning ?? null;
      if (paper?.id == null) throw new Error('The backend accepted the import but returned no paper ID.');
      setImportResult({ paper, warning });
      await load();
    } catch (e) {
      setImportError(e?.status === 413
        ? new Error('That bundle is over the 25 MB import limit.')
        : e);
    } finally {
      setImporting(false);
    }
  }

  async function confirmDeletePaper() {
    if (!deleteTarget) return;
    setDeleting(true);
    setDeleteError(null);
    try {
      const result = await api.deletePaper(deleteTarget.id);
      bumpMutationEpoch();
      setPapers((prev) => (prev || []).filter((p) => p.id !== deleteTarget.id));
      setAllPapers((prev) => (prev || []).filter((p) => p.id !== deleteTarget.id));
      setNotice(
        `Deleted “${result?.title || deleteTarget.title || `Paper #${deleteTarget.id}`}”` +
        ` (${result?.claims_deleted ?? 0} claims, ${result?.runs_deleted ?? 0} runs` +
        `${result?.active_runs_cancelled ? `, ${result.active_runs_cancelled} active run(s) cancelled` : ''}).`
      );
      setDeleteTarget(null);
    } catch (e) {
      setDeleteError(e);
    } finally {
      setDeleting(false);
    }
  }

  async function confirmClearAll() {
    setClearingAll(true);
    setClearAllError(null);
    try {
      const result = await api.deleteAllPapers();
      bumpMutationEpoch();
      const deleted = [result?.papers_deleted, result?.deleted, result?.count]
        .find((v) => typeof v === 'number')
        ?? (allPapers ? allPapers.length : 0);
      setPapers([]);
      setAllPapers([]);
      setNotice(
        `Cleared all papers (${deleted} paper${deleted === 1 ? '' : 's'} deleted` +
        `${result?.claims_deleted != null ? `, ${result.claims_deleted} claims` : ''}` +
        `${result?.runs_deleted != null ? `, ${result.runs_deleted} runs` : ''}).`
      );
      setClearAllOpen(false);
      setClearAllText('');
    } catch (e) {
      setClearAllError(e);
    } finally {
      setClearingAll(false);
    }
  }

  async function confirmCancelAll() {
    setCancellingAll(true);
    setCancelAllError(null);
    try {
      const result = await api.cancelAllRuns();
      bumpMutationEpoch();
      setNotice(
        `Cancellation requested for ${result?.cancellation_requested ?? 0} run(s)` +
        `${result?.cancelled_now ? `; ${result.cancelled_now} queued run(s) cancelled immediately` : ''}` +
        `${result?.still_active ? `; ${result.still_active} running run(s) will stop at the next boundary` : ''}.`
      );
      setCancelAllOpen(false);
      await load();
    } catch (e) {
      setCancelAllError(e);
    } finally {
      setCancellingAll(false);
    }
  }

  // `papers` arrives already filtered/sorted (server params + client mirror).
  const ordered = papers || [];
  const statsPapers = allPapers ?? papers;
  const activeRunsTotal = (statsPapers || []).reduce(
    (sum, paper) => sum + (paper.active_runs ?? paper.progress?.active ?? 0), 0
  );
  const backendOnline = Boolean(health) && ['ok', 'healthy'].includes(String(health.status || '').toLowerCase());
  const caps = health?.capabilities || {};

  return (
    <>
      <section className="hero">
        <div className="hero-copy">
          <p className="hero-eyebrow">
            <Icon name="flask" size={16} /> Computational paper verification
          </p>
          <h1>Research Replication Engine</h1>
          <p className="lede">
            Verify quantitative claims in computational papers by re-running the experiment
            behind them. Submit a paper, confirm its claims, hunt for artifacts, configure a
            multi-seed re-run, and get a graded verdict from the reproduced numbers —
            AI is the worker, never the judge.
          </p>
          <div className="btn-row hero-cta">
            <Link className="btn btn-large" to="/submit">
              <Icon name="submit" size={18} /> Submit a paper
            </Link>
            {(statsPapers?.length ?? 0) > 0 && (
              <a className="btn btn-ghost" href="#papers">Open a submitted paper</a>
            )}
          </div>
          <ul className="hero-verdicts" aria-label="Possible verdicts">
            <li><VerdictBadge verdict="Replicated" /></li>
            <li><VerdictBadge verdict="Partially Replicated" /></li>
            <li><VerdictBadge verdict="Mixed" /></li>
            <li><VerdictBadge verdict="Not Replicated" /></li>
            <li><VerdictBadge verdict="Not Reproducible" /></li>
          </ul>
        </div>
        <div className="hero-art">
          <HeroIllustration />
        </div>
      </section>

      <div className="grid grid-stats">
        <div className="stat-card">
          <div className="stat-label"><Icon name="server" size={15} /> Backend</div>
          <div className="stat-value">
            {health
              ? (backendOnline ? 'Online' : health.status || 'Unknown')
              : healthLoading ? 'Checking…' : 'Offline'}
          </div>
          <div className="stat-note">
            {health?.version
              ? `API version ${health.version}`
              : healthLoading && !health
                ? 'Contacting the API…'
                : 'Start the FastAPI server on port 8000'}
          </div>
          <div className="cap-row">
            <CapabilityPill label="Docker" value={caps.docker} />
            <CapabilityPill label="OCR" value={caps.ocr} />
            <CapabilityPill label="LLM" value={caps.llm} />
            <CapabilityPill label="Queue" value={caps.queue} />
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-label"><Icon name="paper" size={15} /> Papers submitted</div>
          <div className="stat-value">{statsPapers === null ? '…' : statsPapers.length}</div>
          <div className="stat-note">Across pasted text, arXiv IDs and PDF uploads</div>
        </div>
        <div className="stat-card">
          <div className="stat-label"><Icon name="confirm" size={15} /> Confirmed claims</div>
          <div className="stat-value">
            {statsPapers === null
              ? '…'
              : statsPapers.reduce((sum, paper) => sum + (confirmedCount(paper) || 0), 0)}
          </div>
          <div className="stat-note">
            Human-confirmed quantitative claims
            {statsPapers !== null &&
              ` of ${statsPapers.reduce((sum, paper) => sum + (claimCount(paper) || 0), 0)} extracted`}
          </div>
        </div>
        <div className="stat-card stat-card-donut">
          <div className="stat-label"><Icon name="chart" size={15} /> Overall verdicts</div>
          {statsPapers === null ? (
            <Loading label="Loading verdicts…" />
          ) : (
            <VerdictDonut papers={statsPapers} />
          )}
          <div className="stat-note">Cumulative verdict per paper — graded, never a bare yes/no</div>
        </div>
      </div>

      {healthError && (
        <div className="alert alert-warn" role="alert">
          <span dir="auto">
            <strong>{health ? 'Backend refresh failed.' : 'Backend unreachable.'}</strong> {healthError.message} Paper submission,
            claim extraction and replication runs need the API; this page will work once
            it is running.
          </span>
          <button type="button" className="btn btn-small btn-ghost" onClick={load}>Retry</button>
        </div>
      )}

      <SettingsStatus settings={settings} error={settingsError} loading={settingsLoading} />

      <section className="card">
        <h2>The workflow</h2>
        <ol className="pipeline pipeline-5">
          {WORKFLOW.map((step, i) => (
            <li key={step.title}>
              <span className="pipeline-icon"><PipelineIcon index={i} /></span>
              <span className="step">Step {i + 1}</span>
              <h3>{step.title}</h3>
              <p>{step.body}</p>
            </li>
          ))}
        </ol>
      </section>

      <section className="card" id="papers">
        <div className="section-head">
          <h2 style={{ margin: 0 }}>Papers</h2>
          <div className="btn-row" style={{ marginTop: 0 }}>
            <button
              type="button"
              className="btn btn-small btn-danger-ghost"
              onClick={() => { setCancelAllError(null); setCancelAllOpen(true); }}
              disabled={activeRunsTotal === 0}
              title={activeRunsTotal === 0
                ? 'No queued or running tests right now'
                : 'Cancel every queued/running test across all papers'}
            >
              <Icon name="stop" size={14} />
              Cancel all running{activeRunsTotal > 0 ? ` (${activeRunsTotal})` : ''}
            </button>
            <button
              type="button"
              className="btn btn-small btn-danger-ghost"
              onClick={() => { setClearAllError(null); setClearAllText(''); setClearAllOpen(true); }}
              disabled={!statsPapers || statsPapers.length === 0}
              title={!statsPapers || statsPapers.length === 0
                ? 'No papers to clear'
                : 'Permanently delete every paper, claim, run and report'}
            >
              <Icon name="trash" size={14} /> Clear all papers
            </button>
            <Link className="btn btn-small" to="/submit">Submit a paper</Link>
          </div>
        </div>
        {notice && <div className="alert alert-info" role="status">{notice}</div>}
        <div className="import-row">
          <label className="import-label" htmlFor="import-bundle-input">
            <Icon name="download" size={14} /> Import exported paper (JSON)
          </label>
          <input
            id="import-bundle-input"
            type="file"
            accept="application/json,.json"
            disabled={importing}
            aria-label="Import an exported paper bundle as JSON"
            onChange={(e) => {
              const file = e.target.files?.[0] || null;
              // Reset so re-choosing the same file fires onChange again.
              e.target.value = '';
              importBundleFile(file);
            }}
          />
          {importing && (
            <span className="muted small" role="status">
              <Spinner size={14} /> Importing…
            </span>
          )}
          <span className="muted small">
            Re-imports a bundle from “Export JSON” on a paper page (max 25 MB).
          </span>
        </div>
        <ErrorBox error={importError} />
        {importResult && (
          <div className="alert alert-info" role="status">
            <span>
              Imported{' '}
              <Link to={`/papers/${importResult.paper.id}`} dir="auto">
                {importResult.paper.title || `Paper #${importResult.paper.id}`}
              </Link>
              {' '}— it is in the list below.
            </span>
          </div>
        )}
        {importResult?.warning && (
          <DuplicateWarning warning={importResult.warning} newPaper={importResult.paper} />
        )}
        <div className="paper-toolbar">
          <label className="paper-search">
            <span className="small" style={{ fontWeight: 600 }}>
              <Icon name="search" size={14} /> Search papers <kbd className="kbd" aria-hidden="true">/</kbd>
            </span>
            <input
              ref={searchRef}
              type="search"
              value={paperQuery}
              onChange={(e) => setPaperQuery(e.target.value)}
              placeholder="Title, arXiv ID or keyword…"
              aria-label="Search papers by title, arXiv ID or keyword"
              aria-keyshortcuts="/"
            />
          </label>
          <label className="paper-filter">
            <span className="small" style={{ fontWeight: 600 }}>Verdict</span>
            <select
              value={paperVerdict}
              onChange={(e) => setPaperVerdict(e.target.value)}
              aria-label="Filter papers by verdict"
            >
              {PAPER_VERDICT_FILTERS.map((f) => (
                <option key={f.value || 'all'} value={f.value}>{f.label}</option>
              ))}
            </select>
          </label>
          <label className="paper-filter">
            <span className="small" style={{ fontWeight: 600 }}>Sort</span>
            <select
              value={paperSort}
              onChange={(e) => setPaperSort(e.target.value)}
              aria-label="Sort papers"
            >
              {PAPER_SORTS.map((s) => (
                <option key={s.value} value={s.value}>{s.label}</option>
              ))}
            </select>
          </label>
          {filtersActive && (
            <button type="button" className="btn btn-small btn-ghost paper-clear-filters" onClick={clearPaperFilters}>
              Clear filters
            </button>
          )}
          <button
            type="button"
            className="btn btn-small btn-ghost paper-shortcuts-btn"
            onClick={() => setShortcutsOpen(true)}
            aria-label="Show keyboard shortcuts"
            aria-keyshortcuts="?"
            title="Keyboard shortcuts (?)"
          >
            <kbd className="kbd" aria-hidden="true">?</kbd> Shortcuts
          </button>
          <span className="muted small paper-toolbar-count" role="status">
            {papersLoading
              ? 'Updating…'
              : papers !== null && statsPapers !== null
                ? `Showing ${ordered.length} of ${statsPapers.length} paper${statsPapers.length === 1 ? '' : 's'}`
                : ''}
          </span>
        </div>
        {papers === null && <PaperListSkeleton />}
        {papersError && !healthError && <ErrorBox error={papersError} onRetry={load} />}
        {papers !== null && ordered.length === 0 && !papersError && filtersActive
          && (statsPapers?.length ?? 0) > 0 && (
          <EmptyState title="No papers match">
            <p>
              No paper matches the current search/filter. Clear them to see
              every paper again — nothing was deleted.
            </p>
            <button type="button" className="btn btn-ghost" onClick={clearPaperFilters}>
              Clear search &amp; filters
            </button>
          </EmptyState>
        )}
        {papers !== null && ordered.length === 0 && !papersError
          && (!filtersActive || (statsPapers?.length ?? 0) === 0) && (
          <EmptyState title="No papers yet">
            <p>
              <Link to="/submit">Submit the first paper</Link> to start the workflow:
              extract and confirm its claims, hunt artifacts, then configure a run.
            </p>
          </EmptyState>
        )}
        {ordered.length > 0 && (
          <ul className="paper-cards">
            {ordered.map((paper) => {
              const claims = claimCount(paper);
              const confirmed = confirmedCount(paper);
              const verdictState = paperVerdictState(paper);
              // Flag a verdict resting on partial seeds when the payload
              // carries the data; suppressed while runs are still active,
              // when fewer completed seeds is just progress, not partial.
              const partialSeeds = verdictState.inProgress || (paper.active_runs ?? 0) > 0
                ? null
                : paperPartialSeedInfo(paper);
              return (
                <li key={paper.id} className="paper-card">
                  <div className="paper-card-head">
                    <span className="paper-card-icon"><Icon name="paper" size={20} /></span>
                    <VerdictBadge
                      verdict={verdictState.overallVerdict}
                      label={verdictState.label}
                      inProgress={verdictState.inProgress}
                    />
                    {partialSeeds && <PartialSeedsBadge info={partialSeeds} />}
                  </div>
                  <Link className="paper-title" to={`/papers/${paper.id}`} dir="auto">
                    {paper.title || `Paper #${paper.id}`}
                  </Link>
                  {paper.one_liner && <p className="paper-one-liner" dir="auto">{paper.one_liner}</p>}
                  <div className="meta">
                    {paper.source && <span className="tag">{paperSourceLabel(paper.source)}</span>}
                    {paper.arxiv_id && <span>arXiv: <strong>{paper.arxiv_id}</strong></span>}
                    {claims != null && (
                      <span>
                        {claims} claim{claims === 1 ? '' : 's'}
                        {confirmed != null && ` · ${confirmed} confirmed`}
                      </span>
                    )}
                    <span>Submitted {fmtDate(paper.created_at)}</span>
                    {paper.runs_count != null && (
                      <span>
                        {paper.runs_count} run{paper.runs_count === 1 ? '' : 's'}
                        {(paper.active_runs ?? 0) > 0 && ` · ${paper.active_runs} active`}
                      </span>
                    )}
                  </div>
                  <div className="btn-row paper-card-actions">
                    <Link
                      className="btn btn-small btn-ghost"
                      to={`/papers/${paper.id}`}
                      aria-label={`Open paper: ${paper.title || `Paper #${paper.id}`}`}
                    >
                      Open paper
                    </Link>
                    <button
                      type="button"
                      className="btn btn-small btn-danger-ghost"
                      onClick={() => { setDeleteError(null); setDeleteTarget(paper); }}
                      aria-label={`Delete paper: ${paper.title || `Paper #${paper.id}`}`}
                    >
                      <Icon name="trash" size={14} /> Delete
                    </button>
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </section>

      <p className="muted small sample-strip">
        Just checking the pipeline?{' '}
        <button
          type="button"
          className="link-button"
          onClick={trySample}
          disabled={sampleRunning}
        >
          {sampleRunning ? (<><Spinner size={14} /> Starting sample run…</>) : 'Try a sample paper'}
        </button>{' '}
        — a built-in sample experiment, not a real replication.
      </p>
      <ErrorBox error={sampleError} onRetry={trySample} />

      <ConfirmDialog
        open={deleteTarget != null}
        title="Delete this paper?"
        confirmLabel="Delete paper"
        danger
        busy={deleting}
        error={deleteError}
        onCancel={() => setDeleteTarget(null)}
        onConfirm={confirmDeletePaper}
      >
        <p>
          <strong dir="auto">{deleteTarget?.title || `Paper #${deleteTarget?.id}`}</strong> will be
          permanently deleted, together with its{' '}
          {claimCount(deleteTarget || {}) ?? 0} claim(s) and{' '}
          {deleteTarget?.runs_count ?? 0} run(s) — including artifacts, verdicts and reports.
        </p>
        {(deleteTarget?.active_runs ?? 0) > 0 && (
          <p>
            {deleteTarget.active_runs} run(s) are still queued/running; they will be
            cancelled as part of the deletion.
          </p>
        )}
        <p>This cannot be undone.</p>
      </ConfirmDialog>

      <ConfirmDialog
        open={clearAllOpen}
        title="Clear ALL papers?"
        confirmLabel={`Delete all ${statsPapers?.length ?? 0} papers`}
        cancelLabel="Keep everything"
        danger
        busy={clearingAll}
        error={clearAllError}
        confirmDisabled={clearAllText.trim() !== 'DELETE'}
        onCancel={() => { setClearAllOpen(false); setClearAllText(''); }}
        onConfirm={confirmClearAll}
      >
        <p>
          Every paper ({statsPapers?.length ?? 0}) will be permanently deleted,
          together with all of their claims, artifacts, runs, verdicts and
          reports. Active runs will be cancelled as part of the deletion.
        </p>
        <p><strong>This cannot be undone.</strong> Type <strong>DELETE</strong> to confirm.</p>
        <label className="field" style={{ marginBottom: 0 }}>
          Type DELETE to confirm
          <input
            type="text"
            value={clearAllText}
            onChange={(e) => setClearAllText(e.target.value)}
            placeholder="DELETE"
            autoComplete="off"
            aria-label="Type DELETE to confirm clearing all papers"
          />
        </label>
      </ConfirmDialog>

      <ConfirmDialog
        open={cancelAllOpen}
        title="Cancel all running tests?"
        confirmLabel={`Cancel ${activeRunsTotal} run${activeRunsTotal === 1 ? '' : 's'}`}
        cancelLabel="Keep running"
        busy={cancellingAll}
        error={cancelAllError}
        onCancel={() => setCancelAllOpen(false)}
        onConfirm={confirmCancelAll}
      >
        <p>
          All {activeRunsTotal} queued/running test(s) across every paper will be
          cancelled. Queued runs stop immediately; running runs stop at the next
          seed/stage boundary and keep whatever partial results they already have.
        </p>
      </ConfirmDialog>

      <InfoDialog
        open={shortcutsOpen}
        title="Keyboard shortcuts"
        onClose={() => setShortcutsOpen(false)}
      >
        <dl className="shortcuts-list">
          <div className="shortcuts-row">
            <dt><kbd className="kbd">/</kbd></dt>
            <dd>Focus the paper search box</dd>
          </div>
          <div className="shortcuts-row">
            <dt><kbd className="kbd">?</kbd></dt>
            <dd>Show this shortcuts help</dd>
          </div>
          <div className="shortcuts-row">
            <dt><kbd className="kbd">Esc</kbd></dt>
            <dd>Close a dialog</dd>
          </div>
        </dl>
        <p className="muted small" style={{ margin: 0 }}>
          Shortcuts pause while you are typing in a text field.
        </p>
      </InfoDialog>
    </>
  );
}
