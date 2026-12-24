import { useEffect, useLayoutEffect, useRef } from 'react';
import { Link } from 'react-router-dom';
import { humanize, verdictKey, verdictLabel } from '../api.js';
import { CapabilityIcon, EmptyStateIllustration, Icon, Spinner, VerdictIcon } from './illustrations.jsx';

// `label` overrides the display text (backend verdict_label, e.g.
// 'Partially Replicated · in progress (3/4 done)'). While a paper is still
// in progress the badge deliberately uses the pending style + spinner so a
// provisional verdict never reads as a final one.
export function VerdictBadge({ verdict, label, inProgress }) {
  const text = typeof label === 'string' && label.trim() ? label.trim() : verdictLabel(verdict);
  const live = inProgress === true || /in progress/i.test(text);
  return (
    <span
      className={`badge ${live ? 'badge-pending badge-in-progress' : `badge-${verdictKey(verdict)}`}`}
      title={live ? `${text} — not a final verdict yet` : text}
    >
      {live ? <Spinner size={13} /> : <VerdictIcon verdict={verdict} size={14} />}
      {text}
    </span>
  );
}

// Warning badge for a mean/CI/verdict computed from fewer seeds than
// configured (see partialSeedInfo in api.js). Renders nothing when the
// run completed all its seeds or partiality is unknown.
export function PartialSeedsBadge({ info }) {
  if (!info?.partial) return null;
  const text = info.claims > 1
    ? `Partial seeds in ${info.claims} claims`
    : info.completed != null && info.expected != null
      ? `Partial: ${info.completed} of ${info.expected} seeds`
      : 'Partial seeds';
  return (
    <span
      className="badge badge-partial partial-seeds-badge"
      title="Only some configured seeds completed — the reproduced mean and confidence interval come from the completed seeds only"
    >
      <Icon name="alert" size={13} />
      {text}
    </span>
  );
}

export function StatusBadge({ status }) {
  const key = String(status || 'unknown').toLowerCase().replace(/[\s-]+/g, '_');
  return <span className={`badge badge-status-${key}`}>{humanize(status) || 'Unknown'}</span>;
}

// One backend capability from GET /health, e.g. Docker / OCR / LLM / queue.
export function CapabilityPill({ label, value }) {
  const known = value !== undefined && value !== null;
  const on = value === true || (typeof value === 'string' && value !== '' && value !== 'none');
  const text = !known ? 'unknown' : typeof value === 'boolean' ? (value ? 'available' : 'unavailable') : String(value);
  return (
    <span className={`cap-pill ${known ? (on ? 'cap-on' : 'cap-off') : 'cap-unknown'}`}>
      <CapabilityIcon label={label} />
      <span className="cap-dot" aria-hidden="true" />
      {label}: {text}
    </span>
  );
}

export function ErrorBox({ error, onRetry }) {
  if (!error) return null;
  return (
    <div className="alert alert-error" role="alert">
      <span dir="auto">
        <strong>{error.offline ? 'Backend unreachable.' : 'Something went wrong.'}</strong>{' '}
        {error.message || String(error)}
      </span>
      {onRetry && (
        <button type="button" className="btn btn-small btn-ghost" onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}

// Save a Blob as a file download. The object URL is revoked on a
// delay, not immediately after click(): revoking synchronously can
// cancel the download in some browsers before it has read the blob.
export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  try {
    a.click();
  } finally {
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  }
}

export function Loading({ label = 'Loading…' }) {
  return (
    <p className="muted loading" role="status">
      <Spinner size={20} />
      <span>{label}</span>
    </p>
  );
}

export function EmptyState({ title, children }) {
  return (
    <div className="empty-state">
      <EmptyStateIllustration />
      <h3>{title}</h3>
      {children}
    </div>
  );
}

// Uncontrolled <details>: `defaultOpen` is applied once on mount, after
// which the user owns the open state — re-renders (polling, status
// changes) never snap it shut or force it back open. Pass a `key` that
// changes when the *initial* state should be re-applied (e.g. switching
// run mode to author-code). React has no defaultOpen prop for <details>
// (it warns and renders closed), hence the layout-effect assignment.
export function UncontrolledDetails({ defaultOpen = false, children, ...props }) {
  const ref = useRef(null);
  useLayoutEffect(() => {
    if (ref.current) ref.current.open = defaultOpen;
    // Mount-only by design: later defaultOpen changes must not fight
    // the user's own toggling. Remount via `key` to re-apply.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  return (
    <details ref={ref} {...props}>
      {children}
    </details>
  );
}

const FOCUSABLE_SELECTOR = [
  'a[href]', 'button:not([disabled])', 'input:not([disabled])',
  'select:not([disabled])', 'textarea:not([disabled])',
  '[tabindex]:not([tabindex="-1"])',
].join(', ');

function focusableIn(container) {
  return [...container.querySelectorAll(FOCUSABLE_SELECTOR)].filter(
    (el) => !el.hidden && el.getClientRects().length > 0
  );
}

// Shared modal behaviour: focus moves into the dialog on open (the
// [data-autofocus] control if present, else the first focusable, else
// the dialog itself), Tab/Shift+Tab cycle inside it (inert-ish: focus
// can never land on the page behind), Escape calls onEscape, body
// scroll is locked, and focus returns to the opener on close.
function useModal(open, onEscape) {
  const dialogRef = useRef(null);
  const escapeRef = useRef(onEscape);
  escapeRef.current = onEscape;

  useEffect(() => {
    if (!open) return undefined;
    const dialog = dialogRef.current;
    const previouslyFocused = document.activeElement;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    const initial = dialog?.querySelector('[data-autofocus]')
      || (dialog ? focusableIn(dialog)[0] : null)
      || dialog;
    initial?.focus();

    function onKey(e) {
      if (e.key === 'Escape') {
        escapeRef.current?.();
        return;
      }
      if (e.key !== 'Tab' || !dialog) return;
      const focusable = focusableIn(dialog);
      if (focusable.length === 0) {
        e.preventDefault();
        dialog.focus();
        return;
      }
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      const current = document.activeElement;
      if (e.shiftKey && (current === first || !dialog.contains(current))) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && (current === last || !dialog.contains(current))) {
        e.preventDefault();
        first.focus();
      }
    }
    document.addEventListener('keydown', onKey, true);
    return () => {
      document.removeEventListener('keydown', onKey, true);
      document.body.style.overflow = previousOverflow;
      if (previouslyFocused && document.contains(previouslyFocused)) {
        previouslyFocused.focus();
      }
    };
  }, [open]);

  return dialogRef;
}

// Confirmation modal for destructive / bulk actions (delete paper,
// cancel all runs). Escape or backdrop click dismisses; while `busy`
// the dialog cannot be dismissed so the action is never half-applied
// from the user's point of view.
export function ConfirmDialog({
  open, title, children, confirmLabel, cancelLabel = 'Keep it',
  danger = false, busy = false, error = null, onConfirm, onCancel,
  confirmDisabled = false,
}) {
  const dialogRef = useModal(open, () => { if (!busy) onCancel(); });

  if (!open) return null;
  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={() => { if (!busy) onCancel(); }}
    >
      <div
        ref={dialogRef}
        className="modal"
        role="alertdialog"
        aria-modal="true"
        aria-label={title}
        tabIndex={-1}
        onClick={(e) => e.stopPropagation()}
      >
        <h2 className="modal-title">
          <Icon name={danger ? 'alert' : 'stop'} size={20} /> {title}
        </h2>
        <div className="modal-body">{children}</div>
        <ErrorBox error={error} />
        <div className="btn-row modal-actions">
          <button
            type="button"
            className="btn btn-ghost"
            onClick={onCancel}
            disabled={busy}
            data-autofocus
          >
            {cancelLabel}
          </button>
          <button
            type="button"
            className={`btn ${danger ? 'btn-danger' : ''}`}
            onClick={onConfirm}
            disabled={busy || confirmDisabled}
          >
            {busy ? <Spinner size={15} /> : <Icon name={danger ? 'trash' : 'stop'} size={15} />}
            {busy ? 'Working…' : confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}

// Shown when create/upload/import returns duplicate_warning
// {existing_paper_id, existing_title, reason}: the new paper WAS created,
// but it looks like one already submitted. Links to both papers let the
// user decide which to keep instead of silently landing on a duplicate.
export function DuplicateWarning({ warning, newPaper, onContinue }) {
  if (!warning || warning.existing_paper_id == null) return null;
  const existingTitle = warning.existing_title || `Paper #${warning.existing_paper_id}`;
  const newTitle = newPaper?.title || (newPaper?.id != null ? `Paper #${newPaper.id}` : 'the new paper');
  return (
    <div className="alert alert-warn duplicate-warning" role="alert">
      <span>
        <strong>Possible duplicate.</strong>{' '}
        {warning.reason || 'This looks like a paper that was already submitted.'}{' '}
        Existing paper: <Link to={`/papers/${warning.existing_paper_id}`} dir="auto">{existingTitle}</Link>.
        {newPaper?.id != null && (
          <>
            {' '}New paper just created: <Link to={`/papers/${newPaper.id}`} dir="auto">{newTitle}</Link>.
            {' '}Both are kept — delete whichever one you do not need.
          </>
        )}
      </span>
      {onContinue && newPaper?.id != null && (
        <button type="button" className="btn btn-small" onClick={onContinue} autoFocus>
          Continue with new paper
        </button>
      )}
    </div>
  );
}

// Plain informational modal (e.g. keyboard-shortcuts help). Same
// dismissal rules as ConfirmDialog: Escape or backdrop click closes.
export function InfoDialog({ open, title, onClose, children }) {
  const dialogRef = useModal(open, onClose);

  if (!open) return null;
  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <div
        ref={dialogRef}
        className="modal"
        role="dialog"
        aria-modal="true"
        aria-label={title}
        tabIndex={-1}
        onClick={(e) => e.stopPropagation()}
      >
        <h2 className="modal-title">{title}</h2>
        <div className="modal-body">{children}</div>
        <div className="btn-row modal-actions">
          <button
            type="button"
            className="btn btn-ghost"
            onClick={onClose}
            data-autofocus
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
