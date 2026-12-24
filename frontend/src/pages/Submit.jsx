import { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { api, formatBytes, MAX_UPLOAD_BYTES } from '../api.js';
import { DuplicateWarning, ErrorBox } from '../components/ui.jsx';
import { Icon, Spinner } from '../components/illustrations.jsx';

const TABS = [
  { id: 'text', label: 'Paste text', icon: 'paper' },
  { id: 'arxiv', label: 'arXiv ID', icon: 'link' },
  { id: 'upload', label: 'Upload PDF', icon: 'download' },
  { id: 'url', label: 'Paper URL', icon: 'link' },
];

// Accept "1706.03762", "arXiv:1706.03762v5", or a full arxiv.org abs/pdf URL.
function normalizeArxivId(raw) {
  const value = raw.trim();
  const urlMatch = value.match(/arxiv\.org\/(?:abs|pdf)\/([^\s?#]+)/i);
  const id = (urlMatch ? urlMatch[1] : value.replace(/^arxiv:/i, ''))
    .replace(/\.pdf$/i, '')
    .trim();
  return id;
}

function looksLikeArxivId(id) {
  // New style 1706.03762 (optional version), old style hep-th/9901001.
  return /^\d{4}\.\d{4,5}(v\d+)?$/.test(id) || /^[a-z-]+(\.[A-Z]{2})?\/\d{7}(v\d+)?$/.test(id);
}

export default function Submit() {
  const navigate = useNavigate();
  const [tab, setTab] = useState('text');
  const [title, setTitle] = useState('');
  const [text, setText] = useState('');
  const [arxivId, setArxivId] = useState('');
  const [file, setFile] = useState(null);
  const [paperUrl, setPaperUrl] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  // {warning, paper} when the backend created the paper but flagged it
  // as a likely duplicate — shown instead of navigating away silently.
  const [duplicate, setDuplicate] = useState(null);

  function pickFile(selected) {
    if (busy) return;
    setError(null);
    if (selected && !/\.pdf$/i.test(selected.name) && selected.type !== 'application/pdf') {
      setFile(null);
      setError(new Error(`"${selected.name}" is not a PDF. Upload the paper as a PDF file.`));
      return;
    }
    // Mirror the backend's 25 MB cap (HTTP 413) so an oversized PDF
    // fails here, before any upload starts.
    if (selected && selected.size > MAX_UPLOAD_BYTES) {
      setFile(null);
      setError(new Error(
        `"${selected.name}" is ${formatBytes(selected.size)} — over the 25 MB upload limit. ` +
        'Compress the PDF or remove scanned-image pages, then try again.'
      ));
      return;
    }
    setFile(selected);
  }

  async function handleSubmit(e) {
    e.preventDefault();
    if (busy) return;
    setError(null);

    let arxiv = '';
    if (tab === 'text' && text.trim().length < 80) {
      return setError(new Error(
        'Paste more of the paper first — at least the abstract and the results section, so quantitative claims can be extracted.'
      ));
    }
    if (tab === 'arxiv') {
      arxiv = normalizeArxivId(arxivId);
      if (!arxiv) return setError(new Error('Enter an arXiv ID, for example 1706.03762.'));
      if (!looksLikeArxivId(arxiv)) {
        return setError(new Error(
          `"${arxiv}" does not look like an arXiv ID. Use the form 1706.03762, or paste the arxiv.org abstract URL.`
        ));
      }
    }
    if (tab === 'url') {
      const value = paperUrl.trim();
      if (!value) return setError(new Error('Paste a paper URL — a direct PDF link or the paper landing page.'));
      let parsed;
      try { parsed = new URL(value); } catch { return setError(new Error(`"${value}" is not a valid URL.`)); }
      if (!['http:', 'https:'].includes(parsed.protocol)) {
        return setError(new Error('Only http:// and https:// paper URLs are supported.'));
      }
      if (parsed.username || parsed.password) {
        return setError(new Error('URLs with embedded credentials are not accepted.'));
      }
    }
    if (tab === 'upload' && !file) return setError(new Error('Choose a PDF file to upload.'));
    if (tab === 'upload' && file.size > MAX_UPLOAD_BYTES) {
      return setError(new Error(
        `"${file.name}" is ${formatBytes(file.size)} — over the 25 MB upload limit. ` +
        'Compress the PDF or remove scanned-image pages, then try again.'
      ));
    }

    setBusy(true);
    // A duplicate warning from an earlier submit stays visible until a
    // later submit replaces it or succeeds cleanly — the paper it
    // refers to was created either way, so hiding it would lose it.
    try {
      let paper;
      if (tab === 'text') {
        paper = await api.createPaper({ title: title.trim() || undefined, text: text.trim() });
      } else if (tab === 'arxiv') {
        paper = await api.createPaper({ title: title.trim() || undefined, arxiv_id: arxiv });
      } else if (tab === 'url') {
        paper = await api.createPaperFromUrl({ url: paperUrl.trim(), title: title.trim() || undefined });
      } else {
        paper = await api.uploadPaper(file);
      }
      // Create/upload resolve to the paper itself; tolerate a
      // {paper, duplicate_warning} envelope too.
      const created = paper?.paper ?? paper;
      const warning = paper?.duplicate_warning ?? created?.duplicate_warning ?? null;
      if (created?.id == null) throw new Error('The backend accepted the paper but returned no ID.');
      if (warning?.existing_paper_id != null && warning.existing_paper_id !== created.id) {
        setDuplicate({ warning, paper: created });
        setBusy(false);
        return;
      }
      navigate(`/papers/${created.id}`);
    } catch (err) {
      // Backend size cap, in case the client check was bypassed.
      setError(err?.status === 413
        ? new Error('That PDF is over the 25 MB upload limit. Compress it or remove scanned-image pages, then try again.')
        : err);
      setBusy(false);
    }
  }

  return (
    <>
      <p className="small"><Link to="/">← Dashboard</Link></p>
      <h1 className="page-title"><Icon name="submit" size={28} /> Submit a paper</h1>
      <p className="lede">
        Step 1 of the workflow. Best suited to computational papers whose result is a number
        produced by code on data — ML/AI, data science, and algorithm papers with a public
        dataset, a described method and a measurable claim. After submitting you will extract
        and confirm claims, hunt artifacts, and configure the replication run.
      </p>

      <section className="card card-accent">
        <div className="tabs" role="tablist" aria-label="Submission method">
          {TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={tab === t.id}
              className={`tab ${tab === t.id ? 'active' : ''}`}
              disabled={busy}
              onClick={() => { if (!busy) { setTab(t.id); setError(null); } }}
            >
              <Icon name={t.icon} size={16} /> {t.label}
            </button>
          ))}
        </div>

        <ErrorBox error={error} />
        {duplicate && (
          <DuplicateWarning
            warning={duplicate.warning}
            newPaper={duplicate.paper}
            onContinue={() => navigate(`/papers/${duplicate.paper.id}`)}
          />
        )}

        <form onSubmit={handleSubmit}>
          {tab !== 'upload' && (
            <label className="field">
              Title <span className="muted" style={{ fontWeight: 400 }}>(optional)</span>
              <input
                type="text"
                disabled={busy}
                dir="auto"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="Paper title"
              />
            </label>
          )}

          {tab === 'text' && (
            <label className="field">
              Paper text
              <span className="hint">
                Paste the abstract and results sections at minimum — claims are extracted
                from quantitative statements such as “achieves 92.4% accuracy on CIFAR-10”.
              </span>
              <textarea
                disabled={busy}
                dir="auto"
                value={text}
                onChange={(e) => setText(e.target.value)}
                placeholder="Paste paper text here…"
              />
              <span className="hint">{text.trim() ? `${text.trim().length.toLocaleString()} characters` : ''}</span>
            </label>
          )}

          {tab === 'arxiv' && (
            <label className="field">
              arXiv ID
              <span className="hint">
                For example 1706.03762 — a full arxiv.org abstract URL also works.
                The backend fetches the paper metadata and text.
              </span>
              <input
                type="text"
                disabled={busy}
                value={arxivId}
                onChange={(e) => setArxivId(e.target.value)}
                placeholder="1706.03762"
                autoComplete="off"
              />
            </label>
          )}

          {tab === 'url' && (
            <label className="field">
              Paper URL
              <span className="hint">
                A direct PDF link or the paper landing page. The backend fetches it
                (25 MB limit, public addresses only) and extracts the text like an upload.
              </span>
              <input
                type="url"
                disabled={busy}
                value={paperUrl}
                onChange={(e) => setPaperUrl(e.target.value)}
                placeholder="https://example.org/paper.pdf"
                autoComplete="off"
              />
            </label>
          )}

          {tab === 'upload' && (
            <label className="field">
              PDF file
              <span className="hint">
                The backend extracts text from the PDF (with OCR when available),
                then claims can be pulled from it. Maximum file size 25 MB.
              </span>
              <input
                type="file"
                disabled={busy}
                accept="application/pdf,.pdf"
                onChange={(e) => pickFile(e.target.files?.[0] || null)}
              />
              {file && (
                <span className="hint" dir="auto">
                  Selected: {file.name} ({formatBytes(file.size)})
                </span>
              )}
            </label>
          )}

          <div className="btn-row">
            <button type="submit" className="btn btn-large" disabled={busy}>
              {busy ? (<><Spinner size={16} /> Submitting…</>) : (<><Icon name="submit" size={16} /> Submit paper</>)}
            </button>
            <span className="muted small">
              Next: extract claims on the paper page, confirm the ones worth replicating,
              hunt artifacts, then configure a run.
            </span>
          </div>
        </form>
      </section>

      <section className="card">
        <h2 className="section-title"><Icon name="flask" size={20} /> What makes a paper replicable here?</h2>
        <ul className="plain-list">
          <li>The headline result is a number produced by code running on data.</li>
          <li>The dataset is public or obtainable, and the method is described well enough to rebuild or re-run.</li>
          <li>Lab, medical, survey, pure-theory and private-data papers still get a graded verdict explaining what is missing — usually Not Reproducible.</li>
        </ul>
      </section>
    </>
  );
}
