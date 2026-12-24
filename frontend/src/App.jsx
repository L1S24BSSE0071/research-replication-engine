import { Component, Suspense, lazy, useEffect, useRef, useState } from 'react';
import { NavLink, Route, Routes, Link, useLocation, useParams } from 'react-router-dom';
import { Icon, Spinner } from './components/illustrations.jsx';

// Theme: the inline script in index.html sets data-theme on <html> before
// first paint (stored choice, else prefers-color-scheme), so React just
// adopts that value. Toggling persists the explicit choice in localStorage;
// until the user chooses, live OS scheme changes are followed.
const THEME_STORAGE_KEY = 'rre-theme';

// Page backdrop (matches --bg-top) and browser-chrome colour (matches
// the topbar) per theme. Keep in sync with the inline script in
// index.html, which paints these before first paint.
const THEME_CHROME = {
  light: { background: '#f4f1ea', themeColor: '#0f1a2e' },
  dark: { background: '#0a101d', themeColor: '#0a1322' },
};

function applyThemeChrome(theme) {
  const root = document.documentElement;
  root.dataset.theme = theme;
  root.style.colorScheme = theme;
  root.style.background = THEME_CHROME[theme].background;
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute('content', THEME_CHROME[theme].themeColor);
}

function storedTheme() {
  try {
    const stored = window.localStorage.getItem(THEME_STORAGE_KEY);
    return stored === 'dark' || stored === 'light' ? stored : null;
  } catch {
    return null;
  }
}

function osTheme() {
  // Separate from storage access: a matchMedia failure must not be
  // mistaken for "no stored choice", or vice versa.
  try {
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  } catch {
    return 'light';
  }
}

function initialTheme() {
  const fromDocument = document.documentElement.dataset.theme;
  if (fromDocument === 'dark' || fromDocument === 'light') return fromDocument;
  return storedTheme() || osTheme();
}

function ThemeToggle() {
  const [theme, setTheme] = useState(initialTheme);
  // Explicit choice made this session. Kept in memory separately from
  // localStorage so that when persistence fails (blocked storage) the
  // choice still wins over later OS scheme changes until reload.
  const sessionChoiceRef = useRef(null);

  useEffect(() => {
    applyThemeChrome(theme);
  }, [theme]);

  // Follow OS scheme changes only while no explicit choice is stored.
  useEffect(() => {
    const media = window.matchMedia?.('(prefers-color-scheme: dark)');
    if (!media?.addEventListener) return undefined;
    function onSchemeChange(event) {
      if (!sessionChoiceRef.current && !storedTheme()) {
        setTheme(event.matches ? 'dark' : 'light');
      }
    }
    media.addEventListener('change', onSchemeChange);
    return () => media.removeEventListener('change', onSchemeChange);
  }, []);

  // Sync across tabs: another tab toggling (or clearing) the stored
  // choice updates this tab immediately, chrome colours included.
  useEffect(() => {
    function onStorage(event) {
      if (event.key !== THEME_STORAGE_KEY && event.key !== null) return;
      const next = event.key === null ? null : event.newValue;
      // Another tab's explicit choice (or clearing it) replaces this
      // tab's session choice too.
      sessionChoiceRef.current = next === 'dark' || next === 'light' ? next : null;
      setTheme(sessionChoiceRef.current || osTheme());
    }
    window.addEventListener('storage', onStorage);
    return () => window.removeEventListener('storage', onStorage);
  }, []);

  function toggleTheme() {
    const next = theme === 'dark' ? 'light' : 'dark';
    // Record the session choice first and independently: even if the
    // storage write below throws, this choice governs the session.
    sessionChoiceRef.current = next;
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, next);
    } catch {
      // Persistence is best-effort; the session choice above still applies.
    }
    setTheme(next);
  }

  const dark = theme === 'dark';
  return (
    <button
      type="button"
      className="theme-toggle"
      onClick={toggleTheme}
      aria-pressed={dark}
      aria-label={dark ? 'Switch to light mode' : 'Switch to dark mode'}
      title={dark ? 'Switch to light mode' : 'Switch to dark mode'}
    >
      <Icon name={dark ? 'sun' : 'moon'} size={16} />
      {dark ? 'Light' : 'Dark'}
    </button>
  );
}

// Route-level code splitting: each page loads on demand instead of
// shipping every page in the initial bundle.
const Dashboard = lazy(() => import('./pages/Dashboard.jsx'));
const Submit = lazy(() => import('./pages/Submit.jsx'));
const PaperDetail = lazy(() => import('./pages/PaperDetail.jsx'));
const RunDetail = lazy(() => import('./pages/RunDetail.jsx'));

// Keyed by route id: navigating paper -> paper (or run -> run, e.g.
// after Retry) remounts the page, so no state from the previous
// paper/run — report, claims, logs, preview, errors — can leak into
// the new one while it loads.
function PaperDetailRoute() {
  const { id } = useParams();
  return <PaperDetail key={id} />;
}

function RunDetailRoute() {
  const { id } = useParams();
  return <RunDetail key={id} />;
}

function NotFound() {
  return (
    <section className="card">
      <h1>Page not found</h1>
      <p className="muted">That route does not exist in the Research Replication Engine.</p>
      <Link className="btn" to="/">Back to dashboard</Link>
    </section>
  );
}

const APP_TITLE = 'Research Replication Engine';

function titleForPath(pathname) {
  if (pathname === '/') return APP_TITLE;
  if (pathname === '/submit') return `Submit paper · ${APP_TITLE}`;
  const paper = pathname.match(/^\/papers\/([^/]+)$/);
  if (paper) return `Paper #${decodeURIComponent(paper[1])} · ${APP_TITLE}`;
  const run = pathname.match(/^\/runs\/([^/]+)$/);
  if (run) return `Run #${decodeURIComponent(run[1])} · ${APP_TITLE}`;
  return `Page not found · ${APP_TITLE}`;
}

// On navigation: start at the top (unless the URL carries an in-page
// anchor) and keep the tab title in step with the route. Detail pages
// refine the title once their paper/run has loaded.
function RouteEffects() {
  const { pathname, hash } = useLocation();
  useEffect(() => {
    document.title = titleForPath(pathname);
    if (!hash) window.scrollTo(0, 0);
  }, [pathname, hash]);
  return null;
}

// Last-resort boundary around the routed pages (including lazy chunk
// loads): a render crash shows a recoverable message instead of a
// blank page. Keyed by pathname in App, so navigating away via the
// header resets it.
class RouteErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error) {
    return { error };
  }

  componentDidCatch(error) {
    // Keep the original error visible in the console for debugging.
    console.error('Route render error:', error);
  }

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    return (
      <section className="card" role="alert">
        <h1>Something went wrong</h1>
        <p className="muted">
          This page hit an unexpected error and could not be displayed.
          Reloading usually clears it; your papers and runs on the backend
          are unaffected.
        </p>
        {error.message && <p className="muted small">{error.message}</p>}
        <div className="btn-row">
          <button
            type="button"
            className="btn"
            onClick={() => window.location.reload()}
          >
            Reload page
          </button>
          <Link className="btn btn-ghost" to="/">Back to dashboard</Link>
        </div>
      </section>
    );
  }
}

export default function App() {
  const { pathname } = useLocation();
  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">Skip to main content</a>
      <header className="topbar">
        <div className="topbar-inner">
          <Link className="brand" to="/">
            <span className="brand-mark" aria-hidden="true"><Icon name="flask" size={22} /></span>
            <span>
              <span className="brand-name">Research Replication Engine</span>
              <br />
              <span className="brand-sub">AI is the worker, never the judge</span>
            </span>
          </Link>
          <div className="topbar-actions">
            <nav className="nav" aria-label="Main">
              <NavLink to="/" end>Dashboard</NavLink>
              <NavLink to="/submit">Submit paper</NavLink>
            </nav>
            <ThemeToggle />
          </div>
        </div>
      </header>

      <main className="main" id="main-content" tabIndex={-1}>
        <RouteEffects />
        <RouteErrorBoundary key={pathname}>
          <Suspense fallback={<p className="muted loading" role="status"><Spinner size={20} /><span>Loading…</span></p>}>
            <Routes>
              <Route path="/" element={<Dashboard />} />
              <Route path="/submit" element={<Submit />} />
              <Route path="/papers/:id" element={<PaperDetailRoute />} />
              <Route path="/runs/:id" element={<RunDetailRoute />} />
              <Route path="*" element={<NotFound />} />
            </Routes>
          </Suspense>
        </RouteErrorBoundary>
      </main>

      <footer className="footer">
        <div className="footer-inner">
          <span>Research Replication Engine — built by Zohaib Akmal</span>
          <span>AI is the worker, never the judge</span>
        </div>
      </footer>
    </div>
  );
}
