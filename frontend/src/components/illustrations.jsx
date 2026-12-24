// Inline SVG artwork and icons, drawn in code — no external images.
// Palette follows the app identity: navy/slate + teal (amber/red only
// where a verdict meaning needs them).
import { verdictKey } from '../api.js';

// Artwork colours come from CSS variables (see --hero-* / --illus-* in
// styles.css) so the illustrations follow the light/dark theme. The hero
// keeps its navy panel in both themes; the empty-state art sits on a card
// surface, so its paper/lines flip with the theme.
const HERO = {
  panelFrom: 'var(--hero-panel-from)',
  panelTo: 'var(--hero-panel-to)',
  panelBorder: 'var(--hero-panel-border)',
  tealFrom: 'var(--hero-teal-from)',
  tealTo: 'var(--hero-teal-to)',
  paper: 'var(--hero-paper)',
  paperFold: 'var(--hero-paper-fold)',
  ink: 'var(--hero-ink)',
  line: 'var(--hero-line)',
  claimBg: 'var(--hero-claim-bg)',
  claimDark: 'var(--hero-claim-dark)',
  claim: 'var(--hero-claim)',
  flow: 'var(--hero-flow)',
  caption: 'var(--hero-caption)',
  ribbon: 'var(--hero-ribbon)',
  ribbonInner: 'var(--hero-ribbon-inner)',
  bar: 'var(--hero-bar)',
  barBright: 'var(--hero-bar-bright)',
  claimedLine: 'var(--hero-claimed-line)',
};
const ILLUS = {
  paper: 'var(--illus-paper)',
  paperStroke: 'var(--illus-paper-stroke)',
  fold: 'var(--illus-fold)',
  title: 'var(--illus-title)',
  line: 'var(--illus-line)',
  badgeBg: 'var(--illus-badge-bg)',
  badgeStroke: 'var(--illus-badge-stroke)',
  check: 'var(--illus-check)',
  ground: 'var(--illus-ground)',
  groundSoft: 'var(--illus-ground-soft)',
  box: 'var(--illus-box)',
  boxStroke: 'var(--illus-box-stroke)',
  plus: 'var(--illus-plus)',
};

// ------------------------------------------------------------------ icons

const ICON_PATHS = {
  submit: (
    <>
      <path d="M7 3h7l4 4v14H7z" />
      <path d="M14 3v4h4" />
      <path d="M12 17v-6M9.5 13.5 12 11l2.5 2.5" />
    </>
  ),
  confirm: (
    <>
      <path d="M5 4h14v16H5z" />
      <path d="m8.5 12.5 2.5 2.5 4.5-5.5" />
    </>
  ),
  hunt: (
    <>
      <circle cx="10.5" cy="10.5" r="6.5" />
      <path d="m15.5 15.5 5 5" />
      <path d="M8 10.5h5M10.5 8v5" />
    </>
  ),
  configure: (
    <>
      <path d="M4 7h9M17 7h3M4 17h3M11 17h9" />
      <circle cx="15" cy="7" r="2.2" />
      <circle cx="9" cy="17" r="2.2" />
    </>
  ),
  verdict: (
    <>
      <circle cx="12" cy="10" r="6" />
      <path d="m9.2 10.2 2 2 3.6-4" />
      <path d="m8.5 15-1.5 6 5-2.6L17 21l-1.5-6" />
    </>
  ),
  paper: (
    <>
      <path d="M7 3h7l4 4v14H7z" />
      <path d="M14 3v4h4" />
      <path d="M9.5 12h5M9.5 15.5h5" />
    </>
  ),
  server: (
    <>
      <rect x="4" y="4" width="16" height="7" rx="2" />
      <rect x="4" y="13" width="16" height="7" rx="2" />
      <path d="M7.5 7.5h.01M7.5 16.5h.01" strokeWidth="2.6" />
    </>
  ),
  docker: (
    <>
      <path d="M3 15h18c-.6 3.4-3 5.5-7 5.5-4.8 0-8.6-2-10-5.5Z" />
      <path d="M6 15v-3h4v3M10.5 15v-3h4v3M10.5 12V9h4v3" />
    </>
  ),
  ocr: (
    <>
      <path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3" />
      <path d="M7 12h10M9 9h6M9 15h4" />
    </>
  ),
  llm: (
    <>
      <circle cx="12" cy="12" r="3" />
      <circle cx="5" cy="6" r="1.8" />
      <circle cx="19" cy="6" r="1.8" />
      <circle cx="5" cy="18" r="1.8" />
      <circle cx="19" cy="18" r="1.8" />
      <path d="m6.4 7.2 3.2 2.6M17.6 7.2l-3.2 2.6M6.4 16.8l3.2-2.6M17.6 16.8l-3.2-2.6" />
    </>
  ),
  queue: (
    <>
      <path d="M4 6h16M4 12h16M4 18h10" />
      <circle cx="19" cy="18" r="2.4" />
      <path d="M19 16.8V18l.9.7" />
    </>
  ),
  code: (
    <>
      <path d="m8 7-5 5 5 5M16 7l5 5-5 5" />
    </>
  ),
  database: (
    <>
      <ellipse cx="12" cy="5.5" rx="7.5" ry="2.8" />
      <path d="M4.5 5.5v13c0 1.6 3.4 2.8 7.5 2.8s7.5-1.2 7.5-2.8v-13" />
      <path d="M4.5 12c0 1.6 3.4 2.8 7.5 2.8s7.5-1.2 7.5-2.8" />
    </>
  ),
  model: (
    <>
      <path d="M12 3 20 7.5v9L12 21l-8-4.5v-9Z" />
      <path d="M4 7.5 12 12l8-4.5M12 12v9" />
    </>
  ),
  globe: (
    <>
      <circle cx="12" cy="12" r="8.5" />
      <path d="M3.5 12h17M12 3.5c2.4 2.3 3.6 5.2 3.6 8.5s-1.2 6.2-3.6 8.5c-2.4-2.3-3.6-5.2-3.6-8.5S9.6 5.8 12 3.5Z" />
    </>
  ),
  link: (
    <>
      <path d="M10 14a4.5 4.5 0 0 0 6.4 0l3-3a4.5 4.5 0 1 0-6.4-6.4l-1.5 1.5" />
      <path d="M14 10a4.5 4.5 0 0 0-6.4 0l-3 3a4.5 4.5 0 1 0 6.4 6.4l1.5-1.5" />
    </>
  ),
  chart: (
    <>
      <path d="M4 20V4" />
      <path d="M4 20h16" />
      <path d="M8 16v-5M12 16V8M16 16v-8" strokeWidth="2.4" />
    </>
  ),
  download: (
    <>
      <path d="M12 4v11M7.5 11 12 15.5 16.5 11" />
      <path d="M4 19h16" />
    </>
  ),
  refresh: (
    <>
      <path d="M20 12a8 8 0 1 1-2.3-5.6" />
      <path d="M20 3.5V8h-4.5" />
    </>
  ),
  play: (
    <>
      <circle cx="12" cy="12" r="8.5" />
      <path d="m10 8.5 6 3.5-6 3.5Z" />
    </>
  ),
  layers: (
    <>
      <path d="m12 4 9 4.5-9 4.5-9-4.5Z" />
      <path d="m3.5 13 8.5 4.2 8.5-4.2" />
    </>
  ),
  flask: (
    <>
      <path d="M10 3h4M10.5 3v5.2L5.8 17a2.4 2.4 0 0 0 2.1 3.6h8.2A2.4 2.4 0 0 0 18.2 17L13.5 8.2V3" />
      <path d="M7.8 14h8.4" />
    </>
  ),
  check: <path d="m4.5 12.5 5 5L19.5 7" />,
  x: <path d="M6 6l12 12M18 6 6 18" />,
  half: (
    <>
      <circle cx="12" cy="12" r="8.5" />
      <path d="M12 3.5v17a8.5 8.5 0 0 0 0-17Z" fill="currentColor" stroke="none" />
    </>
  ),
  mixed: (
    <>
      <circle cx="12" cy="12" r="8.5" />
      <path d="M12 3.5v17" />
      <path d="m7.2 10 1.8 1.8 2.6-3M14.5 9.5l3 3M17.5 9.5l-3 3" />
    </>
  ),
  clock: (
    <>
      <circle cx="12" cy="12" r="8.5" />
      <path d="M12 7v5l3.5 2" />
    </>
  ),
  alert: (
    <>
      <path d="M12 4 21 20H3Z" />
      <path d="M12 10v4.5M12 17.2h.01" strokeWidth="2.4" />
    </>
  ),
  box: (
    <>
      <path d="M4 8 12 4l8 4v8l-8 4-8-4Z" />
      <path d="m4 8 8 4 8-4M12 12v8" />
    </>
  ),
  edit: (
    <>
      <path d="M4 20h4.5L20 8.5a2.1 2.1 0 0 0-3-3L5.5 17Z" />
      <path d="m14.5 6.5 3 3" />
    </>
  ),
  activity: (
    <>
      <path d="M3 12h4l2.5-6 4 12L16 12h5" />
    </>
  ),
  skip: (
    <>
      <path d="m6 6 8 6-8 6Z" />
      <path d="M17 5v14" />
    </>
  ),
  minus: <path d="M5 12h14" />,
  trash: (
    <>
      <path d="M4 6.5h16M9.5 6V4h5v2M6.5 6.5l1 13h9l1-13" />
      <path d="M10 10.5v6M14 10.5v6" />
    </>
  ),
  stop: (
    <>
      <circle cx="12" cy="12" r="8.5" />
      <rect x="9" y="9" width="6" height="6" rx="1" />
    </>
  ),
  copy: (
    <>
      <rect x="9" y="9" width="11" height="11" rx="2" />
      <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
    </>
  ),
  search: (
    <>
      <circle cx="11" cy="11" r="7" />
      <path d="m20.5 20.5-4.6-4.6" />
    </>
  ),
  settings: (
    <>
      <path d="M4 7h9M17 7h3M4 17h3M11 17h9" />
      <circle cx="15" cy="7" r="2.2" />
      <circle cx="9" cy="17" r="2.2" />
    </>
  ),
  moon: <path d="M20 14.5A8.5 8.5 0 1 1 9.5 4a7 7 0 0 0 10.5 10.5Z" />,
  sun: (
    <>
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2.5v2.5M12 19v2.5M2.5 12H5M19 12h2.5M5 5l1.8 1.8M17.2 17.2 19 19M19 5l-1.8 1.8M6.8 17.2 5 19" />
    </>
  ),
};

export function Icon({ name, size = 20, className = '' }) {
  return (
    <svg
      className={`icon ${className}`}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {ICON_PATHS[name] || ICON_PATHS.box}
    </svg>
  );
}

const PIPELINE_ICONS = ['submit', 'confirm', 'hunt', 'configure', 'verdict'];

export function PipelineIcon({ index, size = 22 }) {
  return <Icon name={PIPELINE_ICONS[index] || 'paper'} size={size} />;
}

export function CapabilityIcon({ label, size = 15 }) {
  const key = String(label || '').toLowerCase();
  const name = key.includes('docker')
    ? 'docker'
    : key.includes('ocr')
      ? 'ocr'
      : key.includes('llm')
        ? 'llm'
        : key.includes('queue')
          ? 'queue'
          : 'server';
  return <Icon name={name} size={size} />;
}

export function ArtifactIcon({ kind, source, size = 18 }) {
  const text = `${kind || ''} ${source || ''}`.toLowerCase();
  const name = /code|repo|github|gitlab|script|software/.test(text)
    ? 'code'
    : /data|dataset|csv|table/.test(text)
      ? 'database'
      : /model|checkpoint|weights|hugging/.test(text)
        ? 'model'
        : /paper|pdf|arxiv|document|article/.test(text)
          ? 'paper'
          : /web|url|link|site|page/.test(text)
            ? 'globe'
            : 'box';
  return <Icon name={name} size={size} />;
}

const VERDICT_ICONS = {
  replicated: 'check',
  partial: 'half',
  mixed: 'mixed',
  'not-replicated': 'x',
  'not-reproducible': 'alert',
  pending: 'clock',
  unknown: 'clock',
};

export function VerdictIcon({ verdict, size = 18, className = '' }) {
  return <Icon name={VERDICT_ICONS[verdictKey(verdict)] || 'clock'} size={size} className={className} />;
}

export function Spinner({ size = 18, label }) {
  return (
    <svg
      className="spinner"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden={label ? undefined : 'true'}
      role={label ? 'img' : undefined}
      aria-label={label}
      focusable="false"
    >
      <circle cx="12" cy="12" r="9" stroke="currentColor" strokeOpacity="0.2" strokeWidth="2.6" />
      <path
        d="M21 12a9 9 0 0 0-9-9"
        stroke="currentColor"
        strokeWidth="2.6"
        strokeLinecap="round"
      />
    </svg>
  );
}

// ------------------------------------------------------------- hero artwork
// A paper (left) feeds a circuit/gear re-run (centre) that issues a
// verdict seal (right): document -> re-execution -> graded verdict.
export function HeroIllustration() {
  return (
    <svg
      className="hero-illustration"
      viewBox="0 0 560 360"
      role="img"
      aria-label="Illustration of a paper being re-run through an experiment pipeline to produce a verdict seal"
      focusable="false"
    >
      <defs>
        <linearGradient id="rre-hero-panel" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor={HERO.panelFrom} />
          <stop offset="1" stopColor={HERO.panelTo} />
        </linearGradient>
        <linearGradient id="rre-hero-teal" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor={HERO.tealFrom} />
          <stop offset="1" stopColor={HERO.tealTo} />
        </linearGradient>
      </defs>

      <rect x="6" y="6" width="548" height="348" rx="24" fill="url(#rre-hero-panel)" stroke={HERO.panelBorder} strokeWidth="1.5" />
      {/* dotted grid backdrop */}
      {Array.from({ length: 9 }, (_, r) =>
        Array.from({ length: 15 }, (_, c) => (
          <circle
            key={`${r}-${c}`}
            cx={36 + c * 35}
            cy={34 + r * 37}
            r="1.6"
            fill="#ffffff"
            opacity="0.09"
          />
        ))
      )}

      {/* ---- paper document ---- */}
      <g>
        <rect x="52" y="66" width="138" height="196" rx="10" fill={HERO.paper} />
        <path d="M158 66h22a10 10 0 0 1 10 10v14h-32Z" fill={HERO.paperFold} />
        <rect x="72" y="92" width="72" height="10" rx="5" fill={HERO.ink} />
        <rect x="72" y="114" width="98" height="6" rx="3" fill={HERO.line} />
        <rect x="72" y="128" width="98" height="6" rx="3" fill={HERO.line} />
        <rect x="72" y="142" width="64" height="6" rx="3" fill={HERO.line} />
        {/* highlighted quantitative claim */}
        <rect x="68" y="160" width="106" height="34" rx="7" fill={HERO.claimBg} />
        <rect x="78" y="170" width="58" height="6" rx="3" fill={HERO.claimDark} />
        <rect x="78" y="182" width="34" height="6" rx="3" fill={HERO.claim} />
        <text x="138" y="188" fontFamily="inherit" fontSize="13" fontWeight="700" fill={HERO.ink}>
          92.4%
        </text>
        <rect x="72" y="208" width="98" height="6" rx="3" fill={HERO.line} />
        <rect x="72" y="222" width="80" height="6" rx="3" fill={HERO.line} />
        <rect x="72" y="236" width="90" height="6" rx="3" fill={HERO.line} />
      </g>

      {/* ---- flow: paper -> engine ---- */}
      <g stroke={HERO.flow} strokeWidth="3" fill="none" strokeLinecap="round">
        <path d="M196 150h34a10 10 0 0 1 10 10v14" strokeDasharray="1 8" />
        <path d="M196 196h26" strokeDasharray="1 8" />
      </g>
      <circle cx="196" cy="150" r="4.5" fill={HERO.bar} />
      <circle cx="196" cy="196" r="4.5" fill={HERO.bar} />

      {/* ---- re-run engine: gear + circuit + seed bars ---- */}
      <g>
        <rect x="228" y="92" width="128" height="176" rx="16" fill="#ffffff" opacity="0.06" stroke="#ffffff" strokeOpacity="0.18" />
        {/* gear */}
        <g transform="translate(292 152)">
          {Array.from({ length: 8 }, (_, i) => (
            <rect
              key={i}
              x="-5"
              y="-46"
              width="10"
              height="16"
              rx="3"
              fill={HERO.bar}
              transform={`rotate(${i * 45})`}
            />
          ))}
          <circle r="34" fill="url(#rre-hero-teal)" />
          <circle r="15" fill={HERO.panelTo} />
          <circle r="6" fill={HERO.claimBg} />
        </g>
        {/* per-seed bars */}
        <g>
          <rect x="250" y="222" width="13" height="26" rx="3" fill={HERO.bar} opacity="0.55" />
          <rect x="270" y="212" width="13" height="36" rx="3" fill={HERO.bar} opacity="0.8" />
          <rect x="290" y="206" width="13" height="42" rx="3" fill={HERO.barBright} />
          <rect x="310" y="216" width="13" height="32" rx="3" fill={HERO.bar} opacity="0.7" />
          <line x1="244" y1="248" x2="340" y2="248" stroke="#ffffff" strokeOpacity="0.35" strokeWidth="2" strokeLinecap="round" />
          <line x1="244" y1="210" x2="340" y2="210" stroke={HERO.claimedLine} strokeWidth="2.4" strokeDasharray="5 5" strokeLinecap="round" />
        </g>
      </g>

      {/* ---- flow: engine -> verdict ---- */}
      <g stroke={HERO.flow} strokeWidth="3" fill="none" strokeLinecap="round">
        <path d="M362 164h34a10 10 0 0 1 10 10v10" strokeDasharray="1 8" />
        <path d="M362 208h26" strokeDasharray="1 8" />
      </g>
      <circle cx="362" cy="164" r="4.5" fill={HERO.bar} />
      <circle cx="362" cy="208" r="4.5" fill={HERO.bar} />

      {/* ---- verdict seal ---- */}
      <g>
        <path d="M438 196 424 268l34-17 34 17-14-72Z" fill={HERO.ribbon} stroke="#ffffff" strokeOpacity="0.25" />
        <path d="M446 196 436 252l22-11 22 11-10-56Z" fill={HERO.ribbonInner} opacity="0.55" />
        <circle cx="458" cy="148" r="54" fill="url(#rre-hero-teal)" />
        <circle cx="458" cy="148" r="43" fill="none" stroke="#ffffff" strokeOpacity="0.65" strokeWidth="2.4" strokeDasharray="4 6" />
        <path
          d="m434 149 17 17 33-37"
          fill="none"
          stroke="#ffffff"
          strokeWidth="9"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </g>

      {/* captions */}
      <g fontFamily="inherit" fontSize="13" fontWeight="600" fill={HERO.caption} textAnchor="middle">
        <text x="121" y="296">Claim</text>
        <text x="292" y="296">Re-run across seeds</text>
        <text x="458" y="296">Verdict</text>
      </g>
    </svg>
  );
}

export function EmptyStateIllustration() {
  return (
    <svg
      className="empty-illustration"
      viewBox="0 0 160 110"
      role="img"
      aria-label="Illustration of an empty document tray"
      focusable="false"
    >
      <rect x="46" y="10" width="68" height="72" rx="8" fill={ILLUS.paper} stroke={ILLUS.paperStroke} strokeWidth="2" />
      <path d="M100 10h6a8 8 0 0 1 8 8v6h-14Z" fill={ILLUS.fold} />
      <rect x="58" y="30" width="36" height="6" rx="3" fill={ILLUS.title} opacity="0.75" />
      <rect x="58" y="44" width="44" height="5" rx="2.5" fill={ILLUS.line} />
      <rect x="58" y="56" width="30" height="5" rx="2.5" fill={ILLUS.line} />
      <circle cx="112" cy="66" r="17" fill={ILLUS.badgeBg} />
      <circle cx="112" cy="66" r="17" fill="none" stroke={ILLUS.badgeStroke} strokeWidth="2.4" />
      <path d="m104 66 6 6 11-12" fill="none" stroke={ILLUS.check} strokeWidth="3.4" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M22 96h116" stroke={ILLUS.ground} strokeWidth="3" strokeLinecap="round" opacity="0.45" />
      <path d="M38 104h84" stroke={ILLUS.groundSoft} strokeWidth="3" strokeLinecap="round" />
      <rect x="18" y="40" width="16" height="16" rx="4" fill={ILLUS.box} stroke={ILLUS.boxStroke} strokeWidth="2" />
      <path d="M22 48h8M26 44v8" stroke={ILLUS.plus} strokeWidth="2.4" strokeLinecap="round" />
    </svg>
  );
}
