import React, { useEffect, useRef, useState } from 'react';
import { Link, NavLink } from 'react-router-dom';
import { Plus, Settings, Check, AlertTriangle } from 'lucide-react';
import {
  getBackendBaseUrl,
  getExecutionMode,
  isBackendConfigured,
  pingBackend,
  setBackendBaseUrl,
  setExecutionMode,
} from '../../services/api';
import type { ExecutionMode } from '../../types/inspection';

const links = [
  { to: '/', label: 'Home', end: true },
  { to: '/new', label: 'Reconstruct' },
  { to: '/inspections', label: 'Projects' },
  { to: '/nodes', label: 'Cluster' },
];

const SettingsPanel: React.FC<{ onClose: () => void }> = ({ onClose }) => {
  const [mode, setMode] = useState<ExecutionMode>(getExecutionMode());
  const [url, setUrl] = useState(getBackendBaseUrl());
  const [ping, setPing] = useState<{ ok: boolean; ms: number } | 'busy' | null>(null);

  const apply = (m: ExecutionMode) => {
    setMode(m);
    setExecutionMode(m);
  };
  const test = async () => {
    setBackendBaseUrl(url);
    setPing('busy');
    setPing(await pingBackend());
  };

  return (
    <div role="dialog" aria-label="Connection settings" className="absolute right-0 top-11 z-50 w-[22rem] max-w-[92vw] bg-panel border border-line rounded-xl shadow-xl p-4 space-y-4 text-sm">
      <div>
        <p className="font-semibold">Data source</p>
        <div className="mt-2 grid grid-cols-2 rounded-lg bg-paper p-1 gap-1">
          {(['backend', 'demo'] as const).map((m) => (
            <button
              key={m}
              onClick={() => apply(m)}
              className={`py-1.5 rounded-md text-xs font-medium cursor-pointer ${mode === m ? 'bg-panel shadow-sm text-ink' : 'text-muted hover:text-ink'}`}
            >
              {m === 'backend' ? 'Live backend' : 'Sample result'}
            </button>
          ))}
        </div>
        <p className="mt-2 text-xs text-muted">
          {mode === 'backend'
            ? 'Reconstructions run on the server below.'
            : 'Read-only: opens one real result that was computed offline by this pipeline. Nothing is simulated.'}
        </p>
      </div>
      <div>
        <label className="font-semibold" htmlFor="backend-url">Backend URL</label>
        <p className="text-xs text-muted">Leave empty when the API serves this page itself.</p>
        <div className="mt-2 flex gap-2">
          <input
            id="backend-url"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            placeholder="https://your-space.hf.space"
            className="num flex-1 min-w-0 rounded-lg border border-line px-3 py-1.5 text-xs bg-panel"
          />
          <button onClick={test} className="px-3 rounded-lg bg-ink text-white text-xs font-medium cursor-pointer">Test</button>
        </div>
        {ping === 'busy' && <p className="mt-2 text-xs text-muted">Contacting server (a sleeping free host can take ~30 s)…</p>}
        {ping && ping !== 'busy' && (
          <p className={`mt-2 text-xs flex items-center gap-1.5 ${ping.ok ? 'text-cyan-strong' : 'text-red-strong'}`}>
            {ping.ok ? <Check className="w-3.5 h-3.5" /> : <AlertTriangle className="w-3.5 h-3.5" />}
            {ping.ok ? `Reachable in ${ping.ms} ms` : 'Not reachable. Check the URL, and that the server allows this site (CORS).'}
          </p>
        )}
      </div>
      <button onClick={onClose} className="text-xs text-muted hover:text-ink cursor-pointer">Close</button>
    </div>
  );
};

export const Navbar: React.FC = () => {
  const [mode, setMode] = useState<ExecutionMode>(getExecutionMode());
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const sync = () => setMode(getExecutionMode());
    window.addEventListener('surface-mode-changed', sync);
    const away = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && setOpen(false);
    document.addEventListener('mousedown', away);
    return () => {
      window.removeEventListener('surface-mode-changed', sync);
      document.removeEventListener('mousedown', away);
    };
  }, []);

  return (
    <header className="on-dark sticky top-0 z-40 bg-ink text-white">
      <div className="px-4 sm:px-6 h-14 flex items-center justify-between gap-4">
        <div className="flex items-center gap-6 min-w-0">
          <Link to="/" className="flex items-center gap-2.5 shrink-0" aria-label="Surface home">
            <span className="pair-mark" aria-hidden />
            <span className="font-bold tracking-tight text-[17px]">Surface</span>
          </Link>
          <nav className="flex items-center gap-0.5 overflow-x-auto">
            {links.map((l) => (
              <NavLink
                key={l.to}
                to={l.to}
                end={l.end}
                className={({ isActive }) =>
                  `px-3 py-1.5 rounded-md text-[13px] font-medium whitespace-nowrap transition-colors ${isActive ? 'bg-white/12 text-white' : 'text-white/65 hover:text-white'}`
                }
              >
                {l.label}
              </NavLink>
            ))}
          </nav>
        </div>
        <div className="flex items-center gap-2 shrink-0" ref={ref}>
          <button
            onClick={() => setOpen((o) => !o)}
            className="relative inline-flex items-center gap-2 px-3 py-1.5 rounded-md text-xs font-medium bg-white/10 hover:bg-white/15 cursor-pointer"
            aria-expanded={open}
          >
            <span className={`w-1.5 h-1.5 rounded-full ${mode === 'backend' ? (isBackendConfigured() ? 'bg-cyan' : 'bg-amber') : 'bg-red'}`} />
            {mode === 'backend' ? 'Live backend' : 'Sample result'}
            <Settings className="w-3.5 h-3.5 opacity-70" />
          </button>
          <Link to="/new" className="hidden sm:inline-flex items-center gap-1.5 text-xs font-semibold px-3.5 py-1.5 rounded-md bg-cyan text-ink hover:brightness-110">
            <Plus className="w-3.5 h-3.5" />
            New
          </Link>
          <div className="relative">{open && <SettingsPanel onClose={() => setOpen(false)} />}</div>
        </div>
      </div>
    </header>
  );
};
