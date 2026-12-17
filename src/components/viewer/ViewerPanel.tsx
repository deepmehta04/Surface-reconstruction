import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera, Columns2, Maximize, Minimize, Ruler, RotateCw, Scissors, SlidersHorizontal, Trash2,
} from 'lucide-react';
import type { Finding } from '../../types/inspection';
import {
  ViewerEngine, turbo,
  type ColorMode, type DisplayMode, type Layout, type Measurement, type ViewPreset,
} from './ViewerEngine';

interface Props {
  name: string;
  pointCloudUrl?: string;
  meshUrl?: string;
  findings?: Finding[];
  selectedFindingId?: string | null;
  autoRotateInitially?: boolean;
  /** Hides the toolbar (used for the home-page hero). */
  minimal?: boolean;
  onStats?: (s: ViewerEngine['stats']) => void;
}

const Seg: React.FC<{
  value: string;
  options: { id: string; label: string; disabled?: boolean; title?: string }[];
  onChange: (id: string) => void;
  label: string;
}> = ({ value, options, onChange, label }) => (
  <div role="group" aria-label={label} className="inline-flex rounded-md bg-white/8 p-0.5">
    {options.map((o) => (
      <button
        key={o.id}
        disabled={o.disabled}
        title={o.title}
        aria-pressed={value === o.id}
        onClick={() => onChange(o.id)}
        className={`px-2.5 py-1 text-xs font-medium rounded cursor-pointer transition-colors disabled:opacity-35 disabled:cursor-not-allowed ${
          value === o.id ? 'bg-white text-ink' : 'text-white/75 hover:text-white'
        }`}
      >
        {o.label}
      </button>
    ))}
  </div>
);

const IconBtn: React.FC<{ active?: boolean; title: string; onClick: () => void; children: React.ReactNode; disabled?: boolean }> = ({
  active, title, onClick, children, disabled,
}) => (
  <button
    title={title}
    aria-label={title}
    aria-pressed={active}
    disabled={disabled}
    onClick={onClick}
    className={`h-8 w-8 inline-flex items-center justify-center rounded-md cursor-pointer transition-colors disabled:opacity-35 ${
      active ? 'bg-cyan text-ink' : 'bg-white/8 text-white/80 hover:bg-white/15 hover:text-white'
    }`}
  >
    {children}
  </button>
);

export const ViewerPanel: React.FC<Props> = ({
  name, pointCloudUrl, meshUrl, findings = [], selectedFindingId = null, autoRotateInitially = false, minimal = false, onStats,
}) => {
  const hostRef = useRef<HTMLDivElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<ViewerEngine | null>(null);

  const hasMesh = Boolean(meshUrl);
  const hasPoints = Boolean(pointCloudUrl);

  const [mode, setMode] = useState<DisplayMode>(hasMesh ? 'mesh' : 'points');
  const [color, setColor] = useState<ColorMode>('rgb');
  const [layout, setLayout] = useState<Layout>('single');
  const [view, setView] = useState<ViewPreset>('front');
  const [pointSize, setPointSize] = useState(2);
  const [opacity, setOpacity] = useState(1);
  const [bg, setBg] = useState<'dark' | 'light' | 'black'>('dark');
  const [helpers, setHelpers] = useState({ grid: true, axes: true, bbox: false });
  const [clip, setClip] = useState<{ axis: 'off' | 'x' | 'y' | 'z'; fraction: number; flip: boolean }>({ axis: 'off', fraction: 1, flip: false });
  const [spin, setSpin] = useState(autoRotateInitially);
  const [measuring, setMeasuring] = useState(false);
  const [measurements, setMeasurements] = useState<Measurement[]>([]);
  const [hover, setHover] = useState<[number, number, number] | null>(null);
  const [panel, setPanel] = useState(false);
  const [full, setFull] = useState(false);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [legend, setLegend] = useState<{ minMm: number; maxMm: number } | null>(null);

  // Engine lifecycle ---------------------------------------------------------------------
  useEffect(() => {
    if (!hostRef.current) return;
    let engine: ViewerEngine;
    try {
      engine = new ViewerEngine(hostRef.current, {
        onMeasurements: setMeasurements,
        onHover: setHover,
        onLoading: (s) => {
          if (s.error) setError(s.error);
          if (!s.loading) setBusy(false);
        },
      });
    } catch {
      setError('Your browser could not start WebGL, which the 3D viewer needs.');
      setBusy(false);
      return;
    }
    engineRef.current = engine;
    return () => {
      engine.dispose();
      engineRef.current = null;
    };
  }, []);

  // (Re)load geometry when the files change (e.g. after a re-mesh) ---------------------------
  useEffect(() => {
    const e = engineRef.current;
    if (!e || (!pointCloudUrl && !meshUrl)) return;
    setBusy(true);
    setError(null);
    e.load(pointCloudUrl, meshUrl).then(() => {
      setBusy(false);
      onStats?.(e.stats);
      setLegend(e.depthLegend());
      e.setDisplayMode(mode);
      e.setColorMode(color);
      e.setLayout(layout);
      e.setPointSize(pointSize);
      e.setOpacity(opacity);
      e.setBackground(bg);
      e.setHelpers(helpers);
      e.setAutoRotate(spin);
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pointCloudUrl, meshUrl]);

  const eng = useCallback(() => engineRef.current, []);
  useEffect(() => eng()?.setDisplayMode(mode), [mode, eng]);
  useEffect(() => eng()?.setColorMode(color), [color, eng]);
  useEffect(() => eng()?.setLayout(layout), [layout, eng]);
  useEffect(() => eng()?.setPointSize(pointSize), [pointSize, eng]);
  useEffect(() => eng()?.setOpacity(opacity), [opacity, eng]);
  useEffect(() => eng()?.setBackground(bg), [bg, eng]);
  useEffect(() => eng()?.setHelpers(helpers), [helpers, eng]);
  useEffect(() => eng()?.setAutoRotate(spin), [spin, eng]);
  useEffect(() => eng()?.setMeasureMode(measuring), [measuring, eng]);
  useEffect(() => eng()?.setClip(clip.axis, clip.fraction, clip.flip), [clip, eng]);
  useEffect(() => {
    const e = eng();
    if (!e) return;
    const markers = findings.filter((f) => f.regionCenter3D).map((f) => ({ id: f.id, center: f.regionCenter3D as [number, number, number], label: f.id }));
    e.setMarkers(markers, selectedFindingId);
    const sel = findings.find((f) => f.id === selectedFindingId);
    if (sel?.regionCenter3D) e.focusOn(sel.regionCenter3D);
  }, [findings, selectedFindingId, eng, busy]);

  useEffect(() => {
    const onFs = () => setFull(document.fullscreenElement === wrapRef.current);
    document.addEventListener('fullscreenchange', onFs);
    return () => document.removeEventListener('fullscreenchange', onFs);
  }, []);

  const toggleFull = () => {
    if (document.fullscreenElement) void document.exitFullscreen();
    else void wrapRef.current?.requestFullscreen?.();
  };
  const shot = () => {
    const url = eng()?.screenshot();
    if (!url) return;
    const a = document.createElement('a');
    a.href = url;
    a.download = `${name.replace(/\W+/g, '_') || 'surface'}_view.png`;
    a.click();
  };
  const goView = (v: ViewPreset) => {
    setView(v);
    eng()?.setView(v);
  };

  const gradient = `linear-gradient(90deg, ${[0, 0.25, 0.5, 0.75, 1]
    .map((t) => {
      const [r, g, b] = turbo(t);
      return `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)})`;
    })
    .join(',')})`;

  return (
    <div ref={wrapRef} className="relative h-full min-h-[420px] bg-viewport rounded-xl overflow-hidden text-white select-none">
      <div ref={hostRef} className="absolute inset-0" style={{ cursor: measuring ? 'crosshair' : 'grab' }} />

      {busy && !error && (
        <div className="absolute inset-0 flex items-center justify-center text-sm text-white/70 pointer-events-none">
          <span className="w-4 h-4 mr-2 rounded-full border-2 border-cyan border-t-transparent animate-spin" /> Loading 3D model…
        </div>
      )}
      {error && <div className="absolute inset-0 flex items-center justify-center p-8 text-center text-sm text-white/80">{error}</div>}
      {!pointCloudUrl && !meshUrl && !busy && (
        <div className="absolute inset-0 flex items-center justify-center text-sm text-white/70">No 3D model is available for this result.</div>
      )}

      {layout === 'split' && !minimal && (
        <>
          <div className="absolute inset-y-0 left-1/2 w-px bg-white/25 pointer-events-none" />
          <span className="absolute top-14 left-3 text-[11px] px-2 py-0.5 rounded bg-black/45 pointer-events-none">Point cloud</span>
          <span className="absolute top-14 left-[calc(50%+12px)] text-[11px] px-2 py-0.5 rounded bg-black/45 pointer-events-none">Mesh</span>
        </>
      )}

      {!minimal && (
        <>
          {/* toolbar */}
          <div className="absolute top-3 left-3 right-3 flex flex-wrap items-center gap-2">
            <Seg
              label="Display"
              value={mode}
              onChange={(v) => setMode(v as DisplayMode)}
              options={[
                { id: 'points', label: 'Points', disabled: !hasPoints },
                { id: 'mesh', label: 'Mesh', disabled: !hasMesh },
                { id: 'wire', label: 'Wire', disabled: !hasMesh },
              ]}
            />
            <Seg
              label="Colour"
              value={color}
              onChange={(v) => setColor(v as ColorMode)}
              options={[
                { id: 'rgb', label: 'Photo' },
                { id: 'depth', label: 'Depth' },
                { id: 'normal', label: 'Normals', disabled: !hasMesh, title: 'Surface orientation (mesh only)' },
                { id: 'solid', label: 'Solid' },
              ]}
            />
            <Seg
              label="View"
              value={view}
              onChange={(v) => goView(v as ViewPreset)}
              options={[
                { id: 'front', label: 'Front' },
                { id: 'top', label: 'Top' },
                { id: 'left', label: 'Side' },
                { id: 'iso', label: '3/4' },
              ]}
            />
            <div className="ml-auto flex items-center gap-1.5">
              <IconBtn title="Side-by-side: point cloud and mesh" active={layout === 'split'} disabled={!hasMesh || !hasPoints} onClick={() => setLayout((l) => (l === 'split' ? 'single' : 'split'))}>
                <Columns2 className="w-4 h-4" />
              </IconBtn>
              <IconBtn title="Measure distance (click two points)" active={measuring} onClick={() => setMeasuring((m) => !m)}>
                <Ruler className="w-4 h-4" />
              </IconBtn>
              <IconBtn title="Clip / section view" active={clip.axis !== 'off'} onClick={() => { setPanel(true); setClip((c) => (c.axis === 'off' ? { ...c, axis: 'z', fraction: 0.6 } : c)); }}>
                <Scissors className="w-4 h-4" />
              </IconBtn>
              <IconBtn title="Auto-rotate" active={spin} onClick={() => setSpin((s) => !s)}>
                <RotateCw className="w-4 h-4" />
              </IconBtn>
              <IconBtn title="Display settings" active={panel} onClick={() => setPanel((p) => !p)}>
                <SlidersHorizontal className="w-4 h-4" />
              </IconBtn>
              <IconBtn title="Save screenshot" onClick={shot}>
                <Camera className="w-4 h-4" />
              </IconBtn>
              <IconBtn title={full ? 'Exit full screen' : 'Full screen'} onClick={toggleFull}>
                {full ? <Minimize className="w-4 h-4" /> : <Maximize className="w-4 h-4" />}
              </IconBtn>
            </div>
          </div>

          {/* display settings */}
          {panel && (
            <div className="absolute top-14 right-3 w-64 rounded-xl bg-[#0b1218]/95 backdrop-blur border border-white/10 p-3 space-y-3 text-xs">
              <label className="block">
                <span className="flex justify-between text-white/70"><span>Point size</span><span className="num">{pointSize.toFixed(1)} px</span></span>
                <input type="range" min={1} max={8} step={0.5} value={pointSize} onChange={(e) => setPointSize(+e.target.value)} className="w-full" />
              </label>
              <label className="block">
                <span className="flex justify-between text-white/70"><span>Mesh opacity</span><span className="num">{Math.round(opacity * 100)}%</span></span>
                <input type="range" min={0.1} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(+e.target.value)} className="w-full" />
              </label>
              <div>
                <span className="text-white/70">Section</span>
                <div className="mt-1 flex gap-1">
                  {(['off', 'x', 'y', 'z'] as const).map((a) => (
                    <button key={a} onClick={() => setClip((c) => ({ ...c, axis: a }))} className={`flex-1 py-1 rounded cursor-pointer ${clip.axis === a ? 'bg-cyan text-ink font-semibold' : 'bg-white/8 hover:bg-white/15'}`}>
                      {a === 'off' ? 'Off' : a.toUpperCase()}
                    </button>
                  ))}
                </div>
                {clip.axis !== 'off' && (
                  <>
                    <input type="range" min={0} max={1} step={0.01} value={clip.fraction} onChange={(e) => setClip((c) => ({ ...c, fraction: +e.target.value }))} className="w-full mt-2" aria-label="Section position" />
                    <label className="flex items-center gap-2 text-white/70 mt-1">
                      <input type="checkbox" checked={clip.flip} onChange={(e) => setClip((c) => ({ ...c, flip: e.target.checked }))} /> Keep the other side
                    </label>
                  </>
                )}
              </div>
              <div>
                <span className="text-white/70">Background</span>
                <div className="mt-1 flex gap-1">
                  {(['dark', 'light', 'black'] as const).map((b) => (
                    <button key={b} onClick={() => setBg(b)} className={`flex-1 py-1 rounded capitalize cursor-pointer ${bg === b ? 'bg-cyan text-ink font-semibold' : 'bg-white/8 hover:bg-white/15'}`}>{b}</button>
                  ))}
                </div>
              </div>
              <div className="flex flex-wrap gap-x-4 gap-y-1 text-white/80">
                {(['grid', 'axes', 'bbox'] as const).map((k) => (
                  <label key={k} className="flex items-center gap-1.5 capitalize">
                    <input type="checkbox" checked={helpers[k]} onChange={(e) => setHelpers((h) => ({ ...h, [k]: e.target.checked }))} /> {k === 'bbox' ? 'bounds' : k}
                  </label>
                ))}
              </div>
            </div>
          )}

          {/* measurements */}
          {(measuring || measurements.length > 0) && (
            <div className="absolute bottom-3 left-3 max-w-[18rem] rounded-xl bg-[#0b1218]/92 border border-white/10 p-3 text-xs space-y-1.5">
              <div className="flex items-center justify-between gap-3">
                <span className="font-semibold text-amber">Measure</span>
                {measurements.length > 0 && (
                  <button onClick={() => eng()?.clearMeasurements()} className="inline-flex items-center gap-1 text-white/60 hover:text-white cursor-pointer"><Trash2 className="w-3 h-3" /> Clear</button>
                )}
              </div>
              {measurements.length === 0 && <p className="text-white/65">Click two points on the model. Distances are real millimetres.</p>}
              {measurements.map((m) => (
                <div key={m.id} className="flex items-baseline justify-between gap-3">
                  <span className="text-white/60">#{m.id}</span>
                  <span className="num text-white text-sm">{m.distanceMm.toFixed(1)} mm</span>
                  <span className="num text-white/50">Δ {m.dxyz.map((v) => v.toFixed(0)).join(' · ')}</span>
                </div>
              ))}
            </div>
          )}

          {/* depth legend + cursor coordinates */}
          <div className="absolute bottom-3 right-3 text-right space-y-2 pointer-events-none">
            {color === 'depth' && legend && (
              <div className="rounded-lg bg-[#0b1218]/85 px-3 py-2 text-[11px]">
                <div className="h-2 w-44 rounded" style={{ background: gradient }} />
                <div className="num flex justify-between gap-3 mt-1 text-white/80"><span>{(legend.minMm / 1000).toFixed(2)} m</span><span>distance from camera</span><span>{(legend.maxMm / 1000).toFixed(2)} m</span></div>
              </div>
            )}
            {hover && (
              <div className="num inline-block rounded bg-[#0b1218]/85 px-2 py-1 text-[11px] text-white/80">
                x {hover[0].toFixed(0)} · y {hover[1].toFixed(0)} · depth {(-hover[2]).toFixed(0)} mm
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
};
