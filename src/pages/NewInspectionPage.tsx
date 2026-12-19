import React, { useEffect, useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { AlertTriangle, ExternalLink, FileJson, ImagePlus, Loader2, Sparkles } from 'lucide-react';
import { createInspection, fetchCapabilities, getExecutionMode, isBackendConfigured } from '../services/api';
import type { AnalysisProfile, Capabilities, MatcherId, MeshMethod } from '../types/inspection';

/* ------------------------------------------------------------------ calibration preview */
interface CalPreview { ok: boolean; summary: string; warning?: string }

/** Quick, forgiving client-side read so mistakes show up BEFORE upload. The server is authoritative. */
function previewCalibration(text: string): CalPreview {
  if (text.replace(/\s/g, '').includes('cam0=')) {
    const get = (k: string) => text.match(new RegExp(`^${k}\\s*=\\s*([\\d.eE+-]+)`, 'm'))?.[1];
    return { ok: true, summary: `Middlebury calib.txt · baseline ${get('baseline') ?? '?'} mm · doffs ${get('doffs') ?? '0'} px` };
  }
  let j: any;
  try {
    j = JSON.parse(text);
  } catch {
    return { ok: false, summary: 'This file is not valid JSON.' };
  }
  const unit = j.units as string | undefined;
  if (j.K_left && (j.baseline !== undefined || j.R_left_to_right)) {
    const b = j.baseline ?? (j.T_left_to_right ? Math.abs(j.T_left_to_right[0]) : undefined);
    const warn = !unit && typeof b === 'number' && b < 2 ? 'Baseline looks like metres but no "units" is given; the server will reject it.' : undefined;
    return { ok: !warn, summary: `K-matrix ${j.R_left_to_right ? 'raw rig' : 'rectified'} · baseline ${b ?? '?'} ${unit ?? 'mm'} · f ${j.K_left[0][0]} px${j.doffs ? ` · doffs ${j.doffs}` : ''}`, warning: warn };
  }
  const b = j.baseline_distance_mm ?? j.baseline_mm ?? j.baseline;
  const f = j.focal_length_px ?? j.focal_length ?? j.fx;
  if (b !== undefined && f !== undefined) return { ok: true, summary: `Rectified · baseline ${b} ${unit ?? 'mm'} · f ${f} px` };
  if (j.K1 && j.K2) return { ok: true, summary: 'Full stereo rig (K1, K2, D, R, T)' };
  return { ok: false, summary: 'No baseline/focal length or K matrices found.' };
}

/** Object URL for a File, revoked when the file changes or the page unmounts. */
function useObjectUrl(file: File | null): string | null {
  const [url, setUrl] = useState<string | null>(null);
  useEffect(() => {
    if (!file) return setUrl(null);
    const u = URL.createObjectURL(file);
    setUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [file]);
  return url;
}

/* ------------------------------------------------------------------ pieces */
const Drop: React.FC<{
  label: string; tone: 'red' | 'cyan'; file: File | null; preview?: string | null; accept: string; onFile: (f: File | null) => void;
}> = ({ label, tone, file, preview, accept, onFile }) => {
  const ref = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const ring = tone === 'red' ? 'border-red/60 bg-red-soft/40' : 'border-cyan/60 bg-cyan-soft/50';
  return (
    <div
      onClick={() => ref.current?.click()}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); onFile(e.dataTransfer.files[0] ?? null); }}
      onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && ref.current?.click()}
      role="button" tabIndex={0}
      aria-label={`${label}: choose or drop a file`}
      className={`relative rounded-xl border-2 border-dashed cursor-pointer aspect-[4/3] overflow-hidden flex items-center justify-center text-center transition-colors ${file ? ring : over ? 'border-ink bg-panel' : 'border-line-strong bg-panel hover:border-ink/50'}`}
    >
      <input ref={ref} type="file" accept={accept} className="hidden" onChange={(e) => onFile(e.target.files?.[0] ?? null)} />
      {preview ? <img src={preview} alt={label} className="absolute inset-0 w-full h-full object-cover" /> : (
        <div className="p-4 text-muted">
          <ImagePlus className="w-6 h-6 mx-auto mb-2" />
          <p className="text-sm font-medium text-ink">{label}</p>
          <p className="text-xs">Drop or click · PNG / JPG</p>
        </div>
      )}
      {file && <span className="absolute bottom-0 inset-x-0 text-[11px] px-2 py-1 bg-ink/75 text-white truncate">{label} · {file.name}</span>}
    </div>
  );
};

const Choice: React.FC<{ selected: boolean; disabled?: boolean; onClick: () => void; title: string; text: string; note?: string | null; info?: boolean }> = ({ selected, disabled, onClick, title, text, note, info }) => (
  <button
    type="button" disabled={disabled} onClick={onClick} aria-pressed={selected}
    className={`text-left rounded-xl border p-3.5 transition-colors cursor-pointer disabled:cursor-not-allowed disabled:opacity-55 ${selected ? 'border-cyan bg-cyan-soft ring-1 ring-cyan' : 'border-line bg-panel hover:border-ink/40'}`}
  >
    <span className="block text-sm font-semibold">{title}</span>
    <span className="block text-xs text-muted mt-0.5">{text}</span>
    {note && <span className={`block text-[11px] mt-1.5 ${info ? 'text-muted' : 'text-red-strong'}`}>{note}</span>}
  </button>
);

const QUALITY = [
  { id: 960, label: 'Fast', hint: '960 px' },
  { id: 1280, label: 'Balanced', hint: '1280 px' },
  { id: 1920, label: 'Detailed', hint: '1920 px' },
  { id: 0, label: 'Original', hint: 'full size' },
];

const SOURCES = [
  { name: 'Middlebury Stereo 2014', url: 'https://vision.middlebury.edu/stereo/data/scenes2014/', note: 'Rectified, metric, calib.txt (accepted as-is)' },
  { name: 'ETH3D low-res stereo', url: 'https://www.eth3d.net/datasets#low-res-two-view-training-data', note: 'Indoor/outdoor, ground-truth depth' },
  { name: 'KITTI Stereo 2015', url: 'https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo', note: 'Driving scenes, ~0.54 m baseline' },
];

/* ------------------------------------------------------------------ page */
export const NewInspectionPage: React.FC = () => {
  const nav = useNavigate();
  const live = getExecutionMode() === 'backend';
  const [caps, setCaps] = useState<Capabilities | null>(null);
  const [capsErr, setCapsErr] = useState<string | null>(null);

  const [name, setName] = useState('');
  const [subject, setSubject] = useState('');
  const [left, setLeft] = useState<File | null>(null);
  const [right, setRight] = useState<File | null>(null);
  const [cal, setCal] = useState<File | null>(null);
  const [calInfo, setCalInfo] = useState<CalPreview | null>(null);
  const [profile, setProfile] = useState<AnalysisProfile>('reconstruction');
  const [matcher, setMatcher] = useState<MatcherId>('sgbm');
  const [side, setSide] = useState(1280);
  const [method, setMethod] = useState<MeshMethod>('poisson');
  const [depth, setDepth] = useState(8);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (!live || !isBackendConfigured()) return;
    fetchCapabilities().then(setCaps).catch((e) => setCapsErr(e.message));
  }, [live]);

  const leftUrl = useObjectUrl(left);
  const rightUrl = useObjectUrl(right);

  useEffect(() => {
    if (!cal) return setCalInfo(null);
    cal.text().then((t) => setCalInfo(previewCalibration(t)));
  }, [cal]);

  const useSample = async () => {
    setErr(null);
    try {
      const get = async (p: string, n: string, t: string) => new File([await (await fetch(p)).blob()], n, { type: t });
      setLeft(await get('/samples/stereo_left.png', 'stereo_left.png', 'image/png'));
      setRight(await get('/samples/stereo_right.png', 'stereo_right.png', 'image/png'));
      setCal(await get('/samples/camera_calibration_sample.json', 'camera_calibration_sample.json', 'application/json'));
      if (!name) setName('Sample: concrete wall');
    } catch {
      setErr('Could not load the bundled sample.');
    }
  };

  const raftOk = caps ? caps.matchers.raft?.available : false;
  const canRun = live && left && right && !busy && (!calInfo || calInfo.ok);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setErr(null);
    try {
      const i = await createInspection({
        name, subject, leftImageFile: left, rightImageFile: right, calibrationFile: cal,
        options: {
          matcher, profile, max_image_side: side || null, max_disparity: null,
          mesh: { method, depth, density_trim_percent: 5 },
        },
      });
      nav(`/inspections/${i.id}/progress`);
    } catch (e2) {
      setErr(e2 instanceof Error ? e2.message : String(e2));
      setBusy(false);
    }
  };

  return (
    <form onSubmit={submit} className="space-y-8">
      <header className="max-w-2xl">
        <h1 className="text-3xl font-bold tracking-tight">New reconstruction</h1>
        <p className="text-muted mt-2">Give it a calibrated, left/right pair of photographs. You get a metric point cloud and mesh back, in millimetres.</p>
      </header>

      {!live && (
        <div className="rounded-xl border border-amber/50 bg-amber-soft p-4 text-sm flex gap-3">
          <AlertTriangle className="w-5 h-5 text-amber shrink-0" />
          <p>You are viewing the read-only sample. Switch to <b>Live backend</b> in the top-right settings and enter your server URL to reconstruct your own images. <Link to="/inspections/DEMO-SAMPLE" className="text-cyan-strong font-medium underline">Open the sample result</Link></p>
        </div>
      )}
      {live && capsErr && (
        <div className="rounded-xl border border-red/40 bg-red-soft p-4 text-sm flex gap-3">
          <AlertTriangle className="w-5 h-5 text-red-strong shrink-0" />
          <p>Cannot reach the server ({capsErr}). Free hosts sleep when idle; open the connection settings, press <b>Test</b> and wait up to a minute.</p>
        </div>
      )}

      <div className="grid lg:grid-cols-[1.1fr_1fr] gap-8">
        {/* inputs */}
        <section className="space-y-5">
          <div className="flex items-center justify-between">
            <h2 className="font-semibold">1 · Images and calibration</h2>
            <button type="button" onClick={useSample} className="inline-flex items-center gap-1.5 text-sm font-medium text-cyan-strong hover:underline cursor-pointer"><Sparkles className="w-4 h-4" /> Use bundled sample</button>
          </div>
          <div className="grid grid-cols-2 gap-4">
            <Drop label="Left image" tone="red" file={left} preview={leftUrl} accept="image/*" onFile={setLeft} />
            <Drop label="Right image" tone="cyan" file={right} preview={rightUrl} accept="image/*" onFile={setRight} />
          </div>
          <div className="rounded-xl border border-line bg-panel p-4">
            <div className="flex items-center justify-between gap-3">
              <div className="min-w-0">
                <p className="text-sm font-medium flex items-center gap-2"><FileJson className="w-4 h-4 text-muted" /> Calibration file</p>
                <p className="text-xs text-muted mt-0.5">JSON (our format or K-matrix with units) or Middlebury <span className="num">calib.txt</span>.</p>
              </div>
              <label className="shrink-0 px-3 py-1.5 rounded-lg border border-line text-xs font-medium cursor-pointer hover:bg-paper">
                {cal ? 'Replace' : 'Choose file'}
                <input type="file" accept=".json,.txt,application/json,text/plain" className="hidden" onChange={(e) => setCal(e.target.files?.[0] ?? null)} />
              </label>
            </div>
            {calInfo && (
              <p className={`mt-3 text-xs rounded-lg px-3 py-2 ${calInfo.ok ? 'bg-cyan-soft text-cyan-strong' : 'bg-red-soft text-red-strong'}`}>
                <span className="num">{cal?.name}</span> — {calInfo.summary}{calInfo.warning && <><br />{calInfo.warning}</>}
              </p>
            )}
            {!cal && <p className="mt-3 text-xs text-muted">Without calibration the server cannot scale the model in millimetres and will reject the job.</p>}
          </div>
          <details className="rounded-xl border border-line bg-panel p-4 text-sm">
            <summary className="cursor-pointer font-medium">Where can I get test stereo pairs?</summary>
            <ul className="mt-3 space-y-2">
              {SOURCES.map((s) => (
                <li key={s.url}>
                  <a href={s.url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-cyan-strong font-medium hover:underline">{s.name} <ExternalLink className="w-3 h-3" /></a>
                  <span className="block text-xs text-muted">{s.note}</span>
                </li>
              ))}
            </ul>
            <p className="text-xs text-muted mt-3">Converters and a full guide are in <span className="num">docs/TEST_DATA.md</span>.</p>
          </details>
        </section>

        {/* settings */}
        <section className="space-y-6">
          <h2 className="font-semibold">2 · What should it do?</h2>
          <div className="grid gap-3">
            {(caps?.analysisProfiles ?? [
              { id: 'reconstruction', label: '3D reconstruction', description: 'Disparity, point cloud and mesh for any subject.', available: true },
              { id: 'surface', label: 'Surface deviation', description: 'Measures bumps and dents against a fitted plane.', available: true },
              { id: 'crack', label: 'Crack detection', description: 'Deviation plus a neural crack classifier.', available: true },
            ] as Capabilities['analysisProfiles']).map((p) => (
              <Choice key={p.id} selected={profile === p.id} disabled={!p.available} onClick={() => setProfile(p.id)} title={p.label} text={p.description} note={p.note} />
            ))}
          </div>

          <div>
            <h3 className="text-sm font-semibold mb-2">Stereo matcher</h3>
            <div className="grid sm:grid-cols-2 gap-3">
              <Choice selected={matcher === 'sgbm'} onClick={() => setMatcher('sgbm')} title="OpenCV SGBM" text="Fast, CPU, works everywhere." />
              <Choice selected={matcher === 'raft'} disabled={Boolean(caps) && !raftOk} onClick={() => setMatcher('raft')} title="RAFT-Stereo" text="Deep learning; better on fine detail." info={Boolean(caps?.matchers.raft?.remote)} note={
                  caps && !raftOk
                    ? caps.matchers.raft?.unavailableReason
                    : caps?.matchers.raft?.remote
                      ? `Runs on a GPU worker.${caps.queues && caps.queues.gpu === 0 ? ' None answered just now: the job waits until one is online and free.' : ''}`
                      : null
                } />
            </div>
          </div>

          <div>
            <h3 className="text-sm font-semibold mb-2">Working resolution</h3>
            <div className="grid grid-cols-4 gap-2" role="group" aria-label="Working resolution">
              {QUALITY.map((q) => (
                <button type="button" key={q.id} onClick={() => setSide(q.id)} aria-pressed={side === q.id} className={`rounded-lg border py-2 text-center cursor-pointer ${side === q.id ? 'border-cyan bg-cyan-soft ring-1 ring-cyan' : 'border-line bg-panel hover:border-ink/40'}`}>
                  <span className="block text-sm font-medium">{q.label}</span>
                  <span className="block text-[11px] text-muted">{q.hint}</span>
                </button>
              ))}
            </div>
            <p className="text-xs text-muted mt-2">Larger photos are shrunk to this longest side before matching (memory grows quickly with size). Real-world scale is preserved.</p>
          </div>

          <div>
            <h3 className="text-sm font-semibold mb-2">Mesh</h3>
            <div className="grid sm:grid-cols-2 gap-3">
              <Choice selected={method === 'poisson'} onClick={() => setMethod('poisson')} title="Poisson" text="Smooth, closed surface. Hides noise." />
              <Choice selected={method === 'grid'} onClick={() => setMethod('grid')} title="Depth grid" text="Fast; keeps sharp edges and gaps." />
            </div>
            {method === 'poisson' && (
              <label className="block text-xs mt-3">
                <span className="flex justify-between"><span>Detail (octree depth)</span><span className="num">{depth}</span></span>
                <input type="range" min={6} max={11} value={depth} onChange={(e) => setDepth(+e.target.value)} className="w-full" />
              </label>
            )}
            <p className="text-xs text-muted mt-2">You can rebuild the mesh later without repeating stereo matching.</p>
          </div>
        </section>
      </div>

      <div className="border-t border-line pt-6 grid sm:grid-cols-[1fr_1fr_auto] gap-4 items-end">
        <label className="text-sm">Project name<input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Library wall, north face" className="mt-1 w-full rounded-lg border border-line px-3 py-2 bg-panel" /></label>
        <label className="text-sm">Subject (optional)<input value={subject} onChange={(e) => setSubject(e.target.value)} placeholder="wall, statue, terrain…" className="mt-1 w-full rounded-lg border border-line px-3 py-2 bg-panel" /></label>
        <button type="submit" disabled={!canRun} className="inline-flex items-center justify-center gap-2 px-6 py-2.5 rounded-lg bg-ink text-white font-semibold disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer hover:bg-black">
          {busy && <Loader2 className="w-4 h-4 animate-spin" />} {busy ? 'Uploading…' : 'Reconstruct'}
        </button>
      </div>
      {err && <p role="alert" className="text-sm text-red-strong bg-red-soft rounded-lg px-4 py-3">{err}</p>}
    </form>
  );
};
