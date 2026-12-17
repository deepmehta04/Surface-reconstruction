import React, { useState } from 'react';
import { Download, Loader2, RefreshCw, AlertTriangle } from 'lucide-react';
import type { Capabilities, Inspection, MeshMethod, MeshParams } from '../../types/inspection';
import type { ModelStats } from '../viewer/ViewerEngine';
import { exportUrl, remeshInspection, resolveArtifactUrl } from '../../services/api';

const Stat: React.FC<{ label: string; value: React.ReactNode; hint?: string }> = ({ label, value, hint }) => (
  <div title={hint}>
    <dt className="text-[11px] text-muted">{label}</dt>
    <dd className="num text-[15px] font-medium">{value}</dd>
  </div>
);

const fmt = (n?: number | null) => (n === undefined || n === null ? '—' : n.toLocaleString());
const mm = (n: number) => (Math.abs(n) >= 1000 ? `${(n / 1000).toFixed(2)} m` : `${n.toFixed(0)} mm`);

/* ------------------------------------------------------------------ Model tab */
const ModelTab: React.FC<{
  insp: Inspection;
  stats: ModelStats | null;
  caps: Capabilities | null;
  onUpdated: (i: Inspection) => void;
}> = ({ insp, stats, caps, onUpdated }) => {
  const mp = insp.meshParams;
  const [method, setMethod] = useState<MeshMethod>(mp?.method ?? 'poisson');
  const [depth, setDepth] = useState(mp?.depth ?? 8);
  const [trim, setTrim] = useState(mp?.density_trim_percent ?? 5);
  const [jump, setJump] = useState(mp?.max_depth_jump ?? 0.03);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const demo = insp.isDemoMode;
  const size = stats?.sizeMm ?? (insp.runMeta?.boundsMm?.size as [number, number, number] | undefined);

  const remesh = async () => {
    setBusy(true);
    setErr(null);
    try {
      const params: Partial<MeshParams> = { method, depth, density_trim_percent: trim, max_depth_jump: jump };
      onUpdated(await remeshInspection(insp.id, params));
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const link = (what: 'mesh' | 'pointcloud', fmtId: string) => {
    if (!demo) return exportUrl(insp.id, what, fmtId);
    return fmtId === 'ply' ? resolveArtifactUrl(what === 'mesh' ? insp.meshUrl : insp.pointCloudUrl) : undefined;
  };

  return (
    <div className="space-y-6">
      <dl className="grid grid-cols-2 gap-x-4 gap-y-3">
        <Stat label="Points" value={fmt(insp.pointCount ?? stats?.points)} />
        <Stat label="Triangles" value={fmt(insp.triangleCount ?? stats?.triangles)} />
        <Stat label="Extent (X × Y)" value={size ? `${mm(size[0])} × ${mm(size[1])}` : '—'} hint="Width and height of the reconstructed area" />
        <Stat label="Relief (depth range)" value={size ? mm(size[2]) : '—'} hint="Difference between nearest and farthest point" />
        <Stat label="Distance to subject" value={insp.runMeta?.depthMm ? mm(insp.runMeta.depthMm.median) : '—'} hint="Median distance from the camera" />
        <Stat label="Mesh" value={insp.meshMethod ?? '—'} />
      </dl>

      {insp.meshStatus && insp.meshStatus !== 'completed' && (
        <p className="text-xs rounded-lg bg-red-soft text-red-strong p-3 flex gap-2"><AlertTriangle className="w-4 h-4 shrink-0" />{insp.meshError || 'Mesh was not built; the point cloud is still available.'}</p>
      )}

      <section>
        <h3 className="text-sm font-semibold">Rebuild the mesh</h3>
        <p className="text-xs text-muted mt-0.5">Reuses the stored depth map; stereo matching is not repeated.</p>
        {demo ? (
          <p className="mt-2 text-xs text-muted">Not available in the read-only sample.</p>
        ) : (
          <div className="mt-3 space-y-3">
            <div className="grid grid-cols-2 gap-1 rounded-lg bg-paper p-1">
              {(caps?.meshMethods ?? [{ id: 'poisson', label: 'Poisson' }, { id: 'grid', label: 'Depth grid' }]).map((m) => (
                <button key={m.id} onClick={() => setMethod(m.id)} className={`py-1.5 rounded-md text-xs font-medium cursor-pointer ${method === m.id ? 'bg-panel shadow-sm' : 'text-muted'}`}>
                  {m.id === 'poisson' ? 'Poisson' : 'Depth grid'}
                </button>
              ))}
            </div>
            {method === 'poisson' ? (
              <>
                <label className="block text-xs">
                  <span className="flex justify-between"><span>Detail (octree depth)</span><span className="num">{depth}</span></span>
                  <input type="range" min={6} max={11} value={depth} onChange={(e) => setDepth(+e.target.value)} className="w-full" />
                  <span className="text-muted">Higher = finer, slower, more memory. 8–9 suits most scenes.</span>
                </label>
                <label className="block text-xs">
                  <span className="flex justify-between"><span>Trim low-density edges</span><span className="num">{trim}%</span></span>
                  <input type="range" min={0} max={25} step={1} value={trim} onChange={(e) => setTrim(+e.target.value)} className="w-full" />
                  <span className="text-muted">Removes surface Poisson invented where nothing was observed.</span>
                </label>
              </>
            ) : (
              <label className="block text-xs">
                <span className="flex justify-between"><span>Break at depth jumps &gt;</span><span className="num">{(jump * 100).toFixed(1)}%</span></span>
                <input type="range" min={0.005} max={0.2} step={0.005} value={jump} onChange={(e) => setJump(+e.target.value)} className="w-full" />
                <span className="text-muted">Lower keeps edges crisp; higher bridges gaps.</span>
              </label>
            )}
            <button onClick={remesh} disabled={busy} className="w-full inline-flex items-center justify-center gap-2 py-2 rounded-lg bg-ink text-white text-sm font-medium disabled:opacity-50 cursor-pointer">
              {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <RefreshCw className="w-4 h-4" />}
              {busy ? 'Building…' : 'Rebuild mesh'}
            </button>
            {err && <p className="text-xs text-red-strong">{err}</p>}
          </div>
        )}
      </section>

      <section>
        <h3 className="text-sm font-semibold">Export</h3>
        <p className="text-xs text-muted mt-0.5">Millimetres, camera at the origin looking down −Z.</p>
        <div className="mt-3 space-y-2">
          {([
            ['mesh', 'Mesh', caps?.exports.mesh ?? ['glb', 'obj', 'stl', 'ply'], Boolean(insp.meshUrl)],
            ['pointcloud', 'Point cloud', caps?.exports.pointcloud ?? ['ply', 'xyz'], Boolean(insp.pointCloudUrl)],
          ] as const).map(([what, label, formats, ok]) => (
            <div key={what} className="flex items-center gap-2 flex-wrap">
              <span className="text-xs text-muted w-20">{label}</span>
              {formats.map((f) => {
                const href = ok ? link(what, f) : undefined;
                return href ? (
                  <a key={f} href={href} download className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md border border-line text-xs font-medium hover:bg-paper">
                    <Download className="w-3 h-3" />.{f}
                  </a>
                ) : (
                  <span key={f} className="px-2.5 py-1 rounded-md border border-line text-xs text-faint">.{f}</span>
                );
              })}
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};

/* ------------------------------------------------------------------ Analysis tab */
const typeStyle: Record<string, string> = {
  potential_crack: 'bg-red-soft text-red-strong',
  surface_irregularity: 'bg-amber-soft text-[#7a5a00]',
  minor_anomaly: 'bg-paper text-muted',
};
const typeLabel: Record<string, string> = {
  potential_crack: 'Potential crack',
  surface_irregularity: 'Surface irregularity',
  minor_anomaly: 'Minor anomaly',
};

const AnalysisTab: React.FC<{ insp: Inspection; selected: string | null; onSelect: (id: string) => void }> = ({ insp, selected, onSelect }) => {
  const d = insp.deviationSummary;
  if (insp.analysisProfile === 'reconstruction') {
    return (
      <div className="text-sm text-muted space-y-2">
        <p>This run was a plain 3D reconstruction, so no analysis was performed.</p>
        <p>To measure bumps and dents against a reference plane, start a new reconstruction with <span className="text-ink font-medium">Surface deviation</span> (walls, floors, panels) or <span className="text-ink font-medium">Crack detection</span>.</p>
      </div>
    );
  }
  return (
    <div className="space-y-5">
      {d && (
        <dl className="grid grid-cols-2 gap-x-4 gap-y-3">
          <Stat label="Flatness (RMS)" value={d.rmseMm !== undefined ? `${d.rmseMm.toFixed(2)} mm` : '—'} hint="Spread of the surface around the fitted plane" />
          <Stat label="Detection threshold" value={d.thresholdMm !== undefined ? `${d.thresholdMm.toFixed(1)} mm` : '—'} hint="Deviations below this are treated as noise" />
          <Stat label="Deepest depression" value={d.maxDepressionMm !== undefined ? `${d.maxDepressionMm.toFixed(1)} mm` : '—'} />
          <Stat label="Highest bulge" value={d.maxBulgeMm !== undefined ? `${Math.abs(d.maxBulgeMm).toFixed(1)} mm` : '—'} />
          <Stat label="Plane inliers" value={d.inlierFraction !== undefined ? `${(d.inlierFraction * 100).toFixed(0)}%` : '—'} hint="Share of the surface that lies on the fitted plane" />
          <Stat label="Regions" value={d.regionCount ?? '—'} />
        </dl>
      )}
      {insp.analysisProfile === 'crack' && insp.classifierStatus !== 'completed' && (
        <p className="text-xs rounded-lg bg-amber-soft text-[#7a5a00] p-3">
          The crack classifier did not run ({insp.classifierError || insp.classifierStatus || 'unavailable'}). Only geometric findings are shown.
        </p>
      )}
      <div>
        <h3 className="text-sm font-semibold">Findings ({insp.findings.length})</h3>
        {insp.findings.length === 0 ? (
          <p className="text-sm text-muted mt-2">Nothing exceeded the detection threshold. That is a measured result, not a guarantee of soundness.</p>
        ) : (
          <ul className="mt-2 space-y-2">
            {insp.findings.map((f) => (
              <li key={f.id}>
                <button onClick={() => onSelect(f.id)} className={`w-full text-left rounded-lg border p-3 cursor-pointer transition-colors ${selected === f.id ? 'border-cyan bg-cyan-soft' : 'border-line hover:bg-paper'}`}>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-medium">{f.id}</span>
                    <span className={`text-[11px] px-2 py-0.5 rounded ${typeStyle[f.type]}`}>{typeLabel[f.type]}</span>
                  </div>
                  <p className="text-xs text-muted mt-1">{f.description}</p>
                  <p className="num text-xs mt-1.5 flex gap-4">
                    {f.geometricDeviationMm !== null && <span>{f.geometricDeviationMm} mm</span>}
                    {f.confidence !== null && <span>p = {f.confidence.toFixed(2)}</span>}
                  </p>
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
      <p className="text-[11px] text-muted">Findings indicate where to look. They do not certify structural condition.</p>
    </div>
  );
};

/* ------------------------------------------------------------------ Run tab */
const RunTab: React.FC<{ insp: Inspection }> = ({ insp }) => {
  const m = insp.runMeta;
  const c = insp.calibration;
  return (
    <div className="space-y-5 text-sm">
      <dl className="grid grid-cols-2 gap-x-4 gap-y-3">
        <Stat label="Stereo matcher" value={insp.matcher === 'raft' ? 'RAFT-Stereo' : 'OpenCV SGBM'} />
        <Stat label="Total time" value={insp.processingDurationSec !== undefined ? `${insp.processingDurationSec.toFixed(1)} s` : '—'} />
        <Stat label="Baseline" value={c.baselineDistanceMm ? `${c.baselineDistanceMm.toFixed(1)} mm` : '—'} />
        <Stat label="Focal length" value={c.focalLengthPx ? `${c.focalLengthPx.toFixed(0)} px` : '—'} />
        <Stat label="Disparity offset" value={c.doffsPx ? `${c.doffsPx.toFixed(1)} px` : '0'} hint="Middlebury 'doffs'" />
        <Stat label="Working size" value={m?.workingSizePx ? `${m.workingSizePx[0]} × ${m.workingSizePx[1]}` : '—'} hint={m?.imageScale && m.imageScale < 1 ? `Scaled to ${(m.imageScale * 100).toFixed(0)}% of the original to bound memory` : undefined} />
      </dl>
      {c.notes && <p className="text-xs text-muted">{c.notes}</p>}
      <div>
        <h3 className="font-semibold mb-2">Stages</h3>
        <ul className="space-y-1.5">
          {insp.steps.map((s) => (
            <li key={s.id} className="flex items-center justify-between gap-3 text-xs">
              <span className={s.status === 'skipped' ? 'text-faint' : ''}>{s.label}</span>
              <span className="num text-muted text-right">
                {s.status === 'skipped' ? 'not requested' : s.durationSec != null ? `${s.durationSec.toFixed(2)} s` : s.status}
                {s.worker ? ` · ${s.worker}` : ''}
              </span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
};

/* ------------------------------------------------------------------ container */
export type InspectorTab = 'model' | 'analysis' | 'run';

export const Inspector: React.FC<{
  insp: Inspection;
  stats: ModelStats | null;
  caps: Capabilities | null;
  tab: InspectorTab;
  setTab: (t: InspectorTab) => void;
  selected: string | null;
  onSelect: (id: string) => void;
  onUpdated: (i: Inspection) => void;
}> = ({ insp, stats, caps, tab, setTab, selected, onSelect, onUpdated }) => {
  const tabs: { id: InspectorTab; label: string }[] = [
    { id: 'model', label: 'Model' },
    { id: 'analysis', label: insp.findings.length ? `Analysis (${insp.findings.length})` : 'Analysis' },
    { id: 'run', label: 'Run' },
  ];
  return (
    <aside className="bg-panel border border-line rounded-xl flex flex-col min-h-0 h-full">
      <div role="tablist" className="flex border-b border-line px-2 pt-2 gap-1">
        {tabs.map((t) => (
          <button
            key={t.id}
            role="tab"
            aria-selected={tab === t.id}
            onClick={() => setTab(t.id)}
            className={`px-3 py-2 text-sm font-medium rounded-t-md cursor-pointer border-b-2 -mb-px ${tab === t.id ? 'border-cyan text-ink' : 'border-transparent text-muted hover:text-ink'}`}
          >
            {t.label}
          </button>
        ))}
      </div>
      <div className="p-4 overflow-y-auto min-h-0 flex-1">
        {tab === 'model' && <ModelTab insp={insp} stats={stats} caps={caps} onUpdated={onUpdated} />}
        {tab === 'analysis' && <AnalysisTab insp={insp} selected={selected} onSelect={onSelect} />}
        {tab === 'run' && <RunTab insp={insp} />}
      </div>
    </aside>
  );
};
