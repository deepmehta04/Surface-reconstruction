import React, { useCallback, useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { ArrowLeft, Box, Image as ImageIcon } from 'lucide-react';
import { fetchCapabilities, fetchInspectionById, getExecutionMode } from '../services/api';
import type { Capabilities, Inspection } from '../types/inspection';
import { ViewerPanel } from '../components/viewer/ViewerPanel';
import type { ModelStats } from '../components/viewer/ViewerEngine';
import { Inspector, type InspectorTab } from '../components/workspace/Inspector';
import { ImagesPanel } from '../components/workspace/ImagesPanel';
import { StatusBadge } from '../components/common/Badge';

const profileLabel: Record<string, string> = { reconstruction: '3D reconstruction', surface: 'Surface deviation', crack: 'Crack detection' };

export const InspectionDetailPage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const [insp, setInsp] = useState<Inspection | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [stats, setStats] = useState<ModelStats | null>(null);
  const [caps, setCaps] = useState<Capabilities | null>(null);
  const [tab, setTab] = useState<InspectorTab>('model');
  const [view, setView] = useState<'3d' | 'images'>('3d');
  const [selected, setSelected] = useState<string | null>(null);

  useEffect(() => {
    if (!id) return;
    setLoading(true);
    fetchInspectionById(id)
      .then((d) => {
        setInsp(d);
        if (d?.findings.length) setTab('analysis');
      })
      .catch((e) => setError(e.message || 'Failed to load this reconstruction.'))
      .finally(() => setLoading(false));
  }, [id]);

  useEffect(() => {
    if (getExecutionMode() === 'backend') fetchCapabilities().then(setCaps).catch(() => setCaps(null));
  }, []);

  const select = useCallback((fid: string) => {
    setSelected(fid);
    setView('3d');
  }, []);

  if (loading) return <p className="py-24 text-center text-sm text-muted">Loading reconstruction…</p>;
  if (error || !insp) {
    return (
      <div className="max-w-md mx-auto py-20 text-center space-y-3">
        <Box className="w-8 h-8 mx-auto text-faint" />
        <p className="font-semibold">{error ? 'Could not load this reconstruction' : 'Reconstruction not found'}</p>
        <p className="text-sm text-muted">{error ?? 'It may have been deleted, or the server restarted (free hosts clear their disk).'}</p>
        <Link to="/inspections" className="text-sm text-cyan-strong font-medium">Back to projects</Link>
      </div>
    );
  }
  if (insp.status !== 'completed') {
    return (
      <div className="max-w-md mx-auto py-20 text-center space-y-3">
        <StatusBadge status={insp.status} />
        <p className="text-sm text-muted">{insp.status === 'failed' ? insp.failureMessage : 'This reconstruction is still running.'}</p>
        <Link to={`/inspections/${insp.id}/progress`} className="text-sm text-cyan-strong font-medium">View progress</Link>
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3 px-1">
        <div className="min-w-0">
          <Link to="/inspections" className="inline-flex items-center gap-1 text-xs text-muted hover:text-ink"><ArrowLeft className="w-3 h-3" /> Projects</Link>
          <h1 className="text-xl font-bold tracking-tight truncate">{insp.name}</h1>
          <p className="text-xs text-muted flex flex-wrap items-center gap-x-3 gap-y-1 mt-0.5">
            <span className="num">{insp.id}</span>
            {insp.analysisProfile && <span>{profileLabel[insp.analysisProfile]}</span>}
            {insp.isDemoMode && <span className="px-1.5 py-0.5 rounded bg-amber-soft text-[#7a5a00]">Pre-computed sample</span>}
          </p>
        </div>
        <div role="tablist" aria-label="Workspace view" className="inline-flex rounded-lg bg-panel border border-line p-1">
          {([['3d', 'Model', Box], ['images', 'Images', ImageIcon]] as const).map(([v, label, Icon]) => (
            <button key={v} role="tab" aria-selected={view === v} onClick={() => setView(v)} className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-md text-sm font-medium cursor-pointer ${view === v ? 'bg-ink text-white' : 'text-muted hover:text-ink'}`}>
              <Icon className="w-4 h-4" /> {label}
            </button>
          ))}
        </div>
      </div>

      <div className="grid gap-3 lg:grid-cols-[minmax(0,1fr)_22rem] lg:h-[calc(100vh-9.5rem)] lg:min-h-[560px]">
        <div className="h-[70vh] lg:h-auto min-h-0">
          {view === '3d' ? (
            <ViewerPanel
              name={insp.name}
              pointCloudUrl={insp.pointCloudUrl}
              meshUrl={insp.meshStatus === 'completed' || insp.meshUrl ? insp.meshUrl : undefined}
              findings={insp.findings}
              selectedFindingId={selected}
              onStats={setStats}
            />
          ) : (
            <ImagesPanel insp={insp} selected={selected} onSelect={select} />
          )}
        </div>
        <div className="min-h-0 lg:h-auto">
          <Inspector insp={insp} stats={stats} caps={caps} tab={tab} setTab={setTab} selected={selected} onSelect={select} onUpdated={setInsp} />
        </div>
      </div>
    </div>
  );
};
