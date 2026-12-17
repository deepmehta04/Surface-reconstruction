import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Plus, Trash2 } from 'lucide-react';
import { deleteInspection, fetchInspections } from '../services/api';
import type { Inspection } from '../types/inspection';
import { StatusBadge } from '../components/common/Badge';

const profile: Record<string, string> = { reconstruction: '3D', surface: 'Surface', crack: 'Crack' };

export const HistoryPage: React.FC = () => {
  const [items, setItems] = useState<Inspection[] | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const load = () => fetchInspections().then((d) => setItems([...d].sort((a, b) => b.createdAt.localeCompare(a.createdAt)))).catch((e) => setErr(e.message));
  useEffect(() => { void load(); }, []);

  const remove = async (i: Inspection) => {
    if (!confirm(`Delete "${i.name}" and its files? This cannot be undone.`)) return;
    try { await deleteInspection(i.id); await load(); } catch (e) { setErr(e instanceof Error ? e.message : String(e)); }
  };

  return (
    <div className="space-y-6">
      <div className="flex items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold tracking-tight">Projects</h1>
          <p className="text-muted mt-1 text-sm">Free hosts keep files on temporary disks, so export what you need to keep.</p>
        </div>
        <Link to="/new" className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-ink text-white text-sm font-medium"><Plus className="w-4 h-4" /> New</Link>
      </div>
      {err && <p role="alert" className="text-sm rounded-lg bg-red-soft text-red-strong px-4 py-3">{err}</p>}
      {items === null && !err && <p className="text-sm text-muted">Loading…</p>}
      {items && items.length === 0 && (
        <div className="border border-dashed border-line-strong rounded-xl p-12 text-center">
          <span className="pair-mark" aria-hidden />
          <p className="font-medium mt-3">No reconstructions yet</p>
          <p className="text-sm text-muted mt-1">Upload a stereo pair to build your first model.</p>
        </div>
      )}
      {items && items.length > 0 && (
        <ul className="divide-y divide-line border border-line rounded-xl bg-panel overflow-hidden">
          {items.map((i) => (
            <li key={i.id} className="flex items-center gap-4 px-4 py-3.5 hover:bg-paper/60">
              <Link to={i.status === 'completed' ? `/inspections/${i.id}` : `/inspections/${i.id}/progress`} className="flex-1 min-w-0">
                <p className="font-medium truncate">{i.name}</p>
                <p className="text-xs text-muted num truncate">{i.id} · {new Date(i.createdAt).toLocaleString()}</p>
              </Link>
              <span className="hidden sm:block text-xs text-muted w-16">{i.analysisProfile ? profile[i.analysisProfile] : ''}</span>
              <span className="hidden md:block num text-xs text-muted w-28 text-right">{i.pointCount ? `${i.pointCount.toLocaleString()} pts` : ''}</span>
              <StatusBadge status={i.status} size="sm" />
              {!i.isDemoMode && (
                <button onClick={() => remove(i)} aria-label={`Delete ${i.name}`} className="p-2 text-faint hover:text-red-strong cursor-pointer"><Trash2 className="w-4 h-4" /></button>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
};
