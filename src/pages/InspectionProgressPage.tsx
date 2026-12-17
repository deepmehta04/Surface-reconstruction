import React, { useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { AlertTriangle, Check, Circle, Loader2, Minus } from 'lucide-react';
import { pollInspectionStatus } from '../services/api';
import type { Inspection, PipelineStep } from '../types/inspection';

const Icon: React.FC<{ s: PipelineStep['status'] }> = ({ s }) => {
  if (s === 'completed') return <Check className="w-4 h-4 text-cyan-strong" />;
  if (s === 'active') return <Loader2 className="w-4 h-4 text-cyan animate-spin" />;
  if (s === 'failed') return <AlertTriangle className="w-4 h-4 text-red-strong" />;
  if (s === 'skipped') return <Minus className="w-4 h-4 text-faint" />;
  return <Circle className="w-3.5 h-3.5 text-line-strong" />;
};

export const InspectionProgressPage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const nav = useNavigate();
  const [insp, setInsp] = useState<Inspection | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (!id) return;
    return pollInspectionStatus(
      id,
      (i) => {
        setInsp(i);
        setErr(null);
        if (i.status === 'completed') setTimeout(() => nav(`/inspections/${i.id}`, { replace: true }), 700);
      },
      (e) => setErr(e.message),
    );
  }, [id, nav]);

  const failed = insp?.status === 'failed';
  return (
    <div className="max-w-xl mx-auto py-6">
      <p className="num text-xs text-muted">{id}</p>
      <h1 className="text-2xl font-bold tracking-tight mt-1">{insp?.name ?? 'Reconstructing…'}</h1>
      <p className="text-sm text-muted mt-1">
        {failed ? 'The reconstruction stopped.' : insp?.status === 'completed' ? 'Done. Opening the workspace…' : 'Working. You can leave this page; the job keeps running on the server.'}
      </p>

      <ol className="mt-8 divide-y divide-line border border-line rounded-xl bg-panel">
        {(insp?.steps ?? []).map((s) => (
          <li key={s.id} className="flex items-start gap-3 px-4 py-3.5">
            <span className="mt-0.5 w-5 flex justify-center"><Icon s={s.status} /></span>
            <div className="flex-1 min-w-0">
              <p className={`text-sm font-medium ${s.status === 'waiting' || s.status === 'skipped' ? 'text-faint' : ''}`}>{s.label}</p>
              <p className="text-xs text-muted">{s.status === 'skipped' ? 'Not requested for this analysis profile.' : s.description}</p>
            </div>
            <span className="num text-xs text-muted text-right shrink-0">
              {s.durationSec != null && s.status === 'completed' ? `${s.durationSec.toFixed(1)} s` : ''}
              {s.worker ? <span className="block">{s.worker}</span> : null}
            </span>
          </li>
        ))}
      </ol>

      {failed && (
        <div role="alert" className="mt-5 rounded-xl bg-red-soft text-red-strong p-4 text-sm">
          <p className="font-semibold">Why it failed</p>
          <p className="mt-1">{insp?.failureMessage || 'No detail was reported.'}</p>
          <Link to="/new" className="inline-block mt-3 font-medium underline">Adjust and try again</Link>
        </div>
      )}
      {err && !failed && <p className="mt-4 text-xs text-muted">Connection hiccup ({err}); retrying…</p>}
    </div>
  );
};
