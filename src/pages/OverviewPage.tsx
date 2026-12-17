import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight } from 'lucide-react';
import { ViewerPanel } from '../components/viewer/ViewerPanel';
import { fetchCapabilities, getExecutionMode } from '../services/api';
import type { Capabilities } from '../types/inspection';

const stages = [
  ['Rectify', 'Calibration aligns both photos so matching points share a row.'],
  ['Match', 'Every pixel gets a disparity: how far it shifted between the eyes.'],
  ['Triangulate', 'Disparity + baseline + focal length give depth in millimetres.'],
  ['Mesh', 'Points become a surface: smooth Poisson or an edge-keeping depth grid.'],
];

export const OverviewPage: React.FC = () => {
  const [caps, setCaps] = useState<Capabilities | null>(null);
  useEffect(() => {
    if (getExecutionMode() === 'backend') fetchCapabilities().then(setCaps).catch(() => setCaps(null));
  }, []);

  return (
    <div className="space-y-16">
      <section className="grid lg:grid-cols-[1fr_1.15fr] gap-8 items-center">
        <div>
          <h1 className="text-4xl sm:text-5xl font-bold tracking-tight leading-[1.08]">Two photographs in. A measured 3D model out.</h1>
          <p className="mt-5 text-lg text-muted max-w-lg">
            Surface turns a calibrated stereo pair into a metric point cloud and mesh of walls, objects or scenes, then lets you rotate, section, measure and export the result.
          </p>
          <div className="mt-7 flex flex-wrap gap-3">
            <Link to="/new" className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-ink text-white font-semibold hover:bg-black">Start a reconstruction <ArrowRight className="w-4 h-4" /></Link>
            <Link to="/inspections/DEMO-SAMPLE" className="inline-flex items-center px-5 py-2.5 rounded-lg border border-line-strong font-medium hover:bg-panel">Explore a real result</Link>
          </div>
          <p className="mt-4 text-xs text-muted">The model on the right is a real output of this pipeline (synthetic concrete wall, 120.5 mm baseline). Drag to orbit.</p>
        </div>
        <div className="h-[380px] lg:h-[440px]">
          <ViewerPanel name="hero" meshUrl="/samples/demo/mesh.ply" autoRotateInitially minimal />
        </div>
      </section>

      <section>
        <h2 className="text-xl font-bold tracking-tight">What happens to your pair</h2>
        <div className="mt-5 grid sm:grid-cols-2 lg:grid-cols-4 gap-px bg-line border border-line rounded-xl overflow-hidden">
          {stages.map(([t, d], i) => (
            <div key={t} className="bg-panel p-5">
              <p className="text-xs text-faint num">Stage {i + 1}</p>
              <p className="font-semibold mt-1">{t}</p>
              <p className="text-sm text-muted mt-1.5">{d}</p>
            </div>
          ))}
        </div>
        <p className="mt-3 text-sm text-muted">Optional analysis (plane deviation, crack classification) runs afterwards and is off unless you ask for it.</p>
      </section>

      <section className="grid md:grid-cols-2 gap-8">
        <div>
          <h2 className="text-xl font-bold tracking-tight">Runs on a cluster</h2>
          <p className="mt-2 text-sm text-muted max-w-md">
            A master API queues jobs on Redis; any number of workers (laptops, free cloud boxes, a GPU notebook) pull work, process it and upload results. Heavy, optional pieces such as PyTorch crack detection or RAFT-Stereo live only on workers that have them.
          </p>
          <Link to="/nodes" className="inline-block mt-3 text-sm font-medium text-cyan-strong hover:underline">See the cluster</Link>
        </div>
        <div className="rounded-xl border border-line bg-panel p-5">
          <h3 className="text-sm font-semibold">This server can do</h3>
          {!caps ? (
            <p className="text-sm text-muted mt-2">{getExecutionMode() === 'demo' ? 'Sample mode: no server connected.' : 'Checking server…'}</p>
          ) : (
            <ul className="mt-3 space-y-2 text-sm">
              {Object.entries(caps.matchers).map(([k, m]) => (
                <li key={k} className="flex justify-between gap-3"><span>{m.label}</span><span className={m.available ? 'text-cyan-strong' : 'text-faint'}>{m.available ? 'available' : 'not installed'}</span></li>
              ))}
              <li className="flex justify-between gap-3"><span>Crack classifier</span><span className={caps.classifier.available ? 'text-cyan-strong' : 'text-faint'}>{caps.classifier.available ? 'available' : 'not installed'}</span></li>
              <li className="flex justify-between gap-3"><span>Execution</span><span className="num">{caps.executionMode}</span></li>
            </ul>
          )}
        </div>
      </section>
    </div>
  );
};
