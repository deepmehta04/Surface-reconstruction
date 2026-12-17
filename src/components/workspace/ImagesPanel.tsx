import React, { useState } from 'react';
import type { Inspection } from '../../types/inspection';
import { SurfaceImageOverlay } from '../viewer/SurfaceImageOverlay';

/** Source images and intermediate results, so every step of the reconstruction can be inspected. */
export const ImagesPanel: React.FC<{ insp: Inspection; selected: string | null; onSelect: (id: string) => void }> = ({ insp, selected, onSelect }) => {
  const options = [
    { id: 'left', label: 'Left (red eye)', url: insp.leftImage.url },
    { id: 'right', label: 'Right (cyan eye)', url: insp.rightImage.url },
    { id: 'rect', label: 'Rectified', url: insp.rectifiedLeftUrl },
    { id: 'disp', label: 'Disparity', url: insp.disparityUrl },
    ...(insp.deviationHeatmapUrl ? [{ id: 'dev', label: 'Deviation', url: insp.rectifiedLeftUrl }] : []),
  ].filter((o) => o.url);
  const [active, setActive] = useState(options[0]?.id ?? 'left');
  const cur = options.find((o) => o.id === active) ?? options[0];

  return (
    <div className="h-full bg-panel border border-line rounded-xl flex flex-col min-h-[420px]">
      <div className="flex flex-wrap gap-1 p-2 border-b border-line">
        {options.map((o) => (
          <button key={o.id} onClick={() => setActive(o.id)} className={`px-3 py-1.5 rounded-md text-xs font-medium cursor-pointer ${active === o.id ? 'bg-ink text-white' : 'text-muted hover:bg-paper'}`}>
            {o.label}
          </button>
        ))}
      </div>
      <div className="flex-1 min-h-0 p-3 overflow-auto bg-paper rounded-b-xl">
        {cur?.id === 'dev' && cur.url ? (
          <SurfaceImageOverlay imageUrl={cur.url} heatmapUrl={insp.deviationHeatmapUrl} findings={insp.findings} selectedFindingId={selected} onSelectFinding={onSelect} deviationSummary={insp.deviationSummary} />
        ) : cur?.url ? (
          <img src={cur.url} alt={cur.label} className="max-w-full max-h-full mx-auto rounded-lg border border-line bg-panel" />
        ) : (
          <p className="text-sm text-muted p-6">No image available.</p>
        )}
        {active === 'disp' && (
          <p className="text-xs text-muted mt-3 max-w-xl">Colour encodes horizontal shift between the two views: warm = large shift (near), cool = small shift (far). Grey = no reliable match.</p>
        )}
      </div>
    </div>
  );
};
