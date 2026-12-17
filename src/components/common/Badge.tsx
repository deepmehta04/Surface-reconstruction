import React from 'react';
import type { InspectionStatus, FindingType } from '../../types/inspection';

interface StatusBadgeProps {
  status: InspectionStatus;
  size?: 'sm' | 'md';
}

export const StatusBadge: React.FC<StatusBadgeProps> = ({ status, size = 'md' }) => {
  const configs: Record<InspectionStatus, { label: string; bg: string; text: string; dot: string; pulse: boolean }> = {
    completed: {
      label: 'Completed',
      bg: 'bg-[#E0F4F7] border-[#BFE3E8]',
      text: 'text-[#0C6E7B]',
      dot: 'bg-[#0C6E7B]',
      pulse: false,
    },
    processing: {
      label: 'Processing',
      bg: 'bg-[#E8EDF0] border-[#D8DFE4]',
      text: 'text-[#0F1B24]',
      dot: 'bg-[#17A9BA]',
      pulse: true,
    },
    queued: {
      label: 'Queued',
      bg: 'bg-[#F2F5F7] border-[#D8DFE4]',
      text: 'text-[#5B6B76]',
      dot: 'bg-[#8797A2]',
      pulse: false,
    },
    failed: {
      label: 'Failed',
      bg: 'bg-[#FDECE6] border-[#E8C9BD]',
      text: 'text-[#A63A1B]',
      dot: 'bg-[#E4572E]',
      pulse: false,
    },
  };

  const config = configs[status] || configs.queued;
  const sizeClasses = size === 'sm' ? 'px-2 py-0.5 text-xs' : 'px-2.5 py-1 text-xs';

  return (
    <span
      className={`inline-flex items-center gap-1.5 font-medium rounded-md border ${config.bg} ${config.text} ${sizeClasses}`}
    >
      <span className="relative flex h-1.5 w-1.5">
        {config.pulse && (
          <span className={`animate-ping absolute inline-flex h-full w-full rounded-full ${config.dot} opacity-60`} />
        )}
        <span className={`relative inline-flex rounded-full h-1.5 w-1.5 ${config.dot}`} />
      </span>
      {config.label}
    </span>
  );
};

interface FindingBadgeProps {
  type: FindingType;
}

export const FindingBadge: React.FC<FindingBadgeProps> = ({ type }) => {
  const configs: Record<FindingType, { label: string; bg: string; text: string }> = {
    potential_crack: {
      label: 'Potential Crack',
      bg: 'bg-[#FDECE6] border-[#E8C9BD]',
      text: 'text-[#A63A1B]',
    },
    surface_irregularity: {
      label: 'Surface Irregularity',
      bg: 'bg-[#E0F4F7] border-[#BFE3E8]',
      text: 'text-[#0C6E7B]',
    },
    minor_anomaly: {
      label: 'Minor Anomaly',
      bg: 'bg-[#E8EDF0] border-[#D8DFE4]',
      text: 'text-[#5B6B76]',
    },
  };

  const config = configs[type] || configs.surface_irregularity;

  return (
    <span className={`inline-flex items-center px-2 py-0.5 text-[11px] font-medium rounded border ${config.bg} ${config.text}`}>
      {config.label}
    </span>
  );
};
