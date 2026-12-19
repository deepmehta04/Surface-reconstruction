/**
 * Data types for Surface - stereo 3D reconstruction.
 *
 * A "reconstruction" (kept as `Inspection` for API compatibility) is one stereo pair turned
 * into a metric point cloud and mesh, optionally followed by an analysis.
 */

export type InspectionStatus = 'completed' | 'processing' | 'failed' | 'queued';
export type StepStatus = 'waiting' | 'active' | 'completed' | 'failed' | 'skipped';
export type FindingType = 'potential_crack' | 'surface_irregularity' | 'minor_anomaly';
export type ExecutionMode = 'backend' | 'demo';

export type MatcherId = 'sgbm' | 'raft';
export type AnalysisProfile = 'reconstruction' | 'surface' | 'crack';
export type MeshMethod = 'poisson' | 'grid';

export interface Finding {
  id: string;
  type: FindingType;
  confidence: number | null;
  geometricDeviationMm: number | null;
  deviationUnit: 'mm' | 'm' | 'relative' | 'uncalibrated';
  description: string;
  imageCropUrl?: string;
  boundingBox2D?: { x: number; y: number; width: number; height: number };
  regionCenter3D?: [number, number, number];
}

export interface DeviationSummary {
  rmseMm?: number;
  maxDepressionMm?: number;
  maxBulgeMm?: number;
  sigmaMm?: number;
  thresholdMm?: number;
  inlierFraction?: number;
  regionCount?: number;
  planeNormal?: [number, number, number];
  planeOffsetMm?: number;
  validPixelFraction?: number;
}

export interface CalibrationSummary {
  fileName: string;
  baselineDistanceMm?: number;
  focalLengthPx?: number;
  imageResolution?: string;
  doffsPx?: number;
  sourceFormat?: string;
  status: 'valid' | 'partial' | 'invalid' | 'unverified';
  notes?: string;
}

export interface PipelineStep {
  id: string;
  label: string;
  description: string;
  status: StepStatus;
  worker?: string | null;
  durationSec?: number | null;
}

export interface ImageFileMeta {
  name: string;
  url: string;
  sizeBytes?: number;
  dimensions?: string;
}

export interface MeshParams {
  method: MeshMethod;
  depth: number;
  density_trim_percent: number;
  k_neighbors: number;
  max_points: number;
  max_depth_jump: number;
}

/** Measured facts written by the pipeline (never estimated by the UI). */
export interface RunMeta {
  units?: string;
  matcher?: string;
  workingSizePx?: [number, number];
  originalSizePx?: [number, number];
  imageScale?: number;
  baselineMm?: number;
  focalLengthPx?: number;
  doffsPx?: number;
  depthMm?: { min: number; median: number; max: number };
  boundsMm?: { min: number[]; max: number[]; size: number[] };
  stageSeconds?: Record<string, number>;
  meshStats?: { numVertices?: number; numTriangles?: number; isWatertight?: boolean; processingTimeSec?: number };
}

export interface Inspection {
  id: string;
  name: string;
  surfaceType: string;
  createdAt: string;
  status: InspectionStatus;
  currentStepIndex: number;
  steps: PipelineStep[];
  leftImage: ImageFileMeta;
  rightImage: ImageFileMeta;
  calibration: CalibrationSummary;
  reconstructionMethod: string;
  processingDurationSec?: number;
  pointCloudUrl?: string;
  pointCount?: number;
  meshUrl?: string;
  triangleCount?: number;
  meshStatus?: 'completed' | 'failed' | 'unavailable';
  meshError?: string;
  meshMethod?: MeshMethod;
  meshParams?: MeshParams;
  meshRevision?: number;
  rectifiedLeftUrl?: string;
  rectifiedRightUrl?: string;
  disparityUrl?: string;
  deviationSummary?: DeviationSummary | null;
  deviationHeatmapUrl?: string | null;
  classifierStatus?: 'completed' | 'unavailable' | 'failed' | 'skipped' | null;
  classifierError?: string | null;
  analysisProfile?: AnalysisProfile;
  matcher?: MatcherId;
  runMeta?: RunMeta | null;
  findings: Finding[];
  isDemoMode: boolean;
  failureMessage?: string;
}

export interface NewInspectionInput {
  name: string;
  subject: string;
  leftImageFile: File | null;
  rightImageFile: File | null;
  calibrationFile: File | null;
  options: {
    matcher: MatcherId;
    profile: AnalysisProfile;
    max_image_side: number | null;
    max_disparity: number | null;
    mesh: Partial<MeshParams>;
  };
}

export interface Capabilities {
  version: string;
  executionMode: 'local' | 'celery';
  matchers: Record<string, { available: boolean; remote?: boolean; label: string; description: string; unavailableReason?: string | null }>;
  /** Workers that answered per queue (celery mode only; 0 may just mean busy). */
  queues?: { celery: number; gpu: number } | null;
  classifier: { available: boolean; reason?: string | null };
  analysisProfiles: { id: AnalysisProfile; label: string; description: string; available: boolean; note?: string | null }[];
  meshMethods: { id: MeshMethod; label: string }[];
  exports: { mesh: string[]; pointcloud: string[] };
  limits: { maxUploadMb: number };
  defaults: { max_image_side: number | null; mesh: MeshParams };
  note?: string | null;
}

export interface ClusterWorker {
  name: string;
  online: boolean;
  activeJobs: string[];
  tasksDone: number;
}

export interface ClusterWorkersResponse {
  mode: 'local' | 'celery';
  workers: ClusterWorker[];
}

export interface ClusterSummaryResponse {
  mode: 'local' | 'celery';
  totalJobs: number;
  queued: number;
  processing: number;
  completed: number;
  failed: number;
  activeAssignments: Record<string, string>;
}
