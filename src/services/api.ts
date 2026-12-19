/**
 * API service for Surface.
 *
 * Two modes:
 *  - backend: talks to the FastAPI master (URL from the runtime setting, VITE_API_BASE_URL,
 *             or the same origin when the API serves this UI). Never simulates anything.
 *  - demo:    read-only viewer for ONE genuine result that the real pipeline produced and that
 *             ships as static files in /samples/demo. No fake progress, no invented findings.
 */

import type {
  AnalysisProfile,
  Capabilities,
  ClusterSummaryResponse,
  ClusterWorkersResponse,
  DeviationSummary,
  ExecutionMode,
  Finding,
  Inspection,
  MeshParams,
  NewInspectionInput,
  PipelineStep,
  RunMeta,
} from '../types/inspection';

const ENV_API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');
const SAME_ORIGIN = String(import.meta.env.VITE_SAME_ORIGIN || '') === '1';
const KEY_MODE = 'surface_execution_mode';
const KEY_URL = 'surface_backend_url';

export const DEMO_ID = 'DEMO-SAMPLE';

/* ------------------------------------------------------------------ configuration */

function safeGet(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}
function safeSet(key: string, value: string | null) {
  try {
    if (value === null) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
  } catch {
    /* storage may be blocked */
  }
}

/** Backend base URL. '' means "same origin". */
export function getBackendBaseUrl(): string {
  const runtime = safeGet(KEY_URL);
  if (runtime) return runtime.replace(/\/$/, '');
  return ENV_API_BASE_URL;
}

export function setBackendBaseUrl(url: string) {
  const clean = url.trim().replace(/\/$/, '');
  safeSet(KEY_URL, clean || null);
  window.dispatchEvent(new CustomEvent('surface-mode-changed'));
}

export function isBackendConfigured(): boolean {
  return Boolean(getBackendBaseUrl()) || SAME_ORIGIN;
}

export function getExecutionMode(): ExecutionMode {
  const saved = safeGet(KEY_MODE);
  if (saved === 'backend' || saved === 'demo') return saved;
  return isBackendConfigured() ? 'backend' : 'demo';
}

export function setExecutionMode(mode: ExecutionMode) {
  safeSet(KEY_MODE, mode);
  window.dispatchEvent(new CustomEvent('surface-mode-changed', { detail: mode }));
}

export function resolveArtifactUrl(url?: string | null): string | undefined {
  if (!url) return undefined;
  if (/^(https?:|blob:|data:)/.test(url) || url.startsWith('/samples/')) return url;
  const base = getBackendBaseUrl();
  return base && url.startsWith('/') ? `${base}${url}` : url;
}

function apiUrl(path: string): string {
  return `${getBackendBaseUrl()}${path}`;
}

async function errorDetail(res: Response): Promise<string> {
  try {
    const j = await res.json();
    return typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail ?? j);
  } catch {
    return res.statusText || 'Request failed';
  }
}

/* ------------------------------------------------------------------ normalisation */

function num(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
}

function normalizeFinding(f: any): Finding {
  const dev = num(f.geometric_deviation_mm ?? f.geometricDeviationMm);
  return {
    id: f.id || 'Finding',
    type: f.type || 'surface_irregularity',
    confidence: typeof f.confidence === 'number' ? f.confidence : null,
    geometricDeviationMm: dev ?? null,
    deviationUnit: f.deviation_unit || f.deviationUnit || (dev !== undefined ? 'mm' : 'uncalibrated'),
    description: f.description || 'Surface observation.',
    imageCropUrl: resolveArtifactUrl(f.image_crop_url || f.imageCropUrl),
    boundingBox2D: f.bounding_box_2d || f.boundingBox2D,
    regionCenter3D: f.region_center_3d || f.regionCenter3D,
  };
}

function normalizeDeviation(raw: any): DeviationSummary | null {
  if (!raw || typeof raw !== 'object') return null;
  return {
    rmseMm: num(raw.rmse_mm),
    maxDepressionMm: num(raw.max_depression_mm),
    maxBulgeMm: num(raw.max_bulge_mm),
    sigmaMm: num(raw.sigma_mm),
    thresholdMm: num(raw.threshold_mm),
    inlierFraction: num(raw.inlier_fraction),
    regionCount: num(raw.region_count),
    planeNormal: raw.plane_normal,
    planeOffsetMm: num(raw.plane_offset_mm),
    validPixelFraction: num(raw.valid_pixel_fraction),
  };
}

function normalizeMeta(raw: any): RunMeta | null {
  if (!raw || typeof raw !== 'object') return null;
  const ms = raw.mesh_stats || {};
  return {
    units: raw.units,
    matcher: raw.matcher,
    workingSizePx: raw.working_size_px,
    originalSizePx: raw.original_size_px,
    imageScale: num(raw.image_scale),
    baselineMm: num(raw.baseline_mm),
    focalLengthPx: num(raw.focal_length_px),
    doffsPx: num(raw.doffs_px),
    depthMm: raw.depth_mm,
    boundsMm: raw.bounds_mm,
    stageSeconds: raw.stage_seconds,
    meshStats: {
      numVertices: num(ms.num_vertices),
      numTriangles: num(ms.num_triangles),
      isWatertight: typeof ms.is_watertight === 'boolean' ? ms.is_watertight : undefined,
      processingTimeSec: num(ms.processing_time_sec),
    },
  };
}

const FALLBACK_STEPS: PipelineStep[] = [
  { id: 'prepare', label: 'Preparing images', description: 'Rectifying the stereo pair.', status: 'waiting' },
  { id: 'depth', label: 'Matching stereo', description: 'Estimating disparity.', status: 'waiting' },
  { id: 'surface', label: 'Building 3D model', description: 'Point cloud and mesh.', status: 'waiting' },
  { id: 'deviations', label: 'Surface deviation', description: 'Reference-plane analysis.', status: 'waiting' },
  { id: 'damage', label: 'Crack classification', description: 'Neural classifier.', status: 'waiting' },
  { id: 'results', label: 'Preparing results', description: 'Packaging outputs.', status: 'waiting' },
];

export function normalizeInspection(data: any, demo = false): Inspection {
  const steps: PipelineStep[] =
    Array.isArray(data.steps) && data.steps.length
      ? data.steps.map((s: any) => ({
          id: s.id,
          label: s.label,
          description: s.description || '',
          status: s.status || 'waiting',
          worker: s.worker ?? null,
          durationSec: num(s.duration_sec ?? s.durationSec) ?? null,
        }))
      : FALLBACK_STEPS;
  const c = data.calibration || {};
  return {
    id: data.id,
    name: data.name || 'Untitled reconstruction',
    surfaceType: data.surface_type || data.surfaceType || '',
    createdAt: data.created_at || data.createdAt || new Date().toISOString(),
    status: data.status || 'processing',
    currentStepIndex: data.current_step_index ?? data.currentStepIndex ?? 0,
    steps,
    leftImage: {
      name: data.left_image?.name || 'left',
      url: resolveArtifactUrl(data.left_image?.url) || '',
      dimensions: data.left_image?.dimensions,
      sizeBytes: data.left_image?.size_bytes,
    },
    rightImage: {
      name: data.right_image?.name || 'right',
      url: resolveArtifactUrl(data.right_image?.url) || '',
      dimensions: data.right_image?.dimensions,
      sizeBytes: data.right_image?.size_bytes,
    },
    calibration: {
      fileName: c.file_name || 'calibration',
      baselineDistanceMm: num(c.baseline_distance_mm),
      focalLengthPx: num(c.focal_length_px),
      imageResolution: c.image_resolution,
      doffsPx: num(c.doffs_px),
      sourceFormat: c.source_format,
      status: c.status || 'unverified',
      notes: c.notes,
    },
    reconstructionMethod: data.reconstruction_method || '',
    processingDurationSec: num(data.processing_duration_sec),
    pointCloudUrl: resolveArtifactUrl(data.point_cloud_url),
    pointCount: num(data.point_count),
    meshUrl: resolveArtifactUrl(data.mesh_url),
    triangleCount: num(data.triangle_count),
    meshStatus: data.mesh_status || undefined,
    meshError: data.mesh_error || undefined,
    meshMethod: data.mesh_method || undefined,
    meshParams: data.mesh_params as MeshParams | undefined,
    meshRevision: data.mesh_revision ?? 0,
    rectifiedLeftUrl: resolveArtifactUrl(data.rectified_left_url),
    rectifiedRightUrl: resolveArtifactUrl(data.rectified_right_url),
    disparityUrl: resolveArtifactUrl(data.disparity_url),
    deviationSummary: normalizeDeviation(data.deviation_summary),
    deviationHeatmapUrl: resolveArtifactUrl(data.deviation_heatmap_url) ?? null,
    classifierStatus: data.classifier_status ?? null,
    classifierError: data.classifier_error ?? null,
    analysisProfile: data.analysis_profile || undefined,
    matcher: data.matcher || undefined,
    runMeta: normalizeMeta(data.run_meta),
    findings: (data.findings || []).map(normalizeFinding),
    isDemoMode: demo || Boolean(data.is_demo_mode),
    failureMessage: data.failure_message || undefined,
  };
}

/* ------------------------------------------------------------------ inspections */

async function loadDemo(): Promise<Inspection> {
  const res = await fetch('/samples/demo/inspection.json');
  if (!res.ok) throw new Error('The bundled demo result is missing.');
  return normalizeInspection(await res.json(), true);
}

export async function fetchInspections(): Promise<Inspection[]> {
  if (getExecutionMode() === 'demo') return [await loadDemo()];
  if (!isBackendConfigured()) throw new Error('No backend URL is set. Add one in Settings, or use the sample.');
  const res = await fetch(apiUrl('/api/inspections'));
  if (!res.ok) throw new Error(`Server returned ${res.status}: ${await errorDetail(res)}`);
  const data = await res.json();
  if (!Array.isArray(data)) throw new Error('Unexpected server response.');
  return data.map((d) => normalizeInspection(d));
}

export async function fetchInspectionById(id: string): Promise<Inspection | null> {
  if (getExecutionMode() === 'demo' || id === DEMO_ID) return id === DEMO_ID ? loadDemo() : null;
  const res = await fetch(apiUrl(`/api/inspections/${encodeURIComponent(id)}`));
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`Server returned ${res.status}: ${await errorDetail(res)}`);
  return normalizeInspection(await res.json());
}

export async function createInspection(input: NewInspectionInput): Promise<Inspection> {
  if (getExecutionMode() === 'demo') {
    throw new Error('Demo mode is view-only. Connect a backend (Settings) to reconstruct your own images.');
  }
  if (!input.leftImageFile || !input.rightImageFile) throw new Error('Both a left and a right image are required.');
  const fd = new FormData();
  fd.append('name', input.name.trim() || 'Untitled reconstruction');
  fd.append('surface_type', input.subject || 'General scene');
  fd.append('left_image', input.leftImageFile);
  fd.append('right_image', input.rightImageFile);
  if (input.calibrationFile) fd.append('calibration_file', input.calibrationFile);
  fd.append('options', JSON.stringify(input.options));
  let res: Response;
  try {
    res = await fetch(apiUrl('/api/inspections'), { method: 'POST', body: fd });
  } catch {
    throw new Error('Could not reach the server. If it is on a free host it may be waking up; wait a minute and retry.');
  }
  if (!res.ok) throw new Error(await errorDetail(res));
  return normalizeInspection(await res.json());
}

export function pollInspectionStatus(
  id: string,
  onUpdate: (i: Inspection) => void,
  onError: (e: Error) => void,
  intervalMs = 1500,
): () => void {
  let cancelled = false;
  let timer: ReturnType<typeof setTimeout> | null = null;
  const tick = async () => {
    if (cancelled) return;
    try {
      const i = await fetchInspectionById(id);
      if (cancelled) return;
      if (!i) return onError(new Error(`Reconstruction ${id} was not found.`));
      onUpdate(i);
      if (i.status === 'completed' || i.status === 'failed') return;
    } catch (e) {
      if (cancelled) return;
      onError(e instanceof Error ? e : new Error(String(e)));
    }
    timer = setTimeout(tick, intervalMs);
  };
  tick();
  return () => {
    cancelled = true;
    if (timer) clearTimeout(timer);
  };
}

export async function remeshInspection(id: string, params: Partial<MeshParams>): Promise<Inspection> {
  const res = await fetch(apiUrl(`/api/inspections/${encodeURIComponent(id)}/remesh`), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  if (!res.ok) throw new Error(await errorDetail(res));
  return normalizeInspection(await res.json());
}

export async function deleteInspection(id: string): Promise<void> {
  const res = await fetch(apiUrl(`/api/inspections/${encodeURIComponent(id)}`), { method: 'DELETE' });
  if (!res.ok && res.status !== 404) throw new Error(await errorDetail(res));
}

export function exportUrl(id: string, what: 'mesh' | 'pointcloud', format: string): string {
  return apiUrl(`/api/inspections/${encodeURIComponent(id)}/export?what=${what}&format=${format}`);
}

/* ------------------------------------------------------------------ capabilities & cluster */

export async function fetchCapabilities(): Promise<Capabilities> {
  const res = await fetch(apiUrl('/api/capabilities'));
  if (!res.ok) throw new Error(`Server returned ${res.status}`);
  const d = await res.json();
  const matchers: Capabilities['matchers'] = {};
  for (const [k, v] of Object.entries<any>(d.matchers || {})) {
    matchers[k] = { available: !!v.available, remote: !!v.remote, label: v.label, description: v.description, unavailableReason: v.unavailable_reason };
  }
  return {
    version: d.version,
    executionMode: d.execution_mode,
    matchers,
    queues: d.queues ?? null,
    classifier: d.classifier,
    analysisProfiles: d.analysis_profiles as { id: AnalysisProfile; label: string; description: string; available: boolean; note?: string | null }[],
    meshMethods: d.mesh_methods,
    exports: d.exports,
    limits: { maxUploadMb: d.limits?.max_upload_mb ?? 60 },
    defaults: d.defaults,
    note: d.note,
  };
}

export async function pingBackend(): Promise<{ ok: boolean; ms: number }> {
  const t = performance.now();
  try {
    const res = await fetch(apiUrl('/api/health'), { cache: 'no-store' });
    return { ok: res.ok, ms: Math.round(performance.now() - t) };
  } catch {
    return { ok: false, ms: Math.round(performance.now() - t) };
  }
}

export async function fetchClusterWorkers(): Promise<ClusterWorkersResponse> {
  if (getExecutionMode() === 'demo') return { mode: 'local', workers: [] };
  const res = await fetch(apiUrl('/api/cluster/workers'));
  if (!res.ok) throw new Error(`Failed to fetch cluster workers: HTTP ${res.status}`);
  const d = await res.json();
  return {
    mode: d.mode || 'local',
    workers: (d.workers || []).map((w: any) => ({
      name: String(w.name || ''),
      online: Boolean(w.online),
      activeJobs: Array.isArray(w.active_jobs) ? w.active_jobs.map(String) : [],
      tasksDone: Number(w.tasks_done || 0),
    })),
  };
}

export async function fetchClusterSummary(): Promise<ClusterSummaryResponse> {
  if (getExecutionMode() === 'demo') {
    return { mode: 'local', totalJobs: 1, queued: 0, processing: 0, completed: 1, failed: 0, activeAssignments: {} };
  }
  const res = await fetch(apiUrl('/api/cluster/summary'));
  if (!res.ok) throw new Error(`Failed to fetch cluster summary: HTTP ${res.status}`);
  const d = await res.json();
  return {
    mode: d.mode || 'local',
    totalJobs: Number(d.total_jobs || 0),
    queued: Number(d.queued || 0),
    processing: Number(d.processing || 0),
    completed: Number(d.completed || 0),
    failed: Number(d.failed || 0),
    activeAssignments: d.active_assignments || {},
  };
}
