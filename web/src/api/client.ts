export interface BootstrapInfo {
  version: string;
  token: string;
  proj_network_enabled: boolean;
  cwd: string;
  has_static_build: boolean;
}

export interface DoctorCheck {
  name: string;
  ok: boolean;
  detail: string;
}

export interface DoctorReport {
  schema_version: string;
  engine_version: string;
  healthy: boolean;
  python_version: string;
  python_executable: string;
  platform_system: string;
  platform_release: string;
  architecture: string;
  proj_network_enabled: boolean;
  libraries: Record<string, Record<string, unknown>>;
  smoke_test_passed: boolean;
  smoke_test_temp_cleaned: boolean;
  smoke_test_elapsed_ms: number;
  checks: DoctorCheck[];
}

export interface SensorProfile {
  name: string;
  display_name: string;
  resolution_m: string;
  bit_depth: number;
  default_scale_factor: number;
  band_mapping: Record<string, number>;
  has_cloud_mask_preset: boolean;
  cloud_mask_mode: string | null;
  cloud_mask_invalid_values: number[];
  description: string;
}

export interface PresetItem {
  id: string;
  filename: string;
  path: string;
  name: string;
  description: string;
  task: string;
  sensor: string | null;
  backend_type: string | null;
  formula: string | null;
  temporal_inputs: number;
  cloud_mask_enabled: boolean;
  yaml_text: string;
}

export interface FsEntry {
  name: string;
  path: string;
  is_dir: boolean;
  size_bytes: number | null;
  ext: string | null;
  modified_ts: number;
}

export interface FsShortcut {
  label: string;
  path: string;
}

export interface FsListResponse {
  current_path: string;
  parent_path: string | null;
  is_root: boolean;
  drives: string[];
  shortcuts: FsShortcut[];
  allowed_extensions: string[];
  entries: FsEntry[];
}

export interface InspectAlert {
  code: string;
  severity: "info" | "warning" | "error" | "critical";
  message: string;
  details: Record<string, unknown>;
}

export interface BoundingBox {
  minx: number;
  miny: number;
  maxx: number;
  maxy: number;
  crs: string | null;
}

export interface RasterInspectSummary {
  path: string;
  driver: string;
  crs: string | null;
  epsg: number | null;
  is_geographic: boolean | null;
  width: number;
  height: number;
  band_count: number;
  dtypes: string[];
  dtype: string;
  resolution: [number, number];
  resolution_units: string | null;
  nodata: number | null;
  bounds: BoundingBox;
  total_pixels: number;
  valid_pixels: number;
  valid_pixel_ratio: number;
  empty_block_count: number;
  total_block_count: number;
  is_tiled: boolean;
  block_shapes: [number, number][];
  has_overviews: boolean;
  overview_levels: number[];
  is_cog_like: boolean;
  compression: string | null;
  alerts: InspectAlert[];
}

export interface PairInspectComparison {
  reference_crs: string | null;
  crs_match: boolean;
  resolution_match: boolean;
  t1_resolution_in_ref: [number, number] | null;
  t2_resolution_in_ref: [number, number] | null;
  resolution_ratio: [number, number] | null;
  has_overlap: boolean;
  intersection_bbox: BoundingBox | null;
  t1_area_sqm: number | null;
  t2_area_sqm: number | null;
  intersection_area_sqm: number | null;
  overlap_ratio_t1: number;
  overlap_ratio_t2: number;
  overlap_ratio_union: number;
  alerts: InspectAlert[];
}

export interface InspectReport {
  schema_version: string;
  engine_version: string;
  mode: "single" | "pair";
  t1: RasterInspectSummary;
  t2: RasterInspectSummary | null;
  comparison: PairInspectComparison | null;
  alerts: InspectAlert[];
  highest_severity: "ok" | "info" | "warning" | "error" | "critical";
}

export interface RunManifest {
  engine_version: string;
  run_id: string;
  status: string;
  model_name: string | null;
  model_task: string | null;
  working_crs: string | null;
  target_resolution: [number, number] | null;
  total_tiles: number;
  processed_tiles: number;
  skipped_empty_tiles: number;
  detected_patches: number;
  total_change_area_m2: number;
  cloud_mask_applied: boolean;
  cloud_mask_mode: string | null;
  masked_cloud_ratio: number;
  peak_memory_mb: number | null;
  stage_timings_sec: Record<string, number>;
  outputs: Record<string, string>;
}

export type JobKind = "run" | "eval";
export type JobStatus = "running" | "succeeded" | "failed" | "canceled";

export interface QAConfusionMatrix {
  tp: number;
  fp: number;
  fn: number;
  tn: number;
}

export interface QAPixelMetrics {
  user_accuracy: number;
  producer_accuracy: number;
  precision: number;
  recall: number;
  iou: number;
  f1_score: number;
  overall_accuracy: number;
  kappa: number;
}

export interface QAObjectMetrics {
  iou_threshold: number;
  pred_count: number;
  gt_count: number;
  matched_tp: number;
  fp_count: number;
  fn_count: number;
  precision: number;
  recall: number;
  f1_score: number;
}

export interface QAReportMetrics {
  schema_version: string;
  engine_version: string;
  mode: "single" | "pair";
  pred_path: string;
  gt_path: string;
  t1_path: string;
  t2_path: string | null;
  reference_crs: string;
  evaluation_shape: [number, number];
  valid_pixels: number;
  excluded_nodata_pixels: number;
  confusion_matrix: QAConfusionMatrix;
  pixel_metrics: QAPixelMetrics;
  object_metrics: QAObjectMetrics;
  top_fp_patches: { rank: number; error_type: "FP" | "FN"; area_m2: number }[];
  top_fn_patches: { rank: number; error_type: "FP" | "FN"; area_m2: number }[];
}

export interface JobSummary {
  job_id: string;
  kind: JobKind;
  status: JobStatus;
  created_at: string;
  started_at: string;
  finished_at: string | null;
  elapsed_sec: number;
  exit_code: number | null;
  model_yaml_path: string | null;
  t1: string | null;
  t2: string | null;
  mask1: string | null;
  mask2: string | null;
  pred: string | null;
  gt: string | null;
  top_k: number | null;
  iou_threshold: number | null;
  out_dir: string;
  command: string[];
  log_count: number;
  artifacts: Record<string, string>;
  manifest: RunManifest | null;
  qa_metrics: QAReportMetrics | null;
  error: string | null;
}

export interface JobLogsResponse {
  job_id: string;
  kind: JobKind;
  status: JobStatus;
  exit_code: number | null;
  elapsed_sec: number;
  offset: number;
  next_offset: number;
  total_lines: number;
  lines: string[];
  artifacts: Record<string, string>;
  manifest: RunManifest | null;
  qa_metrics: QAReportMetrics | null;
  error: string | null;
}

export interface RunJobRequest {
  model_yaml_path?: string;
  model_yaml_text?: string;
  t1: string;
  t2?: string;
  mask1?: string;
  mask2?: string;
  out_dir: string;
}

export interface EvalJobRequest {
  pred: string;
  gt: string;
  t1: string;
  t2?: string;
  out_dir: string;
  top_k?: number;
  iou_threshold?: number;
}

export interface PreviewPatch {
  id: number;
  area_m2: number;
  mean_prob: number | null;
  max_prob: number | null;
  centroid_lon: number | null;
  centroid_lat: number | null;
  bbox_norm: [number, number, number, number];
  rings_norm: [number, number][][];
}

export interface PreviewResponse {
  width: number;
  height: number;
  source_width: number;
  source_height: number;
  crs: string;
  bounds: [number, number, number, number];
  sources: {
    t1: string | null;
    t2: string | null;
    prob_map: string | null;
    gpkg: string | null;
  };
  t1_png: string | null;
  t2_png: string | null;
  prob_png: string | null;
  prob_stats: {
    valid_ratio: number;
    nodata_ratio: number;
    mean_prob: number;
    max_prob: number;
  } | null;
  total_patches: number;
  total_area_m2: number;
  patches_truncated: boolean;
  max_preview_patches: number;
  patches: PreviewPatch[];
}

export interface PreviewRequest {
  job_id?: string;
  result_dir?: string;
  t1?: string;
  t2?: string;
  prob_map?: string;
  gpkg?: string;
  max_size?: number;
}

const TOKEN_HEADER = "X-OrthoWeave-Token";
let sessionToken: string | null = null;

async function parseError(resp: Response): Promise<string> {
  try {
    const data = (await resp.json()) as { error?: string };
    if (data && typeof data.error === "string") {
      return data.error;
    }
  } catch {
    // ignore JSON parse failure
  }
  return `HTTP ${resp.status} ${resp.statusText}`;
}

export async function apiBootstrap(): Promise<BootstrapInfo> {
  const resp = await fetch("/api/bootstrap", { cache: "no-store" });
  if (!resp.ok) {
    throw new Error(await parseError(resp));
  }
  const info = (await resp.json()) as BootstrapInfo;
  sessionToken = info.token;
  return info;
}

async function apiGet<T>(url: string): Promise<T> {
  const resp = await fetch(url, { cache: "no-store" });
  if (!resp.ok) {
    throw new Error(await parseError(resp));
  }
  return (await resp.json()) as T;
}

async function apiPost<T>(url: string, body: unknown): Promise<T> {
  if (!sessionToken) {
    await apiBootstrap();
  }
  const resp = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      [TOKEN_HEADER]: sessionToken ?? "",
    },
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    throw new Error(await parseError(resp));
  }
  return (await resp.json()) as T;
}

export function fetchDoctor(): Promise<DoctorReport> {
  return apiGet<DoctorReport>("/api/doctor");
}

export async function fetchProfiles(): Promise<SensorProfile[]> {
  const data = await apiGet<{ profiles: SensorProfile[] }>("/api/profiles");
  return data.profiles;
}

export async function fetchPresets(): Promise<PresetItem[]> {
  const data = await apiGet<{ presets: PresetItem[] }>("/api/presets");
  return data.presets;
}

export function fetchFsList(params: {
  path?: string;
  mode?: "all" | "dirs";
  exts?: string[];
}): Promise<FsListResponse> {
  const q = new URLSearchParams();
  if (params.path) q.set("path", params.path);
  if (params.mode) q.set("mode", params.mode);
  if (params.exts && params.exts.length > 0) q.set("exts", params.exts.join(","));
  const qs = q.toString();
  return apiGet<FsListResponse>(qs ? `/api/fs/list?${qs}` : "/api/fs/list");
}

export function runInspect(t1: string, t2?: string): Promise<InspectReport> {
  return apiPost<InspectReport>("/api/inspect", { t1, t2: t2 || undefined });
}

export function startRunJob(req: RunJobRequest): Promise<{ job_id: string; job: JobSummary }> {
  return apiPost<{ job_id: string; job: JobSummary }>("/api/jobs/run", req);
}

export function startEvalJob(req: EvalJobRequest): Promise<{ job_id: string; job: JobSummary }> {
  return apiPost<{ job_id: string; job: JobSummary }>("/api/jobs/eval", req);
}

export async function fetchJobs(kind?: JobKind): Promise<JobSummary[]> {
  const url = kind ? `/api/jobs?kind=${kind}` : "/api/jobs";
  const data = await apiGet<{ jobs: JobSummary[] }>(url);
  return data.jobs;
}

export function fetchJobLogs(jobId: string, offset: number): Promise<JobLogsResponse> {
  return apiGet<JobLogsResponse>(`/api/jobs/${encodeURIComponent(jobId)}/logs?offset=${offset}`);
}

export function cancelJob(jobId: string): Promise<{ job: JobSummary }> {
  return apiPost<{ job: JobSummary }>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {});
}

export function renderPreview(req: PreviewRequest): Promise<PreviewResponse> {
  return apiPost<PreviewResponse>("/api/preview/render", req);
}

export async function fetchQaReportHtml(jobId: string): Promise<string> {
  if (!sessionToken) {
    await apiBootstrap();
  }
  const resp = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/qa-report`, {
    cache: "no-store",
    headers: { [TOKEN_HEADER]: sessionToken ?? "" },
  });
  if (!resp.ok) {
    throw new Error(await parseError(resp));
  }
  return resp.text();
}
