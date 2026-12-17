import { parseError } from "../../shared/api/client";
import type { JobStatus, OutputSlot } from "../../shared/api/types";

export interface StagedInfo {
  kind: string;
  target_id: string | null;
  guard_fingerprint: string;
  staged_at: string;
  options: Record<string, unknown>;
  redo_of: string | null;
  stale_reason: string | null;
}

export interface BatchJob {
  id: string;
  pipeline_id: string;
  asset_kind: string;
  status: JobStatus;
  name: string;
  notes: string;
  params: Record<string, unknown>;
  error: string | null;
  created_at: string;
  outputs: Record<string, OutputSlot>;
  input_previews: Record<string, string>;
  project_id: string | null;
  staged: StagedInfo | null;
}

export type BatchItemResult =
  | "pending" | "sent" | "skipped" | "skipped_stale" | "failed" | "succeeded" | "cancelled" | "stopped";

export interface BatchItem {
  job_id: string;
  kind: string;
  name: string;
  pipeline_id: string;
  target_id: string | null;
  endpoint: string | null;
  result: BatchItemResult;
  reason: string | null;
}

export interface BatchRun {
  run_id: string;
  project_id: string;
  status: "running" | "stopping" | "paused_gpu_offline" | "stopped" | "done";
  items: BatchItem[];
  current_job_id: string | null;
  error: string | null;
  created_at: string;
  updated_at: string;
}

export interface BatchState {
  mode_enabled: boolean;
  drafts: BatchJob[];
  last_run: BatchRun | null;
}

export interface EndpointHealth {
  url: string;
  online: boolean;
  reason: string | null;
  devices: string[];
}

export interface GpuStatus {
  online: boolean;
  endpoints: EndpointHealth[];
}

/** Raised when the server refuses to send because a GPU endpoint is offline. */
export class GpuOfflineError extends Error {
  endpoints: EndpointHealth[];
  constructor(message: string, endpoints: EndpointHealth[]) {
    super(message);
    this.name = "GpuOfflineError";
    this.endpoints = endpoints;
  }
}

async function request<T>(url: string, init?: RequestInit & { json?: unknown }): Promise<T> {
  const { json, ...rest } = init ?? {};
  const res = await fetch(url, {
    ...rest,
    ...(json === undefined ? {} : {
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(json),
    }),
  });
  if (!res.ok) {
    const copy = res.clone();
    try {
      const data = await copy.json();
      const detail = data?.detail;
      if (detail && typeof detail === "object" && !Array.isArray(detail)) {
        if (detail.code === "gpu_offline") {
          throw new GpuOfflineError(String(detail.message), detail.endpoints ?? []);
        }
        if (typeof detail.message === "string") throw new Error(detail.message);
      }
    } catch (error) {
      if (error instanceof Error && !(error instanceof SyntaxError)) throw error;
    }
    throw new Error(await parseError(res));
  }
  return res.json();
}

const base = (projectId: string) => `/api/projects/${encodeURIComponent(projectId)}/batch`;

function batchState<T extends BatchState>(value: T): T {
  if (!value || typeof value !== "object" || !Array.isArray(value.drafts)) {
    throw new Error("Unexpected batch response from the server");
  }
  return value;
}

export const getBatch = async (projectId: string) => batchState(await request<BatchState>(base(projectId)));

export const setBatchMode = async (projectId: string, enabled: boolean | null) =>
  batchState(await request<BatchState>(`${base(projectId)}/mode`, { method: "PUT", json: { enabled } }));

export const getGpuStatus = async (projectId: string) => {
  const status = await request<GpuStatus>(`${base(projectId)}/gpu-status`);
  if (!status || !Array.isArray(status.endpoints)) throw new Error("Unexpected GPU status response");
  return status;
};

export const stageShot = (
  projectId: string,
  body: {
    kind: "h3" | "layout";
    shot_id: string;
    options?: { h3_provider?: string; width?: number; height?: number };
  },
) => request<BatchState & { job: BatchJob | null }>(`${base(projectId)}/stage`, { method: "POST", json: body });

export const sendBatch = (projectId: string, jobIds?: string[]) =>
  request<BatchState & { run: BatchRun }>(`${base(projectId)}/send`, {
    method: "POST",
    json: jobIds ? { job_ids: jobIds } : {},
  });

export const stopBatch = (projectId: string) =>
  request<BatchState>(`${base(projectId)}/stop`, { method: "POST" });

export const discardDraft = (projectId: string, jobId: string) =>
  request<BatchState>(`${base(projectId)}/${encodeURIComponent(jobId)}`, { method: "DELETE" });

export interface RedoBody {
  notes?: string;
  prompt?: string;
  new_seed?: boolean;
  send_now?: boolean;
}

export interface RedoResult {
  job: BatchJob;
  sent: boolean;
  send_error: { code: string; message: string } | null;
}

export const redoJob = (jobId: string, body: RedoBody) =>
  request<RedoResult>(`/api/jobs/${encodeURIComponent(jobId)}/redo`, { method: "POST", json: body });

const KIND_LABELS: Record<string, string> = {
  h3: "H3 video",
  layout: "Layout",
  actor: "Actor design",
  job: "Job",
};

export function batchKindLabel(job: Pick<BatchJob, "staged" | "pipeline_id">): string {
  const kind = job.staged?.kind ?? "job";
  return kind === "job" ? job.pipeline_id : (KIND_LABELS[kind] ?? kind);
}

/** Notify other mounted views (Director, Production) that the batch changed. */
export const BATCH_CHANGED_EVENT = "director-studio:batch-changed";
export function announceBatchChanged(projectId: string) {
  window.dispatchEvent(new CustomEvent(BATCH_CHANGED_EVENT, { detail: { projectId } }));
}
