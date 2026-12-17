import { useCallback, useEffect, useRef, useState } from "react";
import {
  BATCH_CHANGED_EVENT,
  GpuOfflineError,
  announceBatchChanged,
  batchKindLabel,
  discardDraft,
  getBatch,
  getGpuStatus,
  sendBatch,
  setBatchMode,
  stopBatch,
  type BatchState,
  type GpuStatus,
} from "./api";
import "./batch.css";

interface Props {
  projectId: string;
  /** Shot titles for readable rows; falls back to the job name. */
  shotTitles?: Record<string, string>;
  /** Called after a send/stop/discard so the page can reload shots and jobs. */
  onChanged?: () => void;
}

const RUN_POLL_MS = 3000;
const GPU_POLL_MS = 30000;
const IDLE_POLL_MS = 8000;

const RESULT_LABELS: Record<string, string> = {
  pending: "waiting",
  sent: "running",
  skipped: "skipped",
  skipped_stale: "stale — skipped",
  failed: "failed",
  succeeded: "done",
  cancelled: "cancelled",
  stopped: "not sent",
};

export function BatchTray({ projectId, shotTitles = {}, onChanged }: Props) {
  const [state, setState] = useState<BatchState | null>(null);
  const [gpu, setGpu] = useState<GpuStatus | null>(null);
  const [checkingGpu, setCheckingGpu] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState(false);
  const onChangedRef = useRef(onChanged);
  onChangedRef.current = onChanged;

  const running = state?.last_run?.status === "running" || state?.last_run?.status === "stopping";
  const paused = state?.last_run?.status === "paused_gpu_offline";

  const refresh = useCallback(async () => {
    try {
      setState(await getBatch(projectId));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, [projectId]);

  const checkGpu = useCallback(async () => {
    setCheckingGpu(true);
    try {
      setGpu(await getGpuStatus(projectId));
    } catch (e) {
      setGpu({ online: false, endpoints: [{ url: "GPU", online: false, reason: e instanceof Error ? e.message : String(e), devices: [] }] });
    } finally {
      setCheckingGpu(false);
    }
  }, [projectId]);

  useEffect(() => {
    setState(null);
    setGpu(null);
    void refresh();
    void checkGpu();
  }, [refresh, checkGpu]);

  useEffect(() => {
    const listener = (event: Event) => {
      const detail = (event as CustomEvent<{ projectId: string }>).detail;
      if (!detail || detail.projectId === projectId) void refresh();
    };
    window.addEventListener(BATCH_CHANGED_EVENT, listener);
    return () => window.removeEventListener(BATCH_CHANGED_EVENT, listener);
  }, [projectId, refresh]);

  // Follow a running batch; tell the page when it finishes so results appear.
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(async () => {
      const next = await getBatch(projectId).catch(() => null);
      if (!next) return;
      setState(next);
      const stillRunning = next.last_run?.status === "running" || next.last_run?.status === "stopping";
      onChangedRef.current?.();
      if (!stillRunning) void checkGpu();
    }, RUN_POLL_MS);
    return () => window.clearInterval(timer);
  }, [running, projectId, checkGpu]);

  // Safety net for jobs staged elsewhere (another tab, a Layout button, a tool
  // the page did not announce): refresh quietly while the page is visible.
  useEffect(() => {
    if (running) return;
    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible") void refresh();
    }, IDLE_POLL_MS);
    return () => window.clearInterval(timer);
  }, [running, refresh]);

  useEffect(() => {
    if (!state?.drafts.length || running) return;
    const timer = window.setInterval(() => void checkGpu(), GPU_POLL_MS);
    return () => window.clearInterval(timer);
  }, [state?.drafts.length, running, checkGpu]);

  const act = async (fn: () => Promise<BatchState | (BatchState & object)>) => {
    setBusy(true);
    setError(null);
    try {
      setState(await fn());
      onChangedRef.current?.();
      announceBatchChanged(projectId);
    } catch (e) {
      if (e instanceof GpuOfflineError) {
        setGpu({ online: false, endpoints: e.endpoints });
      }
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  if (!state) return null;
  const drafts = state.drafts;
  const fresh = drafts.filter((job) => !job.staged?.stale_reason);
  const gpuOnline = gpu?.online ?? false;
  const run = state.last_run;
  const runVisible = run && (running || paused || run.items.some((item) => item.result !== "succeeded"));
  if (!state.mode_enabled && drafts.length === 0 && !running) {
    return (
      <div className="batch-tray batch-tray-off">
        <span>Batch mode is off — generation starts immediately.</span>
        <button type="button" className="btn secondary sm" disabled={busy}
          onClick={() => act(() => setBatchMode(projectId, true))}>Turn on</button>
      </div>
    );
  }

  const label = running
    ? `Sending batch… ${run?.items.filter((i) => i.result !== "pending").length}/${run?.items.length}`
    : `Batch · ${drafts.length} staged`;

  return (
    <section className={`batch-tray${open ? " open" : ""}`} aria-label="Generation batch">
      <div className="batch-tray-bar">
        <button type="button" className="batch-tray-toggle" aria-expanded={open} onClick={() => setOpen(!open)}>
          <span className={`batch-gpu-dot ${gpu ? (gpuOnline ? "online" : "offline") : "unknown"}`}
            title={gpu ? (gpuOnline ? "GPU online" : "GPU offline") : "Checking GPU"} />
          {label}
        </button>
        {running ? (
          <button type="button" className="btn danger sm" disabled={busy || run?.status === "stopping"}
            onClick={() => act(() => stopBatch(projectId))}>
            {run?.status === "stopping" ? "Stopping…" : "Stop"}
          </button>
        ) : (
          <button type="button" className="btn primary sm"
            disabled={busy || fresh.length === 0 || !gpuOnline}
            title={!gpuOnline ? "The GPU must be online to send" : undefined}
            onClick={() => act(() => sendBatch(projectId))}>
            {paused ? `Resume (${fresh.length})` : `Send ${fresh.length} to GPU`}
          </button>
        )}
      </div>

      {error ? <div className="banner error batch-error" role="alert">{error}</div> : null}
      {paused && run?.error ? <div className="banner warn batch-error">{run.error}</div> : null}

      {open ? (
        <div className="batch-tray-body">
          <div className="batch-gpu">
            <strong>GPU</strong>
            {gpu?.endpoints.map((endpoint) => (
              <span key={endpoint.url} className={`batch-endpoint ${endpoint.online ? "online" : "offline"}`}>
                <span className={`batch-gpu-dot ${endpoint.online ? "online" : "offline"}`} />
                {endpoint.url}
                {endpoint.online ? ` · ${endpoint.devices.join(", ")}` : ` · ${endpoint.reason ?? "offline"}`}
              </span>
            )) ?? <span>Checking…</span>}
            <button type="button" className="btn secondary sm" disabled={checkingGpu} onClick={() => void checkGpu()}>
              {checkingGpu ? "Checking…" : "Check again"}
            </button>
          </div>

          {drafts.length === 0 ? (
            <p className="field-hint">
              Nothing staged. Layouts, Actor designs and H3 videos you approve are collected here
              and sent to the GPU together.
            </p>
          ) : (
            <ul className="batch-list">
              {drafts.map((job) => {
                const target = job.staged?.target_id;
                const title = (target && shotTitles[target]) || job.name;
                return (
                  <li key={job.id} className={job.staged?.stale_reason ? "stale" : ""}>
                    <span className="batch-kind">{batchKindLabel(job)}</span>
                    <span className="batch-name">
                      {title}
                      {job.staged?.redo_of ? <em> · redo</em> : null}
                    </span>
                    {job.staged?.stale_reason ? (
                      <span className="batch-stale">{job.staged.stale_reason}</span>
                    ) : null}
                    <button type="button" className="btn secondary sm" disabled={busy || running}
                      aria-label={`Remove ${title} from batch`}
                      onClick={() => act(() => discardDraft(projectId, job.id))}>Remove</button>
                  </li>
                );
              })}
            </ul>
          )}

          {runVisible && run ? (
            <div className="batch-run">
              <strong>Last send</strong>
              <ul className="batch-list">
                {run.items.map((item) => (
                  <li key={item.job_id} className={`result-${item.result}`}>
                    <span className="batch-kind">{item.kind === "job" ? item.pipeline_id : item.kind}</span>
                    <span className="batch-name">{(item.target_id && shotTitles[item.target_id]) || item.name}</span>
                    <span className="batch-result">{RESULT_LABELS[item.result] ?? item.result}</span>
                    {item.reason ? <span className="batch-stale">{item.reason}</span> : null}
                  </li>
                ))}
              </ul>
            </div>
          ) : null}

          <label className="batch-mode">
            <input type="checkbox" checked={state.mode_enabled} disabled={busy}
              onChange={(event) => act(() => setBatchMode(projectId, event.target.checked))} />
            Collect Director generations in the batch (instead of starting them immediately)
          </label>
        </div>
      ) : null}
    </section>
  );
}
