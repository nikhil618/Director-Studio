// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { BatchTray } from "./BatchTray";
import { RedoButton } from "./RedoButton";
import {
  GpuOfflineError,
  discardDraft,
  getBatch,
  getGpuStatus,
  redoJob,
  sendBatch,
  type BatchJob,
  type BatchState,
} from "./api";

vi.mock("./api", async () => {
  const actual = await vi.importActual<typeof import("./api")>("./api");
  return {
    ...actual,
    getBatch: vi.fn(),
    getGpuStatus: vi.fn(),
    sendBatch: vi.fn(),
    stopBatch: vi.fn(),
    discardDraft: vi.fn(),
    setBatchMode: vi.fn(),
    redoJob: vi.fn(),
  };
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

function draft(id: string, kind: string, target: string | null, stale: string | null = null): BatchJob {
  return {
    id, pipeline_id: kind === "h3" ? "h3_ref2va" : "qwen21_layout", asset_kind: "productions",
    status: "draft", name: `job ${id}`, notes: "", params: {}, error: null, created_at: "2026-01-01",
    outputs: {}, input_previews: {}, project_id: "prj_1",
    staged: { kind, target_id: target, guard_fingerprint: "fp", staged_at: "", options: {}, redo_of: null, stale_reason: stale },
  };
}

const state: BatchState = {
  mode_enabled: true,
  drafts: [draft("job_a", "h3", "sht_1"), draft("job_b", "layout", "sht_2", "Inputs changed since this job was staged")],
  last_run: null,
};

const online = { online: true, endpoints: [{ url: "https://pod.example", online: true, reason: null, devices: ["cuda:0 L40S"] }] };
const offline = { online: false, endpoints: [{ url: "https://pod.example", online: false, reason: "unreachable: ConnectError", devices: [] }] };

it("lists staged jobs, flags stale ones and sends only fresh drafts when the GPU is online", async () => {
  vi.mocked(getBatch).mockResolvedValue(state);
  vi.mocked(getGpuStatus).mockResolvedValue(online);
  vi.mocked(sendBatch).mockResolvedValue({ ...state, drafts: [], run: {
    run_id: "batch_1", project_id: "prj_1", status: "running", items: [], current_job_id: null,
    error: null, created_at: "", updated_at: "",
  } });
  const changed = vi.fn();
  render(<BatchTray projectId="prj_1" shotTitles={{ sht_1: "Corridor", sht_2: "Door" }} onChanged={changed} />);

  const send = await screen.findByRole("button", { name: "Send 1 to GPU" });
  await waitFor(() => expect((send as HTMLButtonElement).disabled).toBe(false));
  fireEvent.click(screen.getByRole("button", { name: /Batch · 2 staged/ }));
  expect(screen.getByText("Corridor")).toBeTruthy();
  expect(screen.getByText("Inputs changed since this job was staged")).toBeTruthy();
  expect(screen.getByText(/cuda:0 L40S/)).toBeTruthy();

  fireEvent.click(send);
  await waitFor(() => expect(sendBatch).toHaveBeenCalledWith("prj_1"));
  expect(changed).toHaveBeenCalled();
});

it("disables sending while the GPU is offline and shows why", async () => {
  vi.mocked(getBatch).mockResolvedValue(state);
  vi.mocked(getGpuStatus).mockResolvedValue(offline);
  render(<BatchTray projectId="prj_1" />);

  const send = await screen.findByRole("button", { name: "Send 1 to GPU" });
  expect((send as HTMLButtonElement).disabled).toBe(true);
  fireEvent.click(screen.getByRole("button", { name: /Batch · 2 staged/ }));
  expect(screen.getByText(/unreachable: ConnectError/)).toBeTruthy();
  expect(sendBatch).not.toHaveBeenCalled();
});

it("shows the server's GPU-offline refusal and removes drafts on request", async () => {
  vi.mocked(getBatch).mockResolvedValue(state);
  vi.mocked(getGpuStatus).mockResolvedValue(online);
  vi.mocked(sendBatch).mockRejectedValue(new GpuOfflineError("GPU offline: https://pod.example", offline.endpoints));
  vi.mocked(discardDraft).mockResolvedValue({ ...state, drafts: [state.drafts[0]] });
  render(<BatchTray projectId="prj_1" shotTitles={{ sht_1: "Corridor", sht_2: "Door" }} />);

  const send = await screen.findByRole("button", { name: "Send 1 to GPU" });
  await waitFor(() => expect((send as HTMLButtonElement).disabled).toBe(false));
  fireEvent.click(send);
  expect(await screen.findByRole("alert")).toHaveProperty("textContent", "GPU offline: https://pod.example");
  expect((screen.getByRole("button", { name: "Send 1 to GPU" }) as HTMLButtonElement).disabled).toBe(true);

  fireEvent.click(screen.getByRole("button", { name: /Batch · 2 staged/ }));
  vi.mocked(getBatch).mockResolvedValue({ ...state, drafts: [state.drafts[0]] });
  fireEvent.click(screen.getByRole("button", { name: "Remove Door from batch" }));
  await waitFor(() => expect(discardDraft).toHaveBeenCalledWith("prj_1", "job_b"));
  expect(await screen.findByRole("button", { name: /Batch · 1 staged/ })).toBeTruthy();
});

it("redo sends notes, an edited prompt and the batch choice", async () => {
  vi.mocked(redoJob).mockResolvedValue({ job: draft("job_new", "job", null), sent: false, send_error: null });
  const staged = vi.fn();
  render(<RedoButton jobId="job_old" projectId="prj_1" prompt="a portrait" onStaged={staged} />);

  fireEvent.click(screen.getByRole("button", { name: "Redo" }));
  fireEvent.change(screen.getByPlaceholderText(/warmer light/), { target: { value: "softer light" } });
  fireEvent.change(screen.getByDisplayValue("a portrait"), { target: { value: "a portrait at dusk" } });
  fireEvent.click(screen.getByRole("button", { name: "Add redo to batch" }));

  await waitFor(() => expect(redoJob).toHaveBeenCalledWith("job_old", {
    notes: "softer light", prompt: "a portrait at dusk", new_seed: true, send_now: false,
  }));
  expect(staged).toHaveBeenCalled();
  expect(await screen.findByText("Redo added to the batch.")).toBeTruthy();
});

it("redo reports when the job was staged but the GPU refused it", async () => {
  vi.mocked(redoJob).mockResolvedValue({
    job: draft("job_new", "job", null), sent: false,
    send_error: { code: "gpu_offline", message: "GPU offline: https://pod.example" },
  });
  render(<RedoButton jobId="job_old" projectId="prj_1" />);

  fireEvent.click(screen.getByRole("button", { name: "Redo" }));
  fireEvent.click(screen.getByLabelText(/Send to the GPU now/));
  fireEvent.click(screen.getByRole("button", { name: "Redo now" }));

  expect(await screen.findByText(/Staged in the batch, but not sent: GPU offline/)).toBeTruthy();
  expect(vi.mocked(redoJob).mock.calls[0][1]).toMatchObject({ send_now: true });
});

it("picks up jobs staged elsewhere when the page announces a batch change", async () => {
  const { announceBatchChanged } = await vi.importActual<typeof import("./api")>("./api");
  vi.mocked(getBatch).mockResolvedValue({ ...state, drafts: [] });
  vi.mocked(getGpuStatus).mockResolvedValue(online);
  render(<BatchTray projectId="prj_1" />);
  expect(await screen.findByRole("button", { name: /Batch · 0 staged/ })).toBeTruthy();

  vi.mocked(getBatch).mockResolvedValue(state);
  announceBatchChanged("prj_other");
  announceBatchChanged("prj_1");

  expect(await screen.findByRole("button", { name: /Batch · 2 staged/ })).toBeTruthy();
});
