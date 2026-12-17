import { ShotWorkspacePage } from "../shot-workspace/ShotWorkspacePage";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  layoutPreviewUrl,
  type Shot,
} from "../../shared/api/types";
import { ResizableWorkspace } from "../../shared/components/ResizableWorkspace";
import { Markdown } from "../../shared/components/Markdown";
import { useProject } from "../../shared/project/ProjectContext";
import type { SegmentSelection } from "../music/api";
import { SongTransport } from "../music/SongTransport";
import { ShotWorkspace } from "./ShotWorkspace";
import { ModelRequests } from "./ModelRequests";
import { ContextUsagePanel } from "./ContextUsage";
import { ContextCompaction } from "./ContextCompaction";
import { MobileShotDrawer } from "./MobileShotDrawer";
import { BatchTray } from "../batch/BatchTray";
import { announceBatchChanged } from "../batch/api";
import { continuationFocus } from "./VideoContextPanel";
import { notifyLibraryChanged } from "../library/libraryChanges";
import {
  cancelDirectorChatSession,
  DirectorChatError,
  chatWithDirectorStream,
  getDirectorChatHistory,
  getDirectorChatSession,
  getDirectorModel,
  getDirectorVramStatus,
  getProject,
  setDirectorModel,
  type ActorReview,
  type ChatMessage,
  type PromptRetryRequest,
  type ContextUsage,
  type DirectorChatSessionStatus,
} from "./api";
import {
  generationStatusText,
  type DirectorVramStatus,
} from "./generationStatus";

const MAX_CHAT_IMAGES = 4;
const MAX_CHAT_IMAGE_BYTES = 20 * 1024 * 1024;
const CHAT_IMAGE_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
const IDLE_CHAT_SESSION: DirectorChatSessionStatus = {
  active: false,
  session_id: null,
  started_at: null,
};

interface PendingChatImage {
  file: File;
  previewUrl: string;
}

function layoutChatEntries(shot: Shot) {
  const layouts = shot.layout_refs;
  if (layouts.length) {
    const submittedLayoutAssets = new Set(
      shot.refs
        .filter((ref) => ref.role === "layout_ref_frame")
        .map((ref) => ref.asset_id),
    );
    if (submittedLayoutAssets.size === 0 && shot.layout_asset_id) {
      submittedLayoutAssets.add(shot.layout_asset_id);
    }
    return layouts.flatMap((layout) => {
      if (!layout.asset_id) return [];
      if (!submittedLayoutAssets.has(layout.asset_id)) return [];
      if (layout.review_status === "reject") return [];
      if (layout.superseded_by) return [];
      const url = layoutPreviewUrl(layout.asset_id);
      return url
        ? [{ key: `${layout.id}:${layout.asset_id}`, assetId: layout.asset_id, url, purpose: layout.purpose }]
        : [];
    });
  }
  if (!shot.layout_asset_id) return [];
  const url = layoutPreviewUrl(shot.layout_asset_id);
  return url ? [{ key: `legacy:${shot.layout_asset_id}`, assetId: shot.layout_asset_id, url, purpose: "reference frame" }] : [];
}

function visibleChatImages(images: ChatMessage["images"], shots: Shot[]) {
  return (images ?? []).filter((image) => {
    if (!image.shot_id || !image.url.includes("/api/files/library/layouts/")) {
      return true;
    }
    const shot = shots.find((candidate) => candidate.id === image.shot_id);
    if (!shot) return false;
    return layoutChatEntries(shot).some((entry) => entry.url === image.url);
  });
}

function ChatImageCard({
  url,
  caption,
  onOpen,
}: {
  url: string;
  caption?: string;
  onOpen: (url: string) => void;
}) {
  const [failed, setFailed] = useState(false);
  if (failed) return null;
  return (
    <button
      type="button"
      className="chat-image-btn"
      onClick={() => onOpen(url)}
      title={caption || "preview"}
    >
      <img
        src={url}
        alt={caption || "layout"}
        onError={() => setFailed(true)}
      />
      {caption ? <span className="chat-image-cap">{caption}</span> : null}
    </button>
  );
}

function shouldPollShot(shot: Shot): boolean {
  if (["failed", "blocked"].includes(shot.status)) return false;
  const unresolvedLayout = shot.layout_refs.some(
    (layout) =>
      Boolean(layout.job_id) &&
      !layout.asset_id &&
      layout.job_status !== "failed" &&
      layout.job_status !== "cancelled",
  );
  if (shot.layout_refs.length) {
    // A Layout collection owns reference-frame lifecycle. Shot status still drives
    // unrelated planning/H3 work, but cannot keep a terminal Layout polling.
    return unresolvedLayout || ["planning", "queued", "running"].includes(shot.status);
  }
  return ["planning", "ref_frame_pending", "queued", "running"].includes(shot.status);
}

function JsonModeDirectorNotice() {
  return (
    <main className="workspace">
      <section className="panel">
        <h2>Director</h2>
        <p>This project bypasses the local Director Agent</p>
        <p className="muted">
          Use the Production tab to import storyboard JSON and submit shots directly to H3.
        </p>
      </section>
    </main>
  );
}

/**
 * Chat-first Director: natural language + optional short command chips.
 * Shot cards on the right show layout previews and refresh with project state.
 */
export interface DirectorChatRequest {
  id: string;
  projectId: string;
  message: string;
}

export function DirectorPage({
  active = true,
  chatOnly = false,
  mobile = false,
  requestedMessage = null,
  segmentSelection,
}: {
  active?: boolean;
  chatOnly?: boolean;
  mobile?: boolean;
  requestedMessage?: DirectorChatRequest | null;
  segmentSelection?: SegmentSelection;
} = {}) {
  const { project } = useProject();
  if (project?.authoring_mode === "shot_workspace") return <ShotWorkspacePage desktopOutput={!mobile} />;
  if (project?.mode === "json_production") {
    return <JsonModeDirectorNotice />;
  }
  return (
    <DirectorAgentWorkspace
      active={active}
      chatOnly={chatOnly}
      mobile={mobile}
      requestedMessage={requestedMessage}
      segmentSelection={segmentSelection}
    />
  );
}

function DirectorAgentWorkspace({
  active,
  chatOnly,
  mobile,
  requestedMessage,
  segmentSelection: providedSelection,
}: {
  active: boolean;
  chatOnly: boolean;
  mobile: boolean;
  requestedMessage: DirectorChatRequest | null;
  segmentSelection?: SegmentSelection;
}) {
  const { projectId, project, refreshProjects, createAndSelect } = useProject();
  const [musicSelection, setMusicSelection] = useState<SegmentSelection | undefined>();
  const segmentSelection = providedSelection ?? (project?.mode === "mv" ? musicSelection : undefined);
  const [shots, setShots] = useState<Shot[]>([]);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [proposalEdit, setProposalEdit] = useState<{ id: string; text: string } | null>(null);
  const [draft, setDraft] = useState("");
  const [pendingDocs, setPendingDocs] = useState<File[]>([]);
  const [pendingImages, setPendingImages] = useState<PendingChatImage[]>([]);
  const [selectedShotId, setSelectedShotId] = useState<string | null>(null);
  const [videoContextFocusId, setVideoContextFocusId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pollError, setPollError] = useState<string | null>(null);
  const [vramPollError, setVramPollError] = useState<string | null>(null);
  const [vramStatus, setVramStatus] = useState<DirectorVramStatus | null>(null);
  const [clockNow, setClockNow] = useState(() => new Date());
  const [busy, setBusy] = useState(false);
  const [lightbox, setLightbox] = useState<string | null>(null);
  const [liveStatus, setLiveStatus] = useState<string[]>([]);
  const [liveRuntime, setLiveRuntime] = useState("");
  const [liveThink, setLiveThink] = useState("");
  const [liveTokens, setLiveTokens] = useState("");
  const [contextUsage, setContextUsage] = useState<ContextUsage[]>([]);
  const [compactingContext, setCompactingContext] = useState(false);
  const [llmModel, setLlmModel] = useState<string>("");
  const [llmOptions, setLlmOptions] = useState<string[]>([]);
  const [llmProvider, setLlmProvider] = useState("LLM provider");
  const [llmReachable, setLlmReachable] = useState(false);
  const [llmBusy, setLlmBusy] = useState(false);
  const [chatSession, setChatSession] = useState<DirectorChatSessionStatus>(IDLE_CHAT_SESSION);
  const [loadedProjectId, setLoadedProjectId] = useState<string | null>(null);
  const chatAbortRef = useRef<AbortController | null>(null);
  const usageProjectRef = useRef(projectId);
  const toolRefreshTimer = useRef<number | null>(null);
  usageProjectRef.current = projectId;
  const chatLogRef = useRef<HTMLDivElement | null>(null);
  const seenLayouts = useRef<Set<string>>(new Set());
  const shotRevision = useRef(0);
  const handledRequestId = useRef<string | null>(null);
  const generationLocked = vramStatus?.chat_locked === true;
  const chatActive = chatSession.active;
  const attachmentsLocked = busy || compactingContext || generationLocked || chatActive;
  const chatDisabled = attachmentsLocked || !llmModel;

  const [draggingFiles, setDraggingFiles] = useState(false);
  const firstUpload = useRef(false);
  const addAttachments = (files: FileList | null) => {
    if (!files?.length || attachmentsLocked) return;
    const incoming = Array.from(files);
    const isMarkdown = (file: File) => /\.(md|markdown)$/i.test(file.name);
    const docs = [...pendingDocs, ...incoming.filter(isMarkdown)];
    const images = incoming.filter(file => !isMarkdown(file));
    const invalid = images.find(file => !CHAT_IMAGE_TYPES.has(file.type) || file.size > MAX_CHAT_IMAGE_BYTES);
    if (invalid) {
      setError(CHAT_IMAGE_TYPES.has(invalid.type)
        ? `${invalid.name} exceeds the 20 MB image limit.`
        : `${invalid.name} is unsupported. Choose Markdown, JPG, PNG, or WebP.`);
    } else if (docs.some(file => !file.size)) {
      setError("Choose a non-empty .md or .markdown file.");
    } else if (docs.length > 4 || docs.reduce((size, file) => size + file.size, 0) > 128 * 1024) {
      setError("Attach up to 4 Markdown files (128 KiB total).");
    } else if (pendingImages.length + images.length > MAX_CHAT_IMAGES) {
      setError(`Director chat accepts at most ${MAX_CHAT_IMAGES} images.`);
    } else {
      setError(null);
      setPendingDocs(docs);
      setPendingImages([...pendingImages, ...images.map(file => ({ file, previewUrl: URL.createObjectURL(file) }))]);
    }
  };

  const removeChatImage = (index: number) => {
    setPendingImages((current) => {
      const removed = current[index];
      if (removed) URL.revokeObjectURL(removed.previewUrl);
      return current.filter((_, candidateIndex) => candidateIndex !== index);
    });
  };

  const replaceShots = useCallback((nextShots: Shot[]) => {
    shotRevision.current += 1;
    setShots(nextShots);
  }, []);

  useEffect(() => {
    setSelectedShotId((current) =>
      current && shots.some((shot) => shot.id === current)
        ? current
        : shots[0]?.id ?? null,
    );
  }, [shots]);

  const loadLlmModels = useCallback(async () => {
    try {
      const st = await getDirectorModel();
      setLlmModel(st.model || "");
      setLlmProvider(st.provider || "LLM provider");
      setLlmReachable(st.reachable !== false);
      setLlmOptions([...(st.available || [])]);
    } catch {
      setLlmReachable(false);
      setLlmOptions([]);
    }
  }, []);

  useEffect(() => {
    void loadLlmModels();
  }, [loadLlmModels]);

  const refreshVramStatus = useCallback(async () => {
    try {
      const status = await getDirectorVramStatus();
      setVramStatus(status);
      setClockNow(new Date());
      setVramPollError(null);
    } catch (cause) {
      setVramPollError(
        `Could not refresh generation status: ${cause instanceof Error ? cause.message : String(cause)}`,
      );
    }
  }, []);

  useEffect(() => {
    if (!projectId) {
      setVramStatus(null);
      setVramPollError(null);
      return;
    }
    void refreshVramStatus();
    const timer = window.setInterval(() => void refreshVramStatus(), 2500);
    return () => window.clearInterval(timer);
  }, [projectId, refreshVramStatus]);

  useEffect(() => {
    if (!generationLocked) return;
    const timer = window.setInterval(() => setClockNow(new Date()), 1000);
    return () => window.clearInterval(timer);
  }, [generationLocked]);

  const onChangeLlm = async (model: string) => {
    if (!model || model === llmModel) return;
    setLlmBusy(true);
    setError(null);
    try {
      const st = await setDirectorModel(model, true);
      setLlmModel(st.model);
      setContextUsage([]);
      if (st.available?.length) setLlmOptions(st.available);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLlmBusy(false);
    }
  };

  const loadProject = useCallback(async (id: string) => {
    const detail = await getProject(id);
    replaceShots(detail.shots);
    return detail;
  }, [replaceShots]);

  useEffect(() => {
    setProposalEdit(null);
    seenLayouts.current = new Set();
    if (projectId && firstUpload.current) {
      // The first attachment turn already owns the composer and optimistic messages.
      firstUpload.current = false;
      setLoadedProjectId(projectId);
      return;
    }
    setPendingDocs([]);
    setPendingImages([]);
    setLoadedProjectId(null);
    setContextUsage([]);
    setChatSession(IDLE_CHAT_SESSION);
    if (!projectId) {
      replaceShots([]);
      setMessages([
        {
          role: "assistant",
          content:
            "Drop Markdown or images here. Send creates a project named after the first file and asks the Director to review it.",
        },
      ]);
      return;
    }
    setBusy(true);
    setError(null);
    setPollError(null);
    Promise.all([
      loadProject(projectId),
      getDirectorChatHistory(projectId).catch(() => []),
      getDirectorChatSession(projectId),
    ])
      .then(([d, savedMessages, session]) => {
        const entries = d.shots.flatMap((shot) => layoutChatEntries(shot).map((entry) => ({ shot, entry })));
        for (const { entry } of entries) {
          seenLayouts.current.add(entry.key);
        }
        setMessages(savedMessages.length ? savedMessages : [
            {
              role: "assistant",
              content:
                `Working on **${d.project.name}**.\n` +
                (d.shots.length
                  ? `${d.shots.length} shot${d.shots.length === 1 ? "" : "s"} planned. Ask about progress, revise an idea, generate reference frames, or write an H3 prompt.`
                  : `The script is about ${(d.project.script_text || "").length} characters long. Send me the story or ask me to plan the shots.`),
              images: entries.map(({ shot, entry }) => ({
                url: entry.url,
                caption: `${shot.title} · ${entry.purpose}`,
                shot_id: shot.id,
              })),
            },
          ]);
        setChatSession(session);
        if (session.active) {
          setLiveRuntime("LLM busy — response is still running");
        }
        setLoadedProjectId(projectId);
      })
      .catch((e) => setError(e instanceof Error ? e.message : String(e)))
      .finally(() => setBusy(false));
  }, [projectId, loadProject, replaceShots]);

  useEffect(() => {
    if (!projectId || !chatActive) return;
    let disposed = false;
    const poll = async () => {
      try {
        const session = await getDirectorChatSession(projectId);
        if (disposed) return;
        if (session.active) {
          setChatSession(session);
          setLiveRuntime("LLM busy — response is still running");
          return;
        }
        setChatSession(IDLE_CHAT_SESSION);
        setLiveStatus([]);
        setLiveRuntime("");
        setLiveThink("");
        setLiveTokens("");
        const [savedMessages] = await Promise.all([
          getDirectorChatHistory(projectId),
          loadProject(projectId),
          refreshProjects(),
        ]);
        notifyLibraryChanged();
        announceBatchChanged(projectId);
        if (!disposed) setMessages(savedMessages);
      } catch (cause) {
        if (!disposed) {
          setPollError(
            `Could not refresh Director response status: ${cause instanceof Error ? cause.message : String(cause)}`,
          );
        }
      }
    };
    const timer = window.setInterval(() => void poll(), 1500);
    return () => {
      disposed = true;
      window.clearInterval(timer);
    };
  }, [chatActive, loadProject, projectId, refreshProjects]);

  // Poll while jobs run; when a new layout appears, push it into the chat
  useEffect(() => {
    if (!projectId) return;
    const active = shots.some(shouldPollShot);
    if (!active) return;
    const t = window.setInterval(() => {
      const revisionAtRequest = shotRevision.current;
      getProject(projectId)
        .then((d) => {
          if (revisionAtRequest !== shotRevision.current) return;
          replaceShots(d.shots);
          setPollError(null);
          const fresh = d.shots.flatMap((shot) =>
            layoutChatEntries(shot)
              .filter((entry) => !seenLayouts.current.has(entry.key))
              .map((entry) => ({ shot, entry })),
          );
          if (fresh.length) {
            for (const { entry } of fresh) {
              seenLayouts.current.add(entry.key);
            }
            setMessages((m) => [
              ...m,
              {
                role: "assistant",
                content: `Reference frame${fresh.length === 1 ? " is" : "s are"} ready for review: ${fresh.map(({ shot, entry }) => `${shot.title} (${entry.purpose})`).join(", ")}`,
                images: fresh.map(({ shot, entry }) => ({
                  url: entry.url,
                  caption: `${shot.title} · ${entry.purpose}`,
                  shot_id: shot.id,
                })),
              },
            ]);
          }
        })
        .catch((cause) => {
          setPollError(`Could not refresh Layout status: ${cause instanceof Error ? cause.message : String(cause)}`);
        });
    }, 2500);
    return () => window.clearInterval(t);
  }, [projectId, replaceShots, shots]);

  useEffect(() => {
    const log = chatLogRef.current;
    if (log) log.scrollTop = log.scrollHeight;
  }, [messages, busy, liveStatus, liveRuntime, liveThink, liveTokens]);

  const send = async (text?: string, options?: { preserveComposer?: boolean; promptRetry?: PromptRetryRequest; actorReview?: ActorReview }) => {
    const preserveComposer = options?.preserveComposer === true;
    const typedMessage = (text ?? draft).trim();
    const message = typedMessage || (pendingDocs.length ? "Please review the attached files." : pendingImages.length ? "Please analyze the attached image(s)." : "");
    if (!message || chatDisabled) return;
    let targetId = projectId;
    if (!targetId && !preserveComposer && (pendingDocs.length || pendingImages.length)) {
      setBusy(true);
      setError(null);
      try {
        const source = pendingDocs[0] ?? pendingImages[0].file;
        const name = source.name.replace(/\.[^.]+$/, "").trim().slice(0, 80) || "Chat Project";
        // createAndSelect can update the active project before its promise resolves.
        firstUpload.current = true;
        const created = await createAndSelect(name, "");
        targetId = created.id;
        setMessages([]);
      } catch (e) {
        firstUpload.current = false;
        setError(e instanceof Error ? e.message : String(e));
        setBusy(false);
        return;
      }
    }
    if (!targetId) {
      setBusy(true);
      setError(null);
      try {
        const name =
          message.length < 40 && !message.includes("\n")
            ? message
            : message.split("\n")[0].slice(0, 40) || "Chat Project";
        const script = message.length >= 40 || message.includes("\n") ? message : "";
        const p = await createAndSelect(name, script);
        setMessages((m) => [
          ...m,
          { role: "user", content: message },
          {
            role: "assistant",
            content: script
              ? `Created **${p.name}** and saved the script. Ask me to plan the shots when you are ready.`
              : `Created **${p.name}**. Send me the story or script to get started.`,
          },
        ]);
        setDraft("");
        await refreshProjects();
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        setBusy(false);
      }
      return;
    }

    const outgoingDraft = draft;
    const outgoingImages = preserveComposer ? [] : [...pendingImages];
    const outgoingDocs = preserveComposer ? [] : pendingDocs;
    const attachments = [...outgoingImages.map(image => image.file), ...outgoingDocs];
    const optimisticMessageId = `director-local-${Date.now()}-${Math.random()}`;
    if (!preserveComposer) setDraft("");
    const requestMessage = message;
    setContextUsage([]);
    if (!preserveComposer) {
      setPendingImages([]);
      setPendingDocs([]);
    }
    setMessages((m) => [
      ...m,
      {
        id: optimisticMessageId,
        role: "user",
        content: message,
        documents: outgoingDocs.map(file => ({ name: file.name })),
        images: outgoingImages.map((image) => ({
          url: image.previewUrl,
          caption: image.file.name,
        })),
      },
    ]);
    setBusy(true);
    setError(null);
    setLiveStatus([]);
    setLiveRuntime("");
    setLiveThink("");
    setLiveTokens("");
    const controller = new AbortController();
    chatAbortRef.current = controller;
    setChatSession({
      active: true,
      session_id: null,
      started_at: new Date().toISOString(),
    });
    let shotsSynced = false;
    try {
      const handlers = {
        onRequestSaved: (id: string) => {
          setMessages(current => current.map(entry => entry.id === optimisticMessageId
            ? { ...entry, requestId: id, has_requests: true, requestVersion: (entry.requestVersion ?? 0) + 1 }
            : entry));
        },
        onContextUsage: (usage: ContextUsage) => {
          if (chatAbortRef.current !== controller || controller.signal.aborted || usageProjectRef.current !== targetId) return;
          setContextUsage((calls) => {
            const existing = calls.findIndex((call) => call.call_id === usage.call_id);
            return (existing < 0 ? [...calls, usage] : calls.map((call, index) => index === existing ? usage : call)).slice(-64);
          });
        },
        onStatus: (t: string) => setLiveStatus((s) => [...s.slice(-40), t]),
        onRuntime: (t: string) => setLiveRuntime(t),
        onThink: (t: string) => setLiveThink((prev) => prev + t),
        onToken: (t: string) => setLiveTokens((prev) => prev + t),
        onTool: (t: string) => {
          setLiveStatus((s) => [...s.slice(-40), t]);
          // A tool may have saved Shots or assets mid-turn; show them before the reply ends.
          if (toolRefreshTimer.current !== null) return;
          toolRefreshTimer.current = window.setTimeout(() => {
            toolRefreshTimer.current = null;
            if (chatAbortRef.current !== controller || usageProjectRef.current !== targetId) return;
            void loadProject(targetId).catch(() => undefined);
            notifyLibraryChanged();
            // Director tools may have staged Layouts, Actors or videos in the batch.
            announceBatchChanged(targetId);
          }, 400);
        },
      };
      const res = options?.actorReview
        ? await chatWithDirectorStream(targetId, requestMessage, [], handlers, [], controller.signal, undefined, undefined, options.actorReview)
        : options?.promptRetry
        ? await chatWithDirectorStream(targetId, requestMessage, [], handlers, [], controller.signal, options.promptRetry)
        : segmentSelection
        ? await chatWithDirectorStream(targetId, requestMessage, [], handlers, attachments, controller.signal, undefined, segmentSelection)
        : await chatWithDirectorStream(targetId, requestMessage, [], handlers, attachments, controller.signal);
      setProposalEdit(null);
      const images = (res.images || []).filter((img) => img.url);
      for (const img of images) {
        const sid = img.shot_id;
        if (sid) {
          const sh = res.shots.find((s) => s.id === sid);
          if (sh) {
            for (const entry of layoutChatEntries(sh)) {
              if (entry.url === img.url) seenLayouts.current.add(entry.key);
            }
          }
        }
      }
      setMessages((m) => [
        ...m,
        {
          role: "assistant",
          content: res.reply,
          images: images.length ? images : undefined,
          thinking: (res.thinking || "").trim() || undefined,
          steps: res.steps?.length ? res.steps : undefined,
          actor_proposal_id: res.actor_proposal_id,
          prompt_retry: res.prompt_retry,
        },
      ]);
      replaceShots(res.shots);
      shotsSynced = true;
      const focus = continuationFocus(res.actions || [], res.shots);
      if (focus) {
        setSelectedShotId(focus);
        setVideoContextFocusId(focus);
      }
      await refreshProjects();
    } catch (e) {
      if (
        controller.signal.aborted
        || (e instanceof DOMException && e.name === "AbortError")
      ) {
        return;
      }
      if (e instanceof DirectorChatError && ["GPU_GENERATION_ACTIVE", "INVALID_ATTACHMENT"].includes(e.code)) {
        if (e.code === "INVALID_ATTACHMENT") setError(e.message);
        if (!preserveComposer) {
          setDraft(outgoingDraft);
          setPendingImages(outgoingImages);
          setPendingDocs(outgoingDocs);
        }
        setMessages((current) => current.filter((message) => message.id !== optimisticMessageId));
        void refreshVramStatus();
        return;
      }
      const err = e instanceof Error ? e.message : String(e);
      setError(err);
      setMessages((m) => [
        ...m,
        {
          role: "assistant",
          content: `Something went wrong: ${err}`,
        },
      ]);
    } finally {
      if (chatAbortRef.current === controller) {
        chatAbortRef.current = null;
      }
      if (toolRefreshTimer.current !== null) {
        window.clearTimeout(toolRefreshTimer.current);
        toolRefreshTimer.current = null;
      }
      // Failed or cancelled turns can still have saved Shots or Actors before stopping.
      if (!shotsSynced && usageProjectRef.current === targetId) void loadProject(targetId).catch(() => undefined);
      notifyLibraryChanged();
      // The turn may have staged jobs after the last tool refresh ran (or was cancelled above).
      announceBatchChanged(targetId);
      if (usageProjectRef.current === targetId) {
        setContextUsage((calls) => calls.map((call) => call.status === "running"
          ? { ...call, status: controller.signal.aborted ? "cancelled" : "failed" }
          : call));
      }
      setChatSession(IDLE_CHAT_SESSION);
      setBusy(false);
      setLiveStatus([]);
      setLiveRuntime("");
      setLiveThink("");
      setLiveTokens("");
    }
  };

  const cancelChat = async () => {
    if (!projectId || !chatActive || llmBusy) return;
    setLlmBusy(true);
    setError(null);
    try {
      chatAbortRef.current?.abort();
      await cancelDirectorChatSession(projectId);
      setChatSession(IDLE_CHAT_SESSION);
      setMessages(await getDirectorChatHistory(projectId));
      setLiveStatus([]);
      setLiveRuntime("");
      setLiveThink("");
      setLiveTokens("");
      setBusy(false);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setLlmBusy(false);
    }
  };

  useEffect(() => {
    if (
      !requestedMessage
      || requestedMessage.projectId !== projectId
      || loadedProjectId !== projectId
      || chatDisabled
      || handledRequestId.current === requestedMessage.id
    ) return;
    handledRequestId.current = requestedMessage.id;
    void send(requestedMessage.message);
  }, [requestedMessage, projectId, loadedProjectId, chatDisabled]); // eslint-disable-line react-hooks/exhaustive-deps

  const updateShot = (updated: Shot) => {
    shotRevision.current += 1;
    setShots((current) => current.map((shot) => shot.id === updated.id ? updated : shot));
  };

  const chips = [
    { label: "Project status", text: "status" },
    { label: "Plan shots", text: "plan" },
    {
      label: "Discuss Layouts",
      text: "I want to discuss whether any shots would benefit from optional Layout studies. Ask what visual states I want before proposing sources. Do not queue generation yet.",
    },
  ];
  const selectedShotIndex = Math.max(0, shots.findIndex((shot) => shot.id === selectedShotId));
  const selectedShot = shots[selectedShotIndex] ?? null;

  const chatPanel = (
    <section className={`panel director-chat-panel${draggingFiles ? " dragging-files" : ""}`}
      onDragOver={event => {
        if (!event.dataTransfer.types.includes("Files")) return;
        event.preventDefault();
        event.dataTransfer.dropEffect = attachmentsLocked ? "none" : "copy";
        setDraggingFiles(!attachmentsLocked);
      }}
      onDragLeave={event => {
        if (!(event.relatedTarget instanceof Node && event.currentTarget.contains(event.relatedTarget))) {
          setDraggingFiles(false);
        }
      }}
      onDrop={event => {
        setDraggingFiles(false);
        if (!event.dataTransfer.files.length) return;
        event.preventDefault();
        addAttachments(event.dataTransfer.files);
      }}>
        {draggingFiles && <div className="chat-drop-hint">Drop Markdown or images to attach</div>}
        <div className="director-chat-header workspace-panel-header">
          <div className="director-chat-header-row">
            <div className="director-identity">
              <img
                className="director-agent-mascot"
                src="/director-agent-shot-board.png"
                alt="Director Agent holding a shot board"
              />
              <div>
                <h2>Director</h2>
                {!projectId ? (
                  <p className="project-scope-hint">
                    Attach files or type a project name to get started
                  </p>
                ) : null}
              </div>
            </div>
            <div className="director-runtime-controls">
              <label className="director-model-picker inline-model-picker">
                <span className="muted tiny">LLM</span>
                <select
                  value={llmOptions.length ? llmModel : ""}
                  disabled={chatDisabled || llmBusy || llmOptions.length === 0}
                  onChange={(e) => void onChangeLlm(e.target.value)}
                  title={`${llmProvider} model used for Director chat and shot planning`}
                >
                  {llmOptions.length === 0 ? (
                    <option value="">{llmReachable ? "No models available" : `${llmProvider} unavailable`}</option>
                  ) : (
                    <>
                      {llmModel && !llmOptions.includes(llmModel) ? (
                        <option value={llmModel} disabled>{llmModel} (not available)</option>
                      ) : null}
                      {llmOptions.map((m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      ))}
                    </>
                  )}
                </select>
              </label>
              <ContextUsagePanel calls={contextUsage} compact={mobile}>
                {projectId ? <ContextCompaction key={projectId} projectId={projectId}
                  disabled={busy || generationLocked || chatActive || llmBusy || !llmModel}
                  onBusyChange={setCompactingContext} /> : null}
              </ContextUsagePanel>
            </div>
          </div>
        </div>

        {mobile && !chatOnly ? (
          <MobileShotDrawer
            shots={shots}
            onOpenImage={setLightbox}
            focusShotId={videoContextFocusId}
            onShotUpdated={updateShot}
          />
        ) : null}

        {error ? <div className="banner error">{error}</div> : null}
        {pollError ? <div className="banner error" role="alert" aria-live="polite">{pollError}</div> : null}
        {vramPollError ? <div className="banner error" role="alert" aria-live="polite">{vramPollError}</div> : null}

        {projectId ? (
          <BatchTray
            projectId={projectId}
            shotTitles={Object.fromEntries(shots.map((shot) => [shot.id, shot.title]))}
            onChanged={() => {
              void loadProject(projectId).catch(() => undefined);
              notifyLibraryChanged();
            }}
          />
        ) : null}

        {generationLocked && vramStatus ? (
          <div className="director-generation-status" role="status" aria-live="polite">
            <span className="director-generation-dot" aria-hidden="true" />
            <span>{generationStatusText(vramStatus, clockNow)}</span>
          </div>
        ) : null}

        <div className="chat-log" ref={chatLogRef}>
          {messages.map((m, i) => {
            const images = visibleChatImages(m.images, shots);
            const proposalId = m.role === "assistant" && i === messages.length - 1 && loadedProjectId === projectId
              ? m.actor_proposal_id : null;
            const edit = proposalId && proposalEdit?.id === proposalId ? proposalEdit : null;
            const canRetryPrompt = m.role === "assistant"
              && i === messages.length - 1
              && !!m.prompt_retry;
            return (
              <div
                key={m.id || i}
                className={`chat-bubble ${m.role === "user" ? "user" : "assistant"}`}
              >
              <div className="chat-role">{m.role === "user" ? "You" : "Director"}</div>
              {m.steps?.length ? (
                <details className="chat-trace" open={false}>
                  <summary>Process ({m.steps.length})</summary>
                  <ol className="chat-steps">
                    {m.steps.map((s, j) => (
                      <li key={j}>{s}</li>
                    ))}
                  </ol>
                </details>
              ) : null}
              {m.thinking ? (
                <details className="chat-think" open={false}>
                  <summary>Reasoning</summary>
                  <pre className="chat-think-body">{m.thinking}</pre>
                </details>
              ) : null}
              {edit ? (
                <textarea
                  autoFocus
                  aria-label="Edit actor proposal"
                  className="chat-proposal-editor"
                  value={edit.text}
                  onChange={e => setProposalEdit({ ...edit, text: e.target.value })}
                />
              ) : m.role === "assistant"
                ? <Markdown className="chat-content" text={m.content} />
                : <div className="chat-content">{m.content}</div>}
              {proposalId && (
                <div className="chat-message-actions">
                  <button
                    type="button"
                    className="prompt-retry-button"
                    disabled={chatDisabled || (edit !== null && !edit.text.trim())}
                    onClick={() => void send(edit ? edit.text : "Approve", {
                      preserveComposer: true,
                      actorReview: { proposal_id: proposalId, action: edit ? "modify" : "approve" },
                    })}
                  >
                    {edit ? "Submit" : "Approve"}
                  </button>
                  <button
                    type="button"
                    className="prompt-retry-button"
                    disabled={chatDisabled}
                    onClick={() => setProposalEdit(edit ? null : { id: proposalId, text: m.content })}
                  >
                    {edit ? "Cancel" : "Modify"}
                  </button>
                </div>
              )}
              {m.documents?.map((doc, index) => (
                <div className="chat-doc-name" key={index}>MD · {doc.name}</div>
              ))}
              {projectId && m.has_requests && (m.requestId || m.id) ? (
                <ModelRequests projectId={projectId} messageId={(m.requestId || m.id)!} version={m.requestVersion} />
              ) : null}
              {canRetryPrompt ? (
                <div className="chat-message-actions">
                  <button
                    type="button"
                    className="prompt-retry-button"
                    disabled={chatDisabled}
                    onClick={() => void send("Retry prompt", { preserveComposer: true, promptRetry: m.prompt_retry ?? undefined })}
                  >
                    Retry prompt
                  </button>
                </div>
              ) : null}
              {images.length ? (
                <div className="chat-images">
                  {images.map((img, j) => (
                    <ChatImageCard
                      key={j}
                      url={img.url}
                      caption={img.caption}
                      onOpen={setLightbox}
                    />
                  ))}
                </div>
              ) : null}
              </div>
            );
          })}
          {busy || chatActive ? (
            <div className="chat-bubble assistant live">
              <div className="chat-role">Director · Working</div>
              {liveStatus.length ? (
                <div className="chat-trace open">
                  <div className="chat-trace-label">Process</div>
                  <ol className="chat-steps">
                    {liveStatus.map((s, j) => (
                      <li key={j}>{s}</li>
                    ))}
                  </ol>
                </div>
              ) : !liveRuntime ? (
                <div className="chat-content muted">Connecting…</div>
              ) : null}
              {liveRuntime ? (
                <div className="chat-runtime" aria-live="polite">
                  <div className="chat-trace-label">Runtime</div>
                  <div>{liveRuntime}</div>
                </div>
              ) : null}
              {liveThink ? (
                <div className="chat-think open">
                  <div className="chat-trace-label">Reasoning</div>
                  <pre className="chat-think-body">{liveThink}</pre>
                </div>
              ) : null}
              {liveTokens ? (
                <Markdown className="chat-content draft-tokens" text={liveTokens} />
              ) : null}
            </div>
          ) : null}
        </div>

        {!chatOnly ? <div className="chat-chips">
          {chips.map((c) => (
            <button
              key={c.label}
              type="button"
              className="mode-chip"
              disabled={chatDisabled}
              onClick={() => void send(c.text)}
            >
              {c.label}
            </button>
          ))}
          {selectedShot ? (
            <button
              type="button"
              className="mode-chip prompt-shortcut"
              disabled={chatDisabled}
              onClick={() => void send(`Write the H3 prompt for shot ${selectedShotIndex + 1}`)}
            >
              Write H3 prompt · Shot {String(selectedShotIndex + 1).padStart(2, "0")}
            </button>
          ) : null}
        </div> : null}

        {pendingDocs.length ? (
          <div className="chat-attachment-tray" aria-label="Attached Markdown">
            {pendingDocs.map((file, index) => (
              <div className="chat-attachment chat-document" key={index}>
                <span title={file.name}>{file.name}</span>
                <button type="button" aria-label={`Remove ${file.name}`} disabled={attachmentsLocked}
                  onClick={() => setPendingDocs(files => files.filter((_, i) => i !== index))}>×</button>
              </div>
            ))}
          </div>
        ) : null}
        {pendingImages.length ? (
          <div className="chat-attachment-tray" aria-label="Attached images">
            {pendingImages.map((image, index) => (
              <div className="chat-attachment" key={`${image.file.name}-${index}`}>
                <img src={image.previewUrl} alt={image.file.name} />
                <span title={image.file.name}>{image.file.name}</span>
                <button
                  type="button"
                  aria-label={`Remove ${image.file.name}`}
                  disabled={attachmentsLocked}
                  onClick={() => removeChatImage(index)}
                >
                  ×
                </button>
              </div>
            ))}
          </div>
        ) : null}

        <div className="chat-composer">
          <label
            className={`chat-upload-btn${attachmentsLocked || pendingImages.length >= MAX_CHAT_IMAGES ? " disabled" : ""}`}
            title="Attach up to 4 images"
          >
            <input
              type="file"
              accept="image/jpeg,image/png,image/webp"
              multiple
              aria-label="Add images"
              disabled={attachmentsLocked || pendingImages.length >= MAX_CHAT_IMAGES}
              onChange={(event) => {
                addAttachments(event.target.files);
                event.target.value = "";
              }}
            />
            <span aria-hidden="true">+</span>
          </label>
          <label className={`chat-upload-btn chat-md-btn${attachmentsLocked || pendingDocs.length >= 4 ? " disabled" : ""}`}
            title="Attach Markdown files (4 files, 128 KiB total)">
            <input type="file" accept=".md,.markdown" multiple aria-label="Add Markdown files"
              disabled={attachmentsLocked || pendingDocs.length >= 4}
              onChange={event => {
                addAttachments(event.target.files);
                event.target.value = "";
              }} />
            <span aria-hidden="true">MD</span>
          </label>
          <textarea
            rows={mobile ? 2 : 3}
            value={draft}
            disabled={chatDisabled}
            placeholder={
              !projectId && (pendingDocs.length || pendingImages.length)
                ? "What should the Director do with these files?"
                : projectId
                ? "Talk to the Director about the story, a weak shot, or what you want to change…"
                : "Enter a project name, or paste a script to create a project…"
            }
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void send();
              }
            }}
          />
          {chatActive ? (
            <button
              type="button"
              className="btn danger"
              disabled={llmBusy}
              onClick={() => void cancelChat()}
            >
              Cancel
            </button>
          ) : (
            <button
              type="button"
              className="btn primary"
              disabled={chatDisabled || (!draft.trim() && pendingImages.length === 0 && !pendingDocs.length)}
              onClick={() => void send()}
            >
              Send
            </button>
          )}
        </div>
    </section>
  );
  const shotPanel = (
    <ShotWorkspace
      shots={shots}
      busy={busy}
      onSend={(message) => void send(message)}
      onSelectShot={(shot) => setSelectedShotId(shot.id)}
      onShotUpdated={updateShot}
      onOpenImage={setLightbox}
      focusShotId={videoContextFocusId}
    />
  );

  return (
    <main className={`workspace director-chat-layout${!chatOnly && !mobile ? " director-fill-viewport" : ""}${chatOnly ? " chat-only" : ""}${mobile ? " mobile-director-layout" : ""}`}>
      {project?.mode === "mv" && <SongTransport key={projectId} active={active} onSelectionChange={setMusicSelection} />}
      {chatOnly || mobile ? chatPanel : (
        <ResizableWorkspace
          className="director-resizable-workspace"
          storageKey="ds.directorChatWidth"
          separatorLabel="Resize Director chat and Shots"
          primary={chatPanel}
          secondary={shotPanel}
        />
      )}

      {lightbox ? (
        <div
          className="lightbox-overlay"
          role="dialog"
          onClick={() => setLightbox(null)}
          onKeyDown={(e) => e.key === "Escape" && setLightbox(null)}
        >
          <img src={lightbox} alt="full preview" className="lightbox-img" />
        </div>
      ) : null}
    </main>
  );
}
