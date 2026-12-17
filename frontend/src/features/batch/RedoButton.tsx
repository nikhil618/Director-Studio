import { useState } from "react";
import { announceBatchChanged, redoJob, type RedoResult } from "./api";
import "./batch.css";

interface Props {
  jobId: string;
  projectId: string;
  /** The job's current prompt, offered for editing. Omit for jobs without one. */
  prompt?: string | null;
  disabled?: boolean;
  onStaged?: (result: RedoResult) => void;
}

/** Redo a finished or failed job: optional notes or prompt edit, then batch it or send it now. */
export function RedoButton({ jobId, projectId, prompt, disabled, onStaged }: Props) {
  const [open, setOpen] = useState(false);
  const [notes, setNotes] = useState("");
  const [editedPrompt, setEditedPrompt] = useState(prompt ?? "");
  const [newSeed, setNewSeed] = useState(true);
  const [sendNow, setSendNow] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<{ kind: "error" | "ok"; text: string } | null>(null);

  const submit = async () => {
    setBusy(true);
    setMessage(null);
    try {
      const changedPrompt = prompt != null && editedPrompt.trim() !== prompt.trim() ? editedPrompt : undefined;
      const result = await redoJob(jobId, {
        notes: notes.trim() || undefined,
        prompt: changedPrompt,
        new_seed: newSeed,
        send_now: sendNow,
      });
      announceBatchChanged(projectId);
      onStaged?.(result);
      if (result.send_error) {
        setMessage({ kind: "error", text: `Staged in the batch, but not sent: ${result.send_error.message}` });
      } else {
        setMessage({ kind: "ok", text: result.sent ? "Redo sent to the GPU." : "Redo added to the batch." });
        setOpen(false);
        setNotes("");
      }
    } catch (e) {
      setMessage({ kind: "error", text: e instanceof Error ? e.message : String(e) });
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="redo">
      <button type="button" className="btn secondary sm" disabled={disabled || busy}
        aria-expanded={open} onClick={() => { setOpen(!open); setMessage(null); }}>
        Redo
      </button>
      {open ? (
        <div className="redo-popover" role="group" aria-label="Redo options">
          <label>
            What should change? <span className="field-hint">(optional)</span>
            <textarea rows={3} value={notes} placeholder="e.g. warmer light, the actor faces the camera"
              onChange={(event) => setNotes(event.target.value)} />
          </label>
          {prompt != null ? (
            <label>
              Prompt
              <textarea rows={5} value={editedPrompt} onChange={(event) => setEditedPrompt(event.target.value)} />
            </label>
          ) : null}
          <label className="redo-check">
            <input type="checkbox" checked={newSeed} onChange={(event) => setNewSeed(event.target.checked)} />
            New seed
          </label>
          <label className="redo-check">
            <input type="checkbox" checked={sendNow} onChange={(event) => setSendNow(event.target.checked)} />
            Send to the GPU now (otherwise it waits in the batch)
          </label>
          <div className="redo-actions">
            <button type="button" className="btn primary sm" disabled={busy} onClick={submit}>
              {busy ? "Checking…" : sendNow ? "Redo now" : "Add redo to batch"}
            </button>
            <button type="button" className="btn secondary sm" disabled={busy} onClick={() => setOpen(false)}>
              Cancel
            </button>
          </div>
        </div>
      ) : null}
      {message ? (
        <div className={`banner ${message.kind === "error" ? "error" : "ok"} redo-message`} role="status">
          {message.text}
        </div>
      ) : null}
    </div>
  );
}
