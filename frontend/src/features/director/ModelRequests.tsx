import { useEffect, useState } from "react";

interface RequestPreview {
  notice?: string;
  provider: string;
  model: string;
  prompt?: string;
  messages?: Array<{ role: string; content: string }>;
}

function RequestBody({ request }: { request: RequestPreview }) {
  // Codex stdin ends with the serialized conversation. Keep the full input available too.
  let messages = request.messages;
  if (request.prompt) {
    try {
      messages = JSON.parse(request.prompt.slice(request.prompt.lastIndexOf("\n") + 1));
    } catch {
      // A different CLI prompt format can still be inspected verbatim.
    }
  }
  return <>
    {Array.isArray(messages) && messages.map((message, index) => (
      <details key={index} open={message.role === "user" && index === messages.length - 1}>
        <summary>{message.role} · {index + 1}</summary>
        <pre className="chat-think-body">{typeof message.content === "string" && message.content
          ? message.content : JSON.stringify(message, null, 2)}</pre>
      </details>
    ))}
    {request.prompt && <details>
      <summary>Exact Codex prompt</summary>
      <pre className="chat-think-body">{request.prompt}</pre>
    </details>}
    <details>
      <summary>Full request with tools</summary>
      <pre className="chat-think-body">{JSON.stringify(request, null, 2)}</pre>
    </details>
  </>;
}

export function ModelRequests({ projectId, messageId, version }: {
  projectId: string; messageId: string; version?: number;
}) {
  const [open, setOpen] = useState(false);
  const [calls, setCalls] = useState<RequestPreview[]>([]);
  const [error, setError] = useState(false);
  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    setError(false);
    fetch(`/api/projects/${encodeURIComponent(projectId)}/chat/requests/${encodeURIComponent(messageId)}`,
      { signal: controller.signal, cache: "no-store" })
      .then(res => {
        if (!res.ok) throw new Error();
        return res.json();
      })
      .then(data => { if (!controller.signal.aborted) setCalls(data); })
      .catch(() => { if (!controller.signal.aborted) setError(true); });
    return () => controller.abort();
  }, [open, projectId, messageId, version]);

  return <details className="chat-trace model-requests" onToggle={e => setOpen(e.currentTarget.open)}>
    <summary>Model requests</summary>
    {open && <>
      {error ? <p>Could not load requests. Reopen to retry.</p> : !calls.length && <p>Loading…</p>}
      {calls.map((request, i) => request.notice ? <p key={i}>{request.notice}</p> :
        <details key={i} open={i === 0}>
          <summary>{i + 1} · {request.provider} / {request.model}</summary>
          <RequestBody request={request} />
        </details>)}
    </>}
  </details>;
}
