"""Project-scoped request previews, separate from the model's conversation history."""
from contextvars import ContextVar
import gzip
import json
import logging
from pathlib import Path
import re

from ..paths import project_root

MAX_BYTES = 2 * 1024 * 1024
current_recorder = ContextVar("director_request_recorder", default=None)


def request_path(project_id: str, message_id: str) -> Path:
    if not re.fullmatch(r"msg_[a-f0-9]{32}", message_id):
        raise ValueError("Invalid message ID")
    return project_root(project_id) / "agent" / "requests" / (message_id + ".jsonl.gz")


def record_request(provider: str, model: str, **payload):
    recorder = current_recorder.get()
    if recorder is None:
        return
    try:
        recorder({"provider": provider, "model": model, **payload})
    except Exception:
        logging.getLogger(__name__).warning("Could not save Director request preview", exc_info=True)


def record_chat(provider, model, messages, **options):
    if provider == "codex" or current_recorder.get() is None:
        return  # Codex captures the final CLI input instead.
    clean = []
    for item in messages:
        message = dict(item)
        images = message.pop("images", None)
        if images:
            message["image_count"] = len(images)
        clean.append(message)
    record_request(provider, model, messages=clean, **options)


class RequestRecorder:
    def __init__(self, project_id, message_id, queue):
        self.path = request_path(project_id, message_id)
        self.message_id = message_id
        self.queue = queue
        self.remaining = MAX_BYTES

    def __call__(self, request):
        if self.remaining <= 0:
            return
        line = json.dumps(request, ensure_ascii=False).encode("utf-8")
        if len(line) > self.remaining:
            line = json.dumps({"notice": "Preview limit reached (2 MiB). Further requests omitted."}).encode()
            self.remaining = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(self.path, "ab", compresslevel=1) as stream:
            stream.write(line + b"\n")
        self.remaining -= len(line)
        self.queue.put_nowait({"type": "request_saved", "text": self.message_id})
