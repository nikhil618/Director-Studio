"""Single-turn Codex CLI transport. Studio owns history and tool execution."""
from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from uuid import uuid4

from .provider import LLMResult
from .chat_requests import record_request

_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _prepare(messages, folder):
    history, files = [], []
    for source in messages:
        message = dict(source)
        refs = []
        for image in message.pop("images", []) or []:
            raw = base64.b64decode(image.split(",", 1)[-1], validate=True)
            suffix = ".png" if raw.startswith(b"\x89PNG") else ".webp" if raw.startswith(b"RIFF") else ".jpg"
            path = folder / f"attachment-{len(files)+1}{suffix}"
            path.write_bytes(raw)
            files.append(path)
            refs.append(path.name)
        if refs:
            message["attachments_in_order"] = refs
        history.append(message)
    return history, files


def _tool_schema(tools):
    strings = {"type": "string"}
    return {
        "type": "object", "additionalProperties": False,
        "required": ["content", "tool_calls"],
        "properties": {
            "content": strings,
            "tool_calls": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "required": ["name", "arguments"],
                "properties": {
                    "name": {"type": "string", "enum": [t["function"]["name"] for t in tools]},
                    "arguments": strings,
                },
            }},
        },
    }


def _result(text, tools) -> LLMResult:
    calls = []
    if tools:
        payload = json.loads(text)
        text = payload["content"]
        names = {t["function"]["name"] for t in tools}
        for call in payload["tool_calls"]:
            args = json.loads(call["arguments"])
            if call["name"] not in names or not isinstance(args, dict):
                raise ValueError("Invalid Director tool request from Codex")
            calls.append({"id": "call_" + uuid4().hex, "name": call["name"], "arguments": args})
    return {"content": text, "thinking": "", "tool_calls": calls,
            "finish_reason": "tool_calls" if calls else "stop"}


class CodexClient:
    def __init__(self, executable, timeout, model):
        self.executable = shutil.which(executable) or executable
        self.timeout = timeout
        self.model = model

    async def health(self):
        try:
            check = await asyncio.to_thread(
                subprocess.run, [self.executable, "login", "status"], capture_output=True,
                timeout=10, creationflags=_FLAGS,
            )
            return check.returncode == 0 and b"chatgpt" in (check.stdout + check.stderr).lower()
        except (OSError, subprocess.TimeoutExpired):
            return False

    async def list_models(self):
        if not await self.health():
            raise RuntimeError("Check DS_CODEX_EXECUTABLE and run codex login with ChatGPT.")
        return [self.model]

    async def _run(self, cmd, folder, prompt):
        # Windows uvicorn reload can use a selector loop without asyncio subprocess support.
        env = {k: v for k, v in os.environ.items() if k.upper() not in {
            "OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "DS_LLM_API_KEY",
        }}
        with subprocess.Popen(cmd, cwd=folder, env=env, creationflags=_FLAGS,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL) as process:
            io = asyncio.create_task(asyncio.to_thread(process.communicate, prompt.encode()))
            try:
                stdout, _ = await asyncio.wait_for(asyncio.shield(io), self.timeout)
            finally:
                if process.poll() is None:
                    process.kill()
                    await io
            if process.returncode or not stdout.strip():
                raise RuntimeError("Codex inference failed. Check codex login, model access and usage limits.")
            return stdout.decode("utf-8").strip()

    async def chat_response(self, model, *, messages, tools=None, format=None,
                            require_vision=False, options=None, **kwargs):
        if model != self.model:
            raise ValueError("Select the configured Codex model in Director settings.")
        await self.list_models()
        with TemporaryDirectory(prefix="director-codex-") as tmp:
            folder = Path(tmp)
            history, files = _prepare(messages, folder)
            if require_vision and not files:
                raise ValueError("Missing image for Codex vision request")
            cmd = [self.executable, "exec", "--ephemeral", "--ignore-user-config",
                   "--skip-git-repo-check", "--sandbox", "read-only", "--disable", "shell_tool",
                   "-c", 'web_search="disabled"', "-c", 'forced_login_method="chatgpt"']
            if model != "codex-default":
                cmd.extend(["--model", model])
            for path in files:
                cmd.extend(["--image", str(path)])
            prompt = ("Act as the assistant for the following Director Studio conversation. "
                      "Follow its system instructions. Never use local tools or inspect files. "
                      "Answer the latest turn only. Images are attached in transcript order.\n")
            if tools:
                schema = folder / "response.json"
                schema.write_text(json.dumps(_tool_schema(tools)), encoding="utf-8")
                cmd.extend(["--output-schema", str(schema)])
                prompt += ("Return Studio tool requests with arguments encoded as JSON object strings. "
                           "Use an empty tool_calls array for a final answer. Never simulate results.\n"
                           "Studio tools: " + json.dumps(tools, ensure_ascii=False) + "\n")
            if format:
                prompt += "Return only JSON matching this format in your answer: " + json.dumps(format) + "\n"
            if options and options.get("num_predict"):
                prompt += f"Limit the answer to {options['num_predict']} tokens.\n"
            prompt += json.dumps(history, ensure_ascii=False)
            record_request("codex", model, prompt=prompt, attachments=[p.name for p in files],
                           output_schema=_tool_schema(tools) if tools else None)
            return _result(await self._run([*cmd, "-"], folder, prompt), tools)

    async def chat(self, model, prompt, *, system=None, images=None, **kwargs):
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt, "images": images})
        return (await self.chat_response(model, messages=messages, **kwargs))["content"]

    generate = chat

    async def chat_stream(self, model, prompt, **kwargs):
        yield {"kind": "token", "text": await self.chat(model, prompt, **kwargs)}

    generate_stream = chat_stream
