import base64
import json
from pathlib import Path

import pytest

from app.core.llm.codex import CodexClient, _result

TOOLS = [{"type": "function", "function": {"name": "observe"}}]


@pytest.mark.asyncio
async def test_codex_vision_and_tool_roundtrip(monkeypatch):
    client = CodexClient("codex", 10, "codex-default")
    folders = []

    async def healthy():
        return True

    async def run(cmd, folder, prompt):
        folders.append(folder)
        assert "--model" not in cmd
        assert "--ephemeral" in cmd and "read-only" in cmd
        assert Path(cmd[cmd.index("--image") + 1]).read_bytes() == b"test"
        assert "dGVzdA==" not in prompt and "Describe" in prompt
        assert (folder / "response.json").is_file()
        return json.dumps({"content": "", "tool_calls": [
            {"name": "observe", "arguments": '{"shape":"circle"}'}
        ]})

    monkeypatch.setattr(client, "health", healthy)
    monkeypatch.setattr(client, "_run", run)
    result = await client.chat_response(
        "codex-default", messages=[{"role": "user", "content": "Describe",
        "images": ["data:image/jpeg;base64," + base64.b64encode(b"test").decode()]}],
        tools=TOOLS, require_vision=True,
    )
    assert result["tool_calls"][0]["arguments"] == {"shape": "circle"}
    assert result["finish_reason"] == "tool_calls"
    assert not folders[0].exists()


def test_codex_rejects_unoffered_tools():
    with pytest.raises(ValueError):
        _result('{"content":"","tool_calls":[{"name":"other","arguments":"{}"}]}', TOOLS)


@pytest.mark.asyncio
async def test_codex_no_fallback_without_login(monkeypatch):
    async def offline():
        return False

    client = CodexClient("codex", 10, "codex-default")
    monkeypatch.setattr(client, "health", offline)
    with pytest.raises(RuntimeError, match="codex login"):
        await client.generate("codex-default", "Hello")
