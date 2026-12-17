from types import SimpleNamespace

import pytest

from app.core.jobs import runner
from app.config import settings
from app.core.comfy.client import ComfyClient
from app.core.vram import VramOrchestrator


@pytest.fixture
def gpu(monkeypatch):
    events = []
    monkeypatch.setattr(settings, "comfy_base_url", "http://localhost:8188")
    monkeypatch.setattr(settings, "comfy_keep_models_loaded", False)
    provider = SimpleNamespace(provider_id="test", client=None,
                               lifecycle=SimpleNamespace(uses_local_gpu=False))
    orch = VramOrchestrator(provider=provider, models=[])
    monkeypatch.setattr(runner, "get_orchestrator", lambda: orch)

    async def free_memory(self, **kwargs):
        assert kwargs == {"unload_models": True, "free_memory": True}
        events.append((self.base_url, orch.owner))

    monkeypatch.setattr(ComfyClient, "free_memory", free_memory)
    return orch, events


def job_for(endpoint, status="succeeded"):
    return SimpleNamespace(id="test", pipeline_id="qwen21_layout",
                           params={"comfy_base_url": endpoint}, status=SimpleNamespace(value=status))


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["http://localhost:8190", "http://localhost:8188/"])
async def test_finish_unloads_separate_endpoint_before_releasing_gpu(gpu, endpoint):
    orch, events = gpu
    job = job_for(endpoint)
    await runner.prepare_comfy(job)
    await runner.finish_comfy(job)
    expected = [(settings.comfy_base_url, "comfy")]
    if endpoint.endswith("8190"):
        expected.insert(0, (endpoint, "comfy"))
    assert events == expected
    assert orch.owner is None


@pytest.mark.asyncio
async def test_finish_releases_ownership_even_if_separate_endpoint_cleanup_fails(gpu, monkeypatch, caplog):
    orch, events = gpu
    job = job_for("http://localhost:8190", "failed")
    await runner.prepare_comfy(job)

    free_memory = ComfyClient.free_memory

    async def offline(self, **kwargs):
        if self.base_url != settings.comfy_base_url:
            raise RuntimeError("offline")
        return await free_memory(self, **kwargs)

    monkeypatch.setattr(ComfyClient, "free_memory", offline)
    await runner.finish_comfy(job)
    assert events == [(settings.comfy_base_url, "comfy")]
    assert orch.owner is None
    assert "cleanup" in caplog.text


@pytest.mark.asyncio
async def test_manual_free_preserves_active_endpoint(gpu):
    orch, events = gpu
    endpoint = "http://localhost:8190"
    job = job_for(endpoint)
    await runner.prepare_comfy(job)
    await orch.release_comfy_models(require_ok=True)
    await runner.finish_comfy(job)
    assert events == [(endpoint, "comfy"), (settings.comfy_base_url, "comfy")] * 2


@pytest.mark.asyncio
async def test_warm_alternate_reused_until_server_switch(gpu, monkeypatch):
    orch, events = gpu
    monkeypatch.setattr(settings, "comfy_keep_models_loaded", True)
    for url in ("http://localhost:8190", "http://localhost:8190/"):
        job = job_for(url)
        await runner.prepare_comfy(job)
        await runner.finish_comfy(job)
        assert events == [] and orch.owner is None
    job = job_for(settings.comfy_base_url)
    await runner.prepare_comfy(job)
    assert events == [("http://localhost:8190", None), (settings.comfy_base_url, None)]
    await runner.finish_comfy(job)
    await orch.close()
    assert len(events) == 3
