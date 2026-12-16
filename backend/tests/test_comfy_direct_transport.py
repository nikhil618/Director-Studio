"""Direct ComfyUI transport: auth, routing, validation and status resilience."""

from __future__ import annotations

import asyncio
import base64

import httpx
import pytest

from app.config import settings
from app.core.comfy import client as comfy_client
from app.core.comfy.client import (
    ComfyClient,
    ComfyError,
    repair_save_video_codec,
    use_direct_transport,
    validate_against_object_info,
)
from app.core.jobs import runner


@pytest.fixture
def comfy_settings(monkeypatch):
    monkeypatch.setattr(settings, "comfy_base_url", "http://127.0.0.1:8188")
    monkeypatch.setattr(settings, "comfy_password", None)
    monkeypatch.setattr(settings, "comfy_username", "comfy")
    monkeypatch.setattr(settings, "comfy_transport", "auto")
    return settings


def _mock_http(monkeypatch, handler):
    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)


@pytest.mark.parametrize(
    ("url", "password", "mode", "expected"),
    [
        ("http://127.0.0.1:8188", None, "auto", False),
        ("http://localhost:8188", None, "auto", False),
        ("http://127.0.0.1:8188", "secret", "auto", True),
        ("https://pod-8188.proxy.runpod.net", None, "auto", True),
        ("http://192.168.1.20:8188", None, "auto", True),
        ("https://pod-8188.proxy.runpod.net", "secret", "mcp", False),
        ("http://127.0.0.1:8188", None, "direct", True),
    ],
)
def test_transport_selection(comfy_settings, monkeypatch, url, password, mode, expected):
    monkeypatch.setattr(settings, "comfy_base_url", url)
    monkeypatch.setattr(settings, "comfy_password", password)
    monkeypatch.setattr(settings, "comfy_transport", mode)
    assert use_direct_transport() is expected


@pytest.mark.asyncio
async def test_password_is_sent_as_basic_auth(comfy_settings, monkeypatch):
    monkeypatch.setattr(settings, "comfy_password", "pod-secret")
    seen: list[str | None] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"devices": []})

    _mock_http(monkeypatch, handler)
    await ComfyClient("https://pod.test").health()
    expected = "Basic " + base64.b64encode(b"comfy:pod-secret").decode()
    assert seen == [expected]


@pytest.mark.asyncio
async def test_no_auth_header_without_password(comfy_settings, monkeypatch):
    seen: list[str | None] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={})

    _mock_http(monkeypatch, handler)
    await ComfyClient().health()
    assert seen == [None]


@pytest.mark.asyncio
async def test_401_explains_missing_password(comfy_settings, monkeypatch):
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="requires a password")

    _mock_http(monkeypatch, handler)
    with pytest.raises(ComfyError, match="DS_COMFY_PASSWORD"):
        await ComfyClient("https://pod.test").queue_prompt({})


def test_direct_transport_routes_mcp_pipelines_to_http_adapter(comfy_settings, monkeypatch):
    class LocalPipeline:
        execution_adapter_id = "comfy_mcp"

    class ApiPipeline:
        execution_adapter_id = "h3_api"

    assert runner._execution_adapters.resolve(LocalPipeline()).id == "comfy_mcp"
    monkeypatch.setattr(settings, "comfy_password", "secret")
    assert runner._execution_adapters.resolve(LocalPipeline()).id == "comfy"
    assert runner._execution_adapters.resolve(ApiPipeline()).id == "h3_api"


def test_validation_reports_missing_nodes_and_inputs():
    object_info = {
        "KSampler": {"input": {"required": {"seed": [], "model": []}}},
        "TextEncodeQwenImage21": {"input": {"required": {"prompt": [], "images": []}}},
    }
    graph = {
        "1": {"class_type": "KSampler", "inputs": {"seed": 1}},
        "2": {"class_type": "MissingPackNode", "inputs": {}},
        # Dynamic inputs (images.image_1) satisfy the parent ``images`` input.
        "3": {"class_type": "TextEncodeQwenImage21",
              "inputs": {"prompt": "x", "images.image_1": ["4", 0]}},
    }
    report = validate_against_object_info(graph, object_info)
    assert report["valid"] is False
    codes = {(e["node_id"], e["code"]) for e in report["errors"]}
    assert codes == {("1", "required_input_missing"), ("2", "missing_node_type")}


def test_save_video_codec_repair_only_for_new_layout():
    graph = {"9": {"class_type": "SaveVideo", "inputs": {"format": "mp4", "codec": "h264"}}}
    new_layout = {"SaveVideo": {"input": {"required": {"format": []}}}}
    old_layout = {"SaveVideo": {"input": {"required": {"format": [], "codec": []}}}}

    repaired = repair_save_video_codec(graph, new_layout)
    assert repaired["9"]["inputs"]["format.codec"] == "h264"
    assert "format.codec" not in graph["9"]["inputs"]  # original untouched
    assert repair_save_video_codec(graph, old_layout) is graph


@pytest.mark.asyncio
async def test_wait_survives_transient_proxy_errors(comfy_settings, monkeypatch):
    calls = {"n": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] <= 2:
            return httpx.Response(524, text="cloudflare timeout")
        return httpx.Response(200, json={"p1": {"outputs": {}, "status": {"completed": True}}})

    _mock_http(monkeypatch, handler)
    history = await ComfyClient("https://pod.test").wait_for_completion("p1", poll_interval=0.01)
    assert history["outputs"] == {}
    assert calls["n"] == 3


@pytest.mark.asyncio
async def test_wait_gives_up_after_retry_window(comfy_settings, monkeypatch):
    monkeypatch.setattr(comfy_client, "_STATUS_RETRY_WINDOW_SEC", 0.05)

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="bad gateway")

    _mock_http(monkeypatch, handler)
    with pytest.raises(ComfyError, match="may still be running"):
        await ComfyClient("https://pod.test").wait_for_completion("p1", poll_interval=0.02)


@pytest.mark.asyncio
async def test_cancel_targets_one_prompt(comfy_settings, monkeypatch):
    seen: list[tuple[str, bytes]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, request.content))
        return httpx.Response(200, json={})

    _mock_http(monkeypatch, handler)
    await ComfyClient("https://pod.test").interrupt("prompt-7")
    assert [path for path, _ in seen] == ["/queue", "/interrupt"]
    assert b"prompt-7" in seen[0][1] and b"prompt-7" in seen[1][1]
    await asyncio.sleep(0)


def test_actor_pipeline_supplies_its_blank_placeholder():
    from app.pipelines.actor import workflow
    from app.pipelines.registry import get_pipeline

    files = get_pipeline("actor").static_inputs(None)
    assert files == {workflow.BLANK_IMAGE: workflow.BLANK_IMAGE_BYTES}
    assert get_pipeline("scene").static_inputs(None) == {}


@pytest.mark.asyncio
async def test_direct_adapter_uploads_static_inputs_before_queueing(comfy_settings, monkeypatch):
    from types import SimpleNamespace

    from app.core.jobs.execution_adapters.comfy import ComfyExecutionAdapter, ComfyExecutionRuntime
    from app.core.schemas import JobRecord, JobStatus

    calls: list[tuple[str, str]] = []

    class FakeClient:
        async def upload_image(self, data, filename, overwrite=True):
            calls.append(("upload", filename))
            return filename

        async def prepare_workflow(self, graph):
            return graph

        async def queue_prompt(self, prompt):
            calls.append(("queue", ""))
            return "p1"

        async def wait_for_completion(self, prompt_id, cancel_event=None):
            return {"outputs": {}}

    class Pipe:
        def static_inputs(self, job):
            return {"blank.ppm": b"x"}

        def build_prompt(self, job, uploaded_images):
            return {}, 1

    saved = []
    monkeypatch.setattr("app.core.jobs.execution_adapters.comfy.store.save_job", saved.append)
    monkeypatch.setattr("app.core.jobs.execution_adapters.comfy.store.load_job", lambda _id: None)

    async def noop(*args, **kwargs):
        return None

    async def save_outputs(job_id, **kwargs):
        return SimpleNamespace(id=job_id, status=JobStatus.succeeded)

    runtime = ComfyExecutionRuntime(
        client_factory=FakeClient, prepare=noop, finish=noop, update_phase=noop,
        save_completed_outputs=save_outputs,
    )
    job = JobRecord(id="job_1", pipeline_id="actor", asset_kind="actors", status=JobStatus.queued,
                    name="n", created_at="2026-01-01T00:00:00Z", updated_at="2026-01-01T00:00:00Z")
    await ComfyExecutionAdapter().run(job, Pipe(), {"actor": ("a.png", b"img")}, asyncio.Event(), runtime)
    assert calls == [("upload", "blank.ppm"), ("upload", "ds_job_1_actor.png"), ("queue", "")]
