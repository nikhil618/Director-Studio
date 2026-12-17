"""Batch staging, GPU-online gate, guarded sending and redo."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from app.config import settings
from app.core.jobs import batch, runner, store
from app.core.schemas import JobStatus

PROJECT = "prj_batch"


@pytest.fixture
def gpu_online(monkeypatch):
    """Every endpoint answers /system_stats with one CUDA device unless a test says otherwise."""
    calls: list[str] = []
    state = {"fail": set(), "cpu_only": False}

    async def probe(url):
        calls.append(url)
        if url in state["fail"]:
            raise httpx.ConnectError("refused")
        device = {"name": "cpu", "type": "cpu"} if state["cpu_only"] else {"name": "cuda:0 L40S", "type": "cuda"}
        return {"devices": [device]}

    monkeypatch.setattr(batch, "_probe_endpoint", probe)
    return SimpleNamespace(calls=calls, state=state)


@pytest.fixture
def fake_dispatch(monkeypatch):
    """Record dispatch order and finish each job with the given outcome."""
    sent: list[str] = []
    outcome: dict[str, JobStatus] = {}

    async def dispatch(job):
        current = store.load_job(job.id)
        assert current.status == JobStatus.draft
        current.status = JobStatus.queued
        store.save_job(current)
        sent.append(job.id)
        return current

    async def await_job(job_id):
        current = store.load_job(job_id)
        current.status = outcome.get(job_id, JobStatus.succeeded)
        store.save_job(current)
        return current

    monkeypatch.setattr(batch, "dispatch_pipeline_job", dispatch)
    monkeypatch.setattr(batch, "await_pipeline_job", await_job)
    return SimpleNamespace(sent=sent, outcome=outcome)


async def _stage(pipeline_id="actor", *, kind=batch.GENERIC_KIND, prompt="a portrait", target=None, images=None):
    return await batch.stage_job(
        kind=kind,
        project_id=PROJECT,
        pipeline_id=pipeline_id,
        asset_kind="actors" if pipeline_id == "actor" else "scenes",
        name=f"{pipeline_id} job",
        params={"generation_prompt": prompt},
        images=images,
        target_id=target,
    )


async def _send_and_wait(job_ids=None):
    run = await batch.send_batch(PROJECT, job_ids)
    await batch.wait_for_run(run.run_id)
    return batch.latest_run(PROJECT)


# ---------------------------------------------------------------- staging


@pytest.mark.asyncio
async def test_staging_saves_a_draft_with_inputs_and_reserves_no_gpu():
    from app.core.vram import get_orchestrator

    job = await _stage(images={"actor": ("face.png", b"png bytes")})

    saved = store.load_job(job.id)
    assert saved.status == JobStatus.draft
    assert saved.staged.kind == batch.GENERIC_KIND
    assert saved.staged.guard_fingerprint
    assert store.load_input_files(job.id) == {"actor": ("actor.png", b"png bytes")}
    assert store.list_drafts(PROJECT) == [saved]
    assert await get_orchestrator().generation_reservations() == []


@pytest.mark.asyncio
async def test_recovery_never_replays_or_fails_drafts(monkeypatch):
    job = await _stage()
    started = []
    monkeypatch.setattr(runner, "start_pipeline_job", lambda *a, **k: started.append(a))

    assert await runner.recover_interrupted_jobs() == []
    assert started == []
    assert store.load_job(job.id).status == JobStatus.draft


@pytest.mark.asyncio
async def test_dispatch_sends_saved_inputs(monkeypatch):
    job = await _stage(images={"actor": ("face.png", b"png bytes")})
    launched = []

    async def launch(current, images):
        launched.append((current.status, images))
        return current

    monkeypatch.setattr(runner, "_launch_pipeline_job", launch)
    await runner.dispatch_pipeline_job(job)

    assert launched == [(JobStatus.queued, {"actor": ("actor.png", b"png bytes")})]
    with pytest.raises(ValueError, match="not a draft"):
        await runner.dispatch_pipeline_job(job)


@pytest.mark.asyncio
async def test_restaging_the_same_target_replaces_the_earlier_draft():
    first = await _stage(target="shot_1")
    second = await _stage(target="shot_1", prompt="revised")

    assert [job.id for job in store.list_drafts(PROJECT)] == [second.id]
    assert store.load_job(first.id) is None


@pytest.mark.asyncio
async def test_drafts_keep_staging_order_when_the_clock_does_not_advance(monkeypatch):
    """A coarse wall clock (Windows, Python < 3.13) must not reorder back-to-back drafts."""
    from datetime import datetime as real_datetime, timezone

    frozen = real_datetime(2026, 1, 1, tzinfo=timezone.utc)

    class _FrozenClock(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return frozen

    monkeypatch.setattr(store, "datetime", _FrozenClock)
    monkeypatch.setattr(store, "_last_now", None, raising=False)

    staged = [await _stage(prompt=f"shot {n}") for n in range(8)]

    assert [job.id for job in store.list_drafts(PROJECT)] == [job.id for job in staged]


# ---------------------------------------------------------------- GPU gate


@pytest.mark.asyncio
@pytest.mark.parametrize("failure, reason", [
    ("unreachable", "unreachable"),
    ("unauthorized", "unauthorized"),
    ("cpu_only", "no GPU"),
])
async def test_send_is_refused_while_the_gpu_is_offline(gpu_online, fake_dispatch, monkeypatch, failure, reason):
    job = await _stage()
    if failure == "unreachable":
        gpu_online.state["fail"].add(settings.comfy_base_url)
    elif failure == "cpu_only":
        gpu_online.state["cpu_only"] = True
    else:
        async def unauthorized(url):
            request = httpx.Request("GET", url)
            raise httpx.HTTPStatusError("401", request=request, response=httpx.Response(401, request=request))
        monkeypatch.setattr(batch, "_probe_endpoint", unauthorized)

    with pytest.raises(batch.GpuOfflineError, match=reason):
        await batch.send_batch(PROJECT)

    assert fake_dispatch.sent == []
    assert store.load_job(job.id).status == JobStatus.draft
    assert batch.latest_run(PROJECT) is None


@pytest.mark.asyncio
async def test_every_endpoint_the_batch_needs_is_checked(gpu_online, fake_dispatch, monkeypatch):
    monkeypatch.setattr(settings, "qwen_image_21_comfy_base_url", "http://layouts.example:8188")
    await _stage()
    layout = await batch.stage_job(
        kind=batch.GENERIC_KIND, project_id=PROJECT, pipeline_id="qwen21_layout",
        asset_kind="layouts", name="layout", params={"comfy_base_url": "http://layouts.example:8188"},
    )
    gpu_online.state["fail"].add("http://layouts.example:8188")

    with pytest.raises(batch.GpuOfflineError, match="layouts.example"):
        await batch.send_batch(PROJECT)
    assert set(gpu_online.calls) == {settings.comfy_base_url, "http://layouts.example:8188"}
    assert store.load_job(layout.id).status == JobStatus.draft


@pytest.mark.asyncio
async def test_gpu_going_offline_mid_batch_pauses_and_keeps_remaining_drafts(gpu_online, fake_dispatch):
    first = await _stage(prompt="one")
    second = await _stage(prompt="two")

    async def go_offline_after_first(job_id):
        current = store.load_job(job_id)
        current.status = JobStatus.succeeded
        store.save_job(current)
        gpu_online.state["fail"].add(settings.comfy_base_url)
        return current

    import app.core.jobs.batch as module
    original = module.await_pipeline_job
    module.await_pipeline_job = go_offline_after_first
    try:
        run = await _send_and_wait()
    finally:
        module.await_pipeline_job = original

    assert run.status == "paused_gpu_offline"
    assert [item.result for item in run.items] == ["succeeded", "pending"]
    assert store.load_job(second.id).status == JobStatus.draft

    gpu_online.state["fail"].clear()
    resumed = await _send_and_wait()
    assert resumed.status == "done"
    assert fake_dispatch.sent == [first.id, second.id]
    assert [r.status for r in batch.list_runs(PROJECT)] == ["stopped", "done"]


# ---------------------------------------------------------------- sending


@pytest.mark.asyncio
async def test_send_groups_jobs_by_endpoint_and_pipeline(gpu_online, fake_dispatch):
    a1 = await _stage("actor", prompt="a1")
    s1 = await _stage("scene", prompt="s1")
    a2 = await _stage("actor", prompt="a2")

    run = await _send_and_wait()

    assert fake_dispatch.sent == [a1.id, a2.id, s1.id]
    assert run.status == "done"
    assert {item.result for item in run.items} == {"succeeded"}
    assert store.list_drafts(PROJECT) == []


@pytest.mark.asyncio
async def test_changed_or_failing_guard_skips_only_that_job(gpu_online, fake_dispatch):
    seen = {"changed": False}

    async def guard(job):
        if job.params["generation_prompt"] == "broken":
            raise ValueError("Material review required")
        fingerprint = batch._job_fingerprint(job)
        if job.params["generation_prompt"] == "edited" and seen["changed"]:
            return fingerprint + "-edited"
        return fingerprint

    batch.register_kind(batch.BatchKind(kind="test_guarded", guard=guard))
    ok = await _stage(kind="test_guarded", prompt="fine")
    edited = await _stage(kind="test_guarded", prompt="edited")
    seen["changed"] = True
    # A job whose guard raises at send time (it passed when staged).
    broken = await batch.stage_job(
        kind="test_guarded", project_id=PROJECT, pipeline_id="actor", asset_kind="actors",
        name="broken", params={"generation_prompt": "broken"}, guard_fingerprint="staged-ok",
    )

    run = await _send_and_wait()

    results = {item.job_id: (item.result, item.reason) for item in run.items}
    assert results[ok.id] == ("succeeded", None)
    assert results[edited.id][0] == "skipped_stale"
    assert "changed since" in results[edited.id][1]
    assert results[broken.id] == ("skipped_stale", "Material review required")
    assert fake_dispatch.sent == [ok.id]
    stale = store.load_job(edited.id)
    assert stale.status == JobStatus.draft and stale.staged.stale_reason


@pytest.mark.asyncio
async def test_commit_failure_cancels_the_dispatched_job(gpu_online, fake_dispatch, monkeypatch):
    cancelled = []

    async def commit(job):
        raise ValueError("Shot changed during submission")

    async def cancel(job_id):
        cancelled.append(job_id)

    batch.register_kind(batch.BatchKind(kind="test_commit", guard=batch._generic_guard, commit=commit))
    monkeypatch.setattr(batch, "cancel_job", cancel)
    job = await _stage(kind="test_commit")

    run = await _send_and_wait()

    assert run.items[0].result == "failed"
    assert cancelled == [job.id]


@pytest.mark.asyncio
async def test_managed_run_and_running_batch_block_sending_but_not_staging(gpu_online, fake_dispatch, monkeypatch):
    await _stage()
    monkeypatch.setattr(batch, "_managed_run_active", lambda project_id: True)
    with pytest.raises(batch.BatchConflict, match="managed run"):
        await batch.send_batch(PROJECT)
    monkeypatch.setattr(batch, "_managed_run_active", lambda project_id: False)

    release = asyncio.Event()

    async def slow_await(job_id):
        await release.wait()
        current = store.load_job(job_id)
        current.status = JobStatus.succeeded
        store.save_job(current)
        return current

    monkeypatch.setattr(batch, "await_pipeline_job", slow_await)
    run = await batch.send_batch(PROJECT)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    with pytest.raises(batch.BatchConflict):
        await batch.send_batch(PROJECT)
    # Staging continues during a send; the new draft waits for the next one.
    late = await _stage(prompt="late")
    release.set()
    await batch.wait_for_run(run.run_id)
    assert late.id not in {item.job_id for item in batch.latest_run(PROJECT).items}
    assert store.load_job(late.id).status == JobStatus.draft


@pytest.mark.asyncio
async def test_discarding_a_draft_runs_its_kind_hook():
    discarded = []
    batch.register_kind(batch.BatchKind(kind="test_discard", guard=batch._generic_guard,
                                        discard=lambda job: discarded.append(job.id)))
    job = await _stage(kind="test_discard")

    assert batch.discard_draft(job.id) is True
    assert discarded == [job.id]
    assert store.load_job(job.id) is None


# ---------------------------------------------------------------- redo


@pytest.mark.asyncio
async def test_redo_stages_a_new_job_and_keeps_the_original():
    original = store.create_job(
        pipeline_id="actor", asset_kind="actors", name="Mei", params={"generation_prompt": "a portrait"},
        seed=42, fixed_seed=True, project_id=PROJECT,
    )
    store.save_input_file(original.id, "actor", "face.png", b"face", project_id=PROJECT)
    original.status = JobStatus.failed
    store.save_job(original)

    redo = await batch.redo_job(original.id, batch.RedoRequest(notes="warmer light"))

    assert redo.id != original.id
    assert redo.status == JobStatus.draft
    assert redo.staged.redo_of == original.id
    assert redo.params["generation_prompt"] == "a portrait\n\nRevision notes: warmer light"
    assert redo.seed is None and redo.fixed_seed is False
    assert store.load_input_files(redo.id) == {"actor": ("actor.png", b"face")}
    kept = store.load_job(original.id)
    assert kept.status == JobStatus.failed and kept.params["generation_prompt"] == "a portrait"


@pytest.mark.asyncio
async def test_redo_can_replace_the_prompt_and_keep_the_seed():
    original = store.create_job(pipeline_id="actor", asset_kind="actors", name="Mei",
                                params={"generation_prompt": "old"}, seed=7, project_id=PROJECT)
    original.status = JobStatus.succeeded
    store.save_job(original)

    redo = await batch.redo_job(original.id, batch.RedoRequest(prompt="new prompt", new_seed=False))

    assert redo.params["generation_prompt"] == "new prompt"
    assert redo.seed == 7


@pytest.mark.asyncio
async def test_redo_refuses_active_jobs():
    running = store.create_job(pipeline_id="actor", asset_kind="actors", name="Mei",
                               params={"generation_prompt": "x"}, project_id=PROJECT)
    with pytest.raises(ValueError, match="Only finished"):
        await batch.redo_job(running.id, batch.RedoRequest())


# ---------------------------------------------------------------- residency


@pytest.mark.asyncio
async def test_batch_hold_keeps_models_loaded_after_a_failed_job(monkeypatch):
    from app.core.vram import VramOrchestrator

    freed = []

    class Comfy:
        async def free_memory(self, **kwargs):
            freed.append(kwargs)
            return {}

    monkeypatch.setattr(settings, "comfy_keep_models_loaded", False)
    provider = SimpleNamespace(provider_id="test", client=None,
                               lifecycle=SimpleNamespace(uses_local_gpu=False))
    orch = VramOrchestrator(provider=provider, models=[], comfy=Comfy())

    await orch.hold_comfy_models()
    await orch.before_comfy_job("actor")
    await orch.after_comfy_job("actor", "failed")
    assert freed == [] and orch._idle_task is not None

    await orch.release_comfy_hold()
    assert len(freed) == 1 and orch._idle_task is None


@pytest.mark.asyncio
async def test_chat_is_not_locked_when_comfy_runs_on_a_rented_gpu(monkeypatch):
    from app.core.llm import get_llm_provider, reset_llm_provider
    from app.core.vram import VramOrchestrator

    monkeypatch.setattr(settings, "vram_shared_gpu", "auto")
    monkeypatch.setattr(settings, "llm_provider", "openai-compatible")
    monkeypatch.setattr(settings, "llm_base_url", "http://localhost:8080/v1")
    monkeypatch.setattr(settings, "comfy_base_url", "https://pod-1234.proxy.runpod.net")
    reset_llm_provider()
    try:
        orch = VramOrchestrator(provider=get_llm_provider(), models=["model"])
        await orch.reserve_generation(job_id="job", pipeline_id="h3_ref2va", kind="video",
                                      status="running", phase="generating", queued_at="2026-01-01")
        async with orch.llm_session(fail_if_generation_pending=True):
            assert orch.owner is None
    finally:
        reset_llm_provider()
