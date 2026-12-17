"""Project batches: stage jobs as drafts, then send them to the GPU together.

A draft job has its inputs saved but has never reached a provider. Each draft
records the *kind* that staged it. A kind owns the guard rails for that job
type: ``guard`` re-runs them at send time and returns a fingerprint of the
inputs it checked, and ``commit`` applies the post-submit state changes the
immediate path would have applied. A draft whose guard fails, or whose
fingerprint changed since staging, is skipped and flagged; the rest still go.

Before anything is sent, every ComfyUI endpoint the batch needs must answer
``/system_stats`` and report a GPU. If an endpoint goes offline mid-batch the
run pauses and the remaining drafts stay drafts.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Literal

import httpx
from pydantic import BaseModel, Field

from ...pipelines.registry import get_pipeline
from ..schemas import JobRecord, JobStatus, StagedInfo
from . import store
from .runner import (
    await_pipeline_job,
    cancel_job,
    comfy_endpoint_for,
    dispatch_pipeline_job,
    stage_pipeline_job,
)

logger = logging.getLogger("director_studio.batch")

GENERIC_KIND = "job"
ACTIVE_STATUSES = {JobStatus.queued, JobStatus.uploading, JobStatus.running}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------- kinds


Guard = Callable[[JobRecord], Awaitable[str]]
Commit = Callable[[JobRecord], Awaitable[None]]
Discard = Callable[[JobRecord], None]


@dataclass
class BatchKind:
    kind: str
    guard: Guard
    commit: Commit | None = None
    discard: Discard | None = None


_KINDS: dict[str, BatchKind] = {}


def register_kind(kind: BatchKind) -> None:
    _KINDS[kind.kind] = kind


def kind_for(job: JobRecord) -> BatchKind:
    name = job.staged.kind if job.staged else GENERIC_KIND
    found = _KINDS.get(name)
    if found is None:
        raise ValueError(f"No batch handler is registered for '{name}' jobs")
    return found


def fingerprint(params: dict[str, Any], images: dict[str, tuple[str, bytes]] | None = None) -> str:
    """Stable hash of the inputs a guard rail checked."""
    digest = hashlib.sha256()
    digest.update(json.dumps(params, sort_keys=True, default=str, ensure_ascii=False).encode())
    for key in sorted(images or {}):
        name, data = (images or {})[key]
        digest.update(f"\0{key}\0{name}\0".encode())
        digest.update(hashlib.sha256(data).digest())
    return digest.hexdigest()


def _job_fingerprint(job: JobRecord) -> str:
    return fingerprint(
        {
            "pipeline_id": job.pipeline_id,
            "params": job.params,
            "seed": job.seed,
            "fixed_seed": job.fixed_seed,
        },
        store.load_input_files(job.id),
    )


async def _generic_guard(job: JobRecord) -> str:
    # The pipeline must still exist; its own validation runs when it builds the graph.
    get_pipeline(job.pipeline_id)
    return _job_fingerprint(job)


register_kind(BatchKind(kind=GENERIC_KIND, guard=_generic_guard))


# ------------------------------------------------------------------------- staging


def batch_mode_enabled(project_id: str) -> bool:
    """Whether Director generation tools stage drafts for this project."""
    from ...config import settings
    from ..projects.store import load_project

    project = load_project(project_id)
    value = getattr(project, "batch_mode", None) if project is not None else None
    return settings.batch_mode_default if value is None else bool(value)


async def stage_job(
    *,
    kind: str,
    project_id: str,
    pipeline_id: str,
    asset_kind: str,
    name: str,
    params: dict[str, Any],
    images: dict[str, tuple[str, bytes]] | None = None,
    notes: str = "",
    target_id: str | None = None,
    guard_fingerprint: str | None = None,
    options: dict[str, Any] | None = None,
    redo_of: str | None = None,
    seed: int | None = None,
    fixed_seed: bool = False,
    replace_existing: bool = True,
) -> JobRecord:
    """Create a draft job. ``guard_fingerprint=None`` fingerprints the saved job."""
    if kind not in _KINDS:
        raise ValueError(f"No batch handler is registered for '{kind}' jobs")
    # Staging while a batch is being sent is allowed: a send works on the fixed
    # list of drafts it started with, so new drafts wait for the next send.
    sending = active_batch(project_id)
    in_flight = {item.job_id for item in sending.items} if sending is not None else set()
    if replace_existing and target_id:
        for draft in store.list_drafts(project_id):
            if draft.id in in_flight:
                continue
            if draft.staged and draft.staged.kind == kind and draft.staged.target_id == target_id:
                discard_draft(draft.id)
    job = store.create_job(
        pipeline_id=pipeline_id,
        asset_kind=asset_kind,
        name=name,
        notes=notes,
        params=params,
        seed=seed,
        fixed_seed=fixed_seed,
        project_id=project_id,
        status=JobStatus.draft,
    )
    job.staged = StagedInfo(
        kind=kind,
        target_id=target_id,
        staged_at=_now(),
        options=options or {},
        redo_of=redo_of,
    )
    job = await stage_pipeline_job(job, images=images)
    job.staged.guard_fingerprint = (
        guard_fingerprint if guard_fingerprint is not None else _job_fingerprint(job)
    )
    store.save_job(job)
    logger.info("staged %s job %s (%s) for %s", kind, job.id, pipeline_id, target_id or project_id)
    return job


async def seal_fingerprint(job: JobRecord) -> JobRecord:
    """Fingerprint a draft with its kind's guard, once the staged state is saved."""
    latest = store.load_job(job.id) or job
    if latest.staged is None:
        raise ValueError(f"Job {job.id} was not staged")
    latest.staged.guard_fingerprint = await kind_for(latest).guard(latest)
    store.save_job(latest)
    return latest


def discard_draft(job_id: str) -> bool:
    job = store.load_job(job_id)
    if job is None:
        return False
    if job.status != JobStatus.draft:
        raise ValueError(f"Job {job_id} is {job.status.value}; only drafts can be removed")
    try:
        hook = kind_for(job).discard
        if hook is not None:
            hook(job)
    except Exception:
        logger.exception("discard hook failed for draft %s", job_id)
    return store.delete_job(job_id)


def _mark_stale(job: JobRecord, reason: str) -> None:
    latest = store.load_job(job.id) or job
    if latest.staged is None:
        latest.staged = StagedInfo(kind=GENERIC_KIND)
    latest.staged.stale_reason = reason[:1000]
    store.save_job(latest)


# ----------------------------------------------------------------------- GPU check


@dataclass
class EndpointHealth:
    url: str
    online: bool
    reason: str | None = None
    devices: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"url": self.url, "online": self.online, "reason": self.reason, "devices": self.devices}


class GpuOfflineError(RuntimeError):
    code = "gpu_offline"

    def __init__(self, endpoints: list[EndpointHealth]) -> None:
        self.endpoints = endpoints
        offline = [e for e in endpoints if not e.online]
        super().__init__(
            "GPU offline: "
            + "; ".join(f"{e.url} ({e.reason})" for e in offline)
            + ". Start the GPU server, then send the batch again."
        )


class BatchConflict(RuntimeError):
    pass


async def _probe_endpoint(url: str) -> dict[str, Any]:
    from ..comfy import ComfyClient

    return await ComfyClient(base_url=url).health()


async def check_endpoint(url: str) -> EndpointHealth:
    try:
        stats = await _probe_endpoint(url)
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        reason = "unauthorized (check DS_COMFY_PASSWORD)" if status == 401 else f"HTTP {status}"
        return EndpointHealth(url, False, reason)
    except (httpx.HTTPError, OSError) as exc:
        return EndpointHealth(url, False, f"unreachable: {type(exc).__name__}")
    except Exception as exc:  # malformed JSON etc.
        return EndpointHealth(url, False, f"unexpected response: {exc}")
    devices = stats.get("devices") if isinstance(stats, dict) else None
    gpus = [
        str(device.get("name") or device.get("type") or "gpu")
        for device in (devices or [])
        if isinstance(device, dict) and str(device.get("type") or "").lower() not in {"", "cpu"}
    ]
    if not gpus:
        return EndpointHealth(url, False, "no GPU reported by ComfyUI")
    return EndpointHealth(url, True, None, gpus)


async def check_endpoints(urls: list[str]) -> list[EndpointHealth]:
    unique = list(dict.fromkeys(url for url in urls if url))
    return list(await asyncio.gather(*(check_endpoint(url) for url in unique)))


def configured_endpoints() -> list[str]:
    from ...config import settings

    urls = [settings.comfy_base_url.rstrip("/")]
    if settings.qwen_image_21_comfy_base_url:
        urls.append(settings.qwen_image_21_comfy_base_url.rstrip("/"))
    return list(dict.fromkeys(urls))


def endpoints_for(jobs: list[JobRecord]) -> list[str]:
    urls: list[str] = []
    for job in jobs:
        try:
            url = comfy_endpoint_for(job)
        except (KeyError, ValueError):
            url = None
        if url:
            urls.append(url)
    return list(dict.fromkeys(urls))


# ------------------------------------------------------------------------ sending


ItemResult = Literal[
    "pending", "sent", "skipped", "skipped_stale", "failed", "succeeded", "cancelled", "stopped",
]
RunStatus = Literal["running", "stopping", "paused_gpu_offline", "stopped", "done"]


class BatchItem(BaseModel):
    job_id: str
    kind: str
    name: str
    pipeline_id: str
    target_id: str | None = None
    endpoint: str | None = None
    result: ItemResult = "pending"
    reason: str | None = None


class BatchRun(BaseModel):
    run_id: str
    project_id: str
    status: RunStatus = "running"
    items: list[BatchItem] = Field(default_factory=list)
    current_job_id: str | None = None
    error: str | None = None
    created_at: str
    updated_at: str


_run_tasks: dict[str, asyncio.Task[None]] = {}
_stop_requests: set[str] = set()
_send_locks: dict[str, asyncio.Lock] = {}


def _runs_dir(project_id: str):
    from ..projects.store import project_dir

    return project_dir(project_id) / "batches"


def save_run(run: BatchRun) -> None:
    run.updated_at = _now()
    directory = _runs_dir(run.project_id)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{run.run_id}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(run.model_dump_json(indent=2), encoding="utf-8")
    tmp.replace(path)


def list_runs(project_id: str) -> list[BatchRun]:
    directory = _runs_dir(project_id)
    if not directory.is_dir():
        return []
    runs: list[BatchRun] = []
    for path in directory.glob("*.json"):
        try:
            runs.append(BatchRun.model_validate_json(path.read_text(encoding="utf-8")))
        except Exception:
            logger.exception("unreadable batch run %s", path)
    runs.sort(key=lambda run: run.created_at)
    for run in runs:
        # A run whose task is gone (process restart) can no longer advance.
        if run.status in {"running", "stopping"} and run.run_id not in _run_tasks:
            run.status = "stopped"
            run.error = run.error or "Interrupted by a server restart; send the remaining drafts again"
            save_run(run)
    return runs


def latest_run(project_id: str) -> BatchRun | None:
    runs = list_runs(project_id)
    return runs[-1] if runs else None


def active_batch(project_id: str) -> BatchRun | None:
    run = latest_run(project_id)
    if run is not None and run.status in {"running", "stopping"}:
        return run
    return None


def _order(jobs: list[JobRecord]) -> list[tuple[JobRecord, str | None]]:
    """Group by endpoint, then pipeline, so jobs sharing loaded models run back to back."""
    with_endpoint: list[tuple[JobRecord, str | None]] = []
    for job in jobs:
        try:
            endpoint = comfy_endpoint_for(job)
        except (KeyError, ValueError):
            endpoint = None
        with_endpoint.append((job, endpoint))
    first_seen: dict[tuple[str, str], int] = {}
    for index, (job, endpoint) in enumerate(with_endpoint):
        first_seen.setdefault((endpoint or "~", job.pipeline_id), index)
    endpoint_rank: dict[str, int] = {}
    for (endpoint, _pipeline), index in sorted(first_seen.items(), key=lambda kv: kv[1]):
        endpoint_rank.setdefault(endpoint, index)
    return sorted(
        with_endpoint,
        key=lambda pair: (
            endpoint_rank[pair[1] or "~"],
            first_seen[(pair[1] or "~", pair[0].pipeline_id)],
            pair[0].created_at,
        ),
    )


def _managed_run_active(project_id: str) -> bool:
    from ..managed_runs.store import active_run_for_project

    return active_run_for_project(project_id) is not None


async def send_batch(project_id: str, job_ids: list[str] | None = None) -> BatchRun:
    """Check the GPU, then send drafts one at a time in the background."""
    lock = _send_locks.setdefault(project_id, asyncio.Lock())
    async with lock:
        if active_batch(project_id) is not None:
            raise BatchConflict("A batch is already being sent for this project")
        if _managed_run_active(project_id):
            raise BatchConflict("Stop the managed run before sending a batch")
        drafts = store.list_drafts(project_id)
        if job_ids is not None:
            wanted = set(job_ids)
            missing = wanted - {job.id for job in drafts}
            if missing:
                raise ValueError(f"Not drafts in this project: {', '.join(sorted(missing))}")
            drafts = [job for job in drafts if job.id in wanted]
        if not drafts:
            raise ValueError("The batch is empty")

        ordered = _order(drafts)
        health = await check_endpoints([endpoint for _job, endpoint in ordered if endpoint])
        if any(not item.online for item in health):
            raise GpuOfflineError(health)

        for previous in list_runs(project_id):
            if previous.status == "paused_gpu_offline":
                previous.status = "stopped"
                previous.error = previous.error or "Superseded by a new send"
                save_run(previous)

        now = _now()
        run = BatchRun(
            run_id=f"batch_{uuid.uuid4().hex[:12]}",
            project_id=project_id,
            created_at=now,
            updated_at=now,
            items=[
                BatchItem(
                    job_id=job.id,
                    kind=job.staged.kind if job.staged else GENERIC_KIND,
                    name=job.name,
                    pipeline_id=job.pipeline_id,
                    target_id=job.staged.target_id if job.staged else None,
                    endpoint=endpoint,
                )
                for job, endpoint in ordered
            ],
        )
        save_run(run)
        _run_tasks[run.run_id] = asyncio.create_task(_execute(run))
        _run_tasks[run.run_id].add_done_callback(lambda _t, rid=run.run_id: _run_tasks.pop(rid, None))
        return run


async def wait_for_run(run_id: str) -> None:
    task = _run_tasks.get(run_id)
    if task is not None:
        await asyncio.shield(task)


async def stop_batch(project_id: str) -> BatchRun | None:
    run = active_batch(project_id)
    if run is None:
        return None
    _stop_requests.add(run.run_id)
    run.status = "stopping"
    save_run(run)
    if run.current_job_id:
        await cancel_job(run.current_job_id)
    return run


async def _execute(run: BatchRun) -> None:
    from ..vram import get_orchestrator

    orchestrator = get_orchestrator()
    await orchestrator.hold_comfy_models()
    try:
        await _execute_items(run)
    except Exception as exc:  # never leave a run "running" with no task
        logger.exception("batch %s crashed", run.run_id)
        run.status = "stopped"
        run.error = f"Batch stopped by an internal error: {exc}"
        save_run(run)
    finally:
        _stop_requests.discard(run.run_id)
        try:
            await orchestrator.release_comfy_hold()
        except Exception:
            logger.exception("release_comfy_hold failed after batch %s", run.run_id)


async def _execute_items(run: BatchRun) -> None:
    for item in run.items:
        if item.result != "pending":
            continue
        if run.run_id in _stop_requests:
            break
        job = store.load_job(item.job_id)
        if job is None or job.status != JobStatus.draft:
            item.result = "skipped"
            item.reason = "No longer a draft" if job else "Draft was removed"
            save_run(run)
            continue

        if item.endpoint:
            health = await check_endpoint(item.endpoint)
            if not health.online:
                run.status = "paused_gpu_offline"
                run.error = (
                    f"GPU went offline at {health.url} ({health.reason}). "
                    "Remaining jobs stay in the batch; send again when the GPU is back."
                )
                run.current_job_id = None
                save_run(run)
                return

        try:
            kind = kind_for(job)
            checked = await kind.guard(job)
        except Exception as exc:
            reason = _reason(exc)
            _mark_stale(job, reason)
            item.result, item.reason = "skipped_stale", reason
            save_run(run)
            continue
        if checked != (job.staged.guard_fingerprint if job.staged else ""):
            reason = "Inputs changed since this job was staged; review and stage it again"
            _mark_stale(job, reason)
            item.result, item.reason = "skipped_stale", reason
            save_run(run)
            continue

        try:
            job = await dispatch_pipeline_job(job)
            if kind.commit is not None:
                await kind.commit(job)
        except Exception as exc:
            item.result, item.reason = "failed", _reason(exc)
            latest = store.load_job(job.id)
            if latest is not None and latest.status in ACTIVE_STATUSES:
                await cancel_job(job.id)
            save_run(run)
            continue

        item.result = "sent"
        run.current_job_id = job.id
        save_run(run)
        terminal = await await_pipeline_job(job.id)
        run.current_job_id = None
        if terminal is None:
            item.result, item.reason = "failed", "Job disappeared"
        elif terminal.status == JobStatus.succeeded:
            item.result = "succeeded"
        elif terminal.status == JobStatus.cancelled:
            item.result, item.reason = "cancelled", terminal.error
        elif terminal.status in ACTIVE_STATUSES:
            # The provider is still working (e.g. polling outlived this process task).
            item.result = "sent"
        else:
            item.result, item.reason = "failed", terminal.error
        save_run(run)

    if run.run_id in _stop_requests:
        for item in run.items:
            if item.result == "pending":
                item.result = "stopped"
        run.status = "stopped"
    else:
        run.status = "done"
    run.current_job_id = None
    save_run(run)


def _reason(exc: Exception) -> str:
    detail = getattr(exc, "detail", None)
    if isinstance(detail, dict):
        return str(detail.get("message") or detail.get("code") or detail)
    if detail:
        return str(detail)
    return str(exc) or type(exc).__name__


# --------------------------------------------------------------------------- redo


class RedoRequest(BaseModel):
    notes: str = ""
    prompt: str | None = None
    new_seed: bool = True
    send_now: bool = False


Redo = Callable[[JobRecord, RedoRequest], Awaitable[JobRecord]]
_REDO: dict[str, Redo] = {}
REDOABLE = {JobStatus.succeeded, JobStatus.failed, JobStatus.cancelled}
PROMPT_KEYS = ("generation_prompt", "prompt", "description", "compiled_prompt")


def register_redo(pipeline_ids: list[str], handler: Redo) -> None:
    for pipeline_id in pipeline_ids:
        _REDO[pipeline_id] = handler


async def redo_job(job_id: str, request: RedoRequest) -> JobRecord:
    """Stage (and optionally send) a new job based on a finished one. The original is kept."""
    original = store.load_job(job_id)
    if original is None:
        raise LookupError(f"Job not found: {job_id}")
    if original.status not in REDOABLE:
        raise ValueError(f"Only finished, failed or cancelled jobs can be redone (this one is {original.status.value})")
    if not original.project_id:
        raise ValueError("Redo needs a job that belongs to a project")
    handler = _REDO.get(original.pipeline_id, _generic_redo)
    staged = await handler(original, request)
    if request.send_now:
        await send_batch(original.project_id, [staged.id])
    return store.load_job(staged.id) or staged


def apply_prompt_edits(params: dict[str, Any], request: RedoRequest) -> dict[str, Any]:
    params = dict(params)
    key = next((k for k in PROMPT_KEYS if isinstance(params.get(k), str)), None)
    if request.prompt is not None and request.prompt.strip():
        if key is None:
            raise ValueError("This job has no prompt to edit; use notes instead")
        params[key] = request.prompt.strip()
    notes = request.notes.strip()
    if notes:
        if key is None:
            raise ValueError("This job has no prompt the notes can be applied to")
        params[key] = f"{params[key].rstrip()}\n\nRevision notes: {notes}"
    return params


async def _generic_redo(original: JobRecord, request: RedoRequest) -> JobRecord:
    # Clicking Redo is the user's explicit approval, so the plain job kind applies:
    # its inputs are fixed copies of the original's.
    params = apply_prompt_edits(original.params, request)
    return await stage_job(
        kind=GENERIC_KIND,
        project_id=original.project_id or "",
        pipeline_id=original.pipeline_id,
        asset_kind=original.asset_kind,
        name=original.name,
        notes=original.notes,
        params=params,
        images=store.load_input_files(original.id),
        target_id=None,
        redo_of=original.id,
        seed=None if request.new_seed else original.seed,
        fixed_seed=False if request.new_seed else original.fixed_seed,
        replace_existing=False,
    )
