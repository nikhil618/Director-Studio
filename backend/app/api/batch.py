"""Project batch API: stage jobs, check the GPU, send, stop, and redo jobs."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from ..agents.director import DirectorService
from ..core.jobs import batch as batch_jobs
from ..core.jobs import list_drafts, load_job
from ..core.projects.store import load_project, load_shot, save_project, save_shot
from ..core.schemas import JobRecord
from .projects import (
    H3SubmitOptions,
    _batch_service,
    batch_director_service,
    get_director_service,
    stage_h3_shot,
)

router = APIRouter(tags=["batch"])


def _project_or_404(project_id: str):
    project = load_project(project_id)
    if project is None:
        raise HTTPException(404, "Project not found")
    return project


def _gpu_offline(exc: batch_jobs.GpuOfflineError) -> HTTPException:
    return HTTPException(
        409,
        detail={
            "code": exc.code,
            "message": str(exc),
            "endpoints": [item.as_dict() for item in exc.endpoints],
        },
    )


def _batch_state(project_id: str) -> dict[str, Any]:
    run = batch_jobs.latest_run(project_id)
    return {
        "mode_enabled": batch_jobs.batch_mode_enabled(project_id),
        "drafts": [job.model_dump(mode="json") for job in list_drafts(project_id)],
        "last_run": run.model_dump(mode="json") if run is not None else None,
    }


@router.get("/projects/{project_id}/batch")
async def get_batch(project_id: str) -> dict[str, Any]:
    _project_or_404(project_id)
    return _batch_state(project_id)


class BatchModeBody(BaseModel):
    # None returns the project to the server default.
    enabled: bool | None


@router.put("/projects/{project_id}/batch/mode")
async def set_batch_mode(project_id: str, body: BatchModeBody) -> dict[str, Any]:
    project = _project_or_404(project_id)
    save_project(project.model_copy(update={"batch_mode": body.enabled}))
    return _batch_state(project_id)


@router.get("/projects/{project_id}/batch/gpu-status")
async def get_gpu_status(project_id: str) -> dict[str, Any]:
    _project_or_404(project_id)
    endpoints = batch_jobs.endpoints_for(list_drafts(project_id)) or batch_jobs.configured_endpoints()
    health = await batch_jobs.check_endpoints(endpoints)
    return {
        "online": all(item.online for item in health),
        "endpoints": [item.as_dict() for item in health],
    }


class StageBody(BaseModel):
    kind: Literal["h3", "layout"]
    shot_id: str
    options: H3SubmitOptions | None = None
    directing_request: str = ""


@router.post("/projects/{project_id}/batch/stage")
async def stage_endpoint(
    project_id: str,
    body: StageBody,
    svc: DirectorService = Depends(get_director_service),
) -> dict[str, Any]:
    _project_or_404(project_id)
    shot = load_shot(project_id, body.shot_id)
    if shot is None:
        raise HTTPException(404, "Shot not found")
    try:
        if body.kind == "h3":
            job = await stage_h3_shot(body.shot_id, svc, body.options)
        else:
            before = {layout.id for layout in shot.layout_refs}
            updated = await svc.queue_reference_frame(
                body.shot_id, brief=None, force=True,
                directing_request=body.directing_request, stage=True,
            )
            created = next((l for l in updated.layout_refs if l.id not in before and l.job_id), None)
            if created is None:
                reasons = updated.blocked_reasons or ["No Layout job was staged"]
                raise ValueError("; ".join(reasons))
            job = load_job(created.job_id)
    except batch_jobs.BatchConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"job": job.model_dump(mode="json") if job else None, **_batch_state(project_id)}


class SendBody(BaseModel):
    job_ids: list[str] | None = None


@router.post("/projects/{project_id}/batch/send")
async def send_endpoint(
    project_id: str,
    body: SendBody | None = None,
    svc: DirectorService = Depends(get_director_service),
) -> dict[str, Any]:
    _project_or_404(project_id)
    # The send task copies this context, so H3 guards use the same service.
    batch_director_service.set(svc)
    try:
        run = await batch_jobs.send_batch(project_id, body.job_ids if body else None)
    except batch_jobs.GpuOfflineError as exc:
        raise _gpu_offline(exc) from exc
    except batch_jobs.BatchConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"run": run.model_dump(mode="json"), **_batch_state(project_id)}


@router.post("/projects/{project_id}/batch/stop")
async def stop_endpoint(project_id: str) -> dict[str, Any]:
    _project_or_404(project_id)
    await batch_jobs.stop_batch(project_id)
    return _batch_state(project_id)


@router.delete("/projects/{project_id}/batch/{job_id}")
async def discard_endpoint(project_id: str, job_id: str) -> dict[str, Any]:
    job = load_job(job_id)
    if job is None or (job.project_id or None) != project_id:
        raise HTTPException(404, "Draft not found in this project")
    try:
        batch_jobs.discard_draft(job_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return _batch_state(project_id)


@router.post("/jobs/{job_id}/redo")
async def redo_endpoint(
    job_id: str,
    body: batch_jobs.RedoRequest,
    svc: DirectorService = Depends(get_director_service),
) -> dict[str, Any]:
    """Stage a new job from a finished one (optionally sending it now). The original is kept."""
    batch_director_service.set(svc)
    send_now = body.send_now
    try:
        staged = await batch_jobs.redo_job(job_id, body.model_copy(update={"send_now": False}))
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except batch_jobs.BatchConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    sent, send_error = False, None
    if send_now:
        try:
            await batch_jobs.send_batch(staged.project_id or "", [staged.id])
            sent = True
        except batch_jobs.GpuOfflineError as exc:
            send_error = {"code": exc.code, "message": str(exc),
                          "endpoints": [item.as_dict() for item in exc.endpoints]}
        except (batch_jobs.BatchConflict, ValueError) as exc:
            send_error = {"code": "send_failed", "message": str(exc)}
    latest: JobRecord = load_job(staged.id) or staged
    return {"job": latest.model_dump(mode="json"), "sent": sent, "send_error": send_error}


# --------------------------------------------------------------- Layout redo


async def _layout_redo(original: JobRecord, request: batch_jobs.RedoRequest) -> JobRecord:
    """Redo a Layout: notes become shot feedback, and the previous Layout is the review image."""
    from ..core.projects.layouts import LayoutBrief

    params = original.params or {}
    project_id = str(params.get("project_id") or original.project_id or "")
    shot_id = str(params.get("shot_id") or "")
    shot = load_shot(project_id, shot_id) if shot_id else None
    if shot is None:
        raise ValueError("This Layout job is not linked to an existing shot")
    notes = "\n\n".join(p for p in (request.notes.strip(), (request.prompt or "").strip()) if p)
    if notes:
        shot = shot.model_copy(update={"feedback": notes})
        save_shot(shot)
    svc = _batch_service()
    compatibility = bool(params.get("compatibility_primary_layout_id"))
    brief = None if compatibility else LayoutBrief.model_validate(params.get("layout_brief") or {})
    before = {layout.id for layout in shot.layout_refs}
    updated = await svc.queue_reference_frame(
        shot_id, brief=brief, force=True, directing_request=notes,
        stage=True, redo_of=original.id,
    )
    created = next((l for l in updated.layout_refs if l.id not in before and l.job_id), None)
    if created is None:
        reasons = updated.blocked_reasons or ["No Layout job was staged"]
        raise ValueError("; ".join(str(r) for r in reasons))
    job = load_job(created.job_id or "")
    if job is None:
        raise ValueError("The staged Layout job is missing")
    return job


async def _gpt_layout_redo(original: JobRecord, request: batch_jobs.RedoRequest) -> JobRecord:
    raise ValueError("GPT Layouts are regenerated through the Director chat, not Redo")


batch_jobs.register_redo(["qwen21_layout", "ref_frame"], _layout_redo)
batch_jobs.register_redo(["gpt_ref_frame"], _gpt_layout_redo)
