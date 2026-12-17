"""Batch handlers for Director job kinds: Layouts and Actor designs.

H3 videos are registered next to their preflight in ``app.api.projects``.
Each guard re-runs the checks that guarded the job when it was staged and
returns a fingerprint of what it checked; ``app.core.jobs.batch`` compares it
with the fingerprint saved at staging before anything is sent.
"""

from __future__ import annotations

import logging

from ...core.jobs import batch
from ...core.projects.layouts import LayoutBrief, mirror_legacy_layout_fields
from ...core.projects.models import ShotStatus
from ...core.projects.store import load_project, load_shot, save_shot
from ...core.schemas import JobRecord, JobStatus
from .asset_catalog import _script_hash

logger = logging.getLogger("director_studio.batch")


# ---------------------------------------------------------------------- Layouts


def _layout_target(job: JobRecord):
    params = job.params or {}
    project_id = str(params.get("project_id") or job.project_id or "")
    shot_id = str(params.get("shot_id") or "")
    shot = load_shot(project_id, shot_id) if project_id and shot_id else None
    if shot is None:
        raise ValueError(f"Shot {shot_id or '?'} no longer exists")
    return shot, str(params.get("layout_ref_id") or "")


async def layout_guard(job: JobRecord) -> str:
    """Same checks as queue_reference_frame: no active H3, sources present, ≤3 images."""
    from .service import DirectorService

    params = job.params or {}
    shot, layout_ref_id = _layout_target(job)
    project = load_project(shot.project_id)
    if project is None:
        raise ValueError("Project no longer exists")
    if shot.status in {ShotStatus.queued, ShotStatus.running}:
        raise ValueError(f"shot {shot.id} has an active H3 job")
    if not any(layout.id == layout_ref_id for layout in shot.layout_refs):
        raise ValueError("The staged Layout was removed from the shot")
    script_hash = _script_hash(project.script_text)
    if script_hash != params.get("visual_project_script_hash"):
        raise ValueError("The script changed after this Layout was directed")
    brief = LayoutBrief.model_validate(params.get("layout_brief") or {})
    packed = DirectorService(plan_provider=None)._collect_layout_brief_refs(brief)  # type: ignore[arg-type]
    if len(packed["images"]) > 3:
        raise ValueError("Qwen Layout generation accepts at most 3 source images")
    return batch.fingerprint(
        {
            "script_hash": script_hash,
            "layout_ref_id": layout_ref_id,
            "layout_brief": params.get("layout_brief"),
            "compiled_prompt": params.get("compiled_prompt"),
        },
        packed["images"],
    )


def _update_layout_ref(job: JobRecord, *, remove: bool = False, status: JobStatus | None = None) -> None:
    try:
        shot, layout_ref_id = _layout_target(job)
    except ValueError:
        return
    refs = []
    for layout in shot.layout_refs:
        if layout.id != layout_ref_id or layout.job_id != job.id:
            if remove and layout.superseded_by == layout_ref_id:
                # A revision that never ran no longer replaces its original.
                layout = layout.model_copy(update={"superseded_by": None})
            refs.append(layout)
        elif not remove:
            refs.append(layout.model_copy(update={"job_status": status}))
    update: dict = {"layout_refs": refs}
    if not remove and shot.status not in {ShotStatus.queued, ShotStatus.running}:
        update["status"] = ShotStatus.ref_frame_pending
        update["blocked_reasons"] = []
    compat = (job.params or {}).get("compatibility_primary_layout_id")
    save_shot(
        mirror_legacy_layout_fields(
            shot.model_copy(update=update),
            compatibility_primary_layout_id=None if remove else compat,
        )
    )


async def layout_commit(job: JobRecord) -> None:
    _update_layout_ref(job, status=JobStatus.queued)


def layout_discard(job: JobRecord) -> None:
    _update_layout_ref(job, remove=True)


# ------------------------------------------------------------------- Actor designs


def actor_proposal_args(job: JobRecord) -> dict:
    from .tool_handlers.actor import _load_proposal

    proposal = _load_proposal(job.project_id or "")
    if (
        proposal is None
        or proposal.get("id") != (job.staged.target_id if job.staged else None)
        or proposal.get("job_id") != job.id
        or proposal.get("state") != "staged"
    ):
        raise ValueError("The approved Actor proposal changed after this job was staged")
    return proposal


async def actor_guard(job: JobRecord) -> str:
    """The approved proposal must still be the one staged, with the same fields."""
    proposal = actor_proposal_args(job)
    return batch.fingerprint({"proposal_id": proposal["id"], "args": proposal["args"]})


async def actor_commit(job: JobRecord) -> None:
    from .tool_handlers.actor import _load_proposal, _save_proposal

    proposal = _load_proposal(job.project_id or "")
    if proposal and proposal.get("job_id") == job.id:
        proposal["state"] = "confirmed"
        _save_proposal(job.project_id or "", proposal)


def actor_discard(job: JobRecord) -> None:
    from .tool_handlers.actor import _load_proposal, _save_proposal

    proposal = _load_proposal(job.project_id or "")
    if proposal and proposal.get("job_id") == job.id and proposal.get("state") == "staged":
        proposal["state"] = "discarded"
        _save_proposal(job.project_id or "", proposal)


def register() -> None:
    batch.register_kind(
        batch.BatchKind(kind="layout", guard=layout_guard, commit=layout_commit, discard=layout_discard)
    )
    batch.register_kind(
        batch.BatchKind(kind="actor", guard=actor_guard, commit=actor_commit, discard=actor_discard)
    )


register()
