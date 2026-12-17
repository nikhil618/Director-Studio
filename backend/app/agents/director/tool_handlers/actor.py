"""Actor design generation and acceptance tools."""

from __future__ import annotations

import json
import os
import re
import uuid
from typing import Any

from ....config import settings
from ....core.library.store import load_asset
from ....core.projects.store import project_dir
from ....core.schemas import JobStatus
from ..intent import (
    actor_acceptance_intent,
    actor_design_intent,
    explicit_gpt_image_intent,
    normalize_text,
)


def _proposal_path(project_id: str):
    return project_dir(project_id) / "agent" / "pending_actor_design.json"


def _load_proposal(project_id: str) -> dict[str, Any] | None:
    path = _proposal_path(project_id)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _save_proposal(project_id: str, proposal: dict[str, Any]) -> None:
    path = _proposal_path(project_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(proposal, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def actor_review_text(project_id: str, proposal_id: str) -> str | None:
    """Display exactly the saved fields that approval will run."""
    pending = _load_proposal(project_id)
    if not pending or pending["state"] != "pending" or pending["id"] != proposal_id:
        return None
    args = pending["args"]
    lines = [f"{args['name']} ({args['provider']})", args["description"]]
    for key, label in (("body_description", "Build"), ("hair_description", "Hair"),
                       ("wardrobe_description", "Wardrobe")):
        if args.get(key):
            lines.append(f"{label} · {args[key]}")
    lines.append(f"Generation prompt\n{args['generation_prompt']}")
    return "\n\n".join(lines)


def runtime_list_drafts(project_id: str) -> list:
    from ....core.jobs import list_drafts

    return list_drafts(project_id)


def _confirms_actor_proposal(message: str) -> bool:
    # Approval must be an unqualified reply, not a sentence changing the design.
    return bool(re.fullmatch(
        r"(?:确认|确认生成|可以|同意|开始生成|生成吧|就这样|yes|confirm|i confirm|approve|i approve|generate|go ahead)[。.!！\s]*",
        normalize_text(message),
        flags=re.I,
    ))


async def handle_actor_tool(
    *,
    name: str,
    args: dict[str, Any],
    project_id: str,
    user_feedback: str,
    runtime: Any,
    actions: list[str],
    notes: list[str],
    result_payloads: list[dict[str, Any]] | None,
    images: list[Any] | None,
) -> bool:
    """Handle Actor-domain tools and return whether the name was recognized."""
    if name == "queue_actor_design":
        actor_name = str(args.get("name") or "").strip()
        description = str(args.get("description") or "").strip()
        generation_prompt = str(args.get("generation_prompt") or "").strip()
        requested_provider = str(args.get("provider") or "local").strip().lower()
        explicitly_local = bool(
            re.search(
                r"(?:本地|local).{0,20}(?:生成|生图|generator)|"
                r"(?:生成|生图|use).{0,20}(?:本地|local)",
                normalize_text(user_feedback),
                flags=re.I,
            )
        )
        explicitly_gpt = bool(
            explicit_gpt_image_intent(user_feedback)
            or (
                actor_design_intent(user_feedback)
                and re.search(
                    r"\b(?:chatgpt|gpt(?:-[a-z0-9.]+)?)\b",
                    normalize_text(user_feedback),
                    flags=re.I,
                )
            )
        )
        provider = "gpt" if explicitly_gpt and not explicitly_local else "local"
        if not actor_name or not description or not generation_prompt:
            raise ValueError(
                "queue_actor_design requires name, description, and generation_prompt"
            )
        if requested_provider not in {"gpt", "local"}:
            raise ValueError("queue_actor_design provider must be gpt or local")
        proposed_args = {
            "name": actor_name,
            "description": description,
            "body_description": str(args.get("body_description") or "").strip(),
            "hair_description": str(args.get("hair_description") or "").strip(),
            "wardrobe_description": str(args.get("wardrobe_description") or "").strip(),
            "generation_prompt": generation_prompt,
            "provider": provider,
        }
        pending = _load_proposal(project_id)
        if (not pending or pending.get("state") != "pending"
                or pending.get("args") != proposed_args
                or pending.get("request_message") != normalize_text(user_feedback)):
            pending = {
                "id": f"ades_{uuid.uuid4().hex[:12]}",
                "args": proposed_args,
                "request_message": normalize_text(user_feedback),
                "state": "pending",
            }
            _save_proposal(project_id, pending)
        notes.append(
            f"Actor design proposal {pending['id']} for {actor_name} ({provider}) is pending. "
            "No generation job was started. Show the proposed identity, wardrobe, and "
            'prompt to the user. The chat provides Approve and Modify buttons. Do not request a typed reply.'
        )
        if result_payloads is not None:
            result_payloads.append({
                "ok": True,
                "confirmation_required": True,
                "proposal_id": pending["id"],
                "proposal": proposed_args,
            })
        actions.append(f"propose_actor_design:{pending['id']}")
        return True

    if name == "confirm_actor_design":
        pending = _load_proposal(project_id)
        proposal_id = str(args.get("proposal_id") or "").strip()
        if pending is None or pending.get("id") != proposal_id:
            raise ValueError("Actor design proposal not found in this project")
        if pending.get("state") != "pending":
            raise ValueError("Actor design proposal was already confirmed")
        if not _confirms_actor_proposal(user_feedback) or (
            normalize_text(user_feedback) == pending.get("request_message")
        ):
            raise ValueError(
                "confirm_actor_design requires an unqualified confirmation in a later user reply. "
                'Use Approve to run the saved proposal unchanged.'
            )
        proposed_args = pending["args"]
        actor_name = proposed_args["name"]
        description = proposed_args["description"]
        generation_prompt = proposed_args["generation_prompt"]
        provider = proposed_args["provider"]
        if provider == "gpt" and not settings.gpt_bridge_configured:
            raise runtime.gpt_tool_error(
                "configuration",
                "Configure the local ChatGPT Bridge before generating a GPT Actor design",
            )
        pipeline_id = "gpt_actor" if provider == "gpt" else "actor"
        actor_params = {
            "description": description,
            "body_description": proposed_args["body_description"],
            "hair_description": proposed_args["hair_description"],
            "wardrobe_description": proposed_args["wardrobe_description"],
            "generation_prompt": generation_prompt,
            "has_actor_ref": False,
            "has_wardrobe_ref": False,
            "mode": "text",
            "provider": provider,
        }
        from ....core.jobs import batch as batch_jobs

        if batch_jobs.batch_mode_enabled(project_id):
            # Approval stages the design; it generates when the user sends the batch.
            staged = await batch_jobs.stage_job(
                kind="actor",
                project_id=project_id,
                pipeline_id=pipeline_id,
                asset_kind="actors",
                name=actor_name,
                notes=description,
                params=actor_params,
                images={},
                target_id=pending["id"],
                guard_fingerprint="",
            )
            pending["state"] = "staged"
            pending["job_id"] = staged.id
            _save_proposal(project_id, pending)
            await batch_jobs.seal_fingerprint(staged)
            draft_count = len(runtime_list_drafts(project_id))
            actions.append(f"stage_actor_design:{staged.id}")
            if result_payloads is not None:
                result_payloads.append({
                    "ok": True,
                    "staged": True,
                    "provider": provider,
                    "job_id": staged.id,
                    "batch_size": draft_count,
                })
            notes.append(
                f"Actor design for {actor_name} is staged in the batch as job {staged.id} "
                f"({draft_count} job(s) waiting). Nothing was sent to the GPU. It will generate "
                "when the user sends the batch; review it then and say 'Save this image' to keep it."
            )
            return True

        job = runtime.create_job(
            pipeline_id=pipeline_id,
            asset_kind="actors",
            name=actor_name,
            notes=description,
            params=actor_params,
            project_id=project_id,
        )
        pending["state"] = "confirmed"
        pending["job_id"] = job.id
        _save_proposal(project_id, pending)
        await runtime.start_pipeline_job(job, images={})
        terminal = await runtime.await_pipeline_job(job.id)
        if terminal is None:
            raise ValueError(f"Actor design job disappeared: {job.id}")
        if terminal.status != JobStatus.succeeded:
            raise ValueError(
                str(
                    terminal.error
                    or f"Actor design job status is {terminal.status.value}"
                )
            )
        preview = next(
            (
                terminal.outputs[key]
                for key in (
                    "master",
                    "fullbody_threeview",
                    "asset_sheet",
                    "bust_threeview",
                )
                if key in terminal.outputs and terminal.outputs[key].url
            ),
            None,
        )
        if preview is None or not preview.url:
            raise ValueError("Actor design completed without a preview image")
        actions.append(f"actor_design:{terminal.id}")
        if images is not None:
            images.append(
                runtime.chat_image_factory(
                    url=preview.url,
                    caption=f"Actor design · {actor_name} · {terminal.id}",
                )
            )
        if result_payloads is not None:
            result_payloads.append(
                {
                    "ok": True,
                    "provider": provider,
                    "job_id": terminal.id,
                    "review_status": "pending_review",
                }
            )
        notes.append(
            f"Actor design job {terminal.id} is ready for review. "
            "Say 'Save this image' to save it to the Actor library."
        )
        return True

    if name == "accept_actor_design":
        if not actor_acceptance_intent(user_feedback):
            raise ValueError(
                "accept_actor_design requires explicit acceptance in the current user turn"
            )
        job_id = str(args.get("job_id") or "").strip()
        job = runtime.load_job(job_id)
        if (
            job is None
            or job.pipeline_id not in {"actor", "gpt_actor"}
            or job.asset_kind != "actors"
            or (job.project_id or None) != project_id
        ):
            raise ValueError(f"Actor design job not found in this project: {job_id}")
        if job.status != JobStatus.succeeded:
            raise ValueError(
                f"Actor design job status is {job.status.value}; it cannot be saved"
            )
        if job.library_asset_id:
            actor_asset = load_asset("actors", job.library_asset_id)
            if actor_asset is None:
                raise ValueError(f"Saved Actor asset is missing: {job.library_asset_id}")
        else:
            actor_asset = runtime.get_pipeline(job.pipeline_id).save_to_library(
                job,
                name=str(args.get("name") or "").strip() or None,
                notes=str(args.get("notes") or "").strip() or None,
                project_id=project_id,
            )
        actions.append(f"accept_actor_design:{actor_asset.id}")
        preview_url = next(
            (
                actor_asset.urls.get(key)
                for key in (
                    "master",
                    "fullbody_threeview",
                    "asset_sheet",
                    "bust_threeview",
                )
                if actor_asset.urls.get(key)
            ),
            None,
        )
        if images is not None and preview_url:
            images.append(
                runtime.chat_image_factory(
                    url=preview_url,
                    caption=f"Actor · {actor_asset.name}",
                )
            )
        notes.append(
            f"Saved Actor {actor_asset.id} ({actor_asset.name}) to this project's library."
        )
        return True

    return False
