from __future__ import annotations

import asyncio
import copy
import ipaddress
import json
import logging
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from ...config import settings

logger = logging.getLogger(__name__)

# A remote ComfyUI behind a proxy (RunPod, Cloudflare) can drop single status
# reads while the job keeps running. Retry reads for this long before failing.
_STATUS_RETRY_WINDOW_SEC = 120.0


class ComfyError(RuntimeError):
    pass


def comfy_auth() -> httpx.Auth | None:
    """HTTP Basic credentials for ComfyUI, or None when no password is configured."""
    password = (settings.comfy_password or "").strip()
    if not password:
        return None
    return httpx.BasicAuth(settings.comfy_username or "comfy", password)


def _is_loopback_url(url: str) -> bool:
    host = (urlsplit(url).hostname or "").strip().lower()
    if host in {"localhost", ""}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def use_direct_transport() -> bool:
    """Whether local Comfy workflows should bypass comfy-mcp and use the HTTP API.

    comfy-mcp only supports an unauthenticated, plain-http, loopback ComfyUI.
    ``auto`` therefore selects direct for a password, https, or a remote host.
    """
    mode = settings.comfy_transport
    if mode == "direct":
        return True
    if mode == "mcp":
        return False
    url = settings.comfy_base_url
    return (
        bool((settings.comfy_password or "").strip())
        or urlsplit(url).scheme.lower() == "https"
        or not _is_loopback_url(url)
    )


def repair_save_video_codec(
    graph: dict[str, Any], object_info: dict[str, Any] | None
) -> dict[str, Any]:
    """Bridge the old and new ComfyUI SaveVideo input layouts.

    Newer ComfyUI nests the codec under the ``format`` dynamic combo and expects
    ``format.codec``; older graphs carry a top-level ``codec``. ComfyUI ignores
    unknown inputs, so adding the nested key is safe for both layouts.
    """
    save_video = (object_info or {}).get("SaveVideo") or {}
    required = ((save_video.get("input") or {}).get("required") or {})
    if object_info is not None and "codec" in required:
        return graph  # old layout server: top-level codec is correct
    repaired = graph
    for node_id, node in graph.items():
        if not isinstance(node, dict) or node.get("class_type") != "SaveVideo":
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict) or "format.codec" in inputs:
            continue
        codec = inputs.get("codec")
        if not isinstance(codec, str) or not codec:
            continue
        if repaired is graph:
            repaired = copy.deepcopy(graph)
        repaired[node_id]["inputs"]["format.codec"] = codec
    return repaired


def validate_against_object_info(
    graph: dict[str, Any], object_info: dict[str, Any]
) -> dict[str, Any]:
    """Check node classes and required inputs against a live ComfyUI catalog.

    Returns the same shape as the comfy-mcp validator:
    ``{"valid": bool, "errors": [{"code", "node_id", "message", ...}], ...}``.
    Enum values and tensor shapes are left to ComfyUI's own /prompt validation.
    """
    errors: list[dict[str, Any]] = []
    for node_id, node in graph.items():
        if not isinstance(node, dict):
            continue
        class_type = str(node.get("class_type") or "")
        spec = object_info.get(class_type)
        if not isinstance(spec, dict):
            errors.append({
                "code": "missing_node_type",
                "node_id": str(node_id),
                "class_type": class_type,
                "message": (
                    f"Node {node_id}: ComfyUI has no node type {class_type!r}; "
                    "install its custom node pack on the server"
                ),
            })
            continue
        inputs = node.get("inputs") if isinstance(node.get("inputs"), dict) else {}
        required = ((spec.get("input") or {}).get("required") or {})
        for name in required:
            # Dynamic inputs appear in the API graph as ``name.sub`` keys.
            if name in inputs or any(key.startswith(f"{name}.") for key in inputs):
                continue
            errors.append({
                "code": "required_input_missing",
                "node_id": str(node_id),
                "class_type": class_type,
                "field": name,
                "message": f"Node {node_id} ({class_type}): required input {name!r} is missing",
            })
    return {
        "valid": not errors,
        "errors": errors,
        "warnings": [],
        "validator": "director-studio-direct",
        "node_count": sum(1 for node in graph.values() if isinstance(node, dict)),
    }


class ComfyClient:
    def __init__(self, base_url: str | None = None) -> None:
        self.base_url = (base_url or settings.comfy_base_url).rstrip("/")
        self.client_id = str(uuid.uuid4())

    def _http(self, timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=timeout, auth=comfy_auth())

    @staticmethod
    def _raise_auth(response: httpx.Response, action: str) -> None:
        if response.status_code == 401:
            hint = (
                "set DS_COMFY_PASSWORD in backend/.env"
                if comfy_auth() is None
                else "check DS_COMFY_PASSWORD"
            )
            raise ComfyError(f"{action}: ComfyUI rejected the request (401 Unauthorized); {hint}")

    async def health(self) -> dict[str, Any]:
        async with self._http(5.0) as client:
            r = await client.get(f"{self.base_url}/system_stats")
            r.raise_for_status()
            return r.json()

    async def get_object_info(self) -> dict[str, Any]:
        """Return live ComfyUI node metadata used for workflow boundary labels."""
        async with self._http(60.0) as client:
            response = await client.get(f"{self.base_url}/object_info")
            self._raise_auth(response, "object_info")
            response.raise_for_status()
            payload = response.json()
        if not isinstance(payload, dict):
            raise ComfyError("ComfyUI /object_info returned a non-object response")
        return payload

    async def validate_workflow(self, graph: dict[str, Any]) -> dict[str, Any]:
        """Validate a graph against the live server without queueing it."""
        object_info = await self.get_object_info()
        graph = repair_save_video_codec(graph, object_info)
        payload = validate_against_object_info(graph, object_info)
        if payload.get("valid") is not True:
            detail = "; ".join(str(item["message"]) for item in payload["errors"])
            raise ComfyError(f"Workflow validation failed: {detail}")
        return payload

    async def prepare_workflow(self, graph: dict[str, Any]) -> dict[str, Any]:
        """Apply server-specific compatibility repairs before queueing."""
        try:
            object_info = await self.get_object_info()
        except Exception as exc:  # noqa: BLE001 - repairs are best effort
            logger.warning("object_info unavailable, queueing graph unchanged: %s", exc)
            return graph
        return repair_save_video_codec(graph, object_info)

    async def upload_image(
        self,
        data: bytes,
        filename: str,
        *,
        image_type: str = "input",
        overwrite: bool = True,
    ) -> str:
        """Upload a file (image, audio or video) to ComfyUI's input folder."""
        files = {
            "image": (filename, data, _guess_mime(filename)),
        }
        form = {
            "type": image_type,
            "overwrite": "true" if overwrite else "false",
        }
        async with self._http(600.0) as client:
            r = await client.post(f"{self.base_url}/upload/image", files=files, data=form)
            self._raise_auth(r, "Upload")
            if r.status_code >= 400:
                raise ComfyError(f"Upload failed ({r.status_code}): {r.text[:500]}")
            payload = r.json()
            # {"name": "...", "subfolder": "", "type": "input"}
            name = payload.get("name")
            sub = payload.get("subfolder") or ""
            if not name:
                raise ComfyError(f"Unexpected upload response: {payload}")
            return f"{sub}/{name}".lstrip("/") if sub else name

    async def queue_prompt(self, prompt: dict[str, Any]) -> str:
        body = {"prompt": prompt, "client_id": self.client_id}
        async with self._http(60.0) as client:
            r = await client.post(f"{self.base_url}/prompt", json=body)
            self._raise_auth(r, "Queue prompt")
            if r.status_code >= 400:
                raise ComfyError(f"Queue prompt failed ({r.status_code}): {r.text[:800]}")
            data = r.json()
            if "error" in data:
                raise ComfyError(json.dumps(data["error"], ensure_ascii=False)[:800])
            node_errors = data.get("node_errors") or {}
            if node_errors:
                raise ComfyError(f"Node errors: {json.dumps(node_errors, ensure_ascii=False)[:800]}")
            prompt_id = data.get("prompt_id")
            if not prompt_id:
                raise ComfyError(f"No prompt_id in response: {data}")
            return prompt_id

    async def get_history(self, prompt_id: str) -> dict[str, Any] | None:
        async with self._http(30.0) as client:
            r = await client.get(f"{self.base_url}/history/{prompt_id}")
            if r.status_code == 404:
                return None
            self._raise_auth(r, "History")
            r.raise_for_status()
            data = r.json()
            return data.get(prompt_id)

    async def wait_for_completion(
        self,
        prompt_id: str,
        *,
        poll_interval: float | None = None,
        timeout: float | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        poll_interval = poll_interval if poll_interval is not None else settings.poll_interval_sec
        timeout = timeout if timeout is not None else settings.job_timeout_sec
        loop = asyncio.get_running_loop()
        elapsed = 0.0
        failing_since: float | None = None
        while elapsed < timeout:
            if cancel_event and cancel_event.is_set():
                raise ComfyError("Job cancelled")
            try:
                hist = await self.get_history(prompt_id)
                failing_since = None
            except ComfyError:
                raise
            except (httpx.HTTPError, ValueError) as exc:
                # Transient proxy/network failure: the job may still be running.
                now = loop.time()
                failing_since = failing_since if failing_since is not None else now
                failing_for = now - failing_since
                if failing_for > _STATUS_RETRY_WINDOW_SEC:
                    raise ComfyError(
                        f"Lost contact with ComfyUI for {failing_for:.0f}s while waiting "
                        f"for prompt {prompt_id}; the remote job may still be running: {exc}"
                    ) from exc
                logger.warning("ComfyUI status read failed for %s (retrying): %s", prompt_id, exc)
                hist = None
            if hist and hist.get("outputs") is not None:
                status = (hist.get("status") or {})
                if status.get("status_str") == "error" or status.get("completed") is False:
                    msgs = status.get("messages") or []
                    raise ComfyError(f"ComfyUI job failed: {msgs!r}"[:800])
                return hist
            await asyncio.sleep(poll_interval)
            elapsed += poll_interval
        raise ComfyError(f"Timed out after {timeout:.0f}s waiting for prompt {prompt_id}")

    async def download_image(
        self,
        filename: str,
        *,
        subfolder: str = "",
        folder_type: str = "output",
    ) -> bytes:
        """Download one output file (image, video or audio) via /view."""
        params = {
            "filename": filename,
            "subfolder": subfolder,
            "type": folder_type,
        }
        async with self._http(600.0) as client:
            r = await client.get(f"{self.base_url}/view", params=params)
            self._raise_auth(r, "Download")
            if r.status_code >= 400:
                raise ComfyError(f"Download failed ({r.status_code}) for {filename}")
            return r.content

    async def interrupt(self, prompt_id: str | None = None) -> None:
        """Cancel one prompt: drop it from the queue, then interrupt it if running.

        Newer ComfyUI only interrupts the given prompt_id; older builds ignore the
        body and interrupt whatever is currently executing.
        """
        async with self._http(10.0) as client:
            if prompt_id:
                await client.post(f"{self.base_url}/queue", json={"delete": [prompt_id]})
                await client.post(f"{self.base_url}/interrupt", json={"prompt_id": prompt_id})
            else:
                await client.post(f"{self.base_url}/interrupt")

    async def free_memory(
        self,
        *,
        unload_models: bool = True,
        free_memory: bool = True,
    ) -> dict[str, Any]:
        """
        Ask ComfyUI to unload models and free GPU memory (POST /free).

        Returns a small stats snapshot {vram_before, vram_after, free_bytes_gained}.
        Used before Director LLM turns so Ollama can reclaim VRAM after image/video jobs.
        """
        body = {
            "unload_models": unload_models,
            "free_memory": free_memory,
        }

        async def _vram_free() -> int | None:
            try:
                async with self._http(10.0) as client:
                    r = await client.get(f"{self.base_url}/system_stats")
                    if r.status_code >= 400:
                        return None
                    data = r.json()
                    devices = data.get("devices") or []
                    if not devices:
                        return None
                    # torch free or total-used depending on Comfy build
                    d0 = devices[0]
                    if "vram_free" in d0:
                        return int(d0["vram_free"])
                    total = d0.get("vram_total")
                    used = d0.get("vram_used") or d0.get("torch_vram_used")
                    if total is not None and used is not None:
                        return int(total) - int(used)
                    return None
            except Exception:
                return None

        before = await _vram_free()
        async with self._http(120.0) as client:
            # Primary endpoint (ComfyUI core)
            r = await client.post(f"{self.base_url}/free", json=body)
            if r.status_code >= 400:
                # Some builds expose /api/free
                r2 = await client.post(f"{self.base_url}/api/free", json=body)
                if r2.status_code >= 400:
                    raise ComfyError(
                        f"Comfy free_memory failed ({r.status_code}): {r.text[:400]}"
                    )
            # Second pass: soft_empty_cache after unload is more reliable on some builds
            await client.post(
                f"{self.base_url}/free",
                json={"unload_models": True, "free_memory": True},
            )
        after = await _vram_free()
        gained = None
        if before is not None and after is not None:
            gained = after - before
        return {
            "vram_free_before": before,
            "vram_free_after": after,
            "vram_free_gained": gained,
        }


def _guess_mime(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".webm": "video/webm",
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".flac": "audio/flac",
        ".ogg": "audio/ogg",
        ".m4a": "audio/mp4",
    }.get(ext, "application/octet-stream")
