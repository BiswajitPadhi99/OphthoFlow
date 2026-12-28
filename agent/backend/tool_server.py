from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))
import asyncio
import os
import shutil
import sys
import uuid
from pathlib import Path as _Path
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from backend.schemas import InvokeRequest

TOOL_INFERENCE = _os.path.expandvars("${EYEAI_ROOT}/tools/inference")

_registry = None
_engine = None


def _ensure_path():
    if TOOL_INFERENCE not in sys.path:
        sys.path.insert(0, TOOL_INFERENCE)


def get_registry():
    global _registry
    if _registry is None:
        _ensure_path(); import registry; _registry = registry
    return _registry


def get_engine():
    global _engine
    if _engine is None:
        _ensure_path(); import engine; _engine = engine
    return _engine


def _tool_to_dict(t) -> dict:
    return {
        "tool_name": getattr(t, "tool_name", None),
        "modality": getattr(t, "modality", None),
        "task": getattr(t, "task", None),
        "description": getattr(t, "description", None),
        "output_type": getattr(t, "output_type", None),
        "family": getattr(t, "family", None),
        "capability": getattr(t, "capability", None),
        "output": getattr(t, "output", None),
    }


app = FastAPI(title="OphthoFlow tool-backend")

from backend import registry_io

REGISTRY = _Path(os.environ.get("EYEAI_REGISTRY_DIR")
                 or _os.path.expandvars("${EYEAI_ROOT}/agent/registry"))
TOOL_ENDPOINT = REGISTRY / "tool_backend_endpoint.json"
_hb_stop = None


@app.on_event("startup")
def _startup():
    global _hb_stop
    host = os.environ.get("EYEAI_HOST", os.uname().nodename)
    port = int(os.environ.get("EYEAI_PORT", "8901"))
    registry_io.publish_endpoint(TOOL_ENDPOINT, host=host, port=port, pid=os.getpid())
    _hb_stop = registry_io.start_heartbeat(TOOL_ENDPOINT, interval=20.0)


@app.on_event("shutdown")
def _shutdown():
    if _hb_stop is not None:
        _hb_stop.set()


@app.get("/health")
def health():
    return {"status": "ok", "engine_loaded": _engine is not None}


@app.get("/tools")
def tools(modality: str | None = None, task: str | None = None):
    reg = get_registry()
    return [_tool_to_dict(t) for t in reg.list_tools(modality=modality, task=task)]


DEVICE = os.environ.get("EYEAI_DEVICE", "cuda")
_gpu_lock = asyncio.Lock()
_SUBPROC_N = int(os.environ.get("EYEAI_SUBPROC_CONCURRENCY", "3"))
_subproc_sem = asyncio.Semaphore(_SUBPROC_N)
_SUBPROC_FAMILIES = {"seg", "gen"}

_IMAGE_ARTIFACT_KEYS = ("image_png", "image_npy", "mask_npy", "overlay_png", "rgb_npy")


def _copy_artifacts_into_session(result: dict, session_dir: str | None) -> dict:
    arts = result.get("artifacts")
    if not arts or not session_dir:
        return result
    dst_dir = _Path(session_dir) / "artifacts"
    dst_dir.mkdir(parents=True, exist_ok=True)
    new = dict(arts)
    for key, src in arts.items():
        if key in _IMAGE_ARTIFACT_KEYS and src and _Path(src).exists():
            ext = _Path(src).suffix
            dst = dst_dir / f"{result.get('tool','out')}_{uuid.uuid4().hex[:8]}{ext}"
            shutil.copyfile(src, dst)
            new[key] = str(dst)
    result["artifacts"] = new
    return result


@app.post("/invoke")
async def invoke(req: InvokeRequest):
    eng = get_engine()
    try:
        try:
            family = get_registry().get_tool(req.tool_name).family
        except Exception:
            family = None
        gate = _subproc_sem if family in _SUBPROC_FAMILIES else _gpu_lock
        async with gate:
            outs = await asyncio.to_thread(
                eng.predict, req.image_path, [req.tool_name], device=DEVICE)
        result = outs[0].to_dict()
        result = _copy_artifacts_into_session(result, req.session_dir)
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": type(e).__name__, "detail": str(e)})
