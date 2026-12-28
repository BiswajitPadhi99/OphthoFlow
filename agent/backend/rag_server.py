from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))
import os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import JSONResponse

KB = _os.path.expandvars("${EYEAI_ROOT}/rag")
os.environ.setdefault("HF_HOME", _os.path.expandvars("${EYEAI_DATA}/hf_cache"))
REGISTRY = Path(os.environ.get("EYEAI_REGISTRY_DIR")
                or _os.path.expandvars("${EYEAI_ROOT}/agent/registry"))
RAG_ENDPOINT = REGISTRY / "rag_backend_endpoint.json"

sys.path.insert(0, KB)
from backend.schemas import RagQueryRequest
from backend import registry_io

_retriever = None
_hb_stop = None
_pool = ThreadPoolExecutor(max_workers=1)


def _load_retriever():
    cwd = os.getcwd()
    os.chdir(KB)
    try:
        from indexing.retrieve import Retriever
        return Retriever()
    finally:
        os.chdir(cwd)


def _set_retriever_in_pool():
    global _retriever
    if _retriever is None:
        _retriever = _load_retriever()


app = FastAPI(title="OphthoFlow rag-backend")


@app.on_event("startup")
def _startup():
    global _hb_stop
    if _retriever is None:
        _pool.submit(_set_retriever_in_pool).result()
    host = os.environ.get("EYEAI_HOST", os.uname().nodename)
    port = int(os.environ.get("EYEAI_PORT", "8902"))
    registry_io.publish_endpoint(RAG_ENDPOINT, host=host, port=port, pid=os.getpid())
    _hb_stop = registry_io.start_heartbeat(RAG_ENDPOINT, interval=20.0)


@app.on_event("shutdown")
def _shutdown():
    if _hb_stop is not None:
        _hb_stop.set()


@app.get("/health")
def health():
    return {"status": "ok", "retriever_loaded": _retriever is not None}


@app.post("/rag/query")
def rag_query(req: RagQueryRequest):
    try:
        fut = _pool.submit(
            lambda: _retriever.retrieve(req.query, intent=req.intent, n_final=req.n_final)
        )
        return JSONResponse(fut.result())
    except Exception as e:
        return JSONResponse({"error": type(e).__name__, "detail": str(e)})
