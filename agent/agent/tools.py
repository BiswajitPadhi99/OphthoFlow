from __future__ import annotations
import threading

import httpx
from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool

_TIMEOUT = 600.0


def _client_post(url, json, timeout):
    return httpx.post(url, json=json, timeout=timeout)


def _post(url, payload):
    r = _client_post(url, json=payload, timeout=_TIMEOUT)
    r.raise_for_status()
    return r.json()


_TOOLS_CACHE: dict[tuple[str, str | None], list[dict]] = {}
_TOOLS_LOCK = threading.Lock()


def http_get_tools(tool_base: str, modality: str | None = None) -> list[dict]:
    key = (tool_base, modality)
    hit = _TOOLS_CACHE.get(key)
    if hit is not None:
        return hit
    params = f"?modality={modality}" if modality else ""
    r = httpx.get(f"{tool_base}/tools{params}", timeout=120.0)
    r.raise_for_status()
    data = r.json()
    with _TOOLS_LOCK:
        _TOOLS_CACHE[key] = data
    return data


def http_invoke(tool_base, tool_name, image_path, session_dir, args) -> dict:
    return _post(f"{tool_base}/invoke",
                 {"tool_name": tool_name, "args": args,
                  "image_path": image_path, "session_dir": session_dir})


def http_rag(rag_base, query, intent=None, n_final=10) -> dict:
    return _post(f"{rag_base}/rag/query",
                 {"query": query, "intent": intent, "n_final": n_final})


class _ArtifactArg(BaseModel):
    artifact_id: str = Field(description="id of the image artifact to analyze, e.g. 'img_001'")


class _RagArg(BaseModel):
    query: str = Field(description="search query for the medical knowledge base")


def build_tools(tool_defs: list[dict], *, invoke_image, rag) -> list[StructuredTool]:
    tools = []
    for d in tool_defs:
        name = d["tool_name"]
        modality = d.get("modality")
        desc = d.get("description") or name
        out = d.get("output") or {}
        otype = d.get("output_type") or out.get("type")
        labels = out.get("labels") or out.get("targets")
        if labels:
            kind = ("single-label; returns the one best match" if otype == "classification"
                    else "multi-label; returns all present" if otype == "multilabel" else str(otype))
            menu = f" | output ({kind}) over {len(labels)} labels: [{', '.join(labels)}]"
        elif otype:
            menu = f" | output: {otype}"
        else:
            menu = ""

        def _make(nm, mod):
            def _run(artifact_id):
                return invoke_image(tool_name=nm, modality=mod, artifact_id=artifact_id)
            return _run

        tools.append(StructuredTool.from_function(
            func=_make(name, modality),
            name=name,
            description=f"[{modality}] {desc}{menu} — provide the artifact_id of a {modality} image."[:1500],
            args_schema=_ArtifactArg,
        ))

    def _rag_run(query):
        return rag(query)

    tools.append(StructuredTool.from_function(
        func=_rag_run,
        name="search_knowledge_base",
        description=("Search the ophthalmology / biomedical knowledge base for supporting references. "
                     "Use at the start of a consultation and whenever you need additional evidence."),
        args_schema=_RagArg,
    ))
    return tools
