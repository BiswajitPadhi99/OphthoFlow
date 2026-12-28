#!/usr/bin/env python3
from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..')))

import re
import sys
from pathlib import Path

_EVAL = Path(__file__).resolve().parent
_ORCH = Path(_os.path.expandvars("${EYEAI_ROOT}/agent"))
for _p in (str(_EVAL), str(_ORCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from langchain_core.messages import (
    AIMessage, HumanMessage, SystemMessage, ToolMessage)

import run_agent_eval as R
from agent.llm import build_llm as _build_llm_native

CALL_RE = re.compile(r"^\s*TOOL:\s*([A-Za-z0-9_]+)\s*\((.*?)\)\s*$", re.M)
ARG_RE = re.compile(r"""(\w+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^,)]+))""")
CTRL_RE = re.compile(r"<\|[^|>]*\|?>|```[a-z]*|`")

_PROTOCOL = """\
You cannot call functions directly. To use a tool, emit a line in EXACTLY this form, alone on \
its line:

TOOL: <tool_name>(<arg>="<value>")

Rules:
- Image tools take artifact_id, e.g.  TOOL: cfp_quality_assessment(artifact_id="img_001")
- The knowledge base takes query, e.g. TOOL: search_knowledge_base(query="drusen staging")
- Emit the TOOL line and STOP. Do not predict or invent the result; it will be given to you.
- When you are done using tools, answer normally with no TOOL line.

Tools available to you now:
%s"""


def _menu(tools) -> str:
    out = []
    for t in tools:
        desc = getattr(t, "description", "") or ""
        out.append(f"- {getattr(t, 'name', '?')}: {desc.strip().splitlines()[0] if desc else ''}")
    return "\n".join(out)


def _parse_args(blob: str) -> dict:
    args = {}
    for m in ARG_RE.finditer(blob or ""):
        key = m.group(1)
        val = next((g for g in m.groups()[1:] if g is not None), "")
        args[key] = val.strip()
    return args


def _flatten(c) -> str:
    return c if isinstance(c, str) else " ".join(
        str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in (c or []))


def _strict_alternate(msgs):
    sys_txt, rest = [], []
    for m in msgs:
        (sys_txt if isinstance(m, SystemMessage) else rest).append(m)

    conv = []
    for m in rest:
        if isinstance(m, ToolMessage):
            conv.append(("user", f"TOOL RESULT: {_flatten(m.content)}"))
        elif isinstance(m, AIMessage):
            conv.append(("assistant", _flatten(m.content)))
        else:
            conv.append(("user", _flatten(m.content)))

    if sys_txt:
        head = "\n\n".join(_flatten(m.content) for m in sys_txt)
        if conv and conv[0][0] == "user":
            conv[0] = ("user", f"{head}\n\n{conv[0][1]}")
        else:
            conv.insert(0, ("user", head))

    merged = []
    for role, txt in conv:
        if merged and merged[-1][0] == role:
            merged[-1] = (role, f"{merged[-1][1]}\n\n{txt}".strip())
        else:
            merged.append((role, txt))
    return [HumanMessage(content=t) if r == "user" else AIMessage(content=t) for r, t in merged]


class TextParsedToolCallModel:

    def __init__(self, inner, tools=None, alternate=False, parallel=True):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_tools", tools)
        object.__setattr__(self, "_alternate", alternate)
        object.__setattr__(self, "_parallel", parallel)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_inner"), name)

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_inner"), name, value)

    def bind_tools(self, tools, **kw):
        return TextParsedToolCallModel(object.__getattribute__(self, "_inner"), tools,
                                      object.__getattribute__(self, "_alternate"),
                                      kw.get("parallel_tool_calls", True))

    def invoke(self, messages, **kw):
        inner = object.__getattribute__(self, "_inner")
        tools = object.__getattribute__(self, "_tools")
        msgs = list(messages)
        if tools:
            block = _PROTOCOL % _menu(tools)
            if msgs and isinstance(msgs[-1], HumanMessage) and isinstance(msgs[-1].content, str):
                msgs = msgs[:-1] + [HumanMessage(content=f"{msgs[-1].content}\n\n{block}")]
            else:
                msgs = msgs + [HumanMessage(content=block)]
        if object.__getattribute__(self, "_alternate"):
            msgs = _strict_alternate(msgs)

        resp = inner.invoke(msgs, **kw)
        if not tools:
            return resp

        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        calls = []
        for i, m in enumerate(CALL_RE.finditer(CTRL_RE.sub("", text))):
            calls.append({"name": m.group(1),
                          "args": _parse_args(m.group(2)),
                          "id": f"tp_{id(resp)}_{i}"})
        if not object.__getattribute__(self, "_parallel"):
            calls = calls[:1]
        if not calls:
            return resp

        return AIMessage(content=text, tool_calls=calls,
                         response_metadata=getattr(resp, "response_metadata", {}) or {},
                         usage_metadata=getattr(resp, "usage_metadata", None))


_NEEDS_ALTERNATION = ("gemma",)


def _build_llm_textparsed(cfg, model):
    alt = any(k in (model or "").lower() for k in _NEEDS_ALTERNATION)
    return TextParsedToolCallModel(_build_llm_native(cfg, model), alternate=alt)


R.build_llm = _build_llm_textparsed

if __name__ == "__main__":
    R.main()
