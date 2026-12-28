from __future__ import annotations
import json
from langchain_core.messages import HumanMessage, SystemMessage
from agent.artifacts import ArtifactStore
from agent.audit import TraceWriter
from agent.prompts import SYSTEM_PROMPT
from agent.tools import build_tools

MODALITY_LABELS = {"CFP", "OCT", "SLO", "RNFLT"}
_MODALITY_MIN_CONF = 0.5
_REJECT_LABEL = "NON_RETINAL"
_QUALITY_TOOL = {"CFP": "cfp_quality_assessment", "OCT": "oct_quality_assessment"}


def _audit(state):
    return TraceWriter(state["session_dir"])


def prepare(*, state, ctx):
    store = ArtifactStore(state["session_dir"]); a = _audit(state)
    new_ids, lines = [], []
    for path in state.get("_attachments", []):
        aid = store.ingest(path); new_ids.append(aid)
        modality, conf = _detect_modality(ctx, store, aid, state.get("user_modality"), a)
        gradable, caveat = _assess_quality(ctx, store, aid, modality, a)
        store.set_meta(aid, modality=modality, gradable=gradable, caveat=caveat)
        if modality == _REJECT_LABEL:
            q = (f"NOT A RETINAL IMAGE (detector confidence {conf:.2f}) — no imaging tool applies; "
                 f"do NOT analyse it, tell the user and ask for a supported image")
        elif modality not in MODALITY_LABELS or conf < _MODALITY_MIN_CONF:
            q = f"modality UNCERTAIN (best guess {modality or 'unknown'}, conf {conf:.2f}) — confirm before analysis"
        elif not gradable:
            q = f"UNGRADABLE — {caveat}"
        else:
            q = "good quality"
        lines.append(f"{aid} = {modality} ({q})")
    a.event("user_turn", text=state["user_text"], attachments=new_ids)

    parts = [state["user_text"]]
    if lines:
        parts.append("\n\n[Newly attached image artifacts: " + "; ".join(lines) + "]")
    else:
        prior = store.ids(kind="input")
        if prior:
            avail = "; ".join(f"{i} = {store.get_meta(i).get('modality')}" for i in prior)
            parts.append(f"\n\n[Image artifacts available from earlier in this session: {avail}]")

    msgs = []
    if not state.get("messages"):
        msgs.append(SystemMessage(content=SYSTEM_PROMPT))
    msgs.append(HumanMessage(content="".join(parts)))
    return {"input_artifacts": new_ids, "messages": msgs}


def _detect_modality(ctx, store, aid, user_modality, a):
    if user_modality in MODALITY_LABELS:
        a.event("modality_detect", artifact=aid, pred=user_modality, confidence=1.0, source="user")
        return user_modality, 1.0
    res = ctx.invoke_tool(tool_name="modality_detection", image_path=store.get_path(aid), args={})
    pred = (res.get("pred_label") or "").upper()
    conf = float(res.get("confidence") or 0.0)
    labels, probs = res.get("labels") or [], res.get("probs") or []
    p_rej = next((float(probs[i]) for i, l in enumerate(labels)
                  if str(l).upper() == _REJECT_LABEL and i < len(probs)), None)
    a.event("modality_detect", artifact=aid, pred=pred, confidence=conf, p_reject=p_rej)
    if pred == _REJECT_LABEL:
        return _REJECT_LABEL, conf
    return (pred if pred in MODALITY_LABELS else (pred or "UNKNOWN")), conf


def _assess_quality(ctx, store, aid, modality, a):
    qtool = _QUALITY_TOOL.get(modality)
    if not qtool:
        return True, None
    res = ctx.invoke_tool(tool_name=qtool, image_path=store.get_path(aid), args={})
    p_good = _p_good(res)
    gradable = p_good is None or p_good >= 0.5
    caveat = None if gradable else (
        f"{aid} was assessed as LOW QUALITY / likely ungradable (p_good={p_good:.2f}); "
        f"any findings are UNRELIABLE — interpret with caution.")
    a.event("quality_gate", artifact=aid, gradable=gradable, p_good=p_good)
    return gradable, caveat


def _p_good(res: dict):
    labels, probs = res.get("labels"), res.get("probs")
    if labels and probs:
        for i, lab in enumerate(labels):
            if "good" in str(lab).lower():
                return float(probs[i])
    return None


def agent(*, state, ctx):
    store = ArtifactStore(state["session_dir"]); a = _audit(state)
    cap = int(ctx.cfg.get("max_tool_steps", 10))
    sequential = bool(ctx.cfg.get("sequential_tools", False))

    modalities = {store.get_meta(i).get("modality") for i in store.ids(kind="input")} & MODALITY_LABELS
    seen, tool_defs = set(), []
    for m in sorted(modalities):
        for d in ctx.get_tools(m):
            if d["tool_name"] not in seen:
                seen.add(d["tool_name"]); tool_defs.append(d)

    def _invoke_image(*, tool_name, modality, artifact_id):
        meta = store.get_meta(artifact_id)
        if not meta:
            return {"error": f"unknown artifact '{artifact_id}'"}
        if modality and meta.get("modality") != modality:
            return {"error": f"{artifact_id} is {meta.get('modality')}, not a {modality} image — "
                             f"use the matching tool for its modality"}
        res = ctx.invoke_tool(tool_name=tool_name, image_path=store.get_path(artifact_id),
                              args={}, session_dir=state["session_dir"])
        res["_artifact"] = artifact_id
        if isinstance(res.get("artifacts"), dict):
            for k in ("image_png", "overlay_png"):
                p = res["artifacts"].get(k)
                if p:
                    res["_output_artifact"] = store.register_output(p, kind="generated"); break
        return res

    tools = build_tools(tool_defs, invoke_image=_invoke_image, rag=lambda q: ctx.rag_query(q))
    by_name = {t.name: t for t in tools}
    bind_kw = {"parallel_tool_calls": False} if sequential else {}
    bound = ctx.llm.bind_tools(tools, **bind_kw)

    msgs = list(state["messages"])
    new_msgs = []

    if ctx.cfg.get("planner_reasoning", True):
        menu = ", ".join(t.name for t in tools)
        plan = ctx.llm.invoke(msgs + [HumanMessage(content=f"{_PLAN_NUDGE}\nTools available to name: {menu}.")])
        a.event("plan", node="agent", text=plan.content or "")
        msgs.append(plan); new_msgs.append(plan)

    refine = bool(ctx.cfg.get("refine_checkpoint", True))
    used_tool = refine_done = rag_used = False
    answer = ""
    for step in range(cap):
        resp = bound.invoke(msgs)
        tcs = list(getattr(resp, "tool_calls", None) or [])
        if not tcs and refine and used_tool and not refine_done:
            refine_done = True
            a.event("refine_check", node="agent", grounded=rag_used, text=resp.content or "")
            nudge = _REFINE_NUDGE if rag_used else _REFINE_NUDGE + _RAG_GROUND_CLAUSE
            msgs.append(HumanMessage(content=nudge))
            continue
        msgs.append(resp); new_msgs.append(resp)
        a.event("action", node="agent", text=resp.content or "",
                action=[tc["name"] for tc in tcs] or None)
        if not tcs:
            answer = resp.content or ""
            break
        used_tool = True
        for tc in tcs:
            tool = by_name.get(tc["name"])
            obs = tool.invoke(tc["args"]) if tool else {"error": f"unknown tool {tc['name']}"}
            if tc["name"] == "search_knowledge_base":
                rag_used = True
                a.event("rag", node="agent", n=len((obs or {}).get("results", []) or []),
                        flags=(obs or {}).get("flags"), extracts=_rag_extracts(obs))
                content = _textize_rag(obs)
            else:
                a.event("tool_result", node="agent", tool=tc["name"],
                        artifact=tc["args"].get("artifact_id"), result=_textize(obs))
                content = _textize(obs)
            tmsg = _tool_message(content, tc["id"]); msgs.append(tmsg); new_msgs.append(tmsg)
    if not answer:
        final = ctx.llm.invoke(msgs + [HumanMessage(content=_FINAL_NUDGE)])
        answer = final.content or "(no answer produced)"
        new_msgs.append(final)
    a.event("synthesize", node="agent", text=answer)
    return {"messages": new_msgs, "answer": answer}


_PLAN_NUDGE = ("(planning step — do NOT call any tool in this message) In 2-4 sentences, state your "
               "plan for this turn and NAME the specific tool(s) you will call (by their exact tool "
               "name) and why — or say you'll search the knowledge base, or that you can answer from "
               "findings already in this conversation. Then in your NEXT message carry out exactly "
               "this plan.")
_FINAL_NUDGE = "Stop calling tools and give your final answer now, grounded in the findings above."
_REFINE_NUDGE = ("Before you finalize: re-examine the findings so far. Would a follow-up tool "
                 "refine, confirm, or rule out your assessment (e.g. a severity grader after a "
                 "positive screen, a confirmatory analysis, or a second relevant modality)? If yes, "
                 "call it now. If not, give your final answer.")
_RAG_GROUND_CLAUSE = (" Also: you have not consulted the knowledge base this turn — would a "
                      "search_knowledge_base call ground or contextualize your assessment with "
                      "relevant guidelines/evidence? If so, call it before answering.")


def _tool_message(content, call_id):
    from langchain_core.messages import ToolMessage
    return ToolMessage(content=content, tool_call_id=call_id)


_TOOL_TEXT_CAP = 5000


def _textize(obs: dict) -> str:
    safe = {k: v for k, v in obs.items() if k != "raw"} if isinstance(obs, dict) else obs
    return json.dumps(safe)[:_TOOL_TEXT_CAP]


def _rag_extracts(rag) -> list[dict]:
    results = (rag or {}).get("results", []) or []
    return [{"source": r.get("source"), "section": r.get("section_type"), "score": r.get("score"),
             "url": r.get("source_url"), "text": (r.get("text") or "")[:800]} for r in results[:5]]


def _textize_rag(rag) -> str:
    ex = _rag_extracts(rag)
    return json.dumps({"passages": [{"source": e["source"], "section": e["section"], "text": e["text"]}
                                    for e in ex], "flags": (rag or {}).get("flags")})[:3000]
