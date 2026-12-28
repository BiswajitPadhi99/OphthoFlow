from __future__ import annotations
import html
import json
from pathlib import Path

_COLORS = {
    "user_turn": ("#37474f", "user turn"),
    "route": ("#9e9e9e", "route"),
    "reanalyze": ("#00695c", "reanalyze"),
    "rag": ("#00838f", "rag"),
    "modality_detect": ("#6a1b9a", "modality detect"),
    "quality_gate": ("#f9a825", "quality gate"),
    "quality_caveat": ("#ef6c00", "quality caveat"),
    "plan": ("#283593", "plan"),
    "action": ("#1565c0", "action"),
    "thought": ("#1565c0", "action"),
    "refine_check": ("#00897b", "refine check"),
    "tool_result": ("#2e7d32", "tool result"),
    "synthesize": ("#6a1b9a", "synthesize"),
    "synthesize_revised": ("#8e24aa", "synthesize (revised)"),
    "verify": ("#5e35b1", "verify"),
}
_DEFAULT_COLOR = "#9e9e9e"


def _read_events(session_dir: str) -> list[dict]:
    path = Path(session_dir) / "trace.jsonl"
    if not path.exists():
        return []
    events = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def _summary_line(ev: dict) -> str:
    t = ev.get("type", "?")
    if t == "user_turn":
        atts = ev.get("attachments") or []
        att = f" [{', '.join(atts)}]" if atts else ""
        return html.escape((ev.get("text") or "").strip()[:120]) + html.escape(att)
    if t == "route":
        return html.escape(str(ev.get("route", "")))
    if t == "rag":
        ex = ev.get("extracts") or []
        top = (f" · top: {html.escape(str(ex[0].get('source','')))} "
               f"({ex[0].get('score')})") if ex else ""
        return f"{ev.get('n')} passages{top}"
    if t == "modality_detect":
        pr = ev.get("p_reject")
        pr_s = f" p_reject={pr:.3f}" if isinstance(pr, (int, float)) else ""
        return f"{html.escape(str(ev.get('artifact')))}: {html.escape(str(ev.get('pred')))} (conf {ev.get('confidence'):.3f}){pr_s}" \
            if isinstance(ev.get("confidence"), (int, float)) \
            else f"{html.escape(str(ev.get('artifact')))}: {html.escape(str(ev.get('pred')))}{pr_s}"
    if t == "quality_gate":
        pg = ev.get("p_good")
        pg_s = f" p_good={pg:.3f}" if isinstance(pg, (int, float)) else ""
        return f"{html.escape(str(ev.get('artifact')))}: gradable={ev.get('gradable')}{pg_s}"
    if t == "quality_caveat":
        return f"{html.escape(str(ev.get('artifact')))}: {html.escape((ev.get('caveat') or '')[:120])}"
    if t == "plan":
        return html.escape((ev.get("text") or "").strip()[:140]) or "(no plan text)"
    if t == "refine_check":
        g = ev.get("grounded")
        gs = "" if g is None else f"  · grounded {'✓' if g else '✗'}"
        return f"reconsider before finalizing{gs}"
    if t in ("action", "thought"):
        txt = (ev.get("text") or "").strip()
        if txt:
            return html.escape(txt[:120])
        act = ev.get("action")
        if act:
            return "→ calls: " + html.escape(", ".join(act))
        return "(no visible reasoning)"
    if t == "tool_result":
        return f"{html.escape(str(ev.get('tool')))} → {html.escape(str(ev.get('artifact')))}"
    if t in ("synthesize", "synthesize_revised"):
        return html.escape((ev.get("text") or "").strip()[:120])
    if t == "verify":
        return html.escape(str(ev.get("verdict", "")))
    keys = [k for k in ev if k not in ("ts", "type")]
    return html.escape(", ".join(keys))


def _rag_extracts_html(ev: dict) -> str:
    cards = []
    for i, x in enumerate(ev.get("extracts") or [], 1):
        sc = x.get("score")
        sc_s = f"{sc:.3f}" if isinstance(sc, (int, float)) else ""
        head = (f"#{i} {html.escape(str(x.get('source') or ''))} · "
                f"{html.escape(str(x.get('section') or ''))} · score {sc_s}")
        url = x.get("url")
        link = (f' <a href="{html.escape(str(url))}" target="_blank" '
                f'style="color:#00838f;">source ↗</a>') if url else ""
        txt = html.escape((x.get("text") or "").strip())
        cards.append(
            f'<div style="margin:6px 0;padding:6px 9px;background:#e0f7fa;'
            f'border-left:3px solid #00838f;border-radius:3px;">'
            f'<div style="font-weight:600;color:#006064;font-size:0.82em;">{head}{link}</div>'
            f'<div style="white-space:pre-wrap;color:#263238;font-size:0.86em;'
            f'margin-top:3px;">{txt}</div></div>')
    inner = "".join(cards) or '<div style="color:#90a4ae;padding:4px;">(no passages retrieved)</div>'
    return f'<div style="padding:6px 10px;background:#fafafa;">{inner}</div>'


def _expand_json_strings(obj):
    if isinstance(obj, dict):
        return {k: _expand_json_strings(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_json_strings(v) for v in obj]
    if isinstance(obj, str) and obj.strip()[:1] in ("{", "["):
        try:
            return _expand_json_strings(json.loads(obj))
        except (json.JSONDecodeError, ValueError):
            return obj
    return obj


def _event_html(ev: dict) -> str:
    t = ev.get("type", "?")
    color, label = _COLORS.get(t, (_DEFAULT_COLOR, t))
    ts = html.escape(str(ev.get("ts", "")))
    summary = _summary_line(ev)
    if t == "rag" and ev.get("extracts") is not None:
        body = _rag_extracts_html(ev)
    else:
        pretty = html.escape(json.dumps(_expand_json_strings(ev), indent=2, ensure_ascii=False))
        body = (f'<pre style="margin:0;padding:8px 12px;background:#272822;color:#f8f8f2;'
                f'white-space:pre-wrap;overflow-wrap:anywhere;font-size:0.82em;'
                f'border-radius:0 0 3px 3px;">{pretty}</pre>')
    return (
        f'<details style="margin:4px 0;border-left:4px solid {color};'
        f'background:#fafafa;border-radius:3px;">'
        f'<summary style="cursor:pointer;padding:5px 8px;list-style:none;">'
        f'<span style="display:inline-block;min-width:135px;font-weight:600;color:{color};">'
        f'{html.escape(label)}</span>'
        f'<span style="color:#90a4ae;font-size:0.8em;margin-right:8px;">{ts}</span>'
        f'<span style="color:#37474f;">{summary}</span>'
        f'</summary>'
        f'{body}'
        f'</details>'
    )


def render_trace_html(session_dir: str) -> str:
    events = _read_events(session_dir)
    if not events:
        return ('<div style="padding:12px;color:#90a4ae;font-family:system-ui,sans-serif;">'
                'No trace yet for this session. Run a turn in the Chat tab, then '
                'press &#8635; Refresh trace.</div>')

    turns: list[list[dict]] = []
    for ev in events:
        if ev.get("type") == "user_turn" or not turns:
            turns.append([])
        turns[-1].append(ev)

    parts = ['<div style="font-family:system-ui,-apple-system,sans-serif;'
             'font-size:0.9em;line-height:1.4;">']
    for i, turn in enumerate(turns, 1):
        ut = next((e for e in turn if e.get("type") == "user_turn"), None)
        title = html.escape((ut.get("text") or "").strip()[:90]) if ut else "(events)"
        parts.append(
            f'<details open style="margin:10px 0;border:1px solid #cfd8dc;'
            f'border-radius:5px;padding:6px 8px;">'
            f'<summary style="cursor:pointer;font-weight:700;color:#263238;'
            f'padding:2px 0;">Turn {i} &middot; {title}</summary>'
        )
        for ev in turn:
            parts.append(_event_html(ev))
        parts.append("</details>")
    parts.append("</div>")
    return "".join(parts)
