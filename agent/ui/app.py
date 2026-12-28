from __future__ import annotations
import argparse
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gradio as gr
from gradio import ChatMessage

from agent.config import load_config, make_session_id
from agent.llm import build_llm
from agent.endpoint import Endpoints, BackendOffline
from agent.graph import build_graph, Ctx
from agent.artifacts import ArtifactStore
from agent.audit import scrub_text
from ui.trace_view import render_trace_html

GALLERY_LABEL = "Generated / overlay images (this session)"


def _header(session: str) -> str:
    return (f"## OphthoFlow Agent — session `{session}`\n"
            "Clinical-imaging decision support. Attach 1+ images and ask a question. "
            "Images stay local; only text/numeric tool outputs reach the model.")


class AgentRunner:

    def __init__(self, app, label, runtime_dir):
        self.app = app
        self.label = label
        self.runtime_dir = runtime_dir
        self.new_session()

    @classmethod
    def from_config(cls, *, session, model):
        cfg = load_config()
        endpoints = Endpoints(cfg["registry_dir"])
        ctx = Ctx(build_llm(cfg, model), endpoints, cfg)
        app = build_graph(ctx)
        return cls(app, label=session, runtime_dir=cfg["runtime_dir"])

    def new_session(self):
        self.session = make_session_id(self.label)
        self.session_dir = str(Path(self.runtime_dir) / "sessions" / self.session)
        self.thread = {"configurable": {"thread_id": self.session}}
        return self.session


    def _generated_ids(self) -> set[str]:
        try:
            return set(ArtifactStore(self.session_dir).ids(kind="generated"))
        except Exception:
            return set()

    def run_turn(self, *, text, files):
        before = self._generated_ids()
        state = {
            "session_id": self.session,
            "session_dir": self.session_dir,
            "user_text": text,
            "input_artifacts": [],
            "user_modality": None,
            "_attachments": list(files or []),
            "messages": [],
        }
        self.app.invoke(state, config=self.thread)
        answer = self.app.get_state(self.thread).values.get("answer") or "(no answer produced)"
        return {"answer": answer, "new_images": self._new_generated_paths(before)}

    def _new_generated_paths(self, before: set[str]) -> list[str]:
        store = ArtifactStore(self.session_dir)
        new_ids = [i for i in store.ids(kind="generated") if i not in before]
        paths = []
        for aid in new_ids:
            try:
                p = store.get_path(aid)
                if p and Path(p).exists():
                    paths.append(p)
            except Exception:
                continue
        return paths


def _make_handlers(runner: AgentRunner):

    def respond(message, history, gallery):
        text = (message or {}).get("text", "") or ""
        files = (message or {}).get("files", []) or []
        history = list(history or [])
        gallery = list(gallery or [])

        if text.strip():
            history.append({"role": "user", "content": text})
        for f in files:
            history.append({"role": "user", "content": {"path": f}})

        history.append({"role": "assistant", "content": "🔎 analyzing…"})
        yield history, gr.update(value=gallery), gr.update(value=None)

        try:
            result = runner.run_turn(text=text, files=files)
        except BackendOffline as e:
            history[-1] = {"role": "assistant", "content": f"⚠️ backend offline — {scrub_text(str(e))}"}
            yield history, gr.update(value=gallery), gr.update(value=None)
            return
        except Exception:
            msg = scrub_text(traceback.format_exc().strip().splitlines()[-1])
            history[-1] = {"role": "assistant", "content": f"⚠️ error: {msg}"}
            yield history, gr.update(value=gallery), gr.update(value=None)
            return

        history[-1] = ChatMessage(role="assistant", content=result["answer"])
        for p in result["new_images"]:
            history.append(ChatMessage(role="assistant", content={"path": p}))
            gallery.append(p)
        yield history, gr.update(value=gallery), gr.update(value=None)

    def refresh_trace():
        return render_trace_html(runner.session_dir)

    def start_new_session():
        runner.new_session()
        return [], gr.update(value=[]), render_trace_html(runner.session_dir), \
            _header(runner.session), gr.update(value=None)

    return respond, refresh_trace, start_new_session


def build_demo(runner: AgentRunner) -> gr.Blocks:
    respond, refresh_trace, start_new_session = _make_handlers(runner)

    with gr.Blocks(title="OphthoFlow Agent") as demo:
        header_md = gr.Markdown(_header(runner.session))
        with gr.Tabs():
            with gr.Tab("Chat"):
                with gr.Row():
                    new_btn = gr.Button("🆕 New session", scale=0, variant="secondary")
                chatbot = gr.Chatbot(
                    label="Conversation",
                    height=520,
                    avatar_images=(None, None),
                )
                msgbox = gr.MultimodalTextbox(
                    file_count="multiple",
                    file_types=["image"],
                    placeholder="Ask about the attached image(s)…",
                    show_label=False,
                )
                gallery = gr.Gallery(
                    label=GALLERY_LABEL,
                    columns=4,
                    height="auto",
                    object_fit="contain",
                )

            with gr.Tab("Trace"):
                refresh_btn = gr.Button("↻ Refresh trace")
                trace_html = gr.HTML(value=render_trace_html(runner.session_dir))
                refresh_btn.click(refresh_trace, inputs=None, outputs=trace_html)

        msgbox.submit(
            respond,
            inputs=[msgbox, chatbot, gallery],
            outputs=[chatbot, gallery, msgbox],
        ).then(refresh_trace, inputs=None, outputs=trace_html)

        new_btn.click(start_new_session, inputs=None,
                      outputs=[chatbot, gallery, trace_html, header_md, msgbox])

    return demo


def _warn_if_backends_missing(registry_dir: str):
    reg = Path(registry_dir)
    for fname, label in [("tool_backend_endpoint.json", "tool"),
                         ("rag_backend_endpoint.json", "rag")]:
        if not (reg / fname).exists():
            print(f"[warn] {label}-backend registry missing ({reg / fname}); "
                  f"deploy the backend or turns will report 'backend offline'.")


def main():
    ap = argparse.ArgumentParser(description="OphthoFlow agent Gradio UI (run on the interactive desktop)")
    ap.add_argument("--session", default="ui1")
    ap.add_argument("--model", default=None, help="config model name (gpt-4o | gpt-5.3)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    cfg = load_config()
    _warn_if_backends_missing(cfg["registry_dir"])

    runner = AgentRunner.from_config(session=args.session, model=args.model)
    demo = build_demo(runner)
    print(f"OphthoFlow UI — open http://localhost:{args.port}  (session {runner.session})")
    runtime_dir = str(Path(cfg["runtime_dir"]).resolve())
    demo.launch(server_name=args.host, server_port=args.port, share=False, show_error=True,
                allowed_paths=[runtime_dir])


if __name__ == "__main__":
    main()
