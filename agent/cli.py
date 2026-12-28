from __future__ import annotations
import argparse, sys, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent.config import load_config, make_session_id
from agent.llm import build_llm
from agent.endpoint import Endpoints, BackendOffline
from agent.graph import build_graph, Ctx
from agent.audit import scrub_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="cli1")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    cfg = load_config()
    endpoints = Endpoints(cfg["registry_dir"])
    ctx = Ctx(build_llm(cfg, args.model), endpoints, cfg)
    app = build_graph(ctx)
    session_id = make_session_id(args.session)
    session_dir = str(Path(cfg["runtime_dir"]) / "sessions" / session_id)
    thread = {"configurable": {"thread_id": session_id}}

    print(f"OphthoFlow agent — session {session_id} (model {args.model or cfg['default_model']}). "
          f"Prefix images with --image PATH. Ctrl-D to exit.")
    while True:
        try:
            line = input("\n> ").strip()
        except EOFError:
            break
        if not line:
            continue
        try:
            images, words = [], []
            toks = line.split(); i = 0
            while i < len(toks):
                if toks[i] == "--image" and i + 1 < len(toks):
                    images.append(toks[i + 1]); i += 2
                else:
                    words.append(toks[i]); i += 1
            state = {"session_id": session_id, "session_dir": session_dir,
                     "user_text": " ".join(words), "input_artifacts": [],
                     "user_modality": None, "_attachments": images, "messages": []}
            app.invoke(state, config=thread)
            answer = app.get_state(thread).values.get("answer")
            if answer:
                print(f"\n{answer}")
        except BackendOffline as e:
            print(f"[offline] {e}")
        except Exception:
            print("[error] " + scrub_text(traceback.format_exc()))


if __name__ == "__main__":
    main()
