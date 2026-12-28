#!/usr/bin/env python3
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..', '..')))
import argparse, hashlib, json, os, re, sys, time
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, _os.path.expandvars("${EYEAI_ROOT}/upstream/llava"))
from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.mm_utils import process_images, tokenizer_image_token
from llava.model.builder import load_pretrained_model

_ANS = re.compile(r"ANSWER:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_ANSWER_LINE = re.compile(r"^\s*ANSWER\s*:", re.IGNORECASE | re.MULTILINE)


def split_reasoning(text):
    if not text:
        return None
    m = list(_ANSWER_LINE.finditer(text))
    return (text[: m[-1].start()] if m else text).strip() or None
MODEL = _os.path.expandvars("${EYEAI_DATA}/hf_models/llava-med-v1.5-mistral-7b")
HERE = Path(__file__).resolve().parent


def parse_answer(text):
    if not text:
        return None
    m = list(_ANS.finditer(text))
    return m[-1].group(1).strip() if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    a = ap.parse_args()

    run_dir = HERE / "runs" / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    sysmsg = (HERE / "system_prompt.txt").read_text().strip()
    (run_dir / "system_prompt.txt").write_text(sysmsg + "\n")

    items = [json.loads(l) for l in open(a.items)]
    done = set()
    res = run_dir / "results.jsonl"
    if res.exists():
        for line in res.open():
            try: r = json.loads(line)
            except Exception: continue
            if r.get("item_id") and not r.get("error"): done.add(r["item_id"])
    todo = [i for i in items if i["item_id"] not in done]
    sha = hashlib.sha256(sysmsg.encode()).hexdigest()
    trc = (run_dir / "trace.jsonl").open("a")
    print(f"run={a.run} {len(items)} items, {len(done)} done, {len(todo)} to run", flush=True)
    if not todo:
        return 0

    tok, model, image_processor, _ = load_pretrained_model(
        MODEL, None, "llava-med-v1.5-mistral-7b", device_map="cuda")
    model.eval()

    t0 = time.time()
    with res.open("a") as fh:
        for n, it in enumerate(todo, 1):
            row = {"item_id": it["item_id"], "content_type": it.get("content_type"),
                   "style": it["style"], "modality": it.get("modality_resolved"),
                   "split": it.get("split"), "gold": it.get("answer"),
                   "gold_raw": it.get("gold_raw"), "label_space": it.get("label_space"),
                   "options": it.get("options"), "prompt": it["_prompt"],
                   "model": "llava-med-v1.5-mistral-7b",
                   "ts": datetime.now(timezone.utc).isoformat()}
            t1 = time.time()
            try:
                img = Image.open(it["image_path"]).convert("RGB")
                tensor = process_images([img], image_processor, model.config).to(
                    model.device, dtype=torch.float16)
                conv = conv_templates["mistral_instruct"].copy()
                conv.system = sysmsg
                conv.append_message(conv.roles[0],
                                    f"{DEFAULT_IMAGE_TOKEN}\n{it['_prompt']}")
                conv.append_message(conv.roles[1], None)
                ids = tokenizer_image_token(conv.get_prompt(), tok, IMAGE_TOKEN_INDEX,
                                            return_tensors="pt").unsqueeze(0).to(model.device)
                with torch.inference_mode():
                    out = model.generate(ids, images=tensor,
                                         image_sizes=[img.size], do_sample=False,
                                         max_new_tokens=a.max_new_tokens, use_cache=True)
                text = tok.batch_decode(out, skip_special_tokens=True)[0].strip()
                row.update(final_answer=text, parsed_answer=parse_answer(text), error=None,
                           completion_tokens=int(out.shape[-1]), prompt_tokens=int(ids.shape[-1]),
                           total_tokens=int(out.shape[-1] + ids.shape[-1]))
            except Exception as e:
                row.update(final_answer=None, parsed_answer=None,
                           error=f"{type(e).__name__}: {e}"[:300])
            row["wall_s"] = round(time.time() - t1, 2)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n"); fh.flush()
            trace = {"ts": row["ts"], "arm": "vlm", "run_id": a.run, "item_id": row["item_id"],
                     "content_type": row["content_type"], "style": row["style"],
                     "split": row["split"], "model": "llava-med-v1.5-mistral-7b",
                     "deployment": "llava-med-v1.5-mistral-7b",
                     "system_prompt_sha256": sha, "user_prompt": it["_prompt"],
                     "gold": row["gold"],
                     "status": "error" if row.get("error") else "ok",
                     "image": {"path": it.get("image_path"), "note": None, "detail": "native"},
                     "response": row.get("final_answer"),
                     "reasoning": split_reasoning(row.get("final_answer")),
                     "parsed_answer": row.get("parsed_answer"),
                     "usage": {"prompt": row.get("prompt_tokens"),
                               "completion": row.get("completion_tokens"),
                               "total": row.get("total_tokens"), "cached": 0, "llm_calls": 1},
                     "attempts": 1, "throttles": 0, "wall_s": row["wall_s"],
                     "error": row.get("error")}
            trc.write(json.dumps(trace, ensure_ascii=False) + "\n"); trc.flush()
            if n % 25 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"  [{n}/{len(todo)}] {n/el*60:.1f} items/min", flush=True)
    trc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
