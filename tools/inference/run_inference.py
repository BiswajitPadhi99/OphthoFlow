from __future__ import annotations

import argparse
import json
from pathlib import Path

import engine
import registry

MODALITY_MAP = {"cfp": "CFP", "oct": "OCT", "slo": "SLO", "rnflt": "RNFLT"}


def infer(modality: str, image_path: str, device: str = "cpu", amp: bool = False) -> dict:
    mod = MODALITY_MAP[modality.lower()]
    tool_ids = [t.tool_name for t in registry.list_tools(modality=mod)]
    outs = engine.predict(image_path, tool_ids, device=device, amp=amp)
    return {
        "image": str(image_path),
        "modality": mod,
        "n_tools": len(outs),
        "tools": {o.tool: o.to_dict() for o in outs},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", required=True, choices=["cfp", "oct", "slo", "rnflt"])
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default=None, help="output JSON path (default: <image-stem>.json)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--amp", action="store_true", help="fp16 autocast (cuda only)")
    args = ap.parse_args()

    result = infer(args.modality, args.image, device=args.device, amp=args.amp)
    out_path = Path(args.out) if args.out else Path(f"{Path(args.image).stem}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(f"wrote {out_path}  ({result['n_tools']} tools, modality={result['modality']})")


if __name__ == "__main__":
    main()
