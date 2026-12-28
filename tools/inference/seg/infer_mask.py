import argparse
import json
import os
import sys
import time

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--tool-repo", required=True)
    ap.add_argument("--retsam-repo", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output-channels", required=True)
    ap.add_argument("--task-type", required=True, choices=["od_oc", "vessel", "lesion"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    try:
        for p in (args.retsam_repo, args.tool_repo):
            if p not in sys.path:
                sys.path.insert(0, p)
        from inference._common import load_model, make_predictor, task_names
        from inference_modules.image_processor import ImageProcessor

        HEAD_AV, HEAD_ODOC, HEAD_LESION = 0, 1, 4
        device = args.device if torch.cuda.is_available() else "cpu"
        out_ch = [int(x) for x in args.output_channels.split(",")]

        ip = ImageProcessor()
        img = ip.load_and_preprocess(args.image)
        image_tensor = img["tensor"] if img["tensor"].dim() == 4 else img["tensor"].unsqueeze(0)
        rgb = np.ascontiguousarray(img["resized"]).astype(np.uint8)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t_load = time.perf_counter()
        model = load_model(args.checkpoint, out_ch, device=device)
        load_s = time.perf_counter() - t_load

        predictor = make_predictor(device=device, enable_noise_filter=True)
        t_inf = time.perf_counter()
        preds = predictor.predict(model, image_tensor.to(device), task_names=task_names())
        infer_s = time.perf_counter() - t_inf
        peak = (torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0

        if args.task_type == "od_oc":
            mask = torch.argmax(preds[HEAD_ODOC][0], dim=0)
        elif args.task_type == "vessel":
            probs = torch.sigmoid(preds[HEAD_AV][0])
            mask = ((probs[0] > 0.5) | (probs[1] > 0.5)).to(torch.uint8)
        else:
            mask = torch.argmax(preds[HEAD_LESION][0], dim=0)
        mask_np = mask.to(torch.uint8).cpu().numpy()

        mask_path = args.out_prefix + ".mask.npy"
        rgb_path = args.out_prefix + ".rgb.npy"
        np.save(mask_path, mask_np)
        np.save(rgb_path, rgb)
        print(json.dumps({"ok": True, "mask_npy": mask_path, "rgb_npy": rgb_path,
                          "shape": list(mask_np.shape),
                          "classes_present": [int(c) for c in np.unique(mask_np)],
                          "load_s": round(load_s, 3), "infer_s": round(infer_s, 3),
                          "peak_gpu_mb": round(peak, 1),
                          "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "")}))
    except Exception as e:
        print(json.dumps({"ok": False, "error": repr(e)}))
        sys.exit(1)


if __name__ == "__main__":
    main()
