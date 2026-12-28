import argparse, json, os, sys, time
import numpy as np
import torch


def _scale_width_square(img, size):
    from PIL import Image
    return img.convert("RGB").resize((size, size), Image.BICUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--pix2pix-repo", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--norm", default="batch")
    ap.add_argument("--netG", default="unet_256")
    ap.add_argument("--load-size", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    try:
        sys.path.insert(0, args.pix2pix_repo)
        from models.networks import define_G
        from PIL import Image
        import torchvision.transforms as T

        device = args.device if torch.cuda.is_available() else "cpu"
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t_load = time.perf_counter()
        G = define_G(3, 3, 64, args.netG, args.norm, use_dropout=False,
                     init_type="normal", init_gain=0.02)
        state = torch.load(args.checkpoint, map_location="cpu")
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
        G.load_state_dict(state)
        G.to(device).eval()
        load_s = time.perf_counter() - t_load

        img = _scale_width_square(Image.open(args.image), args.load_size)
        tf = T.Compose([T.ToTensor(), T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        x = tf(img).unsqueeze(0).to(device)
        t_inf = time.perf_counter()
        with torch.no_grad():
            fake = G(x)[0].cpu().numpy().astype(np.float32)
        infer_s = time.perf_counter() - t_inf
        peak = (torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0

        out = args.out_prefix + ".img.npy"
        np.save(out, fake)
        print(json.dumps({"ok": True, "img_npy": out, "shape": list(fake.shape),
                          "min": float(fake.min()), "max": float(fake.max()),
                          "load_s": round(load_s, 3), "infer_s": round(infer_s, 3),
                          "peak_gpu_mb": round(peak, 1),
                          "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "")}))
    except Exception as e:
        print(json.dumps({"ok": False, "error": repr(e)}))
        sys.exit(1)


if __name__ == "__main__":
    main()
