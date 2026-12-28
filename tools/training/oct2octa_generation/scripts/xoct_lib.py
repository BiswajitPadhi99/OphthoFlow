#!/usr/bin/env python3
import os, sys, csv, time, json
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def build_netG(xoct_repo, device):
    if xoct_repo not in sys.path:
        sys.path.insert(0, xoct_repo)
    from models.msff3d_generator import UNet3DMSFF
    from models.hybrid_generator import UNet3D2DAll
    gen3d = UNet3DMSFF(in_channels=1, out_channels=1, base_ch=64, max_ch=512,
                       norm='group', force_skip=True, add_scale=True)
    netG = UNet3D2DAll(gen3d, base_ch=64, norm='group').to(device)
    return netG


def load_generator(checkpoint, xoct_repo, device):
    netG = build_netG(xoct_repo, device)
    sd = torch.load(checkpoint, map_location=device)
    missing, unexpected = netG.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"WARN load_state_dict: {len(missing)} missing / {len(unexpected)} unexpected keys")
    netG.eval()
    return netG


def _generate_sliding_window(input_size, num_patches, patch_size):
    assert len(input_size) == 2 and len(num_patches) == 2 and len(patch_size) == 2
    index_list = []
    for s, n, p in zip(input_size, num_patches, patch_size):
        assert n * p > s
        start = torch.linspace(0, s - p, n).to(torch.long)
        end = start + p
        index_list.append([start.tolist(), end.tolist()])
    return index_list


def sliding_window_infer(netG, oct_vol, device, num_patches, patch_size):
    seg = torch.zeros(1, 3, *oct_vol.shape[2:])
    data = {'A': oct_vol, 'seg': seg}
    N, C, D, H, W = data['A'].shape
    index_list = _generate_sliding_window([H, W], num_patches, patch_size)
    agg = torch.zeros_like(data['A']).to(device, dtype=torch.float)
    cnt = torch.zeros_like(agg)
    with torch.no_grad():
        for s1, e1 in zip(*index_list[0]):
            for s2, e2 in zip(*index_list[1]):
                real_A = data['A'][..., s1:e1, s2:e2].to(device, dtype=torch.float)
                seg_p = data['seg'][..., s1:e1, s2:e2].to(device, dtype=torch.float)
                fake_B = netG.forward(real_A, seg_p)[0]
                agg[..., s1:e1, s2:e2] += fake_B
                cnt[..., s1:e1, s2:e2] += 1.
    return agg / (cnt + 1e-6)


def load_permutation(axis_json_path):
    with open(axis_json_path) as f:
        return tuple(json.load(f)["permutation_manifest_to_xoct"])


def prep_volume(npy_path, perm, target_dhw, device, normalize_oct):
    a = np.load(npy_path).astype(np.float32)
    a = np.transpose(a, perm)
    t = torch.from_numpy(np.ascontiguousarray(a))[None, None].to(device)
    t = F.interpolate(t, size=tuple(target_dhw), mode='trilinear', align_corners=False)
    v = t[0, 0].cpu().numpy()
    del t
    if normalize_oct:
        v = v / 255.0 * 2.0 - 1.0
    return v


def _xoct_normalize(tgt, pred):
    vmin, vmax = tgt.min(), tgt.max()
    rng = (vmax - vmin) if (vmax - vmin) != 0 else 1.0
    tgt = (tgt - vmin) / rng * 255.0
    pred = ((pred - vmin) / rng).clip(0, 1) * 255.0
    return tgt, pred


def _pred_to_uint8_float(pred_m11):
    p = (((pred_m11 + 1.0) / 2.0).clip(0, 1) * 255.0).astype(np.uint8)
    return p.astype(np.float64)


def _trip(tgt, pred):
    t, p = _xoct_normalize(tgt.astype(np.float64), pred)
    dr = t.max() - t.min()
    dr = dr if dr != 0 else 1.0
    mae = float(np.mean(np.abs(t - p)))
    psnr = float(peak_signal_noise_ratio(t, p, data_range=dr))
    ssim = float(structural_similarity(t, p, data_range=dr))
    return mae, psnr, ssim


def compute_metrics(pred_m11, octa_native):
    pred_u8 = _pred_to_uint8_float(pred_m11)
    mae3, psnr3, ssim3 = _trip(octa_native, pred_u8)
    gt_mean = np.mean(octa_native, axis=0)
    pred_mean = np.mean(pred_u8, axis=0)
    maem, psnrm, ssimm = _trip(gt_mean, pred_mean)
    return {"mae_3d": mae3, "psnr_3d": psnr3, "ssim_3d": ssim3,
            "mae_projmean": maem, "psnr_projmean": psnrm, "ssim_projmean": ssimm}


CSV_COLS = ["pair_id", "participant_id", "laterality", "study_group", "infer_seconds",
            "from_cached_pred", "mae_3d", "psnr_3d", "ssim_3d",
            "mae_projmean", "psnr_projmean", "ssim_projmean"]


def _done_pairs(metrics_csv):
    if not os.path.isfile(metrics_csv):
        return set()
    with open(metrics_csv, newline="") as f:
        return {r["pair_id"] for r in csv.DictReader(f) if r.get("pair_id")}


def run_inference(rows, cfg, netG, device, perm, metrics_csv, flush_every=50, log_every=10):
    pred_dir = cfg["predictions_dir"]
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(os.path.dirname(metrics_csv), exist_ok=True)
    target = tuple(cfg["target_shape_dhw"])
    pdtype = np.float16 if cfg.get("prediction_dtype", "float16") == "float16" else np.float32

    done = _done_pairs(metrics_csv)
    new_file = not os.path.isfile(metrics_csv)
    f = open(metrics_csv, "a", newline="")
    w = csv.DictWriter(f, fieldnames=CSV_COLS)
    if new_file:
        w.writeheader(); f.flush()

    n_done = n_fail = 0
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        pid = r["pair_id"]
        if pid in done:
            continue
        pred_path = os.path.join(pred_dir, f"{pid}.npy")
        t = time.time()
        try:
            octa = prep_volume(r["octa_array_path"], perm, target, device, normalize_oct=False)
            cached = os.path.isfile(pred_path)
            if cached:
                pred = np.load(pred_path).astype(np.float32)
                if pred.shape != target:
                    cached = False
            if not cached:
                oct_v = prep_volume(r["oct_array_path"], perm, target, device, normalize_oct=True)
                oct_t = torch.from_numpy(oct_v)[None, None]
                pred_t = sliding_window_infer(netG, oct_t, device,
                                              cfg["num_patches"], cfg["patch_size"])
                pred = pred_t[0, 0].cpu().numpy().astype(np.float32)
                np.save(pred_path, pred.astype(pdtype))
                del pred_t, oct_t
            m = compute_metrics(pred, octa)
            row = {"pair_id": pid, "participant_id": r.get("participant_id"),
                   "laterality": r.get("laterality"), "study_group": r.get("study_group"),
                   "infer_seconds": round(time.time() - t, 2),
                   "from_cached_pred": int(cached)}
            row.update({k: round(v, 6) for k, v in m.items()})
            w.writerow(row); n_done += 1
        except Exception as e:
            w.writerow({"pair_id": pid, "participant_id": r.get("participant_id"),
                        "laterality": r.get("laterality"), "study_group": r.get("study_group"),
                        "infer_seconds": "", "from_cached_pred": "",
                        **{k: "" for k in CSV_COLS[6:]}})
            n_fail += 1
            print(f"  FAIL pair={pid}: {type(e).__name__}: {e}", flush=True)
        if n_done % flush_every == 0:
            f.flush()
        if (n_done + n_fail) % log_every == 0 and (n_done + n_fail) > 0:
            el = time.time() - t0
            print(f"  [{i}/{len(rows)}] done={n_done} fail={n_fail} "
                  f"avg={el/max(n_done+n_fail,1):.1f}s/pair elapsed={el/60:.1f}m", flush=True)
    f.flush(); f.close()
    print(f"INFERENCE COMPLETE: done={n_done} failed={n_fail} (already_done_skipped={len(done)})")
    return n_done, n_fail
