import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

YELLOW = (255, 255, 0)
CYAN = (0, 255, 255)
RED = (255, 0, 0)
GREEN = (0, 255, 0)


def _colorize(label_map, task_type):
    h, w = label_map.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=bool)
    if task_type == "od_oc":
        disc = label_map >= 1
        cup = label_map == 2
        color[disc] = YELLOW
        color[cup] = CYAN
        mask = disc | cup
        legend = [Patch(facecolor=np.array(YELLOW) / 255, label="disc"),
                  Patch(facecolor=np.array(CYAN) / 255, label="cup")]
    elif task_type == "vessel_binary":
        fg = label_map > 0
        color[fg] = RED
        mask = fg
        legend = [Patch(facecolor=np.array(RED) / 255, label="vessel")]
    else:
        fg = label_map > 0
        color[fg] = GREEN
        mask = fg
        legend = [Patch(facecolor=np.array(GREEN) / 255, label="lesion")]
    return color, mask, legend


def _overlay(image_rgb, label_map, task_type, alpha=0.5):
    color, mask, legend = _colorize(label_map, task_type)
    out = image_rgb.astype(np.float32).copy()
    m = mask[..., None]
    out = np.where(m, (1 - alpha) * out + alpha * color.astype(np.float32), out)
    return out.astype(np.uint8), legend


def _panel(ax, img, title):
    ax.imshow(img)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def save_individual(out_dir, rank_label, image_id, dsc_val, image_rgb, gt, pred, task_type):
    os.makedirs(out_dir, exist_ok=True)
    gt_ov, legend = _overlay(image_rgb, gt, task_type)
    pred_ov, _ = _overlay(image_rgb, pred, task_type)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), dpi=150)
    _panel(axes[0], image_rgb, "image")
    _panel(axes[1], gt_ov, "GT")
    _panel(axes[2], pred_ov, "pred")
    axes[2].legend(handles=legend, loc="lower right", fontsize=6, framealpha=0.6)
    fig.suptitle(f"{rank_label}  {image_id}  DSC={dsc_val:.3f}", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(out_dir, f"{rank_label}_{image_id}_dsc{dsc_val:.3f}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def save_comparison_grid(out_path, entries, task_type):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n = len(entries)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3.0 * n), dpi=150)
    if n == 1:
        axes = axes[None, :]
    legend = None
    for r, e in enumerate(entries):
        gt_ov, legend = _overlay(e["image"], e["gt"], task_type)
        pred_ov, _ = _overlay(e["image"], e["pred"], task_type)
        _panel(axes[r, 0], e["image"], f"{e['rank_label']} {e['image_id']}")
        _panel(axes[r, 1], gt_ov, f"GT  DSC={e['dsc']:.3f}")
        _panel(axes[r, 2], pred_ov, "pred")
    if legend is not None:
        axes[0, 2].legend(handles=legend, loc="lower right", fontsize=6, framealpha=0.6)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
