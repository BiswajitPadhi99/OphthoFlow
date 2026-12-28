from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from contract import SegOutput
from seg.derive import derive_cup_disc, derive_vessel, derive_lesion
from seg.fov import detect_fov
from seg.overlay import render_overlay

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent / "eval" / "seg_artifacts"


def _resolve(p: str) -> str:
    pp = Path(p)
    return str(pp if pp.is_absolute() else HERE.parent / pp)


def _invoke_subprocess(tool, image_path: str, out_prefix: str, device: str) -> dict:
    cmd = [tool.env, str(HERE / "infer_mask.py"),
           "--image", image_path, "--out-prefix", out_prefix,
           "--tool-repo", tool.tool_repo, "--retsam-repo", tool.retsam_repo,
           "--checkpoint", _resolve(tool.checkpoint),
           "--output-channels", ",".join(str(c) for c in tool.output_channels),
           "--task-type", tool.seg_task, "--device", device]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    try:
        return json.loads(last)
    except Exception:
        return {"ok": False, "error": f"bad subprocess output rc={proc.returncode}: "
                                      f"{proc.stderr[-300:]}"}


def _materialize_image(image, scratch_dir: str) -> str:
    if isinstance(image, (str, os.PathLike)):
        return str(image)
    arr = np.array(image) if isinstance(image, Image.Image) else np.asarray(image)
    path = os.path.join(scratch_dir, "input.png")
    Image.fromarray(arr.astype(np.uint8)).save(path)
    return path


def _derive(tool, mask: np.ndarray, rgb: np.ndarray) -> dict:
    if tool.seg_task == "od_oc":
        return derive_cup_disc(mask)
    if tool.seg_task == "vessel":
        return derive_vessel(mask, detect_fov(rgb))
    return derive_lesion(mask, detect_fov(rgb))


def run(tool, image, *, device: str = "cuda", scratch_dir: str | None = None) -> SegOutput:
    common = dict(tool=tool.tool_name, modality=tool.modality, task=tool.task,
                  description=tool.description, output_type=tool.output["type"])
    ctx = tempfile.TemporaryDirectory() if scratch_dir is None else None
    sd = scratch_dir or ctx.name
    try:
        image_path = _materialize_image(image, sd)
        prefix = os.path.join(sd, tool.tool_name)
        status = _invoke_subprocess(tool, image_path, prefix, device)
        if not status.get("ok"):
            return SegOutput(**common, sanity={"error": status.get("error", "unknown")})
        mask = np.load(status["mask_npy"])
        rgb = np.load(status["rgb_npy"])
        d = _derive(tool, mask, rgb)

        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem
        mask_out = str(ARTIFACT_DIR / f"{tool.tool_name}__{stem}.mask.npy")
        ov_out = str(ARTIFACT_DIR / f"{tool.tool_name}__{stem}.overlay.png")
        np.save(mask_out, mask)
        render_overlay(rgb, mask, tool.output["type"], ov_out)

        return SegOutput(**common, classes=d["classes"], metrics=d["metrics"],
                         provenance=d["provenance"], sanity=d["sanity"],
                         artifacts={"mask_npy": mask_out, "overlay_png": ov_out},
                         raw=None)
    finally:
        if ctx is not None:
            ctx.cleanup()
