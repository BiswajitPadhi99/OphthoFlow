from __future__ import annotations

import json, os, subprocess, tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from contract import GenerationOutput
from gen.gen_sanity import degenerate_sanity

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent / "eval" / "gen_artifacts"


def _resolve(p: str) -> str:
    pp = Path(p)
    return str(pp if pp.is_absolute() else HERE.parent / pp)


def _invoke_subprocess(tool, image_path: str, out_prefix: str, device: str) -> dict:
    cmd = [tool.env, str(HERE / "gen_infer.py"),
           "--image", image_path, "--out-prefix", out_prefix,
           "--pix2pix-repo", tool.pix2pix_repo, "--checkpoint", _resolve(tool.checkpoint),
           "--norm", tool.norm, "--netG", tool.netG, "--load-size", str(tool.load_size),
           "--device", device]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    try:
        return json.loads(last)
    except Exception:
        return {"ok": False, "error": f"bad subprocess output rc={proc.returncode}: {proc.stderr[-300:]}"}


def _materialize_image(image, scratch_dir: str) -> str:
    if isinstance(image, (str, os.PathLike)):
        return str(image)
    arr = np.array(image) if isinstance(image, Image.Image) else np.asarray(image)
    p = os.path.join(scratch_dir, "input.png")
    Image.fromarray(arr.astype(np.uint8)).save(p)
    return p


def _to_uint8(g: np.ndarray) -> np.ndarray:
    a = (np.transpose(g, (1, 2, 0)) + 1) / 2.0 * 255.0
    return np.clip(a + 0.5, 0, 255).astype(np.uint8)


def run(tool, image, *, device: str = "cuda", scratch_dir: str | None = None) -> GenerationOutput:
    common = dict(tool=tool.tool_name, modality=tool.modality, task=tool.task,
                  description=tool.description, output_type=tool.output["type"],
                  target_modality=tool.output.get("target_modality"))
    prov = {"run_tag": tool.run_tag, "arch": "pix2pix", "direction": tool.direction,
            "resolution": tool.load_size, "input_modality": tool.modality,
            "target_modality": tool.output.get("target_modality"),
            "epoch": (tool.capability or {}).get("best_epoch")}
    ctx = tempfile.TemporaryDirectory() if scratch_dir is None else None
    sd = scratch_dir or ctx.name
    try:
        ip = _materialize_image(image, sd)
        prefix = os.path.join(sd, tool.tool_name)
        status = _invoke_subprocess(tool, ip, prefix, device)
        if not status.get("ok"):
            return GenerationOutput(**common, provenance=prov,
                                    sanity={"error": status.get("error", "unknown")})
        g = np.load(status["img_npy"])
        sanity = degenerate_sanity(g)
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        stem = Path(ip).stem
        npy_out = str(ARTIFACT_DIR / f"{tool.tool_name}__{stem}.npy")
        png_out = str(ARTIFACT_DIR / f"{tool.tool_name}__{stem}.png")
        np.save(npy_out, g)
        Image.fromarray(_to_uint8(g)).save(png_out)
        return GenerationOutput(**common, provenance=prov, sanity=sanity,
                                artifacts={"image_png": png_out, "image_npy": npy_out})
    finally:
        if ctx is not None:
            ctx.cleanup()
