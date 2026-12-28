from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from backbone import ProbeHead, get_backbone
from contract import ToolOutput, SegOutput, GenerationOutput
from loaders import load_image
from pooling import pool_features
from registry import Tool, get_tool, list_tools

HERE = Path(__file__).resolve().parent

_COXREF: dict = {}


def _coxref(tool: str) -> dict | None:
    if tool not in _COXREF:
        p = HERE / "reference" / f"{tool}_coxref.json"
        _COXREF[tool] = json.loads(p.read_text()) if p.exists() else None
    return _COXREF[tool]


def _survival_view(tool: str, score: float) -> dict:
    ref = _coxref(tool)
    if not ref or not ref.get("horizons"):
        return {}
    labels, targets, predicted, bands = [], {}, [], {}
    for name, h in ref["horizons"].items():
        cal, thr = h.get("calibration"), h.get("threshold")
        if not cal:
            continue
        labels.append(name)
        edges, cells = cal["edges"], cal["bins"]
        i = max(0, min(int(np.searchsorted(edges, score, side="right")) - 1, len(cells) - 1))
        c = cells[i]
        p = cal["marginal"] if c["p"] is None else c["p"]
        targets[name] = round(float(p), 4)
        bands[name] = next(b["label"] for b in ref["risk_bands"] if p < b["max"])
        if thr and score >= thr["score_cut"]:
            predicted.append(name)
    view = {"labels": labels, "targets": targets,
            "predicted_labels": predicted, "risk_band": bands}
    ss = ref.get("sorted_scores")
    if ss:
        import bisect
        view["percentile"] = round(100.0 * bisect.bisect_right(ss, score) / len(ss), 1)
        q25, q75 = ref["quantiles"]["0.25"], ref["quantiles"]["0.75"]
        view["tier"] = "low" if score < q25 else ("high" if score >= q75 else "moderate")
    return view
_HEAD_CACHE: dict[str, ProbeHead] = {}
_RESNET_CACHE: dict = {}


def _resolve(path: str) -> str:
    p = Path(path)
    return str(p if p.is_absolute() else HERE / p)


def _get_resnet(tool, device):
    from resnet.model import load_resnet
    if tool.tool_name not in _RESNET_CACHE:
        _RESNET_CACHE[tool.tool_name] = load_resnet(
            _resolve(tool.checkpoint), tool.in_channels, tool.head["out_dim"], device)
    return _RESNET_CACHE[tool.tool_name]


def _get_head(key: str, in_dim: int, hidden_dim: int, out_dim: int,
              checkpoint: str, dropout: float, device) -> ProbeHead:
    if key not in _HEAD_CACHE:
        head = ProbeHead(in_dim, hidden_dim, out_dim, dropout).to(device)
        ckpt = torch.load(_resolve(checkpoint), map_location=device, weights_only=False)
        state = ckpt["head_state"] if isinstance(ckpt, dict) and "head_state" in ckpt else ckpt
        head.load_state_dict(state)
        head.eval()
        _HEAD_CACHE[key] = head
    return _HEAD_CACHE[key]


@torch.no_grad()
def _run_heads(tool: Tool, feats: torch.Tensor, device) -> dict | torch.Tensor:
    h = tool.head
    dropout = h.get("dropout", 0.1)
    if "checkpoints" in h:
        return {name: _get_head(f"{tool.tool_name}::{name}", h["in_dim"], h["hidden_dim"], 1,
                                ckpt, dropout, device)(feats)
                for name, ckpt in h["checkpoints"].items()}
    head = _get_head(tool.tool_name, h["in_dim"], h["hidden_dim"], h["out_dim"],
                     h["checkpoint"], dropout, device)
    return head(feats)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _decode(tool: Tool, raw, device) -> ToolOutput:
    out = tool.output
    common = dict(tool=tool.tool_name, modality=tool.modality, task=tool.task,
                  description=tool.description, output_type=out["type"])

    if out["type"] == "classification":
        logits = raw.float().cpu().numpy().reshape(-1)
        labels = out["labels"]
        if tool.head["out_dim"] == 1:
            p = float(_sigmoid(logits[0]))
            probs = [1.0 - p, p]
            thr = out.get("threshold", 0.5)
            pred_index = int(p >= thr)
        else:
            probs = _softmax(logits).tolist()
            pred_index = int(np.argmax(probs))
        conf = float(probs[pred_index])

        rej = out.get("reject_label")
        if rej and rej in labels:
            ri = labels.index(rej)
            p_rej = probs[ri]
            if p_rej >= out.get("reject_threshold", 0.5):
                pred_index, conf = ri, float(p_rej)
            else:
                pred_index = max((i for i in range(len(probs)) if i != ri),
                                 key=lambda i: probs[i])
                conf = float(probs[pred_index] / max(1.0 - p_rej, 1e-9))

        return ToolOutput(**common, labels=labels, probs=[float(x) for x in probs],
                          pred_index=pred_index, pred_label=labels[pred_index],
                          confidence=conf, raw=logits.tolist())

    if out["type"] == "multilabel":
        names = out["labels"]
        thr = out.get("threshold", 0.5)
        if isinstance(raw, dict):
            targets = {n: float(_sigmoid(raw[n].float().cpu().numpy().reshape(-1)[0])) for n in names}
        else:
            logits = raw.float().cpu().numpy().reshape(-1)
            targets = {n: float(_sigmoid(logits[i])) for i, n in enumerate(names)}
        thr_for = (lambda n: thr.get(n, 0.5)) if isinstance(thr, dict) else (lambda n: thr)
        predicted = [n for n in names if targets[n] >= thr_for(n)]
        return ToolOutput(**common, labels=names, targets=targets,
                          predicted_labels=predicted, raw=targets)

    if out["type"] == "regression":
        v = float(raw.float().cpu().numpy().reshape(-1)[0])
        denorm = out.get("denorm")
        if denorm:
            v = v * denorm["std"] + denorm["mean"]
        return ToolOutput(**common, value=v, unit=out.get("unit"), raw=v)

    if out["type"] == "survival":
        r = float(raw.float().cpu().numpy().reshape(-1)[0])
        return ToolOutput(**common, risk_score=r, raw=r, **_survival_view(common["tool"], r))

    raise ValueError(f"unknown output_type: {out['type']!r}")


@torch.no_grad()
def predict(image, tool_ids: list[str] | None = None, *, img_size: int = 224,
            device: str | torch.device = "cpu", amp: bool = False) -> list[ToolOutput | SegOutput | GenerationOutput]:
    from registry import SegTool, GenTool, ResnetTool
    import seg.seg_adapter as seg_adapter
    import gen.gen_adapter as gen_adapter

    tools = [get_tool(t) for t in tool_ids] if tool_ids else list_tools()
    device = torch.device(device)

    resnet_tools = [t for t in tools if isinstance(t, ResnetTool)]
    seg_tools = [t for t in tools if isinstance(t, SegTool)]
    gen_tools = [t for t in tools if isinstance(t, GenTool)]
    probe_tools = [t for t in tools if not isinstance(t, (SegTool, GenTool, ResnetTool))]

    probe_results: dict[str, ToolOutput] = {}
    if probe_tools:
        x = load_image(image, img_size).unsqueeze(0).to(device)
        feats_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        autocast = torch.cuda.amp.autocast(dtype=torch.float16) if (amp and device.type == "cuda") else None
        for bid in {t.backbone_id for t in probe_tools}:
            bb = get_backbone(bid, img_size, device)
            if autocast is not None:
                with autocast:
                    cls, mp = bb.forward_dual(x)
            else:
                cls, mp = bb.forward_dual(x)
            feats_cache[bid] = (cls, mp)
        for t in probe_tools:
            cls, mp = feats_cache[t.backbone_id]
            feats = pool_features(cls, mp, t.pool).float()
            probe_results[t.tool_name] = _decode(t, _run_heads(t, feats, device), device)

    seg_results: dict[str, SegOutput] = {}
    for t in seg_tools:
        seg_results[t.tool_name] = seg_adapter.run(t, image, device=str(device))

    gen_results: dict[str, GenerationOutput] = {}
    for t in gen_tools:
        gen_results[t.tool_name] = gen_adapter.run(t, image, device=str(device))

    resnet_results: dict[str, ToolOutput] = {}
    if resnet_tools:
        from resnet.rnflt_loader import load_rnflt
        from resnet.image_loader import load_rgb_imagenet
        for t in resnet_tools:
            model = _get_resnet(t, device)
            if getattr(t, "input_kind", "rgb_imagenet") == "rgb_imagenet":
                x = load_rgb_imagenet(image, t.img_size,
                                      getattr(t, "resize_mode", "crop")).to(device)
            else:
                x = load_rnflt(image, t.img_size).to(device)
            with torch.no_grad():
                raw = model(x)
            resnet_results[t.tool_name] = _decode(t, raw, device)

    merged = {**probe_results, **seg_results, **gen_results, **resnet_results}
    return [merged[t.tool_name] for t in tools]
