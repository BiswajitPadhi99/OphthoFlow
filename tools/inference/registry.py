from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import yaml

import os as _os
_os.environ.setdefault("EYEAI_ROOT", _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..")))


def _expand(o):
    if isinstance(o, str):
        return _os.path.expandvars(o)
    if isinstance(o, dict):
        return {k: _expand(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_expand(v) for v in o]
    return o


HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "tools_inventory.csv"
MANIFEST_DIR = HERE / "manifests"


@dataclass
class Tool:
    tool_name: str
    modality: str
    task: str
    description: str
    backbone_id: str
    pool: str
    head: dict
    output: dict
    source_eval: str | None = None
    details: dict | None = None
    family: str = "probe"

    @property
    def output_type(self) -> str:
        return self.output["type"]


@dataclass
class SegTool:
    tool_name: str
    modality: str
    task: str
    description: str
    backbone_id: str
    env: str
    model_type: str
    tool_repo: str
    retsam_repo: str
    checkpoint: str
    output_channels: list
    seg_task: str
    output: dict
    reliability: dict | None = None
    source_eval: str | None = None
    details: dict | None = None
    family: str = "seg"

    @property
    def output_type(self) -> str:
        return self.output["type"]


@dataclass
class GenTool:
    tool_name: str
    modality: str
    task: str
    description: str
    backbone_id: str
    env: str
    tool_repo: str
    pix2pix_repo: str
    run_tag: str
    direction: str
    checkpoint: str
    netG: str
    norm: str
    load_size: int
    output: dict
    capability: dict | None = None
    source_eval: str | None = None
    details: dict | None = None
    family: str = "gan"

    @property
    def output_type(self) -> str:
        return self.output["type"]


@dataclass
class ResnetTool:
    tool_name: str
    modality: str
    task: str
    description: str
    backbone_id: str
    tool_repo: str
    checkpoint: str
    in_channels: int
    img_size: int
    head: dict
    output: dict
    input_kind: str = "rgb_imagenet"
    resize_mode: str = "crop"
    source_eval: str | None = None
    details: dict | None = None
    family: str = "resnet"

    @property
    def output_type(self) -> str:
        return self.output["type"]


def _read_csv_rows() -> list[dict]:
    with open(CSV_PATH, newline="") as f:
        return list(csv.DictReader(f))


def _selected_rows() -> list[dict]:
    rows = _read_csv_rows()
    return [r for r in rows
            if r["family"].strip() in ("probe", "seg", "gan", "resnet")
            and r["include"].strip().lower() == "yes"]


def load_tools() -> tuple[dict[str, Tool | SegTool | GenTool | ResnetTool], list[str]]:
    tools: dict[str, Tool | SegTool | GenTool | ResnetTool] = {}
    unwired: list[str] = []
    for r in _selected_rows():
        name = r["tool_name"].strip()
        mpath = MANIFEST_DIR / f"{name}.yaml"
        if not mpath.exists():
            unwired.append(name)
            continue
        m = _expand(yaml.safe_load(mpath.read_text()))
        fam = r["family"].strip()
        if m.get("backbone_id") != r["backbone"].strip():
            raise ValueError(
                f"{name}: manifest backbone_id {m.get('backbone_id')!r} != CSV {r['backbone']!r}")
        if m.get("modality") and m["modality"] != r["modality"].strip():
            raise ValueError(
                f"{name}: manifest modality {m.get('modality')!r} != CSV {r['modality']!r}")
        if fam == "seg":
            tools[name] = SegTool(
                tool_name=name, modality=r["modality"].strip(), task=r["task"].strip(),
                description=r["description"].strip(), backbone_id=r["backbone"].strip(),
                env=m["env"], model_type=m["model_type"], tool_repo=m["tool_repo"],
                retsam_repo=m["retsam_repo"], checkpoint=m["checkpoint"],
                output_channels=m["output_channels"], seg_task=m["seg_task"],
                output=m["output"], reliability=m.get("reliability"),
                source_eval=m.get("source_eval"), details=m.get("details"), family="seg")
        elif fam == "gan":
            tools[name] = GenTool(
                tool_name=name, modality=r["modality"].strip(), task=r["task"].strip(),
                description=r["description"].strip(), backbone_id=r["backbone"].strip(),
                env=m["env"], tool_repo=m["tool_repo"], pix2pix_repo=m["pix2pix_repo"],
                run_tag=m["run_tag"], direction=m["direction"], checkpoint=m["checkpoint"],
                netG=m.get("netG", "unet_256"), norm=m.get("norm", "batch"),
                load_size=m.get("load_size", 256), output=m["output"],
                capability=m.get("capability"), source_eval=m.get("source_eval"),
                details=m.get("details"), family="gan")
        elif fam == "resnet":
            tools[name] = ResnetTool(
                tool_name=name, modality=r["modality"].strip(), task=r["task"].strip(),
                description=r["description"].strip(), backbone_id=r["backbone"].strip(),
                tool_repo=m["tool_repo"], checkpoint=m["checkpoint"],
                in_channels=m["in_channels"], img_size=m["img_size"],
                head=m["head"], output=m["output"],
                input_kind=m.get("input_kind", "rgb_imagenet"),
                resize_mode=m.get("resize_mode", "crop"),
                source_eval=m.get("source_eval"), details=m.get("details"), family="resnet")
        else:
            tools[name] = Tool(
                tool_name=name,
                modality=r["modality"].strip(),
                task=r["task"].strip(),
                description=r["description"].strip(),
                backbone_id=r["backbone"].strip(),
                pool=m["pool"],
                head=m["head"],
                output=m["output"],
                source_eval=m.get("source_eval"),
                details=m.get("details"),
                family="probe")
    return tools, unwired


_TOOLS: dict[str, Tool | SegTool | GenTool | ResnetTool] | None = None
_UNWIRED: list[str] = []


def _tools() -> dict[str, Tool | SegTool | GenTool | ResnetTool]:
    global _TOOLS, _UNWIRED
    if _TOOLS is None:
        _TOOLS, _UNWIRED = load_tools()
    return _TOOLS


def list_tools(modality: str | None = None, task: str | None = None,
               backbone: str | None = None) -> list[Tool | SegTool | GenTool | ResnetTool]:
    out = list(_tools().values())
    if modality:
        out = [t for t in out if t.modality == modality]
    if task:
        out = [t for t in out if task.lower() in t.task.lower()]
    if backbone:
        out = [t for t in out if t.backbone_id == backbone]
    return out


def get_tool(tool_name: str) -> Tool | SegTool | GenTool | ResnetTool:
    return _tools()[tool_name]


def unwired_tools() -> list[str]:
    _tools()
    return list(_UNWIRED)


def describe(tool_name: str) -> dict:
    t = get_tool(tool_name)
    return {"tool_name": t.tool_name, "modality": t.modality, "task": t.task,
            "output_type": t.output_type, "details": getattr(t, "details", None)}
