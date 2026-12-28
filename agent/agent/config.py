from __future__ import annotations
import getpass
import os
import re
from datetime import datetime
from pathlib import Path
import yaml

_DEFAULT = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"
os.environ.setdefault("EYEAI_ROOT", str(Path(__file__).resolve().parents[2]))


def _expand(o):
    if isinstance(o, str):
        return os.path.expandvars(o)
    if isinstance(o, dict):
        return {k: _expand(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_expand(v) for v in o]
    return o


def load_config(path=None) -> dict:
    return _expand(yaml.safe_load(Path(path or os.environ.get("EYEAI_CONFIG") or _DEFAULT).read_text()))


def make_session_id(label: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", (label or "session").strip()).strip("-") or "session"
    return f"{safe}__{getpass.getuser()}__{datetime.now():%Y%m%d-%H%M%S}"


def model_cfg(cfg: dict, model_name: str | None) -> dict:
    name = model_name or cfg["default_model"]
    if name not in cfg["models"]:
        raise KeyError(f"unknown model '{name}'; have {list(cfg['models'])}")
    return cfg["models"][name]
