from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class ToolOutput:
    tool: str
    modality: str
    task: str
    description: str
    output_type: str

    labels: list[str] | None = None
    probs: list[float] | None = None
    pred_index: int | None = None
    pred_label: str | None = None
    confidence: float | None = None

    targets: dict[str, float] | None = None
    predicted_labels: list[str] | None = None

    value: float | None = None
    unit: str | None = None

    risk_score: float | None = None
    risk_band: dict[str, str] | None = None
    percentile: float | None = None
    tier: str | None = None

    raw: Any = field(default=None, repr=False)

    def to_dict(self, include_raw: bool = False) -> dict:
        d = asdict(self)
        if not include_raw:
            d.pop("raw", None)
        return {k: v for k, v in d.items() if v is not None}


@dataclass
class SegOutput:
    tool: str
    modality: str
    task: str
    description: str
    output_type: str

    classes: dict[int, str] | None = None
    metrics: dict | None = None
    provenance: dict | None = None
    sanity: dict | None = None
    artifacts: dict | None = None

    raw: Any = field(default=None, repr=False)

    def to_dict(self, include_raw: bool = False) -> dict:
        d = asdict(self)
        if not include_raw:
            d.pop("raw", None)
        return {k: v for k, v in d.items() if v is not None}


@dataclass
class GenerationOutput:
    tool: str
    modality: str
    task: str
    description: str
    output_type: str

    target_modality: str | None = None
    provenance: dict | None = None
    sanity: dict | None = None
    artifacts: dict | None = None

    raw: Any = field(default=None, repr=False)

    def to_dict(self, include_raw: bool = False) -> dict:
        d = asdict(self)
        if not include_raw:
            d.pop("raw", None)
        return {k: v for k, v in d.items() if v is not None}
