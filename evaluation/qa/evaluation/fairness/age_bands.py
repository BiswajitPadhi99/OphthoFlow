#!/usr/bin/env python3
from __future__ import annotations

SCHEMES = ("decade", "broad")
REFERENCE = {"decade": "60-69", "broad": "65-74"}
ORDER = {
    "decade": ["<40", "40-49", "50-59", "60-69", "70-79", "80+"],
    "broad": ["<50", "50-64", "65-74", "75+"],
}


def band(age, scheme: str = "decade") -> str:
    try:
        a = int(age)
    except (TypeError, ValueError):
        return "unknown"
    if scheme == "broad":
        return "<50" if a < 50 else "50-64" if a < 65 else "65-74" if a < 75 else "75+"
    if a < 40:
        return "<40"
    if a >= 80:
        return "80+"
    return f"{a // 10 * 10}-{a // 10 * 10 + 9}"


def sort_key(scheme: str):
    order = ORDER[scheme]
    return lambda g: (order.index(g) if g in order else len(order), g)
