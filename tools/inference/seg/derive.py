from __future__ import annotations

import numpy as np

from seg.geometry import largest_component, n_components, vertical_extent, centroid, quadrant_masks


def _offset_direction(dy: float, radius: float, frac: float = 0.10) -> str:
    if radius <= 0 or abs(dy) < frac * radius:
        return "central"
    return "inferior" if dy > 0 else "superior"


def derive_cup_disc(mask: np.ndarray) -> dict:
    full = (mask == 1) | (mask == 2)
    ncomp = n_components(full)
    full_lc = largest_component(full)
    cup = (mask == 2) & full_lc
    disc_found = bool(full_lc.any())
    cup_found = bool(cup.any())

    if not disc_found:
        metrics = {"vertical_cdr": None, "area_cdr": None,
                   "cup_offset_direction": None, "cup_offset_magnitude": None}
    else:
        vext_disc = vertical_extent(full_lc)
        vext_cup = vertical_extent(cup)
        area_disc = int(full_lc.sum())
        area_cup = int(cup.sum())
        vcdr = round(vext_cup / vext_disc, 4) if vext_disc else 0.0
        acdr = round(area_cup / area_disc, 4) if area_disc else 0.0
        cy_d, _ = centroid(full_lc)
        radius = (area_disc / np.pi) ** 0.5
        if cup_found:
            cy_c, _ = centroid(cup)
            dy = cy_c - cy_d
            direction = _offset_direction(dy, radius)
            magnitude = round(min(abs(dy) / radius, 1.0), 4) if radius else 0.0
        else:
            direction, magnitude = "central", 0.0
        metrics = {"vertical_cdr": vcdr, "area_cdr": acdr,
                   "cup_offset_direction": direction, "cup_offset_magnitude": magnitude}

    return {
        "metrics": metrics,
        "provenance": {"disc_area_px": int(full_lc.sum()), "cup_area_px": int(cup.sum())},
        "sanity": {
            "disc_found": disc_found,
            "cup_found": cup_found,
            "single_disc_component": ncomp == 1,
            "cup_within_disc": bool(cup_found and not ((mask == 2) & ~full_lc).any()),
        },
        "classes": {0: "background", 1: "disc", 2: "cup"},
    }


def derive_vessel(mask: np.ndarray, fov: np.ndarray) -> dict:
    vessel = mask.astype(bool)
    fov = fov.astype(bool)
    fov_px = int(fov.sum())
    vin = vessel & fov
    density = round(int(vin.sum()) / fov_px, 6) if fov_px else 0.0
    per_quadrant = {}
    for name, qm in quadrant_masks(fov).items():
        denom = int(qm.sum())
        per_quadrant[name] = round(int((vessel & qm).sum()) / denom, 6) if denom else 0.0
    return {
        "metrics": {"vessel_density_fov": density, "vessel_density_by_quadrant": per_quadrant},
        "provenance": {"vessel_pixel_count": int(vin.sum()), "fov_pixel_count": fov_px},
        "sanity": {"vessel_found": bool(vessel.any()), "fov_detected": fov_px > 0},
        "classes": {0: "background", 1: "vessel"},
    }


LESION_CLASSES = {1: "hemorrhage", 2: "exudate", 3: "cotton_wool_spot", 4: "drusen"}


def _count_band(n: int) -> str:
    return "none" if n == 0 else ("few" if n <= 5 else "many")


def derive_lesion(mask: np.ndarray, fov: np.ndarray) -> dict:
    from seg.geometry import n_components, quadrant_masks
    fov = fov.astype(bool)
    fov_px = int(fov.sum())
    quads = quadrant_masks(fov)
    metrics, per_type_px = {}, {}
    for c, name in LESION_CLASSES.items():
        lm = (mask == c)
        px = int((lm & fov).sum())
        per_type_px[name] = px
        regions = [q for q, qm in quads.items() if (lm & qm).any()]
        metrics[name] = {
            "present": bool(lm.any()),
            "area_pct_fov": round(px / fov_px, 6) if fov_px else 0.0,
            "count_band": _count_band(n_components(lm)),
            "regions_involved": regions,
        }
    return {
        "metrics": metrics,
        "provenance": {"per_type_pixel_count": per_type_px, "fov_pixel_count": fov_px},
        "sanity": {"fov_detected": fov_px > 0},
        "classes": {0: "background", **LESION_CLASSES},
    }
