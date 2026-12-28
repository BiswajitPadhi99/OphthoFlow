from __future__ import annotations

import re

SECTION_TYPES: dict[str, bool] = {
    "overview": True,
    "types": True,
    "symptoms": True,
    "red_flags": True,
    "risk": True,
    "causes": True,
    "pathophysiology": True,
    "complications": True,
    "diagnosis": True,
    "findings": True,
    "differential": True,
    "prevention": True,
    "treatment": True,
    "prognosis": True,
    "research": True,
    "resources": False,
    "supplementary": False,
    "other": False,
}

CANONICAL_SECTION_TYPES: frozenset[str] = frozenset(SECTION_TYPES)
CLINICAL_SECTION_TYPES: frozenset[str] = frozenset(
    k for k, v in SECTION_TYPES.items() if v
)


def is_clinical(section_type: str) -> bool:
    return SECTION_TYPES.get(section_type, False)


MODALITY_LEXICON: dict[str, list[str]] = {
    "fundus_exam": [
        "fundus", "fundoscopy", "funduscopy", "ophthalmoscopy",
        "dilated fundus exam", "fundus photography", "fundus photograph",
        "color fundus", "colour fundus", "fundus examination", "retinal photography",
        "dilated eye exam", "dilated eye examination",
    ],
    "oct": ["oct", "optical coherence tomography"],
    "octa": ["octa", "oct-a", "oct angiography",
             "optical coherence tomography angiography"],
    "slo": ["slo", "scanning laser ophthalmoscopy", "scanning laser ophthalmoscope"],
    "fluorescein_angiography": [
        "fluorescein angiography", "fundus fluorescein angiography", "ffa",
    ],
    "icg_angiography": [
        "icg angiography", "indocyanine green angiography",
    ],
    "visual_field": [
        "visual field", "perimetry", "automated perimetry",
        "humphrey visual field", "hvf", "visual field test",
    ],
    "tonometry_iop": [
        "tonometry", "intraocular pressure", "iop",
        "applanation tonometry", "goldmann applanation",
        "eye pressure",
    ],
    "slit_lamp": ["slit lamp", "slit-lamp", "biomicroscopy"],
    "gonioscopy": ["gonioscopy"],
    "pachymetry": ["pachymetry", "corneal pachymetry"],
}

_MODALITY_PATTERNS: dict[str, re.Pattern] = {
    tag: re.compile(
        r"\b(?:" + "|".join(re.escape(p) for p in sorted(phrases, key=len, reverse=True)) + r")\b",
        re.IGNORECASE,
    )
    for tag, phrases in MODALITY_LEXICON.items()
}


def detect_modalities(text: str) -> list[str]:
    if not text:
        return []
    return sorted(tag for tag, pat in _MODALITY_PATTERNS.items() if pat.search(text))
