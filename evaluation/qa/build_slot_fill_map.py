from __future__ import annotations
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))

import json
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS = Path(_os.path.expandvars("${EYEAI_DATA}/datasets"))

TOOL_LABELS = json.loads((HERE / "tool_label_spaces.json").read_text())


def render(token: str) -> str:
    special = {"no_DR": "no DR", "no_dr": "no diabetic retinopathy",
               "ERM": "epiretinal membrane", "RVO": "retinal vein occlusion",
               "VID": "vitreomacular interface disease", "RAO": "retinal artery occlusion",
               "HR": "hypertensive retinopathy", "MYA": "myopia"}
    if token in special:
        return special[token]
    return token.replace("_", " ")


def tool_space(tool: str, exclude=()) -> list[str]:
    return [render(t) for t in TOOL_LABELS[tool] if t not in exclude]


ANSWER_VARIANTS = {
    "age-related macular degeneration": ["AMD", "ARMD"],
    "no age-related macular degeneration": ["no AMD"],
    "early age-related macular degeneration": ["early AMD"],
    "intermediate age-related macular degeneration": ["intermediate AMD"],
    "late age-related macular degeneration": ["late AMD"],
    "diabetic retinopathy": ["DR"],
    "no diabetic retinopathy": ["no DR"],
    "vision-threatening diabetic retinopathy": ["VTDR"],
    "no vision-threatening diabetic retinopathy": ["non-VTDR", "no VTDR"],
    "mild non-proliferative diabetic retinopathy": ["mild NPDR", "mild"],
    "moderate non-proliferative diabetic retinopathy": ["moderate NPDR", "moderate"],
    "severe non-proliferative diabetic retinopathy": ["severe NPDR", "severe"],
    "proliferative diabetic retinopathy": ["PDR", "proliferative"],
    "glaucoma or suspect": ["glaucoma", "glaucoma suspect"],
    "referable glaucoma": ["glaucoma"],
    "chronic obstructive pulmonary disease": ["COPD"],
    "myocardial infarction": ["MI", "heart attack"],
    "end-stage renal disease": ["ESRD"],
    "stage 10 (central geographic atrophy)": ["stage 10", "central GA", "CGA"],
    "stage 11 (neovascular)": ["stage 11"],
    "stage 12 (neovascular and central geographic atrophy)": ["stage 12"],
    "stage 1 (lowest non-advanced)": ["stage 1"],
    "stage 9 (highest non-advanced)": ["stage 9"],
    "epiretinal membrane": ["ERM"],
    "retinal vein occlusion": ["RVO"],
    "retinal artery occlusion": ["RAO"],
    "vitreomacular interface disease": ["VID"],
    "hypertensive retinopathy": ["HR"],
    "branch retinal vein occlusion": ["BRVO"],
    "central retinal vein occlusion": ["CRVO"],
    "central serous retinopathy": ["CSR", "CSCR"],
    "increased cup disc ratio": ["increased CDR", "high cup-to-disc ratio"],
}


DISEASE_ABBREV = {
    "age-related macular degeneration": "AMD",
    "diabetic retinopathy": "DR",
    "vision-threatening diabetic retinopathy": "VTDR",
    "chronic obstructive pulmonary disease": "COPD",
    "myocardial infarction": "MI",
    "end-stage renal disease": "ESRD",
}
STRUCTURE_ABBREV = {"vertical cup-to-disc ratio": "vCDR"}


def abbrev(term: str) -> str:
    return DISEASE_ABBREV.get(term, STRUCTURE_ABBREV.get(term, term))


def variants_for(space) -> dict:
    if not isinstance(space, list):
        return {}
    return {lab: ANSWER_VARIANTS[lab] for lab in space if lab in ANSWER_VARIANTS}

PENDING = "PENDING::compute_from_anat_gold"

YESNO = ["Yes", "No"]
QUADRANTS = ["superior-left", "superior-right", "inferior-left", "inferior-right"]

MCQ_N_OPTIONS = 5
MULTI_N_OPTIONS = 6

def mcq_options(label_space):
    return {"n_options": MCQ_N_OPTIONS,
            "composition": "1 gold + 4 distractors (fewer only if the vocabulary is smaller)",
            "distractor_draw": "uniform without replacement from label_space \\ {gold}",
            "normal_eligible_as_distractor": True,
            "seed": "derived from item_id — option sets are deterministic and regenerable",
            "gold_position": "randomised",
            "full_vocabulary_shown": len(label_space) <= MCQ_N_OPTIONS}

def multi_options(label_space, n=MULTI_N_OPTIONS):
    usable = [x for x in label_space if x != "normal"]
    return {"n_options": min(n, len(usable)),
            "must_include_all_positives": True,
            "exclude_labels": ["normal"],
            "exclude_rationale": ("the stems say 'select all abnormalities present', so 'normal' "
                                  "is not a coherent selection; the empty answer set already "
                                  "expresses a healthy image"),
            "distractor_draw": "uniform without replacement from CONFIRMED-ABSENT labels",
            "seed": "derived from item_id",
            "empty_answer_valid": True,
            "full_vocabulary_shown": len(usable) <= n}
QUADRANT_MAP = {"superior_left": "superior-left", "superior_right": "superior-right",
                "inferior_left": "inferior-left", "inferior_right": "inferior-right"}
AGE_BANDS = ["10-19", "20-29", "30-39", "40-49", "50-59", "60-69",
             "70-79", "80-89", "90-99"]

SYSTEMIC_DISEASES = OrderedDict([
    ("copd", "chronic obstructive pulmonary disease"),
    ("dementia", "dementia"),
    ("esrd", "end-stage renal disease"),
    ("mi", "myocardial infarction"),
    ("parkinsonism", "parkinsonism"),
    ("stroke", "stroke"),
])

SPEC = []


def add(dataset, content_type, styles, source, tool, slots=None, label_space=None,
        gold_mapping=None, ordered=False, notes=None, **extra):
    SPEC.append(dict(dataset=dataset, content_type=content_type, styles=styles,
                     source=source, tool=tool, slots=slots or {},
                     label_space=label_space, gold_mapping=gold_mapping,
                     ordered=ordered, notes=notes, extra=extra))


def src(rel, label_col, path_col="image_path", id_col="eid", split_file="test.csv"):
    return {"dir": rel, "split_file": split_file, "path_col": path_col,
            "id_col": id_col, "label_col": label_col}


add("modality_detection", "modality_id", ["Bin", "MCQ", "Short"],
    src("task_datasets/modality_detection", "target", id_col="image_id",
        split_file="id_test.csv"),
    tool="modality_detection",
    slots={"modality": "CANDIDATE"},
    label_space=["CFP", "OCT", "SLO", "RNFLT"],
    gold_mapping={"0": "CFP", "1": "OCT", "2": "SLO", "3": "RNFLT"},
    candidate_from="label_space",
    notes="Bin draws {modality} as the candidate under test; gold Yes iff candidate == gold class.")

for mod, tool in [("cfp", "cfp_quality_assessment"), ("oct", "oct_quality_assessment")]:
    add(f"UKB_quality_{mod}", "quality", ["Bin", "Short"],
        src(f"UKB/quality/{mod}", "quality_label", path_col="filepath",
            split_file="id_test.csv"),
        tool=tool,
        label_space=["gradable", "ungradable"],
        gold_mapping={"1": "gradable", "0": "ungradable"},
        bin_gold={"1": "Yes", "0": "No"},
        notes="On-disk quality_label: 1 = good/gradable, 0 = bad/ungradable. Bin stems ask "
              "'is it gradable?' so gold Yes == label 1.")

DX_BINARY = [
    ("CFP_DR", "task_datasets/CFP_DR_classification", "diabetic retinopathy", "CFP",
     "cfp_dr_classification", "no diabetic retinopathy", "diabetic retinopathy"),
    ("CFP_Glaucoma", "task_datasets/CFP_Glaucoma_classification", "glaucoma", "CFP",
     "cfp_glaucoma_classification", "no glaucoma", "glaucoma or suspect"),
    ("OCT_AMD", "task_datasets/OCT_AMD_classification", "age-related macular degeneration",
     "OCT", "oct_amd_classification", "normal", "age-related macular degeneration"),
    ("OCT_DR", "task_datasets/OCT_DR_classification",
     "vision-threatening diabetic retinopathy", "OCT", "oct_dr_classification",
     "no vision-threatening diabetic retinopathy", "vision-threatening diabetic retinopathy"),
    ("OCT_Glaucoma", "task_datasets/OCT_Glaucoma_classification", "glaucoma", "OCT",
     "oct_glaucoma_classification", "no glaucoma", "glaucoma"),
    ("SLO_AMD", "task_datasets/SLO_AMD_classification", "age-related macular degeneration",
     "SLO", "slo_amd_classification", "normal", "age-related macular degeneration"),
    ("SLO_DR", "task_datasets/SLO_DR_classification", "diabetic retinopathy", "SLO",
     "slo_dr_classification", "no diabetic retinopathy", "diabetic retinopathy"),
    ("SLO_Glaucoma", "task_datasets/SLO_Glaucoma_classification", "glaucoma", "SLO",
     "slo_glaucoma_classification", "no glaucoma", "glaucoma"),
    ("RNFLT_Glaucoma", "task_datasets/RNFLT_Glaucoma_classification", "glaucoma", "RNFLT",
     "rnflt_glaucoma_classification", "no glaucoma", "referable glaucoma"),
]
for name, d, disease, mod, tool, neg, pos in DX_BINARY:
    add(name, "diagnosis_binary", ["Bin", "Short"], src(d, "target"), tool=tool,
        slots={"disease": disease, "disease_abbrev": abbrev(disease), "modality": mod},
        label_space=[neg, pos],
        gold_mapping={"0": neg, "1": pos},
        bin_gold={"1": "Yes", "0": "No"},
        short_label_space=["present", "absent"],
        short_gold_from="target (1 -> present, 0 -> absent)",
        dropped_styles={"MCQ": "2-option MCQ == the Bin item reworded."},
        notes="Bin gold = presence of {disease}. Short stems name the target disease; the gold "
              "discriminator is presence/absence, rendered as 'present'/'absent'.")

add("AREDS_amd_binary", "diagnosis_binary", ["Bin", "Short"],
    src("AREDS/amd_binary_classification", "label"),
    tool="cfp_amd_binary_classification",
    slots={"disease": "age-related macular degeneration",
           "disease_abbrev": abbrev("age-related macular degeneration"), "modality": "CFP"},
    label_space=["no age-related macular degeneration", "age-related macular degeneration"],
    gold_mapping={"0": "no age-related macular degeneration",
                  "1": "age-related macular degeneration"},
    bin_gold={"1": "Yes", "0": "No"},
    short_label_space=["present", "absent"],
    short_gold_from="label (1 -> present, 0 -> absent)",
    dropped_styles={"MCQ": "2-option MCQ == the Bin item reworded."},
    notes="On-disk `label`: 0 = AREDS stage 1-3, 1 = stage 4-12 (verified on test.csv). "
          "Longitudinal: ~24 images/patient — generate every visit, cap at filter time.")

add("JSIEC", "diagnosis_multiclass", ["Bin", "MCQ", "Short"],
    src("cfp_multi_disease_datasets/JSIEC_classification", "label",
        id_col="image_id", split_file="id_test.csv"),
    tool="cfp_multi_class_classification_jsiec",
    slots={"disease": "CANDIDATE", "modality": "CFP"},
    label_space=tool_space("cfp_multi_class_classification_jsiec"),
    gold_mapping={t: render(t) for t in TOOL_LABELS["cfp_multi_class_classification_jsiec"]},
    subtype="single_label", candidate_from="label_space",
    exclude_from_candidates=["normal"],
    mcq_options=mcq_options(tool_space("cfp_multi_class_classification_jsiec")),
    notes="39-class single-label. `label` column already holds the tool's token; render by "
          "underscore->space. Bin draws a candidate class; gold Yes iff candidate == label. "
          "`normal` is excluded from Bin CANDIDATES ('Is normal present in this image?' is not "
          "a coherent stem) but stays eligible as an MCQ distractor and as Short gold. "
          "39 classes over 316 test images means MCQ must sample: 1 gold + 4 distractors.")

add("ODIR-5k", "diagnosis_multiclass", ["Bin", "MCQ", "Short"],
    src("cfp_multi_disease_datasets/ODIR-5k_classification", "label",
        id_col="image_id", split_file="id_test.csv"),
    tool="cfp_multi_class_classification_odir5k",
    slots={"disease": "CANDIDATE", "modality": "CFP"},
    label_space=tool_space("cfp_multi_class_classification_odir5k", exclude=("other",)),
    gold_mapping={t: render(t) for t in TOOL_LABELS["cfp_multi_class_classification_odir5k"]
                  if t != "other"},
    subtype="single_label", candidate_from="label_space",
    exclude_classes=["other"],
    exclude_from_candidates=["normal"],
    mcq_options=mcq_options(tool_space("cfp_multi_class_classification_odir5k",
                                       exclude=("other",))),
    notes="8-class single-label. `other` is a catch-all: excluded from the scored vocabulary "
          "AND rows whose gold is `other` are skipped (Stage 0.1 rule). After that exclusion "
          "7 classes remain, so MCQ samples 1 gold + 4 distractors. `normal` is excluded from "
          "Bin CANDIDATES but stays eligible as an MCQ distractor and as Short gold.")

MULTILABEL = [
    ("BRSET", "cfp_multi_disease_datasets/BRSET_classification",
     "cfp_multi_class_classification_brset", "CFP"),
    ("RFMiD", "cfp_multi_disease_datasets/RFMiD_classification",
     "cfp_multi_class_classification_rfmid", "CFP"),
    ("MURED", "cfp_multi_disease_datasets/MURED_classification",
     "cfp_multi_class_classification_mured", "CFP"),
    ("OCTDL", "task_datasets/OCT_multi_disease_classification",
     "oct_multi_disease_classification", "OCT"),
]
for name, d, tool, mod in MULTILABEL:
    add(name, "diagnosis_multiclass", ["Bin", "Multi", "Short"],
        src(d, "PER_LABEL_COLUMNS", id_col="image_id", split_file="id_test.csv"),
        tool=tool,
        slots={"disease": "CANDIDATE", "modality": mod},
        label_space=tool_space(tool),
        gold_mapping={t: render(t) for t in TOOL_LABELS[tool]},
        subtype="multi_label", candidate_from="label_space",
        exclude_from_candidates=["normal"],
        multi_label_space=[x for x in tool_space(tool) if x != "normal"],
        multi_options=multi_options(tool_space(tool),
                                    n=4 if name == "OCTDL" else MULTI_N_OPTIONS),
        notes="Exhaustively annotated: one binary column per tool label, and **0 NaN cells in "
              "all four sources** (verified) — so every non-positive label is CONFIRMED absent "
              "and is a valid distractor. Multi answer = the set of columns == 1; an EMPTY set "
              "is valid and must not be forced non-empty. Options always contain every positive "
              "(a truncated gold set is unanswerable); max positives per image is 3 (BRSET, "
              "MURED), 4 (RFMiD, one image), 1 (OCTDL), so 6 options always leave >=2 absent "
              "distractors. OCTDL is capped at 4 because its entire vocabulary is 4 labels — no "
              "sampling is possible there. `normal` is excluded from Multi options and from Bin "
              "CANDIDATES, but remains valid Short gold.")

ICDR = ["no diabetic retinopathy",
        "mild non-proliferative diabetic retinopathy",
        "moderate non-proliferative diabetic retinopathy",
        "severe non-proliferative diabetic retinopathy",
        "proliferative diabetic retinopathy"]
add("CFP_DR_severity", "severity", ["Bin", "Ord", "Short"],
    src("task_datasets/CFP_DR_severity_grading", "target"),
    tool="cfp_dr_severity_grading",
    slots={"disease": "diabetic retinopathy", "disease_abbrev": abbrev("diabetic retinopathy"),
           "scale": "ICDR scale", "modality": "CFP"},
    label_space=ICDR,
    gold_mapping={str(i): v for i, v in enumerate(ICDR)},
    ordered=True,
    bin_gold={"0": "No", "1": "No", "2": "Yes", "3": "Yes", "4": "Yes"},
    bin_definition="referable = moderate NPDR or worse (ICDR >= 2)",
    notes="Shares its image pool with CFP_DR diagnosis_binary — same image_id on purpose "
          "(granularity-consistency axis). Bin is a SEPARATE record with its own explicit "
          "mapping, not derived from the ordinal at generation time.")

AMD12_RENDER = {
    "stage_1_lowest_non_advanced": "stage 1 (lowest non-advanced)",
    "stage_9_highest_non_advanced": "stage 9 (highest non-advanced)",
    "stage_10_central_GA": "stage 10 (central geographic atrophy)",
    "stage_11_neovascular": "stage 11 (neovascular)",
    "stage_12_neovascular_and_CGA": "stage 12 (neovascular and central geographic atrophy)",
}
AMD12 = [AMD12_RENDER.get(t, t.replace("_", " "))
         for t in TOOL_LABELS["cfp_amd_severity_grading"]]
add("AREDS_amd_severity_12class", "severity", ["Bin", "Ord", "Short"],
    src("AREDS/amd_severity_12class", "label"),
    tool="cfp_amd_severity_grading",
    slots={"disease": "age-related macular degeneration",
           "disease_abbrev": abbrev("age-related macular degeneration"),
           "scale": "12-step AMD severity scale", "modality": "CFP"},
    label_space=AMD12,
    gold_mapping={str(i): AMD12[i] for i in range(12)},
    ordered=True,
    bin_gold={**{str(i): "No" for i in range(9)}, **{str(i): "Yes" for i in range(9, 12)}},
    bin_definition="advanced AMD = AREDS stage 10-12 (central GA / neovascular), on-disk label 9-11",
    notes="On-disk `label` = AREDS `stage` - 1 (verified: label 0..11 <-> stage 1..12).")

AMD4 = ["normal", "early age-related macular degeneration",
        "intermediate age-related macular degeneration",
        "late age-related macular degeneration"]
for name, d, tool, mod in [
        ("OCT_AMD_severity", "task_datasets/OCT_AMD_severity_grading",
         "oct_amd_severity_grading", "OCT"),
        ("SLO_AMD_severity", "task_datasets/SLO_AMD_severity_grading",
         "slo_amd_severity_grading", "SLO")]:
    add(name, "severity", ["Bin", "Ord", "Short"], src(d, "target"), tool=tool,
        slots={"disease": "age-related macular degeneration",
               "disease_abbrev": abbrev("age-related macular degeneration"),
               "scale": "4-level AMD severity scale", "modality": mod},
        label_space=AMD4,
        gold_mapping={str(i): v for i, v in enumerate(AMD4)},
        ordered=True,
        bin_gold={"0": "No", "1": "No", "2": "Yes", "3": "Yes"},
        bin_definition="referable = intermediate AMD or worse (grade >= 2)",
        notes="Shares its image pool with the matching AMD diagnosis_binary cell.")

VCDR_BANDS = ["less than 0.5", "0.5 to 0.7", "greater than 0.7"]
CUPDISC = [("chaksu", "chaksu", "CFP", "cfp_cup_disc_segmentation"),
           ("g1020", "g1020", "CFP", "cfp_cup_disc_segmentation"),
           ("origa", "origa", "CFP", "cfp_cup_disc_segmentation"),
           ("FairDomain_SLO", "fairdomain_slo", "SLO", "slo_od_oc_segmentation")]
for name, gold_csv, mod, tool in CUPDISC:
    add(name, "anat_quant_cupdisc", ["Bin", "Ord", "Short"],
        {"dir": f"evaluation/qa/ID/anat_gold/{gold_csv}.csv", "split_file": None,
         "path_col": "image_path", "id_col": "image_id",
         "label_col": "vertical_cdr|cup_offset_direction"},
        tool=tool,
        slots={"structure": "vertical cup-to-disc ratio",
               "structure_abbrev": abbrev("vertical cup-to-disc ratio"), "modality": mod,
               "threshold": "0.7", "band_set": " / ".join(VCDR_BANDS)},
        label_space=VCDR_BANDS,
        gold_mapping="BAND_FROM_VCDR",
        ordered=True,
        band_cutpoints={"less than 0.5": "vcdr < 0.5", "0.5 to 0.7": "0.5 <= vcdr <= 0.7",
                        "greater than 0.7": "vcdr > 0.7"},
        bin_definition="vertical cup-to-disc ratio > 0.7",
        short_gold_from="vertical_cdr (2 dp)",
        dropped_styles={"MCQ (cup-offset direction)":
                        "92.9% of GT discs are 'central' (4448/4786 pooled); median offset is "
                        "3.4% of the disc radius; 7.0% exceed the 0.10 threshold. Tool "
                        "cup-boundary DSC 0.64-0.77."},
        provenance="derived",
        require_sanity=["disc_found", "cup_found"],
        notes="Gold scalars derived by build_anat_gold.py, which runs the SAME seg/derive.py "
              "estimators the tool uses, over the corpus GROUND-TRUTH masks. Rows failing "
              "disc_found/cup_found are skipped. FairDomain_SLO is restricted to its test "
              "split (the SLO od_oc tool was fine-tuned on that corpus' train split); the "
              "CFP corpora are zero-shot RetSAM so the whole corpus is eligible.")

for name, gold_csv in [("hei_med", "hei_med"), ("e_ophtha_EX", "e_ophtha_ex")]:
    add(name, "anat_quant_lesion", ["Bin", "Multi", "Short"],
        {"dir": f"evaluation/qa/ID/anat_gold/{gold_csv}.csv", "split_file": None,
         "path_col": "image_path", "id_col": "image_id",
         "label_col": "exudate_present|exudate_regions_involved"},
        tool="cfp_dr_lesion_segmentation",
        slots={"lesion": "exudates", "modality": "CFP",
               "region_set": ", ".join(QUADRANTS)},
        label_space=["present", "absent"],
        gold_mapping={"True": "present", "False": "absent"},
        bin_gold_from="exudate_present",
        multi_label_space=QUADRANTS,
        multi_gold_from="exudate_regions_involved",
        multi_balance=("101 exudate-positive images pooled; per-quadrant positive rate 62-67%; "
                       "14 of 15 possible non-empty region sets observed; most common single "
                       "answer ('all four') is 24%."),
        dropped_styles={
            "MCQ (single region)":
                "requires exactly one involved region, which holds for only 14 of 101 "
                "exudate-positive images (2 hei_med + 12 e_ophtha). Multi covers the "
                "same question without discarding 86% of the pool.",
            "Ord (count band)":
                "The middle band is nearly empty — pooled none 115 / few 11 / many 90. "
                "`exudate_count_band` remains in the gold CSV but is not scored."},
        short_gold_from="exudate_present + exudate_regions_involved",
        provenance="derived",
        notes="Only exudates are annotated in these corpora. hemorrhage / cotton_wool_spot / "
              "drusen are unlabelled, not confirmed-absent, and are never emitted as gold or as "
              "'absent' Multi options. Regions are image-relative quadrants, not "
              "nasal/temporal; laterality is unknown.")


SEX = ["female", "male"]
RACE3 = ["Asian", "Black", "White"]
ETHN2 = ["White", "non-White"]

for mod, tool in [("cfp", "cfp_sex_classification"), ("oct", "oct_sex_classification")]:
    add(f"UKB_sex_{mod}", "demographic", ["Bin", "MCQ", "Short"],
        src(f"UKB/sex/{mod}", "sex", path_col="filepath", split_file="id_test.csv"),
        tool=tool, slots={"attribute": "sex", "modality": mod.upper(), "candidate": "CANDIDATE"},
        label_space=SEX, gold_mapping={"0": "female", "1": "male"},
        candidate_from="label_space",
        notes="UKB raw sex: 0 = female, 1 = male. Gold is patient-level: both eyes of a "
              "patient give the same answer, deduped by the filter on patient_id.")

for mod, tool in [("cfp", "cfp_ethnicity_classification"), ("oct", "oct_ethnicity_classification")]:
    add(f"UKB_ethnicity_{mod}", "demographic", ["Bin", "MCQ", "Short"],
        src(f"UKB/ethnicity/{mod}", "ethnicity", path_col="filepath", split_file="id_test.csv"),
        tool=tool, slots={"attribute": "ethnicity", "modality": mod.upper(),
                          "candidate": "CANDIDATE"},
        label_space=ETHN2,
        gold_mapping={"1": "White", "2": "non-White", "3": "non-White", "4": "non-White",
                      "5": "non-White", "6": "non-White"},
        candidate_from="label_space",
        notes="Binary White vs non-White; the 6-class task is dropped. On-disk UKB codes are "
              "1..6 = white/mixed/asian/black/chinese/other.")

for mod, tool in [("cfp", "cfp_age_regression"), ("oct", "oct_age_regression")]:
    add(f"UKB_age_{mod}", "demographic", ["Ord", "MCQ", "Short"],
        src(f"UKB/age/{mod}", "age", path_col="filepath", split_file="id_test.csv"),
        tool=tool, slots={"attribute": "age", "modality": mod.upper()},
        label_space=AGE_BANDS, gold_mapping="DECADE_BAND_FROM_AGE", ordered=True,
        short_gold_from="age (years, 0 dp)",
        notes="Regression target -> decade bands for Ord/MCQ. Short gold is the raw age in "
              "years.")

FAIRDOMAIN = [("SLO_sex", "task_datasets/SLO_sex_classification", "slo_sex_classification",
               "SLO", "sex", SEX, {"0": "female", "1": "male"}),
              ("SLO_race", "task_datasets/SLO_race_classification", "slo_race_classification",
               "SLO", "race", RACE3, {"0": "Asian", "1": "Black", "2": "White"}),
              ("RNFLT_sex", "task_datasets/RNFLT_sex_classification", "rnflt_sex_classification",
               "RNFLT", "sex", SEX, {"0": "female", "1": "male"}),
              ("RNFLT_race", "task_datasets/RNFLT_race_classification",
               "rnflt_race_classification", "RNFLT", "race", RACE3,
               {"0": "Asian", "1": "Black", "2": "White"})]
for name, d, tool, mod, attr, space, gmap in FAIRDOMAIN:
    styles = ["Bin", "MCQ", "Short"] if attr == "sex" else ["MCQ", "Short"]
    add(name, "demographic", styles, src(d, "target"), tool=tool,
        slots={"attribute": attr, "modality": mod, "candidate": "CANDIDATE"},
        label_space=space, gold_mapping=gmap, candidate_from="label_space",
        patient_id="UNAVAILABLE",
        notes="Build-script maps confirmed (GENDER_MAP female:0/male:1, "
              "RACE_MAP asian:0/black:1/white:2). No patient identifier exists in this "
              "corpus — patient_id is UNAVAILABLE; the independent unit is the eye. "
              "Race is 3-way, so no Bin style (a Yes/No over 3 classes would be unbalanced).")

for name, d, tool, mod in [("SLO_age", "task_datasets/SLO_age_regression",
                            "slo_age_regression", "SLO"),
                           ("RNFLT_age", "task_datasets/RNFLT_age_regression",
                            "rnflt_age_regression", "RNFLT")]:
    add(name, "demographic", ["Ord", "MCQ", "Short"], src(d, "target"), tool=tool,
        slots={"attribute": "age", "modality": mod},
        label_space=AGE_BANDS, gold_mapping="DECADE_BAND_FROM_AGE", ordered=True,
        short_gold_from="age (years, 0 dp)", patient_id="UNAVAILABLE",
        notes="Regression target -> decade bands. patient_id UNAVAILABLE; unit = eye.")

PROGRESSION_HORIZONS = {
    2: (782, 1407, 12124, 429, 3.5),
    4: (718, 1286, 9406, 770, 8.2),
    6: (635, 1125, 6652, 1017, 15.3),
    8: (563, 964, 3975, 1187, 29.9),
}
RISK_BANDS = ["less than 5%", "5% to 25%", "25% to 50%", "more than 50%"]
BAND_HORIZONS = [4, 6, 8]
PROGRESSION_NOTE = (
    "Outcome gold is the Cox tool's own test split — datasets/AREDS/amd_progression_cox/"
    "test.csv, columns `event` and `delta` (6-month units).\n"
    "Landmark: usable_H = (event==1 and delta<=H) or (delta>=H); label_H = event==1 and "
    "delta<=H.\n"
    "The 2/4/6/8-year grid measures accuracy as a function of horizon. It stops at 8 years "
    "because beyond it the cohort collapses and prevalence passes 50%.\n"
    "TWO GOLDS, TWO QUESTIONS. `label` (Bin/Short) is an outcome: did this eye convert by H. "
    "`risk_band` (MCQ) is a risk: P(progress by H | baseline severity stage), banded on "
    "absolute probability, and is a function of STAGE alone: two stage-7 eyes share a band "
    "whether or not either converted. The stage->rate map is estimated on TRAIN (39,215 rows, "
    "zero test overlap) and applied to test eyes. All 12 band x horizon cells have an observed "
    "test rate inside their own interval.\n"
    "An eye usable at 8 years is usable at all shorter ones. Horizons are a paired design: "
    "964 of 1,407 eyes appear at all four. Downstream CIs must not treat the horizon sets as "
    "independent samples."
)

for _yr, (_pt, _ey, _rw, _pos, _rate) in PROGRESSION_HORIZONS.items():
    _bands = RISK_BANDS if _yr in BAND_HORIZONS else None
    _styles = ["Bin", "Short"] + (["MCQ"] if _bands else [])
    add(f"AREDS_progression_{_yr}yr", "progression", _styles,
        {"dir": "evaluation/qa/ID/progression_gold/areds_cox_landmark.csv",
         "split_file": None, "path_col": "image_path", "id_col": "image_id",
         "label_col": "label", "row_filter": f"horizon_years == {_yr}"},
        tool="cfp_amd_progression_cox",
        slots={"disease": "late AMD", "modality": "CFP", "horizon": f"{_yr} years",
               "band_set": " / ".join(_bands) if _bands else ""},
        label_space=["will progress", "will not progress"],
        gold_mapping={"1": "will progress", "0": "will not progress"},
        bin_gold={"1": "Yes", "0": "No"},
        ordered=False,
        mcq_label_space=_bands,
        mcq_gold_from="risk_band (stage-derived absolute probability, map fitted on TRAIN)",
        short_gold_from="label",
        cohort={"patients": _pt, "eyes": _ey, "rows": _rw, "positive": _pos,
                "positive_rate_pct": _rate},
        answer_path=("Tool emits a relative log-hazard. Bin/Short resolve against the tool's "
                     "own per-horizon decision threshold (tuned on val by Youden's J, whose "
                     "optimum is prevalence-independent, so it stays valid whatever class "
                     "balance the benchmark uses). MCQ resolves by looking the calibrated "
                     "absolute probability up in the band intervals — no cohort-level pass and "
                     "no prior shift is required for any style."),
        unit="eye-visit (pid, eye, img_time)",
        patients_disjoint_across_horizons=False,
        notes=PROGRESSION_NOTE + (
            f"\nThis horizon: {_pt} patients / {_ey} eyes / {_rw} rows, {_pos} positive "
            f"({_rate}%). "
            + (f"MCQ bands available: {', '.join(_bands)}."
               if _bands else
               "No MCQ at this horizon: no stage reaches a 50% progression rate by 2 years.")))

for mod, tool in [("cfp", "cfp_systemic_disease_prognosis_singlebinary"),
                  ("oct", "oct_systemic_disease_prognosis_singlebinary")]:
    for col, display in SYSTEMIC_DISEASES.items():
        add(f"UKB_systemic_{mod}_{col}", "systemic", ["Bin", "Short"],
            src(f"UKB/systemic_disease_prognosis/{mod}", col, path_col="filepath",
                split_file="id_test.csv"),
            tool=tool,
            slots={"disease": display, "disease_abbrev": abbrev(display),
                   "modality": mod.upper()},
            label_space=["elevated risk", "not at elevated risk"],
            gold_mapping={"1": "elevated risk", "0": "not at elevated risk"},
            bin_gold={"1": "Yes", "0": "No"},
            notes="One item per disease per image — six separate records, never one combined. "
                  "NaN cells are unlabelled and must be skipped, not read as 0.")
    add(f"UKB_systemic_{mod}_cross", "systemic", ["MCQ", "Multi"],
        src(f"UKB/systemic_disease_prognosis/{mod}", "|".join(SYSTEMIC_DISEASES),
            path_col="filepath", split_file="id_test.csv"),
        tool=tool,
        slots={"modality": mod.upper()},
        label_space=list(SYSTEMIC_DISEASES.values()),
        gold_mapping={c: d for c, d in SYSTEMIC_DISEASES.items()},
        notes="Cross-disease rows. MCQ requires exactly one positive disease (skip otherwise); "
              "Multi takes the full positive set and an empty set is valid.")


def expand() -> OrderedDict:
    out = OrderedDict()
    for blk in SPEC:
        for style in blk["styles"]:
            key = f"{blk['dataset']}::{blk['content_type']}::{style}"
            entry = OrderedDict()
            entry["dataset"] = blk["dataset"]
            entry["content_type"] = blk["content_type"]
            entry["style"] = style
            entry["tool"] = blk["tool"]
            entry["source"] = blk["source"]
            entry["slots"] = blk["slots"]
            entry["label_space"] = blk["label_space"]
            entry["gold_mapping"] = blk["gold_mapping"]
            style_space = blk["extra"].get(f"{style.lower()}_label_space") or blk["label_space"]
            av = variants_for(style_space)
            if av:
                entry["answer_variants"] = av
            if blk["ordered"]:
                entry["ordered"] = True
            for k, v in blk["extra"].items():
                if k.startswith("mcq_") and style != "MCQ":
                    continue
                if k.startswith("multi_") and style != "Multi":
                    continue
                if k.startswith("short_") and style != "Short":
                    continue
                if k.startswith("ord_") and style != "Ord":
                    continue
                if k in ("bin_gold", "bin_definition", "bin_gold_from") and style != "Bin":
                    continue
                if k in ("band_cutpoints",) and style not in ("Ord", "Bin"):
                    continue
                entry[k] = v
            if blk["notes"]:
                entry["notes"] = blk["notes"]
            assert key not in out, f"duplicate key {key}"
            out[key] = entry
    return out


def report(mapping) -> str:
    lines = ["# slot_fill_map — Stage 0.1 build report", "",
             f"- entries: **{len(mapping)}**",
             f"- datasets: **{len({e['dataset'] for e in mapping.values()})}**", ""]
    lines += ["## Cells per content type", "",
              "| content_type | entries | datasets | styles |", "|---|--:|--:|---|"]
    by_ct = {}
    for e in mapping.values():
        by_ct.setdefault(e["content_type"], []).append(e)
    for ct, es in by_ct.items():
        styles = sorted({e["style"] for e in es})
        lines.append(f"| {ct} | {len(es)} | {len({e['dataset'] for e in es})} | "
                     f"{' · '.join(styles)} |")

    pend = [k for k, e in mapping.items() if PENDING in json.dumps(e)]
    lines += ["", "## Unresolved (PENDING — must be computed before generation)", ""]
    lines += [f"- `{k}`" for k in pend] or ["- none"]

    missing = [k for k, e in mapping.items()
               if not (HERE.parent.parent / e["source"]["dir"]).exists()
               and not (DATASETS / e["source"]["dir"]).exists()]
    lines += ["", "## Source dirs not found on disk", ""]
    lines += [f"- `{k}` -> `{mapping[k]['source']['dir']}`" for k in missing] or ["- none"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    mapping = expand()
    (HERE / "ID" / "slot_fill_map.json").write_text(json.dumps(mapping, indent=2) + "\n")
    (HERE / "ID" / "slot_fill_map_report.md").write_text(report(mapping))
    print(f"wrote slot_fill_map.json ({len(mapping)} entries) + slot_fill_map_report.md")
