from __future__ import annotations

import json

import build_slot_fill_map as B

B.SPEC.clear()
add, src, abbrev = B.add, B.src, B.abbrev
ICDR, AGE_BANDS = B.ICDR, B.AGE_BANDS

OODG = "evaluation/qa/OOD/ood_gold"
MCQ_MOD = B.mcq_options(["CFP", "OCT", "SLO", "RNFLT"])


def ood(corpus: str) -> str:
    return f"OOD_datasets/{corpus}/samples.csv"


def s(rel, label_col, path_col="image_path", id_col="image_id", row_filter=None):
    src_d = src(rel, label_col, path_col=path_col, id_col=id_col, split_file=None)
    if row_filter:
        src_d["row_filter"] = row_filter
    return src_d


add("OOD", "modality_id", ["Bin", "MCQ", "Short"],
    s(f"{OODG}/modality.csv", "target"),
    tool="modality_detection",
    slots={"modality": "CANDIDATE"},
    label_space=["CFP", "OCT", "SLO", "RNFLT"],
    gold_mapping={"CFP": "CFP", "OCT": "OCT", "SLO": "SLO", "RNFLT": "RNFLT"},
    candidate_from="label_space",
    mcq_options=MCQ_MOD,
    notes="APTOS2019 + ACRIMA (CFP) and OCTID + OCT_glaucoma_detection (OCT). Only 2 of the "
          "tool's 4 classes have an OOD source. Gold is the corpus-level modality "
          "(no per-image column exists); derived by build_ood_gold.py.")


STR_Q = ({"gradable": "gradable", "ungradable": "ungradable"},
         {"gradable": "Yes", "ungradable": "No"})
NUM_Q = ({"1": "gradable", "0": "ungradable"}, {"1": "Yes", "0": "No"})
QUALITY = [
    ("DRIMDB", "DRIMDB", "quality_binary", None, STR_Q,
     "Good/Bad only; the 22 Outlier images carry quality_binary='UNKNOWN' and are skipped. "
     "95.8% of images have a burned-in green timestamp."),
    ("HRF", "High-Resolution_Fundus_Quality_Assessment", "quality_binary", None, STR_Q,
     "18 good/bad pairs of the same eye (pair_id); effective n is 18, not 36."),
    ("DeepDRiD", "DeepDRiD", "overall_quality", "subset == regular", NUM_Q,
     "regular_fundus only; ultra-widefield (overall_quality blank) excluded."),
]
for ds, corpus, lc, rf, (gm, bg), note in QUALITY:
    add(ds, "quality", ["Bin", "Short"], s(ood(corpus), lc, row_filter=rf),
        tool="cfp_quality_assessment",
        label_space=["gradable", "ungradable"], gold_mapping=gm, bin_gold=bg,
        notes=note)


DROP_MCQ = {"MCQ": "2-option MCQ == the Bin item reworded."}
GLAUCOMA = [
    ("ACRIMA", "ACRIMA", "glaucoma_binary", "glaucoma", None,
     "ACRIMA binary glaucoma (56.2% positive)."),
    ("HYGD", "Hillel_Yaffe_Glaucoma_Dataset_HYGD", "glaucoma_binary", "glaucoma", None,
     "HYGD authors' Labels.csv (GON+/-); inverted skew (73.4% positive)."),
    ("PAPILA", "Papila", "glaucoma_binary", "glaucoma", None,
     "healthy 333 / glaucoma 87; the 68 suspects carry an empty glaucoma_binary and are "
     "skipped."),
    ("RIM_ONE_r2", "RIM-ONE-r2", "glaucoma_binary", "glaucoma or suspect", None,
     "The positive class is 'glaucoma or suspect'; the two are not separable on disk."),
    ("RIM_ONE_r3", "RIM-ONE-r3", "glaucoma_binary_strict", "glaucoma", None,
     "healthy 85 / glaucoma 39; glaucoma_binary_strict leaves the 35 suspects empty and they "
     "are skipped. Images are side-by-side stereo pairs."),
    ("Drishti_GS", "Drishti-GS", "glaucoma_binary", "glaucoma", None,
     "Drishti-GS authors' decision N/G (70 glaucoma / 31 normal)."),
    ("BEH", "BEH", "glaucoma_binary", "glaucoma", "cross_class_label_conflict == 0",
     "28 rows are the same image filed under both labels, excluded via "
     "cross_class_label_conflict==0. No masks shipped."),
]
for ds, corpus, lc, pos, rf, note in GLAUCOMA:
    add(ds, "diagnosis_binary", ["Bin", "Short"], s(ood(corpus), lc, row_filter=rf),
        tool="cfp_glaucoma_classification",
        slots={"disease": "glaucoma", "disease_abbrev": abbrev("glaucoma"), "modality": "CFP"},
        label_space=["no glaucoma", pos],
        gold_mapping={"0": "no glaucoma", "1": pos},
        bin_gold={"1": "Yes", "0": "No"},
        short_label_space=["present", "absent"],
        short_gold_from=f"{lc} (1 -> present, 0 -> absent)",
        dropped_styles=DROP_MCQ,
        notes=note)

add("OCT_glaucoma_detection", "diagnosis_binary", ["Bin", "Short"],
    s(ood("OCT_glaucoma_detection"), "glaucoma"),
    tool="oct_glaucoma_classification",
    slots={"disease": "glaucoma", "disease_abbrev": abbrev("glaucoma"), "modality": "OCT"},
    label_space=["no glaucoma", "glaucoma"],
    gold_mapping={"0": "no glaucoma", "1": "glaucoma"},
    bin_gold={"1": "Yes", "0": "No"},
    short_label_space=["present", "absent"],
    short_gold_from="glaucoma (1 -> present, 0 -> absent)",
    dropped_styles=DROP_MCQ,
    notes="Mid B-scan (index 32/64) of a 3-D volume; ONH-centred and 8x-decimated relative to "
          "the FairVision B-scans oct_glaucoma_classification was trained on.")


add("DR_OOD", "diagnosis_binary", ["Bin", "Short"], s(f"{OODG}/dr_binary.csv", "target"),
    tool="cfp_dr_classification",
    slots={"disease": "diabetic retinopathy",
           "disease_abbrev": abbrev("diabetic retinopathy"), "modality": "CFP"},
    label_space=["no diabetic retinopathy", "diabetic retinopathy"],
    gold_mapping={"0": "no diabetic retinopathy", "1": "diabetic retinopathy"},
    bin_gold={"1": "Yes", "0": "No"},
    short_label_space=["present", "absent"],
    short_gold_from="target (1 -> present, 0 -> absent)",
    dropped_styles=DROP_MCQ,
    notes="Any-DR (ICDR>=1) over APTOS2019 + DeepDRiD(regular) + SUSTech-SYSU; gold derived from "
          "each corpus's ICDR grade by build_ood_gold.py. SUSTech grade-5 and DeepDRiD UWF are "
          "excluded at derivation. APTOS is AutoMorph-preprocessed 256x256.")

add("OCT_AMD_OOD", "diagnosis_binary", ["Bin", "Short"], s(f"{OODG}/oct_amd.csv", "target"),
    tool="oct_amd_classification",
    slots={"disease": "age-related macular degeneration",
           "disease_abbrev": abbrev("age-related macular degeneration"), "modality": "OCT"},
    label_space=["normal", "age-related macular degeneration"],
    gold_mapping={"0": "normal", "1": "age-related macular degeneration"},
    bin_gold={"1": "Yes", "0": "No"},
    short_label_space=["present", "absent"],
    short_gold_from="target (1 -> present, 0 -> absent)",
    dropped_styles=DROP_MCQ,
    notes="OCTID AMD-vs-Normal + OCTDL AMD-vs-normal, scored by oct_amd_classification "
          "(FairVision-trained; it did not see either corpus). OCTDL DME/ERM/RAO/RVO/VID "
          "excluded at derivation.")

add("OCT_DR_OOD", "diagnosis_binary", ["Bin", "Short"], s(f"{OODG}/oct_dr.csv", "target"),
    tool="oct_dr_classification",
    slots={"disease": "diabetic retinopathy",
           "disease_abbrev": abbrev("diabetic retinopathy"), "modality": "OCT"},
    label_space=["no diabetic retinopathy", "diabetic retinopathy"],
    gold_mapping={"0": "no diabetic retinopathy", "1": "diabetic retinopathy"},
    bin_gold={"1": "Yes", "0": "No"},
    short_label_space=["present", "absent"],
    short_gold_from="target (1 -> present, 0 -> absent)",
    dropped_styles=DROP_MCQ,
    notes="OCTID DR(107) vs Normal(206), scored by oct_dr_classification.")


SEVERITY = [
    ("APTOS", "APTOS2019", "dr_grade", None),
    ("DeepDRiD", "DeepDRiD", "dr_level", "subset == regular"),
    ("SUSTech", "SUSTech-SYSU", "DR_grade(International_Clinical_DR_Severity_Scale)", None),
]
for ds, corpus, lc, rf in SEVERITY:
    add(f"DR_{ds}", "severity", ["Bin", "Ord", "Short"], s(ood(corpus), lc, row_filter=rf),
        tool="cfp_dr_severity_grading",
        slots={"disease": "diabetic retinopathy",
               "disease_abbrev": abbrev("diabetic retinopathy"),
               "scale": "ICDR scale", "modality": "CFP"},
        label_space=ICDR,
        gold_mapping={str(i): v for i, v in enumerate(ICDR)},
        ordered=True,
        bin_gold={"0": "No", "1": "No", "2": "Yes", "3": "Yes", "4": "Yes"},
        bin_definition="referable = moderate NPDR or worse (ICDR >= 2)",
        notes="Shares its image pool with the DR_OOD diagnosis_binary cell "
              "(granularity-consistency). DeepDRiD UWF excluded; SUSTech/DeepDRiD grade-5 skipped.")


add("AI_READI_age", "demographic", ["Ord", "MCQ", "Short"],
    s("AI-READI/AI-READI_data.csv", "age", path_col="oct_array_path", id_col="pair_id"),
    tool="oct_age_regression",
    slots={"attribute": "age", "modality": "OCT"},
    label_space=AGE_BANDS, gold_mapping="DECADE_BAND_FROM_AGE", ordered=True,
    short_gold_from="age (years, 0 dp)",
    notes="AI-READI v3.0.0, age only (sex/race absent from the public release). Ages 40-94 -> "
          "decade bands. Images are Maestro2 OCT .npy volumes (oct_array_path).")


if __name__ == "__main__":
    mapping = B.expand()
    out = B.HERE / "OOD"
    out.mkdir(parents=True, exist_ok=True)
    (out / "slot_fill_map.json").write_text(json.dumps(mapping, indent=2) + "\n")
    (out / "slot_fill_map_report.md").write_text(B.report(mapping))
    print(f"wrote OOD/slot_fill_map.json ({len(mapping)} entries) + slot_fill_map_report.md")
