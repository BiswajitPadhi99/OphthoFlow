from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from indexing import config as C

GOLD = [
    ("What is glaucoma?", ["nei:glaucoma", "eyewiki:primary-open-angle-glaucoma"], ["overview"], None, "entity_lookup"),
    ("Tell me about cataracts", ["nei:cataracts", "eyewiki:cataract"], ["overview"], None, "entity_lookup"),
    ("What is diabetic retinopathy", ["nei:diabetic-retinopathy", "eyewiki:diabetic-retinopathy"], ["overview"], None, "entity_lookup"),
    ("age-related macular degeneration overview", ["nei:age-related-macular-degeneration", "eyewiki:age-related-macular-degeneration"], ["overview"], None, "entity_lookup"),
    ("what is uveitis", ["nei:uveitis", "eyewiki:acute-anterior-uveitis"], ["overview"], None, "entity_lookup"),
    ("retinoblastoma", ["nei:retinoblastoma", "eyewiki:retinoblastoma"], None, None, "entity_lookup"),
    ("acanthamoeba keratitis", ["eyewiki:acanthamoeba-keratitis"], None, "clinician", "entity_lookup"),

    ("treatment options for glaucoma", ["nei:glaucoma", "eyewiki:primary-open-angle-glaucoma"], ["treatment"], None, "field_lookup"),
    ("what causes cataracts", ["nei:cataracts", "eyewiki:cataract"], ["causes"], None, "field_lookup"),
    ("symptoms of retinal detachment", ["nei:retinal-detachment"], ["symptoms", "red_flags"], None, "field_lookup"),
    ("how is diabetic retinopathy diagnosed", ["nei:diabetic-retinopathy", "eyewiki:diabetic-retinopathy", "eyewiki:diabetic-retinopathy-screening"], ["diagnosis"], None, "field_lookup"),
    ("prognosis of central retinal vein occlusion", ["eyewiki:central-retinal-vein-occlusion", "nei:central-retinal-vein-occlusion-crvo"], ["prognosis"], None, "field_lookup"),
    ("risk factors for primary open angle glaucoma", ["eyewiki:primary-open-angle-glaucoma", "nei:glaucoma"], ["risk"], None, "field_lookup"),
    ("differential diagnosis of acanthamoeba keratitis", ["eyewiki:acanthamoeba-keratitis"], ["differential"], "clinician", "field_lookup"),
    ("complications of cataract surgery", ["eyewiki:cataract", "nei:cataracts"], ["complications", "treatment"], None, "field_lookup"),

    ("CRVO", ["nei:central-retinal-vein-occlusion-crvo", "eyewiki:central-retinal-vein-occlusion", "eyewiki:retinal-vein-occlusion"], None, None, "abbreviation"),
    ("AMD treatment", ["nei:age-related-macular-degeneration", "eyewiki:age-related-macular-degeneration"], ["treatment"], None, "abbreviation"),
    ("anti-VEGF therapy", ["eyewiki:age-related-macular-degeneration", "nei:age-related-macular-degeneration", "eyewiki:diabetic-retinopathy"], ["treatment"], None, "exact_token"),
    ("IIH", ["nei:idiopathic-intracranial-hypertension"], None, None, "abbreviation"),
    ("ROP screening", ["nei:retinopathy-prematurity"], None, None, "abbreviation"),
    ("RP retinitis pigmentosa", ["nei:retinitis-pigmentosa"], None, None, "abbreviation"),
    ("GATT gonioscopy assisted transluminal trabeculotomy", ["eyewiki:ab-interno-trabeculectomy-and-trabeculotomy"], ["treatment"], "clinician", "exact_token"),
    ("VHL von Hippel-Lindau", ["eyewiki:von-hippel-lindau-syndrome", "eyewiki:retinal-capillary-hemangioblastoma-and-von-hippel-lindau-disease"], None, "clinician", "exact_token"),
    ("OCT angiography", ["eyewiki:retinal-vascularization-and-oct-angiography-interpretation"], None, "clinician", "exact_token"),

    ("when should I go to the emergency room for sudden flashes and floaters", ["nei:floaters", "nei:retinal-detachment", "nei:vitreous-detachment"], ["red_flags"], "patient", "cross_section"),
    ("can glaucoma be prevented", ["nei:glaucoma", "eyewiki:primary-open-angle-glaucoma"], ["prevention", "treatment"], None, "cross_section"),
    ("will I go blind from glaucoma", ["nei:glaucoma", "eyewiki:primary-open-angle-glaucoma"], ["prognosis", "overview"], None, "cross_section"),
    ("eye drops to lower eye pressure", ["nei:glaucoma", "eyewiki:primary-open-angle-glaucoma"], ["treatment"], None, "cross_section"),
    ("foods and vitamins for macular degeneration", ["nei:age-related-macular-degeneration"], ["treatment"], "patient", "cross_section"),

    ("plain-language explanation of glaucoma for a patient", ["nei:glaucoma"], ["overview"], "patient", "cross_register"),
    ("clinical management of primary open-angle glaucoma", ["eyewiki:primary-open-angle-glaucoma"], ["treatment"], "clinician", "cross_register"),
    ("what is diabetic retinopathy in simple terms", ["nei:diabetic-retinopathy"], ["overview"], "patient", "cross_register"),
    ("pathophysiology of diabetic retinopathy", ["eyewiki:diabetic-retinopathy", "eyewiki:diabetic-retinopathy-pathophysiology"], ["pathophysiology"], "clinician", "cross_register"),
    ("patient information about cataract surgery", ["nei:cataracts"], ["treatment"], "patient", "cross_register"),
    ("phacoemulsification surgical technique", ["eyewiki:cataract"], ["treatment"], "clinician", "cross_register"),
    ("dry eye home remedies", ["nei:dry-eye"], ["treatment"], "patient", "cross_register"),
    ("meibomian gland dysfunction evaluation", ["eyewiki:dry-eye-syndrome", "eyewiki:diagnostic-testing-for-dry-eye"], ["diagnosis", "findings"], "clinician", "cross_register"),

    ("macular hole vs macular pucker", ["nei:macular-hole", "nei:macular-pucker"], None, None, "ambiguous"),
    ("difference between farsightedness and nearsightedness", ["nei:farsightedness-hyperopia", "nei:nearsightedness-myopia", "nei:refractive-errors"], None, None, "ambiguous"),
    ("branch vs central retinal vein occlusion", ["eyewiki:branch-retinal-vein-occlusion", "eyewiki:central-retinal-vein-occlusion"], None, None, "ambiguous"),
    ("types of glaucoma", ["nei:glaucoma", "eyewiki:primary-open-angle-glaucoma", "eyewiki:angle-recession-glaucoma"], ["types"], None, "ambiguous"),
    ("lazy eye in children", ["nei:amblyopia-lazy-eye"], None, "patient", "ambiguous"),
    ("pink eye", ["nei:pink-eye"], None, "patient", "ambiguous"),

    ("sudden painless loss of vision in one eye", ["eyewiki:central-retinal-vein-occlusion", "nei:central-retinal-vein-occlusion-crvo", "eyewiki:retinal-artery-occlusion"], None, None, "open_fuzzy"),
    ("gradual loss of central vision in elderly", ["nei:age-related-macular-degeneration", "eyewiki:age-related-macular-degeneration"], None, None, "open_fuzzy"),
    ("white pupil in a child", ["nei:retinoblastoma", "eyewiki:retinoblastoma"], None, None, "open_fuzzy"),
    ("ring-shaped corneal infiltrate in contact lens wearer", ["eyewiki:acanthamoeba-keratitis"], None, "clinician", "open_fuzzy"),
    ("dry gritty eyes that water", ["nei:dry-eye", "eyewiki:dry-eye-syndrome"], None, None, "open_fuzzy"),
    ("seeing floaters and flashes of light", ["nei:floaters", "nei:vitreous-detachment", "nei:retinal-detachment"], None, None, "open_fuzzy"),
    ("double vision and droopy eyelid", ["eyewiki:acquired-oculomotor-nerve-palsy", "eyewiki:abducens-nerve-palsy"], None, "clinician", "open_fuzzy"),
    ("halos around lights and eye pain with nausea", ["nei:glaucoma", "eyewiki:primary-open-angle-glaucoma"], ["red_flags", "symptoms"], None, "open_fuzzy"),

    ("which conditions are evaluated with gonioscopy", ["eyewiki:primary-open-angle-glaucoma"], None, "clinician", "relational"),
    ("diseases diagnosed with fluorescein angiography", ["eyewiki:central-retinal-vein-occlusion", "nei:ocular-histoplasmosis-syndrome-ohs"], None, None, "relational"),
    ("visual field testing for glaucoma", ["nei:glaucoma", "eyewiki:primary-open-angle-glaucoma"], ["diagnosis"], None, "relational"),
]


def main():
    rows = []
    for i, (q, recs, secs, reg, typ) in enumerate(GOLD, 1):
        rows.append({"id": f"q{i:03d}", "query": q, "expected_record_ids": recs,
                     "expected_sections": secs, "register": reg, "type": typ})

    db = sqlite3.connect(str(C.STORE_PATH))
    have = {r[0] for r in db.execute("SELECT id FROM diseases")}
    missing = sorted({rid for r in rows for rid in r["expected_record_ids"] if rid not in have})
    if missing:
        print(f"WARNING: {len(missing)} expected_record_ids NOT in store:")
        for m in missing:
            print("   -", m)

    out = Path(__file__).resolve().parent / "gold_queries.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"\nwrote {len(rows)} gold queries → {out}")
    print("by type:", dict(Counter(r["type"] for r in rows)))


if __name__ == "__main__":
    main()
