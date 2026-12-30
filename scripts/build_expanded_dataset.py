"""
EXACT-CXR - Expanded positive dataset builder (Exp15 preparation).

PURPOSE
-------
When the missing NIH ChestX-ray14 images are downloaded, this script:
1. Reads the 1,423-row filtered sheet
   (data/Pneumonia_Cardiomegaly_filtered_manifest.csv).
2. Keeps ONLY rows whose image file exists locally.
3. Builds a NEW patient-level split (fresh locked split, seed 42) over the
   expanded positive image set - previous validation/test patients are NOT
   carried over (the old test set has already been evaluated twice, so a
   fresh untouched test is required for honest final reporting).
4. Writes split manifests (train positives, validation positives+negatives
   context) WITHOUT overwriting any existing manifest.

USAGE (after downloading missing images into data/images_001|002):
    python scripts/build_expanded_dataset.py

Expected inputs:
    data/Pneumonia_Cardiomegaly_filtered_manifest.csv   (1,423 rows)
    outputs/metrics/step12_patient_split_manifest_v2.csv (for image_path /
        NoFinding context of already-local images)

Outputs (new files only):
    outputs/metrics/step16_expanded_positive_manifest.csv
    outputs/metrics/step16_expanded_split_manifest.csv

IMPORTANT: Do not run model selection on the new test split. Evaluate the
final predictor on it exactly once, after selection on validation.
"""
from pathlib import Path

import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

SHEET = Path("data/Pneumonia_Cardiomegaly_filtered_manifest.csv")
V2 = Path("outputs/metrics/step12_patient_split_manifest_v2.csv")
POS_OUT = Path("outputs/metrics/step16_expanded_positive_manifest.csv")
SPLIT_OUT = Path("outputs/metrics/step16_expanded_split_manifest.csv")


def main():
    sheet = pd.read_csv(SHEET)
    v2 = pd.read_csv(V2)
    print(f"sheet rows: {len(sheet)}")

    # Local file locations from v2 (already downloaded images)
    local_path = dict(zip(v2["Image Index"].astype(str), v2["image_path"].astype(str)))
    local_nofinding = dict(zip(v2["Image Index"].astype(str), v2["NoFinding"]))

    keep = []
    missing = []
    for _, r in sheet.iterrows():
        idx = str(r["Image Index"])
        p = local_path.get(idx)
        if p and Path(p).exists():
            keep.append(idx)
        else:
            missing.append(idx)
    print(f"locally present: {len(keep)} | missing files: {len(missing)}")
    if len(keep) < 1000:
        print("WARNING: most sheet images are still missing locally. "
              "Download the NIH images into data/images_001|002, then re-run.")

    pos = sheet[sheet["Image Index"].astype(str).isin(keep)].copy()
    pos["image_path"] = pos["Image Index"].astype(str).map(local_path)
    pos["target_Pneumonia"] = pos["Pneumonia"].astype(int)
    pos["target_Cardiomegaly"] = pos["Cardiomegaly"].astype(int)
    pos["NoFinding"] = pos["Image Index"].astype(str).map(local_nofinding).fillna(0).astype(int)
    pos.to_csv(POS_OUT, index=False)
    print(f"saved expanded positive manifest: {POS_OUT} ({len(pos)} rows)")

    # Fresh patient-level split over expanded positives (70/15/15, stratified)
    patients = pos.groupby("Patient ID")[["target_Pneumonia", "target_Cardiomegaly"]].max().reset_index()
    X = patients[["Patient ID"]]
    y = patients[["target_Pneumonia", "target_Cardiomegaly"]].values
    s1 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_idx, rem_idx = next(s1.split(X, y))
    train_patients = set(X.iloc[tr_idx]["Patient ID"])
    remaining = patients.iloc[rem_idx].reset_index(drop=True)
    s2 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    va_idx, te_idx = next(s2.split(remaining[["Patient ID"]],
                                   remaining[["target_Pneumonia", "target_Cardiomegaly"]].values))
    val_patients = set(remaining.iloc[va_idx]["Patient ID"])
    test_patients = set(remaining.iloc[te_idx]["Patient ID"])
    assert not (train_patients & val_patients)
    assert not (train_patients & test_patients)
    assert not (val_patients & test_patients)

    pos["split"] = "train"
    pos.loc[pos["Patient ID"].isin(val_patients), "split"] = "validation"
    pos.loc[pos["Patient ID"].isin(test_patients), "split"] = "test"
    pos.to_csv(SPLIT_OUT, index=False)
    print(f"saved expanded split manifest: {SPLIT_OUT}")
    print(pos["split"].value_counts().to_dict())
    print(f"patients: train {len(train_patients)} | val {len(val_patients)} | test {len(test_patients)}")
    print("PATIENT OVERLAP CHECK: PASSED")


if __name__ == "__main__":
    main()
