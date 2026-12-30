
import pandas as pd
from pathlib import Path
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

manifest = Path("outputs/metrics/step11_full_matched_manifest.csv")
output = Path("outputs/metrics/step12_patient_split_manifest.csv")

df = pd.read_csv(manifest)

# One record per patient for stratification
patients = df.groupby("Patient ID")[
    ["target_Pneumonia", "target_Cardiomegaly"]
].max().reset_index()

X = patients[["Patient ID"]]
y = patients[["target_Pneumonia", "target_Cardiomegaly"]].values

# First split: 70% train, 30% remaining
split1 = MultilabelStratifiedShuffleSplit(
    n_splits=1, test_size=0.30, random_state=42
)
train_idx, remaining_idx = next(split1.split(X, y))

train_patients = set(X.iloc[train_idx]["Patient ID"])
remaining = patients.iloc[remaining_idx].reset_index(drop=True)

# Second split: 15% validation, 15% test
split2 = MultilabelStratifiedShuffleSplit(
    n_splits=1, test_size=0.50, random_state=42
)
val_idx, test_idx = next(
    split2.split(
        remaining[["Patient ID"]],
        remaining[["target_Pneumonia", "target_Cardiomegaly"]].values
    )
)

val_patients = set(remaining.iloc[val_idx]["Patient ID"])
test_patients = set(remaining.iloc[test_idx]["Patient ID"])

assert not (train_patients & val_patients)
assert not (train_patients & test_patients)
assert not (val_patients & test_patients)

df["split"] = "train"
df.loc[df["Patient ID"].isin(val_patients), "split"] = "validation"
df.loc[df["Patient ID"].isin(test_patients), "split"] = "test"

df.to_csv(output, index=False)

print("SAVED:", output)
print("\nPATIENT COUNTS:")
print(patients_split_counts := pd.Series({
    "train": len(train_patients),
    "validation": len(val_patients),
    "test": len(test_patients)
}).to_string())

print("\nPATIENT LABEL DISTRIBUTION:")
for name, ids in [
    ("train", train_patients),
    ("validation", val_patients),
    ("test", test_patients)
]:
    subset = patients[patients["Patient ID"].isin(ids)]
    print(f"\n{name.upper()}")
    print("Patients:", len(subset))
    print("Pneumonia:", int(subset["target_Pneumonia"].sum()))
    print("Cardiomegaly:", int(subset["target_Cardiomegaly"].sum()))

print("\nIMAGE COUNTS:")
print(df["split"].value_counts())

print("\nPATIENT OVERLAP CHECK: PASSED")
