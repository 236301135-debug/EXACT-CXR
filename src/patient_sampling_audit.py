
import pandas as pd

MANIFEST = "outputs/metrics/step12_patient_split_manifest.csv"

df = pd.read_csv(MANIFEST)

train = df[df["split"] == "train"].copy()

# Aggregate image labels to the patient level.
patients = (
    train.groupby("Patient ID")
    .agg(
        Pneumonia=("target_Pneumonia", "max"),
        Cardiomegaly=("target_Cardiomegaly", "max"),
        Images=("Image Index", "count")
    )
    .reset_index()
)

def classify(row):
    p = int(row["Pneumonia"])
    c = int(row["Cardiomegaly"])

    if p == 1 and c == 1:
        return "Both"
    elif p == 1:
        return "Pneumonia only"
    elif c == 1:
        return "Cardiomegaly only"
    return "Neither"

patients["Category"] = patients.apply(classify, axis=1)

print("\nPATIENT-LEVEL TRAINING DISTRIBUTION")
print("=" * 55)

summary = (
    patients.groupby("Category")
    .agg(
        Patients=("Patient ID", "count"),
        Images=("Images", "sum"),
        Mean_images_per_patient=("Images", "mean")
    )
)

order = [
    "Neither",
    "Pneumonia only",
    "Cardiomegaly only",
    "Both"
]

summary = summary.reindex(order).fillna(0)

print(summary.to_string())

print("\nTOTAL PATIENTS:", len(patients))
print("TOTAL IMAGES:", len(train))

print("\nPOSITIVE PATIENT COUNTS")
print("Pneumonia:", int(patients["Pneumonia"].sum()))
print("Cardiomegaly:", int(patients["Cardiomegaly"].sum()))
print(
    "Both:",
    int(
        (
            (patients["Pneumonia"] == 1)
            & (patients["Cardiomegaly"] == 1)
        ).sum()
    )
)

print("\nNOTE:")
print("These are patients with positive dataset annotations.")
print("Unannotated labels must not automatically be treated")
print("as confirmed disease-negative cases.")
