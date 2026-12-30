
import pandas as pd

path = "outputs/metrics/step12_patient_split_manifest.csv"
df = pd.read_csv(path)

targets = [
    "target_Pneumonia",
    "target_Cardiomegaly"
]

for split in ["train", "validation", "test"]:

    part = df[df["split"] == split]

    print("\n" + "=" * 45)
    print("SPLIT:", split.upper())
    print("Images:", len(part))
    print("Unique patients:", part["Patient ID"].nunique())

    for target in targets:

        positives = int(part[target].sum())
        negatives = len(part) - positives

        positive_patients = part.groupby("Patient ID")[target].max().sum()

        print("\nTarget:", target)
        print("Positive images:", positives)
        print("Negative images:", negatives)
        print("Positive patients:", int(positive_patients))

        if split == "train" and positives > 0:
            print("Image-level positive weight:", round(
                negatives / positives, 3
            ))

print("\nTRAINING LABEL AUDIT: COMPLETE")
