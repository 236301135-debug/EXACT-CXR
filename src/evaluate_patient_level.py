
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import roc_auc_score, average_precision_score

from src.model import create_model
from src.dataloaders import val_dataset, val_loader
from src.training_config import DEVICE


# --------------------------------------------------
# PATHS
# --------------------------------------------------

CHECKPOINT_PATH = Path(
    "outputs/checkpoints/experiment_03/last_densenet121.pth"
)

OUTPUT_DIR = Path("outputs/metrics/experiment_03")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(CHECKPOINT_PATH)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE
)

model = create_model(pretrained=False)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

print("Experiment 03 checkpoint loaded.")


# --------------------------------------------------
# COLLECT VALIDATION PREDICTIONS
# --------------------------------------------------

all_probabilities = []
all_labels = []

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(DEVICE)

        outputs = model(images)
        probabilities = torch.sigmoid(outputs)

        all_probabilities.append(
            probabilities.cpu().numpy()
        )

        all_labels.append(labels.numpy())


probabilities = np.concatenate(all_probabilities)
labels = np.concatenate(all_labels)

df = val_dataset.df.reset_index(drop=True).copy()

if len(df) != len(probabilities):
    raise RuntimeError(
        "Prediction count does not match validation manifest."
    )

# Verify that loader order and manifest labels match.
manifest_labels = df[
    ["target_Pneumonia", "target_Cardiomegaly"]
].to_numpy(dtype=int)

if not np.array_equal(labels.astype(int), manifest_labels):
    raise RuntimeError(
        "Validation label order mismatch. Evaluation stopped."
    )


# --------------------------------------------------
# IMAGE-LEVEL PREDICTIONS
# --------------------------------------------------

df["Pneumonia_probability"] = probabilities[:, 0]
df["Cardiomegaly_probability"] = probabilities[:, 1]


# --------------------------------------------------
# PATIENT-LEVEL AGGREGATION
# --------------------------------------------------

patient_df = (
    df.groupby("Patient ID", as_index=False)
    .agg(
        Pneumonia_label=("target_Pneumonia", "max"),
        Cardiomegaly_label=("target_Cardiomegaly", "max"),
        Pneumonia_probability=("Pneumonia_probability", "mean"),
        Cardiomegaly_probability=("Cardiomegaly_probability", "mean"),
        Image_count=("Image Index", "count")
    )
)


# --------------------------------------------------
# PATIENT-LEVEL METRICS
# --------------------------------------------------

def calculate_patient_metrics(y_true, y_prob):

    positives = int(np.sum(y_true))
    negatives = int(len(y_true) - positives)

    if len(np.unique(y_true)) < 2:
        auc = float("nan")
    else:
        auc = float(roc_auc_score(y_true, y_prob))

    if positives == 0:
        auprc = float("nan")
    else:
        auprc = float(
            average_precision_score(y_true, y_prob)
        )

    return auc, auprc, positives, negatives


results = []

for disease in ["Pneumonia", "Cardiomegaly"]:

    y_true = patient_df[
        f"{disease}_label"
    ].to_numpy(dtype=int)

    y_prob = patient_df[
        f"{disease}_probability"
    ].to_numpy(dtype=float)

    auc, auprc, positives, negatives = (
        calculate_patient_metrics(y_true, y_prob)
    )

    results.append({
        "Disease": disease,
        "Patients": len(patient_df),
        "Positive_Patients": positives,
        "Negative_Patients": negatives,
        "Patient_AUROC": auc,
        "Patient_AUPRC": auprc
    })


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

metrics_df = pd.DataFrame(results)

patient_df.to_csv(
    OUTPUT_DIR / "experiment_03_patient_predictions.csv",
    index=False
)

metrics_df.to_csv(
    OUTPUT_DIR / "experiment_03_patient_metrics.csv",
    index=False
)


# --------------------------------------------------
# DISPLAY
# --------------------------------------------------

print("\nPATIENT-LEVEL VALIDATION RESULTS")
print("=" * 65)

print(metrics_df.to_string(index=False))

print("\nTotal validation patients:", len(patient_df))

print(
    "\nAverage images per patient:",
    round(patient_df["Image_count"].mean(), 2)
)

print("\nSaved files:")
print(OUTPUT_DIR / "experiment_03_patient_predictions.csv")
print(OUTPUT_DIR / "experiment_03_patient_metrics.csv")

print("\nPATIENT-LEVEL EVALUATION: COMPLETE")
