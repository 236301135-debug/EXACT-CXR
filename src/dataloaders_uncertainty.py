
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.dataset_uncertainty import CXRDatasetUncertainty as CXRDataset
from src.training_config import BATCH_SIZE, NUM_WORKERS, RANDOM_SEED


# =========================================================
# 1. DATASETS
# =========================================================

train_dataset = CXRDataset(split="train")
val_dataset = CXRDataset(split="validation")
test_dataset = CXRDataset(split="test")


# =========================================================
# 2. DISEASE-AWARE PATIENT SAMPLING
# =========================================================

df = train_dataset.df.copy()

# Determine each patient's patient-level labels.
patient_labels = (
    df.groupby("Patient ID")[
        ["target_Pneumonia", "target_Cardiomegaly"]
    ]
    .max()
)

# Define patient category.
patient_labels["group"] = (
    patient_labels["target_Pneumonia"].astype(int).astype(str)
    + "_"
    + patient_labels["target_Cardiomegaly"].astype(int).astype(str)
)

# Moderate experimental multipliers.
GROUP_MULTIPLIERS = {
    "0_0": 1.0,
    "0_1": 3.0,
    "1_0": 4.0,
    "1_1": 4.0,
}

# Each patient's total weight is its category multiplier.
# Divide that weight equally across the patient's images.
patient_image_counts = df["Patient ID"].value_counts()

patient_weights = patient_labels["group"].map(GROUP_MULTIPLIERS)

if patient_weights.isna().any():
    raise ValueError("Unknown patient category detected.")

sample_weights = (
    df["Patient ID"].map(patient_weights)
    / df["Patient ID"].map(patient_image_counts)
)

if not np.isfinite(sample_weights.to_numpy()).all():
    raise ValueError("Invalid sampling weights detected.")

if (sample_weights <= 0).any():
    raise ValueError("Sampling weights must be positive.")

sampler = WeightedRandomSampler(
    weights=torch.as_tensor(
        sample_weights.to_numpy(),
        dtype=torch.double
    ),
    num_samples=len(train_dataset),
    replacement=True,
    generator=torch.Generator().manual_seed(RANDOM_SEED)
)


# =========================================================
# 3. DATA LOADERS
# =========================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=NUM_WORKERS,
    pin_memory=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False
)


# =========================================================
# 4. VERIFICATION
# =========================================================

if __name__ == "__main__":

    print("=" * 60)
    print("EXPERIMENT 04: DISEASE-AWARE PATIENT SAMPLING")
    print("=" * 60)

    print("\nPATIENT CATEGORY COUNTS")
    print(patient_labels["group"].value_counts().sort_index())

    # Expected sampling distribution.
    group_mass = (
        patient_labels["group"]
        .value_counts()
        .mul(pd.Series(GROUP_MULTIPLIERS))
    )

    expected_distribution = (
        group_mass / group_mass.sum() * 100
    )

    print("\nEXPECTED SAMPLING DISTRIBUTION")
    print(expected_distribution.round(2).astype(str) + "%")

    # Verify total image weight equals patient multiplier.
    actual_patient_weights = (
        pd.Series(sample_weights.to_numpy(), index=df.index)
        .groupby(df["Patient ID"])
        .sum()
    )

    expected_patient_weights = patient_weights.reindex(
        actual_patient_weights.index
    )

    assert np.allclose(
        actual_patient_weights.to_numpy(),
        expected_patient_weights.to_numpy()
    )

    print("\nPATIENT WEIGHT VERIFICATION: PASSED")

    print("\nTRAIN batches:", len(train_loader))
    print("VALIDATION batches:", len(val_loader))
    print("TEST batches:", len(test_loader))

    images, labels = next(iter(train_loader))

    print("\nBATCH VERIFICATION")
    print("Image batch:", tuple(images.shape))
    print("Label batch:", tuple(labels.shape))
    print("Images finite:", images.isfinite().all().item())
    print("Labels finite:", labels.isfinite().all().item())

    assert images.shape == (BATCH_SIZE, 3, 224, 224)
    assert labels.shape == (BATCH_SIZE, 2)

    print("\nEXPERIMENT 04 DATALOADER: PASSED")
