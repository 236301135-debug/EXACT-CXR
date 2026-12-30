
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.dataset import CXRDataset
from src.training_config import BATCH_SIZE, NUM_WORKERS, RANDOM_SEED


# Load datasets
train_dataset = CXRDataset(split="train")
val_dataset = CXRDataset(split="validation")
test_dataset = CXRDataset(split="test")


# --------------------------------------------------
# DISEASE-AWARE PATIENT SAMPLING
# --------------------------------------------------

df = train_dataset.df.copy()

# Count images belonging to each patient
patient_counts = df["Patient ID"].value_counts()

# Aggregate labels at patient level
patient_labels = (
    df.groupby("Patient ID")[
        ["target_Pneumonia", "target_Cardiomegaly"]
    ]
    .max()
)

# Conservative experimental sampling multipliers
def get_patient_multiplier(row):

    pneumonia = int(row["target_Pneumonia"])
    cardiomegaly = int(row["target_Cardiomegaly"])

    if pneumonia == 1 and cardiomegaly == 1:
        return 1.50

    elif pneumonia == 1:
        return 1.50

    elif cardiomegaly == 1:
        return 1.25

    return 1.00


patient_multipliers = patient_labels.apply(
    get_patient_multiplier,
    axis=1
)

# Each patient's total base weight is 1.
# Disease-aware multiplier is then applied.
sample_weights = (
    df["Patient ID"].map(
        lambda patient_id:
            patient_multipliers[patient_id]
            / patient_counts[patient_id]
    )
    .to_numpy()
)

sampler = WeightedRandomSampler(
    weights=torch.as_tensor(
        sample_weights,
        dtype=torch.double
    ),
    num_samples=len(train_dataset),
    replacement=True,
    generator=torch.Generator().manual_seed(RANDOM_SEED)
)


# --------------------------------------------------
# DATA LOADERS
# --------------------------------------------------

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


# --------------------------------------------------
# VERIFICATION
# --------------------------------------------------

if __name__ == "__main__":

    print("TRAIN batches:", len(train_loader))
    print("VALIDATION batches:", len(val_loader))
    print("TEST batches:", len(test_loader))

    print(
        "Training patients:",
        df["Patient ID"].nunique()
    )

    print("\nPATIENT SAMPLING MULTIPLIERS")
    print(patient_multipliers.value_counts().sort_index())

    print("\nBATCH VERIFICATION")

    images, labels = next(iter(train_loader))

    print("Image batch:", tuple(images.shape))
    print("Label batch:", tuple(labels.shape))

    print("Images finite:", images.isfinite().all().item())
    print("Labels finite:", labels.isfinite().all().item())

    assert images.shape == (BATCH_SIZE, 3, 224, 224)
    assert labels.shape == (BATCH_SIZE, 2)

    assert torch.isfinite(images).all()
    assert torch.isfinite(labels).all()

    print("\nDISEASE-AWARE PATIENT SAMPLING: PASSED")
