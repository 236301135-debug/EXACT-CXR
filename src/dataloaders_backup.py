
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.dataset import CXRDataset
from src.training_config import BATCH_SIZE, NUM_WORKERS, RANDOM_SEED


train_dataset = CXRDataset(split="train")
val_dataset = CXRDataset(split="validation")
test_dataset = CXRDataset(split="test")

# Give each patient equal total sampling weight.
patient_counts = train_dataset.df["Patient ID"].value_counts()

sample_weights = (
    train_dataset.df["Patient ID"]
    .map(lambda patient_id: 1.0 / patient_counts[patient_id])
    .to_numpy()
)

sampler = WeightedRandomSampler(
    weights=torch.as_tensor(sample_weights, dtype=torch.double),
    num_samples=len(train_dataset),
    replacement=True,
    generator=torch.Generator().manual_seed(RANDOM_SEED)
)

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


if __name__ == "__main__":

    print("TRAIN batches:", len(train_loader))
    print("VALIDATION batches:", len(val_loader))
    print("TEST batches:", len(test_loader))

    print(
        "Training patients:",
        train_dataset.df["Patient ID"].nunique()
    )

    images, labels = next(iter(train_loader))

    print("\nBATCH VERIFICATION")
    print("Image batch:", tuple(images.shape))
    print("Label batch:", tuple(labels.shape))
    print("Images finite:", images.isfinite().all().item())
    print("Labels finite:", labels.isfinite().all().item())

    assert images.shape == (BATCH_SIZE, 3, 224, 224)
    assert labels.shape == (BATCH_SIZE, 2)

    print("\nPATIENT-BALANCED DATALOADER: PASSED")
