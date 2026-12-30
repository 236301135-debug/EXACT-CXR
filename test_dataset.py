
from src.dataset import CXRDataset

for split in ["train", "validation", "test"]:

    print("\nTesting:", split)

    dataset = CXRDataset(split=split)

    image, labels = dataset[0]

    print("Images:", len(dataset))
    print("Patients:", dataset.df["Patient ID"].nunique())
    print("Image shape:", tuple(image.shape))
    print("Labels:", labels.tolist())

    assert image.shape == (3, 224, 224)
    assert labels.shape == (2,)

    print("CHECK: PASSED")

print("\nALL DATASET CHECKS PASSED")
