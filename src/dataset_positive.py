
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.augmentation import train_transform, eval_transform


MANIFEST = "outputs/metrics/step12_patient_split_manifest_v2.csv"

# Experiment 10: TRAIN split is restricted to images explicitly annotated
# Pneumonia+ / Cardiomegaly+ / both in the sheet. Validation/test keep the
# FULL split so false positives on other images stay measurable.
TRAIN_MANIFEST_POSITIVE = "outputs/metrics/step13_positive_only_train_manifest.csv"

TARGETS = [
    "target_Pneumonia",
    "target_Cardiomegaly"
]


class CXRDatasetPositive(Dataset):

    def __init__(self, csv_file=MANIFEST, split="train"):

        if split not in ["train", "validation", "test"]:
            raise ValueError("Invalid split: " + split)

        if split == "train":
            csv_file = TRAIN_MANIFEST_POSITIVE

        self.df = pd.read_csv(csv_file)

        self.df = self.df[
            self.df["split"] == split
        ].reset_index(drop=True)

        if len(self.df) == 0:
            raise ValueError("No images found for split: " + split)

        required = [
            "image_path",
            "Patient ID",
            "split"
        ] + TARGETS

        missing = [
            col for col in required
            if col not in self.df.columns
        ]

        if missing:
            raise ValueError("Missing columns: " + str(missing))

        self.transform = (
            train_transform if split == "train"
            else eval_transform
        )

        # Verify all image files exist.
        missing_files = [
            p for p in self.df["image_path"]
            if not Path(p).is_file()
        ]

        if missing_files:
            raise FileNotFoundError(
                str(len(missing_files)) +
                " image files are missing. Example: " +
                str(missing_files[:3])
            )

        # Verify target values are binary.
        for target in TARGETS:
            if not self.df[target].isin([0, 1]).all():
                raise ValueError(
                    "Invalid labels in " + target
                )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        with Image.open(row["image_path"]) as img:
            image = img.convert("L")

        image = self.transform(image)

        labels = torch.tensor(
            row[TARGETS].to_numpy(dtype="float32"),
            dtype=torch.float32
        )

        return image, labels
