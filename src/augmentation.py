
from PIL import Image
import random
import torch
from torchvision import transforms


class ResizePad:
    """
    Convert a chest X-ray to grayscale, resize while preserving
    aspect ratio, and pad to a fixed square size.
    """

    def __init__(self, size=224):
        self.size = size

    def __call__(self, image):
        image = image.convert("L")

        width, height = image.size
        scale = self.size / max(width, height)

        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))

        image = image.resize(
            (new_width, new_height),
            Image.Resampling.BILINEAR
        )

        canvas = Image.new(
            "L",
            (self.size, self.size),
            color=0
        )

        left = (self.size - new_width) // 2
        top = (self.size - new_height) // 2

        canvas.paste(image, (left, top))

        return canvas.convert("RGB")


class AddGaussianNoise:
    """
    Add small random intensity noise to training tensors only.
    """

    def __init__(self, std=0.01, probability=0.15):
        self.std = std
        self.probability = probability

    def __call__(self, tensor):
        if random.random() < self.probability:
            noise = torch.randn_like(tensor) * self.std
            tensor = torch.clamp(tensor + noise, 0.0, 1.0)

        return tensor


# Training augmentation
train_transform = transforms.Compose([
    ResizePad(size=224),

    transforms.RandomAffine(
        degrees=3,
        translate=(0.02, 0.02),
        scale=(0.98, 1.02),
        fill=0
    ),

    transforms.RandomApply(
        [
            transforms.ColorJitter(
                brightness=0.08,
                contrast=0.10
            )
        ],
        p=0.5
    ),

    transforms.ToTensor(),

    AddGaussianNoise(
        std=0.01,
        probability=0.15
    ),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Validation and test preprocessing: no random augmentation
eval_transform = transforms.Compose([
    ResizePad(size=224),
    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
