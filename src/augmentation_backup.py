
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import InterpolationMode


IMAGE_SIZE = 224


class ResizePad:
    """Resize while preserving aspect ratio, then pad to a square."""

    def __call__(self, image):
        image = image.convert("L")

        width, height = image.size
        scale = IMAGE_SIZE / max(width, height)

        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))

        image = image.resize(
            (new_width, new_height),
            Image.Resampling.BILINEAR
        )

        left = (IMAGE_SIZE - new_width) // 2
        top = (IMAGE_SIZE - new_height) // 2
        right = IMAGE_SIZE - new_width - left
        bottom = IMAGE_SIZE - new_height - top

        image = ImageOps.expand(
            image,
            border=(left, top, right, bottom),
            fill=0
        )

        return image.convert("RGB")


normalization = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

train_transform = transforms.Compose([
    ResizePad(),
    transforms.RandomAffine(
        degrees=3,
        translate=(0.02, 0.02),
        scale=(0.98, 1.02),
        interpolation=InterpolationMode.BILINEAR,
        fill=0
    ),
    transforms.ColorJitter(
        brightness=0.08,
        contrast=0.08
    ),
    transforms.ToTensor(),
    normalization
])

eval_transform = transforms.Compose([
    ResizePad(),
    transforms.ToTensor(),
    normalization
])
