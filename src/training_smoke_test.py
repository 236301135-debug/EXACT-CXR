
import torch
import torch.nn as nn

from src.model import create_model, freeze_backbone
from src.dataloaders import train_loader
from src.training_config import POS_WEIGHT, DEVICE

torch.manual_seed(42)

print("Loading pretrained model...")
model = create_model(pretrained=True).to(DEVICE)

# Freeze feature extractor for warm-up
freeze_backbone(model)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=POS_WEIGHT.to(DEVICE)
)

optimizer = torch.optim.AdamW(
    model.classifier.parameters(),
    lr=1e-4,
    weight_decay=1e-4
)

print("Loading one training batch...")
images, labels = next(iter(train_loader))

images = images.to(DEVICE)
labels = labels.to(DEVICE)

model.train()

optimizer.zero_grad()

outputs = model(images)
loss = criterion(outputs, labels)

loss.backward()
optimizer.step()

print("\nSMOKE TEST RESULTS")
print("Input:", tuple(images.shape))
print("Labels:", tuple(labels.shape))
print("Output:", tuple(outputs.shape))
print("Loss:", round(loss.item(), 6))

print(
    "Classifier gradients:",
    any(
        p.grad is not None
        for p in model.classifier.parameters()
    )
)

print(
    "Backbone frozen:",
    all(
        not p.requires_grad
        for p in model.features.parameters()
    )
)

assert outputs.shape == (8, 2)
assert torch.isfinite(loss)
assert all(
    p.grad is None
    for p in model.features.parameters()
)

print("\nTRAINING SMOKE TEST: PASSED")
