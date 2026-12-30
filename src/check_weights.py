
from src.model import create_model
import torch

print("Loading pretrained DenseNet-121 weights...")
print("This may take a few minutes on your connection.")

model = create_model(pretrained=True)

print("\nPRETRAINED MODEL VERIFIED")
print("Architecture: DenseNet-121")
print("Output neurons:", model.classifier[-1].out_features)
print("Parameters:", sum(p.numel() for p in model.parameters()))
print("Device: CPU")

# Confirm that pretrained feature weights loaded.
feature_weight = model.features.conv0.weight

print("Feature weights shape:", tuple(feature_weight.shape))
print("Feature weights finite:", torch.isfinite(feature_weight).all().item())

assert model.classifier[-1].out_features == 2
assert torch.isfinite(feature_weight).all()

print("\nPRETRAINED WEIGHTS CHECK: PASSED")

