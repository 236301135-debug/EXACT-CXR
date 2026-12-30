
import torch
import torch.nn as nn
from torchvision.models import densenet121, DenseNet121_Weights


def create_model(pretrained=True):

    weights = (
        DenseNet121_Weights.DEFAULT
        if pretrained
        else None
    )

    model = densenet121(weights=weights)

    input_features = model.classifier.in_features

    model.classifier = nn.Sequential(
        nn.Dropout(p=0.30),
        nn.Linear(input_features, 2)
    )

    return model


def freeze_backbone(model):

    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith("classifier")


def unfreeze_backbone(model):

    for parameter in model.parameters():
        parameter.requires_grad = True


if __name__ == "__main__":

    model = create_model(pretrained=False)

    dummy_input = torch.randn(2, 3, 224, 224)

    model.eval()

    with torch.no_grad():
        output = model(dummy_input)

    print("Model:", model.__class__.__name__)
    print("Input shape:", tuple(dummy_input.shape))
    print("Output shape:", tuple(output.shape))
    print("Output neurons:", model.classifier[-1].out_features)
    print("Total parameters:", sum(p.numel() for p in model.parameters()))

    assert output.shape == (2, 2)

    print("MODEL CHECK: PASSED")
