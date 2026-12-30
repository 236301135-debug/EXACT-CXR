
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import densenet121, DenseNet121_Weights


FEATURE_DIM = 256
NUM_CLASSES = 2


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()

        hidden = max(channels // reduction, 32)

        self.network = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels)
        )

    def forward(self, x):
        pooled = F.adaptive_avg_pool2d(x, 1).flatten(1)
        weights = torch.sigmoid(self.network(pooled))
        return x * weights.unsqueeze(-1).unsqueeze(-1)


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(
            2, 1,
            kernel_size=7,
            padding=3,
            bias=False
        )

    def forward(self, x):
        average = torch.mean(x, dim=1, keepdim=True)
        maximum = torch.max(x, dim=1, keepdim=True)[0]

        attention = torch.sigmoid(
            self.conv(torch.cat([average, maximum], dim=1))
        )

        return x * attention


class MultiScaleFusion(nn.Module):
    def __init__(self):
        super().__init__()

        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(512, FEATURE_DIM),
                nn.LayerNorm(FEATURE_DIM),
                nn.GELU()
            ),
            nn.Sequential(
                nn.Linear(1024, FEATURE_DIM),
                nn.LayerNorm(FEATURE_DIM),
                nn.GELU()
            ),
            nn.Sequential(
                nn.Linear(1024, FEATURE_DIM),
                nn.LayerNorm(FEATURE_DIM),
                nn.GELU()
            )
        ])

        self.scale_attention = nn.Sequential(
            nn.Linear(FEATURE_DIM, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        self.output_norm = nn.LayerNorm(FEATURE_DIM)

    def forward(self, feature_maps):

        vectors = []

        for feature, projection in zip(
            feature_maps, self.projections
        ):
            pooled = F.adaptive_avg_pool2d(
                feature, 1
            ).flatten(1)

            vectors.append(projection(pooled))

        stacked = torch.stack(vectors, dim=1)

        scores = self.scale_attention(stacked)
        weights = torch.softmax(scores, dim=1)

        fused = torch.sum(
            stacked * weights, dim=1
        )

        return self.output_norm(fused)


class EXACTClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.channel_attention = ChannelAttention(1024)
        self.spatial_attention = SpatialAttention()

        self.fusion = MultiScaleFusion()

        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(FEATURE_DIM, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.35),
                nn.Linear(128, 1)
            )
            for _ in range(NUM_CLASSES)
        ])

    def forward(self, feature_maps):

        f2, f3, f4 = feature_maps

        f4 = self.channel_attention(f4)
        f4 = self.spatial_attention(f4)

        fused = self.fusion([f2, f3, f4])

        outputs = [
            head(fused) for head in self.heads
        ]

        return torch.cat(outputs, dim=1)


class EXACTNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()

        weights = (
            DenseNet121_Weights.DEFAULT
            if pretrained else None
        )

        backbone = densenet121(weights=weights)

        self.features = backbone.features
        self.classifier = EXACTClassifier()

    def forward(self, x):

        f = self.features

        x = f.conv0(x)
        x = f.norm0(x)
        x = f.relu0(x)
        x = f.pool0(x)

        x = f.denseblock1(x)
        x = f.transition1(x)

        f2 = f.denseblock2(x)

        x = f.transition2(f2)

        f3 = f.denseblock3(x)

        x = f.transition3(f3)
        x = f.denseblock4(x)
        f4 = F.relu(f.norm5(x), inplace=True)

        return self.classifier([f2, f3, f4])


def create_model(pretrained=True):
    return EXACTNet(pretrained=pretrained)


def freeze_backbone(model):
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    for parameter in model.classifier.parameters():
        parameter.requires_grad = True


def unfreeze_backbone(model):
    for parameter in model.parameters():
        parameter.requires_grad = True


if __name__ == "__main__":

    model = create_model(pretrained=False)
    model.eval()

    dummy = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        output = model(dummy)

    print("Architecture: EXACT-Net v1")
    print("Input:", tuple(dummy.shape))
    print("Output:", tuple(output.shape))
    print(
        "Total parameters:",
        sum(p.numel() for p in model.parameters())
    )
    print(
        "Trainable parameters:",
        sum(
            p.numel() for p in model.parameters()
            if p.requires_grad
        )
    )

    assert output.shape == (2, 2)
    assert torch.isfinite(output).all()

    freeze_backbone(model)

    assert not any(
        p.requires_grad for p in model.features.parameters()
    )

    assert all(
        p.requires_grad for p in model.classifier.parameters()
    )

    print("FORWARD PASS: PASSED")
    print("FREEZE TEST: PASSED")
