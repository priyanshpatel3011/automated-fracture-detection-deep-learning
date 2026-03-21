"""
models.py - Model architectures for bone fracture detection
Supports: ResNet-18 (pretrained) and EfficientNet-B0 (pretrained)
"""

import torch
import torch.nn as nn
from torchvision import models


class FractureResNet18(nn.Module):
    """ResNet-18 fine-tuned for binary fracture classification."""

    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.base = models.resnet18(weights=weights)

        # FractureMNIST images are grayscale (1 channel) — adapt first conv
        self.base.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # Replace classifier head
        in_features = self.base.fc.in_features
        self.base.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x):
        return self.base(x)


class FractureEfficientNet(nn.Module):
    """EfficientNet-B0 fine-tuned for binary fracture classification."""

    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.base = models.efficientnet_b0(weights=weights)

        # Adapt first conv for grayscale input
        orig = self.base.features[0][0]
        self.base.features[0][0] = nn.Conv2d(
            1, orig.out_channels,
            kernel_size=orig.kernel_size, stride=orig.stride,
            padding=orig.padding, bias=False
        )

        # Replace classifier head
        in_features = self.base.classifier[1].in_features
        self.base.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x):
        return self.base(x)


def get_model(name: str, num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Factory: returns model by name ('resnet18' or 'efficientnet')."""
    name = name.lower()
    if name == "resnet18":
        return FractureResNet18(num_classes=num_classes, pretrained=pretrained)
    elif name in ("efficientnet", "efficientnet_b0"):
        return FractureEfficientNet(num_classes=num_classes, pretrained=pretrained)
    else:
        raise ValueError(f"Unknown model '{name}'. Choose 'resnet18' or 'efficientnet'.")


if __name__ == "__main__":
    for name in ("resnet18", "efficientnet"):
        m = get_model(name)
        dummy = torch.randn(4, 1, 28, 28)
        out = m(dummy)
        print(f"[{name}] output shape: {out.shape}  ✓")
