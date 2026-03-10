from typing import Dict, Tuple

import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, ResNet34_Weights, efficientnet_b0, resnet34

from utils import ensure_supported_backbone


SUPPORTED_BACKBONES = {"efficientnet_b0", "resnet34"}


class MultiTaskGCPModel(nn.Module):
    def __init__(self, backbone_name: str = "efficientnet_b0", pretrained: bool = True) -> None:
        super().__init__()
        ensure_supported_backbone(backbone_name, SUPPORTED_BACKBONES)
        self.backbone_name = backbone_name
        self.feature_extractor, feature_dim, feature_channels = self._build_backbone(backbone_name, pretrained)

        self.classification_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, 3),
        )
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(feature_channels, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def _build_backbone(self, backbone_name: str, pretrained: bool) -> Tuple[nn.Module, int, int]:
        if backbone_name == "efficientnet_b0":
            weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = efficientnet_b0(weights=weights)
            feature_extractor = backbone.features
            feature_channels = 1280
            return feature_extractor, feature_channels, feature_channels

        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet34(weights=weights)
        feature_extractor = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        feature_channels = 512
        return feature_extractor, feature_channels, feature_channels

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        feature_maps = self.feature_extractor(images)
        return {
            "heatmaps": self.heatmap_head(feature_maps),
            "logits": self.classification_head(feature_maps),
        }
