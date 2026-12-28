"""Siamese EfficientNet-B0: one network, applied to both signatures."""
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def to_tensor(array):
    """224x224 uint8 grayscale -> normalised 3-channel tensor."""
    x = torch.from_numpy(array.copy()).float().div(255).expand(3, -1, -1)
    return (x - MEAN) / STD


class SiameseNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        base = efficientnet_b0(
            weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        self.backbone = nn.Sequential(base.features, base.avgpool, nn.Flatten())
        self.head = nn.Linear(1280, 256)

    def forward(self, x):
        return F.normalize(self.head(self.backbone(x)), dim=1)


def contrastive_loss(a, b, label, margin=1.0):
    """label 1: pull together. label 0: push at least `margin` apart."""
    distance = F.pairwise_distance(a, b)
    return (label * distance.pow(2)
            + (1 - label) * F.relu(margin - distance).pow(2)).mean()
