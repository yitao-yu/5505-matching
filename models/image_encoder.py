import torch
import torch.nn as nn
from torchvision import models

import config


class ImageEncoder(nn.Module):
    def __init__(self, embed_dim=config.EMBED_DIM):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.projection = nn.Sequential(
            nn.Linear(2048, config.PROJECTION_DIM),
            nn.ReLU(),
            nn.Linear(config.PROJECTION_DIM, embed_dim),
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x).flatten(1)
        x = self.projection(x)
        return nn.functional.normalize(x, dim=-1)
