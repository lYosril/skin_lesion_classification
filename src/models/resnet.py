# resnet.py

import torch
import torch.nn as nn
from torchvision import models


class ResNet50(nn.Module):
    """
    ResNet-50 classifier for 7-class HAM10000.
    """

    def __init__(self, num_classes=7):
        super(ResNet50, self).__init__()

        self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

        # Replace classifier
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)
