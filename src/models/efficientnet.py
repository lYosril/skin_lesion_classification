# efficientnet.py

import torch
import torch.nn as nn
import timm


class EfficientNetB0(nn.Module):
    """
    EfficientNet-B0 classifier for 7-class HAM10000.
    Uses timm pretrained weights.
    """

    def __init__(self, num_classes=7):
        super(EfficientNetB0, self).__init__()

        # Load pretrained model
        self.model = timm.create_model(
            "efficientnet_b0",
            pretrained=True,
            num_classes=num_classes
        )

    def forward(self, x):
        return self.model(x)