# tests/test_models.py
import torch
from src.models.resnet import ResNet50
from src.models.efficientnet import EfficientNetB0


def test_resnet_forward():
    model = ResNet50(num_classes=7)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)

    assert out.shape == (2, 7)


def test_efficientnet_forward():
    model = EfficientNetB0(num_classes=7)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)

    assert out.shape == (2, 7)