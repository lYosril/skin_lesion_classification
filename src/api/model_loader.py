import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
import os

from src.models.resnet import ResNet50  # your custom model

IMG_SIZE = 224
CLASS_NAMES = [
    "akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"
]

# Preprocessing pipeline identical to validation transforms
preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    ),
])


def load_model(weights_path="models/resnet_best.pth", device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ResNet50(num_classes=len(CLASS_NAMES))
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()

    return model, device


def predict_image(image: Image.Image, model, device):
    image = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)[0]

    predicted_idx = torch.argmax(probabilities).item()
    confidence = probabilities[predicted_idx].item()

    return CLASS_NAMES[predicted_idx], confidence
