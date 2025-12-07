# preprocessing.py

import albumentations as A
from albumentations.pytorch import ToTensorV2
from utils.config import IMG_SIZE


def get_train_transforms():
    return A.Compose([
        A.Resize(height=IMG_SIZE + 32, width=IMG_SIZE + 32),   # bigger resize
        A.RandomCrop(height=IMG_SIZE, width=IMG_SIZE),         # crop randomly
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.Rotate(limit=20, p=0.3),
        A.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.3
        ),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2(),
    ])


def get_valid_transforms():
    return A.Compose([
        A.Resize(height=IMG_SIZE, width=IMG_SIZE),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2(),
    ])
