# preprocessing.py

import albumentations as A
from albumentations.pytorch import ToTensorV2
from utils.config import IMG_SIZE


def get_train_transforms():
    """
    Albumentations transformations for training data.
    Includes augmentations to reduce overfitting.

    Returns:
        A.Compose transform function that outputs PyTorch tensors.
    """
    return A.Compose([
        A.RandomResizedCrop(IMG_SIZE, IMG_SIZE, scale=(0.8, 1.0), p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.Rotate(limit=20, p=0.3),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.3),
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def get_valid_transforms():
    """
    Albumentations transformations for validation/test data.
    No augmentations — deterministic only.

    Returns:
        A.Compose transform function that outputs PyTorch tensors.
    """
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])