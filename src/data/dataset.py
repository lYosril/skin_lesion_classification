# dataset.py

import pandas as pd
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import os


class HAM10000Dataset(Dataset):
    """
    Custom PyTorch Dataset for the HAM10000 skin lesion dataset.

    Reads a CSV file containing:
        - image_path : full path to the image file
        - label      : integer label (0–6)
    
    Example CSV row:
        data/raw/HAM10000_images_part_1/ISIC_0024306.jpg, 4

    This dataset:
        - Loads an image using PIL
        - Applies Albumentations transforms (if provided)
        - Returns (image_tensor, label)
    """

    def __init__(self, csv_file, transforms=None):
        self.df = pd.read_csv(csv_file)
        self.transforms = transforms

        # Safety checks
        if "image_path" not in self.df.columns or "label" not in self.df.columns:
            raise ValueError("CSV must contain 'image_path' and 'label' columns.")

        if len(self.df) == 0:
            raise RuntimeError("CSV file is empty!")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        img_path = row["image_path"]
        label = int(row["label"])

        # Load image using PIL
        image = Image.open(img_path).convert("RGB")

        # Convert PIL → NumPy for Albumentations
        image_np = np.array(image)

        # Apply transformations (Albumentations)
        if self.transforms:
            image_np = self.transforms(image=image_np)['image']

        return image_np, label