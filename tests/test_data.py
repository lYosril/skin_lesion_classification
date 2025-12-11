# tests/test_data.py
import torch
from src.data.dataset import HAM10000Dataset
from src.data.preprocessing import get_train_transforms


def test_dataset_loading():
    dataset = HAM10000Dataset(
        csv_path="data/train.csv",
        transforms=get_train_transforms()
    )

    img, label = dataset[0]

    assert isinstance(img, torch.Tensor)
    assert img.shape[0] == 3  # RGB
    assert img.ndim == 3
    assert isinstance(label, int)