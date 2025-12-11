# tests/test_data.py
from src.data.dataset import HAM10000Dataset
from src.data.preprocessing import get_train_transforms
import torch

def test_dataset_loading():
    dataset = HAM10000Dataset(
        csv_file="data/train.csv",
        transforms=get_train_transforms()
    )

    img, label = dataset[0]

    assert isinstance(img, torch.Tensor)
    assert img.shape[0] == 3
    assert img.ndim == 3
    assert isinstance(label, int)
