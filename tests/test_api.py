# tests/test_api.py
import io
import torch
from fastapi.testclient import TestClient
from PIL import Image
from src.api.main import app


client = TestClient(app)


def test_predict_endpoint():
    # Generate a dummy image
    img = Image.new("RGB", (224, 224), color=(255, 0, 0))
    img_bytes = io.BytesIO()
    img.save(img_bytes, format="JPEG")
    img_bytes.seek(0)

    response = client.post(
        "/predict",
        files={"file": ("test.jpg", img_bytes, "image/jpeg")},
    )

    assert response.status_code == 200
    data = response.json()

    assert "class" in data
    assert "confidence" in data
    assert 0 <= data["confidence"] <= 100