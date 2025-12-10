from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io

from src.api.model_loader import load_model, predict_image

app = FastAPI(title="Skin Lesion Classifier API")

# Allow Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model, device = load_model()


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    class_name, confidence = predict_image(image, model, device)

    return {
        "class": class_name,
        "confidence": round(confidence * 100, 2)
    }
