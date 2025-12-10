import streamlit as st
from PIL import Image
import requests
import io
import os
from src.api.class_info import CLASS_INFO

# API URL from environment variable (docker-compose passes it)
API_URL = os.getenv("API_URL", "http://localhost:8000")


st.set_page_config(
    page_title="Skin Lesion Classifier",
    layout="centered",
    page_icon="🩺",
)

st.title("🩺 Skin Lesion Classification (HAM10000)")
st.write("Upload an image and the model will predict the type of skin lesion.")


# ------------------------------
# Send image to API
# ------------------------------
def call_api(image: Image.Image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    files = {"file": ("image.png", buffer, "image/png")}
    response = requests.post(f"{API_URL}/predict", files=files)

    if response.status_code != 200:
        raise RuntimeError("API Error: " + response.text)

    return response.json()


uploaded_file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("🔍 Run Diagnosis"):
        with st.spinner("Analyzing image via API..."):
            result = call_api(image)

        class_name = result["class"]
        confidence = result["confidence"]

        info = CLASS_INFO[class_name]

        # Color-coded risk
        risk_color = {
            "Low": "green",
            "Moderate": "orange",
            "High": "red",
            "Critical — can metastasize quickly": "red",
            "High — can evolve into squamous cell carcinoma": "orange"
        }

        risk_key = info["risk"].split("—")[0].strip()
        chosen_color = risk_color.get(risk_key, "gray")

        st.markdown(
            f"""
            <h3>🩺 Diagnostic proposé : <b>{info['name']}</b></h3>

            <p><b>Catégorie :</b> {info['type']}</p>
            <p><b>Niveau de risque :</b>
            <span style="color:{chosen_color}; font-weight:bold;">{info['risk']}</span></p>
            <p><b>Confiance du modèle :</b> {confidence:.2f}</p>
            """,
            unsafe_allow_html=True
        )

        st.info(info["description"])

else:
    st.info("👆 Please upload an image to begin.")