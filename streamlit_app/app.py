import streamlit as st
from PIL import Image
import requests
import io
import os

CLASS_INFO = {
    "akiec": {
        "name": "Actinic Keratosis / Bowen’s Disease",
        "type": "Pre-malignant",
        "risk": "High — can evolve into squamous cell carcinoma",
        "description": (
            "A rough, scaly lesion caused by sun damage. "
            "Considered pre-cancerous and requires medical evaluation."
        )
    },
    "bcc": {
        "name": "Basal Cell Carcinoma",
        "type": "Malignant skin cancer",
        "risk": "Moderate — rarely spreads, but grows locally",
        "description": (
            "The most common skin cancer. Usually appears as a pearly bump. "
            "Early detection prevents tissue damage."
        )
    },
    "bkl": {
        "name": "Benign Keratosis",
        "type": "Benign",
        "risk": "Low",
        "description": (
            "A harmless overgrowth of skin cells, including seborrheic keratosis and lichenoid keratosis."
        )
    },
    "df": {
        "name": "Dermatofibroma",
        "type": "Benign",
        "risk": "Low",
        "description": (
            "A small, firm bump caused by accumulated fibrous tissue. Not dangerous."
        )
    },
    "mel": {
        "name": "Melanoma",
        "type": "Highly malignant",
        "risk": "Critical — can metastasize quickly",
        "description": (
            "The deadliest form of skin cancer. Early diagnosis can be life-saving. "
            "Irregular shape, asymmetry, and color variation are common signs."
        )
    },
    "nv": {
        "name": "Melanocytic Nevus (Mole)",
        "type": "Benign",
        "risk": "Low — but some can evolve",
        "description": (
            "Common mole. Usually harmless, but any change in shape or color should be monitored."
        )
    },
    "vasc": {
        "name": "Vascular Lesion",
        "type": "Benign",
        "risk": "Low",
        "description": (
            "Includes angiomas and vascular malformations. Typically harmless."
        )
    }
}

# API URL from environment variable (docker-compose passes it)
API_URL = os.getenv("API_URL", "http://api:8000")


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
            <h3>🩺 Proposed diagnosis : <b>{info['name']}</b></h3>

            <p><b>Category :</b> {info['type']}</p>
            <p><b>Risk level :</b>
            <span style="color:{chosen_color}; font-weight:bold;">{info['risk']}</span></p>
            <p><b>Model confidence :</b> {confidence:.2f}</p>
            """,
            unsafe_allow_html=True
        )

        st.info(info["description"])

else:
    st.info("👆 Please upload an image to begin.")