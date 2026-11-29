
import json
from pathlib import Path

import streamlit as st
from PIL import Image

from src.predict import load_model, predict_character

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "emnist_cnn.keras"
CLASS_PATH = BASE_DIR / "reports" / "class_names.json"

st.set_page_config(
    page_title="Handwritten Character Recognition",
    page_icon="✍️",
    layout="wide"
)


@st.cache_resource
def get_model():
    return load_model()


def get_classes():
    with open(CLASS_PATH, "r") as file:
        return json.load(file)


st.title("✍️ Handwritten Character Recognition")
st.write(
    "Upload an image containing one handwritten digit or letter. "
    "Our CNN model will predict the character."
)

if not MODEL_PATH.exists() or not CLASS_PATH.exists():
    st.error("Model or class names are missing. Please train the model first.")
    st.stop()

uploaded_file = st.file_uploader(
    "Upload a handwritten character image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded Image")
        st.image(image, width=280)

    if st.button("Recognize Character", type="primary"):
        try:
            with st.spinner("Recognizing character..."):
                model = get_model()
                class_names = get_classes()

                predictions = predict_character(
                    model,
                    image,
                    class_names
                )

            with col2:
                st.subheader("Prediction")
                st.success(
                    f"Predicted Character: {predictions[0]['character']}"
                )
                st.metric(
                    "Confidence",
                    f"{predictions[0]['confidence']:.2f}%"
                )

            st.subheader("Top 5 Predictions")

            for item in predictions:
                st.write(
                    f"**{item['character']}** — "
                    f"{item['confidence']:.2f}%"
                )
                st.progress(
                    min(item["confidence"] / 100, 1.0)
                )

        except Exception as error:
            st.error(f"Prediction failed: {error}")

st.divider()
st.caption(
    "Educational machine learning project using the EMNIST Balanced dataset. "
    "Predictions may not always be correct."
)
