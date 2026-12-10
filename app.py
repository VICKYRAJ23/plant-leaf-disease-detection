"""Streamlit demo: upload a leaf photo and get the top-3 predicted diseases.

Run after training:  streamlit run app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st
from PIL import Image

from src.predict import predict

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/mobilenet.keras"))
CLASSES_PATH = Path(os.getenv("CLASSES_PATH", "models/class_names.json"))
IMG_SIZE = int(os.getenv("IMG_SIZE", "224"))

st.set_page_config(page_title="Plant Leaf Disease Detection", page_icon="🌿")
st.title("🌿 Plant Leaf Disease Detection")
st.caption("Upload a photo of a single leaf. The model was trained on the PlantVillage dataset.")


@st.cache_resource(show_spinner="Loading model…")
def load():
    import keras

    return keras.models.load_model(MODEL_PATH), json.loads(CLASSES_PATH.read_text())


if not MODEL_PATH.exists():
    st.warning(
        f"No trained model found at `{MODEL_PATH}`. Train one first with "
        "`python -m src.train --model mobilenet` or the Colab notebook."
    )
    st.stop()

model, class_names = load()
upload = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png"])
if upload:
    image = Image.open(upload)
    st.image(image, caption="Uploaded leaf", use_container_width=True)
    results = predict(model, image, class_names, IMG_SIZE, k=3)
    best_label, best_prob = results[0]
    st.subheader(f"Prediction: {best_label}")
    st.progress(best_prob, text=f"Confidence {best_prob:.1%}")
    st.markdown("**Top 3**")
    for label, prob in results:
        st.write(f"{prob:6.1%} — {label}")
