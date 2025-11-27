import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf

st.set_page_config(page_title="Bird vs Drone Classifier", layout="centered")

st.title("Bird 🐦 vs Drone 🛸 — Classifier App")
st.write("Upload an image and the model will predict whether it's a Bird or a Drone.")

# Load Keras model
MODEL_PATH = "best_classifier.h5"

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

model = load_model()

# Preprocess image
def preprocess(img, size=(224,224)):
    img = img.resize(size)
    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

CLASS_LABELS = ["Bird", "Drone"]

uploaded = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)

    with st.spinner("Predicting..."):
        x = preprocess(img)
        preds = model.predict(x).flatten()

        # If binary output → logistic
        if len(preds) == 1:
            drone_prob = 1 / (1 + np.exp(-preds[0]))
            probs = np.array([1 - drone_prob, drone_prob])
        else:
            probs = preds

        idx = int(np.argmax(probs))
        label = CLASS_LABELS[idx]
        confidence = probs[idx] * 100

    st.success(f"Prediction: **{label}**")
    st.write(f"Confidence: **{confidence:.2f}%**")

    st.write("### All Class Scores")
    for i, p in enumerate(probs):
        st.write(f"- {CLASS_LABELS[i]}: {p*100:.2f}%")


