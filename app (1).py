# app.py
import streamlit as st
from PIL import Image
import numpy as np
import io
import os

# Optional libs (used if YOLO chosen)
try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except Exception:
    ULTRALYTICS_AVAILABLE = False

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

st.set_page_config(page_title="Bird vs Drone", layout="centered")

st.title("Bird 🐦 vs Drone 🛸 — Quick Demo")
st.markdown("Upload an image and choose model type. The app shows prediction + confidence. Use YOLOv8 to see bounding boxes (if you have a YOLO model).")

# Sidebar: choose model type
model_type = st.sidebar.radio("Choose model type", ("Keras Classifier (fast)", "YOLOv8 Detector (boxes)"))

# Model file paths (change if needed)
KERAS_MODEL_PATH = "best_classifier.h5"
YOLO_MODEL_PATH = "best_yolov8.pt"

# Load Keras model lazily
keras_model = None
if model_type.startswith("Keras"):
    if not TF_AVAILABLE:
        st.error("TensorFlow not installed. Install tensorflow to use Keras classifier.")
    else:
        if os.path.exists(KERAS_MODEL_PATH):
            keras_model = tf.keras.models.load_model(KERAS_MODEL_PATH)
        else:
            st.warning(f"Keras model not found at `{KERAS_MODEL_PATH}`. Upload or place the model file there to use classifier.")

# Load YOLOv8 model lazily
yolo_model = None
if model_type.startswith("YOLOv8"):
    if not ULTRALYTICS_AVAILABLE:
        st.error("ultralytics not installed. Install `ultralytics` to use YOLOv8 detector.")
    else:
        if os.path.exists(YOLO_MODEL_PATH):
            yolo_model = YOLO(YOLO_MODEL_PATH)
        else:
            st.warning(f"YOLOv8 model not found at `{YOLO_MODEL_PATH}`. Place `best_yolov8.pt` in the app folder to use detection.")

st.write("---")
uploaded_file = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])
if not uploaded_file:
    st.info("Upload an image to get predictions.")
    st.stop()

# Read image
image = Image.open(uploaded_file).convert("RGB")
st.image(image, caption="Input image", use_column_width=True)

# Helper: preprocess for Keras classifier
def preprocess_for_keras(img: Image.Image, target_size=(224,224)):
    img_resized = img.resize(target_size)
    arr = np.asarray(img_resized).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)  # batch dim
    return arr

# Labels for classifier (adjust if different)
CLASS_LABELS = ["Bird", "Drone"]

if model_type.startswith("Keras"):
    if keras_model is None:
        st.error("Keras model not loaded. Make sure TensorFlow is installed and model file exists.")
        st.stop()

    with st.spinner("Running classifier..."):
        x = preprocess_for_keras(image, target_size=(224,224))
        preds = keras_model.predict(x)  # shape (1, num_classes) or (1,) for binary
        # Normalize predictions in case model returns single logit
        preds = np.array(preds).squeeze()
        if preds.ndim == 0:
            # binary single logit
            prob_drone = 1 / (1 + np.exp(-preds))
            probs = np.array([1-prob_drone, prob_drone])
        else:
            # multiclass probabilities
            if preds.sum() > 1.001:  # maybe logits -> softmax
                probs = tf.nn.softmax(preds).numpy()
            else:
                probs = preds
        top_idx = int(np.argmax(probs))
        top_label = CLASS_LABELS[top_idx] if top_idx < len(CLASS_LABELS) else f"class_{top_idx}"
        top_conf = float(probs[top_idx])

    st.success(f"Prediction: **{top_label}** — Confidence: **{top_conf*100:.2f}%**")
    st.write("All class scores:")
    for i, p in enumerate(probs):
        label = CLASS_LABELS[i] if i < len(CLASS_LABELS) else f"class_{i}"
        st.write(f"- {label}: {p*100:.2f}%")

elif model_type.startswith("YOLOv8"):
    if yolo_model is None:
        st.error("YOLOv8 model not loaded. Make sure `ultralytics` is installed and model file exists.")
        st.stop()

    # Convert PIL -> numpy array (RGB)
    img_arr = np.asarray(image)
    with st.spinner("Running YOLOv8 detection..."):
        # ultralytics YOLO predict accepts path or np.ndarray
        results = yolo_model.predict(source=img_arr, conf=0.25, verbose=False)  # return list-like
        res0 = results[0]

        # Annotated image (numpy array)
        try:
            annotated = res0.plot()  # returns image with boxes drawn (RGB)
            annotated_pil = Image.fromarray(annotated)
            st.image(annotated_pil, caption="YOLOv8 Detection Result", use_column_width=True)
        except Exception:
            st.warning("Could not create annotated image. Showing raw image and detection table instead.")
            st.image(image, caption="Original image", use_column_width=True)

        # Show detections table
        boxes = res0.boxes  # ultralytics Boxes object
        if boxes is not None and len(boxes) > 0:
            dets = []
            for b in boxes:
                xyxy = b.xyxy.tolist()[0] if hasattr(b.xyxy, "tolist") else b.xyxy
                conf = float(b.conf.cpu().numpy()) if hasattr(b, "conf") else float(b.conf)
                cls_id = int(b.cls.cpu().numpy()) if hasattr(b, "cls") else int(b.cls)
                # if model has .names mapping, use it
                name = res0.names[cls_id] if (hasattr(res0, "names") and cls_id in res0.names) else str(cls_id)
                dets.append({"class_id": cls_id, "name": name, "confidence": f"{conf:.3f}", "x1": int(xyxy[0]), "y1": int(xyxy[1]), "x2": int(xyxy[2]), "y2": int(xyxy[3])})
            st.write("Detections:")
            st.table(dets)
        else:
            st.info("No detections found.")
