import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
import os
import warnings

warnings.filterwarnings("ignore")

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI Prescription Analyzer",
    layout="centered"
)

st.markdown("## 🩺 AI Prescription Analyzer")
st.write("Upload a *prescription image (JPG / PNG)* to predict medicine and view prescription details.")

# -----------------------------
# Paths
# -----------------------------
MODEL_PATH = "model/prescription_model.keras"
CLASSES_PATH = "model/classes.npy"
DATA_PATH = "dataset/train/train_data.csv"

# -----------------------------
# Load Model
# -----------------------------
if not os.path.exists(MODEL_PATH):
    st.error("❌ Model file not found")
    st.stop()

model = tf.keras.models.load_model(MODEL_PATH)

# -----------------------------
# Load Classes
# -----------------------------
if not os.path.exists(CLASSES_PATH):
    st.error("❌ Classes file not found")
    st.stop()

classes = np.load(CLASSES_PATH, allow_pickle=True)

# -----------------------------
# Load Dataset (ROBUST CSV FIX)
# -----------------------------
if not os.path.exists(DATA_PATH):
    st.error("❌ Dataset file not found")
    st.stop()

df = pd.read_csv(
    DATA_PATH,
    engine="python",        # handles irregular CSV
    on_bad_lines="skip"     # skips corrupted rows
)

df.columns = df.columns.str.lower()

# -----------------------------
# Prescription Knowledge Base
# -----------------------------
PRESCRIPTION_DB = {
    "Baclofen": {
        "disease": "Muscle Spasm",
        "description": "Used to relieve muscle stiffness and pain",
        "side_effects": "Drowsiness, dizziness, weakness",
        "dosage": "As prescribed by physician"
    },
    "Paracetamol": {
        "disease": "Fever and Pain",
        "description": "Reduces fever and mild to moderate pain",
        "side_effects": "Nausea, liver issues (overdose)",
        "dosage": "500mg – 650mg, 2–3 times/day"
    }
}

# -----------------------------
# Image Upload (IMAGE ONLY)
# -----------------------------
uploaded = st.file_uploader(
    "📤 Upload Prescription Image",
    type=["jpg", "jpeg", "png"],
    help="Only image files are allowed. CSV files are not accepted."
)

if uploaded is not None:

    # Validate file type again (extra safety)
    if uploaded.type not in ["image/jpeg", "image/png"]:
        st.error("❌ Invalid file type. Please upload a JPG or PNG image.")
        st.stop()

    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded Prescription Image", use_container_width=True)

    # -----------------------------
    # Image Preprocessing
    # -----------------------------
    img = image.resize((128, 128))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    if st.button("🔍 Predict Medicine"):
        pred = model.predict(img)
        idx = int(np.argmax(pred))
        medicine = str(classes[idx])
        confidence = float(pred[0][idx]) * 100

        # -----------------------------
        # Prediction Output
        # -----------------------------
        st.success(f"💊 *Medicine:* {medicine}")
        st.info(f"📊 *Confidence:* {confidence:.2f}%")

        # -----------------------------
        # Prescription Details
        # -----------------------------
        details = PRESCRIPTION_DB.get(medicine)

        if details:
            st.subheader("🩺 Disease")
            st.write(details["disease"])

            st.subheader("📄 Description")
            st.write(details["description"])

            st.subheader("⚠ Side Effects")
            st.write(details["side_effects"])

            st.subheader("💊 Prescription / Dosage")
            st.write(details["dosage"])
        else:
            st.warning("No prescription details available for this medicine.")


# -----------------------------
# Medical Disclaimer
# -----------------------------
st.warning(
    "⚠ This application is for *educational purposes only*. "
    "Please consult a licensed medical professional before taking any medication."
)

