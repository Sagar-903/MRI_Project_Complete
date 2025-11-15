# app_streamlit.py
"""
Streamlit app for Major Project: MRI image classification with encrypted images.
Features:
 - Load model cnn_encrypted_mri.h5
 - Load Fernet key f_key.key (to decrypt .enc files)
 - Upload encrypted .enc files or raw images (jpg/png)
 - Optional: save uploaded raw image as encrypted (button)
 - Predict class and show class probabilities + image preview
"""

import io
import os
from pathlib import Path
import base64
from cryptography.fernet import Fernet
from PIL import Image
import numpy as np
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt

# ---------- Config ----------
MODEL_PATH = "cnn_encrypted_mri.h5"
KEY_PATH = "f_key.key"
ENC_DIR = Path("dataset/encrypted")  # optional, used to infer classes if present
IMAGE_SIZE = (150, 150)              # must match training IMAGE_SIZE
# ----------------------------

st.set_page_config(page_title="MRI Classifier (Encrypted data)", layout="centered")

st.title("Major Project — MRI Classifier (Encrypted Data Support)")
st.write("Upload a *.enc (encrypted) file or a raw image (jpg/png). The app will decrypt (if needed), preprocess and classify using the saved model.")

# ----------------- Helper functions -----------------
@st.cache_resource
def load_model_safe(path):
    if not Path(path).exists():
        return None
    try:
        model = tf.keras.models.load_model(path)
        return model
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return None

def load_key(path):
    p = Path(path)
    if not p.exists():
        return None
    return p.read_bytes()

def decrypt_bytes(token_bytes, key_bytes):
    f = Fernet(key_bytes)
    return f.decrypt(token_bytes)

def preprocess_image_from_pil(img_pil, target_size=IMAGE_SIZE):
    img = img_pil.convert("RGB").resize(target_size)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

def infer_classes_from_encrypted_folder(enc_dir=ENC_DIR):
    if not enc_dir.exists() or not enc_dir.is_dir():
        return []
    classes = [p.name for p in enc_dir.iterdir() if p.is_dir()]
    classes.sort()
    return classes

def plot_probabilities(probs, class_names):
    fig, ax = plt.subplots()
    y_pos = np.arange(len(class_names))
    ax.barh(y_pos, probs, align='center')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(class_names)
    ax.invert_yaxis()
    ax.set_xlabel("Probability")
    ax.set_xlim([0,1])
    st.pyplot(fig)

def save_encrypted_bytes(raw_image_bytes, out_path, key_bytes):
    f = Fernet(key_bytes)
    token = f.encrypt(raw_image_bytes)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(token)
    return out_path

def show_image_bytes(bytes_img):
    st.image(bytes_img, use_column_width=False)

# ----------------- Load assets -----------------
st.sidebar.header("Settings / files")
st.sidebar.write("Model and key file locations (project root).")

model = load_model_safe(MODEL_PATH)
if model is None:
    st.sidebar.error(f"Model not found at {MODEL_PATH}. Place your trained model file there.")
else:
    st.sidebar.success("Model loaded.")

key_bytes = None
if Path(KEY_PATH).exists():
    try:
        key_bytes = load_key(KEY_PATH)
        st.sidebar.success("Encryption key loaded (f_key.key).")
    except Exception as e:
        st.sidebar.error("Failed to read f_key.key: " + str(e))
else:
    st.sidebar.warning("No f_key.key found. Encrypted (.enc) uploads will not be accepted until you provide the key file.")

# Attempt to infer classes automatically from dataset/encrypted if present
inferred_classes = infer_classes_from_encrypted_folder()
classes_input = None
if inferred_classes:
    st.sidebar.info("Found classes from dataset/encrypted/")
    classes = inferred_classes
else:
    st.sidebar.info("No dataset/encrypted/ directory found or empty.")
    default_text = "class0,class1,class2,class3"
    classes_text = st.sidebar.text_input("Enter comma-separated class names (order matters):", value=default_text)
    classes = [c.strip() for c in classes_text.split(",") if c.strip()]

st.write("Detected classes:", classes)

# ----------------- File upload UI -----------------
st.header("Upload and Predict")

col1, col2 = st.columns(2)

with col1:
    uploaded_file = st.file_uploader("Upload a single file (.enc or image file jpg/png)", type=["enc","jpg","jpeg","png"], accept_multiple_files=False)
    decrypt_and_predict_btn = st.button("Decrypt & Predict / Predict")
with col2:
    uploaded_key = st.file_uploader("(Optional) Upload a f_key.key file (if you don't have it in project root)", type=["key"], accept_multiple_files=False)
    if uploaded_key is not None:
        try:
            kb = uploaded_key.read()
            # save uploaded key to KEY_PATH (overwrite existing)
            Path(KEY_PATH).write_bytes(kb)
            key_bytes = kb
            st.success("Uploaded key saved as f_key.key in project root.")
        except Exception as e:
            st.error("Failed to save uploaded key: " + str(e))

st.markdown("---")
st.write("Or pick an encrypted file already inside `dataset/encrypted/` (if present) for quick test:")

# List small sample of encrypted files from disk if available
sample_encs = []
if Path("dataset/encrypted").exists():
    for cls in Path("dataset/encrypted").iterdir():
        if cls.is_dir():
            for f in cls.glob("*.enc"):
                sample_encs.append(str(f))
                if len(sample_encs) >= 8:
                    break
        if len(sample_encs) >= 8:
            break

if sample_encs:
    selected_disk = st.selectbox("Choose an existing encrypted .enc file (optional):", options=[""] + sample_encs)
else:
    selected_disk = ""

# ----------------- Prediction flow -----------------
def run_prediction_on_bytes(image_bytes, model, classes):
    # image_bytes: raw image bytes (jpeg/png)
    try:
        pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        st.error("Failed to open image bytes: " + str(e))
        return
    st.image(pil, caption="Input image", use_column_width=False)
    inp = preprocess_image_from_pil(pil, IMAGE_SIZE)
    preds = model.predict(inp)
    probs = preds[0].tolist()
    # reorder classes if needed: assumes classes list order matches training
    st.write("Predicted probabilities:")
    plot_probabilities(probs, classes)
    top_idx = int(np.argmax(probs))
    st.success(f"Predicted class: **{classes[top_idx]}** with probability {probs[top_idx]:.4f}")
    return probs, top_idx

if decrypt_and_predict_btn:
    if model is None:
        st.error("Model not loaded. Cannot predict.")
    else:
        # choose source: uploaded_file > selected_disk
        if uploaded_file is None and not selected_disk:
            st.error("No file selected. Upload a file or choose an existing encrypted file.")
        else:
            # if selected_disk is chosen, read from disk
            if selected_disk and not uploaded_file:
                p = Path(selected_disk)
                try:
                    token_bytes = p.read_bytes()
                except Exception as e:
                    st.error("Failed to read selected disk file: " + str(e))
                    token_bytes = None
                if token_bytes is not None:
                    if key_bytes is None:
                        st.error("No encryption key loaded. Cannot decrypt selected .enc file.")
                    else:
                        try:
                            raw = decrypt_bytes(token_bytes, key_bytes)
                            run_prediction_on_bytes(raw, model, classes)
                        except Exception as e:
                            st.error("Decryption failed: " + str(e))
            else:
                # user uploaded a file
                name = uploaded_file.name
                ext = name.split(".")[-1].lower()
                data = uploaded_file.read()
                if ext == "enc":
                    if key_bytes is None:
                        st.error("No encryption key loaded. Upload or place f_key.key in project root.")
                    else:
                        try:
                            raw = decrypt_bytes(data, key_bytes)
                            run_prediction_on_bytes(raw, model, classes)
                        except Exception as e:
                            st.error("Decryption failed: " + str(e))
                else:
                    # raw image (jpg/png)
                    run_prediction_on_bytes(data, model, classes)

# ----------------- Optional: save uploaded raw image as encrypted -----------------
st.markdown("---")
st.header("Optional: Encrypt and save a raw image to dataset/encrypted/<class>/")
st.write("Choose a raw image file (jpg/png) and pick a target class folder name (existing or new). This will encrypt the image using f_key.key and save it on disk.")

raw_to_encrypt = st.file_uploader("Select raw image to encrypt (jpg/png)", type=["jpg","jpeg","png"], key="encrypt_upload", accept_multiple_files=False)
target_class = st.text_input("Target class folder name (e.g., glioma):", value="new_class")
encrypt_button = st.button("Encrypt & Save")

if encrypt_button:
    if raw_to_encrypt is None:
        st.error("Please select a raw image file to encrypt.")
    else:
        if key_bytes is None:
            st.error("Encryption key not loaded. Place f_key.key in project root or upload it in sidebar.")
        else:
            try:
                raw_bytes = raw_to_encrypt.read()
                out_path = Path("dataset/encrypted") / target_class / (raw_to_encrypt.name + ".enc")
                save_encrypted_bytes(raw_bytes, out_path, key_bytes)
                st.success(f"Saved encrypted file: {out_path}")
            except Exception as e:
                st.error("Failed to encrypt & save: " + str(e))

# ----------------- Footer / help -----------------
st.markdown("---")
st.info("Notes: Keep f_key.key private. Predictions assume the class ordering matches the class order used during training. If classes are incorrectly ordered, edit the comma-separated list of classes in the sidebar.")
