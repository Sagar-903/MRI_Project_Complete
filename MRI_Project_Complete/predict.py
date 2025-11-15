import io
from pathlib import Path
import numpy as np
from PIL import Image
from cryptography.fernet import Fernet
import tensorflow as tf

BASE = Path(__file__).parent.resolve()
MODEL_PATH = BASE / "model_demo.h5"
KEY_PATH = BASE / "f_key.key"

CLASS_NAMES = sorted([p.name for p in (BASE/"dataset"/"raw").iterdir() if p.is_dir()]) if (BASE/"dataset"/"raw").exists() else sorted([p.name for p in (BASE/"dataset"/"encrypted").iterdir() if p.is_dir()])

IMG_SIZE = (150,150)

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model file not found. Train model first (train.py).")
    return tf.keras.models.load_model(MODEL_PATH)

def load_image(path_or_bytes, encrypted=False):
    if encrypted:
        key = KEY_PATH.read_bytes()
        fernet = Fernet(key)
        dec = fernet.decrypt(path_or_bytes)
        img = Image.open(io.BytesIO(dec)).convert("RGB").resize(IMG_SIZE)
    else:
        img = Image.open(path_or_bytes).convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(img)/255.0
    return np.expand_dims(arr, 0)

def predict_from_enc_file(enc_path):
    model = load_model()
    key = KEY_PATH.read_bytes()
    fernet = Fernet(key)
    enc = enc_path.read_bytes()
    x = load_image(enc, encrypted=True)
    preds = model.predict(x)
    idx = int(preds.argmax())
    return CLASS_NAMES[idx], float(preds[0,idx])

if __name__ == "__main__":
    # demo: pick first encrypted file
    enc_dir = BASE/"dataset"/"encrypted"
    first = None
    for cls in enc_dir.iterdir():
        if cls.is_dir():
            for f in cls.iterdir():
                if f.suffix == ".enc":
                    first = f
                    break
        if first:
            break
    if not first:
        print("No encrypted file found. Encrypt images first.")
    else:
        label, score = predict_from_enc_file(first)
        print("Predicted:", label, "score:", score)
