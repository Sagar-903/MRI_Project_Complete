from cryptography.fernet import Fernet
from pathlib import Path
import sys

BASE_DIR = Path(__file__).parent.resolve()
RAW_DIR = BASE_DIR / "dataset" / "raw"
ENC_DIR = BASE_DIR / "dataset" / "encrypted"
KEY_PATH = BASE_DIR / "f_key.key"
DEFAULT_CLASSES = ["class0", "class1", "class2", "class3"]

def create_key(key_path=KEY_PATH):
    key = Fernet.generate_key()
    with open(key_path, "wb") as f:
        f.write(key)
    print("Saved key to", key_path)
    return key

def encrypt_file(file_path, save_path, key):
    fernet = Fernet(key)
    with open(file_path, "rb") as f:
        data = f.read()
    encrypted = fernet.encrypt(data)
    with open(save_path, "wb") as f:
        f.write(encrypted)

def encrypt_all(raw_dir=RAW_DIR, enc_dir=ENC_DIR, key=None):
    if key is None:
        raise ValueError("Key cannot be None")

    if not raw_dir.exists():
        print(f"Raw dataset folder not found at:\\n  {raw_dir}")
        print("Creating skeleton folders so you can add images.")
        for cls in DEFAULT_CLASSES:
            (raw_dir / cls).mkdir(parents=True, exist_ok=True)
        print("Skeleton created. Add images and re-run.")
        sys.exit(1)

    enc_dir.mkdir(parents=True, exist_ok=True)
    any_encrypted = False
    for cls in raw_dir.iterdir():
        if cls.is_dir():
            class_enc_dir = enc_dir / cls.name
            class_enc_dir.mkdir(exist_ok=True)
            for img_file in cls.iterdir():
                if img_file.is_file():
                    save_path = class_enc_dir / (img_file.stem + ".enc")
                    encrypt_file(img_file, save_path, key)
                    print(f"Encrypted: {img_file} -> {save_path}")
                    any_encrypted = True
    if any_encrypted:
        print("Encryption complete. Encrypted files are in dataset/encrypted/")
    else:
        print("No images found to encrypt.")

if __name__ == "__main__":
    key = create_key()
    encrypt_all(key=key)
