from cryptography.fernet import Fernet
from pathlib import Path

BASE_DIR = Path(__file__).parent.resolve()
ENC_DIR = BASE_DIR / "dataset" / "encrypted"
DEC_DIR = BASE_DIR / "dataset" / "decrypted"
KEY_PATH = BASE_DIR / "f_key.key"

def load_key(key_path=KEY_PATH):
    with open(key_path, "rb") as f:
        return f.read()

def decrypt_file(enc_path, save_path, key):
    fernet = Fernet(key)
    with open(enc_path, "rb") as f:
        data = f.read()
    decrypted = fernet.decrypt(data)
    with open(save_path, "wb") as f:
        f.write(decrypted)

def decrypt_all(enc_dir=ENC_DIR, dec_dir=DEC_DIR, key=None):
    if key is None:
        raise ValueError("Key cannot be None")
    if not enc_dir.exists():
        print("Encrypted directory not found:", enc_dir)
        return
    dec_dir.mkdir(parents=True, exist_ok=True)
    for cls in enc_dir.iterdir():
        if cls.is_dir():
            class_dec_dir = dec_dir / cls.name
            class_dec_dir.mkdir(exist_ok=True)
            for enc_file in cls.iterdir():
                if enc_file.is_file():
                    save_path = class_dec_dir / (enc_file.stem + ".png")
                    decrypt_file(enc_file, save_path, key)
    print("Decryption complete. Decrypted images are in", dec_dir)

if __name__ == "__main__":
    key = load_key()
    decrypt_all(key=key)
