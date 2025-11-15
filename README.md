# MRI Project - Complete Production Demo

**Contents**:
- `dataset/raw/<class>/*.png`  — sample raw images (synthetic)
- `dataset/encrypted/<class>/*.enc` — encrypted files (created with `f_key.key`)
- `f_key.key` — Fernet key used to encrypt dataset/encrypted
- `encrypt_images.py` — script to encrypt raw images
- `decrypt_images.py` — script to decrypt .enc files to dataset/decrypted/
- `train.py` — robust training script (reads encrypted files on-the-fly)
- `predict.py` — load saved model and predict on an encrypted file
- `app_streamlit.py` — Streamlit GUI for encryption / training / prediction demo
- `requirements.txt` — Python packages to install

## Quick start (local machine)

1. Create a Python virtual environment (recommended):
   ```bash
   python -m venv venv
   venv\Scripts\activate       # Windows
   source venv/bin/activate      # macOS / Linux
   ```

2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```

3. Inspect dataset (raw images are in `dataset/raw/<class>`).

4. Encrypt (optional — the project already contains encrypted samples):
   ```bash
   python encrypt_images.py
   ```

5. Train the demo model (reads encrypted images and decrypts on-the-fly):
   ```bash
   python train.py
   ```

6. Run Streamlit GUI:
   ```bash
   streamlit run app_streamlit.py
   ```

## Notes
- The included dataset is synthetic and small — replace `dataset/raw` with your real MRI images for meaningful results.
- `train.py` is configured for demo (few epochs, small model). Adjust batch size / epochs for real training.
- Keep `f_key.key` safe if you want to reproduce decryptions.

