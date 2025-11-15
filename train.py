import os
import io
import random
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image, ImageOps
from cryptography.fernet import Fernet
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.utils import to_categorical, Sequence

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

BASE_DIR = Path(__file__).parent.resolve()
ENC_DIR = BASE_DIR / "dataset" / "encrypted"
RAW_DIR = BASE_DIR / "dataset" / "raw"
KEY_PATH = BASE_DIR / "f_key.key"

IMG_SIZE = (150, 150)
BATCH_SIZE = 8
EPOCHS = 5

def find_classes_and_files():
    use_encrypted = KEY_PATH.exists() and ENC_DIR.exists()
    file_list = []
    classes = []

    if use_encrypted:
        classes = sorted([p.name for p in ENC_DIR.iterdir() if p.is_dir()])
        for i, cls in enumerate(classes):
            cls_dir = ENC_DIR / cls
            for f in cls_dir.iterdir():
                if f.is_file():
                    file_list.append((f, i))
    else:
        if not RAW_DIR.exists():
            print("No data found. Please add images to dataset/raw/<class> or dataset/encrypted/<class>.")
            return [], []
        classes = sorted([p.name for p in RAW_DIR.iterdir() if p.is_dir()])
        for i, cls in enumerate(classes):
            cls_dir = RAW_DIR / cls
            for f in cls_dir.iterdir():
                if f.is_file():
                    file_list.append((f, i))

    return file_list, classes, use_encrypted

def simple_augment(pil_img):
    img = pil_img.copy()
    if random.random() < 0.5:
        img = ImageOps.mirror(img)
    if random.random() < 0.5:
        img = ImageOps.flip(img)
    angle = random.choice([0, 90, 180, 270])
    if angle:
        img = img.rotate(angle)
    return img

def ensure_min_samples_per_class(file_list, classes, min_per_class=2):
    counts = Counter([cls for _, cls in file_list])
    augmented = []
    for path, cls in file_list:
        augmented.append((path, cls, False))
    for cls_idx, cls_name in enumerate(classes):
        have = counts.get(cls_idx, 0)
        if have < min_per_class:
            existing = [p for p, c in file_list if c == cls_idx]
            if len(existing) == 0:
                print(f"Warning: class '{cls_name}' has 0 images; cannot proceed. Add images and re-run.")
                return None
            to_add = min_per_class - have
            i = 0
            while to_add > 0:
                src = existing[i % len(existing)]
                augmented.append((src, cls_idx, True))
                i += 1
                to_add -= 1
    return augmented

class EncryptedDataSequence(Sequence):
    def __init__(self, samples, classes, key_bytes=None, batch_size=BATCH_SIZE, img_size=IMG_SIZE, shuffle=True, augment=False):
        super().__init__()
        self.samples = list(samples)
        self.classes = classes
        self.key_bytes = key_bytes
        self.batch_size = batch_size
        self.img_size = img_size
        self.shuffle = shuffle
        self.augment = augment
        if self.key_bytes is not None:
            self.fernet = Fernet(self.key_bytes)
        else:
            self.fernet = None
        self.on_epoch_end()

    def __len__(self):
        return max(1, int(np.ceil(len(self.samples) / float(self.batch_size))))

    def __getitem__(self, idx):
        batch_samples = self.samples[idx * self.batch_size:(idx + 1) * self.batch_size]
        X = []
        y = []
        for path, cls_idx, aug_flag in batch_samples:
            if self.fernet is not None and path.suffix == ".enc":
                enc = path.read_bytes()
                dec = self.fernet.decrypt(enc)
                img = Image.open(io.BytesIO(dec)).convert("RGB").resize(self.img_size)
            else:
                img = Image.open(path).convert("RGB").resize(self.img_size)
            if self.augment and random.random() < 0.5:
                img = simple_augment(img)
            if aug_flag:
                img = simple_augment(img)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            X.append(arr)
            y.append(cls_idx)
        X = np.stack(X, axis=0)
        y = to_categorical(y, num_classes=len(self.classes))
        return X, y

    def on_epoch_end(self):
        if self.shuffle:
            random.shuffle(self.samples)

def build_model(input_shape=(150,150,3), num_classes=4):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(16, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(32, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer=optimizers.Adam(0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def main():
    file_list, classes, use_encrypted = find_classes_and_files()
    if not file_list:
        print("No files collected. Check dataset/raw or dataset/encrypted folders.")
        return
    print("Found classes:", classes)
    print("Found", len(file_list), "files.")
    simple_samples = [(p, c) for p, c in file_list]
    min_needed = 2
    augmented_samples = ensure_min_samples_per_class(simple_samples, classes, min_per_class=min_needed)
    if augmented_samples is None:
        return
    labels_for_split = [c for p, c, aug in augmented_samples]
    indices = list(range(len(augmented_samples)))
    try:
        train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=RANDOM_SEED, stratify=labels_for_split)
    except Exception as e:
        print("Warning: stratified split failed:", e)
        random.shuffle(indices)
        split = int(len(indices) * 0.8)
        train_idx = indices[:split]
        val_idx = indices[split:]
    train_samples = [augmented_samples[i] for i in train_idx]
    val_samples = [augmented_samples[i] for i in val_idx]
    print(f"Train samples: {len(train_samples)}, Val samples: {len(val_samples)}")
    key_bytes = KEY_PATH.read_bytes() if (KEY_PATH.exists() and ENC_DIR.exists()) else None
    train_gen = EncryptedDataSequence(train_samples, classes, key_bytes=key_bytes, batch_size=BATCH_SIZE, augment=True, shuffle=True)
    val_gen = EncryptedDataSequence(val_samples, classes, key_bytes=key_bytes, batch_size=BATCH_SIZE, augment=False, shuffle=False)
    if len(train_gen.samples) == 0 or len(val_gen.samples) == 0:
        print("Not enough data to train/validate. Add more images and re-run.")
        return
    model = build_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), num_classes=len(classes))
    model.summary()
    model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS)
    model_path = BASE_DIR / "model_demo.h5"
    model.save(model_path)
    print("Training complete. Model saved to", model_path)

if __name__ == "__main__":
    main()
