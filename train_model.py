"""
Train CNN model on FER2013 dataset.

Usage:
    1. Download FER2013: https://www.kaggle.com/datasets/msambare/fer2013
    2. Place fer2013.csv in the project root
    3. Run: python train_model.py
"""

import numpy as np
import pandas as pd
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense,
    Dropout, BatchNormalization
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ─── Config ────────────────────────────────────────────────────────────────
IMG_SIZE   = 48
NUM_CLASSES = 7
BATCH_SIZE  = 64
EPOCHS      = 50
CSV_PATH    = "fer2013.csv"
MODEL_PATH  = "models/face_model.h5"

LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# ─── Load Dataset ──────────────────────────────────────────────────────────
def load_fer2013(csv_path: str):
    print(f"[INFO] Loading dataset from {csv_path} ...")
    df = pd.read_csv(csv_path)

    pixels = df["pixels"].tolist()
    images = []
    for pixel_seq in pixels:
        face = np.array(pixel_seq.split(), dtype="float32")
        face = face.reshape(IMG_SIZE, IMG_SIZE, 1) / 255.0
        images.append(face)

    X = np.array(images)
    y = to_categorical(df["emotion"].values, num_classes=NUM_CLASSES)

    train_mask = df["Usage"] == "Training"
    val_mask   = df["Usage"] == "PublicTest"

    X_train, y_train = X[train_mask], y[train_mask]
    X_val,   y_val   = X[val_mask],   y[val_mask]

    print(f"[INFO] Train samples : {len(X_train)}")
    print(f"[INFO] Val   samples : {len(X_val)}")
    return X_train, y_train, X_val, y_val


# ─── Model Architecture ────────────────────────────────────────────────────
def build_model() -> Sequential:
    model = Sequential([
        # Block 1
        Conv2D(32, (3, 3), activation="relu", padding="same",
               input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        # Block 2
        Conv2D(64, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        # Block 3
        Conv2D(128, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        # Classifier
        Flatten(),
        Dense(256, activation="relu"),
        BatchNormalization(),
        Dropout(0.5),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(NUM_CLASSES, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()
    return model


# ─── Train ─────────────────────────────────────────────────────────────────
def train():
    if not os.path.exists(CSV_PATH):
        print(f"[ERROR] {CSV_PATH} not found.")
        print("Download FER2013 from https://www.kaggle.com/datasets/msambare/fer2013")
        return

    os.makedirs("models", exist_ok=True)

    X_train, y_train, X_val, y_val = load_fer2013(CSV_PATH)

    # Data augmentation
    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
    )

    model = build_model()

    callbacks = [
        ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor="val_accuracy", verbose=1),
        EarlyStopping(patience=10, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1),
    ]

    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        callbacks=callbacks,
        steps_per_epoch=len(X_train) // BATCH_SIZE,
    )

    print(f"\n[INFO] Model saved to {MODEL_PATH}")
    print(f"[INFO] Best val accuracy: {max(history.history['val_accuracy']):.4f}")


if __name__ == "__main__":
    train()
