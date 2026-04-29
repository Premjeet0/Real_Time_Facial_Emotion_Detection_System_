"""
Standalone Local Webcam Demo (no Flask needed)
===============================================
Run with:  python local_webcam.py
Press ESC to quit.

Requires:  trained models/face_model.h5
"""

import cv2
import numpy as np
import time
import sys
import os

# ── Ensure model exists ───────────────────────────────────────────────────
MODEL_PATH = "models/face_model.h5"
if not os.path.exists(MODEL_PATH):
    print(f"[ERROR] Model not found: {MODEL_PATH}")
    print("Run train_model.py first.")
    sys.exit(1)

import tensorflow as tf
model = tf.keras.models.load_model(MODEL_PATH)
print("[INFO] Model loaded.")

LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
COLORS = [
    (0,   0,   220),   # Angry
    (0,   140, 0  ),   # Disgust
    (128, 0,   128),   # Fear
    (0,   220, 220),   # Happy
    (220, 100, 0  ),   # Sad
    (0,   165, 255),   # Surprise
    (200, 200, 200),   # Neutral
]
EMOJIS = ["😠","🤢","😨","😊","😢","😲","😐"]

# ── Face cascade ─────────────────────────────────────────────────────────
cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ── Webcam ────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("[ERROR] Cannot open webcam.")
    sys.exit(1)

print("[INFO] Press ESC to quit.")

prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))

    for (x, y, w, h) in faces:
        crop = gray[y:y+h, x:x+w]
        crop = cv2.resize(crop, (48, 48)).astype("float32") / 255.0
        crop = crop.reshape(1, 48, 48, 1)

        probs  = model.predict(crop, verbose=0)[0]
        idx    = int(np.argmax(probs))
        label  = LABELS[idx]
        conf   = probs[idx]
        color  = COLORS[idx]

        # Bounding box
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        # Label
        text = f"{label} {conf*100:.0f}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (x, y-th-14), (x+tw+8, y), color, -1)
        cv2.putText(frame, text, (x+4, y-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        # Confidence bar
        bx, by = x, y+h+6
        bw_fill = int(w * conf)
        cv2.rectangle(frame, (bx, by), (bx+w, by+7),  (50,50,50), -1)
        cv2.rectangle(frame, (bx, by), (bx+bw_fill, by+7), color, -1)

    # FPS
    now = time.time()
    fps = 1.0 / (now - prev_time + 1e-9)
    prev_time = now
    cv2.putText(frame, f"FPS: {fps:.0f}  Faces: {len(faces)}",
                (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 120), 2)

    cv2.imshow("EmoSense — Press ESC to quit", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
print("[INFO] Done.")
