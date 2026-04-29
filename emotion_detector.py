"""
Core emotion detection logic — face detection + CNN inference.
"""

import cv2
import numpy as np
import os
import logging
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)

# Emotion labels matching FER2013 class indices
EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# Colour palette for bounding boxes (BGR)
EMOTION_COLORS = {
    "Angry":    (0,   0,   220),
    "Disgust":  (0,   140, 0  ),
    "Fear":     (128, 0,   128),
    "Happy":    (0,   220, 220),
    "Sad":      (220, 100, 0  ),
    "Surprise": (0,   165, 255),
    "Neutral":  (200, 200, 200),
}

# Emoji overlay mapping
EMOTION_EMOJI = {
    "Angry":    "😠",
    "Disgust":  "🤢",
    "Fear":     "😨",
    "Happy":    "😊",
    "Sad":      "😢",
    "Surprise": "😲",
    "Neutral":  "😐",
}


class EmotionDetector:
    """
    Wraps Haar-cascade face detection and CNN emotion inference.
    Lazy-loads the TF model on first use so Flask starts fast.
    """

    def __init__(self, model_path: str = "models/face_model.h5"):
        self.model_path = model_path
        self._model = None

        # Haar cascade (ships with OpenCV — no download needed)
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise RuntimeError("Failed to load Haar cascade XML.")

    # ── Model (lazy load) ──────────────────────────────────────────────────
    @property
    def model(self):
        if self._model is None:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(
                    f"Model not found at '{self.model_path}'. "
                    "Run train_model.py first, or place a pre-trained face_model.h5 in /models."
                )
            import tensorflow as tf
            logger.info("Loading TF model from %s …", self.model_path)
            self._model = tf.keras.models.load_model(self.model_path)
            logger.info("Model loaded.")
        return self._model

    @property
    def model_ready(self) -> bool:
        return os.path.exists(self.model_path)

    # ── Inference ──────────────────────────────────────────────────────────
    def predict_emotion(self, face_gray: np.ndarray) -> Tuple[str, float, List[float]]:
        """
        Args:
            face_gray: Grayscale crop of a face (any size).
        Returns:
            (emotion_label, confidence, all_probabilities)
        """
        face = cv2.resize(face_gray, (48, 48)).astype("float32") / 255.0
        face = face.reshape(1, 48, 48, 1)
        probs = self.model.predict(face, verbose=0)[0]
        idx   = int(np.argmax(probs))
        return EMOTION_LABELS[idx], float(probs[idx]), probs.tolist()

    # ── Frame-level processing ─────────────────────────────────────────────
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[dict]]:
        """
        Detect faces and annotate frame in-place.

        Returns:
            annotated frame, list of face dicts with emotion data
        """
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        results = []
        for i, (x, y, w, h) in enumerate(faces):
            face_crop = gray[y: y + h, x: x + w]
            try:
                label, confidence, probs = self.predict_emotion(face_crop)
            except Exception as exc:
                logger.warning("Prediction error for face %d: %s", i, exc)
                continue

            color = EMOTION_COLORS.get(label, (255, 255, 255))

            # Bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # Label background pill
            text      = f"{label}  {confidence * 100:.0f}%"
            font      = cv2.FONT_HERSHEY_SIMPLEX
            font_scale= 0.7
            thickness = 2
            (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            cv2.rectangle(frame, (x, y - th - 12), (x + tw + 8, y), color, -1)
            cv2.putText(frame, text, (x + 4, y - 6), font, font_scale, (255, 255, 255), thickness)

            # Confidence bar (drawn below bounding box)
            bar_x, bar_y = x, y + h + 6
            bar_w = int(w * confidence)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + w, bar_y + 6), (50, 50, 50), -1)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 6), color, -1)

            results.append({
                "face_index": i,
                "bbox":       {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
                "emotion":    label,
                "confidence": round(confidence, 4),
                "emoji":      EMOTION_EMOJI.get(label, ""),
                "all_probs":  {EMOTION_LABELS[j]: round(float(p), 4) for j, p in enumerate(probs)},
            })

        # FPS / face-count overlay
        faces_txt = f"Faces: {len(faces)}"
        cv2.putText(frame, faces_txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 120), 2)

        return frame, results

    # ── Image-upload path (no webcam) ──────────────────────────────────────
    def process_image_bytes(self, img_bytes: bytes) -> Tuple[np.ndarray, List[dict]]:
        arr   = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode image bytes.")
        return self.process_frame(frame)
