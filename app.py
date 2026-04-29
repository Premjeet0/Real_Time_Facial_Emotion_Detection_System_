"""
Emotion Detection Web App — Flask backend
==========================================
Routes
------
GET  /                  → Main UI
GET  /video_feed        → MJPEG stream (webcam, server-side only)
POST /predict           → Upload image → JSON emotion result
GET  /health            → Health check
GET  /model_status      → Whether model file is present
"""

import io
import os
import time
import logging
import base64
import threading

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request
from flask_cors import CORS

from utils.emotion_detector import EmotionDetector

# ─── Logging ───────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

# ─── App Setup ─────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

detector = EmotionDetector(model_path="models/face_model.h5")

# ─── Webcam Stream (server-side, for local demo) ───────────────────────────
class VideoCamera:
    """Thread-safe webcam wrapper for MJPEG streaming."""

    def __init__(self):
        self._cap   = None
        self._lock  = threading.Lock()
        self._frame = None
        self._running = False

    def start(self):
        with self._lock:
            if self._running:
                return
            self._cap = cv2.VideoCapture(0)
            if not self._cap.isOpened():
                logger.warning("No webcam found — /video_feed unavailable.")
                return
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self._running = True
            t = threading.Thread(target=self._capture_loop, daemon=True)
            t.start()
            logger.info("Webcam capture thread started.")

    def _capture_loop(self):
        while self._running:
            ret, frame = self._cap.read()
            if ret:
                with self._lock:
                    self._frame = frame
            time.sleep(0.03)  # ~30 fps cap

    def get_frame(self) -> bytes | None:
        with self._lock:
            if self._frame is None:
                return None
            frame = self._frame.copy()

        try:
            annotated, _ = detector.process_frame(frame)
        except Exception:
            annotated = frame

        _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes()

    def stop(self):
        self._running = False
        if self._cap:
            self._cap.release()


camera = VideoCamera()


def _mjpeg_generator():
    camera.start()
    while True:
        frame_bytes = camera.get_frame()
        if frame_bytes is None:
            time.sleep(0.05)
            continue
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes
            + b"\r\n"
        )


# ─── Routes ────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", model_ready=detector.model_ready)


@app.route("/video_feed")
def video_feed():
    """MJPEG stream — only works when running locally with a webcam."""
    return Response(
        _mjpeg_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accept an image (multipart file OR base64 JSON) and return emotion JSON.

    Multipart: field name = 'image'
    JSON:      { "image": "<base64 string>" }
    """
    try:
        if not detector.model_ready:
            return jsonify({"error": "Model not found. Train first or add face_model.h5."}), 503

        # ── decode input ────────────────────────────────────────────────
        if "image" in request.files:
            img_bytes = request.files["image"].read()
        elif request.is_json and "image" in request.json:
            b64 = request.json["image"]
            # Strip data-URL prefix if present
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            img_bytes = base64.b64decode(b64)
        else:
            return jsonify({"error": "No image provided."}), 400

        # ── run detection ───────────────────────────────────────────────
        annotated_frame, results = detector.process_image_bytes(img_bytes)

        # Encode annotated image back to base64
        _, buf = cv2.imencode(".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        annotated_b64 = base64.b64encode(buf.tobytes()).decode()

        return jsonify({
            "success":        True,
            "faces_detected": len(results),
            "results":        results,
            "annotated_image": f"data:image/jpeg;base64,{annotated_b64}",
        })

    except Exception as exc:
        logger.exception("Error in /predict")
        return jsonify({"error": str(exc)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_ready": detector.model_ready})


@app.route("/model_status")
def model_status():
    return jsonify({
        "model_ready": detector.model_ready,
        "model_path":  detector.model_path,
    })


# ─── Entry Point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    logger.info("Starting Emotion Detection App on port %d …", port)
    app.run(host="0.0.0.0", port=port, debug=debug, threaded=True)
