"""
Quick test: run prediction on a test image (no webcam/browser needed).
Usage:  python test_predict.py [path/to/image.jpg]
"""

import sys
import os
import cv2

MODEL_PATH = "models/face_model.h5"

if not os.path.exists(MODEL_PATH):
    print(f"[ERROR] {MODEL_PATH} not found. Train first.")
    sys.exit(1)

from utils.emotion_detector import EmotionDetector

detector = EmotionDetector(MODEL_PATH)

# Default to a generated test image if no arg
if len(sys.argv) < 2:
    print("[INFO] No image path given — creating a synthetic test face image.")
    import numpy as np
    img = np.full((200, 200, 3), 180, dtype="uint8")
    cv2.circle(img, (100, 100), 70, (220, 180, 140), -1)
    cv2.circle(img, (80,  90),  10, (0, 0, 0), -1)
    cv2.circle(img, (120, 90),  10, (0, 0, 0), -1)
    cv2.ellipse(img, (100, 125), (30, 15), 0, 0, 180, (0, 0, 0), 2)
    test_path = "/tmp/test_face.jpg"
    cv2.imwrite(test_path, img)
    img_path = test_path
else:
    img_path = sys.argv[1]

print(f"[INFO] Analysing: {img_path}")

with open(img_path, "rb") as f:
    img_bytes = f.read()

frame, results = detector.process_image_bytes(img_bytes)

print(f"\n[RESULT] Faces detected: {len(results)}")
for i, r in enumerate(results):
    print(f"  Face {i+1}: {r['emoji']} {r['emotion']} ({r['confidence']*100:.1f}%)")
    for label, prob in sorted(r["all_probs"].items(), key=lambda x: -x[1]):
        bar = "█" * int(prob * 20)
        print(f"    {label:10s} {bar:<20s} {prob*100:5.1f}%")

out_path = "/tmp/annotated_result.jpg"
cv2.imwrite(out_path, frame)
print(f"\n[INFO] Annotated image saved to: {out_path}")
