# ◉ EmoSense — Real-Time Emotion Detection

> A production-grade deep learning web app that detects faces and classifies 7 emotions in real time using CNN + OpenCV + Flask.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-3.0-black?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9-green?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)

---

## 🎯 Features

- **Live webcam** stream with real-time emotion overlay (browser-based capture → server inference)
- **Image upload** mode — works on any deployment platform (no webcam required)
- **7 emotion classes**: Angry · Disgust · Fear · Happy · Sad · Surprise · Neutral
- **Multi-face detection**: tracks and labels every face in the frame
- **Confidence bars**: per-class probability breakdown
- **Standalone OpenCV demo**: `local_webcam.py` for desktop/viva demos
- **Production-ready**: Gunicorn, CORS, error handling, FPS optimisation

---

## 📁 Project Structure

```
emotion-detection/
│
├── app.py                  ← Flask web application (main entry)
├── train_model.py          ← CNN training script (FER2013)
├── local_webcam.py         ← Standalone OpenCV demo (no browser needed)
├── test_predict.py         ← Quick CLI test
├── requirements.txt
├── Procfile                ← Heroku / Render deployment
│
├── utils/
│   ├── __init__.py
│   └── emotion_detector.py ← Core detection + inference logic
│
├── models/
│   └── face_model.h5       ← Trained CNN (add after training)
│
├── templates/
│   └── index.html          ← Main UI
│
└── static/
    ├── css/style.css
    └── js/app.js
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/<your-username>/emotion-detection.git
cd emotion-detection

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get the FER2013 Dataset

Download from Kaggle: https://www.kaggle.com/datasets/msambare/fer2013

Place `fer2013.csv` in the project root.

### 3. Train the Model

```bash
python train_model.py
```

This saves `models/face_model.h5` (takes ~30 min on GPU, ~2 hrs on CPU).

### 4. Run the Web App

```bash
python app.py
```

Open **http://localhost:5000** in your browser.

### 4b. Run Standalone OpenCV Demo (for viva / local demo)

```bash
python local_webcam.py
```

Press **ESC** to quit.

---

## 🧠 Model Architecture

```
Input: 48×48 grayscale face image

Block 1: Conv2D(32) → BN → Conv2D(32) → BN → MaxPool → Dropout(0.25)
Block 2: Conv2D(64) → BN → Conv2D(64) → BN → MaxPool → Dropout(0.25)
Block 3: Conv2D(128) → BN → Conv2D(128) → BN → MaxPool → Dropout(0.25)

Classifier: Flatten → Dense(256) → BN → Dropout(0.5) → Dense(128) → Dense(7, softmax)

Optimizer: Adam · Loss: Categorical Cross-Entropy
Data Augmentation: rotation, shift, flip, zoom
```

Expected accuracy on FER2013: **~65–68%** (state of the art is ~72%).

---

## 🌐 Web Deployment

### Option 1: Render (Free tier)

1. Push to GitHub
2. Go to https://render.com → New → Web Service
3. Connect your repo
4. Set:
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `gunicorn app:app --workers 2 --timeout 120`
5. Add environment variable: `PYTHON_VERSION=3.11`

> ⚠️ **Note**: Cloud platforms cannot access your webcam. Use the **Upload Image** mode for deployed versions.

### Option 2: Heroku

```bash
heroku create your-emosense-app
git push heroku main
heroku open
```

### Option 3: Local Network (best for viva demo)

```bash
python app.py
# Access from phone/tablet: http://<your-ip>:5000
```

---

## 🔌 API Reference

### `POST /predict`

Accepts an image and returns emotion data.

**Multipart form:**
```bash
curl -X POST -F "image=@photo.jpg" http://localhost:5000/predict
```

**JSON (base64):**
```json
{ "image": "data:image/jpeg;base64,/9j/4AAQ..." }
```

**Response:**
```json
{
  "success": true,
  "faces_detected": 2,
  "annotated_image": "data:image/jpeg;base64,...",
  "results": [
    {
      "face_index": 0,
      "bbox": { "x": 120, "y": 80, "w": 100, "h": 100 },
      "emotion": "Happy",
      "confidence": 0.912,
      "emoji": "😊",
      "all_probs": {
        "Angry": 0.01, "Disgust": 0.005, "Fear": 0.008,
        "Happy": 0.912, "Sad": 0.02, "Surprise": 0.03, "Neutral": 0.015
      }
    }
  ]
}
```

### `GET /health`
```json
{ "status": "ok", "model_ready": true }
```

---

## 📊 Dataset

**FER2013** (Facial Expression Recognition 2013)
- 35,887 grayscale images · 48×48 pixels
- 7 classes: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
- Source: https://www.kaggle.com/datasets/msambare/fer2013

---

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| Face Detection | OpenCV Haar Cascade |
| Deep Learning | TensorFlow / Keras |
| Web Framework | Flask |
| WSGI Server | Gunicorn |
| Frontend | Vanilla JS + CSS |
| Dataset | FER2013 |

---

## 📜 License

MIT — free to use, modify, and distribute.

---

## 🙏 Acknowledgements

- FER2013 dataset — Kaggle
- OpenCV — Haar Cascade classifiers
- TensorFlow / Keras team
