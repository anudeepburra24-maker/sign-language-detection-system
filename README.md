# SignVision AI — Sign Language Detection System

A full-stack **Sign Language Detection System** built with **Python, Flask, OpenCV, MediaPipe, and Scikit-learn**. It recognizes American Sign Language (ASL) hand gestures from a live webcam feed, uploaded images, or uploaded videos, and converts recognized gestures into readable English sentences.

---

## Features

- **User Authentication**: Registration, login, logout, PBKDF2 password hashing, CSRF protection, and JSON-based user storage.
- **Personal Dashboard**: Session counts, recognized sign totals, model status, recent detection history, and quick-launch cards.
- **Real-Time Webcam Detection**: Browser `MediaDevices` webcam streaming with live MediaPipe hand landmark visualization, multi-frame stabilization, confidence meter, and sentence builder (`Space`, `Backspace`, punctuation, `Copy`, `Clear`, `Save to History`).
- **Image Detection**: Upload `JPG`, `JPEG`, or `PNG` images to view hand landmarks, predicted sign, and confidence score.
- **Video Detection**: Upload `MP4`, `AVI`, or `MOV` videos for frame-by-frame gesture recognition and sentence generation.
- **Detection History**: View, inspect, delete individual records, or clear all history per user.
- **Machine Learning Pipeline**: Genuine `StandardScaler` + `RandomForestClassifier` trained on 63-D wrist-relative, scale-normalized MediaPipe hand landmarks (`21 landmarks × 3 coordinates`).

---

## Dataset & Model Training

- **Dataset**: Public ASL MediaPipe hand landmark dataset normalized into `data/dataset/hand_landmarks.csv` (63,673 samples across 28 classes: `A–Z`, `del`, `space`).
- **Custom Data Collection**: Run `python models/collect_data.py` to record your own webcam hand gesture samples into `data/dataset/hand_landmarks.csv`.
- **Image Folder Extraction**: Place labeled images under `data/dataset/images/<LABEL>/*.jpg` and run:
  ```powershell
  python models/train_model.py --extract-images
  ```
- **Train Model**:
  ```powershell
  python models/train_model.py
  ```

---

## Setup & Running Locally (VS Code on Windows PowerShell)

1. **Open the project folder** in VS Code.
2. **Create a virtual environment** (Python 3.13 recommended for MediaPipe 0.10.30+):
   ```powershell
   python -m venv venv
   ```
3. **Activate the virtual environment**:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
4. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
5. **Train the machine learning model**:
   ```powershell
   python models/train_model.py
   ```
6. **Start the Flask application**:
   ```powershell
   python app.py
   ```
7. **Open in your browser**:
   `http://127.0.0.1:5000`

---

## Running Automated Tests

```powershell
pytest -v
```

---

## Deploying to Render

This project is pre-configured for **Render** Linux Web Services using Python **3.13.1** (`.python-version`), `opencv-python-headless`, `gunicorn`, and `ProxyFix` for HTTPS.

### 1. Repository & Model Notes
- **Excluded from Git:** `venv/`, `__pycache__/`, `.env`, uploaded files, and the 45 MB training dataset (`data/dataset/*.csv`) are excluded via `.gitignore`.
- **Included for Inference:** `models/trained_model.pkl` (~150.7 MB) and `models/hand_landmarker.task` (~7.8 MB) are required at runtime. Because `trained_model.pkl` exceeds GitHub's standard 100 MB file limit, track it with **Git LFS** before pushing to GitHub:
  ```bash
  git lfs install
  git lfs track "models/trained_model.pkl"
  git add .gitattributes models/trained_model.pkl
  ```

### 2. Render Web Service Settings
- **Runtime:** Python 3 (Render reads `.python-version` -> `3.13.1`)
- **Build Command:**
  ```bash
  pip install -r requirements.txt
  ```
- **Start Command:**
  ```bash
  gunicorn app:app --bind 0.0.0.0:$PORT
  ```
  *(Recommended for low-memory instances and JSON storage consistency: `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4`)*
- **Environment Variables (Render Dashboard -> Environment):**
  - `SECRET_KEY`: Set a strong random secret string (e.g., generated via `python -c "import secrets; print(secrets.token_hex(32))"`).
  - `RENDER`: `true` (automatically set by Render; enables `SESSION_COOKIE_SECURE=True` over HTTPS).

### 3. Webcam Access & HTTPS
- Render automatically serves your app over `https://<your-service>.onrender.com`, which satisfies browser security requirements for `navigator.mediaDevices.getUserMedia()`.

### 4. JSON Storage & Persistence Limitation on Render
- This app stores users (`data/users.json`), detection history (`data/history.json`), and uploads (`static/uploads/`) on the local filesystem.
- **Render's default filesystem is ephemeral:** data written at runtime is reset whenever the service restarts, redeploys, or spins down on the free tier. For persistent production storage, attach a **Render Persistent Disk** mounted at `/opt/render/project/src/data` or migrate `utils/storage.py` to a managed database (e.g., PostgreSQL).

