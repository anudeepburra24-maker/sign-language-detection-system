import os
from datetime import timedelta

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


class Config:
    """Application configuration for the Sign Language Detection System."""

    SECRET_KEY = os.environ.get("SECRET_KEY") or "dev-sign-lang-secret-key-change-in-prod"
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.environ.get("RENDER", "").lower() == "true"
    PERMANENT_SESSION_LIFETIME = timedelta(hours=6)

    # Data & model paths
    DATA_DIR = os.path.join(BASE_DIR, "data")
    USERS_FILE = os.path.join(DATA_DIR, "users.json")
    HISTORY_FILE = os.path.join(DATA_DIR, "history.json")
    DATASET_DIR = os.path.join(DATA_DIR, "dataset")
    LANDMARKS_CSV = os.path.join(DATASET_DIR, "hand_landmarks.csv")

    MODEL_DIR = os.path.join(BASE_DIR, "models")
    MODEL_PATH = os.path.join(MODEL_DIR, "trained_model.pkl")

    # File upload settings
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50 MB max upload
    ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png"}
    ALLOWED_VIDEO_EXTENSIONS = {"mp4", "avi", "mov"}

    # Detection settings
    MIN_DETECTION_CONFIDENCE = 0.6
    MIN_TRACKING_CONFIDENCE = 0.5
    PREDICTION_CONFIDENCE_THRESHOLD = 0.45
    STABILIZATION_FRAMES = 3
