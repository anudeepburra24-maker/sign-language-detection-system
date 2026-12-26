"""
Sign Language Gesture Model Training Pipeline

Trains a scikit-learn Random Forest classifier on 63-D normalized MediaPipe
hand landmark features stored in:
    data/dataset/hand_landmarks.csv

If labeled image folders exist in:
    data/dataset/images/<LABEL>/*.jpg|jpeg|png
you can extract their landmarks automatically using:
    python models/train_model.py --extract-images

Usage:
    python models/train_model.py
"""

import argparse
import csv
import os
import sys
from datetime import datetime

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import Config
from models.hand_detector import HandDetector


def extract_landmarks_from_images(images_root: str, output_csv: str) -> int:
    """Extract 63-D MediaPipe hand landmarks from labeled image folders."""
    if not os.path.isdir(images_root):
        print(f"Image dataset directory not found: {images_root}")
        return 0

    detector = HandDetector(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    header = ["label"] + [f"f{i}" for i in range(63)]
    rows = []
    valid_exts = {".jpg", ".jpeg", ".png"}

    for label in sorted(os.listdir(images_root)):
        class_dir = os.path.join(images_root, label)
        if not os.path.isdir(class_dir):
            continue

        count = 0
        for fname in os.listdir(class_dir):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in valid_exts:
                continue
            img_path = os.path.join(class_dir, fname)
            img = cv2.imread(img_path)
            if img is None:
                continue
            _, features, _ = detector.detect(img, draw=False)
            if features is not None:
                rows.append([label.upper()] + [round(float(v), 6) for v in features])
                count += 1
        print(f"Extracted {count} hand landmark samples for class '{label.upper()}'")

    detector.close()

    if not rows:
        print("No valid hand landmarks could be extracted from images.")
        return 0

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"Saved {len(rows)} total samples to {output_csv}")
    return len(rows)


def train_and_evaluate(csv_path: str = Config.LANDMARKS_CSV, model_path: str = Config.MODEL_PATH) -> dict:
    """Load landmark CSV, split train/test, train RandomForest pipeline, evaluate, and save."""
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. "
            "Please run 'python models/collect_data.py' to record gesture samples, "
            "or place labeled images in 'data/dataset/images/<LABEL>/' and run "
            "'python models/train_model.py --extract-images'."
        )

    df = pd.read_csv(csv_path)
    if "label" not in df.columns or df.shape[1] < 64:
        raise ValueError("Dataset CSV must contain 'label' and 63 feature columns (f0..f62).")

    df = df.dropna()
    feature_cols = [f"f{i}" for i in range(63)]
    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].astype(str).values

    unique_classes = sorted(np.unique(y).tolist())
    if len(unique_classes) < 2:
        raise ValueError(
            f"At least 2 distinct gesture classes are required for training (found: {unique_classes})."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=None,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    print(f"Training model on {len(X_train)} samples across {len(unique_classes)} classes...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))

    print(f"\nTest Set Accuracy: {accuracy * 100:.2f}% ({len(X_test)} test samples)")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    artifact = {
        "model": pipeline,
        "classes": list(pipeline.classes_),
        "accuracy": round(accuracy, 4),
        "num_samples": int(len(df)),
        "num_classes": len(unique_classes),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    joblib.dump(artifact, model_path)
    print(f"Saved trained model to {model_path}")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Sign Language Gesture Recognition Model.")
    parser.add_argument(
        "--extract-images",
        action="store_true",
        help="Extract hand landmarks from data/dataset/images/<LABEL>/ before training.",
    )
    args = parser.parse_args()

    if args.extract_images:
        images_dir = os.path.join(Config.DATASET_DIR, "images")
        extract_landmarks_from_images(images_dir, Config.LANDMARKS_CSV)

    train_and_evaluate()


if __name__ == "__main__":
    main()
