"""
Interactive Landmark Data Collection Tool

Run this script from the project root to record your own hand gesture samples
using your webcam and save normalized 63-D MediaPipe landmarks to:
    data/dataset/hand_landmarks.csv

Usage:
    python models/collect_data.py
"""

import csv
import os
import sys

import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import Config
from models.hand_detector import HandDetector


def ensure_csv_header(csv_path: str) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        header = ["label"] + [f"f{i}" for i in range(63)]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)


def collect_samples() -> None:
    ensure_csv_header(Config.LANDMARKS_CSV)

    label = input("Enter the sign label to record (e.g. A, B, C, HELLO): ").strip().upper()
    if not label:
        print("Label cannot be empty.")
        return

    try:
        target_count = int(input("How many samples to record? (default 100): ").strip() or "100")
    except ValueError:
        target_count = 100

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    detector = HandDetector(static_image_mode=False, max_num_hands=1)
    collected = 0
    recording = False

    print("\nControls:")
    print("  Press 'S' to start/pause recording")
    print("  Press 'Q' to quit\n")

    with open(Config.LANDMARKS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        while collected < target_count:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            annotated, features, _ = detector.detect(frame, draw=True)

            if recording and features is not None:
                writer.writerow([label] + [round(float(v), 6) for v in features])
                collected += 1

            status_text = f"Label: {label} | Samples: {collected}/{target_count} | {'RECORDING' if recording else 'PAUSED (Press S)'}"
            cv2.putText(
                annotated,
                status_text,
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (14, 165, 233) if recording else (0, 140, 255),
                2,
            )
            cv2.imshow("Sign Language Landmark Collector", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                recording = not recording
            elif key == ord("q"):
                break

    detector.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {collected} samples for '{label}' to {Config.LANDMARKS_CSV}")


if __name__ == "__main__":
    collect_samples()
