import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np

from config import Config
from models.hand_detector import HandDetector


class SignPredictor:
    """Loads the trained sign-language ML model and runs inference on landmarks, images, and videos."""

    def __init__(self, model_path: str = Config.MODEL_PATH) -> None:
        self.model_path = model_path
        self.model = None
        self.classes: List[str] = []
        self.metadata: Dict[str, Any] = {}
        self.is_loaded = False
        self.load_model()

    def load_model(self) -> bool:
        if not os.path.exists(self.model_path):
            self.is_loaded = False
            return False

        artifact = joblib.load(self.model_path)
        self.model = artifact["model"]
        self.classes = list(artifact.get("classes", []))
        self.metadata = {
            "accuracy": artifact.get("accuracy"),
            "num_samples": artifact.get("num_samples"),
            "num_classes": artifact.get("num_classes"),
            "trained_at": artifact.get("trained_at"),
        }
        self.is_loaded = True
        return True

    def predict_features(self, features: np.ndarray) -> Tuple[Optional[str], float]:
        if not self.is_loaded or self.model is None:
            raise RuntimeError("Trained model is not loaded. Run 'python models/train_model.py' first.")

        probs = self.model.predict_proba([features])[0]
        best_idx = int(np.argmax(probs))
        confidence = float(probs[best_idx])
        label = str(self.classes[best_idx])
        return label, confidence

    def predict_image(
        self,
        bgr_image: np.ndarray,
        detector: HandDetector,
        confidence_threshold: float = Config.PREDICTION_CONFIDENCE_THRESHOLD,
    ) -> Dict[str, Any]:
        annotated, features, bbox = detector.detect(bgr_image, draw=True)
        if features is None:
            return {
                "hand_detected": False,
                "label": None,
                "confidence": 0.0,
                "annotated_image": annotated,
                "bbox": None,
                "message": "No hand detected in the image.",
            }

        if not self.is_loaded:
            return {
                "hand_detected": True,
                "label": None,
                "confidence": 0.0,
                "annotated_image": annotated,
                "bbox": bbox,
                "message": "Hand detected, but the ML model is not trained yet.",
            }

        label, confidence = self.predict_features(features)
        display_label = label if confidence >= confidence_threshold else "Uncertain"

        if bbox is not None:
            cv2.putText(
                annotated,
                f"{display_label} ({confidence * 100:.1f}%)",
                (bbox[0], max(24, bbox[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (14, 165, 233),
                2,
            )

        return {
            "hand_detected": True,
            "label": label,
            "display_label": display_label,
            "confidence": round(confidence, 4),
            "annotated_image": annotated,
            "bbox": bbox,
            "message": "Prediction successful." if confidence >= confidence_threshold else "Low confidence prediction.",
        }

    def predict_video(
        self,
        video_path: str,
        detector: HandDetector,
        confidence_threshold: float = Config.PREDICTION_CONFIDENCE_THRESHOLD,
        sample_every_n_frames: int = 5,
        stabilization_count: int = 2,
    ) -> Dict[str, Any]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Unable to open video file.")

        total_frames = 0
        processed_frames = 0
        hand_frames = 0
        raw_predictions: List[Dict[str, Any]] = []
        recognized_signs: List[str] = []

        consecutive_label: Optional[str] = None
        consecutive_hits = 0
        last_committed: Optional[str] = None

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            total_frames += 1
            if (total_frames - 1) % sample_every_n_frames != 0:
                continue

            processed_frames += 1
            _, features, _ = detector.detect(frame, draw=False)
            if features is None:
                consecutive_label = None
                consecutive_hits = 0
                continue

            hand_frames += 1
            if not self.is_loaded:
                continue

            label, confidence = self.predict_features(features)
            if confidence < confidence_threshold:
                continue

            raw_predictions.append(
                {
                    "frame": total_frames,
                    "label": label,
                    "confidence": round(confidence, 4),
                }
            )

            if label == consecutive_label:
                consecutive_hits += 1
            else:
                consecutive_label = label
                consecutive_hits = 1

            if consecutive_hits >= stabilization_count and label != last_committed:
                recognized_signs.append(label)
                last_committed = label

        cap.release()

        # Fallback if video is short and no sign hit stabilization_count twice
        if not recognized_signs and raw_predictions:
            for item in raw_predictions:
                if not recognized_signs or recognized_signs[-1] != item["label"]:
                    recognized_signs.append(item["label"])

        sentence = "".join(recognized_signs)
        return {
            "total_frames": total_frames,
            "processed_frames": processed_frames,
            "hand_frames": hand_frames,
            "recognized_signs": recognized_signs,
            "generated_sentence": sentence,
            "predictions": raw_predictions[:50],
        }
