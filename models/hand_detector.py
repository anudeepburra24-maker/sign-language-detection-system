import os
import threading
import urllib.request
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from utils.preprocessing import normalize_landmarks

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_TASK_MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

# Standard 21-landmark hand skeleton connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky & palm
]


def ensure_hand_landmarker_model(model_path: str = DEFAULT_TASK_MODEL_PATH) -> str:
    """Download the official MediaPipe hand_landmarker.task file if missing."""
    if not os.path.exists(model_path) or os.path.getsize(model_path) == 0:
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, model_path)
    return model_path


class HandDetector:
    """Wrapper around MediaPipe Tasks HandLandmarker for detecting and extracting 21 hand landmarks."""

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        task_model_path: str = DEFAULT_TASK_MODEL_PATH,
    ) -> None:
        model_path = ensure_hand_landmarker_model(task_model_path)
        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._lock = threading.Lock()
        self.landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(
        self, bgr_image: np.ndarray, draw: bool = True
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
        """
        Process a BGR OpenCV image, detect hand landmarks, optionally draw them,
        and return (annotated_image, feature_vector_63d, bounding_box).
        Returns (image, None, None) if no hand is detected.
        """
        if bgr_image is None or bgr_image.size == 0:
            return bgr_image, None, None

        annotated = bgr_image.copy()
        rgb_image = np.ascontiguousarray(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        with self._lock:
            result = self.landmarker.detect(mp_image)

        if not result.hand_landmarks:
            return annotated, None, None

        hand_landmarks = result.hand_landmarks[0]
        h, w, _ = annotated.shape

        raw_coords: List[Tuple[float, float, float]] = []
        pixel_points: List[Tuple[int, int]] = []
        xs: List[int] = []
        ys: List[int] = []

        for lm in hand_landmarks:
            raw_coords.append((lm.x, lm.y, lm.z))
            px = int(lm.x * w)
            py = int(lm.y * h)
            pixel_points.append((px, py))
            xs.append(px)
            ys.append(py)

        features = normalize_landmarks(raw_coords)
        pad = 16
        bbox = (
            max(0, min(xs) - pad),
            max(0, min(ys) - pad),
            min(w, max(xs) + pad),
            min(h, max(ys) + pad),
        )

        if draw:
            for start_idx, end_idx in HAND_CONNECTIONS:
                cv2.line(
                    annotated,
                    pixel_points[start_idx],
                    pixel_points[end_idx],
                    (56, 189, 248),  # Light sky blue
                    2,
                    cv2.LINE_AA,
                )
            for idx, (px, py) in enumerate(pixel_points):
                color = (2, 132, 199) if idx == 0 else (255, 255, 255)
                cv2.circle(annotated, (px, py), 4, color, -1, cv2.LINE_AA)
                cv2.circle(annotated, (px, py), 4, (14, 165, 233), 1, cv2.LINE_AA)
            cv2.rectangle(annotated, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (14, 165, 233), 2)

        return annotated, features, bbox

    def close(self) -> None:
        if hasattr(self, "landmarker") and self.landmarker is not None:
            self.landmarker.close()
