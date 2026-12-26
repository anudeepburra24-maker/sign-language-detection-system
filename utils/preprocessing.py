import os
import uuid
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename


def get_file_extension(filename: str) -> str:
    if "." not in filename:
        return ""
    return filename.rsplit(".", 1)[1].lower()


def is_allowed_file(filename: str, allowed_extensions: set) -> bool:
    return get_file_extension(filename) in allowed_extensions


def save_validated_upload(
    file_storage: FileStorage,
    upload_folder: str,
    allowed_extensions: set,
    kind: str = "image",
) -> Tuple[Optional[str], Optional[str]]:
    """
    Validate and safely save an uploaded image or video inside upload_folder.
    Returns (saved_path, error_message).
    """
    if not file_storage or not file_storage.filename:
        return None, "No file selected."

    original_name = secure_filename(file_storage.filename)
    if not original_name or not is_allowed_file(original_name, allowed_extensions):
        allowed_list = ", ".join(sorted(allowed_extensions)).upper()
        return None, f"Invalid file format. Allowed formats: {allowed_list}."

    ext = get_file_extension(original_name)
    unique_name = f"{uuid.uuid4().hex}.{ext}"

    os.makedirs(upload_folder, exist_ok=True)
    real_upload_dir = os.path.realpath(upload_folder)
    dest_path = os.path.realpath(os.path.join(real_upload_dir, unique_name))

    # Prevent path traversal
    if not dest_path.startswith(real_upload_dir + os.sep):
        return None, "Invalid file path."

    file_storage.save(dest_path)

    if kind == "image":
        if not validate_image_file(dest_path):
            _safe_remove(dest_path)
            return None, "The uploaded file is not a valid image."
    elif kind == "video":
        if not validate_video_file(dest_path):
            _safe_remove(dest_path)
            return None, "The uploaded file is not a valid or readable video."

    return dest_path, None


def validate_image_file(filepath: str) -> bool:
    """Verify image integrity with Pillow and OpenCV."""
    try:
        with Image.open(filepath) as img:
            img.verify()
        frame = cv2.imread(filepath)
        return frame is not None and frame.size > 0
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def validate_video_file(filepath: str) -> bool:
    """Verify video can be opened and has at least one readable frame."""
    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        cap.release()
        return False
    ok, frame = cap.read()
    cap.release()
    return bool(ok and frame is not None and frame.size > 0)


def _safe_remove(filepath: str) -> None:
    try:
        if os.path.exists(filepath):
            os.remove(filepath)
    except OSError:
        pass


def normalize_landmarks(landmarks: List[Tuple[float, float, float]]) -> np.ndarray:
    """
    Convert 21 (x, y, z) hand landmarks into a 63-D translation- and scale-invariant
    feature vector relative to the wrist (landmark 0).
    """
    if len(landmarks) != 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(landmarks)}")

    coords = np.array(landmarks, dtype=np.float32)
    wrist = coords[0].copy()
    relative = coords - wrist

    # Scale-normalize by maximum Euclidean distance from wrist
    distances = np.linalg.norm(relative, axis=1)
    max_dist = float(np.max(distances))
    if max_dist > 1e-6:
        relative = relative / max_dist

    return relative.flatten()
