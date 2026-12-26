import base64
import io
import os
import sys

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app
from config import Config
from models.predict import SignPredictor


@pytest.fixture(scope="module")
def app_instance(tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("sign_app")
    users_file = str(tmp_dir / "users.json")
    history_file = str(tmp_dir / "history.json")
    upload_dir = str(tmp_dir / "uploads")
    os.makedirs(upload_dir, exist_ok=True)

    app = create_app(
        {
            "TESTING": True,
            "WTF_CSRF_ENABLED": False,
            "USERS_FILE": users_file,
            "HISTORY_FILE": history_file,
            "UPLOAD_FOLDER": upload_dir,
        }
    )
    return app


@pytest.fixture
def client(app_instance):
    # Reset JSON data files before each test for isolation
    for path in (app_instance.config["USERS_FILE"], app_instance.config["HISTORY_FILE"]):
        with open(path, "w", encoding="utf-8") as f:
            f.write("[]")
    with app_instance.test_client() as test_client:
        yield test_client


def register_and_login(client, username="tester", email="tester@example.com", password="password123"):
    client.post(
        "/register",
        data={
            "full_name": "Test User",
            "username": username,
            "email": email,
            "password": password,
            "confirm_password": password,
        },
        follow_redirects=True,
    )
    return client.post(
        "/login",
        data={"identifier": username, "password": password},
        follow_redirects=True,
    )


def test_unauthorized_dashboard_redirect(client):
    resp = client.get("/dashboard", follow_redirects=False)
    assert resp.status_code == 302
    assert "/login" in resp.headers["Location"]


def test_registration_login_logout_flow(client):
    resp = client.post(
        "/register",
        data={
            "full_name": "Alice Smith",
            "username": "alice_01",
            "email": "alice@example.com",
            "password": "secret123",
            "confirm_password": "secret123",
        },
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"Account created successfully" in resp.data

    # Duplicate username rejected
    dup = client.post(
        "/register",
        data={
            "full_name": "Alice Two",
            "username": "alice_01",
            "email": "alice2@example.com",
            "password": "secret123",
            "confirm_password": "secret123",
        },
        follow_redirects=True,
    )
    assert b"Username is already taken" in dup.data

    # Invalid login
    bad_login = client.post(
        "/login",
        data={"identifier": "alice_01", "password": "wrongpassword"},
        follow_redirects=True,
    )
    assert b"Invalid username/email or password" in bad_login.data

    # Valid login
    good_login = client.post(
        "/login",
        data={"identifier": "alice@example.com", "password": "secret123"},
        follow_redirects=True,
    )
    assert good_login.status_code == 200
    assert b"Welcome, Alice Smith!" in good_login.data

    # Logout
    logout_resp = client.get("/logout", follow_redirects=True)
    assert b"logged out securely" in logout_resp.data


def test_image_upload_validation_and_no_hand(client):
    register_and_login(client)

    # Invalid extension
    resp_bad = client.post(
        "/image-detection",
        data={"image": (io.BytesIO(b"not an image"), "malware.txt")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert b"Invalid file format" in resp_bad.data

    # Valid PNG with blank image (no hand)
    buf = io.BytesIO()
    Image.new("RGB", (200, 200), color=(240, 240, 240)).save(buf, format="PNG")
    buf.seek(0)
    resp_ok = client.post(
        "/image-detection",
        data={"image": (buf, "blank.png")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert resp_ok.status_code == 200
    assert b"No hand detected" in resp_ok.data


def test_video_upload_validation_and_no_hand(client, tmp_path):
    register_and_login(client)

    # Invalid video extension
    resp_bad = client.post(
        "/video-detection",
        data={"video": (io.BytesIO(b"fake"), "script.exe")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert b"Invalid file format" in resp_bad.data

    # Valid small AVI/MP4 with blank frames
    vid_path = str(tmp_path / "blank.avi")
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    out = cv2.VideoWriter(vid_path, fourcc, 5.0, (160, 120))
    for _ in range(5):
        out.write(np.zeros((120, 160, 3), dtype=np.uint8))
    out.release()

    with open(vid_path, "rb") as f:
        resp_ok = client.post(
            "/video-detection",
            data={"video": (f, "blank.avi")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
    assert resp_ok.status_code == 200
    assert b"Video Analysis Results" in resp_ok.data


def test_realtime_api_sentence_and_history_crud(client):
    register_and_login(client)

    # Send blank frame to /api/predict_frame
    blank = np.zeros((120, 160, 3), dtype=np.uint8)
    _, enc = cv2.imencode(".jpg", blank)
    b64 = "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("utf-8")

    api_resp = client.post("/api/predict_frame", json={"image": b64})
    assert api_resp.status_code == 200
    payload = api_resp.get_json()
    assert payload["success"] is True
    assert payload["hand_detected"] is False
    assert payload["model_loaded"] is True

    # Save session with sentence formation
    save_resp = client.post(
        "/api/save_session",
        json={"recognized_signs": ["H", "I", "SPACE", "A"], "sentence": "HI A"},
    )
    assert save_resp.status_code == 200
    record_id = save_resp.get_json()["record"]["id"]

    # View history
    hist_resp = client.get("/history")
    assert b"HI A" in hist_resp.data

    # Delete record
    del_resp = client.post(f"/history/delete/{record_id}", follow_redirects=True)
    assert b"History record deleted" in del_resp.data

    # Clear history
    clear_resp = client.post("/history/clear", follow_redirects=True)
    assert b"Cleared" in clear_resp.data


def test_trained_model_all_28_classes_and_sentence():
    assert os.path.exists(Config.MODEL_PATH), "Trained model file must exist."
    predictor = SignPredictor(Config.MODEL_PATH)
    assert predictor.is_loaded is True

    expected_classes = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["DEL", "SPACE"]
    for cls in expected_classes:
        assert cls in predictor.classes, f"Missing class {cls}"

    # Verify predictions on real landmark samples for all 28 classes
    df = pd.read_csv(Config.LANDMARKS_CSV)
    feature_cols = [f"f{i}" for i in range(63)]
    correct = 0
    for cls in expected_classes:
        sample = df[df["label"] == cls].iloc[0][feature_cols].values.astype(np.float32)
        pred_label, conf = predictor.predict_features(sample)
        assert pred_label in predictor.classes
        assert 0.0 <= conf <= 1.0
        if pred_label == cls:
            correct += 1

    assert correct >= 26, f"Expected at least 26/28 classes predicted accurately, got {correct}/28"
