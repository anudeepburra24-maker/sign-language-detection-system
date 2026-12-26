import base64
import os
import uuid
from typing import Optional

import cv2
import numpy as np
from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.middleware.proxy_fix import ProxyFix

from config import Config
from models.hand_detector import HandDetector
from models.predict import SignPredictor
from utils.auth import (
    generate_csrf_token,
    hash_password,
    login_required,
    validate_csrf_token,
    validate_registration,
    verify_password,
)
from utils.preprocessing import save_validated_upload
from utils.storage import (
    add_history_record,
    clear_user_history,
    create_user,
    delete_history_record,
    find_user_by_email,
    find_user_by_id,
    find_user_by_login,
    find_user_by_username,
    get_user_history,
    get_user_stats,
)


def create_app(test_config: Optional[dict] = None) -> Flask:
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    # Trust Render's reverse proxy headers (HTTPS, Host, For)
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)

    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(app.config["DATA_DIR"], exist_ok=True)

    # Initialize CV & ML components
    hand_detector = HandDetector(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=app.config["MIN_DETECTION_CONFIDENCE"],
        min_tracking_confidence=app.config["MIN_TRACKING_CONFIDENCE"],
    )
    predictor = SignPredictor(model_path=app.config["MODEL_PATH"])

    @app.context_processor
    def inject_globals():
        return {
            "csrf_token": generate_csrf_token,
            "current_user": {
                "id": session.get("user_id"),
                "username": session.get("username"),
                "full_name": session.get("full_name"),
            }
            if "user_id" in session
            else None,
            "model_loaded": predictor.is_loaded,
            "model_metadata": predictor.metadata,
            "supported_classes": predictor.classes,
        }

    @app.before_request
    def csrf_protect():
        if app.config.get("WTF_CSRF_ENABLED", True) and request.method == "POST":
            if not validate_csrf_token():
                if request.path.startswith("/api/"):
                    return jsonify({"success": False, "error": "Invalid or missing CSRF token."}), 403
                abort(403, description="Invalid or missing CSRF token.")

    @app.errorhandler(413)
    def file_too_large(_err):
        flash("Uploaded file is too large. Maximum allowed size is 50 MB.", "danger")
        return redirect(request.referrer or url_for("dashboard"))

    # -----------------------------------------------------------------------
    # Public & Auth Routes
    # -----------------------------------------------------------------------

    @app.route("/")
    def home():
        if "user_id" in session:
            return redirect(url_for("dashboard"))
        return redirect(url_for("login"))

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if "user_id" in session:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            full_name = request.form.get("full_name", "")
            username = request.form.get("username", "")
            email = request.form.get("email", "")
            password = request.form.get("password", "")
            confirm_password = request.form.get("confirm_password", "")

            errors = validate_registration(full_name, username, email, password, confirm_password)
            users_file = app.config["USERS_FILE"]

            if find_user_by_username(username, users_file):
                errors.append("Username is already taken.")
            if find_user_by_email(email, users_file):
                errors.append("An account with this email already exists.")

            if errors:
                for err in errors:
                    flash(err, "danger")
                return render_template(
                    "register.html",
                    form_data={"full_name": full_name, "username": username, "email": email},
                )

            pw_hash = hash_password(password)
            create_user(full_name, username, email, pw_hash, users_file=users_file)
            flash("Account created successfully! Please log in.", "success")
            return redirect(url_for("login"))

        return render_template("register.html", form_data={})

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if "user_id" in session:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            identifier = request.form.get("identifier", "").strip()
            password = request.form.get("password", "")

            if not identifier or not password:
                flash("Please enter both username/email and password.", "danger")
                return render_template("login.html", identifier=identifier)

            user = find_user_by_login(identifier, app.config["USERS_FILE"])
            if not user or not verify_password(password, user.get("password_hash", "")):
                flash("Invalid username/email or password.", "danger")
                return render_template("login.html", identifier=identifier)

            session.clear()
            session.permanent = True
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["full_name"] = user["full_name"]
            generate_csrf_token()

            flash(f"Welcome back, {user['full_name']}!", "success")
            return redirect(url_for("dashboard"))

        return render_template("login.html", identifier="")

    @app.route("/logout")
    def logout():
        session.clear()
        flash("You have been logged out securely.", "info")
        return redirect(url_for("login"))

    # -----------------------------------------------------------------------
    # Protected Application Routes
    # -----------------------------------------------------------------------

    @app.route("/dashboard")
    @login_required
    def dashboard():
        user = find_user_by_id(session["user_id"], app.config["USERS_FILE"])
        if not user:
            session.clear()
            return redirect(url_for("login"))

        stats = get_user_stats(session["user_id"], app.config["HISTORY_FILE"])
        return render_template("dashboard.html", stats=stats, user=user)

    @app.route("/detection")
    @login_required
    def detection():
        return render_template("detection.html")

    @app.route("/image-detection", methods=["GET", "POST"])
    @login_required
    def image_detection():
        result = None

        if request.method == "POST":
            file_storage = request.files.get("image")
            saved_path, error = save_validated_upload(
                file_storage,
                app.config["UPLOAD_FOLDER"],
                app.config["ALLOWED_IMAGE_EXTENSIONS"],
                kind="image",
            )
            if error:
                flash(error, "danger")
                return render_template("image_detection.html", result=None)

            bgr = cv2.imread(saved_path)
            if bgr is None:
                flash("Could not read uploaded image.", "danger")
                return render_template("image_detection.html", result=None)

            pred = predictor.predict_image(
                bgr,
                hand_detector,
                confidence_threshold=app.config["PREDICTION_CONFIDENCE_THRESHOLD"],
            )

            annotated_filename = f"annotated_{uuid.uuid4().hex}.jpg"
            annotated_path = os.path.join(app.config["UPLOAD_FOLDER"], annotated_filename)
            cv2.imwrite(annotated_path, pred["annotated_image"])

            recognized = [pred["label"]] if pred.get("label") else []
            sentence = pred["label"] if pred.get("label") else ""
            status = "Completed" if pred["hand_detected"] and pred.get("label") else "No Hand Detected"

            add_history_record(
                user_id=session["user_id"],
                detection_type="Image Upload",
                recognized_signs=recognized,
                generated_sentence=sentence,
                status=status,
                confidence=pred.get("confidence"),
                details=pred.get("message"),
                history_file=app.config["HISTORY_FILE"],
            )

            result = {
                "hand_detected": pred["hand_detected"],
                "label": pred.get("label"),
                "display_label": pred.get("display_label"),
                "confidence": round(pred.get("confidence", 0.0) * 100, 1),
                "message": pred.get("message"),
                "image_url": url_for("static", filename=f"uploads/{annotated_filename}"),
            }

        return render_template("image_detection.html", result=result)

    @app.route("/video-detection", methods=["GET", "POST"])
    @login_required
    def video_detection():
        result = None

        if request.method == "POST":
            file_storage = request.files.get("video")
            saved_path, error = save_validated_upload(
                file_storage,
                app.config["UPLOAD_FOLDER"],
                app.config["ALLOWED_VIDEO_EXTENSIONS"],
                kind="video",
            )
            if error:
                flash(error, "danger")
                return render_template("video_detection.html", result=None)

            try:
                video_res = predictor.predict_video(
                    saved_path,
                    hand_detector,
                    confidence_threshold=app.config["PREDICTION_CONFIDENCE_THRESHOLD"],
                )
            except Exception as exc:
                flash(f"Error processing video: {exc}", "danger")
                return render_template("video_detection.html", result=None)

            recognized = video_res["recognized_signs"]
            sentence = video_res["generated_sentence"]
            status = "Completed" if recognized else "No Signs Recognized"

            add_history_record(
                user_id=session["user_id"],
                detection_type="Video Upload",
                recognized_signs=recognized,
                generated_sentence=sentence,
                status=status,
                details=f"Processed {video_res['processed_frames']} sampled frames ({video_res['hand_frames']} with hand).",
                history_file=app.config["HISTORY_FILE"],
            )

            video_filename = os.path.basename(saved_path)
            result = {
                "total_frames": video_res["total_frames"],
                "processed_frames": video_res["processed_frames"],
                "hand_frames": video_res["hand_frames"],
                "recognized_signs": recognized,
                "generated_sentence": sentence,
                "predictions": video_res["predictions"],
                "video_url": url_for("static", filename=f"uploads/{video_filename}"),
            }

        return render_template("video_detection.html", result=result)

    @app.route("/history")
    @login_required
    def history():
        records = get_user_history(session["user_id"], app.config["HISTORY_FILE"])
        return render_template("history.html", records=records)

    @app.route("/history/delete/<record_id>", methods=["POST"])
    @login_required
    def delete_history(record_id: str):
        deleted = delete_history_record(session["user_id"], record_id, app.config["HISTORY_FILE"])
        if deleted:
            flash("History record deleted.", "success")
        else:
            flash("Record not found or unauthorized.", "warning")
        return redirect(url_for("history"))

    @app.route("/history/clear", methods=["POST"])
    @login_required
    def clear_history():
        count = clear_user_history(session["user_id"], app.config["HISTORY_FILE"])
        flash(f"Cleared {count} history record(s).", "info")
        return redirect(url_for("history"))

    @app.route("/about")
    def about():
        return render_template("about.html")

    # -----------------------------------------------------------------------
    # Real-Time Webcam API Endpoints
    # -----------------------------------------------------------------------

    @app.route("/api/predict_frame", methods=["POST"])
    @login_required
    def api_predict_frame():
        data = request.get_json(silent=True) or {}
        image_data = data.get("image", "")
        if not image_data or "," not in image_data:
            return jsonify({"success": False, "error": "Invalid frame payload."}), 400

        try:
            _, encoded = image_data.split(",", 1)
            img_bytes = base64.b64decode(encoded)
            np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is None:
                return jsonify({"success": False, "error": "Failed to decode frame."}), 400
        except Exception:
            return jsonify({"success": False, "error": "Corrupted image frame."}), 400

        pred = predictor.predict_image(
            frame,
            hand_detector,
            confidence_threshold=app.config["PREDICTION_CONFIDENCE_THRESHOLD"],
        )

        _, buffer = cv2.imencode(".jpg", pred["annotated_image"], [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        annotated_b64 = "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")

        return jsonify(
            {
                "success": True,
                "model_loaded": predictor.is_loaded,
                "hand_detected": pred["hand_detected"],
                "label": pred.get("label"),
                "display_label": pred.get("display_label"),
                "confidence": pred.get("confidence", 0.0),
                "message": pred.get("message", ""),
                "annotated_frame": annotated_b64,
            }
        )

    @app.route("/api/save_session", methods=["POST"])
    @login_required
    def api_save_session():
        data = request.get_json(silent=True) or {}
        recognized_signs = data.get("recognized_signs", [])
        sentence = str(data.get("sentence", "")).strip()

        if not isinstance(recognized_signs, list):
            recognized_signs = []

        if not recognized_signs and not sentence:
            return jsonify({"success": False, "error": "No signs or sentence to save."}), 400

        record = add_history_record(
            user_id=session["user_id"],
            detection_type="Real-Time Webcam",
            recognized_signs=[str(s) for s in recognized_signs],
            generated_sentence=sentence,
            status="Completed",
            history_file=app.config["HISTORY_FILE"],
        )
        return jsonify({"success": True, "record": record})

    return app


# Expose module-level WSGI application object for Gunicorn (gunicorn app:app)
app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
