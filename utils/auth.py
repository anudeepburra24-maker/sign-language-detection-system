import hmac
import re
import secrets
from functools import wraps
from typing import List

from flask import flash, jsonify, redirect, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
USERNAME_REGEX = re.compile(r"^[A-Za-z0-9_]{3,24}$")


def hash_password(password: str) -> str:
    """Hash a plaintext password securely using Werkzeug."""
    return generate_password_hash(password, method="pbkdf2:sha256")


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored hash."""
    return check_password_hash(password_hash, password)


def validate_registration(
    full_name: str,
    username: str,
    email: str,
    password: str,
    confirm_password: str,
) -> List[str]:
    """Validate registration form inputs and return a list of error messages."""
    errors: List[str] = []

    if not full_name or len(full_name.strip()) < 2:
        errors.append("Full name must be at least 2 characters long.")

    if not username or not USERNAME_REGEX.match(username.strip()):
        errors.append("Username must be 3-24 characters and contain only letters, numbers, or underscores.")

    if not email or not EMAIL_REGEX.match(email.strip()):
        errors.append("Please enter a valid email address.")

    if not password or len(password) < 6:
        errors.append("Password must be at least 6 characters long.")

    if password != confirm_password:
        errors.append("Passwords do not match.")

    return errors


def generate_csrf_token() -> str:
    """Get or generate a per-session CSRF token."""
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_hex(32)
    return session["csrf_token"]


def validate_csrf_token() -> bool:
    """Validate CSRF token from form body or X-CSRFToken header."""
    session_token = session.get("csrf_token")
    if not session_token:
        return False

    submitted_token = request.form.get("csrf_token") or request.headers.get("X-CSRFToken")
    if not submitted_token:
        return False

    return hmac.compare_digest(str(session_token), str(submitted_token))


def login_required(view_func):
    """Protect routes from unauthenticated access."""

    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            if request.path.startswith("/api/"):
                return jsonify({"success": False, "error": "Authentication required."}), 401
            flash("Please log in to access this page.", "warning")
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    return wrapped
