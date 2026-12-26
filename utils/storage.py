import json
import os
import threading
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from config import Config

_file_lock = threading.Lock()


def _ensure_json_file(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump([], f)


def _read_json(path: str) -> List[Dict[str, Any]]:
    _ensure_json_file(path)
    with _file_lock:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []


def _write_json(path: str, data: List[Dict[str, Any]]) -> None:
    _ensure_json_file(path)
    with _file_lock:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# User Storage
# ---------------------------------------------------------------------------

def load_users(users_file: str = Config.USERS_FILE) -> List[Dict[str, Any]]:
    return _read_json(users_file)


def save_users(users: List[Dict[str, Any]], users_file: str = Config.USERS_FILE) -> None:
    _write_json(users_file, users)


def find_user_by_username(username: str, users_file: str = Config.USERS_FILE) -> Optional[Dict[str, Any]]:
    target = username.strip().lower()
    for user in load_users(users_file):
        if user.get("username", "").lower() == target:
            return user
    return None


def find_user_by_email(email: str, users_file: str = Config.USERS_FILE) -> Optional[Dict[str, Any]]:
    target = email.strip().lower()
    for user in load_users(users_file):
        if user.get("email", "").lower() == target:
            return user
    return None


def find_user_by_login(identifier: str, users_file: str = Config.USERS_FILE) -> Optional[Dict[str, Any]]:
    target = identifier.strip().lower()
    for user in load_users(users_file):
        if user.get("username", "").lower() == target or user.get("email", "").lower() == target:
            return user
    return None


def find_user_by_id(user_id: str, users_file: str = Config.USERS_FILE) -> Optional[Dict[str, Any]]:
    for user in load_users(users_file):
        if user.get("id") == user_id:
            return user
    return None


def create_user(
    full_name: str,
    username: str,
    email: str,
    password_hash: str,
    users_file: str = Config.USERS_FILE,
) -> Dict[str, Any]:
    users = load_users(users_file)
    new_user = {
        "id": str(uuid.uuid4()),
        "full_name": full_name.strip(),
        "username": username.strip(),
        "email": email.strip().lower(),
        "password_hash": password_hash,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    users.append(new_user)
    save_users(users, users_file)
    return new_user


# ---------------------------------------------------------------------------
# Detection History Storage
# ---------------------------------------------------------------------------

def load_history(history_file: str = Config.HISTORY_FILE) -> List[Dict[str, Any]]:
    return _read_json(history_file)


def save_history(records: List[Dict[str, Any]], history_file: str = Config.HISTORY_FILE) -> None:
    _write_json(history_file, records)


def get_user_history(user_id: str, history_file: str = Config.HISTORY_FILE) -> List[Dict[str, Any]]:
    records = [r for r in load_history(history_file) if r.get("user_id") == user_id]
    records.sort(key=lambda r: r.get("created_at", ""), reverse=True)
    return records


def add_history_record(
    user_id: str,
    detection_type: str,
    recognized_signs: List[str],
    generated_sentence: str,
    status: str = "Completed",
    confidence: Optional[float] = None,
    details: Optional[str] = None,
    history_file: str = Config.HISTORY_FILE,
) -> Dict[str, Any]:
    records = load_history(history_file)
    record = {
        "id": str(uuid.uuid4()),
        "user_id": user_id,
        "detection_type": detection_type,
        "recognized_signs": recognized_signs,
        "generated_sentence": generated_sentence,
        "status": status,
        "confidence": round(float(confidence), 4) if confidence is not None else None,
        "details": details or "",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    records.append(record)
    save_history(records, history_file)
    return record


def delete_history_record(
    user_id: str,
    record_id: str,
    history_file: str = Config.HISTORY_FILE,
) -> bool:
    records = load_history(history_file)
    updated = [r for r in records if not (r.get("id") == record_id and r.get("user_id") == user_id)]
    if len(updated) == len(records):
        return False
    save_history(updated, history_file)
    return True


def clear_user_history(user_id: str, history_file: str = Config.HISTORY_FILE) -> int:
    records = load_history(history_file)
    remaining = [r for r in records if r.get("user_id") != user_id]
    removed_count = len(records) - len(remaining)
    save_history(remaining, history_file)
    return removed_count


def get_user_stats(user_id: str, history_file: str = Config.HISTORY_FILE) -> Dict[str, Any]:
    user_records = get_user_history(user_id, history_file)
    total_sessions = len(user_records)
    total_signs = sum(len(r.get("recognized_signs", [])) for r in user_records)
    return {
        "total_sessions": total_sessions,
        "total_signs": total_signs,
        "recent_history": user_records[:5],
    }
