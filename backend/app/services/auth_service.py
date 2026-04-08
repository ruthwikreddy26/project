from functools import lru_cache

import bcrypt
import yaml
from fastapi import HTTPException, status

from backend.app.core.config import settings
from backend.app.schemas.auth import UserProfile


ADMIN_ROLE_NAMES = {"admin", "administrator", "superadmin"}
USER_ROLE_NAMES = {"user", "officer", "investigator", "operator"}


@lru_cache(maxsize=1)
def _load_auth_config() -> dict:
    if not settings.login_config_path.exists():
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Authentication configuration file was not found.",
        )
    with settings.login_config_path.open("r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file) or {}


def get_user_directory() -> dict:
    config = _load_auth_config()
    return config.get("credentials", {}).get("usernames", {})


def normalize_role(role: str | None) -> str:
    normalized = str(role or "").strip().casefold()
    if normalized in ADMIN_ROLE_NAMES:
        return "Admin"
    if normalized in USER_ROLE_NAMES or not normalized:
        return "User"
    return str(role).strip().title()


def is_admin_role(role: str | None) -> bool:
    return normalize_role(role) == "Admin"


def is_admin_user(user: UserProfile | None) -> bool:
    if user is None:
        return False
    return is_admin_role(user.role)


def get_user_profile(username: str) -> UserProfile | None:
    user_record = get_user_directory().get(username)
    if not user_record:
        return None

    return UserProfile(
        username=username,
        name=user_record.get("name", username.title()),
        email=user_record.get("email"),
        city=user_record.get("city"),
        area=user_record.get("area"),
        role=normalize_role(user_record.get("role")),
    )


def find_user_profile(identity: str | None) -> UserProfile | None:
    if not identity:
        return None

    direct_profile = get_user_profile(identity)
    if direct_profile:
        return direct_profile

    normalized_identity = identity.strip().casefold()
    for username, user_record in get_user_directory().items():
        candidate_name = str(user_record.get("name", username)).strip().casefold()
        if candidate_name == normalized_identity:
            return get_user_profile(username)
    return None


def authenticate_user(username: str, password: str) -> UserProfile | None:
    user_record = get_user_directory().get(username)
    if not user_record:
        return None

    stored_hash = user_record.get("password", "").encode("utf-8")
    if not stored_hash or not bcrypt.checkpw(password.encode("utf-8"), stored_hash):
        return None

    return get_user_profile(username)
