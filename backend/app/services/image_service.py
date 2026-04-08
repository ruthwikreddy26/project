import mimetypes
from pathlib import Path

from backend.app.core.config import settings


def _get_storage_dir(resource_type: str) -> Path:
    if resource_type == "registered":
        return settings.registered_uploads_dir
    if resource_type == "public":
        return settings.public_uploads_dir
    raise ValueError(f"Unsupported resource type: {resource_type}")


def save_image(resource_type: str, item_id: str, image_bytes: bytes, filename: str) -> Path:
    settings.ensure_directories()
    suffix = Path(filename).suffix.lower() or ".jpg"
    if suffix not in {".jpg", ".jpeg", ".png"}:
        suffix = ".jpg"
    delete_image(resource_type, item_id)
    target_path = _get_storage_dir(resource_type) / f"{item_id}{suffix}"
    target_path.write_bytes(image_bytes)
    return target_path


def resolve_image_path(resource_type: str, item_id: str) -> Path | None:
    search_roots = [_get_storage_dir(resource_type), settings.legacy_resources_dir]
    for root in search_roots:
        for suffix in (".jpg", ".jpeg", ".png"):
            candidate = root / f"{item_id}{suffix}"
            if candidate.exists():
                return candidate
    return None


def delete_image(resource_type: str, item_id: str) -> None:
    search_roots = [_get_storage_dir(resource_type), settings.legacy_resources_dir]
    for root in search_roots:
        for suffix in (".jpg", ".jpeg", ".png"):
            candidate = root / f"{item_id}{suffix}"
            if candidate.exists():
                candidate.unlink()


def get_content_type(path: Path) -> str:
    return mimetypes.guess_type(path.name)[0] or "application/octet-stream"
