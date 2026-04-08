from __future__ import annotations

from datetime import datetime, timezone

from sqlmodel import Session

from backend.app.core.config import settings
from backend.app.db.session import engine
from backend.app.services.face_recognition_service import get_face_recognition_status
from backend.app.services.model_service import get_model_status


def _database_health() -> dict:
    try:
        with engine.connect() as connection:
            connection.exec_driver_sql("SELECT 1")
        return {
            "status": "ok",
            "backend": settings.database_backend,
            "url": settings.database_display_url,
            "message": None,
        }
    except Exception as exc:  # pragma: no cover - runtime environment dependent
        return {
            "status": "error",
            "backend": settings.database_backend,
            "url": settings.database_display_url,
            "message": str(exc),
        }


def build_health_payload() -> dict:
    database_status = _database_health()
    model_status = get_model_status()

    if database_status["status"] == "ok":
        try:
            with Session(engine) as session:
                face_recognition_status = get_face_recognition_status(session)
        except Exception as exc:  # pragma: no cover - runtime environment dependent
            face_recognition_status = {
                "available": False,
                "library": "face_recognition",
                "dataset_size": None,
                "encodable_dataset_size": None,
                "message": f"Face dataset could not be inspected: {exc}",
            }
    else:
        face_recognition_status = get_face_recognition_status()

    overall_status = "ok"
    if database_status["status"] != "ok":
        overall_status = "error"
    elif not model_status.get("available") or not face_recognition_status.get("available"):
        overall_status = "degraded"

    return {
        "status": overall_status,
        "application": settings.app_name,
        "version": settings.version,
        "environment": settings.environment,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "database": database_status,
        "model": model_status,
        "face_recognition": face_recognition_status,
    }
