from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi import HTTPException, status
from sqlmodel import Session, select

from backend.app.models.entities import RegisteredCase
from backend.app.services.case_service import serialize_registered_case
from backend.app.services.image_service import resolve_image_path

try:
    import face_recognition as fr
except ImportError:  # pragma: no cover - environment dependent
    fr = None


FACE_RECOGNITION_TOLERANCE = 0.6
_ENCODING_CACHE: dict[str, tuple[float, np.ndarray | None]] = {}


def _ensure_face_recognition_available() -> None:
    if fr is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "face_recognition is not installed. Install the face_recognition "
                "library and its system dependencies to enable similarity matching."
            ),
        )


def _face_confidence(face_distance: float, face_match_threshold: float) -> float:
    if face_match_threshold <= 0:
        return 0.0
    similarity = 1.0 - (face_distance / face_match_threshold)
    return round(min(100.0, max(0.0, similarity * 100.0)), 2)


def _encoding_from_image_bytes(image_bytes: bytes) -> np.ndarray:
    _ensure_face_recognition_available()
    image = fr.load_image_file(BytesIO(image_bytes))
    encodings = fr.face_encodings(image)
    if not encodings:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No detectable face was found in the uploaded image.",
        )
    return np.array(encodings[0], dtype=float)


def _encoding_from_image_path(image_path: Path) -> np.ndarray | None:
    _ensure_face_recognition_available()
    resolved_path = str(image_path.resolve())
    modified_at = image_path.stat().st_mtime
    cached_value = _ENCODING_CACHE.get(resolved_path)
    if cached_value and cached_value[0] == modified_at:
        return cached_value[1]

    image = fr.load_image_file(str(image_path))
    encodings = fr.face_encodings(image)
    encoding = np.array(encodings[0], dtype=float) if encodings else None
    _ENCODING_CACHE[resolved_path] = (modified_at, encoding)
    return encoding


def get_face_recognition_status(session: Session | None = None) -> dict:
    available = fr is not None
    dataset_size = None
    encodable_dataset_size = None
    if session is not None:
        dataset_size = len(session.exec(select(RegisteredCase.id)).all())
        encodable_dataset_size = len(_load_face_dataset(session)[0]) if available else None
    return {
        "available": available,
        "library": "face_recognition" if available else None,
        "dataset_size": dataset_size,
        "encodable_dataset_size": encodable_dataset_size,
        "message": None
        if available
        else (
            "face_recognition is not installed in the current environment. "
            "Install it to enable face similarity matching."
        ),
    }


def _load_face_dataset(session: Session) -> tuple[list[dict], int]:
    cases = session.exec(
        select(RegisteredCase).order_by(RegisteredCase.submitted_on.desc())
    ).all()
    face_dataset = []
    for registered_case in cases:
        image_path = resolve_image_path("registered", registered_case.id)
        if not image_path:
            continue

        stored_encoding = _encoding_from_image_path(image_path)
        if stored_encoding is None:
            continue

        face_dataset.append(
            {
                "case": registered_case,
                "encoding": stored_encoding,
            }
        )
    return face_dataset, len(cases)


def recognize_face_match(
    session: Session,
    image_bytes: bytes,
    tolerance: float = FACE_RECOGNITION_TOLERANCE,
    top_k: int = 5,
) -> dict:
    _ensure_face_recognition_available()
    query_encoding = _encoding_from_image_bytes(image_bytes)
    face_dataset, total_cases = _load_face_dataset(session)

    matches = []
    for dataset_item in face_dataset:
        registered_case = dataset_item["case"]
        stored_encoding = dataset_item["encoding"]
        distance = float(fr.face_distance([stored_encoding], query_encoding)[0])
        similarity_percentage = _face_confidence(distance, tolerance)
        case_payload = serialize_registered_case(registered_case)
        matches.append(
            {
                "case_id": registered_case.id,
                "name": registered_case.name,
                "status": registered_case.status,
                "age": registered_case.age,
                "last_seen": registered_case.last_seen,
                "address": registered_case.address,
                "birth_marks": registered_case.birth_marks,
                "submitted_by": registered_case.submitted_by,
                "image_url": case_payload["image_url"],
                "distance": round(distance, 4),
                "similarity_score": similarity_percentage,
                "similarity_percentage": similarity_percentage,
                "is_match": distance <= tolerance,
            }
        )

    matches.sort(key=lambda item: item["distance"])
    shortlisted = matches[: max(1, top_k)]
    confirmed_matches = [match for match in shortlisted if match["is_match"]]

    message = (
        "Face recognition match completed successfully."
        if shortlisted
        else "No encodable faces were found in the stored dataset."
    )
    if shortlisted and not confirmed_matches:
        message = (
            "Closest faces were found, but none met the requested similarity tolerance."
        )

    return {
        "tolerance": tolerance,
        "dataset_size": total_cases,
        "encodable_dataset_size": len(face_dataset),
        "match_count": len(confirmed_matches),
        "top_match": shortlisted[0] if shortlisted else None,
        "matches": shortlisted,
        "status": get_face_recognition_status(session),
        "message": message,
    }
