import json

from fastapi import HTTPException, status
from sqlmodel import Session, select

from backend.app.models.entities import PublicSubmission, RegisteredCase
from backend.app.services.image_processing import extract_face_mesh_landmarks
from backend.app.services.image_service import delete_image, save_image


STATUS_MAP = {
    "all": None,
    "open": "NF",
    "not_found": "NF",
    "found": "F",
}


def _normalize_status(status_value: str | None) -> str | None:
    if status_value is None:
        return None
    return STATUS_MAP.get(status_value.strip().lower(), status_value)


def _parse_optional_coordinate(
    raw_value: str | float | int | None,
    *,
    label: str,
    minimum: float,
    maximum: float,
) -> float | None:
    if raw_value in (None, ""):
        return None
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{label} must be a valid numeric value.",
        ) from exc

    if not minimum <= value <= maximum:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{label} must be between {minimum} and {maximum}.",
        )
    return value


def serialize_registered_case(case: RegisteredCase) -> dict:
    return {
        "id": case.id,
        "submitted_by": case.submitted_by,
        "name": case.name,
        "father_name": case.father_name,
        "age": case.age,
        "complainant_name": case.complainant_name,
        "complainant_mobile": case.complainant_mobile,
        "adhaar_card": case.adhaar_card,
        "last_seen": case.last_seen,
        "address": case.address,
        "latitude": case.latitude,
        "longitude": case.longitude,
        "status": case.status,
        "birth_marks": case.birth_marks,
        "matched_with": case.matched_with,
        "submitted_on": case.submitted_on,
        "image_url": f"/api/v1/assets/registered/{case.id}",
    }


def serialize_public_submission(submission: PublicSubmission) -> dict:
    return {
        "id": submission.id,
        "submitted_by": submission.submitted_by,
        "location": submission.location,
        "mobile": submission.mobile,
        "email": submission.email,
        "status": submission.status,
        "birth_marks": submission.birth_marks,
        "submitted_on": submission.submitted_on,
        "image_url": f"/api/v1/assets/public/{submission.id}",
    }


def _get_registered_case_model(
    session: Session,
    case_id: str,
    submitted_by: str | None = None,
    *,
    is_admin: bool = False,
) -> RegisteredCase:
    case = session.get(RegisteredCase, case_id)
    if not case:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Registered case was not found.",
        )
    if not is_admin and submitted_by and case.submitted_by != submitted_by:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to modify this missing-person record.",
        )
    return case


def list_registered_cases(
    session: Session, submitted_by: str | None = None, status_value: str | None = None
) -> list[dict]:
    query = select(RegisteredCase).order_by(RegisteredCase.submitted_on.desc())
    normalized_status = _normalize_status(status_value)
    if submitted_by:
        query = query.where(RegisteredCase.submitted_by == submitted_by)
    if normalized_status:
        query = query.where(RegisteredCase.status == normalized_status)
    cases = session.exec(query).all()
    return [serialize_registered_case(case) for case in cases]


def list_public_submissions(
    session: Session, status_value: str | None = None
) -> list[dict]:
    query = select(PublicSubmission).order_by(PublicSubmission.submitted_on.desc())
    normalized_status = _normalize_status(status_value)
    if normalized_status:
        query = query.where(PublicSubmission.status == normalized_status)
    submissions = session.exec(query).all()
    return [serialize_public_submission(submission) for submission in submissions]


def get_registered_case(
    session: Session,
    case_id: str,
    submitted_by: str | None = None,
    *,
    is_admin: bool = False,
) -> dict:
    case = _get_registered_case_model(
        session,
        case_id,
        submitted_by=submitted_by,
        is_admin=is_admin,
    )
    return serialize_registered_case(case)


def get_public_submission(session: Session, submission_id: str) -> dict:
    submission = session.get(PublicSubmission, submission_id)
    if not submission:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Public submission was not found.",
        )
    return serialize_public_submission(submission)


def create_registered_case(
    session: Session,
    payload: dict,
    image_bytes: bytes,
    filename: str,
    submitted_by: str,
) -> dict:
    face_mesh = extract_face_mesh_landmarks(image_bytes)
    if not face_mesh:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No face mesh landmarks were detected in the uploaded image.",
        )

    latitude = _parse_optional_coordinate(
        payload.get("latitude"),
        label="Latitude",
        minimum=-90.0,
        maximum=90.0,
    )
    longitude = _parse_optional_coordinate(
        payload.get("longitude"),
        label="Longitude",
        minimum=-180.0,
        maximum=180.0,
    )

    case = RegisteredCase(
        submitted_by=submitted_by,
        name=payload["name"],
        father_name=payload.get("father_name"),
        age=str(payload["age"]) if payload.get("age") not in (None, "") else None,
        complainant_name=payload.get("complainant_name"),
        complainant_mobile=payload.get("complainant_mobile"),
        adhaar_card=payload.get("adhaar_card"),
        last_seen=payload.get("last_seen"),
        address=payload.get("address"),
        latitude=latitude,
        longitude=longitude,
        face_mesh=json.dumps(face_mesh),
        status=payload.get("status", "NF"),
        birth_marks=payload.get("birth_marks"),
    )
    session.add(case)
    session.commit()
    session.refresh(case)
    save_image("registered", case.id, image_bytes, filename)
    return serialize_registered_case(case)


def update_registered_case(
    session: Session,
    case_id: str,
    payload: dict,
    submitted_by: str,
    *,
    is_admin: bool = False,
    image_bytes: bytes | None = None,
    filename: str | None = None,
) -> dict:
    case = _get_registered_case_model(
        session,
        case_id,
        submitted_by=submitted_by,
        is_admin=is_admin,
    )

    case.name = payload.get("name", case.name)
    case.father_name = payload.get("father_name")
    age_value = payload.get("age")
    case.age = str(age_value) if age_value not in (None, "") else None
    case.complainant_name = payload.get("complainant_name")
    case.complainant_mobile = payload.get("complainant_mobile")
    case.adhaar_card = payload.get("adhaar_card")
    case.last_seen = payload.get("last_seen")
    case.address = payload.get("address")
    case.latitude = _parse_optional_coordinate(
        payload.get("latitude"),
        label="Latitude",
        minimum=-90.0,
        maximum=90.0,
    )
    case.longitude = _parse_optional_coordinate(
        payload.get("longitude"),
        label="Longitude",
        minimum=-180.0,
        maximum=180.0,
    )
    case.birth_marks = payload.get("birth_marks")
    case.status = payload.get("status", case.status)
    if case.status != "F":
        case.matched_with = None

    if image_bytes:
        face_mesh = extract_face_mesh_landmarks(image_bytes)
        if not face_mesh:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No face mesh landmarks were detected in the uploaded image.",
            )
        case.face_mesh = json.dumps(face_mesh)
        save_image("registered", case.id, image_bytes, filename or "case.jpg")

    session.add(case)
    session.commit()
    session.refresh(case)
    return serialize_registered_case(case)


def delete_registered_case(
    session: Session,
    case_id: str,
    submitted_by: str,
    *,
    is_admin: bool = False,
) -> dict:
    case = _get_registered_case_model(
        session,
        case_id,
        submitted_by=submitted_by,
        is_admin=is_admin,
    )

    if case.matched_with:
        public_submission = session.get(PublicSubmission, case.matched_with)
        if public_submission:
            public_submission.status = "NF"
            session.add(public_submission)

    delete_image("registered", case.id)
    session.delete(case)
    session.commit()
    return {"message": f"Deleted missing-person record {case_id} successfully."}


def create_public_submission(
    session: Session, payload: dict, image_bytes: bytes, filename: str
) -> dict:
    face_mesh = extract_face_mesh_landmarks(image_bytes)
    if not face_mesh:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No face mesh landmarks were detected in the uploaded image.",
        )

    submission = PublicSubmission(
        submitted_by=payload.get("submitted_by"),
        location=payload.get("location"),
        email=payload.get("email"),
        mobile=payload["mobile"],
        face_mesh=json.dumps(face_mesh),
        birth_marks=payload.get("birth_marks"),
        status="NF",
    )
    session.add(submission)
    session.commit()
    session.refresh(submission)
    save_image("public", submission.id, image_bytes, filename)
    return serialize_public_submission(submission)
