from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlmodel import Session

from backend.app.api.deps import get_current_user
from backend.app.db.session import get_session
from backend.app.schemas.auth import UserProfile
from backend.app.schemas.common import MessageResponse
from backend.app.schemas.cases import RegisteredCaseResponse
from backend.app.services.auth_service import is_admin_user
from backend.app.services.case_service import (
    create_registered_case,
    delete_registered_case,
    get_registered_case,
    list_registered_cases,
    update_registered_case,
)


router = APIRouter()


@router.get("", response_model=list[RegisteredCaseResponse])
def get_cases(
    status: str | None = None,
    current_user: UserProfile = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    submitted_by = None if is_admin_user(current_user) else current_user.name
    return list_registered_cases(
        session,
        submitted_by=submitted_by,
        status_value=status,
    )


@router.get("/{case_id}", response_model=RegisteredCaseResponse)
def get_case(
    case_id: str,
    current_user: UserProfile = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    is_admin = is_admin_user(current_user)
    return get_registered_case(
        session,
        case_id,
        submitted_by=None if is_admin else current_user.name,
        is_admin=is_admin,
    )


@router.post("", response_model=RegisteredCaseResponse)
async def create_case(
    name: str = Form(...),
    father_name: str | None = Form(default=None),
    age: str | None = Form(default=None),
    complainant_name: str | None = Form(default=None),
    complainant_mobile: str | None = Form(default=None),
    adhaar_card: str | None = Form(default=None),
    last_seen: str | None = Form(default=None),
    address: str | None = Form(default=None),
    latitude: str | None = Form(default=None),
    longitude: str | None = Form(default=None),
    birth_marks: str | None = Form(default=None),
    status: str = Form(default="NF"),
    image: UploadFile = File(...),
    current_user: UserProfile = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    image_bytes = await image.read()
    payload = {
        "name": name,
        "father_name": father_name,
        "age": age,
        "complainant_name": complainant_name,
        "complainant_mobile": complainant_mobile,
        "adhaar_card": adhaar_card,
        "last_seen": last_seen,
        "address": address,
        "latitude": latitude,
        "longitude": longitude,
        "birth_marks": birth_marks,
        "status": status,
    }
    return create_registered_case(
        session,
        payload=payload,
        image_bytes=image_bytes,
        filename=image.filename or "case.jpg",
        submitted_by=current_user.name,
    )


@router.put("/{case_id}", response_model=RegisteredCaseResponse)
async def update_case(
    case_id: str,
    name: str = Form(...),
    father_name: str | None = Form(default=None),
    age: str | None = Form(default=None),
    complainant_name: str | None = Form(default=None),
    complainant_mobile: str | None = Form(default=None),
    adhaar_card: str | None = Form(default=None),
    last_seen: str | None = Form(default=None),
    address: str | None = Form(default=None),
    latitude: str | None = Form(default=None),
    longitude: str | None = Form(default=None),
    birth_marks: str | None = Form(default=None),
    status: str = Form(default="NF"),
    image: UploadFile | None = File(default=None),
    current_user: UserProfile = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    is_admin = is_admin_user(current_user)
    image_bytes = await image.read() if image is not None else None
    payload = {
        "name": name,
        "father_name": father_name,
        "age": age,
        "complainant_name": complainant_name,
        "complainant_mobile": complainant_mobile,
        "adhaar_card": adhaar_card,
        "last_seen": last_seen,
        "address": address,
        "latitude": latitude,
        "longitude": longitude,
        "birth_marks": birth_marks,
        "status": status,
    }
    return update_registered_case(
        session,
        case_id=case_id,
        payload=payload,
        submitted_by=current_user.name,
        is_admin=is_admin,
        image_bytes=image_bytes,
        filename=image.filename if image is not None else None,
    )


@router.delete("/{case_id}", response_model=MessageResponse)
def delete_case(
    case_id: str,
    current_user: UserProfile = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    return delete_registered_case(
        session,
        case_id=case_id,
        submitted_by=current_user.name,
        is_admin=is_admin_user(current_user),
    )
