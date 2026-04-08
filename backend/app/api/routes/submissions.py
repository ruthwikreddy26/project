from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlmodel import Session

from backend.app.api.deps import require_admin_user
from backend.app.db.session import get_session
from backend.app.schemas.auth import UserProfile
from backend.app.schemas.cases import PublicSubmissionResponse
from backend.app.services.case_service import (
    create_public_submission,
    get_public_submission,
    list_public_submissions,
)


router = APIRouter()


@router.get("", response_model=list[PublicSubmissionResponse])
def get_submissions(
    status: str | None = None,
    current_user: UserProfile = Depends(require_admin_user),
    session: Session = Depends(get_session),
):
    return list_public_submissions(session, status_value=status)


@router.get("/{submission_id}", response_model=PublicSubmissionResponse)
def get_submission(
    submission_id: str,
    current_user: UserProfile = Depends(require_admin_user),
    session: Session = Depends(get_session),
):
    return get_public_submission(session, submission_id)


@router.post("", response_model=PublicSubmissionResponse)
async def create_submission(
    submitted_by: str | None = Form(default=None),
    location: str | None = Form(default=None),
    mobile: str = Form(...),
    email: str | None = Form(default=None),
    birth_marks: str | None = Form(default=None),
    image: UploadFile = File(...),
    session: Session = Depends(get_session),
):
    image_bytes = await image.read()
    payload = {
        "submitted_by": submitted_by,
        "location": location,
        "mobile": mobile,
        "email": email,
        "birth_marks": birth_marks,
    }
    return create_public_submission(
        session,
        payload=payload,
        image_bytes=image_bytes,
        filename=image.filename or "submission.jpg",
    )
