from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from sqlmodel import Session

from backend.app.api.deps import require_admin_user
from backend.app.db.session import get_session
from backend.app.schemas.auth import UserProfile
from backend.app.schemas.common import MessageResponse
from backend.app.schemas.dashboard import ModelStatusResponse
from backend.app.schemas.matches import (
    FaceRecognitionResponse,
    ImageSearchResponse,
    PredictionResponse,
    MatchRunResponse,
    RetrainResponse,
)
from backend.app.services.face_recognition_service import recognize_face_match
from backend.app.services.model_service import (
    confirm_match,
    get_model_status,
    predict_registered_case,
    retrain_model,
    run_match_review,
    search_registered_cases,
)


router = APIRouter()


@router.get("/review", response_model=MatchRunResponse)
def review_matches(
    threshold: float | None = Query(default=None, ge=0),
    auto_retrain: bool = Query(default=False),
    current_user: UserProfile = Depends(require_admin_user),
    session: Session = Depends(get_session),
):
    return run_match_review(session, threshold=threshold, auto_retrain=auto_retrain)


@router.post("/confirm", response_model=MessageResponse)
def confirm_match_pair(
    registered_case_id: str,
    public_submission_id: str,
    current_user: UserProfile = Depends(require_admin_user),
    session: Session = Depends(get_session),
):
    return confirm_match(session, registered_case_id, public_submission_id)


@router.get("/model/status", response_model=ModelStatusResponse)
def model_status(current_user: UserProfile = Depends(require_admin_user)):
    return get_model_status()


@router.post("/model/retrain", response_model=RetrainResponse)
def retrain_model_endpoint(
    current_user: UserProfile = Depends(require_admin_user),
    session: Session = Depends(get_session),
):
    return retrain_model(session)


@router.post("/search", response_model=ImageSearchResponse)
async def search_matches_by_image(
    image: UploadFile = File(...),
    threshold: float | None = Form(default=None),
    top_k: int = Form(default=5),
    auto_retrain: bool = Form(default=True),
    current_user: UserProfile = Depends(require_admin_user),
    session: Session = Depends(get_session),
):
    image_bytes = await image.read()
    return search_registered_cases(
        session,
        image_bytes=image_bytes,
        threshold=threshold,
        top_k=top_k,
        auto_retrain=auto_retrain,
    )


@router.post("/predict", response_model=PredictionResponse)
async def predict_case(
    image: UploadFile | None = File(default=None),
    feature_values: str | None = Form(default=None),
    threshold: float | None = Form(default=None),
    top_k: int = Form(default=5),
    auto_retrain: bool = Form(default=True),
    current_user: UserProfile = Depends(require_admin_user),
    session: Session = Depends(get_session),
):
    image_bytes = await image.read() if image is not None else None
    return predict_registered_case(
        session,
        image_bytes=image_bytes,
        feature_values=feature_values,
        threshold=threshold,
        top_k=top_k,
        auto_retrain=auto_retrain,
    )


@router.post("/face-recognition", response_model=FaceRecognitionResponse)
async def match_faces_from_image(
    image: UploadFile = File(...),
    tolerance: float = Form(default=0.6),
    top_k: int = Form(default=5),
    current_user: UserProfile = Depends(require_admin_user),
    session: Session = Depends(get_session),
):
    image_bytes = await image.read()
    return recognize_face_match(
        session,
        image_bytes=image_bytes,
        tolerance=tolerance,
        top_k=top_k,
    )
