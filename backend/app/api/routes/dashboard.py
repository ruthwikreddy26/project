from fastapi import APIRouter, Depends
from sqlmodel import Session

from backend.app.api.deps import get_current_user
from backend.app.db.session import get_session
from backend.app.schemas.auth import UserProfile
from backend.app.schemas.dashboard import DashboardSummaryResponse
from backend.app.services.dashboard_service import build_dashboard_summary


router = APIRouter()


@router.get("/summary", response_model=DashboardSummaryResponse)
def get_dashboard_summary(
    current_user: UserProfile = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    return build_dashboard_summary(session, viewer=current_user)
