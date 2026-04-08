from fastapi import APIRouter, Depends
from sqlmodel import Session

from backend.app.api.deps import get_current_user
from backend.app.db.session import get_session
from backend.app.schemas.auth import UserProfile
from backend.app.schemas.dashboard import AlertResponse
from backend.app.services.auth_service import is_admin_user
from backend.app.services.alert_service import list_alerts, mark_alert_read


router = APIRouter()


@router.get("", response_model=list[AlertResponse])
def get_alerts(
    unread_only: bool = True,
    current_user: UserProfile = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    submitted_by = None if is_admin_user(current_user) else current_user.name
    return list_alerts(
        session,
        submitted_by=submitted_by,
        unread_only=unread_only,
        limit=20,
    )


@router.post("/{alert_id}/read", response_model=AlertResponse)
def read_alert(
    alert_id: str,
    current_user: UserProfile = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    return mark_alert_read(
        session,
        alert_id,
        submitted_by=None if is_admin_user(current_user) else current_user.name,
    )
