from fastapi import APIRouter

from backend.app.schemas.health import HealthResponse
from backend.app.services.health_service import build_health_payload


router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health_check():
    return build_health_payload()
