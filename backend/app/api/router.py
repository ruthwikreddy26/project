from fastapi import APIRouter

from backend.app.api.routes import alerts, assets, auth, cases, dashboard, health, matches, submissions


api_router = APIRouter()
api_router.include_router(health.router, tags=["health"])
api_router.include_router(auth.router, prefix="/auth", tags=["auth"])
api_router.include_router(dashboard.router, prefix="/dashboard", tags=["dashboard"])
api_router.include_router(alerts.router, prefix="/alerts", tags=["alerts"])
api_router.include_router(cases.router, prefix="/cases", tags=["cases"])
api_router.include_router(submissions.router, prefix="/submissions", tags=["submissions"])
api_router.include_router(matches.router, prefix="/matches", tags=["matches"])
api_router.include_router(assets.router, prefix="/assets", tags=["assets"])
