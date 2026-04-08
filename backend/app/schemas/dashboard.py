from datetime import datetime

from pydantic import BaseModel

from backend.app.schemas.cases import PublicSubmissionResponse, RegisteredCaseResponse


class AlertResponse(BaseModel):
    id: str
    submitted_by: str | None = None
    alert_type: str
    severity: str
    title: str
    message: str
    source_key: str | None = None
    is_read: bool
    created_on: datetime


class ModelStatusResponse(BaseModel):
    available: bool
    source: str | None = None
    path: str
    trained_case_count: int | None = None
    feature_count: int | None = None
    neighbor_count: int | None = None
    last_trained_at: str | None = None
    format_version: str | None = None
    message: str | None = None


class FindingProbabilityModelResponse(BaseModel):
    method: str
    trained_samples: int
    found_samples: int
    missing_samples: int
    base_found_rate: float


class FindingProbabilityResponse(BaseModel):
    case_id: str
    name: str
    submitted_by: str | None = None
    status: str
    submitted_on: datetime
    days_open: int
    probability_found: float
    confidence: str


class DashboardSummaryResponse(BaseModel):
    registered_cases_total: int
    open_cases: int
    found_cases: int
    public_submissions_total: int
    pending_public_submissions: int
    confirmed_matches: int
    unread_alert_count: int
    alerts: list[AlertResponse]
    recent_registered_cases: list[RegisteredCaseResponse]
    recent_public_submissions: list[PublicSubmissionResponse]
    model_status: ModelStatusResponse
    finding_probability_model: FindingProbabilityModelResponse
    finding_probability_predictions: list[FindingProbabilityResponse]
