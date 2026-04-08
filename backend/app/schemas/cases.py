from datetime import datetime

from pydantic import BaseModel


class RegisteredCaseResponse(BaseModel):
    id: str
    submitted_by: str
    name: str
    father_name: str | None = None
    age: str | None = None
    complainant_name: str | None = None
    complainant_mobile: str | None = None
    adhaar_card: str | None = None
    last_seen: str | None = None
    address: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    status: str
    birth_marks: str | None = None
    matched_with: str | None = None
    submitted_on: datetime
    image_url: str | None = None


class PublicSubmissionResponse(BaseModel):
    id: str
    submitted_by: str | None = None
    location: str | None = None
    mobile: str
    email: str | None = None
    status: str
    birth_marks: str | None = None
    submitted_on: datetime
    image_url: str | None = None
