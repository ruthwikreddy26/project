from datetime import datetime
from typing import Optional
from uuid import uuid4

from sqlmodel import Field, SQLModel


class PublicSubmission(SQLModel, table=True):
    __tablename__ = "publicsubmissions"

    id: str = Field(
        default_factory=lambda: str(uuid4()), primary_key=True, nullable=False
    )
    submitted_by: Optional[str] = Field(
        default=None, max_length=128, nullable=True, index=True
    )
    face_mesh: str = Field(nullable=False)
    location: Optional[str] = Field(default=None, max_length=128, nullable=True)
    mobile: str = Field(max_length=20, nullable=False)
    email: Optional[str] = Field(default=None, max_length=128, nullable=True)
    status: str = Field(max_length=16, nullable=False, index=True)
    birth_marks: Optional[str] = Field(default=None, max_length=512, nullable=True)
    submitted_on: datetime = Field(
        default_factory=datetime.utcnow, nullable=False, index=True
    )


class RegisteredCase(SQLModel, table=True):
    __tablename__ = "registeredcases"

    id: str = Field(
        default_factory=lambda: str(uuid4()), primary_key=True, nullable=False
    )
    submitted_by: str = Field(max_length=64, nullable=False, index=True)
    name: str = Field(max_length=128, nullable=False)
    father_name: Optional[str] = Field(default=None, max_length=128, nullable=True)
    age: Optional[str] = Field(default=None, max_length=8, nullable=True)
    complainant_name: Optional[str] = Field(default=None, max_length=128, nullable=True)
    complainant_mobile: Optional[str] = Field(
        default=None, max_length=20, nullable=True
    )
    adhaar_card: Optional[str] = Field(default=None, max_length=16, nullable=True)
    last_seen: Optional[str] = Field(default=None, max_length=128, nullable=True)
    address: Optional[str] = Field(default=None, max_length=512, nullable=True)
    latitude: Optional[float] = Field(default=None, nullable=True)
    longitude: Optional[float] = Field(default=None, nullable=True)
    face_mesh: str = Field(nullable=False)
    submitted_on: datetime = Field(
        default_factory=datetime.utcnow, nullable=False, index=True
    )
    status: str = Field(max_length=16, nullable=False, index=True)
    birth_marks: Optional[str] = Field(default=None, max_length=512, nullable=True)
    matched_with: Optional[str] = Field(default=None, nullable=True, index=True)


class AlertEvent(SQLModel, table=True):
    __tablename__ = "alertevents"

    id: str = Field(
        default_factory=lambda: str(uuid4()), primary_key=True, nullable=False
    )
    submitted_by: Optional[str] = Field(
        default=None, max_length=64, nullable=True, index=True
    )
    alert_type: str = Field(max_length=64, nullable=False)
    severity: str = Field(max_length=16, nullable=False, default="info")
    title: str = Field(max_length=160, nullable=False)
    message: str = Field(max_length=512, nullable=False)
    source_key: Optional[str] = Field(
        default=None, max_length=160, nullable=True, index=True
    )
    is_read: bool = Field(default=False, nullable=False, index=True)
    created_on: datetime = Field(
        default_factory=datetime.utcnow, nullable=False, index=True
    )
