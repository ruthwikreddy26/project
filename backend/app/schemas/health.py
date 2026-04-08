from pydantic import BaseModel

from backend.app.schemas.dashboard import ModelStatusResponse


class DatabaseHealthResponse(BaseModel):
    status: str
    backend: str
    url: str
    message: str | None = None


class FaceRecognitionHealthResponse(BaseModel):
    available: bool
    library: str | None = None
    dataset_size: int | None = None
    encodable_dataset_size: int | None = None
    message: str | None = None


class HealthResponse(BaseModel):
    status: str
    application: str
    version: str
    environment: str
    timestamp: str
    database: DatabaseHealthResponse
    model: ModelStatusResponse
    face_recognition: FaceRecognitionHealthResponse
