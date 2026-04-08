from pydantic import BaseModel

from backend.app.schemas.dashboard import ModelStatusResponse


class MatchSuggestionResponse(BaseModel):
    registered_case_id: str
    registered_case_name: str | None = None
    public_submission_id: str
    public_submission_location: str | None = None
    distance: float
    registered_case_image_url: str | None = None
    public_submission_image_url: str | None = None
    registered_case_status: str
    public_submission_status: str


class MatchRunResponse(BaseModel):
    threshold: float
    suggestion_count: int
    suggestions: list[MatchSuggestionResponse]
    model_status: ModelStatusResponse
    message: str


class RetrainResponse(BaseModel):
    message: str
    trained_case_count: int
    model_status: ModelStatusResponse


class ImageSearchResultResponse(BaseModel):
    case_id: str
    name: str | None = None
    status: str
    age: str | None = None
    last_seen: str | None = None
    address: str | None = None
    birth_marks: str | None = None
    submitted_by: str | None = None
    image_url: str | None = None
    distance: float
    similarity_score: float


class FaceRecognitionStatusResponse(BaseModel):
    available: bool
    library: str | None = None
    dataset_size: int | None = None
    encodable_dataset_size: int | None = None
    message: str | None = None


class FaceRecognitionMatchResponse(ImageSearchResultResponse):
    similarity_percentage: float
    is_match: bool


class ImageSearchResponse(BaseModel):
    threshold: float
    result_count: int
    results: list[ImageSearchResultResponse]
    model_status: ModelStatusResponse
    message: str


class PredictionResponse(BaseModel):
    input_mode: str
    threshold: float
    predicted_result: ImageSearchResultResponse | None = None
    candidate_count: int
    candidates: list[ImageSearchResultResponse]
    top_matches: list[ImageSearchResultResponse]
    model_status: ModelStatusResponse
    message: str


class FaceRecognitionResponse(BaseModel):
    tolerance: float
    dataset_size: int
    encodable_dataset_size: int
    match_count: int
    top_match: FaceRecognitionMatchResponse | None = None
    matches: list[FaceRecognitionMatchResponse]
    status: FaceRecognitionStatusResponse
    message: str
