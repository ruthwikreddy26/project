from __future__ import annotations

import json
import pickle
import warnings
from datetime import datetime, timezone
from typing import Any

import numpy as np
from fastapi import HTTPException, status
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sqlmodel import Session, select

from backend.app.core.config import settings
from backend.app.models.entities import PublicSubmission, RegisteredCase
from backend.app.services.alert_service import create_alert
from backend.app.services.case_service import (
    serialize_public_submission,
    serialize_registered_case,
)
from backend.app.services.image_processing import extract_face_mesh_landmarks


_MODEL_CACHE: dict[str, Any] = {"mtime": None, "bundle": None, "error": None}


def _normalize_model_bundle(raw_bundle: Any) -> tuple[dict | None, str | None]:
    if isinstance(raw_bundle, dict):
        label_encoder = raw_bundle.get("label_encoder")
        classifier = raw_bundle.get("classifier")
        sample_case_ids = raw_bundle.get("sample_case_ids")
        format_version = raw_bundle.get("format_version", "3.0")
        trained_at = raw_bundle.get("trained_at")
    elif isinstance(raw_bundle, tuple) and len(raw_bundle) == 2:
        label_encoder, classifier = raw_bundle
        sample_case_ids = None
        format_version = "legacy-tuple"
        trained_at = None
    else:
        return None, "Model file format is invalid."

    if label_encoder is None or classifier is None:
        return None, "Model file is missing classifier metadata."

    return {
        "label_encoder": label_encoder,
        "classifier": classifier,
        "sample_case_ids": sample_case_ids,
        "format_version": format_version,
        "trained_at": trained_at,
    }, None


def _load_model_bundle():
    if not settings.model_path.exists():
        _MODEL_CACHE.update({"mtime": None, "bundle": None, "error": "Model file was not found."})
        return None, "Model file was not found."

    modified_at = settings.model_path.stat().st_mtime
    if _MODEL_CACHE["mtime"] == modified_at:
        return _MODEL_CACHE["bundle"], _MODEL_CACHE["error"]

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with settings.model_path.open("rb") as model_file:
                raw_bundle = pickle.load(model_file)
        bundle, error_message = _normalize_model_bundle(raw_bundle)
    except Exception as exc:  # pragma: no cover - model file may vary by environment
        bundle, error_message = None, str(exc)

    _MODEL_CACHE.update(
        {
            "mtime": modified_at,
            "bundle": bundle,
            "error": error_message,
        }
    )
    return bundle, error_message


def _set_cached_model_bundle(bundle: dict) -> None:
    modified_at = settings.model_path.stat().st_mtime if settings.model_path.exists() else None
    _MODEL_CACHE.update({"mtime": modified_at, "bundle": bundle, "error": None})


def get_model_status() -> dict:
    bundle, error_message = _load_model_bundle()
    last_trained_at = None
    feature_count = None
    neighbor_count = None
    trained_case_count = None
    source = None
    format_version = None

    if settings.model_path.exists():
        last_trained_at = datetime.fromtimestamp(
            settings.model_path.stat().st_mtime, tz=timezone.utc
        ).isoformat()

    if bundle:
        label_encoder = bundle["label_encoder"]
        classifier = bundle["classifier"]
        sample_case_ids = bundle.get("sample_case_ids") or []
        trained_case_count = len(sample_case_ids) or len(
            getattr(label_encoder, "classes_", [])
        )
        feature_count = getattr(classifier, "n_features_in_", None)
        neighbor_count = getattr(classifier, "n_neighbors", None)
        source = settings.model_path.name
        format_version = bundle.get("format_version")

    return {
        "available": bundle is not None,
        "source": source,
        "path": str(settings.model_path),
        "trained_case_count": trained_case_count,
        "feature_count": feature_count,
        "neighbor_count": neighbor_count,
        "last_trained_at": last_trained_at,
        "format_version": format_version,
        "message": error_message,
    }


def _ensure_model_bundle(session: Session, auto_retrain: bool):
    bundle, error_message = _load_model_bundle()
    if bundle is None and auto_retrain:
        retrain_model(session)
        bundle, error_message = _load_model_bundle()

    if bundle is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=error_message or "A trained model is required before matching.",
        )
    return bundle


def _parse_feature_values(feature_values: str) -> np.ndarray:
    raw_value = feature_values.strip()
    if not raw_value:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Prediction data input is empty.",
        )

    try:
        if raw_value.startswith("["):
            parsed = json.loads(raw_value)
        else:
            parsed = [value.strip() for value in raw_value.split(",") if value.strip()]
        vector = np.array(parsed, dtype=float)
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Prediction data must be a JSON array or comma-separated numeric values.",
        ) from exc

    if vector.ndim != 1 or vector.size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Prediction data must resolve to a one-dimensional numeric vector.",
        )

    return vector


def _parse_stored_feature_vector(face_mesh: str, label: str) -> np.ndarray:
    try:
        vector = np.array(json.loads(face_mesh), dtype=float)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Stored face-mesh data for {label} is invalid.",
        ) from exc

    if vector.ndim != 1 or vector.size == 0:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Stored face-mesh data for {label} is empty or malformed.",
        )
    return vector


def _distance_to_similarity_score(distance: float, threshold: float) -> float:
    if threshold <= 0:
        return 0.0
    similarity = 1.0 - (float(distance) / threshold)
    return round(min(100.0, max(0.0, similarity * 100.0)), 2)


def _serialize_prediction_result(
    registered_case: RegisteredCase, distance: float, threshold: float
) -> dict:
    case_payload = serialize_registered_case(registered_case)
    return {
        "case_id": registered_case.id,
        "name": registered_case.name,
        "status": registered_case.status,
        "age": registered_case.age,
        "last_seen": registered_case.last_seen,
        "address": registered_case.address,
        "birth_marks": registered_case.birth_marks,
        "submitted_by": registered_case.submitted_by,
        "image_url": case_payload["image_url"],
        "distance": round(float(distance), 4),
        "similarity_score": _distance_to_similarity_score(distance, threshold),
    }


def _resolve_case_id_for_neighbor(bundle: dict, sample_index: int) -> str | None:
    sample_case_ids = bundle.get("sample_case_ids") or []
    if sample_index < len(sample_case_ids):
        return str(sample_case_ids[sample_index])

    classifier = bundle["classifier"]
    label_encoder = bundle["label_encoder"]
    encoded_targets = getattr(classifier, "_y", None)
    if encoded_targets is None or sample_index >= len(encoded_targets):
        return None

    encoded_label = int(encoded_targets[sample_index])
    return str(label_encoder.inverse_transform([encoded_label])[0])


def _candidate_results_from_vector(
    session: Session,
    vector: np.ndarray,
    bundle: dict,
    threshold: float,
    top_k: int,
) -> list[dict]:
    classifier: KNeighborsClassifier = bundle["classifier"]
    label_encoder: LabelEncoder = bundle["label_encoder"]
    expected_feature_count = getattr(classifier, "n_features_in_", None)
    if expected_feature_count and len(vector) != expected_feature_count:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Prediction input has {len(vector)} values, but classifier.pkl expects "
                f"{expected_feature_count} values."
            ),
        )

    available_classes = len(getattr(label_encoder, "classes_", []))
    if available_classes == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The classifier does not contain any searchable cases yet.",
        )

    total_training_rows = getattr(classifier, "n_samples_fit_", available_classes)
    neighbor_count = max(1, min(max(1, top_k), total_training_rows))
    distances, indices = classifier.kneighbors([vector], n_neighbors=neighbor_count)

    results = []
    seen_case_ids = set()
    for distance, sample_index in zip(distances[0], indices[0]):
        case_id = _resolve_case_id_for_neighbor(bundle, int(sample_index))
        if not case_id or case_id in seen_case_ids:
            continue
        seen_case_ids.add(case_id)

        registered_case = session.get(RegisteredCase, case_id)
        if not registered_case or float(distance) > threshold:
            continue

        results.append(
            _serialize_prediction_result(registered_case, float(distance), threshold)
        )

    results.sort(key=lambda item: item["distance"])
    return results


def retrain_model(session: Session) -> dict:
    cases = session.exec(
        select(RegisteredCase).where(RegisteredCase.status == "NF")
    ).all()
    if not cases:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No open registered cases are available to train the model.",
        )

    labels = []
    feature_rows = []
    expected_feature_count = None
    for case in cases:
        vector = _parse_stored_feature_vector(case.face_mesh, f"registered case {case.id}")
        if expected_feature_count is None:
            expected_feature_count = vector.size
        elif vector.size != expected_feature_count:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=(
                    "Registered-case training data is inconsistent. "
                    f"Case {case.id} has {vector.size} values but {expected_feature_count} were expected."
                ),
            )
        labels.append(case.id)
        feature_rows.append(vector)

    feature_matrix = np.vstack(feature_rows)
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)
    n_neighbors = max(1, min(len(labels), 5))
    classifier = KNeighborsClassifier(
        n_neighbors=n_neighbors, algorithm="ball_tree", weights="distance"
    )
    classifier.fit(feature_matrix, encoded_labels)

    bundle = {
        "format_version": "3.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "label_encoder": label_encoder,
        "classifier": classifier,
        "sample_case_ids": labels,
    }
    settings.model_path.parent.mkdir(parents=True, exist_ok=True)
    with settings.model_path.open("wb") as model_file:
        pickle.dump(bundle, model_file)
    _set_cached_model_bundle(bundle)

    return {
        "message": "Model retrained successfully.",
        "trained_case_count": len(labels),
        "model_status": get_model_status(),
    }


def run_match_review(
    session: Session,
    threshold: float | None = None,
    auto_retrain: bool = False,
) -> dict:
    bundle = _ensure_model_bundle(session, auto_retrain)
    classifier: KNeighborsClassifier = bundle["classifier"]
    label_encoder: LabelEncoder = bundle["label_encoder"]
    expected_feature_count = getattr(classifier, "n_features_in_", None)
    distance_threshold = (
        settings.match_distance_threshold if threshold is None else threshold
    )
    open_submissions = session.exec(
        select(PublicSubmission).where(PublicSubmission.status == "NF")
    ).all()

    suggestions = []
    for submission in open_submissions:
        submission_vector = _parse_stored_feature_vector(
            submission.face_mesh, f"public submission {submission.id}"
        )
        if expected_feature_count and submission_vector.size != expected_feature_count:
            continue

        distance = float(
            classifier.kneighbors([submission_vector], n_neighbors=1)[0][0][0]
        )
        if distance > distance_threshold:
            continue

        predicted_label = classifier.predict([submission_vector])[0]
        registered_case_id = str(label_encoder.inverse_transform([predicted_label])[0])
        registered_case = session.get(RegisteredCase, registered_case_id)
        if not registered_case or registered_case.status != "NF":
            continue

        registered_case_payload = serialize_registered_case(registered_case)
        public_payload = serialize_public_submission(submission)
        create_alert(
            session,
            submitted_by=registered_case.submitted_by,
            alert_type="match_found",
            severity="warning",
            title="Potential Match Found",
            message=(
                f"A potential match was found for {registered_case.name}. "
                f"Review public submission {submission.id[:8]} and confirm the case."
            ),
            source_key=f"match-found:{registered_case.id}:{submission.id}",
        )
        suggestions.append(
            {
                "registered_case_id": registered_case.id,
                "registered_case_name": registered_case.name,
                "public_submission_id": submission.id,
                "public_submission_location": submission.location,
                "distance": round(distance, 4),
                "registered_case_image_url": registered_case_payload["image_url"],
                "public_submission_image_url": public_payload["image_url"],
                "registered_case_status": registered_case.status,
                "public_submission_status": submission.status,
            }
        )

    suggestions.sort(key=lambda item: item["distance"])
    message = (
        "Match suggestions generated successfully."
        if suggestions
        else "No candidate matches met the selected threshold."
    )
    return {
        "threshold": distance_threshold,
        "suggestion_count": len(suggestions),
        "suggestions": suggestions,
        "model_status": get_model_status(),
        "message": message,
    }


def search_registered_cases(
    session: Session,
    image_bytes: bytes,
    threshold: float | None = None,
    top_k: int = 5,
    auto_retrain: bool = True,
) -> dict:
    face_mesh = extract_face_mesh_landmarks(image_bytes)
    if not face_mesh:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No face mesh landmarks were detected in the uploaded image.",
        )

    bundle = _ensure_model_bundle(session, auto_retrain)
    distance_threshold = (
        settings.match_distance_threshold if threshold is None else threshold
    )
    query_vector = np.array(face_mesh, dtype=float)
    results = _candidate_results_from_vector(
        session,
        vector=query_vector,
        bundle=bundle,
        threshold=distance_threshold,
        top_k=top_k,
    )
    message = (
        "Image search completed successfully."
        if results
        else "No registered cases matched the uploaded image within the threshold."
    )
    return {
        "threshold": distance_threshold,
        "result_count": len(results),
        "results": results,
        "model_status": get_model_status(),
        "message": message,
    }


def predict_registered_case(
    session: Session,
    image_bytes: bytes | None = None,
    feature_values: str | None = None,
    threshold: float | None = None,
    top_k: int = 5,
    auto_retrain: bool = True,
) -> dict:
    if image_bytes is None and not feature_values:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either an image upload or numeric feature data for prediction.",
        )

    bundle = _ensure_model_bundle(session, auto_retrain)
    distance_threshold = (
        settings.match_distance_threshold if threshold is None else threshold
    )

    input_mode = "image"
    if image_bytes is not None:
        face_mesh = extract_face_mesh_landmarks(image_bytes)
        if not face_mesh:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No face mesh landmarks were detected in the uploaded image.",
            )
        query_vector = np.array(face_mesh, dtype=float)
    else:
        input_mode = "data"
        query_vector = _parse_feature_values(feature_values or "")

    candidates = _candidate_results_from_vector(
        session,
        vector=query_vector,
        bundle=bundle,
        threshold=distance_threshold,
        top_k=top_k,
    )
    top_matches = candidates[:5]
    predicted_result = top_matches[0] if top_matches else None
    message = (
        "Top similar matches generated successfully."
        if predicted_result
        else "No registered case matched the provided input within the threshold."
    )
    return {
        "input_mode": input_mode,
        "threshold": distance_threshold,
        "predicted_result": predicted_result,
        "candidate_count": len(top_matches),
        "candidates": top_matches,
        "top_matches": top_matches,
        "model_status": get_model_status(),
        "message": message,
    }


def confirm_match(
    session: Session, registered_case_id: str, public_submission_id: str
) -> dict:
    registered_case = session.get(RegisteredCase, registered_case_id)
    public_submission = session.get(PublicSubmission, public_submission_id)

    if not registered_case or not public_submission:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="The selected case or public submission could not be found.",
        )

    registered_case.status = "F"
    registered_case.matched_with = public_submission.id
    public_submission.status = "F"
    session.add(registered_case)
    session.add(public_submission)
    session.commit()

    create_alert(
        session,
        submitted_by=registered_case.submitted_by,
        alert_type="match_confirmed",
        severity="success",
        title="Match Confirmed",
        message=(
            f"{registered_case.name} has been marked as found after a confirmed match "
            f"with public submission {public_submission.id[:8]}."
        ),
        source_key=f"match-confirmed:{registered_case.id}:{public_submission.id}",
    )

    return {
        "message": (
            f"Marked registered case {registered_case.id} and public submission "
            f"{public_submission.id} as found."
        )
    }
