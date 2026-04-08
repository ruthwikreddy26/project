from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.app.models.entities import RegisteredCase


MIN_TRAINING_SAMPLES = 8
MAX_PREDICTIONS = 10


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _days_open(case: RegisteredCase, now_utc: datetime) -> int:
    submitted_on = _as_utc(case.submitted_on)
    delta_days = (now_utc - submitted_on).total_seconds() / 86400
    return max(int(delta_days), 0)


def _parse_age(age_value: str | None) -> float | None:
    if not age_value:
        return None
    try:
        parsed = float(age_value)
    except (TypeError, ValueError):
        return None
    if parsed < 0:
        return None
    return parsed


def _bool_feature(value: str | float | int | None) -> float:
    if value in (None, ""):
        return 0.0
    return 1.0


def _case_features(
    case: RegisteredCase,
    now_utc: datetime,
    *,
    median_age: float,
) -> list[float]:
    age_value = _parse_age(case.age)
    age_missing = 1.0 if age_value is None else 0.0
    age_filled = median_age if age_value is None else age_value
    return [
        float(age_filled),
        age_missing,
        float(_days_open(case, now_utc)),
        _bool_feature(case.latitude) * _bool_feature(case.longitude),
        _bool_feature(case.address),
        _bool_feature(case.last_seen),
        _bool_feature(case.birth_marks),
        _bool_feature(case.complainant_mobile),
        _bool_feature(case.complainant_name),
        _bool_feature(case.father_name),
        _bool_feature(case.adhaar_card),
    ]


def _clip_probability(value: float) -> float:
    return float(min(max(value, 0.01), 0.99))


def _confidence_label(probability: float) -> str:
    if probability >= 0.75:
        return "High"
    if probability >= 0.5:
        return "Medium"
    return "Low"


def _fallback_probability(
    case: RegisteredCase,
    *,
    base_rate: float,
    now_utc: datetime,
) -> float:
    score = base_rate
    days_open = _days_open(case, now_utc)
    if case.last_seen:
        score += 0.05
    if case.latitude is not None and case.longitude is not None:
        score += 0.03
    if case.birth_marks:
        score += 0.02
    if case.complainant_mobile:
        score += 0.02
    if days_open > 180:
        score -= 0.08
    elif days_open > 90:
        score -= 0.04
    return _clip_probability(score)


def _serialize_prediction(
    case: RegisteredCase,
    *,
    probability: float,
    now_utc: datetime,
) -> dict:
    probability_percent = round(probability * 100, 2)
    return {
        "case_id": case.id,
        "name": case.name,
        "submitted_by": case.submitted_by,
        "status": case.status,
        "submitted_on": case.submitted_on,
        "days_open": _days_open(case, now_utc),
        "probability_found": probability_percent,
        "confidence": _confidence_label(probability),
    }


def build_finding_probability_summary(cases: list[RegisteredCase]) -> dict:
    now_utc = datetime.now(timezone.utc)
    active_cases = [case for case in cases if case.status == "NF"]
    found_cases = [case for case in cases if case.status == "F"]
    missing_cases = [case for case in cases if case.status == "NF"]
    total_labeled = len(found_cases) + len(missing_cases)

    # Laplace smoothing to avoid 0/100% base rates on tiny datasets.
    base_rate = (len(found_cases) + 1) / (total_labeled + 2) if total_labeled else 0.5
    found_samples = len(found_cases)
    missing_samples = len(missing_cases)

    if not active_cases:
        return {
            "finding_probability_model": {
                "method": "historical-logistic-regression",
                "trained_samples": total_labeled,
                "found_samples": found_samples,
                "missing_samples": missing_samples,
                "base_found_rate": round(base_rate * 100, 2),
            },
            "finding_probability_predictions": [],
        }

    age_values = [age for age in (_parse_age(case.age) for case in cases) if age is not None]
    median_age = float(np.median(age_values)) if age_values else 25.0

    probabilities_by_case: dict[str, float] = {}
    method = "historical-logistic-regression"
    use_ml = total_labeled >= MIN_TRAINING_SAMPLES and found_samples > 0 and missing_samples > 0

    if use_ml:
        try:
            train_x = np.array(
                [_case_features(case, now_utc, median_age=median_age) for case in cases],
                dtype=float,
            )
            train_y = np.array([1 if case.status == "F" else 0 for case in cases], dtype=int)

            model: Pipeline = Pipeline(
                steps=[
                    ("scale", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=500,
                            class_weight="balanced",
                            random_state=42,
                        ),
                    ),
                ]
            )
            model.fit(train_x, train_y)

            open_x = np.array(
                [
                    _case_features(case, now_utc, median_age=median_age)
                    for case in active_cases
                ],
                dtype=float,
            )
            predicted_probabilities = model.predict_proba(open_x)[:, 1]
            probabilities_by_case = {
                case.id: _clip_probability(float(probability))
                for case, probability in zip(active_cases, predicted_probabilities)
            }
        except Exception:
            # Fallback keeps dashboard available even if ML training is unstable.
            use_ml = False

    if not use_ml:
        method = "historical-heuristic-fallback"
        probabilities_by_case = {
            case.id: _fallback_probability(case, base_rate=base_rate, now_utc=now_utc)
            for case in active_cases
        }

    predictions = sorted(
        [
            _serialize_prediction(
                case,
                probability=probabilities_by_case.get(case.id, base_rate),
                now_utc=now_utc,
            )
            for case in active_cases
        ],
        key=lambda item: item["probability_found"],
        reverse=True,
    )[:MAX_PREDICTIONS]

    return {
        "finding_probability_model": {
            "method": method,
            "trained_samples": total_labeled,
            "found_samples": found_samples,
            "missing_samples": missing_samples,
            "base_found_rate": round(base_rate * 100, 2),
        },
        "finding_probability_predictions": predictions,
    }
