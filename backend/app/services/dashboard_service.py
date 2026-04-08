from sqlmodel import Session, select

from backend.app.models.entities import PublicSubmission, RegisteredCase
from backend.app.schemas.auth import UserProfile
from backend.app.services.alert_service import list_alerts, unread_alert_count
from backend.app.services.auth_service import is_admin_user
from backend.app.services.case_service import (
    serialize_public_submission,
    serialize_registered_case,
)
from backend.app.services.finding_probability_service import (
    build_finding_probability_summary,
)
from backend.app.services.model_service import get_model_status


def build_dashboard_summary(session: Session, viewer: UserProfile) -> dict:
    admin_view = is_admin_user(viewer)

    registered_case_query = select(RegisteredCase).order_by(
        RegisteredCase.submitted_on.desc()
    )
    if not admin_view:
        registered_case_query = registered_case_query.where(
            RegisteredCase.submitted_by == viewer.name
        )
    registered_cases = session.exec(registered_case_query).all()

    if admin_view:
        public_submissions = session.exec(
            select(PublicSubmission).order_by(PublicSubmission.submitted_on.desc())
        ).all()
    else:
        public_submissions = []

    open_cases = [case for case in registered_cases if case.status == "NF"]
    found_cases = [case for case in registered_cases if case.status == "F"]
    pending_public_submissions = [
        submission for submission in public_submissions if submission.status == "NF"
    ]
    confirmed_matches = [
        submission for submission in public_submissions if submission.status == "F"
    ]
    probability_summary = build_finding_probability_summary(registered_cases)

    return {
        "registered_cases_total": len(registered_cases),
        "open_cases": len(open_cases),
        "found_cases": len(found_cases),
        "public_submissions_total": len(public_submissions),
        "pending_public_submissions": len(pending_public_submissions),
        "confirmed_matches": len(confirmed_matches),
        "unread_alert_count": unread_alert_count(
            session,
            submitted_by=None if admin_view else viewer.name,
        ),
        "alerts": list_alerts(
            session,
            submitted_by=None if admin_view else viewer.name,
            unread_only=True,
            limit=5,
        ),
        "recent_registered_cases": [
            serialize_registered_case(case) for case in registered_cases[:5]
        ],
        "recent_public_submissions": [
            serialize_public_submission(submission)
            for submission in public_submissions[:5]
        ],
        "model_status": get_model_status(),
        "finding_probability_model": probability_summary["finding_probability_model"],
        "finding_probability_predictions": probability_summary[
            "finding_probability_predictions"
        ],
    }
