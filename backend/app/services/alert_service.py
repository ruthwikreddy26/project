from __future__ import annotations

from fastapi import HTTPException, status
from sqlmodel import Session, select, func

from backend.app.models.entities import AlertEvent
from backend.app.services.email_service import send_match_alert_email


def serialize_alert(alert: AlertEvent) -> dict:
    return {
        "id": alert.id,
        "submitted_by": alert.submitted_by,
        "alert_type": alert.alert_type,
        "severity": alert.severity,
        "title": alert.title,
        "message": alert.message,
        "source_key": alert.source_key,
        "is_read": alert.is_read,
        "created_on": alert.created_on,
    }


def list_alerts(
    session: Session,
    submitted_by: str | None = None,
    unread_only: bool = False,
    limit: int | None = None,
) -> list[dict]:
    query = select(AlertEvent).order_by(AlertEvent.created_on.desc())
    if submitted_by:
        query = query.where(AlertEvent.submitted_by == submitted_by)
    if unread_only:
        query = query.where(AlertEvent.is_read == False)  # noqa: E712
    alerts = session.exec(query).all()
    if limit is not None:
        alerts = alerts[:limit]
    return [serialize_alert(alert) for alert in alerts]


def unread_alert_count(session: Session, submitted_by: str | None = None) -> int:
    query = select(func.count(AlertEvent.id))
    if submitted_by:
        query = query.where(AlertEvent.submitted_by == submitted_by)
    query = query.where(AlertEvent.is_read == False)  # noqa: E712
    return int(session.exec(query).one())


def create_alert(
    session: Session,
    *,
    submitted_by: str | None,
    alert_type: str,
    severity: str,
    title: str,
    message: str,
    source_key: str | None = None,
) -> dict:
    if source_key:
        existing = session.exec(
            select(AlertEvent).where(AlertEvent.source_key == source_key)
        ).first()
        if existing:
            existing.submitted_by = submitted_by
            existing.alert_type = alert_type
            existing.severity = severity
            existing.title = title
            existing.message = message
            existing.is_read = False
            session.add(existing)
            session.commit()
            session.refresh(existing)
            return serialize_alert(existing)

    alert = AlertEvent(
        submitted_by=submitted_by,
        alert_type=alert_type,
        severity=severity,
        title=title,
        message=message,
        source_key=source_key,
        is_read=False,
    )
    session.add(alert)
    session.commit()
    session.refresh(alert)
    if alert.alert_type in {"match_found", "match_confirmed"}:
        send_match_alert_email(
            submitted_by=alert.submitted_by,
            title=alert.title,
            message=alert.message,
            alert_type=alert.alert_type,
        )
    return serialize_alert(alert)


def mark_alert_read(
    session: Session, alert_id: str, submitted_by: str | None = None
) -> dict:
    alert = session.get(AlertEvent, alert_id)
    if not alert:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Alert was not found.",
        )
    if submitted_by and alert.submitted_by not in {None, submitted_by}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to modify this alert.",
        )

    alert.is_read = True
    session.add(alert)
    session.commit()
    session.refresh(alert)
    return serialize_alert(alert)
