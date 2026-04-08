from __future__ import annotations

import logging
import smtplib
from email.message import EmailMessage

from backend.app.core.config import settings
from backend.app.services.auth_service import find_user_profile


logger = logging.getLogger(__name__)


def _build_alert_email_message(
    *,
    recipient_email: str,
    recipient_name: str,
    title: str,
    message: str,
    alert_type: str,
) -> EmailMessage:
    subject = f"{settings.email_subject_prefix} {title}"
    text_body = (
        f"Hello {recipient_name},\n\n"
        f"{message}\n\n"
        f"Alert type: {alert_type}\n"
        f"Dashboard: {settings.dashboard_public_url}\n\n"
        "This message was generated automatically by the Missing Persons Intelligence Platform."
    )

    email_message = EmailMessage()
    email_message["Subject"] = subject
    email_message["From"] = (
        f"{settings.smtp_from_name} <{settings.smtp_from_email}>"
        if settings.smtp_from_name
        else settings.smtp_from_email
    )
    email_message["To"] = recipient_email
    email_message.set_content(text_body)
    return email_message


def _resolve_alert_recipients(submitted_by: str | None) -> list[tuple[str, str]]:
    recipients: list[tuple[str, str]] = []
    seen_addresses: set[str] = set()

    profile = find_user_profile(submitted_by)
    if profile and profile.email:
        normalized_email = profile.email.strip().lower()
        if normalized_email:
            recipients.append((profile.email, profile.name))
            seen_addresses.add(normalized_email)

    for configured_email in settings.alert_notification_emails:
        normalized_email = configured_email.strip().lower()
        if normalized_email and normalized_email not in seen_addresses:
            recipients.append((configured_email.strip(), "Alert Recipient"))
            seen_addresses.add(normalized_email)

    return recipients


def _send_email_message(email_message: EmailMessage) -> None:
    if settings.smtp_use_ssl:
        with smtplib.SMTP_SSL(
            settings.smtp_host,
            settings.smtp_port,
            timeout=settings.smtp_timeout_seconds,
        ) as smtp:
            if settings.smtp_username and settings.smtp_password:
                smtp.login(settings.smtp_username, settings.smtp_password)
            smtp.send_message(email_message)
        return

    with smtplib.SMTP(
        settings.smtp_host,
        settings.smtp_port,
        timeout=settings.smtp_timeout_seconds,
    ) as smtp:
        if settings.smtp_use_tls:
            smtp.starttls()
        if settings.smtp_username and settings.smtp_password:
            smtp.login(settings.smtp_username, settings.smtp_password)
        smtp.send_message(email_message)


def send_match_alert_email(
    *,
    submitted_by: str | None,
    title: str,
    message: str,
    alert_type: str,
) -> bool:
    if not settings.email_notifications_ready:
        return False

    recipients = _resolve_alert_recipients(submitted_by)
    if not recipients:
        logger.info(
            "Email notification skipped because no recipient email was found for identity '%s' and no configured alert recipient was provided.",
            submitted_by,
        )
        return False

    delivery_succeeded = False
    for recipient_email, recipient_name in recipients:
        email_message = _build_alert_email_message(
            recipient_email=recipient_email,
            recipient_name=recipient_name,
            title=title,
            message=message,
            alert_type=alert_type,
        )
        try:
            _send_email_message(email_message)
            delivery_succeeded = True
        except Exception:  # pragma: no cover - depends on external SMTP server
            logger.exception(
                "Failed to send match alert email to '%s' for alert '%s'.",
                recipient_email,
                title,
            )
    return delivery_succeeded
