from __future__ import annotations

from datetime import datetime

import streamlit as st


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Source+Sans+3:wght@400;600;700&display=swap');

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(255, 204, 170, 0.48), transparent 30%),
                radial-gradient(circle at top right, rgba(88, 164, 176, 0.24), transparent 28%),
                linear-gradient(180deg, #fff8f0 0%, #f2f6fb 100%);
            color: #12303b;
        }

        html, body, [class*="css"] {
            font-family: "Source Sans 3", sans-serif;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #163541 0%, #1c4655 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }

        [data-testid="stSidebar"] * {
            color: #f6fbff;
        }

        [data-testid="stSidebar"] [data-baseweb="radio"] label {
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            margin-bottom: 0.45rem;
            padding: 0.45rem 0.65rem;
        }

        .hero-card, .panel-card, .metric-card {
            background: rgba(255, 255, 255, 0.78);
            border: 1px solid rgba(18, 48, 59, 0.08);
            border-radius: 24px;
            padding: 1.2rem 1.35rem;
            box-shadow: 0 18px 45px rgba(22, 53, 65, 0.08);
            backdrop-filter: blur(14px);
        }

        .hero-card h1, .section-title {
            font-family: "Space Grotesk", sans-serif;
        }

        .section-title {
            font-size: 1.05rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
            color: #173643;
        }

        .section-copy {
            margin: 0;
            color: #47606a;
            font-size: 0.98rem;
        }

        .metric-label {
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #54707c;
        }

        .metric-value {
            font-family: "Space Grotesk", sans-serif;
            font-size: 2rem;
            font-weight: 700;
            color: #0f2d38;
            line-height: 1.1;
        }

        .pill {
            display: inline-block;
            padding: 0.3rem 0.65rem;
            border-radius: 999px;
            background: rgba(255, 145, 77, 0.16);
            color: #9b4b0f;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.03em;
        }

        .sidebar-card {
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 18px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.85rem;
        }

        .sidebar-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: rgba(246, 251, 255, 0.72);
        }

        .sidebar-value {
            font-family: "Space Grotesk", sans-serif;
            font-size: 1.05rem;
            font-weight: 700;
            color: #ffffff;
            margin-top: 0.2rem;
        }

        .signal-card {
            border-radius: 18px;
            padding: 0.95rem 1rem;
            border: 1px solid rgba(18, 48, 59, 0.08);
            margin-bottom: 0.75rem;
        }

        .signal-card.info {
            background: rgba(42, 111, 120, 0.1);
        }

        .signal-card.warning {
            background: rgba(217, 93, 57, 0.11);
        }

        .signal-card.success {
            background: rgba(42, 157, 143, 0.12);
        }

        .signal-title {
            font-family: "Space Grotesk", sans-serif;
            font-size: 0.95rem;
            margin-bottom: 0.2rem;
            color: #173643;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, eyebrow: str | None = None) -> None:
    eyebrow_markup = f'<div class="pill">{eyebrow}</div>' if eyebrow else ""
    st.markdown(
        f"""
        <div class="hero-card">
            {eyebrow_markup}
            <h1 style="margin: 0.8rem 0 0.5rem 0; color: #102d38;">{title}</h1>
            <p class="section-copy">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(title: str, subtitle: str | None = None) -> None:
    subtitle_markup = f'<p class="section-copy">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f"""
        <div class="panel-card">
            <div class="section-title">{title}</div>
            {subtitle_markup}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str | int, hint: str | None = None) -> None:
    hint_markup = f'<p class="section-copy" style="margin-top:0.4rem;">{hint}</p>' if hint else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {hint_markup}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_card(label: str, value: str, caption: str | None = None) -> None:
    caption_markup = (
        f'<p class="section-copy" style="color: rgba(246, 251, 255, 0.78); margin-top: 0.35rem;">{caption}</p>'
        if caption
        else ""
    )
    st.markdown(
        f"""
        <div class="sidebar-card">
            <div class="sidebar-label">{label}</div>
            <div class="sidebar-value">{value}</div>
            {caption_markup}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_signal_card(title: str, detail: str, tone: str = "info") -> None:
    st.markdown(
        f"""
        <div class="signal-card {tone}">
            <div class="signal-title">{title}</div>
            <p class="section-copy" style="margin: 0;">{detail}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_status(status: str | None) -> str:
    if status == "F":
        return "Found"
    if status == "NF":
        return "Open"
    return status or "Unknown"


def format_datetime(value: str | None) -> str:
    if not value:
        return "N/A"
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).strftime(
            "%d %b %Y, %I:%M %p"
        )
    except ValueError:
        return value
