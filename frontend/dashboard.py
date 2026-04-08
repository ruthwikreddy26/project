from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys

import altair as alt
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from frontend.components.layout import (
    format_datetime,
    format_status,
    inject_styles,
    render_hero,
    render_metric_card,
    render_section_title,
    render_sidebar_card,
    render_signal_card,
)
from frontend.services.api_client import APIClient, APIClientError


st.set_page_config(
    page_title="Missing Persons Dashboard",
    page_icon="M",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_styles()

DEFAULT_BACKEND_URL = os.getenv("BACKEND_BASE_URL", "http://127.0.0.1:8000")
CASE_STATUS_LABELS = {"Active": "NF", "Found": "F"}
ADMIN_WORKSPACES = [
    "Dashboard",
    "Add Missing Person",
    "Manage Missing Persons",
    "Public Submissions",
    "Match Center",
]
USER_WORKSPACES = [
    "Dashboard",
    "Add Missing Person",
    "Manage Missing Persons",
]


def status_label_to_code(label: str) -> str:
    return CASE_STATUS_LABELS.get(label, "NF")


def status_code_to_label(code: str | None) -> str:
    for label, value in CASE_STATUS_LABELS.items():
        if value == code:
            return label
    return "Active"


def normalize_role(role: str | None) -> str:
    normalized = str(role or "").strip().casefold()
    if normalized == "admin":
        return "Admin"
    return "User"


def current_user_role() -> str:
    return normalize_role(st.session_state.get("user", {}).get("role"))


def is_admin_user() -> bool:
    return current_user_role() == "Admin"


def available_workspaces() -> list[str]:
    if is_admin_user():
        return ADMIN_WORKSPACES
    return USER_WORKSPACES


def format_coordinates(latitude: float | None, longitude: float | None) -> str:
    if latitude is None or longitude is None:
        return "-"
    return f"{latitude:.5f}, {longitude:.5f}"


def coordinate_input_value(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6f}".rstrip("0").rstrip(".")


def init_state() -> None:
    st.session_state.setdefault("backend_url", DEFAULT_BACKEND_URL)
    st.session_state.setdefault("auth_token", None)
    st.session_state.setdefault("user", None)
    st.session_state.setdefault("workspace_selection", "Dashboard")
    st.session_state.setdefault("assistant_history", [])
    st.session_state.setdefault("assistant_query_input", "")
    st.session_state.setdefault("match_results", None)
    st.session_state.setdefault("prediction_result", None)
    st.session_state.setdefault("prediction_preview_bytes", None)
    st.session_state.setdefault("prediction_preview_name", None)
    st.session_state.setdefault("prediction_input_mode", None)
    st.session_state.setdefault("face_match_result", None)
    st.session_state.setdefault("face_match_preview_bytes", None)
    st.session_state.setdefault("face_match_preview_name", None)
    st.session_state.setdefault("face_match_camera_signature", None)


def client() -> APIClient:
    return APIClient(
        st.session_state["backend_url"], token=st.session_state.get("auth_token")
    )


def reset_auth() -> None:
    st.session_state["auth_token"] = None
    st.session_state["user"] = None
    st.session_state["workspace_selection"] = "Dashboard"
    st.session_state["assistant_history"] = []
    st.session_state["assistant_query_input"] = ""
    st.session_state["match_results"] = None
    st.session_state["prediction_result"] = None
    st.session_state["prediction_preview_bytes"] = None
    st.session_state["prediction_preview_name"] = None
    st.session_state["prediction_input_mode"] = None
    st.session_state["face_match_result"] = None
    st.session_state["face_match_preview_bytes"] = None
    st.session_state["face_match_preview_name"] = None
    st.session_state["face_match_camera_signature"] = None


def run_face_recognition_match(
    image_file,
    *,
    tolerance: float,
    top_k: int,
    success_message: str | None = None,
) -> None:
    st.session_state["face_match_preview_bytes"] = image_file.getvalue()
    st.session_state["face_match_preview_name"] = image_file.name or "captured-face.jpg"
    st.session_state["face_match_result"] = client().face_recognition_match(
        image_file,
        tolerance=tolerance,
        top_k=top_k,
    )
    if success_message:
        st.success(success_message)


def _append_assistant_message(role: str, content: str) -> None:
    history = st.session_state.get("assistant_history", [])
    history.append({"role": role, "content": content})
    st.session_state["assistant_history"] = history[-10:]


def _assistant_target_workspace(message: str, workspaces: list[str]) -> str | None:
    normalized = message.strip().casefold()
    navigate_intent = any(
        token in normalized for token in ["go", "open", "switch", "navigate", "take me"]
    )
    for workspace in workspaces:
        workspace_normalized = workspace.casefold()
        if workspace_normalized == normalized:
            return workspace
        if workspace_normalized in normalized and navigate_intent:
            return workspace
    return None


def _assistant_extract_search_term(message: str) -> str:
    normalized = message.strip()
    lowered = normalized.casefold()
    prefixes = ["search", "find case", "find", "lookup", "locate"]
    for prefix in prefixes:
        if lowered.startswith(prefix):
            return normalized[len(prefix) :].strip(" :,-")
    return normalized.strip()


def _assistant_search_cases(message: str) -> tuple[str, list[dict] | None]:
    lowered = message.casefold()
    status = "all"
    if "active" in lowered or "open" in lowered or "missing" in lowered:
        status = "open"
    elif "found" in lowered or "resolved" in lowered or "closed" in lowered:
        status = "found"

    cases = client().list_cases(status=status)
    term = _assistant_extract_search_term(message).casefold()
    if term and status == "all":
        filtered = [
            case
            for case in cases
            if term in (case.get("name") or "").casefold()
            or term in case.get("id", "").casefold()
            or term in (case.get("last_seen") or "").casefold()
            or term in (case.get("address") or "").casefold()
            or term in (case.get("submitted_by") or "").casefold()
        ]
    else:
        filtered = cases

    if not filtered:
        return (
            "I could not find matching cases. Try searching with a name, case ID, or place.",
            [],
        )

    return (f"I found {len(filtered)} matching case(s).", filtered[:5])


def _assistant_reply(message: str, workspaces: list[str]) -> tuple[str, str | None, list[dict] | None]:
    normalized = message.strip().casefold()
    if not normalized:
        return ("Please type a question so I can help you navigate or search cases.", None, None)

    if normalized in {"help", "commands", "what can you do"}:
        workspace_list = ", ".join(workspaces)
        return (
            (
                "I can help with navigation and case lookup. "
                f"Available workspaces: {workspace_list}. "
                "Try: `open dashboard`, `go to manage missing persons`, "
                "`search Modi`, `show active cases`, or `show found cases`."
            ),
            None,
            None,
        )

    if "where am i" in normalized or "current page" in normalized:
        return (
            f"You are currently on `{st.session_state.get('workspace_selection', 'Dashboard')}`.",
            None,
            None,
        )

    target_workspace = _assistant_target_workspace(message, workspaces)
    if target_workspace:
        return (f"Opening `{target_workspace}` now.", target_workspace, None)

    if any(token in normalized for token in ["search", "find", "lookup", "locate", "show active", "show found", "cases"]):
        try:
            reply, found_cases = _assistant_search_cases(message)
        except APIClientError as exc:
            return (f"I could not search cases right now: {exc}", None, None)
        return (reply, None, found_cases)

    return (
        (
            "I can help with workspace navigation or case search. "
            "Type `help` to see examples."
        ),
        None,
        None,
    )


def render_sidebar_chatbot(workspaces: list[str]) -> None:
    with st.expander("Assistant", expanded=False):
        st.caption(
            "Ask me to navigate or search cases. Example: `open match center` or `search Modi`."
        )

        history = st.session_state.get("assistant_history", [])
        if history:
            for item in history[-4:]:
                role_label = "You" if item.get("role") == "user" else "Assistant"
                st.markdown(f"**{role_label}:** {item.get('content', '')}")

        st.text_input(
            "Message",
            key="assistant_query_input",
            placeholder="Type help, open dashboard, search <name>, show active cases...",
        )
        action_col1, action_col2 = st.columns(2)
        send_clicked = action_col1.button("Send", use_container_width=True)
        clear_clicked = action_col2.button("Clear", use_container_width=True)

        if clear_clicked:
            st.session_state["assistant_history"] = []
            st.session_state["assistant_query_input"] = ""
            st.rerun()

        if not send_clicked:
            return

        query = st.session_state.get("assistant_query_input", "").strip()
        if not query:
            st.warning("Please enter a message.")
            return

        _append_assistant_message("user", query)
        reply, target_workspace, found_cases = _assistant_reply(query, workspaces)
        _append_assistant_message("assistant", reply)
        st.session_state["assistant_query_input"] = ""

        if target_workspace and target_workspace in workspaces:
            st.session_state["workspace_selection"] = target_workspace

        if found_cases:
            st.write("Top matches:")
            for case in found_cases:
                st.write(
                    f"- {case.get('name') or '-'} (`{case.get('id', '')[:8]}`) | "
                    f"{format_status(case.get('status'))} | "
                    f"Last seen: {case.get('last_seen') or '-'}"
                )

        st.rerun()


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown("## Mission Control")
        if is_admin_user():
            st.caption("Platform-wide operations and AI review workspace")
        else:
            st.caption("Personal case management workspace")
        backend_url = st.text_input("Backend URL", value=st.session_state["backend_url"])
        if backend_url != st.session_state["backend_url"]:
            st.session_state["backend_url"] = backend_url.rstrip("/")

        current_user = st.session_state["user"]
        location = ", ".join(
            value
            for value in [current_user.get("area"), current_user.get("city")]
            if value
        )
        render_sidebar_card("Officer", current_user["name"], current_user_role())
        render_sidebar_card(
            "Region",
            location or "Not assigned",
            "FastAPI backend, Streamlit dashboard, AI-assisted review",
        )
        render_sidebar_card(
            "Access",
            current_user_role(),
            (
                "Full system controls, alerts, and AI tools"
                if is_admin_user()
                else "Your own cases, updates, and personal alerts"
            ),
        )

        workspaces = available_workspaces()
        if st.session_state.get("workspace_selection") not in workspaces:
            st.session_state["workspace_selection"] = workspaces[0]

        render_sidebar_chatbot(workspaces)
        selected = st.radio(
            "Workspace",
            workspaces,
            key="workspace_selection",
        )
        if st.button("Logout", use_container_width=True):
            reset_auth()
            st.rerun()
        return selected


def render_case_table(cases: list[dict]) -> None:
    if not cases:
        st.info("No cases available for the selected filter.")
        return

    table = pd.DataFrame(
        [
            {
                "Name": case["name"],
                "Status": format_status(case["status"]),
                "Age": case.get("age") or "-",
                "Last Seen": case.get("last_seen") or "-",
                "Coordinates": format_coordinates(
                    case.get("latitude"), case.get("longitude")
                ),
                "Complainant": case.get("complainant_name") or "-",
                "Submitted On": format_datetime(case.get("submitted_on")),
            }
            for case in cases
        ]
    )
    st.dataframe(table, use_container_width=True, hide_index=True)

    for case in cases:
        with st.expander(f"{case['name']} | {format_status(case['status'])}"):
            left, right = st.columns([1.2, 1.8])
            image_url = client().asset_url(case.get("image_url"))
            with left:
                if image_url:
                    st.image(image_url, use_container_width=True)
            with right:
                st.write(f"**Case ID:** `{case['id']}`")
                st.write(f"**Submitted By:** {case.get('submitted_by') or '-'}")
                st.write(f"**Father Name:** {case.get('father_name') or '-'}")
                st.write(f"**Complainant:** {case.get('complainant_name') or '-'}")
                st.write(f"**Mobile:** {case.get('complainant_mobile') or '-'}")
                st.write(f"**Aadhaar:** {case.get('adhaar_card') or '-'}")
                st.write(f"**Address:** {case.get('address') or '-'}")
                st.write(
                    f"**Coordinates:** {format_coordinates(case.get('latitude'), case.get('longitude'))}"
                )
                st.write(f"**Birth Marks:** {case.get('birth_marks') or '-'}")
                st.write(f"**Last Seen:** {case.get('last_seen') or '-'}")
                st.write(f"**Recorded:** {format_datetime(case.get('submitted_on'))}")


def render_submission_table(submissions: list[dict]) -> None:
    if not submissions:
        st.info("No public submissions available for the selected filter.")
        return

    table = pd.DataFrame(
        [
            {
                "Submitted By": submission.get("submitted_by") or "Anonymous",
                "Status": format_status(submission["status"]),
                "Location": submission.get("location") or "-",
                "Mobile": submission.get("mobile") or "-",
                "Submitted On": format_datetime(submission.get("submitted_on")),
            }
            for submission in submissions
        ]
    )
    st.dataframe(table, use_container_width=True, hide_index=True)

    for submission in submissions:
        with st.expander(
            f"{submission.get('submitted_by') or 'Anonymous'} | {format_status(submission['status'])}"
        ):
            left, right = st.columns([1.2, 1.8])
            image_url = client().asset_url(submission.get("image_url"))
            with left:
                if image_url:
                    st.image(image_url, use_container_width=True)
            with right:
                st.write(f"**Submission ID:** `{submission['id']}`")
                st.write(f"**Location:** {submission.get('location') or '-'}")
                st.write(f"**Mobile:** {submission.get('mobile') or '-'}")
                st.write(f"**Email:** {submission.get('email') or '-'}")
                st.write(f"**Birth Marks:** {submission.get('birth_marks') or '-'}")
                st.write(f"**Recorded:** {format_datetime(submission.get('submitted_on'))}")


def render_public_submission_form(target_client: APIClient, embedded: bool = False) -> None:
    if embedded:
        st.markdown("### Public tip-off")
        st.caption("Use this to collect sightings from the public without signing in.")
    else:
        render_section_title(
            "Public Submission Intake",
            "Capture field sightings and visitor-reported faces directly into the review queue.",
        )

    with st.form("public_submission_form", clear_on_submit=True):
        col1, col2 = st.columns(2)
        submitted_by = col1.text_input("Your Name")
        mobile = col2.text_input("Mobile Number")
        location = col1.text_input("Last Seen Location")
        email = col2.text_input("Email")
        birth_marks = st.text_input("Birth Marks")
        image = st.file_uploader(
            "Upload Image", type=["jpg", "jpeg", "png"], key=f"public_image_{embedded}"
        )
        submitted = st.form_submit_button("Submit Public Report", use_container_width=True)

    if submitted:
        if not image:
            st.error("Please upload an image before submitting.")
            return
        try:
            payload = {
                "submitted_by": submitted_by,
                "mobile": mobile,
                "location": location,
                "email": email,
                "birth_marks": birth_marks,
            }
            target_client.create_public_submission(payload, image)
            st.success("Public submission recorded successfully.")
        except APIClientError as exc:
            st.error(str(exc))


def render_alert_panel(alerts: list[dict], unread_count: int) -> None:
    render_section_title(
        "Match Alerts",
        "Persistent notifications generated when the system finds or confirms a match.",
    )

    if unread_count:
        st.warning(f"You have {unread_count} unread match alert(s).")
    else:
        st.success("No unread alerts right now.")

    if not alerts:
        st.info("Run match review or confirm a match to generate dashboard alerts.")
        return

    for alert in alerts:
        container = st.container(border=True)
        left, right = container.columns([5, 1])
        with left:
            created_on = format_datetime(alert.get("created_on"))
            title = alert.get("title") or "Match Alert"
            message = alert.get("message") or ""
            severity = (alert.get("severity") or "info").lower()
            if severity == "success":
                st.success(f"{title}: {message}")
            elif severity == "warning":
                st.warning(f"{title}: {message}")
            else:
                st.info(f"{title}: {message}")
            st.caption(created_on)
        with right:
            if st.button(
                "Dismiss",
                key=f"dismiss_alert_{alert['id']}",
                use_container_width=True,
            ):
                try:
                    client().mark_alert_read(alert["id"])
                    st.rerun()
                except APIClientError as exc:
                    st.error(str(exc))


def render_system_signal_cards(summary: dict, health: dict) -> None:
    status = health.get("status", "unknown")
    database = health.get("database", {})
    model_status = health.get("model", {})
    face_status = health.get("face_recognition", {})

    first_col, second_col, third_col = st.columns(3, gap="large")
    with first_col:
        render_signal_card(
            "Platform Status",
            (
                f"Environment: {health.get('environment', 'unknown').title()} | "
                f"Backend health: {status.upper()}"
            ),
            tone="success" if status == "ok" else "warning",
        )
    with second_col:
        render_signal_card(
            "Database",
            (
                f"{database.get('backend', 'unknown').title()} | "
                f"Connection: {database.get('status', 'unknown').upper()}"
            ),
            tone="success" if database.get("status") == "ok" else "warning",
        )
    with third_col:
        render_signal_card(
            "Recognition Stack",
            (
                f"Classifier: {'Ready' if model_status.get('available') else 'Unavailable'} | "
                f"Face recognition: {'Ready' if face_status.get('available') else 'Unavailable'}"
            ),
            tone=(
                "success"
                if model_status.get("available") and face_status.get("available")
                else "warning"
            ),
        )

    metric_cols = st.columns(3)
    metrics = [
        (
            "Unread Alerts",
            summary["unread_alert_count"],
            "Potential or confirmed matches waiting for review",
        ),
        (
            "Pending Reports",
            summary["pending_public_submissions"],
            "Public submissions still in the review queue",
        ),
        (
            "Confirmed Matches",
            summary["confirmed_matches"],
            "Public reports already linked to found cases",
        ),
    ]
    for column, metric in zip(metric_cols, metrics):
        with column:
            render_metric_card(metric[0], metric[1], metric[2])


def render_case_map(cases: list[dict]) -> None:
    render_section_title(
        "Missing Persons Map",
        "Geographic view of active missing-person cases with saved latitude and longitude.",
    )

    map_cases = [
        case
        for case in cases
        if case.get("status") == "NF"
        and case.get("latitude") is not None
        and case.get("longitude") is not None
    ]
    if not map_cases:
        st.info("Add latitude and longitude to active cases to display them on the map.")
        return

    map_frame = pd.DataFrame(
        [
            {
                "lat": case["latitude"],
                "lon": case["longitude"],
                "Name": case.get("name") or "-",
                "Last Seen": case.get("last_seen") or "-",
                "Address": case.get("address") or "-",
            }
            for case in map_cases
        ]
    )
    st.map(map_frame, latitude="lat", longitude="lon")
    st.dataframe(
        map_frame.rename(columns={"lat": "Latitude", "lon": "Longitude"}),
        use_container_width=True,
        hide_index=True,
    )


def _build_case_analytics_frame(cases: list[dict]) -> pd.DataFrame:
    if not cases:
        return pd.DataFrame()

    frame = pd.DataFrame(cases).copy()
    frame["submitted_on"] = pd.to_datetime(frame["submitted_on"], errors="coerce")
    frame["submitted_date"] = frame["submitted_on"].dt.date
    frame["age_numeric"] = pd.to_numeric(frame.get("age"), errors="coerce")
    frame["status_label"] = frame["status"].map({"F": "Found", "NF": "Missing"}).fillna(
        "Unknown"
    )
    return frame


def render_dashboard_charts(cases: list[dict]) -> None:
    render_section_title(
        "Case Analytics",
        "Visual trends for registration volume, age spread, and current case status.",
    )

    analytics_frame = _build_case_analytics_frame(cases)
    if analytics_frame.empty:
        st.info("No case data is available yet to draw dashboard charts.")
        return

    line_col, bar_col, pie_col = st.columns(3, gap="large")

    with line_col:
        st.markdown("#### Cases Over Time")
        cases_over_time = (
            analytics_frame.dropna(subset=["submitted_date"])
            .groupby("submitted_date")
            .size()
            .reset_index(name="cases")
            .sort_values("submitted_date")
        )
        if cases_over_time.empty:
            st.info("Not enough date data to plot the line chart.")
        else:
            line_chart = (
                alt.Chart(cases_over_time)
                .mark_line(point=True, strokeWidth=3, color="#c65d1e")
                .encode(
                    x=alt.X("submitted_date:T", title="Date"),
                    y=alt.Y("cases:Q", title="Cases"),
                    tooltip=["submitted_date:T", "cases:Q"],
                )
                .properties(height=280)
            )
            st.altair_chart(line_chart, use_container_width=True)

    with bar_col:
        st.markdown("#### Age Distribution")
        age_frame = analytics_frame.dropna(subset=["age_numeric"]).copy()
        if age_frame.empty:
            st.info("No numeric age data is available to plot the bar chart.")
        else:
            age_bins = [0, 10, 18, 30, 45, 60, 200]
            age_labels = ["0-10", "11-18", "19-30", "31-45", "46-60", "60+"]
            age_frame["age_group"] = pd.cut(
                age_frame["age_numeric"],
                bins=age_bins,
                labels=age_labels,
                include_lowest=True,
            )
            age_distribution = (
                age_frame.dropna(subset=["age_group"])
                .groupby("age_group", observed=False)
                .size()
                .reset_index(name="count")
            )
            bar_chart = (
                alt.Chart(age_distribution)
                .mark_bar(color="#1f6f78", cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X("age_group:N", title="Age Group", sort=age_labels),
                    y=alt.Y("count:Q", title="Cases"),
                    tooltip=["age_group:N", "count:Q"],
                )
                .properties(height=280)
            )
            st.altair_chart(bar_chart, use_container_width=True)

    with pie_col:
        st.markdown("#### Status Split")
        status_distribution = (
            analytics_frame.groupby("status_label")
            .size()
            .reset_index(name="count")
            .rename(columns={"status_label": "status"})
        )
        if status_distribution.empty:
            st.info("No status data is available to plot the pie chart.")
        else:
            pie_chart = (
                alt.Chart(status_distribution)
                .mark_arc(innerRadius=40)
                .encode(
                    theta=alt.Theta("count:Q"),
                    color=alt.Color(
                        "status:N",
                        scale=alt.Scale(
                            domain=["Found", "Missing", "Unknown"],
                            range=["#2a9d8f", "#d95d39", "#8c8c8c"],
                        ),
                        legend=alt.Legend(title="Status"),
                    ),
                    tooltip=["status:N", "count:Q"],
                )
                .properties(height=280)
            )
            st.altair_chart(pie_chart, use_container_width=True)


def render_finding_probability_panel(summary: dict, *, title: str, description: str) -> None:
    render_section_title(title, description)
    model_info = summary.get("finding_probability_model") or {}
    predictions = summary.get("finding_probability_predictions") or []

    meta_col1, meta_col2, meta_col3 = st.columns(3)
    with meta_col1:
        render_metric_card(
            "Baseline Found Rate",
            f"{model_info.get('base_found_rate', 0)}%",
            "Historical found ratio from past registered cases",
        )
    with meta_col2:
        render_metric_card(
            "Training Samples",
            model_info.get("trained_samples", 0),
            "Total historical records used for this probability model",
        )
    with meta_col3:
        render_metric_card(
            "Model Method",
            model_info.get("method", "N/A"),
            "Uses logistic regression when enough past data exists",
        )

    if not predictions:
        st.info("No active missing-person cases available for probability prediction.")
        return

    prediction_frame = pd.DataFrame(predictions).copy()
    prediction_frame = prediction_frame.rename(
        columns={
            "name": "Name",
            "submitted_by": "Submitted By",
            "days_open": "Days Open",
            "probability_found": "Find Probability %",
            "confidence": "Confidence",
        }
    )
    st.dataframe(
        prediction_frame[
            ["Name", "Submitted By", "Days Open", "Find Probability %", "Confidence"]
        ],
        use_container_width=True,
        hide_index=True,
    )

    probability_chart = (
        alt.Chart(prediction_frame.head(10))
        .mark_bar(color="#2a9d8f", cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("Find Probability %:Q", title="Probability Of Being Found (%)"),
            y=alt.Y("Name:N", title="Case", sort="-x"),
            tooltip=[
                "Name:N",
                "Find Probability %:Q",
                "Days Open:Q",
                "Confidence:N",
            ],
        )
        .properties(height=300)
    )
    st.altair_chart(probability_chart, use_container_width=True)


def render_prediction_panel(model_status: dict) -> None:
    render_section_title(
        "Recognition Panel",
        "Use classifier.pkl for ranked top similar matches or face_recognition for direct face matching against stored case images.",
    )
    if model_status.get("available"):
        st.success(
            "Classifier ready | "
            f"Trained cases: {model_status.get('trained_case_count') or 0} | "
            f"Expected features: {model_status.get('feature_count') or 'N/A'}"
        )
    else:
        st.warning(model_status.get("message") or "Classifier is not ready yet.")

    classifier_tab, face_match_tab = st.tabs(["Classifier Prediction", "Face Recognition"])

    with classifier_tab:
        image_tab, data_tab = st.tabs(["Predict From Image", "Predict From Data"])

        with image_tab:
            with st.form("dashboard_predict_image_form", clear_on_submit=False):
                search_image = st.file_uploader(
                    "Upload image",
                    type=["jpg", "jpeg", "png"],
                    key="dashboard_predict_image",
                )
                threshold = st.slider(
                    "Distance threshold",
                    min_value=0.0,
                    max_value=10.0,
                    value=5.0,
                    step=0.1,
                    key="predict_image_threshold",
                )
                top_k = st.selectbox(
                    "Maximum similar matches", [1, 3, 5], index=2, key="predict_image_top_k"
                )
                auto_retrain = st.checkbox(
                    "Retrain classifier if needed", value=True, key="predict_image_retrain"
                )
                submitted = st.form_submit_button(
                    "Predict From Image", use_container_width=True
                )

            if submitted:
                if not search_image:
                    st.error("Please upload an image before running prediction.")
                else:
                    try:
                        st.session_state["prediction_preview_bytes"] = search_image.getvalue()
                        st.session_state["prediction_preview_name"] = search_image.name
                        st.session_state["prediction_input_mode"] = "image"
                        st.session_state["prediction_result"] = client().predict_case(
                            image_file=search_image,
                            threshold=threshold,
                            top_k=top_k,
                            auto_retrain=auto_retrain,
                        )
                        st.success("Similarity search completed. Ranked matches are displayed on the right.")
                    except APIClientError as exc:
                        st.error(str(exc))

        with data_tab:
            feature_count = model_status.get("feature_count")
            st.caption(
                "Paste a JSON array or comma-separated numeric face-mesh vector."
                + (
                    f" Expected length: {feature_count} values."
                    if feature_count
                    else ""
                )
            )
            with st.form("dashboard_predict_data_form", clear_on_submit=False):
                feature_values = st.text_area(
                    "Numeric feature data",
                    height=220,
                    placeholder="[0.123, 0.456, 0.789, ...]",
                )
                threshold = st.slider(
                    "Distance threshold",
                    min_value=0.0,
                    max_value=10.0,
                    value=5.0,
                    step=0.1,
                    key="predict_data_threshold",
                )
                top_k = st.selectbox(
                    "Maximum similar matches", [1, 3, 5], index=2, key="predict_data_top_k"
                )
                auto_retrain = st.checkbox(
                    "Retrain classifier if needed", value=True, key="predict_data_retrain"
                )
                submitted = st.form_submit_button(
                    "Predict From Data", use_container_width=True
                )

            if submitted:
                if not feature_values.strip():
                    st.error("Please enter numeric feature data before running prediction.")
                else:
                    try:
                        st.session_state["prediction_preview_bytes"] = None
                        st.session_state["prediction_preview_name"] = None
                        st.session_state["prediction_input_mode"] = "data"
                        st.session_state["prediction_result"] = client().predict_case(
                            feature_values=feature_values,
                            threshold=threshold,
                            top_k=top_k,
                            auto_retrain=auto_retrain,
                        )
                        st.success("Similarity search completed. Ranked matches are displayed on the right.")
                    except APIClientError as exc:
                        st.error(str(exc))

    with face_match_tab:
        st.caption(
            "Upload a face image or use the webcam to compare it with the stored registered-case image dataset using the face_recognition library."
        )
        upload_tab, webcam_tab = st.tabs(["Upload Image", "Live Webcam"])

        with upload_tab:
            with st.form("dashboard_face_match_form", clear_on_submit=False):
                face_image = st.file_uploader(
                    "Upload face image",
                    type=["jpg", "jpeg", "png"],
                    key="dashboard_face_match_image",
                )
                tolerance = st.slider(
                    "Match tolerance",
                    min_value=0.3,
                    max_value=0.9,
                    value=0.6,
                    step=0.01,
                    key="face_match_tolerance",
                )
                top_k = st.selectbox(
                    "Maximum similar faces",
                    [1, 3, 5, 10],
                    index=2,
                    key="face_match_top_k",
                )
                submitted = st.form_submit_button(
                    "Run Face Recognition Match", use_container_width=True
                )

            if submitted:
                if not face_image:
                    st.error("Please upload an image before running face recognition.")
                else:
                    try:
                        run_face_recognition_match(
                            face_image,
                            tolerance=tolerance,
                            top_k=top_k,
                            success_message=(
                                "Face recognition completed. Similarity results are displayed on the right."
                            ),
                        )
                    except APIClientError as exc:
                        st.error(str(exc))

        with webcam_tab:
            st.caption(
                "Capture a live frame from your webcam. A new capture runs face recognition automatically."
            )
            tolerance = st.slider(
                "Webcam match tolerance",
                min_value=0.3,
                max_value=0.9,
                value=0.6,
                step=0.01,
                key="face_match_webcam_tolerance",
            )
            top_k = st.selectbox(
                "Webcam similar faces",
                [1, 3, 5, 10],
                index=2,
                key="face_match_webcam_top_k",
            )
            camera_image = st.camera_input(
                "Capture from webcam",
                key="dashboard_face_match_camera",
            )

            if camera_image is None:
                st.info("Allow camera access and capture a frame to start live face recognition.")
            else:
                camera_bytes = camera_image.getvalue()
                request_signature = (
                    f"{hashlib.sha256(camera_bytes).hexdigest()}:{tolerance}:{top_k}"
                )
                if request_signature != st.session_state.get("face_match_camera_signature"):
                    try:
                        run_face_recognition_match(
                            camera_image,
                            tolerance=tolerance,
                            top_k=top_k,
                            success_message=(
                                "Live webcam capture processed. Face recognition results are updated on the right."
                            ),
                        )
                        st.session_state["face_match_camera_signature"] = request_signature
                    except APIClientError as exc:
                        st.error(str(exc))

    if st.button("Clear Prediction Result", use_container_width=True):
        st.session_state["prediction_result"] = None
        st.session_state["prediction_preview_bytes"] = None
        st.session_state["prediction_preview_name"] = None
        st.session_state["prediction_input_mode"] = None
        st.rerun()

    if st.button("Clear Face Match Result", use_container_width=True):
        st.session_state["face_match_result"] = None
        st.session_state["face_match_preview_bytes"] = None
        st.session_state["face_match_preview_name"] = None
        st.session_state["face_match_camera_signature"] = None
        st.rerun()


def render_prediction_results() -> None:
    render_section_title(
        "Recognition Results",
        "Classifier-ranked similar matches and face-recognition similarity matches against the stored dataset.",
    )
    classifier_tab, face_tab = st.tabs(["Classifier Result", "Face Recognition Result"])

    with classifier_tab:
        preview_bytes = st.session_state.get("prediction_preview_bytes")
        if preview_bytes:
            st.image(
                preview_bytes,
                caption=st.session_state.get("prediction_preview_name")
                or "Uploaded query image",
                use_container_width=True,
            )

        results = st.session_state.get("prediction_result")
        if not results:
            st.info(
                "Upload an image or paste classifier feature data to display prediction results here."
            )
        else:
            st.success(results["message"])
            top_matches = results.get("top_matches") or results.get("candidates", [])
            st.write(
                f"Input mode: **{results['input_mode']}** | Threshold: **{results['threshold']}** | Similar matches: **{len(top_matches)}**"
            )

            if top_matches:
                st.markdown(f"### Top {len(top_matches)} Similar Matches")
                for index, match in enumerate(top_matches, start=1):
                    if index > 1:
                        st.write("---")
                    st.markdown(f"### Match {index}")
                    left, middle, right = st.columns([1, 1.6, 0.9])
                    with left:
                        image_url = client().asset_url(match.get("image_url"))
                        if image_url:
                            st.image(
                                image_url,
                                caption=match.get("name") or "Matched case",
                                use_container_width=True,
                            )
                    with middle:
                        st.write(f"**Name:** {match.get('name') or '-'}")
                        st.write(f"**Case ID:** `{match['case_id']}`")
                        st.write(f"**Status:** {format_status(match.get('status'))}")
                        st.write(f"**Age:** {match.get('age') or '-'}")
                        st.write(f"**Last Seen:** {match.get('last_seen') or '-'}")
                        st.write(f"**Address:** {match.get('address') or '-'}")
                        st.write(f"**Birth Marks:** {match.get('birth_marks') or '-'}")
                        st.write(f"**Submitted By:** {match.get('submitted_by') or '-'}")
                    with right:
                        st.metric("Similarity %", match["similarity_score"])
                        st.metric("Distance", match["distance"])
            else:
                st.info(
                    "No registered case matched the provided input within the selected threshold."
                )

    with face_tab:
        face_preview_bytes = st.session_state.get("face_match_preview_bytes")
        if face_preview_bytes:
            st.image(
                face_preview_bytes,
                caption=st.session_state.get("face_match_preview_name")
                or "Uploaded face image",
                use_container_width=True,
            )

        face_result = st.session_state.get("face_match_result")
        if not face_result:
            st.info(
                "Upload an image in the face recognition tab to compare it with the stored dataset."
            )
            return

        st.success(face_result["message"])
        status_payload = face_result.get("status") or {}
        if not status_payload.get("available", False):
            st.warning(
                status_payload.get("message")
                or "face_recognition is not available in the current environment."
            )
            return

        st.write(
            f"Tolerance: **{face_result['tolerance']}** | Dataset faces scanned: **{face_result['dataset_size']}** | Confirmed matches: **{face_result['match_count']}**"
        )

        top_match = face_result.get("top_match")
        if top_match:
            st.markdown("### Best Face Match")
            left, middle, right = st.columns([1, 1.6, 0.8])
            with left:
                image_url = client().asset_url(top_match.get("image_url"))
                if image_url:
                    st.image(
                        image_url,
                        caption=top_match.get("name") or "Best match",
                        use_container_width=True,
                    )
            with middle:
                st.write(f"**Name:** {top_match.get('name') or '-'}")
                st.write(f"**Case ID:** `{top_match['case_id']}`")
                st.write(f"**Status:** {format_status(top_match.get('status'))}")
                st.write(f"**Age:** {top_match.get('age') or '-'}")
                st.write(f"**Last Seen:** {top_match.get('last_seen') or '-'}")
                st.write(f"**Address:** {top_match.get('address') or '-'}")
                st.write(f"**Birth Marks:** {top_match.get('birth_marks') or '-'}")
                st.write(f"**Submitted By:** {top_match.get('submitted_by') or '-'}")
            with right:
                st.metric("Similarity %", top_match["similarity_percentage"])
                st.metric("Distance", top_match["distance"])
                st.write(
                    "**Match Status:** "
                    + ("Matched" if top_match.get("is_match") else "Closest candidate")
                )

        remaining_matches = face_result.get("matches", [])
        if top_match and remaining_matches:
            remaining_matches = remaining_matches[1:]
        if not remaining_matches:
            return

        st.markdown("### Additional Face Matches")
        for index, match in enumerate(remaining_matches, start=1):
            st.write("---")
            st.markdown(f"### Match {index}")
            left, middle, right = st.columns([1, 1.5, 0.8])
            with left:
                image_url = client().asset_url(match.get("image_url"))
                if image_url:
                    st.image(
                        image_url,
                        caption=match.get("name") or "Stored face",
                        use_container_width=True,
                    )
            with middle:
                st.write(f"**Name:** {match.get('name') or '-'}")
                st.write(f"**Case ID:** `{match['case_id']}`")
                st.write(f"**Status:** {format_status(match.get('status'))}")
                st.write(f"**Last Seen:** {match.get('last_seen') or '-'}")
                st.write(f"**Address:** {match.get('address') or '-'}")
                st.write(f"**Submitted By:** {match.get('submitted_by') or '-'}")
            with right:
                st.metric("Similarity %", match["similarity_percentage"])
                st.metric("Distance", match["distance"])


def render_login_screen() -> None:
    top_left, top_right = st.columns([1.2, 1])
    with top_left:
        render_hero(
            "Missing Persons Intelligence Dashboard",
            "A production-ready investigation workspace with admin and user role-based views, a FastAPI backend, Streamlit operations console, analytics, alerts, and AI-assisted recognition.",
            eyebrow="FastAPI + Streamlit",
        )
        try:
            health = client().health()
            database = health.get("database", {})
            face_status = health.get("face_recognition", {})
            if health.get("status") == "ok":
                st.success("Backend, database, and AI services are healthy.")
            elif health.get("status") == "degraded":
                st.warning("The platform is reachable, but one or more AI services need attention.")
            else:
                st.error("The platform is reachable, but a critical dependency needs attention.")
            render_signal_card(
                "Runtime Snapshot",
                (
                    f"Database: {database.get('backend', 'unknown').title()} | "
                    f"Connection: {database.get('status', 'unknown').upper()} | "
                    f"Face recognition: {'Ready' if face_status.get('available') else 'Unavailable'}"
                ),
                tone="success" if health.get("status") == "ok" else "warning",
            )
        except APIClientError as exc:
            st.error(str(exc))

    with top_right:
        tabs = st.tabs(["Officer Login", "Public Submission"])
        with tabs[0]:
            st.caption("Admin accounts see platform-wide controls. User accounts see a personal case workspace.")
            with st.form("login_form", clear_on_submit=False):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign In", use_container_width=True)
            if submitted:
                try:
                    login_response = client().login(username, password)
                    st.session_state["auth_token"] = login_response["access_token"]
                    st.session_state["user"] = login_response["user"]
                    st.rerun()
                except APIClientError as exc:
                    st.error(str(exc))

        with tabs[1]:
            render_public_submission_form(client(), embedded=True)


def render_admin_dashboard_page() -> None:
    try:
        health = client().health()
        summary = client().dashboard_summary()
        all_cases = client().list_cases(status="all")
    except APIClientError as exc:
        st.error(str(exc))
        return

    render_hero(
        f"Welcome back, {st.session_state['user']['name']}",
        "Monitor investigation load and get live predictions from classifier.pkl using either an uploaded image or feature data.",
        eyebrow="Operations Overview",
    )

    metric_cols = st.columns(3)
    metrics = [
        ("Total Cases", summary["registered_cases_total"], "All registered investigation records"),
        ("Found Cases", summary["found_cases"], "Confirmed resolutions"),
        ("Active Cases", summary["open_cases"], "Still under investigation"),
    ]
    for column, metric in zip(metric_cols, metrics):
        with column:
            render_metric_card(metric[0], metric[1], metric[2])

    st.write("")
    render_system_signal_cards(summary, health)

    st.write("")
    model_status = summary["model_status"]
    info_col, action_col = st.columns([2, 1])
    with info_col:
        render_section_title(
            "Model Readiness",
            (
                f"Source: {model_status.get('source') or 'Unavailable'} | "
                f"Format: {model_status.get('format_version') or 'legacy'} | "
                f"Trained cases: {model_status.get('trained_case_count') or 0} | "
                f"Last updated: {model_status.get('last_trained_at') or 'N/A'}"
            ),
        )
    with action_col:
        if st.button("Retrain Classifier", use_container_width=True):
            try:
                result = client().retrain_model()
                st.success(result["message"])
                st.rerun()
            except APIClientError as exc:
                st.error(str(exc))

    st.write("")
    render_finding_probability_panel(
        summary,
        title="Missing-Person Find Probability",
        description=(
            "Estimated chance of finding currently active missing-person cases, "
            "learned from past case outcomes."
        ),
    )

    st.write("")
    render_alert_panel(summary.get("alerts", []), summary.get("unread_alert_count", 0))

    st.write("")
    render_section_title(
        "AI Search And Recognition",
        "Use classifier predictions and face recognition side by side, then review the results in the live response pane.",
    )
    search_col, results_col = st.columns([1, 1.35], gap="large")
    with search_col:
        render_prediction_panel(model_status)
    with results_col:
        render_prediction_results()

    st.write("")
    render_section_title(
        "Recent Case Snapshot",
        "A quick view of the latest registered cases beneath the search workflow.",
    )
    render_case_table(summary["recent_registered_cases"])

    st.write("")
    render_case_map(all_cases)

    st.write("")
    render_dashboard_charts(all_cases)


def render_user_dashboard_page() -> None:
    try:
        health = client().health()
        summary = client().dashboard_summary()
        my_cases = client().list_cases(status="all")
    except APIClientError as exc:
        st.error(str(exc))
        return

    render_hero(
        f"Welcome back, {st.session_state['user']['name']}",
        "Track your assigned missing-person records, review personal alerts, and keep your case data current.",
        eyebrow="User Dashboard",
    )

    metric_cols = st.columns(3)
    metrics = [
        ("My Cases", summary["registered_cases_total"], "Records created under your account"),
        ("Resolved Cases", summary["found_cases"], "Cases you have already closed or confirmed"),
        ("Active Cases", summary["open_cases"], "Open missing-person records still assigned to you"),
    ]
    for column, metric in zip(metric_cols, metrics):
        with column:
            render_metric_card(metric[0], metric[1], metric[2])

    runtime_col, alert_col = st.columns(2, gap="large")
    with runtime_col:
        render_signal_card(
            "Your Access Scope",
            (
                f"Role: {current_user_role()} | "
                "Visibility: Your own records and alerts"
            ),
            tone="success",
        )
        render_signal_card(
            "Platform Status",
            (
                f"Backend: {health.get('status', 'unknown').upper()} | "
                f"Database: {health.get('database', {}).get('status', 'unknown').upper()}"
            ),
            tone="success" if health.get("status") == "ok" else "warning",
        )
    with alert_col:
        render_metric_card(
            "Unread Alerts",
            summary["unread_alert_count"],
            "Notifications related to your missing-person records",
        )
        render_metric_card(
            "Recent Records",
            len(summary.get("recent_registered_cases", [])),
            "Latest cases available in your personal dashboard snapshot",
        )

    st.write("")
    render_finding_probability_panel(
        summary,
        title="My Case Find Probability",
        description=(
            "Estimated chance of finding your active cases, using historical "
            "resolution trends."
        ),
    )

    st.write("")
    render_alert_panel(summary.get("alerts", []), summary.get("unread_alert_count", 0))

    st.write("")
    render_section_title(
        "My Recent Case Snapshot",
        "A focused view of the latest missing-person records created under your account.",
    )
    render_case_table(summary["recent_registered_cases"])

    st.write("")
    render_case_map(my_cases)

    st.write("")
    render_dashboard_charts(my_cases)


def render_register_case_page() -> None:
    render_section_title(
        "Add Missing Person",
        "Create a professionally managed missing-person record with image storage and AI-ready face data.",
    )
    with st.form("register_case_form", clear_on_submit=True):
        col1, col2 = st.columns(2)
        name = col1.text_input("Name")
        father_name = col2.text_input("Father Name")
        age = col1.text_input("Age")
        complainant_name = col2.text_input("Complainant Name")
        complainant_mobile = col1.text_input("Complainant Mobile")
        adhaar_card = col2.text_input("Aadhaar Card")
        address = st.text_input("Address")
        last_seen = st.text_input("Last Seen")
        location_col1, location_col2 = st.columns(2)
        latitude = location_col1.text_input("Latitude")
        longitude = location_col2.text_input("Longitude")
        birth_marks = st.text_input("Birth Marks")
        status_label = st.selectbox("Current Status", list(CASE_STATUS_LABELS.keys()))
        image = st.file_uploader(
            "Upload Case Image", type=["jpg", "jpeg", "png"], key="case_image"
        )
        submitted = st.form_submit_button("Add Missing Person", use_container_width=True)

    if submitted:
        if not image:
            st.error("Please upload an image before creating the case.")
            return
        try:
            payload = {
                "name": name,
                "father_name": father_name,
                "age": age,
                "complainant_name": complainant_name,
                "complainant_mobile": complainant_mobile,
                "adhaar_card": adhaar_card,
                "address": address,
                "last_seen": last_seen,
                "latitude": latitude,
                "longitude": longitude,
                "birth_marks": birth_marks,
                "status": status_label_to_code(status_label),
            }
            response = client().create_case(payload, image)
            st.success(
                f"Missing-person record created for {response['name']} with ID {response['id']}."
            )
        except APIClientError as exc:
            st.error(str(exc))


def render_case_directory_page() -> None:
    status = st.selectbox("Filter cases", ["all", "open", "found"])
    try:
        cases = client().list_cases(status=status)
        render_section_title(
            "Manage Missing Persons",
            "Browse database-backed records, update case details, and delete records directly from the dashboard.",
        )

        records_tab, manage_tab = st.tabs(["Records Table", "Update or Delete"])
        with records_tab:
            render_case_table(cases)

        with manage_tab:
            if not cases:
                st.info("No missing-person records are available to update or delete.")
                return

            case_lookup = {
                f"{case['name']} | {case['id'][:8]} | {format_status(case['status'])}": case
                for case in cases
            }
            selected_label = st.selectbox(
                "Select missing-person record",
                list(case_lookup.keys()),
            )
            selected_case = case_lookup[selected_label]
            selected_case_id = selected_case["id"]

            preview_col, form_col = st.columns([1, 1.4], gap="large")
            with preview_col:
                image_url = client().asset_url(selected_case.get("image_url"))
                if image_url:
                    st.image(
                        image_url,
                        caption=selected_case.get("name") or "Missing person",
                        use_container_width=True,
                    )
                st.write(f"**Record ID:** `{selected_case_id}`")
                st.write(f"**Submitted By:** {selected_case.get('submitted_by') or '-'}")
                st.write(
                    f"**Coordinates:** {format_coordinates(selected_case.get('latitude'), selected_case.get('longitude'))}"
                )
                st.write(
                    f"**Created:** {format_datetime(selected_case.get('submitted_on'))}"
                )

            with form_col:
                with st.form(f"edit_case_form_{selected_case_id}", clear_on_submit=False):
                    col1, col2 = st.columns(2)
                    name = col1.text_input(
                        "Name",
                        value=selected_case.get("name") or "",
                        key=f"edit_name_{selected_case_id}",
                    )
                    father_name = col2.text_input(
                        "Father Name",
                        value=selected_case.get("father_name") or "",
                        key=f"edit_father_name_{selected_case_id}",
                    )
                    age = col1.text_input(
                        "Age",
                        value=selected_case.get("age") or "",
                        key=f"edit_age_{selected_case_id}",
                    )
                    complainant_name = col2.text_input(
                        "Complainant Name",
                        value=selected_case.get("complainant_name") or "",
                        key=f"edit_complainant_name_{selected_case_id}",
                    )
                    complainant_mobile = col1.text_input(
                        "Complainant Mobile",
                        value=selected_case.get("complainant_mobile") or "",
                        key=f"edit_complainant_mobile_{selected_case_id}",
                    )
                    adhaar_card = col2.text_input(
                        "Aadhaar Card",
                        value=selected_case.get("adhaar_card") or "",
                        key=f"edit_adhaar_card_{selected_case_id}",
                    )
                    address = st.text_input(
                        "Address",
                        value=selected_case.get("address") or "",
                        key=f"edit_address_{selected_case_id}",
                    )
                    last_seen = st.text_input(
                        "Last Seen",
                        value=selected_case.get("last_seen") or "",
                        key=f"edit_last_seen_{selected_case_id}",
                    )
                    location_col1, location_col2 = st.columns(2)
                    latitude = location_col1.text_input(
                        "Latitude",
                        value=coordinate_input_value(selected_case.get("latitude")),
                        key=f"edit_latitude_{selected_case_id}",
                    )
                    longitude = location_col2.text_input(
                        "Longitude",
                        value=coordinate_input_value(selected_case.get("longitude")),
                        key=f"edit_longitude_{selected_case_id}",
                    )
                    birth_marks = st.text_input(
                        "Birth Marks",
                        value=selected_case.get("birth_marks") or "",
                        key=f"edit_birth_marks_{selected_case_id}",
                    )
                    status_options = list(CASE_STATUS_LABELS.keys())
                    current_status_label = status_code_to_label(selected_case.get("status"))
                    status_label = st.selectbox(
                        "Status",
                        status_options,
                        index=status_options.index(current_status_label),
                        key=f"edit_status_{selected_case_id}",
                    )
                    replacement_image = st.file_uploader(
                        "Replace Image (optional)",
                        type=["jpg", "jpeg", "png"],
                        key=f"edit_image_{selected_case_id}",
                    )
                    submitted = st.form_submit_button(
                        "Update Missing Person",
                        use_container_width=True,
                    )

                if submitted:
                    try:
                        payload = {
                            "name": name,
                            "father_name": father_name,
                            "age": age,
                            "complainant_name": complainant_name,
                            "complainant_mobile": complainant_mobile,
                            "adhaar_card": adhaar_card,
                            "address": address,
                            "last_seen": last_seen,
                            "latitude": latitude,
                            "longitude": longitude,
                            "birth_marks": birth_marks,
                            "status": status_label_to_code(status_label),
                        }
                        client().update_case(
                            selected_case_id,
                            payload=payload,
                            image_file=replacement_image,
                        )
                        st.success("Missing-person record updated successfully.")
                        st.rerun()
                    except APIClientError as exc:
                        st.error(str(exc))

                st.write("---")
                st.warning(
                    "Delete removes this missing-person record from the database and the stored image."
                )
                confirm_delete = st.checkbox(
                    "I understand this deletion is permanent.",
                    key=f"confirm_delete_{selected_case_id}",
                )
                if st.button(
                    "Delete Missing Person",
                    key=f"delete_case_{selected_case_id}",
                    use_container_width=True,
                    disabled=not confirm_delete,
                ):
                    try:
                        response = client().delete_case(selected_case_id)
                        st.success(response["message"])
                        st.rerun()
                    except APIClientError as exc:
                        st.error(str(exc))
    except APIClientError as exc:
        st.error(str(exc))


def render_public_submissions_page() -> None:
    status = st.selectbox("Filter public reports", ["all", "open", "found"])
    tab_list, tab_create = st.tabs(["Submission Queue", "Add Submission"])
    with tab_list:
        try:
            submissions = client().list_public_submissions(status=status)
            render_section_title(
                "Public Submission Queue",
                "Review community-reported sightings and supporting details.",
            )
            render_submission_table(submissions)
        except APIClientError as exc:
            st.error(str(exc))
    with tab_create:
        render_public_submission_form(client())


def render_match_center_page() -> None:
    render_section_title(
        "Match Center",
        "Review classifier suggestions, inspect paired images, and confirm found cases.",
    )
    control_left, control_mid, control_right = st.columns([1, 1, 1])
    threshold = control_left.number_input(
        "Distance Threshold", min_value=0.0, value=5.0, step=0.1
    )

    if control_mid.button("Run Match Review", use_container_width=True):
        try:
            st.session_state["match_results"] = client().review_matches(
                threshold=threshold, auto_retrain=False
            )
        except APIClientError as exc:
            st.error(str(exc))

    if control_right.button("Review + Retrain", use_container_width=True):
        try:
            st.session_state["match_results"] = client().review_matches(
                threshold=threshold, auto_retrain=True
            )
        except APIClientError as exc:
            st.error(str(exc))

    if st.button("Force Retrain Classifier", use_container_width=False):
        try:
            result = client().retrain_model()
            st.success(result["message"])
        except APIClientError as exc:
            st.error(str(exc))

    results = st.session_state.get("match_results")
    if not results:
        st.info("Run a review to load the latest classifier suggestions.")
        return

    st.success(results["message"])
    st.write(
        f"Threshold: **{results['threshold']}** | Suggestions: **{results['suggestion_count']}**"
    )
    for suggestion in results["suggestions"]:
        st.write("---")
        st.markdown(
            f"### {suggestion.get('registered_case_name') or suggestion['registered_case_id']}"
        )
        left, right, action = st.columns([1, 1, 0.8])
        with left:
            registered_url = client().asset_url(suggestion.get("registered_case_image_url"))
            if registered_url:
                st.image(registered_url, caption="Registered Case", use_container_width=True)
            st.write(f"**Case ID:** `{suggestion['registered_case_id']}`")
            st.write(f"**Status:** {format_status(suggestion['registered_case_status'])}")
        with right:
            submission_url = client().asset_url(suggestion.get("public_submission_image_url"))
            if submission_url:
                st.image(
                    submission_url,
                    caption="Public Submission",
                    use_container_width=True,
                )
            st.write(f"**Submission ID:** `{suggestion['public_submission_id']}`")
            st.write(
                f"**Location:** {suggestion.get('public_submission_location') or '-'}"
            )
        with action:
            st.metric("Distance", suggestion["distance"])
            button_key = (
                f"confirm_{suggestion['registered_case_id']}_{suggestion['public_submission_id']}"
            )
            if st.button("Confirm Match", key=button_key, use_container_width=True):
                try:
                    response = client().confirm_match(
                        suggestion["registered_case_id"],
                        suggestion["public_submission_id"],
                    )
                    st.success(response["message"])
                    st.session_state["match_results"] = client().review_matches(
                        threshold=threshold, auto_retrain=False
                    )
                    st.rerun()
                except APIClientError as exc:
                    st.error(str(exc))

    if not results["suggestions"]:
        st.info("No matches are currently within the selected threshold.")


def render_authenticated_app() -> None:
    selected_page = render_sidebar()
    if selected_page == "Dashboard":
        if is_admin_user():
            render_admin_dashboard_page()
        else:
            render_user_dashboard_page()
    elif selected_page == "Add Missing Person":
        render_register_case_page()
    elif selected_page == "Manage Missing Persons":
        render_case_directory_page()
    elif selected_page == "Public Submissions" and is_admin_user():
        render_public_submissions_page()
    elif selected_page == "Match Center" and is_admin_user():
        render_match_center_page()


def main() -> None:
    init_state()
    if st.session_state.get("auth_token") and st.session_state.get("user"):
        render_authenticated_app()
    else:
        render_login_screen()

if __name__ == "__main__":
    main()
