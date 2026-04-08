from __future__ import annotations

import os
from pathlib import Path
import sys

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from frontend.services.api_client import APIClient, APIClientError


DEFAULT_BACKEND_URL = os.getenv("BACKEND_BASE_URL", "http://127.0.0.1:8000")


st.set_page_config(
    page_title="Public Sighting Report",
    page_icon="R",
    layout="centered",
)


def main() -> None:
    st.title("Public Sighting Report")
    st.caption(
        "Share a possible sighting of a missing person. "
        "Your report is sent directly to the investigation team."
    )

    backend_url = st.text_input("Backend URL", value=DEFAULT_BACKEND_URL).rstrip("/")
    client = APIClient(backend_url)

    with st.form("public_sighting_form", clear_on_submit=True):
        submitted_by = st.text_input("Your Name")
        mobile = st.text_input("Mobile Number *")
        location = st.text_input("Sighting Location")
        email = st.text_input("Email")
        birth_marks = st.text_input("Distinctive Marks (if any)")
        image = st.file_uploader(
            "Upload Sighting Image *",
            type=["jpg", "jpeg", "png"],
        )
        submit = st.form_submit_button("Submit Report", use_container_width=True)

    if not submit:
        return

    if not mobile.strip():
        st.error("Mobile number is required.")
        return
    if image is None:
        st.error("Please upload an image before submitting.")
        return

    payload = {
        "submitted_by": submitted_by.strip() or None,
        "mobile": mobile.strip(),
        "location": location.strip() or None,
        "email": email.strip() or None,
        "birth_marks": birth_marks.strip() or None,
    }

    try:
        response = client.create_public_submission(payload, image)
    except APIClientError as exc:
        st.error(str(exc))
        return

    st.success("Sighting report submitted successfully.")
    st.info(f"Reference ID: {response.get('id', 'N/A')}")


if __name__ == "__main__":
    main()
