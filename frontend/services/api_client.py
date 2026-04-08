from __future__ import annotations

import requests


class APIClientError(Exception):
    pass


class APIClient:
    def __init__(self, base_url: str, token: str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token

    def with_token(self, token: str | None) -> "APIClient":
        return APIClient(self.base_url, token=token)

    def _request(self, method: str, path: str, auth: bool = False, **kwargs):
        headers = kwargs.pop("headers", {})
        if auth:
            if not self.token:
                raise APIClientError("Please sign in to continue.")
            headers["Authorization"] = f"Bearer {self.token}"

        try:
            response = requests.request(
                method,
                f"{self.base_url}{path}",
                headers=headers,
                timeout=60,
                **kwargs,
            )
        except requests.RequestException as exc:
            raise APIClientError(
                "Could not reach the FastAPI backend. Start the API server and try again."
            ) from exc

        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text or "Request failed."
            raise APIClientError(detail)

        if not response.content:
            return {}
        if "application/json" in response.headers.get("content-type", ""):
            return response.json()
        return response.content

    def health(self):
        return self._request("GET", "/api/v1/health")

    def login(self, username: str, password: str):
        return self._request(
            "POST",
            "/api/v1/auth/login",
            json={"username": username, "password": password},
        )

    def me(self):
        return self._request("GET", "/api/v1/auth/me", auth=True)

    def dashboard_summary(self):
        return self._request("GET", "/api/v1/dashboard/summary", auth=True)

    def list_alerts(self, unread_only: bool = True):
        params = {"unread_only": str(unread_only).lower()}
        return self._request("GET", "/api/v1/alerts", auth=True, params=params)

    def mark_alert_read(self, alert_id: str):
        return self._request("POST", f"/api/v1/alerts/{alert_id}/read", auth=True)

    def list_cases(self, status: str | None = None):
        params = {"status": status} if status else None
        return self._request("GET", "/api/v1/cases", auth=True, params=params)

    def get_case(self, case_id: str):
        return self._request("GET", f"/api/v1/cases/{case_id}", auth=True)

    def create_case(self, payload: dict, image_file):
        files = {"image": (image_file.name, image_file.getvalue(), image_file.type)}
        return self._request(
            "POST",
            "/api/v1/cases",
            auth=True,
            data=payload,
            files=files,
        )

    def update_case(self, case_id: str, payload: dict, image_file=None):
        files = None
        if image_file is not None:
            files = {"image": (image_file.name, image_file.getvalue(), image_file.type)}
        return self._request(
            "PUT",
            f"/api/v1/cases/{case_id}",
            auth=True,
            data=payload,
            files=files,
        )

    def delete_case(self, case_id: str):
        return self._request("DELETE", f"/api/v1/cases/{case_id}", auth=True)

    def list_public_submissions(self, status: str | None = None):
        params = {"status": status} if status else None
        return self._request("GET", "/api/v1/submissions", auth=True, params=params)

    def create_public_submission(self, payload: dict, image_file):
        files = {"image": (image_file.name, image_file.getvalue(), image_file.type)}
        return self._request(
            "POST",
            "/api/v1/submissions",
            data=payload,
            files=files,
        )

    def review_matches(self, threshold: float | None = None, auto_retrain: bool = False):
        params = {"auto_retrain": str(auto_retrain).lower()}
        if threshold is not None:
            params["threshold"] = threshold
        return self._request("GET", "/api/v1/matches/review", auth=True, params=params)

    def search_cases(
        self,
        image_file,
        threshold: float | None = None,
        top_k: int = 5,
        auto_retrain: bool = True,
    ):
        files = {"image": (image_file.name, image_file.getvalue(), image_file.type)}
        data = {
            "top_k": str(top_k),
            "auto_retrain": str(auto_retrain).lower(),
        }
        if threshold is not None:
            data["threshold"] = str(threshold)
        return self._request(
            "POST",
            "/api/v1/matches/search",
            auth=True,
            data=data,
            files=files,
        )

    def predict_case(
        self,
        image_file=None,
        feature_values: str | None = None,
        threshold: float | None = None,
        top_k: int = 5,
        auto_retrain: bool = True,
    ):
        files = None
        if image_file is not None:
            files = {"image": (image_file.name, image_file.getvalue(), image_file.type)}

        data = {
            "top_k": str(top_k),
            "auto_retrain": str(auto_retrain).lower(),
        }
        if feature_values is not None:
            data["feature_values"] = feature_values
        if threshold is not None:
            data["threshold"] = str(threshold)

        return self._request(
            "POST",
            "/api/v1/matches/predict",
            auth=True,
            data=data,
            files=files,
        )

    def face_recognition_match(
        self,
        image_file,
        tolerance: float = 0.6,
        top_k: int = 5,
    ):
        files = {"image": (image_file.name, image_file.getvalue(), image_file.type)}
        data = {
            "tolerance": str(tolerance),
            "top_k": str(top_k),
        }
        return self._request(
            "POST",
            "/api/v1/matches/face-recognition",
            auth=True,
            data=data,
            files=files,
        )

    def confirm_match(self, registered_case_id: str, public_submission_id: str):
        params = {
            "registered_case_id": registered_case_id,
            "public_submission_id": public_submission_id,
        }
        return self._request("POST", "/api/v1/matches/confirm", auth=True, params=params)

    def model_status(self):
        return self._request("GET", "/api/v1/matches/model/status", auth=True)

    def retrain_model(self):
        return self._request("POST", "/api/v1/matches/model/retrain", auth=True)

    def asset_url(self, image_path: str | None) -> str | None:
        if not image_path:
            return None
        return f"{self.base_url}{image_path}"
