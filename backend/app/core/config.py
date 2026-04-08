import os
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional during bootstrap
    load_dotenv = None


def _prefer_existing_path(primary: Path, fallback: Path) -> Path:
    if primary.exists():
        return primary
    if fallback.exists():
        return fallback
    return primary


def _resolve_path(value: str, project_root: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _normalize_database_url(raw_url: str) -> str:
    database_url = raw_url.strip()
    if database_url.startswith("postgres://"):
        return database_url.replace("postgres://", "postgresql+psycopg://", 1)
    if database_url.startswith("postgresql://"):
        return database_url.replace("postgresql://", "postgresql+psycopg://", 1)
    return database_url


def _mask_database_url(database_url: str) -> str:
    if database_url.startswith("sqlite"):
        return database_url

    split_result = urlsplit(database_url)
    hostname = split_result.hostname or ""
    netloc = hostname
    if split_result.username:
        netloc = f"{split_result.username}:***@{hostname}"
    if split_result.port:
        netloc = f"{netloc}:{split_result.port}"
    return urlunsplit(
        (
            split_result.scheme,
            netloc,
            split_result.path,
            split_result.query,
            split_result.fragment,
        )
    )


class Settings:
    def __init__(self) -> None:
        self.project_root = Path(__file__).resolve().parents[3]
        if load_dotenv is not None:
            load_dotenv(self.project_root / ".env")
        self.environment = os.getenv("APP_ENV", "development").strip().lower()
        self.api_prefix = "/api/v1"
        self.app_name = "Missing Persons Intelligence API"
        self.version = "3.0.0"
        self.debug = _parse_bool(
            os.getenv("DEBUG"), default=self.environment != "production"
        )
        self.secret_key = os.getenv("APP_SECRET_KEY", "missing-persons-dev-secret")
        self.algorithm = "HS256"
        self.access_token_expire_minutes = int(
            os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "480")
        )
        self.enable_api_docs = _parse_bool(
            os.getenv("ENABLE_API_DOCS"), default=True
        )
        self.docs_url = "/docs" if self.enable_api_docs else None
        self.redoc_url = "/redoc" if self.enable_api_docs else None
        self.openapi_url = (
            f"{self.api_prefix}/openapi.json" if self.enable_api_docs else None
        )

        default_db_path = _prefer_existing_path(
            self.project_root / "database" / "db.sqlite3",
            self.project_root / "sqlite_database.db",
        )
        raw_database_url = os.getenv(
            "DATABASE_URL", f"sqlite:///{default_db_path.as_posix()}"
        )
        self.database_url = _normalize_database_url(raw_database_url)
        self.database_display_url = _mask_database_url(self.database_url)
        self.database_pool_size = int(os.getenv("DB_POOL_SIZE", "5"))
        self.database_max_overflow = int(os.getenv("DB_MAX_OVERFLOW", "10"))
        self.database_pool_recycle_seconds = int(
            os.getenv("DB_POOL_RECYCLE_SECONDS", "1800")
        )
        self.database_echo = _parse_bool(os.getenv("SQL_ECHO"), default=False)

        self.model_path = _resolve_path(
            os.getenv(
                "MODEL_PATH",
                str(
                    _prefer_existing_path(
                        self.project_root / "model" / "classifier.pkl",
                        self.project_root / "classifier.pkl",
                    )
                ),
            ),
            self.project_root,
        )
        self.login_config_path = _resolve_path(
            os.getenv("LOGIN_CONFIG_PATH", "backend/login_config.yml"),
            self.project_root,
        )
        self.legacy_resources_dir = _resolve_path(
            os.getenv("LEGACY_RESOURCES_PATH", "backend/resources"),
            self.project_root,
        )
        self.storage_dir = _resolve_path(
            os.getenv("STORAGE_PATH", "backend/storage"),
            self.project_root,
        )
        self.registered_uploads_dir = self.storage_dir / "uploads" / "registered"
        self.public_uploads_dir = self.storage_dir / "uploads" / "public"
        self.cors_origins = _parse_csv(
            os.getenv(
                "CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501"
            )
        )
        self.match_distance_threshold = float(
            os.getenv("MATCH_DISTANCE_THRESHOLD", "5")
        )
        self.email_notifications_enabled = _parse_bool(
            os.getenv("EMAIL_NOTIFICATIONS_ENABLED"), default=False
        )
        self.smtp_host = os.getenv("SMTP_HOST")
        self.smtp_port = int(os.getenv("SMTP_PORT", "587"))
        self.smtp_username = os.getenv("SMTP_USERNAME")
        self.smtp_password = os.getenv("SMTP_PASSWORD")
        self.smtp_from_email = os.getenv("SMTP_FROM_EMAIL")
        self.smtp_from_name = os.getenv("SMTP_FROM_NAME", self.app_name)
        self.smtp_use_tls = _parse_bool(os.getenv("SMTP_USE_TLS"), default=True)
        self.smtp_use_ssl = _parse_bool(os.getenv("SMTP_USE_SSL"), default=False)
        self.smtp_timeout_seconds = int(os.getenv("SMTP_TIMEOUT_SECONDS", "20"))
        self.dashboard_public_url = os.getenv(
            "DASHBOARD_PUBLIC_URL", "http://127.0.0.1:8501"
        )
        self.email_subject_prefix = os.getenv(
            "EMAIL_SUBJECT_PREFIX", "[Missing Persons Alert]"
        )
        self.alert_notification_emails = _parse_csv(
            os.getenv("ALERT_NOTIFICATION_EMAILS", "")
        )

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def database_backend(self) -> str:
        if self.database_url.startswith("postgresql"):
            return "postgresql"
        if self.database_url.startswith("sqlite"):
            return "sqlite"
        return self.database_url.split(":", maxsplit=1)[0]

    @property
    def email_notifications_ready(self) -> bool:
        return bool(
            self.email_notifications_enabled
            and self.smtp_host
            and self.smtp_from_email
        )

    def ensure_directories(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.registered_uploads_dir.mkdir(parents=True, exist_ok=True)
        self.public_uploads_dir.mkdir(parents=True, exist_ok=True)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)


settings = Settings()
