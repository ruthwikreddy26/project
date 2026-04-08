from sqlalchemy import inspect
from sqlmodel import Session, SQLModel, create_engine

from backend.app.core.config import settings
from backend.app.models.entities import AlertEvent, PublicSubmission, RegisteredCase


def _build_engine():
    engine_kwargs: dict = {"echo": settings.database_echo}
    if settings.is_sqlite:
        engine_kwargs["connect_args"] = {"check_same_thread": False}
    else:
        engine_kwargs.update(
            {
                "pool_pre_ping": True,
                "pool_size": settings.database_pool_size,
                "max_overflow": settings.database_max_overflow,
                "pool_recycle": settings.database_pool_recycle_seconds,
            }
        )
    return create_engine(settings.database_url, **engine_kwargs)


engine = _build_engine()

INDEX_STATEMENTS = [
    "CREATE INDEX IF NOT EXISTS ix_registeredcases_submitted_by ON registeredcases (submitted_by)",
    "CREATE INDEX IF NOT EXISTS ix_registeredcases_status ON registeredcases (status)",
    "CREATE INDEX IF NOT EXISTS ix_registeredcases_submitted_on ON registeredcases (submitted_on)",
    "CREATE INDEX IF NOT EXISTS ix_registeredcases_matched_with ON registeredcases (matched_with)",
    "CREATE INDEX IF NOT EXISTS ix_publicsubmissions_status ON publicsubmissions (status)",
    "CREATE INDEX IF NOT EXISTS ix_publicsubmissions_submitted_on ON publicsubmissions (submitted_on)",
    "CREATE INDEX IF NOT EXISTS ix_alertevents_submitted_by ON alertevents (submitted_by)",
    "CREATE INDEX IF NOT EXISTS ix_alertevents_is_read ON alertevents (is_read)",
    "CREATE INDEX IF NOT EXISTS ix_alertevents_created_on ON alertevents (created_on)",
    "CREATE INDEX IF NOT EXISTS ix_alertevents_source_key ON alertevents (source_key)",
]


def ensure_indexes() -> None:
    with engine.begin() as connection:
        for statement in INDEX_STATEMENTS:
            connection.exec_driver_sql(statement)


def ensure_registered_case_location_columns() -> None:
    inspector = inspect(engine)
    if "registeredcases" not in inspector.get_table_names():
        return

    existing_columns = {
        column["name"] for column in inspector.get_columns("registeredcases")
    }
    statements = []
    if "latitude" not in existing_columns:
        statements.append("ALTER TABLE registeredcases ADD COLUMN latitude FLOAT NULL")
    if "longitude" not in existing_columns:
        statements.append("ALTER TABLE registeredcases ADD COLUMN longitude FLOAT NULL")

    if not statements:
        return

    with engine.begin() as connection:
        for statement in statements:
            connection.exec_driver_sql(statement)


def init_db() -> None:
    settings.ensure_directories()
    SQLModel.metadata.create_all(engine)
    ensure_registered_case_location_columns()
    ensure_indexes()


def get_session():
    with Session(engine) as session:
        yield session
