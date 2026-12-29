
import os

from datetime import datetime, timezone

from sqlalchemy import (
    create_engine,
    event,
    inspect,
    String,
    Integer,
    Float,
    DateTime,
    JSON,
    Boolean,
    Index,
    UniqueConstraint
)

from sqlalchemy.orm import (
    DeclarativeBase,
    sessionmaker,
    Mapped,
    mapped_column
)


# Database configuration
DATABASE_URL = os.getenv(
    "TOKENSCOPE_DATABASE_URL",
    "sqlite:///tokenscope.db"
)


# Create database engine
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}
)


# Enable SQLite configurations
if DATABASE_URL.startswith("sqlite"):

    @event.listens_for(engine, "connect")
    def configure_sqlite(dbapi_connection, connection_record):

        cursor = dbapi_connection.cursor()

        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=5000")

        cursor.close()

    # Enable Write-Ahead Logging
    with engine.connect() as connection:
        connection.exec_driver_sql("PRAGMA journal_mode=WAL")


# Base class for database models
class Base(DeclarativeBase):
    pass


# Database session factory
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False
)



class GuardStat(Base):
    """How many requests each Guard route handled, per application."""
    __tablename__ = "guard_stats"
    app_name: Mapped[str] = mapped_column(String(100), primary_key=True)
    route: Mapped[str] = mapped_column(String(20), primary_key=True)
    count: Mapped[int] = mapped_column(Integer, default=0)


class Validation(Base):
    """One validation experiment. JSON holds identifiers and counts only."""
    __tablename__ = "validations"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    app_name: Mapped[str] = mapped_column(String(100), index=True)
    name: Mapped[str] = mapped_column(String(100))
    recommendation_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    status: Mapped[str] = mapped_column(String(20))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    config: Mapped[dict] = mapped_column(JSON)
    executions: Mapped[list] = mapped_column(JSON)
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    version: Mapped[int] = mapped_column(Integer, default=0)


class APIKey(Base):

    __tablename__ = "api_keys"

    # Secure hash of the API key
    key_hash: Mapped[str] = mapped_column(
        String(64),
        primary_key=True
    )

    # Application associated with this key
    app_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    # Key creation timestamp
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    # NULL means the key is active
    revoked_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True
    )

    __table_args__ = (
        Index("ix_api_keys_app_name", "app_name"),
    )


class Span(Base):

    __tablename__ = "spans"

    # Internal database identity
    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True
    )

    # SDK-provided span identity
    span_id: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    trace_id: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True
    )

    parent_id: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True
    )

    # Timestamp
    ts: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False
    )

    # Application metadata
    app: Mapped[str | None] = mapped_column(String(100))
    env: Mapped[str | None] = mapped_column(String(50))
    workflow: Mapped[str | None] = mapped_column(String(100))
    task: Mapped[str | None] = mapped_column(String(100))
    feature: Mapped[str | None] = mapped_column(String(100))
    user_id: Mapped[str | None] = mapped_column(String(100))
    session_id: Mapped[str | None] = mapped_column(String(100))

    # LLM information
    provider: Mapped[str] = mapped_column(String(50))
    model: Mapped[str] = mapped_column(String(150))
    endpoint: Mapped[str | None] = mapped_column(String(255))
    api_type: Mapped[str | None] = mapped_column(String(50))

    # Token consumption
    input_total: Mapped[int] = mapped_column(Integer, default=0)
    cache_read: Mapped[int] = mapped_column(Integer, default=0)
    cache_write: Mapped[int] = mapped_column(Integer, default=0)
    output: Mapped[int] = mapped_column(Integer, default=0)
    reasoning: Mapped[int] = mapped_column(Integer, default=0)

    tool_use_input: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )

    # Execution information
    latency_ms: Mapped[float | None] = mapped_column(Float)
    status: Mapped[str | None] = mapped_column(String(30))
    retry_count: Mapped[int] = mapped_column(Integer, default=0)
    estimated: Mapped[bool] = mapped_column(Boolean, default=False)

    # Token usage completeness
    usage_complete: Mapped[bool | None] = mapped_column(
        Boolean,
        nullable=True
    )

    missing_fields: Mapped[list | None] = mapped_column(
        JSON,
        nullable=True
    )

    # Original provider response
    raw_usage: Mapped[dict | None] = mapped_column(JSON)

    usage_source: Mapped[str | None] = mapped_column(
        String,
        nullable=True
    )

    # Workflow execution that this call belongs to (tokenscope.run()).
    run_id: Mapped[str | None] = mapped_column(String(100), nullable=True)

    # Where in the application code the call was made.
    call_site: Mapped[str | None] = mapped_column(String(255), nullable=True)
    call_chain: Mapped[str | None] = mapped_column(String(512), nullable=True)

    # Input composition. Counts and keyed fingerprints only, never text.
    # Token values are ESTIMATES (see components_basis) and are never
    # added to the measured token totals above.
    sections: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    components_basis: Mapped[str | None] = mapped_column(
        String(40),
        nullable=True
    )
    # Tool names only: what was offered and what the model asked for.
    compact_before: Mapped[int | None] = mapped_column(Integer, nullable=True)
    compact_after: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tools_sent: Mapped[list | None] = mapped_column(JSON, nullable=True)
    tools_called: Mapped[list | None] = mapped_column(JSON, nullable=True)

    system_tokens_est: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tools_tokens_est: Mapped[int | None] = mapped_column(Integer, nullable=True)
    history_tokens_est: Mapped[int | None] = mapped_column(Integer, nullable=True)
    retrieved_tokens_est: Mapped[int | None] = mapped_column(Integer, nullable=True)
    user_tokens_est: Mapped[int | None] = mapped_column(Integer, nullable=True)


    __table_args__ = (
        UniqueConstraint(
            "app",
            "span_id",
            name="uq_spans_app_span_id"
        ),
        Index("ix_spans_ts", "ts"),
        Index("ix_spans_app_ts", "app", "ts"),
        Index("ix_spans_task_ts", "task", "ts"),
        Index("ix_spans_trace_id", "trace_id"),
        Index("ix_spans_model", "model"),
        Index("ix_spans_run_id", "run_id"),
    )


class RejectedSpan(Base):

    __tablename__ = "rejected_spans"

    # Unique rejection ID
    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True
    )

    # When the rejected payload was received
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    # Application that sent the payload
    app: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True
    )

    # Usage Source
    usage_source: Mapped[str | None] = mapped_column(
    String,
    nullable=True
    )
    
    # Reason for rejection
    reason: Mapped[str] = mapped_column(
        String(500),
        nullable=False
    )

    # Original rejected payload
    payload: Mapped[dict | None] = mapped_column(
        JSON,
        nullable=True
    )

    __table_args__ = (
        Index("ix_rejected_spans_received_at", "received_at"),
        Index("ix_rejected_spans_app", "app"),
    )


def migrate_database(bind=None):
    """
    Add columns that exist in the models but not yet in the database.

    create_all() creates missing tables but never adds columns to a table
    that already exists, so an existing tokenscope.db needs this step after
    the models gain columns. Existing rows and columns are never changed.

    Only nullable columns can be added automatically. Missing indexes are
    created as well. Returns the list of "table.column" names that were added.
    """

    bind = bind or engine
    inspector = inspect(bind)
    preparer = bind.dialect.identifier_preparer
    added = []

    with bind.begin() as connection:

        for table in Base.metadata.sorted_tables:

            if not inspector.has_table(table.name):
                continue

            existing = {
                column["name"]
                for column in inspector.get_columns(table.name)
            }

            for column in table.columns:

                if column.name in existing:
                    continue

                if not column.nullable and column.server_default is None:
                    raise RuntimeError(
                        f"Cannot add NOT NULL column {table.name}."
                        f"{column.name} to an existing table automatically."
                    )

                column_type = column.type.compile(dialect=bind.dialect)

                connection.exec_driver_sql(
                    f"ALTER TABLE {preparer.quote(table.name)} "
                    f"ADD COLUMN {preparer.quote(column.name)} {column_type}"
                )

                added.append(f"{table.name}.{column.name}")

            existing_indexes = {
                index["name"]
                for index in inspector.get_indexes(table.name)
            }

            for index in table.indexes:
                if index.name not in existing_indexes:
                    index.create(bind=connection, checkfirst=True)

    return added


def create_tables():
    Base.metadata.create_all(bind=engine)
    migrate_database(engine)


if __name__ == "__main__":
    # Run once to upgrade an existing database:  python -m tracker.db
    create_tables()
    print("TokenScope database is up to date.")

