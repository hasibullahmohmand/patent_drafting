
"""Application configuration loaded from environment variables."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True, slots=True)
class DatabaseSettings:
    """Validated PostgreSQL connection settings."""

    host: str
    port: int
    database: str
    user: str
    password: str = field(repr=False)
    connect_timeout: int = 5

    def __post_init__(self) -> None:
        if not self.host.strip():
            raise ValueError("Database host must not be empty.")

        if not 1 <= self.port <= 65535:
            raise ValueError("Database port must be between 1 and 65535.")

        if not self.database.strip():
            raise ValueError("Database name must not be empty.")

        if not self.user.strip():
            raise ValueError("Database user must not be empty.")

        if not self.password:
            raise ValueError("Database password must not be empty.")

        if self.connect_timeout < 1:
            raise ValueError("Connection timeout must be positive.")


def load_database_settings(
    env_file: Path | None = None,
    *,
    allow_missing_env_file: bool = False,
) -> DatabaseSettings:
    """Load database settings without overriding existing environment variables.

    When ``allow_missing_env_file=True`` (e.g. inside containers where variables
    are injected via Docker/Compose environment), a missing ``env_file`` is
    ignored and settings are read directly from ``os.environ``.
    """

    if env_file is not None:
        if not env_file.is_file():
            if not allow_missing_env_file:
                raise FileNotFoundError(env_file)
        else:
            load_dotenv(
                dotenv_path=env_file,
                override=False,
                interpolate=False,
            )

    return DatabaseSettings(
        host=os.getenv("POSTGRES_HOST", "127.0.0.1"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database=os.getenv("POSTGRES_DB", "patent_drafting"),
        user=os.getenv("POSTGRES_USER", "patent_app"),
        password=os.getenv("POSTGRES_PASSWORD", ""),
        connect_timeout=int(os.getenv("POSTGRES_CONNECT_TIMEOUT", "5")),
    )


def env_flag(name: str) -> bool:
    """A setting that is on only when it is written as 1, true or yes."""
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes"}
