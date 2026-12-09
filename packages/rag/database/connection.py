"""PostgreSQL + pgvector connection configuration and health checks."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Iterator, Sequence
from urllib.parse import quote_plus


@dataclass(frozen=True)
class DatabaseHealth:
    """Diagnostic snapshot of the connected PostgreSQL + pgvector instance."""

    database: str
    server_version: str
    pgvector_version: str | None
    tables: list[str]


def _load_env_file_fallback(env_path: Path) -> None:
    """Load simple KEY=VALUE lines from ``env_path`` without overriding os.environ."""
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def load_env(env_file: Path | str | None = None) -> None:
    """Load environment variables from ``env_file`` (or default ``.env`` if present)."""
    candidate = Path(env_file) if env_file is not None else Path(".env")
    if not candidate.is_file():
        return
    try:
        from dotenv import load_dotenv  # type: ignore[import-not-found]
    except ImportError:
        _load_env_file_fallback(candidate)
    else:
        load_dotenv(dotenv_path=candidate, override=False)


def build_database_url(env_file: Path | str | None = None) -> str:
    """Resolve PostgreSQL DSN from ``DATABASE_URL`` or ``POSTGRES_*`` variables."""
    load_env(env_file)

    direct_url = os.environ.get("DATABASE_URL", "").strip()
    if direct_url:
        return direct_url

    user = os.environ.get("POSTGRES_USER", "").strip()
    password = os.environ.get("POSTGRES_PASSWORD", "").strip()
    host = os.environ.get("POSTGRES_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = os.environ.get("POSTGRES_PORT", "5432").strip() or "5432"
    db_name = os.environ.get("POSTGRES_DB", "").strip()

    missing = [
        name
        for name, val in (
            ("POSTGRES_USER", user),
            ("POSTGRES_PASSWORD", password),
            ("POSTGRES_DB", db_name),
        )
        if not val
    ]
    if missing:
        raise ValueError(
            "Database configuration incomplete. Set DATABASE_URL or "
            + ", ".join(missing)
            + " (e.g. in .env)."
        )

    return f"postgresql://{quote_plus(user)}:{quote_plus(password)}@{host}:{port}/{db_name}"


def _import_psycopg() -> Any:
    try:
        import psycopg  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            'psycopg is not installed. Install it with: pip install "psycopg[binary]" python-dotenv'
        ) from exc
    return psycopg


@contextmanager
def get_connection(
    dsn: str | None = None,
    *,
    env_file: Path | str | None = None,
) -> Iterator[Any]:
    """Open and cleanly close a ``psycopg`` database connection."""
    resolved_dsn = dsn or build_database_url(env_file=env_file)
    psycopg = _import_psycopg()
    conn = psycopg.connect(resolved_dsn)
    try:
        yield conn
    finally:
        conn.close()


def check_database_health(
    dsn: str | None = None,
    *,
    env_file: Path | str | None = None,
) -> DatabaseHealth:
    """Query database version, pgvector extension status, and public schema tables."""
    with get_connection(dsn=dsn, env_file=env_file) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT current_database(), version();")
            db_row = cur.fetchone()
            database = str(db_row[0])
            server_version = str(db_row[1])

            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
            ext_row = cur.fetchone()
            pgvector_version = str(ext_row[0]) if ext_row else None

            cur.execute(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'public'
                ORDER BY table_name;
                """
            )
            tables = [str(row[0]) for row in cur.fetchall()]

    return DatabaseHealth(
        database=database,
        server_version=server_version,
        pgvector_version=pgvector_version,
        tables=tables,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify PostgreSQL + pgvector connectivity.")
    parser.add_argument("--env-file", type=Path, default=Path(".env"), help="Path to .env file.")
    args = parser.parse_args(argv)

    health = check_database_health(env_file=args.env_file)
    print(f"Database:         {health.database}")
    print(f"Server version:   {health.server_version}")
    print(f"pgvector version: {health.pgvector_version or 'NOT INSTALLED'}")
    print(f"Public tables ({len(health.tables)}): {', '.join(health.tables)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
