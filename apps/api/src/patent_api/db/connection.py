
"""PostgreSQL connection management."""

import psycopg
from psycopg import Connection
from psycopg.rows import DictRow, dict_row

from patent_api.config import DatabaseSettings


def connect_database(
    settings: DatabaseSettings,
    *,
    autocommit: bool = False,
) -> Connection[DictRow]:
    """Create a PostgreSQL connection using validated settings."""

    return psycopg.connect(
        host=settings.host,
        port=settings.port,
        dbname=settings.database,
        user=settings.user,
        password=settings.password,
        connect_timeout=settings.connect_timeout,
        autocommit=autocommit,
        row_factory=dict_row,
    )
