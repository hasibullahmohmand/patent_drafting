"""Connection pool. Also creates the tables when the program starts for the first time."""

from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

SCHEMA = Path(__file__).with_name("schema.sql")


def open_pool(database_url: str) -> ConnectionPool:
    with psycopg.connect(database_url, autocommit=True) as connection:
        connection.execute(SCHEMA.read_text(encoding="utf-8"))  # creates the vector type first
    return ConnectionPool(
        database_url,
        min_size=1,
        max_size=10,
        kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": 0},
        configure=register_vector,
        open=True,
    )
