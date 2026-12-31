"""Load the corporate definitions and their vectors into the database.

Usage (from the repository root, with apps/api/src on PYTHONPATH):
    python -m patent_api.db.load data/clean_definitions.csv

Can be run again after the Excel file changed: existing rows are updated.
"""

import sys

from psycopg_pool import ConnectionPool

from packages.models.embeddings import Embedder, get_embedder
from packages.rag.clean_data import read_clean
from packages.rag.corporate_search import CorporateSearch, remove_reference_numbers
from patent_api.config import Settings
from patent_api.db.connection import open_pool


def load(pool: ConnectionPool, clean_table: str, embedder: Embedder) -> tuple[int, int]:
    """Returns (patents, definitions)."""
    search = CorporateSearch(clean_table, embedder)  # calculates the vectors or reads them from data/
    vectors = dict(zip(search.table["source_id"], search.vectors))
    table = read_clean(clean_table)
    patents = [(p, g["title"].iloc[0], str(g["group"].iloc[0]), g["all_elements"].iloc[0]) for p, g in table.groupby("patent")]
    rows = [
        (source := f"{row.patent}-R{row.excel_row}", row.patent, row.name, row.name_norm, str(row.ref),
         remove_reference_numbers(row.definition), bool(row.is_uninformative), vectors.get(source))
        + (row.title, row.all_elements)
        for row in table.itertuples(index=False)
    ]
    with pool.connection() as connection, connection.transaction(), connection.cursor() as cursor:
        cursor.executemany(
            """INSERT INTO patents VALUES (%s, %s, %s, %s) ON CONFLICT (code) DO UPDATE SET
               title = EXCLUDED.title, leakage_group = EXCLUDED.leakage_group, all_elements = EXCLUDED.all_elements""",
            patents,
        )
        cursor.executemany(
            """INSERT INTO definitions (source_id, patent, element_name, name_norm, old_reference,
                   definition, is_uninformative, embedding, source_title, source_elements)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (source_id) DO UPDATE SET
               patent = EXCLUDED.patent, element_name = EXCLUDED.element_name, name_norm = EXCLUDED.name_norm,
               old_reference = EXCLUDED.old_reference, definition = EXCLUDED.definition,
               is_uninformative = EXCLUDED.is_uninformative, embedding = EXCLUDED.embedding,
               source_title = EXCLUDED.source_title, source_elements = EXCLUDED.source_elements""",
            rows,
        )
        if connection.execute("SELECT embedding_model FROM corpus_revision WHERE id = 1").fetchone()["embedding_model"] != embedder.name:
            shared = connection.execute("SELECT id, name_norm, text FROM approved_definitions WHERE is_shared ORDER BY id").fetchall()
            if shared:  # the approved memory needs the vectors of the new model too
                new = embedder.documents([f"{row['name_norm']}: {row['text']}" for row in shared])
                cursor.executemany("UPDATE approved_definitions SET embedding = %s WHERE id = %s",
                                   [(vector, row["id"]) for row, vector in zip(shared, new)])
        cursor.execute("UPDATE corpus_revision SET version = version + 1, embedding_model = %s WHERE id = 1", (embedder.name,))
    return len(patents), len(rows)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with open_pool(Settings().database_url) as open_connections:
        counts = load(open_connections, sys.argv[1], get_embedder(Settings().embedding_model))
    print(f"{counts[0]} patents and {counts[1]} definitions are in the database.")
