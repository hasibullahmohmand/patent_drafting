"""Search in the corporate definitions and in the approved memory (PostgreSQL + pgvector)."""

from psycopg_pool import ConnectionPool

from packages.models.embeddings import Embedder
from packages.rag.corporate_search import CorporateRecord, normalize, take_turns

COLUMNS = "d.source_id, d.patent, p.title, d.element_name, d.definition"
FROM = "FROM definitions d JOIN patents p ON p.code = d.patent WHERE d.embedding IS NOT NULL"
NOT_EXCLUDED = """AND p.leakage_group NOT IN (
    SELECT leakage_group FROM patents WHERE code = ANY(%(excluded)s))"""
MEMORY = """
    SELECT 'HAFIZA-' || a.id AS source_id, 'HAFIZA' AS patent, pr.title, a.element_name, a.text AS definition,
           1 - (a.embedding <=> %(vector)s) AS similarity
    FROM approved_definitions a JOIN projects pr ON pr.id = a.project_id
    WHERE a.is_shared AND a.embedding IS NOT NULL
      AND NOT EXISTS (SELECT 1 FROM approved_definitions newer WHERE newer.project_id = a.project_id
                      AND newer.name_norm = a.name_norm AND newer.version > a.version)
    ORDER BY a.embedding <=> %(vector)s LIMIT %(limit)s"""


class DatabaseSearch:
    """Same `search` as packages.rag.corporate_search.CorporateSearch, but in the database."""

    def __init__(self, pool: ConnectionPool, embedder: Embedder):
        self._pool = pool
        self._embedder = embedder

    def search(
        self,
        element_name: str,
        title: str = "",  # used by the word search of the file version
        other_elements: list[str] | None = None,
        exclude_patents: set[str] | None = None,
        limit: int = 5,
        function: str = "",
    ) -> list[CorporateRecord]:
        name = normalize(element_name)
        values = {
            "vector": self._embedder.query(": ".join(part for part in (name, function) if part)),
            "excluded": list(exclude_patents or []),
            "name": name,
            "limit": limit,
        }
        similarity = f"SELECT {COLUMNS}, 1 - (d.embedding <=> %(vector)s) AS similarity {FROM} {NOT_EXCLUDED}"
        nearest = "ORDER BY d.embedding <=> %(vector)s, d.source_id LIMIT %(limit)s"
        with self._pool.connection() as connection:
            meaning = connection.execute(f"{similarity} {nearest}", values).fetchall()
            meaning += connection.execute(MEMORY, values).fetchall()
            named = connection.execute(f"{similarity} AND d.name_norm = %(name)s {nearest}", values).fetchall()
        meaning = sorted(meaning, key=lambda row: -row["similarity"])[:limit]
        rows = {row["source_id"]: row for row in [*meaning, *named]}
        by_meaning = [row["source_id"] for row in meaning]
        chosen = take_turns(by_meaning, [row["source_id"] for row in named])[:limit]
        return [
            CorporateRecord(
                source_id=source,
                patent=rows[source]["patent"],
                title=rows[source]["title"],
                element_name=rows[source]["element_name"],
                definition=rows[source]["definition"],
                same_name=normalize(rows[source]["element_name"]) == name,
                score=0.0,
                similar_meaning=source in by_meaning,
                similarity=round(float(rows[source]["similarity"]), 3),
                approved_memory=rows[source]["patent"] == "HAFIZA",
            )
            for source in chosen
        ]

    def term_status(self, name: str, function: str = "") -> dict:
        """In how many patents the name is used, and more common names with a similar meaning."""
        norm = normalize(name)
        vector = self._embedder.query(": ".join(part for part in (norm, function) if part))
        with self._pool.connection() as connection:
            count = connection.execute(
                "SELECT count(DISTINCT patent) AS n FROM definitions WHERE name_norm = %s", (norm,)).fetchone()["n"]
            similar = connection.execute(
                """WITH nearest AS (
                       SELECT name_norm, 1 - (embedding <=> %(vector)s) AS similarity FROM definitions
                       WHERE embedding IS NOT NULL AND name_norm <> %(name)s ORDER BY embedding <=> %(vector)s LIMIT 20)
                   SELECT n.name_norm AS name, max(n.similarity) AS similarity,
                          (SELECT count(DISTINCT patent) FROM definitions d WHERE d.name_norm = n.name_norm) AS patents
                   FROM nearest n GROUP BY n.name_norm ORDER BY max(n.similarity) DESC""",
                {"vector": vector, "name": norm}).fetchall()
        better = [{"name": row["name"], "patents": row["patents"]} for row in similar if row["patents"] > count]
        return {"name": name, "patents": count, "alternatives": better[:3]}

    def counts(self) -> dict[str, int]:
        with self._pool.connection() as connection:
            return connection.execute(
                """SELECT (SELECT count(*) FROM definitions) AS definitions, (SELECT count(*) FROM patents) AS patents,
                          (SELECT count(*) FROM approved_definitions WHERE is_shared) AS memory"""
            ).fetchone()

    def memory(self) -> list[dict]:
        with self._pool.connection() as connection:
            return connection.execute(
                """SELECT a.id, a.element_name, a.text, a.version, a.approved_by, a.approved_at, p.title AS project
                   FROM approved_definitions a JOIN projects p ON p.id = a.project_id
                   WHERE a.is_shared ORDER BY a.approved_at DESC LIMIT 200"""
            ).fetchall()

    def share(self, project_id: str) -> int:
        """Let other projects use the approved definitions of this one."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                """SELECT DISTINCT ON (name_norm) id, name_norm, text FROM approved_definitions
                   WHERE project_id = %s ORDER BY name_norm, version DESC""", (project_id,)).fetchall()
            if rows:
                vectors = self._embedder.documents([f"{row['name_norm']}: {row['text']}" for row in rows])
                for row, vector in zip(rows, vectors):
                    connection.execute(
                        "UPDATE approved_definitions SET is_shared = true, embedding = %s WHERE id = %s", (vector, row["id"]))
        return len(rows)
