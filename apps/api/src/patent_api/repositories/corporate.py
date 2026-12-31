"""Search in the corporate definitions and in the approved memory (PostgreSQL + pgvector)."""

from psycopg_pool import ConnectionPool
import numpy as np
from threading import RLock

from packages.models.embeddings import Embedder
from packages.rag.corporate_search import CorporateRecord, CorporateSearch, RetrievalPolicy, normalize

class DatabaseSearch:
    """Same `search` as packages.rag.corporate_search.CorporateSearch, but in the database."""

    def __init__(self, pool: ConnectionPool, embedder: Embedder, *, policy: RetrievalPolicy | None = None):
        self._pool = pool
        self._embedder = embedder
        self._policy = policy
        self._index = None
        self._signature = None
        self._lock = RLock()

    def refresh(self) -> None:
        """Invalidate the corpus after an import; shared memory refreshes automatically."""
        with self._lock:
            self._signature = None

    def check_model(self) -> None:
        """Vectors of two models cannot be compared; without this check the search would silently be wrong."""
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT embedding_model, EXISTS (SELECT 1 FROM definitions) AS filled FROM corpus_revision WHERE id = 1").fetchone()
        if row["filled"] and row["embedding_model"] != self._embedder.name:
            raise RuntimeError(f"The vectors in the database are not from {self._embedder.name}. Run start.ps1, it loads them again.")

    def _search_index(self):
        with self._lock, self._pool.connection() as connection:
            memory = connection.execute(
                """SELECT 'HAFIZA-' || a.id AS source_id, 'HAFIZA-' || a.project_id AS patent,
                          p.title, a.element_name AS name, a.text AS definition,
                          'HAFIZA-' || a.project_id AS "group", '' AS all_elements,
                          a.embedding, true AS approved_memory
                   FROM approved_definitions a JOIN projects p ON p.id = a.project_id
                   WHERE a.is_shared AND a.embedding IS NOT NULL
                     AND NOT EXISTS (SELECT 1 FROM approved_definitions newer
                         WHERE newer.project_id = a.project_id AND newer.name_norm = a.name_norm AND newer.version > a.version)
                   ORDER BY a.id""").fetchall()
            aliases = connection.execute("SELECT alias, canonical FROM term_aliases ORDER BY alias").fetchall()
            # Corpus changes invalidate the shared index too, without re-reading every vector per query.
            version = connection.execute("SELECT version FROM corpus_revision WHERE id = 1").fetchone()["version"]
            signature = (version, tuple((r["source_id"], r["definition"]) for r in memory),
                         tuple((r["alias"], r["canonical"]) for r in aliases))
            if self._index is None or signature != self._signature:
                rows = connection.execute(
                    """SELECT d.source_id, d.patent, coalesce(nullif(d.source_title, ''), p.title) AS title,
                              d.element_name AS name, d.definition, p.leakage_group AS "group",
                              coalesce(nullif(d.source_elements, ''), p.all_elements) AS all_elements,
                              d.embedding, false AS approved_memory
                       FROM definitions d JOIN patents p ON p.code = d.patent
                       WHERE NOT d.is_uninformative ORDER BY d.source_id""").fetchall()
                for row in rows:
                    if row["embedding"] is None:
                        row["embedding"] = np.zeros(768, dtype=np.float32)
                self._index = CorporateSearch.from_records(
                    [*rows, *memory], self._embedder, policy=self._policy,
                    synonyms={r["alias"]: r["canonical"] for r in aliases})
                self._signature = signature
            return self._index

    def search(
        self,
        element_name: str,
        title: str = "",
        other_elements: list[str] | None = None,
        exclude_patents: set[str] | None = None,
        limit: int = 5,
        function: str = "",
        only_patents: set[str] | None = None,
    ) -> list[CorporateRecord]:
        return self._search_index().search(element_name, title, other_elements, exclude_patents, limit, function, only_patents)

    def memory_codes(self) -> set[str]:
        """The approved memory of every project, under the codes that `exclude_patents` understands."""
        table = self._search_index().table
        return set(table.loc[table["approved_memory"].astype(bool), "patent"])

    def names_in_use(self, names: list[str], min_patents: int) -> set[str]:
        """Which of the names are used in at least so many patents?"""
        with self._pool.connection() as connection:
            rows = connection.execute(
                """SELECT name_norm FROM definitions WHERE name_norm = ANY(%s)
                   GROUP BY name_norm HAVING count(DISTINCT patent) >= %s""", ([normalize(n) for n in names], min_patents)).fetchall()
        used = {row["name_norm"] for row in rows}
        return {name for name in names if normalize(name) in used}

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


class WithoutMemory:
    """The public Excel records only.

    Approved definitions of other projects can be confidential, so a project with a cloud model never sees them.
    """

    def __init__(self, search: DatabaseSearch):
        self._search = search

    def search(self, element_name: str, title: str = "", other_elements: list[str] | None = None,
               exclude_patents: set[str] | None = None, limit: int = 5, function: str = "",
               only_patents: set[str] | None = None) -> list[CorporateRecord]:
        excluded = {*(exclude_patents or ()), *self._search.memory_codes()}
        return self._search.search(element_name, title, other_elements, excluded, limit, function, only_patents)

    def names_in_use(self, names: list[str], min_patents: int) -> set[str]:
        return self._search.names_in_use(names, min_patents)
