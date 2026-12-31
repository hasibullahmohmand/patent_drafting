"""Projects, approved versions and durations."""

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from packages.agents.claims import clean
from packages.rag.corporate_search import normalize

INTERRUPTED = "Program kapandığı için bu adım yarıda kaldı."


class ProjectRepository:
    def __init__(self, pool: ConnectionPool):
        self._pool = pool

    def _all(self, query: str, *values, named: dict | None = None) -> list[dict]:
        with self._pool.connection() as connection:
            cursor = connection.execute(query, named or values)
            return cursor.fetchall() if cursor.description else []

    def _one(self, query: str, *values) -> dict | None:
        rows = self._all(query, *values)
        return rows[0] if rows else None

    def create(self, title: str, documents: list[str], uses_cloud: bool = False) -> str:
        row = self._one("INSERT INTO projects (title, documents, uses_cloud, status) VALUES (%s, %s, %s, 'running') RETURNING id", title, documents, uses_cloud)
        return str(row["id"])

    def newest_first(self) -> list[dict]:
        return self._all("SELECT id, title, status, step, updated_at FROM projects ORDER BY created_at DESC")

    def get(self, project_id: str) -> dict | None:
        return self._one("SELECT * FROM projects WHERE id = %s", project_id)

    def delete(self, project_id: str) -> None:
        self._all("DELETE FROM projects WHERE id = %s", project_id)

    def start(self, project_id: str, statuses: list[str], step: str | None = None) -> bool:
        """Mark as running. False if the project is not in the expected state, e.g. after a double click."""
        row = self._one(
            """UPDATE projects SET status = 'running', error = '', progress = '{}', updated_at = now()
               WHERE id = %s AND status = ANY(%s) AND (%s::text IS NULL OR step = %s) RETURNING id""",
            project_id, statuses, step, step)
        return row is not None

    def set_progress(self, project_id: str, progress: dict) -> None:
        self._all("UPDATE projects SET progress = %s WHERE id = %s", Jsonb(progress), project_id)

    def finish(self, project_id: str, status: str, step: str = "", error: str = "") -> None:
        """After an error the old step is kept."""
        self._all(
            """UPDATE projects SET status = %s, step = CASE WHEN %s = 'error' THEN step ELSE %s END, error = %s,
               progress = '{}', updated_at = now() WHERE id = %s""", status, status, step, error, project_id)

    def mark_interrupted(self) -> None:
        self._all("UPDATE projects SET status = 'error', error = %s WHERE status = 'running'", INTERRUPTED)

    def seconds_since_update(self, project_id: str) -> float:
        return float(self._one("SELECT extract(epoch FROM now() - updated_at) AS s FROM projects WHERE id = %s", project_id)["s"])

    def add_event(self, project_id: str, name: str, seconds: float) -> None:
        self._all("INSERT INTO events (project_id, name, seconds) VALUES (%s, %s, %s)", project_id, name, seconds)

    def save_definitions(self, project_id: str, chosen: list[dict], suggestions: list[dict], approved_by: str) -> None:
        """A new version is written only if the text changed."""
        written = {clean(option["text"]) for suggestion in suggestions for option in suggestion["options"]}
        for item in chosen:
            self._all(
                """INSERT INTO approved_definitions (project_id, element_name, name_norm, version, text, unchanged, approved_by, source_ids)
                   SELECT %(project)s, %(name)s, %(norm)s, coalesce(max(version), 0) + 1, %(text)s, %(unchanged)s, %(by)s, %(sources)s
                   FROM approved_definitions WHERE project_id = %(project)s AND name_norm = %(norm)s
                   HAVING coalesce((SELECT text FROM approved_definitions WHERE project_id = %(project)s AND name_norm = %(norm)s
                                    ORDER BY version DESC LIMIT 1), '') <> %(text)s
                       OR coalesce((SELECT source_ids FROM approved_definitions WHERE project_id = %(project)s AND name_norm = %(norm)s
                                    ORDER BY version DESC LIMIT 1), '{}'::text[]) <> %(sources)s::text[]""",
                named={"project": project_id, "name": item["name"], "norm": normalize(item["name"]), "text": item["text"],
                   "unchanged": clean(item["text"]) in written, "by": approved_by, "sources": item.get("source_ids", [])})

    def save_claims(self, project_id: str, claims: list[dict], problems: list[str], validation: dict | None = None) -> None:
        self._all(
            """INSERT INTO claim_versions (project_id, version, claims, problems, validation)
               SELECT %s, coalesce(max(version), 0) + 1, %s, %s, %s FROM claim_versions WHERE project_id = %s""",
            project_id, Jsonb(claims), Jsonb(problems), Jsonb(validation or {}), project_id)

    def save_specification(self, project_id: str, sections: list[dict], validation: dict, approved: bool) -> None:
        self._all(
            """INSERT INTO specification_versions (project_id, version, sections, validation, approved)
               SELECT %s, coalesce(max(version), 0) + 1, %s, %s, %s FROM specification_versions WHERE project_id = %s""",
            project_id, Jsonb(sections), Jsonb(validation), approved, project_id)

    def add_figure(self, project_id: str, image: bytes, is_line: bool = True) -> None:
        self._all("INSERT INTO figures (project_id, image, is_line) VALUES (%s, %s, %s)", project_id, image, is_line)

    def figures(self, project_id: str, with_image: bool = False) -> list[dict]:
        columns = "id, caption, marks, detail, is_line, labels, part_of" + (", image" if with_image else "")
        rows = self._all(f"SELECT {columns} FROM figures WHERE project_id = %s ORDER BY coalesce(part_of, id), id", project_id)
        return [{**row, "number": number} for number, row in enumerate(rows, start=1)]

    def figure_image(self, project_id: str, figure_id: int) -> bytes | None:
        row = self._one("SELECT image FROM figures WHERE project_id = %s AND id = %s", project_id, figure_id)
        return bytes(row["image"]) if row else None

    def original_picture(self, project_id: str, figure_id: int) -> bytes | None:
        row = self._one("SELECT coalesce(original, image) AS image FROM figures WHERE project_id = %s AND id = %s", project_id, figure_id)
        return bytes(row["image"]) if row else None

    def set_line_drawing(self, project_id: str, figure_id: int, image: bytes, detail: int) -> None:
        """The picture of the inventor is kept, so the expert can always go back (detail 0)."""
        self._all("""UPDATE figures SET original = coalesce(original, image), image = %s, detail = %s
                     WHERE project_id = %s AND id = %s""", image, detail, project_id, figure_id)

    def whole_picture(self, project_id: str, figure_id: int) -> bytes:
        """The picture as it was in the report, also if it was divided."""
        row = self._one("SELECT coalesce(whole, original, image) AS image FROM figures WHERE project_id = %s AND id = %s", project_id, figure_id)
        return bytes(row["image"])

    def divide_figure(self, project_id: str, figure_id: int, whole: bytes, drawings: list[tuple[bytes, list[dict], str]]) -> None:
        """(image, labels, caption) of every drawing in one picture. The first takes the place of the picture."""
        self._all("DELETE FROM figures WHERE project_id = %s AND part_of = %s", project_id, figure_id)
        image, labels, caption = drawings[0]
        self._all("""UPDATE figures SET whole = %s, image = %s, original = NULL, detail = 0, is_line = true, labels = %s, caption = %s, marks = '[]'
                     WHERE project_id = %s AND id = %s""", whole, image, Jsonb(labels), caption, project_id, figure_id)
        for image, labels, caption in drawings[1:]:
            self._all("INSERT INTO figures (project_id, image, is_line, labels, caption, part_of) VALUES (%s, %s, true, %s, %s, %s)",
                      project_id, image, Jsonb(labels), caption, figure_id)

    def set_labels(self, project_id: str, figure_id: int, labels: list[dict]) -> None:
        self._all("UPDATE figures SET labels = %s WHERE project_id = %s AND id = %s", Jsonb(labels), project_id, figure_id)

    def update_figure(self, project_id: str, figure_id: int, caption: str, marks: list[dict]) -> bool:
        return self._one("UPDATE figures SET caption = %s, marks = %s WHERE project_id = %s AND id = %s RETURNING id",
                         caption, Jsonb(marks), project_id, figure_id) is not None

    def delete_figure(self, project_id: str, figure_id: int) -> None:
        heir = self._one("SELECT id FROM figures WHERE project_id = %s AND part_of = %s ORDER BY id LIMIT 1", project_id, figure_id)
        if heir:  # the other drawings of the picture stay together and keep it
            self._all("UPDATE figures SET whole = (SELECT whole FROM figures WHERE id = %s) WHERE id = %s", figure_id, heir["id"])
            self._all("UPDATE figures SET part_of = nullif(%s, id) WHERE project_id = %s AND part_of = %s", heir["id"], project_id, figure_id)
        self._all("DELETE FROM figures WHERE project_id = %s AND id = %s", project_id, figure_id)

    def history(self, project_id: str) -> dict:
        return {
            "definitions": self._all(
                """SELECT element_name, version, text, source_ids, unchanged, approved_by, approved_at, is_shared FROM approved_definitions
                   WHERE project_id = %s ORDER BY name_norm, version DESC""", project_id),
            "claims": self._all("SELECT version, claims, problems, validation, created_at FROM claim_versions WHERE project_id = %s ORDER BY version DESC", project_id),
            "specifications": self._all("SELECT version, sections, validation, approved, created_at FROM specification_versions WHERE project_id = %s ORDER BY version DESC", project_id),
        }

    def metrics(self) -> dict:
        """Numbers for the report: how often a suggestion is accepted unchanged, and durations."""
        accepted = self._one("SELECT count(*) AS total, count(*) FILTER (WHERE unchanged) AS unchanged FROM approved_definitions")
        durations = self._all("SELECT name, count(*) AS times, round(avg(seconds)::numeric, 1)::float AS average_seconds FROM events GROUP BY name ORDER BY name")
        return {"approved_definitions": accepted["total"], "accepted_unchanged": accepted["unchanged"], "durations": durations}
