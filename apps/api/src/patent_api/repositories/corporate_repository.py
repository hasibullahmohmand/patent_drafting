"""PostgreSQL repository for corporate patent knowledge."""

from psycopg import Connection
from psycopg.rows import DictRow

from packages.domain.corporate import (
    CorporateContextTerm,
    CorporateDefinition,
    CorporatePatentContext,
    SearchRepresentation,
)
from packages.domain.enums import (
    ContextTermSourceKind,
    SearchRepresentationType,
)
from packages.ingestion.corporate_context import CONTEXT_VERSION
from packages.ingestion.data_quality import RULE_VERSION
from packages.ingestion.errors import SourceDataIntegrityError
from packages.ingestion.normalization import (
    NORMALIZATION_VERSION,
    normalize_search_key,
    normalize_source_file_name,
    normalize_text,
)
from packages.rag.representations import (
    REPRESENTATION_VERSION,
    SearchRepresentationBuilder,
    calculate_representation_hash,
)


class PostgresCorporateKnowledgeRepository:
    """Persist versioned and traceable corporate knowledge."""

    def __init__(
        self,
        connection: Connection[DictRow],
    ) -> None:
        if connection.autocommit:
            raise ValueError(
                "Corporate repository requires a transaction."
            )

        self._connection = connection

    @staticmethod
    def _map_context(
        record: DictRow,
    ) -> CorporatePatentContext:
        data = dict(record)
        data.pop("created_at", None)

        return CorporatePatentContext.model_validate(
            data,
            strict=False,
        )

    @staticmethod
    def _map_definition(
        record: DictRow,
    ) -> CorporateDefinition:
        data = dict(record)
        data.pop("created_at", None)

        return CorporateDefinition.model_validate(
            data,
            strict=False,
        )

    @staticmethod
    def _map_term(
        record: DictRow,
    ) -> CorporateContextTerm:
        data = dict(record)
        data.pop("created_at", None)

        data["source_row_ids"] = tuple(
            data["source_row_ids"]
        )

        return CorporateContextTerm.model_validate(
            data,
            strict=False,
        )

    @staticmethod
    def _assert_same_content(
        expected,
        actual,
    ) -> None:
        if (
            expected.model_dump(exclude={"id"})
            != actual.model_dump(exclude={"id"})
        ):
            raise SourceDataIntegrityError(
                "Corporate content changed without "
                "a processing version update."
            )

    def create_context(
        self,
        context: CorporatePatentContext,
    ) -> tuple[CorporatePatentContext, bool]:
        if context.id is not None:
            raise SourceDataIntegrityError(
                "Cannot create an already persisted context."
            )

        if (
            context.context_version != CONTEXT_VERSION
            or context.normalization_version
            != NORMALIZATION_VERSION
            or context.quality_rule_version != RULE_VERSION
        ):
            raise SourceDataIntegrityError(
                "Unsupported context processing version."
            )

        if (
            normalize_source_file_name(
                context.source_file_name
            )
            != context.source_file_name
        ):
            raise SourceDataIntegrityError(
                "Invalid normalized source file name."
            )

        if (
            normalize_search_key(context.patent_title)
            != context.patent_title_key
        ):
            raise SourceDataIntegrityError(
                "Invalid patent title key."
            )

        with self._connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT dataset_type
                FROM public.source_imports
                WHERE id = %s
                """,
                (context.source_import_id,),
            )

            source = cursor.fetchone()

            if (
                source is None
                or source["dataset_type"] != "primary"
            ):
                raise SourceDataIntegrityError(
                    "Corporate context requires "
                    "an existing primary import."
                )

            cursor.execute(
                """
                SELECT 1
                FROM public.normalized_source_rows n
                JOIN public.source_rows r
                    ON r.id = n.source_row_id
                WHERE r.import_id = %s
                    AND n.source_file_name = %s
                    AND n.normalization_version = %s
                    AND n.quality_rule_version = %s
                    AND n.dataset_type = 'primary'
                    AND n.status = 'eligible'
                LIMIT 1
                """,
                (
                    context.source_import_id,
                    context.source_file_name,
                    context.normalization_version,
                    context.quality_rule_version,
                ),
            )

            if cursor.fetchone() is None:
                raise SourceDataIntegrityError(
                    "Context has no eligible source rows."
                )

            cursor.execute(
                """
                INSERT INTO corporate.patent_contexts (
                    source_import_id,
                    source_file_name,
                    patent_title,
                    patent_title_key,
                    normalization_version,
                    quality_rule_version,
                    context_version,
                    context_hash
                )
                VALUES (
                    %s, %s, %s, %s,
                    %s, %s, %s, %s
                )
                ON CONFLICT ON CONSTRAINT
                    corporate_context_identity_key
                DO NOTHING
                RETURNING *
                """,
                (
                    context.source_import_id,
                    context.source_file_name,
                    context.patent_title,
                    context.patent_title_key,
                    context.normalization_version,
                    context.quality_rule_version,
                    context.context_version,
                    context.context_hash,
                ),
            )

            record = cursor.fetchone()

            if record is not None:
                return self._map_context(record), True

            cursor.execute(
                """
                SELECT *
                FROM corporate.patent_contexts
                WHERE source_import_id = %s
                    AND source_file_name = %s
                    AND normalization_version = %s
                    AND quality_rule_version = %s
                    AND context_version = %s
                """,
                (
                    context.source_import_id,
                    context.source_file_name,
                    context.normalization_version,
                    context.quality_rule_version,
                    context.context_version,
                ),
            )

            record = cursor.fetchone()

            if record is None:
                raise SourceDataIntegrityError(
                    "Existing context could not be loaded."
                )

            existing = self._map_context(record)

            self._assert_same_content(
                context,
                existing,
            )

            return existing, False

    def get_context(
        self,
        context_id: int,
    ) -> CorporatePatentContext | None:
        with self._connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT *
                FROM corporate.patent_contexts
                WHERE id = %s
                """,
                (context_id,),
            )

            record = cursor.fetchone()

        if record is None:
            return None

        return self._map_context(record)

    def list_contexts(
        self,
        source_import_id: int,
        *,
        normalization_version: str = "1",
        quality_rule_version: str = "1",
        context_version: str = "1",
    ) -> tuple[CorporatePatentContext, ...]:
        with self._connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT *
                FROM corporate.patent_contexts
                WHERE source_import_id = %s
                    AND normalization_version = %s
                    AND quality_rule_version = %s
                    AND context_version = %s
                ORDER BY source_file_name, id
                """,
                (
                    source_import_id,
                    normalization_version,
                    quality_rule_version,
                    context_version,
                ),
            )

            return tuple(
                self._map_context(record)
                for record in cursor.fetchall()
            )

    def _require_context(
        self,
        context_id: int,
    ) -> CorporatePatentContext:
        context = self.get_context(context_id)

        if context is None:
            raise SourceDataIntegrityError(
                "Corporate context does not exist."
            )

        return context

    def _validate_definitions(
        self,
        context: CorporatePatentContext,
        definitions: tuple[CorporateDefinition, ...],
    ) -> None:
        normalized_ids = set()

        for definition in definitions:
            if definition.id is not None:
                raise SourceDataIntegrityError(
                    "Cannot insert a persisted definition."
                )

            if definition.context_id != context.id:
                raise SourceDataIntegrityError(
                    "Definition belongs to another context."
                )

            if (
                definition.normalization_version
                != context.normalization_version
                or definition.quality_rule_version
                != context.quality_rule_version
                or definition.context_version
                != context.context_version
            ):
                raise SourceDataIntegrityError(
                    "Definition processing version mismatch."
                )

            normalized_id = (
                definition.normalized_source_row_id
            )

            if normalized_id in normalized_ids:
                raise SourceDataIntegrityError(
                    "Duplicate definition input identity."
                )

            normalized_ids.add(normalized_id)

        if not normalized_ids:
            return

        with self._connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    n.*,
                    r.import_id AS source_import_id
                FROM public.normalized_source_rows n
                JOIN public.source_rows r
                    ON r.id = n.source_row_id
                WHERE n.id = ANY(%s::bigint[])
                """,
                (sorted(normalized_ids),),
            )

            sources = {
                record["id"]: record
                for record in cursor.fetchall()
            }

        if set(sources) != normalized_ids:
            raise SourceDataIntegrityError(
                "Unknown normalized definition source."
            )

        copied_fields = (
            "source_row_id",
            "reference",
            "element_name",
            "element_name_key",
            "definition",
            "position_text",
            "content_hash",
            "normalization_version",
            "quality_rule_version",
            "duplicate_of_source_row_id",
        )

        for definition in definitions:
            source = sources[
                definition.normalized_source_row_id
            ]

            if (
                source["source_import_id"]
                != context.source_import_id
                or source["source_file_name"]
                != context.source_file_name
                or source["dataset_type"] != "primary"
                or source["status"] != "eligible"
            ):
                raise SourceDataIntegrityError(
                    "Definition source is not eligible "
                    "for this corporate context."
                )

            if (
                source["patent_title_key"] is not None
                and source["patent_title_key"]
                != context.patent_title_key
            ):
                raise SourceDataIntegrityError(
                    "Definition patent title mismatch."
                )

            for field in copied_fields:
                if (
                    getattr(definition, field)
                    != source[field]
                ):
                    raise SourceDataIntegrityError(
                        f"Definition source mismatch: {field}"
                    )

    def insert_definitions(
        self,
        context_id: int,
        definitions: tuple[CorporateDefinition, ...],
    ) -> int:
        context = self._require_context(context_id)

        self._validate_definitions(
            context,
            definitions,
        )

        inserted_count = 0

        with self._connection.cursor() as cursor:
            for definition in definitions:
                cursor.execute(
                    """
                    INSERT INTO corporate.definitions (
                        context_id,
                        source_row_id,
                        normalized_source_row_id,
                        reference,
                        element_name,
                        element_name_key,
                        definition,
                        position_text,
                        content_hash,
                        normalization_version,
                        quality_rule_version,
                        context_version,
                        duplicate_of_source_row_id
                    )
                    VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s, %s
                    )
                    ON CONFLICT ON CONSTRAINT
                        corporate_definition_identity_key
                    DO NOTHING
                    RETURNING id
                    """,
                    (
                        definition.context_id,
                        definition.source_row_id,
                        definition.normalized_source_row_id,
                        definition.reference,
                        definition.element_name,
                        definition.element_name_key,
                        definition.definition,
                        definition.position_text,
                        definition.content_hash,
                        definition.normalization_version,
                        definition.quality_rule_version,
                        definition.context_version,
                        definition.duplicate_of_source_row_id,
                    ),
                )

                if cursor.fetchone() is not None:
                    inserted_count += 1
                    continue

                cursor.execute(
                    """
                    SELECT *
                    FROM corporate.definitions
                    WHERE normalized_source_row_id = %s
                        AND context_version = %s
                    """,
                    (
                        definition.normalized_source_row_id,
                        definition.context_version,
                    ),
                )

                record = cursor.fetchone()

                if record is None:
                    raise SourceDataIntegrityError(
                        "Existing definition could not be loaded."
                    )

                self._assert_same_content(
                    definition,
                    self._map_definition(record),
                )

        return inserted_count

    def list_definitions(
        self,
        context_id: int,
    ) -> tuple[CorporateDefinition, ...]:
        with self._connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT *
                FROM corporate.definitions
                WHERE context_id = %s
                ORDER BY source_row_id, id
                """,
                (context_id,),
            )

            return tuple(
                self._map_definition(record)
                for record in cursor.fetchall()
            )

    def _validate_context_terms(
        self,
        context: CorporatePatentContext,
        terms: tuple[CorporateContextTerm, ...],
    ) -> None:
        identities = set()
        required_source_ids = set()

        for term in terms:
            if term.id is not None:
                raise SourceDataIntegrityError(
                    "Cannot insert a persisted context term."
                )

            if term.context_id != context.id:
                raise SourceDataIntegrityError(
                    "Term belongs to another context."
                )

            if (
                normalize_text(term.term) != term.term
                or normalize_search_key(term.term)
                != term.term_key
            ):
                raise SourceDataIntegrityError(
                    "Invalid normalized context term."
                )

            identity = (
                term.term_key,
                term.source_kind,
            )

            if identity in identities:
                raise SourceDataIntegrityError(
                    "Duplicate context term input identity."
                )

            identities.add(identity)

            required_source_ids.update(
                term.source_row_ids
            )

        if not required_source_ids:
            return

        with self._connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    n.source_row_id,
                    n.element_name_key,
                    n.context_elements_text
                FROM public.normalized_source_rows n
                JOIN public.source_rows r
                    ON r.id = n.source_row_id
                WHERE n.source_row_id = ANY(%s::bigint[])
                    AND r.import_id = %s
                    AND n.source_file_name = %s
                    AND n.normalization_version = %s
                    AND n.quality_rule_version = %s
                    AND n.dataset_type = 'primary'
                    AND n.status = 'eligible'
                """,
                (
                    sorted(required_source_ids),
                    context.source_import_id,
                    context.source_file_name,
                    context.normalization_version,
                    context.quality_rule_version,
                ),
            )

            sources = {
                record["source_row_id"]: record
                for record in cursor.fetchall()
            }

        if set(sources) != required_source_ids:
            raise SourceDataIntegrityError(
                "Invalid context term source membership."
            )

        context_keys = {
            source_id: {
                normalize_search_key(value)
                for value in (
                    source["context_elements_text"] or ""
                ).split(",")
            }
            for source_id, source in sources.items()
        }

        for term in terms:
            for source_id in term.source_row_ids:
                source = sources[source_id]

                if (
                    term.source_kind
                    == ContextTermSourceKind.ELEMENT_NAME
                ):
                    supported = (
                        source["element_name_key"]
                        == term.term_key
                    )
                else:
                    supported = (
                        term.term_key
                        in context_keys[source_id]
                    )

                if not supported:
                    raise SourceDataIntegrityError(
                        "Context term is not supported "
                        "by its declared source."
                    )

    def insert_context_terms(
        self,
        context_id: int,
        terms: tuple[CorporateContextTerm, ...],
    ) -> int:
        context = self._require_context(context_id)

        self._validate_context_terms(
            context,
            terms,
        )

        inserted_count = 0

        with self._connection.cursor() as cursor:
            for term in terms:
                cursor.execute(
                    """
                    INSERT INTO corporate.context_terms (
                        context_id,
                        term,
                        term_key,
                        source_kind,
                        source_row_ids
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT ON CONSTRAINT
                        corporate_term_identity_key
                    DO NOTHING
                    RETURNING id
                    """,
                    (
                        term.context_id,
                        term.term,
                        term.term_key,
                        term.source_kind.value,
                        list(term.source_row_ids),
                    ),
                )

                if cursor.fetchone() is not None:
                    inserted_count += 1
                    continue

                cursor.execute(
                    """
                    SELECT *
                    FROM corporate.context_terms
                    WHERE context_id = %s
                        AND term_key = %s
                        AND source_kind = %s
                    """,
                    (
                        term.context_id,
                        term.term_key,
                        term.source_kind.value,
                    ),
                )

                record = cursor.fetchone()

                if record is None:
                    raise SourceDataIntegrityError(
                        "Existing context term could not be loaded."
                    )

                self._assert_same_content(
                    term,
                    self._map_term(record),
                )

        return inserted_count

    def list_context_terms(
        self,
        context_id: int,
    ) -> tuple[CorporateContextTerm, ...]:
        with self._connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT *
                FROM corporate.context_terms
                WHERE context_id = %s
                ORDER BY term_key, source_kind, id
                """,
                (context_id,),
            )

            return tuple(
                self._map_term(record)
                for record in cursor.fetchall()
            )

    @staticmethod
    def _map_search_representation(
        row: dict,
    ) -> SearchRepresentation:
        data = dict(row)

        data.pop("created_at", None)

        return SearchRepresentation.model_validate(
            data,
            strict=False,
        )

    def _validate_search_representations(
        self,
        context_id: int,
        representations: tuple[SearchRepresentation, ...],
    ) -> None:
        context = self._require_context(context_id)

        if not representations:
            return

        definitions = self.list_definitions(context_id)
        terms = self.list_context_terms(context_id)

        expected_result = SearchRepresentationBuilder().build(
            context=context,
            definitions=definitions,
            terms=terms,
        )

        expected_by_identity = {
            item.identity: item
            for item in expected_result.representations
        }

        seen_identities = set()

        for representation in representations:
            if representation.id is not None:
                raise SourceDataIntegrityError(
                    "Search representation is already persisted."
                )

            if (
                representation.representation_version
                != REPRESENTATION_VERSION
            ):
                raise SourceDataIntegrityError(
                    "Unsupported representation version."
                )

            identity = representation.identity

            if identity in seen_identities:
                raise SourceDataIntegrityError(
                    "Duplicate representation identity in input."
                )

            seen_identities.add(identity)

            expected = expected_by_identity.get(identity)

            if expected is None:
                raise SourceDataIntegrityError(
                    "Representation has no eligible definition "
                    "in the requested context."
                )

            calculated_hash = calculate_representation_hash(
                representation_type=(
                    representation.representation_type
                ),
                representation_version=(
                    representation.representation_version
                ),
                search_text=representation.search_text,
            )

            if (
                calculated_hash
                != representation.representation_hash
            ):
                raise SourceDataIntegrityError(
                    "Search representation hash mismatch."
                )

            if (
                representation.model_dump(exclude={"id"})
                != expected.model_dump(exclude={"id"})
            ):
                raise SourceDataIntegrityError(
                    "Search representation does not match "
                    "its corporate source."
                )

    def insert_search_representations(
        self,
        context_id: int,
        representations: tuple[SearchRepresentation, ...],
    ) -> int:
        self._validate_search_representations(
            context_id,
            representations,
        )

        inserted_count = 0

        for representation in sorted(
            representations,
            key=lambda item: (
                item.definition_id,
                item.representation_type.value,
                item.representation_version,
            ),
        ):
            parameters = (
                representation.definition_id,
                representation.representation_type.value,
                representation.representation_version,
                representation.search_text,
                representation.representation_hash,
            )

            row = self._connection.execute(
                """
                INSERT INTO corporate.search_representations (
                    definition_id,
                    representation_type,
                    representation_version,
                    search_text,
                    representation_hash
                )
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT ON CONSTRAINT
                    search_representation_identity_key
                DO NOTHING
                RETURNING id
                """,
                parameters,
            ).fetchone()

            if row is not None:
                inserted_count += 1
                continue

            existing_row = self._connection.execute(
                """
                SELECT
                    id,
                    definition_id,
                    representation_type,
                    representation_version,
                    search_text,
                    representation_hash
                FROM corporate.search_representations
                WHERE definition_id = %s
                    AND representation_type = %s
                    AND representation_version = %s
                """,
                parameters[:3],
            ).fetchone()

            if existing_row is None:
                raise SourceDataIntegrityError(
                    "Conflicting search representation "
                    "could not be retrieved."
                )

            existing = self._map_search_representation(
                existing_row
            )

            self._assert_same_content(
                existing,
                representation,
            )

        return inserted_count

    def get_search_representation(
        self,
        representation_id: int,
    ) -> SearchRepresentation | None:
        if representation_id <= 0:
            raise ValueError(
                "Representation ID must be positive."
            )

        row = self._connection.execute(
            """
            SELECT
                id,
                definition_id,
                representation_type,
                representation_version,
                search_text,
                representation_hash
            FROM corporate.search_representations
            WHERE id = %s
            """,
            (representation_id,),
        ).fetchone()

        if row is None:
            return None

        return self._map_search_representation(row)

    @staticmethod
    def _search_representation_filters(
        source_import_id: int,
        *,
        representation_type: SearchRepresentationType | None,
        representation_version: str,
        normalization_version: str,
        quality_rule_version: str,
        context_version: str,
    ) -> tuple[str, tuple]:
        if source_import_id <= 0:
            raise ValueError(
                "Source import ID must be positive."
            )

        versions = (
            representation_version,
            normalization_version,
            quality_rule_version,
            context_version,
        )

        if any(
            not version or version != version.strip()
            for version in versions
        ):
            raise ValueError(
                "Invalid processing version."
            )

        query = """
            FROM corporate.search_representations sr
            JOIN corporate.definitions d
                ON d.id = sr.definition_id
            JOIN corporate.patent_contexts c
                ON c.id = d.context_id
            WHERE c.source_import_id = %s
                AND sr.representation_version = %s
                AND c.normalization_version = %s
                AND c.quality_rule_version = %s
                AND c.context_version = %s
        """

        parameters = (
            source_import_id,
            representation_version,
            normalization_version,
            quality_rule_version,
            context_version,
        )

        if representation_type is not None:
            if not isinstance(
                representation_type,
                SearchRepresentationType,
            ):
                raise ValueError(
                    "Invalid representation type."
                )

            query += """
                AND sr.representation_type = %s
            """

            parameters += (
                representation_type.value,
            )

        return query, parameters

    def list_search_representations(
        self,
        source_import_id: int,
        *,
        representation_type: SearchRepresentationType | None = None,
        representation_version: str = "1",
        normalization_version: str = "1",
        quality_rule_version: str = "1",
        context_version: str = "1",
        after_id: int = 0,
        limit: int = 1000,
    ) -> tuple[SearchRepresentation, ...]:
        if after_id < 0:
            raise ValueError(
                "Pagination cursor cannot be negative."
            )

        if not 1 <= limit <= 10000:
            raise ValueError(
                "Pagination limit must be between 1 and 10000."
            )

        filters, parameters = (
            self._search_representation_filters(
                source_import_id,
                representation_type=representation_type,
                representation_version=representation_version,
                normalization_version=normalization_version,
                quality_rule_version=quality_rule_version,
                context_version=context_version,
            )
        )

        query = (
            "SELECT sr.id, sr.definition_id, "
            "sr.representation_type, sr.representation_version, "
            "sr.search_text, sr.representation_hash "
            + filters
            + """
                AND sr.id > %s
                ORDER BY sr.id
                LIMIT %s
            """
        )

        rows = self._connection.execute(
            query,
            (*parameters, after_id, limit),
        ).fetchall()

        return tuple(
            self._map_search_representation(row)
            for row in rows
        )

    def count_search_representations(
        self,
        source_import_id: int,
        *,
        representation_type: SearchRepresentationType | None = None,
        representation_version: str = "1",
        normalization_version: str = "1",
        quality_rule_version: str = "1",
        context_version: str = "1",
    ) -> int:
        filters, parameters = (
            self._search_representation_filters(
                source_import_id,
                representation_type=representation_type,
                representation_version=representation_version,
                normalization_version=normalization_version,
                quality_rule_version=quality_rule_version,
                context_version=context_version,
            )
        )

        row = self._connection.execute(
            "SELECT COUNT(*) AS total " + filters,
            parameters,
        ).fetchone()

        if row is None:
            raise SourceDataIntegrityError(
                "Search representation count query failed."
            )

        return int(row["total"])
