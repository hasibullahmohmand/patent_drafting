"""Integration tests for persistent embedding storage."""

import hashlib
from uuid import uuid4

import pytest
from psycopg import errors
from psycopg.types.json import Jsonb

from packages.rag.representations import SearchRepresentationService


@pytest.fixture
def embedding_connection(
    representation_environment,
    database_connection,
):
    factory, import_id = representation_environment

    SearchRepresentationService(factory).build_import(
        import_id,
        persist=True,
    )

    return database_connection


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def insert_model(connection, **overrides):
    data = {
        "model_id": "test-embedding",
        "model_revision": "test-revision",
        "config_fingerprint": digest(uuid4().hex),
        "artifact_fingerprint": digest("test-artifact"),
        "dimension": 3,
        "normalized": True,
    }

    data.update(overrides)

    configuration = data.pop(
        "configuration",
        {
            "model_id": data["model_id"],
            "revision": data["model_revision"],
            "dimension": data["dimension"],
            "normalized": data["normalized"],
        },
    )

    data["configuration"] = Jsonb(configuration)

    row = connection.execute(
        """
        INSERT INTO corporate.embedding_models (
            model_id,
            model_revision,
            config_fingerprint,
            artifact_fingerprint,
            dimension,
            normalized,
            configuration
        )
        VALUES (
            %(model_id)s,
            %(model_revision)s,
            %(config_fingerprint)s,
            %(artifact_fingerprint)s,
            %(dimension)s,
            %(normalized)s,
            %(configuration)s
        )
        RETURNING id
        """,
        data,
    ).fetchone()

    return row["id"]


def insert_embedding(connection, model_id, **overrides):
    data = {
        "embedding_model_id": model_id,
        "dimension": 3,
        "normalized": True,
        "purpose": "document",
        "input_sha256": digest("test input"),
        "embedding": "[1,0,0]",
    }

    data.update(overrides)

    row = connection.execute(
        """
        INSERT INTO corporate.embedding_records (
            embedding_model_id,
            dimension,
            normalized,
            purpose,
            input_sha256,
            embedding
        )
        VALUES (
            %(embedding_model_id)s,
            %(dimension)s,
            %(normalized)s,
            %(purpose)s,
            %(input_sha256)s,
            %(embedding)s::public.vector
        )
        RETURNING id
        """,
        data,
    ).fetchone()

    return row["id"]


def test_valid_model(embedding_connection):
    model_id = insert_model(embedding_connection)
    assert model_id > 0


def test_duplicate_model_identity(embedding_connection):
    connection = embedding_connection
    fingerprint = digest("same-config")

    insert_model(
        connection,
        config_fingerprint=fingerprint,
    )

    with pytest.raises(errors.UniqueViolation) as exc:
        insert_model(
            connection,
            config_fingerprint=fingerprint,
        )

    assert (
        exc.value.diag.constraint_name
        == "embedding_model_identity_key"
    )


@pytest.mark.parametrize(
    ("overrides", "constraint"),
    [
        (
            {"config_fingerprint": "invalid"},
            "embedding_model_config_hash_check",
        ),
        (
            {"artifact_fingerprint": "invalid"},
            "embedding_model_artifact_hash_check",
        ),
        (
            {"dimension": 0},
            "embedding_model_dimension_check",
        ),
        (
            {"dimension": 16001},
            "embedding_model_dimension_check",
        ),
        (
            {"configuration": {"dimension": 999}},
            "embedding_model_configuration_check",
        ),
    ],
)
def test_invalid_model(
    embedding_connection,
    overrides,
    constraint,
):
    with pytest.raises(errors.CheckViolation) as exc:
        insert_model(
            embedding_connection,
            **overrides,
        )

    assert exc.value.diag.constraint_name == constraint


def test_valid_embedding(embedding_connection):
    connection = embedding_connection
    model_id = insert_model(connection)

    embedding_id = insert_embedding(
        connection,
        model_id,
    )

    assert embedding_id > 0


@pytest.mark.parametrize(
    ("overrides", "constraint"),
    [
        (
            {"embedding": "[1,0]"},
            "embedding_record_dimension_check",
        ),
        (
            {"embedding": "[0,0,0]"},
            "embedding_record_norm_check",
        ),
        (
            {"embedding": "[3,4,0]"},
            "embedding_record_normalization_check",
        ),
        (
            {"purpose": "invalid"},
            "embedding_record_purpose_check",
        ),
        (
            {"input_sha256": "invalid"},
            "embedding_record_input_hash_check",
        ),
    ],
)
def test_invalid_embedding(
    embedding_connection,
    overrides,
    constraint,
):
    connection = embedding_connection
    model_id = insert_model(connection)

    with pytest.raises(errors.CheckViolation) as exc:
        insert_embedding(
            connection,
            model_id,
            **overrides,
        )

    assert exc.value.diag.constraint_name == constraint


def test_unknown_model_rejected(embedding_connection):
    with pytest.raises(errors.ForeignKeyViolation) as exc:
        insert_embedding(
            embedding_connection,
            999999,
        )

    assert (
        exc.value.diag.constraint_name
        == "embedding_record_model_fk"
    )


def test_model_dimension_mismatch(embedding_connection):
    connection = embedding_connection
    model_id = insert_model(connection)

    with pytest.raises(errors.ForeignKeyViolation) as exc:
        insert_embedding(
            connection,
            model_id,
            dimension=2,
            embedding="[1,0]",
        )

    assert (
        exc.value.diag.constraint_name
        == "embedding_record_model_fk"
    )


def test_model_normalization_mismatch(embedding_connection):
    connection = embedding_connection
    model_id = insert_model(connection)

    with pytest.raises(errors.ForeignKeyViolation) as exc:
        insert_embedding(
            connection,
            model_id,
            normalized=False,
        )

    assert (
        exc.value.diag.constraint_name
        == "embedding_record_model_fk"
    )


def test_duplicate_embedding_identity(embedding_connection):
    connection = embedding_connection
    model_id = insert_model(connection)

    insert_embedding(connection, model_id)

    with pytest.raises(errors.UniqueViolation) as exc:
        insert_embedding(connection, model_id)

    assert (
        exc.value.diag.constraint_name
        == "embedding_record_identity_key"
    )


def test_different_models_are_separate(embedding_connection):
    connection = embedding_connection

    first_model = insert_model(connection)
    second_model = insert_model(connection)

    first = insert_embedding(connection, first_model)
    second = insert_embedding(connection, second_model)

    assert first != second


def test_document_query_separation(embedding_connection):
    connection = embedding_connection
    model_id = insert_model(connection)

    document = insert_embedding(
        connection,
        model_id,
        purpose="document",
    )

    query = insert_embedding(
        connection,
        model_id,
        purpose="query",
    )

    assert document != query


def test_non_normalized_model_accepts_non_unit_vector(
    embedding_connection,
):
    connection = embedding_connection

    model_id = insert_model(
        connection,
        normalized=False,
    )

    embedding_id = insert_embedding(
        connection,
        model_id,
        normalized=False,
        embedding="[3,4,0]",
    )

    assert embedding_id > 0


def get_representation(connection):
    row = connection.execute(
        """
        SELECT id, search_text, input_sha256
        FROM corporate.search_representations
        ORDER BY id
        LIMIT 1
        """
    ).fetchone()

    assert row is not None

    return row


def insert_binding(
    connection,
    representation_id,
    model_id,
    embedding_id,
    input_sha256,
    purpose="document",
):
    connection.execute(
        """
        INSERT INTO corporate.representation_embeddings (
            search_representation_id,
            embedding_model_id,
            embedding_record_id,
            input_sha256,
            purpose
        )
        VALUES (%s, %s, %s, %s, %s)
        """,
        (
            representation_id,
            model_id,
            embedding_id,
            input_sha256,
            purpose,
        ),
    )


def create_valid_binding(connection):
    representation = get_representation(connection)

    model_id = insert_model(connection)

    embedding_id = insert_embedding(
        connection,
        model_id,
        input_sha256=representation["input_sha256"],
    )

    insert_binding(
        connection,
        representation["id"],
        model_id,
        embedding_id,
        representation["input_sha256"],
    )

    return representation, model_id, embedding_id


def test_valid_representation_binding(embedding_connection):
    connection = embedding_connection

    representation, model_id, embedding_id = (
        create_valid_binding(connection)
    )

    row = connection.execute(
        """
        SELECT embedding_record_id, input_sha256, purpose
        FROM corporate.representation_embeddings
        WHERE search_representation_id = %s
            AND embedding_model_id = %s
        """,
        (representation["id"], model_id),
    ).fetchone()

    assert row["embedding_record_id"] == embedding_id
    assert row["input_sha256"] == representation["input_sha256"]
    assert row["purpose"] == "document"


def test_wrong_source_hash_rejected(embedding_connection):
    connection = embedding_connection
    representation = get_representation(connection)

    model_id = insert_model(connection)
    wrong_hash = digest("unrelated source text")

    embedding_id = insert_embedding(
        connection,
        model_id,
        input_sha256=wrong_hash,
    )

    with pytest.raises(errors.ForeignKeyViolation) as exc:
        insert_binding(
            connection,
            representation["id"],
            model_id,
            embedding_id,
            wrong_hash,
        )

    assert (
        exc.value.diag.constraint_name
        == "representation_embedding_source_fk"
    )


def test_wrong_embedding_hash_rejected(embedding_connection):
    connection = embedding_connection
    representation = get_representation(connection)

    model_id = insert_model(connection)

    embedding_id = insert_embedding(
        connection,
        model_id,
        input_sha256=digest("different embedding input"),
    )

    with pytest.raises(errors.ForeignKeyViolation) as exc:
        insert_binding(
            connection,
            representation["id"],
            model_id,
            embedding_id,
            representation["input_sha256"],
        )

    assert (
        exc.value.diag.constraint_name
        == "representation_embedding_record_fk"
    )


def test_wrong_embedding_model_rejected(embedding_connection):
    connection = embedding_connection
    representation = get_representation(connection)

    first_model = insert_model(connection)
    second_model = insert_model(connection)

    embedding_id = insert_embedding(
        connection,
        first_model,
        input_sha256=representation["input_sha256"],
    )

    with pytest.raises(errors.ForeignKeyViolation) as exc:
        insert_binding(
            connection,
            representation["id"],
            second_model,
            embedding_id,
            representation["input_sha256"],
        )

    assert (
        exc.value.diag.constraint_name
        == "representation_embedding_record_fk"
    )


def test_query_binding_rejected(embedding_connection):
    connection = embedding_connection
    representation = get_representation(connection)

    model_id = insert_model(connection)

    embedding_id = insert_embedding(
        connection,
        model_id,
        purpose="query",
        input_sha256=representation["input_sha256"],
    )

    with pytest.raises(errors.CheckViolation) as exc:
        insert_binding(
            connection,
            representation["id"],
            model_id,
            embedding_id,
            representation["input_sha256"],
            purpose="query",
        )

    assert (
        exc.value.diag.constraint_name
        == "representation_embedding_purpose_check"
    )


def test_query_disguised_as_document_rejected(
    embedding_connection,
):
    connection = embedding_connection
    representation = get_representation(connection)

    model_id = insert_model(connection)

    embedding_id = insert_embedding(
        connection,
        model_id,
        purpose="query",
        input_sha256=representation["input_sha256"],
    )

    with pytest.raises(errors.ForeignKeyViolation) as exc:
        insert_binding(
            connection,
            representation["id"],
            model_id,
            embedding_id,
            representation["input_sha256"],
            purpose="document",
        )

    assert (
        exc.value.diag.constraint_name
        == "representation_embedding_record_fk"
    )


def test_duplicate_binding_rejected(embedding_connection):
    connection = embedding_connection

    representation, model_id, embedding_id = (
        create_valid_binding(connection)
    )

    with pytest.raises(errors.UniqueViolation) as exc:
        insert_binding(
            connection,
            representation["id"],
            model_id,
            embedding_id,
            representation["input_sha256"],
        )

    assert (
        exc.value.diag.constraint_name
        == "representation_embedding_pk"
    )


def test_bound_embedding_delete_rejected(embedding_connection):
    connection = embedding_connection

    _, _, embedding_id = create_valid_binding(connection)

    with pytest.raises(errors.ForeignKeyViolation) as exc:
        connection.execute(
            """
            DELETE FROM corporate.embedding_records
            WHERE id = %s
            """,
            (embedding_id,),
        )

    assert (
        exc.value.diag.constraint_name
        == "representation_embedding_record_fk"
    )


def test_referenced_model_delete_rejected(embedding_connection):
    connection = embedding_connection

    _, model_id, _ = create_valid_binding(connection)

    with pytest.raises(errors.ForeignKeyViolation) as exc:
        connection.execute(
            """
            DELETE FROM corporate.embedding_models
            WHERE id = %s
            """,
            (model_id,),
        )

    assert (
        exc.value.diag.constraint_name
        == "embedding_record_model_fk"
    )


def test_bound_source_delete_rejected(embedding_connection):
    connection = embedding_connection

    representation, _, _ = create_valid_binding(connection)

    with pytest.raises(errors.ForeignKeyViolation) as exc:
        connection.execute(
            """
            DELETE FROM corporate.search_representations
            WHERE id = %s
            """,
            (representation["id"],),
        )

    assert (
        exc.value.diag.constraint_name
        == "representation_embedding_source_fk"
    )


def test_bound_source_text_change_rejected(
    embedding_connection,
):
    connection = embedding_connection

    representation, _, _ = create_valid_binding(connection)

    with pytest.raises(errors.ForeignKeyViolation) as exc:
        connection.execute(
            """
            UPDATE corporate.search_representations
            SET search_text = search_text || ' changed'
            WHERE id = %s
            """,
            (representation["id"],),
        )

    assert (
        exc.value.diag.constraint_name
        == "representation_embedding_source_fk"
    )


def test_source_hash_matches_python(embedding_connection):
    connection = embedding_connection

    rows = connection.execute(
        """
        SELECT search_text, input_sha256
        FROM corporate.search_representations
        """
    ).fetchall()

    assert rows

    for row in rows:
        assert row["input_sha256"] == digest(row["search_text"])


def test_source_hash_recomputed_on_update(
    embedding_connection,
):
    connection = embedding_connection
    representation = get_representation(connection)

    new_text = "Updated greenhouse sensor description"

    row = connection.execute(
        """
        UPDATE corporate.search_representations
        SET search_text = %s
        WHERE id = %s
        RETURNING input_sha256
        """,
        (new_text, representation["id"]),
    ).fetchone()

    assert row["input_sha256"] == digest(new_text)
    assert row["input_sha256"] != representation["input_sha256"]


def test_source_hash_cannot_be_overridden(
    embedding_connection,
):
    connection = embedding_connection
    representation = get_representation(connection)

    row = connection.execute(
        """
        UPDATE corporate.search_representations
        SET input_sha256 = %s
        WHERE id = %s
        RETURNING input_sha256
        """,
        (
            digest("incorrect hash"),
            representation["id"],
        ),
    ).fetchone()

    assert row["input_sha256"] == digest(
        representation["search_text"]
    )


def test_same_source_can_use_different_models(
    embedding_connection,
):
    connection = embedding_connection

    representation, first_model, _ = (
        create_valid_binding(connection)
    )

    second_model = insert_model(connection)

    second_embedding = insert_embedding(
        connection,
        second_model,
        input_sha256=representation["input_sha256"],
    )

    insert_binding(
        connection,
        representation["id"],
        second_model,
        second_embedding,
        representation["input_sha256"],
    )

    row = connection.execute(
        """
        SELECT COUNT(*) AS total
        FROM corporate.representation_embeddings
        WHERE search_representation_id = %s
        """,
        (representation["id"],),
    ).fetchone()

    assert first_model != second_model
    assert row["total"] == 2


def test_embedding_shared_by_matching_sources(
    embedding_connection,
):
    connection = embedding_connection

    representation, model_id, embedding_id = (
        create_valid_binding(connection)
    )

    second = connection.execute(
        """
        INSERT INTO corporate.search_representations (
            definition_id,
            representation_type,
            representation_version,
            search_text,
            representation_hash
        )
        SELECT
            definition_id,
            representation_type,
            'test-shared-' || id::text,
            search_text,
            %s
        FROM corporate.search_representations
        WHERE id = %s
        RETURNING id, input_sha256
        """,
        (
            digest("synthetic representation identity"),
            representation["id"],
        ),
    ).fetchone()

    assert second["id"] != representation["id"]
    assert second["input_sha256"] == representation["input_sha256"]

    insert_binding(
        connection,
        second["id"],
        model_id,
        embedding_id,
        second["input_sha256"],
    )

    row = connection.execute(
        """
        SELECT COUNT(*) AS total
        FROM corporate.representation_embeddings
        WHERE embedding_record_id = %s
        """,
        (embedding_id,),
    ).fetchone()

    assert row["total"] == 2


@pytest.mark.parametrize(
    "assignment",
    [
        "model_id = 'modified-model'",
        "model_revision = 'modified-revision'",
        "config_fingerprint = repeat('a', 64)",
        "artifact_fingerprint = repeat('b', 64)",
        "configuration = configuration || jsonb_build_object('extra', true)",
        "created_at = created_at + interval '1 second'",
        "model_id = model_id",
    ],
)
def test_embedding_model_update_rejected(
    embedding_connection,
    assignment,
):
    connection = embedding_connection
    model_id = insert_model(connection)

    with pytest.raises(
        errors.ObjectNotInPrerequisiteState
    ) as exc:
        connection.execute(
            f"""
            UPDATE corporate.embedding_models
            SET {assignment}
            WHERE id = %s
            """,
            (model_id,),
        )

    assert (
        "Updates are not allowed on corporate.embedding_models"
        in str(exc.value)
    )


@pytest.mark.parametrize(
    "assignment",
    [
        "embedding = '[0,1,0]'::public.vector",
        "input_sha256 = repeat('a', 64)",
        "purpose = 'query'",
        "created_at = created_at + interval '1 second'",
        "embedding = embedding",
    ],
)
def test_embedding_record_update_rejected(
    embedding_connection,
    assignment,
):
    connection = embedding_connection

    model_id = insert_model(connection)
    embedding_id = insert_embedding(connection, model_id)

    with pytest.raises(
        errors.ObjectNotInPrerequisiteState
    ) as exc:
        connection.execute(
            f"""
            UPDATE corporate.embedding_records
            SET {assignment}
            WHERE id = %s
            """,
            (embedding_id,),
        )

    assert (
        "Updates are not allowed on corporate.embedding_records"
        in str(exc.value)
    )


def test_representation_binding_update_rejected(
    embedding_connection,
):
    connection = embedding_connection

    representation, model_id, _ = (
        create_valid_binding(connection)
    )

    with pytest.raises(
        errors.ObjectNotInPrerequisiteState
    ) as exc:
        connection.execute(
            """
            UPDATE corporate.representation_embeddings
            SET created_at = created_at + interval '1 second'
            WHERE search_representation_id = %s
                AND embedding_model_id = %s
            """,
            (representation["id"], model_id),
        )

    assert (
        "Updates are not allowed on corporate.representation_embeddings"
        in str(exc.value)
    )


def test_embedding_conflict_do_nothing_allowed(
    embedding_connection,
):
    connection = embedding_connection

    model_id = insert_model(connection)
    embedding_id = insert_embedding(connection, model_id)

    row = connection.execute(
        """
        INSERT INTO corporate.embedding_records (
            embedding_model_id,
            dimension,
            normalized,
            purpose,
            input_sha256,
            embedding
        )
        SELECT
            embedding_model_id,
            dimension,
            normalized,
            purpose,
            input_sha256,
            embedding
        FROM corporate.embedding_records
        WHERE id = %s
        ON CONFLICT (
            embedding_model_id,
            purpose,
            input_sha256
        )
        DO NOTHING
        RETURNING id
        """,
        (embedding_id,),
    ).fetchone()

    assert row is None

    existing = connection.execute(
        """
        SELECT id
        FROM corporate.embedding_records
        WHERE id = %s
        """,
        (embedding_id,),
    ).fetchone()

    assert existing["id"] == embedding_id


def test_unreferenced_embedding_cleanup_allowed(
    embedding_connection,
):
    connection = embedding_connection

    model_id = insert_model(connection)
    embedding_id = insert_embedding(connection, model_id)

    connection.execute(
        """
        DELETE FROM corporate.embedding_records
        WHERE id = %s
        """,
        (embedding_id,),
    )

    connection.execute(
        """
        DELETE FROM corporate.embedding_models
        WHERE id = %s
        """,
        (model_id,),
    )

    row = connection.execute(
        """
        SELECT COUNT(*) AS total
        FROM corporate.embedding_models
        WHERE id = %s
        """,
        (model_id,),
    ).fetchone()

    assert row["total"] == 0
