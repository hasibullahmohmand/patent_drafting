-- Protect persisted embedding identities and vector contents.
-- New configurations and vectors must use new records.
-- Deletion remains subject to existing foreign key constraints.

CREATE FUNCTION corporate.reject_embedding_update()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    RAISE EXCEPTION
        'Updates are not allowed on %.%',
        TG_TABLE_SCHEMA,
        TG_TABLE_NAME
        USING ERRCODE = '55000';
END;
$$;

CREATE TRIGGER embedding_models_immutable_trigger
BEFORE UPDATE ON corporate.embedding_models
FOR EACH ROW
EXECUTE FUNCTION corporate.reject_embedding_update();

CREATE TRIGGER embedding_records_immutable_trigger
BEFORE UPDATE ON corporate.embedding_records
FOR EACH ROW
EXECUTE FUNCTION corporate.reject_embedding_update();

CREATE TRIGGER representation_embeddings_immutable_trigger
BEFORE UPDATE ON corporate.representation_embeddings
FOR EACH ROW
EXECUTE FUNCTION corporate.reject_embedding_update();
