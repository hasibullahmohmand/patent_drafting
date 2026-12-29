"""Tests for local embedding artifact integrity validation."""

import hashlib
import json

import pytest

from packages.models.artifacts import (
    BGE_MODEL_ID,
    BGE_REVISION,
    BGE_SOURCE_SHA256,
    REQUIRED_FILES,
    validate_bge_artifact,
)
from packages.models.errors import ModelError


@pytest.fixture
def artifact(tmp_path):
    for name in REQUIRED_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic artifact")

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "xlm-roberta",
                "hidden_size": 1024,
            }
        ),
        encoding="utf-8",
    )

    (tmp_path / "1_Pooling/config.json").write_text(
        json.dumps(
            {
                "pooling_mode_cls_token": True,
            }
        ),
        encoding="utf-8",
    )

    files = {}

    for name in REQUIRED_FILES:
        content = (tmp_path / name).read_bytes()

        files[name] = {
            "sha256": hashlib.sha256(content).hexdigest(),
            "size_bytes": len(content),
        }

    manifest = {
        "model_id": BGE_MODEL_ID,
        "revision": BGE_REVISION,
        "conversion_version": "1",
        "source_weights": {
            "sha256": BGE_SOURCE_SHA256,
        },
        "runtime_files": files,
    }

    (tmp_path / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    return tmp_path


def test_valid_artifact(artifact):
    fingerprint = validate_bge_artifact(artifact)

    assert len(fingerprint) == 64
    assert fingerprint == validate_bge_artifact(artifact)


def test_missing_artifact_file(artifact):
    (artifact / "model.safetensors").unlink()

    with pytest.raises(ModelError):
        validate_bge_artifact(artifact)


def test_corrupted_artifact_size(artifact):
    (artifact / "model.safetensors").write_bytes(b"corrupted")

    with pytest.raises(ModelError):
        validate_bge_artifact(artifact)


def test_corrupted_artifact_same_size(artifact):
    path = artifact / "model.safetensors"
    content = path.read_bytes()

    path.write_bytes(b"x" * len(content))

    with pytest.raises(ModelError):
        validate_bge_artifact(artifact)


def test_unexpected_runtime_file(artifact):
    (artifact / "pytorch_model.bin").write_bytes(b"unexpected")

    with pytest.raises(ModelError):
        validate_bge_artifact(artifact)


def test_missing_manifest(artifact):
    (artifact / "manifest.json").unlink()

    with pytest.raises(ModelError):
        validate_bge_artifact(artifact)


def test_invalid_manifest_json(artifact):
    (artifact / "manifest.json").write_text(
        "invalid json",
        encoding="utf-8",
    )

    with pytest.raises(ModelError):
        validate_bge_artifact(artifact)


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_id", "unknown"),
        ("revision", "main"),
        ("conversion_version", "999"),
    ],
)
def test_manifest_identity_mismatch(artifact, field, value):
    path = artifact / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))

    manifest[field] = value

    path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(ModelError):
        validate_bge_artifact(artifact)


def test_source_hash_mismatch(artifact):
    path = artifact / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))

    manifest["source_weights"]["sha256"] = "0" * 64

    path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(ModelError):
        validate_bge_artifact(artifact)


def test_approved_artifact_identity(artifact, monkeypatch):
    from packages.models import artifacts

    fingerprint = validate_bge_artifact(artifact)

    monkeypatch.setattr(
        artifacts,
        "BGE_APPROVED_ARTIFACT_SHA256",
        fingerprint,
    )

    assert artifacts.validate_approved_bge_artifact(artifact) == fingerprint


def test_unapproved_artifact_identity(artifact):
    from packages.models.artifacts import (
        validate_approved_bge_artifact,
    )

    with pytest.raises(
        ModelError,
        match="artifact identity is not approved",
    ):
        validate_approved_bge_artifact(artifact)


def test_modified_manifest_rejected(artifact, monkeypatch):
    from packages.models import artifacts

    monkeypatch.setattr(
        artifacts,
        "BGE_APPROVED_ARTIFACT_SHA256",
        validate_bge_artifact(artifact),
    )

    path = artifact / "manifest.json"

    manifest = json.loads(path.read_text(encoding="utf-8"))

    manifest["modified"] = True

    path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(ModelError):
        artifacts.validate_approved_bge_artifact(artifact)
