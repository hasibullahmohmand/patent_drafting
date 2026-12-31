"""Validate local BGE-M3 runtime artifacts before model loading."""

import hashlib
import json
from pathlib import Path

from packages.models.errors import ModelError

BGE_MODEL_ID = "BAAI/bge-m3"
BGE_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
BGE_SOURCE_SHA256 = "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"

REQUIRED_FILES = frozenset(
    {
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "sentencepiece.bpe.model",
        "sentence_bert_config.json",
        "1_Pooling/config.json",
    }
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def validate_bge_artifact(path: Path) -> str:
    """Validate files and return the manifest fingerprint."""
    try:
        root = path.resolve(strict=True)
        manifest_path = root / "manifest.json"

        if manifest_path.is_symlink():
            raise ValueError("Unexpected manifest symlink.")

        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)

        if manifest["model_id"] != BGE_MODEL_ID:
            raise ValueError("Model identity mismatch.")

        if manifest["revision"] != BGE_REVISION:
            raise ValueError("Revision mismatch.")

        if manifest["conversion_version"] != "1":
            raise ValueError("Unsupported conversion version.")

        if manifest["source_weights"]["sha256"] != BGE_SOURCE_SHA256:
            raise ValueError("Source identity mismatch.")

        files = manifest["runtime_files"]

        if set(files) != REQUIRED_FILES:
            raise ValueError("Unexpected manifest file inventory.")

        actual_files = {
            file.relative_to(root).as_posix() for file in root.rglob("*") if file.is_file()
        }

        if actual_files != REQUIRED_FILES | {"manifest.json"}:
            raise ValueError("Unexpected runtime file inventory.")

        for name, metadata in files.items():
            file = root / name

            if file.is_symlink() or not file.resolve().is_relative_to(root):
                raise ValueError("Unsafe artifact path.")

            if file.stat().st_size != metadata["size_bytes"]:
                raise ValueError("Artifact size mismatch.")

            if sha256_file(file) != metadata["sha256"]:
                raise ValueError("Artifact hash mismatch.")

        config = json.loads((root / "config.json").read_text(encoding="utf-8"))

        pooling = json.loads((root / "1_Pooling/config.json").read_text(encoding="utf-8"))

        if config["model_type"] != "xlm-roberta":
            raise ValueError("Unexpected architecture.")

        if config["hidden_size"] != 1024:
            raise ValueError("Unexpected embedding dimension.")

        if pooling["pooling_mode_cls_token"] is not True:
            raise ValueError("Unexpected pooling.")

        return hashlib.sha256(manifest_bytes).hexdigest()

    except Exception:
        raise ModelError("BGE-M3 artifact validation failed.") from None


BGE_APPROVED_ARTIFACT_SHA256 = "e5141268ddbe3baeb6cf1a7b47f4a42dba9c8129e852f8cf29762e82d4249dc6"


def validate_approved_bge_artifact(path: Path) -> str:
    """Require integrity and an explicitly approved runtime identity."""
    fingerprint = validate_bge_artifact(path)

    if fingerprint != BGE_APPROVED_ARTIFACT_SHA256:
        raise ModelError("BGE-M3 artifact identity is not approved.")

    return fingerprint


QWEN3_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
QWEN3_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
QWEN3_SOURCE_SHA256 = "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd"
QWEN3_REQUIRED_FILES = frozenset(
    {
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "1_Pooling/config.json",
    }
)
QWEN3_APPROVED_ARTIFACT_SHA256 = (
    "61c0451910b6d926e1359f5f462597f6b48e8e3d9d81464cc17551749f3fdf3c"
)


def validate_qwen3_artifact(path: Path) -> str:
    """Validate local Qwen3-Embedding-0.6B runtime files and return manifest SHA-256."""
    try:
        root = path.resolve(strict=True)
        manifest_path = root / "manifest.json"
        if manifest_path.is_symlink():
            raise ValueError("Unexpected manifest symlink.")

        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)

        if manifest["model_id"] != QWEN3_MODEL_ID:
            raise ValueError("Model identity mismatch.")
        if manifest["revision"] != QWEN3_REVISION:
            raise ValueError("Revision mismatch.")
        if manifest["conversion_version"] != "1":
            raise ValueError("Unsupported conversion version.")
        if manifest["source_weights"]["sha256"] != QWEN3_SOURCE_SHA256:
            raise ValueError("Source weights SHA-256 mismatch.")

        files = manifest["runtime_files"]
        if set(files) != QWEN3_REQUIRED_FILES:
            raise ValueError("Unexpected manifest file inventory.")

        actual_files = {
            file.relative_to(root).as_posix() for file in root.rglob("*") if file.is_file()
        }
        if actual_files != QWEN3_REQUIRED_FILES | {"manifest.json"}:
            raise ValueError("Unexpected runtime file inventory.")

        for name, metadata in files.items():
            file = root / name
            if file.is_symlink() or not file.resolve().is_relative_to(root):
                raise ValueError("Unsafe artifact path.")
            if file.stat().st_size != metadata["size_bytes"]:
                raise ValueError("Artifact size mismatch.")
            if sha256_file(file) != metadata["sha256"]:
                raise ValueError("Artifact hash mismatch.")

        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        pooling = json.loads((root / "1_Pooling/config.json").read_text(encoding="utf-8"))

        if config.get("model_type") != "qwen3":
            raise ValueError("Unexpected architecture.")
        if config.get("hidden_size") != 1024:
            raise ValueError("Unexpected embedding dimension.")
        if pooling.get("pooling_mode_lasttoken") is not True:
            raise ValueError("Unexpected pooling mode.")

        return hashlib.sha256(manifest_bytes).hexdigest()
    except Exception:
        raise ModelError("Qwen3-Embedding-0.6B artifact validation failed.") from None


def validate_approved_qwen3_artifact(path: Path) -> str:
    """Require integrity and explicitly approved Qwen3-Embedding-0.6B manifest digest."""
    fingerprint = validate_qwen3_artifact(path)
    if fingerprint != QWEN3_APPROVED_ARTIFACT_SHA256:
        raise ModelError("Qwen3-Embedding-0.6B artifact identity is not approved.")
    return fingerprint
