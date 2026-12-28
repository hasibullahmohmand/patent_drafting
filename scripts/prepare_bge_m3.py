"""Prepare a pinned BGE-M3 artifact for local safetensors inference."""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

MODEL_ID = "BAAI/bge-m3"
REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
SOURCE_SHA256 = "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"
SOURCE_SIZE = 2271145830
CONVERSION_VERSION = "1"

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = ROOT / "storage/models/bge-m3" / REVISION
SOURCE = ARTIFACT_ROOT / "source"
RUNTIME = ARTIFACT_ROOT / "runtime"

CONFIG_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
    "sentence_bert_config.json",
    "1_Pooling/config.json",
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def file_metadata(path: Path) -> dict:
    return {
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def main() -> None:
    import safetensors
    import torch
    import transformers
    from safetensors.torch import save_file

    weights_path = SOURCE / "pytorch_model.bin"

    if RUNTIME.exists():
        raise RuntimeError("Runtime already exists. Refusing to overwrite.")

    if weights_path.stat().st_size != SOURCE_SIZE:
        raise RuntimeError("Source weight size mismatch.")

    if sha256_file(weights_path) != SOURCE_SHA256:
        raise RuntimeError("Source weight hash mismatch.")

    source_files = {name: file_metadata(SOURCE / name) for name in CONFIG_FILES}

    config = json.loads((SOURCE / "config.json").read_text(encoding="utf-8"))
    pooling = json.loads((SOURCE / "1_Pooling/config.json").read_text(encoding="utf-8"))

    if config["model_type"] != "xlm-roberta":
        raise RuntimeError("Unexpected model architecture.")

    if config["hidden_size"] != 1024:
        raise RuntimeError("Unexpected embedding dimension.")

    if pooling["pooling_mode_cls_token"] is not True:
        raise RuntimeError("Unexpected pooling configuration.")

    print("Source artifact verified.", flush=True)
    print("Loading weights with mmap and weights_only...", flush=True)

    state = torch.load(
        weights_path,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )

    if not isinstance(state, dict) or not state:
        raise RuntimeError("Invalid model state dictionary.")

    for name, tensor in state.items():
        if not isinstance(name, str):
            raise RuntimeError("Invalid tensor name.")

        if not isinstance(tensor, torch.Tensor):
            raise RuntimeError("Unexpected non-tensor weight.")

        if tensor.device.type != "cpu":
            raise RuntimeError("Unexpected tensor device.")

        if tensor.layout != torch.strided:
            raise RuntimeError("Unexpected tensor layout.")

        if not tensor.is_contiguous():
            raise RuntimeError("Non-contiguous tensor detected.")

    parameter_count = sum(tensor.numel() for tensor in state.values())

    print("Tensor count:", len(state), flush=True)
    print("Stored tensor elements:", parameter_count, flush=True)

    with tempfile.TemporaryDirectory(
        prefix=".prepare-",
        dir=ARTIFACT_ROOT,
    ) as temp:
        stage = Path(temp) / "runtime"
        stage.mkdir()

        for name in CONFIG_FILES:
            destination = stage / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(SOURCE / name, destination)

            if file_metadata(destination) != source_files[name]:
                raise RuntimeError("Configuration copy mismatch.")

        print("Writing safetensors weights...", flush=True)

        output_weights = stage / "model.safetensors"

        save_file(
            state,
            str(output_weights),
            metadata={"format": "pt"},
        )

        del state

        runtime_files = {
            path.relative_to(stage).as_posix(): file_metadata(path)
            for path in sorted(stage.rglob("*"))
            if path.is_file()
        }

        manifest = {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "license": "MIT",
            "conversion_version": CONVERSION_VERSION,
            "source_weights": {
                "filename": "pytorch_model.bin",
                "sha256": SOURCE_SHA256,
                "size_bytes": SOURCE_SIZE,
            },
            "source_files": source_files,
            "runtime_files": runtime_files,
            "stored_tensor_elements": parameter_count,
            "environment": {
                "torch": str(torch.__version__),
                "transformers": transformers.__version__,
                "safetensors": safetensors.__version__,
            },
        }

        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )

        stage.rename(RUNTIME)

    print("Runtime artifact:", RUNTIME)
    print("ARTIFACT PREPARATION PASSED")


if __name__ == "__main__":
    main()
