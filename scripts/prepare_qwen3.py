"""Build the pinned local Qwen3-Embedding-0.6B runtime from an already downloaded folder.

Download once, with network access:
    uvx --from huggingface_hub hf download Qwen/Qwen3-Embedding-0.6B \
        --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 --local-dir <folder>

Then run:   python scripts/prepare_qwen3.py --source <folder>
Check only: python scripts/prepare_qwen3.py --verify

This script never uses the network and never overwrites an existing runtime.
"""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from packages.models.artifacts import (  # noqa: E402
    QWEN3_MODEL_ID,
    QWEN3_REQUIRED_FILES,
    QWEN3_REVISION,
    QWEN3_SOURCE_SHA256,
    sha256_file,
    validate_approved_qwen3_artifact,
)

DEFAULT_RUNTIME = ROOT / "storage/models/qwen3-embedding-0.6b" / QWEN3_REVISION / "runtime"


def build_runtime(source: Path, runtime: Path) -> str:
    """Copy the required files, write the manifest and accept only the approved identity."""
    if runtime.exists():
        raise SystemExit(f"Runtime already exists: {runtime}. Use --verify to check it.")
    missing = sorted(n for n in QWEN3_REQUIRED_FILES if not (source / n).is_file())
    if missing:
        raise SystemExit(f"Source folder lacks: {', '.join(missing)}")
    if sha256_file(source / "model.safetensors") != QWEN3_SOURCE_SHA256:
        raise SystemExit("model.safetensors does not match the pinned revision.")

    runtime.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=runtime.parent) as temp:
        stage = Path(temp) / "runtime"
        files = {}
        for name in sorted(QWEN3_REQUIRED_FILES):
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target)
            files[name] = {"sha256": sha256_file(target), "size_bytes": target.stat().st_size}
        manifest = {
            "conversion_version": "1",
            "license": "apache-2.0",
            "model_id": QWEN3_MODEL_ID,
            "revision": QWEN3_REVISION,
            "runtime_files": files,
            "source_weights": {"filename": "model.safetensors", "sha256": QWEN3_SOURCE_SHA256},
        }
        # Bytes, not text: Windows line endings would change the approved fingerprint.
        (stage / "manifest.json").write_bytes(
            json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
        )
        fingerprint = validate_approved_qwen3_artifact(stage)
        stage.rename(runtime)
    return fingerprint


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare or verify the local Qwen3 runtime.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--source", type=Path, help="Folder downloaded at the pinned revision.")
    action.add_argument("--verify", action="store_true", help="Check the existing runtime.")
    parser.add_argument("--runtime", type=Path, default=DEFAULT_RUNTIME)
    args = parser.parse_args(argv)
    fingerprint = (
        validate_approved_qwen3_artifact(args.runtime)
        if args.verify
        else build_runtime(args.source, args.runtime)
    )
    print(f"Qwen3 runtime OK: {args.runtime}\nartifact_fingerprint={fingerprint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
