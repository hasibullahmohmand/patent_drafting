# DEV-012 - Embedding Infrastructure

## Status

DEV-012.1 through DEV-012.3 implemented and tested.
DEV-012.4 batch processing and cache pending.

## Model

- Model: BAAI/bge-m3
- Revision: 5617a9f61b028005a4858fdac845db406aefb181
- License metadata: MIT
- Provider: Transformers
- Implementation version: 1
- Embedding dimension: 1024
- Pooling: CLS
- Normalization: L2
- Initial maximum input length: 512 tokens
- Default batch size: 8
- CUDA precision: float16
- CPU precision: float32
- Output normalization precision: float32
- Silent truncation: disabled
- Automatic device fallback: disabled

## Runtime

- Python: 3.12.10
- PyTorch: 2.7.1+cu128
- Transformers: 4.53.3
- Safetensors: 0.8.0
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU
- GPU capacity: approximately 8 GiB

## Source artifact

Source weight SHA256:

b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38

Converted weight SHA256:

993b2248881724788dcab8c644a91dfd63584b6e5604ff2037cb5541e1e38e7e

Observed runtime manifest fingerprint:

e5141268ddbe3baeb6cf1a7b47f4a42dba9c8129e852f8cf29762e82d4249dc6

## Validation results

- Embedding tests: 51 passed
- Real GPU integration tests: 11 passed
- Full regression: 846 passed, 11 skipped
- GPU benchmark: 20 successful cases, 0 failed
- Ruff: passed
- Git diff check: no whitespace errors reported
- Model weights excluded from Git

The skipped regression tests are opt-in GPU integration tests,
which passed in the separate embedding test run.

## Benchmark

See bge_m3_baseline_benchmark.json.

Synthetic inputs only. Results do not establish retrieval quality
or production corpus throughput.

## Remaining work

- Trusted artifact identity and persistent provenance.
- Corpus token-length profiling.
- Configurable batch processing policy.
- Embedding cache identity and invalidation.
- Long input handling without silent truncation.
- Dependency security audit.
- Persistent embedding storage.
- Retrieval quality evaluation.

The local manifest provides integrity checking against recorded
hashes, not independent authenticity verification.

No external inference API or Colab runtime is required for this
embedding baseline.
