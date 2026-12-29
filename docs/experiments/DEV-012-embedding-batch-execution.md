# DEV-012.4 - Embedding Batch Execution and Cache

## Status

Implementation and acceptance tests completed.

## Runtime configuration

- Model: BAAI/bge-m3
- Revision: 5617a9f61b028005a4858fdac845db406aefb181
- Dimension: 1024
- Pooling: CLS
- Normalization: enabled
- Device: CUDA
- Precision: float16
- Corpus execution token limit: 768
- Corpus execution maximum batch size: 32
- Maximum padded tokens per batch: 4096
- Default in-memory cache capacity: 1024

The existing provider configuration defaults remain unchanged.
Corpus execution must explicitly select the extended configuration.

## Approved artifact

SHA-256 manifest fingerprint:

e5141268ddbe3baeb6cf1a7b47f4a42dba9c8129e852f8cf29762e82d4249dc6

## Batch policy

| Maximum tokens | Batch size |
| --- | --- |
| 32 | 32 |
| 64 | 32 |
| 128 | 32 |
| 256 | 16 |
| 512 | 8 |
| 768 | 4 |

Runtime limits and padded token budgets are enforced.
Inputs exceeding the configured limit are rejected without truncation.

## Cache identity

Each cache entry is identified by:

- Configuration fingerprint
- Artifact fingerprint
- Embedding purpose
- Exact UTF-8 input SHA-256

The in-memory implementation uses bounded LRU eviction.

Duplicate inputs are processed once per request.
Output ordering is restored after batch execution.
Cached vectors are validated before reuse.
New cache entries are published after successful inference
and result validation.

## Verification

- Embedding foundation and token counting: passed
- Batch planner: 31 passed
- Cache and batch service: 25 passed
- Extended GPU benchmark: 12 of 12 cases completed
- GPU integration tests: 18 passed
- Non-GPU and PostgreSQL regression: 905 passed
- Total test coverage across separate executions: 923 tests
- Ruff: passed

## Operational observation

A combined GPU and PostgreSQL regression run produced
40 PostgreSQL connection setup errors.

The subsequent PostgreSQL regression run completed successfully
with GPU integration tests disabled.

The exact root cause was not established.
Separate test processes are used for acceptance verification.

## Limitations and deferred work

- Persistent embedding storage is deferred to DEV-013.
- Cross-request single-flight execution is not implemented.
- Cache writes do not provide database transaction guarantees.
- Token counting currently requires the loaded provider.
- Artifact pinning does not replace an independent security audit.
- Retrieval relevance has not yet been established.
- Hardware benchmark results are environment-specific.
- Database credential rotation and error sanitization remain open.

## Next stage

DEV-013: pgvector and persistent embedding storage.
