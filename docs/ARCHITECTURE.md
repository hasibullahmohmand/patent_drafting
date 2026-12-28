# Patent Drafting — Architecture baseline (draft v1.0)

## Scope
Expert-assisted, source-grounded patent claim drafting. The expert supplies and
reviews technical analysis and research findings, approves terminology and
protection targets, and selects or edits modular claim expressions. The system
must not independently declare patentability or treat historical definitions as
proof of current invention facts. Full specification generation, visual semantic
analysis and CAD interpretation are outside the initial implementation scope.

## Repository and boundaries

| Package | Responsibility | Status at baseline 6bfa2dc |
| --- | --- | --- |
| packages/domain | Framework-independent domain contracts | Existing, extend |
| packages/ingestion | Immutable source import, quality, normalization, corporate knowledge | Existing |
| packages/rag | Representations, BM25, future exact/dense/fusion | BM25 existing |
| packages/models | Policy-aware model adapters and registry | Planned |
| packages/agents | Bounded extraction, suitability, definition, claim and critic tasks | Planned |
| packages/graphs | Deterministic LangGraph routing, checkpoint and human review | Planned |
| packages/evaluation | Reproducible benchmarks | BM25 benchmark existing |
| packages/documents, knowledge, drafting, validation, governance | Parsing, technical knowledge, claim assembly, checks, versioning | Planned; create when implemented |
| apps/api | Application services, repositories, REST API and worker entrypoint | Partial |
| apps/web | Next.js expert workspace | Skeleton |

Modular monolith, PostgreSQL 16, planned pgvector, separate model runtime and
persistent worker. No separate graph database or message broker required for V1.
Domain logic must not depend on HTTP or model providers. Existing migrations
001–006 remain unchanged; add new migrations for schema evolution.

## Workflow and invariants

Sources → parse → technical propositions/evidence → expert review → corporate
retrieval and suitability → terminology/definition review → protection strategy
review → modular claim assembly → validation → final expert approval/export.
The expert can return to technical analysis. Stable entity IDs are independent
of document reference numbers. Knowledge and protection strategy are separate.
Unknown is not negative. Approval, evidence, freshness and lifecycle are separate
axes. Historical approvals remain attached to exact versions. Changes invalidate
only affected outputs; model upgrades alone do not revoke historical approvals.

PostgreSQL is authoritative for domain records; checkpoints store workflow state.
Persist decisions and resume work atomically using a durable job/outbox design.
Use bounded retries, idempotency, lease fencing and input-version checks before
publishing results. Claim dependencies are a DAG with alternative paths checked
independently. No automatic promotion of generated text to corporate memory.

## Retrieval and security

Preserve raw Excel rows and duplicate provenance. Corporate definition is the
retrieval unit. Corpus representations and query representations are separate.
Exact match is a candidate, not proof of suitability. BM25 and dense retrieval
must use compatible immutable corpus snapshots; fusion uses rank, not a claimed
probability. Model calls require explicit data-use policy; no external fallback
for restricted or unknown data. Source text is untrusted input, not instructions.

## Delivery

DEV-011-CLOSE: verify source/representation integrity, index freshness and
concurrency, benchmark and tests. DEV-012–017: embedding, pgvector, snapshot,
hybrid retrieval, suitability and evaluation. DEV-018–028: projects, governance,
documents, technical knowledge and extraction/review. DEV-029–037: terminology,
definitions, strategy and claims. DEV-038–042: validation, workflow and recompute.
DEV-043–052: integrated UI, deployment and final experiments. Security, tests and
versioning begin with their dependent features, not at the end.

This is a draft baseline, not a verified implementation specification. The full
237-to-68 requirement traceability matrix, database contracts, jurisdictional
validation rules and expert-labelled evaluation remain open. Do not mark these
complete based on this document.
