# Pre-Phase 4.1 — Per-Unsur Retrieval Architecture Refinement

This sanitized technical report documents the architectural refinement performed after the read-only Per-Unsur Retrieval Architecture Audit and **before** implementing the LLM-based Knowledge Aggregation Agent (Phase 4.1).

> **Scope note:** No LLM Knowledge Aggregation Agent, no Tanım Generation, no corpus embedding regeneration, no PostgreSQL mutations, and no overwrites of frozen Phase 3.2/3.3/3.4 benchmark artifacts were performed in this phase.

---

## 1. Problems Identified in the Architecture Audit

1. **Name-only target identity after Stage 3:** `approved_element_names()` discarded the stable `element_id` (`E01`, `E02`, …). `per_element` and `selected_historical_definitions` were keyed solely by canonical text strings, and historical DB IDs used the ambiguous key `element_id`.
2. **Contextual BM25 token-deduplication collision:** `build_element_lexical_query` concatenated `element_name + all_elements`, and `BM25Index.search` deduplicated tokens via `dict.fromkeys(q_tokens)`. Because `element_name` was already inside `all_elements`, every target Unsur of an invention received identical BM25 scores and rankings.
3. **Monolithic batch Stage 8 cache & session overwrite:** Running Stage 8 cached the entire `(targets, all_invention_elements)` batch together and overwrote `session.element_retrieval_result`, discarding previously retrieved targets and over-invalidating `element_name_only` queries.
4. **Missing `all_elements` metadata on `semantic_only` element candidates:** `search_similar_elements_knn` did not select `p.all_elements`, causing empty historical context in Stage 9 and contextual reranking.
5. **Unverified corpus hash & incomplete cache replay guards:** `corpus_snapshot_hash = "unknown"` could be silently reused; Stage 8 cache replay lacked `assert_no_leaked_patents`.
6. **Incomplete staleness & persistence tracking:** Changing Stage 7 patent selection did not mark filtered Stage 8 results stale; Stage 9 selections lived only in RAM until manual session save.

---

## 2. Architectural Changes (Before vs. After)

```mermaid
flowchart LR
    subgraph Before["Before (v1)"]
        B1["approved_element_names()\n(drops element_id)"] --> B2["Batch Stage 8 cache\n(targets + all_elements)"]
        B2 --> B3["per_element[name_str]\n(overwrites earlier targets)"]
        B3 --> B4["selected_historical_definitions[name_str]\n(RAM only, ambiguous element_id)"]
    end

    subgraph After["After (Pre-Phase 4.1 / v2)"]
        A1["approved_element_refs()\nTargetUnsurRef(scope, E01, name)"] --> A2["Independent per-target cache\nelement_retrieval_item_v2"]
        A2 --> A3["element_retrieval_results_by_id[E01]\n(incremental merge + disk checkpoint)"]
        A3 --> A4["selected_historical_definitions_by_id[E01]\n(atomic persistence + run_id link)"]
        A4 --> A5["assemble_knowledge_aggregation_input()\n(validated Phase 4.1 contract)"]
    end
```

---

## 3. Updated Data Structures (`packages/domain/retrieval.py`)

Schema versions:
- `RETRIEVAL_SCHEMA_VERSION = "per_unsur_retrieval_v2"`
- `SELECTION_SCHEMA_VERSION = "historical_tanim_selection_v2"`
- `KNOWLEDGE_AGGREGATION_INPUT_SCHEMA_VERSION = "knowledge_aggregation_input_v1"`

Key Pydantic models:
- `TargetUnsurRef`: `invention_scope_id`, `target_element_id`, `target_element_name`
- `HistoricalCandidateRecord`: explicit `historical_element_id`, `historical_element_name`, `historical_patent_id`, `historical_patent_code`, `historical_patent_title`, `historical_patent_all_elements`, `metadata_unavailable_fields`, `retrieval_provenance`, ranks, and scores
- `PerUnsurRetrievalRecord`: full independent record per `target_element_id` including `retrieval_run_id`, `config_fingerprint`, `query_vector_cache_key`, `dependency_snapshot`, `corpus_snapshot_verified`, `status` (`completed`/`failed`/`stale`), and all 5 ranking lists
- `SelectedHistoricalDefinitionRecord`: explicit target vs. historical IDs, `definition_text`, provenance (`source_position`, `source_rows`, `source_provenance`), `retrieval_run_id`, `config_fingerprint`, `retrieval_rank`, `scores`, `selected_at`, `selection_method` (`manual` | `explicit_top_n`), and `selection_dependency_snapshot`
- `TargetKnowledgeAggregationInput`: assembled by `assemble_knowledge_aggregation_input(...)` for one target Unsur; rejects stale/failed retrieval, mismatched/stale/leaking selections, and forbidden evaluation-only source documents; flags zero selected definitions explicitly without fabricating knowledge

Example `SelectedHistoricalDefinitionRecord` JSON (synthetic IDs):

```json
{
  "schema_version": "historical_tanim_selection_v2",
  "invention_scope_id": "sess-p0485",
  "target_element_id": "E01",
  "target_element_name": "Kelepçe tutucu düzenek",
  "historical_definition_id": 1001,
  "historical_element_id": 101,
  "historical_element_name": "kelepçe tutucu düzenek",
  "historical_patent_id": 10,
  "historical_patent_code": "P0010",
  "historical_patent_title": "Borulu sabitleme sistemi",
  "definition_text": "Düzenek tanımı.",
  "historical_patent_all_elements": ["kelepçe", "hidrolik boru"],
  "retrieval_run_id": "eret-abc123",
  "config_fingerprint": "f3a19b...",
  "retrieval_rank": 1,
  "retrieval_provenance": "both",
  "scores": {"semantic_score": null, "bm25_score": 4.21, "rrf_score": 0.031, "reranker_score": null},
  "selection_method": "manual"
}
```

---

## 4. Contextual BM25 Correction (`packages/rag/search/bm25.py`)

Two independent lexical strategies are now supported (`ELEMENT_LEXICAL_STRATEGIES`):

1. **`target_only` (baseline, Phase 3.3 preserved):** Uses only `element_name` and calls standard `BM25Index.search(...)` unchanged. All Phase 3.3 benchmark scores remain unaffected.
2. **`weighted_target_context` (`bm25_contextual_v2`, experimental):**
   - Tokenizes target terms $Q_t$ and context-only terms $Q_c = \text{unique}(\text{context}) \setminus Q_t$ (no double-counting).
   - Computes BM25Okapi separately: $S_{\text{target}}(d)$ and $S_{\text{context}}(d)$.
   - Normalizes context to target-token scale: $S_{\text{norm\_ctx}}(d) = \frac{S_{\text{context}}(d)}{\max(1, |Q_c|)} \cdot \max(1, |Q_t|)$.
   - Combines: $S(d) = w_{\text{target}} \cdot S_{\text{target}}(d) + w_{\text{context}} \cdot S_{\text{norm\_ctx}}(d)$.
   - Experimental defaults: `w_target=1.0`, `w_context=0.25`, `require_target_match=True`.
   - **Validation status:** `experimental_unvalidated` — must be evaluated in a controlled comparative benchmark before claiming accuracy gains.

Semantic query formulation (`element_name_only` / `element_plus_all_elements`) and lexical BM25 strategy (`target_only` / `weighted_target_context`) are independently configurable in both the Developer Workbench and Benchmark Lab.

---

## 5. Cache Dependency Rules & Corpus Snapshot Safety

- Per-target cache stage: `element_retrieval_item_v2`.
- `all_invention_elements` is included in the cache key **only** when semantic uses `element_plus_all_elements` or lexical uses `weighted_target_context`.
- `scope_patent_ids` is included so `entire_corpus` (`None`) is unaffected by Stage 7 patent selection changes, while filtered scopes invalidate cleanly when `selected_patent_ids` changes.
- Query vectors (`query_vectors/index.json`) and BGE pair scores (`bge_scores.json`) remain independently reusable and URL-independent (Cloudflare URLs stripped).
- `resolve_corpus_snapshot_hash()` computes a lightweight read-only SHA-256 over table counts, `MAX(id)`, and active coverage tuples; returns `("unverified", False)` if DB is unreachable. Unverified hashes (`"unknown"`, `"unverified"`) are **refused** for silent cache reuse.

---

## 6. Backward Compatibility

- Existing Phase 3.2/3.3/3.4 benchmark artifacts and `evaluations/developer_workbench/cache/*` v1 entries are untouched.
- `WorkbenchSession.from_dict()` runs `migrate_legacy_name_keyed_state()`:
  - Unambiguous legacy name-keyed records migrate to stable `target_element_id` and are flagged `is_stale=True` (`legacy_migrated_v1`).
  - Ambiguous (duplicate name) or unmatched records are quarantined under `legacy_unmigrated_element_results` / `legacy_unmigrated_selections` and never silently attached downstream.

---

## 7. Anti-Leakage Protections

- Mode B exclusion (`excluded_db_patent_ids`, including duplicate/alias rows) is enforced pre-Top-K in Semantic KNN, BM25 (`target_only` and `weighted_target_context`), Hybrid RRF, and Cross-Encoder reranking.
- Cache replay verifies **all** ranking lists (`semantic_ranking`, `bm25_ranking`, `rrf_ranking`, `reranked_ranking`, `final_ranking`). Leaking cached entries are quarantined and recomputed.
- `validate_selections_anti_leakage()` and `assemble_knowledge_aggregation_input()` block any excluded `historical_patent_id` and forbid evaluation-only `document_type` values.

---

## 8. Verification & P0485 Demonstration

Regression suite `tests/unit/workbench/test_pre_phase41_refinement.py` verifies all required scenarios offline using synthetic lexical fixtures (no fabricated semantic or reranking scores):
- Stable ID preservation, invention-scope isolation, duplicate canonical names (`E01`/`E02` both named `"Bağlantı elemanı"`).
- Incremental merge (`E01–E03` then `E04–E06` retains all 6 records).
- Independent per-Unsur cache reuse, `name_only` vs contextual invalidation, filtered vs global scope invalidation, and unverified corpus refusal.
- P0485 synthetic lexical check: `weighted_target_context` returns distinct Top-1 candidates for `E01` (`ELEM_101`), `E02` (`ELEM_102`), and `E03` (`ELEM_103`), enforces `require_target_match=True`, excludes source patent `201`, and preserves the exact `target_only` BM25Okapi baseline.
- Metadata completeness (`all_elements` in `ElementSearchResult` and explicit `metadata_unavailable_fields` warning for contextual reranking).
- Atomic disk persistence and recovery of per-target retrieval records & selections (`manual` and `explicit_top_n`), plus partial failure isolation & resume.
- Legacy v1 migration & ambiguous-name quarantine.
- Anti-leakage cache quarantine and `assemble_knowledge_aggregation_input()` acceptance/rejection rules.

### Live Verification Pending
Live semantic/hybrid/BGE reranking against PostgreSQL + Colab endpoints for P0485 `E01`–`E03` was intentionally **not** executed during this offline refinement phase. To verify live:
1. Confirm PostgreSQL and desired remote endpoints are healthy in **System Status** (verify non-`unverified` corpus hash).
2. Open **Stages 6–7 — Element-Level Retrieval & Historical Tanım Selection** for P0485.
3. Run `E01`, `E02`, `E03` independently with your chosen semantic and lexical strategies, inspect `metadata_unavailable_fields`, save selections (`manual` or `explicit_top_n`), restart Streamlit, and confirm recovery without new inference.
4. Open the **Future Knowledge Aggregation Input Contract Preview** expander for each target to confirm `knowledge_aggregation_input_v1` validation passes.

---

## 9. Readiness for Phase 4.1

The architecture is **READY for Phase 4.1 (LLM-based Knowledge Aggregation Agent)**. Each approved Unsur now has a stable invention-scoped identity (`target_element_id`), independent retrieval record, independent persisted historical Tanım selections, explicit staleness tracking, anti-leakage verification, and a validated `TargetKnowledgeAggregationInput` contract.
