# Phase 2 Limitations & Phase 3 Roadmap

---

## 1. Documented Limitations of Phase 2

1. **Small Evaluation Corpus (`3` dev + `2` held-out patents):** Total evaluated sample is 5 TUSAŞ patents (86 expert elements, 157 AI elements across 4 experiments). Statistical confidence intervals are wide; treat aggregate deltas as empirical MVP observations rather than statistically conclusive benchmarks.
2. **Narrow Held-out Technical Domain:** Both held-out patents (`P0209`, `P0262`) are mechanical aerospace-mounting inventions. Generalization to electrical, electronic, RF, software, materials, and optical unseen inventions remains untested.
3. **Provisional Semantic Adjudication:** All contextual semantic metrics (`F1`, `F2`, Precision, Recall) remain **`human_review_status = pending`**. AI-assisted adjudication is not a substitute for independent patent-expert validation.
4. **LLM Run-to-Run Variance:** Each experiment reflects a single primary execution per patent (`reasoning_effort=medium`). Repeated runs could shift exact modifier choices, caching rates, and borderline inclusion decisions.
5. **Pre-Drafting Information Ceiling:** Significant portions of final expert Unsur lists did not exist in pre-drafting inputs (`3/41 = 7.3%` in Dev; **`13/45 = 28.9%`** in Held-out — including automated variants, wear parts, stops, and drafting-stage geometric planes/angles).
6. **Limited Exact Naming Alignment:** Even after Prompt `v2`, Exact Micro F1 reached `0.1205` (Dev) and `0.1500` (Held-out) because the model retains descriptive modifiers or uses synonyms instead of attorney-preferred canonical Turkish patent terms.
7. **Persistent Visual & Boundary Omissions:** Certain subtle unlabeled features (e.g., recessed tool sockets, interface fasteners, or an arm already mentioned inside a parent's `visual_observation`) and external context objects (payloads, tools, host fuselage) are still occasionally omitted or excluded.
8. **Prompt `v2` Alternative-Merging Regression:** In Development patent `P0257`, Prompt `v2` Rule 9 caused the model to merge a flow-guiding channel alternative into an opening's `alternatives` list, losing 1 strict 1-to-1 semantic TP compared to Experiment B.
9. **Mechanical Verification ≠ Semantic Support:** A verbatim quote appearing in a document or a valid `image_id` does not prove the cited evidence technically justifies the element's identity or role.
10. **Cross-Document `combined` Evidence Mismatch (Phase 2.5):** One `P0262` element (`E05`) combined a valid quote from `P0262-NOTES` with a valid image (`P0262-IMG-02`) belonging to `P0262-BBF`. Address in the multimodal schema-formatting note before Phase 3.
11. **Non-Persistent Checkpointing:** `InMemorySaver` loses all workflow state on process exit and cannot support multi-user/production HITL review sessions.
12. **No Patent-Expert Usability Study Yet:** Proposed operational metrics (review time, acceptance rate, manual additions) have not been measured with real attorneys.
13. **Caching-Dependent Cost Estimates:** Lower per-patent cost in Exp C (`$0.039364`) vs. Exp D (`$0.046164`) and Exp B (`$0.048493`) reflects prefix-cache hits (`36,048` vs. `6,012` vs. `3,182` cached input tokens), not permanent efficiency shifts.
14. **External API Authorization Requirement:** Transmitting confidential TUSAŞ disclosures and CAD images to OpenAI requires explicit owner authorization. On-premise/private model adapters remain future work behind `StructuredChatModel`.

---

## 2. Phase 3 Roadmap — Embedding Model Integration & Contextual RAG

> **Phase 1 Infrastructure Preserved:** Throughout Phase 2, the PostgreSQL + pgvector database schema, **91,840 existing embeddings**, and `packages/rag/` ingestion/embedding pipelines were **never modified**.

### Target Phase 3 Architecture (Planned — Not Yet Implemented)

```mermaid
flowchart LR
    A["Phase 2 Frozen Workflow\n(Multimodal GPT-6.1 Terra + Prompt v2)"] --> B["AI Unsur Candidates\n(with text/visual evidence)"]
    B --> C["HITL Patent Expert Review\n(Approve / Revise / Edit / Add)"]
    C --> D["Human-Approved Unsur List"]
    D --> E["Query Embedding Generation\n(Existing embedding model stack)"]
    E --> F["PostgreSQL + pgvector\n(91,840 existing embeddings)"]
    G["BM25 Lexical Index\n(Turkish technical terms)"] --> H["Hybrid Retrieval\n(Reciprocal Rank Fusion)"]
    F --> H
    H --> I["Cross-Encoder Reranking\n(Context-aware scoring)"]
    I --> J["Contextual Tanım Generation\n(Grounded in historical TUSAŞ terms\n& source evidence)"]
    J --> K["HITL Definition Review\n(Future Claim Drafting Input)"]
```

### Planned Phase 3 Milestones

1. **Pre-Phase 3 Hygiene (Small, Low-Risk):**
   - Complete human-expert adjudication of Phase 2.4 (`three_experiment_comparison.csv`) and Phase 2.5 (`semantic_review.csv`).
   - Add a one-line instruction to `_VISUAL_EVIDENCE_FORMAT_NOTE` prohibiting mixing quotes and `image_id`s from different documents inside a single `combined` evidence record.
2. **Embedding & Retrieval Integration:**
   - Connect **approved Unsur lists** to query embedding generation using the existing Phase 1 embedding models.
   - Implement pgvector semantic retrieval, BM25 lexical search, Reciprocal Rank Fusion (RRF), and cross-encoder reranking over the existing 91,840 records.
   - Surface canonical historical TUSAŞ terminology during HITL Unsur review to narrow the naming/abstraction gap without overfitting Prompt `v2`.
3. **Contextual `Tanım` Generation:**
   - Draft Turkish patent `Tanım` definitions grounded strictly in source evidence + retrieved terminology/definition examples, followed by HITL approval.
4. **Operational Hardening & Multi-Domain Validation:**
   - Replace `InMemorySaver` with `PostgresSaver` for durable HITL sessions.
   - Curate additional held-out patents across **electrical, optical, electronic, and materials** domains before evaluating any Prompt `v3`.
   - Measure proposed user-study metrics (F2-score, expert acceptance rate, source-supported proposal rate, review time, manual additions, redundancy rate).
   - Evaluate private/on-premise LLM adapters (`Ollama` / `vLLM`) behind `StructuredChatModel` for fully air-gapped deployment.
   - **Research report (`Araştırma Raporu`) over-splitting & wording drift:** Phase 2.6 / 2.6.1 showed zero prior-art contamination and genuine Held-out concept recovery (`+0.81 pp` F2), but also severe sub-face over-splitting on `P0485` (`13 → 21` elements, `+5` redundant). Keep `Araştırma Raporu` optional until human review confirms whether anti-splitting rules belong in Prompt `v3`.
   - **Additional held-out patent (`P0400`):** Once raw pre-drafting files are placed under `data/evaluation/`, run paired evaluation (with and without `Araştırma Raporu`) to expand the held-out set to `n = 3`.
