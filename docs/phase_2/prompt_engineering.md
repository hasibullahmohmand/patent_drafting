# Phase 2 Prompt Engineering Documentation

This document records the design, versioning, rule-by-rule evolution, trade-offs, and anti-overfitting safeguards for ARIES's Turkish Unsur Extraction prompts. Runtime prompt text is **never duplicated here** to prevent divergence—the authoritative files remain in `packages/prompts/`.

---

## 1. Authoritative Versioned Prompt Files

| Version | File Path | SHA-256 (stripped UTF-8) | Registry Default | Status |
|---|---|---|---|---|
| `v1` | [unsur_extraction_v1.md](../../packages/prompts/unsur_extraction_v1.md) | `42f1184dec46e38bba49e94e84619604fa373bc696577d3c510847c6fd0a7c33` | Yes (`DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION`) | Immutable baseline |
| `v2` | [unsur_extraction_v2.md](../../packages/prompts/unsur_extraction_v2.md) | `213129b7a319e8de7868d63cb3ba8774a3dc169b27283e792be3af2eb424bd10` | No (explicit `--prompt-version v2`) | Frozen after Phase 2.4 |

Prompt loading and multimodal message assembly live in [unsur_extraction.py](../../packages/prompts/unsur_extraction.py). When images are attached, a short schema-formatting note (`_VISUAL_EVIDENCE_FORMAT_NOTE`) is appended to the human message to define `evidence_modality`, `image_id`, and `visual_observation` fields **without altering the system extraction rules**.

---

## 2. Prompt v1 — Initial Expert-Derived Principles

Designed in Phase 2.1 before selecting a real LLM, Prompt `v1` encoded 12 concise Turkish principles:

1. Do not directly copy coarse BBF groupings (e.g., `Unsur 1`, `Unsur 2`).
2. Decompose technical ideas into concrete, referenceable technical elements.
3. Include necessary known and auxiliary components supported by sources; do not tag novelty or claim importance.
4. Label structure strictly using `element_type` (`system`, `component`, `component_group`, `structural_feature`, `other`).
5. Separate components from materials, properties, functions, and benefits (recording eliminated candidates in `excluded_concepts`).
6. Preserve cycle-free `parent_element_id` hierarchy.
7. Normalize Turkish technical terminology.
8. Merge equivalent/synonymous terms into `canonical_name` + `merged_terms`.
9. Preserve alternative realizations in `alternatives`.
10. Separate the current invention from prior art.
11. Preserve multi-document `SourceEvidence` with verbatim `quote`.
12. Never invent unsupported components; flag uncertainty in `extraction_notes`.

**Empirical strengths of `v1`:** Zero hallucinations (`100%` source-supported across Experiments A & B), `100%` mechanically verified quotes, and valid hierarchies.

**Empirical failure modes of `v1` (identified in Phases 2.2.1 & 2.3):**
- Over-specific BBF phrasing carried into `canonical_name` (`19/21` non-exact TPs in Exp A; `23/27` in Exp B).
- Rigid Rule 10 excluded conventional components participating in the invention (`7` excluded expert elements in Exp A, `4` in Exp B).
- Rigid Rule 5 excluded referenceable spatial cavities, optical planes, and material-implied physical parts (some recovered visually in Exp B, one cavity still excluded in both runs).
- Unlabeled CAD features and distinct component instances were sometimes missed or merged (e.g., paired mirrors merged into a single generic noun in text-only Exp A).
- Alternative shapes and arrow-color-grouped fasteners were split into redundant sibling elements (`4` redundant in Exp A, `6` in Exp B).

---

## 3. Prompt v2 — Rule-by-Rule Evolution & Rationale

Prompt `v2` was developed strictly as **generalizable patent-engineering principles** applicable across domains (aviation, defense, and general engineering), organized into 11 rules plus a 10-step internal decision checklist.

| Rule Topic | Prompt v1 | Prompt v2 Revision | Empirical Motivation | Risk / Trade-off |
|---|---|---|---|---|
| **BBF decomposition** | Rule 1–2 | Rule 1: also explicitly excludes problem/solution prose blocks | Effective baseline | Low |
| **Patent naming & abstraction** | Rule 7 (generic normalization) | Rule 2: drop non-essential shape/material/direction/application adjectives and literal English transliterations; retain specifics in `merged_terms`/`alternatives`/`extraction_notes` | Most semantic TPs failed exact match solely due to modifiers | Over-broadening if modifier carries identity |
| **Distinct component instances** | Implicit | Rule 3 (new): keep physically/functionally distinct instances separate with qualifiers (`Birinci`/`İkinci`, `Ana`/`Yardımcı`, `Birincil`/`İkincil`) when supported; do not split identical repeats | Paired mirrors/halves merged or inconsistently named | Risk of inventing distinctions |
| **Conventional components vs. prior art** | Rules 3 & 10 (rigid) | Rule 4: include conventional components participating in the disclosed invention; exclude only prior-art-only comparison or alternative prior-art designs | Reduced over-exclusion of system-context parts | Borderline external objects (e.g., payloads) still ambiguous |
| **Geometric / optical features** | Rule 5 (excluded non-physical) | Rule 5 (new): recognize referenceable non-physical features (`boşluk`, `açıklık`, `kanal`, `hazne`, `uzantı`, `flanş`, `zemin`, `yüzey`, `ara görüntü düzlemi`) as `structural_feature`/`other`; avoid trivial coordinates/dimensions | Recovered a previously excluded cavity feature (`Boşluk`) | Could introduce noisy abstract regions if unconstrained |
| **Materials vs. material-based parts** | Rule 5 (combined) | Rule 6: bare material names/properties/benefits remain excluded, but physically established material-based structural members are extracted under generic names without inventing functions | Recovered physical elastomeric bushings clearly distinguishable from bare material references | Medium |
| **Visual feature extraction** | None (text-only) | Rule 7 (new): treat technical drawings/CAD/schematics as primary evidence; extract unlabeled salient features; never infer hidden parts, ref numbers, or split by arrow colors | Addressed unlabeled CAD features and color-coded fastener splits | Subtle small features (e.g., recessed tool sockets) may still be missed |
| **Hierarchy & decomposition** | Rules 4 & 6 | Rule 8: keeps identical 5 `element_type` values; discourages micro-detail or annotation-driven over-splitting | Maintained clean cycle-free trees | Low |
| **Alternative embodiments** | Rule 9 | Rule 9: explicitly distinguishes coexisting components from alternative realizations unified under one generic unsur + `alternatives` | Slashed redundant sibling elements `6 → 2` (Dev) and `0` (Held-out) | **Observed regression:** over-merging a channel alternative into an opening's `alternatives` |
| **Redundancy prevention** | Rule 8 | Rule 10: explicit cross-document and cross-image deduplication; coherent inventory over max count | Lowered Dev AI count `45 → 42` while raising Semantic TP `27 → 28` | Low |
| **Evidence & scope boundary** | Rules 11–12 | Rule 11: explicitly covers `text`, `visual`, and `combined` evidence; prohibits `Tanım`, claims, novelty/inventive-step assessments | Zero unsupported/hallucinated elements across all 4 experiments | Minor cross-doc `combined` attribution mismatch observed once in Exp D |
| **Internal decision process** | None | Added 10-step internal checklist (explicitly forbids chain-of-thought text; JSON output only) | Structured pre-output consistency pass | Slight input-token increase |

---

## 4. Observed Regressions & Trade-Offs Introduced by Prompt v2

1. **Alternative-embodiment over-merging (Dev patent `P0257`):** Following source wording stating that an exit opening may alternatively be shaped as a flow-guiding channel, Prompt `v2` Rule 9 caused the model to merge the channel into the opening's `alternatives` list instead of emitting it as a separate `Kanal` element. Under strict 1-to-1 matching, this cost 1 semantic TP versus Experiment B.
2. **Residual modifiers remain:** Even with Rule 2, the model occasionally retains functional qualifiers (e.g., specifying adjustment/alignment roles before generic nouns) — a gap better solved by **Phase 3 RAG terminology lookup** against historical TUSAŞ patent terms rather than aggressive prompt rules.
3. **Subtle unlabeled CAD features & system-boundary omissions:** Certain unlabeled features described incidentally inside a parent's `visual_observation` (e.g., an elongated upper mounting arm) were still not always promoted to standalone elements, and borderline external objects (e.g., a supported payload) remained excluded.
4. **Excluded-concept terminology drift:** One excluded background sensor shifted back from a natural Turkish term (Exp B) to the source English term inside `excluded_concepts` (Exp C).

---

## 5. Generalization vs. Overfitting Safeguards

Because `P0257`, `P0485`, and `P0271` informed the design of Prompt `v2`, strict separation was enforced:

- **Zero patent-specific leakage in runtime prompt:** `unsur_extraction_v2.md` contains **no** patent IDs (`P0257`, `P0485`, `P0271`, `P0209`, `P0262`), reference numbers (`(11)`, `(105)`, `(801)`, etc.), memorized expert Unsur lists, or mandatory terminology substitution tables.
- **Automated guard test:** `tests/unit/evaluation/test_phase2_4_prompt_v2.py` (`test_v2_contains_no_development_patent_identifiers_or_answers`) enforces this invariant continuously.
- **Independent held-out freeze:** Prompt `v2` was frozen before inspecting any Experiment D results (`P0209`, `P0262`) and verified unchanged via SHA-256 before and after evaluation.
- **Non-prompt hygiene item identified for Phase 3:** Update `_VISUAL_EVIDENCE_FORMAT_NOTE` in `packages/prompts/unsur_extraction.py` to instruct the model not to pair a text quote from Document A with an `image_id` from Document B inside one `combined` evidence record (emit separate `text` and `visual` items instead).
