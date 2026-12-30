# Phase 3: Ground Truth, Local Evaluation and the First Graph Slice (2026-12-30)

Phase 3 has three parts:

- **3A** prepares a human annotation pilot.
- **3B** adds development-only evaluation infrastructure based on LangChain callbacks and LangGraph events.
- **3C** implements the first vertical slice of the drafting workflow as a LangGraph graph, with a deterministic fake model and an OpenRouter adapter.

**Nothing in this phase is ground truth or a model-quality result.**
- The annotation workbook is empty until experts fill it in.
- The synthetic pilot runs use a deterministic fake model and only check the pipeline.
- No external model call has been made.

The architecture is the research contribution. It stays multi-agent, with a human review step after extraction and after definitions, and with two separate definition branches:
- **General technical knowledge** comes only from retrieved historical patents.
- **Case-specific knowledge** comes only from the current invention's disclosure form or research report.

Single-branch and no-retrieval variants exist only as architecture-ablation arms.

## 1. Privacy and safety rules (enforced in code)

| Rule | Where |
| --- | --- |
| No LangSmith, hosted tracing or telemetry. Every graph build refuses to start if `LANGSMITH_TRACING`, `LANGCHAIN_TRACING_V2` or a LangSmith/LangChain API key is set. | `evaluation/tracing/guard.py`, `graphs/drafting/graph.py` |
| Traces, spans and events are written only to local JSONL files under the experiment directory. | `evaluation/tracing/recorder.py`, `events.py` |
| External calls need all of the following, checked in this order: a `data_classification` of `synthetic` or `public_authorized`; `ARIES_ALLOW_EXTERNAL_CALLS=1` in the process environment; and `OPENROUTER_API_KEY` in the ignored `.env` file. | `models/openrouter.py` |
| Local case inputs are always classified `corporate_confidential`, so the OpenRouter adapter refuses them. | `graphs/drafting/sources.py` |
| Only explicit `vendor/model` IDs are accepted. `~` aliases, `-latest` IDs and `openrouter/*` routers are rejected. Requests are sent with `provider.allow_fallbacks=false` and `require_parameters=true`. A response from a different model raises `ModelMismatchError`. Parse failures are retried with the same model only. | `models/openrouter.py`, `graphs/drafting/nodes.py` |
| The API key is read at call time and never logged or stored in traces. A test checks this. | `models/env.py`, `tests/test_models_tracing.py` |
| The experiment runner refuses external arms unless `allow_external` is set. `--estimate-only` replays prompts locally. | `evaluation/experiments/agent_experiment.py` |
| Final patents (claims and specification) are reference-only and never accepted as graph input. Intake also blocks inputs that match PII patterns. | `graphs/drafting/nodes.py`, `evaluation/validators.py` |
| All outputs go under `data/` (ignored by Git). `.env` is ignored; `.env.example` lists key names only. | `.gitignore`, `.env.example` |

## 2. Phase 3C: model interface and graph

The workflow slice is:

```
document_intake → suggest_elements → review_elements → contextual_rag → element_definitions → review_definitions
```

### 2.1 Models

| Component | File |
| --- | --- |
| Explicit `ModelSpec`, data classifications and policy errors | `packages/models/base.py` |
| `DeterministicFakeChatModel` (LangChain `BaseChatModel`). Responses come from a responder keyed on `prompt_version`, and usage metadata is reported. | `packages/models/fake.py` |
| `OpenRouterChatModel` (LangChain `BaseChatModel`, stdlib HTTP, injectable transport for tests) | `packages/models/openrouter.py` |
| `build_chat_model(spec)`: no implicit defaults or fallbacks | `packages/models/factory.py` |
| Verified candidate catalog | `packages/models/catalog.py` |

### 2.2 Graph

| Component | File |
| --- | --- |
| State, with a separate key per entity and reserved keys for claims, critique, paraphrases and specification | `packages/graphs/drafting/state.py` |
| Explicit run configuration, recorded with every arm | `packages/graphs/drafting/config.py` |
| Case sources: sanitized local inputs (always corporate) and in-memory synthetic cases | `packages/graphs/drafting/sources.py` |
| Node functions (details below) | `packages/graphs/drafting/nodes.py` |
| `build_drafting_graph` (full slice; later stages attach through `extra_nodes`) and `build_single_node_graph` (one agent alone, for oracle-input evaluation) | `packages/graphs/drafting/graph.py` |
| LangChain retriever bound to a case, so own-family results are excluded by construction | `packages/rag/retrieval/langchain_retriever.py` |
| Two-branch definition prompts, plus the single-branch and parametric ablation prompts | `packages/agents/element_definitions.py` |
| Minimal extraction prompt variant for prompt ablation. The `v1` prompt is unchanged. | `packages/agents/element_suggestions.py` |

How the nodes behave:
- Review nodes use `interrupt()` and resume with `Command(resume=...)`.
- Each review node supports three policies:
  - `interrupt`: a human reviewer.
  - `auto_approve`: recorded as `auto_policy:not_expert_reviewed`.
  - `oracle`: recorded as `oracle:<source>`.

### 2.3 OpenRouter candidates

Verified against the public OpenRouter model catalog on 2026-12-30. The snapshot is stored at `data/experiments/model_catalog/openrouter_models_20261230.json`. Prices are USD per million tokens.

| Candidate | Model ID | Input modalities | Input $/M | Output $/M | Context |
| --- | --- | --- | --- | --- | --- |
| NVIDIA Nemotron 3 Ultra 550B-A55B | `nvidia/nemotron-3-ultra-550b-a55b` | text | 0.30 | 1.20 | 262,144 |
| Z.ai GLM 5.3 | `z-ai/glm-5.3` | text | 0.077 | 1.554 | 1,048,576 |
| Gemma 4 31B | `google/gemma-4-31b-it` | image, text, video | 0.087 | 0.146 | 262,144 |
| Gemma 4 26B-A4B | `google/gemma-4-26b-a4b-it` | image, text, video | 0.045 | 0.221 | 262,144 |
| NVIDIA Nemotron 3.5 Super VL | `nvidia/nemotron-3.5-super-vl` | text, image, video | 0.15 | 0.47 | 1,048,576 |

All five list support for `seed`, `temperature`, `response_format` and structured outputs. The `:free` variants are not used, because their availability and rate limits change.

## 3. Phase 3B: local evaluation

### 3.1 Traces and spans

`TraceRecorder` together with `LocalTraceCallbackHandler` turns LangChain and LangGraph runs into spans. Span kinds are `graph`, `node`, `chain`, `llm`, `retriever`, `validator` and `judge`.

Each span records:
- the parent span
- the node name
- the model ID and provider
- the prompt version and attempt number
- a hash and preview of the input, and a preview of the output
- latency
- token usage and cost (when the provider reports them)
- an error class (`parse_error`, `policy_blocked`, `model_mismatch`, `leakage_violation`, `interrupted`, and so on)

Validator and judge results are emitted as custom events and become child spans of their node. `stream_with_events` writes the LangGraph `updates` and `tasks` streams to `events.jsonl`.

### 3.2 Deterministic validators (`evaluation/validators.py`)

| Stage | Checks |
| --- | --- |
| Intake | Input role, PII patterns, empty input |
| Extraction | Evidence is verbatim, reference numbers are explicit, no duplicates, no prior-art overlap |
| Retrieval | No own-family or held-out duplicates, at most k results |
| General branch | Only retrieved candidates are cited; a source is given or "none" is declared; no transfer of specific details (warning); no leak from the case-specific branch |
| Case-specific branch | Evidence comes from the current invention; no text leaked from historical patents |

### 3.3 LLM-as-a-judge (`evaluation/judge.py`)

- Versioned rubrics:
  - `element_extraction.v1`
  - `definition_general.v1`
  - `definition_case_specific.v1`
  - `retrieval_relevance.v1` (0/1/2)
- Each score needs evidence quoted verbatim from the material or the output; scores with non-verbatim evidence are marked invalid.
- Results are labelled `llm_judge_not_ground_truth`.
- The judge model is configured explicitly, and judge calls follow the same external-call rules as the agents.

### 3.4 Experiments (`evaluation/experiments/agent_experiment.py`, CLI `evaluation/experiments/agents.py`)

**Experiment types.** There are four separate types. `validate_single_factor` rejects an experiment whose arms differ outside the factor group of its type:

| Type | Factor group (the only fields arms may vary) |
| --- | --- |
| `model_comparison` | `extraction_model`, `definition_model` |
| `prompt_ablation` | prompt versions |
| `retrieval_ablation` | `retrieval_method`, `query_variant`, `retrieval_k`, `definition_candidates`, `use_retrieval` |
| `architecture_ablation` | `architecture`, `use_retrieval` |

**Modes.**
- `end_to_end`: the full graph, with auto-approved reviews.
- `oracle_input`: each agent runs alone in a single-node graph on gold inputs:
  - **Extraction:** intake output.
  - **Retrieval:** gold elements.
  - **Definitions:** gold elements and candidate lists that include every gold-relevant definition, padded with the method's own non-relevant results.

**Propagation.** `propagation.jsonl` reports `oracle − end_to_end` deltas per case. A positive delta estimates the error that comes from upstream nodes.

**Metrics** (`evaluation/agent_eval.py`):

| Agent | Metrics |
| --- | --- |
| Extraction | P/R/F1 with aliases, prior-art leaks, research-feature confusion, reference accuracy |
| Retrieval | Recall@10, nDCG@10 and Hit@10 against graded relevance; no-match elements are counted |
| Definitions | No-match accuracy, precision of cited relevant sources, forbidden-detail transfer, concept and fact coverage (keyword proxies, marked `_proxy`) |
| All agents | Validator pass rates, latency, tokens, cost |

**Outputs**, written to `data/experiments/agents/<type>/<preset>_<timestamp>/`:
- `config.json`, `results.jsonl`, `propagation.jsonl`
- `traces.jsonl`, `spans.jsonl`, `events.jsonl`
- `metrics_summary.json`, including runtime
- `evaluation_report.xlsx`, with sheets: summary, per-case metrics, propagation, validator failures, judge scores, errors, traces, spans

### 3.5 Synthetic pilot (infrastructure check only)

**Data.** `evaluation/benchmarks/synthetic_cases.py` (`synthetic_pilot_v1`) holds:
- four invented Turkish cases (three disclosure forms, one research report)
- gold elements with aliases
- prior-art distractors
- a 30-definition synthetic knowledge base containing own-family entries, a synonym pair and a no-match element
- graded relevance labels

**Fake models.** The `oracle` fake model answers correctly. The `noisy` fake model injects known errors:
- a dropped element and a prior-art element
- non-verbatim evidence and reference "99"
- an unknown cited ID
- a "3 mm aluminium" transfer into the general branch
- historical text in the case-specific branch

Runs on 2026-12-30 used all four synthetic cases and both modes (`python -m evaluation.experiments.agents --preset <name>`). Every run finished with 0 runner errors and every trace had status `ok`.

| Preset | What it showed |
| --- | --- |
| `fake_model_comparison` | Oracle fake: extraction F1 1.0, 0 validator failures. Noisy fake: F1 0.75, prior-art leaks, cited-source precision 0.5, forbidden transfers detected. Every injected error was detected: the dropped element by recall, all others by validators. |
| `fake_prompt_ablation` | Prompt-version plumbing works for both arms (`v1`, `v1_minimal`). A fake model cannot show real prompt effects. |
| `fake_retrieval_ablation` | Real lexical retrieval over the synthetic knowledge base. nDCG@10 for R1 0.667, R2 BM25 (A) 0.875, R5 lexical (A) 0.917, R5 lexical (E) 0.853. Synthetic knowledge base only. |
| `fake_architecture_ablation` | Each arm's validators behave as designed. In single-branch output, case-specific details leak into the general text and are flagged. In the parametric (no-retrieval) arm, general definitions without sources are flagged. The fake output is constructed, so this is not evidence about real models. |

**Known behaviour.** Lexical retrieval misses the synonym "ivmeölçer" for "ivme sensörü". The general branch therefore declares no suitable candidate. This motivates the planned dense and hybrid pilot runs.

### 3.6 Cost estimate for the first OpenRouter model comparison

Estimate only, computed locally with no network call:

```
python -m evaluation.experiments.agents --preset openrouter_model_comparison --estimate-only
```

- **Setup:** 5 models, 4 synthetic cases, both modes, 70 calls per model.
- **Token assumption:** about 38k input tokens per model, at 3 characters per token.
- **Total:** about USD 0.11 typical, or USD 0.54 worst case (every call using `max_tokens` = 2,048).
- **Per model, typical / worst case (USD):**
  - Nemotron 3 Ultra: 0.041 / 0.184
  - GLM 5.3: 0.041 / 0.226
  - Gemma 4 31B: 0.007 / 0.024
  - Gemma 4 26B-A4B: 0.007 / 0.033
  - Nemotron 3.5 Super VL: 0.017 / 0.073
- **Caveat:** reasoning tokens and different numbers of extracted elements change real costs.

**Not run.** It needs explicit approval, `.env` with `OPENROUTER_API_KEY`, `ARIES_ALLOW_EXTERNAL_CALLS=1` and `--allow-external`.

## 4. Phase 3A: ground-truth annotation pilot

**Builder.** `evaluation/annotation/ground_truth_pilot.py`, with CLI `python -m evaluation.annotation.build_pilot build|import`.

**Audit of existing inputs** (counts only; full report in `data/annotation/ground_truth_pilot_v1/audit_report_v1.md`):

| Input | Counts |
| --- | --- |
| Pilot queries | 99 over 6 cases: 55 with a cross-family exact-name hit, 44 without. 75 use case-level explanations and 24 element-specific ones. |
| Query elements | Taken from the auto-generated reference list as a proxy for approved elements. |
| Candidate CSV | 2,372 rows for 99 queries, 0 graded. Kept unchanged, but not blinded (method:rank is visible). |
| Reference elements | 142 over 10 cases, all `auto_generated_unverified`: matched_name 68, excel_only 53, patent_only 21. |
| Weak-label benchmark | 300 queries, unchanged, kept as a separate diagnostic. |
| Dense/hybrid pilot runs | Not available (see §3.5 of the Phase 2 checkpoint). |

**Pilot v1:**
- **Sample:** 24 of the 99 queries, stratified by case and by exact-name-hit profile (12 and 12). All 6 cases are covered.
- **Candidate pool:** up to 12 candidates per query, 288 items in total. Candidates are pooled by rank interleaving from R1, R2 BM25 (A, E) and R5 lexical (A, E), deduplicated, and shuffled with seed 42.
- **Blinding:** every item gets an opaque `item_id`. Methods, ranks, scores, specificity flags and name-relation hints are stored only in `_key/annotation_key_v1.jsonl`.
- **Name relations (hidden hints):** 74 exact same name (potential hard negatives), 81 partial name overlap, 133 different name (potential synonyms or no-match).
- **Determinism:** a rebuild produced a byte-identical key.

**Workbook sheets.** Each entity has its own sheet. Input cells are yellow. List fields use dropdowns, and empty means "not judged":

| Sheet | What annotators record |
| --- | --- |
| `queries` | A query-level no-match judgement |
| `retrieval_relevance` | Grade 0/1/2, a name relation (same name same concept, same name different concept, different name equivalent, related, unrelated) and a knowledge scope |
| `general_knowledge` | A gold general definition, cited items, or "no general definition possible" |
| `case_specific_knowledge` | A gold description plus evidence from the disclosure form or research report |
| `reference_elements` | The 142 elements: accept, reject or edit, plus canonical name, aliases, type and the name and reference used in the disclosure form |
| `reference_evidence` | Evidence quotes; final-patent quotes are marked reference-only |
| `research_features` | Feature decisions for the sampled cases |
| `extracted_elements` | Schema only; no real-data model run exists yet |
| `approved_elements` | Schema only; never filled automatically |
| `reference_documents` | Pointers to final patents only, with no text |

**Importer.** It reads only filled cells and rejects grades outside 0–2 and rows without an annotator. It writes `human_qrels_v1.json` and condensed-list metrics per method, computed on the judged pool, where unjudged items are excluded rather than counted as 0.

**Version 1.1.** Run notebook 01 with `USE_PILOT_QUERIES` enabled, then build a new version directory with `--extra-run-dir <colab pilot_runs>` to add dense and hybrid candidates. Do not overwrite v1 after annotation has started.

## 5. Tests

`python -m pytest -q` in `packages/` gives **108 passed** (75 existing plus 33 new). The new tests are offline and synthetic:
- `tests/test_models_tracing.py`
- `tests/test_drafting_graph.py`
- `tests/test_experiments_annotation.py`

They cover:
- **OpenRouter adapter** (with injected transport): refusal of corporate data, kill switch, missing key, alias and router rejection, no fallbacks, model mismatch, the key never written to traces, `.env` parsing.
- **Tracing:** parent-child links, model ID, prompt version, attempt, token usage.
- **Graph:**
  - interrupt and resume, auto and oracle policies
  - leakage exclusion
  - two separate branches, single-branch and parametric arms
  - final-patent and PII blocking at intake
  - parse-error retry
  - detection of the noisy model's errors
  - single-node graphs
- **Judge:** verbatim-evidence rule.
- **Experiments:** single-factor validation, refusal of external arms, offline estimate, output files and propagation.
- **Excel:** truncation of long cells.
- **Annotation pilot:** blinding, determinism, overwrite refusal, importer handling of empty and invalid cells.

## 6. Limitations

- **Synthetic pilot.** The cases are small, written by the developer, and scored with keyword proxies. They check plumbing and validator sensitivity, not model quality.
- **Tokens.** The fake model's whitespace token counts are not real BPE counts. Cost estimates use a characters-per-token heuristic.
- **Model-mismatch check.** It compares the returned model ID exactly, up to `:`. If a provider returns a dated variant ID, the call fails loudly instead of being accepted silently. Review this after the first real call.
- **Auto-approved reviews** in end-to-end runs stand in for experts. They are labelled as such and are not expert decisions.
- **Images.** The image path (conditions B and D) is implemented in the adapter, but the synthetic pilot is text-only.
- **Real-data experiments** wait for the expert-filled annotation pilot. Corporate inputs can only run locally, and no local model is available on this machine.

## 7. Next steps

1. Approve and run the OpenRouter model comparison on the synthetic pilot (§3.6). Review the traces and the cost.
2. Run the independent agent evaluations per model (extraction first), then the retrieval and architecture ablations with the best one or two models.
3. Have experts annotate `ground_truth_pilot_v1.xlsx`, import it, and compute human retrieval metrics. Keep these separate from the weak-label proxy.
4. Run notebook 01 with pilot queries and build pilot v1.1 with dense and hybrid candidates.
5. Add the claims, critic, paraphrase and specification agents as `extra_nodes`, keeping the same tracing and evaluation.
