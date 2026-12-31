# Phase 4: end-to-end drafting workflow (demo)

Status: working on synthetic inputs with a free external model, 2026-12-31. Not yet evaluated against expert labels.

## Workflow (production path)

`graphs/drafting/e2e.py` implements the workflow as a LangGraph `StateGraph`:

```
invention_analysis -> element_extraction -> contextual_rag -> element_approval -> definition_alternatives
-> definition_selection -> claims_generation -> specification_generation -> critic -> [revision x1] -> finalize
```

| Step | Kind | Module | Prompt version |
|---|---|---|---|
| invention_analysis | deterministic: input-role check, section split, prior-art text, advantages, invention text | `graphs/drafting/e2e_checks.py` | n/a |
| element_extraction | LLM, no definitions | `agents/element_extraction.py` | `element_extraction.v1` |
| contextual_rag | BGE-M3 dense + BM25 + exact name (`R5_context_fusion`), leakage-filtered | `rag/retrieval/*` | n/a |
| element_approval | `interrupt` (human), `auto` (labelled `auto_policy:not_human_reviewed`), `oracle` (synthetic gold) | `e2e.py` | n/a |
| definition_alternatives | LLM. Covers approved elements only, with general knowledge (retrieved IDs) and case facts (verbatim evidence) kept apart. Produces D1 general, D2 case, D3 combined. | `agents/definition_alternatives.py` | `definition_alternatives.v1` |
| definition_selection | `interrupt` (human choice or edit) or `ai_recommendation` (labelled `ai_recommendation:not_expert_reviewed`) | `e2e.py` | n/a |
| claims_generation | LLM, baseline without claims RAG (`style_examples` hook reserved) | `agents/claims.py` | `claims.v2` |
| specification_generation | LLM, Turkish sections | `agents/specification.py` | `specification.v2` |
| critic | LLM; severity, category, target, problem, suggestion, evidence; also receives the failed deterministic checks | `agents/critic.py` | `critic.v2` |
| revision | at most one iteration; claims and/or specification | `e2e.py` | `+rev1` |

Deterministic checks run after claims and the specification. They cover:
- numbering and dependencies;
- Turkish claim form;
- single-sentence claims;
- approved elements claimed;
- reference numerals;
- no prior-art components in claims;
- required sections;
- reference list;
- terms described.

They are structural checks, not quality scores.

**Separation from evaluation.** The workflow has no judge and writes no scores. Judge validation (`evaluation/experiments/judge_validation.py`) and model comparison read saved outputs only.

## Token optimisation (implemented and measured)

| Measure | Implementation |
|---|---|
| Extraction separated from definitions | `element_extraction.v1` returns elements, features, relations and prior art only |
| Definitions only for approved elements | One call covering all approved elements |
| Compact JSON, no explanations | All prompts; reasons limited to 20 words, critic text to 30 words per field, at most 8 issues |
| Reasoning effort | Configurable per agent. Default `low`; `off` for extraction and definitions (see probe below). |
| Task budgets | `DEFAULT_BUDGETS`, set from observed usage plus margin |
| Truncation check | `finish_reason == "length"` or unparseable output leads to one retry at double the budget, recorded in `attempts` |
| Only necessary context | Retrieved top 3 per element for definitions. Claims get approved terms, definitions, relations, features and invention text. The critic gets the invention text plus failed checks. |
| Caching | `models/cache.py`: model outputs keyed by model, parameters, prompt version and input; only complete outputs are stored. `rag/retrieval/dense_cache.py`: corpus and query vectors, with the encoder loaded only on a miss. |
| Critic revision | Limited to one iteration (`E2EConfig.max_revisions <= 1`) |

**Reasoning probe.** Extraction on synthetic P9101 with Nemotron 3 Ultra was run with reasoning disabled. It produced 683 output tokens in 4.0 s, against 2,653 tokens (2,091 of them reasoning) in 14.9 s at effort `low`. The four elements and the verbatim evidence were the same. This is a single sample, saved in `data/demo/reasoning_probe_20261231/`.

## Live runs: `nvidia/nemotron-3-ultra-550b-a55b:free`, synthetic cases, $0

Token counts include failed or truncated attempts. "Budget retries" counts doubled-budget retries.

| Run | Case | Calls | Output tokens (reasoning) | Budget retries | Revision | Wall time |
|---|---|---|---|---|---|---|
| v1 prompts, all agents at `low` (`e2e_20261231_092648`) | P9101 | 5 | 22,889 (18,436) | 2 | no | 159 s |
| v2 prompts, per-agent reasoning (`e2e_20261231_093629`) | P9101 | 7 | 12,118 (7,599) | 0 | yes | 104 s |
| | P9102 | 6 | 8,894 (5,366) | 0 | yes (specification) | 66 s |
| | P9103 | 5 | 14,052 (10,857) | 1 (claims) | no | 104 s |
| | P9104 | 7 | 18,713 (14,859) | 1 (claims revision) | yes | 125 s |

### Observed quality on the v1 run (why v2 exists)

The critic passed this draft and the v1 checks did not flag it:
- Claim 1's preamble listed the prior-art components (metal braket, kauçuk takoz, yay paketi, sabitleme cıvatası) as parts of the system.
- The dependent claims added unsupported features: "önceden belirlenmiş bir mesafe", "verileri dışarıya aktaran", "yatayda hareket edebilen".
- The dependent-claim subject was an element instead of the system.
- Suffixes were placed after the numeral ("plaka (1)'nın").

v2 changes:
- The prompts forbid all of the above and receive the invention's own text as the support source.
- The critic checks every feature against that text.
- New checks: `prior_art_absent_from_claims`, `dependent_claims_turkish_form`, `no_suffix_after_reference_numeral` and `each_claim_single_sentence`.
- The retrieval query now removes other elements' names and the reference numerals. Before this change the synonym `ivmeölçer` was missing from the top 5 for "ivme sensörü"; with v2 it is ranked 3rd.

### Observed on v2

- **Critic.** It found real unsupported content:
  - P9101: "taşıyıcı plaka (1) ölçen".
  - P9104: "akışı düzenleyen", plus added positions in the description.
  It drove one revision in three of the four cases.
- **Checks.** Rerunning the tightened checks offline on the saved outputs (`rechecks_checks_v2.json`) gave 17/17 for P9101 and P9102. Two flags remain:
  - P9103: "mekanik gösterge" is mentioned in an advantage sentence. This is a legitimate contrast; the flag is a reviewer hint.
  - P9104: claim 1 is split into two sentences ("… içerir. Ayrıca …"). This is a real defect that the critic did not report.
- **Remaining issues for review:**
  - In P9102, claim 1 contains "yuvaya geçen ve geri çekilebilen". This phrase comes from the retrieved general definition, via the AI-selected combined definition D3, and not from the invention text. A human definition-selection checkpoint is needed for exactly this.
  - In P9101, one dependent claim repeats a feature of claim 1, and there is a typo ("kaydetmesidır").
  - In P9103, auto-approval accepted "mıknatıs". It is in the text (inside the şamandıra) but not in the synthetic gold list.
- **Not a quality measurement.** None of this is a quality score. Only synthetic cases were used, with no expert review.

## Running

```
cd packages
HF_HOME=../data/models/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ARIES_ALLOW_EXTERNAL_CALLS=1 \
  python -m graphs.drafting.run_e2e --cases synthetic:P9101,synthetic:P9102 \
  [--reasoning-effort low] [--reasoning-by-agent element_extraction=off,definition_alternatives=off] [--lexical-only] [--no-cache]
```

- Only `synthetic` cases are accepted.
- The model must be an explicit `:free` ID listed with zero price; there are no routers, aliases or paid fallbacks.
- Output goes to `data/demo/e2e_<stamp>/` (ignored by git). It contains:
  - `workflow_<case>.json`: every step's output, the calls and their attempts;
  - `draft_<case>.txt`;
  - `report.html`: a static local page with the step-by-step view plus saved model-comparison metrics;
  - `config.json`;
  - local traces: `spans.jsonl`, `traces.jsonl`, `events.jsonl`.
- Human checkpoints: `E2EConfig(element_policy="interrupt", selection_policy="interrupt")`. Resume with:
  - `Command(resume={"approved": [...], "terms": {...}})` for element approval;
  - `Command(resume={"choices": {...}, "edits": {...}})` for definition selection.
  `tests/test_e2e_workflow.py` exercises both.

## Judge candidate validation (separate from drafting)

`python -m evaluation.experiments.judge_validation --judge particle-ai/particle-1:free`

- **Inputs.** It scores saved smoke outputs from Nemotron 3 Ultra, Super VL and GLM 5.3; Particle-1's own output is skipped to avoid self-preference. Each output is scored twice, for stability.
- **Perturbations.** Each output also gets three planted defects: a prior-art element injected, a hallucinated element, and unsupported definitions.
- **Measures.** Parse rate, evidence-valid rate, repeat agreement, and perturbation detection rate.
- **Retries.** Upstream 429s are retried on the same model only.
- **Status of results.** The results are `llm_judge_not_ground_truth`. Passing this check does not replace human calibration.
- **First attempt.** It hit Particle AI "fleet_capacity_exhausted" 429s and was stopped. It is preserved as `particle-ai_20261231_093732_STOPPED_upstream_429`.

## Not done yet

- Claims RAG: no permitted historical claims corpus has been identified.
- Web UI over the workflow view.
- Expert review of drafts.
- Runs on real data: corporate cases stay local, and no local LLM is available.
