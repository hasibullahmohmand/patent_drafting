# Evaluation protocol (draft, 2026-12-31)

## 1. Frozen final pilot benchmark

- **Scope.** All six DaVinci cases chosen for the pilot (four former development and two former held-out cases) are frozen as the final pilot benchmark. The case codes live only in the ignored `data/experiments/splits/` files, never in tracked code, docs or tests.
- **Development material.** Prompts, budgets, checks and retrieval settings are developed only on:
  - synthetic cases (`synthetic_pilot_v1`, codes P9101–P9104);
  - non-benchmark cases, which must be evidence-grounded and outside the six families.
- **No tuning on the benchmark.** No prompt or threshold may be tuned on benchmark outputs. A benchmark run happens once per frozen configuration and is reported as such.
- **Leakage policy for every benchmark case:**
  - the case's own family and the other five benchmark families are excluded from retrieval;
  - exact duplicates are excluded;
  - near-duplicates (5-shingle Jaccard ≥ 0.8) are listed for review and excluded only when confirmed (`build_policy(..., confirmed_near_duplicates=...)`). High similarity alone is not leakage, because legitimate historical definitions of common elements can be close.
  - Final patent documents are never generation inputs.

## 2. Prior exposure of the benchmark cases (before freezing)

| Stage | What touched the cases | Model outputs? |
|---|---|---|
| Phase 2 retrieval pilot | 99 retrieval queries, 2,372 candidate rows, 142 auto-generated reference elements, lexical baseline runs | No LLM |
| Extraction dry run | model-input exports only | No outputs |
| Annotation pilot v1 | 24 queries in the annotation workbook | No LLM |
| `real_data_prep` | leakage dry run (lexical), adapter block check | No LLM; external call blocked before the network |
| Developer audits | one CSV sample row and structural information printed in a local session | n/a |

No LLM has processed benchmark content. External calls on corporate data are blocked, and there is no local LLM. Retrieval settings were chosen partly on Phase 2 weak labels that include these cases. That is a known optimistic bias for the retrieval numbers and must be stated whenever they are reported.

## 3. Judges

- **Super VL judge.** Scores from `nvidia/nemotron-3.5-super-vl:free` in the model comparison are provisional (`llm_judge_not_ground_truth`).
- **Independent judge.** It must come from a different family from the generator. The candidate is `particle-ai/particle-1:free`, validated by `evaluation/experiments/judge_validation.py`, which measures:
  - parse rate and evidence validity;
  - repeat agreement;
  - detection of planted defects.
  A judge is never scored on its own outputs.
- **Human calibration (planned).** A reviewer scores a stratified sample of judged items on the same rubric. Agreement is reported as weighted Cohen's kappa per criterion, together with the judge's bias (mean judge score minus mean human score). Until then all judge numbers stay provisional. No human or expert labels may be fabricated.

## 4. Separation

- **Production drafting** (`graphs/drafting/e2e.py`) has no judge and writes no scores.
- **Evaluation** (comparison, judge validation, rescoring) reads saved outputs and writes under `data/experiments/`.
- **Deterministic checks** are structural, not quality measures.
