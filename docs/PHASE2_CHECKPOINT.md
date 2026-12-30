# Phase 2 Checkpoint (2026-12-27)

Status snapshot taken when the project was paused. Phase 2 was committed on branch `ulku` (`6a52164`) after review. Section 3.5 was added on 2026-12-30 with the verified Colab dense-retrieval results; Phase 3 is described in [PHASE3_IMPLEMENTATION.md](PHASE3_IMPLEMENTATION.md).
Design, commands and limitations are in [PHASE2_EXPERIMENTS.md](PHASE2_EXPERIMENTS.md). This file records only progress.
All numbers below come from artifacts on disk under `data/` (ignored by Git). Case identifiers are omitted here on purpose.

## 1. Completed implementations

| Area | Files (new unless marked) |
| --- | --- |
| Domain models | `packages/domain/cases.py`, `packages/domain/elements.py` |
| Case document preparation | `packages/rag/documents/` (`archives.py`, `classification.py`, `docx_extractor.py`, `pdf_extractor.py`, `privacy.py`, `patent_reference_list.py`, `case_preparation.py`, `export_bundle.py`, `__main__.py`, `__init__.py`) |
| Retrieval | `packages/rag/retrieval/` (`text.py`, `corpus.py`, `lexical.py`, `dense.py`, `queries.py`, `specificity.py`, `__init__.py`) |
| Extraction | `packages/agents/element_suggestions.py` (**modified**: was an empty placeholder), `packages/agents/__init__.py`, `packages/models/qwen_vl.py`, `packages/models/__init__.py` |
| Evaluation | `packages/evaluation/retrieval_metrics.py`, `packages/evaluation/extraction_metrics.py`, `packages/evaluation/benchmarks/` (`weak_retrieval.py`, `pilot_cases.py`), `packages/evaluation/experiments/` (`retrieval_experiment.py`, `retrieval.py`, `extraction_experiment.py`, `extraction.py`) |
| Colab notebooks | `notebooks/colab/01_dense_retrieval_ablation.ipynb`, `notebooks/colab/02_multimodal_element_extraction.ipynb` (saved without outputs; notebook 01 was run in browser Colab on 2026-12-27, see §3.5; notebook 02 not run) |
| Tests | `packages/tests/test_documents.py`, `packages/tests/test_retrieval.py`, `packages/tests/test_extraction.py` (synthetic data only) |
| Packaging | `packages/pyproject.toml` (**modified**: packages `agents*`, `models*`; extras `documents`, `experiments`, `gpu`, `quantization`) |
| Documentation | `docs/PHASE2_EXPERIMENTS.md`, `docs/PHASE2_CHECKPOINT.md`; `README.md` and `docs/ARCHITECTURE.md` (**modified**: status tables) |

Phase 1 code (`domain/patent.py`, `rag/ingestion/`, `evaluation/data_quality.py`, …) is unchanged.

Fixes made late in the session (already covered by tests):
- BBF section labelling: invention cues are checked before prior-art cues ("…tekniğin bilinen durumundan farklı olan unsurları…" is the current invention).
- Reference-list parser: added the name-first layout ("Birincil ayna (1)", numeral possibly on its own line). One pilot final patent went from 0 to 10 parsed references; no other case changed.
- Tracked code, tests and docs contain only synthetic project codes and publication numbers. The organisation word list in `privacy.py` is generic. Re-running case preparation with it gave byte-identical outputs.

## 2. Tests

`python -m pytest -q` in `packages/`: **75 passed** (46 from Phase 1 plus 29 new), last run on 2026-12-27 (evening). Before Phase 2 work started: 46 passed.

## 3. Completed experiments and measured results

### 3.1 Case preparation (`data/processed/cases/`)

- **Inventory:** 174 files, 27 cases discovered.
- **Pilot:** 10 cases (6 case-study and 4 research-report cases) with 140 documents, of which 55 were processed. Extraction produced 7,661 text blocks (310 administrative blocks excluded), 417 images, 300 PDF pages (43 scanned or image-only pages, OCR deferred; 12 administrative pages), 43 research features and 16 model-input files, with 0 errors.
- **Privacy:** 76 pattern redactions; 20 person names collected and redacted case-wide. A pattern scan of model inputs found no e-mail, ID or IBAN matches.
- **Sanitized Colab bundle:** `data/exports/colab_bundle_v1/` (81 MB, 0 PII-pattern hits; holds 7,351 non-administrative blocks and 160 model-input images). Not uploaded anywhere.
- **EPO split workbook:** recorded as a separate resource only, not merged.
- **Raw archive and workbook checksums:** unchanged.

### 3.2 Reference elements (auto-generated, all `auto_generated_unverified`)

| Collection | matched_name | patent_only | excel_only |
| --- | --- | --- | --- |
| Case-study (6 cases) | 68 | 21 | 10 |
| Research-report (4 cases, no final patent in archive) | 0 | 0 | 43 |

### 3.3 Lexical retrieval baseline: `data/experiments/retrieval/lexical_baseline_seed42/` (re-run after the parser fix)

- **Weak-label proxy benchmark** (300 queries, seed 42). **Proxy only, not ground truth;** labels favour name matching by construction.

| Method | Variant | hit@1 | hit@10 | P@10 | R@10 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R1 exact name | name | 0.9933 | 0.9933 | 0.7557 | 0.5445 | 0.9933 | 0.9054 |
| R2 BM25 | A | 0.5400 | 0.9500 | 0.5070 | 0.4071 | 0.6992 | 0.6714 |
| R2 BM25 | B | 0.2100 | 0.6033 | 0.1473 | 0.2187 | 0.3163 | 0.2398 |
| R2 BM25 | C | 0.3800 | 0.7800 | 0.2810 | 0.2391 | 0.5101 | 0.3990 |
| R2 BM25 | D | 0.3467 | 0.7467 | 0.2420 | 0.2205 | 0.4777 | 0.3552 |
| R2 BM25 | E | 0.1700 | 0.4367 | 0.0970 | 0.1292 | 0.2442 | 0.1737 |
| R5 lexical (R1+R2 RRF) | A | 0.9933 | 0.9933 | 0.7533 | 0.5418 | 0.9933 | 0.9484 |
| R5 lexical | B | 0.9633 | 0.9933 | 0.6660 | 0.5231 | 0.9783 | 0.8523 |
| R5 lexical | C | 0.9700 | 0.9933 | 0.7087 | 0.5240 | 0.9817 | 0.8904 |
| R5 lexical | D | 0.9633 | 0.9933 | 0.7020 | 0.5231 | 0.9783 | 0.8823 |
| R5 lexical | E | 0.9267 | 0.9933 | 0.5727 | 0.4822 | 0.9600 | 0.7575 |

- **Pilot benchmark:** 99 queries. A pooled annotation file of 2,372 candidate rows was created; **human metrics are not available** because no expert grades exist yet.
- **Leakage:** pilot queries had a mean of 22.17 same-family definitions excluded; 554 cross-partition exact duplicates were excluded across 49 queries. Weak-label queries: mean 36.28 excluded, plus 400 duplicates across 20 queries.
- **Runtime:** about 1 minute on CPU in total (BM25 for variant E took 26 s).

### 3.4 Extraction dry run (inputs only, **no model output**): `data/experiments/extraction/dry_run_inputs_v1/`

26 requests were prepared (A 5, B 4, C 10, D 7) and 14 skipped, each with a recorded reason (`no_model_input_document:invention_disclosure_form`, `no_current_invention_images`). Six inputs were truncated at 12,000 characters. **Qwen2.5-VL has not been run**, because there is no suitable GPU locally.

### 3.5 Dense retrieval on Colab T4 (browser Colab, 2026-12-27): `data/experiments/retrieval/colab/bge_m3_t4_seed42_20261227_192438/`

Verified locally on 2026-12-30 from the returned results archive:

- `dense_status: ok`; `BAAI/bge-m3`, CLS pooling, 1,024-dimensional embeddings, 9,034 corpus definitions; Tesla T4, peak GPU memory 2.79 GB; torch 2.14.1+cu130, transformers 5.24.1. Corpus encode 18.16 s in the smoke run (the full run reused its cache); full run wall time 35.8 s.
- **Fairness:** configuration identical to the lexical baseline (seed 42, k 10, depth 100, BM25 1.2/0.75 with f5 tokens, RRF 60, index `name+definition.v1`); identical weak-label query IDs, variant texts and qrels; identical R1/R2 metrics; `fairness_check.json` true.
- **Metrics re-computed locally** from the returned runs with `evaluation.retrieval_metrics.evaluate_run`: 0 mismatches across 21 runs.
- **Weak-label proxy nDCG@10** (300 queries; proxy only, not ground truth):

| Method | A | B | C | D | E |
| --- | --- | --- | --- | --- | --- |
| R3 dense (bge-m3) | 0.9038 | 0.7187 | 0.6215 | 0.6068 | 0.4802 |
| R4 hybrid (BM25 + dense RRF) | 0.8677 | 0.5303 | 0.5817 | 0.5431 | 0.3223 |
| R5 full fusion (R1 + R2 + R3) | 0.9535 | 0.8617 | 0.8566 | 0.8367 | 0.6820 |

- **Not included:** pilot queries (`pilot_queries=0`), so dense/hybrid candidates are not yet pooled for human annotation. The corpus embedding cache was not brought back.

## 4. Running or incomplete experiments

| Experiment | State |
| --- | --- |
| Dense retrieval, `BAAI/bge-m3`, CPU, `data/experiments/retrieval/bge_m3_cpu_seed42/` | **Incomplete, no dense results.** The CPU run was killed when the session ended, during the corpus encode. `data/embeddings/` is empty. The bge-m3 weights are cached in `data/models/hf_cache/`. The files in this directory are left over from an earlier attempt where the dense model failed to import (`config.json`: `dense_status: skipped`). They hold only lexical results with 89 pilot queries and must not be reported as dense results. |
| Dense retrieval, `intfloat/multilingual-e5-base` | Not started (optional) |
| Dense retrieval on Colab T4 (notebook 01 + `retrieval_bundle_v1.zip`) | **Completed** on 2026-12-27 for the weak-label benchmark (§3.5). Pilot-query dense/hybrid runs still to do (`USE_PILOT_QUERIES`) |
| Qwen2.5-VL extraction, conditions A–D | Not started; needs a Colab GPU and approval to upload the bundle |
| Human retrieval evaluation | Waiting for expert grading of `human/retrieval_relevance_annotation.csv` |
| Verified extraction references | Waiting for expert review of `reference_elements_annotation.csv` |

## 5. Output locations (all under `data/`, ignored by Git; verified with `git check-ignore`)

| What | Where |
| --- | --- |
| Extracted archives + manifests | `data/extracted/{davinci,liftup}/`, `data/extracted/*_manifest.json` |
| Case outputs, model inputs, image-label annotation, preparation report | `data/processed/cases/` |
| Lexical retrieval run | `data/experiments/retrieval/lexical_baseline_seed42/` |
| Dense retrieval run (bge-m3) | `data/experiments/retrieval/bge_m3_cpu_seed42/` |
| Corpus embedding cache (`.npy` + `.json`, keyed by model, text fingerprint, prefixes) | `data/embeddings/` |
| Hugging Face model cache (bge-m3 weights) | `data/models/hf_cache/` |
| Extraction dry run | `data/experiments/extraction/dry_run_inputs_v1/` |
| Sanitized Colab bundle (full: KB, case blocks, model inputs, images; for extraction) | `data/exports/colab_bundle_v1/` |
| **Retrieval-only bundle for notebook 01** (code + reduced KB corpus + lexical reference results; 0.84 MB) | `data/exports/retrieval_bundle_v1.zip` |
| Optional case-derived pilot queries (99 queries, kept separate) | `data/exports/retrieval_pilot_queries_v1.zip` |
| Annotation files for experts | `.../lexical_baseline_seed42/human/retrieval_relevance_annotation.csv`, `.../benchmark/reference_elements_annotation.csv`, `data/experiments/extraction/dry_run_inputs_v1/reference_elements_annotation.csv`, `data/processed/cases/image_label_annotation.csv` |

## 6. Commands to resume (PowerShell, from `E:\patent_drafting`)

```powershell
.\.venv\Scripts\Activate.ps1
cd packages
$env:HF_HOME = "E:\patent_drafting\data\models\hf_cache"
$env:PYTHONIOENCODING = "utf-8"

# 0. sanity check
python -m pytest -q

# Completed runs are protected: the runner refuses an --output-dir that already holds config.json (use a new
# directory, or --overwrite deliberately). bge_m3_cpu_seed42 holds a stale lexical-only run, so use a new name.
# Recommended instead of 1.: notebook 01 on a Colab T4 with data/exports/retrieval_bundle_v1.zip (see PHASE2_EXPERIMENTS.md §8).

# 1. bge-m3 dense retrieval on CPU (about 1-1.5 h, not recommended under time pressure). Run this when the corpus embeddings exist in ..\data\embeddings (cache hit: only
#    ~2,000 query texts are encoded, about 10 min on CPU) or when the paused run did not finish (full corpus encode,
#    about 1-1.5 h on CPU). It also brings the pilot benchmark to 99 queries (the paused run started before
#    the parser fix and has 89).
python -m evaluation.experiments.retrieval --kb-dir ..\data\processed --cases-dir ..\data\processed\cases `
  --output-dir ..\data\experiments\retrieval\bge_m3_cpu_seed42_v2 --dense-model BAAI/bge-m3 `
  --embedding-cache ..\data\embeddings --batch-size 16

# 1b. Rebuild the retrieval bundle (only if code or KB changed; refuses to overwrite an existing tag)
python -m evaluation.experiments.export_retrieval_bundle --kb-dir ..\data\processed --cases-dir ..\data\processed\cases `
  --lexical-run ..\data\experiments\retrieval\lexical_baseline_seed42 --output-dir ..\data\exports --tag v2

# 2. (optional) e5 baseline. Faster on Colab (notebook 01, section 4).
python -m evaluation.experiments.retrieval --kb-dir ..\data\processed --cases-dir ..\data\processed\cases `
  --output-dir ..\data\experiments\retrieval\e5_base_cpu_seed42 --dense-model intfloat/multilingual-e5-base `
  --embedding-cache ..\data\embeddings --batch-size 16

# 3. Human retrieval metrics, after grading (relevance 0/1/2)
python -m evaluation.experiments.retrieval --kb-dir ..\data\processed --cases-dir ..\data\processed\cases `
  --output-dir ..\data\experiments\retrieval\<new run name> --dense-model BAAI/bge-m3 `
  --embedding-cache ..\data\embeddings --human-labels <path to filled retrieval_relevance_annotation.csv>
```

Do **not** re-run: case preparation, the lexical baseline, the extraction dry run or the bundle export. Their outputs are current. Re-run case preparation only if the extractor or classification code changes. After that, re-export the bundle.

Qwen extraction (Colab): if data-sharing approval allows it, copy `data/exports/colab_bundle_v1/` to Google Drive. Then open `notebooks/colab/02_multimodal_element_extraction.ipynb` and run sections 0–4. Copy `experiments/extraction/` back to `data/experiments/extraction/`.

## 7. Remaining tasks for the intermediate research report (priority order)

1. ~~Run bge-m3~~ done on Colab (§3.5). Re-run notebook 01 with pilot queries enabled to pool dense/hybrid candidates into the annotation pilot (v1.1). Do not repeat the CPU run.
2. Get expert review of the pilot reference elements (`reference_elements_annotation.csv`). Without it, extraction metrics stay preliminary.
3. Get approval to use the sanitized bundle on Colab, then run notebook 02 (smoke test, then all A–D conditions) and record runtimes and parse failures.
4. Have experts grade a subset of the pooled retrieval candidates (for example 20–30 pilot queries), then compute the human metrics (command 3).
5. Optionally run e5-base for an encoder comparison, preferably on Colab.
6. Write the error analysis: BM25 context dilution for variants B and E; cases where name matching fails; prior-art leakage in predictions.
7. Report tables and plots from the `comparison_table.md`, `plots/` and `metrics.json` files. Keep proxy, human and unverified results in separate tables.

## 8. Known issues and scientific limitations

- **The weak-label benchmark is biased toward name matching.** R1's near-perfect proxy scores are an artefact of the labels. Proxy numbers cannot show whether context helps.
- **References and content labels are heuristic and unverified.** No extraction metric exists yet.
- **OCR is deferred.** One pilot BBF is fully scanned, so condition A/B is missing for that case. 43 scanned pages carry no text.
- **No final patent in the research-report archive.** Its references are Excel-only.
- **Leakage control** relies on the base project code and exact duplicates only. Near-duplicates and related families with other codes remain undetected.
- **Privacy rules are pattern- and form-field-based.** Image content is not inspected. The bundle still contains corporate knowledge-base text and needs data-sharing approval before any upload.
- **Truncation:** six model inputs exceed 12,000 characters.
- **Local constraints:** Windows Application Control blocks scikit-learn, so `sentence-transformers` is unusable; the dense encoder uses plain `transformers` instead. A 2 GB GPU means CPU-only dense retrieval locally and no local Qwen runs.
- **PyMuPDF is AGPL-3.0;** review this before any distribution.
- **Committed** as `6a52164` after review. The stale CPU directory `bge_m3_cpu_seed42/` still holds lexical-only results and must not be reported as dense results.
