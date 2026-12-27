# Phase 2: Case Document Preparation and Preliminary Experiments

Phase 2 prepares invention case documents and builds the experimental pipeline for two workflow steps:

```
document_intake → invention_analysis → suggest_elements → review_elements → contextual_rag → …
                                       └─ extraction (A–D) ─┘                 └─ retrieval (R1–R5 × A–E) ─┘
```

Phase 2 does **not** include LangGraph orchestration, the API, the web app, deployment or claim/specification drafting.
Everything in this document that is not listed under [Measured results](#9-measured-results) is **implemented but not yet run**.

## 1. Datasets and how each is used

| Dataset (under `data/raw/`, ignored by Git) | Use in Phase 2 | Not used for |
| --- | --- | --- |
| Element-definition workbook (Phase 1) | Retrieval corpus (`definitions.jsonl`), weak-label benchmark, Excel side of reference elements | — |
| EPO split workbook | Recorded as a **separate resource** (checksum, sheets, columns) in the preparation report | Not merged into the knowledge base, not indexed |
| Case-study archive (RAR) | Pilot cases with disclosure form (BBF), research report and final patent: extraction inputs, reference elements, pilot retrieval queries | The final patent is never an extraction input |
| Research-report archive (RAR) | Pilot cases with research reports only: condition C/D inputs, Excel-only reference elements | — |

Archives are extracted once to `data/extracted/<collection>/` with a manifest (relative path, size, SHA-256).
Raw archive checksums were verified unchanged before and after all Phase 2 runs.

## 2. Modules

| Package | Module | Why it exists |
| --- | --- | --- |
| `domain` | `cases.py` | Typed contract for case documents: `DocumentRole`, `ContentLabel` (`current_invention`, `prior_art`, `mixed`, `unknown`), `LabelAssignment` (label, **source** `heuristic`/`expert_verified`, rule, confidence), `ContentBlock`, `ExtractedImage`, `PdfPageInfo` (scanned flag, `ocr_status`), `ResearchFeature`. |
| | `elements.py` | The four benchmark entities kept apart: `ResearchFeature` (in `cases.py`), `ExtractedElement` (model output), `ApprovedElement` (expert decision), `ReferenceElement` (benchmark target, with `verification_status`, default `auto_generated_unverified`). Reference numbers are stored per case and never used as global IDs. |
| `rag.documents` | `archives.py` | Safe extraction (zip natively; RAR/7z through an external tool): rejects absolute paths, `..`, drive letters and links, and re-checks every extracted path. |
| | `classification.py` | Heuristic document roles from file names and folders, legacy (cp437→cp857) file-name repair for display, section/caption/block content labels. |
| | `docx_extractor.py`, `pdf_extractor.py` | Ordered text blocks with heading paths, tables (merged cells de-duplicated), embedded images with captions; PDF page text, embedded images, scanned-page detection and page renders. |
| | `privacy.py` | Pattern redaction (e-mail, IBAN, national ID, phone; publication numbers protected), administrative block/page detection, case-wide person-name redaction from form fields. |
| | `patent_reference_list.py` | Parses the reference-numeral list of a final patent (numeral-first and name-first layouts). |
| | `case_preparation.py`, `__main__.py` | Inventory, pilot selection, per-document processing, research features, sanitized `model_inputs`, preparation report. CLI: `python -m rag.documents`. |
| | `export_bundle.py` | Builds the sanitized bundle for external runtimes; aborts on any PII-pattern hit. |
| `rag.retrieval` | `text.py`, `corpus.py`, `lexical.py`, `dense.py`, `queries.py`, `specificity.py` | Turkish tokenization (F5 stemming), corpus loading and family keys, R1 exact name, R2 BM25, RRF, dense encoders with cached embeddings, query variants A–E, leakage filter, general-vs-specific markers. |
| `agents` | `element_suggestions.py` | Versioned prompt (`element_extraction.v1`), JSON parsing with error categories, backend-independent `ElementExtractor`. |
| `models` | `qwen_vl.py` | Qwen2.5-VL-3B-Instruct through Hugging Face Transformers (CUDA only, optional 4-bit). |
| `evaluation` | `retrieval_metrics.py`, `extraction_metrics.py` | Recall/Precision/Hit@K, MRR, nDCG; extraction P/R/F1 (strict and optimistic bound) with aliases and manual mappings. |
| | `benchmarks/weak_retrieval.py`, `benchmarks/pilot_cases.py` | Weak-label proxy benchmark; pilot reference elements and pilot retrieval queries. |
| | `experiments/retrieval*.py`, `experiments/extraction*.py` | Experiment runners writing configs, predictions, metrics, runtimes, error analysis, tables and plots. |
| `notebooks/colab` | `01_dense_retrieval_ablation.ipynb`, `02_multimodal_element_extraction.ipynb` | Thin GPU runners; no logic of their own. |

## 3. Case document preparation

**Roles** (heuristic, from file name and folder): `invention_disclosure_form`, `research_report`, `final_patent`, `prior_art`, `inventor_qa`, `other_supporting`. Rule names are stored with every role.
Only BBF and research reports become model inputs; final patents, prior art, Q&A and supporting files are processed for provenance and references but excluded from model inputs with an explicit `excluded_reason`.

**Content labels.** Every block and image carries a `LabelAssignment` with `source="heuristic"`, a rule name and a confidence. Examples:
BBF sections asking for the invention's distinguishing features → `current_invention`; "closest patent / state of the art" sections → `prior_art`; research-report evaluation and conclusion sections → `mixed`; captions citing a patent number → `prior_art`.
Experts can override image labels in `image_label_annotation.csv` (`expert_label` column); the extraction runner then uses `expert_verified` labels in preference to heuristic ones.

**Scanned pages.** A PDF page with fewer than 50 text characters and at least one image is flagged `scanned_suspect`, rendered to PNG and marked `ocr_status="deferred"`. Documents without any text layer are excluded from model inputs (`no_text_layer_ocr_deferred`).

**Privacy.** Administrative blocks (signatures, approval tables, contact fields) and administrative PDF pages (e-signature verification pages) are excluded from model inputs. Pattern PII is redacted everywhere (`[REDACTED_EMAIL]`, …). Person names found in form fields such as "Adı Soyadı" are collected per case and redacted case-wide as `[REDACTED_PERSON]`. Model-input files contain no file names or archive paths.

**Command (PowerShell, from the repository root):**

```powershell
.\.venv\Scripts\Activate.ps1
cd packages
python -m rag.documents `
  --archive davinci=..\data\raw\<case-study archive>.rar `
  --archive liftup=..\data\raw\<research-report archive>.rar `
  --extract-root ..\data\extracted `
  --kb-dir ..\data\processed `
  --output-dir ..\data\processed\cases `
  --separate-resource ..\data\raw\<EPO split workbook>.xlsx
# optional: --cases davinci:P9001 liftup:P9002   (explicit pilot list)
```

Outputs in `data/processed/cases/`: `case_inventory.jsonl`, `case_documents.jsonl`, `content_blocks.jsonl`, `images.jsonl` (+ `images/`), `pdf_pages.jsonl` (+ page renders), `research_features.jsonl`, `model_inputs/<case>/<role>__<document>.json`, `image_label_annotation.csv`, `preparation_report.json`.
RAR extraction needs an external tool (WinRAR `Rar.exe`, `unrar`, `7z` or `bsdtar`); set `PATENT_ARCHIVE_TOOL` to override.

## 4. Benchmarks

**Reference elements (pilot extraction targets).** Built per case from (1) the reference-numeral list of the case's final patent, (2) mentions in its specification text, and (3) the Excel entries of the same project family. Each entry records `match_status` (`matched_name`, `reference_match_name_differs`, `patent_only`, `excel_only`), discrepancy flags (e.g. `reference_number_differs_from_excel`, `not_in_final_patent_reference_list`, `no_final_patent_in_archive`, `ambiguous_mapping_review`) and evidence. **All are `auto_generated_unverified`.**
Annotation file: `reference_elements_annotation.csv` (UTF-8 with BOM, opens in Excel) with columns `expert_decision` (`accept`/`reject`/`edit`), `expert_name`, `expert_aliases` (`;`-separated), `expert_notes`. Manual prediction-to-reference mappings: `unresolved_matches.csv` → `manual_reference_id` (or `no_match`).

**Weak-label retrieval benchmark (proxy, `weak_label_cross_family_name_match.v1`).** 300 sampled elements whose normalized name occurs in at least two project families (seed 42). Relevance: grade 2 = same normalized name in another family; grade 1 = same head word. The query's own family is excluded. This benchmark **favours name matching by construction** and is reported only as a proxy, never as human evaluation.

**Pilot retrieval benchmark (`pilot_case_elements.v1`).** One query per reference element of the case-study pilot cases, with the BBF title and research-report features as context. Candidates are pooled from R1, the A and E variants of the other methods (depth 10) into `human/retrieval_relevance_annotation.csv` for expert grading (0 = not relevant, 1 = partially reusable, 2 = directly reusable as a general definition), together with specificity markers. Human metrics are computed only when the filled file is passed back (`--human-labels`).

## 5. Leakage control

- Retrieval for a query excludes every definition of the query's own **project family** (base code `P\d{4}`, so suffix variants such as `A2` are one family) and every definition whose normalized text equals one of the query's held-out texts (exact duplicates across families).
- The final patent is never an extraction input; it only feeds reference elements, which are evaluation data.
- Extraction inputs (`model_inputs`), references (`reference_elements*`) and the retrieval corpus are separate files.
- `leakage_report.json` records, per benchmark, how many same-family definitions and cross-partition exact duplicates were excluded.
- **Remaining limits:** related patents with different codes are not detected; near-duplicate (non-identical) definitions across families are not excluded; the research report may paraphrase text that later entered the final patent.

## 6. Element extraction design

Conditions: **A** BBF text, **B** BBF + current-invention images, **C** research-report text, **D** research report + current-invention images. Same prompt (`element_extraction.v1`), schema, decoding (greedy, seed 42, `max_new_tokens=1024`), text limit (12,000 characters) and image limit (4, `max_pixels=768·28·28`) in every condition. B/D are skipped, with a recorded reason, when no current-invention image exists.
The prompt requires: current-invention elements only; prior-art elements listed separately in `excluded_prior_art_elements`; research features kept apart from elements; no invented components; verbatim evidence; a local reference number only when explicitly stated; JSON output.
Each run records the configuration, prompt version, input manifest, raw model output, parse status, token counts, timing and peak GPU memory.
Metrics: matching tiers exact normalized name → accepted alias → manual mapping. Unresolved predictions get similarity candidates for review but are **never counted as matches**. `strict` counts only resolved matches; `optimistic_bound` is reported separately; `references_verified` states whether references were expert-verified.

## 7. Retrieval design

| Method | Description |
| --- | --- |
| R1 `exact_name` | Exact normalized element-name match (ordered by definition ID). |
| R2 `bm25` | BM25 (k1 = 1.2, b = 0.75) over `element_name: definition`, Turkish F5 stemming. |
| R3 `dense` | `BAAI/bge-m3` (CLS pooling, normalized, no prefixes) or `intfloat/multilingual-e5-base` (mean pooling, `query: `/`passage: ` prefixes). Embeddings cached under `data/embeddings/`. |
| R4 `hybrid_rrf` | RRF (k = 60) of R2 and R3. |
| R5 `context_fusion` | RRF of R1, R2 and R3: the name match is a signal, not a filter. Without a dense model: `R5_lexical_only` (R1 + R2). |

Query variants: **A** name; **B** name + title; **C** name + technical explanation; **D** name + explanation + title; **E** D + related elements. Related elements are co-occurring elements (weak benchmark) or the case's other reference names (pilot, a proxy for approved elements); co-occurrence is not an established technical relationship.
`specificity.py` flags definitions that refer to other elements, dimensions, placement or materials; only definitions without these markers are flagged `potentially_reusable_general`. Nothing is transferred automatically.

**Commands:**

```powershell
cd packages
# lexical baselines (CPU, about one minute)
python -m evaluation.experiments.retrieval --kb-dir ..\data\processed --cases-dir ..\data\processed\cases `
  --output-dir ..\data\experiments\retrieval\lexical_baseline_seed42
# dense (CPU works but is slow; GPU recommended)
$env:HF_HOME = "E:\patent_drafting\data\models\hf_cache"
python -m evaluation.experiments.retrieval --kb-dir ..\data\processed --cases-dir ..\data\processed\cases `
  --output-dir ..\data\experiments\retrieval\bge_m3_cpu_seed42 --dense-model BAAI/bge-m3 `
  --embedding-cache ..\data\embeddings --batch-size 16
# after expert grading
python -m evaluation.experiments.retrieval ... --human-labels <filled retrieval_relevance_annotation.csv>
# extraction inputs only (no model)
python -m evaluation.experiments.extraction --cases-dir ..\data\processed\cases --kb-dir ..\data\processed `
  --output-dir ..\data\experiments\extraction\dry_run_inputs_v1 --backend dry-run
```

Each retrieval run writes `config.json`, `runtime.json`, `leakage_report.json`, `benchmark/` (queries, qrels, reference elements), `proxy/` (metrics, per-query metrics, runs, comparison tables, error analysis), `human/` (annotation pool, pilot runs, summary) and `plots/`.

## 8. Running on Google Colab

### 8a. Dense retrieval (notebook 01): retrieval-only bundle

`python -m evaluation.experiments.export_retrieval_bundle --kb-dir ..\data\processed --cases-dir ..\data\processed\cases --lexical-run ..\data\experiments\retrieval\lexical_baseline_seed42 --output-dir ..\data\exports`
writes two ZIP files:
- `retrieval_bundle_v1.zip`: retrieval code, the knowledge-base corpus reduced to the fields retrieval reads (no source file names or row provenance), the lexical baseline's metrics and weak-query IDs. No case documents, BBFs, images, personal data, weights or embeddings.
- `retrieval_pilot_queries_v1.zip`: the 99 pre-built pilot queries, which are case-derived. Include it only if external processing of pilot data is approved; enable with `USE_PILOT_QUERIES = True` (`--pilot-queries` on the CLI).

The weak benchmark is rebuilt deterministically (seed 42). Notebook 01 checks that the 300 query IDs and all R1/R2 metrics are identical to the local baseline (`fairness_check.json`) before results are compared. Each run goes to a new timestamped folder. The corpus embedding cache persists in the output folder. The runner refuses to overwrite a completed run.

### 8b. Extraction (notebook 02): full sanitized bundle

1. Locally, build the sanitized bundle and review `bundle_manifest.json`:
   `python -m rag.documents.export_bundle --processed-dir ..\data\processed --output ..\data\exports\colab_bundle_v1`
   It contains the knowledge-base JSONL, non-administrative case blocks, research features, model inputs and only the images they reference; file names and archive paths are dropped; the export aborts on any PII-pattern hit.
   **The bundle still contains corporate knowledge-base content. Upload it to your Google Drive only if your data-sharing approval allows it. Nothing is uploaded automatically.**
2. Make the code available in Colab: a Git remote with code only (`REPO_URL`), or the `packages/` folder copied to Drive (`REPO_DIR`).
3. Open `notebooks/colab/01_dense_retrieval_ablation.ipynb` or `02_multimodal_element_extraction.ipynb` in Colab (File → Upload notebook), or in VS Code with the Colab extension (select the Colab kernel, then a GPU runtime). Run the cells top to bottom: Drive mount and paths, install, GPU check, smoke test, full run.
4. Results are written next to the bundle on Drive (`experiments/`). Copy them back to `data/experiments/` locally for analysis and reporting.

## 9. Measured results

Measured results (case preparation statistics, reference-element counts, the lexical retrieval proxy table, leakage counts and the extraction dry run), together with the state of unfinished runs, are recorded in [PHASE2_CHECKPOINT.md](PHASE2_CHECKPOINT.md).
Not yet measured: dense retrieval on GPU, multilingual-e5-base, Qwen2.5-VL extraction (conditions A–D), human retrieval metrics and verified extraction metrics.

## 10. Assumptions and limitations

- **Heuristic labels.** Document roles, content labels, administrative detection and pilot selection are rule-based on file names, headings and captions; all are marked `heuristic`. Expert review is needed before labels are treated as ground truth.
- **References are unverified.** Reference elements are generated automatically; extraction metrics computed against them are preliminary.
- **Privacy rules are pattern-based.** Names that appear outside form fields, or unusual identifier formats, may be missed. Image content (e.g. signatures inside figures) is not inspected; administrative pages are excluded entirely.
- **OCR is deferred.** Scanned pages are flagged and rendered, but their text is not extracted; one pilot BBF is fully scanned and therefore has no model input.
- **Not processed:** `.pptx`, `.xlsx` attachments, standalone `.jpg`/`.png`, `.msg`, `.txt` and CAD files inside the archives; they are inventoried with their role and reason.
- **Truncation.** Model inputs longer than 12,000 characters are truncated (recorded per request).
- **Weak-label bias.** The proxy benchmark rewards exact name matching; its numbers must not be read as retrieval quality for drafting.
- **Family detection** relies on the base project code only.
- **Licences.** PyMuPDF is AGPL-3.0; replace it (e.g. with `pypdf` + `pdfplumber`) if the system is distributed under other terms. Model licences: Qwen2.5-VL-3B-Instruct (Qwen research licence), bge-m3 (MIT), multilingual-e5-base (MIT).
- **Local environment.** Windows Application Control blocks a scikit-learn DLL, so `sentence-transformers` cannot be imported here; the dense encoder uses plain `transformers` instead. The local GPU (2 GB) cannot run Qwen2.5-VL; extraction runs on Colab only.
- **Seeds.** Sampling and decoding use seed 42; dense encoding on different hardware (CPU vs GPU, fp32 vs fp16) can change scores slightly.
