# ARIES Patent Studio (local web application)

The interactive application over the drafting workflow. A FastAPI backend lives in `apps/api` and a Next.js 15 frontend in `apps/web`. Everything runs locally: there is no hosted tracing, no telemetry, and model calls go only to free OpenRouter models.

## Install (Windows PowerShell, once)

```powershell
cd E:\patent_drafting
.\.venv\Scripts\python.exe -m pip install -e packages
.\.venv\Scripts\python.exe -m pip install "fastapi>=0.115" "uvicorn>=0.30" "python-multipart>=0.0.9"
cd apps\web
npm install
npm run build
```

## Start

Run the backend in terminal 1:

```powershell
cd E:\patent_drafting
$env:HF_HOME = "E:\patent_drafting\data\models\hf_cache"; $env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
$env:ARIES_ALLOW_EXTERNAL_CALLS = "1"     # omit this line for replay-only (no model calls possible)
.\.venv\Scripts\python.exe -m uvicorn patent_api.main:app --app-dir apps/api/src --host 127.0.0.1 --port 8000
```

Run the frontend in terminal 2:

```powershell
cd E:\patent_drafting\apps\web
npm run start          # production build; use "npm run dev" while developing
```

| URL | Content |
|---|---|
| http://localhost:3000 | Studio: saved replays, start a live session |
| http://localhost:3000/replay/e2e_20261231_093629/synthetic%3AP9102 | Saved replay. Deep links: `?step=claims_grounding_gate`, `?tab=traces` |
| http://localhost:3000/sessions/<session_id> | Live session with human checkpoints |
| http://localhost:3000/documents | Upload and preview |
| http://localhost:3000/retrieval | Retrieval Explorer: exact, BM25, BGE-M3 semantic, hybrid, context fusion, plus a patent-level browser. `?auto=1` runs the default query. |
| http://localhost:3000/experiments | Token optimisation, model comparison, judge validation (saved results) |
| http://127.0.0.1:8000/docs | API reference (FastAPI / OpenAPI) |

## Modes

- **Saved replay.** Shows the recorded outputs of `data/demo/e2e_*`, with no model calls. Review decisions keep their recorded labels (`auto_policy:not_human_reviewed`, `ai_recommendation:not_expert_reviewed`). Steps that did not exist when the run was recorded are marked `not_in_saved_run`. The source-grounding gates are applied offline to the saved outputs and labelled `OFFLINE RE-CHECK`.
- **Live session.**
  - **What runs:** the real LangGraph workflow (`graphs/drafting/e2e.py`).
  - **Pauses:** it stops at real `interrupt` checkpoints: element & name approval, definition selection, and source-grounding resolution.
  - **Your decision:** the reviewer must make each choice and enter a name, which is recorded with the decision. Nothing is approved on the reviewer's behalf.
  - **Cache:** steps already run with identical inputs come from the local cache, with no API call.
  - **Data protection:** uploaded documents default to `corporate_confidential`, and the model adapter refuses to send those externally.

## Element naming (entities kept apart)

1. Extracted elements: source name, reference numeral and evidence, unchanged.
2. Retrieved historical elements and definitions, with IDs (terminology and general knowledge only).
3. Name suggestions: at most three per element. A suggestion is either `historical` (with sources checked against what was actually retrieved; invalid provenance is demoted to `original`) or `original` (an AI-formed name, allowed when no historical term fits).
4. Additional element suggestions: listed as `requires_evidence_not_approved`. They cannot be approved in the form and are never inserted into approved elements or claims.
5. Approved names: each records its `name_source`, one of `source_name`, `suggestion:historical`, `suggestion:original`, `reviewer_custom` or `extraction_term`.
6. Three alternative definitions: generated only after name approval, and only for approved elements.

## Source-grounding gate (`graphs/drafting/grounding.py`)

The gate runs after definition selection and after claims generation. Content words absent from the invention text but present in retrieved historical definitions are `historical_only`, and they block:
- **AI selection:** the definition is replaced by the most grounded alternative.
- **Human selection:** the reviewer chooses another alternative, edits the text, or accepts it with a written justification.
- **Claims:** they must be revised once; a draft that still fails is marked `needs_review`.

Words found in neither source are `ungrounded` and only produce a warning. The gate is lexical and does not judge meaning. One known false positive is "desteklendiği" in P9101: it is a paraphrase that shares its root with a historical text. The regression tests use the observed P9102 failure ("yuvaya geçen", `tests/test_grounding_gate.py`).

## Limitations

- **Sessions are not persistent.** Live sessions live in the API process. If the API restarts, a paused checkpoint cannot be resumed. Its record stays on disk under `data/runs/live/` and appears as a recorded live session.
- **Synthetic knowledge base only.** The historical knowledge base is the synthetic one (30 definitions). Embeddings for the full corpus are not available locally.
- **Encoder load time.** BGE-M3 loads on the first uncached semantic query, which takes about a minute on CPU.
- **Upload formats.** Uploads accept `.txt` and `.md` only. Image conditions are not wired into the Studio.
- **No accounts or audit trail.** There is no authentication or multi-user support; the reviewer name is free text.
- **Model comparison and judge.** The comparison table fills in when the running comparison finishes. The Particle-1 judge validation was stopped twice (upstream rate limits, and to avoid competing with the comparison) and has not finished.
- **No expert review.** No expert has reviewed any draft. Every quality signal shown is a proxy or a provisional LLM judgement.
