# Phase 4 checkpoint

Branch `ulku`, on top of commit `ec8ed59`. Nothing in this phase has been committed, pushed or merged. Every experiment
artifact is under the git-ignored `data/` directory. The runs below are finished. Do **not** repeat them; read their
saved files instead.

## Completed

| Area | State | Evidence |
|---|---|---|
| Three-column workspace with 12 stages and a collapsible inspector | done | `apps/web/src/components/{Workspace,StageViews,Inspector}.tsx` |
| Inspector PROMPT / OUTPUT / JUDGEMENT tabs; "Not evaluated" when no record exists | done | screenshots `07`, `08`, `11` |
| Trace and span links: each call gets `span_id`, `trace_id` and `span_link` (exact, matched or unlinked) | done | `services/inspector.py`; new runs record `span_id` at call time (`e2e.call_agent`) |
| Evaluation linked to the evaluated output (`evaluated_output_sha256`, `evaluated_call_ids`, `generation_span_ids`, `judge_span_id`) | done | `packages/evaluation/stage_judge.py`, `services/evaluation.py` |
| Compact span timeline in the inspector's "Technical details" | done | screenshot `08` |
| Upload of PDF, DOCX, TXT, MD, PNG and JPG with 5 roles; OCR; captions; corrupt files rejected and cleaned up | done | `apps/api/tests/test_data_integration.py` |
| Real 9,034-definition knowledge base (lexical search only, kept local; 6 benchmark families and duplicates excluded) | done | `/api/retrieval/real/*`; never used in generation |
| Session persistence (SqliteSaver plus `session.json`) | verified | acceptance session restored after 2 API restarts |
| Terminology fix (element_naming.v2 equivalence guards) | done | `packages/tests/test_terminology_equivalence.py` |
| Semantic grounding, with lexical checks as warnings | done | see the gate fix in the next row |
| **Definition-gate fix:** lexical historical-only words now block unless the verifier explicitly verified them as a paraphrase | done | `grounding.reconcile_semantic`; regression test with the observed E2 D3 text |
| Claims "revised once" badge appears only when the claims actually changed | done | `StageViews.tsx` |

## Measured results (saved)

| Run | Path (under `data/experiments/`) |
|---|---|
| Model comparison, finished (Ultra 12/12 F1 0.9722; GLM 4/12; Particle 10/12 F1 0.9178) | `model_comparison/compare_20261231_090941/` (offline report in `report/`) |
| Cross-lingual TR-EN retrieval | `crosslingual/crosslingual_20261231_105820/` |
| Vision with Particle (label P/R 1.0; bbox IoU 0.52–0.69) | `vision/vision_20261231_110550/` |
| Vision with Super VL: **failed** (provider 503 on every call; no metrics) | `vision/vision_20261231_105652/` |
| Judge validation: **partial** (Particle rep 1 only, 11 records) | `judge_validation/stage_judge_20261231_110736_PARTIAL_stopped_for_shutdown/` |
| Acceptance session (synthetic P9102 PDF + PNG → draft, checks 17/17) | `../runs/live/live_20261231_111211_7d70dc/` |
| Independent evaluation of the acceptance session (Particle judge, 8 rubrics) | `../runs/evaluations/live_20261231_111211_7d70dc__upload_doc_63bb8d1eda.json` |
| Selector/naming controlled replay (Ultra vs Particle; Super VL judge): **partial** (see below) | `selector_comparison/selector_20261231_122343/` |

Model comparison judge coverage: `judge_valid_evaluations` in `metrics_by_model.json` (10 / 4 / 10) counts judge calls that returned. The responses that actually parsed are **4 (Ultra), 0 (GLM: 3 had no JSON object, 1 had invalid JSON), 2 (Particle)**. F1 is computed over successful runs only: Ultra on 12/12, GLM on 4/12, Particle on 10/12.

Independent evaluation of the acceptance session:
- Judge: Particle. Generator: Ultra. Scores are normalized to 0–1 and provisional.
- Results per stage:

| Stage | Score | Valid criteria | Verdict |
|---|---|---|---|
| element_extraction | 1.0 | 4/4 | acceptable |
| technical_features | 0.833 | 3/3 | acceptable |
| retrieval_relevance | 0.667 | 3/3 | needs_revision |
| general_knowledge | 1.0 | 3/3 | acceptable |
| definition_quality | 1.0 | 4/4 | acceptable (missed the known E2 D3 historical leak) |
| claims | 1.0 | 4/4 | acceptable |
| specification | 0.833 | 3/3 | needs_revision |
| critic_effectiveness | 0.5 | 3/3 | needs_revision |

Selector/naming replay (`selector_comparison/selector_20261231_122343/`) is **PARTIAL**: the run was still in progress when this was written.
- Records so far: 8. Selections exist for 3 of 5 cases: acceptance P9102, P9101 and P9102. Judge records exist for 2 cases. The naming replay has not been reached.
- Summary: `summary_partial.json`. Only valid judge scores (Super VL, blind) are averaged:

| Arm | Selections | Lexical historical-only selected | Judge valid | Grounded | Technically correct | Claim suitable | Known-leak E2 choice |
|---|---|---|---|---|---|---|---|
| Ultra, same selector prompt | 12 | 0 | 8 | 2.0 | 2.0 | 2.0 | D2 (clean) |
| Particle, same selector prompt | 12 | 0 | 8 | 2.0 | 2.0 | 2.0 | D2 (clean) |
| Saved Ultra in-context recommendation | 12 | 4 | 7 | 0.857 | 2.0 | 1.429 | D3 (leak) |

- Ultra and Particle selections agree on 1.0 / 0.75 / 1.0 of elements in the three cases.
- With the dedicated grounding-first selector prompt, both models avoid the leak. The weakness was the in-context recommendation, not the model.
- No measured evidence yet supports replacing Ultra.
- Selector latency: Ultra 9–15 s, Particle 6–15 s. Each judge call took 134–154 s.

Provisional model roles:
- generator: `nvidia/nemotron-3-ultra-550b-a55b:free`;
- judges: `particle-ai/particle-1:free` and `nvidia/nemotron-3.5-super-vl:free`.

All judge scores carry the label `llm_judge_provisional_not_ground_truth`.

## Incomplete or interrupted

- Judge validation still to run: rep 2, the Super VL judge, and the 2 definition items. Resume these without repeating the 11 completed records.
- Judge calibration has known weaknesses:
  - Particle missed the P9102 historical leak twice (in validation and in the acceptance evaluation).
  - The verbatim-evidence check accepts quotes taken from the candidate itself. It should require source quotes for the `grounded` criterion.
- The acceptance session was run before the definition-gate fix. Its saved D3 selections have lexical historical-only warnings; under the new gate they would be blocked.
- Turkish diacritics are lost in OCR (rapidocr ships Chinese/English models).
- No dense embeddings exist for the real knowledge base.

## Start (Windows PowerShell)

```powershell
# terminal 1 - API (drop the ALLOW line for replay-only)
cd E:\patent_drafting
$env:HF_HOME = "E:\patent_drafting\data\models\hf_cache"; $env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
$env:ARIES_ALLOW_EXTERNAL_CALLS = "1"
.\.venv\Scripts\python.exe -m uvicorn patent_api.main:app --app-dir apps/api/src --host 127.0.0.1 --port 8000
# terminal 2 - web
cd E:\patent_drafting\apps\web
npm run build; npm run start     # http://localhost:3000
```

Deep link: `http://localhost:3000/?session=live_20261231_111211_7d70dc&stage=claims&insp=judgement&tech=1`.

Tests:

```powershell
.\.venv\Scripts\python.exe -m pytest packages/tests apps/api/tests -q
```

## Docker (postponed)

Still to do:
- Dockerfiles for the API (Python 3.12 plus the editable `packages/`) and the web app (Node, `next start`);
- a compose file that mounts `data/` read-write as a volume, never copied into the image;
- `.env` passed through `env_file` and never baked into the image;
- a `.dockerignore` excluding `data/`, `.env`, `.venv` and `node_modules`;
- the HF cache mounted with offline flags.

## Resuming

1. Run the tests, then start the API and web app as above.
2. Do not rerun the comparison, cross-lingual, vision, acceptance or acceptance-evaluation runs; their outputs are listed above.
3. Next steps, in order:
   - complete the judge validation for the remaining items only;
   - tighten the judge's evidence rule;
   - prepare Docker.

## Final handoff additions (commits e2ca664 and the upload-UI commit)

| Feature | Status |
|---|---|
| Four-card Turkish upload screen | Implemented and built; browser screenshot `16_upload_four_cards.png`. Cards: BBF, Araştırma Raporu, Teknik Görseller, Buluş Soru-Cevapları. Each has drag-and-drop, preview and remove. Role comes from the card, title from the filename, classification is confidential by default. There are no classification, title or role controls in the cards, and the Agent Inspector is hidden during upload. |
| Execution mode and authorization (Geliştirici Ayarları) | Backend tested (`apps/api/tests/test_upload_panel.py`). Yerel model is refused (no local generator installed). OpenRouter requires the exact declaration plus a name, recorded with a timestamp. Confidential content is never sent externally. |
| Remove an upload (`DELETE /api/documents/{id}`) and the leakage-exclusion patent ID | Implemented and tested |
| Visual grounding pipeline: PyMuPDF and RapidOCR reference boxes kept separate from component boxes; local Qwen2.5-VL backend | Implemented and unit-tested; **not executed**, because this machine has no CUDA GPU and no cached checkpoint. All elements show "not localized". |
| Visual element inspector, with human review stored in `visual_review.json` | Implemented; review saving tested through the API, not clicked through in a browser |
| V1–V4 multimodal ablation | Plan only (`multimodal_ablation.py --plan`); not executed |
| Selector/naming replay | Stopped at 8 records; partial results in `summary_partial.json` |

Upload drag-and-drop with real files was not exercised in a browser. Uploading and previewing were verified through the API.
