# PAKET 10 — Gerçek LangGraph ve Loop Engineering

## 1. Gereksinimler ve Mimari Kararlar
- `packages/graphs/workflow.py` 16 aşamalı tam patent iş akışını (`source_registration` -> `document_parsing` -> `visual_analysis` -> `technical_extraction` -> `reconciliation` -> `missing_info_resolution` -> `expert_technical_review` -> `corporate_retrieval` -> `prior_art_analysis` -> `terminology_review` -> `protection_strategy_review` -> `claim_assembly` -> `validation_and_critic` -> `specification_generation` -> `final_expert_review` -> `completed`) yönetecek biçimde genişletildi.
- `build_patent_drafting_graph(stage_handlers=...)` gerçek aşama handler'larını yürütür, uzman onay kapılarında durur, `repair_attempts` / `max_repair_attempts` ile bounded repair sınırı ve `processed_decision_ids` ile duplicate uzman kararı koruması sağlar.
- PostgreSQL `workspace.workflow_checkpoints` tablosu kalıcı checkpoint deposudur ve yeniden başlatma sonrası kaldığı aşamadan devam eder.

## 2. Değişen Dosyalar
- `packages/graphs/workflow.py`
- `apps/api/src/patent_api/main.py`
