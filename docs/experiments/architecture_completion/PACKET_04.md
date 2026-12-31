# PAKET 4 — Buluşu Anlama ve Eksik Bilgi Döngüsü

## 1. Gereksinimler ve Mimari Kararlar
- `MissingInfoQuestion` ve `MissingInfoQuestionService` (`packages/knowledge/reconciliation.py`) eklendi.
- Eksik teknik işlev, çelişkili özellik, referans uyumsuzluğu, çalışma prensibi ve eksik özellikler `high` / `medium` / `low` önceliklerle sıralanır.
- Alternatif çözüm önerileri açıkça sunulur ancak asla doğrulanmış teknik bilgi olarak kaydedilmez.
- Uzman cevabı `make_expert_statement_evidence` ile izlenebilir `USER_STATEMENT` kanıtına bağlanır, `workspace.missing_info_questions` ve `workspace.expert_statements` tablolarında sürümlü saklanır.
- `has_blocking_gaps()` yüksek öncelikli eksik bilgi varken istem üretimine zorla geçişi engeller.

## 2. Değişen Dosyalar
- `packages/knowledge/reconciliation.py`
- `deploy/migrations/013_full_architecture_workspace.sql` (`workspace.missing_info_questions`, `workspace.expert_statements`)
- API & Frontend bağlantısı: `GET/POST /projects/{project_key}/questions`, `POST /projects/{project_key}/questions/{question_key}/answer` (Paket 13–14).
