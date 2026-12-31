# Paket D — Buluşu Anlama ve Teknik Bilgi Modelinin Tamamlanması

**Durum**: `COMPLETED_VERIFIED`

1. **İlgili DEV aşamaları**: DEV-023–DEV-028
2. **Başlangıçta tespit edilen gerçek eksikler**: `ExpertTechnicalReviewService.approve_snapshot()` tüm önermeleri otomatik `VERIFIED` yapıyordu; `model_copy(update=...)` doğrulamaları atlayabiliyordu; geçersiz `span_ids` sessizce düşürülüyordu; koşul farkı dikkate alınmıyordu.
3. **Yapılan düzeltmeler**: EpistemicStatus, ExpertDecisionStatus ve FreshnessStatus ayrıldı; `NEGATED`/`UNKNOWN`/`CONFLICTING` önermelerin toplu veya sessiz `VERIFIED` dönüşümü engellendi; tüm güncellemeler `model_validate` üzerinden geçirildi; uzman eklemeleri `make_expert_statement_evidence` ile bağlandı; geçersiz `span_ids` tüm çıkarımı reddeder; `ControlledVocabulary` çıkarımda aktif kullanılır; çelişki tespiti koşul/alternatif duyarlı hale getirildi.
4. **Oluşturulan ve değiştirilen dosyalar**: `packages/knowledge/representation.py`, `packages/knowledge/reconciliation.py`, `packages/agents/extraction.py`
5. **Eklenen migration'lar**: Yok.
6. **Mimari kararlar**: Evrensel unsur + nitelikli önerme + CGK/Case-Specific ayrımı korundu.
7. **Eklenen testler ve test senaryoları**: `test_negated_and_unknown_propositions_cannot_be_promoted_by_bulk_approval`, `test_condition_aware_reconciliation_does_not_flag_different_conditions`, `test_invalid_span_reference_rejected_and_tampered_source_rejected`
8. **Gerçekten çalıştırılan komutlar**: `uv run --all-packages --group embedding python -m pytest apps/api/tests/test_api_and_worker.py -v`
9. **Gerçek test sonuçları ve çıkış kodları**: PASSED (exit code 0).
10. **Güvenlik ve veri bütünlüğü kontrolleri**: Kurumsal tanımlar asla doğrulanmış buluş gerçeğine dönüştürülmez.
11. **Kabul kriterlerinin sonucu**: Tüm Paket D kabul kriterleri doğrulandı.
12. **Tamamlanmamış işler ve nedenleri**: Yok.
