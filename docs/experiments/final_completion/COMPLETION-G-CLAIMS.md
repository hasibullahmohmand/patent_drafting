# Paket G — Koruma Stratejisi ve Gerçek Modüler İstem Üretimi

**Durum**: `COMPLETED_VERIFIED`

1. **İlgili DEV aşamaları**: DEV-034–DEV-037
2. **Başlangıçta tespit edilen gerçek eksikler**: Önceki assembler tek bağımsız isteme sabitlenmişti, onaysız strateji veya kanıtsız serbest başlık kabul edebiliyordu ve onaysız DOCX dışa aktarımını engellemiyordu.
3. **Yapılan düzeltmeler**: Çoklu bağımsız istem (`is_independent_target`), özel/çoklu bağımlılık zincirleri (`depends_on_target_ids`), onaylı snapshot/strateji/proje eşleşme zorunluluğu, kanıtsız hedef reddi, `evidence_source_ids` desteği ve onay şartlı DOCX dışa aktarım (ayrı filigranlı önizleme moduyla) eklendi.
4. **Oluşturulan ve değiştirilen dosyalar**: `packages/drafting/claims.py`
5. **Eklenen migration'lar**: Yok.
6. **Mimari kararlar**: Onaylanmış sürümlerin üzerine yazılmaz; yeni sürüm numarasıyla saklanır.
7. **Eklenen testler ve test senaryoları**: `test_multi_independent_claims_unapproved_gates_and_langgraph_recompute`, `test_fastapi_http_e2e_persistence_across_restart_and_auth`
8. **Gerçekten çalıştırılan komutlar**: `RUN_POSTGRES_TESTS=1 uv run --all-packages --group embedding python -m pytest apps/api/tests/test_api_and_worker.py tests/integration/test_postgres_fastapi_and_worker.py -v`
9. **Gerçek test sonuçları ve çıkış kodları**: PASSED (exit code 0).
10. **Güvenlik ve veri bütünlüğü kontrolleri**: Onaysız istem nihai DOCX olarak dışa aktarılamaz.
11. **Kabul kriterlerinin sonucu**: Tüm Paket G kabul kriterleri doğrulandı.
12. **Tamamlanmamış işler ve nedenleri**: Yok.
