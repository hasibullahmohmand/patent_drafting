# PAKET 5 — Kurumsal RAG ve Unsur Tanımı

## 1. Gereksinimler ve Mimari Kararlar
- Mevcut PostgreSQL (`public.source_imports`, `public.source_rows`, `corporate.patent_contexts`, `corporate.definitions`, `corporate.search_representations`, `corporate.embedding_models`, `corporate.embedding_records`, `corporate.representation_embeddings`) altyapısı korundu.
- `A` (`DEFINITION_ONLY`), `B` (`NAME_DEFINITION`) ve `C` (`CONTEXTUAL`) arama temsilleri ayrı ve versiyonlu olarak seçilebilir hale getirildi (`POST /projects/{project_key}/retrieval?representation_type=A|B|C`).
- Her temsil için BM25 + BGE-M3 Dense Retrieval + RRF birleşimi ve `SuitabilityRerankingService` çalışır; TUSAŞ ana kurumsal seti ile EPO Split yardımcı kaynağı `source_import_id` ve `source_file_name` üzerinden ayrı izlenir.
- Uygun kurumsal eşleşme bulunmadığında (`suitability_verdict` tamamen `unsuitable` veya boş), `TerminologyReviewService` mevcut buluşun doğrulanmış kanıtlarından yeni unsur tanımı önerir; geçmiş patent özelliği asla otomatik aktarılmaz.

## 2. Değişen Dosyalar
- `apps/api/src/patent_api/main.py` (`_get_retrieval_runtime(representation_type)` A/B/C cache + corpus/model fingerprint kontrolü)
- `packages/drafting/terminology.py`
- `apps/web/src/features/projects/ProjectWorkspace.tsx` (A/B/C seçici)
