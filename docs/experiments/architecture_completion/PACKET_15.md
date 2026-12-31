# PAKET 15 — Deneysel Değerlendirme Altyapısı

## 1. Gereksinimler ve Mimari Kararlar
- `packages/evaluation/experiment_runner.py` ve `packages/evaluation/retrieval_eval.py` tüm akademik değerlendirme metriklerini kapsayacak şekilde genişletildi:
  - BM25 vs Dense vs Hybrid ve A vs B vs C karşılaştırması (`run_retrieval_benchmark`)
  - Recall@k, Precision@k, MRR, nDCG@k (`evaluate_retrieval_runs`)
  - Unsur çıkarımı ve kaynak kanıtı eşleştirme doğruluğu (`evaluate_extraction_and_evidence`)
  - Görsel unsur lokalizasyonu ve belirsizlik oranı (`evaluate_visual_localization`)
  - Kanıtsız teknik özellik engelleme oranı, tarifname-istem tutarlılığı ve selective recompute verimliliği (`evaluate_unsupported_feature_and_recompute`)
  - Patent uzmanı gold dataset etiketleme formu şablonu (`export_expert_evaluation_form_template`)
- Uzman gold etiketleri veya canlı harici LLM API anahtarı bulunmadığında hiçbir kalite metriği uydurulmaz; açıkça `None` ve `operational_measured` / `blocked_external_input` olarak raporlanır.

## 2. Değişen Dosyalar
- `packages/evaluation/experiment_runner.py`
- `packages/evaluation/retrieval_eval.py`
