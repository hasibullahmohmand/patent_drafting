# PAKET 2 — Multimodal Kaynak İşleme

## 1. Gereksinimler ve Mimari Kararlar
- PDF, DOCX, TXT/MD, görsel (`.png`, `.jpg`, `.jpeg`) ve CAD (`.svg`, `.dxf`, `.stl`, `.step`, `.stp`, `.iges`, `.igs`) kaynaklarının SHA-256 doğrulamalı kayıt ve ayrıştırma akışı tamamlandı.
- Metin katmanı bulunan PDF'ler gereksiz OCR'dan geçirilmez; taranmış veya karma PDF'ler `ocr_required` / `partial_ocr_required` + `missing_text_pages` olarak dürüstçe işaretlenir.
- Teknik çizimler için `VisualBoundingBox`, `VisualElementObservation`, `VisualRelationObservation`, `CrossModalComparisonFinding`, `VisualDrawingAnalysis` ve `VisualAnalysisService` eklendi.
- Belirsiz lokalizasyon (`certainty="uncertain"`) asla `VISUAL_OBSERVATION` / kesin gözlem olarak kaydedilmez (`EvidenceType.MODEL_INFERENCE` + `uncertain_localization` bulgusu üretilir).
- ASCII CAD dosyaları (`.svg`, `.dxf`, `.stl`) izlenebilir `SourceSpan` meta verisi olarak ayrıştırılır; `.step`/`.stp`/`.iges`/`.igs` açık biçimde `cad_conversion_required` döndürür; desteklenmeyen uzantılar reddedilir.

## 2. Veritabanı & Değişen Dosyalar
- `deploy/migrations/013_full_architecture_workspace.sql` (`workspace.visual_analyses` tablosu, composite FK ile proje izolasyonlu)
- `packages/documents/parsing.py` (`VisualAnalysisService`, `VisualDrawingAnalysis`, `_parse_ascii_cad`)
- API ve Frontend bağlantısı Paket 13–14 ile birlikte `POST/GET /projects/{project_key}/visual-analyses` üzerinden tamamlandı.

## 3. Mock vs. Gerçek Ayrımı & Harici Ön Koşullar
- Vision LLM çağrısı `LLMGateway` üzerinden `VisualAnalysisOutput` JSON şemasıyla yapılır; canlı harici Vision LLM (OpenAI/Anthropic) için yetkili API anahtarı, yerel OCR için `tesseract` binary'si gerekir.
