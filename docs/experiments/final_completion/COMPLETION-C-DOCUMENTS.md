# Paket C — Gerçek Doküman ve Kanıt İşleme

**Durum**: `PARTIAL`

1. **İlgili DEV aşamaları**: DEV-020–DEV-022
2. **Başlangıçta tespit edilen gerçek eksikler**: PDF işleyicisi yalnızca placeholder döndürüyordu; DOCX için uydurma `page_number=1` atanıyordu; okuma sırasında SHA-256 ve path traversal / zip-bomb korumaları eksikti.
3. **Yapılan düzeltmeler**: `pypdf.PdfReader` ile gerçek sayfa bazlı PDF metin çıkarımı eklendi (metin katmanı yoksa yerel `tesseract` kontrolü yapılıp dürüstçe `ocr_required` döndürülür); DOCX'te başlık/paragraf/tablo/satır/hücre konumları korunup `page_number=None` yapıldı; `verify_source_integrity`, path traversal ve 50 MB zip açılım limiti eklendi; `VisualRegionAnnotation` eklendi.
4. **Oluşturulan ve değiştirilen dosyalar**: `packages/documents/parsing.py`, `packages/pyproject.toml` (`pypdf>=5.0,<6`)
5. **Eklenen migration'lar**: Yok.
6. **Mimari kararlar**: Taranmış PDF'ler OCR motoru kurulu olmadan asla işlenmiş gösterilmez; CAD/otomatik görsel semantik analiz V1 dışında tutuldu.
7. **Eklenen testler ve test senaryoları**: `test_invalid_span_reference_rejected_and_tampered_source_rejected`, `test_pdf_parser_handles_blank_pdf_as_ocr_required`
8. **Gerçekten çalıştırılan komutlar**: `uv run --all-packages --group embedding python -m pytest apps/api/tests/test_api_and_worker.py -v`
9. **Gerçek test sonuçları ve çıkış kodları**: PASSED (exit code 0).
10. **Güvenlik ve veri bütünlüğü kontrolleri**: Değiştirilmiş dosya SHA-256 hatasıyla reddedilir; path traversal engellenir.
11. **Kabul kriterlerinin sonucu**: Metinsel PDF, DOCX, TXT/MD, SHA-256 doğrulama ve görsel kayıt doğrulandı.
12. **Tamamlanmamış işler ve nedenleri**: Taranmış PDF için yerel Tesseract/OCR motoru kurulumu ortam bağımlıdır (`PARTIAL`).
