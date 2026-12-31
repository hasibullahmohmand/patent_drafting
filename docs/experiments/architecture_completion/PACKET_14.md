# PAKET 14 — Tam Uzman Çalışma Alanı

## 1. Gereksinimler ve Mimari Kararlar
- `apps/web/src/lib/api.ts` ve `apps/web/src/features/projects/ProjectWorkspace.tsx` 5 sekmeli tam etkileşimli uzman çalışma alanına dönüştürüldü:
  1. **Kaynaklar, Görsel & Teknik Analiz**: Dosya yükleme (PDF/DOCX/TXT/MD/PNG/JPG/SVG/DXF/STL/STEP), görsel analiz tetikleme & çapraz doğrulama bulguları, LLM Gateway çıkarımı, unsur düzenleme & onay.
  2. **Eksik Bilgi Q&A & Önceki Teknik**: Önceliklendirilmiş uzman soru-cevap döngüsü, önceki teknik karşılaştırma matrisi & onay.
  3. **Kurumsal RAG & Terminoloji**: A/B/C temsil seçici, gerçek BM25 + BGE-M3 + RRF hybrid retrieval sonuçları ve terminoloji onayı.
  4. **Koruma Alternatifleri & İstemler**: 3 koruma stratejisi alternatifi seçimi, bağımsız/bağımlı istem üretimi, modül düzenleme ve deterministik doğrulama bulguları.
  5. **Tarifname, Doğrulama & DOCX**: 12 bölümlü tam tarifname + özet üretimi ve bölüm düzenleme, yetkili İstem DOCX & Tam Patent DOCX indirme, seçici yeniden hesaplama fark geçmişi ve arka plan job listesi.

## 2. Değişen Dosyalar
- `apps/web/src/lib/api.ts`
- `apps/web/src/features/projects/ProjectWorkspace.tsx`
