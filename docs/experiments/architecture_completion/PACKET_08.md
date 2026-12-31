# PAKET 8 — Tam Tarifname ve Özet Üretimi

## 1. Gereksinimler ve Mimari Kararlar
- `packages/drafting/specification.py` oluşturuldu: `JurisdictionRuleSet` (`TR-SMK` v1, `EP-EPC` v1, `USPTO` v1), `SpecificationSection`, `PatentSpecificationDraft`, `PatentSpecificationGenerator`, `SpecificationConsistencyValidator` ve `export_full_patent_docx()`.
- 12 zorunlu patent bölümü eksiksiz ve kanıt bağlantılı üretilir: Buluş Başlığı, Teknik Alan, Tekniğin Bilinen Durumu, Teknik Problem ve Buluşun Amacı, Buluşun Teknik Açıklaması, Şekillerin Açıklaması, Referans Numaraları ve Unsur Listesi, Buluşun Ayrıntılı Açıklaması, Çalışma Prensibi, Desteklenen Uygulama Biçimleri ve Alternatifler, İstemler, Özet (150 kelime sınırı kontrollü).
- `SpecificationConsistencyValidator` tarifnamede desteklenmeyen istem özelliğini (`CLAIM_NOT_SUPPORTED_BY_SPECIFICATION`), eksik bölümleri ve stale bölümleri engeller.
- Nihai tam patent DOCX dışa aktarımı yalnızca uzman onaylı ve güncel tarifname taslağı için açılır.

## 2. Veritabanı & Değişen Dosyalar
- `packages/drafting/specification.py`
- `deploy/migrations/013_full_architecture_workspace.sql` (`workspace.patent_specifications`)
- API & Frontend bağlantısı: `POST/GET /projects/{project_key}/specification`, `PUT /projects/{project_key}/specification/sections`, `POST /projects/{project_key}/specification/approve`, `GET /projects/{project_key}/specification/export`.
