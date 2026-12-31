# Patent Drafting System (TUSAŞ Lift-Up)

Uzman destekli, kaynak temelli (Human-in-the-Loop) patent analiz ve modüler istem taslaklama sistemi.

## Mimari Özet

- **Modular monolith**: Python 3.12 (`uv` workspace), Pydantic v2, PostgreSQL 16 + `pgvector`, Psycopg 3, yerel `Qwen/Qwen3-Embedding-0.6B` (varsayılan) ve `BAAI/bge-m3` dense embedding runtime (CUDA float16 inference / float32 persistence), Next.js + TypeScript uzman çalışma alanı (`apps/web`).
- **Bilgi katmanları ayrımı**: Ham kurumsal kaynaklar (`public.*`), kurumsal geçmiş patent bilgi tabanı ve dense embedding deposu (`corporate.*`) ile mevcut buluş projeleri (`workspace.*`) birbirinden tamamen ayrıdır.
- **Human-in-the-Loop**: Teknik analiz, terminoloji/tanım, koruma stratejisi ve istem onayı uzman kontrolündedir; RAG sonuçları yalnızca öneri ve bağlam sağlar.

## Kurulum ve Çalıştırma

### 1. Ortam Değişkenleri

`.env.example` dosyasını `.env` olarak kopyalayıp PostgreSQL bağlantı bilgilerini doldurun.

### 2. PostgreSQL + pgvector Servisi

```powershell
docker compose --env-file .env -f deploy/compose.yaml up -d
```

### 3. Python Bağımlılıkları

```powershell
uv sync --all-packages --group dev --group embedding --group documents
```

`documents` grubu belgeleri Docling ile okur. Kurulu değilse yerleşik okuyucu çalışır.
Aşağıdaki kontrol, PDF için sayfa düzeni ve Türkçe OCR modellerini de indirir:

```powershell
uv run --all-packages --group embedding --group documents python scripts/check_docling.py
```

### 4. Testler

Standart unit testler (PostgreSQL ve GPU gerektirmez):

```powershell
uv run --all-packages python -m pytest -q --tb=short
```

PostgreSQL + gerçek yerel Qwen3 ve BGE-M3 dahil tam regresyon:

```powershell
$env:RUN_POSTGRES_TESTS = "1"
$env:RUN_EMBEDDING_TESTS = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
uv run --all-packages --group embedding python -m pytest -q --tb=short
```

Lint kontrolü:

```powershell
uv run --all-packages --group embedding python -m ruff check .
```

### 5. Kurumsal Corpus Dense Embedding CLI

Dry-run (yazmasız kontrol):

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
uv run --all-packages --group embedding python -m patent_api.embedding_cli --source-import-id 1 --representation-type all --mode dry-run
```

Model `PATENT_EMBEDDING_MODEL` (`.env`) veya `--model` ile seçilir. Vektörler üretildikten sonra gerçek korpus üzerinde salt okunur kontrol:

```powershell
uv run --all-packages --group embedding python scripts/check_dense_retrieval.py
```

### Kurumsal veriyi genişletme

`Tarifname_Unsurlar_EPO_Split.xlsx` içinde olup ana Excel'de bulunmayan patentleri ekler. Önce ne
ekleneceğini gösterir, `--apply` verilmeden hiçbir şey yazmaz:

```powershell
uv run --all-packages --group embedding python scripts/update_corporate_data.py
uv run --all-packages --group embedding python scripts/update_corporate_data.py --apply
```

Eski veri silinmez. Uygulama en geniş veriyi kullanır; yeni verinin vektörleri tamamlanana kadar
kurumsal arama hata verir. Komut yarıda kalırsa aynı komutu yeniden çalıştırın.

### 6. Uygulamayı Tek Komutla Başlatma ve Durdurma (Windows Lokal + GPU)

PostgreSQL 16 + `pgvector` Docker üzerinde çalışırken, FastAPI (yerel CUDA hybrid retrieval), PostgreSQL Worker ve Next.js arayüzünü tek komutla başlatmak için:

```powershell
# Frontend production build (ilk kurulumda veya UI değişikliği sonrası)
cd apps/web
npm install
npm run build
cd ../..

# Tüm uygulamayı başlat (DB + Migrations + API + Worker + Frontend)
powershell -ExecutionPolicy Bypass -File scripts/start_app.ps1
```

Çalışan adresler:

- **Frontend (Uzman Çalışma Alanı)**: `http://127.0.0.1:3000`
- **FastAPI Backend**: `http://127.0.0.1:8000` (`/health`, `/ready`, `/docs`)

### Girdiler

**Yeni buluş** üç şey ister: araştırma raporu (gerekli), soru-cevap ve görseller. Başlık raporun
"Bu çalışmanın amacı ..." cümlesinden okunur, teknik analiz ekranında düzeltilebilir. Rapordaki
arama anahtarları, başka patentlerin anlatımı ve şekilleri buluşa karıştırılmaz; belge açıldığında
okunmayan paragraflar soluk görünür. BBF, D1/D2 gibi diğer belgeler belge adımından eklenir.

### Özet, görseller, arama kapsamı

- Teknik incelemede buluşun özeti düzenlenebilir ve onayla birlikte saklanır. Tanım,
  istem ve tarifname yazımında kullanılır.
- Unsur listesi yanlışsa **Kontrol** sekmesinden modele not yazılıp yeniden çıkarılabilir.
- Belgelerden çıkan her görsel, modelin ondan okuduklarıyla yan yana durur.
- **Kurumsal arama** en benzer 10 veya 5 patentte, sizin seçtiğiniz patentlerde ya da bütün
  veritabanında yapılır. Benzer patentler, onaylı unsur listesi patentlerin unsur listeleriyle
  karşılaştırılarak bulunur. Bu patentlerdeki aynı tür kayıtlardan en fazla ikisi öne alınır,
  gerisi bütün veritabanından gelir; kendi seçtiğiniz patentlerde arama dışarı çıkmaz.
- Uygulama eksik bilgi için soru sormaz; yanıtlar soru-cevap belgesiyle gelir.

### Test ekranı

- **Ana sayfa**: Yeni buluş, hazır örnek ve testlere giriş; buluş listesi ve bağlı model.
- **Genel bakış**: Sıradaki iş, sayılar, 26 adımın haritası, en uzun süren adımlar.
- **Adımlar** (sol menü): 26 adımın her birinde girdi, çıktı ve sonucun nasıl oluştuğu (arama puanları, modele
  gönderilen metin, yanıt, süre). Uzman onayları da buradadır.
- **Çalışma kaydı**: Her işlemde çalışan adımlar, süreleri ve model istekleri.
- **Testler**: Uydurma bir buluşu Word çıktısına kadar götürür, 15 kuralı dener. Her satır açılınca
  beklenen, görülen ve sunucuya giden istekler çıkar.

Aynı kontrol komut satırından: `cd apps/web; node e2e/acceptance.mjs`

Gerçek model için `.env`:

```
PATENT_LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=...
OPENROUTER_GENERATOR_MODEL=<model>
OPENROUTER_VISION_MODEL=<görsel okuyabilen model>
OPENROUTER_BUDGET_USD=2
```

İsteğe bağlı ayarlar:

| Ayar | Görevi | Boşsa |
|---|---|---|
| `OPENROUTER_GENERATOR_SEES_IMAGES=1` | Çizimler metinle aynı istekte gider. Model görsel okuyabilmeli | Çizim ayrı adımda okunur |
| `PATENT_SHARE_CORPORATE_DEFINITIONS=1` | Kurumun eski tanımları dış modele gider; genel tanım bununla yazılır | Gönderilmez, genel bölüm boş kalır |
| `PATENT_RERANKER_PATH=<klasör>` | Aramanın ilk 20 sonucunu cross-encoder yeniden sıralar | RRF sırası kullanılır |
| `PATENT_ASK_MISSING_INFORMATION=1` | API eksik bilgi soruları üretir, önemli olanlar istemi durdurur (arayüzde yoktur) | Soru üretilmez |
| `PATENT_LLM_TIMEOUT_SECONDS` | Tek istek için bekleme süresi | 180 |
| `PATENT_LLM_PARALLEL` | Aynı anda yazılan tanım sayısı | 4 |
| `PATENT_PROMPT_TECHNICAL_EXTRACTION=1` | Bir prompt'un eski sürümünü seçer | En yeni sürüm |

Promptlar `packages/prompts/<ad>.v<sürüm>.md` dosyalarındadır. Var olan sürümü değiştirmeyin, yeni
sürüm dosyası ekleyin; hangi sonucun hangi prompt'la üretildiği kayıtta kalır.

Cross-encoder modelini bir kez indirmek için:

```powershell
uv run --all-packages --group embedding hf download BAAI/bge-reranker-v2-m3 --local-dir storage/models/bge-reranker-v2-m3
```

Dış modele yalnızca gizliliği "Dış dil modeline gönderilebilir" seçilen buluşlar gider.

Uygulamayı güvenli biçimde durdurmak için (PostgreSQL volume'leri korunur):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/stop_app.ps1
```

> **Container profili**: API, Worker ve Frontend'i Docker Compose `app` profiliyle başlatmak isterseniz `.env` dosyası container içinde zorunlu değildir; ortam değişkenleri doğrudan Compose üzerinden aktarılır:
> `docker compose --env-file .env -f deploy/compose.yaml --profile app up -d --build`

## Dokümantasyon ve Raporlar

- Mimari: `docs/ARCHITECTURE.md`
- İlerleme takibi: `docs/experiments/IMPLEMENTATION_PROGRESS.md`
- V1 Uygulama Kabul Raporu: `docs/experiments/final_completion/V1_APPLICATION_ACCEPTANCE.md`
