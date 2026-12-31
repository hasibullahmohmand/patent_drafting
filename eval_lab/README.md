# ARIES değerlendirme laboratuvarı

Yalnızca geliştirme ve test için. Uygulama bu klasörü kullanmaz, bu klasör de uygulamayı
değiştirmez. `main` dalına gönderilmez; `data/`, `runs/` ve `cache/` hiçbir dala girmez.

## Ne ölçüyoruz?

Bir **trace**, bir buluşun baştan sona tek çalışmasıdır. Bir **span**, o çalışmanın içindeki tek
adımdır: bir LangGraph node'u, bir arama ya da bir model çağrısı. İkisini de LangChain
callback'leriyle topluyoruz (`tracing.py`). LangSmith kapalıdır, kayıtlar bu bilgisayarda kalır.

| Aşama (node) | Ne yapar | Doğru sayılması için |
|---|---|---|
| Unsur çıkarımı | Rapordan unsurları bulur (LLM) | Raporda bulunan beklenen unsur yakalanmalı |
| En yakın 5 patent | Kurumsal patentlerden 5'ini seçer | Unsurun kurumsal kaydı bu 5 patentte olmalı |
| Tanım arama | Her unsur için ayrı arar | Aynı adlı kurumsal kayıt sonuçlarda olmalı |
| Genel tanım | Her unsur için bir istek (LLM) | Kural denetimi ve hakem |
| Buluşa özgü tanım | Metne dayalı tanım (LLM) | Hakem, uzmanın dosyaladığı tanımla karşılaştırır |

Bir unsur ilk aşamada kaçarsa sonraki aşamalar suçlanmaz: hata, **ilk bozulan** aşamaya yazılır.

## Hangi dosya ne işe yarıyor?

| Veri | Görevi |
|---|---|
| `data/raw` Excel'i (340 patent) | Kurumsal bilgi tabanı. Aramalar burada yapılır |
| Lift Up ve DaVinci **Araştırma Raporları** | Test girdisi. Bilgi tabanına eklenmez |
| Aynı P numarasının Excel'deki unsurları | Cevap anahtarı. O vaka denenirken aramadan gizlenir |
| DaVinci bildirim formları | TC kimlik no ve e-posta içerir. Bu laboratuvar okumaz |
| `application_as_filed`, `Tarifname` | Sonuç belgesi. Modele verilirse cevabı vermiş oluruz |

## Kurulum (bir kez)

```powershell
cd C:\patent_drafting\eval_lab
uv venv --python 3.12
uv pip install -r requirements.txt
```

`C:\patent_drafting\.env` dosyasına anahtarı ekleyin. Sohbete, koda veya ekran görüntüsüne koymayın:

```
OPENROUTER_API_KEY=...
```

## Sırayla deneme

Aşağıda `aries`, `.venv\Scripts\python -m aries_eval` demektir. PowerShell'de bir kez tanımlayın:

```powershell
function aries { .venv\Scripts\python -m aries_eval @args }
```

**1. Bağlantı.** Şirket verisi göndermez.

```powershell
aries modeller --ucretsiz
aries kontrol --model <model>
```

**2. Test vakaları.** 17 vaka hazır gelir. Yeniden üretmek için:

```powershell
aries hazirla "<Lift Up zip>" "<DaVinci zip>"
```

**3. Cevap anahtarı.** Tarifnamedeki unsurların çoğunu vekil sonradan ekler. Raporda olmayan bir
unsuru modele hata yazmamak için hakem her unsuru raporda arar, paragrafını gösterir:

```powershell
aries anahtar --model <hakem>
```

`data\answer_key\cevap_anahtari.xlsx` içindeki son sütuna E/H yazarsanız sizin kararınız geçerli
olur ve komut yeniden çalışsa da korunur.

**4. Tek vaka, sonra hepsi.**

```powershell
aries calistir --model <üreten> --hakem <hakem> --vaka P0056 --ad ilk
aries calistir --model <üreten> --hakem <hakem> --tekrar 3 --ad temel
```

`runs\<deney>\rapor.xlsx`: Özet, Unsurlar, Tanımlar, Vakalar, Spanlar. Tam girdi ve çıktılar
`spans.jsonl` içindedir.

**5. Hakemi denetleyin.** `Tanımlar` sayfasındaki "İnsan (E/H)" sütunlarını en az 30 satır doldurun:

```powershell
aries hakem-uyumu <deney>
```

Uyum %80'in altındaysa hakemin oranlarına güvenmeyin; önce hakem prompt'unu düzeltin.

**6. Düzelt ve karşılaştır.** Her seferinde **tek şey** değiştirin.

```powershell
aries karsilastir <önceki deney> <sonraki deney>
```

RED: tabloda en çok kök neden taşıyan aşamayı seçin. GREEN: `prompts.py` ya da arama ayarını
değiştirip yeniden çalıştırın. REFACTOR: oran korunurken sadeleştirin. İyileşen yöntem bundan sonra
uygulamaya taşınır.

### Uygulamanın yöntemlerini karşılaştırma

Anisa'nın dalından uygulamaya alınan üç yöntem aynı vakalarda, eski hâliyle yan yana ölçülür.
Promptlar doğrudan `..\packages\prompts` klasöründen okunur; orada yeni sürüm yazınca burada da denenir.

| Soru | Önce | Sonra |
|---|---|---|
| Ayrıntılı Türkçe prompt daha mı iyi? | `--unsur v1 --son-asama extract_elements` | `--unsur v2 --son-asama extract_elements` |
| Çizimi de göndermek işe yarıyor mu? | `--unsur v2 --son-asama extract_elements` | aynısı ve `--cizimli` |
| Genel ve özgü tanımı ayırmak daha mı iyi? | `--dogru-unsurlarla --tanim karma` | `--dogru-unsurlarla --tanim uygulama` |

`--cizimli` görsel okuyan model ister. Çizimler raporun kendisinden alınır; içlerindeki yazılar kişisel
veri denetiminden geçmez, bu yüzden `data\cases\<vaka>` klasörüne bir kez göz atın. `uygulama`
tanım yöntemi unsur başına üç istek yapar; önce bir iki vakayla deneyin.

`--dogru-unsurlarla` çıkarımı atlar ve cevap anahtarındaki unsurları verir. Böylece arama ve tanım
aşamaları, çıkarım hatalarından bağımsız ölçülür.

## Arama ablation'ı

LLM ve API gerektirmez:

```powershell
aries arama-deneyi
```

Qwen, BGE-M3 ve cross-encoder için ekran kartlı ortam gerekir. Projenin kendi ortamıyla:

```powershell
uv run --project .. --all-packages --group embedding --with-requirements requirements.txt `
  python -m aries_eval arama-deneyi `
  --embedding ..\storage\models\qwen3-embedding-0.6b\97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3\runtime
```

`calistir` komutuna `--arama hybrid --embedding <klasör> --reranker BAAI/bge-reranker-v2-m3`
eklenince BM25 + anlamsal arama + RRF + cross-encoder birlikte çalışır. Ekran kartı yetmezse
`colab.ipynb` aynı işi Colab'da yapar.

## Maliyet ve gizlilik

- Ücretsiz modeller dakikada 20 istekle sınırlıdır; günlük sınır 50, hesaba toplam 10 $ yüklendiyse
  1000'dir. `kontrol` kalan hakkı gösterir.
- Aynı soru iki kez ödenmez: yanıtlar `cache/` içinde durur. `--tekrar` bilerek yeniden sorar.
- Ücretli model `--ucretli --butce 2` olmadan çalışmaz; bütçe dolunca elindeki sonucu yazar.
- İstekler varsayılan olarak yalnızca veriyi saklamayan sağlayıcılara gider. Ücretsiz modellerin bir
  kısmı bu yüzden 404 verir. `--egitim-izni` bu korumayı kaldırır; TUSAŞ raporlarıyla kullanmayın.
- 11 haneli numara, e-posta veya telefon içeren metin gönderilmez.
