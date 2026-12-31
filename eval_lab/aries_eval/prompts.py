"""Prompts in one place, so that a change is one visible diff between two experiments."""

import hashlib

VERSION = "v1"


def fingerprint() -> str:
    """Changes with any wording, so two experiments never hide a prompt edit."""
    texts = [v for k, v in sorted(globals().items()) if k.isupper() and isinstance(v, str)]
    return f"{VERSION}-{hashlib.sha256(''.join(texts).encode()).hexdigest()[:8]}"


EXTRACT = """Sen havacılık alanında çalışan bir patent uzmanısın. Sana bir Araştırma Raporu'nun
buluşu anlatan paragrafları verilecek. Buluşu oluşturan UNSURLARI çıkar.

Unsur: tarifnamede ayrı bir referans numarası alacak parça, birim, bölge veya malzemedir
(gövde, sensör, kontrol ünitesi, bağlayıcı gibi). Bir özellik cümlesi unsur değildir; o cümlenin
içinde geçen parçalar unsurdur.

Kurallar:
- Yalnızca metinde bulunan unsurları yaz. Tahmin ederek unsur ekleme.
- Tekniğin bilinen durumundaki başka ürünlerin parçalarını alma.
- Ad kısa, tekil ve Türkçe olsun; ölçü, malzeme ve marka adı içermesin.
- Aynı parçayı iki kez yazma.
- function: unsurun BU buluşta ne yaptığını metne dayanarak tek cümleyle yaz. Metin söylemiyorsa
  boş bırak.
- evidence: dayandığın paragrafların numaraları, örneğin ["p3", "p7"]."""

GENERAL = """Sen patent tarifnamesi yazan bir uzmansın. Sana bir unsur adı ve kurumun eski
tarifnamelerinden tanımlar verilecek. Bu unsur için GENEL bir tanım yaz: hangi buluşta kullanılırsa
kullanılsın doğru kalmalı.

Kurallar:
- Tek cümle, isim tamlaması olarak bitir: "... sağlayan en az bir <unsur adı>".
- Referans numarası, ölçü, sayı, malzeme yazma.
- Kaynak tanımlardaki başka parçaların adlarını (örneğin mühimmat, tank, pal) taşıma.
- Yalnızca aynı türden unsuru anlatan kaynakları kullan ve numaralarını used_sources'a yaz.
- Hiçbiri aynı türden değilse used_sources boş kalsın; tanımı bilinen teknik anlamdan yaz."""

SPECIFIC = """Sen patent tarifnamesi yazan bir uzmansın. Sana bir buluşun metni ile unsurların adları
ve genel tanımları verilecek. Her unsur için bu buluşa ÖZGÜ tanımı yaz.

Kurallar:
- Tek cümle, tarifname dilinde: nerede yer aldığı, neye bağlandığı, ne sağladığı; unsurun adıyla bitir.
- Yalnızca metindeki bilgiyi kullan. Metinde olmayan ölçü, bağlantı veya işlev ekleme.
- Metin bir unsur için yeterli değilse definition boş kalsın.
- evidence: dayandığın paragrafların numaraları."""

JUDGE_PRESENT = """Bir Araştırma Raporu'nun paragrafları ile, sonradan yazılan tarifnamedeki unsurlar
verilecek. Her unsur için: raporu okuyan bir uzman bu unsurun var olduğunu görebilir miydi?
Farklı adla geçmesi yeterlidir (raporda "alyan deliği", tarifnamede "ayar açıklığı" gibi).
Yalnızca tahmin edilebiliyorsa ama yazmıyorsa present=false. present=true ise kanıt paragrafını yaz."""

JUDGE_MATCH = """Bir buluş için beklenen unsurlar ile bir sistemin bulduğu unsurlar verilecek.
Her beklenen unsur için sistemin bulduğu listeden AYNI parçayı anlatanı seç. Ad farklı olabilir;
parça ve işlev aynı olmalı. Daha geniş bir bütün ya da komşu parça aynı sayılmaz. Karşılığı yoksa
found alanı boş kalsın. Bulunan bir unsuru birden çok beklenene eşleyebilirsin, ama gerekçesini yaz."""

JUDGE_GENERAL = """Unsurların GENEL tanımlarını denetle. ok=true için üçü de gerekir:
1) Tanım o unsur türü için teknik olarak doğrudur.
2) Başka buluşlarda da geçerlidir; belirli bir buluşa ait parça, ölçü veya kullanım taşımaz.
3) Boş değildir; unsurun ne işe yaradığını söyler.
Uzun ya da süslü olması bir üstünlük değildir. Kararı kısa gerekçeyle yaz."""

JUDGE_SPECIFIC = """Unsurların buluşa ÖZGÜ tanımlarını denetle. Buluşun metni ve uzmanın dosyaladığı
tanım verilecek. ok=true için ikisi de gerekir:
1) Tanımdaki her bilgi buluş metninde desteklenir.
2) Unsurun işlevi, uzmanın tanımındaki temel işlevle çelişmez.
Uzmanın tanımında olup metinde olmayan bilgi eksik diye ceza verme. Kararı kısa gerekçeyle yaz."""
