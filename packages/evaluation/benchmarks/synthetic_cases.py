"""Synthetic evaluation pilot (``synthetic_pilot_v1``): invented Turkish cases with gold labels.

Why this module exists
----------------------
Model experiments through external APIs may only use synthetic or explicitly authorized public data.
This module provides small, hand-written invention cases (no corporate content, synthetic project
codes P91xx/P92xx, invented publication numbers) with gold labels for every agent:

* gold elements (names, aliases, local reference numbers) vs prior-art distractors and research
  features that a model must *not* return as elements;
* a synthetic historical knowledge base with same-name hard negatives (invention-specific details),
  synonyms and different-name equivalents, unrelated head-word matches, an own-family entry that
  the leakage filter must exclude, and an element with no relevant historical definition (no-match);
* graded retrieval relevance (0 irrelevant, 1 partially reusable, 2 directly reusable);
* expected general concepts, case facts and forbidden transfers for the definition branches.

Gold labels here are written by the developer for the synthetic texts; they are a controlled test
set, not expert ground truth for the real data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from domain.normalization import normalize_element_name, normalize_text
from rag.retrieval.corpus import CorpusEntry, family_key

DATASET_ID = "synthetic_pilot_v1"


@dataclass(frozen=True)
class GoldElement:
    name: str
    reference: str | None
    aliases: tuple[str, ...] = ()
    general_concepts: tuple[str, ...] = ()  # stems expected in a good general definition
    case_facts: tuple[str, ...] = ()  # stems expected in the case-specific description
    forbidden_in_general: tuple[str, ...] = ()  # invention-specific details that must not move into the general branch


@dataclass(frozen=True)
class SyntheticCase:
    case_id: str
    role: str
    title: str
    text: str
    elements: tuple[GoldElement, ...]
    prior_art_elements: tuple[str, ...]
    research_features: tuple[str, ...]
    qrels: dict = field(default_factory=dict)  # element name -> {definition_id: grade}


CASES: tuple[SyntheticCase, ...] = (
    SyntheticCase(
        case_id="synthetic:P9101", role="invention_disclosure_form",
        title="Hava aracı ekipmanları için titreşim sönümleyici montaj sistemi",
        text="""Buluş Başlığı: Hava aracı ekipmanları için titreşim sönümleyici montaj sistemi
## Tekniğin bilinen durumu
Mevcut sistemlerde ekipmanlar, sabit bir metal braket ve kauçuk takoz ile gövdeye bağlanmaktadır.
US2099000001A1 numaralı patentte bir yay paketi ve sabitleme cıvatası kullanılmaktadır.
## Buluşunuzun tekniğin bilinen durumundan farklı olan unsurları
Buluşa konu montaj sistemi; ekipmanın oturduğu bir taşıyıcı plaka (1), taşıyıcı plakayı gövdeye bağlayan elastomer sönümleyici (2), sönümleyicinin hareketini sınırlayan bir sınırlayıcı pim (3) ve titreşimi ölçen bir ivme sensörü (4) içermektedir.
Taşıyıcı plaka (1), elastomer sönümleyiciler (2) üzerinde yüzer şekilde konumlanır.
Sınırlayıcı pim (3), aşırı yük durumunda taşıyıcı plakanın düşey hareketini durdurur.
İvme sensörü (4), taşıyıcı plaka (1) üzerine yerleştirilmiştir ve titreşim seviyesini kaydeder.
## Buluşun avantajları
Buluş sayesinde ekipmana iletilen titreşim azaltılır ve bakım aralıkları uzar.""",
        elements=(
            GoldElement("taşıyıcı plaka", "1", ("montaj plakası",), ("ekipman", "yerleştir"), ("yüzer", "sönümley"), ("alüminyum", "3 mm")),
            GoldElement("elastomer sönümleyici", "2", ("titreşim yalıtıcı", "elastomer takoz"), ("titreşim", "elastomer"), ("gövde", "bağla"), ("dört adet",)),
            GoldElement("sınırlayıcı pim", "3", ("hareket sınırlayıcı",), ("hareket", "sınırla"), ("aşırı yük", "düşey"), ()),
            GoldElement("ivme sensörü", "4", ("ivmeölçer",), ("ivme", "ölç"), ("taşıyıcı plaka", "kaydeder"), ("piezoelektrik",)),
        ),
        prior_art_elements=("metal braket", "kauçuk takoz", "yay paketi", "sabitleme cıvatası"),
        research_features=("ekipmana iletilen titreşim azaltılır", "bakım aralıkları uzar"),
    ),
    SyntheticCase(
        case_id="synthetic:P9102", role="invention_disclosure_form",
        title="İnsansız hava aracı için katlanabilir kanat kilitleme mekanizması",
        text="""Buluş Başlığı: İnsansız hava aracı için katlanabilir kanat kilitleme mekanizması
## Tekniğin bilinen durumu
Bilinen çözümlerde kanatlar hidrolik piston ile katlanmakta ya da sabit kanat bağlantısı kullanılmaktadır.
## Buluşunuzun tekniğin bilinen durumundan farklı olan unsurları
Mekanizma; kanadı gövdeye döner şekilde bağlayan bir menteşe (10), açık konumda kanadı tutan bir kilit mandalı (11), mandalı kilitli konuma iten bir yay elemanı (12) ve mandalı serbest bırakan bir serbest bırakma kolu (13) içermektedir.
Serbest bırakma kolu (13) çekildiğinde kilit mandalı (11) geri çekilir ve kanat menteşe (10) etrafında katlanır.
## Buluşun avantajları
Kanatların hızlı katlanması sağlanır ve depolama hacmi azalır.""",
        elements=(
            GoldElement("menteşe", "10", ("mafsal",), ("dön", "bağla"), ("kanat", "gövde"), ()),
            GoldElement("kilit mandalı", "11", ("mandal",), ("kilitle", "tut"), ("açık konum", "kanad"), ()),
            GoldElement("yay elemanı", "12", ("yay",), ("kuvvet", "it"), ("mandal",), ("çelik",)),
            GoldElement("serbest bırakma kolu", "13", ("açma kolu",), ("serbest", "bırak"), ("çekildiğinde", "mandal"), ()),
        ),
        prior_art_elements=("hidrolik piston", "sabit kanat bağlantısı"),
        research_features=("kanatların hızlı katlanması", "depolama hacmi azalır"),
    ),
    SyntheticCase(
        case_id="synthetic:P9103", role="invention_disclosure_form",
        title="Yakıt deposu için manyetik seviye ölçüm düzeneği",
        text="""Buluş Başlığı: Yakıt deposu için manyetik seviye ölçüm düzeneği
## En yakın patentler
EP9800000001B1 numaralı patentte kapasitif prob ve mekanik gösterge ile seviye ölçülmektedir.
## Buluşunuzun tekniğin bilinen durumundan farklı olan unsurları
Düzenek; yakıt yüzeyinde yüzen bir şamandıra (20), şamandırayı düşey eksende yönlendiren bir kılavuz çubuk (21), şamandıranın konumunu algılayan bir manyetik sensör (22) ve sensör sinyalini seviye bilgisine dönüştüren bir sinyal işleme kartı (23) içermektedir.
Şamandıra (20) içinde bir mıknatıs bulunur ve manyetik sensör (22) kılavuz çubuk (21) boyunca dizilmiştir.
## Buluşun avantajları
Ölçüm doğruluğu artar ve hareketli mekanik gösterge ihtiyacı ortadan kalkar.""",
        elements=(
            GoldElement("şamandıra", "20", ("yüzer eleman",), ("yüz", "sıvı"), ("mıknatıs", "yakıt"), ()),
            GoldElement("kılavuz çubuk", "21", ("kılavuz mil",), ("yönlendir",), ("düşey", "şamandıra"), ()),
            GoldElement("manyetik sensör", "22", ("hall sensörü",), ("manyetik", "algıla"), ("kılavuz çubuk", "dizil"), ()),
            GoldElement("sinyal işleme kartı", "23", ("elektronik kart",), ("sinyal", "işle"), ("seviye bilgisi",), ()),
        ),
        prior_art_elements=("kapasitif prob", "mekanik gösterge"),
        research_features=("ölçüm doğruluğu artar", "mekanik gösterge ihtiyacı ortadan kalkar"),
    ),
    SyntheticCase(
        case_id="synthetic:P9104", role="research_report",
        title="Kabin içi hava dağıtım kanalı",
        text="""## Yönetici özeti
Bu rapor, kabin içi hava dağıtımına ilişkin buluşun patentlenebilirliğini değerlendirmektedir.
## Mevcut patentler
US2099000002A1 numaralı patentte sabit menfez ve sabit hava borusu ile dağıtım yapılmaktadır.
## Buluşun unsurları
Buluşa göre sistem; havayı kabin bölgelerine ileten bir dağıtım kanalı (30), kanal çıkışını açıp kapatan ayarlanabilir kapak (31), kanal içindeki debiyi ölçen bir akış sensörü (32) ve kapak konumunu sensör verisine göre ayarlayan bir kontrol ünitesi (33) içermektedir.
## Değerlendirme
Ayarlanabilir kapak (31) ve kontrol ünitesi (33) birlikte bölgesel konfor kontrolü sağlar.""",
        elements=(
            GoldElement("dağıtım kanalı", "30", ("hava kanalı",), ("hava", "ilet"), ("kabin bölge",), ()),
            GoldElement("ayarlanabilir kapak", "31", ("klape",), ("aç", "kapa"), ("kanal çıkış",), ()),
            GoldElement("akış sensörü", "32", ("debi sensörü",), ("debi", "ölç"), ("kanal iç",), ()),
            GoldElement("kontrol ünitesi", "33", ("kontrol birimi",), ("kontrol",), ("kapak konum", "sensör veri"), ()),
        ),
        prior_art_elements=("sabit menfez", "sabit hava borusu"),
        research_features=("bölgesel konfor kontrolü",),
    ),
)

# (definition_id, family code, element name, definition text, patent title)
_KB_ROWS = (
    # taşıyıcı plaka: general (2), hard negative with specifics (1), synonym (2), head-word unrelated (0), OWN FAMILY (must be excluded)
    ("sdef_001", "P9201", "taşıyıcı plaka", "Üzerine ekipman veya bileşen yerleştirilen ve yükü bağlı olduğu yapıya aktaran plaka biçimli eleman.", "Ekipman taşıma sistemi"),
    ("sdef_002", "P9202", "taşıyıcı plaka", "Alt gövdenin (5) ön kısmına dört adet cıvata (7) ile sabitlenen, 3 mm kalınlığında alüminyum plaka.", "Kamera yuvası"),
    ("sdef_003", "P9203", "montaj plakası", "Bir cihazın üzerine monte edildiği ve cihazı taşıyan yapıya bağlayan düz plaka.", "Cihaz montaj düzeneği"),
    ("sdef_004", "P9204", "baskı plakası", "Matbaa makinesinde kâğıda baskı yapan, mürekkep taşıyan plaka.", "Baskı makinesi"),
    ("sdef_005", "P9101", "taşıyıcı plaka", "Ekipmanın oturduğu ve sönümleyiciler üzerinde yüzen plaka.", "Önceki aile başvurusu"),
    # elastomer sönümleyici
    ("sdef_006", "P9205", "elastomer sönümleyici", "Elastomer malzemeden yapılmış, iki yapı arasında titreşimi sönümleyerek iletimini azaltan eleman.", "Titreşim yalıtım sistemi"),
    ("sdef_007", "P9206", "titreşim yalıtıcı", "Bağlı olduğu yapılar arasında titreşim iletimini azaltan esnek eleman.", "Motor bağlantısı"),
    ("sdef_008", "P9207", "elastomer sönümleyici", "Pervane göbeğinin (12) çevresine dört adet yerleştirilen, 45 Shore sertliğinde sönümleyici.", "Pervane düzeneği"),
    # sınırlayıcı pim
    ("sdef_009", "P9208", "sınırlayıcı pim", "Bir parçanın hareket aralığını mekanik olarak sınırlayan pim.", "Hareket sınırlama düzeneği"),
    ("sdef_010", "P9209", "pim", "İki parçayı birbirine hizalayan silindirik bağlantı elemanı.", "Bağlantı sistemi"),
    # ivme sensörü
    ("sdef_011", "P9210", "ivmeölçer", "Bağlı olduğu yapının ivmesini ölçerek elektrik sinyaline dönüştüren sensör.", "Titreşim izleme sistemi"),
    ("sdef_012", "P9211", "ivme sensörü", "Kanat ucuna (3) yerleştirilen piezoelektrik ivme sensörü.", "Kanat izleme"),
    # menteşe / kilit mandalı / yay elemanı / serbest bırakma kolu
    ("sdef_013", "P9212", "menteşe", "İki parçayı birbirine göre bir eksen etrafında dönebilecek şekilde bağlayan eleman.", "Kapak mekanizması"),
    ("sdef_014", "P9213", "mafsal", "Bağladığı parçalar arasında dönme hareketine izin veren bağlantı elemanı.", "Robot kolu"),
    ("sdef_015", "P9214", "kilit mandalı", "Bir parçayı belirli bir konumda tutmak için yuvaya geçen ve geri çekilebilen mandal.", "Kapı kilidi"),
    ("sdef_016", "P9215", "yay elemanı", "Esnek deformasyonla kuvvet uygulayan ve bir parçayı belirli bir konuma iten eleman.", "Geri dönüş mekanizması"),
    ("sdef_017", "P9216", "yay elemanı", "Gövdenin (2) içine yerleştirilen, 0,8 mm tel çapında çelik helisel yay.", "Valf"),
    # şamandıra / kılavuz çubuk / manyetik sensör / sinyal işleme kartı
    ("sdef_018", "P9217", "şamandıra", "Sıvı yüzeyinde yüzerek sıvı seviyesiyle birlikte hareket eden eleman.", "Seviye göstergesi"),
    ("sdef_019", "P9218", "kılavuz çubuk", "Bir parçanın belirli bir eksen boyunca hareketini yönlendiren çubuk.", "Lineer hareket sistemi"),
    ("sdef_020", "P9219", "hall sensörü", "Manyetik alanı algılayarak elektrik sinyali üreten sensör.", "Konum algılama"),
    ("sdef_021", "P9220", "manyetik sensör", "Manyetik alan değişimini algılayan ve konum bilgisine dönüştüren sensör.", "Konum ölçüm düzeneği"),
    ("sdef_022", "P9221", "sinyal işleme kartı", "Sensörlerden gelen sinyalleri işleyerek anlamlı veriye dönüştüren elektronik kart.", "Ölçüm sistemi"),
    # dağıtım kanalı / ayarlanabilir kapak / akış sensörü / kontrol ünitesi
    ("sdef_023", "P9222", "hava kanalı", "Havayı bir noktadan diğerine ileten kanal.", "Havalandırma sistemi"),
    ("sdef_024", "P9223", "klape", "Bir akış kesitini açıp kapatarak akışı düzenleyen hareketli kapak.", "Akış kontrol düzeneği"),
    ("sdef_025", "P9224", "debi sensörü", "Bir akışkanın birim zamandaki akış miktarını ölçen sensör.", "Akış ölçümü"),
    ("sdef_026", "P9225", "kontrol ünitesi", "Sensör verilerine göre bağlı bileşenleri yöneten elektronik birim.", "Kontrol sistemi"),
    ("sdef_027", "P9226", "kontrol ünitesi", "Kokpit panelinin (14) arkasına yerleştirilen ve üç adet röleyi (15) süren kontrol ünitesi.", "Kokpit sistemi"),
    # distractors for prior-art names and unrelated text
    ("sdef_028", "P9227", "metal braket", "Ekipmanı gövdeye sabitleyen metal destek parçası.", "Braket sistemi"),
    ("sdef_029", "P9228", "kauçuk takoz", "Darbeleri sönümlemek için kullanılan kauçuk blok.", "Takoz"),
    ("sdef_030", "P9229", "pompa", "Akışkanı basınçlandırarak ileten makine.", "Pompa düzeneği"),
)

# Graded relevance per element (0 irrelevant, 1 partially reusable, 2 directly reusable). Unlisted pairs are 0.
_QRELS = {
    "taşıyıcı plaka": {"sdef_001": 2, "sdef_002": 1, "sdef_003": 2, "sdef_004": 0},
    "elastomer sönümleyici": {"sdef_006": 2, "sdef_007": 2, "sdef_008": 1, "sdef_029": 1},
    "sınırlayıcı pim": {"sdef_009": 2, "sdef_010": 0},
    "ivme sensörü": {"sdef_011": 2, "sdef_012": 1},
    "menteşe": {"sdef_013": 2, "sdef_014": 2},
    "kilit mandalı": {"sdef_015": 2},
    "yay elemanı": {"sdef_016": 2, "sdef_017": 1},
    "serbest bırakma kolu": {},  # no relevant historical definition: expected no-match
    "şamandıra": {"sdef_018": 2},
    "kılavuz çubuk": {"sdef_019": 2},
    "manyetik sensör": {"sdef_021": 2, "sdef_020": 2},
    "sinyal işleme kartı": {"sdef_022": 2},
    "dağıtım kanalı": {"sdef_023": 2},
    "ayarlanabilir kapak": {"sdef_024": 2},
    "akış sensörü": {"sdef_025": 2},
    "kontrol ünitesi": {"sdef_026": 2, "sdef_027": 1},
}


def synthetic_corpus() -> list[CorpusEntry]:
    out = []
    for def_id, code, name, text, title in _KB_ROWS:
        out.append(CorpusEntry(definition_id=def_id, element_id=f"sel_{def_id}", document_id=f"sdoc_{code}", parent_project_code=code,
                               family_key=family_key(code), element_name=name, element_name_normalized=normalize_element_name(name),
                               definition_text=text, definition_text_normalized=normalize_text(text), patent_title=title,
                               cooccurring_elements=()))
    return out


def qrels_for(element_name: str) -> dict[str, int]:
    return dict(_QRELS.get(normalize_element_name(element_name), {}))


def case_by_id(case_id: str) -> SyntheticCase:
    return next(c for c in CASES if c.case_id == case_id)


def gold_lookup(name: str) -> tuple[SyntheticCase, GoldElement] | None:
    norm = normalize_element_name(name)
    for case in CASES:
        for g in case.elements:
            if norm == normalize_element_name(g.name) or norm in {normalize_element_name(a) for a in g.aliases}:
                return case, g
    return None
