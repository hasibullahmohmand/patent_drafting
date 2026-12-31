"""Synthetic Development & Holdout Evaluation Datasets (Phase 4).

All references are explicitly marked as synthetic development references
(NOT expert-approved gold standards). Gold references MUST NEVER be injected
into generator prompts.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Literal

DATASET_VERSION = "dev-eval-v1.0"


@dataclass(frozen=True, slots=True)
class ExpectedElementRef:
    canonical_name: str
    reference_number: str | None
    category: str
    expected_function_keywords: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ExpectedPropertyRef:
    element_name: str
    property_name: str
    value: str
    unit: str | None = None
    condition: str | None = None


@dataclass(frozen=True, slots=True)
class ExpectedRelationRef:
    subject: str
    predicate: str
    obj: str


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    case_id: str
    dataset_version: str
    split: Literal["development", "holdout"]
    title: str
    technical_field: str
    scenario_tags: tuple[str, ...]
    document_text: str
    prior_art_text: str
    visual_caption_notes: str = ""
    expected_elements: tuple[ExpectedElementRef, ...] = ()
    expected_properties: tuple[ExpectedPropertyRef, ...] = ()
    expected_relations: tuple[ExpectedRelationRef, ...] = ()
    expected_missing_info_keywords: tuple[str, ...] = ()
    expected_conflict_keywords: tuple[str, ...] = ()
    expected_alternative_embodiments: tuple[str, ...] = ()
    expected_min_claims: int = 2
    reference_label_status: Literal["synthetic_dev_reference_not_expert_approved"] = (
        "synthetic_dev_reference_not_expert_approved"
    )
    document_hash: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "document_hash",
            hashlib.sha256(self.document_text.encode("utf-8")).hexdigest(),
        )


def assert_no_gold_leakage(prompt_text: str, case: EvaluationCase) -> None:
    """Guard ensuring gold reference structures are never injected into generator prompts."""
    forbidden_markers = (
        "expected_elements",
        "expected_properties",
        "expected_relations",
        "synthetic_dev_reference_not_expert_approved",
        f"gold_reference:{case.case_id}",
    )
    lower = prompt_text.lower()
    for marker in forbidden_markers:
        if marker.lower() in lower:
            raise ValueError(
                f"Gold reference leakage detected in generator prompt (marker='{marker}')."
            )


def get_development_dataset() -> tuple[EvaluationCase, ...]:
    """Return the 4 synthetic development evaluation cases covering all 10 scenario types."""
    return (
        EvaluationCase(
            case_id="CASE-DEV-01",
            dataset_version=DATASET_VERSION,
            split="development",
            title="Aktif Termal Basınç Dengeleme Düzeneği",
            technical_field="havacılık yakıt ve hidrolik sistemleri",
            scenario_tags=(
                "multi_element",
                "measurements_units",
                "relations",
                "alternative_embodiment",
                "missing_info",
                "independent_dependent_claims",
            ),
            document_text=(
                "Buluş, bir yakıt hattında termal genleşmeyi ve basıncı dengeleyen aktif "
                "termal basınç dengeleme düzeneği ile ilgilidir.\n"
                "Gövde (10) alüminyum alaşımdan üretilmiştir ve ana akış kanalını barındırır.\n"
                "Sıcaklık sensörü (20) gövde (10) içerisindeki yakıt sıcaklığını -55 °C ile "
                "+125 °C aralığında ölçer ve kontrol ünitesine (50) iletir.\n"
                "Basınç sensörü (30) hat basıncını 0 bar ile 40 bar aralığında ölçer.\n"
                "Oransal valf (40) kontrol ünitesi (50) sinyaline göre tahrik mekanizması (60) "
                "tarafından kademesiz ayarlanır.\n"
                "Alternatif uygulamada tahrik mekanizması (60) piezoelektrik eyleyici olabilir.\n"
                "Not: Acil enerji kesintisinde valf emniyet konumu henüz belirlenmemiştir."
            ),
            prior_art_text=(
                "Referans EP-SYNTH-001: Geleneksel gövde (10) içerisinde yalnızca giriş basıncını "
                "ölçen basınç sensörü (30) ve mekanik yaylı çek valf bulunur; sıcaklık sensörü "
                "ve aktif oransal valf bulunmaz."
            ),
            expected_elements=(
                ExpectedElementRef("Gövde", "10", "housing", ("kanal", "alüminyum")),
                ExpectedElementRef("Sıcaklık Sensörü", "20", "sensor", ("sıcaklık", "ölçer")),
                ExpectedElementRef("Basınç Sensörü", "30", "sensor", ("basınç", "ölçer")),
                ExpectedElementRef("Oransal Valf", "40", "valve", ("kademesiz", "akış")),
                ExpectedElementRef("Kontrol Ünitesi", "50", "controller", ("sinyal", "kontrol")),
                ExpectedElementRef("Tahrik Mekanizması", "60", "actuator", ("ayarlar", "tahrik")),
            ),
            expected_properties=(
                ExpectedPropertyRef("Gövde", "material", "alüminyum alaşım"),
                ExpectedPropertyRef("Sıcaklık Sensörü", "temperature_range", "-55..+125", "°C"),
                ExpectedPropertyRef("Basınç Sensörü", "pressure_range", "0..40", "bar"),
            ),
            expected_relations=(
                ExpectedRelationRef("Sıcaklık Sensörü", "bağlıdır", "Kontrol Ünitesi"),
                ExpectedRelationRef("Tahrik Mekanizması", "ayarlar", "Oransal Valf"),
            ),
            expected_missing_info_keywords=("emniyet konumu", "enerji kesintisi"),
            expected_alternative_embodiments=("piezoelektrik eyleyici",),
            expected_min_claims=2,
        ),
        EvaluationCase(
            case_id="CASE-DEV-02",
            dataset_version=DATASET_VERSION,
            split="development",
            title="Çift Basınç Algılamalı Emniyet Tahliye Sistemi",
            technical_field="hidrolik emniyet sistemleri",
            scenario_tags=(
                "similar_named_elements",
                "conditional_properties",
                "measurements_units",
                "independent_dependent_claims",
            ),
            document_text=(
                "Sistem, giriş hattı basıncını izleyen bir giriş basınç sensörü (10) ve filtre "
                "üzerindeki basınç farkını ölçen bir diferansiyel basınç sensörü (20) içerir.\n"
                "Güvenlik valfi (30), giriş basıncı 65 bar değerini aştığında hattı keser.\n"
                "Tahliye valfi (40), diferansiyel basınç 5 bar üzerine çıktığında baypas "
                "kanalını açar.\n"
                "Elektronik kontrol birimi (50) 24 V DC ile beslenir; besleme kesildiğinde "
                "tahliye valfi (40) normalde açık konumda kalır."
            ),
            prior_art_text=(
                "Referans US-SYNTH-002: Yalnızca tek bir hat basınç sensörü ve manuel tahliye "
                "vanası içeren basit hidrolik devre."
            ),
            expected_elements=(
                ExpectedElementRef("Giriş Basınç Sensörü", "10", "sensor", ("giriş", "basınç")),
                ExpectedElementRef(
                    "Diferansiyel Basınç Sensörü", "20", "sensor", ("fark", "filtre")
                ),
                ExpectedElementRef("Güvenlik Valfi", "30", "valve", ("keser", "65 bar")),
                ExpectedElementRef("Tahliye Valfi", "40", "valve", ("baypas", "açar")),
                ExpectedElementRef("Elektronik Kontrol Birimi", "50", "controller", ("24 V DC",)),
            ),
            expected_properties=(
                ExpectedPropertyRef(
                    "Güvenlik Valfi", "threshold_pressure", "65", "bar", "aştığında"
                ),
                ExpectedPropertyRef(
                    "Tahliye Valfi", "bypass_threshold", "5", "bar", "üzerine çıktığında"
                ),
                ExpectedPropertyRef("Elektronik Kontrol Birimi", "supply_voltage", "24", "V DC"),
            ),
            expected_relations=(
                ExpectedRelationRef("Güvenlik Valfi", "keser", "Giriş Basınç Sensörü"),
                ExpectedRelationRef("Tahliye Valfi", "açar", "Diferansiyel Basınç Sensörü"),
            ),
            expected_min_claims=2,
        ),
        EvaluationCase(
            case_id="CASE-DEV-03",
            dataset_version=DATASET_VERSION,
            split="development",
            title="Çelişkili Malzeme ve Görsel Referanslı Isı Değiştirici",
            technical_field="termal yönetim sistemleri",
            scenario_tags=(
                "conflicting_document",
                "visual_text_mismatch",
                "missing_info",
                "measurements_units",
            ),
            document_text=(
                "Buluş bir kanatçıklı ısı değiştirici düzeneğidir.\n"
                "Bölüm 1: Dış gövde (10) titanyum alaşımdan üretilmiş olup "
                "3.2 mm et kalınlığına sahiptir.\n"
                "Soğutma kanatçığı (20) dış gövde (10) iç yüzeyine lehimlenmiştir.\n"
                "Sıcaklık algılayıcısı (30) çıkış manifoldunda konumlandırılmıştır.\n"
                "Bölüm 3: Dış gövde (10) tamamen karbon fiber kompozitten üretilmiştir.\n"
                "Not: Çalışma akışkanının debisi henüz tanımlanmamıştır."
            ),
            visual_caption_notes=(
                "Şekil 1 etiketleri: (10) Dış gövde, (20) Soğutma kanatçığı, "
                "(30) Akış Valfi [METİNLE UYUŞMAZLIK: metinde (30) Sıcaklık algılayıcısı]."
            ),
            prior_art_text=(
                "Referans EP-SYNTH-003: Alüminyum gövdeli standart pasif ısı değiştirici."
            ),
            expected_elements=(
                ExpectedElementRef("Dış Gövde", "10", "housing", ("gövde", "3.2 mm")),
                ExpectedElementRef(
                    "Soğutma Kanatçığı", "20", "heat_exchanger", ("lehimlenmiştir",)
                ),
                ExpectedElementRef("Sıcaklık Algılayıcısı", "30", "sensor", ("çıkış",)),
            ),
            expected_properties=(ExpectedPropertyRef("Dış Gövde", "wall_thickness", "3.2", "mm"),),
            expected_relations=(
                ExpectedRelationRef("Soğutma Kanatçığı", "lehimlenmiştir", "Dış Gövde"),
            ),
            expected_missing_info_keywords=("debi", "akışkan"),
            expected_conflict_keywords=("titanyum", "karbon fiber", "30"),
            expected_min_claims=1,
        ),
        EvaluationCase(
            case_id="CASE-DEV-04",
            dataset_version=DATASET_VERSION,
            split="development",
            title="Koşullu Buz Önleme ve Titreşim Sönümleme Modülü",
            technical_field="hava aracı kanat sistemleri",
            scenario_tags=(
                "conditional_properties",
                "alternative_embodiment",
                "relations",
                "independent_dependent_claims",
            ),
            document_text=(
                "Kanat hücum kenarında yer alan bir buz algılayıcı (10) buz kalınlığını 0.5 mm "
                "hassasiyetle tespit eder.\n"
                "Dirençli ısıtıcı şerit (20), dış hava sıcaklığı -10 °C altına düştüğünde ve "
                "buz kalınlığı 1.0 mm değerini aştığında güç modülü (30) "
                "tarafından enerjilendirilir.\n"
                "Elastomer sönümleyici (40) ısıtıcı şerit (20) ile taşıyıcı kaburga (50) arasında "
                "titreşimi azaltır.\n"
                "Alternatif bir uygulamada dirençli ısıtıcı şerit (20) yerine ultrasonik "
                "dönüştürücü kullanılabilir."
            ),
            prior_art_text=("Referans WO-SYNTH-004: Sürekli çalışan pnömatik buz çözme körüğü."),
            expected_elements=(
                ExpectedElementRef("Buz Algılayıcı", "10", "sensor", ("buz", "0.5 mm")),
                ExpectedElementRef("Dirençli Isıtıcı Şerit", "20", "heater", ("ısıtıcı",)),
                ExpectedElementRef("Güç Modülü", "30", "power_unit", ("enerjilendirilir",)),
                ExpectedElementRef("Elastomer Sönümleyici", "40", "damper", ("titreşim",)),
                ExpectedElementRef("Taşıyıcı Kaburga", "50", "structural", ("kaburga",)),
            ),
            expected_properties=(
                ExpectedPropertyRef("Buz Algılayıcı", "accuracy", "0.5", "mm"),
                ExpectedPropertyRef(
                    "Dirençli Isıtıcı Şerit",
                    "activation_temp",
                    "-10",
                    "°C",
                    "altına düştüğünde",
                ),
            ),
            expected_relations=(
                ExpectedRelationRef("Güç Modülü", "enerjilendirilir", "Dirençli Isıtıcı Şerit"),
                ExpectedRelationRef("Elastomer Sönümleyici", "arasında", "Taşıyıcı Kaburga"),
            ),
            expected_alternative_embodiments=("ultrasonik dönüştürücü",),
            expected_min_claims=2,
        ),
    )


def get_holdout_dataset() -> tuple[EvaluationCase, ...]:
    """Return the 2 holdout test cases strictly separated from development tuning."""
    return (
        EvaluationCase(
            case_id="CASE-HOLD-01",
            dataset_version=DATASET_VERSION,
            split="holdout",
            title="Çift Kanallı Optik Konum Doğrulamalı Aktüatör",
            technical_field="uçuş kontrol yüzeyleri",
            scenario_tags=("multi_element", "measurements_units", "conditional_properties"),
            document_text=(
                "Lineer aktüatör (10) kontrol yüzeyini 150 mm strok boyunca hareket ettirir.\n"
                "Birincil optik kodlayıcı (20) ve yedek manyetik kodlayıcı (30) aktüatör (10) "
                "konumunu 0.02 mm çözünürlükle ölçer.\n"
                "Karşılaştırıcı devre (40), iki kodlayıcı arasında 0.5 mm "
                "üzerinde fark oluştuğunda "
                "yedek moda geçer."
            ),
            prior_art_text="Referans EP-HOLD-001: Tek potansiyometreli mekanik aktüatör.",
            expected_elements=(
                ExpectedElementRef("Lineer Aktüatör", "10", "actuator", ("150 mm",)),
                ExpectedElementRef("Birincil Optik Kodlayıcı", "20", "sensor", ("optik",)),
                ExpectedElementRef("Yedek Manyetik Kodlayıcı", "30", "sensor", ("manyetik",)),
                ExpectedElementRef("Karşılaştırıcı Devre", "40", "controller", ("fark",)),
            ),
            expected_properties=(
                ExpectedPropertyRef("Lineer Aktüatör", "stroke", "150", "mm"),
                ExpectedPropertyRef("Birincil Optik Kodlayıcı", "resolution", "0.02", "mm"),
            ),
            expected_relations=(
                ExpectedRelationRef("Karşılaştırıcı Devre", "izler", "Birincil Optik Kodlayıcı"),
            ),
            expected_min_claims=2,
        ),
        EvaluationCase(
            case_id="CASE-HOLD-02",
            dataset_version=DATASET_VERSION,
            split="holdout",
            title="Modüler Yakıt Filtresi ve Su Ayırıcı",
            technical_field="yakıt şartlandırma sistemleri",
            scenario_tags=("multi_element", "missing_info", "alternative_embodiment"),
            document_text=(
                "Filtre muhafazası (10) içerisinde 10 mikron gözenekli süzgeç elemanı (20) "
                "ve hidrofobik su ayırıcı membran (30) yer alır.\n"
                "Tahliye tapası (40) ayrıştırılan suyu toplama haznesinden boşaltır.\n"
                "Alternatif olarak tahliye tapası (40) solenoid kontrollü otomatik valf olabilir.\n"
                "Not: Maksimum izin verilen çalışma basıncı belirtilmemiştir."
            ),
            prior_art_text="Referans US-HOLD-002: Tek kademeli kağıt yakıt filtresi.",
            expected_elements=(
                ExpectedElementRef("Filtre Muhafazası", "10", "housing", ("muhafaza",)),
                ExpectedElementRef("Süzgeç Elemanı", "20", "filter", ("10 mikron",)),
                ExpectedElementRef("Su Ayırıcı Membran", "30", "membrane", ("hidrofobik",)),
                ExpectedElementRef("Tahliye Tapası", "40", "valve", ("boşaltır",)),
            ),
            expected_properties=(
                ExpectedPropertyRef("Süzgeç Elemanı", "pore_size", "10", "mikron"),
            ),
            expected_missing_info_keywords=("çalışma basıncı",),
            expected_alternative_embodiments=("solenoid kontrollü otomatik valf",),
            expected_min_claims=2,
        ),
    )


def build_synthetic_open_retrieval_corpus() -> tuple[dict[str, str | int], ...]:
    """Return a clean, non-confidential synthetic retrieval corpus for safe external-API tests."""
    return (
        {
            "definition_id": 90001,
            "element_name": "sıcaklık sensörü",
            "definition": (
                "Bir akışkanın veya ortamın termal değerini ölçerek elektrik "
                "sinyaline dönüştüren algılama elemanı."
            ),
            "patent_context": "Havacılık yakıt hattı termal kontrol sistemi",
        },
        {
            "definition_id": 90002,
            "element_name": "basınç sensörü",
            "definition": (
                "Hidrolik veya yakıt hattındaki statik ya da dinamik akışkan "
                "basıncını bar cinsinden ölçen algılayıcı."
            ),
            "patent_context": "Hidrolik hat basınç izleme düzeneği",
        },
        {
            "definition_id": 90003,
            "element_name": "diferansiyel basınç sensörü",
            "definition": (
                "Bir filtre veya kısıtlayıcının giriş ve çıkış tarafları "
                "arasındaki basınç farkını ölçen çift portlu algılayıcı."
            ),
            "patent_context": "Filtre tıkanıklık izleme ve baypas emniyet sistemi",
        },
        {
            "definition_id": 90004,
            "element_name": "oransal valf",
            "definition": (
                "Kontrol ünitesinden gelen tahrik sinyaline bağlı olarak "
                "akış kesitini kademesiz ayarlayan vana."
            ),
            "patent_context": "Aktif akış ve basınç regülasyon sistemi",
        },
        {
            "definition_id": 90005,
            "element_name": "güvenlik valfi",
            "definition": (
                "Hat basıncı belirlenen üst eşik değerini aştığında akışı "
                "kesen veya tahliye eden koruma vanası."
            ),
            "patent_context": "Yüksek basınç koruma devresi",
        },
        {
            "definition_id": 90006,
            "element_name": "tahliye valfi",
            "definition": (
                "Belirli bir fark basınç koşulunda baypas kanalını açarak "
                "aşırı yükü boşaltan valf."
            ),
            "patent_context": "Hidrolik baypas ve emniyet devresi",
        },
        {
            "definition_id": 90007,
            "element_name": "gövde",
            "definition": (
                "İçerisinde akış kanallarını ve mekanik alt bileşenleri "
                "taşıyan metalik veya kompozit ana yapı."
            ),
            "patent_context": "Valf bloğu ve ısı değiştirici muhafazası",
        },
        {
            "definition_id": 90008,
            "element_name": "kontrol ünitesi",
            "definition": (
                "Sensörlerden alınan ölçüm verilerini işleyerek eyleyici veya "
                "valflere tahrik komutu üreten elektronik birim."
            ),
            "patent_context": "Kapalı çevrim elektromekanik kontrol sistemi",
        },
        {
            "definition_id": 90009,
            "element_name": "tahrik mekanizması",
            "definition": (
                "Kontrol sinyalini mekanik harekete dönüştürerek valf açıklığını "
                "değiştiren elektromanyetik veya piezoelektrik eyleyici."
            ),
            "patent_context": "Oransal valf konumlandırma mekanizması",
        },
        {
            "definition_id": 90010,
            "element_name": "buz algılayıcı",
            "definition": (
                "Hava aracı yüzeyinde biriken buz tabakasının kalınlığını "
                "ölçen yüzey sensörü."
            ),
            "patent_context": "Kanat hücum kenarı buz önleme sistemi",
        },
    )
