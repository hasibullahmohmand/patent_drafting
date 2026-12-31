"""Let the agent find the parts of five real inventions and compare with the expert's list.

Only public information is used: the texts were written from the definitions in the public
Excel file, in the plain words of an inventor. They are cleaner than a real invention form,
so the scores here are the best case. The results of the first four were used
to improve the method; P0663 was added afterwards to test it on a text it was not made for.

Usage (from the repository root):
    python -m packages.evaluation.try_invention_analysis data/clean_definitions.csv qwen3.5:4b

The result is also saved, one file per model: data/analysis_trial_<model>.md
With --whole only the first reading is tried: one request per invention instead of about 25.
"""

import re
import sys
import time
from pathlib import Path

from packages.agents.invention_analysis import InventionAnalysis, analyze_invention, mentions, read_whole_text, same_name
from packages.models.llm import get_llm
from packages.rag.clean_data import read_clean
from packages.rag.corporate_search import normalize

TEXTS = {
    "P0257": """Helikopterlerde pompa ile dişli arasındaki boşlukta yağ birikiyor ve bu yağ sızıntıya yol açıyor. \
Biriken yağı pompadan uzaklaştırıp hazneye geri göndermek istiyoruz.
Ana mahfaza, motor ile rotor arasında duruyor ve güç aktaran elemanları içinde taşıyor. \
Birinci mahfazanın içinde ana şaft var. İkinci mahfaza birinci mahfazaya bağlı ve transmisyon grubunu barındırıyor. \
Pompa ana mahfazanın üzerinde duruyor, ana şaftı ve transmisyon grubunu yağlıyor. \
Pompanın çevresindeki flanş, ikinci mahfazayı ana mahfazaya bağlıyor. Flanş eğimli olduğu için yağı yönlendiriyor. \
Dişli pompadan dışarı doğru uzanıyor ve transmisyon grubuna güç veriyor. \
Dişlinin üzerine kanatçık ekledik, dişli dönünce kanatçık yağı savurarak flanştan uzaklaştırıyor. \
Kanatçığın ucundaki uzantı yağı pencereye doğru itiyor. Pencere flanşın üzerinde açıldı ve açıklığa bakıyor. \
Yağ pencereden geçip açıklıktan hazneye akıyor. Açıklık, birinci mahfaza ile ikinci mahfaza arasında kalıyor. \
Hazne en altta duruyor ve fazla yağı topluyor. Dişli flanşa bir somun ile takılıyor, istenince sökülebiliyor. \
Dişliyi ve somunu saran kanal, yağın dağılmadan akmasını sağlıyor. \
Haznenin içindeki sensör, yağdaki metal talaşını tespit ediyor.""",
    "P0485": """Uçağın dar bölgelerinde hidrolik hattı sabitlemek zor oluyor, bu yüzden iki parçalı bir kelepçe tasarladık.
Gövdenin üzerinde bir eyleyici ve bir iletim hattı bulunuyor. İletim hattının içinden basınçlı akışkan geçiyor. \
Eyleyici bu akışkanı hareket ettiriyor. Birinci tutucu bir ucundan eyleyiciye bağlanıyor ve iletim hattını tutuyor. \
İkinci tutucu birinci tutucunun karşısına geliyor, iletim hattı ikisinin arasından geçiyor. \
İki tutucuyu bağlayıcı ile birleştiriyoruz. Tutucuların arasına yatak elemanı koyduk, esnek olduğu için hattı çizmiyor. \
Tutucuların üzerindeki flanş üst üste gelip kenetleniyor. \
Flanşın öbür tarafındaki uzantı eyleyiciden dışarı doğru çıkıyor ve tutucuların ağırlık merkezini koruyor. \
Tutucularda ayrıca birbirine geçen bir tırnak var, montajda kaymayı önlüyor.""",
    "P0262": """Helikopterin dışına takılan ölçüm cihazının açısını, parçayı yeniden üretmeden ayarlayabilmek istiyoruz.
Gövdenin dışına bir ara parça takılıyor. Kıvrımlı boru bu ara parçaya geçiyor ve gerektiğinde sökülebiliyor. \
Borunun ucuna ekipman takılıyor, ekipman havanın hızını ve sıcaklığını ölçüyor. \
Birinci bağlayıcı boruyu ara parçaya sabitliyor. Boru üzerindeki birinci ayar bölgesi, borunun döndürülüp istenen açıda \
sabitlenmesini sağlıyor. Boru ile ekipman arasında silindirik bir adaptör var. \
Ekipman bağlayıcısı ekipmanı adaptöre bağlıyor. İkinci bağlayıcı ise adaptörü boruya bağlıyor. \
Adaptörün üzerindeki ikinci ayar bölgesi, ekipmanın yunuslama açısını ayarlamaya yarıyor. \
Adaptör, borudan çıkan yatak üzerinde dönüyor. \
Ekipman ağır olduğu için gövdeden boruya uzanan bir destek elemanı koyduk, borunun eğilmesini azaltıyor. \
Destek elemanı boruyu mekanik kelepçe ile kavrıyor. Ayar yaparken adaptöre geçici olarak bir lazer takıyoruz, \
ekipmanın konumunu onunla ölçüyoruz.""",
    "P0400": """Rüzgâr tüneli modellerinde kanadın hücum açısını her seferinde yeni parça üretmeden değiştirmek istiyoruz.
Gövdenin üzerinde orta kanat kutusu var, yükü o taşıyor. Kanat gövdeye orta kanat kutusu ile bağlanıyor. \
Orta kanat kutusunda iki merkez flanş bulunuyor, aralarında merkez ağı uzanıyor. \
Aynı şekilde kanadın üzerinde kanat flanşı ve kanat ağı var. \
Merkez flanş ile kanat flanşına takılan aparat, kanadı seçtiğimiz açıda tutuyor. Başka bir açı için aparatı değiştiriyoruz. \
Aparatın iki aparat flanşı var, bunların arasındaki aparat ağı uzunluğuyla açıyı belirliyor. \
Ön tarafta iki braket birbirine değiyor, biri orta kanat kutusunda, diğeri kanatta. \
Braketlerin üzerinde yay biçimli bir kanal var. Kanala takılan bağlayıcı braketleri birbirine sabitliyor. \
Kanat, braketin ortasındaki delik etrafında dönüyor. \
Merkez ağında ve kanat ağında karşılıklı birer açıklık var, bağlayıcı buradan geçiyor.""",
    "P0663": """Yakıt tankının içindeki elektronik kutuya bakım yapmak için tankı komple sökmek gerekiyor, bunu kolaylaştırmak istiyoruz.
Tank gövdenin içinde duruyor ve yakıtı depoluyor. Tankın içinde kontrol ünitesi var. \
Kontrol ünitesini bir kutunun içine aldık, böylece yakıta değmiyor. Kutu, kenarındaki flanş ile tankın iç yüzeyine takılıyor. \
Algılayıcı yakıt miktarını ölçüp kontrol ünitesine gönderiyor. Algılayıcıyı tanka bir braket sabitliyor. \
Tankın üzerindeki birinci açıklık, teknisyenin kontrol ünitesine ulaşmasını sağlıyor. \
Kutunun üzerindeki ikinci açıklık ise algılayıcıya ulaşmak için. Birinci açıklığı sökülebilir bir panel örtüyor. \
İkinci açıklığı kapak kapatıyor. Kapak menteşe ile dönerek açılıyor, menteşeyi bir motor hareket ettiriyor. \
Kapak kapalıyken kilit onu yerinde tutuyor. Kapağın çevresindeki sızdırmazlık elemanı yakıtın kutuya girmesini engelliyor. \
Gövdedeki butona basınca motor çalışıyor.""",
}


def expected_elements(table, patent: str) -> list[str]:
    """The expert's elements that our text really mentions."""
    rows = table[table["patent"] == patent]
    names = {normalize(name) for listed in rows["all_elements"] for name in str(listed).split(", ")}
    names |= set(rows["name"].map(normalize))
    return sorted(name for name in names if name and mentions(TEXTS[patent], name))


def compare(analysis: InventionAnalysis, expected: list[str]) -> tuple[list[str], list[str]]:
    """(missed, extra) names. Extra ones are not always wrong; the expert decides."""
    found = [normalize(element.name) for element in analysis.elements]

    def listed(name: str, names: list[str]) -> bool:
        return any(same_name(name, other) or same_name(other, name) for other in names)

    return [n for n in expected if not listed(n, found)], [n for n in found if not listed(n, expected)]


def summary(label: str, analysis: InventionAnalysis, expected: list[str], seconds: float) -> list[str]:
    missed, extra = compare(analysis, expected)
    return [
        f"{label}: found {len(expected) - len(missed)} of {len(expected)}, time: {seconds:.0f} s",
        f"  missed: {', '.join(missed) or '-'}",
        f"  not in the expert's list: {', '.join(extra) or '-'}",
        f"  dropped, not in the text: {', '.join(analysis.not_in_text) or '-'}",
        f"  dropped, not a part of its own: {', '.join(analysis.not_a_part) or '-'}",
    ]


def report(llm, table, patent: str, only_whole: bool = False) -> list[str]:
    title = table[table["patent"] == patent]["title"].iloc[0]
    expected = expected_elements(table, patent)
    lines = [f"## {patent}, {title}", ""]
    analysis = None
    methods = [("WHOLE TEXT AT ONCE", read_whole_text), ("BOTH READINGS", analyze_invention)]
    for label, method in methods[:1] if only_whole else methods:
        start = time.time()
        try:
            analysis = method(llm, TEXTS[patent])
        except ValueError as error:
            lines.append(f"{label}: FAILED: {error}")
            continue
        lines += summary(label, analysis, expected, time.time() - start)
    lines += ["", "### Details"]
    for element in analysis.elements if analysis else []:
        lines += [f"- {element.name}: {element.function}",
                  f"  relations: {'; '.join(element.relations) or '-'}",
                  f"  evidence: {element.evidence}"]
    return lines + [""]


def main(clean_table: str, model: str, only_whole: bool = False) -> None:
    table = read_clean(clean_table)
    llm = get_llm(model, confidential=False)  # public Excel content only, see the note above
    output = Path(clean_table).with_name(f"analysis_trial_{re.sub(r'[^A-Za-z0-9.]+', '-', model)}{'_whole' if only_whole else ''}.md")
    lines = [f"# Invention analysis trial with {model}", ""]
    for patent in TEXTS:
        new = report(llm, table, patent, only_whole)
        print("\n".join(new), flush=True)
        lines += new
        output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved to {output}")


if __name__ == "__main__":
    given = [a for a in sys.argv[1:] if a != "--whole"]
    if len(given) != 2:
        sys.exit(__doc__)
    main(*given, only_whole="--whole" in sys.argv)
