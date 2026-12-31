from packages.agents.duplicates import join_duplicates
from packages.domain.schemas import TechnicalElement

TEXT = ("Dişli ile dönen bucket yağı savurur. Yağı savuran bucket (kova) yapısı dişliye bağlanır. Hazne mahfazası (cap, kapak) altta durur. "
        "Yağ pencere şeklindeki açıklıktan geçer.")


def part(name, evidence="", numbers=(), role=""):
    return TechnicalElement(name=name, function=f"{name} işlevi yapar", evidence=evidence or name, report_numbers=list(numbers), role=role)


def test_other_names_of_a_part_are_joined_with_it():
    parts = [part("hazne mahfazası"), part("hazne mahfazası cap kapak"), part("bucket"), part("kova", numbers=[2]),
             part("bucket kova yapısı", numbers=[1], role="new"), part("pencere"), part("pencere şeklindeki açıklık", numbers=[3]),
             part("hava aracı"), part("dönel transmisyon elemanı"), part("döner transmisyon elemanı"), part("taban", "aynı"), part("mahfaza tabanı", "aynı")]
    kept, joined = join_duplicates(parts, TEXT)
    assert [p.name for p in kept] == ["hazne mahfazası", "bucket", "pencere", "dönel transmisyon elemanı", "mahfaza tabanı"]
    assert (kept[1].report_numbers, kept[1].role, kept[2].report_numbers) == ([1, 2], "new", [3])
    assert len(joined) == 7


def test_different_parts_stay():
    names = ["pim", "kilit pimi", "kanal", "kanal cidarı", "birinci tutucu", "ikinci tutucu", "birinci bağlayıcı elemanı", "ikinci bağlayıcı elemanı", "ön bağlantı flanşı", "arka bağlantı flanşı", "kanat", "kanat flanşı", "yatak elemanı"]
    kept, joined = join_duplicates([part(n) for n in names], "Kilit pimi (bakım sırasında) çekilir. Kanal (pim, kanat veya yatak elemanı) sarar.")
    assert [p.name for p in kept] == names and joined == []
