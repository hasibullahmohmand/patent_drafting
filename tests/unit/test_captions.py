from patent_api.services.figures import patent_caption

ELEMENTS = [{"name": "hazne mahfazası", "text_name": "cluster casing"}, {"name": "kova", "text_name": "bucket"}, {"name": "hazne", "text_name": "sump"},
            {"name": "yağ kılavuzu", "text_name": "blade"}, {"name": "kanatçık", "text_name": ""}]


def test_captions_use_the_approved_names_and_no_numerals_of_the_report():
    expected = {
        "Streamlined (akış dostu geometrideki) akış yönlendirme kanalları (14)": "Streamlined (akış dostu geometrideki) akış yönlendirme kanalları",
        "Buckets (cepçik, kovalar) ve sump (hazne) kesit görünümü": "Kova ve hazne kesit görünümü",
        "Cluster casing (kapak, hazne mahfazası) ve bucket (cepçik) yapıları": "Hazne mahfazası ve kova yapıları",
        "Plaka üzerindeki ayrı ayrı blade’ler (kanatçıklar)": "Plaka üzerindeki ayrı ayrı kanatçık",
        "Kanal (9 veya 14) görünümü": "Kanal görünümü",
        "": "",
    }
    assert {caption: patent_caption(caption, ELEMENTS) for caption in expected} == expected
