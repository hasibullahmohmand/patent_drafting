"""Controlled Turkish-English terminology benchmark for retrieval (cross-lingual synonyms + contextual hard negatives).

Why this module exists
----------------------
The historical knowledge base is Turkish, while inventors and research reports often use English terms.
This small controlled benchmark checks whether each retrieval method finds the Turkish definition of
an English term (and the reverse), and whether it avoids *contextual hard negatives*: components that
share words or context but denote something else (nut vs locknut, focal plane vs intermediate image
plane, gyroscope vs accelerometer).

The definitions below were written for this test (synthetic, generic engineering knowledge; no corporate
content). Relevance labels are ``provisional_author_labels``: assigned by the developer when writing the
items, not verified by a domain expert. Scores in the results are the methods' actual scores.

Usage:
    python -m evaluation.benchmarks.crosslingual_terms --out ../data/experiments/crosslingual
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rag.retrieval.corpus import CorpusEntry
from rag.retrieval.langchain_retriever import KnowledgeBaseIndex

LABEL_STATUS = "provisional_author_labels_not_expert_verified"

# (id, language, term, definition, concept)
DEFINITIONS = (
    ("xl_tr_01", "tr", "kilit somunu", "Titreşim altında gevşemeyi önleyen, cıvata üzerinde kendini kilitleyen somun.", "locknut"),
    ("xl_tr_02", "tr", "somun", "Cıvata ile birlikte bağlantı oluşturan, iç dişli altıgen bağlantı elemanı.", "nut"),
    ("xl_tr_03", "tr", "kilit pulu", "Somunun altına yerleştirilen ve dönmeyi engelleyen yaylı pul.", "lock_washer"),
    ("xl_tr_04", "tr", "ivmeölçer", "Bağlı olduğu yapının doğrusal ivmesini ölçerek elektrik sinyaline dönüştüren sensör.", "accelerometer"),
    ("xl_tr_05", "tr", "jiroskop", "Açısal hızı ölçen ve yönelim değişimini algılayan sensör.", "gyroscope"),
    ("xl_tr_06", "tr", "hazne", "Motorun altında yağın toplandığı ve pompa tarafından emildiği yağ toplama kabı.", "sump"),
    ("xl_tr_07", "tr", "yakıt tankı", "Yakıtın depolandığı ve yakıt hattına beslendiği kapalı depo.", "fuel_tank"),
    ("xl_tr_08", "tr", "rulman", "Dönen bir mili yataklayarak sürtünmeyi bilyeler veya makaralar aracılığıyla azaltan eleman.", "bearing"),
    ("xl_tr_09", "tr", "burç", "Mil ile gövde arasında kayma yüzeyi oluşturan silindirik kovan.", "bushing"),
    ("xl_tr_10", "tr", "ara görüntü düzlemi", "Optik sistemde görüntünün nihai sensöre ulaşmadan önce oluştuğu ara düzlem.", "intermediate_image_plane"),
    ("xl_tr_11", "tr", "odak düzlemi", "Objektifin sonsuzdaki bir nesnenin görüntüsünü oluşturduğu, sensörün yerleştirildiği düzlem.", "focal_plane"),
    ("xl_tr_12", "tr", "görüntü sensörü", "Optik görüntüyü elektrik sinyaline dönüştüren yarı iletken algılayıcı.", "image_sensor"),
    ("xl_en_01", "en", "locknut", "A nut that locks itself on the bolt to prevent loosening under vibration.", "locknut"),
    ("xl_en_02", "en", "accelerometer", "A sensor that measures the linear acceleration of the structure it is attached to.", "accelerometer"),
    ("xl_en_03", "en", "sump", "A reservoir under the engine where oil collects before the pump draws it.", "sump"),
    ("xl_en_04", "en", "bearing", "A component that supports a rotating shaft and reduces friction by balls or rollers.", "bearing"),
    ("xl_en_05", "en", "intermediate image plane", "A plane inside an optical system where an image is formed before the final sensor.", "intermediate_image_plane"),
)

# (query id, language, element name, context, relevant concept)
QUERIES = (
    ("q_en_locknut", "en", "locknut", "locknut securing the bolt of the rotor against vibration", "locknut"),
    ("q_en_accel", "en", "accelerometer", "accelerometer measuring the acceleration of the plate", "accelerometer"),
    ("q_en_sump", "en", "sump", "oil sump below the gearbox from which the pump draws oil", "sump"),
    ("q_en_bearing", "en", "bearing", "bearing supporting the rotating shaft", "bearing"),
    ("q_en_iip", "en", "intermediate image plane", "intermediate image plane between the objective and the relay lens", "intermediate_image_plane"),
    ("q_tr_locknut", "tr", "kilit somunu", "titreşimde gevşemeyi önleyen kilit somunu", "locknut"),
    ("q_tr_accel", "tr", "ivmeölçer", "plakanın ivmesini ölçen ivmeölçer", "accelerometer"),
    ("q_tr_sump", "tr", "hazne", "pompanın yağı emdiği hazne", "sump"),
    ("q_tr_bearing", "tr", "rulman", "dönen mili taşıyan rulman", "bearing"),
    ("q_tr_iip", "tr", "ara görüntü düzlemi", "objektif ile röle merceği arasındaki ara görüntü düzlemi", "intermediate_image_plane"),
)
HARD_NEGATIVES = {"locknut": ("nut", "lock_washer"), "accelerometer": ("gyroscope",), "sump": ("fuel_tank",), "bearing": ("bushing",),
                  "intermediate_image_plane": ("focal_plane", "image_sensor")}
METHODS = ("R1_exact_name", "R2_bm25", "R3_dense", "R4_hybrid_rrf")


def corpus(languages: tuple[str, ...] = ("tr",)) -> list[CorpusEntry]:
    return [CorpusEntry(definition_id=i, element_id=i, document_id=i, parent_project_code=f"XL{n:02d}", family_key=f"XL{n:02d}", element_name=t,
                        element_name_normalized=t.lower(), definition_text=d, definition_text_normalized=d.lower(), patent_title=None,
                        cooccurring_elements=())
            for n, (i, lang, t, d, _c) in enumerate(DEFINITIONS) if lang in languages]


def run(index: KnowledgeBaseIndex, entries: list[CorpusEntry], methods, k: int = 10) -> list[dict]:
    concept = {i: c for i, _l, _t, _d, c in DEFINITIONS}
    rows = []
    for qid, lang, name, ctx, target in QUERIES:
        for m in methods:
            ranked = index.search(m, name, ctx, k, lambda _i: True)
            ids = [entries[i].definition_id for i, _s in ranked]
            scores = {entries[i].definition_id: round(float(s), 4) for i, s in ranked}
            rel = [x for x in ids if concept[x] == target]
            neg = [x for x in ids if concept[x] in HARD_NEGATIVES[target]]
            rank = ids.index(rel[0]) + 1 if rel else None
            first_neg = ids.index(neg[0]) + 1 if neg else None
            rows.append({"query": qid, "query_language": lang, "method": m, "target": target, "relevant_rank": rank,
                         "relevant_score": scores.get(rel[0]) if rel else None, "top1": ids[0] if ids else None,
                         "top1_concept": concept[ids[0]] if ids else None, "hard_negative_rank": first_neg,
                         "relevant_above_hard_negatives": rank is not None and (first_neg is None or rank < first_neg),
                         "ranking": [{"id": x, "concept": concept[x], "score": scores[x]} for x in ids[:5]]})
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    for m in METHODS:
        for lang in ("en", "tr"):
            r = [x for x in rows if x["method"] == m and x["query_language"] == lang]
            if not r:
                continue
            ranks = [x["relevant_rank"] for x in r]
            out.append({"method": m, "query_language": lang, "queries": len(r), "hit_at_1": sum(1 for x in ranks if x == 1) / len(r),
                        "hit_at_3": sum(1 for x in ranks if x and x <= 3) / len(r),
                        "mrr": round(sum(1 / x for x in ranks if x) / len(r), 4),
                        "relevant_above_hard_negatives": sum(1 for x in r if x["relevant_above_hard_negatives"]) / len(r)})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("../data/experiments/crosslingual"))
    ap.add_argument("--no-dense", action="store_true")
    a = ap.parse_args(argv)
    entries = corpus(("tr",))  # Turkish knowledge base, like the historical corpus
    dense, meta = None, None
    if not a.no_dense:
        from rag.retrieval.dense_cache import build_dense_search

        t = time.perf_counter()
        dense, meta = build_dense_search(entries)
        meta = {k: v for k, v in meta.items() if k not in ("encoder", "stats")} | {"seconds": round(time.perf_counter() - t, 1)}
    index = KnowledgeBaseIndex(entries, dense_search=dense)
    methods = METHODS if dense else METHODS[:2]
    rows = run(index, entries, methods)
    out = a.out / f"crosslingual_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    result = {"label_status": LABEL_STATUS, "corpus": "12 Turkish definitions (5 targets + 7 contextual hard negatives), written for this test",
              "queries": len(QUERIES), "methods": list(methods), "dense": meta, "summary": summarize(rows), "rows": rows}
    (out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for s in result["summary"]:
        print(json.dumps(s))
    for r in rows:
        if r["query_language"] == "en":
            print(r["query"], r["method"], "rank", r["relevant_rank"], "score", r["relevant_score"], "top1", r["top1_concept"])
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
