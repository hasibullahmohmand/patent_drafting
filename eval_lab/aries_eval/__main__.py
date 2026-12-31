"""Command line of the evaluation lab. `python -m aries_eval --help` lists the commands."""

import argparse
import json
import sys
import tempfile
import time
import zipfile
from datetime import datetime
from pathlib import Path

import httpx
import openai
from langchain_core.runnables import RunnableLambda

from . import ablation, answer_key, cases, config, llm, report, scoring, variants
from .corpus import Corpus
from .pipeline import NODE_LABELS, NODES, Element, build_graph
from .retrieval import CachedEmbedder, RetrievalConfig, Retriever
from .tracing import TraceRecorder

KEY_FILE = config.KEYS / "cevap_anahtari.xlsx"


def _percent(value: float | None) -> str:
    return "-" if value is None else f"%{value * 100:.0f}"


def _table(headers: list[str], rows: list[list]) -> None:
    text = [[f"{c:.2f}" if isinstance(c, float) else str(c) for c in r] for r in [headers, *rows]]
    widths = [max(len(r[i]) for r in text) for i in range(len(headers))]
    for row in text:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)))


def _settings(args) -> config.Settings:
    return config.Settings(
        generator=args.model or "",
        judge=getattr(args, "hakem", None) or args.model or "",
        allow_paid=args.ucretli,
        allow_provider_training=args.egitim_izni,
        max_requests=args.istek_siniri,
        max_cost_usd=args.butce,
    )


def _role(name: str, settings: config.Settings, spending: llm.Spending | None = None) -> llm.Model:
    return llm.Model(llm.make_chat(name, settings), name, settings, config.CACHE, spending)


def _corpus() -> Corpus:
    return Corpus.load(config.corpus_path())


def _local_models(args):
    embedder = reranker = None
    if args.embedding:
        from .local_models import LocalEmbedder

        embedder = CachedEmbedder(LocalEmbedder(args.embedding), config.CACHE)
    if getattr(args, "reranker", None):
        from .local_models import CrossEncoder

        reranker = CrossEncoder(args.reranker)
    return embedder, reranker


# ---------------------------------------------------------------- commands


def list_models(args) -> None:
    """Public catalogue; needs no key."""
    data = httpx.get(f"{llm.BASE_URL}/models", timeout=30).raise_for_status().json()["data"]
    rows = []
    for m in data:
        price_in, price_out = (
            float(m["pricing"].get(k, 0)) * 1e6 for k in ("prompt", "completion")
        )
        free = llm.is_free(m["id"])
        if (args.ucretsiz and not free) or (args.ara and args.ara.lower() not in m["id"].lower()):
            continue
        rows.append([m["id"], m.get("context_length") or 0, price_in, price_out])
    _table(["Model", "Bağlam", "Girdi $/1M", "Çıktı $/1M"], sorted(rows))
    print(f"\n{len(rows)} model")


def check(args) -> None:
    """Key, quota and one harmless question. No company text is sent."""
    headers = {"Authorization": f"Bearer {llm.api_key()}"}
    reply = httpx.get(f"{llm.BASE_URL}/key", headers=headers, timeout=30)
    if reply.status_code == 401:
        raise SystemExit("Anahtar geçersiz (401). .env içindeki OPENROUTER_API_KEY değerine bakın.")
    data = reply.raise_for_status().json()["data"]
    print(f"Anahtar geçerli. Harcanan: ${data.get('usage')}")
    if data.get("free_model_daily_requests"):
        print("Ücretsiz günlük istek:", data["free_model_daily_requests"])
    if not args.model:
        return
    settings = _settings(args)
    started = time.perf_counter()
    try:
        answer = llm.make_chat(args.model, settings).invoke("Tek cümleyle: valf ne işe yarar?")
    except openai.APIStatusError as error:
        raise SystemExit(f"{args.model} yanıt vermedi: {llm.explain(error)}") from None
    print(f"\n{args.model} ({time.perf_counter() - started:.1f} sn)\n{answer.text}")
    print("Token:", answer.usage_metadata)


def prepare(args) -> None:
    corpus = _corpus()
    found: list[cases.Case] = []
    for source in args.kaynak:
        path = Path(source)
        if path.suffix.lower() == ".zip":
            with tempfile.TemporaryDirectory() as folder:
                zipfile.ZipFile(path).extractall(folder)
                found += cases.prepare(Path(folder), corpus, config.CASES)
        else:
            found += cases.prepare(path, corpus, config.CASES)
    _table(
        ["Vaka", "Buluş", "Paragraf", "Beklenen unsur"],
        [[c.case_id, c.title[:60], len(c.paragraphs), len(corpus.gold(c.case_id))] for c in found],
    )


def make_key(args) -> None:
    judge = _role(args.model, _settings(args)) if args.model else None
    rows = answer_key.build_rows(cases.load_cases(config.CASES), _corpus(), judge)
    answer_key.save(rows, KEY_FILE)
    by_name = sum(r[4] == "E" for r in rows)
    print(f"{len(rows)} unsur yazıldı: {KEY_FILE}")
    print(f"Adı raporda aynen geçen: {by_name}")
    if judge:
        print(f"Hakeme göre raporda bulunan: {sum('E' in (r[4], r[5]) for r in rows)}")


def run_ablation(args) -> None:
    embedder, _ = _local_models(args)
    headers, rows, total = ablation.patent_selection(
        cases.load_cases(config.CASES, args.vaka), _corpus(), embedder
    )
    print(f"Seçilen patentlerin, gerçek tarifnamedeki {total} unsuru içerme oranı\n")
    _table(headers, rows)


def run(args) -> None:
    settings = _settings(args)
    corpus, key = _corpus(), answer_key.load(KEY_FILE)
    embedder, reranker = _local_models(args)
    search = RetrievalConfig(
        patent_method=args.arama,
        definition_method=args.arama,
        rerank=reranker is not None,
        patents=args.patent,
        fallback=not args.genis_arama_yok,
    )
    spending = llm.Spending()
    generator = _role(settings.generator, settings, spending)
    judge = _role(settings.judge, settings, spending)
    if settings.generator == settings.judge:
        print("Uyarı: üreten ve denetleyen model aynı. Model kendi hatasını görmeyebilir.")
    name = f"{datetime.now():%Y%m%d-%H%M%S}-{args.ad}"
    folder = config.RUNS / name
    results, failed, spans = [], [], []
    selected = cases.load_cases(config.CASES, args.vaka)
    if not selected:
        raise SystemExit("Vaka yok. Önce 'hazirla' komutunu çalıştırın.")
    stop = False
    if args.cizimli and not any(c.figures for c in selected):
        raise SystemExit("Vakalarda çizim yok. 'hazirla' komutunu yeniden çalıştırın.")
    for case in selected:
        if not args.cizimli:
            case.figures = []
        retriever = Retriever(corpus.without(case.case_id), search, embedder, reranker)
        expected = key.get(case.case_id, [])
        given = None
        if args.dogru_unsurlarla:
            given = [Element(name=e.name, function=e.definition) for e in expected if e.present]
        for repetition in range(1, args.tekrar + 1):
            recorder = TraceRecorder(
                folder, experiment=name, case_id=case.case_id, repetition=repetition
            )
            options = {"callbacks": [recorder]}
            graph = build_graph(
                generator,
                retriever,
                repetition,
                given,
                args.son_asama,
                extraction=args.unsur,
                definitions=args.tanim,
            )
            try:
                state = graph.invoke({"case": case}, {**options, "run_name": "workflow"})
                scorer = RunnableLambda(
                    lambda s, c=case, e=expected, r=repetition, k=retriever.corpus: (
                        scoring.score_case(c, e, s, k, judge, r)
                    )
                )
                results.append(scorer.invoke(state, {**options, "run_name": "judge"}))
                print(f"{case.case_id} tekrar {repetition}: tamam")
            except llm.BudgetExceeded as error:
                failed.append((case.case_id, repetition, str(error)))
                stop = True
            except Exception as error:  # one broken case must not lose the others
                failed.append((case.case_id, repetition, llm.explain(error)))
                print(f"{case.case_id} tekrar {repetition}: TAMAMLANAMADI ({failed[-1][2]})")
            spans += recorder.spans
            if stop:
                break
        if stop:
            print("Sınıra ulaşıldı; buraya kadarki sonuç yazılıyor.")
            break
    facts = {
        "Deney": name,
        "Üreten model": settings.generator,
        "Hakem model": settings.judge,
        "Prompt": variants.fingerprint(args.unsur, args.tanim),
        "Çizimler": "gönderildi" if args.cizimli else "gönderilmedi",
        "Arama": f"{args.arama}, ilk {args.patent} patent, cross-encoder: {bool(reranker)}",
        "Unsurlar": "cevap anahtarından" if args.dogru_unsurlarla else "model çıkardı",
        "Tekrar": args.tekrar,
    }
    table = scoring.node_table(results)
    (folder / "ozet.json").write_text(
        json.dumps({"ayarlar": facts, "asamalar": table}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report.write_report(folder / "rapor.xlsx", facts, results, failed, spans)
    _print_nodes(table)
    print(f"\nExcel: {folder / 'rapor.xlsx'}")


def _print_nodes(table: list[dict]) -> None:
    print()
    _table(
        ["Aşama", "Ölçülen", "Hatalı", "Hata", "İlk hata", "Kök neden payı"],
        [
            [
                NODE_LABELS[t["node"]],
                t["measured"],
                t["wrong"],
                _percent(t["error_rate"]),
                t["root"],
                _percent(t["root_share"]),
            ]
            for t in table
        ],
    )


def compare(args) -> None:
    before, after = (
        json.loads((config.RUNS / n / "ozet.json").read_text(encoding="utf-8"))
        for n in (args.once, args.sonra)
    )
    changed = [
        k for k, v in after["ayarlar"].items() if before["ayarlar"].get(k) != v and k != "Deney"
    ]
    print("Değişen ayar:", ", ".join(changed) or "yok")
    if len(changed) > 1:
        print("Uyarı: birden çok şey değişmiş; farkın hangisinden geldiği anlaşılamaz.")
    rows = []
    for b, a in zip(before["asamalar"], after["asamalar"], strict=True):
        old, new = b["error_rate"], a["error_rate"]
        diff = "-" if old is None or new is None else f"{(new - old) * 100:+.0f} puan"
        rows.append([NODE_LABELS[b["node"]], _percent(old), _percent(new), diff, a["measured"]])
    _table(["Aşama", "Önce", "Sonra", "Fark", "Ölçülen"], rows)


def agreement(args) -> None:
    for label, same, total in report.human_agreement(config.RUNS / args.deney / "rapor.xlsx"):
        rate = f"%{same / total * 100:.0f} ({same}/{total})" if total else "henüz insan kararı yok"
        print(f"{label}: hakem ile insan uyumu {rate}")


# ---------------------------------------------------------------- arguments


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    config.load_environment()
    parser = argparse.ArgumentParser(prog="python -m aries_eval", description=__doc__)
    commands = parser.add_subparsers(required=True, metavar="komut")

    def command(name: str, function, text: str):
        sub = commands.add_parser(name, help=text)
        sub.set_defaults(run=function)
        return sub

    def model_options(sub) -> None:
        sub.add_argument("--model", help="OpenRouter model kimliği")
        sub.add_argument("--ucretli", action="store_true", help="ücretli modele izin ver")
        sub.add_argument("--butce", type=float, default=0.0, help="ücretli modelde üst sınır ($)")
        sub.add_argument("--istek-siniri", type=int, default=300)
        sub.add_argument(
            "--egitim-izni",
            action="store_true",
            help="metni saklayabilen veya eğitimde kullanabilen sağlayıcılara da izin ver",
        )

    def case_option(sub) -> None:
        sub.add_argument("--vaka", nargs="+", help="yalnızca bu vakalar, örneğin P0056 P0209")

    sub = command("modeller", list_models, "OpenRouter modellerini listele")
    sub.add_argument("--ucretsiz", action="store_true")
    sub.add_argument("--ara", help="adında geçen metin, örneğin claude")

    sub = command("kontrol", check, "anahtarı, kotayı ve bir modeli dene")
    model_options(sub)

    sub = command("hazirla", prepare, "raporlardan test vakalarını çıkar")
    sub.add_argument("kaynak", nargs="+", help="zip dosyaları veya klasörler")

    sub = command("anahtar", make_key, "cevap anahtarını üret")
    model_options(sub)

    sub = command("arama-deneyi", run_ablation, "patent seçim yöntemlerini karşılaştır (LLM'siz)")
    sub.add_argument("--embedding", help="model klasörü veya HuggingFace kimliği")
    case_option(sub)

    sub = command("calistir", run, "iş akışını çalıştır, puanla, Excel yaz")
    model_options(sub)
    case_option(sub)
    sub.add_argument("--hakem", help="denetleyen model; üretenden farklı olmalı")
    sub.add_argument("--ad", default="deney", help="deney adı")
    sub.add_argument("--tekrar", type=int, default=1)
    sub.add_argument("--arama", choices=("bm25", "dense", "hybrid"), default="bm25")
    sub.add_argument("--patent", type=int, default=5, help="ilk aşamada seçilen patent sayısı")
    sub.add_argument("--embedding")
    sub.add_argument("--reranker", help="örneğin BAAI/bge-reranker-v2-m3")
    sub.add_argument("--genis-arama-yok", action="store_true")
    sub.add_argument(
        "--dogru-unsurlarla",
        action="store_true",
        help="çıkarımı atla, sonraki aşamaları doğru unsurlarla dene",
    )
    sub.add_argument(
        "--unsur",
        choices=tuple(variants.EXTRACTION),
        default="lab",
        help="unsur çıkarımı prompt'u: "
        + "; ".join(f"{k}={v}" for k, v in variants.EXTRACTION.items()),
    )
    sub.add_argument(
        "--tanim",
        choices=tuple(variants.DEFINITIONS),
        default="lab",
        help="tanım yöntemi: " + "; ".join(f"{k}={v}" for k, v in variants.DEFINITIONS.items()),
    )
    sub.add_argument(
        "--cizimli", action="store_true", help="rapordaki çizimleri metinle birlikte gönder"
    )
    sub.add_argument("--son-asama", choices=NODES, default="write_specific")

    sub = command("karsilastir", compare, "iki deneyi karşılaştır")
    sub.add_argument("once")
    sub.add_argument("sonra")

    sub = command("hakem-uyumu", agreement, "hakemi insan kararlarıyla karşılaştır")
    sub.add_argument("deney")

    args = parser.parse_args()
    if args.run is run and not args.model:
        parser.error("calistir için --model gerekli")
    args.run(args)


if __name__ == "__main__":
    main()
