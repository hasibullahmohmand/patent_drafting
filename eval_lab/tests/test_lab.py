"""Offline tests: a scripted chat model stands in for OpenRouter."""

import json
import re

import openpyxl
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from aries_eval import answer_key, cases, prompts, report, scoring, variants
from aries_eval.config import Settings
from aries_eval.corpus import Corpus, Definition, Patent
from aries_eval.llm import BudgetExceeded, Model, OutputError, Spending
from aries_eval.pipeline import Extraction, build_graph, leaks_case_detail
from aries_eval.retrieval import RetrievalConfig, Retriever, rrf
from aries_eval.text import mentioned, stems
from aries_eval.tracing import TraceRecorder

SETTINGS = Settings(generator="t:free", judge="t:free")


class Scripted(BaseChatModel):
    """Answers by the prompt it receives; `calls` counts requests that really went out."""

    answers: dict
    calls: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(messages)
        system = messages[0].content
        value = next(v for k, v in self.answers.items() if system.startswith(k))
        value = value(messages) if callable(value) else value
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        message = AIMessage(
            text,
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            response_metadata={"model_name": "scripted", "token_usage": {"cost": 0.01}},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


def patent(case_id: str, title: str, **elements: str) -> Patent:
    names = {k.replace("_", " "): v for k, v in elements.items()}
    rows = [
        Definition(hash((case_id, n)) % 10**6, f"{case_id}.xlsx", case_id, title, str(i), n, t)
        for i, (n, t) in enumerate(names.items(), start=2)
    ]
    return Patent(f"{case_id}.xlsx", case_id, title, rows)


@pytest.fixture
def corpus() -> Corpus:
    return Corpus(
        [
            patent(
                "P0001",
                "akış sistemi",
                sensör="basıncı ölçen en az bir sensör (2)",
                valf="debiyi sınırlayan en az bir valf (3)",
                pim="sonradan eklenen bir pim (4)",
            ),
            patent("P0002", "yakıt sistemi", sensör="sıcaklığı ölçen sensör (5)", valf="valf (6)"),
            patent("P0003", "iniş takımı", tekerlek="yere basan tekerlek (7)"),
        ]
    )


CASE = cases.Case(
    "P0001",
    "Akış sistemi",
    "r.docx",
    ["Sensör hattaki basıncı ölçer.", "Kapama elemanı debiyi kısar."],
)
KEY = [
    answer_key.Expected("sensör", "2", "basıncı ölçen en az bir sensör (2)", True, "ad"),
    answer_key.Expected("valf", "3", "debiyi sınırlayan en az bir valf (3)", True, "hakem"),
    answer_key.Expected("pim", "4", "sonradan eklenen bir pim (4)", False, "hakem"),
]


def specific(messages):
    names = re.findall(r"^- (.+?):", messages[1].content, re.M)
    return {"items": [{"name": n, "definition": f"hatta yer alan {n}"} for n in names]}


def verdicts(messages):
    names = re.findall(r"^- ([^:\n]+)", messages[1].content, re.M)
    return {"items": [{"name": n, "ok": True} for n in names]}


def answers(**changes) -> dict:
    base = {
        prompts.EXTRACT: {
            "elements": [
                {"name": "Sensör (12)", "function": "basıncı ölçer", "evidence": ["p1"]},
                {"name": "kapama elemanı", "function": "debiyi kısar", "evidence": ["p2"]},
            ]
        },
        prompts.GENERAL: {
            "definition": "algılama sağlayan en az bir unsur",
            "used_sources": [1, 99],
        },
        prompts.SPECIFIC: specific,
        prompts.JUDGE_MATCH: {"items": [{"expected": "valf", "found": "kapama elemanı"}]},
        prompts.JUDGE_GENERAL: verdicts,
        prompts.JUDGE_SPECIFIC: verdicts,
    }
    return base | {getattr(prompts, k): v for k, v in changes.items()}


def play(tmp_path, corpus, script: dict, **options):
    model = Model(Scripted(answers=script, calls=[]), "t:free", SETTINGS, tmp_path / "cache")
    retriever = Retriever(corpus.without("P0001"), RetrievalConfig("bm25", "bm25", patents=1))
    recorder = TraceRecorder(tmp_path / "run", experiment="x", case_id="P0001", repetition=1)
    callbacks = {"callbacks": [recorder]}
    graph = build_graph(model, retriever, **options)
    state = graph.invoke({"case": CASE}, {**callbacks, "run_name": "workflow"})
    score = RunnableLambda(lambda s: scoring.score_case(CASE, KEY, s, retriever.corpus, model, 1))
    return state, score.invoke(state, {**callbacks, "run_name": "judge"}), recorder, model


def test_tested_patent_is_hidden_from_the_corpus(corpus):
    assert {p.case_id for p in corpus.without("P0001").patents} == {"P0002", "P0003"}


def test_full_run_scores_and_traces_every_step(tmp_path, corpus):
    state, score, recorder, _ = play(tmp_path, corpus, answers())
    assert [e.name for e in state["elements"]] == ["Sensör", "kapama elemanı"]
    assert state["general"]["Sensör"].used_sources == [1]
    assert score.absent == ["pim"] and not score.extra
    # The report says "kapama elemanı", the corporate records say "valf": the name search misses it.
    assert {e.expected: e.root for e in score.elements} == {
        "sensör": "",
        "valf": "retrieve_definitions",
    }
    by_id = {s["span_id"]: s for s in recorder.spans}
    writes = [s for s in recorder.spans if s["name"].startswith("write:")]
    assert {by_id[s["parent_id"]]["name"] for s in writes} == {"write_general"}
    calls = [s for s in recorder.spans if s["kind"] == "llm"]
    assert calls and all(s["parent_id"] in by_id and s["input_tokens"] == 10 for s in calls)
    assert {s["name"] for s in recorder.spans if s["kind"] == "node"} == set(scoring.NODES)
    assert len((tmp_path / "run" / "spans.jsonl").read_text().splitlines()) == len(recorder.spans)


def test_error_is_charged_to_the_first_wrong_node(tmp_path, corpus):
    script = answers(
        JUDGE_MATCH={"items": []},
        GENERAL={"definition": "mühimmatı (4) ölçen sensör", "used_sources": []},
    )
    _, score, _, _ = play(tmp_path, corpus, script)
    roots = {e.expected: e.root for e in score.elements}
    assert roots == {"valf": "extract_elements", "sensör": "write_general"}
    table = {t["node"]: t for t in scoring.node_table([score])}
    assert table["extract_elements"]["error_rate"] == 0.5
    assert table["write_general"]["root_share"] == 0.5


def test_missed_patent_is_no_root_cause_when_wider_search_repairs_it(tmp_path, corpus):
    corpus.patents[1], corpus.patents[2] = corpus.patents[2], corpus.patents[1]
    state, _, _, model = play(tmp_path, corpus, answers())
    state["patents"] = [p for p in corpus.patents if p.case_id == "P0003"]
    score = scoring.score_case(CASE, KEY, state, corpus.without("P0001"), model, 1)
    sensor = next(e for e in score.elements if e.expected == "sensör")
    assert sensor.status["select_patents"] == scoring.FAIL and sensor.root == ""


def test_judge_silence_is_not_counted_as_right_or_wrong(tmp_path, corpus):
    _, score, _, _ = play(tmp_path, corpus, answers(JUDGE_GENERAL={"items": []}))
    assert {e.status["write_general"] for e in score.elements} == {scoring.SKIP}


def test_same_question_is_paid_once_but_repetitions_are_asked_again(tmp_path):
    chat = Scripted(answers=answers(), calls=[])
    model = Model(chat, "t:free", SETTINGS, tmp_path)
    for repetition in (1, 1, 2):
        model.ask(prompts.EXTRACT, "metin", Extraction, repetition=repetition)
    assert len(chat.calls) == 2


def test_broken_json_gets_one_repair_round(tmp_path):
    replies = iter(["Tabii, işte yanıt", '```json\n{"elements": []}\n```', "yok", "yine yok"])
    chat = Scripted(answers=answers(EXTRACT=lambda m: next(replies)), calls=[])
    model = Model(chat, "t:free", SETTINGS, tmp_path)
    assert model.ask(prompts.EXTRACT, "a", Extraction).elements == []
    with pytest.raises(OutputError):
        model.ask(prompts.EXTRACT, "b", Extraction)


def test_personal_data_never_leaves_and_limit_stops(tmp_path):
    chat = Scripted(answers=answers(), calls=[])
    model = Model(chat, "t:free", Settings("a", "b", max_requests=1), tmp_path)
    for text in ("kimlik 12345678901", "ad.soyad@ornek.com"):
        with pytest.raises(OutputError):
            model.ask(prompts.EXTRACT, text, Extraction)
    assert not chat.calls
    model.ask(prompts.EXTRACT, "a", Extraction)
    with pytest.raises(BudgetExceeded):
        model.ask(prompts.EXTRACT, "b", Extraction)


def test_budget_is_shared_by_generator_and_judge(tmp_path):
    settings = Settings("a", "b", allow_paid=True, max_cost_usd=0.01)
    spending = Spending()
    first, second = (
        Model(Scripted(answers=answers(), calls=[]), name, settings, tmp_path, spending)
        for name in ("a", "b")
    )
    first.ask(prompts.EXTRACT, "x", Extraction)
    with pytest.raises(BudgetExceeded):
        second.ask(prompts.EXTRACT, "y", Extraction)


def test_invention_part_drops_other_patents_and_search_strings():
    lines = [
        "Buluş bir valf içerir.",
        "ANAHTAR KELİMELER",
        "(valve OR tap)",
        "Buluşta yer alan unsurların mevcut patentler ile ilişkisi",
        "US4620680A numaralı patent dokümanında kam anlatılır.",
        "Valf debiyi kısar.",
    ]
    assert cases.invention_part(lines) == ["Buluş bir valf içerir.", "Valf debiyi kısar."]


def test_text_rules():
    assert mentioned("basınç sensörü", stems("Hattaki basıncı ölçen sensör"))
    assert not mentioned("kontrol ünitesi", stems("kontrol edilir"))
    assert rrf([[1, 2], [2, 3]])[0] == 2
    assert leaks_case_detail("en az bir sensör (14)") and leaks_case_detail("5 loblu lüle")
    assert leaks_case_detail("algılama sağlayan en az bir sensör") is None


def test_human_decision_survives_a_new_key_and_wins(tmp_path, corpus):
    path = tmp_path / "key.xlsx"
    rows = answer_key.build_rows([CASE], corpus, None)
    answer_key.save(rows, path)
    book = openpyxl.load_workbook(path)
    book.active["I3"] = "E"
    book.save(path)
    answer_key.save(rows, path)
    valve = next(e for e in answer_key.load(path)["P0001"] if e.name == "valf")
    assert valve.present and valve.decided_by == "insan"


def test_excel_report_and_human_agreement(tmp_path, corpus):
    _, score, recorder, _ = play(tmp_path, corpus, answers())
    path = tmp_path / "rapor.xlsx"
    report.write_report(path, {"Deney": "x"}, [score], [("P0009", 1, "=1+1")], recorder.spans)
    book = openpyxl.load_workbook(path)
    assert book.sheetnames == ["Özet", "Unsurlar", "Tanımlar", "Vakalar", "Spanlar"]
    book["Tanımlar"]["G2"], book["Tanımlar"]["G3"] = "E", "H"
    book.save(path)
    assert report.human_agreement(path)[0] == ("Genel tanım", 1, 2)


def test_application_prompts_run_on_the_same_cases(tmp_path, corpus):
    def element(name, quote):
        return {"canonical_name": name, "span_ids": ["p1"], "quotes": [quote]}

    script = answers() | {
        variants.app_prompt("technical_extraction", "v2"): {
            "elements": [
                element("sensör", "Sensör hattaki basıncı ölçer."),
                element("pompa", "Pompa yakıtı basar."),
            ]
        },
        variants.app_prompt("general_definition", "v1"): {
            "sufficient": True,
            "general_definition": "bağlı olduğu hattı ölçen",
            "used_definition_ids": [1],
        },
        variants.app_prompt("case_definition", "v1"): {
            "sufficient": True,
            "case_definition": "hattaki basıncı ölçen",
        },
        variants.app_prompt("definition_synthesis", "v1"): {
            "definition": "Hattaki basıncı ölçen bir sensör [E01]"
        },
    }
    state, score, _, _ = play(tmp_path, corpus, script, extraction="v2", definitions="uygulama")
    # The quote about a pump is not in the report, so the application drops that element.
    assert [e.name for e in state["elements"]] == ["sensör"]
    assert state["specific"]["sensör"].definition == "Hattaki basıncı ölçen bir sensör"
    sensor = next(e for e in score.elements if e.expected == "sensör")
    assert sensor.status["write_general"] == sensor.status["write_specific"] == scoring.OK


def test_mixed_definition_is_judged_without_a_general_part(tmp_path, corpus):
    script = answers() | {variants.MIXED: {"items": [{"name": "Sensör", "definition": "x"}]}}
    _, score, _, _ = play(tmp_path, corpus, script, definitions="karma")
    sensor = next(e for e in score.elements if e.expected == "sensör")
    assert "write_general" not in sensor.status
    assert sensor.status["write_specific"] == scoring.OK


def test_drawing_goes_with_the_text_and_changes_the_cache_key(tmp_path):
    chat = Scripted(answers=answers(), calls=[])
    model = Model(chat, "t:free", SETTINGS, tmp_path)
    picture = tmp_path / "sekil-1.png"
    picture.write_bytes(b"x")
    model.ask(prompts.EXTRACT, "metin", Extraction)
    model.ask(prompts.EXTRACT, "metin", Extraction, images=[picture])
    assert len(chat.calls) == 2
    assert chat.calls[1][1].content[1]["image_url"]["url"].startswith("data:image/png;base64,")
