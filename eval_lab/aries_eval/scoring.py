"""Judge the outputs and find, for every expected element, the node where it first went wrong."""

from collections import Counter
from dataclasses import dataclass, field

from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from . import prompts
from .answer_key import Expected
from .corpus import Corpus
from .llm import Model, OutputError
from .pipeline import NODES, State, leaks_case_detail
from .retrieval import same_element
from .text import low, name_similarity, strip_numerals

OK, FAIL, SKIP = "doğru", "hata", "ölçülmedi"


class Match(BaseModel):
    expected: str
    found: str = ""
    reason: str = ""


class Matches(BaseModel):
    items: list[Match]


class Verdict(BaseModel):
    name: str
    ok: bool
    reason: str = ""


class Verdicts(BaseModel):
    items: list[Verdict]


@dataclass
class ElementScore:
    case_id: str
    repetition: int
    expected: str
    found: str = ""
    status: dict[str, str] = field(default_factory=dict)
    reason: dict[str, str] = field(default_factory=dict)
    general: str = ""
    specific: str = ""
    filed: str = ""
    sources: str = ""

    def mark(self, node: str, ok: bool | None, reason: str = "") -> None:
        self.status[node] = SKIP if ok is None else OK if ok else FAIL
        self.reason[node] = reason

    @property
    def root(self) -> str:
        """First node that failed; what follows is only its consequence."""
        repaired = self.status.get("retrieve_definitions") == OK
        for node in NODES:
            # The wider search found what the first five patents lacked: no harm was done.
            if self.status.get(node) == FAIL and not (node == "select_patents" and repaired):
                return node
        return ""


@dataclass
class CaseScore:
    case_id: str
    repetition: int
    elements: list[ElementScore]
    absent: list[str]
    extra: list[str]
    patents: list[str]


def _verdicts(judge: Model, system: str, user: str, repetition: int) -> dict[str, Verdict]:
    def ask(text: str) -> Verdicts:
        return judge.ask(system, text, Verdicts, repetition=repetition)

    answer = RunnableLambda(ask).with_config(run_name="judge:definitions").invoke(user)
    return {low(v.name).strip(): v for v in answer.items}


def match_elements(expected: list[Expected], state: State, judge: Model | None, repetition: int):
    """Same words count as a match at once; the judge decides only the rest."""
    found = {e.name: e for e in state["elements"]}
    pairs: dict[str, tuple[str, str]] = {}
    for item in expected:
        best = max(found, key=lambda n: name_similarity(item.name, n), default="")
        if best and name_similarity(item.name, best) == 1.0:
            pairs[item.name] = (best, "aynı ad")
    open_items = [i for i in expected if i.name not in pairs]
    if judge is not None and open_items and found:
        wanted = "\n".join(f"- {i.name}: {strip_numerals(i.definition)}" for i in open_items)
        have = "\n".join(f"- {e.name}: {e.function}" for e in found.values())
        answer = judge.ask(
            prompts.JUDGE_MATCH,
            f"Beklenen:\n{wanted}\n\nSistemin buldukları:\n{have}",
            Matches,
            repetition=repetition,
        )
        known = {low(n).strip(): n for n in found}
        wanted_names = {low(i.name).strip(): i.name for i in open_items}
        for m in answer.items:
            name, hit = wanted_names.get(low(m.expected).strip()), known.get(low(m.found).strip())
            if name and hit:
                pairs[name] = (hit, m.reason)
    return pairs


def score_case(
    case,
    expected: list[Expected],
    state: State,
    corpus: Corpus,
    judge: Model | None,
    repetition: int,
) -> CaseScore:
    present = [e for e in expected if e.present]
    pairs = match_elements(present, state, judge, repetition)
    reached = {n for n in NODES if n in _reached(state)}
    corpus_names = {n for p in corpus.patents for n in p.element_names}
    chosen_names = {n for p in state.get("patents", []) for n in p.element_names}
    scores = []
    for item in present:
        s = ElementScore(case.case_id, repetition, item.name, filed=item.definition)
        scores.append(s)
        s.found, why = pairs.get(item.name, ("", ""))
        s.mark("extract_elements", bool(s.found), why or "çıktıda karşılığı yok")
        if not s.found:
            continue
        names = (item.name, s.found)
        if "select_patents" in reached:
            exists = any(same_element(n, c) for n in names for c in corpus_names)
            near = any(same_element(n, c) for n in names for c in chosen_names)
            s.mark("select_patents", near if exists else None, note(exists, near))
        if "retrieve_definitions" in reached:
            got = state["candidates"][s.found]
            s.sources = "; ".join(f"{d.case_id} {d.name}" for d in got)
            hit = any(same_element(n, d.name) for n in names for d in got)
            s.mark("retrieve_definitions", hit if exists else None, note(exists, hit))
    if judge is not None and reached & {"write_general", "write_specific"}:
        _judge_definitions(case, scores, state, judge, repetition)
    matched = {s.found for s in scores if s.found}
    extra = [e.name for e in state["elements"] if e.name not in matched]
    return CaseScore(
        case.case_id,
        repetition,
        scores,
        [e.name for e in expected if not e.present],
        extra,
        [f"{p.case_id} {p.title}" for p in state.get("patents", [])],
    )


def note(exists: bool, found: bool) -> str:
    if not exists:
        return "kurumda bu ad yok"
    return "" if found else "kurumda var, sonuçlarda yok"


def _reached(state: State) -> set[str]:
    fields = ("elements", "patents", "candidates", "general", "specific")
    return {node for node, name in zip(NODES, fields, strict=True) if name in state}


def _judge_definitions(case, scores, state: State, judge: Model, repetition: int) -> None:
    open_scores = [s for s in scores if s.found]
    texts = {}
    # One mixed request has no separate general definition to judge.
    for s in open_scores if "general" in state else ():
        item = state["general"].get(s.found)
        if item is None:
            s.mark("write_general", False, "geçerli yanıt üretilemedi")
            continue
        s.general = item.definition
        problem = leaks_case_detail(item.definition)
        if problem or not item.definition.strip():
            s.mark("write_general", False, problem or "boş")
        else:
            texts[s.found] = item.definition
    if texts:
        listing = "\n".join(f"- {n}: {t}" for n, t in texts.items())
        _apply(
            "write_general", prompts.JUDGE_GENERAL, listing, open_scores, texts, judge, repetition
        )
    if "specific" not in state:
        return
    texts, lines = {}, []
    for s in open_scores:
        item = next((v for k, v in state["specific"].items() if low(k) == low(s.found)), None)
        s.specific = item.definition.strip() if item else ""
        if not s.specific:
            s.mark("write_specific", False, "tanım yazılmadı")
            continue
        texts[s.found] = s.specific
        lines.append(f"- {s.found}\n  sistem: {s.specific}\n  uzman: {strip_numerals(s.filed)}")
    if texts:
        user = f"Buluş metni:\n{case.numbered()}\n\nTanımlar:\n" + "\n".join(lines)
        _apply(
            "write_specific", prompts.JUDGE_SPECIFIC, user, open_scores, texts, judge, repetition
        )


def _apply(node, system, user, scores, texts, judge: Model, repetition: int) -> None:
    try:
        verdicts = _verdicts(judge, system, user, repetition)
    except OutputError as error:
        verdicts, missing = {}, f"hakem yanıt veremedi: {error}"
    else:
        missing = "hakem bu unsuru atladı"
    for s in scores:
        if s.found in texts:
            v = verdicts.get(low(s.found).strip())
            s.mark(node, v.ok if v else None, v.reason if v else missing)


def node_table(cases: list[CaseScore]) -> list[dict]:
    """Per node: how often it was wrong, and how often it was the first to be wrong."""
    elements = [e for c in cases for e in c.elements]
    roots = Counter(e.root for e in elements if e.root)
    table = []
    for node in NODES:
        counts = Counter(e.status.get(node) for e in elements)
        measured = counts[OK] + counts[FAIL]
        table.append(
            {
                "node": node,
                "measured": measured,
                "wrong": counts[FAIL],
                "error_rate": counts[FAIL] / measured if measured else None,
                "root": roots[node],
                "root_share": roots[node] / sum(roots.values()) if roots else None,
                "skipped": counts[SKIP],
            }
        )
    return table
