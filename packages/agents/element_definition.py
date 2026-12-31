"""Element definitions written in two separate branches and joined afterwards (6.7).

The general part sees only historical corporate definitions, the case part only the sources of
this invention. Neither can borrow from the other, so every word has a known origin. The model
names other elements by id; the program puts the reference numbers in.
"""

import json
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

from pydantic import Field

from packages.agents.contracts import (
    AgentExecutionEnvelope,
    AgentRoleConfig,
    locality_to_execution_source,
)
from packages.agents.extraction import FigureInput, normalize_for_quotes
from packages.agents.research_agents import ResearcherResult
from packages.documents.parsing import SourceSpan
from packages.documents.reading import NumberedText
from packages.domain.base import DomainModel
from packages.domain.enums import EvidenceType
from packages.drafting.terminology import (
    CorporateElementSuggestion,
    ElementDefinitionProposal,
    TerminologyReviewService,
)
from packages.governance.security import (
    DataClassification,
    ProviderLocality,
    wrap_untrusted_source_text,
)
from packages.knowledge.representation import (
    EpistemicStatus,
    TechnicalKnowledgeSnapshot,
    UniversalElement,
)
from packages.models.errors import ModelError, reason_for_expert
from packages.models.llm_gateway import ImageAttachment, LLMGateway, LLMRequest, LLMResponse
from packages.prompts import Prompt, load_prompt
from packages.rag.model_selection import fingerprint

_MAX_EXAMPLES = 3
# Variety is looked for only near the top; a distant record is worse than a similar one.
_VARIETY_WINDOW = 6
# Elements written by one request; more would make single answers careless.
_BATCH_SIZE = 12
_MAX_MENTIONED = 4
_MAX_WORDS = 45
_ALIAS_RE = re.compile(r"\s*\[(E\d{2,3})\]")
_PLACEHOLDER_RE = re.compile(r"\s*\[\[([^\]]+)\]\]")
_REFERENCE_RE = re.compile(r"\s*[(\[]\d{1,4}[a-z]?[)\]]")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")

TOutput = TypeVar("TOutput", bound=DomainModel)
TBranch = TypeVar("TBranch", "GeneralBranch", "CaseBranch", "SynthesisBranch")


class GeneralDefinitionItem(DomainModel):
    element: str
    sufficient: bool
    general_definition: str | None = None
    used_definition_ids: tuple[int, ...] = ()
    not_transferable: tuple[str, ...] = ()


class GeneralDefinitionsOutput(DomainModel):
    definitions: tuple[GeneralDefinitionItem, ...] = ()


class CaseDefinitionItem(DomainModel):
    element: str
    sufficient: bool
    case_definition: str | None = None
    quotes: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()


class CaseDefinitionsOutput(DomainModel):
    definitions: tuple[CaseDefinitionItem, ...] = ()


class DefinitionSynthesisItem(DomainModel):
    element: str
    definition: str = Field(min_length=1)
    omitted_general_points: tuple[str, ...] = ()


class DefinitionSynthesesOutput(DomainModel):
    definitions: tuple[DefinitionSynthesisItem, ...] = ()


@dataclass(frozen=True, slots=True)
class DefinitionJob:
    """One element with what the corporate search found for it."""

    element: UniversalElement
    research: ResearcherResult | None = None
    suggestions: tuple[CorporateElementSuggestion, ...] = ()


class GeneralBranch(DomainModel):
    """What earlier corporate patents say about this kind of element."""

    fingerprint: str
    text: str | None = None
    definition_ids: tuple[int, ...] = ()
    not_transferable: tuple[str, ...] = ()
    note: str | None = None

    @property
    def wording(self) -> str | None:
        return self.text


class CaseBranch(DomainModel):
    """What the sources of this invention say. Other elements appear as ``[[element_id]]``."""

    fingerprint: str
    template: str | None = None
    quotes: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    note: str | None = None

    @property
    def wording(self) -> str | None:
        return self.template


class SynthesisBranch(DomainModel):
    fingerprint: str
    template: str | None = None
    omitted_general_points: tuple[str, ...] = ()
    note: str | None = None

    @property
    def wording(self) -> str | None:
        return self.template


class LayeredElementDefinitionProposal(DomainModel):
    """Definition proposal whose general and case-specific parts keep their own provenance."""

    element_id: str = Field(min_length=1)
    analysis_version: int = Field(ge=1)
    canonical_term: str = Field(min_length=1)
    aliases: tuple[str, ...] = ()
    general_concept_definition: str | None = None
    general_concept_basis: Literal["corporate_definitions", "not_provided"] = "not_provided"
    corporate_example_ids: tuple[int, ...] = ()
    corporate_example_summaries: tuple[str, ...] = ()
    case_specific_definition: str = Field(min_length=1)
    supporting_evidence_ids: tuple[str, ...] = ()
    # The joined wording offered to the expert; empty when no model wrote one.
    proposed_definition: str | None = None
    general: GeneralBranch | None = None
    case: CaseBranch | None = None
    synthesis: SynthesisBranch | None = None
    base_proposal: ElementDefinitionProposal | None = None
    approval_status: Literal["pending_expert_review"] = "pending_expert_review"


def render_definition(template: str, elements: tuple[UniversalElement, ...]) -> str:
    """Replace element placeholders with the current reference numbers. Needs no model."""
    numbers = {e.element_id: (e.reference_numbers or ("",))[0] for e in elements}

    def _number(match: re.Match[str]) -> str:
        number = numbers.get(match.group(1), "")
        return f" ({number})" if number else ""

    text = _PLACEHOLDER_RE.sub(_number, template).strip().rstrip(".")
    return {"i": "İ"}.get(text[:1], text[:1].upper()) + text[1:]


def _ending_in_name(template: str, element: UniversalElement) -> str:
    """A definition ends in the name and number of its element."""
    own = f" [[{element.element_id}]]"
    body = template.strip().rstrip(".").removesuffix(own.strip()).rstrip()
    # "hazne mahfazası tabanı" holds the name "hazne mahfazası" but does not end in it.
    if normalize_for_quotes(body).endswith(normalize_for_quotes(element.canonical_name)):
        return body + own
    return f"{body.removesuffix(' bir')} bir {element.canonical_name}{own}"


def _naming_records(text: str, records: list) -> str:
    """Replace the database ids of corporate records with their element and patent."""
    for c in records:
        patent = c.source_file_name.split("_")[0].removesuffix(".xlsx")
        text = re.sub(rf"\b{c.definition_id}\b", f"{c.element_name} ({patent})", text)
    return text


def _without_ids(text: str, names: dict[str, str]) -> str:
    """Notes are read by the expert; the ids only served the model."""

    def _name(match: re.Match[str]) -> str:
        name = names.get(match[1], "")
        before = normalize_for_quotes(text[: match.start()])
        return "" if before.endswith(normalize_for_quotes(name)) else f" {name}"

    return " ".join(_ALIAS_RE.sub(_name, text).split())


def _too_much(template: str, own_id: str) -> str | None:
    """A definition says where a part is and what it does; it is no list of the assembly."""
    others = set(_PLACEHOLDER_RE.findall(template)) - {own_id}
    words = len(_PLACEHOLDER_RE.sub("", template).split())
    if len(others) > _MAX_MENTIONED:
        return f"{len(others)} başka unsur anıyor; yer ve görev için gerekli olanları bırak."
    if words > _MAX_WORDS:
        return f"{words} kelime; yalnızca yeri ve görevi söyle, 30 kelimeyi geçme."
    return None


def _side_by_side(*work: Callable[[], Any]) -> list[Any]:
    """Run requests in parallel; each keeps the caller's context, so its step is known."""
    if len(work) <= 1:
        return [w() for w in work]
    with ThreadPoolExecutor(max_workers=len(work)) as pool:
        return [f.result() for f in [pool.submit(copy_context().run, w) for w in work]]


class _Work:
    """What every request about one invention shares."""

    def __init__(
        self,
        jobs: tuple[DefinitionJob, ...],
        snapshot: TechnicalKnowledgeSnapshot,
        documents: tuple[SourceSpan, ...],
        figures: tuple[FigureInput, ...],
        ask: Callable[..., Any],
    ) -> None:
        self.jobs, self.snapshot, self.figures, self.ask = jobs, snapshot, figures, ask
        wanted = {j.element.element_id for j in jobs}
        self.known = tuple(
            e
            for e in snapshot.elements
            if e.status == EpistemicStatus.VERIFIED or e.element_id in wanted
        )
        self.alias = {e.element_id: f"E{n:02d}" for n, e in enumerate(self.known, start=1)}
        self.element_id = {a: i for i, a in self.alias.items()}
        self.names = {e.element_id: e.canonical_name for e in snapshot.elements}
        self.listing = [
            {"id": self.alias[e.element_id], "ad": e.canonical_name} for e in self.known
        ]
        if documents:
            self.text = NumberedText(documents).text
            self.plain_text = "\n".join(s.text for s in documents)
        else:
            # Without the documents, the sentences behind the elements are all there is.
            found = [ev for e in self.known for ev in e.evidence]
            found += [ev for p in snapshot.propositions for ev in p.evidence]
            self.plain_text = "\n".join(
                dict.fromkeys(
                    ev.excerpt
                    for ev in found
                    if ev.excerpt and ev.evidence_type != EvidenceType.VISUAL_OBSERVATION
                )
            )
            self.text = wrap_untrusted_source_text(self.plain_text, source_label="bulus-kaynaklari")

    def element(self, element_id: str) -> UniversalElement:
        return next(e for e in self.known if e.element_id == element_id)

    def _named(self, element_id: str | None) -> str:
        if element_id not in self.alias:
            return ""
        return f"{self.names[element_id]} [{self.alias[element_id]}]"

    def case_payload(self, element: UniversalElement) -> dict[str, Any]:
        relations = [
            p
            for p in self.snapshot.propositions
            if p.status == EpistemicStatus.VERIFIED
            and element.element_id in (p.subject_element_id, p.target_element_id)
        ]
        return {
            "id": self.alias[element.element_id],
            "ad": element.canonical_name,
            "diğer_adları": list(element.aliases),
            "bütünü": self._named(element.parent_element_id) or None,
            "görevi": element.technical_function,
            "özellikler": [
                {"ad": p.name, "değer": p.value, "koşul": p.condition}
                for p in element.properties
                if p.status == EpistemicStatus.VERIFIED
            ],
            "bağlantılar": [
                {
                    "özne": self._named(p.subject_element_id),
                    "bağlantı": p.predicate,
                    "diğer": self._named(p.target_element_id) or p.object_value,
                    **({"koşul": p.condition} if p.condition else {}),
                }
                for p in relations
            ],
            "seçenekleri": list(element.alternatives),
        }


def _joined(
    layered: LayeredElementDefinitionProposal,
    element: UniversalElement,
    known: tuple[UniversalElement, ...],
    general: GeneralBranch,
    case: CaseBranch,
    synthesis: SynthesisBranch | None,
) -> LayeredElementDefinitionProposal:
    """The proposal that the expert sees, with its two origins."""
    proposed = (synthesis.template if synthesis else None) or case.template
    return layered.model_copy(
        update={
            "general_concept_definition": general.text,
            "general_concept_basis": "corporate_definitions" if general.text else "not_provided",
            "case_specific_definition": (
                render_definition(case.template, known)
                if case.template
                else layered.case_specific_definition
            ),
            "proposed_definition": (
                render_definition(_ending_in_name(proposed, element), known) if proposed else None
            ),
            "general": general,
            "case": case,
            "synthesis": synthesis,
        }
    )


def varied_examples(candidates: tuple, count: int = _MAX_EXAMPLES) -> list:
    """Corporate records that show different patents and elements, in search order.

    Three wordings of one patent would teach the model that patent, not the general concept.
    """
    # The model judges the meaning of the records; the search has put the closest ones first.
    pool: dict[str, Any] = {}
    for c in candidates:
        pool.setdefault(normalize_for_quotes(_REFERENCE_RE.sub("", c.definition_text)), c)
    records = list(pool.values())
    near = records[:_VARIETY_WINDOW]
    chosen: list = []

    def _take(items: list, is_new: Callable[[Any], bool]) -> None:
        for item in items:
            if len(chosen) < count and item not in chosen and is_new(item):
                chosen.append(item)

    _take(near, lambda r: r.source_file_name not in {c.source_file_name for c in chosen})
    _take(
        near,
        lambda r: (
            (r.source_file_name, r.element_name)
            not in {(c.source_file_name, c.element_name) for c in chosen}
        ),
    )
    _take(records, lambda _r: True)
    return sorted(chosen, key=records.index)


class ElementDefinitionAgent:
    AGENT_ID = "element_definition_agent"
    AGENT_VERSION = "3.0"

    def __init__(
        self,
        gateway: LLMGateway | None = None,
        provider_key: str = "mock",
        *,
        terminology_service: TerminologyReviewService | None = None,
        role_config: AgentRoleConfig | None = None,
        share_corporate_definitions: bool = False,
    ) -> None:
        self._gateway = gateway
        self._provider_key = provider_key
        self._term_service = terminology_service or TerminologyReviewService()
        self._general_prompt = load_prompt("general_definition")
        self._case_prompt = load_prompt("case_definition")
        self._synthesis_prompt = load_prompt("definition_synthesis")
        # Corporate definitions leave this computer only when the operator says so.
        self._share_corporate = share_corporate_definitions
        self._role_config = role_config or AgentRoleConfig(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_id="element_definition",
            prompt_version="+".join(
                p.label for p in (self._general_prompt, self._case_prompt, self._synthesis_prompt)
            ),
            provider_key=provider_key,
            mode="llm" if gateway is not None else "deterministic",
        )

    @property
    def writes_with_model(self) -> bool:
        return self._gateway is not None and self._role_config.mode != "deterministic"

    @property
    def shares_corporate_definitions(self) -> bool:
        return self._share_corporate

    @property
    def sees_figures(self) -> bool:
        return self._gateway is not None and self._gateway.supports_vision(self._provider_key)

    def propose(
        self,
        *,
        element: UniversalElement,
        snapshot: TechnicalKnowledgeSnapshot,
        research_result: ResearcherResult | None = None,
        corporate_suggestions: tuple[CorporateElementSuggestion, ...] = (),
        previous: LayeredElementDefinitionProposal | None = None,
        **options: Any,
    ) -> tuple[LayeredElementDefinitionProposal, AgentExecutionEnvelope]:
        """Draft the definition of one element."""
        return self.propose_all(
            [DefinitionJob(element, research_result, corporate_suggestions)],
            snapshot=snapshot,
            previous={element.element_id: previous} if previous else {},
            **options,
        )[element.element_id]

    def propose_all(
        self,
        jobs: Sequence[DefinitionJob],
        *,
        snapshot: TechnicalKnowledgeSnapshot,
        documents: tuple[SourceSpan, ...] = (),
        previous: Mapping[str, LayeredElementDefinitionProposal] | None = None,
        figures: tuple[FigureInput, ...] = (),
        actor_id: str = "system",
        classification: DataClassification = DataClassification.INTERNAL,
        explicit_external_authorization: bool = False,
    ) -> dict[str, tuple[LayeredElementDefinitionProposal, AgentExecutionEnvelope]]:
        """Draft the definitions of all elements of one invention together.

        One request writes many elements after reading the whole documents: the definitions fit
        each other, and the provider's request limit is not reached. A part of ``previous``
        whose input did not change is kept, so repeating the step costs no request.
        """
        proposals = {j.element.element_id: self._unwritten(j, snapshot) for j in jobs}
        used: dict[str, LLMResponse] = {}
        if self.writes_with_model and jobs:

            def _ask(
                prompt: Prompt,
                payload: str,
                model: type[TOutput],
                element_ids: Iterable[str],
                images: tuple[ImageAttachment, ...] = (),
            ) -> TOutput:
                assert self._gateway is not None
                parsed, raw = self._gateway.invoke_structured(
                    provider_key=self._provider_key,
                    request=LLMRequest(
                        prompt_version=prompt.label,
                        system_prompt=prompt.text,
                        user_prompt=payload,
                        output_schema_name=model.__name__,
                        images=images,
                        max_output_tokens=self._role_config.max_output_tokens,
                        temperature=self._role_config.temperature,
                        seed=self._role_config.seed,
                    ),
                    response_model=model,
                    actor_id=actor_id,
                    project_key=snapshot.project_key,
                    classification=classification,
                    explicit_external_authorization=explicit_external_authorization,
                )
                used.update(dict.fromkeys(element_ids, raw))
                return parsed

            old = {i: p for i, p in (previous or {}).items() if i in proposals}
            work = _Work(tuple(jobs), snapshot, documents, figures, _ask)
            general, case = _side_by_side(
                lambda: self._general(work, {i: p.general for i, p in old.items() if p.general}),
                lambda: self._case(work, {i: p.case for i, p in old.items() if p.case}),
            )
            synthesis = self._synthesis(
                work, general, case, {i: p.synthesis for i, p in old.items() if p.synthesis}
            )
            proposals = {
                i: _joined(
                    layered, work.element(i), work.known, general[i], case[i], synthesis.get(i)
                )
                for i, layered in proposals.items()
            }
        return {
            i: (p, self._envelope(p, snapshot, actor_id, classification, used.get(i)))
            for i, p in proposals.items()
        }

    def _unwritten(
        self, job: DefinitionJob, snapshot: TechnicalKnowledgeSnapshot
    ) -> LayeredElementDefinitionProposal:
        """What is known about the element before any model has written a wording."""
        element = job.element
        candidates = job.research.candidates if job.research else ()
        properties = ", ".join(f"{p.name}={p.value}" for p in element.properties)
        function = element.technical_function or "mevcut buluşta teknik işlev görür"
        return LayeredElementDefinitionProposal(
            element_id=element.element_id,
            analysis_version=snapshot.version_number,
            canonical_term=element.canonical_name,
            aliases=element.aliases,
            corporate_example_ids=tuple(c.definition_id for c in candidates[:3]),
            corporate_example_summaries=tuple(
                f"[{c.definition_id}] {c.element_name}: {c.definition_text[:120]}"
                for c in candidates[:3]
            ),
            case_specific_definition=f"{element.canonical_name}, {function}"
            + (f" ({properties})." if properties else "."),
            supporting_evidence_ids=tuple(
                dict.fromkeys(ev.source_reference.source_id for ev in element.evidence)
            ),
            base_proposal=self._term_service.propose_definition(
                element=element, snapshot=snapshot, suggestions=job.suggestions
            ),
        )

    def _envelope(
        self,
        layered: LayeredElementDefinitionProposal,
        snapshot: TechnicalKnowledgeSnapshot,
        actor_id: str,
        classification: DataClassification,
        response: LLMResponse | None,
    ) -> AgentExecutionEnvelope:
        return AgentExecutionEnvelope(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_version=self._role_config.prompt_version,
            project_key=snapshot.project_key,
            actor_id=actor_id,
            input_artifact_ids=(layered.element_id,),
            input_versions={"analysis_version": snapshot.version_number},
            provider_id=response.provider_id if response else None,
            model_id=response.model_id if response else None,
            actual_provider=response.actual_provider if response else None,
            configuration_fingerprint=self._role_config.configuration_fingerprint(),
            data_classification=classification,
            execution_source=(
                locality_to_execution_source(self._spec.locality) if response else "deterministic"
            ),
            output_artifact_ids=(f"def:{layered.element_id}",),
            warnings=tuple(
                b.note
                for b in (layered.general, layered.case, layered.synthesis)
                if b is not None and b.note
            ),
            status="completed",
        )

    @property
    def _spec(self):
        assert self._gateway is not None
        return self._gateway._registry.resolve(self._provider_key).spec

    @staticmethod
    def _in_batches(
        targets: dict[str, dict[str, Any]],
        ask: Callable[[list[dict[str, Any]]], Iterable[Any]],
        judge: Callable[[str, Any], tuple[TBranch, str | None]],
        failed: Callable[[str], TBranch],
    ) -> dict[str, TBranch]:
        """Ask for the targets in batches and once more for those the program refused.

        ``targets`` maps the id shown to the model to its payload. ``judge`` turns an answer
        into a branch and names what is wrong with it; the better of two answers is kept.
        """

        def _batch(batch: dict[str, dict[str, Any]]) -> dict[str, TBranch]:
            found: dict[str, TBranch] = {}
            problems: dict[str, str] = {}

            def _read(payloads: list[dict[str, Any]], wanted: Collection[str]) -> None:
                for item in ask(payloads):
                    shown = item.element.strip().strip("[]")
                    if shown not in wanted:
                        continue
                    branch, problem = judge(shown, item)
                    if problem is None:
                        problems.pop(shown, None)
                    elif shown in found and not found[shown].wording and branch.wording:
                        problems[shown] = problem
                    elif shown in found:
                        continue
                    else:
                        problems[shown] = problem
                    found[shown] = branch

            try:
                _read(list(batch.values()), batch)
                again = {i: problems.get(i, "Yanıtta yoktu.") for i in batch}
                again = {i: why for i, why in again.items() if i in problems or i not in found}
                if again:
                    _read([{**batch[i], "düzeltilecek": why} for i, why in again.items()], again)
            except ModelError as exc:
                note = f"Yazılamadı: {reason_for_expert(exc)}."
                return {i: found.get(i) or failed(note) for i in batch}
            missing = "Yazılamadı: model bu unsuru yanıtlamadı."
            return {i: found.get(i) or failed(missing) for i in batch}

        ids = list(targets)
        batches = [
            {i: targets[i] for i in ids[k : k + _BATCH_SIZE]}
            for k in range(0, len(ids), _BATCH_SIZE)
        ]
        done = _side_by_side(*(lambda b=b: _batch(b) for b in batches))
        return {i: branch for part in done for i, branch in part.items()}

    def _general(self, work: "_Work", old: dict[str, GeneralBranch]) -> dict[str, GeneralBranch]:
        blocked = self._spec.locality == ProviderLocality.EXTERNAL_API and not self._share_corporate
        done: dict[str, GeneralBranch] = {}
        targets: dict[str, dict[str, Any]] = {}
        usable: dict[str, list] = {}
        keys: dict[str, str] = {}
        for job in work.jobs:
            element, shown = job.element, work.alias[job.element.element_id]
            usable[shown] = varied_examples(job.research.candidates if job.research else ())
            records = [
                {
                    "definition_id": c.definition_id,
                    "unsur": c.element_name,
                    "tanım": _REFERENCE_RE.sub("", c.definition_text),
                }
                for c in usable[shown]
            ]
            payload = {
                "ad": element.canonical_name,
                "tür": element.category,
                "görev_ipucu": element.technical_function,
                "kayıtlar": records,
            }
            key = fingerprint([self._general_prompt.sha256, self._spec.model_id, payload, blocked])
            kept = old.get(element.element_id)
            if kept is not None and kept.fingerprint == key:
                done[element.element_id] = kept
            elif not records:
                done[element.element_id] = GeneralBranch(
                    fingerprint=key, note="Uygun kurumsal tanım bulunamadı."
                )
            elif blocked:
                done[element.element_id] = GeneralBranch(
                    fingerprint=key,
                    note="Kurumsal tanımların dış modele gönderilmesine izin verilmedi.",
                )
            else:
                keys[shown], targets[shown] = key, {"id": shown, **payload}

        def _ask(payloads: list[dict[str, Any]]) -> Iterable[GeneralDefinitionItem]:
            text = wrap_untrusted_source_text(
                json.dumps({"hedef_unsurlar": payloads}, ensure_ascii=False, indent=1),
                source_label="kurumsal-tanimlar",
            )
            ids = [work.element_id[p["id"]] for p in payloads]
            return work.ask(self._general_prompt, text, GeneralDefinitionsOutput, ids).definitions

        def _judge(shown: str, item: GeneralDefinitionItem) -> tuple[GeneralBranch, str | None]:
            records = usable[shown]
            allowed = {c.definition_id for c in records}
            ids = tuple(i for i in item.used_definition_ids if i in allowed)
            phrase = _REFERENCE_RE.sub("", item.general_definition or "").strip(" .")
            problem = None
            note: str | None = None
            if not item.sufficient or not phrase:
                phrase, note = "", "Kurumsal kayıtlar genel tanım için yeterli bulunmadı."
            elif not ids:
                problem = "Genel tanımın dayandığı kayıt gösterilmedi; kullanılmadı."
            elif _NUMBER_RE.search(phrase):
                problem = "Genel tanım eski bir patentin değerini taşıyordu; kullanılmadı."
            if problem:
                phrase = ""
            branch = GeneralBranch(
                fingerprint=keys[shown],
                text=phrase or None,
                definition_ids=ids if phrase else (),
                not_transferable=tuple(_naming_records(t, records) for t in item.not_transferable),
                note=problem or note,
            )
            return branch, problem

        written = self._in_batches(
            targets, _ask, _judge, lambda note: GeneralBranch(fingerprint="", note=note)
        )
        return done | {work.element_id[shown]: branch for shown, branch in written.items()}

    def _case(self, work: "_Work", old: dict[str, CaseBranch]) -> dict[str, CaseBranch]:
        images = tuple(f.attachment for f in work.figures)
        shared = [
            self._case_prompt.sha256,
            self._spec.model_id,
            work.text,
            work.snapshot.summary,
            work.listing,
            [i.sha256 for i in images],
        ]
        targets, keys, done = {}, {}, {}
        for job in work.jobs:
            shown = work.alias[job.element.element_id]
            payload = work.case_payload(job.element)
            keys[shown] = fingerprint([*shared, payload])
            kept = old.get(job.element.element_id)
            if kept is not None and kept.fingerprint == keys[shown]:
                done[job.element.element_id] = kept
            else:
                targets[shown] = payload
        blob = normalize_for_quotes(work.plain_text)
        allowed_text = f"{work.plain_text} {json.dumps(list(targets.values()), ensure_ascii=False)}"
        names = {a: work.names[i] for i, a in work.alias.items()}

        def _ask(payloads: list[dict[str, Any]]) -> Iterable[CaseDefinitionItem]:
            text = json.dumps(
                {
                    "hedef_unsurlar": payloads,
                    "unsur_listesi": work.listing,
                    "buluş_özeti": work.snapshot.summary,
                },
                ensure_ascii=False,
                indent=1,
            )
            if work.figures:
                drawn = "; ".join(f"Şekil {f.figure_number}" for f in work.figures)
                text += f"\n\nEkli çizimler, sırasıyla: {drawn}"
            ids = [work.element_id[p["id"]] for p in payloads]
            return work.ask(
                self._case_prompt, f"{text}\n\n{work.text}", CaseDefinitionsOutput, ids, images
            ).definitions

        def _judge(shown: str, item: CaseDefinitionItem) -> tuple[CaseBranch, str | None]:
            quotes = tuple(q for q in item.quotes if normalize_for_quotes(q) in blob)
            template, note = self._checked(
                item.case_definition or "", work.alias, allowed_text=allowed_text
            )
            if template and not quotes and not images:
                template, note = None, "Dayandığı alıntı kaynaklarda bulunamadı; kullanılmadı."
            problem = note or (_too_much(template, work.element_id[shown]) if template else None)
            if not template and note is None:
                note = "Kaynaklar bu unsuru tanımlamaya yetmedi."
            branch = CaseBranch(
                fingerprint=keys[shown],
                template=template,
                quotes=quotes,
                conflicts=tuple(_without_ids(c, names) for c in item.conflicts),
                note=note,
            )
            return branch, problem

        written = self._in_batches(
            targets, _ask, _judge, lambda note: CaseBranch(fingerprint="", note=note)
        )
        return done | {work.element_id[shown]: branch for shown, branch in written.items()}

    def _synthesis(
        self,
        work: "_Work",
        general: dict[str, GeneralBranch],
        case: dict[str, CaseBranch],
        old: dict[str, SynthesisBranch],
    ) -> dict[str, SynthesisBranch]:
        """Join the two parts; an element that has only one part needs no joining."""
        targets, keys, done, case_texts = {}, {}, {}, {}
        for job in work.jobs:
            element_id, shown = job.element.element_id, work.alias[job.element.element_id]
            common, own = general[element_id].text, case[element_id].template
            if not common or not own:
                continue
            case_texts[shown] = _PLACEHOLDER_RE.sub(lambda m: f" [{work.alias.get(m[1], '')}]", own)
            payload = {
                "id": shown,
                "ad": job.element.canonical_name,
                "genel_tanım": common,
                "özgü_tanım": case_texts[shown],
            }
            keys[shown] = fingerprint([self._synthesis_prompt.sha256, self._spec.model_id, payload])
            kept = old.get(element_id)
            if kept is not None and kept.fingerprint == keys[shown]:
                done[element_id] = kept
            else:
                targets[shown] = payload

        def _ask(payloads: list[dict[str, Any]]) -> Iterable[DefinitionSynthesisItem]:
            text = json.dumps({"hedef_unsurlar": payloads}, ensure_ascii=False, indent=1)
            ids = [work.element_id[p["id"]] for p in payloads]
            return work.ask(
                self._synthesis_prompt, text, DefinitionSynthesesOutput, ids
            ).definitions

        def _judge(shown: str, item: DefinitionSynthesisItem) -> tuple[SynthesisBranch, str | None]:
            mentioned = {shown, *_ALIAS_RE.findall(case_texts[shown])}
            template, note = self._checked(
                item.definition,
                {i: a for i, a in work.alias.items() if a in mentioned},
                allowed_text=case_texts[shown],
            )
            branch = SynthesisBranch(
                fingerprint=keys[shown],
                template=template,
                omitted_general_points=item.omitted_general_points,
                note=note,
            )
            return branch, note

        written = self._in_batches(
            targets, _ask, _judge, lambda note: SynthesisBranch(fingerprint="", note=note)
        )
        return done | {work.element_id[shown]: branch for shown, branch in written.items()}

    @staticmethod
    def _checked(
        text: str, alias: dict[str, str], *, allowed_text: str
    ) -> tuple[str | None, str | None]:
        """Accept a wording only when its elements and numbers are known; ids replace aliases."""
        text = _REFERENCE_RE.sub("", text).strip(" .")
        if not text:
            return None, None
        ids = {a: i for i, a in alias.items()}
        unknown = [a for a in _ALIAS_RE.findall(text) if a not in ids]
        if unknown:
            return None, f"Listede olmayan unsura başvurdu ({', '.join(unknown)}); kullanılmadı."
        numbers = set(_NUMBER_RE.findall(_ALIAS_RE.sub("", text)))
        foreign = sorted(numbers - set(_NUMBER_RE.findall(allowed_text)))
        if foreign:
            return None, f"Kaynakta olmayan sayı içeriyordu ({', '.join(foreign)}); kullanılmadı."
        return _ALIAS_RE.sub(lambda m: f" [[{ids[m[1]]}]]", text), None
