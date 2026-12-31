"""Plan the claims of an invention, then write them (6.9 and 6.10).

What belongs in the first claim and what depends on what is a question of meaning, so a model
that has read the whole documents decides it and the expert approves the plan. The program owns
everything with a rule: known elements, order, alternatives, numbers, references to parents.
"""

import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from pydantic import Field

from packages.documents.parsing import SourceSpan
from packages.documents.reading import NumberedText
from packages.domain.base import DomainModel
from packages.drafting.claims import (
    ClaimFeature,
    ProtectionStrategyAlternative,
    ProtectionTarget,
)
from packages.knowledge.representation import (
    EpistemicStatus,
    TechnicalKnowledgeSnapshot,
    UniversalElement,
    check_element_claim_eligibility,
)
from packages.rag.model_selection import fingerprint

PLAN_ID = "planned_claims"
_ID_RE = re.compile(r"\s*\[+\s*(E\d{2,3})\s*\]+")
_LOOSE_ID_RE = re.compile(r"\bE\d{2,3}\b")
_LEGAL_FORM_RE = re.compile(
    r"karakterize|istem\s+\d|yukarıdaki istem|^\s*\d+\s*[.)-]", re.IGNORECASE
)
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_LOOSE_WORDS = ("tercihen", "örneğin", "yaklaşık")


class PlannedFeatureLLM(DomainModel):
    text: str = Field(min_length=1)
    span_ids: tuple[str, ...] = ()


class PlannedClaimLLM(DomainModel):
    claim_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    independent: bool
    parent_ids: tuple[str, ...] = ()
    base_element_ids: tuple[str, ...] = ()
    characterizing_element_ids: tuple[str, ...] = ()
    features: tuple[PlannedFeatureLLM, ...] = ()
    alternative_group: str | None = None
    reason: str = ""


class LeftOutElementLLM(DomainModel):
    element_id: str
    reason: str = ""


class ClaimPlanLLMOutput(DomainModel):
    subject_element_id: str | None = None
    subject_name: str | None = None
    claims: tuple[PlannedClaimLLM, ...] = ()
    left_out: tuple[LeftOutElementLLM, ...] = ()
    notes: tuple[str, ...] = ()


class WrittenClaimLLM(DomainModel):
    claim_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class ClaimGenerationLLMOutput(DomainModel):
    claims: tuple[WrittenClaimLLM, ...] = ()


class ClaimMaterial:
    """What both steps read about the invention, with short ids that a model copies safely."""

    def __init__(
        self,
        snapshot: TechnicalKnowledgeSnapshot,
        *,
        terms: Mapping[str, str] | None = None,
        documents: Sequence[SourceSpan] = (),
        report: Mapping[str, Any] | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.terms = dict(terms or {})
        self.definitions: Mapping[str, str] = getattr(terms, "definitions", {})
        self.report = report or {}
        self.elements = tuple(
            e for e in snapshot.elements if not check_element_claim_eligibility(e)
        )
        self.alias = {e.element_id: f"E{n:02d}" for n, e in enumerate(self.elements, start=1)}
        self.element_id = {a: i for i, a in self.alias.items()}
        self.by_id: dict[str, UniversalElement] = {e.element_id: e for e in self.elements}
        self.spans = tuple(documents)
        self.document = NumberedText(self.spans)
        self._text_of = {s.span_id: s.text for s in self.spans}

    @property
    def sources(self) -> str:
        """Everything a claim may take a number from."""
        listed = json.dumps(self.listing(), ensure_ascii=False)
        return "\n".join((*self._text_of.values(), listed))

    def name(self, element_id: str) -> str:
        return self.terms.get(element_id, self.by_id[element_id].canonical_name)

    def number(self, element_id: str) -> str:
        return (self.by_id[element_id].reference_numbers or ("",))[0]

    def _tagged(self, element_id: str | None) -> str | None:
        if element_id not in self.alias:
            return None
        return f"{self.name(str(element_id))} [{self.alias[str(element_id)]}]"

    def listing(self) -> list[dict[str, Any]]:
        return [
            {
                "id": self.alias[e.element_id],
                "ad": self.name(e.element_id),
                "referans_no": self.number(e.element_id) or None,
                "bütünü": self._tagged(e.parent_element_id),
                "onaylı_tanım": self.definitions.get(e.element_id) or e.technical_function,
                "özellikler": [
                    f"{p.name}: {p.value}"
                    for p in e.properties
                    if p.status == EpistemicStatus.VERIFIED
                ],
                "seçenekleri": list(e.alternatives),
            }
            for e in self.elements
        ]

    def links(self) -> list[str]:
        return [
            f"{self._tagged(p.subject_element_id)}: {p.predicate} → "
            f"{self._tagged(p.target_element_id) or p.object_value}"
            for p in self.snapshot.propositions
            if p.status == EpistemicStatus.VERIFIED and p.subject_element_id in self.alias
        ]

    def request(self, **more: Any) -> str:
        """The documents first, then everything the expert has approved."""
        known = {
            "buluşun_adı": self.snapshot.title,
            "özet": self.snapshot.summary or "",
            "unsurlar": self.listing(),
            "bağlantılar": self.links(),
            **more,
        }
        parts = [f"belgeler:\n{self.document.text}"] if self.spans else []
        return "\n\n".join([*parts, json.dumps(known, ensure_ascii=False)])

    def quotes(self, span_ids: Iterable[str]) -> tuple[str, ...]:
        return tuple(self._text_of[i] for i in self.document.ids(span_ids) if i in self._text_of)

    def readable(self, text: str) -> str:
        """Notes for the expert carry names, not the ids that only served the model."""
        named = _ID_RE.sub("", text)
        return _LOOSE_ID_RE.sub(
            lambda m: self.name(self.element_id[m[0]]) if m[0] in self.element_id else m[0],
            self.document.for_reader(named),
        )

    def render(self, text: str) -> str:
        """Put the reference numbers in place of the ids."""

        def _number(match: re.Match[str]) -> str:
            number = self.number(self.element_id[match[1]]) if match[1] in self.element_id else ""
            return f" ({number})" if number else ""

        return " ".join(_ID_RE.sub(_number, text).split()).rstrip(" .,;")


def plan_fingerprint(material: ClaimMaterial, prompt_label: str, model: str) -> str:
    """Changes when anything the plan was made from changes."""
    return fingerprint(
        {
            "prompt": prompt_label,
            "model": model,
            "request": material.request(rapor=dict(material.report)),
        }
    )


def report_findings(report: Mapping[str, Any]) -> dict[str, list[str]]:
    names = {
        "distinguishing_features": "ayırt_edici_özellikler",
        "protected_features": "korunması_önerilenler",
        "independent_claim_features": "bağımsız_istem_önerisi",
        "dependent_claim_features": "bağımlı_istem_önerisi",
    }
    found = {label: [str(x) for x in report.get(key) or ()] for key, label in names.items()}
    return {label: texts for label, texts in found.items() if texts}


# ------------------------------------------------------------------ the plan


def _elements_of(claim: PlannedClaimLLM) -> tuple[str, ...]:
    return tuple(dict.fromkeys((*claim.base_element_ids, *claim.characterizing_element_ids)))


def _introduced_above(claim: PlannedClaimLLM, by_id: Mapping[str, PlannedClaimLLM]) -> set[str]:
    chains = [
        _introduced_above(by_id[p], by_id) | set(_elements_of(by_id[p]))
        for p in claim.parent_ids
        if p in by_id
    ]
    return set.intersection(*chains) if chains else set()


def _groups_above(claim: PlannedClaimLLM, by_id: Mapping[str, PlannedClaimLLM]) -> set[str]:
    found: set[str] = set()
    for parent in claim.parent_ids:
        if parent in by_id:
            found |= {by_id[parent].alternative_group or ""} | _groups_above(by_id[parent], by_id)
    return found - {""}


def plan_problems(plan: ClaimPlanLLMOutput, material: ClaimMaterial) -> list[str]:
    """Rules a plan has to keep; the model gets the list once to put them right."""
    if not plan.claims:
        return ["Planda hiç istem yok."]
    problems: list[str] = []
    seen: dict[str, PlannedClaimLLM] = {}
    if not any(c.independent for c in plan.claims):
        problems.append("Bağımsız istem yok.")
    if plan.subject_element_id and plan.subject_element_id not in material.element_id:
        problems.append(f"subject_element_id bilinmiyor: {plan.subject_element_id}.")
    for claim in plan.claims:
        cid = claim.claim_id
        if cid in seen:
            problems.append(f"{cid} kimliği iki kez kullanılmış.")
            continue
        unknown = [e for e in _elements_of(claim) if e not in material.element_id]
        if unknown:
            problems.append(f"{cid}: onaylı listede olmayan unsur: {', '.join(unknown)}.")
        if not _elements_of(claim):
            problems.append(f"{cid}: hiçbir unsur anılmamış.")
        if claim.independent:
            if claim.parent_ids:
                problems.append(f"{cid}: bağımsız istemin üst istemi olamaz.")
            if not claim.characterizing_element_ids:
                problems.append(f"{cid}: ayırt edici unsur belirtilmemiş.")
            if len(_elements_of(claim)) < 2 and len(material.elements) > 2:
                problems.append(f"{cid}: bağımsız istem tek parçadan oluşuyor; çalışan bütünü kur.")
        else:
            later = [p for p in claim.parent_ids if p not in seen]
            if not claim.parent_ids:
                problems.append(f"{cid}: bağımlı istemin üst istemi yazılmamış.")
            elif later:
                problems.append(f"{cid}: üst istem yok veya sonra geliyor: {', '.join(later)}.")
            if not claim.features:
                problems.append(f"{cid}: hangi özelliği eklediği yazılmamış.")
            if claim.alternative_group and claim.alternative_group in _groups_above(claim, seen):
                problems.append(
                    f"{cid}: {claim.alternative_group} grubundaki bir seçeneğin altında duruyor; "
                    "seçenekler kardeş istem olmalı."
                )
        if material.spans:
            without = [f.text for f in claim.features if not material.quotes(f.span_ids)]
            problems.extend(
                f"{cid}: özelliğin dayandığı cümle belirtilmemiş: “{t}”." for t in without
            )
        seen[cid] = claim
    return problems


def plan_to_strategy(
    plan: ClaimPlanLLMOutput, material: ClaimMaterial
) -> tuple[ProtectionStrategyAlternative | None, tuple[str, ...]]:
    """The checked plan as a strategy; a claim that still breaks a rule is left out and named."""
    notes = [material.readable(n) for n in plan.notes]
    kept: dict[str, PlannedClaimLLM] = {}
    targets: list[ProtectionTarget] = []
    to_id = material.element_id
    subject = to_id.get(plan.subject_element_id or "")
    for claim in plan.claims:
        ids = [e for e in _elements_of(claim) if e in to_id and to_id[e] != subject]
        features = [
            ClaimFeature(text=material.readable(f.text), quotes=material.quotes(f.span_ids))
            for f in claim.features
        ]
        if material.spans:
            notes.extend(
                f"“{claim.title}”: kaynağı gösterilemeyen özellik çıkarıldı: {f.text}"
                for f in features
                if not f.quotes
            )
            features = [f for f in features if f.quotes]
        parents = [p for p in claim.parent_ids if p in kept]
        chained = (claim.alternative_group or "") in _groups_above(claim, kept)
        broken = (
            claim.claim_id in kept
            or not ids
            or (claim.independent and bool(claim.parent_ids))
            or (not claim.independent and (not parents or not features or chained))
        )
        if broken:
            title = material.readable(claim.title)
            notes.append(f"“{title}” istemi kurala uymadığı için alınmadı.")
            continue
        kept[claim.claim_id] = claim.model_copy(update={"parent_ids": tuple(parents)})
        distinct = [e for e in ids if e in claim.characterizing_element_ids]
        targets.append(
            ProtectionTarget(
                target_id=f"plan-{claim.claim_id}",
                title=material.readable(claim.title),
                claim_category="system",
                priority="essential" if claim.independent else "optional",
                is_independent_target=claim.independent,
                depends_on_target_ids=tuple(f"plan-{p}" for p in parents),
                # The parts of the known system first, as the sentence of the claim needs them.
                element_ids=tuple(
                    to_id[e] for e in (*(i for i in ids if i not in distinct), *distinct)
                ),
                characterizing_element_ids=tuple(to_id[e] for e in distinct),
                features=tuple(features),
                alternative_group=claim.alternative_group or None,
                subject_element_id=subject,
                subject_name=None if subject else (plan.subject_name or None),
                rationale=material.readable(claim.reason) or None,
            )
        )
    if not any(t.is_independent_target for t in targets):
        return None, tuple(notes)
    used = {i for t in targets for i in t.element_ids} | {subject}
    reasons = {to_id.get(x.element_id): material.readable(x.reason) for x in plan.left_out}
    notes.extend(
        f"Hiçbir istemde yok: {material.name(e.element_id)}"
        + (f" ({reasons[e.element_id]})" if reasons.get(e.element_id) else "")
        for e in material.elements
        if e.element_id not in used
    )
    return (
        ProtectionStrategyAlternative(
            alternative_id=PLAN_ID,
            label="Önerilen istem planı",
            scope_profile="planned",
            rationale=(
                "Belgelerin tamamı okunarak kuruldu: ilk istem çalışan bütünü, bağımlı istemler "
                "ek sınırlamaları korur."
            ),
            targets=tuple(targets),
        ),
        tuple(notes),
    )


# ------------------------------------------------------------------ the wording


def claims_to_write(
    targets: Sequence[ProtectionTarget], material: ClaimMaterial
) -> list[dict[str, Any]]:
    number = {t.target_id: n for n, t in enumerate(targets, start=1)}

    def _tags(ids: Iterable[str]) -> list[str]:
        return [f"{material.name(i)} [{material.alias[i]}]" for i in ids if i in material.alias]

    out: list[dict[str, Any]] = []
    for target in targets:
        entry: dict[str, Any] = {
            "claim_id": f"C{number[target.target_id]}",
            "konu": target.title,
            "bağımsız": target.is_independent_target,
            "özellikler": [f.text for f in target.features],
        }
        if target.is_independent_target:
            distinct = target.characterizing_element_ids
            entry["temel"] = _tags(i for i in target.element_ids if i not in distinct)
            entry["ayırt_edici"] = _tags(distinct)
        else:
            entry["unsurlar"] = _tags(target.element_ids)
            entry["üst_istemler"] = [
                f"C{number[p]}" for p in target.depends_on_target_ids if p in number
            ]
        out.append(entry)
    return out


def allowed_elements(target: ProtectionTarget, by_id: Mapping[str, ProtectionTarget]) -> set[str]:
    """Elements this claim may speak of: its own and those of every chain above it."""
    chains = [allowed_elements(by_id[p], by_id) for p in target.depends_on_target_ids if p in by_id]
    above = set.intersection(*chains) if chains else set()
    return above | set(target.element_ids) | {target.subject_element_id or ""}


def wording_problems(
    text: str,
    target: ProtectionTarget,
    by_id: Mapping[str, ProtectionTarget],
    material: ClaimMaterial,
) -> list[str]:
    """What keeps a wording of the model out of the claim."""
    problems: list[str] = []
    mentioned = [material.element_id.get(m[1]) for m in _ID_RE.finditer(text)]
    if None in mentioned:
        problems.append("bilinmeyen unsur kimliği var")
    if _LEGAL_FORM_RE.search(text):
        problems.append("istem numarası veya hukuki kalıp yazılmış; bunları program ekler")
    if not re.search(r"\]\s*[.,;]?\s*$", text):
        problems.append("unsur adı ve kimliğiyle bitmiyor")
    missing = [i for i in target.element_ids if i not in mentioned]
    if missing:
        problems.append(f"anılmayan unsur: {', '.join(material.name(i) for i in missing)}")
    foreign = {i for i in mentioned if i} - allowed_elements(target, by_id)
    if foreign:
        names = ", ".join(sorted(material.name(i) for i in foreign))
        problems.append(f"üst istemlerde tanıtılmayan unsur: {names}")
    distinct = set(target.characterizing_element_ids)
    if (
        target.is_independent_target
        and distinct
        and distinct != set(target.element_ids)
        and " içeren" not in text
    ):
        problems.append("temel unsurlardan sonra “içeren,” sözü yok")
    known = set(_NUMBER_RE.findall(material.sources))
    invented = [n for n in _NUMBER_RE.findall(_ID_RE.sub("", text)) if n not in known]
    if invented:
        problems.append(f"belgelerde olmayan sayı: {', '.join(invented)}")
    loose = [w for w in _LOOSE_WORDS if w in text.lower()]
    if loose:
        problems.append(f"kapsamı belirsizleştiren söz: {', '.join(loose)}")
    return problems


def ask_until_right(
    ask: Callable[[str], Any], problems_of: Callable[[Any], list[str]]
) -> tuple[Any, list[str]]:
    """Ask, tell the model once what broke a rule, and keep the better answer."""
    answer = ask("")
    problems = problems_of(answer)
    if not problems:
        return answer, []
    listed = "\n".join(f"- {p}" for p in problems[:20])
    second = ask(
        "Önceki yanıtın:\n"
        + json.dumps(answer.model_dump(mode="json"), ensure_ascii=False)
        + f"\n\nDüzeltilmesi gerekenler:\n{listed}\n\nYanıtın tamamını düzelterek yeniden ver."
    )
    left = problems_of(second)
    return (second, left) if len(left) <= len(problems) else (answer, problems)
