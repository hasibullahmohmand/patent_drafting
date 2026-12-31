"""Protection strategy, multi-claim DAG assembly, versioning, and gated DOCX export (Package G)."""

import hashlib
import re
import xml.sax.saxutils as saxutils
import zipfile
from collections.abc import Iterable, Mapping
from typing import Any, Literal, Self

from pydantic import Field, model_validator

from packages.domain.base import DomainModel
from packages.domain.enums import RelationType
from packages.ingestion.normalization import normalize_search_key
from packages.knowledge.representation import (
    EpistemicStatus,
    QualifiedProposition,
    TechnicalKnowledgeSnapshot,
    UniversalElement,
    check_element_claim_eligibility,
    check_proposition_claim_eligibility,
)

_TR_LOWER = str.maketrans({"I": "ı", "İ": "i"})


class ClaimFeature(DomainModel):
    """One technical feature a planned claim adds, with the sentences it rests on."""

    text: str = Field(min_length=1)
    quotes: tuple[str, ...] = ()


class ProtectionTarget(DomainModel):
    """Expert-selected technical feature or relation targeted for protection."""

    target_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    claim_category: Literal["apparatus", "system", "method", "composition", "use"] = "system"
    priority: Literal["essential", "preferred", "optional", "alternative"] = "essential"
    is_independent_target: bool = False
    depends_on_target_ids: tuple[str, ...] = ()
    element_ids: tuple[str, ...] = ()
    proposition_ids: tuple[str, ...] = ()
    process_steps: tuple[str, ...] = ()
    rationale: str | None = None
    # A planned claim: what it adds, which elements set it apart, and what it competes with.
    features: tuple[ClaimFeature, ...] = ()
    characterizing_element_ids: tuple[str, ...] = ()
    alternative_group: str | None = None
    # What an independent claim protects: an approved element or a plain name.
    subject_element_id: str | None = None
    subject_name: str | None = None


class ProtectionStrategy(DomainModel):
    """Protection strategy strictly separated from technical knowledge."""

    project_key: str = Field(min_length=1)
    analysis_version: int = Field(ge=1)
    terminology_version: int = Field(default=1, ge=1)
    version_number: int = Field(default=1, ge=1)
    targets: tuple[ProtectionTarget, ...] = Field(min_length=1)
    status: Literal["draft", "approved", "stale", "superseded"] = "draft"
    approved_by: str | None = None

    def approve(self, *, expert_id: str) -> "ProtectionStrategy":
        if not expert_id.strip():
            raise ValueError("expert_id is required.")
        return ProtectionStrategy.model_validate(
            {
                **self.model_dump(mode="python"),
                "status": "approved",
                "approved_by": expert_id,
                "version_number": self.version_number + 1,
            }
        )


class ClaimModule(DomainModel):
    """Reusable modular claim expression linked to verified propositions/elements/evidence."""

    module_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    element_ids: tuple[str, ...] = ()
    proposition_ids: tuple[str, ...] = ()
    target_ids: tuple[str, ...] = ()
    evidence_source_ids: tuple[str, ...] = ()
    terminology_version: int = Field(default=1, ge=1)
    alternatives: tuple[str, ...] = ()
    process_steps: tuple[str, ...] = ()
    # Hash of the text generated from approved facts. While it is unchanged, the expert's
    # wording of this module can survive a regeneration of the claim set.
    baseline_sha256: str | None = None
    # The wording the model proposed; anything else in ``text`` was written by the expert.
    generated_text: str | None = None


_LOCATIVE_BY_LAST_DIGIT = {
    "1": "deki", "2": "deki", "3": "teki", "4": "teki", "5": "teki",
    "6": "daki", "7": "deki", "8": "deki", "9": "daki",
}  # fmt: skip
_LOCATIVE_OF_TENS = {
    "1": "daki", "2": "deki", "3": "daki", "4": "taki", "5": "deki",
    "6": "taki", "7": "teki", "8": "deki", "9": "daki",
}  # fmt: skip


def _claim_locative(number: int) -> str:
    """How Turkish says "in claim n": 1'deki, 3'teki, 6'daki, 10'daki, 40'taki."""
    text = str(number)
    if text.endswith("0"):
        return f"{text}'{_LOCATIVE_OF_TENS.get(text[-2:-1], 'deki')}"
    return f"{text}'{_LOCATIVE_BY_LAST_DIGIT[text[-1]]}"


def claim_reference(number: int, parents: Iterable[int]) -> str:
    """The words that tie a claim to its parents, the way the corporation writes them."""
    known = sorted(set(parents))
    if not known:
        raise ValueError("A dependent claim needs at least one parent claim number.")
    if len(known) > 1 and known == list(range(1, number)):
        return "yukarıdaki istemlerden herhangi birindeki gibi"
    if len(known) > 2 and known == list(range(known[0], known[-1] + 1)):
        return f"istem {known[0]} ila istem {_claim_locative(known[-1])} gibi"
    first = [f"istem {n}" for n in known[:-1]]
    last = f"istem {_claim_locative(known[-1])} gibi"
    return f"{', '.join(first)} veya {last}" if first else last


def upper_first(text: str) -> str:
    return {"i": "İ", "ı": "I"}.get(text[:1], text[:1].upper()) + text[1:]


def lower_first(text: str) -> str:
    """For a wording that no longer begins the sentence; abbreviations stay."""
    if text[1:2].isupper():
        return text
    return text[:1].translate(_TR_LOWER).lower() + text[1:]


def relation_phrase(
    proposition: QualifiedProposition,
    *,
    elements: Mapping[str, UniversalElement],
    terms: Mapping[str, str],
) -> str:
    """Name both sides, the relation and its condition; dropping one changes the scope."""

    def _label(element_id: str) -> str:
        return terms.get(element_id, elements[element_id].canonical_name)

    subject = (
        _label(proposition.subject_element_id)
        if proposition.subject_element_id in elements
        else ""
    )
    condition = f"; koşul: {proposition.condition}" if proposition.condition else ""
    if proposition.target_element_id in elements:
        other = _label(str(proposition.target_element_id))
        return f"{subject} ile {other} arasındaki bağlantı ({proposition.predicate}{condition})"
    detail = f"{proposition.predicate} {proposition.object_value}".strip()
    return f"{subject}: {detail}{condition}" if subject else f"{detail}{condition}"


def _mentions(text: str, name: str) -> bool:
    key = normalize_search_key(name)
    return bool(key) and key in (normalize_search_key(text) or "")


def _said_in_definitions(
    proposition: QualifiedProposition,
    element_ids: tuple[str, ...],
    definitions: Mapping[str, str],
    terms: Mapping[str, str],
) -> bool:
    """A connection needs no phrase of its own when one end is defined through the other."""
    ends = (proposition.subject_element_id, proposition.target_element_id or "")
    return any(
        own in element_ids
        and other in terms
        and _mentions(definitions.get(own, ""), terms[other])
        for own, other in (ends, ends[::-1])
    )


def compose_claim_text(
    *,
    claim_number: int,
    title: str,
    category: str,
    is_independent: bool,
    module_texts: tuple[str, ...],
    parent_numbers: tuple[int, ...] = (),
) -> str:
    """Single place that turns approved modules into a numbered claim sentence.

    The form is the one of the corporation's filed applications: the technical body first, then
    "ile karakterize edilen", the reference to the parent claims and the name of the invention.
    """
    body = upper_first(", ".join(t.strip().rstrip(".") for t in module_texts))
    subject = re.sub(r"^[Bb]ir\s+", "", title.strip())
    reference = "" if is_independent else f"{claim_reference(claim_number, parent_numbers)} "
    if category == "method":
        return (
            f"{claim_number}. {body} işlem adımları ile karakterize edilen {reference}"
            f"{subject} için bir yöntem."
        )
    return f"{claim_number}. {body} ile karakterize edilen {reference}bir {subject}."


class ClaimItem(DomainModel):
    """Independent or dependent claim with stable internal ID independent of claim number."""

    claim_id: str = Field(min_length=1)
    claim_number: int = Field(ge=1)
    category: Literal["apparatus", "system", "method", "composition", "use"] = "system"
    is_independent: bool = True
    depends_on_claim_ids: tuple[str, ...] = ()
    modules: tuple[ClaimModule, ...] = Field(min_length=1)
    assembled_text: str = Field(min_length=1)
    # The name that ends the claim; older drafts used the title of the project.
    subject: str | None = None

    @model_validator(mode="after")
    def validate_claim_dependency(self) -> Self:
        if self.is_independent and self.depends_on_claim_ids:
            raise ValueError("Independent claim cannot depend on other claims.")
        if not self.is_independent and not self.depends_on_claim_ids:
            raise ValueError("Dependent claim must reference at least one parent claim.")
        if self.claim_id in self.depends_on_claim_ids:
            raise ValueError("Claim cannot depend on itself.")
        return self


class ClaimDraft(DomainModel):
    """Versioned claim set enforcing DAG dependency integrity."""

    project_key: str = Field(min_length=1)
    analysis_version: int = Field(ge=1)
    strategy_version: int = Field(ge=1)
    version_number: int = Field(default=1, ge=1)
    claims: tuple[ClaimItem, ...] = Field(min_length=1)
    status: Literal["draft", "in_review", "approved", "stale", "superseded"] = "draft"
    approved_by: str | None = None

    @model_validator(mode="after")
    def validate_dag_and_numbering(self) -> Self:
        by_id: dict[str, ClaimItem] = {}
        numbers: set[int] = set()
        for claim in self.claims:
            if claim.claim_id in by_id:
                raise ValueError(f"Duplicate claim_id: {claim.claim_id}")
            if claim.claim_number in numbers:
                raise ValueError(f"Duplicate claim_number: {claim.claim_number}")
            by_id[claim.claim_id] = claim
            numbers.add(claim.claim_number)

        for claim in self.claims:
            for dep_id in claim.depends_on_claim_ids:
                if dep_id not in by_id:
                    raise ValueError(f"Claim '{claim.claim_id}' references unknown '{dep_id}'.")

        state: dict[str, int] = {}

        def _visit(cid: str) -> None:
            st = state.get(cid, 0)
            if st == 1:
                raise ValueError(f"Cyclic claim dependency detected involving '{cid}'.")
            if st == 2:
                return
            state[cid] = 1
            for dep_id in by_id[cid].depends_on_claim_ids:
                _visit(dep_id)
            state[cid] = 2

        for cid in by_id:
            _visit(cid)

        return self

    def approve(self, *, expert_id: str) -> "ClaimDraft":
        if not expert_id.strip():
            raise ValueError("expert_id is required to approve claim draft.")
        return ClaimDraft.model_validate(
            {
                **self.model_dump(mode="python"),
                "status": "approved",
                "approved_by": expert_id,
                "version_number": self.version_number + 1,
            }
        )

    def dependency_paths(self, claim_id: str) -> tuple[tuple[str, ...], ...]:
        """Return all independent-to-target dependency paths for multi-dependent verification."""
        by_id = {c.claim_id: c for c in self.claims}
        claim = by_id[claim_id]
        if claim.is_independent:
            return ((claim_id,),)
        paths: list[tuple[str, ...]] = []
        for parent_id in claim.depends_on_claim_ids:
            for parent_path in self.dependency_paths(parent_id):
                paths.append((*parent_path, claim_id))
        return tuple(paths)


def _introduced_before(
    target: ProtectionTarget, by_target: Mapping[str, ProtectionTarget]
) -> set[str]:
    """Elements that every claim above this one has already brought in."""
    chains = [
        _introduced_before(by_target[p], by_target) | set(by_target[p].element_ids)
        for p in target.depends_on_target_ids
        if p in by_target and p != target.target_id
    ]
    return set.intersection(*chains) if chains else set()


def _limited(label: str, element: UniversalElement, features: Iterable[ClaimFeature]) -> str:
    """An element of a parent claim with what this claim adds to it."""
    number = f" ({element.reference_numbers[0]})" if element.reference_numbers else ""
    said = " ve ".join(f"“{f.text.strip().rstrip('.')}”" for f in features)
    return f"{said} özelliğine sahip {label}{number}"


def _subject_of(
    targets: Iterable[ProtectionTarget],
    elements: Mapping[str, UniversalElement],
    terms: Mapping[str, str],
) -> str | None:
    """The name every claim ends in: "yağ tahliye mekanizması (1)"."""
    for target in targets:
        element = elements.get(target.subject_element_id or "")
        if element is not None:
            number = f" ({element.reference_numbers[0]})" if element.reference_numbers else ""
            return terms.get(element.element_id, element.canonical_name) + number
        if target.subject_name:
            return lower_first(target.subject_name.strip().rstrip("."))
    return None


class ModularClaimAssembler:
    """Assemble multi-independent/multi-dependent claims strictly from approved inputs."""

    def assemble(
        self,
        *,
        snapshot: TechnicalKnowledgeSnapshot,
        strategy: ProtectionStrategy,
        terminology_map: dict[str, str] | None = None,
    ) -> ClaimDraft:
        if strategy.project_key != snapshot.project_key:
            raise ValueError("Strategy belongs to a different project than the snapshot.")
        if snapshot.approved_by is None:
            raise ValueError("Cannot assemble claims from an unapproved knowledge snapshot.")
        if strategy.status != "approved" or strategy.approved_by is None:
            raise ValueError("Cannot assemble claims from an unapproved protection strategy.")
        if strategy.analysis_version != snapshot.version_number:
            raise ValueError("Strategy analysis_version does not match snapshot version.")

        terms = terminology_map or {}
        # The approved definition is the wording of the element in the claim.
        definitions = {
            i: text.strip().rstrip(".")
            for i, text in getattr(terms, "definitions", {}).items()
            if text.strip()
        }
        el_by_id = {e.element_id: e for e in snapshot.elements}
        prop_by_id = {p.proposition_id: p for p in snapshot.propositions}

        step_evidence = {
            st.text: st
            for st in snapshot.grounded_statements
            if st.kind == "process_step" and st.status == EpistemicStatus.VERIFIED
        }

        by_target = {t.target_id: t for t in strategy.targets}
        subject = _subject_of(strategy.targets, el_by_id, terms) or snapshot.title

        def _build_module(target: ProtectionTarget, mod_id: str) -> ClaimModule:
            phrases: list[str] = []
            ev_sources: list[str] = []
            if target.claim_category == "method" and not target.process_steps:
                raise ValueError(
                    f"Method target '{target.target_id}' needs verified process steps; "
                    "a component list cannot be claimed as a method."
                )
            for step in target.process_steps:
                statement = step_evidence.get(step)
                if step not in snapshot.process_steps or statement is None:
                    raise ValueError(
                        f"Target '{target.target_id}' uses a process step that is not a "
                        "verified, evidenced step of the approved analysis."
                    )
                phrases.append(step.rstrip(" ."))
                ev_sources.extend(ev.source_reference.source_id for ev in statement.evidence)
            introduced = _introduced_before(target, by_target)
            split_at = len(phrases) + sum(
                1
                for eid in target.element_ids
                if eid not in target.characterizing_element_ids
            )
            for eid in target.element_ids:
                el = el_by_id.get(eid)
                if el is None:
                    raise ValueError(
                        f"Target '{target.target_id}' references unknown element '{eid}'."
                    )
                el_errors = check_element_claim_eligibility(el)
                if el_errors:
                    raise ValueError(
                        f"Target '{target.target_id}' references ineligible element "
                        f"'{eid}': {'; '.join(el_errors)}"
                    )
                label = terms.get(eid, el.canonical_name)
                if eid in introduced and target.features:
                    phrases.append(_limited(label, el, target.features))
                elif eid in definitions:
                    wording = definitions[eid]
                    named = _mentions(wording, label)
                    phrases.append(wording if named else f"{label} ({wording})")
                else:
                    phrases.append(
                        f"{label} ({el.technical_function})" if el.technical_function else label
                    )
                ev_sources.extend(ev.source_reference.source_id for ev in el.evidence)
            for pid in target.proposition_ids:
                prop = prop_by_id.get(pid)
                if prop is None:
                    raise ValueError(
                        f"Target '{target.target_id}' references unknown proposition '{pid}'."
                    )
                prop_errors = check_proposition_claim_eligibility(prop)
                if prop_errors:
                    raise ValueError(
                        f"Target '{target.target_id}' references ineligible proposition "
                        f"'{pid}': {'; '.join(prop_errors)}"
                    )
                if not _said_in_definitions(prop, target.element_ids, definitions, terms):
                    phrases.append(relation_phrase(prop, elements=el_by_id, terms=terms))
                ev_sources.extend(ev.source_reference.source_id for ev in prop.evidence)

            if not phrases or not ev_sources:
                raise ValueError(
                    f"Protection target '{target.target_id}' has no verified technical "
                    "elements/propositions with source evidence."
                )

            phrases = [p if i == 0 else lower_first(p) for i, p in enumerate(phrases)]
            if target.is_independent_target and 0 < split_at < len(phrases):
                known, new = phrases[:split_at], phrases[split_at:]
                text = f"{', '.join(known)} içeren, {', '.join(new)}"
            else:
                text = ", ".join(phrases)
            return ClaimModule(
                module_id=mod_id,
                text=text,
                process_steps=target.process_steps,
                baseline_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                element_ids=target.element_ids,
                proposition_ids=target.proposition_ids,
                target_ids=(target.target_id,),
                evidence_source_ids=tuple(dict.fromkeys(ev_sources)),
                terminology_version=strategy.terminology_version,
            )

        # Support multiple independent claims (explicit is_independent_target or essential targets).
        explicit_ind = [t for t in strategy.targets if t.is_independent_target]
        if explicit_ind:
            ind_targets = explicit_ind
            dep_targets = [t for t in strategy.targets if not t.is_independent_target]
        else:
            ind_targets = [t for t in strategy.targets if t.priority == "essential"]
            if not ind_targets:
                ind_targets = [strategy.targets[0]]
            ind_ids = {t.target_id for t in ind_targets}
            dep_targets = [t for t in strategy.targets if t.target_id not in ind_ids]

        claims: list[ClaimItem] = []
        target_to_claim_id: dict[str, str] = {}
        claim_num = 0

        # If multiple targets have is_independent_target=True, each gets its own independent claim.
        if explicit_ind:
            for idx, target in enumerate(ind_targets, start=1):
                claim_num += 1
                cid = f"claim-ind-{idx}"
                mod = _build_module(target, f"mod-ind-{idx}")
                claims.append(
                    ClaimItem(
                        claim_id=cid,
                        claim_number=claim_num,
                        category=target.claim_category,
                        is_independent=True,
                        modules=(mod,),
                        subject=subject,
                        assembled_text=compose_claim_text(
                            claim_number=claim_num,
                            title=subject,
                            category=target.claim_category,
                            is_independent=True,
                            module_texts=(mod.text,),
                        ),
                    )
                )
                target_to_claim_id[target.target_id] = cid
        else:
            claim_num += 1
            cid = "claim-ind-1"
            ind_modules = tuple(
                _build_module(t, f"mod-ind-{idx}")
                for idx, t in enumerate(ind_targets, start=1)
            )
            claims.append(
                ClaimItem(
                    claim_id=cid,
                    claim_number=claim_num,
                    category=ind_targets[0].claim_category,
                    is_independent=True,
                    modules=ind_modules,
                    subject=subject,
                    assembled_text=compose_claim_text(
                        claim_number=claim_num,
                        title=subject,
                        category=ind_targets[0].claim_category,
                        is_independent=True,
                        module_texts=tuple(m.text for m in ind_modules),
                    ),
                )
            )
            for t in ind_targets:
                target_to_claim_id[t.target_id] = cid

        default_parent_id = claims[0].claim_id
        for target in dep_targets:
            claim_num += 1
            cid = f"claim-dep-{claim_num}"
            mod = _build_module(target, f"mod-dep-{claim_num}")
            if target.depends_on_target_ids:
                unknown = [t for t in target.depends_on_target_ids if t not in target_to_claim_id]
                if unknown:
                    raise ValueError(
                        f"Dependent target '{target.target_id}' references unknown or later "
                        f"parents: {unknown}."
                    )
                parent_ids = tuple(
                    dict.fromkeys(
                        target_to_claim_id[tid]
                        for tid in target.depends_on_target_ids
                    )
                )
            else:
                parent_ids = (default_parent_id,)

            parent_nums = tuple(c.claim_number for c in claims if c.claim_id in parent_ids)
            claims.append(
                ClaimItem(
                    claim_id=cid,
                    claim_number=claim_num,
                    category=target.claim_category,
                    is_independent=False,
                    depends_on_claim_ids=parent_ids,
                    modules=(mod,),
                    subject=subject,
                    assembled_text=compose_claim_text(
                        claim_number=claim_num,
                        title=subject,
                        category=target.claim_category,
                        is_independent=False,
                        module_texts=(mod.text,),
                        parent_numbers=parent_nums,
                    ),
                )
            )
            target_to_claim_id[target.target_id] = cid

        return ClaimDraft(
            project_key=snapshot.project_key,
            analysis_version=snapshot.version_number,
            strategy_version=strategy.version_number,
            version_number=1,
            claims=tuple(claims),
            status="draft",
        )


def replace_module_text(
    draft: ClaimDraft,
    *,
    claim_id: str,
    module_id: str,
    new_text: str,
    title: str,
    generated: bool = False,
) -> ClaimDraft:
    """Return the draft with one module reworded and its claim sentence rebuilt.

    ``generated`` marks a wording of the model; every other change is the expert's.
    """
    numbers = {c.claim_id: c.claim_number for c in draft.claims}
    found = False
    claims: list[ClaimItem] = []
    for claim in draft.claims:
        if claim.claim_id != claim_id:
            claims.append(claim)
            continue
        modules = []
        for module in claim.modules:
            if module.module_id == module_id:
                found = True
                text = new_text.strip()
                changes = {"generated_text": text, "alternatives": (module.text,)}
                module = module.model_copy(
                    update={"text": text, **(changes if generated else {})}
                )
            modules.append(module)
        claims.append(
            ClaimItem.model_validate(
                {
                    **claim.model_dump(mode="python"),
                    "modules": tuple(modules),
                    "assembled_text": compose_claim_text(
                        claim_number=claim.claim_number,
                        title=claim.subject or title,
                        category=claim.category,
                        is_independent=claim.is_independent,
                        module_texts=tuple(m.text for m in modules),
                        parent_numbers=tuple(numbers[p] for p in claim.depends_on_claim_ids),
                    ),
                }
            )
        )
    if not found:
        raise KeyError(f"Module '{module_id}' not found in claim '{claim_id}'.")
    return ClaimDraft.model_validate(
        {
            **draft.model_dump(mode="python"),
            "claims": tuple(claims),
            "status": "in_review",
            "approved_by": None,
        }
    )


def preserve_expert_wording(
    generated: ClaimDraft, previous: ClaimDraft | None, *, title: str
) -> tuple[ClaimDraft, tuple[str, ...]]:
    """Carry reworded modules whose underlying facts did not change.

    Modules are matched by protection target and generated baseline, never by claim number.
    """
    if previous is None:
        return generated, ()
    reworded = {
        (m.target_ids, m.baseline_sha256): m
        for c in previous.claims
        for m in c.modules
        if m.baseline_sha256
        and m.text != m.generated_text
        and hashlib.sha256(m.text.encode("utf-8")).hexdigest() != m.baseline_sha256
    }
    kept: list[str] = []
    draft = generated
    for claim in generated.claims:
        for module in claim.modules:
            old = reworded.get((module.target_ids, module.baseline_sha256))
            if old is None:
                continue
            draft = replace_module_text(
                draft,
                claim_id=claim.claim_id,
                module_id=module.module_id,
                new_text=old.text,
                title=title,
            )
            kept.append(module.module_id)
    return draft, tuple(kept)


class ProtectionStrategyAlternative(DomainModel):
    """Advisory protection strategy option for expert comparison and selection."""

    alternative_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    scope_profile: Literal["broad", "balanced", "multi_category", "planned"] = "balanced"
    rationale: str = Field(min_length=1)
    targets: tuple[ProtectionTarget, ...] = Field(min_length=1)


_ORDINAL_FEATURE_RE = re.compile(r"((?:\d{1,4}\.\s*(?:,|ve|ile)?\s*)+)\s*(?:unsur|özellik)")


def report_mentions_element(text: str, element: UniversalElement) -> bool:
    """True when a report sentence names the element or cites its reference numeral."""
    low = text.translate(_TR_LOWER).lower()
    cited = set(re.findall(r"\((\d{1,4}[a-z]?)\)", low))
    for match in _ORDINAL_FEATURE_RE.finditer(low):
        cited.update(re.findall(r"\d{1,4}", match.group(1)))
    if element.reference_numbers and cited & set(element.reference_numbers):
        return True
    for name in (element.canonical_name, *element.aliases):
        words = name.translate(_TR_LOWER).lower().split()
        if not words:
            continue
        # Turkish case endings attach to the last word: "sensör" also matches "sensörü".
        pattern = r"\b" + r"\s+".join(re.escape(w) for w in words) + r"\w{0,5}\b"
        for match in re.finditer(pattern, low):
            tail = re.match(r"\s*\((\d{1,4}[a-z]?)\)", low[match.end() :])
            if tail and element.reference_numbers and tail.group(1) not in (
                element.reference_numbers
            ):
                continue  # Same word, but the report points at a different numeral.
            return True
    return False


def _wholes_before_parts(elements: list[UniversalElement]) -> list[UniversalElement]:
    """Keep the ranking, but place an element right before its first part when needed."""
    by_id = {e.element_id: e for e in elements}
    ordered: dict[str, UniversalElement] = {}

    def _place(element: UniversalElement) -> None:
        parent = by_id.get(element.parent_element_id or "")
        if parent is not None and parent.element_id not in ordered:
            _place(parent)
        ordered.setdefault(element.element_id, element)

    for element in elements:
        _place(element)
    return list(ordered.values())


def generate_strategy_alternatives(
    snapshot: TechnicalKnowledgeSnapshot,
    *,
    prior_art_targets: tuple[ProtectionTarget, ...] = (),
    research_report_conclusions: dict[str, Any] | None = None,
) -> tuple[ProtectionStrategyAlternative, ...]:
    """Propose protection strategy alternatives driven by Research Report & feature combinations.

    - Prioritizes elements explicitly designated in the expert's Research Report
      (independent_claim_features, protected_features, distinguishing_features) and
      functional/causal chains — NOT merely structural hub connection degree.
    - Proposes a method independent claim ONLY when ``snapshot.process_steps`` is non-empty.
    """
    eligible = [e for e in snapshot.elements if not check_element_claim_eligibility(e)]
    if not eligible:
        return ()

    eligible_by_id = {e.element_id: e for e in eligible}
    verified_props = [
        p for p in snapshot.propositions if not check_proposition_claim_eligibility(p)
    ]

    # Rank elements by connectivity in verified relations & presence in prior-art targets
    prior_el_ids = {eid for t in prior_art_targets for eid in t.element_ids}
    rel_degree: dict[str, int] = {e.element_id: 0 for e in eligible}
    for p in verified_props:
        if p.subject_element_id in rel_degree:
            rel_degree[p.subject_element_id] += 1
        if p.target_element_id and p.target_element_id in rel_degree:
            rel_degree[p.target_element_id] += 1

    # Prioritize Research Report protection signals FIRST, then prior-art distinguishing
    # signals & functional chains, using structural degree ONLY as tie-breaker!
    rr = research_report_conclusions or {}
    rr_ind_texts = tuple(
        str(x)
        for x in (
            *(rr.get("independent_claim_features") or ()),
            *(rr.get("protected_features") or ()),
            *(rr.get("distinguishing_features") or ()),
        )
    )
    rr_dep_texts = tuple(str(x) for x in (rr.get("dependent_claim_features") or ()))
    rr_ind_el_ids: set[str] = set()
    rr_dep_el_ids: set[str] = set()
    for el in eligible:
        # A feature reserved for a dependent claim must not be pulled into the main claim
        # just because the defended combination is described in the same report.
        if any(report_mentions_element(t, el) for t in rr_dep_texts):
            rr_dep_el_ids.add(el.element_id)
        if any(report_mentions_element(t, el) for t in rr_ind_texts):
            rr_ind_el_ids.add(el.element_id)
    rr_ind_el_ids -= rr_dep_el_ids if rr_ind_el_ids - rr_dep_el_ids else set()

    func_degree: dict[str, int] = {e.element_id: 0 for e in eligible}
    for p in verified_props:
        if p.relation_type == RelationType.FUNCTIONAL:
            if p.subject_element_id in func_degree:
                func_degree[p.subject_element_id] += 1
            if p.target_element_id and p.target_element_id in func_degree:
                func_degree[p.target_element_id] += 1

    ranked = sorted(
        eligible,
        key=lambda e: (
            -(1 if e.element_id in rr_ind_el_ids else 0),
            -(1 if e.element_id in prior_el_ids else 0),
            -func_degree[e.element_id],
            (1 if e.element_id in rr_dep_el_ids else 0),
            -rel_degree[e.element_id],
            e.element_id,
        ),
    )
    primary = ranked[0]
    ind_combo_els = (
        tuple(e for e in ranked if e.element_id in rr_ind_el_ids)
        if rr_ind_el_ids
        else (primary,)
    )
    ind_combo_ids = tuple(e.element_id for e in ind_combo_els)
    secondary = _wholes_before_parts(
        [e for e in ranked if e.element_id not in set(ind_combo_ids)]
    )
    position = {e.element_id: i for i, e in enumerate(secondary, start=1)}

    def _parent_target(element: UniversalElement, prefix: str, main: str) -> tuple[str, ...]:
        """A part refines the claim of the element it belongs to, otherwise the main claim."""
        parent = position.get(element.parent_element_id or "")
        return (f"{prefix}{parent}" if parent else main,)

    core_prop_ids = tuple(
        p.proposition_id
        for p in verified_props
        if p.subject_element_id in set(ind_combo_ids)
        or (p.target_element_id is not None and p.target_element_id in set(ind_combo_ids))
    )

    broad_targets = (
        ProtectionTarget(
            target_id="alt-broad-1",
            title=(
                f"Geniş koruma (Araştırma Raporu çekirdeği): "
                f"{' + '.join(e.canonical_name for e in ind_combo_els)}"
                if rr_ind_el_ids
                else f"Geniş koruma: {primary.canonical_name}"
            ),
            claim_category="system",
            priority="essential",
            is_independent_target=True,
            element_ids=ind_combo_ids,
            proposition_ids=core_prop_ids if rr_ind_el_ids else (),
            rationale=(
                "Uzmanın Araştırma Raporunda belirttiği ayırt edici/korunacak teknik özellik "
                "kombinasyonuna dayalı bağımsız istem."
                if rr_ind_el_ids
                else "Doğrulanmış teknik problem, işlevsel zincir ve ayırt edici ağırlığa "
                "sahip çekirdek unsur."
            ),
        ),
        *(
            ProtectionTarget(
                target_id=f"alt-broad-dep-{i}",
                title=f"Tercihli detay: {el.canonical_name}",
                claim_category="system",
                priority="optional",
                depends_on_target_ids=_parent_target(el, "alt-broad-dep-", "alt-broad-1"),
                element_ids=(el.element_id,),
                rationale="Bağımlı istemlerde ek koruma katmanı.",
            )
            for i, el in enumerate(secondary, start=1)
        ),
    )

    valid_pa_targets = tuple(
        t
        for t in prior_art_targets
        if any(eid in eligible_by_id for eid in t.element_ids)
    )
    balanced_targets = (
        valid_pa_targets
        if valid_pa_targets
        else (
            ProtectionTarget(
                target_id="alt-bal-1",
                title=f"İlişkisel çekirdek: {primary.canonical_name}",
                claim_category="system",
                priority="essential",
                element_ids=tuple(e.element_id for e in ranked[:2]),
                proposition_ids=core_prop_ids,
                rationale="Doğrulanmış teknik ilişkilerle bağlı çekirdek çözüm.",
            ),
            *(
                ProtectionTarget(
                    target_id=f"alt-bal-dep-{i}",
                    title=f"İkincil unsur: {el.canonical_name}",
                    claim_category="system",
                    priority="optional",
                    element_ids=(el.element_id,),
                )
                for i, el in enumerate(ranked[2:], start=1)
            ),
        )
    )

    alternatives: list[ProtectionStrategyAlternative] = [
        ProtectionStrategyAlternative(
            alternative_id="broad_system",
            label="Geniş Sistem Koruması (Çekirdek Bağımsız + Bağımlılar)",
            scope_profile="broad",
            rationale="En az kısıtlayıcı bağımsız istem ve kademeli bağımlı istemler.",
            targets=broad_targets,
        ),
        ProtectionStrategyAlternative(
            alternative_id="balanced_distinguishing",
            label="Dengeli / Ayırt Edici Koruma",
            scope_profile="balanced",
            rationale=(
                "Doğrulanmış teknik ilişkiler ve onaylı önceki teknik farklarıyla "
                "dengeli kapsam."
            ),
            targets=balanced_targets,
        ),
    ]

    # A method claim needs process steps that carry their own verified evidence.
    verified_steps = {
        st.text
        for st in snapshot.grounded_statements
        if st.kind == "process_step" and st.status == EpistemicStatus.VERIFIED
    }
    method_steps = tuple(step for step in snapshot.process_steps if step in verified_steps)
    if method_steps:
        multi_cat_targets = (
            ProtectionTarget(
                target_id="alt-mc-sys",
                title=f"Sistem istemi: {' + '.join(e.canonical_name for e in ind_combo_els)}",
                claim_category="system",
                priority="essential",
                is_independent_target=True,
                element_ids=ind_combo_ids,
                rationale="Ürün/sistem kategorisinde bağımsız istem.",
            ),
            ProtectionTarget(
                target_id="alt-mc-method",
                title=f"Yöntem istemi: {snapshot.title} çalışma yöntemi",
                claim_category="method",
                priority="essential",
                is_independent_target=True,
                process_steps=method_steps,
                rationale="Doğrulanmış süreç adımlarına dayalı paralel yöntem koruması.",
            ),
            *(
                ProtectionTarget(
                    target_id=f"alt-mc-dep-{i}",
                    title=f"Sistem detayı: {el.canonical_name}",
                    claim_category="system",
                    priority="optional",
                    depends_on_target_ids=_parent_target(el, "alt-mc-dep-", "alt-mc-sys"),
                    element_ids=(el.element_id,),
                )
                for i, el in enumerate(secondary, start=1)
            ),
        )
        alternatives.append(
            ProtectionStrategyAlternative(
                alternative_id="system_and_method",
                label="Çift Kategori (Bağımsız Sistem + Bağımsız Yöntem)",
                scope_profile="multi_category",
                rationale="Doğrulanmış süreç adımlarına dayalı paralel sistem + yöntem koruması.",
                targets=multi_cat_targets,
            )
        )
    else:
        detailed_targets = (
            ProtectionTarget(
                target_id="alt-det-1",
                title=f"Ayrıntılı aparat/sistem: {primary.canonical_name}",
                claim_category="apparatus",
                priority="essential",
                is_independent_target=True,
                element_ids=tuple(e.element_id for e in ranked),
                proposition_ids=core_prop_ids,
                rationale=(
                    "Süreç adımı doğrulanmadığı için yöntem istemi önerilmedi; "
                    "tüm doğrulanmış unsurları kapsayan dar aparat koruması."
                ),
            ),
        )
        alternatives.append(
            ProtectionStrategyAlternative(
                alternative_id="narrow_apparatus",
                label="Dar Aparat Koruması (Yöntem Adımı Yok)",
                scope_profile="multi_category",
                rationale="Süreç adımı bulunmadığından aparat/sistem odaklı dar koruma.",
                targets=detailed_targets,
            )
        )

    return tuple(alternatives)


def export_claim_draft_docx(
    draft: ClaimDraft,
    output_path,
    *,
    allow_unapproved_preview: bool = False,
) -> None:
    """Export an approved claim draft to DOCX (or watermarked preview if explicitly requested)."""
    is_approved = draft.status == "approved" and draft.approved_by is not None
    if not is_approved and not allow_unapproved_preview:
        raise ValueError(
            "Final DOCX export requires an expert-approved claim draft. "
            "Pass allow_unapproved_preview=True for a watermarked draft preview."
        )

    header_line = (
        f"Patent İstem Taslağı (ONAYLI) — Proje: {draft.project_key} (v{draft.version_number})"
        if is_approved
        else (
            f"ONAYSIZ TASLAK ÖNİZLEME — NİHAİ ÇIKTI DEĞİLDİR — "
            f"Proje: {draft.project_key} (v{draft.version_number})"
        )
    )
    paragraphs = [
        header_line,
        f"Durum: {draft.status} | Onaylayan: {draft.approved_by or 'Uzman onayı bekleniyor'}",
        "",
        *[claim.assembled_text for claim in draft.claims],
    ]
    body_xml = "".join(
        f"<w:p><w:r><w:t xml:space=\"preserve\">{saxutils.escape(line)}</w:t></w:r></w:p>"
        for line in paragraphs
    )
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body_xml}</w:body></w:document>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", document_xml)
