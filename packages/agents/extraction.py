"""Bounded technical element & relation extraction agents (Package D / DEV-024–025)."""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from pydantic import Field

from packages.agents.contracts import (
    AgentExecutionEnvelope,
    AgentRoleConfig,
    locality_to_execution_source,
)
from packages.documents.parsing import SourceSpan, VisualDrawingAnalysis
from packages.documents.reading import NumberedText
from packages.domain.base import DomainModel
from packages.domain.enums import EvidenceType, RelationType
from packages.domain.sources import Evidence, SourceReference
from packages.governance.security import (
    DataClassification,
)
from packages.knowledge.representation import (
    DEFAULT_CONTROLLED_VOCABULARY,
    ControlledVocabulary,
    EpistemicStatus,
    GroundedTechnicalStatement,
    KnowledgeBasis,
    QualifiedProposition,
    TechnicalQuantity,
    TypedProperty,
    UniversalElement,
    clean_hierarchy,
)
from packages.models.llm_gateway import ImageAttachment, LLMGateway, LLMRequest
from packages.prompts import load_prompt


class ExtractedTypedProperty(DomainModel):
    name: str = Field(min_length=1)
    property_type: Literal[
        "structural",
        "geometric",
        "material",
        "dimension",
        "functional",
        "electrical",
        "thermal",
        "control",
        "other",
    ] = "other"
    value: str = Field(min_length=1)
    numeric_value: float | None = None
    unit: str | None = None
    condition: str | None = None


class ExtractedElementCandidate(DomainModel):
    element_id: str = Field(min_length=1)
    canonical_name: str = Field(min_length=1)
    category: str = "general_component"
    reference_number: str | None = None
    aliases: tuple[str, ...] = ()
    alternatives: tuple[str, ...] = ()
    technical_function: str | None = None
    explicit_properties: tuple[str, ...] = ()
    typed_properties: tuple[ExtractedTypedProperty, ...] = ()
    parent_element_id: str | None = None
    # Text evidence: the cited paragraphs and the words copied from them.
    span_ids: tuple[str, ...] = ()
    quotes: tuple[str, ...] = ()
    # Drawing evidence for a part that the text does not mention.
    figure_file: str | None = None
    visual_observation: str | None = None


class ExtractedRelationCandidate(DomainModel):
    proposition_id: str = Field(min_length=1)
    subject_element_id: str = Field(min_length=1)
    predicate: str = Field(min_length=1)
    object_value: str = Field(min_length=1)
    target_element_id: str | None = None
    relation_type: RelationType = RelationType.FUNCTIONAL
    condition: str | None = None
    alternative_embodiment: str | None = None
    span_ids: tuple[str, ...] = ()
    quotes: tuple[str, ...] = ()
    figure_file: str | None = None
    visual_observation: str | None = None


class ExtractedStatementCandidate(DomainModel):
    text: str = Field(min_length=1)
    span_ids: tuple[str, ...] = ()


class ExcludedCandidate(DomainModel):
    name: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class ExtractionOutput(DomainModel):
    technical_problem: str | None = None
    technical_problem_span_ids: tuple[str, ...] = ()
    technical_effect: str | None = None
    technical_effect_span_ids: tuple[str, ...] = ()
    operating_principle: str | None = None
    operating_principle_span_ids: tuple[str, ...] = ()
    process_steps: tuple[str, ...] = ()
    process_step_items: tuple[ExtractedStatementCandidate, ...] = ()
    alternatives: tuple[str, ...] = ()
    alternative_items: tuple[ExtractedStatementCandidate, ...] = ()
    elements: tuple[ExtractedElementCandidate, ...] = ()
    relations: tuple[ExtractedRelationCandidate, ...] = ()
    excluded_candidates: tuple[ExcludedCandidate, ...] = ()
    extraction_notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FigureInput:
    """A drawing that the extraction model sees next to the text."""

    attachment: ImageAttachment
    file_name: str
    source_id: str
    source_version: int
    figure_number: str

    def to_evidence(self, observation: str) -> Evidence:
        return Evidence(
            evidence_type=EvidenceType.VISUAL_OBSERVATION,
            source_reference=SourceReference(
                source_id=self.source_id,
                figure_number=self.figure_number,
                original_location=(
                    f"v{self.source_version}|fig:{self.figure_number}"
                    f"|sha256:{self.attachment.sha256[:16]}"
                ),
            ),
            excerpt=f"Şekil {self.figure_number}: {observation}",
        )


@dataclass(frozen=True, slots=True)
class EvidenceCheck:
    """What the program found when it looked the model's quotes up in the documents."""

    kind: Literal["element", "relation"]
    name: str
    outcome: Literal["verified", "relocated", "no_quote", "figure_only", "rejected"]
    note: str = ""


_QUOTE_MARKS = str.maketrans({c: '"' for c in "“”„«»‘’'`"} | {"–": "-", "—": "-", "\u00ad": None})


def normalize_for_quotes(text: str) -> str:
    """Text without the differences that copying introduces: case, spacing, quote marks."""
    folded = unicodedata.normalize("NFC", text).replace("İ", "i").replace("I", "ı").lower()
    return re.sub(r"\s+", " ", folded.translate(_QUOTE_MARKS)).strip(' .…"')


def locate_quotes(
    quotes: tuple[str, ...], cited: tuple[str, ...], spans: tuple[SourceSpan, ...]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the paragraphs that really contain the quotes, and the quotes found nowhere.

    The cited paragraphs are tried first. A true quote with a wrong paragraph id is moved to the
    paragraph that contains it.
    """
    texts = {s.span_id: normalize_for_quotes(s.text) for s in spans}
    order = [*(i for i in cited if i in texts), *(i for i in texts if i not in cited)]
    found: dict[str, None] = {}
    missing: list[str] = []
    for quote in quotes:
        wanted = normalize_for_quotes(quote)
        home = next((i for i in order if len(wanted) >= 3 and wanted in texts[i]), None)
        if home is None:
            missing.append(quote)
        else:
            found[home] = None
    return tuple(found), tuple(missing)


@dataclass(frozen=True, slots=True)
class StructuredExtractionResult:
    """Complete structured extraction output preserving all technical knowledge fields."""

    elements: tuple[UniversalElement, ...]
    propositions: tuple[QualifiedProposition, ...]
    technical_problem: str | None
    technical_effect: str | None
    operating_principle: str | None
    process_steps: tuple[str, ...]
    alternatives: tuple[str, ...]
    grounded_statements: tuple[GroundedTechnicalStatement, ...] = ()
    unresolved_statements: tuple[tuple[str, str], ...] = ()
    evidence_checks: tuple[EvidenceCheck, ...] = ()
    excluded_candidates: tuple[tuple[str, str], ...] = ()
    notes: tuple[str, ...] = ()


def _labels_compatible(name_a: str, name_b: str, aliases_a: tuple[str, ...] = ()) -> bool:
    """Return True when two element labels plausibly refer to the same technical component."""
    a = name_a.strip().lower()
    b = name_b.strip().lower()
    if not a or not b:
        return True
    if a == b or a in b or b in a:
        return True
    for al in aliases_a:
        al_l = al.strip().lower()
        if al_l and (al_l == b or al_l in b or b in al_l):
            return True
    toks_a = {t for t in a.split() if len(t) > 2}
    toks_b = {t for t in b.split() if len(t) > 2}
    return bool(toks_a & toks_b)


_DRAWN_LINKS = (
    ("içinde", "içinde yer alır"),
    ("içerisinde", "içinde yer alır"),
    ("arasında", "arasında yer alır"),
    ("üzerinde", "üzerinde yer alır"),
    ("bağl", "bağlıdır"),
)


def _drawn_predicate(description: str) -> str:
    """The verb of a drawn relation. Claims repeat it, so a sentence about the picture is cut."""
    text = " ".join(description.split()).rstrip(".")
    if len(text.split()) <= 4 and not re.search(r"\d", text):
        return text
    lowered = text.lower()
    return next((verb for word, verb in _DRAWN_LINKS if word in lowered), "ile ilişkilidir")


def _numbered_only_in_drawings(
    elements: tuple[UniversalElement, ...], visual_analyses: tuple[VisualDrawingAnalysis, ...]
) -> list[tuple[str, str]]:
    """Numerals that a drawing shows and no element carries; the expert should know about them."""
    known = {number for e in elements for number in e.reference_numbers}
    found: dict[str, tuple[str, str]] = {}
    for drawing in visual_analyses:
        for seen in drawing.observations:
            number = (seen.reference_number or "").strip()
            if number and number not in known:
                found.setdefault(
                    number,
                    (
                        f"{seen.label} ({number})",
                        f"Yalnızca Şekil {drawing.figure_number} üzerinde numarası var, "
                        "metinde geçmiyor.",
                    ),
                )
    return list(found.values())


def integrate_visual_analyses_into_knowledge(
    *,
    elements: tuple[UniversalElement, ...],
    propositions: tuple[QualifiedProposition, ...],
    visual_analyses: tuple[VisualDrawingAnalysis, ...],
    only_known: bool = False,
) -> tuple[tuple[UniversalElement, ...], tuple[QualifiedProposition, ...]]:
    """Merge VisualDrawingAnalysis observations & visual-only relations as unverified candidates.

    With ``only_known`` the drawings confirm existing elements and links but add none. The
    extraction then saw the drawings itself and already chose the parts that matter; a second
    reading would turn every visible detail into an element.

    Preserves full VISUAL_OBSERVATION provenance (source_id, source_version, figure_number,
    source_sha256), never promotes visual-only observations to VERIFIED automatically, and
    avoids blindly merging unrelated figures that merely share a reference numeral.
    """
    if not visual_analyses:
        return elements, propositions

    el_by_id: dict[str, UniversalElement] = {e.element_id: e for e in elements}
    id_by_ref: dict[str, str] = {}
    id_by_name: dict[str, str] = {}
    for e in elements:
        id_by_name[e.canonical_name.strip().lower()] = e.element_id
        for r in e.reference_numbers:
            id_by_ref[r.strip()] = e.element_id

    merged_props: dict[str, QualifiedProposition] = {p.proposition_id: p for p in propositions}
    vis_prop_idx = 0

    for va in visual_analyses:
        base_loc = f"v{va.source_version}|fig:{va.figure_number}|sha256:{va.source_sha256[:16]}"
        fig_id_by_ref: dict[str, str] = {}
        fig_id_by_name: dict[str, str] = {}
        for obs_idx, obs in enumerate(va.observations, start=1):
            vis_ev = Evidence(
                evidence_type=EvidenceType.VISUAL_OBSERVATION,
                source_reference=SourceReference(
                    source_id=va.source_id,
                    figure_number=va.figure_number,
                    original_location=base_loc,
                ),
                excerpt=(
                    f"Şekil {va.figure_number}: {obs.label}"
                    + (f" ({obs.reference_number})" if obs.reference_number else "")
                ),
            )
            matched_id: str | None = None
            ref_key = obs.reference_number.strip() if obs.reference_number else ""
            name_key = obs.label.strip().lower()
            if ref_key and ref_key in id_by_ref:
                cand_el = el_by_id[id_by_ref[ref_key]]
                # Only merge across figures/text when labels are compatible; otherwise preserve
                # both elements so reconciliation flags the cross-figure reference-numeral conflict!
                if _labels_compatible(cand_el.canonical_name, obs.label, cand_el.aliases):
                    matched_id = cand_el.element_id
            elif name_key in id_by_name:
                cand_el = el_by_id[id_by_name[name_key]]
                if (
                    not ref_key
                    or not cand_el.reference_numbers
                    or ref_key in cand_el.reference_numbers
                ):
                    matched_id = cand_el.element_id

            if matched_id is not None:
                ex = el_by_id[matched_id]
                el_by_id[matched_id] = ex.model_copy(update={"evidence": (*ex.evidence, vis_ev)})
                target_id = matched_id
            elif only_known:
                continue
            else:
                new_id = f"el-vis-fig{va.figure_number}-{ref_key or obs_idx}"
                if new_id in el_by_id:
                    new_id = f"{new_id}-{obs_idx}"
                new_el = UniversalElement(
                    element_id=new_id,
                    canonical_name=obs.label.strip(),
                    category="general_component",
                    reference_numbers=((ref_key,) if ref_key else ()),
                    basis=KnowledgeBasis.CASE_SPECIFIC,
                    status=EpistemicStatus.EXTRACTED_UNVERIFIED,
                    evidence=(vis_ev,),
                )
                el_by_id[new_id] = new_el
                id_by_name.setdefault(new_el.canonical_name.lower(), new_id)
                if ref_key:
                    id_by_ref.setdefault(ref_key, new_id)
                target_id = new_id
            fig_id_by_name[name_key] = target_id
            if ref_key:
                fig_id_by_ref[ref_key] = target_id

        for rel in va.relations:
            subj_id = (
                fig_id_by_ref.get(rel.subject_label.strip())
                or fig_id_by_name.get(rel.subject_label.strip().lower())
                or id_by_ref.get(rel.subject_label.strip())
                or id_by_name.get(rel.subject_label.strip().lower())
            )
            tgt_id = (
                fig_id_by_ref.get(rel.target_label.strip())
                or fig_id_by_name.get(rel.target_label.strip().lower())
                or id_by_ref.get(rel.target_label.strip())
                or id_by_name.get(rel.target_label.strip().lower())
            )
            if subj_id is None or (only_known and tgt_id is None):
                continue
            rel_ev = Evidence(
                evidence_type=EvidenceType.VISUAL_OBSERVATION,
                source_reference=SourceReference(
                    source_id=va.source_id,
                    figure_number=va.figure_number,
                    original_location=base_loc,
                ),
                excerpt=(
                    f"Şekil {va.figure_number} görsel ilişki: "
                    f"{rel.subject_label} {rel.relation_type} {rel.target_label}"
                    + (f" ({rel.description})" if rel.description else "")
                ),
            )
            predicate = _drawn_predicate(rel.description)
            inside_its_whole = (
                tgt_id is not None
                and el_by_id[subj_id].parent_element_id == tgt_id
                and predicate == "içinde yer alır"
            )
            if inside_its_whole:
                continue  # The hierarchy already says it.
            known = next(
                (
                    p
                    for p in merged_props.values()
                    if p.subject_element_id == subj_id
                    and p.target_element_id == tgt_id
                    and tgt_id is not None
                    and p.predicate.lower() == predicate.lower()
                ),
                None,
            )
            if known is not None:
                merged_props[known.proposition_id] = known.model_copy(
                    update={"evidence": (*known.evidence, rel_ev)}
                )
                continue
            if only_known:
                # A caption reader once put the bucket "on the housing" that it only overlaps.
                # The extraction saw the drawing and the text together, so its links count.
                continue
            vis_prop_idx += 1
            prop_id = f"prop-vis-fig{va.figure_number}-{vis_prop_idx}"
            rel_type = (
                RelationType(rel.relation_type)
                if rel.relation_type in {rt.value for rt in RelationType}
                else RelationType.STRUCTURAL
            )
            merged_props[prop_id] = QualifiedProposition(
                proposition_id=prop_id,
                subject_element_id=subj_id,
                predicate=predicate,
                object_value=rel.target_label.strip(),
                target_element_id=tgt_id,
                relation_type=rel_type,
                basis=KnowledgeBasis.CASE_SPECIFIC,
                status=EpistemicStatus.EXTRACTED_UNVERIFIED,
                evidence=(rel_ev,),
            )

    return tuple(el_by_id.values()), tuple(merged_props.values())


class TechnicalExtractionAgent:
    """Extract unverified candidates with strict span validation and controlled vocabulary."""

    AGENT_ID = "technical_extraction_agent"
    AGENT_VERSION = "2.0"

    def __init__(
        self,
        gateway: LLMGateway,
        provider_key: str,
        *,
        vocabulary: ControlledVocabulary | None = None,
        role_config: AgentRoleConfig | None = None,
        # A report is read whole: a part named on page one is explained on page five. Only a
        # text that no current model could take at once is divided.
        max_chars_per_segment: int = 120_000,
    ) -> None:
        self._gateway = gateway
        self._provider_key = provider_key
        self._vocabulary = vocabulary or DEFAULT_CONTROLLED_VOCABULARY
        self._prompt = load_prompt("technical_extraction")
        self._role_config = role_config or AgentRoleConfig(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_id="technical_extraction",
            prompt_version=self._prompt.label,
            provider_key=provider_key,
            max_output_tokens=16_000,
        )
        self._max_chars_per_segment = max_chars_per_segment

    @property
    def prompt_label(self) -> str:
        return self._prompt.label

    @property
    def sees_figures(self) -> bool:
        """Whether the configured text model can also read drawings."""
        return self._gateway.supports_vision(self._provider_key)

    @property
    def vocabulary(self) -> ControlledVocabulary:
        return self._vocabulary

    def extract_full(
        self,
        *,
        project_key: str,
        actor_id: str,
        classification: DataClassification,
        spans: tuple[SourceSpan, ...],
        figures: tuple[FigureInput, ...] = (),
        guidance: str = "",
    ) -> StructuredExtractionResult:
        if not spans:
            return StructuredExtractionResult(
                elements=(),
                propositions=(),
                technical_problem=None,
                technical_effect=None,
                operating_principle=None,
                process_steps=(),
                alternatives=(),
            )

        span_by_id = {span.span_id: span for span in spans}
        document = NumberedText(spans)

        categories = ", ".join(c.category_name for c in self._vocabulary.categories)
        notes = [f"Kullanılabilecek category değerleri: {categories}"]
        if figures:
            names = "; ".join(f"Şekil {f.figure_number}: {f.file_name}" for f in figures)
            notes.append(f"Ekli çizimler, sırasıyla: {names}")
        if guidance:
            notes.append(guidance)
        request = LLMRequest(
            prompt_version=self._prompt.label,
            system_prompt=self._prompt.text,
            user_prompt="\n\n".join([document.text, *notes]),
            output_schema_name="ExtractionOutput",
            images=tuple(f.attachment for f in figures),
            max_output_tokens=self._role_config.max_output_tokens,
        )

        output, _ = self._gateway.invoke_structured(
            provider_key=self._provider_key,
            request=request,
            response_model=ExtractionOutput,
            actor_id=actor_id,
            project_key=project_key,
            classification=classification,
        )

        elements: list[UniversalElement] = []
        checks: list[EvidenceCheck] = []
        figure_by_name = {f.file_name.strip().lower(): f for f in figures}
        vocab = self._vocabulary

        def _evidence_of(
            kind: Literal["element", "relation"],
            name: str,
            span_ids: tuple[str, ...],
            quotes: tuple[str, ...],
            figure: FigureInput | None = None,
            observation: str = "",
        ) -> tuple[Evidence, ...]:
            """Evidence that the program itself could confirm; empty when nothing holds."""
            seen = (figure.to_evidence(observation),) if figure and observation else ()
            span_ids = document.ids(span_ids)
            known = tuple(sid for sid in span_ids if sid in span_by_id)
            if quotes:
                homes, missing = locate_quotes(quotes, known, spans)
                if not homes and not seen:
                    note = f"Alıntı belgelerde bulunamadı: “{missing[0]}”"
                    checks.append(EvidenceCheck(kind, name, "rejected", note))
                    return ()
                moved = bool(set(homes) - set(span_ids))
                outcome = "relocated" if moved else "verified"
                checks.append(EvidenceCheck(kind, name, outcome if homes else "figure_only"))
                return (*(span_by_id[i].to_evidence() for i in homes), *seen)
            if known:
                checks.append(EvidenceCheck(kind, name, "no_quote"))
                return (*(span_by_id[i].to_evidence() for i in known), *seen)
            if seen:
                checks.append(EvidenceCheck(kind, name, "figure_only"))
                return seen
            checks.append(EvidenceCheck(kind, name, "rejected", "Geçerli bir kaynak gösterilmedi"))
            return ()

        for cand in output.elements:
            evidences = _evidence_of(
                "element",
                cand.canonical_name,
                cand.span_ids,
                cand.quotes,
                figure_by_name.get((cand.figure_file or "").strip().lower()),
                (cand.visual_observation or "").strip(),
            )
            if not evidences:
                continue
            vocab, _ = vocab.resolve_or_extend(cand.category)

            props_list: list[TypedProperty] = [
                TypedProperty(
                    property_id=f"{cand.element_id}-prop-{p_idx}",
                    name="extracted_property",
                    value=prop_text,
                    basis=KnowledgeBasis.CASE_SPECIFIC,
                    status=EpistemicStatus.EXTRACTED_UNVERIFIED,
                    evidence=evidences,
                )
                for p_idx, prop_text in enumerate(cand.explicit_properties, start=1)
            ]
            for t_idx, tp in enumerate(cand.typed_properties, start=len(props_list) + 1):
                qty = (
                    TechnicalQuantity(value=tp.numeric_value, unit=tp.unit)
                    if tp.numeric_value is not None
                    else (TechnicalQuantity(value=tp.value, unit=tp.unit) if tp.unit else None)
                )
                props_list.append(
                    TypedProperty(
                        property_id=f"{cand.element_id}-tprop-{t_idx}",
                        name=tp.name,
                        property_type=tp.property_type,
                        value=tp.value,
                        quantity=qty,
                        condition=tp.condition,
                        basis=KnowledgeBasis.CASE_SPECIFIC,
                        status=EpistemicStatus.EXTRACTED_UNVERIFIED,
                        evidence=evidences,
                    )
                )
            props = tuple(props_list)
            elements.append(
                UniversalElement(
                    element_id=cand.element_id,
                    canonical_name=cand.canonical_name,
                    category=cand.category.strip().lower(),
                    reference_numbers=(cand.reference_number,) if cand.reference_number else (),
                    aliases=cand.aliases,
                    alternatives=cand.alternatives,
                    technical_function=cand.technical_function,
                    parent_element_id=cand.parent_element_id or None,
                    properties=props,
                    basis=KnowledgeBasis.CASE_SPECIFIC,
                    status=EpistemicStatus.EXTRACTED_UNVERIFIED,
                    evidence=evidences,
                )
            )

        propositions: list[QualifiedProposition] = []
        names = {e.element_id: e.canonical_name for e in elements}
        for rel in output.relations:
            target = rel.target_element_id
            if rel.subject_element_id not in names or (target and target not in names):
                continue  # One of its ends was not accepted.
            evidences = _evidence_of(
                "relation",
                f"{names[rel.subject_element_id]} {rel.predicate} {rel.object_value}",
                rel.span_ids,
                rel.quotes,
                figure_by_name.get((rel.figure_file or "").strip().lower()),
                (rel.visual_observation or "").strip(),
            )
            if not evidences:
                continue
            propositions.append(
                QualifiedProposition(
                    proposition_id=rel.proposition_id,
                    subject_element_id=rel.subject_element_id,
                    predicate=rel.predicate,
                    object_value=rel.object_value,
                    target_element_id=rel.target_element_id,
                    relation_type=rel.relation_type,
                    condition=rel.condition,
                    alternative_embodiment=rel.alternative_embodiment,
                    basis=KnowledgeBasis.CASE_SPECIFIC,
                    status=EpistemicStatus.EXTRACTED_UNVERIFIED,
                    evidence=evidences,
                )
            )

        # True per-statement evidence grounding (NEVER blindly bind spans[0]!)
        def _resolve_stmt_evidence(
            text: str,
            explicit_span_ids: tuple[str, ...],
        ) -> tuple[Evidence, ...]:
            if explicit_span_ids:
                # An invented paragraph id supports nothing; the statement stays unresolved.
                return tuple(
                    span_by_id[sid].to_evidence()
                    for sid in document.ids(explicit_span_ids)
                    if sid in span_by_id
                )
            # No explicit span_ids: only ground if a span genuinely supports this statement's
            # lexical tokens (>=50% overlap of meaningful tokens); otherwise leave unresolved!
            stmt_toks = {
                t.strip(".,;:()[]{}\"'")
                for t in text.lower().split()
                if len(t.strip(".,;:()[]{}\"'")) >= 4
            }
            if not stmt_toks:
                return ()
            best_span: SourceSpan | None = None
            best_ratio = 0.0
            for sp in spans:
                sp_low = sp.text.lower()
                hits = sum(1 for t in stmt_toks if t in sp_low)
                ratio = hits / len(stmt_toks)
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_span = sp
            if best_span is not None and best_ratio >= 0.5:
                return (best_span.to_evidence(),)
            return ()

        grounded_stmts: list[GroundedTechnicalStatement] = []
        unresolved_stmts: list[tuple[str, str]] = []

        def _register_stmt(
            stmt_id: str,
            kind: str,
            text: str | None,
            explicit_ids: tuple[str, ...],
        ) -> None:
            if not text or not text.strip():
                return
            cleaned = text.strip()
            evs = _resolve_stmt_evidence(cleaned, explicit_ids)
            if evs:
                grounded_stmts.append(
                    GroundedTechnicalStatement(
                        statement_id=stmt_id,
                        kind=kind,  # type: ignore[arg-type]
                        text=cleaned,
                        evidence=evs,
                    )
                )
            else:
                unresolved_stmts.append((kind, cleaned))

        _register_stmt(
            "stmt-problem-1",
            "technical_problem",
            output.technical_problem,
            output.technical_problem_span_ids,
        )
        _register_stmt(
            "stmt-effect-1",
            "technical_effect",
            output.technical_effect,
            output.technical_effect_span_ids,
        )
        _register_stmt(
            "stmt-principle-1",
            "operating_principle",
            output.operating_principle,
            output.operating_principle_span_ids,
        )
        step_texts: list[str] = []
        if output.process_step_items:
            for idx_s, item in enumerate(output.process_step_items, start=1):
                step_texts.append(item.text.strip())
                _register_stmt(f"stmt-step-{idx_s}", "process_step", item.text, item.span_ids)
        else:
            for idx_s, st_txt in enumerate(output.process_steps, start=1):
                if st_txt.strip():
                    step_texts.append(st_txt.strip())
                    _register_stmt(f"stmt-step-{idx_s}", "process_step", st_txt, ())

        alt_texts: list[str] = []
        if output.alternative_items:
            for idx_a, item in enumerate(output.alternative_items, start=1):
                alt_texts.append(item.text.strip())
                _register_stmt(
                    f"stmt-alt-{idx_a}", "alternative_embodiment", item.text, item.span_ids
                )
        else:
            for idx_a, alt_txt in enumerate(output.alternatives, start=1):
                if alt_txt.strip():
                    alt_texts.append(alt_txt.strip())
                    _register_stmt(f"stmt-alt-{idx_a}", "alternative_embodiment", alt_txt, ())

        self._vocabulary = vocab
        return StructuredExtractionResult(
            elements=clean_hierarchy(tuple(elements)),
            propositions=tuple(propositions),
            technical_problem=output.technical_problem,
            technical_effect=output.technical_effect,
            operating_principle=output.operating_principle,
            process_steps=tuple(step_texts),
            alternatives=tuple(alt_texts),
            grounded_statements=tuple(grounded_stmts),
            unresolved_statements=tuple(unresolved_stmts),
            evidence_checks=tuple(checks),
            excluded_candidates=tuple(
                (c.name, document.for_reader(c.reason)) for c in output.excluded_candidates
            ),
            notes=tuple(document.for_reader(n) for n in output.extraction_notes),
        )

    def extract(
        self,
        *,
        project_key: str,
        actor_id: str,
        classification: DataClassification,
        spans: tuple[SourceSpan, ...],
    ) -> tuple[
        tuple[UniversalElement, ...],
        tuple[QualifiedProposition, ...],
        str | None,
        str | None,
    ]:
        full = self.extract_full(
            project_key=project_key,
            actor_id=actor_id,
            classification=classification,
            spans=spans,
        )
        return (
            full.elements,
            full.propositions,
            full.technical_problem,
            full.technical_effect,
        )

    def _segment_spans(self, spans: tuple[SourceSpan, ...]) -> list[tuple[SourceSpan, ...]]:
        """Split long documents into bounded segments without truncating any span."""
        segments: list[list[SourceSpan]] = []
        current: list[SourceSpan] = []
        cur_chars = 0
        for sp in spans:
            sp_len = len(sp.text)
            if current and cur_chars + sp_len > self._max_chars_per_segment:
                segments.append(current)
                current = [sp]
                cur_chars = sp_len
            else:
                current.append(sp)
                cur_chars += sp_len
        if current:
            segments.append(current)
        return [tuple(seg) for seg in segments]

    def extract_with_envelope(
        self,
        *,
        project_key: str,
        actor_id: str,
        classification: DataClassification,
        spans: tuple[SourceSpan, ...],
        visual_analyses: tuple[VisualDrawingAnalysis, ...] = (),
        figures: tuple[FigureInput, ...] = (),
        guidance: str = "",
    ) -> tuple[StructuredExtractionResult, AgentExecutionEnvelope]:
        """Execute segmented extraction and emit a full AgentExecutionEnvelope."""
        if not spans:
            empty = StructuredExtractionResult(
                elements=(),
                propositions=(),
                technical_problem=None,
                technical_effect=None,
                operating_principle=None,
                process_steps=(),
                alternatives=(),
            )
            env = AgentExecutionEnvelope(
                agent_id=self.AGENT_ID,
                agent_version=self.AGENT_VERSION,
                prompt_version=self._role_config.prompt_version,
                project_key=project_key,
                actor_id=actor_id,
                configuration_fingerprint=self._role_config.configuration_fingerprint(),
                data_classification=classification,
                execution_source="deterministic",
                status="waiting_for_input",
                warnings=("No source spans available for technical extraction.",),
            )
            return empty, env

        segments = self._segment_spans(spans)
        merged_els: dict[str, UniversalElement] = {}
        key_to_stable_id: dict[tuple[str, tuple[str, ...]], str] = {}
        merged_props: dict[str, QualifiedProposition] = {}
        tech_problem: str | None = None
        tech_effect: str | None = None
        op_principle: str | None = None
        steps: list[str] = []
        alts: list[str] = []
        merged_stmts: dict[tuple[str, str], GroundedTechnicalStatement] = {}
        merged_unresolved: list[tuple[str, str]] = []
        checks: list[EvidenceCheck] = []
        excluded: dict[tuple[str, str], None] = {}
        notes: dict[str, None] = {}
        parents: dict[str, str] = {}
        provider_spec = self._gateway._registry.resolve(self._provider_key).spec

        for seg_idx, seg in enumerate(segments, start=1):
            seg_res = self.extract_full(
                project_key=project_key,
                actor_id=actor_id,
                classification=classification,
                spans=seg,
                # Every part of a long text is read next to the same drawings.
                figures=figures,
                guidance=guidance,
            )
            notes.update(dict.fromkeys(seg_res.notes))
            checks.extend(seg_res.evidence_checks)
            excluded.update(dict.fromkeys(seg_res.excluded_candidates))
            local_to_stable: dict[str, str] = {}
            for el in seg_res.elements:
                identity_key = (
                    el.canonical_name.strip().lower(),
                    tuple(sorted(r.strip() for r in el.reference_numbers)),
                )
                if identity_key in key_to_stable_id:
                    stable_id = key_to_stable_id[identity_key]
                    existing = merged_els[stable_id]
                    existing_ev_locs = {
                        (ev.source_reference.source_id, ev.source_reference.original_location)
                        for ev in existing.evidence
                    }
                    new_evs = [
                        ev
                        for ev in el.evidence
                        if (ev.source_reference.source_id, ev.source_reference.original_location)
                        not in existing_ev_locs
                    ]
                    existing_prop_keys = {(p.name, p.value) for p in existing.properties}
                    new_props = [
                        p for p in el.properties if (p.name, p.value) not in existing_prop_keys
                    ]
                    merged_els[stable_id] = existing.model_copy(
                        update={
                            "evidence": (*existing.evidence, *new_evs),
                            "properties": (*existing.properties, *new_props),
                            "technical_function": (
                                existing.technical_function or el.technical_function
                            ),
                        }
                    )
                else:
                    stable_id = el.element_id
                    if stable_id in merged_els:
                        stable_id = f"{el.element_id}-s{seg_idx}"
                    key_to_stable_id[identity_key] = stable_id
                    merged_els[stable_id] = (
                        el
                        if stable_id == el.element_id
                        else el.model_copy(update={"element_id": stable_id})
                    )
                local_to_stable[el.element_id] = stable_id
            for el in seg_res.elements:
                parent = local_to_stable.get(el.parent_element_id or "")
                if parent:
                    parents.setdefault(local_to_stable[el.element_id], parent)

            for pr in seg_res.propositions:
                mapped_subj = local_to_stable.get(pr.subject_element_id, pr.subject_element_id)
                mapped_tgt = (
                    local_to_stable.get(pr.target_element_id, pr.target_element_id)
                    if pr.target_element_id is not None
                    else None
                )
                prop_id = pr.proposition_id
                if prop_id in merged_props:
                    existing_p = merged_props[prop_id]
                    if (
                        existing_p.subject_element_id == mapped_subj
                        and existing_p.predicate == pr.predicate
                        and existing_p.object_value == pr.object_value
                    ):
                        continue
                    prop_id = f"{pr.proposition_id}-s{seg_idx}"
                merged_props[prop_id] = pr.model_copy(
                    update={
                        "proposition_id": prop_id,
                        "subject_element_id": mapped_subj,
                        "target_element_id": mapped_tgt,
                    }
                )
            tech_problem = tech_problem or seg_res.technical_problem
            tech_effect = tech_effect or seg_res.technical_effect
            op_principle = op_principle or seg_res.operating_principle
            for s in seg_res.process_steps:
                if s not in steps:
                    steps.append(s)
            for a in seg_res.alternatives:
                if a not in alts:
                    alts.append(a)
            for stmt in seg_res.grounded_statements:
                skey = (stmt.kind, stmt.text.strip().lower())
                if skey in merged_stmts:
                    ex_s = merged_stmts[skey]
                    ex_locs = {
                        (ev.source_reference.source_id, ev.source_reference.original_location)
                        for ev in ex_s.evidence
                    }
                    extra = [
                        ev
                        for ev in stmt.evidence
                        if (ev.source_reference.source_id, ev.source_reference.original_location)
                        not in ex_locs
                    ]
                    if extra:
                        merged_stmts[skey] = ex_s.model_copy(
                            update={"evidence": (*ex_s.evidence, *extra)}
                        )
                else:
                    sid = stmt.statement_id
                    if any(s.statement_id == sid for s in merged_stmts.values()):
                        sid = f"{sid}-s{seg_idx}"
                    merged_stmts[skey] = (
                        stmt
                        if sid == stmt.statement_id
                        else stmt.model_copy(update={"statement_id": sid})
                    )
            for u_item in seg_res.unresolved_statements:
                if u_item not in merged_unresolved:
                    merged_unresolved.append(u_item)

        final_els, final_props = integrate_visual_analyses_into_knowledge(
            elements=clean_hierarchy(
                tuple(
                    e.model_copy(update={"parent_element_id": parents.get(i)})
                    for i, e in merged_els.items()
                )
            ),
            propositions=tuple(merged_props.values()),
            visual_analyses=visual_analyses,
            only_known=bool(figures),
        )
        if figures:
            # The model often names the same unexplained numeral itself.
            told = {n for name, _ in excluded for n in re.findall(r"\b\d+[a-z]?\b", name)}
            excluded.update(
                (item, None)
                for item in _numbered_only_in_drawings(final_els, visual_analyses)
                if not told.intersection(re.findall(r"\((\w+)\)$", item[0]))
            )

        result = StructuredExtractionResult(
            elements=final_els,
            propositions=final_props,
            technical_problem=tech_problem,
            technical_effect=tech_effect,
            operating_principle=op_principle,
            process_steps=tuple(steps),
            alternatives=tuple(alts),
            grounded_statements=tuple(merged_stmts.values()),
            unresolved_statements=tuple(merged_unresolved),
            evidence_checks=tuple(checks),
            excluded_candidates=tuple(excluded),
            notes=tuple(notes),
        )
        warnings: list[str] = []
        status = "completed"
        if not result.elements:
            status = "failed"
            warnings.append("Technical extraction returned zero elements.")

        envelope = AgentExecutionEnvelope(
            agent_id=self.AGENT_ID,
            agent_version=self.AGENT_VERSION,
            prompt_version=self._role_config.prompt_version,
            project_key=project_key,
            actor_id=actor_id,
            input_artifact_ids=tuple(dict.fromkeys(sp.source_id for sp in spans)),
            input_versions={"span_count": len(spans), "segment_count": len(segments)},
            input_content_hashes=tuple(dict.fromkeys(sp.excerpt_sha256 for sp in spans))[:10],
            provider_id=provider_spec.provider_id,
            model_id=provider_spec.model_id,
            configuration_fingerprint=self._role_config.configuration_fingerprint(),
            data_classification=classification,
            execution_source=locality_to_execution_source(provider_spec.locality),
            output_artifact_ids=tuple(e.element_id for e in result.elements),
            warnings=tuple(warnings),
            status=status,  # type: ignore[arg-type]
        )
        return result, envelope
