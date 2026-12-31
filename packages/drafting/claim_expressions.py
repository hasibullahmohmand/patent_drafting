"""Up to four sourced wording options per claim module for the expert to choose from.

Options differ in technical content (function only, relations, verified properties), not in
invented phrasing. Fewer options are returned when the facts do not support more.
"""

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import Field

from packages.domain.base import DomainModel
from packages.drafting.claims import ClaimModule, relation_phrase
from packages.knowledge.representation import (
    TechnicalKnowledgeSnapshot,
    check_element_claim_eligibility,
    check_proposition_claim_eligibility,
)

MAX_OPTIONS = 4


class TermSource(DomainModel):
    """Where the wording of one element comes from."""

    element_id: str
    term: str
    status: Literal[
        "corporate_exact", "corporate_name_only", "corporate_suggested", "no_corporate_source"
    ] = "no_corporate_source"
    source_label: str | None = None


class ClaimExpressionOption(DomainModel):
    option_id: str = Field(min_length=1)
    module_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    scope_note: str = Field(min_length=1)
    origin: Literal["approved_facts", "language_model", "current_wording"] = "approved_facts"
    term_sources: tuple[TermSource, ...] = ()
    evidence_source_ids: tuple[str, ...] = ()

    @property
    def has_uncorporate_terms(self) -> bool:
        return any(t.status == "no_corporate_source" for t in self.term_sources)


def term_sources_from_runs(
    runs: list[Mapping[str, Any]], terms: Mapping[str, str]
) -> dict[str, TermSource]:
    """Corporate origin of each approved term, from the newest retrieval run per element."""
    out: dict[str, TermSource] = {}
    for run in runs:  # newest first
        element_id = str(run["element_id"])
        if element_id in out or element_id not in terms:
            continue
        payload = run.get("query_payload") or {}
        results = run.get("results") or []
        chosen = next(
            (
                r
                for r in results
                if str(r.get("suggested_term", "")).lower() == terms[element_id].lower()
            ),
            None,
        )
        label = None
        status = str(payload.get("term_status") or "no_corporate_source")
        if chosen is not None:
            place = ""
            if chosen.get("excel_sheet_name"):
                row = chosen.get("excel_row_number")
                place = f" / {chosen['excel_sheet_name']}{f':{row}' if row else ''}"
            label = f"{chosen['source_file_name']}{place}"
            if status == "no_corporate_source":
                status = "corporate_name_only"
        elif status in ("corporate_exact", "corporate_suggested"):
            # A corporate alternative existed but the expert kept another term.
            status = "no_corporate_source"
        out[element_id] = TermSource(
            element_id=element_id,
            term=terms[element_id],
            status=status,  # type: ignore[arg-type]
            source_label=label,
        )
    return out


def build_expression_options(
    module: ClaimModule,
    *,
    snapshot: TechnicalKnowledgeSnapshot,
    terms: Mapping[str, str],
    term_sources: Mapping[str, TermSource] | None = None,
) -> tuple[ClaimExpressionOption, ...]:
    by_id = {e.element_id: e for e in snapshot.elements}
    elements = [
        by_id[i]
        for i in module.element_ids
        if i in by_id and not check_element_claim_eligibility(by_id[i])
    ]
    sources = tuple(
        (term_sources or {}).get(e.element_id)
        or TermSource(element_id=e.element_id, term=terms.get(e.element_id, e.canonical_name))
        for e in elements
    )
    drafts: list[tuple[str, str, str]] = [
        (module.text, "Taslakta kullanılan ifade", "current_wording")
    ]

    def _label(element_id: str) -> str:
        return terms.get(element_id, by_id[element_id].canonical_name)

    if module.generated_text:
        # A planned claim is one sentence; bare lists of names would break it.
        drafts.append((module.generated_text, "Modelin plana göre yazdığı metin", "language_model"))
        drafts.extend(
            (text, "Onaylı tanımların art arda yazılmış hâli", "approved_facts")
            for text in module.alternatives
        )
    elif elements:
        named = "; ".join(_label(e.element_id) for e in elements)
        with_function = "; ".join(
            f"{_label(e.element_id)} ({e.technical_function})"
            if e.technical_function
            else _label(e.element_id)
            for e in elements
        )
        drafts.append((with_function, "Unsur ve doğrulanmış işlevi", "approved_facts"))

        relations = [
            relation_phrase(p, elements=by_id, terms=terms)
            for p in snapshot.propositions
            if p.proposition_id in module.proposition_ids
            and p.subject_element_id in by_id
            and not check_proposition_claim_eligibility(p)
        ]
        if relations:
            drafts.append(
                (
                    f"{named}; {'; '.join(relations)}",
                    "Unsurlar ve aralarındaki doğrulanmış bağlantı (işlev ayrıntısı yok)",
                    "approved_facts",
                )
            )
        detailed = []
        has_detail = False
        for element in elements:
            details = [
                f"{p.name}: {p.value}"
                + (f" {p.quantity.unit}" if p.quantity and p.quantity.unit else "")
                + (f" ({p.condition})" if p.condition else "")
                for p in element.properties
                if p.status.value == "verified" and p.evidence
            ]
            has_detail = has_detail or bool(details)
            parts = [x for x in (element.technical_function, *details) if x]
            detailed.append(
                f"{_label(element.element_id)} ({'; '.join(parts)})"
                if parts
                else _label(element.element_id)
            )
        if has_detail:
            drafts.append(
                (
                    "; ".join(detailed),
                    "Doğrulanmış özelliklerle daraltılmış ifade",
                    "approved_facts",
                )
            )
        drafts.append((named, "Yalnız unsur adları (en geniş ifade)", "approved_facts"))
    for text in () if module.generated_text else module.alternatives:
        drafts.insert(1, (text, "Dil modeli önerisi (doğrulayıcıdan geçti)", "language_model"))

    options: list[ClaimExpressionOption] = []
    seen: set[str] = set()
    for text, note, origin in drafts:
        key = " ".join(text.split()).lower()
        if not key or key in seen:
            continue
        seen.add(key)
        options.append(
            ClaimExpressionOption(
                option_id=f"{module.module_id}:opt-{len(options) + 1}",
                module_id=module.module_id,
                text=text,
                scope_note=note,
                origin=origin,  # type: ignore[arg-type]
                term_sources=sources,
                evidence_source_ids=module.evidence_source_ids,
            )
        )
    return tuple(options[:MAX_OPTIONS])
