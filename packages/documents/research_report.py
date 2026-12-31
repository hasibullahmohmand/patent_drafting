"""Statement-level scoping of the expert's Research Report.

A report mixes three things: what the invention is, what the prior art already shows, and
what the expert wants to protect. Only the first may feed technical extraction; the other
two are kept as separately evidenced expert conclusions.
"""

import hashlib
import re
from collections.abc import Iterable
from typing import Any, Literal

from pydantic import Field

from packages.documents.parsing import (
    ResearchReportConclusions,
    SourceSpan,
    extract_research_report_conclusions,
)
from packages.domain.base import DomainModel
from packages.governance.security import (
    DataClassification,
    SecurityPolicyError,
    wrap_untrusted_source_text,
)
from packages.models.errors import ModelError
from packages.models.llm_gateway import LLMGateway, LLMRequest
from packages.prompts import load_prompt

ConclusionKind = Literal[
    "technical_problem",
    "technical_solution",
    "technical_effect",
    "prior_art_disclosed_feature",
    "distinguishing_feature",
    "protected_feature",
    "independent_claim_feature",
    "dependent_claim_feature",
    "expert_reasoning",
    "prior_art_reference",
    "uncertainty",
]
StatementScope = Literal[
    "invention", "prior_art", "protection_decision", "uncertainty", "search", "heading"
]

_TR_LOWER = str.maketrans({"I": "ı", "İ": "i"})
_SENTENCE_RE = re.compile(
    r"(?<!\b\d\.)(?<!\b\d\d\.)(?<!vb\.)(?<!No\.)(?<!Şek\.)(?<!Dr\.)"
    r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ\"“(])"
)
_PATENT_NO_RE = re.compile(
    r"\b(?:EP|US|WO|TR|CN|DE|JP|KR|FR|GB|RU|ES|EA|IT|CA|AU|CH)[-\s]?\d[\d/\s-]{4,}[A-Z]?\d?\b"
)
_PRIOR_RE = re.compile(
    r"\bd\d{1,2}\b|önceki tekni|tekniğin bilinen|bilinen durum|literatür|prior art"
    r"|referans (?:belge|doküman|patent)|dokümanında|belgesinde"
)
_DECISION_RE = re.compile(
    r"savunul|savunuyor|savunacağ|korun(?:ma|acak|abilir|ması)|bağımsız istem|bağımlı istem"
    r"|(?<!s)istem(?:de|ler|e)\b|alt istem|ayırt edici|buluş basamağı|yenilik|yeni(?:dir|liği)"
    r"|patentlenebilir"
    r"|distinguishing|protected feature|claim feature|uzman gerekçesi|expert reasoning"
)
_UNCERTAIN_RE = re.compile(
    r"belirsiz|açık karar|netleş|teyit edil|doğrulanmalı|incelenmeli|uncertainty|emin değil"
)
_DEPENDENT_RE = re.compile(r"bağımlı istem|alternatif olarak|tercihli|opsiyonel")
_NEGATIVE_RE = re.compile(
    r"savunulma(?:ma|yacak|z)|savunmuyor|korunma(?:yacak|z)|yeni değil"
    r"|yenilik (?:yok|taşı(?:mı|ma))"
    r"|yeniliği (?:yok|bulunmamak)"
)
_NOVEL_NOT_INVENTIVE_RE = re.compile(
    r"buluş basamağı (?:yok|taşı(?:mı|ma)|bulunma|içerm)|buluş basamağına sahip değil"
)
_HEADINGS: tuple[tuple[re.Pattern[str], StatementScope], ...] = (
    (re.compile(r"önceki tekni|tekniğin bilinen|benzer (?:doküman|patent)|prior art"), "prior_art"),
    (
        re.compile(r"savun|korun|(?<!s)istem|strateji|ayırt edici|sonuç|değerlendirme|yenilik"),
        "protection_decision",
    ),
    (re.compile(r"belirsiz|açık (?:konu|nokta|karar)"), "uncertainty"),
    (re.compile(r"buluş|teknik (?:problem|çözüm|etki|içerik|alan)|unsur|özet|amaç"), "invention"),
)
# How the report was searched: key words, classes and reading lists name no part of the invention.
_SEARCH_HEADING_RE = re.compile(r"^(?:anahtar kelime|sınıflandırma|kaynak(?:ça|lar)|referanslar)")
_FEATURE_SECTION_RE = re.compile(r"^buluşta yer alan unsurların")
_OWN_RE = re.compile(
    r"\b(?:buluşumuz|mevcut buluş|söz konusu buluş|bizim|tasarımımız|sistemimiz)"
    r"|^(?:ilgili )?unsur\b"
)
# "geçmeli flanş kısmı (1a)": a numeral of the invention's own drawings.
_OWN_NUMERAL_RE = re.compile(r"\(\d{1,3}[a-z]?(?:\s*(?:,|ve|veya)\s*\d{1,3}[a-z]?)*\)")
_CITED_DOCUMENT_RE = re.compile(r"\bd\d{1,2}\b|dokümanında|belgesinde")
_LABEL_SCOPE: tuple[tuple[str, StatementScope], ...] = (
    ("teknik problem:", "invention"),
    ("teknik çözüm:", "invention"),
    ("teknik etki:", "invention"),
    ("technical problem:", "invention"),
    ("technical solution:", "invention"),
    ("technical effect:", "invention"),
)


_LIST_NUMBER_RE = re.compile(r"^\s*\(?\d{1,2}\s*[.)]\s*(?=\D)")


def _low(text: str) -> str:
    return text.translate(_TR_LOWER).lower()


def without_number(text: str) -> str:
    """The text of a numbered line: "3.BULUŞTA YER ALAN ..." is still that heading."""
    return _LIST_NUMBER_RE.sub("", text)


def split_report_spans(spans: Iterable[SourceSpan]) -> tuple[SourceSpan, ...]:
    """Split report spans into one traceable span per line or sentence."""
    out: list[SourceSpan] = []
    for span in spans:
        pieces = [
            piece.strip()
            for line in span.text.splitlines()
            for piece in _SENTENCE_RE.split(line)
            if piece.strip()
        ]
        if len(pieces) <= 1:
            out.append(span)
            continue
        for number, text in enumerate(pieces, start=1):
            out.append(
                span.model_copy(
                    update={
                        "span_id": f"{span.span_id}:s{number}",
                        "text": text,
                        "excerpt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    }
                )
            )
    return tuple(out)


def is_prior_art_statement(text: str) -> bool:
    low = _low(text)
    if _PATENT_NO_RE.search(text) or _CITED_DOCUMENT_RE.search(low):
        return True
    # A known design that the report numbers as in the drawings is the base of this invention:
    # it says what the parts are and how they are connected.
    return bool(_PRIOR_RE.search(low)) and not _OWN_NUMERAL_RE.search(text)


_CAPTION_RE = re.compile(r"^şekil\s*\d+\s*[:.–-]")
_OTHERS_WORK_RE = re.compile(r"makale|yayın|literatür|görseli|kaynak:")
_TITLE_RE = re.compile(
    r"çalışmanın amacı[,:]?\s*(.{8,200}?)[”\"’'\s]*(?:ile ilgili|ilgili|konulu)", re.IGNORECASE
)
_FILE_NOISE_RE = re.compile(
    r"\b[pP]\d{4}\w?\b|\b(?:patentlenebilirlik|araştırma|raporu?|search|report|son|final|v\d+)\b",
    re.IGNORECASE,
)


def shows_prior_art(caption: str) -> bool:
    """A figure taken from a cited patent or paper."""
    return is_prior_art_statement(caption) or bool(_OTHERS_WORK_RE.search(_low(caption)))


def opening_describes_invention(
    spans: Iterable[SourceSpan], *, paragraph: int | None, page: int | None
) -> bool:
    """Reports show the invention first; pictures of others follow the first cited patent."""
    for span in spans:
        cited = _PATENT_NO_RE.search(span.text) or _low(without_number(span.text)).startswith(
            "buluşta yer alan unsurların"
        )
        if not cited:
            continue
        if page is not None and span.page_number is not None:
            return page < span.page_number
        if paragraph is not None and span.paragraph_number is not None:
            return paragraph < span.paragraph_number
    return paragraph is not None or page is not None


def invention_title(texts: Iterable[str], file_name: str) -> str:
    """The name the report gives the invention, otherwise a readable form of the file name."""
    for text in texts:
        if match := _TITLE_RE.search(text):
            title = match.group(1).strip(" “”\"'’,")
            return title[:1].replace("i", "İ").upper() + title[1:]
    words = _FILE_NOISE_RE.sub(" ", re.sub(r"\.\w+$|[_+-]", " ", file_name))
    return " ".join(words.split())


def _is_heading(text: str) -> bool:
    cleaned = text.strip().rstrip(":")
    return len(cleaned) <= 80 and len(cleaned.split()) <= 8 and cleaned[-1:] not in ".!?;,"


def scope_report_spans(
    spans: Iterable[SourceSpan],
) -> tuple[tuple[SourceSpan, StatementScope], ...]:
    """Assign every statement to exactly one scope; headings set context for what follows."""
    section: StatementScope = "invention"
    # After a cited patent the text goes on describing that patent until our own part returns.
    citing = False
    scoped: list[tuple[SourceSpan, StatementScope]] = []
    for span in spans:
        text = without_number(span.text)
        low = _low(text)
        if _SEARCH_HEADING_RE.match(low) and len(low) < 60:
            section, citing = "search", False
            scoped.append((span, "heading"))
            continue
        if _FEATURE_SECTION_RE.match(low):
            section, citing = "invention", False
            scoped.append((span, "heading"))
            continue
        if section == "search" and not text.strip().isupper():
            scoped.append((span, "search"))
            continue
        labelled = next((sc for label, sc in _LABEL_SCOPE if low.startswith(label)), None)
        if labelled is not None:
            scoped.append((span, labelled))
            continue
        if _is_heading(text) and ":" not in text.strip()[:-1]:
            matched = next((sc for pattern, sc in _HEADINGS if pattern.search(low)), None)
            if matched is not None:
                section, citing = matched, False
                scoped.append((span, "heading"))
                continue
        if _UNCERTAIN_RE.search(low):
            scope: StatementScope = "uncertainty"
        elif _DECISION_RE.search(low):
            scope = "protection_decision"
        elif is_prior_art_statement(span.text) or (
            _CAPTION_RE.match(low) and shows_prior_art(low)
        ):
            scope = "prior_art"
        else:
            scope = section
        if _PATENT_NO_RE.search(span.text):
            citing = True
        elif scope == "protection_decision" or _OWN_RE.search(low) or _CAPTION_RE.match(low):
            citing = False
        elif citing and scope == "invention":
            scope = "prior_art"
        scoped.append((span, scope))
    return tuple(scoped)


def invention_spans_of_report(spans: Iterable[SourceSpan]) -> tuple[SourceSpan, ...]:
    """Report statements that describe the current invention itself."""
    return tuple(span for span, scope in scope_report_spans(spans) if scope == "invention")


class ReportConclusionItem(DomainModel):
    """One expert conclusion with its own source statement."""

    kind: ConclusionKind
    text: str = Field(min_length=1)
    span_ids: tuple[str, ...] = Field(min_length=1)
    excerpt_sha256: tuple[str, ...] = Field(min_length=1)
    basis: Literal["explicit_label", "sentence_rule", "semantic_model"]


class ResearchReportResult(DomainModel):
    """Conclusions plus per-item provenance and the way they were obtained."""

    conclusions: ResearchReportConclusions
    items: tuple[ReportConclusionItem, ...] = ()
    extraction_mode: Literal["deterministic", "semantic"] = "deterministic"
    notes: tuple[str, ...] = ()

    def to_payload(self) -> dict[str, Any]:
        return {
            **self.conclusions.model_dump(mode="json"),
            "items": [i.model_dump(mode="json") for i in self.items],
            "extraction_mode": self.extraction_mode,
            "notes": list(self.notes),
        }


_FIELD_BY_KIND: dict[str, str] = {
    "prior_art_disclosed_feature": "prior_art_disclosed_features",
    "distinguishing_feature": "distinguishing_features",
    "protected_feature": "protected_features",
    "independent_claim_feature": "independent_claim_features",
    "dependent_claim_feature": "dependent_claim_features",
    "expert_reasoning": "expert_reasoning",
    "prior_art_reference": "prior_art_references",
    "uncertainty": "uncertainties",
}
_SCALAR_KINDS = ("technical_problem", "technical_solution", "technical_effect")


def _build(
    items: list[ReportConclusionItem],
    *,
    source_id: str,
    source_version: int,
    mode: Literal["deterministic", "semantic"],
    notes: tuple[str, ...],
) -> ResearchReportResult:
    payload: dict[str, Any] = {"source_id": source_id, "source_version": source_version}
    for kind in _SCALAR_KINDS:
        payload[kind] = next((i.text for i in items if i.kind == kind), None)
    for kind, name in _FIELD_BY_KIND.items():
        payload[name] = tuple(dict.fromkeys(i.text for i in items if i.kind == kind))
    payload["evidence_span_ids"] = tuple(dict.fromkeys(s for i in items for s in i.span_ids))
    return ResearchReportResult(
        conclusions=ResearchReportConclusions(**payload),
        items=tuple(items),
        extraction_mode=mode,
        notes=notes,
    )


def extract_report_deterministic(
    spans: tuple[SourceSpan, ...],
    *,
    source_id: str,
    source_version: int = 1,
    notes: tuple[str, ...] = (),
) -> ResearchReportResult:
    """Labelled lines first, then conservative sentence rules for free-form reports."""
    items: list[ReportConclusionItem] = []

    def _add(kind: ConclusionKind, text: str, span: SourceSpan, basis: str) -> None:
        items.append(
            ReportConclusionItem(
                kind=kind,
                text=text,
                span_ids=(span.span_id,),
                excerpt_sha256=(span.excerpt_sha256,),
                basis=basis,  # type: ignore[arg-type]
            )
        )

    kinds_by_field: dict[str, str] = {v: k for k, v in _FIELD_BY_KIND.items()}
    for span, scope in scope_report_spans(spans):
        labelled = extract_research_report_conclusions(
            spans=(span,), source_id=source_id, source_version=source_version
        )
        found = False
        for kind in _SCALAR_KINDS:
            if value := getattr(labelled, kind):
                _add(kind, value, span, "explicit_label")
                found = True
        for name, kind in kinds_by_field.items():
            for value in getattr(labelled, name):
                _add(kind, value, span, "explicit_label")  # type: ignore[arg-type]
                found = True
        if found or scope == "heading":
            continue

        text = span.text.strip()
        low = _low(text)
        for reference in dict.fromkeys(m.group(0).strip() for m in _PATENT_NO_RE.finditer(text)):
            _add("prior_art_reference", reference, span, "sentence_rule")
        if scope == "uncertainty":
            _add("uncertainty", text, span, "sentence_rule")
        elif scope == "prior_art":
            _add("prior_art_disclosed_feature", text, span, "sentence_rule")
        elif scope == "protection_decision":
            # New but not inventive: protect only as a dependent alternative.
            if _DEPENDENT_RE.search(low) or _NOVEL_NOT_INVENTIVE_RE.search(low):
                _add("dependent_claim_feature", text, span, "sentence_rule")
            elif _NEGATIVE_RE.search(low):
                _add("expert_reasoning", text, span, "sentence_rule")
            elif "bağımsız istem" in low or "savun" in low:
                _add("independent_claim_feature", text, span, "sentence_rule")
            elif "ayırt edici" in low:
                _add("distinguishing_feature", text, span, "sentence_rule")
            elif "korun" in low:
                _add("protected_feature", text, span, "sentence_rule")
            else:
                _add("expert_reasoning", text, span, "sentence_rule")
    return _build(
        items,
        source_id=source_id,
        source_version=source_version,
        mode="deterministic",
        notes=notes,
    )


class _SemanticItem(DomainModel):
    kind: ConclusionKind
    text: str = Field(min_length=1)
    span_ids: tuple[str, ...] = Field(min_length=1)


class ResearchReportItemsOutput(DomainModel):
    items: tuple[_SemanticItem, ...] = ()


def extract_report(
    spans: tuple[SourceSpan, ...],
    *,
    source_id: str,
    source_version: int,
    gateway: LLMGateway | None,
    provider_key: str,
    actor_id: str,
    project_key: str,
    classification: DataClassification,
) -> ResearchReportResult:
    """Use the semantic model when one is allowed; otherwise report why it was not used."""
    if gateway is None or not spans:
        return extract_report_deterministic(
            spans, source_id=source_id, source_version=source_version
        )
    by_id = {s.span_id: s for s in spans}
    prompt = load_prompt("research_report")
    request = LLMRequest(
        prompt_version=prompt.label,
        system_prompt=prompt.text,
        user_prompt=wrap_untrusted_source_text(
            "\n".join(f"[{s.span_id}] {s.text}" for s in spans), source_label=source_id
        ),
        output_schema_name="ResearchReportItemsOutput",
        temperature=0.0,
    )
    try:
        parsed, _ = gateway.invoke_structured(
            provider_key=provider_key,
            request=request,
            response_model=ResearchReportItemsOutput,
            actor_id=actor_id,
            project_key=project_key,
            classification=classification,
        )
    except (SecurityPolicyError, ModelError) as exc:
        return extract_report_deterministic(
            spans,
            source_id=source_id,
            source_version=source_version,
            notes=(f"Semantic extraction not used: {type(exc).__name__}: {exc}",),
        )
    items: list[ReportConclusionItem] = []
    for item in parsed.items:
        unknown = [sid for sid in item.span_ids if sid not in by_id]
        if unknown:
            raise ValueError(f"Research Report extraction cited unknown span_ids: {unknown}")
        items.append(
            ReportConclusionItem(
                kind=item.kind,
                text=item.text.strip(),
                span_ids=item.span_ids,
                excerpt_sha256=tuple(by_id[sid].excerpt_sha256 for sid in item.span_ids),
                basis="semantic_model",
            )
        )
    return _build(
        items, source_id=source_id, source_version=source_version, mode="semantic", notes=()
    )


def merge_report_payloads(payloads: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    """Combine the current conclusions of several reports without dropping disagreement."""
    rows = [p for p in payloads if p]
    if not rows:
        return None
    merged: dict[str, Any] = {
        "source_ids": [r.get("source_id") for r in rows],
        "items": [i for r in rows for i in r.get("items") or ()],
    }
    for kind in _SCALAR_KINDS:
        merged[kind] = next((r.get(kind) for r in rows if r.get(kind)), None)
    for name in (*_FIELD_BY_KIND.values(), "evidence_span_ids"):
        merged[name] = list(dict.fromkeys(v for r in rows for v in r.get(name) or ()))
    # A feature one report defends and another only wants as a dependent alternative needs
    # an expert decision; surface it instead of silently preferring one report.
    conflict = set(merged["independent_claim_features"]) & set(merged["dependent_claim_features"])
    merged["uncertainties"] += [f"Raporlar arasında çelişen istem rolü: {c}" for c in conflict]
    return merged
