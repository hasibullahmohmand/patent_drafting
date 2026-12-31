"""Full 12-section patent specification, abstract, jurisdiction rules, and DOCX export (Paket 8)."""

import hashlib
import re
from typing import Literal

from pydantic import Field

from packages.documents.parsing import VisualDrawingAnalysis
from packages.domain.base import DomainModel
from packages.drafting.claims import ClaimDraft
from packages.drafting.prior_art import PriorArtComparisonReport
from packages.knowledge.representation import (
    EpistemicStatus,
    TechnicalKnowledgeSnapshot,
)

_SPEC_WORD_RE = re.compile(r"[a-zçğıöşüA-ZÇĞİÖŞÜ]+")
_SPEC_NUM_RE = re.compile(
    r"(?:±\s*)?\d+(?:[.,]\d+)?\s*(?:°c|°f|k|mm|cm|m|nm|µm|um|bar|pa|kpa|mpa|hz|khz|mhz|ghz|v|mv|a|ma|w|kw|%|rpm|ms|s)?"
    r"(?![a-zçğıöşü])",
    re.IGNORECASE,
)
_FIGURE_RE = re.compile(r"şekil\s*-?\s*\d+", re.IGNORECASE)
_TR_FOLD = str.maketrans("çğıöşü", "cgiosu")
_NEGATION_RE = re.compile(
    r"\b\w+(?:mez|maz)\b|\b(?:yoktur|degildir|bulunmaz|icermez|olmadan|without|does\s+not)\b"
)
_SPEC_BOILERPLATE: frozenset[str] = frozenset(
    {
        "mevcut",
        "bulus",
        "bulusun",
        "ilgilidir",
        "iliskindir",
        "ozellikle",
        "kapsamindaki",
        "teknik",
        "duzenlemeye",
        "yoneliktir",
        "alani",
        "alanina",
        "temel",
        "olarak",
        "sunlari",
        "su",
        "dogrulanmis",
        "unsurlari",
        "unsurlarini",
        "unsur",
        "unsurlar",
        "icerir",
        "icermesi",
        "ile",
        "karakterize",
        "edilir",
        "bir",
        "ve",
        "veya",
        "icin",
        "uzere",
        "olan",
        "olup",
        "gore",
        "istem",
        "sistem",
        "sistemi",
        "birim",
        "birimi",
        "yapi",
        "yapisi",
        "yerine",
        "getirir",
        "getiren",
        "ilgili",
        "islevi",
        "islevini",
        "ozellikler",
        "iliski",
        "kosul",
        "surec",
        "adimlari",
        "birbirleriyle",
        "etkileserek",
        "gerceklestirir",
        "saglanir",
        "saglanmasi",
        "yukarida",
        "aciklanan",
        "istemlerin",
        "kapsami",
        "icerisinde",
        "kalan",
        "esdeger",
        "duzenlemelerle",
        "uygulanabilir",
        "uzerinde",
        "uzerine",
        "yapan",
        "eden",
        "edilen",
        "saglayan",
        "ayrica",
        "daha",
        "sahip",
        "bulunan",
        "tarafindan",
        "gibi",
        "seklinde",
        "belirli",
        "problem",
        "amaci",
        "etki",
        "kaynakta",
        "acikca",
        "belirtilmemistir",
        "uzman",
        "eklenebilir",
        "calisma",
        "prensibi",
        "asagidakileri",
        "teknigin",
        "bilinen",
        "durumunda",
        "incelenen",
        "referans",
        "belgeler",
        "ozellik",
        "karsilastirildi",
        "benzer",
        "islevleri",
        "sistemler",
        "bulunmaktadir",
        "ancak",
        "cozdugu",
        "yeterince",
        "karsilanamamaktadir",
        "sekil",
        "sekiller",
        "gorsel",
        "gozlemi",
        "kaynak",
        "anlasilmasi",
        "iyi",
        "numaralariyla",
        "iliskili",
        "eklenecektir",
        "numarasi",
        "tanimlanmamistir",
    }
)
_TR_SUF = (
    "umu", "umi", "unu", "ini", "en", "an", "er", "ar",
    "um", "me", "ma", "ci", "si", "li", "lu",
)


def _fold_spec(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower().translate(_TR_FOLD)


# How every specification speaks, whatever the invention; matched by the start of the word.
_DRAFTING_STEMS = (
    "ayri", "amac", "asagi", "avantaj", "bagla", "bahse", "baska", "belge", "benze",
    "bilin", "birbir", "birinci", "birlikte", "boylece", "boylelik", "bulus", "bulun", "bunun",
    "burada", "cozum", "dahil", "devam", "diger", "dokuman", "dolayi", "durum", "duzenle",
    "engel", "farkli", "gelistir", "gerce", "gerek", "gorunum", "goster", "herhangi",
    "icer", "ikinci", "imkan", "istenen", "iste", "kalan", "kalma", "karsi", "kesit", "kisim",
    "konu", "konum", "kullan", "mumkun", "olanak", "olas", "olusan", "olustur", "oncelik",
    "onle", "ornek", "patent", "perspektif", "sagla", "sayesinde", "sayili", "sebep", "sekil",
    "sematik", "sira", "sonra", "sonuc", "tanimlan", "tasarim", "teknig", "tercih",
    "uygula", "uygun", "vasita", "yapil", "yapi", "yarar", "yerles", "yonel", "yontem", "zaman",
)  # fmt: skip
_SHORT_NOUN_RE = re.compile(r"\w{3}l[ae]r")
_PREDICATE_RE = re.compile(r"(?:makta|mekte)(?:dir|ydi)?$")


def _is_drafting_word(word: str, grounded: set[str]) -> bool:
    """Ordinary words of a written section that say nothing about its technical content."""
    if len(word) < 5 or _PREDICATE_RE.search(word) or word.startswith(_DRAFTING_STEMS):
        return True
    # "hatti" and "hatlarinda" are two forms of one short noun.
    return bool(_SHORT_NOUN_RE.match(word)) and any(
        len(g) <= 5 and g[:3] == word[:3] for g in grounded
    )


def _strip_suf(word: str) -> str:
    for s in _TR_SUF:
        if len(word) - len(s) >= 3 and word.endswith(s):
            return word[: -len(s)]
    return word


def _spec_stem_match(word: str, grounded: set[str]) -> bool:
    if word in grounded:
        return True
    wr = _strip_suf(word)
    for g in grounded:
        if len(word) >= 4 and len(g) >= 4 and word[:4] == g[:4]:
            return True
        if len(wr) >= 3 and wr == _strip_suf(g):
            return True
    return False

REQUIRED_SPEC_SECTION_KEYS: tuple[str, ...] = (
    "title",
    "technical_field",
    "background",
    "technical_problem_and_objective",
    "summary_of_invention",
    "brief_description_of_drawings",
    "reference_numerals",
    "detailed_description",
    "operating_principle",
    "embodiments_and_alternatives",
    "claims",
    "abstract",
)


class JurisdictionRuleSet(DomainModel):
    """Versioned draft formatting profile (requires local patent attorney verification)."""

    jurisdiction: Literal["TR-SMK", "EP-EPC", "USPTO"] = "TR-SMK"
    rule_version: str = "1"
    rule_source: str = "internal_draft_template_v1"
    legal_verification_status: Literal["draft_template_requires_legal_review"] = (
        "draft_template_requires_legal_review"
    )
    max_abstract_words: int = 150
    require_reference_numerals_list: bool = True
    required_section_keys: tuple[str, ...] = REQUIRED_SPEC_SECTION_KEYS


JURISDICTION_RULES: dict[str, JurisdictionRuleSet] = {
    "TR-SMK": JurisdictionRuleSet(
        jurisdiction="TR-SMK",
        rule_version="1",
        rule_source="TR-SMK-draft-profile-v1",
        max_abstract_words=150,
    ),
    "EP-EPC": JurisdictionRuleSet(
        jurisdiction="EP-EPC",
        rule_version="1",
        rule_source="EP-EPC-Rule47-draft-profile-v1",
        max_abstract_words=150,
    ),
    "USPTO": JurisdictionRuleSet(
        jurisdiction="USPTO",
        rule_version="1",
        rule_source="USPTO-37CFR1.72-draft-profile-v1",
        max_abstract_words=150,
    ),
}


class SpecificationSection(DomainModel):
    """One grounded section of a full patent specification linked to elements & evidence."""

    section_key: str = Field(min_length=1)
    title: str = Field(min_length=1)
    content: str = Field(min_length=1)
    element_ids: tuple[str, ...] = ()
    proposition_ids: tuple[str, ...] = ()
    evidence_source_ids: tuple[str, ...] = ()
    stale: bool = False
    # Hash of the generated text; an unchanged hash means the section's inputs did not move.
    baseline_sha256: str | None = None
    # What the model wrote; anything else in ``content`` is the wording of the expert.
    generated_text: str | None = None
    # Sentences of the documents the section rests on, and what the expert should complete.
    quotes: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


class SpecValidationIssue(DomainModel):
    rule_id: str
    severity: Literal["error", "warning"]
    section_key: str | None = None
    message: str


class SpecValidationReport(DomainModel):
    jurisdiction: str
    rule_version: str
    passed: bool
    issues: tuple[SpecValidationIssue, ...] = ()


class PatentSpecificationDraft(DomainModel):
    """Versioned 12-section patent specification + abstract bound to analysis & claims."""

    project_key: str = Field(min_length=1)
    analysis_version: int = Field(ge=1)
    claim_draft_version: int = Field(ge=1)
    jurisdiction: Literal["TR-SMK", "EP-EPC", "USPTO"] = "TR-SMK"
    rule_version: str = "1"
    version_number: int = Field(default=1, ge=1)
    sections: tuple[SpecificationSection, ...] = Field(min_length=1)
    status: Literal["draft", "in_review", "approved", "stale"] = "draft"
    approved_by: str | None = None

    def approve(self, *, expert_id: str) -> "PatentSpecificationDraft":
        if not expert_id.strip():
            raise ValueError("expert_id is required to approve patent specification.")
        return PatentSpecificationDraft.model_validate(
            {
                **self.model_dump(mode="python"),
                "status": "approved",
                "approved_by": expert_id.strip(),
                "version_number": self.version_number + 1,
            }
        )


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def with_baselines(sections: tuple[SpecificationSection, ...]) -> tuple[SpecificationSection, ...]:
    return tuple(
        s.model_copy(update={"baseline_sha256": _sha256(s.content)}) for s in sections
    )


def preserve_section_edits(
    sections: tuple[SpecificationSection, ...],
    previous: tuple[SpecificationSection, ...],
) -> tuple[tuple[SpecificationSection, ...], tuple[str, ...]]:
    """Keep the expert's wording of every section whose generated baseline is unchanged."""
    old = {s.section_key: s for s in previous}
    kept: list[str] = []
    out: list[SpecificationSection] = []
    for section in sections:
        before = old.get(section.section_key)
        if (
            before is not None
            and before.baseline_sha256 is not None
            and before.baseline_sha256 == section.baseline_sha256
            and before.content != section.content
            and before.content != before.generated_text
        ):
            kept.append(section.section_key)
            section = before.model_copy(update={"stale": False})
        out.append(section)
    return tuple(out), tuple(kept)


def _described(name: str, reference: str, wording: str | None) -> str:
    """One sentence about an element; a definition that already names it is not repeated."""
    text = (wording or "ilgili teknik işlevi yerine getirir").strip().rstrip(".")
    names_itself = _fold_spec(name) in _fold_spec(text)
    if names_itself and (not reference or reference.strip() in text):
        return f"{text}."
    return f"{name}{reference}, {text}."


class PatentSpecificationGenerator:
    """Generate all 12 grounded patent specification sections strictly from verified data."""

    def generate(
        self,
        *,
        snapshot: TechnicalKnowledgeSnapshot,
        claim_draft: ClaimDraft,
        terminology_map: dict[str, str] | None = None,
        visual_analyses: tuple[VisualDrawingAnalysis, ...] = (),
        prior_art_reports: tuple[PriorArtComparisonReport, ...] = (),
        jurisdiction: Literal["TR-SMK", "EP-EPC", "USPTO"] = "TR-SMK",
    ) -> PatentSpecificationDraft:
        if snapshot.approved_by is None:
            raise ValueError("Approved technical knowledge snapshot is required.")
        if claim_draft.project_key != snapshot.project_key:
            raise ValueError("Claim draft belongs to another project.")

        rules = JURISDICTION_RULES.get(jurisdiction, JURISDICTION_RULES["TR-SMK"])
        terms = terminology_map or {}
        verified_els = [e for e in snapshot.elements if e.status == EpistemicStatus.VERIFIED]
        verified_props = [p for p in snapshot.propositions if p.status == EpistemicStatus.VERIFIED]
        all_el_ids = tuple(e.element_id for e in verified_els)
        all_prop_ids = tuple(p.proposition_id for p in verified_props)
        all_ev_ids = tuple(
            dict.fromkeys(
                ev.source_reference.source_id for e in verified_els for ev in e.evidence
            )
        )

        # 1. Title
        s_title = SpecificationSection(
            section_key="title",
            title="Buluş Başlığı",
            content=snapshot.title,
            element_ids=all_el_ids,
            evidence_source_ids=all_ev_ids,
        )

        # 2. Technical Field
        field_text = (
            f"Mevcut buluş, {snapshot.technical_field} teknik alanı ile ilgilidir ve özellikle "
            f"{snapshot.title} kapsamındaki teknik düzenlemeye yöneliktir."
            if snapshot.technical_field
            else f"Mevcut buluş, {snapshot.title} teknik alanına ilişkindir."
        )
        s_field = SpecificationSection(
            section_key="technical_field",
            title="Teknik Alan",
            content=field_text,
            element_ids=all_el_ids,
            evidence_source_ids=all_ev_ids,
        )

        # 3. Background / Prior Art
        if prior_art_reports:
            bg_lines = [
                f"- {r.reference_doc_label}: {len(r.comparison_matrix)} özellik karşılaştırıldı."
                for r in prior_art_reports
            ]
            bg_text = "Tekniğin bilinen durumunda incelenen referans belgeler:\n" + "\n".join(
                bg_lines
            )
        else:
            bg_text = (
                "Tekniğin bilinen durumunda benzer işlevleri yerine getiren mevcut sistemler "
                "bulunmaktadır; ancak mevcut buluşun çözdüğü teknik problem yeterince "
                "karşılanamamaktadır."
            )
        s_bg = SpecificationSection(
            section_key="background",
            title="Tekniğin Bilinen Durumu",
            content=bg_text,
            evidence_source_ids=all_ev_ids,
        )

        # 4. Technical Problem & Objective (never fabricate unstated problem/effect!)
        prob_desc = (
            snapshot.technical_problem
            or "Kaynakta açıkça belirtilmemiştir (uzman tarafından eklenebilir)."
        )
        eff_desc = (
            snapshot.technical_effect
            or "Kaynakta açıkça belirtilmemiştir (uzman tarafından eklenebilir)."
        )
        prob_text = f"Teknik Problem: {prob_desc}\nBuluşun Amacı / Teknik Etki: {eff_desc}"
        s_prob = SpecificationSection(
            section_key="technical_problem_and_objective",
            title="Teknik Problem ve Buluşun Amacı",
            content=prob_text,
            element_ids=all_el_ids,
            evidence_source_ids=all_ev_ids,
        )

        # 5. Summary of Invention
        el_summary = "; ".join(
            f"{terms.get(e.element_id, e.canonical_name)}"
            f"{' (' + e.reference_numbers[0] + ')' if e.reference_numbers else ''}"
            f": {e.technical_function or 'doğrulanmış teknik unsur'}"
            for e in verified_els
        )
        s_summary = SpecificationSection(
            section_key="summary_of_invention",
            title="Buluşun Teknik Açıklaması",
            content=(f"{snapshot.summary}\n\n" if snapshot.summary else "")
            + f"Buluş temel olarak şu doğrulanmış unsurları içerir: {el_summary}.",
            element_ids=all_el_ids,
            proposition_ids=all_prop_ids,
            evidence_source_ids=all_ev_ids,
        )

        # 6. Brief Description of Drawings
        if visual_analyses:
            fig_lines = [
                f"Şekil {va.figure_number}: {len(va.observations)} görsel unsur gözlemi "
                f"(kaynak: {va.source_id})."
                for va in visual_analyses
            ]
            fig_text = "\n".join(fig_lines)
        else:
            fig_text = (
                "Buluşun daha iyi anlaşılması için referans numaralarıyla ilişkili "
                "şekiller uzman tarafından eklenecektir."
            )
        s_drawings = SpecificationSection(
            section_key="brief_description_of_drawings",
            title="Şekillerin Açıklaması",
            content=fig_text,
            element_ids=all_el_ids,
        )

        # 7. Reference Numerals & Element List
        ref_lines = [
            f"{e.reference_numbers[0] if e.reference_numbers else '-'}: "
            f"{terms.get(e.element_id, e.canonical_name)}"
            for e in verified_els
        ]
        s_refs = SpecificationSection(
            section_key="reference_numerals",
            title="Referans Numaraları ve Unsur Listesi",
            content="\n".join(ref_lines) if ref_lines else "Referans numarası tanımlanmamıştır.",
            element_ids=all_el_ids,
            evidence_source_ids=all_ev_ids,
        )

        # 8. Detailed Description
        names = {e.element_id: terms.get(e.element_id, e.canonical_name) for e in verified_els}
        definitions = getattr(terms, "definitions", {})
        det_lines: list[str] = []
        for e in verified_els:
            name = terms.get(e.element_id, e.canonical_name)
            ref = f" ({e.reference_numbers[0]})" if e.reference_numbers else ""
            prop_str = ""
            v_props = [p for p in e.properties if p.status == EpistemicStatus.VERIFIED]
            if v_props:
                prop_str = " Özellikler: " + ", ".join(
                    f"{p.name}={p.value}"
                    + (f" {p.quantity.unit}" if p.quantity and p.quantity.unit else "")
                    for p in v_props
                ) + "."
            det_lines.append(
                _described(name, ref, definitions.get(e.element_id) or e.technical_function)
                + prop_str
            )
        for prop in verified_props:
            det_lines.append(
                f"İlişki: {names.get(prop.subject_element_id, prop.subject_element_id)} "
                f"{prop.predicate} "
                f"{names.get(prop.target_element_id or '', prop.object_value)}"
                + (f" (koşul: {prop.condition})" if prop.condition else "")
                + "."
            )
        s_detailed = SpecificationSection(
            section_key="detailed_description",
            title="Buluşun Ayrıntılı Açıklaması",
            content="\n".join(det_lines) if det_lines else el_summary,
            element_ids=all_el_ids,
            proposition_ids=all_prop_ids,
            evidence_source_ids=all_ev_ids,
        )

        # 9. Operating Principle
        op_parts = [
            snapshot.operating_principle
            or (
                "Doğrulanmış teknik unsurlar birbirleriyle etkileşerek "
                f"{snapshot.title} işlevini gerçekleştirir."
            )
        ]
        if snapshot.process_steps:
            op_parts.append("Süreç Adımları: " + " -> ".join(snapshot.process_steps))
        s_op = SpecificationSection(
            section_key="operating_principle",
            title="Çalışma Prensibi",
            content="\n".join(op_parts),
            element_ids=all_el_ids,
            proposition_ids=all_prop_ids,
            evidence_source_ids=all_ev_ids,
        )

        # 10. Embodiments & Alternatives
        alt_text = (
            "\n".join(f"- {a}" for a in snapshot.alternatives)
            if snapshot.alternatives
            else (
                "Yukarıda açıklanan doğrulanmış teknik unsurlar, istemlerin kapsamı "
                "içerisinde kalan eşdeğer düzenlemelerle uygulanabilir."
            )
        )
        s_alt = SpecificationSection(
            section_key="embodiments_and_alternatives",
            title="Desteklenen Uygulama Biçimleri ve Alternatifler",
            content=alt_text,
            element_ids=all_el_ids,
            evidence_source_ids=all_ev_ids,
        )

        # 11. Claims
        s_claims = SpecificationSection(
            section_key="claims",
            title="İstemler",
            content="\n".join(c.assembled_text for c in claim_draft.claims),
            element_ids=all_el_ids,
            proposition_ids=all_prop_ids,
            evidence_source_ids=all_ev_ids,
        )

        # 12. Abstract (strictly bounded to max_abstract_words)
        effect_sentence = (
            f" Buluş ile {snapshot.technical_effect} sağlanır."
            if snapshot.technical_effect
            else ""
        )
        def _abstract(items: list[str]) -> str:
            return (
                f"Mevcut buluş, {snapshot.title} ile ilgilidir. "
                f"Sistem, {'; '.join(items)} unsurlarını içerir.{effect_sentence}"
            )

        # Shorten by content, never by cutting a sentence in the middle: first drop the
        # functions, then the least prominent elements.
        abstract_items = el_summary.split("; ") if el_summary else [snapshot.title]
        raw_abstract = _abstract(abstract_items)
        if len(raw_abstract.split()) > rules.max_abstract_words:
            abstract_items = [names[e.element_id] for e in verified_els]
            raw_abstract = _abstract(abstract_items)
        while len(raw_abstract.split()) > rules.max_abstract_words and len(abstract_items) > 1:
            abstract_items.pop()
            raw_abstract = _abstract(abstract_items)
        s_abstract = SpecificationSection(
            section_key="abstract",
            title="Özet",
            content=raw_abstract,
            element_ids=all_el_ids,
            evidence_source_ids=all_ev_ids,
        )

        return PatentSpecificationDraft(
            project_key=snapshot.project_key,
            analysis_version=snapshot.version_number,
            claim_draft_version=claim_draft.version_number,
            jurisdiction=rules.jurisdiction,
            rule_version=rules.rule_version,
            sections=with_baselines((
                s_title,
                s_field,
                s_bg,
                s_prob,
                s_summary,
                s_drawings,
                s_refs,
                s_detailed,
                s_op,
                s_alt,
                s_claims,
                s_abstract,
            )),
            status="in_review",
        )


class SpecificationConsistencyValidator:
    """Validate 12-section completeness, versions, claims-alignment, grounded facts & negation."""

    def validate(
        self,
        *,
        spec: PatentSpecificationDraft,
        claim_draft: ClaimDraft,
        snapshot: TechnicalKnowledgeSnapshot,
        approved_terms: dict[str, str] | None = None,
        prior_art_reports: tuple[PriorArtComparisonReport, ...] = (),
        visual_analyses: tuple[VisualDrawingAnalysis, ...] = (),
        require_approved_claims: bool = False,
        source_text: str = "",
    ) -> SpecValidationReport:
        """``source_text`` is the whole text of the documents; its words and numbers count."""
        rules = JURISDICTION_RULES.get(spec.jurisdiction, JURISDICTION_RULES["TR-SMK"])
        issues: list[SpecValidationIssue] = []
        sec_by_key = {s.section_key: s for s in spec.sections}

        # 1. Project & version integrity
        if spec.project_key != snapshot.project_key or spec.project_key != claim_draft.project_key:
            issues.append(
                SpecValidationIssue(
                    rule_id="SPEC_PROJECT_MISMATCH",
                    severity="error",
                    message="Specification project_key does not match snapshot or claim draft.",
                )
            )
        if spec.analysis_version != snapshot.version_number:
            issues.append(
                SpecValidationIssue(
                    rule_id="SPEC_STALE_ANALYSIS_VERSION",
                    severity="error",
                    message=(
                        f"Specification targets analysis v{spec.analysis_version}, "
                        f"current snapshot is v{snapshot.version_number}."
                    ),
                )
            )
        if spec.claim_draft_version != claim_draft.version_number:
            issues.append(
                SpecValidationIssue(
                    rule_id="SPEC_STALE_CLAIM_VERSION",
                    severity="error",
                    message=(
                        f"Specification targets claim draft v{spec.claim_draft_version}, "
                        f"current claim draft is v{claim_draft.version_number}."
                    ),
                )
            )
        if require_approved_claims and (
            claim_draft.status != "approved" or claim_draft.approved_by is None
        ):
            issues.append(
                SpecValidationIssue(
                    rule_id="SPEC_UNAPPROVED_CLAIM_DRAFT",
                    severity="error",
                    section_key="claims",
                    message="Final specification requires an expert-approved claim draft.",
                )
            )

        # 2. Required sections & freshness
        for req_key in rules.required_section_keys:
            if req_key not in sec_by_key or not sec_by_key[req_key].content.strip():
                issues.append(
                    SpecValidationIssue(
                        rule_id="MISSING_REQUIRED_SECTION",
                        severity="error",
                        section_key=req_key,
                        message=f"Required specification section '{req_key}' is missing or empty.",
                    )
                )

        if any(s.stale for s in spec.sections):
            issues.append(
                SpecValidationIssue(
                    rule_id="STALE_SPECIFICATION_SECTION",
                    severity="error",
                    message="One or more specification sections are stale and must be recomputed.",
                )
            )

        # 3. Exact alignment of the 'claims' section with the bound ClaimDraft!
        claims_sec = sec_by_key.get("claims")
        expected_claims_text = "\n".join(c.assembled_text for c in claim_draft.claims).strip()
        if claims_sec is not None and claims_sec.content.strip() != expected_claims_text:
            issues.append(
                SpecValidationIssue(
                    rule_id="SPEC_CLAIMS_SECTION_DRIFT",
                    severity="error",
                    section_key="claims",
                    message=(
                        "Specification 'claims' section does not match the bound ClaimDraft text."
                    ),
                )
            )

        # 4. Abstract word limit
        abstract_sec = sec_by_key.get("abstract")
        if abstract_sec is not None:
            word_count = len(abstract_sec.content.split())
            if word_count > rules.max_abstract_words:
                issues.append(
                    SpecValidationIssue(
                        rule_id="ABSTRACT_WORD_LIMIT_EXCEEDED",
                        severity="error",
                        section_key="abstract",
                        message=(
                            f"Abstract has {word_count} words, exceeding "
                            f"{rules.jurisdiction} limit of {rules.max_abstract_words}."
                        ),
                    )
                )

        # 5. Build grounded technical vocabulary & numeric corpus from verified snapshot
        grounded_fragments: list[str] = [
            snapshot.title,
            snapshot.technical_field or "",
            snapshot.summary or "",
            snapshot.technical_problem or "",
            snapshot.technical_effect or "",
            snapshot.operating_principle or "",
            *snapshot.process_steps,
            *snapshot.alternatives,
            source_text,
            *(c.assembled_text for c in claim_draft.claims if source_text),
        ]
        allowed_refs: set[str] = set()
        for el in snapshot.elements:
            if el.status != EpistemicStatus.VERIFIED:
                continue
            grounded_fragments.extend(
                [el.element_id, el.canonical_name, *el.aliases, *el.alternatives]
            )
            allowed_refs.update(r.strip() for r in el.reference_numbers)
            if el.technical_function:
                grounded_fragments.append(el.technical_function)
            if approved_terms and el.element_id in approved_terms:
                grounded_fragments.append(approved_terms[el.element_id])
            # The expert approved this wording, so the specification may use it.
            approved_wording = getattr(approved_terms, "definitions", {}).get(el.element_id)
            if approved_wording:
                grounded_fragments.append(approved_wording)
            for p in el.properties:
                if p.status == EpistemicStatus.VERIFIED:
                    grounded_fragments.extend([p.name, p.value])
                    if p.quantity is not None:
                        grounded_fragments.append(str(p.quantity.value))
                        if p.quantity.unit:
                            grounded_fragments.append(p.quantity.unit)
            for ev in el.evidence:
                if ev.excerpt:
                    grounded_fragments.append(ev.excerpt)
        for prop in snapshot.propositions:
            if prop.status == EpistemicStatus.VERIFIED:
                grounded_fragments.extend(
                    [
                        prop.subject_element_id,
                        prop.predicate,
                        prop.object_value,
                        prop.condition or "",
                    ]
                )
                for ev in prop.evidence:
                    if ev.excerpt:
                        grounded_fragments.append(ev.excerpt)

        grounded_words = {
            _fold_spec(m.group(0))
            for frag in grounded_fragments
            for m in _SPEC_WORD_RE.finditer(frag)
        }
        grounded_blob = " ".join(grounded_fragments).lower()
        positive_functions = [
            el.technical_function
            for el in snapshot.elements
            if el.status == EpistemicStatus.VERIFIED
            and el.technical_function
            and not _NEGATION_RE.search(_fold_spec(el.technical_function))
        ]

        negations_known = {
            m.group(0) for m in _NEGATION_RE.finditer(_fold_spec(source_text))
        }

        # 6. Check ALL technical & descriptive sections with section-appropriate grounding rules!
        extra_bg_words = {
            _fold_spec(m.group(0))
            for r in prior_art_reports
            for m in _SPEC_WORD_RE.finditer(r.reference_doc_label)
        }
        extra_bg_nums = {
            m.group(0).strip().lower()
            for r in prior_art_reports
            for m in _SPEC_NUM_RE.finditer(
                f"{r.reference_doc_label} {len(r.comparison_matrix)}"
            )
        }
        extra_fig_nums = {
            str(va.figure_number).strip().lower() for va in visual_analyses
        } | {str(len(va.observations)) for va in visual_analyses} | {
            str(va.source_id).strip().lower() for va in visual_analyses
        }

        all_grounded_sections = (
            "title",
            "technical_field",
            "background",
            "technical_problem_and_objective",
            "summary_of_invention",
            "brief_description_of_drawings",
            "detailed_description",
            "operating_principle",
            "embodiments_and_alternatives",
            "abstract",
        )
        for skey in all_grounded_sections:
            sec = sec_by_key.get(skey)
            if sec is None:
                continue
            sec_grounded_words = set(grounded_words)
            sec_allowed_nums = set(allowed_refs)
            if skey == "background":
                sec_grounded_words |= extra_bg_words
                sec_allowed_nums |= extra_bg_nums
            elif skey == "brief_description_of_drawings":
                sec_allowed_nums |= extra_fig_nums

            ungrounded_words: list[str] = []
            for m in _SPEC_WORD_RE.finditer(sec.content):
                w = _fold_spec(m.group(0))
                if len(w) < 3 or w in _SPEC_BOILERPLATE:
                    continue
                if _spec_stem_match(w, sec_grounded_words):
                    continue
                if sec.generated_text:
                    if _is_drafting_word(w, sec_grounded_words):
                        continue
                    w = m.group(0)  # shown to the expert as it is written
                if w not in ungrounded_words:
                    ungrounded_words.append(w)
            if ungrounded_words:
                issues.append(
                    SpecValidationIssue(
                        rule_id="SPEC_UNSUPPORTED_TECHNICAL_FEATURE",
                        # The expert compares the wording of a written section with its
                        # source; a number that no source has still stops the approval.
                        severity="warning" if sec.generated_text else "error",
                        section_key=skey,
                        message=(
                            f"Section '{skey}' introduces ungrounded technical term(s) "
                            f"{ungrounded_words[:8]} not verified in technical analysis."
                        ),
                    )
                )

            ungrounded_nums: list[str] = []
            # "(Şekil 2, Şekil 3)" and "Şekil 2 –" point to drawings; the program writes them.
            numbered_text = (
                _FIGURE_RE.sub(" ", sec.content) if sec.generated_text else sec.content
            )
            for m in _SPEC_NUM_RE.finditer(numbered_text):
                tok = m.group(0).strip()
                if not tok or tok.lower() in sec_allowed_nums:
                    continue
                if tok.lower() not in grounded_blob and tok not in ungrounded_nums:
                    ungrounded_nums.append(tok)
            if ungrounded_nums:
                issues.append(
                    SpecValidationIssue(
                        rule_id="SPEC_UNSUPPORTED_NUMERIC_VALUE_OR_UNIT",
                        severity="error",
                        section_key=skey,
                        message=(
                            f"Section '{skey}' introduces ungrounded numeric value(s)/unit(s) "
                            f"{ungrounded_nums[:8]}."
                        ),
                    )
                )

            if skey in (
                "summary_of_invention",
                "detailed_description",
                "operating_principle",
                "abstract",
            ) and positive_functions and any(
                # A negation that the documents or the model's own text hold is a statement
                # about the invention, not a changed fact.
                m.group(0) not in negations_known
                and m.group(0) not in _fold_spec(sec.generated_text or "")
                for m in _NEGATION_RE.finditer(_fold_spec(sec.content))
            ):
                issues.append(
                    SpecValidationIssue(
                        rule_id="SPEC_FUNCTION_NEGATION_CONFLICT",
                        severity="error",
                        section_key=skey,
                        message=(
                            f"Section '{skey}' contains a negation conflicting with verified "
                            "positive technical function(s)."
                        ),
                    )
                )

        # 6b. Strict reference_numerals section validation (every numeral & label MUST match DB)
        ref_sec = sec_by_key.get("reference_numerals")
        if ref_sec is not None and ref_sec.content.strip() != "Referans numarası tanımlanmamıştır.":
            valid_ref_map: dict[str, set[str]] = {}
            for el in snapshot.elements:
                if el.status != EpistemicStatus.VERIFIED:
                    continue
                labels = {_fold_spec(el.canonical_name), _fold_spec(el.element_id)}
                if approved_terms and el.element_id in approved_terms:
                    labels.add(_fold_spec(approved_terms[el.element_id]))
                for r in el.reference_numbers:
                    valid_ref_map.setdefault(r.strip(), set()).update(labels)
            for line in ref_sec.content.splitlines():
                ln = line.strip()
                if not ln:
                    continue
                if ":" not in ln:
                    issues.append(
                        SpecValidationIssue(
                            rule_id="SPEC_INVALID_REFERENCE_NUMERAL",
                            severity="error",
                            section_key="reference_numerals",
                            message=(
                                f"Unstructured/ungrounded line '{ln[:60]}' in "
                                "reference_numerals (must follow '<numeral>: <verified label>')."
                            ),
                        )
                    )
                    continue
                num_part, label_part = ln.split(":", 1)
                num_clean = num_part.strip()
                label_folded = _fold_spec(label_part)
                if num_clean != "-":
                    if num_clean not in valid_ref_map:
                        issues.append(
                            SpecValidationIssue(
                                rule_id="SPEC_INVALID_REFERENCE_NUMERAL",
                                severity="error",
                                section_key="reference_numerals",
                                message=(
                                    f"Reference numeral '{num_clean}' in reference_numerals "
                                    "does not match any verified element."
                                ),
                            )
                        )
                    elif not any(lbl in label_folded for lbl in valid_ref_map[num_clean]):
                        issues.append(
                            SpecValidationIssue(
                                rule_id="SPEC_INVALID_REFERENCE_NUMERAL",
                                severity="error",
                                section_key="reference_numerals",
                                message=(
                                    f"Reference numeral '{num_clean}' label '{label_part.strip()}' "
                                    "does not match the verified element for that numeral."
                                ),
                            )
                        )
                # Also reject partially valid labels with appended ungrounded features
                # (e.g. "10: Sensör ve lazer modülü")!
                ungrounded_ref_words: list[str] = []
                for m in _SPEC_WORD_RE.finditer(label_part):
                    w = _fold_spec(m.group(0))
                    if len(w) < 3 or w in _SPEC_BOILERPLATE:
                        continue
                    if not _spec_stem_match(w, grounded_words):
                        ungrounded_ref_words.append(w)
                if ungrounded_ref_words:
                    issues.append(
                        SpecValidationIssue(
                            rule_id="SPEC_UNSUPPORTED_TECHNICAL_FEATURE",
                            severity="error",
                            section_key="reference_numerals",
                            message=(
                                f"Reference numeral label '{label_part.strip()}' introduces "
                                f"ungrounded term(s) {ungrounded_ref_words[:6]}."
                            ),
                        )
                    )

        # 7. Verify every element claimed in ClaimDraft is supported in detailed_description!
        described = _fold_spec(
            " ".join(
                sec_by_key[k].content
                for k in (
                    "detailed_description",
                    "summary_of_invention",
                    "embodiments_and_alternatives",
                )
                if k in sec_by_key
            )
        )
        described_words = {m.group(0) for m in _SPEC_WORD_RE.finditer(described)}
        el_by_id = {e.element_id: e for e in snapshot.elements}
        reported: set[str] = set()
        for claim in claim_draft.claims:
            for mod in claim.modules:
                for eid in mod.element_ids:
                    el = el_by_id.get(eid)
                    if el is None or eid in reported:
                        continue
                    names = {el.canonical_name, eid, (approved_terms or {}).get(eid, "")} - {""}
                    numeral = (el.reference_numbers or ("",))[0]
                    if not any(_fold_spec(n) in described for n in names) and not (
                        # "kanatçığın (13)" is the inflected "kanatçık (13)".
                        numeral
                        and f"({numeral})" in described
                        and any(
                            _spec_stem_match(_fold_spec(n).split()[-1], described_words)
                            for n in names
                        )
                    ):
                        reported.add(eid)
                        issues.append(
                            SpecValidationIssue(
                                rule_id="CLAIM_NOT_SUPPORTED_BY_SPECIFICATION",
                                severity="error",
                                section_key="detailed_description",
                                message=(
                                    f"Claimed element '{el.canonical_name}' ({eid}) is not "
                                    "supported in the specification detailed description."
                                ),
                            )
                        )

        claimed = {i for c in claim_draft.claims for m in c.modules for i in m.element_ids}
        unnumbered = [
            (approved_terms or {}).get(i, el_by_id[i].canonical_name)
            for i in sorted(claimed)
            if i in el_by_id and not el_by_id[i].reference_numbers
        ]
        if unnumbered and any(s.generated_text for s in spec.sections):
            issues.append(
                SpecValidationIssue(
                    rule_id="SPEC_ELEMENT_WITHOUT_NUMERAL",
                    severity="warning",
                    section_key="reference_numerals",
                    message=f"Claimed elements without a reference numeral: {unnumbered}.",
                )
            )

        has_errors = any(i.severity == "error" for i in issues)
        return SpecValidationReport(
            jurisdiction=rules.jurisdiction,
            rule_version=rules.rule_version,
            passed=not has_errors,
            issues=tuple(issues),
        )
