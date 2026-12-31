"""Deterministic claim validation and context-grounded LLM critic (Package H / DEV-038–039)."""

import re
from collections.abc import Mapping
from typing import Literal

from packages.domain.base import DomainModel
from packages.drafting.claims import (
    ClaimDraft,
    ClaimModule,
    ProtectionStrategy,
    ProtectionTarget,
)
from packages.governance.security import DataClassification
from packages.knowledge.representation import (
    EpistemicStatus,
    QualifiedProposition,
    TechnicalKnowledgeSnapshot,
    UniversalElement,
    check_element_claim_eligibility,
    check_proposition_claim_eligibility,
)
from packages.models.llm_gateway import LLMGateway, LLMRequest
from packages.prompts import load_prompt

_WORD_RE = re.compile(r"[a-zçğıöşüA-ZÇĞİÖŞÜ]+")

# Standard Turkish/English patent claim drafting connectors & linguistic boilerplate
# that may be used in wording edits without introducing a new technical feature.
_DRAFTING_CONNECTORS: frozenset[str] = frozenset(
    {
        "bir",
        "ve",
        "veya",
        "ile",
        "için",
        "olarak",
        "üzere",
        "yapılandırılmış",
        "olan",
        "göre",
        "karakterize",
        "edilir",
        "içeren",
        "içermesi",
        "aşağıdakileri",
        "istem",
        "birim",
        "birimi",
        "yapı",
        "yapısı",
        "eleman",
        "elemanı",
        "unsur",
        "unsuru",
        "şekilde",
        "biçimde",
        "olup",
        "ayrıca",
        "daha",
        "az",
        "sahip",
        "bulunan",
        "yer",
        "alan",
        "edilen",
        "eden",
        "arasındaki",
        "bağlantı",
        "koşul",
        "yapan",
        "sağlayan",
        "üzerinde",
        "üzerine",
        "tarafından",
        "gibi",
        "şeklinde",
        "sistem",
        "sistemi",
        "cihaz",
        "cihazı",
        "etkin",
        "uygun",
        "belirli",
        "ilgili",
        "mevcut",
        "söz",
        "konusu",
        "herhangi",
        "içerisinde",
        "içinde",
        "arasında",
        "olanak",
        "vasıtasıyla",
        "özelliğine",
        "birden",
        "fazla",
        "kalacak",
        "and",
        "or",
        "with",
        "for",
        "the",
        "that",
        "configured",
        "comprising",
        "wherein",
        "unit",
        "system",
        "device",
        "member",
        "element",
        "means",
        "further",
        "adapted",
        "having",
    }
)


_TR_FOLD_TABLE = str.maketrans("çğıöşü", "cgiosu")


def _norm_tr(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower().translate(_TR_FOLD_TABLE)


def _extract_words(text: str) -> list[str]:
    return [_norm_tr(m.group(0)) for m in _WORD_RE.finditer(text)]


_TR_INFLECTION_SUFFIXES = (
    "umu",
    "umi",
    "unu",
    "ini",
    "en",
    "an",
    "er",
    "ar",
    "um",
    "me",
    "ma",
    "ci",
    "si",
    "li",
    "lu",
)


def _strip_tr_suffix(word: str) -> str:
    for suf in _TR_INFLECTION_SUFFIXES:
        if len(word) - len(suf) >= 3 and word.endswith(suf):
            return word[: -len(suf)]
    return word


def _stem_match(word: str, grounded_words: set[str]) -> bool:
    if word in grounded_words:
        return True
    w_root = _strip_tr_suffix(word)
    # Turkish agglutinative stem match (4-char prefix or stripped 3+ char root)
    for g in grounded_words:
        if len(word) >= 4 and len(g) >= 4 and word[:4] == g[:4]:
            return True
        if len(w_root) >= 3 and w_root == _strip_tr_suffix(g):
            return True
    return False


_DRAFTING_CONNECTORS_FOLDED: frozenset[str] = frozenset(
    _norm_tr(w) for w in _DRAFTING_CONNECTORS
)


def _definition(approved_terms: dict[str, str] | None, element_id: str) -> str:
    """Definition the expert approved together with the term; claims may use its wording."""
    return str(getattr(approved_terms, "definitions", {}).get(element_id, ""))


def _find_ungrounded_module_terms(
    mod: ClaimModule,
    *,
    el_by_id: dict[str, UniversalElement],
    prop_by_id: dict[str, QualifiedProposition],
    approved_terms: dict[str, str] | None,
    planned: tuple[ProtectionTarget, ...] = (),
) -> list[str]:
    """Return substantive words in mod.text not grounded in referenced verified facts.

    A claim of an approved plan may also use the features of the plan with the sentences they
    rest on, and the approved names and definitions of the other elements it speaks of.
    """
    grounded_fragments: list[str] = []
    for target in planned:
        for feature in target.features:
            grounded_fragments.extend((feature.text, *feature.quotes))
    if any(t.features for t in planned):
        for eid, el in el_by_id.items():
            grounded_fragments.append((approved_terms or {}).get(eid, el.canonical_name))
            grounded_fragments.append(_definition(approved_terms, eid))
    for eid in mod.element_ids:
        el = el_by_id.get(eid)
        if el is None:
            continue
        grounded_fragments.append(el.canonical_name)
        grounded_fragments.extend((*el.aliases, *el.alternatives))
        if el.technical_function:
            grounded_fragments.append(el.technical_function)
        for p in el.properties:
            if p.status == EpistemicStatus.VERIFIED:
                grounded_fragments.extend([p.name, p.value])
                if p.quantity is not None and p.quantity.unit:
                    grounded_fragments.append(p.quantity.unit)
                if p.condition:
                    grounded_fragments.append(p.condition)
        for ev in el.evidence:
            if ev.excerpt:
                grounded_fragments.append(ev.excerpt)
        if approved_terms and eid in approved_terms:
            grounded_fragments.append(approved_terms[eid])
            grounded_fragments.append(_definition(approved_terms, eid))

    for pid in mod.proposition_ids:
        prop = prop_by_id.get(pid)
        if prop is None:
            continue
        grounded_fragments.extend([prop.predicate, prop.object_value])
        if prop.condition:
            grounded_fragments.append(prop.condition)
        for ev in prop.evidence:
            if ev.excerpt:
                grounded_fragments.append(ev.excerpt)

    grounded_fragments.extend(mod.process_steps)

    grounded_words = set()
    for frag in grounded_fragments:
        grounded_words.update(_extract_words(frag))

    ungrounded: list[str] = []
    for word in _extract_words(mod.text):
        if len(word) < 3 or word in _DRAFTING_CONNECTORS_FOLDED:
            continue
        if not _stem_match(word, grounded_words):
            if word not in ungrounded:
                ungrounded.append(word)
    return ungrounded


# What the program writes after the technical body of a claim.
_CLOSING_RE = re.compile(
    r"(?:islem adimlari )?ile karakterize edilen "
    r"(?:(?:istem \d+[^.]*?'[dt][ea]ki|yukaridaki istemlerden herhangi birindeki) gibi )?"
    r"(?:bir )?(.+?)(?: icin bir yontem)?\.?"
)

_NUMERIC_EXPR_RE = re.compile(
    r"(?:±\s*)?\d+(?:[.,]\d+)?\s*(?:°c|°f|k|mm|cm|m|nm|µm|um|bar|pa|kpa|mpa|hz|khz|mhz|ghz|v|mv|a|ma|w|kw|%|rpm|ms|s)?"
    r"(?![a-zçğıöşü])",
    re.IGNORECASE,
)


def _find_ungrounded_numerics(
    mod: ClaimModule,
    *,
    el_by_id: dict[str, UniversalElement],
    prop_by_id: dict[str, QualifiedProposition],
    approved_terms: dict[str, str] | None = None,
    planned: tuple[ProtectionTarget, ...] = (),
) -> list[str]:
    """Detect numeric values or measurement units in mod.text not grounded in verified facts."""
    allowed_refs: set[str] = set()
    grounded_blob_parts: list[str] = []
    for target in planned:
        for feature in target.features:
            grounded_blob_parts.extend((feature.text, *feature.quotes))
    if any(t.features for t in planned):
        # "dişlinin (5)": a planned claim names the elements of the claims above it.
        numerals = {n.strip() for e in el_by_id.values() for n in e.reference_numbers}
        allowed_refs.update(n for n in numerals if f"({n})" in mod.text)
    for eid in mod.element_ids:
        el = el_by_id.get(eid)
        if el is None:
            continue
        allowed_refs.update(r.strip() for r in el.reference_numbers)
        grounded_blob_parts.append(_definition(approved_terms, eid))
        if el.technical_function:
            grounded_blob_parts.append(el.technical_function)
        for p in el.properties:
            if p.status == EpistemicStatus.VERIFIED:
                grounded_blob_parts.extend([p.name, p.value])
                if p.quantity is not None:
                    grounded_blob_parts.append(str(p.quantity.value))
                    if p.quantity.unit:
                        grounded_blob_parts.append(p.quantity.unit)
        for ev in el.evidence:
            if ev.excerpt:
                grounded_blob_parts.append(ev.excerpt)
    for pid in mod.proposition_ids:
        prop = prop_by_id.get(pid)
        if prop is None:
            continue
        grounded_blob_parts.extend([prop.predicate, prop.object_value])
        if prop.unit:
            grounded_blob_parts.append(prop.unit)
        for ev in prop.evidence:
            if ev.excerpt:
                grounded_blob_parts.append(ev.excerpt)

    grounded_blob_parts.extend(mod.process_steps)

    grounded_blob = " ".join(grounded_blob_parts).lower()
    ungrounded: list[str] = []
    for m in _NUMERIC_EXPR_RE.finditer(mod.text):
        token = m.group(0).strip()
        if not token:
            continue
        # Allow verified reference numerals like (10)
        if token in allowed_refs:
            continue
        if token.lower() not in grounded_blob:
            if token not in ungrounded:
                ungrounded.append(token)
    return ungrounded


def _find_negated_fact_misuse(
    mod: ClaimModule,
    snapshot: TechnicalKnowledgeSnapshot,
) -> list[str]:
    """Flag positive claim usage of a technical value marked NEGATED for the same element."""
    mod_norm = _norm_tr(mod.text)
    violations: list[str] = []
    for prop in snapshot.propositions:
        if prop.status != EpistemicStatus.NEGATED:
            continue
        if prop.subject_element_id not in mod.element_ids:
            continue
        neg_val = _norm_tr(prop.object_value).strip()
        if len(neg_val) >= 3 and neg_val in mod_norm:
            # Allow only if explicitly negated in claim text ("içermeyen", "olmayan", "without")
            if not any(
                marker in mod_norm
                for marker in ("icermeyen", "olmayan", "haric", "without", "free of")
            ):
                violations.append(
                    f"Negated fact '{prop.predicate}={prop.object_value}' "
                    f"(prop '{prop.proposition_id}') appears positively in "
                    f"module '{mod.module_id}'."
                )
    return violations


class ValidationIssue(DomainModel):
    rule_id: str
    severity: Literal["error", "warning"]
    claim_id: str | None = None
    message: str
    source: Literal["deterministic_rule"] = "deterministic_rule"


class DeterministicValidationReport(DomainModel):
    rule_set_version: str = "2"
    passed: bool
    issues: tuple[ValidationIssue, ...] = ()


class CriticSuggestion(DomainModel):
    claim_id: str
    category: Literal[
        "semantic_drift",
        "unsupported_feature",
        "ambiguity",
        "terminology_mismatch",
        "strategy_alignment",
    ]
    suggestion: str
    rationale: str | None = None
    evidence_refs: tuple[str, ...] = ()
    requires_expert_review: Literal[True] = True
    source: Literal["llm_critic"] = "llm_critic"


class CriticOutput(DomainModel):
    suggestions: tuple[CriticSuggestion, ...] = ()


def _claim_tree_issues(
    draft: ClaimDraft,
    targets: Mapping[str, ProtectionTarget],
    el_by_id: Mapping[str, UniversalElement],
) -> list[ValidationIssue]:
    """What only shows when a claim is read together with the claims above it."""
    issues: list[ValidationIssue] = []
    by_id = {c.claim_id: c for c in draft.claims}
    brought = {c.claim_id: {e for m in c.modules for e in m.element_ids} for c in draft.claims}
    groups = {
        c.claim_id: {
            targets[t].alternative_group
            for m in c.modules
            for t in m.target_ids
            if t in targets and targets[t].alternative_group
        }
        for c in draft.claims
    }
    subjects = {t.subject_element_id for t in targets.values()}
    numbers = {
        n.strip(): e.element_id for e in el_by_id.values() for n in e.reference_numbers[:1]
    }
    bodies: dict[str, int] = {}
    for claim in draft.claims:
        paths = draft.dependency_paths(claim.claim_id)
        # An element counts as introduced only when every way up to the first claim has it.
        known = set.intersection(*(set().union(*(brought[c] for c in p)) for p in paths))
        cited = {
            numbers[n]
            for m in claim.modules
            for n in re.findall(r"\(([^()\s]{1,6})\)", m.text)
            if n in numbers
        }
        unknown = sorted(
            el_by_id[e].canonical_name for e in cited - known if e not in subjects
        )
        if unknown:
            issues.append(
                ValidationIssue(
                    rule_id="ELEMENT_NOT_INTRODUCED",
                    severity="warning",
                    claim_id=claim.claim_id,
                    message=f"Elements used before any claim above introduces them: {unknown}.",
                )
            )
        above = {c for p in paths for c in p} - {claim.claim_id}
        if groups[claim.claim_id] & set().union(*(groups[c] for c in above), set()):
            issues.append(
                ValidationIssue(
                    rule_id="ALTERNATIVES_CHAINED",
                    severity="error",
                    claim_id=claim.claim_id,
                    message="An alternative depends on another alternative of the same group.",
                )
            )
        parents = tuple(sorted(by_id[c].claim_number for c in claim.depends_on_claim_ids))
        body = _norm_tr(f"{parents}{' '.join(m.text for m in claim.modules)}")
        if body in bodies:
            issues.append(
                ValidationIssue(
                    rule_id="DUPLICATE_CLAIM",
                    severity="error",
                    claim_id=claim.claim_id,
                    message=f"Says the same as claim {bodies[body]}.",
                )
            )
        bodies.setdefault(body, claim.claim_number)
    return issues


class DeterministicClaimValidator:
    """Rule-based claim validator strictly separated from LLM critic."""

    RULE_SET_VERSION = "3"

    def validate(
        self,
        *,
        draft: ClaimDraft,
        snapshot: TechnicalKnowledgeSnapshot,
        strategy: ProtectionStrategy | None = None,
        approved_terms: dict[str, str] | None = None,
        stale_node_keys: tuple[str, ...] = (),
    ) -> DeterministicValidationReport:
        issues: list[ValidationIssue] = []
        el_by_id = {e.element_id: e for e in snapshot.elements}
        prop_by_id = {p.proposition_id: p for p in snapshot.propositions}
        targets = {t.target_id: t for t in strategy.targets} if strategy else {}

        # 1. Project & version integrity
        if draft.project_key != snapshot.project_key:
            issues.append(
                ValidationIssue(
                    rule_id="PROJECT_KEY_MISMATCH",
                    severity="error",
                    message="Claim draft project_key does not match knowledge snapshot.",
                )
            )
        if draft.analysis_version != snapshot.version_number:
            issues.append(
                ValidationIssue(
                    rule_id="STALE_ANALYSIS_VERSION",
                    severity="error",
                    message=(
                        f"Draft targets analysis v{draft.analysis_version}, "
                        f"current snapshot is v{snapshot.version_number}."
                    ),
                )
            )
        if strategy is not None:
            if strategy.project_key != draft.project_key:
                issues.append(
                    ValidationIssue(
                        rule_id="STRATEGY_PROJECT_MISMATCH",
                        severity="error",
                        message="Protection strategy belongs to another project.",
                    )
                )
            if strategy.status != "approved" or strategy.approved_by is None:
                issues.append(
                    ValidationIssue(
                        rule_id="UNAPPROVED_PROTECTION_STRATEGY",
                        severity="error",
                        message="Protection strategy has not been approved by an expert.",
                    )
                )
            if strategy.version_number != draft.strategy_version:
                issues.append(
                    ValidationIssue(
                        rule_id="STALE_STRATEGY_VERSION",
                        severity="error",
                        message="Draft strategy_version does not match current strategy.",
                    )
                )

        if stale_node_keys:
            issues.append(
                ValidationIssue(
                    rule_id="STALE_DOWNSTREAM_OUTPUTS",
                    severity="error",
                    message=f"Stale upstream/downstream outputs detected: {list(stale_node_keys)}.",
                )
            )

        # 2. Approved technical knowledge check
        if snapshot.approved_by is None:
            issues.append(
                ValidationIssue(
                    rule_id="UNAPPROVED_KNOWLEDGE_SNAPSHOT",
                    severity="error",
                    message="Technical knowledge snapshot has not been approved by an expert.",
                )
            )

        # 3. Sequential claim numbering (1..N)
        expected_numbers = list(range(1, len(draft.claims) + 1))
        actual_numbers = [c.claim_number for c in draft.claims]
        if actual_numbers != expected_numbers:
            issues.append(
                ValidationIssue(
                    rule_id="CLAIM_NUMBERING_NON_SEQUENTIAL",
                    severity="error",
                    message=(
                        f"Claim numbers {actual_numbers} must be sequential "
                        f"1..{len(draft.claims)}."
                    ),
                )
            )

        # 4. Per-claim reference, eligibility, module↔full-text alignment, and multi-path checks
        for claim in draft.claims:
            # Verify full assembled text does not contain unsupported appended technical features
            # beyond approved module texts and standard claim preamble/connector boilerplate.
            combined_modules = _norm_tr(
                " ".join(", ".join(m.text.strip().rstrip(".") for m in claim.modules).split())
            )
            assembled_norm = _norm_tr(" ".join(claim.assembled_text.split()))
            if combined_modules not in assembled_norm:
                issues.append(
                    ValidationIssue(
                        rule_id="MODULE_TEXT_DRIFT",
                        severity="error",
                        claim_id=claim.claim_id,
                        message="Assembled claim text does not match approved module sequence.",
                    )
                )
            else:
                idx_pos = assembled_norm.find(combined_modules)
                trailing = assembled_norm[idx_pos + len(combined_modules) :].strip()
                subject = _norm_tr(claim.subject or snapshot.title)
                closing = _CLOSING_RE.fullmatch(trailing)
                if trailing not in ("", ".") and not (
                    closing and closing[1].strip() == re.sub(r"^bir\s+", "", subject).strip()
                ):
                    issues.append(
                        ValidationIssue(
                            rule_id="UNSUPPORTED_CLAIM_TEXT",
                            severity="error",
                            claim_id=claim.claim_id,
                            message=(
                                "Claim contains unsupported text outside approved modules: "
                                f"'{trailing[:80]}'."
                            ),
                        )
                    )

            if (
                claim.category == "method"
                and claim.is_independent
                and not any(m.process_steps for m in claim.modules)
            ):
                issues.append(
                    ValidationIssue(
                        rule_id="METHOD_CLAIM_WITHOUT_STEPS",
                        severity="error",
                        claim_id=claim.claim_id,
                        message="An independent method claim must recite verified process steps.",
                    )
                )

            for mod in claim.modules:
                planned = tuple(targets[t] for t in mod.target_ids if t in targets)
                unknown_steps = [p for p in mod.process_steps if p not in snapshot.process_steps]
                if unknown_steps:
                    issues.append(
                        ValidationIssue(
                            rule_id="UNKNOWN_PROCESS_STEP",
                            severity="error",
                            claim_id=claim.claim_id,
                            message=(
                                f"Module '{mod.module_id}' uses process steps that are not in "
                                "the approved analysis."
                            ),
                        )
                    )
                if not mod.element_ids and not mod.proposition_ids and not mod.process_steps:
                    issues.append(
                        ValidationIssue(
                            rule_id="UNGROUNDED_CLAIM_MODULE",
                            severity="error",
                            claim_id=claim.claim_id,
                            message=(
                                f"Module '{mod.module_id}' has no linked technical element "
                                "or proposition."
                            ),
                        )
                    )
                else:
                    ungrounded_terms = _find_ungrounded_module_terms(
                        mod,
                        el_by_id=el_by_id,
                        prop_by_id=prop_by_id,
                        approved_terms=approved_terms,
                        planned=planned,
                    )
                    proposed = set(_extract_words(mod.generated_text or ""))
                    chosen = [w for w in ungrounded_terms if w in proposed]
                    ungrounded_terms = [w for w in ungrounded_terms if w not in proposed]
                    if chosen:
                        # A drafting word of the model: the expert compares it with the source.
                        issues.append(
                            ValidationIssue(
                                rule_id="WORDING_NOT_IN_SOURCES",
                                severity="warning",
                                claim_id=claim.claim_id,
                                message=f"Words not found in the approved sources: {chosen}.",
                            )
                        )
                    if ungrounded_terms:
                        issues.append(
                            ValidationIssue(
                                rule_id="UNSUPPORTED_MODULE_TECHNICAL_FEATURE",
                                severity="error",
                                claim_id=claim.claim_id,
                                message=(
                                    f"Module '{mod.module_id}' introduces unverified technical "
                                    f"feature(s) {ungrounded_terms} not grounded in approved "
                                    "technical analysis. Add and approve them in Technical "
                                    "Analysis before claiming."
                                ),
                            )
                        )
                    ungrounded_nums = _find_ungrounded_numerics(
                        mod,
                        el_by_id=el_by_id,
                        prop_by_id=prop_by_id,
                        approved_terms=approved_terms,
                        planned=planned,
                    )
                    if ungrounded_nums:
                        issues.append(
                            ValidationIssue(
                                rule_id="UNSUPPORTED_NUMERIC_VALUE_OR_UNIT",
                                severity="error",
                                claim_id=claim.claim_id,
                                message=(
                                    f"Module '{mod.module_id}' introduces ungrounded numeric "
                                    f"value(s)/unit(s) {ungrounded_nums} not verified in "
                                    "technical analysis."
                                ),
                            )
                        )
                    for neg_err in _find_negated_fact_misuse(mod, snapshot):
                        issues.append(
                            ValidationIssue(
                                rule_id="NEGATED_FACT_MISUSE",
                                severity="error",
                                claim_id=claim.claim_id,
                                message=neg_err,
                            )
                        )

                for eid in mod.element_ids:
                    el = el_by_id.get(eid)
                    if el is None:
                        issues.append(
                            ValidationIssue(
                                rule_id="UNKNOWN_ELEMENT_REFERENCE",
                                severity="error",
                                claim_id=claim.claim_id,
                                message=(
                                    f"Module '{mod.module_id}' references unknown "
                                    f"element '{eid}'."
                                ),
                            )
                        )
                        continue
                    for err_msg in check_element_claim_eligibility(el):
                        issues.append(
                            ValidationIssue(
                                rule_id="INELIGIBLE_TECHNICAL_ELEMENT",
                                severity="error",
                                claim_id=claim.claim_id,
                                message=err_msg,
                            )
                        )
                    if approved_terms and eid in approved_terms:
                        expected_term = approved_terms[eid]
                        numeral = (el.reference_numbers or ("",))[0]
                        named = _norm_tr(expected_term) in _norm_tr(claim.assembled_text) or (
                            # "kanatçığın (13)" is the inflected "kanatçık (13)".
                            numeral != ""
                            and f"({numeral})" in claim.assembled_text
                            and _stem_match(
                                _norm_tr(expected_term).split()[-1],
                                set(_extract_words(claim.assembled_text)),
                            )
                        )
                        if not named:
                            issues.append(
                                ValidationIssue(
                                    rule_id="TERMINOLOGY_INCONSISTENCY",
                                    severity="warning",
                                    claim_id=claim.claim_id,
                                    message=(
                                        f"Approved term '{expected_term}' for element '{eid}' "
                                        "not found in assembled claim text."
                                    ),
                                )
                            )

                for pid in mod.proposition_ids:
                    prop = prop_by_id.get(pid)
                    if prop is None:
                        issues.append(
                            ValidationIssue(
                                rule_id="UNKNOWN_PROPOSITION_REFERENCE",
                                severity="error",
                                claim_id=claim.claim_id,
                                message=(
                                    f"Module '{mod.module_id}' references unknown "
                                    f"proposition '{pid}'."
                                ),
                            )
                        )
                    else:
                        for err_msg in check_proposition_claim_eligibility(prop):
                            issues.append(
                                ValidationIssue(
                                    rule_id="INELIGIBLE_TECHNICAL_PROPOSITION",
                                    severity="error",
                                    claim_id=claim.claim_id,
                                    message=err_msg,
                                )
                            )

            paths = draft.dependency_paths(claim.claim_id)
            if not paths:
                issues.append(
                    ValidationIssue(
                        rule_id="INVALID_DEPENDENCY_PATH",
                        severity="error",
                        claim_id=claim.claim_id,
                        message="Claim has no valid dependency path.",
                    )
                )

        issues.extend(_claim_tree_issues(draft, targets, el_by_id))

        has_errors = any(i.severity == "error" for i in issues)
        return DeterministicValidationReport(
            rule_set_version=self.RULE_SET_VERSION,
            passed=not has_errors,
            issues=tuple(issues),
        )


class ClaimCriticService:
    """LLM-assisted semantic critic grounded in claims + technical evidence + strategy."""


    def __init__(self, gateway: LLMGateway, provider_key: str) -> None:
        self._gateway = gateway
        self._provider_key = provider_key

    def critique(
        self,
        *,
        draft: ClaimDraft,
        actor_id: str,
        classification: DataClassification,
        snapshot: TechnicalKnowledgeSnapshot | None = None,
        strategy: ProtectionStrategy | None = None,
    ) -> CriticOutput:
        context_sections = ["[CLAIMS]", *[c.assembled_text for c in draft.claims]]
        if snapshot is not None:
            context_sections.append("[VERIFIED_ELEMENTS]")
            for el in snapshot.elements:
                if el.status == EpistemicStatus.VERIFIED:
                    context_sections.append(
                        f"- {el.element_id}: {el.canonical_name} ({el.technical_function or ''})"
                    )
        if strategy is not None:
            context_sections.append("[PROTECTION_TARGETS]")
            for t in strategy.targets:
                context_sections.append(f"- {t.target_id} ({t.priority}): {t.title}")

        prompt = load_prompt("claim_critic")
        request = LLMRequest(
            prompt_version=prompt.label,
            system_prompt=prompt.text,
            user_prompt="\n".join(context_sections),
            output_schema_name="CriticOutput",
        )
        output, _ = self._gateway.invoke_structured(
            provider_key=self._provider_key,
            request=request,
            response_model=CriticOutput,
            actor_id=actor_id,
            project_key=draft.project_key,
            classification=classification,
        )
        return output
