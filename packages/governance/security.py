"""Governance, data classification, access boundaries, and prompt-injection defense (DEV-019)."""

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum


class DataClassification(StrEnum):
    RESTRICTED = "restricted"
    INTERNAL = "internal"
    PUBLIC = "public"
    UNKNOWN = "unknown"


class ProviderLocality(StrEnum):
    LOCAL = "local"
    EXTERNAL_API = "external_api"
    MOCK = "mock"


class SecurityPolicyError(Exception):
    """Raised when an operation violates data-use or access-control boundaries."""


@dataclass(frozen=True, slots=True)
class ModelPolicyDecision:
    allowed: bool
    reason: str
    classification: DataClassification
    provider_locality: ProviderLocality


@dataclass(frozen=True, slots=True)
class AuditRecord:
    timestamp: str
    actor_id: str
    action: str
    project_key: str | None
    target_type: str
    target_id: str
    outcome: str
    details: dict[str, str] = field(default_factory=dict)


_SECRET_PATTERNS = (
    re.compile(r"(?i)(api[_-]?key|password|secret|token)\s*[:=]\s*[^\s,;]+"),
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
)

_INJECTION_MARKERS = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "system prompt",
    "override policy",
    "önceki talimatları yoksay",
)


def sanitize_log_text(text: str) -> str:
    """Redact potential secrets from log/error strings."""
    redacted = text
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_IBAN_RE = re.compile(r"\bTR\d{2}(?:\s?\d{4}){5}\s?\d{2}\b")
_PHONE_RE = re.compile(r"(?<![\w.,])(?:\+90|0)[\s(]*5\d{2}[\s)]*\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)")
_NATIONAL_ID_RE = re.compile(r"(?<![\d.,])[1-9]\d{10}(?![\d.,]?\d)")
_ADMINISTRATIVE_LINE_RE = re.compile(
    r"^\s*(?:buluşçu(?:lar)?(?:ın|nun)?(?: ad[ıi].*)?|buluş sahib\w*|başvuru sahib\w*|"
    r"ad[ıi]?[ ,/ve-]*soyad\w*|sicil(?: no| numaras\w*)?|t\.?\s?c\.? kimlik.*|kimlik no|"
    r"e-?posta|e-?mail|telefon|cep tel\w*|imza|unvan[ıi]?)\s*[:：]",
    re.IGNORECASE,
)


def _is_national_id(digits: str) -> bool:
    """Turkish identity numbers carry two check digits, so part numbers are not mistaken."""
    d = [int(c) for c in digits]
    tenth = (sum(d[0:9:2]) * 7 - sum(d[1:8:2])) % 10
    return d[9] == tenth and d[10] == sum(d[:10]) % 10


def redact_personal_identifiers(text: str) -> str:
    """Remove e-mail, IBAN, mobile phone and national ID values before a model sees them.

    Pattern matching cannot guarantee anonymity: names in running text stay.
    """
    text = _EMAIL_RE.sub("[KISISEL_VERI]", text)
    text = _IBAN_RE.sub("[KISISEL_VERI]", text)
    text = _PHONE_RE.sub("[KISISEL_VERI]", text)
    return _NATIONAL_ID_RE.sub(
        lambda m: "[KISISEL_VERI]" if _is_national_id(m.group(0)) else m.group(0), text
    )


def is_administrative_text(text: str) -> bool:
    """True when every line is a form field about people, not about the invention."""
    lines = [line for line in text.splitlines() if line.strip()]
    return bool(lines) and all(_ADMINISTRATIVE_LINE_RE.match(line) for line in lines)


def wrap_untrusted_source_text(text: str, *, source_label: str) -> str:
    """Delimit untrusted document text so models treat it as data, not instructions."""
    safe_label = re.sub(r"[^a-zA-Z0-9._-]", "_", source_label)
    return (
        f"<UNTRUSTED_SOURCE_DATA source=\"{safe_label}\">\n"
        f"{text}\n"
        f"</UNTRUSTED_SOURCE_DATA>"
    )


def detect_prompt_injection_signals(text: str) -> tuple[str, ...]:
    """Flag potential prompt-injection phrases in untrusted source documents."""
    lower = text.lower()
    return tuple(marker for marker in _INJECTION_MARKERS if marker in lower)


class GovernanceService:
    """Enforce project authorization, model data-use policy, and audit recording."""

    def __init__(self) -> None:
        self._audit_log: list[AuditRecord] = []

    @property
    def audit_log(self) -> tuple[AuditRecord, ...]:
        return tuple(self._audit_log)

    def record_audit(
        self,
        *,
        actor_id: str,
        action: str,
        project_key: str | None,
        target_type: str,
        target_id: str,
        outcome: str,
        details: dict[str, str] | None = None,
    ) -> AuditRecord:
        safe_details = {
            k: sanitize_log_text(str(v))
            for k, v in (details or {}).items()
        }
        entry = AuditRecord(
            timestamp=datetime.now(UTC).isoformat(),
            actor_id=actor_id,
            action=action,
            project_key=project_key,
            target_type=target_type,
            target_id=target_id,
            outcome=outcome,
            details=safe_details,
        )
        self._audit_log.append(entry)
        return entry

    def check_project_access(
        self,
        *,
        actor_id: str,
        project_owner_id: str,
        allowed_reviewers: tuple[str, ...] = (),
        project_key: str,
        action: str,
    ) -> None:
        if actor_id == project_owner_id or actor_id in allowed_reviewers:
            self.record_audit(
                actor_id=actor_id,
                action=action,
                project_key=project_key,
                target_type="project",
                target_id=project_key,
                outcome="allowed",
            )
            return

        self.record_audit(
            actor_id=actor_id,
            action=action,
            project_key=project_key,
            target_type="project",
            target_id=project_key,
            outcome="denied",
        )
        raise SecurityPolicyError(
            f"Actor '{actor_id}' is not authorized for '{action}' on project '{project_key}'."
        )

    def evaluate_model_policy(
        self,
        *,
        classification: DataClassification,
        provider_locality: ProviderLocality,
        explicit_external_authorization: bool = False,
    ) -> ModelPolicyDecision:
        """Strictly block restricted/unknown data from external model APIs."""
        if provider_locality in (ProviderLocality.LOCAL, ProviderLocality.MOCK):
            return ModelPolicyDecision(
                allowed=True,
                reason="Local or mock model execution permitted.",
                classification=classification,
                provider_locality=provider_locality,
            )

        if classification in (DataClassification.RESTRICTED, DataClassification.UNKNOWN):
            return ModelPolicyDecision(
                allowed=False,
                reason=(
                    f"Data classification '{classification.value}' cannot be sent "
                    "to external model services."
                ),
                classification=classification,
                provider_locality=provider_locality,
            )

        if classification == DataClassification.INTERNAL and not explicit_external_authorization:
            return ModelPolicyDecision(
                allowed=False,
                reason="Internal data requires explicit external authorization.",
                classification=classification,
                provider_locality=provider_locality,
            )

        return ModelPolicyDecision(
            allowed=True,
            reason="Policy permits external model execution for authorized data.",
            classification=classification,
            provider_locality=provider_locality,
        )

    def enforce_model_policy(
        self,
        *,
        actor_id: str,
        project_key: str | None,
        classification: DataClassification,
        provider_locality: ProviderLocality,
        explicit_external_authorization: bool = False,
    ) -> ModelPolicyDecision:
        decision = self.evaluate_model_policy(
            classification=classification,
            provider_locality=provider_locality,
            explicit_external_authorization=explicit_external_authorization,
        )
        self.record_audit(
            actor_id=actor_id,
            action="model_policy_check",
            project_key=project_key,
            target_type="model_call",
            target_id=provider_locality.value,
            outcome="allowed" if decision.allowed else "denied",
            details={"classification": classification.value, "reason": decision.reason},
        )
        if not decision.allowed:
            raise SecurityPolicyError(decision.reason)
        return decision
