"""Element entities used in extraction experiments and benchmarks.

Why this module exists
----------------------
Four different things are easily confused, so they are separate types:

* ``ResearchFeature`` (see ``domain.cases``): a technical *feature statement* from a disclosure
  form or research report. It is not a physical element.
* ``ExtractedElement``: a physical or functional element *proposed by a model*.
* ``ApprovedElement``: an element approved or edited by a human expert.
* ``ReferenceElement``: an evaluation reference built from the historical final patent, the
  original Excel records and source evidence.

Names and source-local reference numbers are kept separately and verbatim. References are local
to one source document; an element may carry different names/numbers in the BBF and the final
patent. Automatically generated references are ``auto_generated_unverified`` until an expert
verifies them; they must not be reported as ground truth.
"""

from __future__ import annotations

from enum import Enum

from pydantic import Field

from domain.patent import DomainModel

ELEMENTS_SCHEMA_VERSION = "1.0"


class VerificationStatus(str, Enum):
    AUTO_GENERATED_UNVERIFIED = "auto_generated_unverified"
    EXPERT_VERIFIED = "expert_verified"
    EXPERT_REJECTED = "expert_rejected"


class EvidenceRef(DomainModel):
    source: str = Field(description="final_patent | excel | bbf | research_report | model_output")
    document_id: str | None = None
    block_id: str | None = None
    page_number: int | None = None
    definition_id: str | None = None
    quote: str | None = None


class ReferenceElement(DomainModel):
    schema_version: str = ELEMENTS_SCHEMA_VERSION
    reference_element_id: str
    case_id: str
    project_code: str
    patent_name: str | None = Field(description="Name in the final patent reference list, verbatim.")
    patent_reference: str | None = Field(description="Reference numeral in the final patent, verbatim.")
    excel_names: tuple[str, ...] = ()
    excel_references: tuple[str, ...] = ()
    excel_element_ids: tuple[str, ...] = ()
    normalized_name: str
    accepted_aliases: tuple[str, ...] = ()
    match_status: str = Field(
        description="matched_name | reference_match_name_differs | patent_only | excel_only"
    )
    flags: tuple[str, ...] = ()
    specification_mentions: int | None = None
    evidence: tuple[EvidenceRef, ...] = ()
    verification_status: VerificationStatus = VerificationStatus.AUTO_GENERATED_UNVERIFIED


class ExtractedElement(DomainModel):
    schema_version: str = ELEMENTS_SCHEMA_VERSION
    extracted_element_id: str
    case_id: str
    run_id: str
    condition: str
    name: str
    source_local_reference: str | None = None
    element_type: str = Field(description="physical | functional")
    evidence_quote: str | None = None
    belongs_to_current_invention: bool = True


class ApprovedElement(DomainModel):
    schema_version: str = ELEMENTS_SCHEMA_VERSION
    approved_element_id: str
    case_id: str
    name: str
    source_local_reference: str | None = None
    derived_from: tuple[str, ...] = Field(default=(), description="extracted_element_ids it was edited from")
    approved_by: str
    note: str | None = None
