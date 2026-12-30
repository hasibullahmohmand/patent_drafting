"""suggest_elements: structured element extraction from current-invention documents.

Why this module exists
----------------------
This is the workflow's ``suggest_elements`` step in its preliminary, experiment-ready form. It
turns a disclosure form (BBF) or research report — optionally with current-invention images —
into *proposed* elements (``ExtractedElement``), kept separate from research features and from
prior-art elements. It is model-agnostic: any object with a ``generate(system, user, images,
max_new_tokens)`` method can be plugged in (see ``models.qwen_vl``).

Controlled experiment conditions share the same prompt, schema and generation settings:

    A  BBF text only                 B  BBF text + current-invention images
    C  research report text only     D  research report text + current-invention images

The final patent is never an input (it is the evaluation reference).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from domain.elements import ExtractedElement
from domain.identifiers import stable_id

PROMPT_VERSION = "element_extraction.v1"

CONDITIONS = {
    "A": {"role": "invention_disclosure_form", "images": False},
    "B": {"role": "invention_disclosure_form", "images": True},
    "C": {"role": "research_report", "images": False},
    "D": {"role": "research_report", "images": True},
}

SYSTEM_PROMPT = """You are a patent engineer's assistant. You analyse Turkish invention documents and \
identify the technical ELEMENTS of the CURRENT invention for patent claim drafting.
Rules:
1. Extract only elements that belong to the CURRENT invention. Documents may also describe prior-art \
patents or existing systems; never transfer their components to the current invention. List them \
separately under "excluded_prior_art_elements".
2. An element is a physical part or a functional unit (e.g. "flanş", "kontrol ünitesi"). Advantages, \
problems, design goals and abstract features are NOT elements; put such statements under "research_features".
3. Do not invent components. Every element needs a short verbatim evidence quote copied from the document \
text, or "image" if it is visible only in a provided image.
4. Keep element names in the source language (Turkish), in singular base form, without reference numbers.
5. Include a reference number/letter only if it is explicitly written next to the element in the document \
(e.g. "kova (8)" -> "8"); otherwise use null.
6. Return ONLY valid JSON, no explanations, using exactly this schema:
{"elements": [{"name": str, "reference": str|null, "type": "physical"|"functional", "evidence": str, "source": "text"|"image"|"both"}],
 "research_features": [{"text": str, "evidence": str}],
 "excluded_prior_art_elements": [{"name": str, "reason": str}]}"""

USER_TEMPLATE = """Document type: {document_type}
{image_note}
Document text:
<<<
{text}
>>>
Extract the elements of the current invention as JSON."""

DOCUMENT_TYPE_NAMES = {
    "invention_disclosure_form": "invention disclosure form (Buluş Bildirim Formu)",
    "research_report": "patentability research report (may discuss prior-art patents)",
}


class Generator(Protocol):
    config: dict

    def generate(self, system: str, user: str, images: list[Path], max_new_tokens: int) -> tuple[str, dict]: ...


@dataclass(frozen=True)
class ExtractionRequest:
    case_id: str
    condition: str
    document_id: str
    document_role: str
    text: str
    images: tuple[Path, ...] = ()
    image_ids: tuple[str, ...] = ()
    text_truncated: bool = False


@dataclass
class ExtractionResult:
    request: ExtractionRequest
    raw_output: str
    parsed: dict | None
    parse_error: str | None
    elements: list[ExtractedElement] = field(default_factory=list)
    runtime: dict = field(default_factory=dict)


def build_messages(request: ExtractionRequest) -> tuple[str, str]:
    image_note = (
        f"{len(request.images)} image(s) of the current invention are attached (heuristically selected; may be imperfect)."
        if request.images
        else "No images are attached."
    )
    user = USER_TEMPLATE.format(
        document_type=DOCUMENT_TYPE_NAMES.get(request.document_role, request.document_role),
        image_note=image_note,
        text=request.text,
    )
    return SYSTEM_PROMPT, user


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_model_json(raw: str) -> tuple[dict | None, str | None]:
    """Parse the first JSON object in a model response (tolerates code fences, trailing commas)."""
    text = raw.strip()
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None, "no_json_object"
    candidate = text[start : end + 1]
    for attempt in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
        try:
            data = json.loads(attempt)
            break
        except json.JSONDecodeError:
            data = None
    if data is None:
        return None, "invalid_json"
    if not isinstance(data, dict) or not isinstance(data.get("elements", []), list):
        return None, "schema_mismatch"
    return data, None


def to_extracted_elements(parsed: dict, request: ExtractionRequest, run_id: str) -> list[ExtractedElement]:
    elements = []
    for n, item in enumerate(parsed.get("elements", [])):
        if not isinstance(item, dict) or not str(item.get("name", "")).strip():
            continue
        ref = item.get("reference")
        elements.append(
            ExtractedElement(
                extracted_element_id=stable_id("ext", [run_id, request.case_id, request.condition, str(n)]),
                case_id=request.case_id,
                run_id=run_id,
                condition=request.condition,
                name=str(item["name"]).strip(),
                source_local_reference=str(ref).strip() if ref not in (None, "", "null") else None,
                element_type="functional" if str(item.get("type", "")).lower() == "functional" else "physical",
                evidence_quote=(str(item.get("evidence")) if item.get("evidence") is not None else None),
            )
        )
    return elements


class ElementExtractor:
    """Runs one request through a generator and parses the structured output."""

    def __init__(self, generator: Generator, *, max_new_tokens: int = 1024, run_id: str = "run"):
        self.generator = generator
        self.max_new_tokens = max_new_tokens
        self.run_id = run_id

    def extract(self, request: ExtractionRequest) -> ExtractionResult:
        system, user = build_messages(request)
        start = time.perf_counter()
        raw, stats = self.generator.generate(system, user, list(request.images), self.max_new_tokens)
        elapsed = time.perf_counter() - start
        parsed, error = parse_model_json(raw)
        elements = to_extracted_elements(parsed, request, self.run_id) if parsed else []
        return ExtractionResult(
            request=request,
            raw_output=raw,
            parsed=parsed,
            parse_error=error,
            elements=elements,
            runtime={"inference_seconds": round(elapsed, 3), **stats},
        )


# ---------------------------------------------------------------------------------------------
# Prompt variants for prompt-ablation experiments. "element_extraction.v1" above is unchanged; the
# minimal variant removes the explicit separation rules (prior art, research features, evidence,
# reference numbers) so their contribution can be measured with everything else held fixed.
MINIMAL_PROMPT_VERSION = "element_extraction.v1_minimal"
MINIMAL_SYSTEM_PROMPT = """You are a patent engineer's assistant. Identify the technical elements of the invention described \
in the Turkish document. Return ONLY valid JSON using exactly this schema:
{"elements": [{"name": str, "reference": str|null, "type": "physical"|"functional", "evidence": str, "source": "text"|"image"|"both"}],
 "research_features": [], "excluded_prior_art_elements": []}"""

PROMPT_VARIANTS = {PROMPT_VERSION: SYSTEM_PROMPT, MINIMAL_PROMPT_VERSION: MINIMAL_SYSTEM_PROMPT}


def build_messages_for_variant(request: ExtractionRequest, prompt_version: str = PROMPT_VERSION) -> tuple[str, str]:
    """Same user message as ``build_messages``; only the system prompt varies by version."""
    _, user = build_messages(request)
    return PROMPT_VARIANTS[prompt_version], user
