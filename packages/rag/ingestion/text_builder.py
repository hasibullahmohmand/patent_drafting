"""Template-driven Turkish text builder for versioned embedding representations."""

from __future__ import annotations

from dataclasses import dataclass
import string
from typing import Sequence

from packages.rag.ingestion.validators import collapse_whitespace

_FORMATTER = string.Formatter()


@dataclass(frozen=True)
class DefinitionRecord:
    """Joined patent, element, and definition fields used for text rendering."""

    definition_id: int
    element_id: int
    patent_id: int
    patent_code: str
    file_name: str
    reference_number: str
    element_name: str
    element_name_norm: str
    definition: str
    title: str | None
    all_elements: tuple[str, ...] = ()


@dataclass(frozen=True)
class RepresentationSpec:
    """Registered text representation strategy matching ``embedding_representations``."""

    name: str
    version: int
    description: str
    template: str


REPRESENTATION_REGISTRY: dict[str, RepresentationSpec] = {
    "name_only": RepresentationSpec(
        name="name_only",
        version=1,
        description="Element name only (Unsur İsmi).",
        template="Unsur İsmi: {element_name}",
    ),
    "name_definition": RepresentationSpec(
        name="name_definition",
        version=1,
        description="Condition B: element name + element definition (no patent context).",
        template="Unsur İsmi: {element_name}\nTanım: {definition}",
    ),
    "name_definition_title": RepresentationSpec(
        name="name_definition_title",
        version=1,
        description="H1 ablation: patent title + element name + element definition.",
        template=(
            "Tarifname Başlığı: {title}\n"
            "Unsur İsmi: {element_name}\n"
            "Tanım: {definition}"
        ),
    ),
    "name_definition_elements": RepresentationSpec(
        name="name_definition_elements",
        version=1,
        description="H1 ablation: element name + element definition + all patent elements.",
        template=(
            "Unsur İsmi: {element_name}\n"
            "Tanım: {definition}\n"
            "Tarifnamede Geçen Tüm Unsurlar: {all_elements}"
        ),
    ),
    "full_context": RepresentationSpec(
        name="full_context",
        version=1,
        description=(
            "Condition C: patent title + element name + element definition + "
            "all patent elements."
        ),
        template=(
            "Tarifname Başlığı: {title}\n"
            "Unsur İsmi: {element_name}\n"
            "Tanım: {definition}\n"
            "Tarifnamede Geçen Tüm Unsurlar: {all_elements}"
        ),
    ),
}

DEFAULT_ACTIVE_REPRESENTATIONS: tuple[str, ...] = (
    "name_definition",
    "full_context",
)


def get_representation_spec(name: str, version: int = 1) -> RepresentationSpec:
    """Return a registered ``RepresentationSpec`` by ``name`` and ``version``."""
    if name not in REPRESENTATION_REGISTRY:
        available = ", ".join(REPRESENTATION_REGISTRY)
        raise KeyError(
            f"Unknown representation {name!r}. Available representations: {available}"
        )
    spec = REPRESENTATION_REGISTRY[name]
    if spec.version != version:
        raise KeyError(
            f"Representation {name!r} version {version} is not registered "
            f"(available version: {spec.version})."
        )
    return spec


def list_representation_specs() -> list[RepresentationSpec]:
    """Return all registered representation specifications in canonical order."""
    return list(REPRESENTATION_REGISTRY.values())


def _clean_all_elements(elements: Sequence[str]) -> str:
    cleaned = [tok for raw in elements if (tok := collapse_whitespace(str(raw)))]
    return ", ".join(cleaned)


def _line_field_names(line: str) -> list[str]:
    return [
        field_name
        for _, field_name, _, _ in _FORMATTER.parse(line)
        if field_name is not None
    ]


def render_representation(
    record: DefinitionRecord,
    spec: RepresentationSpec | str,
) -> str:
    """Deterministically render a ``DefinitionRecord`` with a representation template."""
    resolved_spec = (
        get_representation_spec(spec) if isinstance(spec, str) else spec
    )

    element_name = collapse_whitespace(record.element_name)
    if not element_name:
        raise ValueError(
            f"Definition {record.definition_id} has empty element_name."
        )

    definition = collapse_whitespace(record.definition)
    template_fields = _line_field_names(resolved_spec.template)
    if "definition" in template_fields and not definition:
        raise ValueError(
            f"Definition {record.definition_id} has empty definition for "
            f"representation {resolved_spec.name!r}."
        )

    values: dict[str, str] = {
        "element_name": element_name,
        "definition": definition,
        "title": collapse_whitespace(record.title or ""),
        "all_elements": _clean_all_elements(record.all_elements),
        "patent_code": collapse_whitespace(record.patent_code),
        "reference_number": collapse_whitespace(record.reference_number),
    }

    rendered_lines: list[str] = []
    for raw_line in resolved_spec.template.splitlines():
        fields = _line_field_names(raw_line)
        if fields and all(not values.get(field, "") for field in fields):
            continue
        rendered_line = raw_line.format_map(values).strip()
        if rendered_line:
            rendered_lines.append(rendered_line)

    result = "\n".join(rendered_lines)
    if not result:
        raise ValueError(
            f"Rendered empty text for definition_id={record.definition_id}, "
            f"representation={resolved_spec.name!r}."
        )
    return result
