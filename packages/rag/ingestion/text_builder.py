"""Template-driven Turkish text builder for versioned embedding representations."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import string
from typing import Sequence
import unicodedata

from packages.rag.ingestion.validators import collapse_whitespace, normalize_turkish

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
class PatentRecord:
    """Patent-level fields used for Level-1 contextual embedding generation."""

    patent_id: int
    patent_code: str
    file_name: str
    title: str | None
    all_elements: tuple[str, ...] = ()
    all_elements_source: str = "original_column_g"


@dataclass(frozen=True)
class RepresentationSpec:
    """Registered text representation strategy matching ``embedding_representations``."""

    name: str
    version: int
    description: str
    template: str
    scope: str = "definition"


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

PATENT_REPRESENTATION_REGISTRY: dict[str, RepresentationSpec] = {
    "all_elements": RepresentationSpec(
        name="all_elements",
        version=1,
        description=(
            "Patent-level representation using only the canonical list of "
            "technical elements (Unsurlar)."
        ),
        template="Unsurlar: {all_elements}",
        scope="patent",
    ),
    "title_all_elements": RepresentationSpec(
        name="title_all_elements",
        version=1,
        description=(
            "Patent-level representation combining patent title and canonical "
            "list of technical elements (Başlık + Unsurlar)."
        ),
        template="Başlık: {title}\nUnsurlar: {all_elements}",
        scope="patent",
    ),
}

DEFAULT_PATENT_REPRESENTATIONS: tuple[str, ...] = (
    "all_elements",
    "title_all_elements",
)


def _lookup_spec_in_registry(
    registry: dict[str, RepresentationSpec],
    name: str,
    version: int,
) -> RepresentationSpec:
    if name not in registry:
        available = ", ".join(registry)
        raise KeyError(
            f"Unknown representation {name!r}. Available representations: {available}"
        )
    spec = registry[name]
    if spec.version != version:
        raise KeyError(
            f"Representation {name!r} version {version} is not registered "
            f"(available version: {spec.version})."
        )
    return spec


def get_representation_spec(
    name: str,
    version: int = 1,
    *,
    scope: str | None = None,
) -> RepresentationSpec:
    """Return a registered ``RepresentationSpec`` by ``name``, ``version``, and optional ``scope``."""
    if scope == "definition":
        return _lookup_spec_in_registry(REPRESENTATION_REGISTRY, name, version)
    if scope == "patent":
        return _lookup_spec_in_registry(PATENT_REPRESENTATION_REGISTRY, name, version)
    if scope is not None:
        raise ValueError(f"Unsupported representation scope {scope!r}.")

    if name in REPRESENTATION_REGISTRY:
        return _lookup_spec_in_registry(REPRESENTATION_REGISTRY, name, version)
    if name in PATENT_REPRESENTATION_REGISTRY:
        return _lookup_spec_in_registry(PATENT_REPRESENTATION_REGISTRY, name, version)

    available = ", ".join([*REPRESENTATION_REGISTRY, *PATENT_REPRESENTATION_REGISTRY])
    raise KeyError(
        f"Unknown representation {name!r}. Available representations: {available}"
    )


def get_patent_representation_spec(name: str, version: int = 1) -> RepresentationSpec:
    """Return a registered patent-level ``RepresentationSpec``."""
    return get_representation_spec(name, version=version, scope="patent")


def list_representation_specs(*, scope: str = "definition") -> list[RepresentationSpec]:
    """Return registered representation specs for ``definition`` (default), ``patent``, or ``all``."""
    if scope == "definition":
        return list(REPRESENTATION_REGISTRY.values())
    if scope == "patent":
        return list(PATENT_REPRESENTATION_REGISTRY.values())
    if scope == "all":
        return [
            *REPRESENTATION_REGISTRY.values(),
            *PATENT_REPRESENTATION_REGISTRY.values(),
        ]
    raise ValueError(f"Unsupported representation scope {scope!r}.")


def list_patent_representation_specs() -> list[RepresentationSpec]:
    """Return all registered patent-level representation specifications."""
    return list_representation_specs(scope="patent")


def normalize_surface_text(text: str) -> str:
    """Apply Unicode NFC normalization and whitespace cleanup while preserving Turkish casing."""
    return collapse_whitespace(unicodedata.normalize("NFC", text))


def dedupe_elements_preserve_order(elements: Sequence[str]) -> list[str]:
    """Clean and Turkish-deduplicate elements while preserving original casing and order."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in elements:
        surface = normalize_surface_text(str(raw))
        if not surface:
            continue
        key = normalize_turkish(surface)
        if key and key not in seen:
            seen.add(key)
            cleaned.append(surface)
    return cleaned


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


def render_patent_representation(
    record: PatentRecord,
    spec: RepresentationSpec | str,
) -> str:
    """Deterministically render a ``PatentRecord`` with a patent-level representation template.

    Applies Unicode NFC normalization, whitespace cleanup, and Turkish-aware
    deduplication while preserving original casing and element order.
    """
    resolved_spec = (
        get_patent_representation_spec(spec) if isinstance(spec, str) else spec
    )
    if resolved_spec.scope != "patent":
        raise ValueError(
            f"Representation {resolved_spec.name!r} has scope={resolved_spec.scope!r}; "
            "expected 'patent'."
        )

    deduped_elements = dedupe_elements_preserve_order(record.all_elements)
    if not deduped_elements:
        raise ValueError(
            f"Patent {record.file_name!r} (id={record.patent_id}) has empty all_elements "
            f"for representation {resolved_spec.name!r}."
        )

    title = normalize_surface_text(record.title or "")
    values: dict[str, str] = {
        "title": title,
        "all_elements": ", ".join(deduped_elements),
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
            f"Rendered empty text for patent={record.file_name!r}, "
            f"representation={resolved_spec.name!r}."
        )
    return result


def compute_patent_source_hash(
    record: PatentRecord,
    *,
    representation_name: str,
    representation_version: int,
    embedded_text: str,
) -> str:
    """Compute a deterministic SHA-256 provenance hash for a patent-level embedding."""
    payload = {
        "file_name": normalize_surface_text(record.file_name),
        "patent_code": normalize_surface_text(record.patent_code),
        "title": normalize_surface_text(record.title or ""),
        "all_elements": dedupe_elements_preserve_order(record.all_elements),
        "all_elements_source": str(record.all_elements_source),
        "representation_name": str(representation_name),
        "representation_version": int(representation_version),
        "embedded_text": str(embedded_text),
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
