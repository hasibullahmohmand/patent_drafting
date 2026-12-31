"""Drawings of the invention, ready to be read by a model next to the text."""

import base64
import hashlib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from packages.agents.extraction import FigureInput
from packages.models.llm_gateway import ImageAttachment

IMAGE_MEDIA_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
MAX_FIGURES = 8
MAX_FIGURE_BYTES = 5_000_000


def load_figures(
    visual_rows: Iterable[Mapping[str, Any]], sources: Iterable[Mapping[str, Any]]
) -> tuple[FigureInput, ...]:
    """Only drawings with a stored analysis: evidence must point to a known figure."""
    by_id = {int(s["id"]): s for s in sources}
    figures: dict[int, FigureInput] = {}
    for row in visual_rows:
        source = by_id.get(int(row["source_id"]))
        if source is None or int(source["id"]) in figures:
            continue
        name = str(source["file_name"])
        media_type = IMAGE_MEDIA_TYPES.get(Path(name).suffix.lower())
        path = Path(str(source["storage_ref"] or ""))
        if media_type is None or not path.is_file() or path.stat().st_size > MAX_FIGURE_BYTES:
            continue
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != row["source_sha256"]:
            continue
        figures[int(source["id"])] = FigureInput(
            attachment=ImageAttachment(
                media_type=media_type,
                base64_data=base64.b64encode(data).decode("ascii"),
                sha256=digest,
                label=name,
            ),
            file_name=name,
            source_id=str(row["source_id"]),
            source_version=int(row["source_version"] or 1),
            figure_number=str(row["figure_number"]),
        )
    # Document order: a report shows the invention first.
    return tuple(figures[i] for i in sorted(figures))[:MAX_FIGURES]
