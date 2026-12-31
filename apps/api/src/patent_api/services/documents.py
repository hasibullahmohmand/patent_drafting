"""Uploaded invention documents (local only, under ``data/uploads/``).

The uploader states the document role and data classification. The default is
``corporate_confidential``: the OpenRouter adapter refuses such inputs before any network access, so an
uploaded corporate document can be previewed and explored locally but never sent to an external model.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid

from graphs.drafting import e2e_checks as C
from graphs.drafting.sources import ALLOWED_INPUT_ROLES
from models.base import DataClassification
from patent_api.config import UPLOAD_DIR

MAX_BYTES = 2_000_000
ALLOWED_EXT = (".txt", ".md")


def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp1254", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("cannot decode text")


def save(filename: str, raw: bytes, role: str, classification: str, title: str | None) -> dict:
    if not filename.lower().endswith(ALLOWED_EXT):
        raise ValueError(f"only {', '.join(ALLOWED_EXT)} files are accepted")
    if len(raw) > MAX_BYTES:
        raise ValueError("file too large")
    if role not in ALLOWED_INPUT_ROLES:
        raise ValueError(f"role must be one of {ALLOWED_INPUT_ROLES} (final patents are never generation inputs)")
    cls = DataClassification(classification)
    text = _decode(raw)
    doc_id = "doc_" + uuid.uuid4().hex[:10]
    d = UPLOAD_DIR / doc_id
    d.mkdir(parents=True, exist_ok=False)
    (d / "text.txt").write_text(text, encoding="utf-8")
    meta = {"document_id": doc_id, "filename": filename, "role": role, "data_classification": cls.value, "title": title or None,
            "sha256": hashlib.sha256(raw).hexdigest(), "chars": len(text), "uploaded_at": time.time(),
            "external_calls_allowed": cls.value in ("synthetic", "public_authorized")}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def list_documents() -> list[dict]:
    out = []
    for m in sorted(UPLOAD_DIR.glob("doc_*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        out.append(json.loads(m.read_text(encoding="utf-8")))
    return out


def load(doc_id: str) -> tuple[dict, str]:
    d = UPLOAD_DIR / doc_id
    if not doc_id.startswith("doc_") or not (d / "meta.json").exists():
        raise KeyError(doc_id)
    return json.loads((d / "meta.json").read_text(encoding="utf-8")), (d / "text.txt").read_text(encoding="utf-8")


def preview(doc_id: str) -> dict:
    meta, text = load(doc_id)
    return {**meta, "text": text, "sections": [{"heading": h, "chars": len(b)} for h, b in C.sections(text)],
            "prior_art_text": C.prior_art_text(text), "invention_text": C.invention_text(text), "advantages_text": C.advantages_text(text)}
