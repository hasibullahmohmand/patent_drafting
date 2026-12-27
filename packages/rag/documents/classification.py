"""Heuristic classification of case documents and their content.

Why this module exists
----------------------
Experiments need two kinds of labels:

1. **Document role** (disclosure form, research report, final patent, prior art, inventor Q&A,
   other). Roles drive leakage control: final patents are never extraction inputs.
2. **Content label** for blocks and images: ``current_invention``, ``prior_art``, ``mixed`` or
   ``unknown``. Research reports discuss prior-art patents next to the invention, so not every
   technical figure belongs to the current invention.

All rules are explicit, named and conservative; their output is always ``source=heuristic`` and
is meant to be reviewed (see the image-label annotation export).
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from domain.cases import ContentLabel, DocumentRole, LabelAssignment
from domain.normalization import turkish_lower

_PROJECT_CODE = re.compile(r"(?<![A-Za-z0-9])#?(P\d{4}[A-Z]?\d?)(?![0-9])")
_PATENT_NUMBER = re.compile(r"\b(?:US|EP|CN|DE|WO|GB|ES|JP|KR|FR|RU|TR|CA|AU)\s?\d{4,}[A-Z]?\d?\b")
_LEGACY_MOJIBAKE_CHARS = set("ƒìºÿ₧")


def repair_legacy_filename(name: str) -> str:
    """Repair names stored as cp857 (Turkish DOS) bytes but decoded as cp437.

    Example: ``Buluƒçu`` -> ``Buluşçu``. Applied to display names only; original paths are kept.
    """
    if not (_LEGACY_MOJIBAKE_CHARS & set(name)):
        return name
    if "/" in name or "\\" in name:  # repair each path component independently
        return "/".join(repair_legacy_filename(part) for part in re.split(r"[\\/]", name))
    try:
        return name.encode("cp437").decode("cp857")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return name


def project_code_from_path(relative_path: str) -> str | None:
    for part in PurePosixPath(relative_path).parts:
        match = _PROJECT_CODE.search(part)
        if match:
            return match.group(1)
    return None


def classify_document(relative_path: str) -> tuple[DocumentRole, str, tuple[str, ...]]:
    """Return (role, rule name, tags) from the (repaired) file name and folder."""
    path = PurePosixPath(repair_legacy_filename(relative_path))
    name = turkish_lower(path.name)
    folders = [turkish_lower(p) for p in path.parts[:-1]]
    suffix = path.suffix.lower()
    tags: list[str] = []

    if suffix == ".msg":
        return DocumentRole.OTHER_SUPPORTING, "email_message", ("email", "administrative")
    if "search_results" in name:
        return DocumentRole.OTHER_SUPPORTING, "previous_search_results", ("search_results",)
    if "application_as_filed" in name:
        return DocumentRole.FINAL_PATENT, "filename_application_as_filed", ()
    if "tarifname" in name and suffix in (".docx", ".doc", ".pdf"):
        return DocumentRole.FINAL_PATENT, "filename_tarifname", ("specification_draft",)
    if "pekiller" in name or "şekiller" in name or name.startswith("patent_images"):
        return DocumentRole.OTHER_SUPPORTING, "filename_patent_drawings", ("patent_drawings", "leakage_risk")
    if "fm.str.0024" in name or re.search(r"\bbbf\b", name) or "buluş bildirim formu" in name:
        return DocumentRole.INVENTION_DISCLOSURE_FORM, "filename_disclosure_form", ()
    if any(k in name for k in ("soru", "cevap", "görüşme not", "toplantı not")):
        return DocumentRole.INVENTOR_QA, "filename_inventor_qa", ()
    if _PATENT_NUMBER.match(path.name.upper().replace("-", " ")) or re.match(r"^[a-z]{2}\d{4,}", name):
        return DocumentRole.PRIOR_ART, "filename_patent_number", ()
    if suffix in (".docx", ".doc") and (
        any(k in name for k in ("rapor", "araştırma", "patentlenebilirlik", "search report"))
        or "report" in folders
    ):
        return DocumentRole.RESEARCH_REPORT, "filename_or_folder_report", ()
    if suffix in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff"):
        tags.append("loose_image")
    elif "not" in name:
        tags.append("notes")
    elif "gecici" in name or "geçici" in name:
        tags.append("temporary")
    return DocumentRole.OTHER_SUPPORTING, "default_other", tuple(tags)


# ---------------------------------------------------------------- section and caption labels

_PRIOR_ART_CUES = ("tekniğin bilinen", "bilinen durum", "makale", "mevcut durum", "bulunan doküman", "referans")
_CURRENT_STRONG = re.compile(r"\b(buluş\w*|sistemin|tasarım\w*|önerilen)\b")
_CURRENT_WEAK = re.compile(r"\b(görünüm\w*|şematiği|şematik)\b")


def label(label_value: ContentLabel, rule: str, confidence: str) -> LabelAssignment:
    return LabelAssignment(label=label_value, rule=rule, confidence=confidence)


UNKNOWN = label(ContentLabel.UNKNOWN, "no_rule_matched", "low")


def section_label(heading: str, role: DocumentRole) -> LabelAssignment | None:
    """Label implied by a section heading or a disclosure-form question."""
    h = turkish_lower(heading)
    if role is DocumentRole.INVENTION_DISCLOSURE_FORM:
        # Invention cues first: "farklı olan unsurlar" questions also mention "tekniğin bilinen durumu".
        if "farklı olan unsur" in h or "görselleri ekleyiniz" in h or "buluşa ait çizim" in h:
            return label(ContentLabel.CURRENT_INVENTION, "bbf_invention_question", "medium")
        if "en yakın patent" in h or "tekniğin bilinen durum" in h:
            return label(ContentLabel.PRIOR_ART, "bbf_prior_art_question", "medium")
        if "buluşun" in h or "buluşunuzun" in h:
            return label(ContentLabel.CURRENT_INVENTION, "bbf_invention_question", "low")
        return None
    if role is DocumentRole.RESEARCH_REPORT:
        if any(k in h for k in ("anahtar kelime", "sınıflandırma", "amaç", "arama strateji")):
            return label(ContentLabel.UNKNOWN, "report_search_metadata_section", "medium")
        if "yönetici özeti" in h or "özet" == h.strip():
            return label(ContentLabel.MIXED, "report_executive_summary", "medium")
        if "mevcut patentler ile" in h or "değerlendirme" in h or "sonuç" in h:
            return label(ContentLabel.MIXED, "report_feature_vs_prior_art_section", "medium")
        if any(k in h for k in ("tekniğin bilinen", "bulunan doküman", "referanslar", "kaynakça")):
            return label(ContentLabel.PRIOR_ART, "report_prior_art_section", "medium")
        return None
    if role is DocumentRole.PRIOR_ART:
        return label(ContentLabel.PRIOR_ART, "document_role_prior_art", "high")
    if role is DocumentRole.FINAL_PATENT:
        return label(ContentLabel.CURRENT_INVENTION, "document_role_final_patent", "high")
    return None


def caption_label(caption: str | None, section: LabelAssignment | None) -> LabelAssignment:
    """Label for a figure, combining caption cues with the enclosing section label.

    Precedence: explicit prior-art cue in caption > prior-art section > current-invention cue
    in caption > current-invention section > unknown. Mixed sections never force a label.
    """
    text = turkish_lower(caption or "")
    if caption and (_PATENT_NUMBER.search(caption.upper()) or any(c in text for c in _PRIOR_ART_CUES)):
        return label(ContentLabel.PRIOR_ART, "caption_prior_art_cue", "high")
    if section is not None and section.label is ContentLabel.PRIOR_ART:
        return label(ContentLabel.PRIOR_ART, f"section:{section.rule}", section.confidence)
    if _CURRENT_STRONG.search(text):
        return label(ContentLabel.CURRENT_INVENTION, "caption_invention_cue", "medium")
    if section is not None and section.label is ContentLabel.CURRENT_INVENTION:
        return label(ContentLabel.CURRENT_INVENTION, f"section:{section.rule}", section.confidence)
    if _CURRENT_WEAK.search(text):
        return label(ContentLabel.CURRENT_INVENTION, "caption_view_cue", "low")
    return UNKNOWN


def block_label(text: str, section: LabelAssignment | None) -> LabelAssignment:
    """Label for a text block: explicit prior-art citations override the section label."""
    if _PATENT_NUMBER.search(text.upper()) and len(text) < 300:
        return label(ContentLabel.PRIOR_ART, "block_cites_patent_number", "medium")
    return section or UNKNOWN
