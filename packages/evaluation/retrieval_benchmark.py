"""Phase 3.2 Ground Truth Dataset Preparation & Pure Semantic Retrieval Benchmark.

Reusable end-to-end benchmark runner covering:
  1. Read-only database & active embedding model inventory verification.
  2. Research report reference extraction & closed-corpus mapping (no auto-labeling).
  3. Reproducible frozen query dataset construction:
       - Patent-level controlled (expert-defined Unsur lists, `all_elements`)
       - Patent-level end-to-end AI (Phase 2.6 outputs, strictly separated)
       - Element-level (`name_only`, 7 categories including contextually ambiguous)
  4. Isolated query embedding cache + authorized remote Colab retrieval (Top-50 Exact KNN).
  5. Blinded candidate pooling across all 3 models + verified report refs + control items.
  6. Provisional TREC-style qrels + UTF-8-SIG human review CSV export/import.
  7. Offline metric calculation, error analysis, latency summary, and Markdown/CSV reports.

Usage:
    python -m packages.evaluation.retrieval_benchmark map-reports --output-dir evaluations/retrieval/phase_3_2/semantic_baseline_v1
    python -m packages.evaluation.retrieval_benchmark build-datasets --output-dir evaluations/retrieval/phase_3_2/semantic_baseline_v1
    python -m packages.evaluation.retrieval_benchmark run-retrieval --output-dir evaluations/retrieval/phase_3_2/semantic_baseline_v1 --authorized-remote
    python -m packages.evaluation.retrieval_benchmark build-pools --output-dir evaluations/retrieval/phase_3_2/semantic_baseline_v1
    python -m packages.evaluation.retrieval_benchmark evaluate --output-dir evaluations/retrieval/phase_3_2/semantic_baseline_v1
    python -m packages.evaluation.retrieval_benchmark import-review --output-dir evaluations/retrieval/phase_3_2/semantic_baseline_v1 --task patent --csv path/to/reviewed.csv
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import time
from typing import Any, Mapping, Sequence
import zipfile
import xml.etree.ElementTree as ET

from packages.evaluation.metrics import (
    DEFAULT_COVERAGE_KS,
    DEFAULT_EVAL_KS,
    PRIMARY_RELEVANCE_THRESHOLD,
    evaluate_ranking_set,
    summarize_latencies,
    validate_qrel_record,
)
from packages.evaluation.unsur_cases import extract_docx_paragraphs
from packages.models.embeddings.base import (
    EmbeddingConnectionError,
    EmbeddingServiceError,
    EmbeddingTimeoutError,
)
from packages.models.embeddings.factory import (
    DEFAULT_PATENT_MODEL_KEYS,
    get_model_spec,
)
from packages.models.embeddings.qwen import (
    DEFAULT_QWEN_PATENT_QUERY_INSTRUCTION,
    DEFAULT_QWEN_QUERY_INSTRUCTION,
)
from packages.models.embeddings.remote_provider import verify_remote_models_match_registry
from packages.rag.database.connection import get_connection
from packages.rag.database.repositories import (
    fetch_embedding_coverage,
    fetch_patent_embedding_coverage,
    fetch_table_counts,
)
from packages.rag.ingestion.text_builder import dedupe_elements_preserve_order
from packages.rag.ingestion.validators import normalize_turkish
from packages.rag.retrieval import SemanticRetrievalService
from packages.rag.search.semantic import (
    format_element_query_text,
    format_patent_query_text,
)

BENCHMARK_SCHEMA_VERSION = "phase_3_2_v1"
BENCHMARK_SEED = 20260302
DEFAULT_OUTPUT_DIR = Path("evaluations/retrieval/phase_3_2/semantic_baseline_v1")
DEFAULT_EVAL_ROOT = Path("data/evaluation")
DEFAULT_PHASE2_6_ROOT = Path("evaluations/unsur_extraction/phase_2_6")

ACTIVE_MODEL_SHORT_NAMES: dict[str, str] = {
    "qwen3-embedding-0.6b-hf-fp16": "qwen3",
    "patentsberta-fp16": "patentsberta",
    "embeddinggemma-2-hf-fp32": "embeddinggemma",
}
EXPECTED_TABLE_COUNTS: dict[str, int] = {
    "patents": 352,
    "patent_elements": 5796,
    "element_definitions": 9184,
    "embedding_models": 6,
    "embedding_representations": 7,
    "definition_embeddings": 137760,
    "patent_embeddings": 2112,
}
REAL_CASE_CODES: tuple[str, ...] = ("P0209", "P0257", "P0262", "P0400", "P0485", "P0271")

ELEMENT_QUERY_CATEGORIES: tuple[str, ...] = (
    "exact_element_name",
    "semantic_equivalent",
    "technical_synonym",
    "specific_component",
    "generalized_terminology",
    "abbreviation_or_spelling_variation",
    "ambiguous_technical_term",
)

HUMAN_REVIEW_CSV_COLUMNS: tuple[str, ...] = (
    "query_id",
    "query_text",
    "candidate_id",
    "candidate_name",
    "candidate_technical_context",
    "proposed_relevance_grade",
    "evidence_source",
    "relevance_justification",
    "confidence",
    "human_review_status",
    "human_relevance_grade",
    "human_notes",
)

_PUB_NUMBER_RE = re.compile(
    r"\b(US|EP|WO|TR|DE|GB|FR|CN|JP|KR|CA|RU|AU|CH)\s*(\d[\d\s,./-]{3,16}[A-Z]?\d?)\b",
    re.IGNORECASE,
)

# Verified corpus-grounded element query specifications (70 queries = 10 per category).
# `source_norm` links to a real `patent_elements.element_name_norm` row in PostgreSQL
# when available so source-patent / source-element exclusion is exact.
_CURATED_ELEMENT_QUERY_SPECS: tuple[dict[str, Any], ...] = (
    # 1. Exact element name (10)
    {"query_text": "Bağlantı elemanı", "query_category": "exact_element_name", "source_norm": "bağlantı elemanı", "contextually_ambiguous": False, "notes": "High-frequency exact corpus term."},
    {"query_text": "Kontrol ünitesi", "query_category": "exact_element_name", "source_norm": "kontrol ünitesi", "contextually_ambiguous": False, "notes": "High-frequency avionics/control exact term."},
    {"query_text": "Eyleyici", "query_category": "exact_element_name", "source_norm": "eyleyici", "contextually_ambiguous": False, "notes": "Core actuation element in P0485 and corpus."},
    {"query_text": "Flanş", "query_category": "exact_element_name", "source_norm": "flanş", "contextually_ambiguous": False, "notes": "Verified exact element in P0257 and P0485."},
    {"query_text": "Durdurucu", "query_category": "exact_element_name", "source_norm": "durdurucu", "contextually_ambiguous": False, "notes": "Verified exact element in P0209."},
    {"query_text": "Braket", "query_category": "exact_element_name", "source_norm": "braket", "contextually_ambiguous": False, "notes": "Verified exact element in P0400."},
    {"query_text": "Hazne", "query_category": "exact_element_name", "source_norm": "hazne", "contextually_ambiguous": False, "notes": "Verified exact element in P0257."},
    {"query_text": "Tutucu", "query_category": "exact_element_name", "source_norm": "tutucu", "contextually_ambiguous": False, "notes": "High-frequency exact corpus element."},
    {"query_text": "Sızdırmazlık elemanı", "query_category": "exact_element_name", "source_norm": "sızdırmazlık elemanı", "contextually_ambiguous": False, "notes": "Multi-word exact mechanical element."},
    {"query_text": "Menteşe", "query_category": "exact_element_name", "source_norm": "menteşe", "contextually_ambiguous": False, "notes": "Exact kinematic joint element."},
    # 2. Semantic equivalent (10)
    {"query_text": "Bağlayıcı parça", "query_category": "semantic_equivalent", "source_norm": "bağlayıcı", "contextually_ambiguous": False, "notes": "Semantic equivalent phrasing for bağlayıcı / bağlantı elemanı."},
    {"query_text": "Konum algılama birimi", "query_category": "semantic_equivalent", "source_norm": "algılayıcı", "contextually_ambiguous": False, "notes": "Semantic equivalent for algılayıcı / sensör."},
    {"query_text": "Titreşim emici", "query_category": "semantic_equivalent", "source_norm": "sönümleyici", "contextually_ambiguous": False, "notes": "Functional equivalent for sönümleyici / amortisör."},
    {"query_text": "Sabitleme aparatı", "query_category": "semantic_equivalent", "source_norm": "sabitleyici", "contextually_ambiguous": False, "notes": "Functional equivalent for sabitleyici / kelepçe."},
    {"query_text": "Akış kesme elemanı", "query_category": "semantic_equivalent", "source_norm": "valf", "contextually_ambiguous": False, "notes": "Functional equivalent for valf."},
    {"query_text": "Kuvvet iletim elemanı", "query_category": "semantic_equivalent", "source_norm": "aktarım elemanı", "contextually_ambiguous": False, "notes": "Semantic equivalent for aktarım elemanı."},
    {"query_text": "Koruyucu kaplama gövdesi", "query_category": "semantic_equivalent", "source_norm": "mahfaza", "contextually_ambiguous": False, "notes": "Semantic equivalent for mahfaza / muhafaza."},
    {"query_text": "Kilit açma mekanizması", "query_category": "semantic_equivalent", "source_norm": "tetikleyici", "contextually_ambiguous": False, "notes": "Functional equivalent for tetikleyici / kilit mekanizması."},
    {"query_text": "Sıvı depolama bölmesi", "query_category": "semantic_equivalent", "source_norm": "hazne", "contextually_ambiguous": False, "notes": "Semantic equivalent for hazne."},
    {"query_text": "Isı üretme birimi", "query_category": "semantic_equivalent", "source_norm": "ısıtıcı", "contextually_ambiguous": False, "notes": "Functional equivalent for ısıtıcı."},
    # 3. Technical synonym (10)
    {"query_text": "Algılayıcı", "query_category": "technical_synonym", "source_norm": "sensör", "contextually_ambiguous": False, "notes": "Turkish synonym of sensör (both in corpus)."},
    {"query_text": "Sensör", "query_category": "technical_synonym", "source_norm": "algılayıcı", "contextually_ambiguous": False, "notes": "Loanword synonym of algılayıcı (both in corpus)."},
    {"query_text": "Aktüatör", "query_category": "technical_synonym", "source_norm": "eyleyici", "contextually_ambiguous": False, "notes": "Loanword synonym of eyleyici (both in corpus)."},
    {"query_text": "Amortisör", "query_category": "technical_synonym", "source_norm": "sönümleyici", "contextually_ambiguous": False, "notes": "Synonym of sönümleyici (both in corpus)."},
    {"query_text": "Şaft", "query_category": "technical_synonym", "source_norm": "mil", "contextually_ambiguous": False, "notes": "Synonym of mil (both in corpus)."},
    {"query_text": "Mil", "query_category": "technical_synonym", "source_norm": "şaft", "contextually_ambiguous": False, "notes": "Synonym of şaft (both in corpus)."},
    {"query_text": "Kontrolcü", "query_category": "technical_synonym", "source_norm": "kontrol ünitesi", "contextually_ambiguous": False, "notes": "Synonym of kontrol ünitesi (both in corpus)."},
    {"query_text": "Conta", "query_category": "technical_synonym", "source_norm": "sızdırmazlık elemanı", "contextually_ambiguous": False, "notes": "Specific/synonym counterpart to sızdırmazlık elemanı."},
    {"query_text": "Levha", "query_category": "technical_synonym", "source_norm": "plaka", "contextually_ambiguous": False, "notes": "Turkish synonym of plaka (both in corpus)."},
    {"query_text": "Konektör", "query_category": "technical_synonym", "source_norm": "bağlayıcı", "contextually_ambiguous": False, "notes": "Loanword synonym of bağlayıcı (both in corpus)."},
    # 4. Specific component (10)
    {"query_text": "Flanşlı burç", "query_category": "specific_component", "source_norm": "flanşlı burç", "contextually_ambiguous": False, "notes": "Specific P0209 element."},
    {"query_text": "Mekanik kelepçe", "query_category": "specific_component", "source_norm": "mekanik kelepçe", "contextually_ambiguous": False, "notes": "Specific P0262 element."},
    {"query_text": "Hareket aktarım mili", "query_category": "specific_component", "source_norm": "hareket aktarım mili", "contextually_ambiguous": False, "notes": "Specific P0209 element."},
    {"query_text": "Ana mahfaza", "query_category": "specific_component", "source_norm": "ana mahfaza", "contextually_ambiguous": False, "notes": "Specific P0257 element."},
    {"query_text": "Kanal açıklığı", "query_category": "specific_component", "source_norm": "kanal açıklığı", "contextually_ambiguous": False, "notes": "Specific P0257 element."},
    {"query_text": "Pinyon dişli", "query_category": "specific_component", "source_norm": "pinyon dişli", "contextually_ambiguous": False, "notes": "Specific multi-word gear component."},
    {"query_text": "Tork tüpü", "query_category": "specific_component", "source_norm": "tork tüpü", "contextually_ambiguous": False, "notes": "Specific aerospace structural tube."},
    {"query_text": "Kilit pimi", "query_category": "specific_component", "source_norm": "kilit pimi", "contextually_ambiguous": False, "notes": "Specific mechanical locking pin."},
    {"query_text": "Ray mekanizması", "query_category": "specific_component", "source_norm": "ray mekanizması", "contextually_ambiguous": False, "notes": "Specific linear guide mechanism."},
    {"query_text": "Pabuç çubuğu", "query_category": "specific_component", "source_norm": "pabuç çubuğu", "contextually_ambiguous": False, "notes": "Specific P0209 linkage rod."},
    # 5. Generalized terminology (10)
    {"query_text": "Destek elemanı", "query_category": "generalized_terminology", "source_norm": "destek çubuğu", "contextually_ambiguous": False, "notes": "Generalization of destek çubuğu / braket."},
    {"query_text": "Aktarım elemanı", "query_category": "generalized_terminology", "source_norm": "aktarım çubuğu", "contextually_ambiguous": False, "notes": "Generalization of aktarım çubuğu / dişli."},
    {"query_text": "Kilitleme elemanı", "query_category": "generalized_terminology", "source_norm": "kilit pimi", "contextually_ambiguous": False, "notes": "Generalization of kilit pimi / kilit mekanizması."},
    {"query_text": "Yatak elemanı", "query_category": "generalized_terminology", "source_norm": "rulman", "contextually_ambiguous": False, "notes": "Generalization of rulman / burç."},
    {"query_text": "Ara parça", "query_category": "generalized_terminology", "source_norm": "flanşlı burç", "contextually_ambiguous": False, "notes": "Generalized spacer/intermediate part."},
    {"query_text": "İletim hattı", "query_category": "generalized_terminology", "source_norm": "boru", "contextually_ambiguous": False, "notes": "Generalized fluid/signal conduit term from P0485."},
    {"query_text": "Ayar aparatı", "query_category": "generalized_terminology", "source_norm": "ayar bölgesi", "contextually_ambiguous": False, "notes": "Generalized adjustment element."},
    {"query_text": "Ölçüm birimi", "query_category": "generalized_terminology", "source_norm": "sensör ünitesi", "contextually_ambiguous": False, "notes": "Generalized sensing/measurement unit."},
    {"query_text": "Dönel eleman", "query_category": "generalized_terminology", "source_norm": "dişli takımı", "contextually_ambiguous": False, "notes": "Generalized rotating mechanical component."},
    {"query_text": "Bağlantı yapısı", "query_category": "generalized_terminology", "source_norm": "bağlantı braketi", "contextually_ambiguous": False, "notes": "Generalized structural connection element."},
    # 6. Abbreviation or spelling variation (10)
    {"query_text": "Pin", "query_category": "abbreviation_or_spelling_variation", "source_norm": "pim", "contextually_ambiguous": False, "notes": "Spelling variant (pin vs pim; both present in corpus)."},
    {"query_text": "Pim", "query_category": "abbreviation_or_spelling_variation", "source_norm": "pin", "contextually_ambiguous": False, "notes": "Spelling variant (pim vs pin; both present in corpus)."},
    {"query_text": "Civata", "query_category": "abbreviation_or_spelling_variation", "source_norm": "cıvata", "contextually_ambiguous": False, "notes": "Turkish dotless-i spelling variant of cıvata."},
    {"query_text": "Sensor", "query_category": "abbreviation_or_spelling_variation", "source_norm": "sensör", "contextually_ambiguous": False, "notes": "ASCII diacritic-dropped spelling variant of sensör."},
    {"query_text": "Muhafaza", "query_category": "abbreviation_or_spelling_variation", "source_norm": "mahfaza", "contextually_ambiguous": False, "notes": "Common Turkish variant of mahfaza (both used in patent prose)."},
    {"query_text": "Konnektör", "query_category": "abbreviation_or_spelling_variation", "source_norm": "konektör", "contextually_ambiguous": False, "notes": "Double-n spelling variation of konektör."},
    {"query_text": "Aktuator", "query_category": "abbreviation_or_spelling_variation", "source_norm": "aktüatör", "contextually_ambiguous": False, "notes": "ASCII spelling variant of aktüatör."},
    {"query_text": "Flans", "query_category": "abbreviation_or_spelling_variation", "source_norm": "flanş", "contextually_ambiguous": False, "notes": "ASCII spelling variant of flanş."},
    {"query_text": "Saft", "query_category": "abbreviation_or_spelling_variation", "source_norm": "şaft", "contextually_ambiguous": False, "notes": "ASCII spelling variant of şaft."},
    {"query_text": "Kontrol un.", "query_category": "abbreviation_or_spelling_variation", "source_norm": "kontrol ünitesi", "contextually_ambiguous": False, "notes": "Abbreviated form of kontrol ünitesi."},
    # 7. Ambiguous technical term (10) — all explicitly flagged contextually_ambiguous=True
    {"query_text": "Gövde", "query_category": "ambiguous_technical_term", "source_norm": "gövde", "contextually_ambiguous": True, "notes": "Occurs in 231/352 patents with widely differing referents (airframe, housing, valve body, bracket)."},
    {"query_text": "Açıklık", "query_category": "ambiguous_technical_term", "source_norm": "açıklık", "contextually_ambiguous": True, "notes": "Generic aperture/hole/slot/clearance term across 60 patents."},
    {"query_text": "Yuva", "query_category": "ambiguous_technical_term", "source_norm": "yuva", "contextually_ambiguous": True, "notes": "Generic slot/socket/seat/cavity term across 56 patents."},
    {"query_text": "Çıkıntı", "query_category": "ambiguous_technical_term", "source_norm": "çıkıntı", "contextually_ambiguous": True, "notes": "Generic protrusion/boss/tab/lug term across 50 patents."},
    {"query_text": "Kol", "query_category": "ambiguous_technical_term", "source_norm": "kol", "contextually_ambiguous": True, "notes": "Generic arm/lever/handle/boom term across 33 patents."},
    {"query_text": "Parça", "query_category": "ambiguous_technical_term", "source_norm": "parça", "contextually_ambiguous": True, "notes": "Highly generic component/part term across 28 patents."},
    {"query_text": "Birinci konum", "query_category": "ambiguous_technical_term", "source_norm": "birinci konum", "contextually_ambiguous": True, "notes": "Abstract state label (62 patents); meaning depends entirely on system context."},
    {"query_text": "İkinci konum", "query_category": "ambiguous_technical_term", "source_norm": "ikinci konum", "contextually_ambiguous": True, "notes": "Abstract state label (52 patents); meaning depends entirely on system context."},
    {"query_text": "Kanal", "query_category": "ambiguous_technical_term", "source_norm": "kanal", "contextually_ambiguous": True, "notes": "Can refer to fluid channel, cable duct, mechanical groove/slot, or signal channel (52 patents)."},
    {"query_text": "Eleman", "query_category": "ambiguous_technical_term", "source_norm": "eleman", "contextually_ambiguous": True, "notes": "Extremely underspecified technical element noun."},
)

_DOMAIN_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("fluid_thermal_propulsion", ("akışkan", "tahliye", "yağ", "ısı", "termal", "egzoz", "yakıt", "soğut", "pompa", "hidrolik", "basınç", "valf", "boru", "klima")),
    ("structural_mounting_clamping", ("kelepçe", "montaj", "sabitle", "braket", "bağlantı", "tutucu", "destek", "flanş", "taşıyıcı", "panel")),
    ("actuation_mechanisms_kinematics", ("eyleyici", "kilit", "hareket", "menteşe", "kapak", "mekanizma", "iletim", "fren", "iniş", "dişli", "şaft", "mandal", "yönlendirme", "kanopi", "sönüm")),
    ("avionics_control_sensors", ("aviyonik", "kontrol", "sensör", "algılayıcı", "radar", "anten", "elektrik", "navigasyon", "ekran", "bilgisayar", "sinyal", "filo", "veri", "haberleşme")),
    ("materials_manufacturing_composites", ("kompozit", "üretim", "kalıp", "şekillendirme", "kaynak", "kaplama", "toz", "eklemeli", "tamir", "imalat", "zırh", "soğurucu", "optimizasyon")),
    ("munitions_payload_airframe", ("mühimmat", "fırlat", "silah", "helikopter", "hava aracı", "kanat", "faydalı yük", "bomba", "sway", "pod")),
    ("testing_measurement_optics", ("test", "ölçüm", "görüntü", "optik", "katadioptrik", "lens", "lazer", "kalibrasyon", "algılama", "kamera", "titreşim")),
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _classify_technical_domain(title: str | None, elements: Sequence[str]) -> str:
    blob = normalize_turkish(" ".join([title or "", *elements]))
    for domain, keywords in _DOMAIN_RULES:
        if any(normalize_turkish(kw) in blob for kw in keywords):
            return domain
    return "other_aerospace_systems"


def _complexity_bucket(element_count: int) -> str:
    if element_count <= 11:
        return "small"
    if element_count <= 20:
        return "medium"
    return "complex"


def normalize_patent_publication_id(raw: str) -> str:
    """Normalize a patent publication identifier (e.g., ``'US 10800540 -'`` -> ``'US10800540'``)."""
    cleaned = re.sub(r"[^A-Za-z0-9]", "", raw).upper()
    return cleaned


def _classify_citation_reason(context_text: str) -> str:
    norm = normalize_turkish(context_text)
    if any(k in norm for k in ("yenilik", "buluş basamağı", "madde 54", "madde 56", "novelty", "inventive step")):
        return "novelty_or_inventive_step_comparison"
    if any(k in norm for k in ("benzer", "karşılaştır", "aksine", "farklı", "avantaj", "unsur")):
        return "component_level_comparison"
    if any(k in norm for k in ("tekniğin bilinen durumu", "literatür", "önceki teknik", "prior art", "background")):
        return "background_or_prior_art_overview"
    return "unspecified_citation"


def _extract_xlsx_summary(path: Path) -> dict[str, Any]:
    """Read basic sheet/row metadata from an ``.xlsx`` workbook via stdlib XML."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as zf:
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        sheets = [s.attrib.get("name", "") for s in wb.findall(".//m:sheet", ns)]
        sheet_files = sorted(
            n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )
        total_rows = 0
        for sf in sheet_files:
            sroot = ET.fromstring(zf.read(sf))
            total_rows += len(sroot.findall(".//m:row", ns))
    return {"sheets": sheets, "total_rows": total_rows}


# ---------------------------------------------------------------------------
# 1. Read-only DB & model inventory
# ---------------------------------------------------------------------------

def audit_database_and_models(
    *,
    dsn: str | None = None,
    env_file: Path | str | None = Path(".env"),
) -> dict[str, Any]:
    """Perform a read-only audit of PostgreSQL counts, models, and representations."""
    with get_connection(dsn=dsn, env_file=env_file) as conn:
        with conn.cursor() as cur:
            counts = fetch_table_counts(cur)
            cur.execute(
                """
                SELECT id, name, version, quantization, dimensions, runtime
                FROM embedding_models
                ORDER BY id ASC;
                """
            )
            models = [
                {
                    "id": int(r[0]),
                    "name": str(r[1]),
                    "version": str(r[2]),
                    "quantization": str(r[3]),
                    "dimensions": int(r[4]),
                    "runtime": str(r[5]),
                }
                for r in cur.fetchall()
            ]
            cur.execute(
                """
                SELECT id, name, version, scope, template
                FROM embedding_representations
                ORDER BY id ASC;
                """
            )
            reps = [
                {
                    "id": int(r[0]),
                    "name": str(r[1]),
                    "version": int(r[2]),
                    "scope": str(r[3]),
                    "template": str(r[4]),
                }
                for r in cur.fetchall()
            ]
            def_cov = fetch_embedding_coverage(cur)
            pat_cov = fetch_patent_embedding_coverage(cur)

    mismatches = {
        table: {"expected": expected, "actual": counts.get(table)}
        for table, expected in EXPECTED_TABLE_COUNTS.items()
        if counts.get(table) != expected
    }
    active_model_ids = sorted({c["model_id"] for c in pat_cov})
    return {
        "audited_at": _utc_now_iso(),
        "table_counts": counts,
        "matches_expected_snapshot": len(mismatches) == 0,
        "snapshot_mismatches": mismatches,
        "registered_models": models,
        "active_model_ids": active_model_ids,
        "representations": reps,
        "definition_embedding_coverage": def_cov,
        "patent_embedding_coverage": pat_cov,
    }


def _load_corpus_patents(
    *,
    dsn: str | None = None,
    env_file: Path | str | None = Path(".env"),
) -> tuple[list[dict[str, Any]], dict[str, list[int]]]:
    """Load all patent metadata and ``patent_code -> [patent_id, ...]`` lookup."""
    with get_connection(dsn=dsn, env_file=env_file) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    p.id,
                    p.patent_code,
                    p.file_name,
                    p.title,
                    p.all_elements,
                    p.all_elements_source,
                    (SELECT COUNT(*) FROM patent_elements pe WHERE pe.patent_id = p.id) AS element_row_count,
                    (SELECT COUNT(*) FROM element_definitions ed JOIN patent_elements pe ON pe.id = ed.element_id WHERE pe.patent_id = p.id) AS definition_row_count
                FROM patents p
                ORDER BY p.id ASC;
                """
            )
            patents: list[dict[str, Any]] = []
            ids_by_code: dict[str, list[int]] = {}
            for row in cur.fetchall():
                pid = int(row[0])
                code = str(row[1]).strip()
                elems = [str(e) for e in (row[4] or ())]
                patents.append(
                    {
                        "patent_id": pid,
                        "patent_code": code,
                        "file_name": str(row[2]),
                        "title": str(row[3]) if row[3] is not None else None,
                        "all_elements": elems,
                        "all_elements_source": str(row[5]),
                        "element_row_count": int(row[6]),
                        "definition_row_count": int(row[7]),
                        "technical_domain": _classify_technical_domain(row[3], elems),
                        "complexity_bucket": _complexity_bucket(len(elems)),
                    }
                )
                ids_by_code.setdefault(code.upper(), []).append(pid)
    return patents, ids_by_code


# ---------------------------------------------------------------------------
# 2. Research report reference extraction & closed-corpus mapping
# ---------------------------------------------------------------------------

def extract_report_references_from_docx(
    docx_path: Path,
    *,
    source_patent_id: str,
    corpus_ids_by_code: Mapping[str, Sequence[int]],
    corpus_ids_by_file_norm: Mapping[str, Sequence[int]] | None = None,
) -> list[dict[str, Any]]:
    """Extract patent citations from one ``Araştırma Raporu`` DOCX and map to corpus."""
    paragraphs = extract_docx_paragraphs(docx_path)
    refs_by_norm: dict[str, dict[str, Any]] = {}

    for para_idx, para in enumerate(paragraphs):
        for match in _PUB_NUMBER_RE.finditer(para):
            raw_id = match.group(0).strip()
            norm_id = normalize_patent_publication_id(raw_id)
            if len(norm_id) < 6:
                continue
            # Avoid duplicating stem vs kind-code noise when identical stem already exists
            entry = refs_by_norm.get(norm_id)
            snippet = para[:500].strip()
            reason = _classify_citation_reason(para)
            if entry is None:
                matched_ids: list[int] = []
                mapping_method = "exact_identifier_lookup"
                mapping_confidence = "high"
                if norm_id in corpus_ids_by_code:
                    matched_ids = list(corpus_ids_by_code[norm_id])
                elif corpus_ids_by_file_norm and norm_id in corpus_ids_by_file_norm:
                    matched_ids = list(corpus_ids_by_file_norm[norm_id])

                if len(matched_ids) == 1:
                    mapping_status = "verified_in_corpus"
                    matched_db_id: int | None = matched_ids[0]
                elif len(matched_ids) > 1:
                    mapping_status = "ambiguous"
                    matched_db_id = None
                    mapping_confidence = "low"
                else:
                    mapping_status = "external_not_in_corpus"
                    matched_db_id = None
                    mapping_confidence = "high"

                refs_by_norm[norm_id] = {
                    "source_report": str(docx_path).replace("\\", "/"),
                    "source_patent_id": source_patent_id,
                    "external_patent_identifier": norm_id,
                    "raw_mentions": [raw_id],
                    "matched_database_patent_id": matched_db_id,
                    "candidate_database_patent_ids": matched_ids,
                    "mapping_method": mapping_method,
                    "mapping_status": mapping_status,
                    "mapping_confidence": mapping_confidence,
                    "citation_reason": reason,
                    "relevance_evidence": [f"para_{para_idx}: {snippet}"],
                    "auto_labeled_relevant": False,
                    "review_status": "pending_human_review",
                }
            else:
                if raw_id not in entry["raw_mentions"]:
                    entry["raw_mentions"].append(raw_id)
                if len(entry["relevance_evidence"]) < 3:
                    ev = f"para_{para_idx}: {snippet}"
                    if ev not in entry["relevance_evidence"]:
                        entry["relevance_evidence"].append(ev)
                if entry["citation_reason"] == "unspecified_citation" and reason != "unspecified_citation":
                    entry["citation_reason"] = reason

    return sorted(refs_by_norm.values(), key=lambda r: r["external_patent_identifier"])


def _infer_patent_code_from_path(path: Path) -> str | None:
    match = re.search(r"\b(P\d{4})\b", str(path), re.IGNORECASE)
    return match.group(1).upper() if match else None


def build_research_report_mapping(
    *,
    eval_root: Path | str = DEFAULT_EVAL_ROOT,
    output_dir: Path | str | None = None,
    corpus_patents: Sequence[Mapping[str, Any]] | None = None,
    dsn: str | None = None,
    env_file: Path | str | None = Path(".env"),
) -> dict[str, Any]:
    """Scan all evaluation research reports and map cited patents against PostgreSQL."""
    root = Path(eval_root)
    if corpus_patents is None:
        corpus_patents, _ = _load_corpus_patents(dsn=dsn, env_file=env_file)

    ids_by_code: dict[str, list[int]] = {}
    ids_by_file_norm: dict[str, list[int]] = {}
    for p in corpus_patents:
        code_norm = normalize_patent_publication_id(str(p["patent_code"]))
        ids_by_code.setdefault(code_norm, []).append(int(p["patent_id"]))
        stem = Path(str(p["file_name"])).stem
        file_prefix = stem.split("_", 1)[0]
        fn_norm = normalize_patent_publication_id(file_prefix)
        if fn_norm:
            ids_by_file_norm.setdefault(fn_norm, []).append(int(p["patent_id"]))

    report_files: list[Path] = []
    for candidate in sorted(root.rglob("*.docx")):
        norm_name = normalize_turkish(candidate.name)
        if "rapor" in norm_name or "enes_ara" in norm_name or "araştırma" in norm_name or "arastirma" in norm_name:
            report_files.append(candidate)

    all_refs: list[dict[str, Any]] = []
    report_inventory: list[dict[str, Any]] = []
    seen_source_codes: set[str] = set()

    for rf in report_files:
        code = _infer_patent_code_from_path(rf) or "UNKNOWN"
        seen_source_codes.add(code)
        extracted = extract_report_references_from_docx(
            rf,
            source_patent_id=code,
            corpus_ids_by_code=ids_by_code,
            corpus_ids_by_file_norm=ids_by_file_norm,
        )
        all_refs.extend(extracted)
        report_inventory.append(
            {
                "source_patent_id": code,
                "report_path": str(rf).replace("\\", "/"),
                "in_database_corpus": code in ids_by_code,
                "extracted_reference_count": len(extracted),
            }
        )

    missing_source_documents: list[dict[str, Any]] = []
    for code in REAL_CASE_CODES:
        if code not in seen_source_codes:
            missing_source_documents.append(
                {
                    "patent_code": code,
                    "status": "original_bbf_and_research_report_not_available_in_repo",
                    "in_database_corpus": code in ids_by_code,
                    "note": (
                        "Present in PostgreSQL corpus and usable as a controlled query via "
                        "stored all_elements, but no original BBF or Araştırma Raporu file "
                        "exists under data/evaluation/."
                    ),
                }
            )

    legacy_exports: list[dict[str, Any]] = []
    for xfile in sorted(root.rglob("*search_results*.xlsx")):
        summary = _extract_xlsx_summary(xfile)
        legacy_exports.append(
            {
                "path": str(xfile).replace("\\", "/"),
                "source_patent_id": _infer_patent_code_from_path(xfile),
                "classification": "legacy_embedding_search_export_excluded_from_ground_truth",
                "sheets": summary["sheets"],
                "total_rows": summary["total_rows"],
            }
        )

    status_counts = Counter(r["mapping_status"] for r in all_refs)
    unique_ext_ids = sorted({r["external_patent_identifier"] for r in all_refs})

    payload: dict[str, Any] = {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "generated_at": _utc_now_iso(),
        "corpus_size": len(corpus_patents),
        "policy": (
            "Citations from Araştırma Raporu documents are NOT automatically labeled relevant. "
            "Matching against the 352-patent PostgreSQL corpus uses exact publication/patent "
            "identifiers only (never title similarity). Out-of-corpus references are excluded "
            "from closed-corpus retrievable relevance counts."
        ),
        "summary": {
            "reports_scanned": len(report_files),
            "total_reference_records": len(all_refs),
            "unique_external_identifiers": len(unique_ext_ids),
            "verified_in_corpus": status_counts.get("verified_in_corpus", 0),
            "external_not_in_corpus": status_counts.get("external_not_in_corpus", 0),
            "ambiguous": status_counts.get("ambiguous", 0),
            "unresolved": status_counts.get("unresolved", 0),
            "closed_corpus_coverage_ratio": round(
                status_counts.get("verified_in_corpus", 0) / float(len(all_refs)), 6
            )
            if all_refs
            else 0.0,
        },
        "report_inventory": report_inventory,
        "missing_source_documents": missing_source_documents,
        "legacy_search_exports_inventory": legacy_exports,
        "references": all_refs,
    }
    if output_dir is not None:
        _write_json(Path(output_dir) / "research_report_reference_mapping.json", payload)
    return payload


# ---------------------------------------------------------------------------
# 3. Frozen query dataset preparation (Patent-level & Element-level)
# ---------------------------------------------------------------------------

def select_stratified_corpus_patents(
    corpus_patents: Sequence[Mapping[str, Any]],
    *,
    exclude_codes: Sequence[str],
    target_count: int = 19,
    seed: int = BENCHMARK_SEED,
    min_elements: int = 4,
) -> list[dict[str, Any]]:
    """Deterministically sample diverse patents across domains and complexity buckets."""
    rng = random.Random(seed)
    code_counts = Counter(str(p["patent_code"]).upper() for p in corpus_patents)
    excluded_upper = {c.upper() for c in exclude_codes}

    eligible = [
        dict(p)
        for p in corpus_patents
        if str(p["patent_code"]).upper() not in excluded_upper
        and code_counts[str(p["patent_code"]).upper()] == 1
        and len(p.get("all_elements") or ()) >= min_elements
    ]
    if len(eligible) < target_count:
        raise ValueError(
            f"Not enough eligible patents for stratified sampling: need {target_count}, "
            f"found {len(eligible)}."
        )

    strata: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for p in sorted(eligible, key=lambda item: int(item["patent_id"])):
        key = (str(p["technical_domain"]), str(p["complexity_bucket"]))
        strata.setdefault(key, []).append(p)

    # Shuffle inside each stratum deterministically
    for key in sorted(strata):
        rng.shuffle(strata[key])

    # Round-robin across domains and complexity buckets for maximum diversity
    domain_order = sorted({k[0] for k in strata})
    bucket_order = ["small", "medium", "complex"]
    selected: list[dict[str, Any]] = []
    selected_ids: set[int] = set()

    while len(selected) < target_count:
        progressed = False
        for bucket in bucket_order:
            for domain in domain_order:
                if len(selected) >= target_count:
                    break
                items = strata.get((domain, bucket))
                if items:
                    chosen = items.pop(0)
                    if int(chosen["patent_id"]) not in selected_ids:
                        selected.append(chosen)
                        selected_ids.add(int(chosen["patent_id"]))
                        progressed = True
            if len(selected) >= target_count:
                break
        if not progressed:
            break

    return sorted(selected, key=lambda item: int(item["patent_id"]))


def _load_expert_references_file(eval_root: Path) -> dict[str, Any]:
    path = eval_root / "prepared" / "expert_references.json"
    if not path.is_file():
        return {}
    return _read_json(path).get("patents") or {}


def _load_phase2_6_ai_elements(phase2_6_root: Path) -> dict[str, tuple[list[str], str]]:
    """Load Phase 2.6 AI-generated Unsur lists (never marked human-approved)."""
    sources = {
        "P0257": phase2_6_root / "dev_multimodal_v2_search_report" / "P0257" / "ai_elements.json",
        "P0271": phase2_6_root / "dev_multimodal_v2_search_report" / "P0271" / "ai_elements.json",
        "P0485": phase2_6_root / "dev_multimodal_v2_search_report" / "P0485" / "ai_elements.json",
        "P0209": phase2_6_root / "heldout_multimodal_v2_search_report" / "P0209" / "ai_elements.json",
        "P0262": phase2_6_root / "heldout_multimodal_v2_search_report" / "P0262" / "ai_elements.json",
    }
    loaded: dict[str, tuple[list[str], str]] = {}
    for code, path in sources.items():
        if not path.is_file():
            continue
        payload = _read_json(path)
        raw_elems = payload.get("elements") if isinstance(payload, dict) else payload
        if not isinstance(raw_elems, list):
            continue
        names = [
            str(e.get("canonical_name") or e.get("name") or e.get("element_name") or "").strip()
            for e in raw_elems
            if isinstance(e, dict)
        ]
        names = [n for n in names if n]
        if names:
            loaded[code] = (names, str(path).replace("\\", "/"))
    return loaded


def build_patent_query_dataset(
    corpus_patents: Sequence[Mapping[str, Any]],
    ids_by_code: Mapping[str, Sequence[int]],
    *,
    eval_root: Path = DEFAULT_EVAL_ROOT,
    phase2_6_root: Path = DEFAULT_PHASE2_6_ROOT,
    report_mapping: Mapping[str, Any] | None = None,
    sampled_corpus_count: int = 19,
    seed: int = BENCHMARK_SEED,
) -> dict[str, Any]:
    """Build frozen controlled (expert) and end-to-end (AI) patent-level queries."""
    patents_by_code = {}
    for p in corpus_patents:
        patents_by_code.setdefault(str(p["patent_code"]).upper(), p)

    expert_refs = _load_expert_references_file(eval_root)
    report_codes = set()
    if report_mapping:
        for inv in report_mapping.get("report_inventory") or ():
            if inv.get("extracted_reference_count", 0) > 0:
                report_codes.add(str(inv["source_patent_id"]).upper())

    controlled_queries: list[dict[str, Any]] = []
    paired_id_by_code: dict[str, str] = {}

    def _make_patent_entry(
        *,
        query_id: str,
        source_patent_id: int | None,
        source_patent_code: str,
        title_meta: str | None,
        raw_elements: Sequence[str],
        query_type: str,
        query_source: str,
        unsur_provenance: str,
        source_available_metadata: dict[str, Any],
        exclude_ids: Sequence[int],
        paired_controlled_query_id: str | None = None,
    ) -> dict[str, Any]:
        deduped = dedupe_elements_preserve_order(raw_elements)
        normalized = [normalize_turkish(e) for e in deduped]
        serialized = format_patent_query_text(deduped, representation_name="all_elements")
        return {
            "query_id": query_id,
            "source_patent_id": source_patent_id,
            "source_patent_code": source_patent_code,
            "exclude_patent_ids": sorted(set(int(x) for x in exclude_ids)),
            "technical_domain": _classify_technical_domain(title_meta, deduped),
            "complexity_bucket": _complexity_bucket(len(deduped)),
            "query_type": query_type,
            "unsur_provenance": unsur_provenance,
            "original_unsur_list": list(raw_elements),
            "normalized_unsur_list": normalized,
            "serialized_query": serialized,
            "query_sha256": _sha256_text(serialized),
            "query_source": query_source,
            "has_research_report_refs": source_patent_code.upper() in report_codes,
            "paired_controlled_query_id": paired_controlled_query_id,
            "source_available_metadata": source_available_metadata,
        }

    # First add the 6 real evaluation cases
    for code in REAL_CASE_CODES:
        qid = f"PQ{len(controlled_queries) + 1:03d}"
        paired_id_by_code[code] = qid
        db_row = patents_by_code.get(code)
        exclude_ids = list(ids_by_code.get(code, ()))

        if db_row is not None:
            raw_elems = list(db_row["all_elements"])
            has_bbf = code != "P0400"
            meta = {
                "in_database_corpus": True,
                "original_bbf_available": has_bbf,
                "research_report_available": code in report_codes,
                "expert_reference_available": code in expert_refs,
                "all_elements_source": db_row["all_elements_source"],
                "element_row_count": db_row["element_row_count"],
                "definition_row_count": db_row["definition_row_count"],
                "notes": (
                    "Original BBF/research report files are unavailable in data/evaluation/; "
                    "using verified PostgreSQL all_elements."
                    if code == "P0400"
                    else "Verified real evaluation case present in PostgreSQL corpus."
                ),
            }
            controlled_queries.append(
                _make_patent_entry(
                    query_id=qid,
                    source_patent_id=int(db_row["patent_id"]),
                    source_patent_code=code,
                    title_meta=db_row.get("title"),
                    raw_elements=raw_elems,
                    query_type="controlled_expert",
                    query_source="postgresql_patents_all_elements",
                    unsur_provenance="expert_defined",
                    source_available_metadata=meta,
                    exclude_ids=exclude_ids,
                )
            )
        elif code in expert_refs:
            ref = expert_refs[code]
            raw_elems = [str(e["name"]) for e in ref.get("elements", [])]
            meta = {
                "in_database_corpus": False,
                "original_bbf_available": True,
                "research_report_available": code in report_codes,
                "expert_reference_available": True,
                "source_documents": list(ref.get("source_documents", [])),
                "notes": (
                    "Out-of-corpus evaluation case (P0271 is not among the 352 patents in "
                    "PostgreSQL); no self-retrieval exclusion ID required."
                ),
            }
            controlled_queries.append(
                _make_patent_entry(
                    query_id=qid,
                    source_patent_id=None,
                    source_patent_code=code,
                    title_meta=ref.get("title"),
                    raw_elements=raw_elems,
                    query_type="controlled_expert",
                    query_source="data/evaluation/prepared/expert_references.json",
                    unsur_provenance="expert_defined",
                    source_available_metadata=meta,
                    exclude_ids=[],
                )
            )

    # Stratified sample from remaining corpus patents
    sampled = select_stratified_corpus_patents(
        corpus_patents,
        exclude_codes=REAL_CASE_CODES,
        target_count=sampled_corpus_count,
        seed=seed,
    )
    for row in sampled:
        qid = f"PQ{len(controlled_queries) + 1:03d}"
        code = str(row["patent_code"]).upper()
        exclude_ids = list(ids_by_code.get(code, (int(row["patent_id"]),)))
        meta = {
            "in_database_corpus": True,
            "original_bbf_available": False,
            "research_report_available": False,
            "expert_reference_available": False,
            "all_elements_source": row["all_elements_source"],
            "element_row_count": row["element_row_count"],
            "definition_row_count": row["definition_row_count"],
            "sampling_method": "stratified_domain_complexity_round_robin",
            "sampling_seed": seed,
        }
        controlled_queries.append(
            _make_patent_entry(
                query_id=qid,
                source_patent_id=int(row["patent_id"]),
                source_patent_code=code,
                title_meta=row.get("title"),
                raw_elements=row["all_elements"],
                query_type="controlled_expert",
                query_source="postgresql_patents_all_elements_stratified_sample",
                unsur_provenance="expert_defined",
                source_available_metadata=meta,
                exclude_ids=exclude_ids,
            )
        )

    # Separate End-to-End AI queries (Phase 2.6 outputs; never merged into controlled!)
    e2e_queries: list[dict[str, Any]] = []
    ai_outputs = _load_phase2_6_ai_elements(phase2_6_root)
    for code in ("P0209", "P0257", "P0262", "P0271", "P0485"):
        if code not in ai_outputs:
            continue
        names, src_path = ai_outputs[code]
        db_row = patents_by_code.get(code)
        exclude_ids = list(ids_by_code.get(code, ()))
        title_meta = db_row.get("title") if db_row else (expert_refs.get(code) or {}).get("title")
        e2e_queries.append(
            _make_patent_entry(
                query_id=f"PQ_E2E_{len(e2e_queries) + 1:03d}",
                source_patent_id=int(db_row["patent_id"]) if db_row else None,
                source_patent_code=code,
                title_meta=title_meta,
                raw_elements=names,
                query_type="end_to_end_ai",
                query_source=src_path,
                unsur_provenance="ai_generated_not_human_approved",
                source_available_metadata={
                    "in_database_corpus": db_row is not None,
                    "phase_2_variant": "multimodal_v2_search_report",
                    "human_approved": False,
                },
                exclude_ids=exclude_ids,
                paired_controlled_query_id=paired_id_by_code.get(code),
            )
        )

    return {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "generated_at": _utc_now_iso(),
        "seed": seed,
        "scope": "patent",
        "representation": "all_elements",
        "primary_benchmark_note": (
            "Primary Phase 3.2 evaluation uses `controlled_queries` (expert-defined Unsur lists). "
            "`end_to_end_ai_queries` (Phase 2.6 AI-generated, NOT human-approved) are stored "
            "and evaluated separately; metrics are never merged."
        ),
        "counts": {
            "controlled_queries": len(controlled_queries),
            "end_to_end_ai_queries": len(e2e_queries),
            "total_queries": len(controlled_queries) + len(e2e_queries),
            "domains_represented": dict(Counter(q["technical_domain"] for q in controlled_queries)),
            "complexity_buckets": dict(Counter(q["complexity_bucket"] for q in controlled_queries)),
        },
        "controlled_queries": controlled_queries,
        "end_to_end_ai_queries": e2e_queries,
    }


def _fetch_element_anchors(
    target_norms: Sequence[str],
    *,
    dsn: str | None = None,
    env_file: Path | str | None = Path(".env"),
) -> dict[str, dict[str, Any]]:
    """Fetch one deterministic anchor element (preferring real eval patents) per norm."""
    unique_norms = list(dict.fromkeys(normalize_turkish(n) for n in target_norms if n))
    if not unique_norms:
        return {}
    with get_connection(dsn=dsn, env_file=env_file) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    pe.id,
                    pe.patent_id,
                    p.patent_code,
                    p.title,
                    pe.element_name,
                    pe.element_name_norm,
                    (SELECT ed.definition FROM element_definitions ed WHERE ed.element_id = pe.id ORDER BY ed.id ASC LIMIT 1) AS def_text
                FROM patent_elements pe
                JOIN patents p ON p.id = pe.patent_id
                WHERE pe.element_name_norm = ANY(%s)
                ORDER BY
                    CASE WHEN p.patent_code IN ('P0209','P0257','P0262','P0400','P0485') THEN 0 ELSE 1 END ASC,
                    pe.id ASC;
                """,
                (unique_norms,),
            )
            anchors: dict[str, dict[str, Any]] = {}
            for row in cur.fetchall():
                norm = str(row[5])
                if norm not in anchors:
                    anchors[norm] = {
                        "element_id": int(row[0]),
                        "patent_id": int(row[1]),
                        "patent_code": str(row[2]),
                        "patent_title": str(row[3]) if row[3] is not None else None,
                        "element_name": str(row[4]),
                        "element_name_norm": norm,
                        "definition_preview": str(row[6])[:300] if row[6] is not None else None,
                    }
    return anchors


def build_element_query_dataset(
    ids_by_code: Mapping[str, Sequence[int]],
    *,
    anchors: Mapping[str, Mapping[str, Any]] | None = None,
    query_specs: Sequence[Mapping[str, Any]] = _CURATED_ELEMENT_QUERY_SPECS,
    dsn: str | None = None,
    env_file: Path | str | None = Path(".env"),
    seed: int = BENCHMARK_SEED,
) -> dict[str, Any]:
    """Build frozen element-level query dataset (`name_only`, 7 categories)."""
    if anchors is None:
        source_norms = [str(s["source_norm"]) for s in query_specs if s.get("source_norm")]
        anchors = _fetch_element_anchors(source_norms, dsn=dsn, env_file=env_file)

    queries: list[dict[str, Any]] = []
    for idx, spec in enumerate(query_specs, start=1):
        qtext = str(spec["query_text"]).strip()
        qcat = str(spec["query_category"]).strip()
        if qcat not in ELEMENT_QUERY_CATEGORIES:
            raise ValueError(f"Unsupported element query_category: {qcat!r}")
        src_norm = normalize_turkish(str(spec.get("source_norm") or ""))
        anchor = anchors.get(src_norm) if src_norm else None

        source_element_id = int(anchor["element_id"]) if anchor else None
        source_patent_id = int(anchor["patent_id"]) if anchor else None
        source_patent_code = str(anchor["patent_code"]).upper() if anchor else None
        exclude_patent_ids = (
            sorted(set(int(x) for x in ids_by_code.get(source_patent_code, (source_patent_id,))))
            if source_patent_code and source_patent_id is not None
            else []
        )
        exclude_element_ids = [source_element_id] if source_element_id is not None else []
        serialized = format_element_query_text(qtext, representation_name="name_only")

        technical_context = None
        if anchor:
            technical_context = (
                f"Patent {anchor['patent_code']} ({anchor.get('patent_title') or 'untitled'}) | "
                f"Anchor element: {anchor['element_name']} | "
                f"Definition excerpt: {anchor.get('definition_preview') or 'n/a'}"
            )

        queries.append(
            {
                "query_id": f"EQ{idx:03d}",
                "query_text": qtext,
                "query_category": qcat,
                "contextually_ambiguous": bool(spec.get("contextually_ambiguous", False)),
                "source_element_id": source_element_id,
                "source_patent_id": source_patent_id,
                "source_patent_code": source_patent_code,
                "exclude_patent_ids": exclude_patent_ids,
                "exclude_element_ids": exclude_element_ids,
                "technical_context": technical_context,
                "query_origin": "corpus_grounded_curated_phase_3_2",
                "anchor_element_name_norm": src_norm or None,
                "serialized_query": serialized,
                "query_sha256": _sha256_text(serialized),
                "notes": str(spec.get("notes") or ""),
            }
        )

    cat_counts = dict(Counter(q["query_category"] for q in queries))
    ambig_count = sum(1 for q in queries if q["contextually_ambiguous"])
    return {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "generated_at": _utc_now_iso(),
        "seed": seed,
        "scope": "definition",
        "representation": "name_only",
        "primary_input_policy": (
            "Primary embedding input contains the element name only (`Unsur İsmi: {element_name}`). "
            "Technical context is retained strictly for human relevance review."
        ),
        "counts": {
            "total_queries": len(queries),
            "by_category": cat_counts,
            "contextually_ambiguous": ambig_count,
            "anchored_to_db_element": sum(1 for q in queries if q["source_element_id"] is not None),
        },
        "queries": queries,
    }


def build_frozen_datasets(
    *,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    eval_root: Path | str = DEFAULT_EVAL_ROOT,
    phase2_6_root: Path | str = DEFAULT_PHASE2_6_ROOT,
    sampled_corpus_count: int = 19,
    seed: int = BENCHMARK_SEED,
    dsn: str | None = None,
    env_file: Path | str | None = Path(".env"),
) -> dict[str, Any]:
    """Audit DB, map research reports, build and freeze both query datasets + manifest."""
    out = Path(output_dir)
    db_audit = audit_database_and_models(dsn=dsn, env_file=env_file)
    corpus_patents, ids_by_code = _load_corpus_patents(dsn=dsn, env_file=env_file)

    report_mapping_path = out / "research_report_reference_mapping.json"
    if report_mapping_path.is_file():
        report_mapping = _read_json(report_mapping_path)
    else:
        report_mapping = build_research_report_mapping(
            eval_root=eval_root,
            output_dir=out,
            corpus_patents=corpus_patents,
        )

    patent_ds = build_patent_query_dataset(
        corpus_patents,
        ids_by_code,
        eval_root=Path(eval_root),
        phase2_6_root=Path(phase2_6_root),
        report_mapping=report_mapping,
        sampled_corpus_count=sampled_corpus_count,
        seed=seed,
    )
    element_ds = build_element_query_dataset(
        ids_by_code,
        dsn=dsn,
        env_file=env_file,
        seed=seed,
    )

    patent_queries_path = out / "patent_level" / "queries.json"
    element_queries_path = out / "element_level" / "queries.json"
    _write_json(patent_queries_path, patent_ds)
    _write_json(element_queries_path, element_ds)

    active_models = []
    for key in DEFAULT_PATENT_MODEL_KEYS:
        spec = get_model_spec(key)
        db_row = next(
            (
                m
                for m in db_audit["registered_models"]
                if m["name"] == spec.name
                and m["version"] == spec.version
                and m["quantization"] == spec.quantization
                and m["dimensions"] == spec.dimensions
                and m["runtime"] == spec.runtime
            ),
            None,
        )
        active_models.append(
            {
                "model_key": key,
                "short_name": ACTIVE_MODEL_SHORT_NAMES[key],
                "db_id": db_row["id"] if db_row else None,
                "model_id": spec.model_id,
                "dimensions": spec.dimensions,
                "quantization": spec.quantization,
                "normalize": spec.normalize,
                "runtime": spec.runtime,
            }
        )

    manifest = {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "frozen_at": _utc_now_iso(),
        "frozen": True,
        "seed": seed,
        "database_inventory": {
            "table_counts": db_audit["table_counts"],
            "matches_expected_snapshot": db_audit["matches_expected_snapshot"],
            "snapshot_mismatches": db_audit["snapshot_mismatches"],
            "active_model_ids": db_audit["active_model_ids"],
        },
        "active_models": active_models,
        "representations": {
            "patent_level": {"scope": "patent", "name": "all_elements", "version": 1},
            "element_level": {"scope": "definition", "name": "name_only", "version": 1},
        },
        "dataset_counts": {
            "patent_controlled_queries": patent_ds["counts"]["controlled_queries"],
            "patent_end_to_end_ai_queries": patent_ds["counts"]["end_to_end_ai_queries"],
            "element_queries": element_ds["counts"]["total_queries"],
            "element_by_category": element_ds["counts"]["by_category"],
        },
        "artifact_hashes": {
            "patent_level/queries.json": _sha256_file(patent_queries_path),
            "element_level/queries.json": _sha256_file(element_queries_path),
            "research_report_reference_mapping.json": _sha256_file(report_mapping_path),
        },
        "ground_truth_distinction": {
            "unsur_extraction_gt": "data/evaluation/prepared/expert_references.json (NOT retrieval GT)",
            "patent_retrieval_gt": "evaluations/retrieval/phase_3_2/semantic_baseline_v1/patent_level/qrels.json",
            "element_retrieval_gt": "evaluations/retrieval/phase_3_2/semantic_baseline_v1/element_level/qrels.json",
            "future_tanim_generation_gt": "Out of scope for Phase 3.2",
        },
        "evaluation_settings": {
            "search_method": "Exact KNN (pgvector <=> cosine distance)",
            "retrieval_depth": 50,
            "pooling_depth_per_model": 20,
            "primary_ks": list(DEFAULT_EVAL_KS),
            "coverage_ks": list(DEFAULT_COVERAGE_KS),
            "primary_relevance_threshold": PRIMARY_RELEVANCE_THRESHOLD,
        },
    }
    _write_json(out / "dataset_manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# 4. Isolated Query Embedding Cache & Remote Pure Semantic Retrieval Runner
# ---------------------------------------------------------------------------

def compute_embedding_cache_key(
    *,
    model_key: str,
    model_id: str,
    quantization: str,
    dimensions: int,
    normalize: bool,
    scope: str,
    representation_name: str,
    instruction: str | None,
    serialized_query: str,
) -> str:
    """Compute a strictly isolated SHA-256 key for caching one query embedding."""
    payload = {
        "model_key": str(model_key),
        "model_id": str(model_id),
        "quantization": str(quantization),
        "dimensions": int(dimensions),
        "normalize": bool(normalize),
        "scope": str(scope),
        "representation_name": str(representation_name),
        "instruction": instruction or "",
        "serialized_query": str(serialized_query),
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class QueryEmbeddingCache:
    """Local JSON cache for query embeddings keyed by full model+config+text hash."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._data: dict[str, list[float]] = {}
        if self.path.is_file():
            loaded = _read_json(self.path)
            if isinstance(loaded, dict) and isinstance(loaded.get("vectors"), dict):
                self._data = {str(k): [float(x) for x in v] for k, v in loaded["vectors"].items()}

    def get(self, key: str) -> list[float] | None:
        return self._data.get(key)

    def set(self, key: str, vector: Sequence[float]) -> None:
        self._data[key] = [float(x) for x in vector]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(
            self.path,
            {
                "schema_version": BENCHMARK_SCHEMA_VERSION,
                "entry_count": len(self._data),
                "vectors": self._data,
            },
        )


def _embed_queries_with_cache(
    service: SemanticRetrievalService,
    cache: QueryEmbeddingCache,
    *,
    queries: Sequence[Mapping[str, Any]],
    model_key: str,
    scope: str,
    representation_name: str,
    instruction: str | None,
    batch_size: int,
) -> tuple[dict[str, list[float]], dict[str, dict[str, Any]]]:
    """Batch-embed missing queries remotely and return vectors + per-query latency info."""
    spec = get_model_spec(model_key)
    vectors_by_qid: dict[str, list[float]] = {}
    meta_by_qid: dict[str, dict[str, Any]] = {}
    missing: list[tuple[str, str, str]] = []  # (qid, cache_key, serialized_query)

    for q in queries:
        qid = str(q["query_id"])
        text = str(q["serialized_query"])
        ckey = compute_embedding_cache_key(
            model_key=model_key,
            model_id=spec.model_id,
            quantization=spec.quantization,
            dimensions=spec.dimensions,
            normalize=spec.normalize,
            scope=scope,
            representation_name=representation_name,
            instruction=instruction,
            serialized_query=text,
        )
        cached = cache.get(ckey)
        if cached is not None:
            vectors_by_qid[qid] = cached
            meta_by_qid[qid] = {
                "cache_hit": True,
                "remote_embedding_seconds": 0.0,
                "error": None,
                "is_timeout": False,
            }
        else:
            missing.append((qid, ckey, text))

    effective_bsz = max(1, batch_size)
    total_missing = len(missing)
    if total_missing == 0:
        print(f"  [{model_key} / {representation_name}] all {len(queries)} queries served from cache.", flush=True)
    else:
        print(
            f"  [{model_key} / {representation_name}] {len(queries) - total_missing} cached, "
            f"{total_missing} to embed (batch_size={effective_bsz}).",
            flush=True,
        )

    for batch_idx, start in enumerate(range(0, total_missing, effective_bsz), start=1):
        chunk = missing[start : start + effective_bsz]
        texts = [item[2] for item in chunk]
        t0 = time.perf_counter()
        try:
            batch_vecs = service.provider.embed_queries(
                texts,
                model_key,
                instruction=instruction,
                batch_size=len(texts),
            )
            elapsed = time.perf_counter() - t0
            per_item = elapsed / float(len(chunk))
            for (qid, ckey, _), vec in zip(chunk, batch_vecs):
                cache.set(ckey, vec)
                vectors_by_qid[qid] = vec
                meta_by_qid[qid] = {
                    "cache_hit": False,
                    "remote_embedding_seconds": round(per_item, 6),
                    "batch_size": len(chunk),
                    "batch_latency_seconds": round(elapsed, 6),
                    "error": None,
                    "is_timeout": False,
                }
            cache.save()
            done = min(start + effective_bsz, total_missing)
            print(
                f"    batch {batch_idx}: embedded {done}/{total_missing} "
                f"({elapsed:.2f}s batch, {per_item:.2f}s/query)",
                flush=True,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            is_to = isinstance(exc, EmbeddingTimeoutError)
            print(
                f"    batch {batch_idx} FAILED ({type(exc).__name__}: {exc}) after {elapsed:.2f}s",
                flush=True,
            )
            for qid, _, _ in chunk:
                meta_by_qid[qid] = {
                    "cache_hit": False,
                    "remote_embedding_seconds": None,
                    "batch_size": len(chunk),
                    "batch_latency_seconds": round(elapsed, 6),
                    "error": f"{type(exc).__name__}: {exc}",
                    "is_timeout": is_to,
                }

    return vectors_by_qid, meta_by_qid


def _ordered_retrieval_models() -> tuple[str, ...]:
    """Run fastest CPU models first so completed rankings persist early."""
    preferred = (
        "patentsberta-fp16",
        "embeddinggemma-2-hf-fp32",
        "qwen3-embedding-0.6b-hf-fp16",
    )
    return tuple(k for k in preferred if k in DEFAULT_PATENT_MODEL_KEYS) + tuple(
        k for k in DEFAULT_PATENT_MODEL_KEYS if k not in preferred
    )


def run_retrieval_experiments(
    *,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    authorized_remote: bool = False,
    top_k: int = 50,
    qwen_batch_size: int = 4,
    qwen_patent_batch_size: int = 2,
    qwen_element_batch_size: int = 4,
    other_batch_size: int = 16,
    gemma_patent_batch_size: int = 8,
    compatibility_sample_size: int = 3,
    env_file: Path | str | None = Path(".env"),
    service: SemanticRetrievalService | None = None,
) -> dict[str, Any]:
    """Execute pure semantic retrieval across all 3 active models with caching & checks."""
    if not authorized_remote:
        raise PermissionError(
            "Refusing to transmit patent queries to the remote embedding service without "
            "explicit authorization (--authorized-remote)."
        )

    out = Path(output_dir)
    patent_ds = _read_json(out / "patent_level" / "queries.json")
    element_ds = _read_json(out / "element_level" / "queries.json")

    svc = service if service is not None else SemanticRetrievalService(env_file=env_file)
    health = svc.provider.health_check()
    reg_compat = verify_remote_models_match_registry(health)
    print(
        f"Connected to {health.endpoint_url} | status={health.status} | "
        f"device={health.device} | models={list(health.loaded_models.keys())}",
        flush=True,
    )

    ordered_models = _ordered_retrieval_models()
    stored_compat: list[dict[str, Any]] = []
    for mk in ordered_models:
        print(f"Checking stored-vector compatibility for {mk}...", flush=True)
        stored_compat.append(
            svc.check_stored_vector_compatibility(
                model_key=mk,
                representation_name="all_elements",
                scope="patent",
                sample_size=compatibility_sample_size,
            )
        )
        stored_compat.append(
            svc.check_stored_vector_compatibility(
                model_key=mk,
                representation_name="name_only",
                scope="definition",
                sample_size=compatibility_sample_size,
            )
        )
        p_mean = stored_compat[-2]["mean_cosine_similarity"]
        e_mean = stored_compat[-1]["mean_cosine_similarity"]
        print(f"  {mk}: all_elements mean_cos={p_mean:.6f}, name_only mean_cos={e_mean:.6f}", flush=True)

    cache = QueryEmbeddingCache(out / ".cache" / "query_embeddings.json")
    all_patent_queries = list(patent_ds["controlled_queries"]) + list(patent_ds["end_to_end_ai_queries"])
    all_element_queries = list(element_ds["queries"])

    # Separate self-retrieval technical sanity check (first 3 in-corpus controlled queries)
    sanity_queries = [q for q in patent_ds["controlled_queries"] if q.get("source_patent_id") is not None][:3]
    self_retrieval_sanity: dict[str, list[dict[str, Any]]] = {}

    for mk in ordered_models:
        short = ACTIVE_MODEL_SHORT_NAMES[mk]
        if mk == "qwen3-embedding-0.6b-hf-fp16":
            p_bsz = qwen_patent_batch_size or qwen_batch_size
            e_bsz = qwen_element_batch_size or qwen_batch_size
        elif mk == "embeddinggemma-2-hf-fp32":
            p_bsz = gemma_patent_batch_size
            e_bsz = other_batch_size
        else:
            p_bsz = other_batch_size
            e_bsz = other_batch_size

        print(f"\n=== Running model: {mk} ({short}) ===", flush=True)
        # --- Patent-level retrieval ---
        p_instr = DEFAULT_QWEN_PATENT_QUERY_INSTRUCTION if mk == "qwen3-embedding-0.6b-hf-fp16" else None
        p_vecs, p_embed_meta = _embed_queries_with_cache(
            svc,
            cache,
            queries=all_patent_queries,
            model_key=mk,
            scope="patent",
            representation_name="all_elements",
            instruction=p_instr,
            batch_size=p_bsz,
        )
        patent_runs: list[dict[str, Any]] = []
        for q in all_patent_queries:
            qid = str(q["query_id"])
            em = p_embed_meta[qid]
            if qid not in p_vecs:
                patent_runs.append(
                    {
                        "query_id": qid,
                        "query_type": q["query_type"],
                        "exclude_patent_ids": q["exclude_patent_ids"],
                        "results": [],
                        **em,
                        "db_retrieval_seconds": None,
                        "end_to_end_seconds": None,
                    }
                )
                continue
            hits, db_lat = svc.search_patents_with_vector(
                p_vecs[qid],
                model_key=mk,
                representation_name="all_elements",
                top_k=top_k,
                exclude_patent_ids=q["exclude_patent_ids"] or None,
            )
            e_lat = float(em["remote_embedding_seconds"] or 0.0)
            patent_runs.append(
                {
                    "query_id": qid,
                    "query_type": q["query_type"],
                    "source_patent_id": q.get("source_patent_id"),
                    "source_patent_code": q.get("source_patent_code"),
                    "exclude_patent_ids": q["exclude_patent_ids"],
                    "cache_hit": em["cache_hit"],
                    "remote_embedding_seconds": em["remote_embedding_seconds"],
                    "db_retrieval_seconds": round(db_lat, 6),
                    "end_to_end_seconds": round(e_lat + db_lat, 6),
                    "error": em["error"],
                    "is_timeout": em["is_timeout"],
                    "results": [
                        {
                            "rank": h.rank,
                            "candidate_id": f"PAT_{h.patent_id}",
                            "patent_id": h.patent_id,
                            "patent_code": h.patent_code,
                            "file_name": h.file_name,
                            "title": h.title,
                            "all_elements": list(h.all_elements),
                            "cosine_distance": round(h.cosine_distance, 6),
                            "cosine_similarity": round(h.cosine_similarity, 6),
                        }
                        for h in hits
                    ],
                }
            )
        p_lat_sum = summarize_latencies(patent_runs)
        _write_json(
            out / "patent_level" / "rankings" / f"{short}.json",
            {
                "model_key": mk,
                "short_name": short,
                "scope": "patent",
                "representation": "all_elements",
                "search_method": "Exact KNN (pgvector <=> cosine distance)",
                "top_k": top_k,
                "generated_at": _utc_now_iso(),
                "latency_summary": p_lat_sum,
                "queries": patent_runs,
            },
        )
        print(
            f"  Saved patent rankings for {short}: "
            f"errors={p_lat_sum['error_count']}/{p_lat_sum['total_requests']}, "
            f"median_e2e={p_lat_sum['end_to_end_seconds']['median']}",
            flush=True,
        )

        # Separate self-retrieval sanity check (no exclusion; NOT part of benchmark metrics)
        sanity_results = []
        for sq in sanity_queries:
            sqid = str(sq["query_id"])
            if sqid not in p_vecs:
                continue
            hits, db_lat = svc.search_patents_with_vector(
                p_vecs[sqid],
                model_key=mk,
                representation_name="all_elements",
                top_k=5,
            )
            rank1 = hits[0] if hits else None
            sanity_results.append(
                {
                    "query_id": sqid,
                    "source_patent_id": sq["source_patent_id"],
                    "source_patent_code": sq["source_patent_code"],
                    "rank1_patent_id": rank1.patent_id if rank1 else None,
                    "rank1_patent_code": rank1.patent_code if rank1 else None,
                    "self_hit_rank1": bool(rank1 and rank1.patent_id == sq["source_patent_id"]),
                    "rank1_cosine_similarity": round(rank1.cosine_similarity, 6) if rank1 else None,
                    "db_retrieval_seconds": round(db_lat, 6),
                }
            )
        self_retrieval_sanity[short] = sanity_results

        # --- Element-level retrieval ---
        e_instr = DEFAULT_QWEN_QUERY_INSTRUCTION if mk == "qwen3-embedding-0.6b-hf-fp16" else None
        e_vecs, e_embed_meta = _embed_queries_with_cache(
            svc,
            cache,
            queries=all_element_queries,
            model_key=mk,
            scope="definition",
            representation_name="name_only",
            instruction=e_instr,
            batch_size=e_bsz,
        )
        element_runs: list[dict[str, Any]] = []
        for q in all_element_queries:
            qid = str(q["query_id"])
            em = e_embed_meta[qid]
            if qid not in e_vecs:
                element_runs.append(
                    {
                        "query_id": qid,
                        "query_category": q["query_category"],
                        "exclude_patent_ids": q["exclude_patent_ids"],
                        "exclude_element_ids": q["exclude_element_ids"],
                        "results": [],
                        **em,
                        "db_retrieval_seconds": None,
                        "end_to_end_seconds": None,
                    }
                )
                continue
            hits, db_lat = svc.search_elements_with_vector(
                e_vecs[qid],
                model_key=mk,
                representation_name="name_only",
                top_k=top_k,
                exclude_patent_ids=q["exclude_patent_ids"] or None,
                exclude_element_ids=q["exclude_element_ids"] or None,
                deduplicate_by_element=True,
            )
            e_lat = float(em["remote_embedding_seconds"] or 0.0)
            element_runs.append(
                {
                    "query_id": qid,
                    "query_category": q["query_category"],
                    "source_element_id": q.get("source_element_id"),
                    "source_patent_id": q.get("source_patent_id"),
                    "exclude_patent_ids": q["exclude_patent_ids"],
                    "exclude_element_ids": q["exclude_element_ids"],
                    "cache_hit": em["cache_hit"],
                    "remote_embedding_seconds": em["remote_embedding_seconds"],
                    "db_retrieval_seconds": round(db_lat, 6),
                    "end_to_end_seconds": round(e_lat + db_lat, 6),
                    "error": em["error"],
                    "is_timeout": em["is_timeout"],
                    "results": [
                        {
                            "rank": h.rank,
                            "candidate_id": f"ELEM_{h.element_id}",
                            "element_id": h.element_id,
                            "element_name": h.element_name,
                            "reference_number": h.reference_number,
                            "patent_id": h.patent_id,
                            "patent_code": h.patent_code,
                            "title": h.title,
                            "definition_count": len(h.definitions),
                            "definition_preview": (h.definitions[0]["definition"][:240] if h.definitions else ""),
                            "cosine_distance": round(h.cosine_distance, 6),
                            "cosine_similarity": round(h.cosine_similarity, 6),
                        }
                        for h in hits
                    ],
                }
            )
        e_lat_sum = summarize_latencies(element_runs)
        _write_json(
            out / "element_level" / "rankings" / f"{short}.json",
            {
                "model_key": mk,
                "short_name": short,
                "scope": "definition",
                "representation": "name_only",
                "deduplicate_by_element": True,
                "search_method": "Exact KNN (pgvector <=> cosine distance)",
                "top_k": top_k,
                "generated_at": _utc_now_iso(),
                "latency_summary": e_lat_sum,
                "queries": element_runs,
            },
        )
        print(
            f"  Saved element rankings for {short}: "
            f"errors={e_lat_sum['error_count']}/{e_lat_sum['total_requests']}, "
            f"median_e2e={e_lat_sum['end_to_end_seconds']['median']}",
            flush=True,
        )

    run_metadata = {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "executed_at": _utc_now_iso(),
        "remote_service": {
            "status": health.status,
            "endpoint_url": health.endpoint_url,
            "device": health.device,
            "gpu": health.gpu,
            "loaded_models": list(health.loaded_models.keys()),
            "failed_models": health.failed_models,
            "health_latency_seconds": round(health.latency_seconds, 4),
        },
        "registry_compatibility": reg_compat,
        "stored_vector_compatibility": stored_compat,
        "top_k": top_k,
        "batch_sizes": {
            "qwen3-embedding-0.6b-hf-fp16": {"patent": qwen_patent_batch_size, "element": qwen_element_batch_size},
            "embeddinggemma-2-hf-fp32": {"patent": gemma_patent_batch_size, "element": other_batch_size},
            "patentsberta-fp16": {"patent": other_batch_size, "element": other_batch_size},
        },
        "self_retrieval_sanity_check_separate_from_metrics": self_retrieval_sanity,
    }
    _write_json(out / "run_metadata.json", run_metadata)
    return run_metadata


# ---------------------------------------------------------------------------
# 5. Candidate pooling, contextual provisional qrels & blinded human review CSV
# ---------------------------------------------------------------------------

_GENERIC_TERMS: frozenset[str] = frozenset(
    {
        "gövde", "bağlayıcı", "bağlantı elemanı", "destek elemanı", "açıklık",
        "yuva", "çıkıntı", "parça", "eleman", "kısım", "birinci konum",
        "ikinci konum", "açık konum", "kapalı konum", "delik", "zemin",
        "kontrol ünitesi", "kapak", "kol", "yüzey", "bölge", "uç",
    }
)

_TECHNICAL_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"bağlayıcı", "bağlantı elemanı", "bağlantı parçası", "konektör", "konnektör", "bağlayıcı parça", "civata", "cıvata", "somun", "perçin"}),
    frozenset({"sabitleyici", "sabitleme aparatı", "kelepçe", "mekanik kelepçe", "tutucu", "klips", "kıskaç"}),
    frozenset({"algılayıcı", "sensör", "sensor", "konum algılama birimi", "ölçüm birimi", "sensör ünitesi"}),
    frozenset({"eyleyici", "aktüatör", "aktuator", "servo", "motor"}),
    frozenset({"sönümleyici", "amortisör", "titreşim emici", "damper"}),
    frozenset({"şaft", "saft", "mil", "eksen", "hareket aktarım mili"}),
    frozenset({"pim", "pin", "kilit pimi", "bağlantı pimi"}),
    frozenset({"mahfaza", "muhafaza", "ana mahfaza", "kutu", "kılıf", "koruyucu kaplama gövdesi"}),
    frozenset({"plaka", "levha", "panel", "sac"}),
    frozenset({"conta", "sızdırmazlık elemanı", "sızdırmazlık", "keçe", "o-ring"}),
    frozenset({"valf", "vana", "akış kesme elemanı", "tahliye valfi", "çek valf"}),
    frozenset({"hazne", "depo", "tank", "karter", "sıvı depolama bölmesi"}),
    frozenset({"ısıtıcı", "ısı üretme birimi", "rezistans", "ısı eşanjörü"}),
    frozenset({"tetikleyici", "kilit açma mekanizması", "mandal", "kilit", "kilitleme elemanı", "kilit mekanizması"}),
    frozenset({"aktarım elemanı", "kuvvet iletim elemanı", "aktarım çubuğu", "aktarım mekanizması", "dişli", "pinyon dişli", "dişli takımı", "dişli çark", "dönel eleman"}),
    frozenset({"flanş", "flans", "flanşlı burç", "burç"}),
    frozenset({"yatak", "yatak elemanı", "rulman", "bilyalı rulman"}),
    frozenset({"iletim hattı", "boru", "hortum", "hat", "kanal"}),
    frozenset({"braket", "bağlantı braketi", "bağlantı yapısı", "destek çubuğu", "destek parçası", "mesnet"}),
    frozenset({"kontrolcü", "kontrol ünitesi", "kontrol un.", "işlemci", "bilgisayar"}),
    frozenset({"ayar aparatı", "ayar bölgesi", "ayarlama mekanizması", "ayar açıklığı", "birinci ayar bölgesi", "ikinci ayar bölgesi"}),
    frozenset({"ara parça", "ara eleman", "adaptör", "spacer", "flanşlı burç"}),
    frozenset({"ray", "ray mekanizması", "kılavuz", "kızak", "oluk"}),
    frozenset({"katadioptrik", "optik", "ayna", "lens", "mercek", "prizma", "ışın ayırıcı", "objektif", "görüntü"}),
    frozenset({"mühimmat", "bomba", "pabuç", "pabuç çubuğu", "sway", "taşıyıcı", "fırlatıcı"}),
    frozenset({"akışkan", "yağ", "tahliye", "pompa", "soğutma", "hidrolik"}),
    frozenset({"kompozit", "kalıp", "serim", "kürleme", "elyaf", "reçine"}),
    frozenset({"yay", "esnek eleman", "gerdirici"}),
)

_DIACRITIC_FOLD = str.maketrans("çğıİöşüÇĞÖŞÜ", "cgiiösuCGOSU".replace("ö", "o").replace("Ö", "O"))
_SPELLING_EQUIVALENTS: dict[str, str] = {
    "pin": "pim",
    "civata": "cıvata",
    "sensor": "sensör",
    "aktuator": "aktüatör",
    "flans": "flanş",
    "saft": "şaft",
    "muhafaza": "mahfaza",
    "konnektör": "konektör",
    "konnektor": "konektör",
    "konektor": "konektör",
    "kontrol un.": "kontrol ünitesi",
    "kontrol un": "kontrol ünitesi",
}


def _fold_ascii_tr(text: str) -> str:
    norm = normalize_turkish(text)
    if norm in _SPELLING_EQUIVALENTS:
        norm = _SPELLING_EQUIVALENTS[norm]
    return norm.translate(_DIACRITIC_FOLD).replace("ı", "i")


def _stem_tr_token(token: str) -> str:
    folded = _fold_ascii_tr(token).strip(".,;:()[]{}-/")
    for suffix in ("lar", "ler", "lari", "leri", "sin", "si", "su", "yi", "yu", "ya", "ye", "da", "de", "dan", "den", "li", "lu", "ci", "cu", "ma", "me", "lik", "luk", "i", "u"):
        if len(folded) >= 6 and folded.endswith(suffix):
            return folded[: -len(suffix)]
    return folded


def _synonym_group_ids(term: str) -> set[int]:
    norm = normalize_turkish(term)
    norm_eq = _SPELLING_EQUIVALENTS.get(norm, norm)
    folded = _fold_ascii_tr(norm_eq)
    gids: set[int] = set()
    for idx, grp in enumerate(_TECHNICAL_SYNONYM_GROUPS):
        for member in grp:
            m_norm = normalize_turkish(member)
            m_fold = _fold_ascii_tr(m_norm)
            if norm == m_norm or norm_eq == m_norm or folded == m_fold:
                gids.add(idx)
                break
            if len(m_norm) >= 5 and (m_norm in norm or norm in m_norm):
                gids.add(idx)
                break
    return gids


def _patent_concept_tokens(text: str) -> set[str]:
    return {
        _stem_tr_token(tok)
        for tok in re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9]+", text)
        if len(tok) >= 4 and normalize_turkish(tok) not in {"bir", "icin", "olan", "ile", "veya", "gibi", "daha", "uzerine", "icinde", "olarak", "arasinda", "birinci", "ikinci", "ucuncu", "dorduncu"}
    }


def _propose_patent_relevance(
    query: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    is_verified_report_ref: bool = False,
) -> tuple[int, str, str, str, dict[str, Any]]:
    """Generate a provisional, non-human-confirmed patent grade from technical context only.

    NEVER uses embedding similarity scores. Combines non-generic Unsur overlap,
    Turkish technical synonym-cluster correspondence, domain coherence, and
    definition/title context (when available locally).
    """
    if is_verified_report_ref:
        return (
            2,
            "research_report",
            "Verified in-corpus patent cited in Araştırma Raporu; pending expert relevance review.",
            "medium",
            {"shared_elements": [], "shared_synonym_clusters": 0, "domain_match": None, "definition_context_used": False},
        )

    q_norm_all = [normalize_turkish(str(t)) for t in query.get("normalized_unsur_list", [])]
    c_norm_all = [normalize_turkish(str(t)) for t in candidate.get("all_elements", [])]
    q_terms = {t for t in q_norm_all if t and t not in _GENERIC_TERMS}
    c_terms = {t for t in c_norm_all if t and t not in _GENERIC_TERMS}

    exact_overlap = sorted(q_terms & c_terms)
    generic_overlap = sorted({t for t in q_norm_all if t in _GENERIC_TERMS} & {t for t in c_norm_all if t in _GENERIC_TERMS})

    # Synonym-cluster overlap on non-generic elements
    q_clusters: dict[int, set[str]] = {}
    for t in q_terms:
        for gid in _synonym_group_ids(t):
            q_clusters.setdefault(gid, set()).add(t)
    c_clusters: dict[int, set[str]] = {}
    for t in c_terms:
        for gid in _synonym_group_ids(t):
            c_clusters.setdefault(gid, set()).add(t)
    shared_cluster_ids = sorted(set(q_clusters) & set(c_clusters))
    syn_pairs = [
        f"{sorted(q_clusters[g])[0]}~{sorted(c_clusters[g])[0]}"
        for g in shared_cluster_ids
        if not (q_clusters[g] & c_clusters[g])
    ]

    q_domain = str(query.get("technical_domain") or "")
    c_domain = _classify_technical_domain(candidate.get("title"), candidate.get("all_elements") or [])
    same_domain = q_domain == c_domain and q_domain != "other_aerospace_systems"

    # Optional definition + title contextual coherence (strictly local DB text)
    q_ctx_blob = " ".join(q_terms)
    c_def_blob = str(candidate.get("definition_context") or "")
    c_title_blob = str(candidate.get("title") or "")
    q_stems = _patent_concept_tokens(q_ctx_blob)
    c_stems = _patent_concept_tokens(c_title_blob + " " + c_def_blob)
    def_stem_overlap = sorted(q_stems & c_stems) if c_def_blob else []

    union_sz = len(q_terms | c_terms)
    jaccard = len(exact_overlap) / float(union_sz) if union_sz else 0.0
    effective_component_matches = len(exact_overlap) + len(syn_pairs)
    has_only_generic = effective_component_matches == 0 and len(generic_overlap) > 0

    meta = {
        "shared_elements": exact_overlap[:10],
        "shared_generic_only": has_only_generic,
        "shared_synonym_pairs": syn_pairs[:6],
        "shared_synonym_clusters": len(shared_cluster_ids),
        "domain_match": same_domain,
        "candidate_domain": c_domain,
        "non_generic_jaccard": round(jaccard, 4),
        "definition_context_used": bool(c_def_blob),
        "shared_context_stems": len(def_stem_overlap),
    }

    if has_only_generic:
        return (
            1 if same_domain else 0,
            "ai_assisted_contextual_assessment",
            (
                f"Shares only generic terms ({', '.join(generic_overlap[:4])}); "
                f"no non-generic component correspondence. Domain={c_domain} (same={same_domain})."
            ),
            "medium" if not same_domain else "low",
            meta,
        )

    if same_domain and (
        len(exact_overlap) >= 4
        or jaccard >= 0.25
        or (effective_component_matches >= 4 and len(def_stem_overlap) >= 4)
    ):
        return (
            3,
            "ai_assisted_contextual_assessment",
            (
                f"Strongly comparable system in domain {c_domain}: {len(exact_overlap)} exact non-generic "
                f"elements ({', '.join(exact_overlap[:4]) or 'none'}), {len(syn_pairs)} synonym pairs "
                f"({', '.join(syn_pairs[:3]) or 'none'}), Jaccard={jaccard:.2f}, context_stems={len(def_stem_overlap)}."
            ),
            "medium",
            meta,
        )

    if (
        (same_domain and (effective_component_matches >= 2 or (effective_component_matches >= 1 and len(def_stem_overlap) >= 5)))
        or len(exact_overlap) >= 3
        or (effective_component_matches >= 3 and len(def_stem_overlap) >= 3)
        or jaccard >= 0.15
    ):
        return (
            2,
            "ai_assisted_contextual_assessment",
            (
                f"Relevant component relationships (domain={c_domain}, same={same_domain}): "
                f"{len(exact_overlap)} exact ({', '.join(exact_overlap[:4]) or 'none'}), "
                f"{len(syn_pairs)} synonym ({', '.join(syn_pairs[:3]) or 'none'}), "
                f"Jaccard={jaccard:.2f}, context_stems={len(def_stem_overlap)}."
            ),
            "low",
            meta,
        )

    if same_domain or effective_component_matches >= 1 or len(def_stem_overlap) >= 4:
        return (
            1,
            "ai_assisted_contextual_assessment",
            (
                f"Partially related (domain={c_domain}, same={same_domain}); "
                f"exact={len(exact_overlap)}, synonym={len(syn_pairs)}, context_stems={len(def_stem_overlap)}."
            ),
            "low",
            meta,
        )

    return (
        0,
        "ai_assisted_contextual_assessment",
        f"Different technical domain ({c_domain} vs {q_domain}) with no meaningful non-generic component or context correspondence.",
        "medium",
        meta,
    )


def _propose_element_relevance(
    query: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> tuple[int, str, str, str, dict[str, Any]]:
    """Generate a provisional, non-human-confirmed element grade from term & context metadata."""
    q_raw = str(query.get("query_text") or "")
    q_norm = normalize_turkish(q_raw)
    q_fold = _fold_ascii_tr(q_raw)
    anchor_norm = normalize_turkish(str(query.get("anchor_element_name_norm") or ""))
    anchor_fold = _fold_ascii_tr(anchor_norm) if anchor_norm else ""
    c_raw = str(candidate.get("element_name") or "")
    c_norm = normalize_turkish(c_raw)
    c_fold = _fold_ascii_tr(c_raw)
    is_ambig = bool(query.get("contextually_ambiguous", False))

    # Contextual compatibility using anchor technical_context vs candidate patent title + definition
    q_ctx = str(query.get("technical_context") or "")
    c_ctx = f"{candidate.get('title') or ''} {candidate.get('definition_preview') or ''}"
    q_ctx_stems = _patent_concept_tokens(q_ctx)
    c_ctx_stems = _patent_concept_tokens(c_ctx)
    ctx_overlap = sorted(q_ctx_stems & c_ctx_stems) if (q_ctx and c_ctx.strip()) else []
    q_dom = _classify_technical_domain(q_ctx, [q_raw, anchor_norm] if anchor_norm else [q_raw])
    c_dom = _classify_technical_domain(candidate.get("title"), [c_raw, str(candidate.get("definition_preview") or "")])
    dom_compat = (q_dom == c_dom and q_dom != "other_aerospace_systems") or len(ctx_overlap) >= 2

    q_gids = _synonym_group_ids(q_raw) | (_synonym_group_ids(anchor_norm) if anchor_norm else set())
    c_gids = _synonym_group_ids(c_raw)
    syn_match = bool(q_gids & c_gids)

    exact_name = bool(q_norm and (c_norm == q_norm or c_fold == q_fold))
    anchor_match = bool(anchor_norm and (c_norm == anchor_norm or c_fold == anchor_fold))

    q_tokens = {_stem_tr_token(t) for t in q_norm.split() if len(t) >= 2}
    c_tokens = {_stem_tr_token(t) for t in c_norm.split() if len(t) >= 2}
    a_tokens = {_stem_tr_token(t) for t in anchor_norm.split() if len(t) >= 2} if anchor_norm else set()

    if exact_name or anchor_match:
        match_kind = "exact_name" if exact_name else "anchor_or_synonym_target"
        if is_ambig:
            if dom_compat:
                grade = 3
                just = (
                    f"Ambiguous term '{q_raw}' matches '{c_raw}' ({match_kind}) WITH compatible "
                    f"technical context (domain={c_dom}, shared_ctx_stems={len(ctx_overlap)})."
                )
                compat_label = "compatible"
            elif len(ctx_overlap) >= 1:
                grade = 2
                just = (
                    f"Ambiguous term '{q_raw}' matches '{c_raw}' ({match_kind}) with partial context "
                    f"alignment (domain={c_dom} vs {q_dom}, shared_ctx_stems={len(ctx_overlap)}); review interchangeability."
                )
                compat_label = "partial"
            else:
                grade = 1
                just = (
                    f"Ambiguous term '{q_raw}' shares identical surface name with '{c_raw}' but in a "
                    f"different/incompatible technical context (domain={c_dom} vs {q_dom}); NOT assumed equivalent."
                )
                compat_label = "divergent"
            conf = "low"
        else:
            grade = 3
            just = (
                f"Equivalent/exact technical element '{c_raw}' ({match_kind}; spelling-normalized match; "
                f"context domain={c_dom}, shared_ctx_stems={len(ctx_overlap)})."
            )
            compat_label = "compatible" if dom_compat else "unverified_cross_domain"
            conf = "medium" if exact_name else "low"

        flags = {
            "semantic_identity": exact_name and (not is_ambig or dom_compat),
            "functional_correspondence": True if grade >= 2 else False,
            "structural_correspondence": True if grade >= 2 else False,
            "contextual_compatibility": compat_label,
            "definition_usefulness": "high" if grade == 3 else ("medium" if grade == 2 else "low"),
        }
        return grade, "ai_assisted_contextual_assessment", just, conf, flags

    if syn_match:
        grade = 3 if (not is_ambig and dom_compat) else 2
        just = (
            f"Technical synonym/equivalent cluster match between '{q_raw}' and '{c_raw}' "
            f"(domain={c_dom}, context_compatible={dom_compat}, shared_ctx_stems={len(ctx_overlap)})."
        )
        flags = {
            "semantic_identity": False,
            "functional_correspondence": True,
            "structural_correspondence": True if grade == 3 else False,
            "contextual_compatibility": "compatible" if dom_compat else "partial",
            "definition_usefulness": "high" if grade == 3 else "medium",
        }
        return grade, "ai_assisted_contextual_assessment", just, "low", flags

    if (q_tokens and q_tokens <= c_tokens) or (a_tokens and a_tokens <= c_tokens):
        grade = 2 if (not is_ambig or dom_compat) else 1
        just = (
            f"Compound/specialized variant '{c_raw}' contains target element stem(s) "
            f"(domain={c_dom}, context_compatible={dom_compat})."
        )
        flags = {
            "semantic_identity": False,
            "functional_correspondence": grade >= 2,
            "structural_correspondence": grade >= 2,
            "contextual_compatibility": "compatible" if dom_compat else "partial",
            "definition_usefulness": "medium" if grade >= 2 else "low",
        }
        return grade, "ai_assisted_contextual_assessment", just, "low", flags

    shared_tokens = sorted((q_tokens | a_tokens) & c_tokens)
    if shared_tokens:
        just = f"Partial lexical stem overlap ({', '.join(shared_tokens)}) between '{q_raw}' and '{c_raw}' (domain={c_dom})."
        flags = {
            "semantic_identity": False,
            "functional_correspondence": False,
            "structural_correspondence": False,
            "contextual_compatibility": "partial" if dom_compat else "divergent",
            "definition_usefulness": "low",
        }
        return 1, "ai_assisted_contextual_assessment", just, "low", flags

    if dom_compat and len(ctx_overlap) >= 4:
        just = f"No name overlap, but candidate definition/title shares {len(ctx_overlap)} context stems with anchor."
        flags = {
            "semantic_identity": False,
            "functional_correspondence": False,
            "structural_correspondence": False,
            "contextual_compatibility": "partial",
            "definition_usefulness": "low",
        }
        return 1, "ai_assisted_contextual_assessment", just, "low", flags

    flags = {
        "semantic_identity": False,
        "functional_correspondence": False,
        "structural_correspondence": False,
        "contextual_compatibility": "divergent",
        "definition_usefulness": "none",
    }
    return 0, "ai_assisted_contextual_assessment", f"Unrelated element '{c_raw}' relative to '{q_raw}' (no semantic/synonym/context alignment).", "medium", flags


def build_candidate_pools_from_rankings(
    *,
    patent_queries: Sequence[Mapping[str, Any]],
    element_queries: Sequence[Mapping[str, Any]],
    patent_rankings_by_model: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    element_rankings_by_model: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    report_refs_by_source_code: Mapping[str, Sequence[int]] | None = None,
    corpus_patent_lookup: Mapping[int, Mapping[str, Any]] | None = None,
    corpus_element_lookup: Mapping[int, Mapping[str, Any]] | None = None,
    pool_depth: int = 20,
    control_count: int = 2,
    seed: int = BENCHMARK_SEED,
) -> dict[str, Any]:
    """Construct blinded, deduplicated, shuffled candidate pools and provisional qrels."""
    def _pool_task(
        queries: Sequence[Mapping[str, Any]],
        rankings_by_model: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
        *,
        is_patent: bool,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, str]]]:
        rng = random.Random(seed + (1 if is_patent else 2))
        pooled_queries: list[dict[str, Any]] = []
        qrels: list[dict[str, Any]] = []
        csv_rows: list[dict[str, str]] = []

        all_corpus_keys = (
            sorted(corpus_patent_lookup.keys()) if (is_patent and corpus_patent_lookup)
            else sorted(corpus_element_lookup.keys()) if (not is_patent and corpus_element_lookup)
            else []
        )

        for q in queries:
            qid = str(q["query_id"])
            excl_pids = set(int(x) for x in (q.get("exclude_patent_ids") or ()))
            excl_eids = set(int(x) for x in (q.get("exclude_element_ids") or ()))
            cand_map: dict[str, dict[str, Any]] = {}
            verified_report_cids: set[str] = set()

            for model_name, q_map in sorted(rankings_by_model.items()):
                for item in list(q_map.get(qid, ()))[:pool_depth]:
                    cid = str(item["candidate_id"])
                    if cid not in cand_map:
                        cand_map[cid] = dict(item)
                        cand_map[cid]["_pool_origin"] = "model_top20"

            if is_patent and report_refs_by_source_code:
                scode = str(q.get("source_patent_code") or "").upper()
                for ref_pid in report_refs_by_source_code.get(scode, ()):
                    if int(ref_pid) in excl_pids:
                        continue
                    cid = f"PAT_{int(ref_pid)}"
                    verified_report_cids.add(cid)
                    if cid not in cand_map and corpus_patent_lookup and int(ref_pid) in corpus_patent_lookup:
                        row = dict(corpus_patent_lookup[int(ref_pid)])
                        row["candidate_id"] = cid
                        row["_pool_origin"] = "verified_research_report"
                        cand_map[cid] = row

            # Deterministic out-of-pool control candidates
            if all_corpus_keys and control_count > 0:
                pool_ids = set(cand_map.keys())
                available_controls = []
                for key in all_corpus_keys:
                    cid = f"PAT_{key}" if is_patent else f"ELEM_{key}"
                    if cid in pool_ids:
                        continue
                    if is_patent and key in excl_pids:
                        continue
                    if not is_patent:
                        if key in excl_eids:
                            continue
                        row = corpus_element_lookup[key]  # type: ignore[index]
                        if int(row.get("patent_id", -1)) in excl_pids:
                            continue
                    available_controls.append(key)
                if available_controls:
                    chosen_controls = rng.sample(
                        available_controls, k=min(control_count, len(available_controls))
                    )
                    for ckey in chosen_controls:
                        cid = f"PAT_{ckey}" if is_patent else f"ELEM_{ckey}"
                        base = dict((corpus_patent_lookup if is_patent else corpus_element_lookup)[ckey])  # type: ignore[index]
                        base["candidate_id"] = cid
                        base["_pool_origin"] = "out_of_pool_control"
                        cand_map[cid] = base

            blinded_items = []
            for cid, item in cand_map.items():
                # Strip model identity, similarity scores, and ranks for unbiased judging
                if is_patent:
                    cname = f"{item.get('patent_code', '')} — {item.get('title') or 'untitled'}"
                    ccontext = ", ".join(item.get("all_elements") or ())
                    def_ctx = str(item.get("definition_context") or "").strip()
                    if def_ctx:
                        ccontext = f"{ccontext} | Def context: {def_ctx[:280]}"
                    grade, jsource, just, conf, rel_meta = _propose_patent_relevance(
                        q, item, is_verified_report_ref=(cid in verified_report_cids)
                    )
                else:
                    cname = str(item.get("element_name") or "")
                    ccontext = (
                        f"Patent {item.get('patent_code', '')} ({item.get('title') or 'untitled'}) | "
                        f"Definition: {item.get('definition_preview') or 'n/a'}"
                    )
                    grade, jsource, just, conf, rel_meta = _propose_element_relevance(q, item)

                blinded_items.append(
                    {
                        "candidate_id": cid,
                        "candidate_name": cname,
                        "candidate_technical_context": ccontext,
                        "pool_origin": item.get("_pool_origin", "model_top20"),
                        "proposed_relevance_grade": grade,
                        "evidence_source": jsource,
                        "relevance_justification": just,
                        "confidence": conf,
                        "relationship_assessment": rel_meta,
                    }
                )

            rng.shuffle(blinded_items)
            pooled_queries.append(
                {
                    "query_id": qid,
                    "query_text": str(q.get("serialized_query") if is_patent else q.get("query_text")),
                    "candidate_count": len(blinded_items),
                    "candidates": blinded_items,
                }
            )
            for bi in blinded_items:
                rec = validate_qrel_record(
                    {
                        "query_id": qid,
                        "candidate_id": bi["candidate_id"],
                        "relevance_grade": bi["proposed_relevance_grade"],
                        "judgment_source": bi["evidence_source"],
                        "evidence": bi["pool_origin"],
                        "justification": bi["relevance_justification"],
                        "confidence": bi["confidence"],
                        "relationship_assessment": bi["relationship_assessment"],
                        "human_review_status": "pending",
                    }
                )
                qrels.append(rec)
                csv_rows.append(
                    {
                        "query_id": qid,
                        "query_text": str(q.get("serialized_query") if is_patent else q.get("query_text")),
                        "candidate_id": bi["candidate_id"],
                        "candidate_name": bi["candidate_name"],
                        "candidate_technical_context": bi["candidate_technical_context"],
                        "proposed_relevance_grade": str(bi["proposed_relevance_grade"]),
                        "evidence_source": bi["evidence_source"],
                        "relevance_justification": bi["relevance_justification"],
                        "confidence": bi["confidence"],
                        "human_review_status": "pending",
                        "human_relevance_grade": "",
                        "human_notes": "",
                    }
                )

        pool_doc = {
            "schema_version": BENCHMARK_SCHEMA_VERSION,
            "generated_at": _utc_now_iso(),
            "seed": seed,
            "pool_depth_per_model": pool_depth,
            "control_candidates_per_query": control_count,
            "blinded_policy": "Model identities, raw cosine scores, and original ranks are stripped.",
            "query_count": len(pooled_queries),
            "queries": pooled_queries,
        }
        return pool_doc, qrels, csv_rows

    p_pool, p_qrels, p_csv = _pool_task(patent_queries, patent_rankings_by_model, is_patent=True)
    e_pool, e_qrels, e_csv = _pool_task(element_queries, element_rankings_by_model, is_patent=False)
    return {
        "patent": {"pool": p_pool, "qrels": p_qrels, "csv_rows": p_csv},
        "element": {"pool": e_pool, "qrels": e_qrels, "csv_rows": e_csv},
    }


def export_human_review_csv(path: Path | str, rows: Sequence[Mapping[str, str]]) -> None:
    """Write Excel-compatible UTF-8-SIG CSV for expert relevance adjudication."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(HUMAN_REVIEW_CSV_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in HUMAN_REVIEW_CSV_COLUMNS})


def import_human_review_csv(
    csv_path: Path | str,
    qrels_path: Path | str,
) -> dict[str, Any]:
    """Import completed expert annotations from CSV into ``qrels.json`` strictly."""
    qrels_file = Path(qrels_path)
    existing_doc = _read_json(qrels_file)
    records = list(existing_doc.get("judgments") or [])
    by_pair = {(str(r["query_id"]), str(r["candidate_id"])): r for r in records}

    updated = 0
    confirmed = 0
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            qid = str(row.get("query_id") or "").strip()
            cid = str(row.get("candidate_id") or "").strip()
            raw_grade = str(row.get("human_relevance_grade") or "").strip()
            status = str(row.get("human_review_status") or "").strip().lower() or "pending"
            notes = str(row.get("human_notes") or "").strip()
            if not qid or not cid:
                continue
            if raw_grade == "" and status != "confirmed":
                continue
            grade = int(raw_grade) if raw_grade != "" else None
            if grade is not None and grade not in (0, 1, 2, 3):
                raise ValueError(
                    f"Invalid human_relevance_grade={raw_grade!r} for ({qid}, {cid}); expected 0..3."
                )
            if status == "confirmed" and grade is None:
                raise ValueError(
                    f"Confirmed row ({qid}, {cid}) in {csv_path} is missing human_relevance_grade."
                )

            target = by_pair.get((qid, cid))
            new_rec = {
                "query_id": qid,
                "candidate_id": cid,
                "relevance_grade": grade,
                "judgment_source": "human_review" if status == "confirmed" else (target or {}).get("judgment_source", "provisional_lexical_context_proposal"),
                "evidence": (target or {}).get("evidence", "human_review_csv_import"),
                "justification": notes or (target or {}).get("justification", ""),
                "confidence": "high" if status == "confirmed" else (target or {}).get("confidence", "low"),
                "human_review_status": status,
                "human_notes": notes,
            }
            validated = validate_qrel_record(new_rec)
            by_pair[(qid, cid)] = validated
            updated += 1
            if status == "confirmed":
                confirmed += 1

    existing_doc["updated_at"] = _utc_now_iso()
    existing_doc["judgments"] = sorted(
        by_pair.values(), key=lambda r: (str(r["query_id"]), str(r["candidate_id"]))
    )
    existing_doc["summary"] = {
        "total_records": len(existing_doc["judgments"]),
        "confirmed_count": sum(1 for r in existing_doc["judgments"] if r["human_review_status"] == "confirmed"),
        "pending_count": sum(1 for r in existing_doc["judgments"] if r["human_review_status"] == "pending"),
        "unjudged_count": sum(1 for r in existing_doc["judgments"] if r["human_review_status"] == "unjudged"),
    }
    _write_json(qrels_file, existing_doc)
    return {"updated_rows": updated, "confirmed_rows": confirmed, "summary": existing_doc["summary"]}


def build_pools_from_disk(
    *,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    pool_depth: int = 20,
    control_count: int = 2,
    seed: int = BENCHMARK_SEED,
    dsn: str | None = None,
    env_file: Path | str | None = Path(".env"),
) -> dict[str, Any]:
    """Load saved rankings from disk, pool candidates, and export qrels + review CSVs."""
    out = Path(output_dir)
    patent_ds = _read_json(out / "patent_level" / "queries.json")
    element_ds = _read_json(out / "element_level" / "queries.json")
    report_mapping = _read_json(out / "research_report_reference_mapping.json")

    report_refs_by_code: dict[str, list[int]] = {}
    for ref in report_mapping.get("references") or ():
        if ref.get("mapping_status") == "verified_in_corpus" and ref.get("matched_database_patent_id") is not None:
            report_refs_by_code.setdefault(str(ref["source_patent_id"]).upper(), []).append(
                int(ref["matched_database_patent_id"])
            )

    p_rankings: dict[str, dict[str, list[dict[str, Any]]]] = {}
    e_rankings: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for short in ACTIVE_MODEL_SHORT_NAMES.values():
        p_doc = _read_json(out / "patent_level" / "rankings" / f"{short}.json")
        p_rankings[short] = {str(q["query_id"]): q["results"] for q in p_doc["queries"]}
        e_doc = _read_json(out / "element_level" / "rankings" / f"{short}.json")
        e_rankings[short] = {str(q["query_id"]): q["results"] for q in e_doc["queries"]}

    # Local DB lookup for out-of-pool controls and candidate definition context
    corpus_patent_lookup: dict[int, dict[str, Any]] = {}
    corpus_element_lookup: dict[int, dict[str, Any]] = {}
    try:
        with get_connection(dsn=dsn, env_file=env_file) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        p.id,
                        p.patent_code,
                        p.title,
                        p.all_elements,
                        (
                            SELECT string_agg(sub.def_excerpt, ' ; ')
                            FROM (
                                SELECT LEFT(ed.definition, 120) AS def_excerpt
                                FROM element_definitions ed
                                JOIN patent_elements pe ON pe.id = ed.element_id
                                WHERE pe.patent_id = p.id
                                ORDER BY ed.id ASC
                                LIMIT 6
                            ) sub
                        ) AS def_ctx
                    FROM patents p
                    ORDER BY p.id ASC;
                    """
                )
                for row in cur.fetchall():
                    corpus_patent_lookup[int(row[0])] = {
                        "patent_id": int(row[0]),
                        "patent_code": str(row[1]),
                        "title": str(row[2]) if row[2] is not None else None,
                        "all_elements": [str(x) for x in (row[3] or ())],
                        "definition_context": str(row[4]) if row[4] is not None else "",
                    }
                cur.execute(
                    """
                    SELECT pe.id, pe.element_name, pe.patent_id, p.patent_code, p.title,
                           (SELECT ed.definition FROM element_definitions ed WHERE ed.element_id = pe.id ORDER BY ed.id ASC LIMIT 1)
                    FROM patent_elements pe
                    JOIN patents p ON p.id = pe.patent_id
                    ORDER BY pe.id ASC;
                    """
                )
                for row in cur.fetchall():
                    corpus_element_lookup[int(row[0])] = {
                        "element_id": int(row[0]),
                        "element_name": str(row[1]),
                        "patent_id": int(row[2]),
                        "patent_code": str(row[3]),
                        "title": str(row[4]) if row[4] is not None else None,
                        "definition_preview": str(row[5])[:240] if row[5] is not None else "",
                    }
    except Exception:
        # Allow offline pooling even when PostgreSQL is unavailable
        pass

    # Enrich model-retrieved patent rankings with local definition context for judging
    if corpus_patent_lookup:
        for short_name, q_map in p_rankings.items():
            for qid, items in q_map.items():
                enriched = []
                for it in items:
                    pid = int(it.get("patent_id", -1))
                    if pid in corpus_patent_lookup and not it.get("definition_context"):
                        it = dict(it)
                        it["definition_context"] = corpus_patent_lookup[pid].get("definition_context", "")
                    enriched.append(it)
                q_map[qid] = enriched

    pooled = build_candidate_pools_from_rankings(
        patent_queries=list(patent_ds["controlled_queries"]) + list(patent_ds["end_to_end_ai_queries"]),
        element_queries=list(element_ds["queries"]),
        patent_rankings_by_model=p_rankings,
        element_rankings_by_model=e_rankings,
        report_refs_by_source_code=report_refs_by_code,
        corpus_patent_lookup=corpus_patent_lookup or None,
        corpus_element_lookup=corpus_element_lookup or None,
        pool_depth=pool_depth,
        control_count=control_count,
        seed=seed,
    )

    for task, folder in (("patent", "patent_level"), ("element", "element_level")):
        tdir = out / folder
        _write_json(tdir / "candidate_pool.json", pooled[task]["pool"])
        qrels_list = pooled[task]["qrels"]
        _write_json(
            tdir / "qrels.json",
            {
                "schema_version": BENCHMARK_SCHEMA_VERSION,
                "generated_at": _utc_now_iso(),
                "status_note": (
                    "Provisional qrels are NOT human-confirmed expert decisions. "
                    "Only rows updated via import-review with human_review_status='confirmed' "
                    "are counted in human-confirmed metrics."
                ),
                "summary": {
                    "total_records": len(qrels_list),
                    "confirmed_count": sum(1 for r in qrels_list if r["human_review_status"] == "confirmed"),
                    "pending_count": sum(1 for r in qrels_list if r["human_review_status"] == "pending"),
                    "unjudged_count": sum(1 for r in qrels_list if r["human_review_status"] == "unjudged"),
                },
                "judgments": qrels_list,
            },
        )
        export_human_review_csv(tdir / "human_review.csv", pooled[task]["csv_rows"])

    return {
        "patent_pool_queries": pooled["patent"]["pool"]["query_count"],
        "patent_qrels_count": len(pooled["patent"]["qrels"]),
        "element_pool_queries": pooled["element"]["pool"]["query_count"],
        "element_qrels_count": len(pooled["element"]["qrels"]),
    }


# ---------------------------------------------------------------------------
# 6. Offline evaluation & report generation
# ---------------------------------------------------------------------------

def _qrels_list_to_map(
    judgments: Sequence[Mapping[str, Any]],
    *,
    confirmed_only: bool,
) -> dict[str, dict[str, int | None]]:
    out: dict[str, dict[str, int | None]] = {}
    for rec in judgments:
        validate_qrel_record(rec)
        if confirmed_only and rec["human_review_status"] != "confirmed":
            continue
        qid = str(rec["query_id"])
        cid = str(rec["candidate_id"])
        out.setdefault(qid, {})[cid] = rec.get("relevance_grade")
    return out


def _fmt_metric(val: float | None) -> str:
    return "n/a" if val is None else f"{val:.4f}"


def _write_error_analysis_files(
    out: Path,
    *,
    patent_ds: Mapping[str, Any],
    element_ds: Mapping[str, Any],
    patent_rankings: Mapping[str, Mapping[str, Any]],
    element_rankings: Mapping[str, Mapping[str, Any]],
    p_qrels_all: Mapping[str, Mapping[str, int | None]],
    e_qrels_all: Mapping[str, Mapping[str, int | None]],
    p_qrels_reasons: Mapping[tuple[str, str], str],
    e_qrels_reasons: Mapping[tuple[str, str], str],
    patent_comp: Mapping[str, Any],
    element_comp: Mapping[str, Any],
) -> None:
    """Generate data-driven patent-level and element-level error analysis Markdown."""
    p_meta = {
        str(q["query_id"]): q
        for q in (list(patent_ds["controlled_queries"]) + list(patent_ds["end_to_end_ai_queries"]))
    }
    e_meta = {str(q["query_id"]): q for q in element_ds["queries"]}

    # --- Patent-level error analysis ---
    p_lines = [
        "# Phase 3.2 Patent-Level Retrieval Error Analysis (Provisional)",
        "",
        "> Derived strictly from measured rankings and provisional `ai_assisted_contextual_assessment` qrels (`human_review_status='pending'`). Raw confidential definitions are omitted.",
        "",
    ]
    for short in ACTIVE_MODEL_SHORT_NAMES.values():
        p_doc = patent_rankings[short]
        rel_missed = 0
        generic_fp_top10 = 0
        cross_domain_top10 = 0
        examples: list[str] = []
        for qrun in p_doc["queries"]:
            qid = str(qrun["query_id"])
            qobj = p_meta.get(qid, {})
            if qobj.get("query_type") != "controlled_expert":
                continue
            qrels = p_qrels_all.get(qid, {})
            known_rel = {cid for cid, g in qrels.items() if g is not None and g >= PRIMARY_RELEVANCE_THRESHOLD}
            top10 = list(qrun.get("results") or ())[:10]
            top10_ids = {str(r["candidate_id"]) for r in top10}
            missed = sorted(known_rel - top10_ids)
            rel_missed += len(missed)
            for r in top10:
                cid = str(r["candidate_id"])
                grade = qrels.get(cid)
                c_dom = _classify_technical_domain(r.get("title"), r.get("all_elements") or [])
                q_dom = str(qobj.get("technical_domain") or "")
                if q_dom and c_dom != q_dom and q_dom != "other_aerospace_systems":
                    cross_domain_top10 += 1
                just = p_qrels_reasons.get((qid, cid), "")
                if grade is not None and grade <= 1 and "generic terms" in just.lower():
                    generic_fp_top10 += 1
                    if len(examples) < 6:
                        examples.append(
                            f"- `{qid}` (`{qobj.get('source_patent_code')}` / {q_dom}) → rank #{r['rank']} `{r['patent_code']}` ({c_dom}, grade={grade}): {just}"
                        )
            if missed and len(examples) < 6:
                examples.append(
                    f"- `{qid}` (`{qobj.get('source_patent_code')}`): missed {len(missed)}/{len(known_rel)} known relevant candidate(s) in Top-10 (e.g., `{missed[0]}`)."
                )
        ov = patent_comp["controlled"]["provisional"][short]["overall"]["metrics"]["10"]
        p_lines.extend(
            [
                f"## {short}",
                f"- P@10={_fmt_metric(ov.get('P@10'))}, R@10={_fmt_metric(ov.get('R@10'))}, MRR@10={_fmt_metric(ov.get('MRR@10'))}, nDCG@10={_fmt_metric(ov.get('nDCG@10'))}",
                f"- Known relevant candidates missed from Top-10 (controlled): `{rel_missed}`",
                f"- Cross-domain candidates in Top-10 (controlled): `{cross_domain_top10}`",
                f"- Generic-term-only low-relevance hits (grade ≤ 1) in Top-10: `{generic_fp_top10}`",
                "",
                "Representative examples:",
                *(examples if examples else ["- None observed."]),
                "",
            ]
        )

    # Controlled vs AI-generated paired comparison summary
    e2e_queries = list(patent_ds.get("end_to_end_ai_queries") or ())
    if e2e_queries:
        p_lines.extend(["## Controlled Expert vs. Phase 2.6 AI-Generated Queries (Separate Subsets)", ""])
        p_lines.append("| Model | Controlled R@10 | Controlled nDCG@10 | AI-E2E R@10 | AI-E2E nDCG@10 |")
        p_lines.append("| --- | ---: | ---: | ---: | ---: |")
        for short in ACTIVE_MODEL_SHORT_NAMES.values():
            cm = patent_comp["controlled"]["provisional"][short]["overall"]["metrics"]["10"]
            em = patent_comp["end_to_end_ai"]["provisional"][short]["overall"]["metrics"]["10"]
            p_lines.append(
                f"| {short} | {_fmt_metric(cm.get('R@10'))} | {_fmt_metric(cm.get('nDCG@10'))} | "
                f"{_fmt_metric(em.get('R@10'))} | {_fmt_metric(em.get('nDCG@10'))} |"
            )
        p_lines.append("")

    (out / "patent_level" / "error_analysis.md").write_text("\n".join(p_lines) + "\n", encoding="utf-8")

    # --- Element-level error analysis ---
    e_lines = [
        "# Phase 3.2 Element-Level Retrieval Error Analysis (Provisional)",
        "",
        "> Derived strictly from measured rankings and provisional `ai_assisted_contextual_assessment` qrels (`human_review_status='pending'`).",
        "",
        "## Note on Unanchored Query `EQ047`",
        "- `EQ047` (`\"Ayar aparatı\"`, category=`generalized_terminology`, `anchor_element_name_norm=\"ayar bölgesi\"`) has `source_element_id=null` because `P0262` uses qualified names (`\"birinci ayar bölgesi\"`, `\"ikinci ayar bölgesi\"`) rather than bare `\"ayar bölgesi\"`. It remains a **valid Turkish semantic retrieval query** and was retained without regenerating the frozen Stage 1 dataset.",
        "",
    ]
    for short in ACTIVE_MODEL_SHORT_NAMES.values():
        e_doc = element_rankings[short]
        missed_total = 0
        examples = []
        dup_name_counts = 0
        for qrun in e_doc["queries"]:
            qid = str(qrun["query_id"])
            qobj = e_meta.get(qid, {})
            qrels = e_qrels_all.get(qid, {})
            known_rel = {cid for cid, g in qrels.items() if g is not None and g >= PRIMARY_RELEVANCE_THRESHOLD}
            top10 = list(qrun.get("results") or ())[:10]
            top10_ids = {str(r["candidate_id"]) for r in top10}
            seen_names: set[str] = set()
            for r in top10:
                nm = normalize_turkish(str(r.get("element_name") or ""))
                if nm in seen_names:
                    dup_name_counts += 1
                seen_names.add(nm)
            missed = sorted(known_rel - top10_ids)
            missed_total += len(missed)
            if top10 and qrels.get(str(top10[0]["candidate_id"])) == 0 and len(examples) < 8:
                examples.append(
                    f"- `{qid}` (`{qobj.get('query_text')}`, `{qobj.get('query_category')}`): rank #1 `{top10[0]['element_name']}` ({top10[0]['patent_code']}) judged grade=0 — {e_qrels_reasons.get((qid, str(top10[0]['candidate_id'])), '')}"
                )
        ov = element_comp["provisional"][short]["overall"]["metrics"]["10"]
        e_lines.extend(
            [
                f"## {short}",
                f"- P@10={_fmt_metric(ov.get('P@10'))}, R@10={_fmt_metric(ov.get('R@10'))}, MRR@10={_fmt_metric(ov.get('MRR@10'))}, nDCG@10={_fmt_metric(ov.get('nDCG@10'))}",
                f"- Known relevant elements missed from Top-10: `{missed_total}`",
                f"- Repeated surface names inside Top-10 (distinct `element_id`s across patents): `{dup_name_counts}`",
                "",
                "Representative rank-#1 misses (grade=0):",
                *(examples if examples else ["- None observed."]),
                "",
            ]
        )
    (out / "element_level" / "error_analysis.md").write_text("\n".join(e_lines) + "\n", encoding="utf-8")


def _write_performance_report(
    out: Path,
    *,
    patent_latencies: Mapping[str, Any],
    element_latencies: Mapping[str, Any],
    run_metadata: Mapping[str, Any] | None,
) -> None:
    lines = [
        "# Phase 3.2 Retrieval Latency & Performance Report",
        "",
    ]
    if run_metadata:
        rs = run_metadata.get("remote_service") or {}
        lines.extend(
            [
                f"- **Remote endpoint:** `{rs.get('endpoint_url', 'n/a')}`",
                f"- **Compute device:** `{rs.get('device', 'n/a')}` (GPU: `{rs.get('gpu')}`)",
                f"- **Batch sizes:** `{json.dumps(run_metadata.get('batch_sizes', {}))}`",
                f"- **Health check latency:** `{rs.get('health_latency_seconds', 'n/a')}s`",
                "",
            ]
        )

    def _lat_table(title: str, lat_map: Mapping[str, Any]) -> list[str]:
        rows = [
            f"## {title}",
            "| Model | Requests | Errors | Timeouts | Embed Median (s) | Embed P95 (s) | DB Median (ms) | DB P95 (ms) | E2E Median (s) | E2E P95 (s) | Cold / Warm |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for short in ACTIVE_MODEL_SHORT_NAMES.values():
            ls = lat_map.get(short) or {}
            em = ls.get("remote_embedding_seconds") or {}
            db = ls.get("db_retrieval_seconds") or {}
            e2e = ls.get("end_to_end_seconds") or {}
            db_med = f"{db['median'] * 1000:.1f}" if db.get("median") is not None else "n/a"
            db_p95 = f"{db['p95'] * 1000:.1f}" if db.get("p95") is not None else "n/a"
            rows.append(
                f"| {short} | {ls.get('total_requests', 0)} | {ls.get('error_count', 0)} | "
                f"{ls.get('timeout_count', 0)} | {_fmt_metric(em.get('median'))} | "
                f"{_fmt_metric(em.get('p95'))} | {db_med} | {db_p95} | "
                f"{_fmt_metric(e2e.get('median'))} | {_fmt_metric(e2e.get('p95'))} | "
                f"{ls.get('cold_count', 0)} / {ls.get('warm_count', 0)} |"
            )
        rows.append("")
        return rows

    lines.extend(_lat_table("Patent-Level (`all_elements`, Top-50 Exact KNN)", patent_latencies))
    lines.extend(_lat_table("Element-Level (`name_only`, Top-50 Exact KNN)", element_latencies))
    lines.append(
        "> Per-query remote embedding latency for batched requests is amortized (`batch_latency / batch_size`). "
        "P95 uses linear interpolation (`None` / `n/a` when sample size < 2)."
    )
    (out / "performance_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_benchmark(
    *,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    ks: Sequence[int] = DEFAULT_EVAL_KS,
    coverage_ks: Sequence[int] = (),
    threshold: int = PRIMARY_RELEVANCE_THRESHOLD,
) -> dict[str, Any]:
    """Compute provisional and human-confirmed metrics offline from saved rankings & qrels."""
    out = Path(output_dir)
    patent_ds = _read_json(out / "patent_level" / "queries.json")
    element_ds = _read_json(out / "element_level" / "queries.json")
    p_qrels_doc = _read_json(out / "patent_level" / "qrels.json")
    e_qrels_doc = _read_json(out / "element_level" / "qrels.json")
    run_meta_path = out / "run_metadata.json"
    run_metadata = _read_json(run_meta_path) if run_meta_path.is_file() else None

    p_qrels_all = _qrels_list_to_map(p_qrels_doc["judgments"], confirmed_only=False)
    p_qrels_conf = _qrels_list_to_map(p_qrels_doc["judgments"], confirmed_only=True)
    e_qrels_all = _qrels_list_to_map(e_qrels_doc["judgments"], confirmed_only=False)
    e_qrels_conf = _qrels_list_to_map(e_qrels_doc["judgments"], confirmed_only=True)
    p_qrels_reasons = {(str(r["query_id"]), str(r["candidate_id"])): str(r.get("justification") or "") for r in p_qrels_doc["judgments"]}
    e_qrels_reasons = {(str(r["query_id"]), str(r["candidate_id"])): str(r.get("justification") or "") for r in e_qrels_doc["judgments"]}

    p_ctrl_ids = [str(q["query_id"]) for q in patent_ds["controlled_queries"]]
    p_e2e_ids = [str(q["query_id"]) for q in patent_ds["end_to_end_ai_queries"]]
    p_meta = {
        str(q["query_id"]): q
        for q in (list(patent_ds["controlled_queries"]) + list(patent_ds["end_to_end_ai_queries"]))
    }
    e_meta = {str(q["query_id"]): q for q in element_ds["queries"]}

    patent_comp: dict[str, Any] = {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "generated_at": _utc_now_iso(),
        "qrels_summary": p_qrels_doc.get("summary"),
        "controlled": {"provisional": {}, "human_confirmed": {}},
        "end_to_end_ai": {"provisional": {}, "human_confirmed": {}},
        "latencies": {},
    }
    element_comp: dict[str, Any] = {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "generated_at": _utc_now_iso(),
        "qrels_summary": e_qrels_doc.get("summary"),
        "provisional": {},
        "human_confirmed": {},
        "latencies": {},
    }

    p_docs_by_short: dict[str, dict[str, Any]] = {}
    e_docs_by_short: dict[str, dict[str, Any]] = {}
    csv_rows: list[dict[str, Any]] = []
    for short in ACTIVE_MODEL_SHORT_NAMES.values():
        p_doc = _read_json(out / "patent_level" / "rankings" / f"{short}.json")
        p_docs_by_short[short] = p_doc
        p_all = {str(q["query_id"]): [str(r["candidate_id"]) for r in q["results"]] for q in p_doc["queries"]}
        p_ctrl = {qid: p_all.get(qid, []) for qid in p_ctrl_ids}
        p_e2e = {qid: p_all.get(qid, []) for qid in p_e2e_ids}

        patent_comp["latencies"][short] = p_doc.get("latency_summary")
        patent_comp["controlled"]["provisional"][short] = evaluate_ranking_set(
            p_ctrl, p_qrels_all, ks=ks, recall_coverage_ks=coverage_ks, threshold=threshold, query_metadata=p_meta
        )
        patent_comp["controlled"]["human_confirmed"][short] = evaluate_ranking_set(
            p_ctrl, p_qrels_conf, ks=ks, recall_coverage_ks=coverage_ks, threshold=threshold, query_metadata=p_meta
        )
        if p_e2e_ids:
            patent_comp["end_to_end_ai"]["provisional"][short] = evaluate_ranking_set(
                p_e2e, p_qrels_all, ks=ks, recall_coverage_ks=coverage_ks, threshold=threshold, query_metadata=p_meta
            )
            patent_comp["end_to_end_ai"]["human_confirmed"][short] = evaluate_ranking_set(
                p_e2e, p_qrels_conf, ks=ks, recall_coverage_ks=coverage_ks, threshold=threshold, query_metadata=p_meta
            )

        e_doc = _read_json(out / "element_level" / "rankings" / f"{short}.json")
        e_docs_by_short[short] = e_doc
        e_all = {str(q["query_id"]): [str(r["candidate_id"]) for r in q["results"]] for q in e_doc["queries"]}
        element_comp["latencies"][short] = e_doc.get("latency_summary")
        element_comp["provisional"][short] = evaluate_ranking_set(
            e_all, e_qrels_all, ks=ks, recall_coverage_ks=coverage_ks, threshold=threshold, query_metadata=e_meta
        )
        element_comp["human_confirmed"][short] = evaluate_ranking_set(
            e_all, e_qrels_conf, ks=ks, recall_coverage_ks=coverage_ks, threshold=threshold, query_metadata=e_meta
        )

        row_specs = [
            ("patent_level", "controlled", "provisional", patent_comp["controlled"]["provisional"][short], patent_comp["latencies"][short]),
            ("patent_level", "controlled", "human_confirmed", patent_comp["controlled"]["human_confirmed"][short], patent_comp["latencies"][short]),
        ]
        if p_e2e_ids:
            row_specs.extend([
                ("patent_level", "end_to_end_ai", "provisional", patent_comp["end_to_end_ai"]["provisional"][short], patent_comp["latencies"][short]),
                ("patent_level", "end_to_end_ai", "human_confirmed", patent_comp["end_to_end_ai"]["human_confirmed"][short], patent_comp["latencies"][short]),
            ])
        row_specs.extend([
            ("element_level", "all", "provisional", element_comp["provisional"][short], element_comp["latencies"][short]),
            ("element_level", "all", "human_confirmed", element_comp["human_confirmed"][short], element_comp["latencies"][short]),
        ])

        for task_label, subset_label, ev_mode, eval_obj, lat_obj in row_specs:
            m5 = eval_obj["overall"]["metrics"].get("5", {})
            m10 = eval_obj["overall"]["metrics"].get("10", {})
            m20 = eval_obj["overall"]["metrics"].get("20", {})
            e2e_lat = (lat_obj or {}).get("end_to_end_seconds") or {}
            csv_rows.append(
                {
                    "task": task_label,
                    "subset": subset_label,
                    "judgment_mode": ev_mode,
                    "model": short,
                    "queries_total": eval_obj["overall"]["queries_total"],
                    "queries_with_relevant": eval_obj["overall"]["queries_with_relevant"],
                    "P@5": m5.get("P@5"),
                    "R@5": m5.get("R@5"),
                    "MRR@5": m5.get("MRR@5"),
                    "nDCG@5": m5.get("nDCG@5"),
                    "P@10": m10.get("P@10"),
                    "R@10": m10.get("R@10"),
                    "MRR@10": m10.get("MRR@10"),
                    "nDCG@10": m10.get("nDCG@10"),
                    "HitRate@10": m10.get("HitRate@10"),
                    "JudgmentCoverage@10": m10.get("JudgmentCoverage@10"),
                    "P@20": m20.get("P@20"),
                    "R@20": m20.get("R@20"),
                    "MRR@20": m20.get("MRR@20"),
                    "nDCG@20": m20.get("nDCG@20"),
                    "median_e2e_s": e2e_lat.get("median"),
                    "p95_e2e_s": e2e_lat.get("p95"),
                }
            )

    _write_json(out / "patent_level" / "model_comparison.json", patent_comp)
    _write_json(out / "element_level" / "model_comparison.json", element_comp)

    if csv_rows:
        with (out / "model_comparison.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    def _build_md_table(comp_map: Mapping[str, Any], latencies: Mapping[str, Any]) -> list[str]:
        lines = [
            "| Model | P@5 | R@5 | P@10 | R@10 | MRR@10 | nDCG@10 | Hit@10 | Cov@10 | P@20 | R@20 | Median E2E (s) | P95 E2E (s) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for short in ACTIVE_MODEL_SHORT_NAMES.values():
            ov = comp_map[short]["overall"]["metrics"]
            m5 = ov.get("5", {})
            m10 = ov.get("10", {})
            m20 = ov.get("20", {})
            e2e = (latencies.get(short) or {}).get("end_to_end_seconds") or {}
            lines.append(
                f"| {short} | {_fmt_metric(m5.get('P@5'))} | {_fmt_metric(m5.get('R@5'))} | "
                f"{_fmt_metric(m10.get('P@10'))} | {_fmt_metric(m10.get('R@10'))} | "
                f"{_fmt_metric(m10.get('MRR@10'))} | {_fmt_metric(m10.get('nDCG@10'))} | "
                f"{_fmt_metric(m10.get('HitRate@10'))} | {_fmt_metric(m10.get('JudgmentCoverage@10'))} | "
                f"{_fmt_metric(m20.get('P@20'))} | {_fmt_metric(m20.get('R@20'))} | "
                f"{_fmt_metric(e2e.get('median'))} | {_fmt_metric(e2e.get('p95'))} |"
            )
        return lines

    def _build_breakdown_table(comp_map: Mapping[str, Any], bucket_key: str) -> list[str]:
        groups = sorted({g for m in ACTIVE_MODEL_SHORT_NAMES.values() for g in (comp_map[m]["breakdowns"].get(bucket_key) or {})})
        if not groups:
            return []
        lines = [
            f"### Breakdown: `{bucket_key}` (nDCG@10 / Pooled R@10, Provisional)",
            "| Group | Qwen3 | PatentSBERTa | EmbeddingGemma-2 |",
            "| --- | ---: | ---: | ---: |",
        ]
        for g in groups:
            vals = []
            for short in ("qwen3", "patentsberta", "embeddinggemma"):
                gobj = (comp_map[short]["breakdowns"].get(bucket_key) or {}).get(g) or {}
                m10 = (gobj.get("metrics") or {}).get("10") or {}
                vals.append(f"{_fmt_metric(m10.get('nDCG@10'))} / {_fmt_metric(m10.get('R@10'))}")
            lines.append(f"| `{g}` | {vals[0]} | {vals[1]} | {vals[2]} |")
        lines.append("")
        return lines

    report_lines = [
        "# Phase 3.2 Pure Semantic Retrieval Benchmark Report",
        "",
        "> **Status:** Provisional metrics are computed from local contextual AI-assisted assessments (`human_review_status='pending'`). Human-confirmed metrics remain `n/a` until expert annotations are imported via `import-review`. Recall is **pooled Recall** (not exhaustive corpus Recall); exhaustive Recall@50 is intentionally omitted.",
        "",
        "## Patent-Level Retrieval (`all_elements`, Controlled Expert — Provisional)",
        *_build_md_table(patent_comp["controlled"]["provisional"], patent_comp["latencies"]),
        "",
        "## Patent-Level Retrieval (`all_elements`, Controlled Expert — Human-Confirmed)",
        *_build_md_table(patent_comp["controlled"]["human_confirmed"], patent_comp["latencies"]),
        "",
    ]
    if p_e2e_ids:
        report_lines.extend(
            [
                "## Patent-Level Retrieval (`all_elements`, Phase 2.6 AI-Generated — Provisional, Separate Subset)",
                *_build_md_table(patent_comp["end_to_end_ai"]["provisional"], patent_comp["latencies"]),
                "",
            ]
        )
    report_lines.extend(_build_breakdown_table(patent_comp["controlled"]["provisional"], "by_research_report_availability"))
    report_lines.extend(
        [
            "## Element-Level Retrieval (`name_only`, All Categories — Provisional)",
            *_build_md_table(element_comp["provisional"], element_comp["latencies"]),
            "",
            "## Element-Level Retrieval (`name_only`, All Categories — Human-Confirmed)",
            *_build_md_table(element_comp["human_confirmed"], element_comp["latencies"]),
            "",
        ]
    )
    report_lines.extend(_build_breakdown_table(element_comp["provisional"], "by_category"))
    report_lines.extend(_build_breakdown_table(element_comp["provisional"], "ambiguous_vs_non_ambiguous"))

    (out / "benchmark_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    _write_performance_report(
        out,
        patent_latencies=patent_comp["latencies"],
        element_latencies=element_comp["latencies"],
        run_metadata=run_metadata,
    )
    _write_error_analysis_files(
        out,
        patent_ds=patent_ds,
        element_ds=element_ds,
        patent_rankings=p_docs_by_short,
        element_rankings=e_docs_by_short,
        p_qrels_all=p_qrels_all,
        e_qrels_all=e_qrels_all,
        p_qrels_reasons=p_qrels_reasons,
        e_qrels_reasons=e_qrels_reasons,
        patent_comp=patent_comp,
        element_comp=element_comp,
    )

    return {"patent": patent_comp, "element": element_comp}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ARIES Phase 3.2 Ground Truth Preparation & Pure Semantic Retrieval Benchmark."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_map = sub.add_parser("map-reports", help="Extract & map Araştırma Raporu references against PostgreSQL.")
    p_map.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    p_map.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p_map.add_argument("--env-file", type=Path, default=Path(".env"))

    p_build = sub.add_parser("build-datasets", help="Build and freeze patent-level & element-level query datasets.")
    p_build.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    p_build.add_argument("--phase2-6-root", type=Path, default=DEFAULT_PHASE2_6_ROOT)
    p_build.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p_build.add_argument("--sampled-corpus-count", type=int, default=19)
    p_build.add_argument("--seed", type=int, default=BENCHMARK_SEED)
    p_build.add_argument("--env-file", type=Path, default=Path(".env"))

    p_run = sub.add_parser("run-retrieval", help="Execute Top-50 Exact KNN retrieval against remote Colab service.")
    p_run.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p_run.add_argument("--authorized-remote", action="store_true", help="Confirm authorization to send queries to EMBEDDING_API_BASE_URL.")
    p_run.add_argument("--top-k", type=int, default=50)
    p_run.add_argument("--qwen-batch-size", type=int, default=4)
    p_run.add_argument("--qwen-patent-batch-size", type=int, default=2)
    p_run.add_argument("--qwen-element-batch-size", type=int, default=4)
    p_run.add_argument("--gemma-patent-batch-size", type=int, default=8)
    p_run.add_argument("--other-batch-size", type=int, default=16)
    p_run.add_argument("--env-file", type=Path, default=Path(".env"))

    p_pool = sub.add_parser("build-pools", help="Pool Top-20 candidates, build provisional qrels, export review CSVs.")
    p_pool.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p_pool.add_argument("--pool-depth", type=int, default=20)
    p_pool.add_argument("--control-count", type=int, default=2)
    p_pool.add_argument("--seed", type=int, default=BENCHMARK_SEED)
    p_pool.add_argument("--env-file", type=Path, default=Path(".env"))

    p_eval = sub.add_parser("evaluate", help="Calculate metrics offline from saved rankings & qrels.")
    p_eval.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)

    p_imp = sub.add_parser("import-review", help="Import human-reviewed CSV grades into qrels.json.")
    p_imp.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p_imp.add_argument("--task", choices=("patent", "element"), required=True)
    p_imp.add_argument("--csv", type=Path, required=True)

    args = parser.parse_args(argv)

    if args.command == "map-reports":
        res = build_research_report_mapping(
            eval_root=args.eval_root,
            output_dir=args.output_dir,
            env_file=args.env_file,
        )
        print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
    elif args.command == "build-datasets":
        res = build_frozen_datasets(
            output_dir=args.output_dir,
            eval_root=args.eval_root,
            phase2_6_root=args.phase2_6_root,
            sampled_corpus_count=args.sampled_corpus_count,
            seed=args.seed,
            env_file=args.env_file,
        )
        print(json.dumps(res["dataset_counts"], ensure_ascii=False, indent=2))
    elif args.command == "run-retrieval":
        res = run_retrieval_experiments(
            output_dir=args.output_dir,
            authorized_remote=args.authorized_remote,
            top_k=args.top_k,
            qwen_batch_size=args.qwen_batch_size,
            qwen_patent_batch_size=args.qwen_patent_batch_size,
            qwen_element_batch_size=args.qwen_element_batch_size,
            gemma_patent_batch_size=args.gemma_patent_batch_size,
            other_batch_size=args.other_batch_size,
            env_file=args.env_file,
        )
        print(json.dumps({"remote_service": res["remote_service"], "top_k": res["top_k"]}, ensure_ascii=False, indent=2))
    elif args.command == "build-pools":
        res = build_pools_from_disk(
            output_dir=args.output_dir,
            pool_depth=args.pool_depth,
            control_count=args.control_count,
            seed=args.seed,
            env_file=args.env_file,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.command == "evaluate":
        evaluate_benchmark(output_dir=args.output_dir)
        print(f"Saved evaluation reports under {args.output_dir}")
    elif args.command == "import-review":
        folder = "patent_level" if args.task == "patent" else "element_level"
        res = import_human_review_csv(args.csv, args.output_dir / folder / "qrels.json")
        print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
