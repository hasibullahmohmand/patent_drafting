"""Turkish-aware BM25Okapi lexical retrieval for ARIES patent & element corpora.

Implements a zero-dependency, deterministic pure-Python BM25Okapi index with:
  - Conservative Turkish-aware preprocessing reusing ``normalize_turkish()``
    (Unicode NFC, ``İ``->``i``, ``I``->``ı``, Turkish lowercase, diacritics preserved).
  - Non-negative Lucene/Robertson Okapi IDF:
      IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
    so frequent corpus terms (e.g., ``gövde`` in 231/352 patents) remain strictly
    positive while being strongly down-weighted relative to rare engineering terms.
  - Independent length normalization for patent-level (``all_elements``) and
    element-level (``name_only``, one document per distinct ``element_id``) corpora.
  - Explicit zero-overlap omission (``bm25_score <= 0.0`` omitted deterministically).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import re
import time
from typing import Any, Mapping, Sequence

from packages.rag.database.connection import get_connection
from packages.rag.ingestion.text_builder import dedupe_elements_preserve_order
from packages.rag.ingestion.validators import normalize_turkish

# Matches Turkish/ASCII letters, digits, and internal hyphens/slashes for compound terms.
_TOKEN_RE = re.compile(
    r"[a-zçğıöşü0-9]+(?:[-/][a-zçğıöşü0-9]+)*",
    re.UNICODE,
)
_TEMPLATE_PREFIX_RE = re.compile(
    r"^\s*(?:unsurlar|unsur\s+[iİıI]smi|başlık|tarifname\s+başlığı)\s*:\s*",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TurkishTokenizerConfig:
    """Recorded lexical preprocessing configuration (conservative baseline)."""

    unicode_form: str = "NFC"
    turkish_lowercase: bool = True
    preserve_diacritics: bool = True
    use_stopwords: bool = False
    use_stemming: bool = False
    use_synonym_expansion: bool = False
    split_hyphenated_compounds: bool = True
    keep_hyphenated_compound: bool = True
    min_token_length: int = 1
    min_subtoken_length: int = 2
    strip_template_prefixes: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "unicode_form": self.unicode_form,
            "turkish_lowercase": self.turkish_lowercase,
            "preserve_diacritics": self.preserve_diacritics,
            "use_stopwords": self.use_stopwords,
            "use_stemming": self.use_stemming,
            "use_synonym_expansion": self.use_synonym_expansion,
            "split_hyphenated_compounds": self.split_hyphenated_compounds,
            "keep_hyphenated_compound": self.keep_hyphenated_compound,
            "min_token_length": self.min_token_length,
            "min_subtoken_length": self.min_subtoken_length,
            "strip_template_prefixes": self.strip_template_prefixes,
        }


DEFAULT_TURKISH_TOKENIZER_CONFIG = TurkishTokenizerConfig()


def tokenize_turkish_patent_text(
    text: str,
    *,
    config: TurkishTokenizerConfig = DEFAULT_TURKISH_TOKENIZER_CONFIG,
) -> list[str]:
    """Conservatively tokenize Turkish/English patent text preserving technical terms.

    Handles Unicode NFC, Turkish casing (``İ``->``i``, ``I``->``ı``), diacritics,
    punctuation, abbreviations (e.g., ``hads``, ``uv``), alphanumeric tokens
    (e.g., ``a129``, ``h1``, ``g21``), and hyphenated/slashed compounds
    (e.g., ``v-kuyruk`` -> ``['v-kuyruk', 'kuyruk']`` or ``['o-ring']``).
    """
    if not text or not text.strip():
        return []

    cleaned = str(text)
    if config.strip_template_prefixes:
        cleaned = _TEMPLATE_PREFIX_RE.sub("", cleaned)

    normalized = normalize_turkish(cleaned)
    if not normalized:
        return []

    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(normalized):
        tok = match.group(0)
        if "-" in tok or "/" in tok:
            if config.keep_hyphenated_compound and len(tok) >= config.min_token_length:
                tokens.append(tok)
            if config.split_hyphenated_compounds:
                for part in re.split(r"[-/]", tok):
                    if len(part) >= config.min_subtoken_length:
                        tokens.append(part)
        elif len(tok) >= config.min_token_length:
            tokens.append(tok)
    return tokens


@dataclass(frozen=True)
class BM25Config:
    """Fixed baseline BM25Okapi hyperparameters and scoring policies."""

    algorithm: str = "BM25Okapi"
    idf_formula: str = "ln(1 + (N - df + 0.5) / (df + 0.5))"
    k1: float = 1.5
    b: float = 0.75
    zero_score_policy: str = "omit_zero_score_candidates"
    tie_break_policy: str = "bm25_score DESC, numeric_entity_id ASC"
    implementation: str = "pure_python_stdlib (zero external BM25 dependency)"

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "idf_formula": self.idf_formula,
            "k1": self.k1,
            "b": self.b,
            "zero_score_policy": self.zero_score_policy,
            "tie_break_policy": self.tie_break_policy,
            "implementation": self.implementation,
        }


DEFAULT_BM25_CONFIG = BM25Config()


@dataclass(frozen=True)
class BM25Document:
    """Canonical searchable document for patent-level or element-level BM25."""

    candidate_id: str
    entity_id: int
    patent_id: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BM25SearchResult:
    """Structured lexical retrieval result compatible with semantic interfaces."""

    candidate_id: str
    rank: int
    bm25_score: float
    retrieval_method: str
    representation: str
    entity_id: int
    patent_id: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "candidate_id": self.candidate_id,
            "entity_id": self.entity_id,
            "patent_id": self.patent_id,
            "bm25_score": round(self.bm25_score, 6),
            "retrieval_method": self.retrieval_method,
            "representation": self.representation,
            **self.metadata,
        }


class BM25Index:
    """Pure-Python deterministic BM25Okapi inverted index."""

    def __init__(
        self,
        documents: Sequence[BM25Document],
        *,
        representation: str,
        config: BM25Config = DEFAULT_BM25_CONFIG,
        tokenizer_config: TurkishTokenizerConfig = DEFAULT_TURKISH_TOKENIZER_CONFIG,
    ) -> None:
        self.representation = representation
        self.config = config
        self.tokenizer_config = tokenizer_config

        t0 = time.perf_counter()
        seen_ids: set[str] = set()
        self.documents: list[BM25Document] = []
        self._doc_lengths: list[int] = []
        self._inverted: dict[str, list[tuple[int, int]]] = {}
        df_counts: Counter[str] = Counter()

        for doc in documents:
            if doc.candidate_id in seen_ids:
                raise ValueError(
                    f"Duplicate canonical candidate_id {doc.candidate_id!r} in BM25 corpus."
                )
            seen_ids.add(doc.candidate_id)
            doc_idx = len(self.documents)
            self.documents.append(doc)
            tokens = tokenize_turkish_patent_text(doc.text, config=self.tokenizer_config)
            self._doc_lengths.append(len(tokens))
            if not tokens:
                continue
            tf = Counter(tokens)
            for term, freq in tf.items():
                self._inverted.setdefault(term, []).append((doc_idx, freq))
                df_counts[term] += 1

        self.corpus_size: int = len(self.documents)
        self.avg_doc_length: float = (
            sum(self._doc_lengths) / float(self.corpus_size) if self.corpus_size else 0.0
        )
        self.vocab_size: int = len(df_counts)
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (self.corpus_size - df + 0.5) / (df + 0.5))
            for term, df in df_counts.items()
        }
        self.build_seconds: float = time.perf_counter() - t0

    def idf(self, term: str) -> float:
        """Return the Lucene/Robertson Okapi IDF value for a tokenized term."""
        return self._idf.get(term, 0.0)

    def stats(self) -> dict[str, Any]:
        return {
            "representation": self.representation,
            "corpus_size": self.corpus_size,
            "vocabulary_size": self.vocab_size,
            "avg_doc_length": round(self.avg_doc_length, 4),
            "min_doc_length": min(self._doc_lengths) if self._doc_lengths else 0,
            "max_doc_length": max(self._doc_lengths) if self._doc_lengths else 0,
            "build_seconds": round(self.build_seconds, 6),
        }

    def search(
        self,
        query_text: str,
        *,
        top_k: int = 50,
        patent_ids: Sequence[int] | None = None,
        exclude_patent_ids: Sequence[int] | None = None,
        exclude_entity_ids: Sequence[int] | None = None,
    ) -> list[BM25SearchResult]:
        """Score query terms against the inverted index with strict pre-Top-K exclusions."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}.")
        if self.corpus_size == 0 or self.avg_doc_length <= 0.0:
            return []

        q_tokens = tokenize_turkish_patent_text(query_text, config=self.tokenizer_config)
        if not q_tokens:
            return []

        include_pids = set(int(x) for x in patent_ids) if patent_ids is not None else None
        if include_pids is not None and not include_pids:
            return []
        excl_pids = set(int(x) for x in exclude_patent_ids) if exclude_patent_ids else set()
        excl_eids = set(int(x) for x in exclude_entity_ids) if exclude_entity_ids else set()

        k1 = self.config.k1
        b = self.config.b
        avgdl = self.avg_doc_length
        scores: dict[int, float] = {}

        # Sum BM25Okapi over unique query terms present in the corpus (standard Okapi).
        q_unique = dict.fromkeys(q_tokens)
        for term in q_unique:
            postings = self._inverted.get(term)
            if not postings:
                continue
            idf_val = self._idf[term]
            for doc_idx, tf in postings:
                doc = self.documents[doc_idx]
                if include_pids is not None and doc.patent_id not in include_pids:
                    continue
                if doc.patent_id in excl_pids or doc.entity_id in excl_eids:
                    continue
                dl = self._doc_lengths[doc_idx]
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf_val * ((tf * (k1 + 1.0)) / denom)

        if not scores:
            return []

        # Deterministic ranking: omit zero/negative scores; break ties by numeric entity_id ASC.
        ranked_indices = sorted(
            (idx for idx, score in scores.items() if score > 0.0),
            key=lambda idx: (-round(scores[idx], 12), self.documents[idx].entity_id),
        )[:top_k]

        return [
            BM25SearchResult(
                candidate_id=self.documents[idx].candidate_id,
                rank=rank,
                bm25_score=scores[idx],
                retrieval_method="bm25",
                representation=self.representation,
                entity_id=self.documents[idx].entity_id,
                patent_id=self.documents[idx].patent_id,
                metadata=dict(self.documents[idx].metadata),
            )
            for rank, idx in enumerate(ranked_indices, start=1)
        ]


SUPPORTED_PATENT_BM25_REPRESENTATIONS: tuple[str, ...] = (
    "all_elements",
    "title_all_elements",
)
SUPPORTED_ELEMENT_BM25_REPRESENTATIONS: tuple[str, ...] = (
    "name_only",
    "name_definition",
    "name_definition_title",
    "name_definition_elements",
    "full_context",
)


def build_patent_lexical_query(
    elements: Sequence[str] | str,
    *,
    representation: str = "all_elements",
    title: str | None = None,
) -> str:
    """Build a deterministic Turkish patent lexical query without Tanım text."""
    elem_text = (
        elements.strip()
        if isinstance(elements, str)
        else ", ".join(dedupe_elements_preserve_order(elements))
    )
    if representation == "title_all_elements" and title and title.strip():
        return f"Başlık: {title.strip()}\nUnsurlar: {elem_text}"
    return elem_text


def build_element_lexical_query(
    element_name: str,
    *,
    query_formulation: str = "element_name_only",
    patent_elements: Sequence[str] | None = None,
) -> str:
    """Build a deterministic Turkish element lexical query without target Tanım."""
    cleaned = element_name.strip()
    if query_formulation == "element_plus_all_elements" and patent_elements:
        deduped = dedupe_elements_preserve_order(patent_elements)
        if deduped:
            return f"{cleaned} {' '.join(deduped)}"
    return cleaned


def _render_element_bm25_text(
    *,
    element_name: str,
    definitions: Sequence[Mapping[str, Any]],
    title: str | None,
    all_elements: Sequence[str],
    representation: str,
) -> str:
    """Render exactly ONE canonical BM25 document text per distinct ``element_id``."""
    joined_defs = " ".join(str(d.get("definition", "")).strip() for d in definitions if str(d.get("definition", "")).strip())
    elems_text = ", ".join(all_elements)
    parts: list[str] = []
    if representation in {"name_definition_title", "full_context"} and title:
        parts.append(f"Tarifname Başlığı: {title}")
    parts.append(f"Unsur İsmi: {element_name}" if representation != "name_only" else element_name)
    if representation in {
        "name_definition",
        "name_definition_title",
        "name_definition_elements",
        "full_context",
    } and joined_defs:
        parts.append(f"Tanım: {joined_defs}")
    if representation in {"name_definition_elements", "full_context"} and elems_text:
        parts.append(f"Tarifnamede Geçen Tüm Unsurlar: {elems_text}")
    return "\n".join(parts)


class BM25SearchService:
    """Manages independent patent-level and element-level BM25Okapi indexes."""

    def __init__(
        self,
        patent_index: BM25Index,
        element_index: BM25Index,
        *,
        corpus_load_seconds: float = 0.0,
    ) -> None:
        self.patent_index = patent_index
        self.element_index = element_index
        self.corpus_load_seconds = corpus_load_seconds

    @classmethod
    def from_records(
        cls,
        *,
        patent_docs: Sequence[BM25Document],
        element_docs: Sequence[BM25Document],
        patent_representation: str = "all_elements",
        element_representation: str = "name_only",
        config: BM25Config = DEFAULT_BM25_CONFIG,
        tokenizer_config: TurkishTokenizerConfig = DEFAULT_TURKISH_TOKENIZER_CONFIG,
    ) -> "BM25SearchService":
        """Construct independent BM25 indexes from pre-built canonical documents."""
        return cls(
            patent_index=BM25Index(
                patent_docs,
                representation=patent_representation,
                config=config,
                tokenizer_config=tokenizer_config,
            ),
            element_index=BM25Index(
                element_docs,
                representation=element_representation,
                config=config,
                tokenizer_config=tokenizer_config,
            ),
        )

    @classmethod
    def from_postgres(
        cls,
        *,
        dsn: str | None = None,
        env_file: str | Any | None = ".env",
        patent_representation: str = "all_elements",
        element_representation: str = "name_only",
        config: BM25Config = DEFAULT_BM25_CONFIG,
        tokenizer_config: TurkishTokenizerConfig = DEFAULT_TURKISH_TOKENIZER_CONFIG,
    ) -> "BM25SearchService":
        """Load canonical patent and element corpora read-only from PostgreSQL.

        Always constructs exactly ONE ``BM25Document`` per distinct ``element_id``
        even when definition text is included in the lexical representation.
        """
        if patent_representation not in SUPPORTED_PATENT_BM25_REPRESENTATIONS:
            raise ValueError(
                f"Unsupported patent_representation {patent_representation!r}. "
                f"Supported: {SUPPORTED_PATENT_BM25_REPRESENTATIONS}"
            )
        if element_representation not in SUPPORTED_ELEMENT_BM25_REPRESENTATIONS:
            raise ValueError(
                f"Unsupported element_representation {element_representation!r}. "
                f"Supported: {SUPPORTED_ELEMENT_BM25_REPRESENTATIONS}"
            )

        t0 = time.perf_counter()
        patent_docs: list[BM25Document] = []
        element_docs: list[BM25Document] = []
        defs_by_element: dict[int, list[dict[str, Any]]] = {}
        patent_elems_by_id: dict[int, list[str]] = {}

        with get_connection(dsn=dsn, env_file=env_file) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, patent_code, file_name, title, all_elements, all_elements_source
                    FROM patents
                    ORDER BY id ASC;
                    """
                )
                for row in cur.fetchall():
                    pid = int(row[0])
                    title = str(row[3]) if row[3] is not None else None
                    elems = dedupe_elements_preserve_order([str(e) for e in (row[4] or ())])
                    patent_elems_by_id[pid] = elems
                    if patent_representation == "title_all_elements" and title:
                        pat_text = f"Başlık: {title}\nUnsurlar: {', '.join(elems)}"
                    else:
                        pat_text = ", ".join(elems)
                    patent_docs.append(
                        BM25Document(
                            candidate_id=f"PAT_{pid}",
                            entity_id=pid,
                            patent_id=pid,
                            text=pat_text,
                            metadata={
                                "patent_id": pid,
                                "patent_code": str(row[1]),
                                "file_name": str(row[2]),
                                "title": title,
                                "all_elements": elems,
                                "all_elements_source": str(row[5]),
                                "bm25_text": pat_text,
                            },
                        )
                    )

                cur.execute(
                    """
                    SELECT element_id, id, definition, source_position
                    FROM element_definitions
                    ORDER BY element_id ASC, id ASC;
                    """
                )
                for drow in cur.fetchall():
                    eid = int(drow[0])
                    defs_by_element.setdefault(eid, []).append(
                        {
                            "definition_id": int(drow[1]),
                            "definition": str(drow[2]),
                            "source_position": str(drow[3]) if drow[3] is not None else None,
                        }
                    )

                cur.execute(
                    """
                    SELECT pe.id, pe.patent_id, pe.reference_number, pe.element_name,
                           p.patent_code, p.title
                    FROM patent_elements pe
                    JOIN patents p ON p.id = pe.patent_id
                    ORDER BY pe.id ASC;
                    """
                )
                for row in cur.fetchall():
                    eid = int(row[0])
                    pid = int(row[1])
                    elem_name = str(row[3])
                    title = str(row[5]) if row[5] is not None else None
                    defs = defs_by_element.get(eid, [])
                    pat_elems = patent_elems_by_id.get(pid, [])
                    elem_text = _render_element_bm25_text(
                        element_name=elem_name,
                        definitions=defs,
                        title=title,
                        all_elements=pat_elems,
                        representation=element_representation,
                    )
                    element_docs.append(
                        BM25Document(
                            candidate_id=f"ELEM_{eid}",
                            entity_id=eid,
                            patent_id=pid,
                            text=elem_text,
                            metadata={
                                "element_id": eid,
                                "patent_id": pid,
                                "reference_number": str(row[2]),
                                "element_name": elem_name,
                                "patent_code": str(row[4]),
                                "title": title,
                                "definition_count": len(defs),
                                "definitions": defs,
                                "all_elements": pat_elems,
                                "definition_preview": defs[0]["definition"][:240] if defs else "",
                                "bm25_text": elem_text,
                            },
                        )
                    )

        load_elapsed = time.perf_counter() - t0
        svc = cls.from_records(
            patent_docs=patent_docs,
            element_docs=element_docs,
            patent_representation=patent_representation,
            element_representation=element_representation,
            config=config,
            tokenizer_config=tokenizer_config,
        )
        svc.corpus_load_seconds = load_elapsed
        return svc

    def search_patents(
        self,
        elements: Sequence[str] | str,
        *,
        title: str | None = None,
        query_representation: str | None = None,
        top_k: int = 50,
        patent_ids: Sequence[int] | None = None,
        exclude_patent_ids: Sequence[int] | None = None,
    ) -> list[BM25SearchResult]:
        """Search patent-level BM25 corpus (no Tanım)."""
        eff_rep = query_representation or self.patent_index.representation
        query_text = build_patent_lexical_query(
            elements,
            representation=eff_rep,
            title=title,
        )
        return self.patent_index.search(
            query_text,
            top_k=top_k,
            patent_ids=patent_ids,
            exclude_patent_ids=exclude_patent_ids,
        )

    def search_elements(
        self,
        element_name: str,
        *,
        query_formulation: str = "element_name_only",
        patent_elements: Sequence[str] | None = None,
        top_k: int = 50,
        patent_ids: Sequence[int] | None = None,
        exclude_patent_ids: Sequence[int] | None = None,
        exclude_element_ids: Sequence[int] | None = None,
    ) -> list[BM25SearchResult]:
        """Search element-level BM25 corpus (1 doc per distinct ``element_id``)."""
        query_text = build_element_lexical_query(
            element_name,
            query_formulation=query_formulation,
            patent_elements=patent_elements,
        )
        return self.element_index.search(
            query_text,
            top_k=top_k,
            patent_ids=patent_ids,
            exclude_patent_ids=exclude_patent_ids,
            exclude_entity_ids=exclude_element_ids,
        )
