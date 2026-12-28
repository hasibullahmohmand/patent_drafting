"""Public exports for ARIES semantic, BM25 lexical, RRF fusion, and hybrid search."""

from packages.rag.search.bm25 import (
    BM25Config,
    BM25Document,
    BM25Index,
    BM25SearchResult,
    BM25SearchService,
    DEFAULT_BM25_CONFIG,
    DEFAULT_TURKISH_TOKENIZER_CONFIG,
    TurkishTokenizerConfig,
    tokenize_turkish_patent_text,
)
from packages.rag.search.fusion import (
    DEFAULT_RRF_CONFIG,
    FusedCandidate,
    RRFConfig,
    reciprocal_rank_fusion,
)
from packages.rag.search.hybrid import (
    HybridRetrievalResponse,
    HybridRetrievalService,
    fuse_precomputed_rankings,
)
from packages.rag.search.reranking import (
    CrossEncoderRerankingService,
    RerankedCandidate,
    RerankerScoreCache,
    compute_reranker_cache_key,
    rerank_candidates_with_scores,
    rerank_prefix_with_scores,
)
from packages.rag.search.semantic import (
    ElementSearchResult,
    PatentSearchResult,
    format_element_query_text,
    format_patent_query_text,
    search_similar_elements,
    search_similar_patents,
)

__all__ = [
    "BM25Config",
    "BM25Document",
    "BM25Index",
    "BM25SearchResult",
    "BM25SearchService",
    "CrossEncoderRerankingService",
    "DEFAULT_BM25_CONFIG",
    "DEFAULT_RRF_CONFIG",
    "DEFAULT_TURKISH_TOKENIZER_CONFIG",
    "ElementSearchResult",
    "FusedCandidate",
    "HybridRetrievalResponse",
    "HybridRetrievalService",
    "PatentSearchResult",
    "RRFConfig",
    "RerankedCandidate",
    "RerankerScoreCache",
    "TurkishTokenizerConfig",
    "compute_reranker_cache_key",
    "fuse_precomputed_rankings",
    "format_element_query_text",
    "format_patent_query_text",
    "reciprocal_rank_fusion",
    "rerank_candidates_with_scores",
    "rerank_prefix_with_scores",
    "search_similar_elements",
    "search_similar_patents",
    "tokenize_turkish_patent_text",
]
