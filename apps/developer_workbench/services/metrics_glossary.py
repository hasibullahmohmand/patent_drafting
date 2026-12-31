"""Structured glossary of retrieval/evaluation metrics and parameters."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MetricExplanation:
    """Tooltip metadata for a single technical metric or retrieval parameter."""

    key: str
    title: str
    plain_explanation: str
    formula: str
    value_range: str
    direction: str  # "Higher is better" | "Lower is better" | "Tuning parameter" | "Informational"
    denominator: str
    limitations: str


METRICS_GLOSSARY: dict[str, MetricExplanation] = {
    "cosine_similarity": MetricExplanation(
        key="cosine_similarity",
        title="Cosine Similarity",
        plain_explanation=(
            "Measures the cosine of the angle between the query vector and a candidate "
            "embedding vector (computed via pgvector as 1 - cosine_distance)."
        ),
        formula="cos(q, d) = (q · d) / (||q|| ||d||)",
        value_range="[-1.0, 1.0] (typically [0.0, 1.0] for positive-orthant dense embeddings)",
        direction="Higher is better",
        denominator="Product of L2 norms ||q|| · ||d||",
        limitations=(
            "Uncalibrated similarity score — NOT a probability or confidence percentage. "
            "Absolute scales differ substantially across embedding models (Qwen3, PatentSBERTa, Gemma-2)."
        ),
    ),
    "cosine_distance": MetricExplanation(
        key="cosine_distance",
        title="Cosine Distance",
        plain_explanation=(
            "Direct distance returned by pgvector's <=> operator. Exact KNN sorts ascending."
        ),
        formula="dist(q, d) = 1 - cos(q, d)",
        value_range="[0.0, 2.0]",
        direction="Lower is better",
        denominator="1 - normalized dot product",
        limitations="Uncalibrated; cannot be compared directly across different embedding models.",
    ),
    "bm25": MetricExplanation(
        key="bm25",
        title="BM25 (BM25Okapi)",
        plain_explanation=(
            "Lexical scoring function using Turkish-normalized token frequencies, non-negative "
            "Robertson/Lucene IDF, and document length normalization."
        ),
        formula="sum_{t in q} IDF(t) · (tf · (k1 + 1)) / (tf + k1 · (1 - b + b · dl / avgdl))",
        value_range="[0.0, +inf) (zero-score candidates omitted)",
        direction="Higher is better",
        denominator="tf + k1 · (1 - b + b · dl / avgdl)",
        limitations=(
            "Purely lexical — misses Turkish synonyms, loanwords, and morphological variants "
            "without exact/hyphen-split token overlap. Uncalibrated score."
        ),
    ),
    "rrf": MetricExplanation(
        key="rrf",
        title="Reciprocal Rank Fusion (RRF)",
        plain_explanation=(
            "Rank-based fusion combining semantic and BM25 rankings without mixing raw "
            "cosine similarities and BM25 scores."
        ),
        formula="RRF(d) = w_sem / (k_rrf + rank_sem(d)) + w_bm25 / (k_rrf + rank_bm25(d))",
        value_range="[0.0, (w_sem + w_bm25) / (k_rrf + 1)]",
        direction="Higher is better",
        denominator="k_rrf + rank_i(d) per retriever (absent candidates contribute 0.0)",
        limitations="Ignores score margin gaps between consecutive ranks; sensitive to candidate depths.",
    ),
    "bge_raw_logits": MetricExplanation(
        key="bge_raw_logits",
        title="BGE Cross-Encoder Raw Logits",
        plain_explanation=(
            "Unnormalized relevance logit output by BAAI/bge-reranker-v2-m3 jointly encoding "
            "the (query, candidate) text pair."
        ),
        formula="logit = CrossEncoder(query, candidate)",
        value_range="(-inf, +inf) (typically [-10, +10] for BGE-v2-m3)",
        direction="Higher is better",
        denominator="N/A (raw model logit)",
        limitations=(
            "NOT a calibrated probability or confidence percentage — never display as %. "
            "Sensitive to sequence truncation when pairs exceed max_length."
        ),
    ),
    "precision_at_k": MetricExplanation(
        key="precision_at_k",
        title="Precision@K",
        plain_explanation=(
            "Fraction of the top-K retrieved items that are judged relevant (grade >= 2). "
            "Follows conservative TREC policy: unjudged candidates count as non-relevant."
        ),
        formula="P@K = |{d in Top-K : grade(d) >= 2}| / K",
        value_range="[0.0, 1.0]",
        direction="Higher is better",
        denominator="K (fixed cutoff)",
        limitations="Underestimates systems that retrieve many unjudged candidates; always inspect JudgmentCoverage@K.",
    ),
    "recall_at_k": MetricExplanation(
        key="recall_at_k",
        title="Recall@K",
        plain_explanation=(
            "Fraction of all known relevant items (grade >= 2 in qrels) found inside Top-K."
        ),
        formula="R@K = |{d in Top-K : grade(d) >= 2}| / |{d in qrels : grade(d) >= 2}|",
        value_range="[0.0, 1.0] (or N/A if 0 known relevant)",
        direction="Higher is better",
        denominator="Number of known relevant items in qrels for that query",
        limitations="Returns None/N/A when a query has 0 known relevant items (excluded from macro average).",
    ),
    "pooled_recall": MetricExplanation(
        key="pooled_recall",
        title="Pooled Recall",
        plain_explanation=(
            "Recall measured relative to the pooled set of known relevant candidates discovered "
            "across benchmarked systems (not the exhaustive unknown ground truth of all 352 patents)."
        ),
        formula="PooledR@K = |Relevant in Top-K| / |Relevant in Evaluation Pool|",
        value_range="[0.0, 1.0]",
        direction="Higher is better",
        denominator="Pooled known relevant items (grade >= 2)",
        limitations=(
            "For patent-filtered element retrieval, distinguish End-to-End Pooled Recall (full corpus pool) "
            "from Within-Scope Recall (restricted to selected patents)."
        ),
    ),
    "f1": MetricExplanation(
        key="f1",
        title="F1 Score",
        plain_explanation=(
            "Harmonic mean of Precision and Recall used in Unsur extraction evaluation "
            "(reported separately for Exact Match, Provisional Semantic, and Human-Confirmed Semantic)."
        ),
        formula="F1 = 2 · (Precision · Recall) / (Precision + Recall)",
        value_range="[0.0, 1.0]",
        direction="Higher is better",
        denominator="Precision + Recall (0.0 when both are 0)",
        limitations="Treats precision and recall equally; exact-match F1 penalizes valid paraphrases.",
    ),
    "mrr": MetricExplanation(
        key="mrr",
        title="MRR@K (Mean Reciprocal Rank)",
        plain_explanation=(
            "Average of 1/rank of the first relevant item (grade >= 2) within Top-K."
        ),
        formula="MRR@K = (1 / |Q|) · sum_q (1 / rank_first_rel(q))",
        value_range="[0.0, 1.0] (or N/A if 0 known relevant)",
        direction="Higher is better",
        denominator="Number of queries with >= 1 known relevant item",
        limitations="Only rewards the single highest-ranked relevant item; ignores depth of remaining hits.",
    ),
    "ndcg": MetricExplanation(
        key="ndcg",
        title="nDCG@K (Normalized Discounted Cumulative Gain)",
        plain_explanation=(
            "Graded ranking quality metric rewarding highly relevant items (grade 3 > 2 > 1 > 0) "
            "ranked near the top."
        ),
        formula="DCG@K = sum_{i=1..K} (2^grade_i - 1) / log2(i + 1); nDCG@K = DCG@K / IDCG@K",
        value_range="[0.0, 1.0] (or N/A when IDCG@K == 0)",
        direction="Higher is better",
        denominator="Ideal DCG@K from all known positive grades (> 0) in qrels",
        limitations="Unjudged items receive gain 0.0 in DCG; sensitive to grade 2 vs grade 3 calibration.",
    ),
    "hit_rate": MetricExplanation(
        key="hit_rate",
        title="Hit Rate@K",
        plain_explanation="1.0 if at least one relevant item (grade >= 2) appears in Top-K, else 0.0.",
        formula="Hit@K = 1 if exists d in Top-K with grade(d) >= 2 else 0",
        value_range="[0.0, 1.0] (or N/A if 0 known relevant)",
        direction="Higher is better",
        denominator="Number of queries with >= 1 known relevant item",
        limitations="Does not differentiate finding 1 relevant item at rank 10 vs 5 relevant items at ranks 1–5.",
    ),
    "confidence_intervals": MetricExplanation(
        key="confidence_intervals",
        title="Confidence Intervals (Paired Bootstrap 95% CI)",
        plain_explanation=(
            "Uncertainty interval for paired metric deltas across queries. When a 95% CI spans 0.0, "
            "the observed difference is not statistically significant on the current sample size."
        ),
        formula="Resample query deltas with replacement -> [p2.5, p97.5]",
        value_range="Metric delta range (e.g., [-1.0, 1.0])",
        direction="Informational",
        denominator="Number of bootstrap resamples over queries",
        limitations="Small samples (e.g., n=25 controlled, n=5 AI-E2E patents) yield wide intervals.",
    ),
    "top_k": MetricExplanation(
        key="top_k",
        title="Top-K",
        plain_explanation="Maximum number of final ranked candidates returned after retrieval/fusion/reranking.",
        formula="min(K, |eligible candidates|)",
        value_range="Positive integer (e.g., 5, 10, 20, 50)",
        direction="Tuning parameter",
        denominator="N/A",
        limitations="Applied strictly AFTER source-patent exclusion and patent-scope filtering.",
    ),
    "candidate_depth": MetricExplanation(
        key="candidate_depth",
        title="Candidate Depth",
        plain_explanation=(
            "Number of candidates fetched from each first-stage retriever (Semantic KNN and BM25) "
            "before RRF fusion or reranking."
        ),
        formula="Per-retriever limit before fusion",
        value_range="Positive integer (typically 20–100; benchmark default 50)",
        direction="Tuning parameter",
        denominator="N/A",
        limitations="Too shallow can miss complementary hits; too deep adds latency and noise.",
    ),
    "reranking_depth": MetricExplanation(
        key="reranking_depth",
        title="Reranking Depth",
        plain_explanation=(
            "Number of top first-stage candidates scored by BAAI/bge-reranker-v2-m3. "
            "Phase 3.4 showed Top-20 outperformed Top-50 on 5/6 hybrid configs."
        ),
        formula="prefix = candidates[:rerank_depth]; tail = candidates[rerank_depth:]",
        value_range="{10, 20, 30, 50}",
        direction="Tuning parameter",
        denominator="N/A",
        limitations="Higher depth increases remote GPU inference latency and risks demoting good hits with distractors.",
    ),
    "truncation": MetricExplanation(
        key="truncation",
        title="Sequence Truncation",
        plain_explanation=(
            "Indicates whether the Cross-Encoder tokenized (query, candidate) pair exceeded "
            "max_length and had tokens dropped."
        ),
        formula="truncated = (untruncated_token_length > max_length)",
        value_range="Boolean (True / False)",
        direction="Lower is better",
        denominator="Total scored pairs",
        limitations="Long contextual representations (e.g., full_context) trigger truncation more often.",
    ),
    "cache_reuse": MetricExplanation(
        key="cache_reuse",
        title="Cache Reuse",
        plain_explanation=(
            "Percentage of identical LLM/embedding/reranker operations satisfied from persistent "
            "content-hashed local cache instead of making new remote calls."
        ),
        formula="reuse_rate = cache_hits / total_requested_operations",
        value_range="[0.0, 1.0]",
        direction="Higher is better",
        denominator="Total requested operations",
        limitations=(
            "Cache keys ignore ephemeral Cloudflare tunnel URLs, but flag unknown-revision "
            "instance changes for safety rather than silently mixing incompatible model instances."
        ),
    ),
    "exact_precision": MetricExplanation(
        key="exact_precision",
        title="Exact Precision",
        plain_explanation=(
            "Fraction of AI-extracted elements whose Turkish-normalized canonical name matches "
            "an expert reference element verbatim (no synonym or morphology substitution)."
        ),
        formula="Exact Precision = TP_exact / (TP_exact + FP_exact)",
        value_range="[0.0, 1.0] (or N/A if 0 AI elements)",
        direction="Higher is better",
        denominator="Total AI-extracted elements (TP_exact + FP_exact)",
        limitations="Severely underestimates real extraction quality whenever Turkish wording, modifiers, or morphology differ.",
    ),
    "exact_recall": MetricExplanation(
        key="exact_recall",
        title="Exact Recall",
        plain_explanation=(
            "Fraction of expert reference elements matched verbatim after deterministic Turkish "
            "normalization (no synonyms)."
        ),
        formula="Exact Recall = TP_exact / (TP_exact + FN_exact)",
        value_range="[0.0, 1.0] (or N/A if 0 expert elements)",
        direction="Higher is better",
        denominator="Total expert reference elements (TP_exact + FN_exact)",
        limitations="Misses valid paraphrases and abstraction differences; always inspect alongside strict semantic metrics.",
    ),
    "exact_f1": MetricExplanation(
        key="exact_f1",
        title="Exact F1",
        plain_explanation="Harmonic mean of Exact Precision and Exact Recall (strictly normalized string matching).",
        formula="Exact F1 = 2 * P_exact * R_exact / (P_exact + R_exact)",
        value_range="[0.0, 1.0] (or N/A if denominator is 0)",
        direction="Higher is better",
        denominator="P_exact + R_exact",
        limitations="Not a generic accuracy score and does not account for semantic equivalence or source groundedness.",
    ),
    "semantic_precision": MetricExplanation(
        key="semantic_precision",
        title="Strict Semantic Precision",
        plain_explanation=(
            "Fraction of AI-extracted elements aligned 1-to-1 as strict semantic true positives "
            "(EXACT_MATCH, SEMANTIC_EQUIVALENT, or IDENTITY_PRESERVING_ABSTRACTION_DIFFERENCE)."
        ),
        formula="Semantic Precision = TP_sem / (TP_sem + FP_sem)",
        value_range="[0.0, 1.0] (or N/A if 0 AI elements)",
        direction="Higher is better",
        denominator="Total AI-extracted elements (TP_sem + FP_sem)",
        limitations="Automated semantic assessments remain provisional until reviewed and approved by a human expert.",
    ),
    "semantic_recall": MetricExplanation(
        key="semantic_recall",
        title="Strict Semantic Recall",
        plain_explanation=(
            "Fraction of expert reference elements matched 1-to-1 by a strict semantic true positive "
            "using global Hungarian alignment."
        ),
        formula="Semantic Recall = TP_sem / (TP_sem + FN_sem)",
        value_range="[0.0, 1.0] (or N/A if 0 expert elements)",
        direction="Higher is better",
        denominator="Total expert reference elements (TP_sem + FN_sem)",
        limitations="Automated semantic assessments remain provisional until human-confirmed.",
    ),
    "semantic_f1": MetricExplanation(
        key="semantic_f1",
        title="Strict Semantic F1",
        plain_explanation="Harmonic mean of Strict Semantic Precision and Strict Semantic Recall.",
        formula="Semantic F1 = 2 * P_sem * R_sem / (P_sem + R_sem)",
        value_range="[0.0, 1.0] (or N/A if denominator is 0)",
        direction="Higher is better",
        denominator="P_sem + R_sem",
        limitations="Provisional when computed automatically; never replaces human-confirmed benchmark metrics.",
    ),
    "source_available_recall": MetricExplanation(
        key="source_available_recall",
        title="Source-Available Recall (Extra)",
        plain_explanation=(
            "Additional recall computed strictly over expert elements verifiable inside the "
            "supplied pre-drafting source documents (excludes final_expert_doc_only)."
        ),
        formula="TP_source_available / N_source_available_expert_elements",
        value_range="[0.0, 1.0] (or N/A if 0 source-available elements)",
        direction="Informational",
        denominator="Count of expert elements marked available in pre-drafting sources",
        limitations="Strictly supplemental — never replaces overall expert-list Recall.",
    ),
    "source_groundedness": MetricExplanation(
        key="source_groundedness",
        title="Source Groundedness",
        plain_explanation=(
            "Count/share of AI-extracted elements backed by verified verbatim quotes or observations "
            "in the permitted pre-drafting source documents."
        ),
        formula="source_supported_ai_elements / ai_count",
        value_range="[0.0, 1.0] (displayed with explicit counts)",
        direction="Higher is better",
        denominator="Total AI-extracted elements",
        limitations="Text-only verification cannot confirm visual-only elements when images are unavailable to the judge.",
    ),
}


def get_metric_explanation(key: str) -> MetricExplanation | None:
    """Return glossary entry by key (case-insensitive normalization)."""
    norm = key.strip().lower()
    if norm in METRICS_GLOSSARY:
        return METRICS_GLOSSARY[norm]
    aliases = {
        "p@k": "precision_at_k",
        "p@10": "precision_at_k",
        "p@5": "precision_at_k",
        "p@20": "precision_at_k",
        "r@k": "recall_at_k",
        "r@10": "recall_at_k",
        "r@5": "recall_at_k",
        "r@20": "recall_at_k",
        "mrr@k": "mrr",
        "mrr@10": "mrr",
        "ndcg@k": "ndcg",
        "ndcg@10": "ndcg",
        "hit@k": "hit_rate",
        "hitrate@10": "hit_rate",
        "bge": "bge_raw_logits",
        "reranker_score": "bge_raw_logits",
        "k_rrf": "rrf",
        "ci": "confidence_intervals",
    }
    mapped = aliases.get(norm)
    return METRICS_GLOSSARY.get(mapped) if mapped else None
