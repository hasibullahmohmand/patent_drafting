"""Corporate retrieval runtime: exact terms first, then BM25 + dense + RRF + promotions."""

import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from packages.domain.enums import RetrievalMethod, SearchRepresentationType
from packages.domain.retrieval import MAX_TOP_K, SearchQuery
from packages.ingestion.normalization import normalize_search_key
from packages.models.artifacts import QWEN3_MODEL_ID
from packages.models.gateway import ModelGateway
from packages.models.providers.bge_reranker import BgeReranker
from packages.models.registry import ModelRegistry
from packages.rag.bm25 import BM25IndexBuilder, LexicalRetrievalService
from packages.rag.dense_retrieval import DenseRetrievalService
from packages.rag.hybrid_retrieval import HybridConfig, HybridRetrievalService
from packages.rag.model_selection import (
    EmbeddingSelectionError,
    fingerprint,
    retrieval_identity,
    select_embedding_model,
)
from packages.rag.name_index import NameIndex, same_kind, usual_names
from packages.rag.patent_selection import (
    SELECTED_PATENTS,
    PatentIndex,
    SelectedPatent,
)
from packages.rag.promotion_overlay import PromotionOverlay, promotion_set_fingerprint
from packages.rag.reranking import RERANK_DEPTH, CrossEncoder
from packages.rag.suitability import (
    CandidateDefinitionContext,
    SuitabilityAssessment,
    SuitabilityRerankingService,
    TargetElementContext,
)
from patent_api.config import DatabaseSettings
from patent_api.db.connection import connect_database
from patent_api.embedding_cli import (
    DEFAULT_EMBEDDING_MODEL,
    create_embedding_provider,
    default_artifact_path_for,
    resolve_embedding_model_id,
)
from patent_api.repositories.corporate_repository import PostgresCorporateKnowledgeRepository
from patent_api.repositories.dense_retrieval_repository import PostgresDenseRetrievalRepository
from patent_api.repositories.embedding_unit_of_work import PostgresEmbeddingUnitOfWorkFactory
from patent_api.repositories.source_unit_of_work import PostgresSourceUnitOfWorkFactory

MatchKind = Literal["exact_name", "alias", "hybrid", "corporate_memory"]
TermStatus = Literal[
    "corporate_exact",
    "corporate_name_only",
    "corporate_suggested",
    "no_corporate_source",
]
Runtime = tuple[LexicalRetrievalService | None, HybridRetrievalService | None, dict[str, Any]]

_CANDIDATE_POOL = 50
# Records of the near patents that go before the rest of the corpus.
_NEAR_PLACES = 2
RRF_K = 60
# Change it with the ranking, so that earlier searches are not taken for current ones.
RANKING_VERSION = "names-first-1"
_SUITABLE = frozenset({"suitable", "partially_suitable"})


# "nearest": the nearest patents first, the rest only for an element they do not cover.
# "chosen": only the patents the expert ticked.
SearchScope = Literal["nearest", "chosen", "all"]


@dataclass(frozen=True, slots=True)
class InventionScope:
    """What holds for every element of one invention: near patents and hidden patents."""

    selected: tuple[SelectedPatent, ...] = ()
    excluded: frozenset[str] = frozenset()
    search_scope: SearchScope = "all"
    patent_count: int = SELECTED_PATENTS

    def payload(self) -> dict[str, Any]:
        return {
            "search_scope": self.search_scope,
            "patent_count": self.patent_count,
            "selected_patents": [
                {"file_name": p.file_name, "title": p.title, "rank": p.rank, "score": p.score}
                for p in self.selected
            ],
            "excluded_patents": sorted(self.excluded),
        }


def _configured_reranker() -> CrossEncoder | None:
    folder = os.getenv("PATENT_RERANKER_PATH", "").strip()
    return BgeReranker(Path(folder)) if folder else None


@dataclass(slots=True)
class ElementRetrieval:
    """Ranked, explained candidates for one invention element."""

    assessments: tuple[SuitabilityAssessment, ...]
    metadata_by_definition: dict[int, dict[str, Any]] = field(default_factory=dict)
    term_status: TermStatus = "no_corporate_source"
    # The near patents had nothing suitable, so the whole corpus was searched.
    widened: bool = False

    @property
    def no_suitable_match(self) -> bool:
        return not any(a.verdict in _SUITABLE for a in self.assessments)


class CorporateRetrievalRuntime:
    """Own the model-aware retrieval caches; never mixes embedding spaces or corpora."""

    def __init__(
        self,
        settings: DatabaseSettings,
        *,
        suitability: SuitabilityRerankingService,
        embedding_gateway: ModelGateway | None = None,
        embedding_model_key: str | None = None,
        reranker: CrossEncoder | None = None,
    ) -> None:
        if (embedding_gateway is None) != (embedding_model_key is None):
            raise ValueError("Embedding gateway and model key must be supplied together.")
        self._settings = settings
        self._suitability = suitability
        self._injected = embedding_gateway is not None
        self._gateway = embedding_gateway
        self._model_key = embedding_model_key
        self._runtimes: dict[str, Runtime] = {}
        self._overlay = PromotionOverlay()
        self._patents: dict[tuple[int, int], PatentIndex] = {}
        self._names: dict[tuple[int, str, int], NameIndex] = {}
        self._reranker = reranker or _configured_reranker()

    @property
    def reranker_name(self) -> str | None:
        return self._reranker.name if self._reranker else None

    @property
    def cached_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._runtimes))

    def invalidate(self) -> None:
        self._runtimes.clear()
        self._overlay.clear()
        self._patents.clear()
        self._names.clear()

    @contextmanager
    def _dense_executor(self):
        with connect_database(self._settings, autocommit=False) as conn:
            yield PostgresDenseRetrievalRepository(conn)

    # ------------------------------------------------------------------ model selection

    def _select_model(self, conn: Any) -> dict[str, Any] | None:
        rows = conn.execute(
            """
            SELECT id, model_id, model_revision, config_fingerprint,
                   artifact_fingerprint, dimension, configuration
            FROM corporate.embedding_models
            ORDER BY id
            """
        ).fetchall()
        if self._injected:
            assert self._gateway is not None and self._model_key is not None
            config, artifact, _ = self._gateway.describe(self._model_key)
            return select_embedding_model(
                rows,
                requested_model_id=config.model_id,
                config_fingerprint=config.fingerprint,
                artifact_fingerprint=artifact,
            )
        requested = os.getenv("PATENT_EMBEDDING_MODEL", "").strip()
        return select_embedding_model(
            rows,
            requested_model_id=resolve_embedding_model_id(requested) if requested else None,
            config_fingerprint=os.getenv("PATENT_EMBEDDING_CONFIG_FINGERPRINT", "").strip() or None,
            artifact_fingerprint=os.getenv("PATENT_EMBEDDING_ARTIFACT_FINGERPRINT", "").strip()
            or None,
            default_model_id=DEFAULT_EMBEDDING_MODEL,
        )

    def _gateway_for(self, model_row: dict[str, Any]) -> tuple[ModelGateway, str]:
        """Return a provider whose full identity equals the persisted model row."""
        wanted = (model_row["config_fingerprint"], model_row["artifact_fingerprint"])
        if self._gateway is not None and self._model_key is not None:
            config, artifact, _ = self._gateway.describe(self._model_key)
            if (config.fingerprint, artifact) == wanted:
                return self._gateway, self._model_key
            if self._injected:
                raise EmbeddingSelectionError(
                    "Injected embedding provider does not match the persisted model."
                )
        model_id = str(model_row["model_id"])
        artifact_path = default_artifact_path_for(model_id)
        if not artifact_path.is_dir():
            raise EmbeddingSelectionError(
                f"Dense embeddings exist for '{model_id}' but its runtime artifact was not "
                f"found at '{artifact_path}'."
            )
        config_json = dict(model_row["configuration"] or {})
        provider = create_embedding_provider(
            model=model_id,
            device=str(config_json.get("device", "cuda")),
            precision=str(config_json.get("precision", "float16")),
            max_tokens=int(config_json["max_tokens"]) if "max_tokens" in config_json else None,
            artifact_path=artifact_path,
        )
        if (provider.config.fingerprint, provider.artifact_fingerprint) != wanted:
            raise EmbeddingSelectionError(
                f"Local runtime for '{model_id}' does not reproduce the persisted model identity."
            )
        registry = ModelRegistry()
        self._model_key = registry.register(provider)
        self._gateway = ModelGateway(registry)
        return self._gateway, self._model_key

    # ------------------------------------------------------------------ runtime

    def get(self, representation_type: SearchRepresentationType) -> Runtime:
        """Return the cached BM25/dense runtime for the current corpus and model identity.

        ``PATENT_RETRIEVAL_MODE=bm25`` is the only way to request lexical-only search when
        embeddings exist. A partially embedded corpus is always an error.
        """
        rep = representation_type.value
        lexical_only = os.getenv("PATENT_RETRIEVAL_MODE", "").strip().lower() == "bm25"
        explicit_model = bool(
            self._injected
            or os.getenv("PATENT_EMBEDDING_MODEL", "").strip()
            or os.getenv("PATENT_EMBEDDING_CONFIG_FINGERPRINT", "").strip()
        )
        with connect_database(self._settings, autocommit=False) as conn:
            corpus = conn.execute(
                """
                SELECT pc.source_import_id, count(*) AS doc_count,
                       min(sr.id) AS first_id, max(sr.id) AS last_id
                FROM corporate.search_representations sr
                JOIN corporate.definitions d ON d.id = sr.definition_id
                JOIN corporate.patent_contexts pc ON pc.id = d.context_id
                WHERE sr.representation_type = %s
                GROUP BY pc.source_import_id
                ORDER BY doc_count DESC, pc.source_import_id
                LIMIT 1
                """,
                (rep,),
            ).fetchone()
            if corpus is None:
                return (
                    None,
                    None,
                    {
                        "source_import_id": 0,
                        "representation_type": rep,
                        "document_count": 0,
                        "corpus_fingerprint": fingerprint({"empty_corpus": rep}),
                        "method": "corporate_memory_only",
                        "embedding_model_id": None,
                        "embedding_model_name": None,
                        "config_fingerprint": None,
                        "artifact_fingerprint": None,
                    },
                )
            import_id = int(corpus["source_import_id"])
            model_row = None if lexical_only else self._select_model(conn)
            bound = 0
            if model_row is not None:
                bound = int(
                    conn.execute(
                        """
                        SELECT count(*) AS cnt
                        FROM corporate.representation_embeddings b
                        JOIN corporate.search_representations sr
                          ON sr.id = b.search_representation_id
                        JOIN corporate.definitions d ON d.id = sr.definition_id
                        JOIN corporate.patent_contexts pc ON pc.id = d.context_id
                        WHERE pc.source_import_id = %s
                          AND sr.representation_type = %s
                          AND b.embedding_model_id = %s
                          AND b.purpose = 'document'
                        """,
                        (import_id, rep, int(model_row["id"])),
                    ).fetchone()["cnt"]
                )
                doc_count = int(corpus["doc_count"])
                if bound != doc_count and (bound > 0 or explicit_model):
                    raise EmbeddingSelectionError(
                        f"Embedding coverage for '{model_row['model_id']}' on representation "
                        f"{rep} is incomplete ({bound}/{doc_count}); hybrid retrieval is not "
                        "available until the corpus embedding run finishes."
                    )

            key = ":".join(
                str(part)
                for part in (
                    rep,
                    import_id,
                    corpus["doc_count"],
                    corpus["first_id"],
                    corpus["last_id"],
                    model_row["config_fingerprint"] if bound and model_row else "bm25",
                    model_row["artifact_fingerprint"] if bound and model_row else "-",
                )
            )
            if key in self._runtimes:
                return self._runtimes[key]
            index = BM25IndexBuilder().build(
                PostgresCorporateKnowledgeRepository(conn), import_id, representation_type
            )

        lexical = LexicalRetrievalService(index)
        hybrid: HybridRetrievalService | None = None
        meta: dict[str, Any] = {
            "source_import_id": import_id,
            "representation_type": rep,
            "document_count": lexical.manifest.document_count,
            "corpus_fingerprint": lexical.manifest.corpus_fingerprint,
            "method": "bm25_only_requested" if lexical_only else "bm25_only_no_dense_embeddings",
            "embedding_model_id": None,
            "embedding_model_name": None,
            "config_fingerprint": None,
            "artifact_fingerprint": None,
        }
        if model_row is not None and bound:
            gateway, model_key = self._gateway_for(model_row)
            snapshot = DenseRetrievalService.build_snapshot(
                source_uow_factory=PostgresSourceUnitOfWorkFactory(self._settings),
                embedding_uow_factory=PostgresEmbeddingUnitOfWorkFactory(self._settings),
                search_executor_factory=self._dense_executor,
                gateway=gateway,
                model_key=model_key,
                source_import_id=import_id,
                representation_type=representation_type,
            )
            hybrid = HybridRetrievalService(
                lexical_service=lexical,
                dense_service=DenseRetrievalService(
                    snapshot=snapshot,
                    gateway=gateway,
                    model_key=model_key,
                    search_executor_factory=self._dense_executor,
                ),
                config=HybridConfig(rrf_k=60, candidate_pool_size=50),
            )
            model_name = str(model_row["model_id"])
            meta.update(
                {
                    "method": (
                        "hybrid_bm25_qwen3_rrf"
                        if model_name == QWEN3_MODEL_ID
                        else "hybrid_bm25_bge_m3_rrf"
                        if model_name == "BAAI/bge-m3"
                        else "hybrid_bm25_dense_rrf"
                    ),
                    "embedding_model_id": snapshot.embedding_model_id,
                    "embedding_model_name": model_name,
                    "config_fingerprint": snapshot.config_fingerprint,
                    "artifact_fingerprint": snapshot.artifact_fingerprint,
                }
            )
        self._runtimes[key] = (lexical, hybrid, meta)
        return self._runtimes[key]

    # ------------------------------------------------------------------ promotions

    def visible_promotions(self, *, project_id: int, actor_id: str) -> list[dict[str, Any]]:
        """Active promotions this caller may reuse.

        Restricted or unclassified entries stay inside the project they came from, unless
        the caller owns that project.
        """
        with connect_database(self._settings, autocommit=False) as conn:
            rows = conn.execute(
                """
                SELECT mp.id, mp.promotion_key, mp.project_id, mp.canonical_term,
                       mp.definition_text, mp.aliases, mp.version_number,
                       mp.data_classification
                FROM corporate.memory_promotions mp
                JOIN workspace.projects p ON p.id = mp.project_id
                WHERE mp.decision_status = 'promoted'
                  AND (
                      mp.data_classification IN ('internal', 'public')
                      OR mp.project_id = %s
                      OR p.owner_id = %s
                  )
                ORDER BY mp.id
                """,
                (project_id, actor_id),
            ).fetchall()
        return [dict(r) for r in rows]

    def identity(
        self,
        meta: dict[str, Any],
        promotions: list[dict[str, Any]],
        *,
        top_k: int,
        scope: InventionScope | None = None,
    ) -> str:
        base = retrieval_identity(
            representation_type=meta["representation_type"],
            corpus_fingerprint=meta["corpus_fingerprint"],
            method=meta["method"],
            config_fingerprint=meta["config_fingerprint"],
            artifact_fingerprint=meta["artifact_fingerprint"],
            promotion_fingerprint=promotion_set_fingerprint(promotions),
            top_k=top_k,
        )
        return fingerprint(
            [RANKING_VERSION, base, (scope or InventionScope()).payload(), self.reranker_name]
        )

    # ------------------------------------------------------------------ whole invention

    def scope_for(
        self,
        meta: dict[str, Any],
        *,
        title: str,
        element_names: tuple[str, ...],
        references: tuple[str, ...] = (),
        known_patent: str = "",
        search_scope: SearchScope = "nearest",
        patent_count: int = SELECTED_PATENTS,
        chosen: tuple[str, ...] = (),
    ) -> InventionScope:
        """Pick the patents nearest to the invention and hide the invention itself."""
        import_id = int(meta["source_import_id"])
        if not import_id:
            return InventionScope()
        key = (import_id, int(meta["document_count"]))
        if key not in self._patents:
            with connect_database(self._settings, autocommit=False) as conn:
                self._patents[key] = PatentIndex(
                    conn.execute(
                        """
                        SELECT pc.source_file_name, pc.patent_title, d.element_name, d.definition
                        FROM corporate.definitions d
                        JOIN corporate.patent_contexts pc ON pc.id = d.context_id
                        WHERE pc.source_import_id = %s
                        ORDER BY d.id
                        """,
                        (import_id,),
                    ).fetchall()
                )
        index = self._patents[key]
        excluded = index.same_invention(
            title=title, references=references, known_patent=known_patent
        )
        query = ", ".join(element_names)
        if search_scope == "chosen":
            # Ranked among all patents, so that the list shows the same places as before.
            wanted = set(chosen) - excluded
            ranked = index.select(query, exclude=excluded, count=len(index.patents))
            selected = tuple(p for p in ranked if p.file_name in wanted)
            if not selected:
                raise ValueError("Choose at least one corporate patent to search in.")
        else:
            selected = index.select(query, exclude=excluded, count=patent_count)
        return InventionScope(selected, excluded, search_scope, patent_count)

    # ------------------------------------------------------------------ search

    def _definitions(self, ids: list[int]) -> dict[int, dict[str, Any]]:
        if not ids:
            return {}
        with connect_database(self._settings, autocommit=False) as conn:
            rows = conn.execute(
                """
                SELECT d.id, d.element_name, d.definition, pc.source_file_name,
                       pc.patent_title, src.sheet_name AS excel_sheet_name,
                       src.excel_row_number
                FROM corporate.definitions d
                JOIN corporate.patent_contexts pc ON pc.id = d.context_id
                LEFT JOIN public.source_rows src ON src.id = d.source_row_id
                WHERE d.id = ANY(%s::bigint[])
                """,
                (ids,),
            ).fetchall()
        return {int(r["id"]): dict(r) for r in rows}

    def search(
        self,
        *,
        query: SearchQuery,
        target: TargetElementContext,
        aliases: tuple[str, ...],
        runtime: Runtime,
        promotions: list[dict[str, Any]],
        top_k: int,
        scope: InventionScope | None = None,
    ) -> ElementRetrieval:
        """Search one element in the chosen scope.

        "nearest": records of the same kind of part in the near patents come first, then the
        whole corpus. On our 17 reports the first record was the right kind of part in 91% of
        the elements this way, in 83% with the whole corpus alone.
        """
        scope = scope or InventionScope()
        given = {
            "query": query,
            "target": target,
            "aliases": aliases,
            "runtime": runtime,
            "promotions": promotions,
            "top_k": top_k,
            "scope": scope,
        }
        if scope.search_scope == "chosen":
            return self._search(**given, only_near=True)
        return self._search(**given)

    def _name_index(self, meta: dict[str, Any]) -> NameIndex:
        import_id, kind = int(meta["source_import_id"]), str(meta["representation_type"])
        key = (import_id, kind, int(meta["document_count"]))
        if key not in self._names:
            with connect_database(self._settings, autocommit=False) as conn:
                rows = conn.execute(
                    """
                    SELECT d.id AS definition_id, sr.id AS representation_id, d.element_name,
                           pc.source_file_name
                    FROM corporate.definitions d
                    JOIN corporate.patent_contexts pc ON pc.id = d.context_id
                    JOIN corporate.search_representations sr
                      ON sr.definition_id = d.id AND sr.representation_type = %s
                    WHERE pc.source_import_id = %s
                    ORDER BY d.id
                    """,
                    (kind, import_id),
                ).fetchall()
            self._names[key] = NameIndex(rows)
        return self._names[key]

    def usual_names(
        self, *, title: str = "", references: tuple[str, ...] = (), known_patent: str = ""
    ) -> list[str]:
        """How the corporation usually names its parts. Needs no embedding model.

        The patent of the invention itself does not count, as in the search.
        """
        with connect_database(self._settings, autocommit=False) as conn:
            rows = conn.execute(
                """
                SELECT d.element_name, d.definition, pc.source_file_name, pc.patent_title
                FROM corporate.definitions d
                JOIN corporate.patent_contexts pc ON pc.id = d.context_id
                """
            ).fetchall()
        own = PatentIndex(rows).same_invention(
            title=title, references=references, known_patent=known_patent
        )
        return usual_names(
            (r["element_name"], r["source_file_name"])
            for r in rows
            if r["source_file_name"] not in own
        )

    def _ranked(
        self,
        *,
        query: SearchQuery,
        aliases: tuple[str, ...],
        runtime: Runtime,
        scope: InventionScope,
        hits: list[tuple[int, int, int | None, Any]],
        only_near: bool,
    ) -> list[tuple[int, int, dict[str, Any]]]:
        """Fuse the search by name with the search by meaning, best record first."""
        _lexical, hybrid, meta = runtime
        near = {p.file_name for p in scope.selected}
        entries: dict[int, dict[str, Any]] = {}

        def _add(definition_id: int, representation_id: int, share: float, **scores: Any) -> None:
            entry = entries.setdefault(
                definition_id, {"representation_id": representation_id, "fused_score": 0.0}
            )
            entry["fused_score"] += share
            entry.update(scores)

        by_name = str(meta["representation_type"]) != "A" and query.element_name
        if by_name:
            limits = {"exclude": scope.excluded, "only": near if only_near else None}
            index = self._name_index(meta) if int(meta["source_import_id"]) else NameIndex(())
            named = index.search(query.element_name or "", limit=_CANDIDATE_POOL, **limits)
            for rank, (record, score) in enumerate(named, start=1):
                _add(
                    record.definition_id,
                    record.representation_id,
                    1 / (RRF_K + rank),
                    lexical_rank=rank,
                    lexical_score=score,
                )
            for alias in aliases:
                # Another name of the part counts half: it is often a broader word.
                for rank, (record, _) in enumerate(
                    index.search(alias, limit=_CANDIDATE_POOL, **limits), start=1
                ):
                    if normalize_search_key(record.element_name) == normalize_search_key(alias):
                        _add(record.definition_id, record.representation_id, 0.5 / (RRF_K + rank))
        for definition_id, representation_id, rank, hit in hits:
            if not by_name and hybrid is not None:
                _add(
                    definition_id,
                    representation_id,
                    hit.fused_score,
                    lexical_rank=hit.lexical_rank,
                    lexical_score=hit.lexical_score,
                    dense_rank=hit.dense_rank,
                    dense_similarity=hit.dense_similarity,
                )
            elif hybrid is not None and rank is not None:
                _add(
                    definition_id,
                    representation_id,
                    1 / (RRF_K + rank),
                    dense_rank=rank,
                    dense_similarity=hit.dense_similarity,
                )
            elif hybrid is None:
                known = entries.get(definition_id, {})
                _add(
                    definition_id,
                    representation_id,
                    1 / (RRF_K + rank),
                    lexical_rank=known.get("lexical_rank", rank),
                    lexical_score=known.get("lexical_score", hit.score),
                )
        details = self._definitions(list(entries))
        ordered = sorted(entries.items(), key=lambda item: (-item[1]["fused_score"], item[0]))
        best: dict[tuple[str, str], tuple[int, int, dict[str, Any]]] = {}
        for definition_id, entry in ordered:
            found = details.get(definition_id)
            if found is None or found["source_file_name"] in scope.excluded:
                continue
            if only_near and found["source_file_name"] not in near:
                continue
            # One patent defines a part many times; its best wording speaks for it.
            place = (found["source_file_name"], normalize_search_key(found["element_name"]) or "")
            scores = {k: v for k, v in entry.items() if k != "representation_id"}
            best.setdefault(place, (definition_id, entry["representation_id"], {**found, **scores}))
        return list(best.values())

    def _search(
        self,
        *,
        query: SearchQuery,
        target: TargetElementContext,
        aliases: tuple[str, ...],
        runtime: Runtime,
        promotions: list[dict[str, Any]],
        top_k: int,
        scope: InventionScope,
        only_near: bool = False,
    ) -> ElementRetrieval:
        """Rank the corporate records, then add approved corporate memory.

        Patents that describe the invention itself are removed before any list is cut.

        An equal name is only a candidate: suitability still decides whether its technical
        function fits the current invention.
        """
        lexical, hybrid, _meta = runtime
        patent_rank = {p.file_name: p.rank for p in scope.selected}
        method = RetrievalMethod.HYBRID if hybrid is not None else RetrievalMethod.BM25
        wide = query.model_copy(update={"top_k": MAX_TOP_K})
        hits: list[tuple[int, int, int | None, Any]] = []
        if hybrid is not None:
            found_hits = hybrid.search(wide).hits
            hits = [(h.definition_id, h.representation_id, h.dense_rank, h) for h in found_hits]
        elif lexical is not None:
            hits = [
                (h.definition_id, h.representation_id, h.rank, h) for h in lexical.search(wide).hits
            ]
        searched = {
            "query": query,
            "aliases": aliases,
            "runtime": runtime,
            "scope": scope,
            "hits": hits,
        }
        name = query.element_name or target.element_name
        ranking = self._ranked(**searched, only_near=only_near)
        widened = False
        if scope.search_scope == "nearest" and scope.selected:
            near = [
                r
                for r in self._ranked(**searched, only_near=True)
                if same_kind(name, r[2]["element_name"])
            ][:_NEAR_PLACES]
            first = {r[0] for r in near}
            widened = not near
            ranking = [*near, *(r for r in ranking if r[0] not in first)]
        ranking = ranking[: max(top_k, RERANK_DEPTH) if self._reranker else top_k]

        keys = {normalize_search_key(name): "exact_name"}
        for alias in aliases:
            keys.setdefault(normalize_search_key(alias), "alias")
        info: dict[int, dict[str, Any]] = {
            definition_id: {
                **found,
                "match_kind": keys.get(normalize_search_key(found["element_name"]), "hybrid"),
                "selected_patent_rank": patent_rank.get(found["source_file_name"]),
            }
            for definition_id, _, found in ranking
        }
        order = [(d, r, method) for d, r, _ in ranking]

        similarities = [
            i["dense_similarity"] for i in info.values() if i.get("dense_similarity") is not None
        ]
        overlay_hits = self._overlay.search(
            query=query,
            promotions=promotions,
            gateway=self._gateway if hybrid is not None else None,
            model_key=self._model_key if hybrid is not None else None,
            min_similarity=min(similarities) if similarities else None,
            top_k=top_k,
        )
        for hit in overlay_hits:
            info[hit.overlay_id] = {
                "id": hit.overlay_id,
                "element_name": hit.canonical_term,
                "definition": hit.definition_text,
                "source_file_name": hit.source_label,
                "patent_title": f"Kurumsal Hafıza (v{hit.version_number})",
                "lexical_rank": hit.lexical_rank,
                "lexical_score": hit.lexical_score,
                "dense_rank": hit.dense_rank,
                "dense_similarity": hit.dense_similarity,
                "fused_score": hit.fused_score,
                "match_kind": "corporate_memory",
            }
            order.append((hit.overlay_id, hit.overlay_id, method))

        candidates = tuple(
            CandidateDefinitionContext(
                representation_id=representation_id,
                definition_id=definition_id,
                source_file_name=info[definition_id]["source_file_name"],
                element_name=info[definition_id]["element_name"],
                definition_text=info[definition_id]["definition"],
                retrieval_rank=rank,
                retrieval_method=hit_method,
            )
            for rank, (definition_id, representation_id, hit_method) in enumerate(order, start=1)
        )
        ranked = self._suitability.rerank(target, candidates)
        if self._reranker is not None and ranked:
            ranked = self._reread(query, ranked, info)
        ranked = ranked[:top_k]
        kept = {a.candidate.definition_id for a in ranked}

        name_key = normalize_search_key(target.element_name)
        same_name = [
            a
            for a in ranked
            if info[a.candidate.definition_id]["match_kind"] in ("exact_name", "alias")
            or normalize_search_key(a.candidate.element_name) == name_key
        ]
        if any(a.verdict in _SUITABLE for a in same_name):
            status: TermStatus = "corporate_exact"
        elif any(a.verdict in _SUITABLE for a in ranked):
            status = "corporate_suggested"
        elif same_name:
            status = "corporate_name_only"
        elif any(same_kind(name, a.candidate.element_name) for a in ranked):
            status = "corporate_suggested"
        else:
            status = "no_corporate_source"
        return ElementRetrieval(
            assessments=ranked,
            metadata_by_definition={k: v for k, v in info.items() if k in kept},
            term_status=status,
            widened=widened,
        )

    def _reread(
        self,
        query: SearchQuery,
        ranked: tuple[SuitabilityAssessment, ...],
        info: dict[int, dict[str, Any]],
    ) -> tuple[SuitabilityAssessment, ...]:
        """Reorder the best candidates with the cross-encoder; the verdicts stay as they are."""
        assert self._reranker is not None
        head = sorted(ranked, key=lambda a: a.candidate.retrieval_rank)[:RERANK_DEPTH]
        question = f"{query.element_name}: {query.technical_description}"
        texts = tuple(f"{a.candidate.element_name}: {a.candidate.definition_text}" for a in head)
        for assessment, score in zip(head, self._reranker.scores(question, texts), strict=True):
            info[assessment.candidate.definition_id]["rerank_score"] = round(score, 4)
        chosen = {a.candidate.definition_id for a in head}
        head.sort(key=lambda a: -info[a.candidate.definition_id]["rerank_score"])
        return (*head, *(a for a in ranked if a.candidate.definition_id not in chosen))
