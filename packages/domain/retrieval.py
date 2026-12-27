"""Domain contracts for corporate knowledge retrieval."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from packages.domain.enums import (
    BM25Method,
    RetrievalMethod,
    SearchRepresentationType,
)
from packages.domain.raw_sources import (
    SHA256,
    NonEmptyString,
    PositiveInteger,
    RawSourceModel,
)

DEFAULT_TOP_K = 20
MAX_TOP_K = 100

TopK = Annotated[
    int,
    Field(ge=1, le=MAX_TOP_K),
]

PositiveScore = Annotated[
    float,
    Field(gt=0, allow_inf_nan=False),
]


class SearchQuery(RawSourceModel):
    """Structured query for corporate knowledge retrieval."""

    element_name: NonEmptyString | None = None

    technical_description: NonEmptyString

    context_terms: tuple[NonEmptyString, ...] = ()

    patent_title: NonEmptyString | None = None

    representation_type: SearchRepresentationType = (
        SearchRepresentationType.NAME_DEFINITION
    )

    top_k: TopK = DEFAULT_TOP_K

    @model_validator(mode="after")
    def validate_query(self) -> Self:
        values = (
            self.element_name,
            self.technical_description,
            self.patent_title,
            *self.context_terms,
        )

        for value in values:
            if value is None:
                continue

            if not value.strip():
                raise ValueError(
                    "Query fields cannot be blank."
                )

            if "\x00" in value:
                raise ValueError(
                    "Query fields cannot contain null characters."
                )

        if (
            self.representation_type
            != SearchRepresentationType.DEFINITION_ONLY
            and self.element_name is None
        ):
            raise ValueError(
                "Element name is required for B and C queries."
            )

        return self


class BM25Config(RawSourceModel):
    """Versioned BM25 algorithm configuration."""

    method: BM25Method = BM25Method.LUCENE

    k1: Annotated[
        float,
        Field(gt=0, allow_inf_nan=False),
    ] = 1.5

    b: Annotated[
        float,
        Field(ge=0, le=1, allow_inf_nan=False),
    ] = 0.75

    tokenizer_version: Literal["1"] = "1"

    index_version: Literal["1"] = "1"


class BM25IndexManifest(RawSourceModel):
    """Metadata identifying a persisted BM25 index."""

    source_import_id: PositiveInteger

    representation_type: SearchRepresentationType

    representation_version: NonEmptyString = "1"

    normalization_version: NonEmptyString = "1"

    quality_rule_version: NonEmptyString = "1"

    context_version: NonEmptyString = "1"

    config: BM25Config = Field(
        default_factory=BM25Config,
    )

    document_count: PositiveInteger

    corpus_fingerprint: SHA256

    index_fingerprint: SHA256

    library_version: NonEmptyString

    @model_validator(mode="after")
    def validate_versions(self) -> Self:
        versions = (
            self.representation_version,
            self.normalization_version,
            self.quality_rule_version,
            self.context_version,
            self.library_version,
        )

        for version in versions:
            if not version.strip():
                raise ValueError(
                    "Version cannot be blank."
                )

            if version != version.strip():
                raise ValueError(
                    "Version cannot contain surrounding whitespace."
                )

            if "\x00" in version:
                raise ValueError(
                    "Version cannot contain null characters."
                )

        return self


class LexicalSearchHit(RawSourceModel):
    """A ranked lexical retrieval candidate."""

    representation_id: PositiveInteger

    definition_id: PositiveInteger

    representation_type: SearchRepresentationType

    rank: PositiveInteger

    score: PositiveScore

    retrieval_method: Literal[
        RetrievalMethod.BM25
    ] = RetrievalMethod.BM25


class LexicalSearchResult(RawSourceModel):
    """Complete lexical retrieval response."""

    query: SearchQuery

    index_manifest: BM25IndexManifest

    query_tokens: tuple[NonEmptyString, ...]

    hits: tuple[LexicalSearchHit, ...] = ()

    @property
    def hit_count(self) -> int:
        return len(self.hits)

    @property
    def has_hits(self) -> bool:
        return bool(self.hits)

    @model_validator(mode="after")
    def validate_results(self) -> Self:
        if (
            self.query.representation_type
            != self.index_manifest.representation_type
        ):
            raise ValueError(
                "Query and index representation types differ."
            )

        if len(self.hits) > self.query.top_k:
            raise ValueError(
                "Result exceeds requested top_k."
            )

        if len(self.hits) > self.index_manifest.document_count:
            raise ValueError(
                "Result exceeds corpus document count."
            )

        if not self.query_tokens and self.hits:
            raise ValueError(
                "Empty token query cannot produce hits."
            )

        representation_ids = set()
        definition_ids = set()

        previous_hit = None

        for expected_rank, hit in enumerate(
            self.hits,
            start=1,
        ):
            if hit.rank != expected_rank:
                raise ValueError(
                    "Hit ranks must be sequential."
                )

            if (
                hit.representation_type
                != self.query.representation_type
            ):
                raise ValueError(
                    "Unexpected hit representation type."
                )

            if hit.representation_id in representation_ids:
                raise ValueError(
                    "Duplicate representation in search results."
                )

            if hit.definition_id in definition_ids:
                raise ValueError(
                    "Duplicate definition in search results."
                )

            if previous_hit is not None:
                if hit.score > previous_hit.score:
                    raise ValueError(
                        "Hits must be ordered by descending score."
                    )

                if (
                    hit.score == previous_hit.score
                    and hit.representation_id
                    < previous_hit.representation_id
                ):
                    raise ValueError(
                        "Invalid deterministic tie ordering."
                    )

            representation_ids.add(
                hit.representation_id
            )

            definition_ids.add(
                hit.definition_id
            )

            previous_hit = hit

        return self
