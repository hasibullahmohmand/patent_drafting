"""Find how TUSAS defined a technical element in earlier patents.

Two searches run side by side:
- by words (BM25): records with exactly the same element name come first
- by meaning (vectors, optional): also finds the same part under another name

With both, the word search only adds records with exactly the same name; for the
rest meaning is better (40 questions in inventor language: 12 right against 3).
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from packages.models.embeddings import Embedder, cached_vectors
from packages.rag.clean_data import normalize, read_clean

BM25_K1 = 1.2  # how quickly repeated words stop adding score
BM25_B = 0.75  # how strongly long texts are penalised


@dataclass(frozen=True)
class CorporateRecord:
    """One earlier definition, with the information needed to trace it."""

    source_id: str  # P0257-R123 = patent P0257, row 123 of the Excel file
    patent: str
    title: str
    element_name: str
    definition: str
    same_name: bool
    score: float  # word score (BM25)
    similar_meaning: bool = False  # found by the vector search
    similarity: float = 0.0  # vector similarity, 1 = same meaning
    approved_memory: bool = False  # approved in this program, not from the Excel file


def remove_reference_numbers(text: str) -> str:
    """Drop old numerals such as '(10)'; they must not leak into a new patent."""
    text = re.sub(r"\s*\([^)]{1,25}\)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def stems(text: str) -> list[str]:
    """Approximate Turkish stemming: keep the first five letters of each word."""
    return [word[:5] for word in re.findall(r"\w+", normalize(text)) if len(word) > 1]


def take_turns(first: list[int], second: list[int]) -> list[int]:
    """Merge two rankings: 1st of each, then 2nd of each, without repeats."""
    merged = []
    for position in range(max(len(first), len(second))):
        merged += first[position : position + 1] + second[position : position + 1]
    return list(dict.fromkeys(merged))


class CorporateSearch:
    """Search the clean table made by packages.rag.clean_data.

    Without an embedder only words are compared.
    """

    def __init__(self, clean_table: str | Path, embedder: Embedder | None = None):
        table = read_clean(clean_table)
        elements = table.groupby("patent")["name_norm"].agg(set).to_dict()  # also from uninformative records
        table = table[~table["is_uninformative"]].reset_index(drop=True)
        table["source_id"] = table["patent"] + "-R" + table["excel_row"]
        table["key"] = table["name_norm"]
        table["definition"] = table["definition"].map(remove_reference_numbers)
        self.table = table
        documents = [
            " ".join([row.title, row.key, row.definition, *sorted(elements[row.patent] - {row.key})])
            for row in table.itertuples()
        ]
        self._build_index(documents)

        self._embedder = embedder
        if embedder is not None:
            meanings = [f"{row.key}: {row.definition}" for row in table.itertuples()]
            self.vectors = cached_vectors(embedder, meanings, Path(clean_table).with_suffix(".vectors.npz"))

    def _build_index(self, documents: list[str]) -> None:
        self._vectorizer = CountVectorizer(analyzer=stems)
        counts = self._vectorizer.fit_transform(documents).tocsr().astype(float)
        length = np.asarray(counts.sum(axis=1)).ravel()
        frequency = np.bincount(counts.indices, minlength=counts.shape[1])
        rarity = np.log(1 + (len(documents) - frequency + 0.5) / (frequency + 0.5))
        row = np.repeat(np.arange(counts.shape[0]), np.diff(counts.indptr))
        penalty = BM25_K1 * (1 - BM25_B + BM25_B * length[row] / length.mean())
        counts.data = counts.data * (BM25_K1 + 1) / (counts.data + penalty)
        self._index = (counts @ sp.diags(rarity)).tocsc()

    def search(
        self,
        element_name: str,
        title: str = "",
        other_elements: list[str] | None = None,
        exclude_patents: set[str] | None = None,
        limit: int = 5,
        function: str = "",
    ) -> list[CorporateRecord]:
        """Return the best earlier definitions.

        `function` says what the element does in the new invention.
        `exclude_patents` prevents leakage in tests: copies and siblings of these patents go too.
        """
        query = " ".join([title, element_name, function, *(other_elements or [])])
        words = (self._vectorizer.transform([query]) > 0).astype(float)
        scores = (self._index @ words.T).toarray().ravel()
        same_name = (self.table["key"] == normalize(element_name)).to_numpy()
        excluded = self.table["patent"].isin(exclude_patents or set())
        allowed = ~self.table["group"].isin(set(self.table["group"][excluded])).to_numpy()
        useful = allowed & (same_name | (scores > 0))

        order = np.lexsort((-scores, ~same_name))  # same name first, then higher score
        by_words = [int(i) for i in order if useful[i]][:limit]
        by_meaning = self.rank_by_meaning(element_name, function, allowed)[:limit]
        if by_meaning:
            by_words = [i for i in by_words if same_name[i]]
        chosen = take_turns(by_meaning, by_words)[:limit]
        return [
            CorporateRecord(
                source_id=self.table.at[i, "source_id"],
                patent=self.table.at[i, "patent"],
                title=self.table.at[i, "title"],
                element_name=self.table.at[i, "name"],
                definition=self.table.at[i, "definition"],
                same_name=bool(same_name[i]),
                score=round(float(scores[i]), 2),
                similar_meaning=i in by_meaning,
            )
            for i in chosen
        ]

    def rank_by_meaning(self, name: str, function: str, allowed: np.ndarray) -> list[int]:
        """Rows of the table, the most similar meaning first."""
        if self._embedder is None:
            return []
        query = ": ".join(part for part in (normalize(name), function) if part)
        similarity = self.vectors @ self._embedder.query(query)
        return [int(i) for i in np.argsort(-similarity, kind="stable") if allowed[i]]
