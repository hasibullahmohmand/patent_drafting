"""Find how TUSAS defined a technical element in earlier patents.

Rule: records with exactly the same element name come first; the patent
context (title and other elements) only decides the order among them.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

COLUMNS = ["reference", "name", "definition", "position", "title", "file", "all_elements"]
BM25_K1 = 1.2  # how quickly repeated words stop adding score
BM25_B = 0.75  # how strongly long texts are penalised


@dataclass(frozen=True)
class CorporateRecord:
    """One definition from the workbook, with the information needed to trace it."""

    source_id: str
    patent: str
    title: str
    element_name: str
    definition: str
    same_name: bool
    score: float


def normalize(text: str) -> str:
    """Turkish-aware lowercasing and whitespace cleanup."""
    text = text.replace("İ", "i").replace("I", "ı").lower()
    return re.sub(r"\s+", " ", text).strip()


def remove_reference_numbers(text: str) -> str:
    """Drop old numerals such as '(10)'; they must not leak into a new patent."""
    text = re.sub(r"\s*\([^)]{1,25}\)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def stems(text: str) -> list[str]:
    """Approximate Turkish stemming: keep the first five letters of each word."""
    return [word[:5] for word in re.findall(r"\w+", normalize(text)) if len(word) > 1]


def says_something(name: str, definition: str) -> bool:
    """False for records such as 'Bir gövde', which only repeat the element name."""
    empty_words = {"bir", "en", "az", "adet"}
    return bool(set(stems(definition)) - set(stems(name)) - empty_words)


class CorporateSearch:
    """BM25 search over the corporate workbook."""

    def __init__(self, workbook: str | Path):
        table = pd.read_excel(workbook, dtype=str)
        table.columns = COLUMNS
        table["source_id"] = table["file"].str.extract(r"(P\d+)")[0] + "-R" + (table.index + 2).astype(str)
        table = table.dropna(subset=["definition"])
        table["patent"] = table["file"].str.extract(r"(P\d+)")[0]
        table["key"] = table["name"].map(normalize)
        table = table.drop_duplicates(["file", "key", "definition"]).reset_index(drop=True)
        table["definition"] = table["definition"].map(remove_reference_numbers)

        elements = table.groupby("patent")["key"].agg(set).to_dict()  # before dropping empty records
        informative = [says_something(n, d) for n, d in zip(table["key"], table["definition"])]
        table = table[informative].reset_index(drop=True)
        self.table = table
        documents = [
            " ".join([row.title, row.key, row.definition, *sorted(elements[row.patent] - {row.key})])
            for row in table.itertuples()
        ]
        self._build_index(documents)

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
    ) -> list[CorporateRecord]:
        """Return the best earlier definitions. `exclude_patents` prevents leakage in tests."""
        query = " ".join([title, element_name, *(other_elements or [])])
        words = (self._vectorizer.transform([query]) > 0).astype(float)
        scores = (self._index @ words.T).toarray().ravel()
        same_name = (self.table["key"] == normalize(element_name)).to_numpy()
        allowed = ~self.table["patent"].isin(exclude_patents or set()).to_numpy()
        useful = allowed & (same_name | (scores > 0))

        order = np.lexsort((-scores, ~same_name))  # same name first, then higher score
        chosen = [i for i in order if useful[i]][:limit]
        return [
            CorporateRecord(
                source_id=self.table.at[i, "source_id"],
                patent=self.table.at[i, "patent"],
                title=self.table.at[i, "title"],
                element_name=self.table.at[i, "name"],
                definition=self.table.at[i, "definition"],
                same_name=bool(same_name[i]),
                score=round(float(scores[i]), 2),
            )
            for i in chosen
        ]
