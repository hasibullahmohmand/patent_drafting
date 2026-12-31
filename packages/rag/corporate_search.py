"""Shared corporate retrieval: approved terms, contextual BM25, dense search and RRF.

Term matches are preferred only when suitable for the current function. Weak dense
neighbours are rejected instead of being presented as a corporate match.
"""

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from packages.models.embeddings import Embedder, cached_vectors, vector_file
from packages.rag.clean_data import normalize, read_clean

BM25_K1 = 1.2  # how quickly repeated words stop adding score
BM25_B = 0.75  # how strongly long texts are penalised


@dataclass(frozen=True)
class RetrievalPolicy:
    """Conservative starting thresholds, not calibrated correctness probabilities.

    Tune these on expert-labelled, held-out queries before reporting retrieval quality.
    RRF scores are used only for ordering, never as a confidence threshold.
    """

    min_similarity: float = 0.65  # depends on the embedding model
    min_function_overlap: float = 0.2
    candidate_depth: int = 100


FUNCTION_STOP = set("bir en az ve veya ile için gibi göre olan olarak bulunan sağlayan kullanılan edilen eden yapmak işlevi belirtilmemiş".split())


def content_words(text: str) -> set[str]:
    return {word[:5] for word in re.findall(r"\w+", normalize(text))
            if len(word) >= 3 and word not in FUNCTION_STOP}


def same_word(one: str, other: str) -> bool:
    """Equal, or two spellings of one long word: 'muhafaza' and 'mahfaza'. Short words such as 'kanat' and 'kanal' differ."""
    return one == other or min(len(one), len(other)) >= 7 and SequenceMatcher(None, one, other).ratio() >= 0.8


@lru_cache(maxsize=50_000)
def name_words(name: str) -> tuple[str, ...]:
    """The words of a name; the last one without its possessive ending: 'kilit somunu' -> ('kilit', 'somun')."""
    found = re.findall(r"\w+", normalize(name))
    if len(found) > 1:
        last = re.sub(r"(?<=\w{3})s?[ıiuü]$", "", found[-1])
        found[-1] = last[:-1] + {"ğ": "k", "b": "p", "c": "ç", "d": "t"}.get(last[-1], last[-1]) if last != found[-1] else last
    return tuple(found)


def name_distance(one: str, other: str) -> int:
    """0: the same name in another spelling, 1: the same kind of part ('ana muhafaza', 'birinci mahfaza'), 2: another name."""
    first, second = name_words(one), name_words(other)
    if not first or not second or not same_word(first[-1], second[-1]):
        return 2
    return 0 if len(first) == len(second) and all(map(same_word, first, second)) else 1


def reciprocal_rank_fusion(*rankings: list[int], k: int = 60) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, row in enumerate(dict.fromkeys(ranking), start=1):
            scores[row] = scores.get(row, 0.0) + 1 / (k + rank)
    return scores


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
    match_kind: str = ""  # exact, synonym, hybrid or lexical; all remain expert-reviewed candidates
    function_overlap: float = 0.0
    rank_score: float = 0.0
    related_name: bool = False  # clearly the same kind of part, see name_distance


def remove_reference_numbers(text: str) -> str:
    """Drop old numerals such as '(10)'; they must not leak into a new patent."""
    text = re.sub(r"\s*\((?:\d+[a-zA-Z]?|[A-Zİ]|[IVX]+)(?:\s*[,;]\s*(?:\d+[a-zA-Z]?|[A-Zİ]|[IVX]+))*\)", "", text)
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

    def __init__(self, clean_table: str | Path, embedder: Embedder | None = None,
                 *, policy: RetrievalPolicy | None = None, synonyms: dict[str, str] | None = None):
        table = read_clean(clean_table)
        table = table[~table["is_uninformative"]].reset_index(drop=True)
        table["source_id"] = table["patent"] + "-R" + table["excel_row"]
        self._prepare(table, embedder, policy, synonyms)
        if embedder is not None and len(table):
            meanings = [f"{row.key}: {row.definition}" for row in self.table.itertuples()]
            self.vectors = cached_vectors(embedder, meanings, vector_file(clean_table, embedder))

    @classmethod
    def from_records(cls, rows: list[dict], embedder: Embedder | None = None,
                     *, policy: RetrievalPolicy | None = None, synonyms: dict[str, str] | None = None):
        """Use the same ranking for database and file records; never re-encode the corpus."""
        instance = cls.__new__(cls)
        table = pd.DataFrame(rows)
        if table.empty:
            table = pd.DataFrame(columns=["source_id", "patent", "title", "name", "definition", "group", "all_elements"])
        instance._prepare(table, embedder, policy, synonyms)
        if embedder is not None and len(table):
            instance.vectors = np.asarray([v.to_numpy() if hasattr(v, "to_numpy") else v
                                           for v in table["embedding"]], dtype=np.float32)
        return instance

    def _prepare(self, table, embedder, policy, synonyms) -> None:
        self.policy = policy or RetrievalPolicy(min_similarity=getattr(embedder, "min_similarity", RetrievalPolicy.min_similarity))
        self.synonyms = {normalize(k): normalize(v) for k, v in (synonyms or {}).items()}
        table = table.copy().reset_index(drop=True)
        if "name_norm" not in table:
            table["name_norm"] = table["name"].map(normalize)
        table["key"] = table["name_norm"]
        table["definition"] = table["definition"].map(remove_reference_numbers)
        self.table = table
        documents = [
            " ".join([row.key, row.key, row.definition, row.title, str(row.all_elements)])
            for row in table.itertuples()
        ]
        self._build_index(documents) if documents else None
        self._embedder = embedder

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
        only_patents: set[str] | None = None,
    ) -> list[CorporateRecord]:
        """Return the best earlier definitions, from all patents or `only_patents`.

        `function` says what the element does in the new invention.
        `exclude_patents` prevents leakage in tests: copies and siblings of these patents go too.
        """
        if limit <= 0 or self.table.empty:
            return []
        query = " ".join([element_name, function, title, *(other_elements or [])])
        words = (self._vectorizer.transform([query]) > 0).astype(float)
        scores = (self._index @ words.T).toarray().ravel()
        same_name = (self.table["key"] == normalize(element_name)).to_numpy()
        canonical = self.synonyms.get(normalize(element_name), normalize(element_name))
        same_term = (self.table["key"].map(lambda n: self.synonyms.get(n, n)) == canonical).to_numpy()
        excluded = self.table["patent"].isin(exclude_patents or set())
        allowed = ~self.table["group"].isin(set(self.table["group"][excluded])).to_numpy()
        if only_patents is not None:
            allowed &= self.table["patent"].isin(only_patents).to_numpy()
        depth = self.policy.candidate_depth
        by_words = [int(i) for i in np.argsort(-scores, kind="stable") if allowed[i] and scores[i] > 0][:depth]
        similarities = ranking = np.zeros(len(self.table))
        if self._embedder is not None:
            identity_query = ": ".join(part for part in (normalize(element_name), function) if part)
            similarities = self.vectors @ self._embedder.query(identity_query)
            # Without a function only the title and the other parts can tell two parts with the same name apart.
            ranking = similarities if function or query.strip() == identity_query else self.vectors @ self._embedder.query(query)
        by_meaning = [int(i) for i in np.argsort(-ranking, kind="stable")
                      if allowed[i] and similarities[i] >= self.policy.min_similarity][:depth] if self._embedder else []
        function_words = content_words(function) - content_words(element_name)
        overlap = [len(function_words & content_words(d)) / len(function_words) if function_words else 0.0
                   for d in self.table["definition"]]

        def eligible(i: int) -> bool:
            if not allowed[i]:
                return False
            supported_function = not function_words or overlap[i] >= self.policy.min_function_overlap
            # An inventor uses other words than the patents, so common words are not required if the meaning is close.
            close = self._embedder is not None and similarities[i] >= self.policy.min_similarity
            if same_term[i]:
                return supported_function or close
            if self._embedder is not None:
                return close
            # Other parts or a shared title cannot alone identify the requested element.
            name_overlap = content_words(element_name) & content_words(self.table.at[i, "name"])
            return scores[i] > 0 and (bool(function_words) and overlap[i] >= self.policy.min_function_overlap or
                                     bool(name_overlap) and supported_function)

        by_term = [i for i in by_words if same_term[i]]
        by_term += [int(i) for i in np.flatnonzero(same_term & allowed) if int(i) not in by_term]
        # Meaning counts twice: in the trial with 240 questions this found the most right answers.
        fused = reciprocal_rank_fusion(by_words, by_meaning, by_meaning, by_term)
        # A matching name is preferred only after its function has passed the suitability gate.
        by_common_words = self._embedder is None or not function  # then the vectors say nothing about the function
        distance = {i: 0 if same_term[i] else name_distance(element_name, self.table.at[i, "key"]) for i in fused}
        chosen = sorted((i for i in fused if eligible(i)), key=lambda i: (
            not same_term[i], distance[i], -overlap[i] if by_common_words else 0, -scores[i] if by_common_words and same_term[i] else 0,
            -fused[i], -scores[i], self.table.at[i, "source_id"]))[:limit]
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
                similarity=round(float(similarities[i]), 4),
                approved_memory=bool(self.table.at[i, "approved_memory"]) if "approved_memory" in self.table else False,
                match_kind="exact" if same_name[i] else "synonym" if same_term[i] else "hybrid" if self._embedder else "lexical",
                function_overlap=round(overlap[i], 4),
                rank_score=round(fused[i], 6),
                related_name=distance[i] < 2,
            )
            for i in chosen
        ]

    def names_in_use(self, names: list[str], min_patents: int) -> set[str]:
        """Which of the names are used in at least so many patents?"""
        patents = self.table.groupby("key")["patent"].nunique()
        return {name for name in names if patents.get(normalize(name), 0) >= min_patents}

    def rank_by_meaning(self, name: str, function: str, allowed: np.ndarray) -> list[int]:
        """Rows of the table, the most similar meaning first."""
        if self._embedder is None:
            return []
        query = ": ".join(part for part in (normalize(name), function) if part)
        similarity = self.vectors @ self._embedder.query(query)
        return [int(i) for i in np.argsort(-similarity, kind="stable") if allowed[i]]
