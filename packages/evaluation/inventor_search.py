"""Ask the 40 questions in inventor language and count how often the search is right.

Usage (from the repository root, Ollama must be running):
    python -m packages.evaluation.inventor_search data/clean_definitions.csv data/inventor_questions.csv
"""

import sys

import numpy as np
import pandas as pd

from packages.models.embeddings import GemmaEmbedder
from packages.rag.corporate_search import CorporateSearch


def right_answers(table: pd.DataFrame, answer_id: str) -> set[str]:
    """Every definition of the same element in the same patent, and identical texts elsewhere."""
    answer = table[table["id"] == answer_id].iloc[0]
    same_element = (table["group"] == answer["group"]) & (table["key"] == answer["key"])
    return set(table["source_id"][same_element | (table["definition"] == answer["definition"])])


def main(clean_table: str, question_file: str) -> None:
    questions = pd.read_csv(question_file, dtype=str, keep_default_na=False)
    words = CorporateSearch(clean_table)
    both = CorporateSearch(clean_table, GemmaEmbedder())
    everything = np.ones(len(both.table), dtype=bool)

    counts = {"words (BM25)": [0, 0], "meaning (Gemma)": [0, 0], "both in turns": [0, 0]}
    for question in questions.itertuples():
        answers = right_answers(both.table, question.answer_id)
        by_meaning = both.rank_by_meaning("", question.question, everything)[:10]
        found = {
            "words (BM25)": [r.source_id for r in words.search("", function=question.question, limit=10)],
            "meaning (Gemma)": both.table["source_id"].iloc[by_meaning].tolist(),
            "both in turns": [r.source_id for r in both.search("", function=question.question, limit=10)],
        }
        for method, ids in found.items():
            counts[method][0] += bool(answers & set(ids[:5]))
            counts[method][1] += bool(answers & set(ids))

    print(f"Right answer found for how many of {len(questions)} questions?")
    print(f"{'':18s}{'first 5':>8s}{'first 10':>10s}")
    for method, (five, ten) in counts.items():
        print(f"{method:18s}{five:8d}{ten:10d}")

    print("\nSynonym check: 'aktüatör' that moves a control surface")
    for record in both.search("aktüatör", function="kontrol yüzeyini hareket ettiren"):
        how = "meaning" if record.similar_meaning else "words"
        print(f"  [{record.source_id}] {how:8s}{record.element_name}: {record.definition[:90]}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
