"""Should the program search with another local embedding model? Nothing leaves this computer.

    ollama pull qwen3-embedding:4b
    python -m packages.evaluation.try_local_embeddings data/clean_definitions.csv data/inventor_questions.csv qwen3-embedding:4b

The questions are the ones of try_embeddings.py. Two things are measured for each model:
- meaning: only the vectors
- program: the search that the program really uses (words + vectors + its checks)

The program ignores texts below a similarity limit. Each model has its own scale, so a limit that is right for
Gemma is wrong for Qwen. The new limits let the same share of the table pass as Gemma's limits do.
With --save-questions only the vectors of the questions are written to data/embeddings/questions-<model>.npz,
so that the rules of the search can be compared later without a model.
The result is saved in data/local_embedding_trial.md. The vectors are kept, so a second run is fast.
"""

import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from packages.evaluation.inventor_search import right_answers
from packages.evaluation.try_embeddings import places, technical_questions
from packages.models.embeddings import GemmaEmbedder, QwenEmbedder
from packages.rag.corporate_search import CorporateSearch, RetrievalPolicy, normalize


def similarities(search: CorporateSearch, embedder, rows: list[int]) -> np.ndarray:
    """Similarity of 'name: definition' to the parts of all other patents, as the program asks it."""
    found = []
    for row in rows:
        item = search.table.iloc[row]
        others = (search.table["group"] != item["group"]).to_numpy()
        found.append((search.vectors @ embedder.query(f"{item['key']}: {item['definition']}"))[others])
    return np.concatenate(found)


def same_share(gemma: np.ndarray, other: np.ndarray, limit: float) -> float:
    """The limit that lets the same share of `other` pass as `limit` does for Gemma."""
    return round(float(np.quantile(other, 1 - (gemma >= limit).mean())), 2)


def program_places(search: CorporateSearch, questions: list) -> np.ndarray:
    """Place of the first right answer in the real search; 999 = not in the first ten."""
    row_of = {source: row for row, source in enumerate(search.table["source_id"])}
    result = []
    for text, right, left_out in questions:
        rows = [row_of[r.source_id] for r in search.search("", function=text, limit=10 + len(left_out))]
        rows = [row for row in rows if row not in left_out][:10]
        result.append(next((place for place, row in enumerate(rows, start=1) if row in right), 999))
    return np.array(result)


def save_questions(clean_table: str, question_file: str, embedders: list) -> None:
    """Every question alone, and with the name of the part, as the program asks it."""
    table = CorporateSearch(clean_table).table
    plain = pd.read_csv(question_file, dtype=str, keep_default_na=False)
    asked = [(normalize(q.answer_name), q.question) for q in plain.itertuples()]
    asked += [(table.at[row, "key"], text) for text, _, row in technical_questions(table)]
    texts = [text for name, question in asked for text in (question, f"{name}: {question}")]
    folder = Path(clean_table).with_name("embeddings")
    folder.mkdir(exist_ok=True)
    for embedder in embedders:
        file = folder / f"questions-{re.sub(r'[^A-Za-z0-9.]+', '-', embedder.name)}.npz"
        np.savez(file, texts=np.array(texts), vectors=np.stack([embedder.query(text) for text in texts]))
        print(f"Saved: {file}", flush=True)


def main(clean_table: str, question_file: str, models: list[str], embedders: list | None = None) -> None:
    embedders = embedders or [GemmaEmbedder(), *(QwenEmbedder(model) for model in models)]
    table = CorporateSearch(clean_table).table
    plain = pd.read_csv(question_file, dtype=str, keep_default_na=False)
    questions = [(q.question, set(np.flatnonzero(table["source_id"].isin(right_answers(table, q.answer_id)))), []) for q in plain.itertuples()]
    inventor = len(questions)
    technical = technical_questions(table)
    questions += [(text, right, np.flatnonzero(table["definition"] == table.at[row, "definition"]).tolist()) for text, right, row in technical]

    lines = ["# Local embedding trial", "", f"{inventor} inventor questions and {len(technical)} technical questions, right answer in the first 5.", "",
             "| Model | Inventor: meaning | program | Technical: meaning | program | limit | one question |", "|---|---|---|---|---|---|---|"]
    normal, gemma = RetrievalPolicy(), None
    for embedder in embedders:
        print(f"\n{embedder.name}: making the vectors (only the first time) ...", flush=True)
        began = time.time()
        search = CorporateSearch(clean_table, embedder)
        print(f"  ready after {(time.time() - began) / 60:.1f} minutes, asking {len(questions)} questions ...", flush=True)
        began = time.time()
        meaning = places(search.vectors, np.stack([embedder.query(text) for text, _, _ in questions]), questions)
        seconds = (time.time() - began) / len(questions)
        scale = similarities(search, embedder, [row for _, _, row in technical])
        if gemma is None:  # the first model is the one in use
            gemma = scale
        else:
            search.policy = RetrievalPolicy(min_similarity=same_share(gemma, scale, normal.min_similarity))
        program = program_places(search, questions)
        cells = [f"{(part <= 5).sum()} of {len(part)}" for place in (slice(0, inventor), slice(inventor, None)) for part in (meaning[place], program[place])]
        lines.append(f"| {embedder.name} | {' | '.join(cells)} | {search.policy.min_similarity} | {seconds:.2f} s |")
        Path(clean_table).with_name("local_embedding_trial.md").write_text("\n".join(lines), encoding="utf-8")
        print("  finished", flush=True)
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    given = [a for a in sys.argv[1:] if a != "--save-questions"]
    if len(given) < 3:
        sys.exit(__doc__)
    if "--save-questions" in sys.argv:
        save_questions(given[0], given[1], [GemmaEmbedder(), *(QwenEmbedder(model) for model in given[2:])])
    else:
        main(given[0], given[1], given[2:])
