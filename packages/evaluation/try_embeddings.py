"""Which embedding model finds the right corporate definition best?

    python -m packages.evaluation.try_embeddings data/clean_definitions.csv data/inventor_questions.csv

Only the public Excel file and invented questions are sent to the cloud models. Two tests, meaning search only:

1. inventor: 40 questions in the plain words of an inventor. They were written by an AI and no expert has
   approved them, so a difference of one or two questions can be chance.
2. technical: 200 definitions without the name of their part. Is another definition of the same part found?
   These are the experts' own words, so it shows the opposite kind of language.

"only this / only Gemma" counts the questions of both tests (first 5) that one model answers and the other does not.
The vectors are kept in data/embeddings/, so a second run costs nothing. Other models can be given as arguments.
"""

import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from packages.evaluation.inventor_search import right_answers
from packages.models.embeddings import GemmaEmbedder, cached_vectors
from packages.rag.corporate_search import CorporateSearch, normalize

LOCAL = "EmbeddingGemma 2 (this computer)"
CLOUD = ["qwen/qwen3-embedding-8b", "qwen/qwen3-embedding-4b", "baai/bge-m3",
         "openai/text-embedding-3-large", "google/gemini-embedding-2", "mongodb/voyage-4-large"]
TECHNICAL = 200
BATCH = 96
PAUSE = 4.0  # seconds; a new OpenRouter account may ask one model 20 times per minute
QWEN_TASK = "Instruct: Given a description of a machine part, retrieve the definition of that part\nQuery: "


class CloudEmbedder:
    """An embedding model of OpenRouter. Only for public text."""

    def __init__(self, name: str, client: OpenAI, pause: float = PAUSE):
        self.name, self._client, self._pause = name, client, pause

    def _encode(self, texts: list[str], kind: str) -> np.ndarray:
        knows_kind = not self.name.startswith(("qwen/", "openai/", "baai/"))  # these get a prefix or nothing
        vectors = []
        for start in range(0, len(texts), BATCH):
            began = time.time()
            answer = self._client.embeddings.create(
                model=self.name, input=texts[start : start + BATCH], encoding_format="float",
                extra_body={"input_type": kind} if knows_kind else {})
            vectors += [item.embedding for item in sorted(answer.data, key=lambda item: item.index)]
            time.sleep(max(0.0, self._pause - (time.time() - began)))
        if len(vectors) != len(texts):
            raise ValueError(f"{len(texts)} texts, but {len(vectors)} vectors")
        matrix = np.asarray(vectors, dtype=np.float32)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    def documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, "search_document")

    def queries(self, texts: list[str]) -> np.ndarray:
        prefix = QWEN_TASK if self.name.startswith("qwen/") else ""
        return self._encode([prefix + text for text in texts], "search_query")


def technical_questions(table: pd.DataFrame) -> list[tuple[str, set[int], int]]:
    """[(definition without the name of the part, rows with a right answer, own row)]"""
    questions = []
    for row in np.random.default_rng(1).permutation(len(table)):
        item = table.iloc[row]
        same = (table["group"] == item["group"]) & (table["key"] == item["key"]) & (table["definition"] != item["definition"])
        text = re.sub(rf"\b{re.escape(item['key'])}\w*", " ", normalize(item["definition"]))
        text = re.sub(r"\s+", " ", text).strip()
        if same.any() and len(text) > 40:
            questions.append((text, set(np.flatnonzero(same)), int(row)))
        if len(questions) == TECHNICAL:
            break
    return questions


def first_right(similarity: np.ndarray, right: set[int], leave_out: list[int]) -> int:
    """Place of the first right answer, 1 is best."""
    similarity = similarity.copy()
    similarity[leave_out] = -2
    best = max(similarity[list(right)])
    return int((similarity > best).sum()) + 1


def places(documents: np.ndarray, asked: np.ndarray, questions: list[tuple[str, set[int], list[int]]]) -> np.ndarray:
    return np.array([first_right(documents @ vector, right, out) for vector, (_, right, out) in zip(asked, questions)])


def main(clean_table: str, question_file: str, models: list[str], client: OpenAI | None = None, local=None) -> None:
    table = CorporateSearch(clean_table).table
    texts = [f"{row.key}: {row.definition}" for row in table.itertuples()]
    plain = pd.read_csv(question_file, dtype=str, keep_default_na=False)
    questions = [(q.question, set(np.flatnonzero(table["source_id"].isin(right_answers(table, q.answer_id)))), []) for q in plain.itertuples()]
    inventor = len(questions)
    for text, right, row in technical_questions(table):
        identical = np.flatnonzero(table["definition"] == table.at[row, "definition"]).tolist()  # copies would be too easy
        questions.append((text, right, identical))
    asked = [text for text, _, _ in questions]

    local = local or GemmaEmbedder()
    print(f"{LOCAL} ...", flush=True)
    gemma = places(cached_vectors(local, texts, Path(clean_table).with_suffix(".vectors.npz")), np.stack([local.query(t) for t in asked]), questions)
    if client is None:
        load_dotenv()
        client = OpenAI(base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"), api_key=os.environ["OPENROUTER_API_KEY"],
                        max_retries=6, timeout=120)
    folder = Path(clean_table).with_name("embeddings")
    folder.mkdir(exist_ok=True)

    def run(model: str) -> np.ndarray | str:
        try:
            embedder = CloudEmbedder(model, client)
            queries = embedder.queries(asked)  # first, so a wrong name fails at once
            result = places(cached_vectors(embedder, texts, folder / f"{re.sub(r'[^A-Za-z0-9.]+', '-', model)}.npz"), queries, questions)
        except Exception as error:  # one model must not stop the others
            print(f"  STOPPED {model}: {str(error).splitlines()[0][:200]}", flush=True)
            return str(error).splitlines()[0][:120].replace("|", "/")
        print(f"  finished: {model}", flush=True)
        return result

    print(f"{len(models)} cloud models at the same time, about {len(texts) / BATCH * PAUSE / 60:.0f} minutes ...", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, len(models))) as pool:
        results = dict(zip(models, pool.map(run, models)))

    lines = ["# Embedding trial", "", f"{len(texts)} definitions, {inventor} inventor questions, {len(questions) - inventor} technical questions.", "",
             "| Model | Inventor first 1 | first 5 | first 10 | Technical first 1 | first 5 | first 10 | only this / only Gemma |",
             "|---|---|---|---|---|---|---|---|"]
    for model, place in {LOCAL: gemma, **results}.items():
        if isinstance(place, str):
            lines.append(f"| {model} | stopped: {place} | | | | | | |")
            continue
        parts = (place[:inventor], place[inventor:])
        numbers = [f"{(part <= n).sum()} of {len(part)}" for part in parts for n in (1, 5, 10)]
        only = f"{((place <= 5) & (gemma > 5)).sum()} / {((place > 5) & (gemma <= 5)).sum()}"
        lines.append(f"| {model} | {' | '.join(numbers)} | {'-' if model == LOCAL else only} |")
    Path(clean_table).with_name("embedding_trial.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or CLOUD)
