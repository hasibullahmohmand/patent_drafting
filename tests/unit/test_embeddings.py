import numpy as np

from packages.models.embeddings import BATCH_SIZE, GemmaEmbedder


class FakeOllama:
    def __init__(self):
        self.batches = []

    def embed_documents(self, texts):
        self.batches.append(texts)
        return [[3.0, 4.0]] * len(texts)


def test_vectors_have_length_one():
    assert np.allclose(GemmaEmbedder(FakeOllama()).query("mil"), [0.6, 0.8])


def test_documents_and_queries_get_their_own_prefix():
    ollama = FakeOllama()
    embedder = GemmaEmbedder(ollama)
    embedder.documents(["dönen mil"])
    embedder.query("mil")
    assert ollama.batches == [["title: none | text: dönen mil"], ["task: search result | query: mil"]]


def test_many_texts_are_sent_in_batches():
    ollama = FakeOllama()
    vectors = GemmaEmbedder(ollama).documents(["mil"] * (BATCH_SIZE + 1))
    assert len(vectors) == BATCH_SIZE + 1
    assert [len(batch) for batch in ollama.batches] == [BATCH_SIZE, 1]
