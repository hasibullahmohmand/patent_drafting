import numpy as np

from packages.models.embeddings import BATCH_SIZE, GEMMA, GemmaEmbedder, QwenEmbedder, get_embedder, vector_file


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


def test_qwen_keeps_the_first_768_numbers_and_its_own_prefix():
    class Long(FakeOllama):
        def embed_documents(self, texts):
            self.batches.append(texts)
            return [[1.0] * 768 + [5.0] * 1792] * len(texts)

    ollama = Long()
    embedder = QwenEmbedder(client=ollama)
    vector = embedder.query("mil")
    assert vector.shape == (768,) and np.isclose(np.linalg.norm(vector), 1)
    embedder.documents(["dönen mil"])
    assert ollama.batches[0][0].startswith("Instruct:") and ollama.batches[1] == ["dönen mil"]


def test_each_model_has_its_own_vector_file():
    assert vector_file("data/clean.csv", GemmaEmbedder(FakeOllama())).name == "clean.vectors.npz"
    assert vector_file("data/clean.csv", QwenEmbedder(client=FakeOllama())).name == "clean.qwen3-embedding-4b.vectors.npz"


def test_program_model_is_chosen_by_its_name():
    assert isinstance(get_embedder("qwen3-embedding:4b"), QwenEmbedder)
    assert type(get_embedder(GEMMA)) is GemmaEmbedder


def test_same_question_is_calculated_once():
    ollama = FakeOllama()
    embedder = QwenEmbedder(client=ollama)
    assert np.allclose(embedder.query("mil"), embedder.query("mil")) and len(ollama.batches) == 1
