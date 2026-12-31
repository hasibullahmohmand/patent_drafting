"""Exercise the API retrieval adapter without credentials, Ollama or a live database."""

from copy import deepcopy

import numpy as np

from patent_api.repositories.corporate import DatabaseSearch


class Embedder:
    def query(self, text):
        return np.array([0.0, 1.0] if "toz" in text else [1.0, 0.0], dtype=np.float32)


class Result:
    def __init__(self, rows):
        self.rows = rows

    def fetchall(self):
        return deepcopy(self.rows)

    def fetchone(self):
        return self.rows[0]


class Pool:
    def __init__(self):
        self.version = 0
        self.corpus_reads = 0
        self.memory = []
        self.aliases = []
        self.rows = [
            dict(source_id="P1-R2", patent="P1", title="montaj fikstürü", name="lazer",
                 definition="parçaları hizalayan lazer", group="P1", all_elements="lazer, fikstür",
                 embedding=np.array([1.0, 0.0]), approved_memory=False),
            dict(source_id="P2-R2", patent="P2", title="eklemeli imalat", name="lazer",
                 definition="metal tozunu eriten lazer", group="P2", all_elements="lazer, toz haznesi",
                 embedding=np.array([0.0, 1.0]), approved_memory=False),
        ]

    def connection(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def execute(self, query):
        if "FROM approved_definitions" in query:
            return Result(self.memory)
        if "FROM term_aliases" in query:
            return Result(self.aliases)
        if "FROM corpus_revision" in query:
            return Result([{"version": self.version}])
        if "FROM definitions" in query:
            self.corpus_reads += 1
            return Result(self.rows)
        raise AssertionError(query)


def test_api_context_disambiguates_same_name_and_keeps_exclusions():
    search = DatabaseSearch(Pool(), Embedder())
    assert search.search("lazer", title="montaj fikstürü", other_elements=["fikstür"])[0].patent == "P1"
    assert search.search("lazer", title="eklemeli imalat", other_elements=["toz haznesi"])[0].patent == "P2"
    assert search.search("lazer", function="metal tozunu eriten", exclude_patents={"P2"}) == []


def test_api_refreshes_imports_memory_and_approved_aliases_without_restart():
    pool = Pool()
    search = DatabaseSearch(pool, Embedder())
    assert search.search("lazer")
    search.search("lazer")
    assert pool.corpus_reads == 1
    pool.version += 1
    search.search("lazer")
    assert pool.corpus_reads == 2
    pool.memory = [dict(pool.rows[0], source_id="HAFIZA-1", patent="HAFIZA-project", group="HAFIZA-project", approved_memory=True)]
    assert any(r.approved_memory for r in search.search("lazer"))
    pool.aliases = [{"alias": "ışık kaynağı", "canonical": "lazer"}]
    assert any(r.match_kind == "synonym" for r in search.search("ışık kaynağı"))


def test_empty_corpus_returns_no_corporate_match():
    pool = Pool()
    pool.rows = []
    assert DatabaseSearch(pool, Embedder()).search("bilinmeyen parça") == []
