"""R3 dense retrieval with cached, batched definition embeddings.

Why this module exists
----------------------
Dense retrieval tests whether semantic similarity finds reusable definitions that do not share
words with the query. Each model is used with its documented encoding convention:

* ``BAAI/bge-m3`` (dense mode): no instruction prefix for queries or passages; L2-normalised
  CLS embeddings; cosine similarity (model card, FlagEmbedding docs).
* ``intfloat/multilingual-e5-base``: ``"query: "`` / ``"passage: "`` prefixes; mean pooling;
  L2-normalised (model card). Omitting the prefixes is documented to degrade quality.

Corpus embeddings are cached as ``.npy`` under a ``data/`` directory, keyed by model id, prefix
convention and a hash of the indexed texts, so re-runs (local or Colab) do not re-encode.
The index is an exact in-memory cosine search (9k vectors; no vector database needed).
Heavy imports (torch, transformers) happen only when an encoder is created. sentence-transformers is
not used: it pulls in scikit-learn, whose DLLs can be blocked by Windows application-control policies.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from rag.retrieval.lexical import Allowed, Ranked


@dataclass(frozen=True)
class EncoderSpec:
    model_id: str
    query_prefix: str = ""
    passage_prefix: str = ""
    pooling: str = "cls"  # "cls" (bge-m3 dense) or "mean" (e5)
    max_seq_length: int = 512


ENCODER_SPECS = {
    "BAAI/bge-m3": EncoderSpec("BAAI/bge-m3", pooling="cls"),
    "intfloat/multilingual-e5-base": EncoderSpec("intfloat/multilingual-e5-base", "query: ", "passage: ", pooling="mean"),
}


def texts_fingerprint(texts: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for t in texts:
        digest.update(t.encode("utf-8"))
        digest.update(b"\x1f")
    return digest.hexdigest()[:16]


class DenseEncoder:
    """Plain ``transformers`` encoder (no sentence-transformers/scikit-learn dependency).

    Texts are length-sorted into batches (less padding) and returned in input order.
    """

    def __init__(self, spec: EncoderSpec, *, device: str | None = None, batch_size: int = 32, fp16: bool | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.spec = spec
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model_id)
        self.model = AutoModel.from_pretrained(spec.model_id).to(self.device).eval()
        use_fp16 = fp16 if fp16 is not None else self.device == "cuda"
        if use_fp16:
            self.model.half()
        self.fp16 = use_fp16

    def encode(self, texts: Sequence[str], *, is_query: bool) -> np.ndarray:
        torch = self.torch
        prefix = self.spec.query_prefix if is_query else self.spec.passage_prefix
        # Legacy-encoded source text can contain lone surrogates, which fast tokenizers reject.
        items = [(prefix + t).encode("utf-8", "replace").decode("utf-8") for t in texts]
        order = sorted(range(len(items)), key=lambda i: len(items[i]))
        out = np.zeros((len(items), self.model.config.hidden_size), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                idx = order[start : start + self.batch_size]
                batch = self.tokenizer(
                    [items[i] for i in idx], padding=True, truncation=True,
                    max_length=self.spec.max_seq_length, return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**batch).last_hidden_state
                if self.spec.pooling == "mean":
                    mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                else:
                    pooled = hidden[:, 0]
                pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
                out[idx] = pooled.cpu().numpy()
        return out


def load_or_build_embeddings(encoder: DenseEncoder, texts: Sequence[str], cache_dir: Path) -> tuple[np.ndarray, dict]:
    spec = encoder.spec
    key = f"{spec.model_id.replace('/', '__')}__{texts_fingerprint(texts)}__p{hashlib.sha1(spec.passage_prefix.encode()).hexdigest()[:6]}"
    vec_path, meta_path = cache_dir / f"{key}.npy", cache_dir / f"{key}.json"
    if vec_path.exists() and meta_path.exists():
        return np.load(vec_path), json.loads(meta_path.read_text(encoding="utf-8")) | {"cache_hit": True}
    cache_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    vectors = encoder.encode(texts, is_query=False)
    meta = {
        "model_id": spec.model_id,
        "passage_prefix": spec.passage_prefix,
        "query_prefix": spec.query_prefix,
        "max_seq_length": spec.max_seq_length,
        "pooling": spec.pooling,
        "count": len(texts),
        "dim": int(vectors.shape[1]),
        "device": encoder.device,
        "fp16": encoder.fp16,
        "encode_seconds": round(time.perf_counter() - start, 2),
        "texts_fingerprint": texts_fingerprint(texts),
    }
    np.save(vec_path, vectors)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return vectors, meta | {"cache_hit": False}


class DenseRetriever:
    name = "R3_dense"

    def __init__(self, corpus_vectors: np.ndarray, definition_ids: Sequence[str]):
        self.vectors = corpus_vectors
        self.definition_ids = list(definition_ids)
        # Deterministic tie-break: stable sort over indices pre-ordered by definition id.
        self._id_order = np.array(sorted(range(len(self.definition_ids)), key=self.definition_ids.__getitem__))

    def search_vector(self, query_vector: np.ndarray, k: int, allowed: Allowed | None = None) -> Ranked:
        sims = self.vectors @ query_vector
        order = self._id_order[np.argsort(-sims[self._id_order], kind="stable")]
        out = []
        for i in order:
            i = int(i)
            if allowed is None or allowed(i):
                out.append((i, float(sims[i])))
                if len(out) == k:
                    break
        return out
