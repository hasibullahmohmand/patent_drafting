"""Embedding model and cross-encoder on this computer or Colab. Needs torch + transformers."""

import numpy as np

from .retrieval import QUERY_TASK


def _load(kind: str, path: str):
    import torch
    import transformers

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = getattr(transformers, kind).from_pretrained(path, torch_dtype=dtype)
    side = "left" if kind == "AutoModel" and "qwen" in path.lower() else "right"
    tokenizer = transformers.AutoTokenizer.from_pretrained(path, padding_side=side)
    return torch, model.to(device).eval(), tokenizer, device


class LocalEmbedder:
    """Qwen3-Embedding (last token) or BGE-M3 (first token), from a folder or a HF model id."""

    def __init__(self, path: str, batch: int = 16) -> None:
        self.torch, self.model, self.tokenizer, self.device = _load("AutoModel", path)
        self.qwen = "qwen" in path.lower()
        self.name = "qwen3-embedding" if self.qwen else "bge-m3"
        self.query_prefix = QUERY_TASK if self.qwen else ""
        self.batch = batch

    def encode(self, texts: list[str]) -> np.ndarray:
        rows = []
        for i in range(0, len(texts), self.batch):
            part = self.tokenizer(
                texts[i : i + self.batch],
                padding=True,
                truncation=True,
                max_length=1024,
                return_tensors="pt",
            ).to(self.device)
            with self.torch.inference_mode():
                hidden = self.model(**part).last_hidden_state
            vector = hidden[:, -1 if self.qwen else 0].float()
            rows.append(self.torch.nn.functional.normalize(vector, dim=1).cpu().numpy())
        return np.concatenate(rows)


class CrossEncoder:
    """BGE reranker: reads query and candidate together, slower but more precise."""

    def __init__(self, path: str = "BAAI/bge-reranker-v2-m3", batch: int = 16) -> None:
        kind = "AutoModelForSequenceClassification"
        self.torch, self.model, self.tokenizer, self.device = _load(kind, path)
        self.name, self.batch = "bge-reranker", batch

    def scores(self, query: str, texts: list[str]) -> np.ndarray:
        rows = []
        for i in range(0, len(texts), self.batch):
            chunk = texts[i : i + self.batch]
            part = self.tokenizer(
                [query] * len(chunk),
                chunk,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            with self.torch.inference_mode():
                rows.append(self.model(**part).logits.view(-1).float().cpu().numpy())
        return np.concatenate(rows)
