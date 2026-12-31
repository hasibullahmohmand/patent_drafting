"""BAAI/bge-reranker-v2-m3 from a local folder; it never downloads anything."""

import hashlib
import threading
from pathlib import Path

from packages.models.errors import ModelError

MAX_LENGTH = 512
BATCH_SIZE = 16


class BgeReranker:
    """Loaded on first use. Raw logits order the candidates; they are not probabilities."""

    def __init__(self, folder: Path) -> None:
        if not (folder / "config.json").is_file():
            raise ModelError(f"No reranker model in '{folder}'.")
        self._folder = folder
        self._loaded = None
        self._lock = threading.Lock()
        self._known: dict[str, float] = {}

    @property
    def name(self) -> str:
        return "bge-reranker-v2-m3"

    def _load(self):
        if self._loaded is None:
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
            except ImportError:
                raise ModelError("The reranker needs the 'embedding' dependency group.") from None
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = AutoModelForSequenceClassification.from_pretrained(
                self._folder,
                local_files_only=True,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            )
            tokenizer = AutoTokenizer.from_pretrained(self._folder, local_files_only=True)
            self._loaded = (torch, model.to(device).eval(), tokenizer, device)
        return self._loaded

    def scores(self, query: str, texts: tuple[str, ...]) -> tuple[float, ...]:
        keys = [hashlib.sha256(f"{query}\0{t}".encode()).hexdigest() for t in texts]
        with self._lock:
            missing = [(k, t) for k, t in zip(keys, texts, strict=True) if k not in self._known]
            if missing:
                torch, model, tokenizer, device = self._load()
                for start in range(0, len(missing), BATCH_SIZE):
                    part = missing[start : start + BATCH_SIZE]
                    batch = tokenizer(
                        [query] * len(part),
                        [t for _, t in part],
                        padding=True,
                        truncation=True,
                        max_length=MAX_LENGTH,
                        return_tensors="pt",
                    ).to(device)
                    with torch.inference_mode():
                        logits = model(**batch).logits.view(-1).float().cpu().tolist()
                    self._known.update(zip((k for k, _ in part), logits, strict=True))
            return tuple(self._known[k] for k in keys)
