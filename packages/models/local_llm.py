"""The local language model. Nothing leaves this computer."""

import os

from langchain_ollama import ChatOllama

DEFAULT_MODEL = "qwen3.5:4b"


def local_llm(model: str | None = None) -> ChatOllama:
    """Connect to Ollama. Set PATENT_LLM to try another model without changing code."""
    return ChatOllama(
        model=model or os.getenv("PATENT_LLM", DEFAULT_MODEL),
        temperature=0,  # same input, same answer (as far as possible)
        seed=42,
        num_ctx=8192,  # how much text the model can read at once
        reasoning=False,  # answer directly, faster on a small GPU
    )
