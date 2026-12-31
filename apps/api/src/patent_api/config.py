"""Settings of the API. Every value can be changed in the .env file."""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    database_url: str = field(
        default_factory=lambda: os.getenv("DATABASE_URL", "postgresql://patent:patent@127.0.0.1:5433/patent")
    )
    # Inventions can be confidential, so this model must be on this computer (Ollama).
    model: str = field(default_factory=lambda: os.getenv("PATENT_LLM", "qwen3.5:4b"))
    # Finds similar definitions, also on this computer. After a change run start.ps1 again.
    embedding_model: str = field(default_factory=lambda: os.getenv("PATENT_EMBEDDINGS", "qwen3-embedding:4b"))
    # Only for projects that the expert marked as invented or published. Empty: no cloud model at all.
    cloud_model: str = field(default_factory=lambda: os.getenv("PATENT_CLOUD_LLM", "openrouter:openai/gpt-6.2-sol"))
