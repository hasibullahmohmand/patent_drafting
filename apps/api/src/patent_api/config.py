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
    # Inventions can be confidential, so the API only uses models on this computer (Ollama).
    model: str = field(default_factory=lambda: os.getenv("PATENT_LLM", "qwen3.5:4b"))
