"""Paths, model choice and safety switches. Values come from .env or the command line."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

LAB = Path(__file__).resolve().parent.parent
REPO = LAB.parent
CASES = LAB / "data" / "cases"
KEYS = LAB / "data" / "answer_key"
RUNS = LAB / "runs"
CACHE = LAB / "cache"
RAW = REPO / "data" / "raw"
CORPUS_NAME = "*Referans ve Tanım Verileri.xlsx"


def load_environment() -> None:
    load_dotenv(REPO / ".env")
    load_dotenv(LAB / ".env")
    # LangChain ships the LangSmith client; make sure it never uploads anything.
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        os.environ[name] = "false"


def corpus_path() -> Path:
    found = sorted((LAB / "data").glob("*.xlsx")) + sorted(RAW.glob(CORPUS_NAME))
    if not found:
        raise SystemExit(f"Kurumsal Excel bulunamadı: {RAW / CORPUS_NAME}")
    return found[0]


@dataclass(frozen=True)
class Settings:
    generator: str
    judge: str
    allow_paid: bool = False
    allow_provider_training: bool = False
    max_requests: int = 300
    max_cost_usd: float = 0.0
    max_tokens: int = 8000
    requests_per_minute: int = 18
