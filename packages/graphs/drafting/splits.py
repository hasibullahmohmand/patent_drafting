"""Experiment splits (development vs held-out test) and the per-case leakage policy they imply.

The split itself (project codes) is stored under the ignored ``data/experiments/splits/`` directory,
never in tracked code. A development case may retrieve from other development families but never
from held-out families; a held-out case never sees its own family or the other held-out families.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from rag.retrieval.corpus import CorpusEntry, family_key
from rag.retrieval.leakage import LeakagePolicy, build_policy


def load_split(path: Path) -> dict:
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    dev, test = set(split["development"]), set(split["held_out_test"])
    if dev & test:
        raise ValueError(f"codes in both partitions: {sorted(dev & test)}")
    return split


def case_ids(split: dict, part: str) -> list[str]:
    key = {"development": "development", "test": "held_out_test", "held_out_test": "held_out_test"}[part]
    return [f"{split['collection']}:{code}" for code in split[key]]


def partition_of(split: dict, case_id: str) -> str:
    code = case_id.split(":", 1)[1]
    return "development" if code in split["development"] else "held_out_test" if code in split["held_out_test"] else "outside_split"


def policy_for(case_id: str, split: dict, corpus: Sequence[CorpusEntry], *, threshold: float = 0.8) -> LeakagePolicy:
    active = family_key(case_id.split(":", 1)[1])
    held = {family_key(c) for c in split["held_out_test"]} - {active}
    return build_policy(corpus, active, held, threshold=threshold)
