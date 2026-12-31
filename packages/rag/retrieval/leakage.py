"""Leakage policy for retrieval: what a case may never see.

Applied *before* retrieval (the candidate filter), not only in evaluation. For one active case:

* its own patent family (base project code) is excluded;
* every held-out (test) family of the experiment split is excluded, so development runs never
  read test material and test runs never read other test cases;
* exact duplicates of any protected text (normalized definition text) are excluded wherever they occur;
* near-duplicates of protected texts (word 5-shingle Jaccard >= threshold) are *review candidates*: they are
  listed in the audit, and excluded by ID only once confirmed (``confirmed_near_duplicates``). High
  similarity alone is not leakage: a legitimate historical definition of a common element can be close
  to a protected text, and excluding it automatically would remove relevant general knowledge.

Protected texts are the definitions of the active family and of all held-out families.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from rag.retrieval.corpus import CorpusEntry

_WORD = re.compile(r"\w+", re.UNICODE)


def shingles(text: str, n: int = 5) -> frozenset:
    toks = _WORD.findall((text or "").lower())
    if len(toks) < n:
        return frozenset([" ".join(toks)]) if toks else frozenset()
    return frozenset(" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1))


def near_duplicate_ids(corpus: Sequence[CorpusEntry], protected_texts: Iterable[str], *, threshold: float = 0.8, n: int = 5,
                       skip_families: frozenset = frozenset()) -> dict[str, float]:
    """IDs of corpus entries whose text is a near-duplicate of any protected text -> best Jaccard."""
    prot = [s for s in (shingles(t, n) for t in set(protected_texts)) if s]
    index: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(prot):
        for g in s:
            index[g].append(i)
    out: dict[str, float] = {}
    for e in corpus:
        if e.family_key in skip_families:
            continue  # already excluded by family
        s = shingles(e.definition_text_normalized, n)
        if not s:
            continue
        counts: dict[int, int] = defaultdict(int)
        for g in s:
            for i in index.get(g, ()):
                counts[i] += 1
        best = 0.0
        for i, inter in counts.items():
            j = inter / (len(s) + len(prot[i]) - inter)
            best = max(best, j)
        if best >= threshold:
            out[e.definition_id] = round(best, 4)
    return out


@dataclass(frozen=True)
class LeakagePolicy:
    active_family: str | None
    held_out_families: frozenset = frozenset()
    protected_texts: frozenset = frozenset()
    near_duplicate_ids: frozenset = frozenset()
    near_duplicate_threshold: float = 0.8
    audit: dict = field(default_factory=dict)

    @property
    def excluded_families(self) -> frozenset:
        return frozenset({self.active_family} if self.active_family else set()) | self.held_out_families

    def allows(self, entry: CorpusEntry) -> bool:
        return (entry.family_key not in self.excluded_families and entry.definition_text_normalized not in self.protected_texts
                and entry.definition_id not in self.near_duplicate_ids)

    def to_state(self) -> dict:
        return {"active_family": self.active_family, "held_out_families": sorted(self.held_out_families),
                "near_duplicate_ids": sorted(self.near_duplicate_ids), "near_duplicate_threshold": self.near_duplicate_threshold,
                "audit": self.audit}


def build_policy(corpus: Sequence[CorpusEntry], active_family: str | None, held_out_families: Iterable[str] = (), *,
                 threshold: float = 0.8, confirmed_near_duplicates: Iterable[str] = ()) -> LeakagePolicy:
    held = frozenset(f for f in held_out_families if f)
    excluded = held | ({active_family} if active_family else set())
    protected = frozenset(e.definition_text_normalized for e in corpus if e.family_key in excluded)
    near = near_duplicate_ids(corpus, protected, threshold=threshold, skip_families=frozenset(excluded))
    exact = sum(1 for e in corpus if e.family_key not in excluded and e.definition_text_normalized in protected)
    near_only = {k: v for k, v in near.items() if k not in {e.definition_id for e in corpus if e.definition_text_normalized in protected}}
    confirmed = frozenset(confirmed_near_duplicates) & frozenset(near_only)
    audit = {"corpus": len(corpus), "excluded_active_family": sum(1 for e in corpus if active_family and e.family_key == active_family),
             "excluded_held_out_families": sum(1 for e in corpus if e.family_key in held and e.family_key != active_family),
             "excluded_exact_duplicates": exact, "excluded_near_duplicates": len(confirmed),
             "near_duplicate_candidates": dict(sorted(near_only.items())), "near_duplicate_threshold": threshold,
             "allowed": sum(1 for e in corpus if e.family_key not in excluded and e.definition_text_normalized not in protected and e.definition_id not in confirmed)}
    return LeakagePolicy(active_family, held, protected, confirmed, threshold, audit)
