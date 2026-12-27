"""Tokenization for lexical retrieval over Turkish technical text.

Why this module exists
----------------------
BM25 quality depends on tokenization. Turkish is agglutinative ("mahfaza", "mahfazanın",
"mahfazaya"), so exact word forms rarely match. A simple, well-documented baseline for Turkish
IR is fixed-length prefix truncation ("F5" stemming: keep the first five characters), which
Can et al. (2008, JASIST, "Information retrieval on Turkish texts") found to perform comparably
to lemmatisation. Both F5 and unstemmed tokens are available so the choice can be ablated.
"""

from __future__ import annotations

import re

from domain.normalization import turkish_lower

_WORD = re.compile(r"[0-9a-zçğıöşüâîû]+")

# Small closed-class list (conjunctions, postpositions, determiners); content words are kept.
TURKISH_STOPWORDS = frozenset(
    """
    ve veya ile bir en az da de ki bu şu o için gibi olarak olan olacak şekilde üzerinde içinde
    arasında tarafından sayesinde göre kadar daha çok her ya yani ise ancak fakat hem
    birlikte yer alan sağlayan bulunan
    """.split()
)


def tokenize(text: str, *, stem: str = "f5", remove_stopwords: bool = True) -> list[str]:
    tokens = _WORD.findall(turkish_lower(text))
    if remove_stopwords:
        tokens = [t for t in tokens if t not in TURKISH_STOPWORDS]
    if stem == "f5":
        tokens = [t[:5] for t in tokens]
    elif stem != "none":
        raise ValueError(f"unknown stemming mode {stem!r}")
    return tokens
