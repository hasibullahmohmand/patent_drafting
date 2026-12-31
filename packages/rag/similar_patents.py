"""Earlier patents that resemble the invention: those with good records for many of its parts."""

from packages.domain.schemas import TechnicalElement

RECORDS = 60  # per part; enough to see the same patent for several parts
SHOWN = 10


def similar_patents(search, title: str, elements: list[TechnicalElement], exclude: set[str]) -> list[dict]:
    """[{code, title, parts, records}], the most similar first.

    A patent gets 1 / (10 + rank) for every part, from its best record for that part. So a patent
    that has several parts of the invention comes before one with a single very good record.
    """
    found: dict[str, dict] = {}
    for element in elements:
        others = [other.name for other in elements if other is not element]
        records = search.search(element.name, title, others, function=element.function, exclude_patents=exclude, limit=RECORDS)
        for rank, record in enumerate(records):
            patent = found.setdefault(record.patent, {"code": record.patent, "title": record.title, "parts": [], "score": 0.0})
            if element.name not in patent["parts"]:
                patent["parts"].append(element.name)
                patent["score"] += 1 / (10 + rank)
    best = sorted(found.values(), key=lambda p: (-p["score"], p["code"]))[:SHOWN]
    return [{key: patent[key] for key in ("code", "title", "parts")} for patent in best]
