"""Try the definition agent on one invented example, with and without corporate records.

Usage (from the repository root):
    python -m packages.evaluation.try_definition_agent data/clean_definitions.csv qwen3.5:4b gemma4:e2b
"""

import sys
import time

from packages.agents.element_definitions import suggest_definitions
from packages.domain.schemas import TechnicalElement
from packages.models.local_llm import local_llm
from packages.rag.corporate_search import CorporateSearch

TITLE = "katlanır kanat mekanizması"
OTHER_ELEMENTS = ["gövde", "kanat", "menteşe"]
ELEMENT = TechnicalElement(
    name="kilit pimi",
    function="katlanır kanadı açık konumda sabitler",
    relations=["gövde üzerindeki deliğe girer"],
    evidence="Kilit pimi, gövde üzerindeki deliğe girerek katlanır kanadı açık konumda sabitler.",
)


def main(clean_table: str, models: list[str]) -> None:
    records = CorporateSearch(clean_table).search(ELEMENT.name, TITLE, OTHER_ELEMENTS)
    print("CORPORATE RECORDS")
    for record in records:
        print(f"  [{record.source_id}] {record.definition}")

    for model in models:
        for label, examples in (("WITHOUT RAG", []), ("WITH RAG", records)):
            start = time.time()
            print(f"\n=== {model} | {label}")
            try:
                result = suggest_definitions(local_llm(model), ELEMENT, TITLE, examples)
            except ValueError as error:
                print("  FAILED:", error)
                continue
            for number, suggestion in enumerate(result.output.suggestions, start=1):
                source = ", ".join(suggestion.source_ids) or "no corporate source"
                print(f"  {number}. {suggestion.text}  ({source})")
            print(f"  attempts: {result.attempts}, records used: {result.used_records}, time: {time.time() - start:.0f} s")
            for problem in result.problems:
                print("  OPEN PROBLEM:", problem)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
