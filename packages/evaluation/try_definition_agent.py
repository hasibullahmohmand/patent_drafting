"""Let the agent define parts of five real inventions and compare with the expert's own text.

Only public information is used: the plain descriptions below were written from the
definitions in the public Excel file, not from internal documents. The invention itself
is removed from the search, otherwise the agent would simply find the answer.

Usage (from the repository root):
    python -m packages.evaluation.try_definition_agent data/clean_definitions.csv openrouter:google/gemma-4-31b-it:free

The result is also saved, one file per model: data/definition_trial_<model>.md
"""

import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from openai import RateLimitError

from packages.agents.element_definitions import suggest_definitions
from packages.domain.schemas import TechnicalElement
from packages.models.embeddings import GemmaEmbedder
from packages.models.llm import get_llm
from packages.rag.corporate_search import CorporateSearch


@dataclass(frozen=True)
class Example:
    patent: str
    title: str
    element: TechnicalElement
    other_elements: tuple[str, ...]


def example(patent: str, title: str, name: str, function: str, relations: list[str], others: str) -> Example:
    element = TechnicalElement(name=name, function=function, relations=relations, evidence=function)
    return Example(patent, title, element, tuple(others.split(", ")))


EXAMPLES = [
    example("P0257", "akışkan tahliye sistemi", "kanatçık",
            "dişliyle birlikte dönerek boşlukta biriken yağı savurur ve flanştan uzaklaştırır",
            ["dişlinin üzerinde bulunur"], "dişli, boşluk, flanş, hazne"),
    example("P0262", "ayarlanabilir ekipman montaj sistemi", "destek elemanı",
            "ekipmanın ağırlığı yüzünden borunun eğilmesini azaltır, ekipmanın hassas konumda kalmasına yardım eder",
            ["gövdeden boruya doğru uzanır"], "gövde, boru, ekipman"),
    example("P0400", "sabitleme sistemi", "braket",
            "kanadı ayarlanan hücum açısında tutar, orta kanat kutusu ile kanadı birbirine bağlar",
            ["biri orta kanat kutusunda, diğeri kanattadır", "iki braket birbirine temas eder"],
            "gövde, orta kanat kutusu, kanat"),
    example("P0485", "kelepçe düzeneği", "uzantı",
            "tutucuların ağırlık merkezini korur",
            ["birinci ve ikinci tutucunun üzerindedir", "tutucuların eyleyiciye bağlandığı yerden dışarı doğru uzanır"],
            "birinci tutucu, ikinci tutucu, eyleyici, iletim hattı"),
    example("P0209", "mühimmat destek sistemi", "flanşlı burç",
            "gövdenin aşınmasını önler, aşındığında yenisiyle değiştirilir",
            ["gövde ile döner çubuk arasındadır"], "gövde, döner çubuk"),
]


def why_refused(error: RateLimitError) -> str:
    """The reason given by OpenRouter or by the company that runs the model."""
    body = error.body if isinstance(error.body, dict) else {}
    details = body.get("metadata") or {}
    return " ".join(str(details.get("raw") or body.get("message") or error).split())[:300]


def daily_limit_reached(error: RateLimitError) -> bool:
    return "per-day" in str(error)


def when_free(call, waits=(20, 40, 60, 120, 180)):
    """Free models are often busy (error 429): wait and ask again instead of stopping.

    Waiting does not help when the account has used all its free requests of the day.
    """
    for seconds in waits:
        try:
            return call()
        except RateLimitError as error:
            if daily_limit_reached(error):
                raise
            print(f"  ... refused: {why_refused(error)}\n      trying again in {seconds} s", flush=True)
            time.sleep(seconds)
    return call()


def expert_definitions(search: CorporateSearch, item: Example) -> list[str]:
    table = search.table
    same = (table["patent"] == item.patent) & (table["key"] == item.element.name)
    return table["definition"][same].tolist()


def report(search: CorporateSearch, llm, item: Example) -> list[str]:
    """One invention: what we told the agent, what it wrote and what the expert wrote."""
    element = item.element
    records = search.search(
        element.name, item.title, list(item.other_elements),
        exclude_patents={item.patent}, function=element.function,
    )
    lines = [f"## {element.name} ({item.patent}, {item.title})", "",
             f"Told to the agent: {element.function}; {'; '.join(element.relations)}", "",
             "Similar records found:"]
    lines += [f"- [{record.source_id}] {record.definition}" for record in records]

    for label, examples in (("WITHOUT examples from the Excel", []), ("WITH examples from the Excel", records)):
        start = time.time()
        lines += ["", f"### {label}"]
        try:
            result = when_free(lambda: suggest_definitions(llm, element, item.title, examples))
        except ValueError as error:
            lines.append(f"FAILED: {error}")
            continue
        for number, suggestion in enumerate(result.output.suggestions, start=1):
            source = ", ".join(suggestion.source_ids) or "no corporate source"
            lines.append(f"{number}. {suggestion.text}  ({source})")
        lines += ["", f"attempts: {result.attempts}, time: {time.time() - start:.0f} s"]
        lines += [f"OPEN PROBLEM: {problem}" for problem in result.problems]

    lines += ["", "### What the expert really wrote"]
    lines += [f"- {definition}" for definition in expert_definitions(search, item)]
    return lines + [""]


def main(clean_table: str, model: str) -> None:
    search = CorporateSearch(clean_table, GemmaEmbedder())
    llm = get_llm(model, confidential=False)  # public Excel content only, see the note above
    output = Path(clean_table).with_name(f"definition_trial_{re.sub(r'[^A-Za-z0-9.]+', '-', model)}.md")
    lines = [f"# Definition trial with {model}", ""]
    for item in EXAMPLES:
        try:
            new = report(search, llm, item)
        except RateLimitError as error:
            if daily_limit_reached(error):
                print("The free requests of today are used up (the limit is shared by everyone using this key).")
            print(f"Stopped: {why_refused(error)}")
            if len(lines) > 2:
                print(f"Finished parts are in {output}")
            return
        print("\n".join(new), flush=True)
        lines += new
        output.write_text("\n".join(lines), encoding="utf-8")  # keep what we have if a later one fails
    print(f"Saved to {output}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
