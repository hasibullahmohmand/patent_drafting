"""Run the whole flow on two real inventions, with a simulated expert.

The simulated expert deletes the parts that are not in the public Excel file, always takes
the third definition and accepts the claim plan. So the claims show what the models can do
alone; a real expert would correct them.

Usage (from the repository root):
    python -m packages.evaluation.try_workflow data/clean_definitions.csv qwen3.5:4b

The result is also saved, one file per model: data/workflow_trial_<model>.md
"""

import re
import sys
import time
from pathlib import Path

from langgraph.types import Command

from packages.evaluation.try_claims import expert_data
from packages.evaluation.try_invention_analysis import TEXTS, expected_elements
from packages.agents.invention_analysis import same_name
from packages.graphs.drafting import build_drafting_graph, waiting_for
from packages.models.embeddings import GemmaEmbedder
from packages.models.llm import get_llm
from packages.rag.clean_data import read_clean
from packages.rag.corporate_search import CorporateSearch

PATENTS = ("P0485", "P0663")


def report(graph, table, patent: str) -> list[str]:
    title = table[table["patent"] == patent]["title"].iloc[0]
    expected = expected_elements(table, patent)
    config = {"configurable": {"thread_id": patent}}
    lines = [f"## {patent}, {title}", ""]
    start = time.time()

    def lap(label: str) -> None:
        nonlocal start
        lines.append(f"{label}: {time.time() - start:.0f} s")
        start = time.time()

    stop = waiting_for(graph.invoke({"title": title, "text": TEXTS[patent], "exclude_patents": [patent]}, config))
    kept = [e for e in stop["candidates"] if any(same_name(x, e["name"]) or same_name(e["name"], x) for x in expected)]
    lap(f"1. parts: {len(stop['candidates'])} found, the expert keeps {len(kept)} of {len(expected)}")

    stop = waiting_for(graph.invoke(Command(resume=kept), config))
    lap(f"   questions: {len(stop['questions'])}")
    questions = [q["question"] for q in stop["questions"]]
    stop = waiting_for(graph.invoke(Command(resume=[]), config))  # there is no inventor to ask
    if stop["step"] == "patents":
        stop = waiting_for(graph.invoke(Command(resume=[p["code"] for p in stop["patents"][:5]]), config))
    options = [o for s in stop["suggestions"] for o in s["options"]]
    lap(f"2. definitions: {len(options)} options, {sum(bool(o['warnings']) for o in options)} with a warning of the critic")
    details = ["", "### Questions to the inventor", *(f"- {question}" for question in questions)]
    for s in stop["suggestions"]:
        details += ["", f"### {s['name']}"]
        for o in s["options"]:
            details.append(f"- {o['text']}")
            details += [f"  WARNING: {warning}" for warning in o["warnings"]]
        details += [f"OPEN PROBLEM: {problem}" for problem in s["problems"]]

    chosen = [{"name": s["name"], "text": s["options"][-1]["text"], "source_ids": s["options"][-1].get("source_ids", [])}
              for s in stop["suggestions"] if s["options"]]
    stop = waiting_for(graph.invoke(Command(resume=chosen), config))
    _, first_claim = expert_data(table, patent)
    lap("3. claim plan")
    lines += [f"  model: {', '.join(stop['plan']['independent'])} (new: {', '.join(stop['plan']['new'])})",
              f"  expert: {', '.join(first_claim)}"]

    stop = waiting_for(graph.invoke(Command(resume=stop["plan"]), config))
    lap("4. claims")
    result = graph.invoke(Command(resume=stop["claims"]), config)
    waiting = waiting_for(result)
    lap("5. source review")
    if waiting:
        lines.append(f"EXPERT REVIEW REQUIRED: {waiting['step']}; this simulated run is not an expert-approved draft.")
    lines += [""] + [f"{claim['number']}. {claim['text']}" for claim in result["claims"]]
    lines += [f"PROBLEM: {problem}" for problem in result["problems"]]
    for section in result.get("specification", []):
        lines += ["", f"### {section['title']}", *section["paragraphs"]]
        lines += [f"WARNING: {warning}" for warning in section["warnings"]]
    return lines + details + [""]


def main(clean_table: str, model: str) -> None:
    table = read_clean(clean_table)
    llm = get_llm(model, confidential=False)  # public Excel content only
    graph = build_drafting_graph(llm, CorporateSearch(clean_table, GemmaEmbedder()))
    output = Path(clean_table).with_name(f"workflow_trial_{re.sub(r'[^A-Za-z0-9.]+', '-', model)}.md")
    lines = [f"# Workflow trial with {model}", ""]
    for patent in PATENTS:
        new = report(graph, table, patent)
        print("\n".join(new), flush=True)
        lines += new
        output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved to {output}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
