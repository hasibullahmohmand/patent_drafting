"""Write claims for real inventions from the experts' own definitions.

The definitions are taken from the public Excel file, so only the claim step is tested:
does the model put the same parts in the independent claim as the expert did?
The first number of `Konum` is read as the claim index (0 = claim 1); this is our reading
of the file and still has to be confirmed by the industry advisor.

Usage (from the repository root):
    python -m packages.evaluation.try_claims data/clean_definitions.csv qwen3.5:4b

The result is also saved, one file per model: data/claims_trial_<model>.md
"""

import re
import sys
import time
from ast import literal_eval
from pathlib import Path

from packages.agents.claims import ApprovedDefinition, add_used_parts, clean, suggest_plan, write_claims
from packages.evaluation.try_invention_analysis import TEXTS
from packages.models.llm import get_llm
from packages.rag.clean_data import read_clean
from packages.rag.corporate_search import normalize


def expert_data(table, patent: str) -> tuple[list[ApprovedDefinition], list[str]]:
    """(definitions in claim order, parts that the expert put in claim 1)."""
    rows = table[table["patent"] == patent]
    placed = sorted((min(map(tuple, position_list(p))), normalize(n), d)
                    for p, n, d in zip(rows["positions"], rows["name"], rows["definition"]))
    definitions = [ApprovedDefinition(name, clean(text)) for _, name, text in placed]
    return definitions, list(dict.fromkeys(name for (claim, _), name, _ in placed if claim == 0))


def position_list(value: str) -> list[tuple[int, int]]:
    """'(0, 1)' or '(0, 1); (3, 0)' -> [(0, 1), (3, 0)]"""
    return [literal_eval(pair) for pair in re.findall(r"\(\d+,\s*\d+\)", str(value))]


def report(llm, table, patent: str) -> list[str]:
    title = table[table["patent"] == patent]["title"].iloc[0]
    definitions, expert = expert_data(table, patent)
    names = list(dict.fromkeys(d.name for d in definitions))
    start = time.time()
    plan = suggest_plan(llm, title, TEXTS[patent], names)
    proposed = plan.independent
    plan = add_used_parts(plan, definitions)
    result = write_claims(title, definitions, plan)
    right = [name for name in plan.independent if name in expert]
    lines = [f"## {patent}, {title}", "",
             f"parts in claim 1: proposed by the model {len(proposed)}, of these right {sum(n in expert for n in proposed)}",
             "after adding the parts that the definitions mention:",
             f"parts in claim 1: model {len(plan.independent)}, expert {len(expert)}, same {len(right)}",
             f"  only the model: {', '.join(n for n in plan.independent if n not in expert) or '-'}",
             f"  only the expert: {', '.join(n for n in expert if n not in plan.independent) or '-'}",
             f"  new parts according to the model: {', '.join(plan.new)}",
             f"time: {time.time() - start:.0f} s", ""]
    lines += [f"{claim.number}. {claim.text}" for claim in result.claims]
    lines += [f"PROBLEM: {problem}" for problem in result.problems]
    return lines + [""]


def main(clean_table: str, model: str) -> None:
    table = read_clean(clean_table)
    llm = get_llm(model, confidential=False)  # public Excel content only
    output = Path(clean_table).with_name(f"claims_trial_{re.sub(r'[^A-Za-z0-9.]+', '-', model)}.md")
    lines = [f"# Claim trial with {model}", ""]
    for patent in TEXTS:
        new = report(llm, table, patent)
        print("\n".join(new), flush=True)
        lines += new
        output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved to {output}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
