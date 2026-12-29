"""Step 1: turn the raw Excel files into one clean table that the project uses.

Usage (from the repository root):
    python -m packages.rag.clean_data data/tusas.xlsx data/clean_definitions.csv
    python -m packages.rag.clean_data data/tusas.xlsx data/clean_definitions.csv --extra data/epo.xlsx

The Excel files are never changed.
"""

import argparse
import re
from pathlib import Path

import pandas as pd

# Column names in the workbooks -> short names used in the code.
COLUMNS = {
    "Unsur Referansı": "ref",
    "Unsur İsmi": "name",
    "Tanım": "definition",
    "Konum": "position",
    "Tarifname Başlığı": "title",
    "File Name": "document",
    "Tarifnamede Geçen Tüm Unsurlar": "all_elements",
}
REFERENCE = re.compile(r"\(([0-9A-Za-zİ]{1,5})\)")  # (4), (704), (II), (T)
EMPTY_WORDS = {"bir", "en", "az", "birden", "fazla"}

# Extra documents about near-identical measuring devices: always kept together.
SIBLINGS = {"4193", "4194", "4195", "4196", "4197"}


def normalize(text: str) -> str:
    """Turkish-aware lowercasing (İ->i, I->ı) and whitespace cleanup."""
    text = text.replace("İ", "i").replace("I", "ı").lower()
    return re.sub(r"\s+", " ", text).strip()


def load(path: str | Path, source: str) -> pd.DataFrame:
    """Read one workbook as text and remember the Excel row of every record."""
    table = pd.read_excel(path, dtype=str, keep_default_na=False)
    missing = set(COLUMNS) - set(table.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    table = table[list(COLUMNS)].rename(columns=COLUMNS)
    for column in table.columns:
        table[column] = table[column].str.strip()
    table["source"] = source
    table["excel_row"] = range(2, len(table) + 2)  # row 1 holds the headers
    return table


def patent_code(document: str) -> str:
    """'P0257_Bir Sistem.xlsx' -> 'P0257', '2757.xlsx' -> '2757'."""
    match = re.match(r"P\d+", document)
    return match.group() if match else document.removesuffix(".xlsx")


def other_references(definition: str, own: str) -> list[str]:
    """Reference signs in the definition that belong to other elements."""
    return [sign for sign in dict.fromkeys(REFERENCE.findall(definition)) if sign != own]


def is_uninformative(name: str, definition: str) -> bool:
    """True when only the element name is left, e.g. 'Bir gövde (2)'."""
    text = re.sub(r"\([^)]*\)", " ", normalize(definition)).replace(normalize(name), " ")
    return set(re.findall(r"\w+", text)) <= EMPTY_WORDS


def leakage_groups(table: pd.DataFrame) -> pd.Series:
    """Patents that must never be split between a test question and its answers.

    Same project code, known siblings, or two documents with identical content.
    """
    group = table["patent"].map(lambda code: "SIBLINGS" if code in SIBLINGS else code)
    first_with_content: dict[tuple, str] = {}
    for document, rows in table.groupby("document"):
        content = tuple(sorted(zip(rows["name_norm"], rows["definition_norm"])))
        current = group[rows.index[0]]
        original = first_with_content.setdefault(content, current)
        if original != current:
            group = group.replace(current, original)
    return group


def clean(table: pd.DataFrame) -> pd.DataFrame:
    """Drop empty rows, merge repeats and add the labels that later steps need."""
    table = table[table["definition"] != ""].copy()
    table["name_norm"] = table["name"].map(normalize)
    table["definition_norm"] = table["definition"].map(normalize)

    # The same document can appear twice with different letter case (P0848).
    table["document"] = table.groupby(table["document"].map(normalize))["document"].transform("first")

    # Repeats are merged only inside one document; every position is kept.
    key = ["document", "name_norm", "definition_norm"]
    table["positions"] = table.groupby(key)["position"].transform(lambda p: "; ".join(dict.fromkeys(p)))
    table = table.drop_duplicates(key).drop(columns="position").reset_index(drop=True)

    table["patent"] = table["document"].map(patent_code)
    table["group"] = leakage_groups(table)
    references = [other_references(d, r) for d, r in zip(table["definition"], table["ref"])]
    table["other_refs"] = [", ".join(signs) for signs in references]
    table["is_case_specific"] = [bool(signs) for signs in references]
    table["is_uninformative"] = [is_uninformative(n, d) for n, d in zip(table["name"], table["definition"])]
    table.insert(0, "id", [f"D{number:05d}" for number in range(1, len(table) + 1)])
    return table


def build(main_path: str | Path, extra_path: str | Path | None = None) -> pd.DataFrame:
    """Clean the main workbook, plus the documents that only the extra one has."""
    tables = [load(main_path, "main")]
    if extra_path:
        extra = load(extra_path, "extra")
        tables.append(extra[~extra["document"].str.match(r"P\d+")])  # coded ones are in the main file
    return clean(pd.concat(tables, ignore_index=True))


def read_clean(path: str | Path) -> pd.DataFrame:
    """Read the clean table back with the right types."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    for column in ("is_case_specific", "is_uninformative"):
        table[column] = table[column] == "True"
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the clean definition table.")
    parser.add_argument("workbook")
    parser.add_argument("output")
    parser.add_argument("--extra", help="workbook used only for documents missing from the main one")
    options = parser.parse_args()

    table = build(options.workbook, options.extra)
    table.to_csv(options.output, index=False, encoding="utf-8-sig")  # -sig: Excel shows Turkish letters
    print(f"Clean definitions : {len(table)}  {table['source'].value_counts().to_dict()}")
    print(f"Documents         : {table['document'].nunique()}")
    print(f"Uninformative     : {table['is_uninformative'].sum()} (marked, not deleted)")
    print(f"Saved to          : {options.output}")


if __name__ == "__main__":
    main()
