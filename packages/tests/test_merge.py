import openpyxl
import pytest

from packages.ingestion.excel_parser import PRIMARY_HEADERS
from packages.ingestion.merge import plan_merge, write_merged


def _book(path, rows):
    book = openpyxl.Workbook()
    book.active.append(PRIMARY_HEADERS)
    for file_name, definition in rows:
        values = {"File Name": file_name, "Tanım": definition, "Tarifname Başlığı": "sistem"}
        book.active.append([values.get(h) for h in PRIMARY_HEADERS])
    book.save(path)
    return path


def test_only_unknown_patents_are_added(tmp_path):
    main = _book(tmp_path / "a.xlsx", [("P0001.xlsx", "Bir valf (1)"), ("P0001.xlsx", "Bir pim")])
    second = _book(
        tmp_path / "b.xlsx",
        [
            ("P0001.xlsx", "başka yazım"),
            ("P0001_Kopya.xlsx", "bir valf (1)"),
            ("2757.xlsx", "Bir sensör"),
        ],
    )
    plan = plan_merge(main, second)
    assert [(p.file_name, p.rows) for p in plan.added] == [("2757.xlsx", 1)]

    target = tmp_path / "c.xlsx"
    write_merged(plan, target)
    assert len(plan_merge(target, second).main_rows) == 3
    assert not plan_merge(target, second).added
    with pytest.raises(FileExistsError):
        write_merged(plan, target)
