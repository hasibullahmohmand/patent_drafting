# Corporate Patent Element Dataset Audit & Consolidation (İP1)

## 1. Executive Summary
Prior to designing the PostgreSQL + `pgvector` schema for **İP1/İP2**, we audited the two provided corporate Excel workbooks:

1. **Master corpus:** `data/raw/TUSAŞ_Tarifname Unsur Referans ve Tanım Verileri.xlsx`
2. **Secondary subset:** `data/raw/Tarifname_Unsurlar_EPO_Split.xlsx`

The audit confirmed **95.0% row-level overlap** (`5,700 / 5,997` rows), showed that the master workbook contains the newer and cleaner `P####` patent records, identified **13 numeric-named patents (200 rows)** present only in `EPO_Split`, and verified that the two extra columns in `EPO_Split` (`Common General Knowledge` and `Case Specific Definition`) should be dropped.

The entire audit and consolidation is reproducibly implemented in:
- [excel_loader.py](file:///c:/Users/anisa/patent_drafting/packages/rag/ingestion/excel_loader.py) — lossless OpenXML `.xlsx` reader and row appender.
- [consolidate_datasets.py](file:///c:/Users/anisa/patent_drafting/packages/rag/ingestion/consolidate_datasets.py) — automated audit, selection, sorting, and post-write verification.

---

## 2. Source Dataset Audit & Comparison

Both workbooks have one worksheet (`Sheet1`) sharing the same 7 core columns (`A`–`G`): `Unsur Referansı`, `Unsur İsmi`, `Tanım`, `Konum`, `Tarifname Başlığı`, `File Name`, and `Tarifnamede Geçen Tüm Unsurlar`.

| Metric | Master (`TUSAŞ`) | Secondary (`EPO_Split`) | Finding |
| --- | ---: | ---: | --- |
| Valid data rows (excl. header) | **9,133** *(+1 empty row `9135`)* | **5,997** | **5,700 / 5,997 (95.0%)** match verbatim on `(Unsur İsmi, Tanım)` |
| Total columns | **7** (`A`–`G`) | **9** (`A`–`I`) | `EPO_Split` adds `Common General Knowledge` (`H`) and `Case Specific Definition` (`I`) |
| Unique `File Name` values | **339** | **258** | `178` exact filename matches; remaining `P####` files differ only by naming conventions |
| Unique `P####` patent IDs | **318** | **226** | **226 / 226 (100%)** already exist in master (`224` direct + `2` via `Tanım`: `P0109 ve P0112` → `P0112`, `P0388` → `P0384`) |
| Numeric-only patent files | **0** | **13** | Genuinely absent from master (**200 total rows**) |
| Unique `Unsur İsmi` (exact) | **2,493** | **1,443** | `1,385` shared; master adds `+1,108` element types |
| Row ordering | Grouped by `File Name` | Grouped by `Unsur İsmi` | Master preserves patent-level contiguity |

---

## 3. Why `P####` Rows and Extra Columns from `EPO_Split` Were Excluded

1. **`P####` patents in `EPO_Split` are older/uncleaned snapshots:**
   - All `226` `P####` IDs already exist in the master workbook.
   - `EPO_Split` contains internal cleanup artifacts (`boş_1`, `bakılacak_1`, `sil_1`, `sil_6`) and fewer rows for several patents (e.g., `P0347`: 12 vs. 30; `P0556`: 27 vs. 40; `P0224` V-Kuyruk: 24/25 elements vs. 25/25 in master).
2. **`Case Specific Definition` (`Col I`) — 99.95% empty parsing bug:**
   - Empty in **5,994 / 5,997** rows.
   - All **3** populated values (`P0582` `gösterge`, `P0257` `sensör`, `P0554` `sensör`) are sentence-splitting artifacts caused by `vb.` in the definition text (e.g., `"... varyometre vb. olabilen gösterge (D)"` → `"olabilen gösterge (D)"`).
3. **`Common General Knowledge` (`Col H`) — redundant verbatim copy:**
   - Contains **1,443** unique values across `5,997` rows (1 per `Unsur İsmi`).
   - In **1,443 / 1,443 (100%)** cases it copies one of that element's patent-specific `Tanım` rows verbatim (including old reference numerals like `adaptör (704)`), with **1,392 / 1,443 (96.5%)** copying the first row's `Tanım`.

---

## 4. Consolidation Pipeline & Per-Patent Integrity

```text
  Secondary (EPO_Split: 5,997 rows, 9 cols)
         │
         ├──► 245 P#### files (226 IDs) ──► Excluded (100% already in Master, cleaner)
         ├──► Col H & Col I             ──► Dropped (verbatim copy / 99.95% empty vb. bug)
         └──► 13 numeric-named patents (200 rows, Cols A–G only, incl. 6 gövde rows)
                        │
                        │  Sorted by (File Name, numeric Unsur Referansı, Unsur İsmi)
                        ▼
  Master (TUSAŞ: 9,133 valid rows + empty row 9135)
         │  • Drop empty trailing row 9135
         │  • Append 200 rows (9135–9334)
         │  • Update <dimension> & <autoFilter> to A1:G9334
         ▼
  Consolidated Output: 9,333 data rows | 352 unique patent files | 7 columns (A–G)
```

### Appended Patents (13 Files, 200 Rows)

All **200** rows for these 13 patents were appended without deduplicating their **6 generic `gövde` rows** (whose text also appears in `P1032_Balistik Zırh Sistemi`) so each patent keeps its full available element set. Note that in the `EPO_Split` source itself, each of these 13 files has 1–9 fewer unique `Unsur İsmi` entries than listed in `Tarifnamede Geçen Tüm Unsurlar` (`G`); those missing definitions do not exist in either workbook.

| File Name | Title | Rows | Unique `B` | Listed `G` | Missing `G` in Source |
| --- | --- | ---: | ---: | ---: | ---: |
| `2757.xlsx` | hareket mekanizması | 16 | 10 | 19 | 9 |
| `2816.xlsx` | dolum sistemi | 21 | 13 | 15 | 2 |
| `2893.xlsx` | test sistemi | 18 | 13 | 21 | 8 |
| `3916.xlsx` | dolum sistemi | 21 | 13 | 14 | 1 |
| `4072.xlsx` | test sistemi | 14 | 9 | 13 | 4 |
| `4073.xlsx` | test sistemi | 17 | 9 | 17 | 8 |
| `4074.xlsx` | destek mekanizması | 15 | 10 | 18 | 8 |
| `4075.xlsx` | test sistemi | 18 | 12 | 15 | 3 |
| `4193.xlsx` | ölçüm düzeneği | 12 | 8 | 11 | 3 |
| `4194.xlsx` | ölçüm düzeneği | 10 | 8 | 10 | 2 |
| `4195.xlsx` | ölçüm düzeneği | 11 | 8 | 12 | 4 |
| `4196.xlsx` | ölçüm düzeneği | 13 | 10 | 14 | 4 |
| `4197.xlsx` | ölçüm düzeneği | 14 | 10 | 14 | 4 |

---

## 5. How to Reproduce from the Two Raw Files

Run from the repository root (uses Python standard library only):

```powershell
python -m packages.rag.ingestion.consolidate_datasets `
    --master "data/raw/TUSAŞ_Tarifname Unsur Referans ve Tanım Verileri.xlsx" `
    --secondary "data/raw/Tarifname_Unsurlar_EPO_Split.xlsx" `
    --output "data/processed/TUSAŞ_Tarifname_Consolidated.xlsx"
```

To run only the audit without generating an output file, pass `--audit-only` (optionally with `--report-json <path>`).
