"""Merge the two corporate workbooks, import the result and prepare it for search.

Look first, change nothing:   python scripts/update_corporate_data.py
Merge, import and embed:      python scripts/update_corporate_data.py --apply

Existing imports stay in the database. The application uses the largest corpus, so the merged
one takes over as soon as it is embedded. Run it with the 'embedding' dependency group.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "apps/api/src")]

from patent_api.config import load_database_settings  # noqa: E402
from patent_api.repositories.source_unit_of_work import (  # noqa: E402
    PostgresSourceUnitOfWorkFactory,
)

from packages.domain.enums import SourceDatasetType  # noqa: E402
from packages.ingestion.corporate_context import CorporateKnowledgeService  # noqa: E402
from packages.ingestion.data_quality import DataQualityService  # noqa: E402
from packages.ingestion.import_service import ImportService  # noqa: E402
from packages.ingestion.merge import plan_merge, write_merged  # noqa: E402
from packages.ingestion.models import ImportRequest  # noqa: E402
from packages.ingestion.normalization import NormalizationService  # noqa: E402
from packages.rag.representations import SearchRepresentationService  # noqa: E402

RAW = ROOT / "data/raw"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--main", type=Path, default=RAW / "TUSAŞ_Tarifname Unsur Referans ve Tanım Verileri.xlsx"
    )
    parser.add_argument("--second", type=Path, default=RAW / "Tarifname_Unsurlar_EPO_Split.xlsx")
    parser.add_argument("--target", type=Path, default=RAW / "Kurumsal_Birlesik.xlsx")
    parser.add_argument("--apply", action="store_true", help="write, import and embed")
    parser.add_argument("--skip-embedding", action="store_true")
    args = parser.parse_args()

    plan = plan_merge(args.main, args.second)
    print(f"Ana dosya: {len(plan.main_rows)} satır")
    print(f"Eklenecek: {len(plan.added)} patent, {len(plan.added_rows)} satır")
    for patent in plan.added:
        print(f"  {patent.file_name}: {patent.title}, {patent.rows} satır")
    if not args.apply:
        print("Hiçbir şey değiştirilmedi. Uygulamak için --apply ekleyin.")
        return 0

    if args.target.exists():
        print(f"Birleşik dosya zaten var, kullanılıyor: {args.target.name}")
    else:
        write_merged(plan, args.target)
        print(f"Yazıldı: {args.target.name}")

    factory = PostgresSourceUnitOfWorkFactory(load_database_settings(ROOT / ".env"))
    outcome = ImportService(factory).import_file(
        ImportRequest(file_path=args.target, dataset_type=SourceDatasetType.PRIMARY)
    )
    if outcome.source is None or outcome.source.id is None:
        print(f"İçe aktarma tamamlanamadı: {outcome.attempt.error_code}", file=sys.stderr)
        return 1
    import_id = outcome.source.id
    print(f"İçe aktarma numarası: {import_id}")
    for label, step in (
        ("Kalite denetimi", lambda: DataQualityService(factory).analyze_import),
        ("Düzenleme", lambda: NormalizationService(factory).normalize_import),
        ("Kurumsal tanımlar", lambda: CorporateKnowledgeService(factory).build_import),
        ("Arama metinleri", lambda: SearchRepresentationService(factory).build_import),
    ):
        step()(import_id, persist=True)
        print(f"{label}: tamam")

    if args.skip_embedding:
        print("Vektörler üretilmedi; anlamsal arama bu veriyle henüz çalışmaz.")
        return 0
    from patent_api.embedding_cli import main as embed

    return embed(["--source-import-id", str(import_id), "--mode", "execute"])


if __name__ == "__main__":
    raise SystemExit(main())
