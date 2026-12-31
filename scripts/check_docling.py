"""Compare Docling with the built-in reader on real documents. Reads only; sends nothing.

uv run --all-packages --group documents python scripts/check_docling.py [file or folder ...]
Without a path the documents already uploaded to the application are read.
"""

import argparse
import os
import tempfile
import time
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

# start_app.ps1 closes the model store for its PowerShell window; this check has to download.
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

from packages.documents.docling_reader import (  # noqa: E402
    docling_wanted,
    download_pdf_models,
    read_blocks,
)
from packages.documents.parsing import DocumentParserService  # noqa: E402


def _documents(paths: list[Path]) -> list[Path]:
    found = [
        f
        for p in paths
        for f in ([p] if p.is_file() else sorted(p.rglob("*")))
        if f.suffix.lower() in (".docx", ".pdf") and not f.name.startswith("~$")
    ]
    return list({sha256(f.read_bytes()).hexdigest(): f for f in found}.values())


def _read_a_scanned_page() -> None:
    """A page that is only a picture: finding its words needs every PDF model."""
    from PIL import Image, ImageDraw, ImageFont

    with tempfile.TemporaryDirectory() as folder:
        page = Image.new("RGB", (1240, 1754), "white")
        ImageDraw.Draw(page).text(
            (120, 200), "Pim yay ve kapak", font=ImageFont.load_default(56), fill="black"
        )
        file = Path(folder) / "taranmis.pdf"
        page.save(file, resolution=150)
        words = " ".join(b.text for b in read_blocks(file)).casefold()
    if "kapak" not in words:
        raise RuntimeError(f"Taranmış sayfa okunamadı, gelen metin: {words!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, default=[Path("storage/projects")])
    documents = _documents(parser.parse_args().paths)
    if not docling_wanted():
        print("RESULT: FAIL (Docling kurulu değil ya da PATENT_DOCUMENT_READER=builtin)")
        return 1
    try:
        # The application runs without internet access to model stores, so they come down here.
        print("PDF modelleri hazırlanıyor (ilk seferde storage/models/docling içine iner)...")
        download_pdf_models()
        _read_a_scanned_page()
        print("PASS  PDF modelleri hazır, taranmış örnek sayfa okundu")
        pdf_ready = True
    except Exception as error:
        pdf_ready = False
        print(f"FAIL  PDF okuma hazır değil, PDF eski okuyucuyla okunur: {str(error)[:300]}")
    if not documents:
        print("RESULT: FAIL (okunacak .docx ya da .pdf bulunamadı)")
        return 1
    service, unused = DocumentParserService(), 0
    for file in documents:
        # Figures are written next to the document, so a temporary copy is read.
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / f"belge{file.suffix.lower()}"
            copy.write_bytes(file.read_bytes())
            source = SimpleNamespace(
                source_id="kontrol",
                version=1,
                sha256=sha256(copy.read_bytes()).hexdigest(),
                storage_ref=str(copy),
            )
            read = service._parse_docx if copy.suffix == ".docx" else service._parse_pdf
            plain = read(source, copy)
            started = time.perf_counter()
            result = service._prefer_docling(plain, copy)
            seconds = time.perf_counter() - started
        used = result.notes.startswith("Read with Docling")
        unused += not used
        letters = [sum(len(s.text) for s in r.spans) for r in (plain, result)]
        print(
            f"{'PASS' if used else 'ESKİ'}  {file.name[:50]:50}  metin {letters[0]} -> "
            f"{letters[1]} harf, şekil {len(plain.extracted_visuals)} -> "
            f"{len(result.extracted_visuals)}, {seconds:.1f} sn"
        )
        if not used:
            print(f"      {result.notes[-200:]}")
    if unused:
        print(f"RESULT: FAIL ({unused} belge eski okuyucuyla okundu)")
    elif not pdf_ready:
        print("RESULT: FAIL (Word hazır, PDF modelleri eksik)")
    else:
        print("RESULT: PASS")
    return int(bool(unused) or not pdf_ready)


if __name__ == "__main__":
    raise SystemExit(main())
