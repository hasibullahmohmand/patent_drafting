"""Small Word files built by hand, with pictures linked the way Word links them."""

import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

_NAMESPACES = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
)


def write_docx(path: Path, content: list[str | bytes]) -> Path:
    """Text becomes a paragraph, bytes a picture; both in the given order."""
    body, links, media = [], [], {}
    for item in content:
        if isinstance(item, str):
            body.append(f"<w:p><w:r><w:t>{escape(item)}</w:t></w:r></w:p>")
            continue
        n = len(media) + 1
        media[f"word/media/image{n}.png"] = item
        links.append(f'<Relationship Id="rId{n}" Type="image" Target="media/image{n}.png"/>')
        body.append(f'<w:p><w:r><w:drawing><a:blip r:embed="rId{n}"/></w:drawing></w:r></w:p>')
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "word/document.xml",
            f"<w:document {_NAMESPACES}><w:body>{''.join(body)}</w:body></w:document>",
        )
        zf.writestr(
            "word/_rels/document.xml.rels", f"<Relationships>{''.join(links)}</Relationships>"
        )
        for name, data in media.items():
            zf.writestr(name, data)
    return path
