"""Read a scanned page with the local model. The expert must compare the text with the page."""

import base64
import io

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from PIL import Image

MAX_SIDE = 1600  # smaller letters are not readable
REQUEST = """Bu taranmış sayfadaki yazıyı aynen yaz.
Özetleme, düzeltme, açıklama veya yorum ekleme. Satır sırasını koru.
Okuyamadığın yere [okunamadı] yaz. Sayfada yazı yoksa yalnızca [boş] yaz."""


def read_scan(llm: BaseChatModel, page: bytes) -> str:
    with Image.open(io.BytesIO(page)) as opened:
        image = opened.convert("L")
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    output = io.BytesIO()
    image.save(output, "PNG")
    data = base64.b64encode(output.getvalue()).decode()
    message = HumanMessage([{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
                            {"type": "text", "text": REQUEST}])
    text = str(llm.invoke([message]).content).strip()
    return "" if text == "[boş]" else text
