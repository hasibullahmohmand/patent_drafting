"""OpenRouter access through LangChain's ChatOpenAI: rate limit, budget, cache, JSON output."""

import base64
import hashlib
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from .config import Settings

BASE_URL = "https://openrouter.ai/api/v1"
PERSONAL_DATA = re.compile(
    r"\b\d{11}\b|[\w.+-]+@[\w-]+\.[\w.]+|(?<!\d)(?:\+90|0)\s?5\d{2}[\s-]?\d{3}[\s-]?\d{2}"
)


class BudgetExceeded(RuntimeError):
    pass


class OutputError(RuntimeError):
    """The model answered, but not with usable JSON."""


def explain(error: Exception) -> str:
    """Turn the common OpenRouter refusals into something one can act on."""
    hints = {
        401: "Anahtar geçersiz.",
        402: "Hesapta bakiye yok.",
        404: "Bu model bulunamadı ya da veri saklamayan bir sağlayıcısı yok. Başka model seçin; "
        "metin gizli değilse --egitim-izni ile deneyin.",
        429: "İstek sınırına takıldı (ücretsiz modeller: dakikada 20). Biraz bekleyin veya "
        "başka model seçin.",
    }
    hint = hints.get(getattr(error, "status_code", None), "")
    return f"{hint} [{type(error).__name__}: {str(error)[:250]}]".strip()


def is_free(model: str) -> bool:
    return model.endswith(":free") or model == "openrouter/free"


def api_key() -> str:
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise SystemExit("OPENROUTER_API_KEY boş. Anahtarı .env dosyasına yazın (README, 1. adım).")
    return key


def make_chat(model: str, settings: Settings) -> ChatOpenAI:
    if not is_free(model) and not settings.allow_paid:
        raise SystemExit(f"'{model}' ücretli. Kullanmak için --ucretli ve --butce verin.")
    # "deny" keeps the request away from providers that store prompts or train on them.
    collection = "allow" if settings.allow_provider_training else "deny"
    limiter = InMemoryRateLimiter(
        requests_per_second=settings.requests_per_minute / 60, max_bucket_size=1
    )
    return ChatOpenAI(
        model=model,
        base_url=BASE_URL,
        api_key=api_key(),
        temperature=0,
        max_tokens=settings.max_tokens,
        timeout=180,
        max_retries=4,
        rate_limiter=limiter if is_free(model) else None,
        extra_body={"provider": {"data_collection": collection}, "usage": {"include": True}},
    )


def parse_json[S: BaseModel](text: str, schema: type[S]) -> S:
    """Accept plain JSON, fenced JSON or JSON after a sentence of explanation."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise OutputError("Yanıtta JSON yok.")
    try:
        return schema.model_validate_json(text[start : end + 1])
    except ValidationError as error:
        raise OutputError(f"JSON şemaya uymuyor: {str(error)[:300]}") from None


def _picture(path: Path) -> dict:
    kind = "png" if path.suffix == ".png" else "jpeg"
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/{kind};base64,{data}"}}


@dataclass
class Spending:
    """Shared by generator and judge, so that the limits cover the whole experiment."""

    requests: int = 0
    cost: float = 0.0


class Model:
    """One model role: generator or judge."""

    def __init__(
        self,
        chat: BaseChatModel,
        name: str,
        settings: Settings,
        cache: Path,
        spending: Spending | None = None,
    ) -> None:
        self.chat, self.name, self.settings = chat, name, settings
        self.cache = cache / "llm"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.spending = spending or Spending()

    def ask[S: BaseModel](
        self,
        system: str,
        user: str,
        schema: type[S],
        *,
        repetition: int = 1,
        images: Sequence[Path] = (),
    ) -> S:
        """Return validated output. One repair round; a repeated question costs nothing."""
        if PERSONAL_DATA.search(user):
            raise OutputError(
                "Metinde kişisel veri var (TC no, telefon veya e-posta); gönderilmedi."
            )
        pictures = [_picture(path) for path in images]
        shape = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        messages = [
            SystemMessage(f"{system}\n\nYalnızca şu JSON şemasına uyan bir JSON döndür:\n{shape}"),
            HumanMessage([{"type": "text", "text": user}, *pictures] if pictures else user),
        ]
        seed = f"{self.name}|{repetition}|{messages[0].content}|{user}"
        seed += "".join(p["image_url"]["url"] for p in pictures)
        file = self.cache / f"{hashlib.sha256(seed.encode()).hexdigest()}.json"
        if file.exists():
            return schema.model_validate_json(file.read_text(encoding="utf-8"))
        for attempt in (1, 2):
            reply = self._call(messages)
            try:
                result = parse_json(str(reply.text), schema)
            except OutputError as error:
                if attempt == 2:
                    raise
                note = f"{error} Aynı yanıtı geçerli JSON olarak yeniden ver."
                messages += [AIMessage(str(reply.text) or "-"), HumanMessage(note)]
                continue
            file.write_text(result.model_dump_json(), encoding="utf-8")
            return result
        raise AssertionError("unreachable")

    def _call(self, messages) -> AIMessage:
        if self.spending.requests >= self.settings.max_requests:
            raise BudgetExceeded(f"İstek sınırı doldu ({self.spending.requests}).")
        if self.settings.allow_paid and self.spending.cost >= self.settings.max_cost_usd:
            raise BudgetExceeded(f"Bütçe doldu (${self.spending.cost:.3f}).")
        self.spending.requests += 1
        reply = self.chat.invoke(messages)
        self.spending.cost += (reply.response_metadata.get("token_usage") or {}).get("cost") or 0.0
        return reply
