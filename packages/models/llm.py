"""Choose the language model: on this computer (Ollama) or in the cloud (OpenRouter).

Cloud models may only see public or invented text. Whoever calls `get_llm` must say
so with `confidential=False`; anything else stays on this computer.
"""

import os

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from packages.models.local_llm import local_llm

CLOUD = "openrouter:"  # e.g. openrouter:google/gemma-4-31b-it:free


class OpenRouterChat(ChatOpenAI):
    """Asks for structured answers as a function call; the free models do not enforce a JSON schema."""

    def with_structured_output(self, schema=None, *, method="function_calling", **kwargs):
        return super().with_structured_output(schema, method=method, **kwargs)


def get_llm(model: str | None = None, *, confidential: bool = True) -> BaseChatModel:
    """'qwen3.5:4b' runs in Ollama, 'openrouter:<model id>' runs in the cloud."""
    if not model or not model.startswith(CLOUD):
        return local_llm(model)
    if confidential:
        raise PermissionError("Confidential text must not be sent to a cloud model.")
    load_dotenv()  # reads OPENROUTER_API_KEY from the .env file
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("OPENROUTER_API_KEY is missing. Add it to the .env file.")
    return OpenRouterChat(
        model=model.removeprefix(CLOUD),
        base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        api_key=key,
        temperature=0,
        max_retries=0,  # hidden retries would use up the free requests of the day
        timeout=120,
    )
