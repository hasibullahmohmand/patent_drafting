"""Deterministic fake chat model for automated, offline tests and infrastructure runs.

Why this module exists
----------------------
Tests must exercise the real LangChain/LangGraph path (callbacks, spans, retries, parsing) without
network access or cost. ``DeterministicFakeChatModel`` is a genuine ``BaseChatModel``: it emits the
same callback events as a provider model, reports token usage and a model ID, and answers through a
pure ``responder(messages, metadata) -> str`` function. Its outputs are scripted, so any metric from a
fake run is an infrastructure check, never a model result.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict

Responder = Callable[[Sequence[BaseMessage], dict], str]

FAKE_PROVIDER = "fake"


def _approx_tokens(text: str) -> int:
    return max(1, len(text.split()))


def message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "\n".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text")


class DeterministicFakeChatModel(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_id: str = "fake/deterministic-v1"
    responder: Responder
    calls: list = []

    @property
    def _llm_type(self) -> str:
        return "aries-deterministic-fake"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": self.model_id, "provider": FAKE_PROVIDER}

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        metadata = dict(getattr(run_manager, "metadata", None) or {})
        metadata.update({k: v for k, v in kwargs.items() if k in ("prompt_version", "data_classification")})
        text = self.responder(messages, metadata)
        self.calls.append({"metadata": metadata, "n_messages": len(messages)})
        prompt_tokens = sum(_approx_tokens(message_text(m)) for m in messages)
        completion_tokens = _approx_tokens(text)
        usage = {"input_tokens": prompt_tokens, "output_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens}
        message = AIMessage(content=text, usage_metadata=usage, response_metadata={"model_name": self.model_id, "provider": FAKE_PROVIDER})
        return ChatResult(
            generations=[ChatGeneration(message=message)],
            llm_output={"model_name": self.model_id, "token_usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}},
        )
