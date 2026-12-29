import pytest
from langchain_ollama import ChatOllama

from packages.models import llm
from packages.models.llm import OpenRouterChat, get_llm

CLOUD_MODEL = "openrouter:google/gemma-4-31b-it:free"


@pytest.fixture(autouse=True)
def no_real_key(monkeypatch):
    monkeypatch.setattr(llm, "load_dotenv", lambda: None)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)


def test_default_model_is_local():
    assert isinstance(get_llm(), ChatOllama)
    assert isinstance(get_llm("gemma4:e2b"), ChatOllama)


def test_confidential_text_never_goes_to_the_cloud(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    with pytest.raises(PermissionError):
        get_llm(CLOUD_MODEL)  # forgetting to say so counts as confidential
    with pytest.raises(PermissionError):
        get_llm(CLOUD_MODEL, confidential=True)


def test_cloud_model_is_used_for_public_text(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    model = get_llm(CLOUD_MODEL, confidential=False)
    assert isinstance(model, OpenRouterChat) and model.model_name == "google/gemma-4-31b-it:free"


def test_missing_key_gives_a_clear_error():
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        get_llm(CLOUD_MODEL, confidential=False)
