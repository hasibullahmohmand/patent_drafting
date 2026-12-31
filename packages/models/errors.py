"""Model boundary errors without input text or provider secrets."""


class ModelError(RuntimeError):
    pass


class RateLimitError(ModelError):
    """The provider takes no more requests for now; the same request may succeed later."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def reason_for_expert(error: BaseException) -> str:
    """Why no model answer came, in the words of the expert's screen."""
    cause = error.__cause__ or error
    text = str(cause)
    if isinstance(cause, RateLimitError):
        return "model sağlayıcısının istek sınırı doldu"
    if "timed out" in text:
        return "model zamanında yanıt vermedi"
    if "402" in text:
        return "OpenRouter bakiyesi yetersiz"
    if "budget exhausted" in text:
        return "ayarlanan harcama sınırı doldu"
    if "HTTP request failed" in text:
        return "model sunucusuna ulaşılamadı"
    return "modelin yanıtı istenen biçimde değildi"
