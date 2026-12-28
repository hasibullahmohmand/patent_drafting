"""Explicit embedding runtime device and precision validation."""

from packages.domain.embeddings import EmbeddingConfig
from packages.models.errors import ModelError


def resolve_torch_dtype(config: EmbeddingConfig, torch):
    if config.device == "cpu":
        if config.precision != "float32":
            raise ModelError("CPU inference requires float32.")
        return torch.float32

    if config.device != "cuda":
        raise ModelError("Unsupported runtime device.")

    if not torch.cuda.is_available():
        raise ModelError("CUDA is unavailable.")

    if config.precision == "float32":
        return torch.float32

    if config.precision == "float16":
        return torch.float16

    if config.precision == "bfloat16":
        if not torch.cuda.is_bf16_supported():
            raise ModelError("CUDA bfloat16 is unsupported.")
        return torch.bfloat16

    raise ModelError("Unsupported runtime precision.")
