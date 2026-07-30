"""Load inference-engine configuration."""

from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoConfig, LlamaConfig

DEFAULT_MAX_CONTEXT_LENGTH = 4096
DEFAULT_KV_BLOCK_SIZE_TOKENS = 16


@dataclass(frozen=True, slots=True)
class EngineConfig:
    """Combine a model configuration with engine-owned runtime settings."""

    model_config: LlamaConfig
    max_context_length: int
    cache_dtype: torch.dtype
    kv_block_size_tokens: int

    @property
    def cache_dtype_bytes(self) -> int:
        """Return the number of bytes used by one cached scalar."""

        return self.cache_dtype.itemsize

    @property
    def kv_bytes_per_token(self) -> int:
        """Return total K/V cache bytes required for one token."""

        return (
            2
            * self.model_config.num_hidden_layers
            * self.model_config.num_key_value_heads
            * self.model_config.head_dim
            * self.cache_dtype_bytes
        )

    @property
    def kv_block_size_bytes(self) -> int:
        """Return the byte size of one physical KV-cache block."""

        return self.kv_block_size_tokens * self.kv_bytes_per_token

    @classmethod
    def from_hugging_face(
        cls,
        model_path: str | Path,
        *,
        max_context_length: int = DEFAULT_MAX_CONTEXT_LENGTH,
        kv_block_size_tokens: int = DEFAULT_KV_BLOCK_SIZE_TOKENS,
        cache_dtype: torch.dtype | str | None = None,
    ) -> EngineConfig:
        """Build engine configuration from a Hugging Face model config."""

        model_config = AutoConfig.from_pretrained(model_path)
        if not isinstance(model_config, LlamaConfig):
            raise TypeError(
                "only Llama models are supported, got "
                f"{type(model_config).__name__}"
            )

        if max_context_length > model_config.max_position_embeddings:
            raise ValueError(
                "max_context_length cannot exceed the model's "
                "max_position_embeddings "
                f"({model_config.max_position_embeddings})"
            )

        if isinstance(cache_dtype, str):
            resolved_cache_dtype = getattr(torch, cache_dtype)
        else:
            resolved_cache_dtype = cache_dtype or model_config.dtype
        if resolved_cache_dtype is None:
            resolved_cache_dtype = torch.get_default_dtype()

        return cls(
            model_config=model_config,
            max_context_length=max_context_length,
            cache_dtype=resolved_cache_dtype,
            kv_block_size_tokens=kv_block_size_tokens,
        )
