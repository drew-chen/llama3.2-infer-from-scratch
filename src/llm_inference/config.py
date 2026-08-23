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
    tensor_parallel_size: int = 1

    def __post_init__(self) -> None:
        """Validate engine settings and tensor-parallel dimensions."""

        for name, value in (
            ("max_context_length", self.max_context_length),
            ("kv_block_size_tokens", self.kv_block_size_tokens),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")

        if not isinstance(self.cache_dtype, torch.dtype):
            raise TypeError("cache_dtype must be a torch dtype")
        if not self.cache_dtype.is_floating_point:
            raise ValueError("cache_dtype must be floating point")

        if not isinstance(self.tensor_parallel_size, int) or isinstance(
            self.tensor_parallel_size, bool
        ):
            raise TypeError("tensor_parallel_size must be an integer")
        if self.tensor_parallel_size <= 0:
            raise ValueError("tensor_parallel_size must be positive")

        partitioned_dimensions = {
            "num_attention_heads": self.model_config.num_attention_heads,
            "num_key_value_heads": self.model_config.num_key_value_heads,
            "intermediate_size": self.model_config.intermediate_size,
            "vocab_size": self.model_config.vocab_size,
        }
        for name, size in partitioned_dimensions.items():
            if size % self.tensor_parallel_size != 0:
                raise ValueError(f"{name} must be divisible by tensor_parallel_size")

    @property
    def cache_dtype_bytes(self) -> int:
        """Return the number of bytes used by one cached scalar."""

        return self.cache_dtype.itemsize

    @property
    def kv_bytes_per_token(self) -> int:
        """Return per-GPU K/V cache bytes required for one token."""

        return (
            2
            * self.model_config.num_hidden_layers
            * self.local_num_key_value_heads
            * self.model_config.head_dim
            * self.cache_dtype_bytes
        )

    @property
    def local_num_key_value_heads(self) -> int:
        """Return the number of KV heads stored by one tensor-parallel rank."""

        return self.model_config.num_key_value_heads // self.tensor_parallel_size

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
        tensor_parallel_size: int = 1,
    ) -> "EngineConfig":
        """Build engine configuration from a Hugging Face model config."""

        model_config = AutoConfig.from_pretrained(model_path)
        if not isinstance(model_config, LlamaConfig):
            raise TypeError(
                f"only Llama models are supported, got {type(model_config).__name__}"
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
            tensor_parallel_size=tensor_parallel_size,
        )
