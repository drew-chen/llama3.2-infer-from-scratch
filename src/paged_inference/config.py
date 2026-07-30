"""Load inference-engine configuration."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch

DEFAULT_MAX_CONTEXT_LENGTH = 4096
DEFAULT_KV_BLOCK_SIZE_TOKENS = 16


@dataclass(frozen=True, slots=True)
class EngineConfig:
    """Model dimensions and engine-owned runtime settings."""

    model_max_context_length: int
    max_context_length: int
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    hidden_act: str
    attention_bias: bool
    mlp_bias: bool
    tie_word_embeddings: bool
    pad_token_id: int | None
    rope_theta: float
    rope_scaling: dict[str, object] | None
    model_dtype: str
    cache_dtype: str
    kv_block_size_tokens: int

    @property
    def cache_dtype_bytes(self) -> int:
        """Return the number of bytes used by one cached scalar."""

        return getattr(torch, self.cache_dtype).itemsize

    @property
    def kv_bytes_per_token(self) -> int:
        """Return total K/V cache bytes required for one token."""

        return (
            2
            * self.num_hidden_layers
            * self.num_key_value_heads
            * self.head_dim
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
        cache_dtype: str | None = None,
    ) -> EngineConfig:
        """Build engine configuration from a Hugging Face config.json."""

        config_path = Path(model_path)
        if config_path.is_dir():
            config_path /= "config.json"

        with config_path.open(encoding="utf-8") as config_file:
            hugging_face_config = json.load(config_file)

        model_max_context_length = hugging_face_config["max_position_embeddings"]

        if max_context_length > model_max_context_length:
            raise ValueError(
                "max_context_length cannot exceed the model's "
                f"max_position_embeddings ({model_max_context_length})"
            )

        resolved_cache_dtype = cache_dtype or hugging_face_config["torch_dtype"]

        return cls(
            model_max_context_length=model_max_context_length,
            max_context_length=max_context_length,
            vocab_size=hugging_face_config["vocab_size"],
            hidden_size=hugging_face_config["hidden_size"],
            intermediate_size=hugging_face_config["intermediate_size"],
            num_hidden_layers=hugging_face_config["num_hidden_layers"],
            num_attention_heads=hugging_face_config["num_attention_heads"],
            num_key_value_heads=hugging_face_config["num_key_value_heads"],
            head_dim=hugging_face_config["head_dim"],
            rms_norm_eps=hugging_face_config["rms_norm_eps"],
            hidden_act=hugging_face_config.get("hidden_act", "silu"),
            attention_bias=hugging_face_config.get("attention_bias", False),
            mlp_bias=hugging_face_config.get("mlp_bias", False),
            tie_word_embeddings=hugging_face_config.get("tie_word_embeddings", False),
            pad_token_id=hugging_face_config.get("pad_token_id"),
            rope_theta=hugging_face_config.get("rope_theta", 10_000.0),
            rope_scaling=hugging_face_config.get("rope_scaling"),
            model_dtype=hugging_face_config["torch_dtype"],
            cache_dtype=resolved_cache_dtype,
            kv_block_size_tokens=kv_block_size_tokens,
        )
