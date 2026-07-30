from collections.abc import Callable
from dataclasses import replace

import pytest

from paged_inference.config import EngineConfig

type ConfigFactory = Callable[..., EngineConfig]


@pytest.fixture
def make_config() -> ConfigFactory:
    """Return a factory for small model configurations used in unit tests."""

    base_config = EngineConfig(
        model_max_context_length=128,
        max_context_length=128,
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-5,
        hidden_act="silu",
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=True,
        pad_token_id=None,
        rope_theta=500_000.0,
        rope_scaling=None,
        model_dtype="bfloat16",
        cache_dtype="bfloat16",
        kv_block_size_tokens=16,
    )

    def factory(**overrides: object) -> EngineConfig:
        return replace(base_config, **overrides)

    return factory
