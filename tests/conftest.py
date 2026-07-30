from collections.abc import Callable

import pytest
import torch
from transformers import LlamaConfig

from paged_inference.config import EngineConfig

type ConfigFactory = Callable[..., EngineConfig]


@pytest.fixture
def make_config() -> ConfigFactory:
    """Return a factory for small model configurations used in unit tests."""

    model_defaults = {
        "max_position_embeddings": 128,
        "vocab_size": 128,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": True,
        "pad_token_id": None,
        "rope_parameters": {"rope_theta": 500_000.0, "rope_type": "default"},
        "dtype": torch.bfloat16,
    }

    def factory(**overrides: object) -> EngineConfig:
        engine_values = {
            "max_context_length": overrides.pop("max_context_length", 128),
            "cache_dtype": overrides.pop("cache_dtype", torch.bfloat16),
            "kv_block_size_tokens": overrides.pop("kv_block_size_tokens", 16),
        }
        return EngineConfig(
            model_config=LlamaConfig(**(model_defaults | overrides)),
            **engine_values,
        )

    return factory
