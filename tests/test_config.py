import json
from pathlib import Path

import pytest
import torch

from paged_inference.config import EngineConfig


def write_hugging_face_config(
    directory: Path,
    **overrides: object,
) -> Path:
    hugging_face_config = {
        "model_type": "llama",
        "max_position_embeddings": 131_072,
        "vocab_size": 128,
        "hidden_size": 2048,
        "intermediate_size": 8192,
        "num_hidden_layers": 16,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": True,
        "rope_theta": 500_000.0,
        "torch_dtype": "bfloat16",
    }
    hugging_face_config.update(overrides)

    config_path = directory / "config.json"
    config_path.write_text(json.dumps(hugging_face_config), encoding="utf-8")
    return config_path


def test_from_hugging_face__loads_config_and_derives_kv_sizes(tmp_path: Path) -> None:
    write_hugging_face_config(tmp_path)

    config = EngineConfig.from_hugging_face(tmp_path)

    assert config.model_config.max_position_embeddings == 131_072
    assert config.max_context_length == 4096
    assert config.model_config.rms_norm_eps == 1e-5
    assert config.model_config.tie_word_embeddings is True
    assert config.kv_block_size_tokens == 16
    assert config.cache_dtype_bytes == 2
    assert config.kv_bytes_per_token == 32_768
    assert config.kv_block_size_bytes == 524_288


def test_from_hugging_face__accepts_config_file_and_engine_overrides(
    tmp_path: Path,
) -> None:
    config_path = write_hugging_face_config(tmp_path)

    config = EngineConfig.from_hugging_face(
        config_path,
        max_context_length=8192,
        kv_block_size_tokens=32,
        cache_dtype="float8_e4m3fn",
    )

    assert config.max_context_length == 8192
    assert config.kv_block_size_tokens == 32
    assert config.cache_dtype_bytes == 1
    assert config.kv_block_size_bytes == 524_288


def test_from_hugging_face__rejects_context_length_larger_than_model_limit(
    tmp_path: Path,
) -> None:
    write_hugging_face_config(tmp_path, max_position_embeddings=2048)

    with pytest.raises(ValueError, match="cannot exceed"):
        EngineConfig.from_hugging_face(tmp_path)


def test_from_hugging_face__uses_rank_local_kv_heads(tmp_path: Path) -> None:
    write_hugging_face_config(tmp_path)

    config = EngineConfig.from_hugging_face(tmp_path, tensor_parallel_size=4)

    assert config.local_num_key_value_heads == 2
    assert config.kv_bytes_per_token == 8192
    assert config.kv_block_size_bytes == 131_072


@pytest.mark.parametrize("name", ["max_context_length", "kv_block_size_tokens"])
@pytest.mark.parametrize("value", [0, -1])
def test_engine_config__requires_positive_sizes(
    make_config, name: str, value: int
) -> None:
    with pytest.raises(ValueError, match=f"{name} must be positive"):
        make_config(**{name: value})


@pytest.mark.parametrize("name", ["max_context_length", "kv_block_size_tokens"])
def test_engine_config__requires_integer_sizes(make_config, name: str) -> None:
    with pytest.raises(TypeError, match=f"{name} must be an integer"):
        make_config(**{name: True})


def test_engine_config__requires_floating_point_cache_dtype(make_config) -> None:
    with pytest.raises(ValueError, match="cache_dtype must be floating point"):
        make_config(cache_dtype=torch.int64)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {
                "hidden_size": 1920,
                "num_attention_heads": 30,
                "num_key_value_heads": 6,
            },
            "num_attention_heads",
        ),
        ({"num_key_value_heads": 7}, "num_key_value_heads"),
        ({"intermediate_size": 8190}, "intermediate_size"),
        ({"vocab_size": 127}, "vocab_size"),
    ],
)
def test_from_hugging_face__rejects_indivisible_tensor_parallel_dimensions(
    tmp_path: Path,
    overrides: dict[str, int],
    message: str,
) -> None:
    write_hugging_face_config(tmp_path, **overrides)

    with pytest.raises(ValueError, match=message):
        EngineConfig.from_hugging_face(tmp_path, tensor_parallel_size=4)
