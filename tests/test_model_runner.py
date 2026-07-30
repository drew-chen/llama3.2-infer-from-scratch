import pytest
import torch

from paged_inference.model.runner import ModelRunner


def test_allocates_head_major_kv_cache(make_config) -> None:
    config = make_config(num_key_value_heads=4)
    runner = ModelRunner(config, num_kv_blocks=3, device="cpu")

    assert runner.kv_cache.shape == (2, 3, 2, 4, 16, 8)
    assert runner.kv_cache.dtype is torch.bfloat16
    assert runner.kv_cache.device.type == "cpu"
    assert runner.kv_cache.numel() * runner.kv_cache.element_size() == (
        3 * config.kv_block_size_bytes
    )
    assert runner.model.embed_tokens.weight.dtype is torch.bfloat16


def test_rejects_empty_physical_block_pool(make_config) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        ModelRunner(
            make_config(num_key_value_heads=4),
            num_kv_blocks=0,
            device="cpu",
        )
