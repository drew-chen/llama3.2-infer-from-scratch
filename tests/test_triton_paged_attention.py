from unittest.mock import Mock

import pytest
import torch
from torch.nn import functional as F

from paged_inference.kernel.paged_attention import (
    AttentionMetadata,
    attention,
    paged_attention,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Triton paged attention requires CUDA"
)


def make_inputs(
    sequence_lengths: list[int],
    dtype: torch.dtype,
) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(7)
    device = torch.device("cuda")
    block_size = 4
    blocks_per_request = [
        (sequence_length + block_size - 1) // block_size
        for sequence_length in sequence_lengths
    ]
    max_blocks = max(blocks_per_request)
    num_blocks = sum(blocks_per_request)
    physical_blocks = torch.randperm(num_blocks, device=device)
    block_tables = torch.zeros(
        len(sequence_lengths), max_blocks, dtype=torch.long, device=device
    )
    block_start = 0
    for request_idx, request_blocks in enumerate(blocks_per_request):
        block_tables[request_idx, :request_blocks] = physical_blocks[
            block_start : block_start + request_blocks
        ]
        block_start += request_blocks

    queries = torch.randn(len(sequence_lengths), 4, 16, device=device, dtype=dtype)
    kv_cache = torch.randn(num_blocks, 2, 2, block_size, 16, device=device, dtype=dtype)
    return (
        queries,
        kv_cache[:, 0],
        kv_cache[:, 1],
        torch.tensor(sequence_lengths, device=device),
        block_tables,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@requires_cuda
def test_paged_attention__triton_matches_pytorch_for_variable_length_gqa_decode(
    dtype,
) -> None:
    inputs = make_inputs([7, 11], dtype)
    _, key_cache, value_cache, _, _ = inputs
    key_cache_before = key_cache.clone()
    value_cache_before = value_cache.clone()

    expected = paged_attention(*inputs, backend="pytorch")
    actual = paged_attention(*inputs, backend="triton")

    assert torch.allclose(actual, expected, atol=2e-2, rtol=2e-2)
    assert torch.equal(key_cache, key_cache_before)
    assert torch.equal(value_cache, value_cache_before)


@requires_cuda
def test_paged_attention__triton_handles_late_running_maximum() -> None:
    inputs = list(make_inputs([65], torch.float32))
    queries, key_cache, _, _, block_tables = inputs
    queries.fill_(1.0)
    key_cache.zero_()

    # Put the largest logit in the final kernel tile so online softmax must
    # rescale the earlier unnormalized accumulator without overflowing.
    block_size = key_cache.shape[2]
    final_block = block_tables[0, 64 // block_size]
    key_cache[final_block, :, 64 % block_size, :].fill_(100.0)

    expected = paged_attention(*inputs, backend="pytorch")
    actual = paged_attention(*inputs, backend="triton")

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_triton_paged_attention__requires_block_major_cache_views() -> None:
    from paged_inference.kernel.triton_paged_attention import triton_paged_attention

    queries = torch.empty(2, 4, 16).transpose(0, 1).contiguous().transpose(0, 1)
    kv_cache = torch.empty(1, 2, 2, 4, 16).transpose(3, 4)
    with pytest.raises(ValueError, match="block-major K/V cache views"):
        triton_paged_attention(
            queries,
            kv_cache[:, 0],
            kv_cache[:, 1],
            torch.tensor([4, 4]),
            torch.tensor([[0], [0]]),
        )


def test_paged_attention__auto_backend_falls_back_to_pytorch_on_cpu() -> None:
    queries = torch.zeros(2, 2, 4)
    kv_cache = torch.zeros(2, 2, 1, 4, 4)
    kv_cache[:, 1] = torch.arange(8.0).view(2, 1, 4, 1).expand(-1, -1, -1, 4)
    inputs = (
        queries,
        kv_cache[:, 0],
        kv_cache[:, 1],
        torch.tensor([2, 5]),
        torch.tensor([[0, 0], [0, 1]]),
    )

    expected = paged_attention(*inputs, backend="pytorch")
    actual = paged_attention(*inputs, backend="auto")

    assert torch.equal(expected[:, 0, 0], torch.tensor([0.5, 2.0]))
    assert torch.equal(actual, expected)
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        paged_attention(*inputs, backend="triton")


def test_attention__mixed_batch_uses_dense_prefill_and_paged_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import paged_inference.kernel.paged_attention as attention_module

    torch.manual_seed(7)
    queries = torch.randn(4, 2, 4)
    keys = torch.randn(4, 1, 4)
    values = torch.randn(4, 1, 4)
    kv_cache = torch.full((2, 2, 1, 4, 4), torch.nan)
    metadata = AttentionMetadata(
        query_start_locations=torch.tensor([0, 3, 4]),
        sequence_lengths=torch.tensor([3, 4]),
        block_tables=torch.tensor([[0], [1]]),
        slot_mapping=torch.empty(0, dtype=torch.long),
    )
    decode_calls: list[tuple[torch.Tensor, torch.Tensor, str]] = []

    def fake_paged_attention(
        decode_queries,
        _key_cache,
        _value_cache,
        sequence_lengths,
        block_tables,
        backend,
    ):
        decode_calls.append((sequence_lengths, block_tables, backend))
        return torch.full_like(decode_queries, 7.0)

    monkeypatch.setattr(attention_module, "paged_attention", fake_paged_attention)
    actual = attention(
        queries,
        keys,
        values,
        kv_cache[:, 0],
        kv_cache[:, 1],
        metadata,
        backend="triton",
    )
    expected_prefill = (
        F.scaled_dot_product_attention(
            queries[:3].transpose(0, 1).unsqueeze(0),
            keys[:3].transpose(0, 1).unsqueeze(0),
            values[:3].transpose(0, 1).unsqueeze(0),
            is_causal=True,
            enable_gqa=True,
        )
        .squeeze(0)
        .transpose(0, 1)
    )

    assert torch.allclose(actual[:3], expected_prefill)
    assert torch.equal(actual[3], torch.full_like(actual[3], 7.0))
    assert len(decode_calls) == 1
    sequence_lengths, block_tables, backend = decode_calls[0]
    assert torch.equal(sequence_lengths, torch.tensor([4]))
    assert torch.equal(block_tables, torch.tensor([[1]]))
    assert backend == "triton"


def test_attention__all_decode_uses_inputs_without_gathering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import paged_inference.kernel.paged_attention as attention_module

    queries = torch.randn(2, 2, 4)
    keys = torch.randn(2, 1, 4)
    values = torch.randn(2, 1, 4)
    kv_cache = torch.empty(2, 2, 1, 4, 4)
    metadata = AttentionMetadata(
        query_start_locations=torch.tensor([0, 1, 2]),
        sequence_lengths=torch.tensor([3, 5]),
        block_tables=torch.tensor([[0, 0], [1, 0]]),
        slot_mapping=torch.empty(0, dtype=torch.long),
        is_all_decode=True,
    )
    expected = torch.full_like(queries, 9.0)
    mock_paged_attention = Mock(return_value=expected)
    monkeypatch.setattr(attention_module, "paged_attention", mock_paged_attention)

    output = attention(
        queries,
        keys,
        values,
        kv_cache[:, 0],
        kv_cache[:, 1],
        metadata,
    )

    mock_paged_attention.assert_called_once()
    call_args = mock_paged_attention.call_args.args
    assert output is expected
    assert call_args[0] is queries
    assert call_args[3] is metadata.sequence_lengths
    assert call_args[4] is metadata.block_tables


def test_attention__triton_backend_uses_sdpa_for_prefill() -> None:
    queries = torch.randn(3, 2, 4)
    keys = torch.randn(3, 1, 4)
    values = torch.randn(3, 1, 4)
    metadata = AttentionMetadata(
        query_start_locations=torch.tensor([0, 3]),
        sequence_lengths=torch.tensor([3]),
        block_tables=torch.tensor([[0]]),
        slot_mapping=torch.empty(0, dtype=torch.long),
    )

    output = attention(
        queries,
        keys,
        values,
        torch.empty(1, 1, 4, 4),
        torch.empty(1, 1, 4, 4),
        metadata,
        backend="triton",
    )

    assert torch.isfinite(output).all()


def test_paged_attention__requires_one_query_per_request() -> None:
    with pytest.raises(ValueError, match="one decode token"):
        paged_attention(
            torch.randn(3, 2, 4),
            torch.randn(1, 1, 4, 4),
            torch.randn(1, 1, 4, 4),
            torch.tensor([3]),
            torch.tensor([[0]]),
        )
