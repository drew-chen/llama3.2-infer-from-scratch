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
    query_positions: list[list[int]],
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, AttentionMetadata]:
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

    flattened_positions = [
        position
        for request_positions in query_positions
        for position in request_positions
    ]
    query_counts = [len(request_positions) for request_positions in query_positions]
    query_start_locations = [0]
    for query_count in query_counts:
        query_start_locations.append(query_start_locations[-1] + query_count)

    queries = torch.randn(len(flattened_positions), 4, 16, device=device, dtype=dtype)
    key_cache = torch.randn(num_blocks, 2, block_size, 16, device=device, dtype=dtype)
    value_cache = torch.randn_like(key_cache)
    metadata = AttentionMetadata(
        query_start_locations=torch.tensor(query_start_locations, device=device),
        sequence_lengths=torch.tensor(sequence_lengths, device=device),
        block_tables=block_tables,
        slot_mapping=torch.empty(0, dtype=torch.long, device=device),
    )
    return (
        queries,
        torch.tensor(flattened_positions, device=device),
        key_cache,
        value_cache,
        metadata,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@requires_cuda
def test_triton_matches_pytorch_for_variable_length_gqa_decode(dtype) -> None:
    inputs = make_inputs([7, 11], [[6], [10]], dtype)

    expected = paged_attention(*inputs, backend="pytorch")
    actual = paged_attention(*inputs, backend="triton")

    assert torch.allclose(actual, expected, atol=2e-2, rtol=2e-2)


@requires_cuda
def test_triton_online_softmax_handles_a_late_running_maximum() -> None:
    inputs = list(make_inputs([65], [[64]], torch.float32))
    queries, _, key_cache, _, metadata = inputs
    queries.fill_(1.0)
    key_cache.zero_()

    # Put the largest logit in the final kernel tile so online softmax must
    # rescale the earlier unnormalized accumulator without overflowing.
    final_block = metadata.block_tables[0, 64 // key_cache.shape[2]]
    key_cache[final_block, :, 64 % key_cache.shape[2], :].fill_(100.0)

    expected = paged_attention(*inputs, backend="pytorch")
    actual = paged_attention(*inputs, backend="triton")

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_auto_backend_falls_back_to_pytorch_on_cpu() -> None:
    queries = torch.randn(1, 2, 4)
    key_cache = torch.randn(1, 1, 4, 4)
    value_cache = torch.randn_like(key_cache)
    positions = torch.tensor([2])
    metadata = AttentionMetadata(
        query_start_locations=torch.tensor([0, 1]),
        sequence_lengths=torch.tensor([3]),
        block_tables=torch.tensor([[0]]),
        slot_mapping=torch.empty(0, dtype=torch.long),
    )

    expected = paged_attention(
        queries, positions, key_cache, value_cache, metadata, backend="pytorch"
    )
    actual = paged_attention(
        queries, positions, key_cache, value_cache, metadata, backend="auto"
    )

    assert torch.equal(actual, expected)
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        paged_attention(
            queries, positions, key_cache, value_cache, metadata, backend="triton"
        )


def test_mixed_attention_uses_dense_sdpa_for_prefill_and_paged_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import paged_inference.kernel.paged_attention as attention_module

    torch.manual_seed(7)
    queries = torch.randn(4, 2, 4)
    keys = torch.randn(4, 1, 4)
    values = torch.randn(4, 1, 4)
    positions = torch.tensor([0, 1, 2, 3])
    key_cache = torch.full((2, 1, 4, 4), torch.nan)
    value_cache = torch.full_like(key_cache, torch.nan)
    metadata = AttentionMetadata(
        query_start_locations=torch.tensor([0, 3, 4]),
        sequence_lengths=torch.tensor([3, 4]),
        block_tables=torch.tensor([[0], [1]]),
        slot_mapping=torch.empty(0, dtype=torch.long),
    )
    decode_calls: list[tuple[torch.Tensor, AttentionMetadata, str]] = []

    def fake_paged_attention(
        decode_queries,
        decode_positions,
        _key_cache,
        _value_cache,
        decode_metadata,
        backend,
    ):
        decode_calls.append((decode_positions, decode_metadata, backend))
        return torch.full_like(decode_queries, 7.0)

    monkeypatch.setattr(attention_module, "paged_attention", fake_paged_attention)
    actual = attention(
        queries,
        keys,
        values,
        positions,
        key_cache,
        value_cache,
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
    decode_positions, decode_metadata, backend = decode_calls[0]
    assert torch.equal(decode_positions, torch.tensor([3]))
    assert torch.equal(decode_metadata.sequence_lengths, torch.tensor([4]))
    assert torch.equal(decode_metadata.block_tables, torch.tensor([[1]]))
    assert backend == "triton"


def test_explicit_triton_backend_still_uses_sdpa_for_prefill() -> None:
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
        torch.arange(3),
        torch.empty(1, 1, 4, 4),
        torch.empty(1, 1, 4, 4),
        metadata,
        backend="triton",
    )

    assert torch.isfinite(output).all()


def test_paged_attention_rejects_prefill_queries() -> None:
    metadata = AttentionMetadata(
        query_start_locations=torch.tensor([0, 3]),
        sequence_lengths=torch.tensor([3]),
        block_tables=torch.tensor([[0]]),
        slot_mapping=torch.empty(0, dtype=torch.long),
    )

    with pytest.raises(ValueError, match="one decode token"):
        paged_attention(
            torch.randn(3, 2, 4),
            torch.arange(3),
            torch.randn(1, 1, 4, 4),
            torch.randn(1, 1, 4, 4),
            metadata,
        )
