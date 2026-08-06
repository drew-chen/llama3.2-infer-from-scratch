"""Implement paged attention directly over the KV cache with Triton."""

import torch
import triton
import triton.language as tl

# A small RTX 4080 sweep favored this fixed setting for common decode batches.
# The README records the alternatives; autotuning is intentionally out of scope.
TOKENS_PER_ITERATION = 32
NUM_WARPS = 4


@triton.jit
def _paged_attention_kernel(
    queries,
    positions,
    request_indices,
    sequence_lengths,
    block_tables,
    key_cache,
    value_cache,
    output,
    query_stride_token: tl.constexpr,
    query_stride_head: tl.constexpr,
    block_table_stride_request: tl.constexpr,
    cache_stride_block: tl.constexpr,
    cache_stride_head: tl.constexpr,
    cache_stride_token: tl.constexpr,
    output_stride_token: tl.constexpr,
    output_stride_head: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MAX_SEQUENCE_LENGTH: tl.constexpr,
    TOKENS_PER_ITERATION: tl.constexpr,
    PADDED_HEAD_DIM: tl.constexpr,
):
    """Compute one query-head row per Triton program using online softmax."""

    query_idx = tl.program_id(0)
    query_head_idx = tl.program_id(1)
    kv_head_idx = query_head_idx // (NUM_QUERY_HEADS // NUM_KV_HEADS)
    request_idx = tl.load(request_indices + query_idx)
    sequence_length = tl.load(sequence_lengths + request_idx)
    query_position = tl.load(positions + query_idx)

    head_offsets = tl.arange(0, PADDED_HEAD_DIM)
    head_mask = head_offsets < HEAD_DIM
    query = tl.load(
        queries
        + query_idx * query_stride_token
        + query_head_idx * query_stride_head
        + head_offsets,
        mask=head_mask,
        other=0.0,
    ).to(tl.float32)

    # Online softmax avoids materializing a [query, sequence] score matrix.
    # As in FlashAttention-2, the output accumulator stays unnormalized inside
    # the loop and is divided by the final denominator only once at the end.
    maximum = -float("inf")
    denominator = 0.0
    accumulator = tl.zeros((PADDED_HEAD_DIM,), tl.float32)
    for token_start in range(0, MAX_SEQUENCE_LENGTH, TOKENS_PER_ITERATION):
        token_offsets = token_start + tl.arange(0, TOKENS_PER_ITERATION)
        token_mask = (token_offsets < sequence_length) & (
            token_offsets <= query_position
        )
        logical_blocks = token_offsets // BLOCK_SIZE
        block_offsets = token_offsets % BLOCK_SIZE
        physical_blocks = tl.load(
            block_tables + request_idx * block_table_stride_request + logical_blocks,
            mask=token_offsets < sequence_length,
            other=0,
        )
        cache_offsets = (
            physical_blocks[:, None] * cache_stride_block
            + kv_head_idx * cache_stride_head
            + block_offsets[:, None] * cache_stride_token
            + head_offsets[None, :]
        )
        cache_mask = token_mask[:, None] & head_mask[None, :]
        keys = tl.load(key_cache + cache_offsets, mask=cache_mask, other=0.0)
        scores = tl.sum(keys.to(tl.float32) * query[None, :], axis=1)
        scores *= 1.0 / (HEAD_DIM**0.5)
        scores = tl.where(token_mask, scores, -float("inf"))

        block_maximum = tl.max(scores, axis=0)
        new_maximum = tl.maximum(maximum, block_maximum)
        # Rescaling for a new running maximum is still required for stability;
        # this is distinct from repeatedly normalizing the accumulated output.
        old_scale = tl.exp(maximum - new_maximum)
        probabilities = tl.exp(scores - new_maximum)
        denominator = denominator * old_scale + tl.sum(probabilities, axis=0)
        values = tl.load(value_cache + cache_offsets, mask=cache_mask, other=0.0)
        accumulator = accumulator * old_scale + tl.sum(
            probabilities[:, None] * values.to(tl.float32), axis=0
        )
        maximum = new_maximum

    tl.store(
        output
        + query_idx * output_stride_token
        + query_head_idx * output_stride_head
        + head_offsets,
        accumulator / denominator,
        mask=head_mask,
    )


def triton_paged_attention(
    queries: torch.Tensor,
    positions: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    query_start_locations: torch.Tensor,
    sequence_lengths: torch.Tensor,
    block_tables: torch.Tensor,
) -> torch.Tensor:
    """Attend to paged K/V data without first gathering dense histories.

    This wrapper creates one request index per flattened query token. The
    kernel then launches one program per query head and reads physical cache
    pages through ``block_tables`` while computing an online softmax.
    """

    num_queries, num_query_heads, head_dim = queries.shape
    num_kv_heads = key_cache.shape[1]
    block_size = key_cache.shape[2]
    query_counts = query_start_locations[1:] - query_start_locations[:-1]
    request_indices = torch.repeat_interleave(
        torch.arange(sequence_lengths.numel(), device=queries.device), query_counts
    )
    output = torch.empty_like(queries)
    padded_head_dim = triton.next_power_of_2(head_dim)
    max_sequence_length = block_tables.shape[1] * block_size
    _paged_attention_kernel[(num_queries, num_query_heads)](
        queries,
        positions,
        request_indices,
        sequence_lengths,
        block_tables,
        key_cache,
        value_cache,
        output,
        queries.stride(0),
        queries.stride(1),
        block_tables.stride(0),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        output.stride(0),
        output.stride(1),
        NUM_QUERY_HEADS=num_query_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        BLOCK_SIZE=block_size,
        MAX_SEQUENCE_LENGTH=max_sequence_length,
        TOKENS_PER_ITERATION=TOKENS_PER_ITERATION,
        PADDED_HEAD_DIM=padded_head_dim,
        num_warps=NUM_WARPS,
    )
    return output
