"""Implement paged attention directly over the KV cache with Triton."""

import torch
import triton
import triton.language as tl

_AUTOTUNE_CONFIGS = [
    triton.Config(
        {"TOKENS_PER_ITERATION": tokens_per_iteration},
        num_warps=num_warps,
    )
    for tokens_per_iteration in (16, 32, 64)
    for num_warps in (4, 8)
]


@triton.autotune(
    configs=_AUTOTUNE_CONFIGS,
    key=[
        "AUTOTUNE_BATCH_BUCKET",
        "AUTOTUNE_SEQUENCE_BUCKET",
        "NUM_QUERY_HEADS",
        "NUM_KV_HEADS",
        "HEAD_DIM",
        "BLOCK_SIZE",
    ],
    cache_results=True,
)
@triton.jit
def _paged_attention_kernel(
    queries,
    sequence_lengths,
    block_tables,
    key_cache,
    value_cache,
    output,
    # These tuning-only buckets partition the autotuner cache but do not
    # participate in attention math.
    AUTOTUNE_BATCH_BUCKET: tl.constexpr,
    AUTOTUNE_SEQUENCE_BUCKET: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_BLOCKS_PER_REQUEST: tl.constexpr,
    TOKENS_PER_ITERATION: tl.constexpr,
    PADDED_HEAD_DIM: tl.constexpr,
):
    """Compute one query-head row per Triton program using online softmax."""

    query_idx = tl.program_id(0)
    query_head_idx = tl.program_id(1)
    kv_head_idx = query_head_idx // (NUM_QUERY_HEADS // NUM_KV_HEADS)
    sequence_length = tl.load(sequence_lengths + query_idx)

    head_offsets = tl.arange(0, PADDED_HEAD_DIM)
    head_mask = head_offsets < HEAD_DIM
    query_offsets = (
        query_idx * NUM_QUERY_HEADS + query_head_idx
    ) * HEAD_DIM + head_offsets
    query = tl.load(
        queries + query_offsets,
        mask=head_mask,
        other=0.0,
    ).to(tl.float32)

    # Online softmax avoids materializing a [query, sequence] score matrix.
    # As in FlashAttention-2, the output accumulator stays unnormalized inside
    # the loop and is divided by the final denominator only once at the end.
    maximum = -float("inf")
    denominator = 0.0
    accumulator = tl.zeros((PADDED_HEAD_DIM,), tl.float32)
    for token_start in range(
        0, NUM_BLOCKS_PER_REQUEST * BLOCK_SIZE, TOKENS_PER_ITERATION
    ):
        token_offsets = token_start + tl.arange(0, TOKENS_PER_ITERATION)
        token_mask = token_offsets < sequence_length
        logical_blocks = token_offsets // BLOCK_SIZE
        block_offsets = token_offsets % BLOCK_SIZE
        physical_blocks = tl.load(
            block_tables + query_idx * NUM_BLOCKS_PER_REQUEST + logical_blocks,
            mask=token_mask,
            other=0,
        )
        cache_offsets = (
            (physical_blocks[:, None] * 2 * NUM_KV_HEADS + kv_head_idx) * BLOCK_SIZE
            + block_offsets[:, None]
        ) * HEAD_DIM + head_offsets[None, :]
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
        output + query_offsets,
        accumulator / denominator,
        mask=head_mask,
    )


def triton_paged_attention(
    queries: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    sequence_lengths: torch.Tensor,
    block_tables: torch.Tensor,
) -> torch.Tensor:
    """Attend to paged K/V data without first gathering dense histories.

    Paged decode has exactly one query per request, so the query index is also
    the request index. The kernel launches one program per query head and reads
    physical cache pages through ``block_tables`` while computing an online
    softmax.
    """

    num_kv_heads, block_size, head_dim = key_cache.shape[1:]
    cache_strides = (
        2 * num_kv_heads * block_size * head_dim,
        block_size * head_dim,
        head_dim,
        1,
    )
    if key_cache.stride() != cache_strides or value_cache.stride() != cache_strides:
        raise ValueError("Triton paged attention requires block-major K/V cache views")
    if not queries.is_cuda:
        raise ValueError("Triton paged attention requires CUDA tensors")

    num_queries, num_query_heads, head_dim = queries.shape
    output = torch.empty_like(queries)
    padded_head_dim = triton.next_power_of_2(head_dim)
    _paged_attention_kernel[(num_queries, num_query_heads)](
        queries,
        sequence_lengths,
        block_tables,
        key_cache,
        value_cache,
        output,
        # Bucket only the autotuning decision. The exact block-table size below
        # still specializes the compiled loop bound, so bucketing changes no
        # attention semantics and avoids retuning at every KV-block boundary.
        AUTOTUNE_BATCH_BUCKET=triton.next_power_of_2(num_queries),
        AUTOTUNE_SEQUENCE_BUCKET=triton.next_power_of_2(
            block_tables.shape[1] * block_size
        ),
        NUM_QUERY_HEADS=num_query_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        BLOCK_SIZE=block_size,
        NUM_BLOCKS_PER_REQUEST=block_tables.shape[1],
        PADDED_HEAD_DIM=padded_head_dim,
    )
    return output
