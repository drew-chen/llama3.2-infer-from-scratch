"""Provide a readable PyTorch reference implementation of paged attention."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch.nn import functional as F

from paged_inference.kernel.triton_paged_attention import triton_paged_attention


@dataclass(slots=True)
class AttentionMetadata:
    """Describe one flattened, continuously batched attention step.

    ``block_tables`` maps every logical block in each request's complete
    sequence to a physical cache block. In contrast, ``slot_mapping`` is only
    for the new K/V vectors computed in the current forward pass: it contains
    one physical write location per scheduled token and no entries for
    previously cached tokens. During first prefill this normally covers the full
    prompt; during decode it covers the latest generated token; after preemption
    it covers the full token history being recomputed.

    Shapes:
        query_start_locations: [num_requests + 1]
        sequence_lengths: [num_requests]
        block_tables: [num_requests, max_blocks_per_request]
        slot_mapping: [num_scheduled_tokens]

    """

    query_start_locations: torch.Tensor
    sequence_lengths: torch.Tensor
    block_tables: torch.Tensor
    slot_mapping: torch.Tensor
    # True when query row i is the one decode token for request i.
    is_all_decode: bool = False


@torch.inference_mode()
def _write_to_paged_cache(
    keys: torch.Tensor,
    values: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write the current step's K/V vectors into their assigned cache slots.

    A slot is a flattened ``physical_block * block_size + block_offset``
    location. ``slot_mapping`` describes only the new K/V vectors passed to
    this function. K/V vectors cached by earlier forward passes remain
    untouched.

    Shapes:
        keys: ``[num_scheduled_tokens, num_kv_heads, head_dim]``
        values: ``[num_scheduled_tokens, num_kv_heads, head_dim]``
        key_cache: ``[num_blocks, num_kv_heads, block_size, head_dim]``
        value_cache: ``[num_blocks, num_kv_heads, block_size, head_dim]``
        slot_mapping: ``[num_scheduled_tokens]``
    """

    block_size = key_cache.shape[2]
    physical_blocks = torch.div(slot_mapping, block_size, rounding_mode="floor")
    block_offsets = slot_mapping.remainder(block_size)
    key_cache[physical_blocks, :, block_offsets, :] = keys.to(key_cache.dtype)
    value_cache[physical_blocks, :, block_offsets, :] = values.to(value_cache.dtype)


AttentionBackend = Literal["auto", "pytorch", "triton"]


def _paged_attention_torch(
    queries: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    sequence_lengths: torch.Tensor,
    block_tables: torch.Tensor,
) -> torch.Tensor:
    """Attend one decode token per request to its paged K/V history.

    The block tables identify all cached tokens in each request, including the
    decode token written immediately before this function is called.

    This readable PyTorch implementation gathers every request into a padded
    dense batch and delegates the attention calculation to SDPA.

    Shapes:
        queries: ``[num_scheduled_tokens, num_attention_heads, head_dim]``
        key_cache: ``[num_blocks, num_kv_heads, block_size, head_dim]``
        value_cache: ``[num_blocks, num_kv_heads, block_size, head_dim]``
        sequence_lengths: ``[num_decode_requests]``
        block_tables: ``[num_decode_requests, max_blocks_per_request]``
        output: ``[num_scheduled_tokens, num_attention_heads, head_dim]``
    """

    block_size = key_cache.shape[2]
    max_sequence_length = int(sequence_lengths.max().item())
    token_offsets = torch.arange(max_sequence_length, device=key_cache.device)
    valid_tokens = token_offsets[None, :] < sequence_lengths[:, None]
    logical_blocks = torch.div(token_offsets, block_size, rounding_mode="floor")
    block_offsets = token_offsets.remainder(block_size)
    physical_blocks = block_tables[:, logical_blocks]

    # Gather [request, token, KV head, head dimension]. Invalid padded slots
    # may refer to uninitialized cache memory, so zero them before SDPA.
    padding_mask = ~valid_tokens[:, :, None, None]
    keys = key_cache[physical_blocks, :, block_offsets, :].masked_fill(padding_mask, 0)
    values = value_cache[physical_blocks, :, block_offsets, :].masked_fill(
        padding_mask, 0
    )
    output = F.scaled_dot_product_attention(
        queries.unsqueeze(2),
        keys.transpose(1, 2).to(queries.dtype),
        values.transpose(1, 2).to(queries.dtype),
        attn_mask=valid_tokens[:, None, None, :],
        dropout_p=0.0,
        enable_gqa=queries.shape[1] != keys.shape[2],
    )
    return output.squeeze(2)


def paged_attention(
    queries: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    sequence_lengths: torch.Tensor,
    block_tables: torch.Tensor,
    backend: AttentionBackend = "auto",
) -> torch.Tensor:
    """Run the selected paged-attention backend for decode tokens only.

    Every row in ``sequence_lengths`` and ``block_tables`` must correspond to
    exactly one query. Prefill and recomputation instead use dense SDPA through
    :func:`attention`.
    """

    if backend not in ("auto", "pytorch", "triton"):
        raise ValueError(f"unknown attention backend: {backend}")
    if queries.shape[0] != sequence_lengths.numel():
        raise ValueError("paged attention accepts exactly one decode token per request")
    if backend == "triton" or (backend == "auto" and queries.is_cuda):
        return triton_paged_attention(
            queries,
            key_cache,
            value_cache,
            sequence_lengths,
            block_tables,
        )
    return _paged_attention_torch(
        queries,
        key_cache,
        value_cache,
        sequence_lengths,
        block_tables,
    )


def _prefill_attention(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    """Run causal SDPA directly over one request's newly projected Q/K/V."""

    output = F.scaled_dot_product_attention(
        queries.transpose(0, 1).unsqueeze(0),
        keys.transpose(0, 1).unsqueeze(0),
        values.transpose(0, 1).unsqueeze(0),
        dropout_p=0.0,
        is_causal=True,
        enable_gqa=queries.shape[1] != keys.shape[1],
    )
    return output.squeeze(0).transpose(0, 1)


def attention(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    kv_cache: torch.Tensor,
    metadata: AttentionMetadata,
    backend: AttentionBackend = "auto",
) -> torch.Tensor:
    """Route prefill/recomputation to SDPA and decode to paged attention.

    First write the new K/V vectors to their assigned cache slots. Prefill and
    recomputation use the dense K/V tensors with causal SDPA, while decode reads
    the cached K/V history through paged attention.
    """

    # Indexing the contiguous block-major cache creates zero-copy K/V views.
    key_cache = kv_cache[:, 0]
    value_cache = kv_cache[:, 1]
    _write_to_paged_cache(
        keys,
        values,
        key_cache,
        value_cache,
        metadata.slot_mapping,
    )

    if metadata.is_all_decode:
        # The mixed-batch path selects decode rows with index tensors. Here
        # those indices would only be [0, 1, ..., num_requests - 1], making the
        # gathers and output scatter identity operations.
        return paged_attention(
            queries,
            key_cache,
            value_cache,
            metadata.sequence_lengths,
            metadata.block_tables,
            backend,
        )

    output = torch.empty_like(queries)
    decode_token_indices: list[int] = []
    decode_request_indices: list[int] = []
    query_start_locations: list[int] = metadata.query_start_locations.tolist()
    sequence_lengths: list[int] = metadata.sequence_lengths.tolist()
    for request_idx, sequence_length in enumerate(sequence_lengths):
        query_start = query_start_locations[request_idx]
        query_end = query_start_locations[request_idx + 1]
        query_count = query_end - query_start

        if query_count == sequence_length:
            output[query_start:query_end] = _prefill_attention(
                queries[query_start:query_end],
                keys[query_start:query_end],
                values[query_start:query_end],
            )
        elif query_count == 1:
            decode_token_indices.append(query_start)
            decode_request_indices.append(request_idx)
        else:
            raise ValueError(
                "each request must schedule either all tokens for prefill or "
                "recomputation, or one token for decode"
            )

    if decode_token_indices:
        decode_tokens = torch.tensor(
            decode_token_indices, dtype=torch.long, device=queries.device
        )
        decode_requests = torch.tensor(
            decode_request_indices,
            dtype=torch.long,
            device=metadata.sequence_lengths.device,
        )
        output[decode_tokens] = paged_attention(
            queries[decode_tokens],
            key_cache,
            value_cache,
            metadata.sequence_lengths[decode_requests],
            metadata.block_tables[decode_requests],
            backend,
        )

    return output
