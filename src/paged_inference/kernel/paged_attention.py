"""Provide a readable PyTorch reference implementation of paged attention."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch.nn import functional as F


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

    def to(self, device: torch.device | str) -> AttentionMetadata:
        """Return metadata as ``torch.long`` tensors on ``device``."""

        return AttentionMetadata(
            query_start_locations=self.query_start_locations.to(
                device=device, dtype=torch.long
            ),
            sequence_lengths=self.sequence_lengths.to(device=device, dtype=torch.long),
            block_tables=self.block_tables.to(device=device, dtype=torch.long),
            slot_mapping=self.slot_mapping.to(device=device, dtype=torch.long),
        )


@torch.inference_mode()
def write_to_paged_cache(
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


def paged_attention_torch(
    queries: torch.Tensor,
    positions: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    metadata: AttentionMetadata,
) -> torch.Tensor:
    """Attend one decode token per request to its paged K/V history.

    The block tables identify all cached tokens in each request, including the
    decode token written immediately before this function is called.

    This readable PyTorch implementation loops over requests and materializes
    each request's paged K/V history as dense tensors before calling scaled
    dot-product attention.

    Shapes:
        queries: ``[num_scheduled_tokens, num_attention_heads, head_dim]``
        positions: ``[num_scheduled_tokens]``
        key_cache: ``[num_blocks, num_kv_heads, block_size, head_dim]``
        value_cache: ``[num_blocks, num_kv_heads, block_size, head_dim]``
        output: ``[num_scheduled_tokens, num_attention_heads, head_dim]``
    """

    query_counts = (
        metadata.query_start_locations[1:] - metadata.query_start_locations[:-1]
    )
    if queries.shape[0] != metadata.sequence_lengths.numel() or not torch.all(
        query_counts == 1
    ):
        raise ValueError("paged attention accepts exactly one decode token per request")

    output = torch.empty_like(queries)
    block_size = key_cache.shape[2]

    for request_idx in range(metadata.sequence_lengths.numel()):
        query_start = int(metadata.query_start_locations[request_idx].item())
        query_end = int(metadata.query_start_locations[request_idx + 1].item())
        sequence_length = int(metadata.sequence_lengths[request_idx].item())

        logical_positions = torch.arange(
            sequence_length,
            device=key_cache.device,
        )
        logical_blocks = torch.div(
            logical_positions,
            block_size,
            rounding_mode="floor",
        )
        block_offsets = logical_positions.remainder(block_size)
        physical_blocks = metadata.block_tables[request_idx][logical_blocks]

        # TODO: Replace this dense gather and per-request loop with a custom
        # paged-attention kernel. It should consume the block tables directly
        # and read physical cache pages while computing attention, without
        # materializing each request's complete K/V history.
        # Tensor indexing gathers the scattered pages into dense tensors in
        # logical token order: [sequence_length, num_kv_heads, head_dim].
        keys = key_cache[
            physical_blocks,
            :,
            block_offsets,
            :,
        ].to(queries.dtype)
        values = value_cache[
            physical_blocks,
            :,
            block_offsets,
            :,
        ].to(queries.dtype)
        request_queries = queries[query_start:query_end]
        request_output = F.scaled_dot_product_attention(
            request_queries.transpose(0, 1).unsqueeze(0),
            keys.transpose(0, 1).unsqueeze(0),
            values.transpose(0, 1).unsqueeze(0),
            dropout_p=0.0,
            # Let SDPA map grouped query heads to shared KV heads without an
            # explicit repeat_interleave in the reference implementation.
            enable_gqa=request_queries.shape[1] != keys.shape[1],
        )
        output[query_start:query_end] = request_output.squeeze(0).transpose(0, 1)

    return output


def paged_attention(
    queries: torch.Tensor,
    positions: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    metadata: AttentionMetadata,
    backend: AttentionBackend = "auto",
) -> torch.Tensor:
    """Run the selected paged-attention backend for decode tokens only.

    Every request must contribute exactly one query. Prefill and recomputation
    instead use dense SDPA through :func:`attention`.
    """

    if backend not in ("auto", "pytorch", "triton"):
        raise ValueError(f"unknown attention backend: {backend}")
    query_counts = (
        metadata.query_start_locations[1:] - metadata.query_start_locations[:-1]
    )
    if queries.shape[0] != metadata.sequence_lengths.numel() or not torch.all(
        query_counts == 1
    ):
        raise ValueError("paged attention accepts exactly one decode token per request")
    triton_tensors = (
        queries,
        positions,
        key_cache,
        value_cache,
        metadata.query_start_locations,
        metadata.sequence_lengths,
        metadata.block_tables,
    )
    triton_supported = (
        queries.is_cuda
        and all(tensor.device == queries.device for tensor in triton_tensors)
        and queries.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and queries.shape[-1] <= 256
        and queries.stride(-1) == 1
        and key_cache.stride(-1) == 1
        and value_cache.stride(-1) == 1
        and queries.shape[1] % key_cache.shape[1] == 0
    )
    if backend == "triton" and not triton_supported:
        raise ValueError(
            "Triton paged attention requires CUDA tensors with FP16, BF16, or "
            "FP32 contiguous head vectors, head_dim <= 256, and compatible GQA "
            "head counts"
        )
    if backend == "triton" or (backend == "auto" and triton_supported):
        from paged_inference.kernel.triton_paged_attention import (
            triton_paged_attention,
        )

        return triton_paged_attention(
            queries,
            positions,
            key_cache,
            value_cache,
            metadata.query_start_locations,
            metadata.sequence_lengths,
            metadata.block_tables,
        )
    return paged_attention_torch(
        queries,
        positions,
        key_cache,
        value_cache,
        metadata,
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
    positions: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    metadata: AttentionMetadata,
    backend: AttentionBackend = "auto",
) -> torch.Tensor:
    """Route prefill/recomputation to SDPA and decode to paged attention.

    A continuously batched step may contain both kinds of work. Each full
    request history uses its freshly projected dense K/V tensors with causal
    SDPA. One-token request slices are collected into a single decode batch and
    read their histories from the paged cache.
    """

    output = torch.empty_like(queries)
    decode_token_indices: list[int] = []
    decode_request_indices: list[int] = []

    for request_idx in range(metadata.sequence_lengths.numel()):
        query_start = int(metadata.query_start_locations[request_idx].item())
        query_end = int(metadata.query_start_locations[request_idx + 1].item())
        query_count = query_end - query_start
        sequence_length = int(metadata.sequence_lengths[request_idx].item())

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
                "each request must schedule either its full history for "
                "prefill/recomputation or one decode token"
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
        num_decode_requests = len(decode_request_indices)
        decode_metadata = AttentionMetadata(
            query_start_locations=torch.arange(
                num_decode_requests + 1,
                dtype=torch.long,
                device=metadata.query_start_locations.device,
            ),
            sequence_lengths=metadata.sequence_lengths[decode_requests],
            block_tables=metadata.block_tables[decode_requests],
            slot_mapping=metadata.slot_mapping.new_empty(0),
        )
        output[decode_tokens] = paged_attention(
            queries[decode_tokens],
            positions[decode_tokens],
            key_cache,
            value_cache,
            decode_metadata,
            backend,
        )

    return output
