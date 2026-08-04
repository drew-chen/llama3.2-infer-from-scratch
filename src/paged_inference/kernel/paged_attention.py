"""Provide a readable PyTorch reference implementation of paged attention."""

from dataclasses import dataclass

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


def paged_attention(
    queries: torch.Tensor,
    positions: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    metadata: AttentionMetadata,
) -> torch.Tensor:
    """Attend each request's queries to its paged causal K/V history.

    The queries contain only tokens scheduled in the current step. The block
    tables identify all cached tokens in each request, including both earlier
    tokens and the current tokens written immediately before this function is
    called.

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
        query_positions = positions[query_start:query_end]
        is_full_prefill = request_queries.shape[0] == sequence_length
        # Full prefill uses SDPA's causal mode. A single decode query is the
        # newest token and can attend to its entire history without a mask.
        # Only a future partial/chunked prefill needs an explicit offset mask.
        causal_mask = None
        if not is_full_prefill and request_queries.shape[0] > 1:
            causal_mask = logical_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
        request_output = F.scaled_dot_product_attention(
            request_queries.transpose(0, 1).unsqueeze(0),
            keys.transpose(0, 1).unsqueeze(0),
            values.transpose(0, 1).unsqueeze(0),
            attn_mask=causal_mask,
            dropout_p=0.0,
            is_causal=is_full_prefill,
            # Let SDPA map grouped query heads to shared KV heads without an
            # explicit repeat_interleave in the reference implementation.
            enable_gqa=request_queries.shape[1] != keys.shape[1],
        )
        output[query_start:query_end] = request_output.squeeze(0).transpose(0, 1)

    return output
