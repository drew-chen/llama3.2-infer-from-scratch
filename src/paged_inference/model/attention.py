"""Implement Llama's grouped-query attention projections and RoPE."""

import torch
from torch import nn
from transformers import LlamaConfig

from paged_inference.kernel.paged_attention import (
    AttentionMetadata,
    paged_attention,
    write_to_paged_cache,
)


def _rotate_half(hidden_states: torch.Tensor) -> torch.Tensor:
    """Rotate pairs represented by the two halves of the head dimension."""

    first_half, second_half = hidden_states.chunk(2, dim=-1)
    return torch.cat((-second_half, first_half), dim=-1)


def _apply_rotary_embedding(
    queries: torch.Tensor,
    keys: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply ``[num_tokens, head_dim]`` cosine and sine values to Q and K."""

    cos, sin = position_embeddings
    cos = cos.unsqueeze(1).to(dtype=queries.dtype)
    sin = sin.unsqueeze(1).to(dtype=queries.dtype)
    # This is a 2D rotation of each paired feature by its position-dependent
    # angle; applying it to both Q and K makes their dot product relative.
    return (
        queries * cos + _rotate_half(queries) * sin,
        keys * cos + _rotate_half(keys) * sin,
    )


class LlamaAttention(nn.Module):
    """Run Llama grouped-query attention using a paged KV cache."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_key_value_groups = (
            config.num_attention_heads // config.num_key_value_heads
        )

        query_size = config.num_attention_heads * config.head_dim
        key_value_size = config.num_key_value_heads * config.head_dim
        self.q_proj = nn.Linear(
            config.hidden_size, query_size, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, key_value_size, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, key_value_size, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            query_size, config.hidden_size, bias=config.attention_bias
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        layer_kv_cache: torch.Tensor,
        metadata: AttentionMetadata,
    ) -> torch.Tensor:
        """Return attention output for a flattened batch of tokens.

        The projections produce K/V vectors only for the tokens scheduled in
        this step. Those vectors are written to ``layer_kv_cache`` before
        attention so each query can attend to itself. The paged-attention
        operation then reads the request's complete history using its block
        table; previously cached slots are not rewritten.

        Shapes:
            hidden_states: ``[num_tokens, hidden_size]``
            position_embeddings: two ``[num_tokens, head_dim]`` tensors
            positions: ``[num_tokens]``
            layer_kv_cache: ``[num_blocks, K/V, num_kv_heads, block_size,
                head_dim]``
            output: ``[num_tokens, hidden_size]``
        """

        num_tokens = hidden_states.shape[0]
        queries = self.q_proj(hidden_states).view(
            num_tokens, self.num_attention_heads, self.head_dim
        )
        keys = self.k_proj(hidden_states).view(
            num_tokens, self.num_key_value_heads, self.head_dim
        )
        values = self.v_proj(hidden_states).view(
            num_tokens, self.num_key_value_heads, self.head_dim
        )
        queries, keys = _apply_rotary_embedding(queries, keys, position_embeddings)

        key_cache = layer_kv_cache[:, 0]
        value_cache = layer_kv_cache[:, 1]
        write_to_paged_cache(
            keys,
            values,
            key_cache,
            value_cache,
            metadata.slot_mapping,
        )
        output = paged_attention(
            queries,
            positions,
            key_cache,
            value_cache,
            metadata,
            self.num_key_value_groups,
        )
        return self.o_proj(output.flatten(1))
