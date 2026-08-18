"""Implement Llama grouped-query attention with a paged KV cache."""

import torch
from torch import nn
from transformers import LlamaConfig

from paged_inference.kernel.paged_attention import (
    AttentionBackend,
    AttentionMetadata,
    attention,
)
from paged_inference.model.layers.parallel import (
    DEFAULT_PARALLEL_CTX,
    ColumnParallelLinear,
    RowParallelLinear,
    TensorParallelContext,
)
from paged_inference.model.layers.rotary_embedding import apply_rotary_embedding


class LlamaAttention(nn.Module):
    """Run Llama grouped-query attention using a paged KV cache."""

    def __init__(
        self,
        config: LlamaConfig,
        attention_backend: AttentionBackend = "auto",
        *,
        parallel_ctx: TensorParallelContext = DEFAULT_PARALLEL_CTX,
    ) -> None:
        super().__init__()
        self.num_attention_heads = parallel_ctx.local_size(
            config.num_attention_heads, "num_attention_heads"
        )
        self.num_key_value_heads = parallel_ctx.local_size(
            config.num_key_value_heads, "num_key_value_heads"
        )
        self.head_dim = config.head_dim
        self.attention_backend = attention_backend

        query_size = config.num_attention_heads * config.head_dim
        key_value_size = config.num_key_value_heads * config.head_dim
        self.q_proj = ColumnParallelLinear(
            config.hidden_size,
            query_size,
            parallel_ctx=parallel_ctx,
        )
        self.k_proj = ColumnParallelLinear(
            config.hidden_size,
            key_value_size,
            parallel_ctx=parallel_ctx,
        )
        self.v_proj = ColumnParallelLinear(
            config.hidden_size,
            key_value_size,
            parallel_ctx=parallel_ctx,
        )
        self.o_proj = RowParallelLinear(
            query_size,
            config.hidden_size,
            parallel_ctx=parallel_ctx,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        layer_kv_cache: torch.Tensor,
        metadata: AttentionMetadata,
    ) -> torch.Tensor:
        """Return attention output for a flattened batch of tokens.

        The projections produce K/V vectors only for the tokens scheduled in
        this step. Those vectors are written to ``layer_kv_cache`` before
        attention so each query can attend to itself. Prefill and recomputation
        use the new dense Q/K/V tensors directly with causal SDPA. Decode reads
        the complete cached history through the request's block table.

        Shapes:
            hidden_states: ``[num_tokens, hidden_size]``
            position_embeddings: two ``[num_tokens, head_dim]`` tensors
            layer_kv_cache: ``[num_blocks, K/V, num_kv_heads, block_size,
                head_dim]``
            output: ``[num_tokens, hidden_size]``
        """

        queries = self.q_proj(hidden_states).unflatten(
            -1, (self.num_attention_heads, self.head_dim)
        )
        keys = self.k_proj(hidden_states).unflatten(
            -1, (self.num_key_value_heads, self.head_dim)
        )
        values = self.v_proj(hidden_states).unflatten(
            -1, (self.num_key_value_heads, self.head_dim)
        )
        queries, keys = apply_rotary_embedding(
            queries,
            keys,
            position_embeddings,
        )

        output = attention(
            queries,
            keys,
            values,
            layer_kv_cache,
            metadata,
            backend=self.attention_backend,
        )
        return self.o_proj(output.flatten(1))
