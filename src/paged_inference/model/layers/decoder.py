"""Implement one Llama decoder layer."""

import torch
from torch import nn
from transformers import LlamaConfig

from paged_inference.kernel.paged_attention import AttentionBackend, AttentionMetadata
from paged_inference.model.layers.attention import LlamaAttention
from paged_inference.model.layers.mlp import LlamaMLP


class LlamaDecoderLayer(nn.Module):
    """Apply one pre-normalized attention and MLP layer with residual connections."""

    def __init__(
        self, config: LlamaConfig, attention_backend: AttentionBackend = "auto"
    ) -> None:
        super().__init__()
        self.self_attn = LlamaAttention(config, attention_backend)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = nn.RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.post_attention_layernorm = nn.RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        layer_kv_cache: torch.Tensor,
        metadata: AttentionMetadata,
    ) -> torch.Tensor:
        """Return decoded states for a flattened batch of tokens.

        Shapes:
            hidden_states: ``[num_tokens, hidden_size]``
            position_embeddings: two ``[num_tokens, head_dim]`` tensors
            positions: ``[num_tokens]``
            layer_kv_cache: ``[num_blocks, K/V, num_kv_heads, block_size,
                head_dim]``
            output: ``[num_tokens, hidden_size]``
        """

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states,
            position_embeddings,
            positions,
            layer_kv_cache,
            metadata,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states
