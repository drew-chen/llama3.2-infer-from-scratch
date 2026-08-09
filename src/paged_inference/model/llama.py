"""Define the compact Llama-like model used for inference."""

import torch
from torch import nn
from transformers import LlamaConfig

from paged_inference.kernel.paged_attention import AttentionBackend, AttentionMetadata
from paged_inference.model.layers import LlamaDecoderLayer, LlamaRotaryEmbedding
from paged_inference.model.layers.parallel import (
    DEFAULT_PARALLEL_CTX,
    TensorParallelContext,
)


class LlamaForCausalLM(nn.Module):
    """Build the decoder-only Llama model used for causal generation.

    The runner flattens scheduled tokens from all requests into one batch. After
    the decoder layers, only each request's last scheduled token is projected to
    vocabulary logits for next-token sampling.
    """

    def __init__(
        self,
        config: LlamaConfig,
        attention_backend: AttentionBackend = "auto",
        *,
        parallel_ctx: TensorParallelContext = DEFAULT_PARALLEL_CTX,
    ) -> None:
        super().__init__()
        if config.hidden_size != config.num_attention_heads * config.head_dim:
            raise ValueError("hidden_size must equal num_attention_heads * head_dim")
        if config.num_attention_heads % config.num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )
        if config.num_attention_heads % parallel_ctx.size != 0:
            raise ValueError(
                "num_attention_heads must be divisible by tensor_parallel_size"
            )
        if config.num_key_value_heads % parallel_ctx.size != 0:
            raise ValueError(
                "num_key_value_heads must be divisible by tensor_parallel_size"
            )
        if config.intermediate_size % parallel_ctx.size != 0:
            raise ValueError(
                "intermediate_size must be divisible by tensor_parallel_size"
            )

        self.parallel_ctx = parallel_ctx

        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
        )
        self.rotary_emb = LlamaRotaryEmbedding(config)
        self.layers = nn.ModuleList(
            LlamaDecoderLayer(
                config,
                attention_backend,
                parallel_ctx=parallel_ctx,
            )
            for _ in range(config.num_hidden_layers)
        )
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
        )

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: torch.Tensor,
        metadata: AttentionMetadata,
    ) -> torch.Tensor:
        """Return next-token logits for each request.

        Shapes:
            input_ids: ``[num_tokens]``
            positions: ``[num_tokens]``
            kv_cache: ``[num_layers, num_blocks, K/V, num_kv_heads,
                block_size, head_dim]``
            output: ``[num_requests, vocab_size]``
        """

        if input_ids.ndim != 1:
            raise ValueError("input_ids must have shape [num_tokens]")
        if positions.shape != input_ids.shape:
            raise ValueError("positions must contain one value per input token")
        if kv_cache.shape[0] != len(self.layers):
            raise ValueError("kv_cache must contain one cache tensor per layer")

        device = self.embed_tokens.weight.device
        input_ids = input_ids.to(device=device, dtype=torch.long)
        positions = positions.to(device=device, dtype=torch.long)
        metadata = metadata.to(device)
        hidden_states = self.embed_tokens(input_ids)
        position_embeddings = self.rotary_emb(positions)
        for layer_idx, decoder_layer in enumerate(self.layers):
            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings,
                kv_cache[layer_idx],
                metadata,
            )
        hidden_states = self.norm(hidden_states)

        last_query_indices = metadata.query_start_locations[1:] - 1
        if torch.any(last_query_indices < 0):
            raise ValueError("every request must schedule at least one token")
        selected_hidden_states = hidden_states[
            last_query_indices.to(device=hidden_states.device, dtype=torch.long)
        ]
        return self.lm_head(selected_hidden_states)
