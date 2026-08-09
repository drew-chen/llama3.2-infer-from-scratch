"""Implement Llama's gated feed-forward layer."""

import torch
from torch import nn
from transformers import LlamaConfig

from paged_inference.model.layers.parallel import (
    DEFAULT_PARALLEL_CTX,
    ColumnParallelLinear,
    RowParallelLinear,
    TensorParallelContext,
)


class LlamaMLP(nn.Module):
    """Apply Llama's gated feed-forward transformation."""

    def __init__(
        self,
        config: LlamaConfig,
        *,
        parallel_ctx: TensorParallelContext = DEFAULT_PARALLEL_CTX,
    ) -> None:
        super().__init__()
        if config.hidden_act != "silu":
            raise ValueError(f"unsupported hidden activation: {config.hidden_act}")

        self.gate_proj = ColumnParallelLinear(
            config.hidden_size,
            config.intermediate_size,
            bias=config.mlp_bias,
            parallel_ctx=parallel_ctx,
        )
        self.up_proj = ColumnParallelLinear(
            config.hidden_size,
            config.intermediate_size,
            bias=config.mlp_bias,
            parallel_ctx=parallel_ctx,
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=config.mlp_bias,
            parallel_ctx=parallel_ctx,
        )
        self.act_fn = nn.SiLU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Transform states from ``[..., hidden_size]`` to the same shape.

        The gate and up projections temporarily produce tensors shaped
        ``[..., intermediate_size]``.
        """

        return self.down_proj(
            self.act_fn(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        )
