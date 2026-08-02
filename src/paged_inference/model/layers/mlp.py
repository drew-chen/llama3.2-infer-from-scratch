"""Implement Llama's gated feed-forward layer."""

import torch
from torch import nn
from transformers import LlamaConfig


class LlamaMLP(nn.Module):
    """Apply Llama's gated feed-forward transformation."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        if config.hidden_act != "silu":
            raise ValueError(f"unsupported hidden activation: {config.hidden_act}")

        self.gate_proj = nn.Linear(
            config.hidden_size,
            config.intermediate_size,
            bias=config.mlp_bias,
        )
        self.up_proj = nn.Linear(
            config.hidden_size,
            config.intermediate_size,
            bias=config.mlp_bias,
        )
        self.down_proj = nn.Linear(
            config.intermediate_size,
            config.hidden_size,
            bias=config.mlp_bias,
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
