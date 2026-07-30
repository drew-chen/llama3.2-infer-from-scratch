"""Provide high-level neural-network layers for Llama."""

import math

import torch
from torch import nn
from transformers import LlamaConfig

from paged_inference.kernel.paged_attention import AttentionMetadata
from paged_inference.model.attention import LlamaAttention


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


class LlamaRotaryEmbedding(nn.Module):
    """Generate Llama rotary embeddings for flattened token positions."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        if config.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for rotary embeddings")

        rope_parameters = config.rope_parameters
        # Each pair of head dimensions rotates at a geometrically decreasing
        # frequency, allowing attention to encode relative token positions.
        frequencies = 1.0 / (
            float(rope_parameters["rope_theta"])
            ** (
                torch.arange(0, config.head_dim, 2, dtype=torch.float32)
                / config.head_dim
            )
        )
        frequencies = self._apply_llama3_scaling(
            frequencies,
            rope_parameters,
        )
        self.register_buffer("inv_freq", frequencies, persistent=False)

    @staticmethod
    def _apply_llama3_scaling(
        frequencies: torch.Tensor,
        rope_scaling: dict[str, object],
    ) -> torch.Tensor:
        rope_type = rope_scaling.get(
            "rope_type",
            rope_scaling.get("type", "default"),
        )
        if rope_type == "default":
            return frequencies
        if rope_type != "llama3":
            raise ValueError(f"unsupported RoPE scaling type: {rope_type}")

        factor = float(rope_scaling["factor"])
        low_frequency_factor = float(rope_scaling["low_freq_factor"])
        high_frequency_factor = float(rope_scaling["high_freq_factor"])
        original_context_length = int(rope_scaling["original_max_position_embeddings"])

        wavelengths = 2 * math.pi / frequencies
        low_frequency_wavelength = original_context_length / low_frequency_factor
        high_frequency_wavelength = original_context_length / high_frequency_factor
        # Llama 3 stretches low frequencies for longer contexts and smoothly
        # interpolates the frequencies near the original context boundary.
        scaled_frequencies = torch.where(
            wavelengths > low_frequency_wavelength,
            frequencies / factor,
            frequencies,
        )
        smooth_factor = (
            original_context_length / wavelengths - low_frequency_factor
        ) / (high_frequency_factor - low_frequency_factor)
        smoothed_frequencies = (
            1 - smooth_factor
        ) * scaled_frequencies / factor + smooth_factor * scaled_frequencies
        medium_frequency = (wavelengths >= high_frequency_wavelength) & (
            wavelengths <= low_frequency_wavelength
        )
        return torch.where(
            medium_frequency,
            smoothed_frequencies,
            scaled_frequencies,
        )

    def forward(
        self,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map positions ``[num_tokens]`` to two ``[num_tokens, head_dim]`` tensors."""

        # Convert every token position into one rotation angle per frequency,
        # then repeat the angles for the two halves rotated as pairs.
        frequencies = torch.outer(
            positions.to(dtype=torch.float32),
            self.inv_freq.to(device=positions.device),
        )
        embeddings = torch.cat((frequencies, frequencies), dim=-1)
        return embeddings.cos(), embeddings.sin()


class LlamaDecoderLayer(nn.Module):
    """Apply one attention, MLP, normalization, and residual block."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.self_attn = LlamaAttention(config)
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


class Sampler(nn.Module):
    """Sample one next-token ID per request using its temperature."""

    def forward(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
    ) -> torch.Tensor:
        """Sample token IDs ``[num_requests]`` from logits.

        ``logits`` has shape ``[num_requests, vocab_size]`` and
        ``temperatures`` has shape ``[num_requests]``. A temperature of zero
        selects the most likely token greedily.
        """

        if logits.ndim != 2:
            raise ValueError("logits must have shape [num_requests, vocab_size]")
        if temperatures.shape != (logits.shape[0],):
            raise ValueError("temperatures must contain one value per request")
        if torch.any(temperatures < 0):
            raise ValueError("temperatures must be non-negative")

        output_tokens = logits.argmax(dim=-1)
        sampling_indices = torch.nonzero(temperatures > 0, as_tuple=True)[0]
        if sampling_indices.numel() == 0:
            return output_tokens

        sampling_logits = logits[sampling_indices].float()
        sampling_temperatures = temperatures[sampling_indices].float()
        probabilities = torch.softmax(
            sampling_logits / sampling_temperatures.unsqueeze(-1),
            dim=-1,
        )
        output_tokens[sampling_indices] = torch.multinomial(
            probabilities,
            num_samples=1,
        ).squeeze(-1)
        return output_tokens
