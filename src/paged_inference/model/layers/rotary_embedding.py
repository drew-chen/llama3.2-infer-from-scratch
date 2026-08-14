"""Generate and apply Llama rotary position embeddings."""

import math

import torch
from torch import nn
from transformers import LlamaConfig


def _rotate_half(hidden_states: torch.Tensor) -> torch.Tensor:
    """Transform ``[x1, x2]`` into ``[-x2, x1]`` along the head dimension."""

    first_half, second_half = hidden_states.chunk(2, dim=-1)
    return torch.cat((-second_half, first_half), dim=-1)


def apply_rotary_embedding(
    queries: torch.Tensor,
    keys: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate Q and K using the cosine and sine values for each token position."""

    cos, sin = position_embeddings
    cos = cos.unsqueeze(1).to(dtype=queries.dtype)
    sin = sin.unsqueeze(1).to(dtype=queries.dtype)
    # This is a 2D rotation of each paired feature by its position-dependent
    # angle; applying it to both Q and K makes their dot product relative.
    return (
        queries * cos + _rotate_half(queries) * sin,
        keys * cos + _rotate_half(keys) * sin,
    )


class LlamaRotaryEmbedding(nn.Module):
    """Generate the position-dependent cosine and sine used to rotate Q and K."""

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
        frequencies = self._apply_llama3_scaling(frequencies, rope_parameters)
        self.register_buffer("inv_freq", frequencies, persistent=False)

    @staticmethod
    def _apply_llama3_scaling(
        frequencies: torch.Tensor,
        rope_parameters: dict[str, object],
    ) -> torch.Tensor:
        """Apply Llama 3's wavelength-dependent scaling to base RoPE frequencies."""

        rope_type = rope_parameters.get(
            "rope_type",
            rope_parameters.get("type", "default"),
        )
        if rope_type == "default":
            return frequencies
        if rope_type != "llama3":
            raise ValueError(f"unsupported RoPE scaling type: {rope_type}")

        factor = float(rope_parameters["factor"])
        low_frequency_factor = float(rope_parameters["low_freq_factor"])
        high_frequency_factor = float(rope_parameters["high_freq_factor"])
        original_context_length = int(
            rope_parameters["original_max_position_embeddings"]
        )

        wavelengths = 2 * math.pi / frequencies
        low_frequency_wavelength = original_context_length / low_frequency_factor
        high_frequency_wavelength = original_context_length / high_frequency_factor
        smooth_factor = (
            original_context_length / wavelengths - low_frequency_factor
        ) / (high_frequency_factor - low_frequency_factor)
        interpolated_frequencies = (
            (1 - smooth_factor) * frequencies / factor
            + smooth_factor * frequencies
        )

        # Preserve high frequencies, stretch low frequencies, and transition
        # smoothly between the two around the original context length.
        return torch.where(
            wavelengths < high_frequency_wavelength,
            frequencies,
            torch.where(
                wavelengths > low_frequency_wavelength,
                frequencies / factor,
                interpolated_frequencies,
            ),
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
