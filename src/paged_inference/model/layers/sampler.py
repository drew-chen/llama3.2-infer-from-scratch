"""Select next-token IDs from model logits."""

import torch
from torch import nn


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
