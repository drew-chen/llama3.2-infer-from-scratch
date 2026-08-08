"""Select greedy next-token IDs from model logits."""

import torch
from torch import nn


class GreedySampler(nn.Module):
    """Select the highest-logit next-token ID for every request."""

    def forward(
        self,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        """Return greedy token IDs ``[num_requests]`` from logits.

        ``logits`` has shape ``[num_requests, vocab_size]``.
        """

        if logits.ndim != 2:
            raise ValueError("logits must have shape [num_requests, vocab_size]")
        return logits.argmax(dim=-1)
