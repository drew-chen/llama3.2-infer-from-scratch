"""Greedily select next-token IDs from vocabulary-parallel model logits.

The LM head partitions vocabulary rows across tensor-parallel ranks, so no rank
materializes the full logit vector. Greedy decoding needs only the best candidate
from each rank. Those candidates are gathered to rank zero, which selects the
global winner. Softmax is unnecessary because it does not change which logit is
largest.
"""

import torch
import torch.distributed as dist
from torch import nn

from llm_inference.model.layers.parallel import (
    DEFAULT_PARALLEL_CTX,
    TensorParallelContext,
)


class GreedySampler(nn.Module):
    """Greedily select global token IDs from rank-local vocabulary logits."""

    def __init__(
        self,
        parallel_ctx: TensorParallelContext = DEFAULT_PARALLEL_CTX,
    ) -> None:
        super().__init__()
        self.parallel_ctx = parallel_ctx

    def forward(
        self,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        """Greedily select token IDs ``[num_requests]`` from local logits.

        ``logits`` has shape ``[num_requests, local_vocab_size]``
        where ``local_vocab_size == V/R``.

        Rank ``r`` owns the contiguous global vocabulary range
        ``[r * local_vocab_size, (r + 1) * local_vocab_size)``.

        1. **Local candidate:** Each rank finds one maximum logit and its
           shard-local index per request. With TP=1, the local index is already the
           global token ID.
        2. **Gather candidates:** The ranks gather their maximum values and local
           indices as two gathers to rank zero because the tensors have different
           dtypes. A rank alone identifies only the winning vocabulary shard. Its
           local index is also needed to identify the token within that shard.
        3. **Select the winning rank:** Rank zero stacks the gathered values and
           takes ``argmax`` across ranks. Ties go to the lower rank and therefore
           the lower global token ID, matching dense ``argmax``.
        4. **Form the global token ID:** Rank zero selects the corresponding local
           index and adds the winning shard's vocabulary offset:
           ``winning_rank * local_vocab_size + winning_local_token_index``.

        Rank zero returns the global winners. Other
        ranks return an empty tensor after participating in both gathers because
        only rank zero sends results to the executor's parent process.
        """

        if logits.ndim != 2:
            raise ValueError("logits must have shape [num_requests, local_vocab_size]")

        # Reduce each vocabulary shard to one candidate per request. Both output
        # tensors have shape [num_requests].
        local_max_values, local_token_indices = logits.max(dim=-1)
        if self.parallel_ctx.size == 1:
            return local_token_indices
        # Gather to rank 0
        max_values_per_rank = (
            [torch.empty_like(local_max_values) for _ in range(self.parallel_ctx.size)]
            if self.parallel_ctx.rank == 0
            else None
        )
        token_indices_per_rank = (
            [
                torch.empty_like(local_token_indices)
                for _ in range(self.parallel_ctx.size)
            ]
            if self.parallel_ctx.rank == 0
            else None
        )
        dist.gather(local_max_values, gather_list=max_values_per_rank, dst=0)
        dist.gather(local_token_indices, gather_list=token_indices_per_rank, dst=0)

        if self.parallel_ctx.rank != 0:
            return local_token_indices.new_empty((0,))

        assert max_values_per_rank is not None
        assert token_indices_per_rank is not None
        stacked_max_values = torch.stack(max_values_per_rank)
        stacked_token_indices = torch.stack(token_indices_per_rank)
        winning_ranks = stacked_max_values.argmax(dim=0)
        request_indices = torch.arange(logits.shape[0], device=logits.device)
        winning_local_token_indices = stacked_token_indices[
            winning_ranks, request_indices
        ]
        local_vocab_size = logits.shape[-1]
        return winning_ranks * local_vocab_size + winning_local_token_indices
