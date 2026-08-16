"""Select greedy next-token IDs from vocabulary-parallel model logits.

The LM head partitions vocabulary rows across tensor-parallel ranks, so no rank
materializes the full logit vector. Greedy decoding needs only the best candidate
from each rank. Those candidates are gathered to rank zero, which selects the
global winner. Softmax is unnecessary because it does not change which logit is
largest.
"""

import torch
import torch.distributed as dist
from torch import nn

from paged_inference.model.layers.parallel import (
    DEFAULT_PARALLEL_CTX,
    TensorParallelContext,
)


class GreedySampler(nn.Module):
    """Select global winners from rank-local vocabulary logits."""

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
        """Select greedy token IDs ``[num_requests]`` from local logits.

        ``logits`` has shape ``[num_requests, local_vocab_size]``. Rank ``r``
        owns the contiguous global vocabulary range
        ``[r * local_vocab_size, (r + 1) * local_vocab_size)``.

        1. **Local candidate:** Each rank finds one maximum logit and its
           shard-local index per request. With TP=1, the local index is already the
           global token ID.
        2. **Gather candidates:** The ranks gather their maximum values and local
           indices separately to rank zero because the tensors have different
           dtypes. A rank alone identifies only the winning vocabulary shard. Its
           local index is also needed to identify the token within that shard.
        3. **Select the winning rank:** Rank zero stacks the gathered values and
           takes ``argmax`` across ranks. Ties go to the lower rank and therefore
           the lower global token ID, matching dense ``argmax``.
        4. **Form the global token ID:** Rank zero selects the corresponding local
           index and adds the winning shard's vocabulary offset:
           ``winning_rank * local_vocab_size + winning_local_index``.

        Rank zero returns the global winners. Other
        ranks return an empty tensor after participating in both gathers because
        only rank zero sends results to the executor's parent process.
        """

        if logits.ndim != 2:
            raise ValueError("logits must have shape [num_requests, local_vocab_size]")

        # Reduce each vocabulary shard to its one candidate per request.
        local_values, local_indices = logits.max(dim=-1)
        if self.parallel_ctx.size == 1:
            return local_indices

        if not dist.is_initialized():
            raise RuntimeError(
                "torch.distributed must be initialized for distributed sampling"
            )
        world_size = dist.get_world_size()
        if world_size != self.parallel_ctx.size:
            raise RuntimeError(
                "torch.distributed world size must equal tensor_parallel_size "
                f"({world_size} != {self.parallel_ctx.size})"
            )

        gathered_values = (
            [torch.empty_like(local_values) for _ in range(world_size)]
            if self.parallel_ctx.rank == 0
            else None
        )
        gathered_indices = (
            [torch.empty_like(local_indices) for _ in range(world_size)]
            if self.parallel_ctx.rank == 0
            else None
        )
        dist.gather(local_values, gather_list=gathered_values, dst=0)
        dist.gather(local_indices, gather_list=gathered_indices, dst=0)

        if self.parallel_ctx.rank != 0:
            return local_indices.new_empty((0,))

        assert gathered_values is not None
        assert gathered_indices is not None
        candidate_values = torch.stack(gathered_values)
        candidate_indices = torch.stack(gathered_indices)
        winning_ranks = candidate_values.argmax(dim=0)
        request_indices = torch.arange(logits.shape[0], device=logits.device)
        winning_local_indices = candidate_indices[winning_ranks, request_indices]
        return winning_ranks * logits.shape[-1] + winning_local_indices
