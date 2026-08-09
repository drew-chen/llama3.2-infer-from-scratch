"""Small tensor-parallel linear layers used by the Llama model.

Parameters use uninitialized storage because inference immediately fills them
from a checkpoint. Isolated callers must populate them before the first forward.
"""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class TensorParallelContext:
    """Identify one rank in a tensor-parallel group."""

    size: int = 1
    rank: int = 0

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError("tensor-parallel size must be positive")
        if not 0 <= self.rank < self.size:
            raise ValueError(f"rank must be in [0, {self.size}), got {self.rank}")


DEFAULT_PARALLEL_CTX = TensorParallelContext()


def _validate_partition(
    size: int,
    parallel_ctx: TensorParallelContext,
    name: str,
) -> None:
    if size % parallel_ctx.size != 0:
        raise ValueError(f"{name} must be divisible by tensor_parallel_size")


class ColumnParallelLinear(nn.Module):
    """Shard a dense linear projection along its output-feature dimension.

    Rank ``r`` computes ``Y_r = X W_r^T + b_r``. Concatenating the rank-local
    outputs in rank order reconstructs the output of the corresponding dense
    projection.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        parallel_ctx: TensorParallelContext = DEFAULT_PARALLEL_CTX,
    ) -> None:
        super().__init__()
        _validate_partition(out_features, parallel_ctx, "out_features")
        self.in_features = in_features
        self.out_features = out_features
        self.parallel_ctx = parallel_ctx
        self.local_out_features = out_features // parallel_ctx.size
        self.weight = nn.Parameter(torch.empty(self.local_out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(self.local_out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return this rank's output-feature shard."""

        return F.linear(inputs, self.weight, self.bias)


class RowParallelLinear(nn.Module):
    """Shard a dense linear projection along its input-feature dimension.

    Every rank receives its matching input shard and computes a partial result.
    NCCL sums those partial results, after which the replicated bias is applied
    exactly once: ``Y = sum_r(X_r W_r^T) + b``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        parallel_ctx: TensorParallelContext = DEFAULT_PARALLEL_CTX,
    ) -> None:
        super().__init__()
        _validate_partition(in_features, parallel_ctx, "in_features")
        self.in_features = in_features
        self.out_features = out_features
        self.parallel_ctx = parallel_ctx
        self.local_in_features = in_features // parallel_ctx.size
        self.weight = nn.Parameter(torch.empty(out_features, self.local_in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Sum rank-local partial products and apply replicated bias once."""

        output = F.linear(inputs, self.weight)
        if self.parallel_ctx.size > 1:
            if not dist.is_initialized():
                raise RuntimeError(
                    "torch.distributed must be initialized for row-parallel execution"
                )
            world_size = dist.get_world_size()
            if world_size != self.parallel_ctx.size:
                raise RuntimeError(
                    "torch.distributed world size must equal tensor_parallel_size "
                    f"({world_size} != {self.parallel_ctx.size})"
                )
            dist.all_reduce(output)
        if self.bias is not None:
            output = output + self.bias
        return output
