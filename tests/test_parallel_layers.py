import pytest
import torch
from torch import nn

from paged_inference.model.layers import (
    ColumnParallelLinear,
    RowParallelLinear,
    TensorParallelContext,
)


def test_column_parallel_linear_forward__concatenates_to_dense_projection() -> None:
    torch.manual_seed(11)
    dense = nn.Linear(6, 8)
    inputs = torch.randn(3, 6)
    rank_outputs = []

    for rank in range(2):
        layer = ColumnParallelLinear(
            6,
            8,
            parallel_ctx=TensorParallelContext(size=2, rank=rank),
        )
        with torch.no_grad():
            layer.weight.copy_(dense.weight.chunk(2, dim=0)[rank])
            layer.bias.copy_(dense.bias.chunk(2, dim=0)[rank])
        rank_outputs.append(layer(inputs))

    torch.testing.assert_close(torch.cat(rank_outputs, dim=-1), dense(inputs))


def test_row_parallel_linear_forward__sums_partial_products_and_applies_bias_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(13)
    dense = nn.Linear(8, 5)
    inputs = torch.randn(3, 8)
    input_shards = inputs.chunk(2, dim=-1)
    layers = [
        RowParallelLinear(
            8,
            5,
            parallel_ctx=TensorParallelContext(size=2, rank=rank),
        )
        for rank in range(2)
    ]
    with torch.no_grad():
        for rank, layer in enumerate(layers):
            layer.weight.copy_(dense.weight.chunk(2, dim=1)[rank])
            layer.bias.copy_(dense.bias)

    other_partial = torch.nn.functional.linear(input_shards[1], layers[1].weight)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)

    def add_other_rank(output: torch.Tensor, **_kwargs: object) -> None:
        output.add_(other_partial)

    monkeypatch.setattr(torch.distributed, "all_reduce", add_other_rank)

    torch.testing.assert_close(layers[0](input_shards[0]), dense(inputs))


def test_row_parallel_linear_forward__requires_matching_distributed_world_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer = RowParallelLinear(8, 5, parallel_ctx=TensorParallelContext(size=2))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)

    with pytest.raises(RuntimeError, match="world size must equal"):
        layer(torch.randn(3, 4))


@pytest.mark.parametrize(
    ("layer", "message"),
    [
        (
            lambda: ColumnParallelLinear(
                4, 7, parallel_ctx=TensorParallelContext(size=2)
            ),
            "out_features",
        ),
        (
            lambda: RowParallelLinear(7, 4, parallel_ctx=TensorParallelContext(size=2)),
            "in_features",
        ),
    ],
)
def test_parallel_linear_init__rejects_indivisible_partition(
    layer, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        layer()
