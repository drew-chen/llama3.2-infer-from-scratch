import uuid
from pathlib import Path

import pytest
import torch
from torch import nn

from paged_inference.engine.request import EngineRequest
from paged_inference.engine.scheduler import ScheduledWork
from paged_inference.kernel.paged_attention import AttentionMetadata
from paged_inference.model.runner import ModelRunner


class RecordingModel(nn.Module):
    """Record prepared model inputs and return deterministic logits."""

    def __init__(self) -> None:
        super().__init__()
        self.input_ids: torch.Tensor | None = None
        self.positions: torch.Tensor | None = None
        self.kv_cache: torch.Tensor | None = None
        self.metadata: AttentionMetadata | None = None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: torch.Tensor,
        metadata: AttentionMetadata,
    ) -> torch.Tensor:
        self.input_ids = input_ids
        self.positions = positions
        self.kv_cache = kv_cache
        self.metadata = metadata
        return torch.tensor([[0.0, 2.0], [3.0, 0.0]])


def make_request(
    prompt_token_ids: list[int],
    *,
    num_computed_tokens: int = 0,
    output_token_ids: list[int] | None = None,
) -> EngineRequest:
    return EngineRequest(
        request_id=uuid.uuid4(),
        prompt_token_ids=prompt_token_ids,
        max_new_tokens=8,
        num_computed_tokens=num_computed_tokens,
        output_token_ids=output_token_ids or [],
    )


def test_model_runner_init__rejects_empty_physical_block_pool(
    make_config,
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        ModelRunner(
            make_config(num_key_value_heads=4),
            num_kv_blocks=0,
            model_path=tmp_path,
            device="cpu",
        )


def test_run__prepares_mixed_prefill_and_decode_batch(
    make_config,
    make_model_checkpoint,
) -> None:
    config = make_config(kv_block_size_tokens=4)
    runner = ModelRunner(
        config,
        num_kv_blocks=3,
        model_path=make_model_checkpoint(config),
        device="cpu",
    )
    recording_model = RecordingModel()
    runner._model = recording_model
    prefill_request = make_request([1, 2, 3, 4, 5])
    decode_request = make_request(
        [6, 7],
        num_computed_tokens=2,
        output_token_ids=[8],
    )

    token_ids = runner.run(
        ScheduledWork(
            requests=[prefill_request, decode_request],
            block_tables=[[1, 2], [0]],
            slot_mapping=[4, 5, 6, 7, 8, 2],
        )
    )

    assert torch.equal(recording_model.input_ids, torch.tensor([1, 2, 3, 4, 5, 8]))
    assert torch.equal(recording_model.positions, torch.tensor([0, 1, 2, 3, 4, 2]))
    assert recording_model.metadata is not None
    assert torch.equal(
        recording_model.metadata.query_start_locations,
        torch.tensor([0, 5, 6]),
    )
    assert torch.equal(
        recording_model.metadata.sequence_lengths,
        torch.tensor([5, 3]),
    )
    assert torch.equal(
        recording_model.metadata.block_tables,
        torch.tensor([[1, 2], [0, 0]]),
    )
    assert torch.equal(
        recording_model.metadata.slot_mapping,
        torch.tensor([4, 5, 6, 7, 8, 2]),
    )
    assert not recording_model.metadata.is_all_decode
    assert torch.equal(token_ids, torch.tensor([1, 0]))


def test_run__rejects_slot_mapping_with_wrong_length(
    make_config,
    make_model_checkpoint,
) -> None:
    config = make_config()
    runner = ModelRunner(
        config,
        num_kv_blocks=1,
        model_path=make_model_checkpoint(config),
        device="cpu",
    )

    with pytest.raises(ValueError, match="one slot per scheduled token"):
        runner.run(
            ScheduledWork(
                requests=[make_request([1, 2])],
                block_tables=[[0]],
                slot_mapping=[0],
            )
        )


def test_run__executes_real_model_prefill(make_config, make_model_checkpoint) -> None:
    config = make_config(kv_block_size_tokens=4)
    runner = ModelRunner(
        config,
        num_kv_blocks=1,
        model_path=make_model_checkpoint(config),
        device="cpu",
    )

    token_ids = runner.run(
        ScheduledWork(
            requests=[make_request([1, 2])],
            block_tables=[[0]],
            slot_mapping=[0, 1],
        )
    )

    assert token_ids.shape == (1,)
    assert 0 <= token_ids.item() < config.model_config.vocab_size


def test_model_runner_init__uses_rank_local_kv_heads(
    make_config,
    make_model_checkpoint,
) -> None:
    config = make_config(tensor_parallel_size=2)
    runner = ModelRunner(
        config,
        num_kv_blocks=1,
        model_path=make_model_checkpoint(config),
        device="cpu",
        tensor_parallel_rank=1,
    )

    assert runner._kv_cache.shape == (2, 1, 2, 1, 16, 8)
