import uuid
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from paged_inference.engine.request import EngineRequest
from paged_inference.engine.scheduler import ScheduledWork
from paged_inference.executor import LocalExecutor, MultiProcExecutor
from paged_inference.model.llama import LlamaForCausalLM
from paged_inference.model.runner import ModelRunner


def test_local_executor__rejects_tensor_parallel_config(make_config) -> None:
    with pytest.raises(ValueError, match="tensor_parallel_size=1"):
        LocalExecutor(
            make_config(tensor_parallel_size=2),
            num_kv_blocks=1,
            model_path="unused",
        )


@pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="tensor-parallel integration requires two visible GPUs",
)
def test_multi_proc_executor_run__matches_dense_reference(
    make_config, initialize_model, tmp_path: Path
) -> None:
    torch.manual_seed(17)
    dense_config = make_config(kv_block_size_tokens=4)
    source = LlamaForCausalLM(dense_config.model_config)
    initialize_model(source)
    checkpoint = {
        (name if name == "lm_head.weight" else f"model.{name}"): tensor.clone()
        for name, tensor in source.state_dict().items()
    }
    save_file(checkpoint, tmp_path / "model.safetensors")
    request = EngineRequest(
        request_id=uuid.uuid4(),
        prompt_token_ids=[1, 2, 3],
        max_new_tokens=1,
    )
    work = ScheduledWork(
        requests=[request],
        block_tables=[[0]],
        slot_mapping=[0, 1, 2],
    )
    dense_runner = ModelRunner(
        dense_config,
        num_kv_blocks=1,
        device="cuda:0",
        model_path=tmp_path,
    )
    expected = dense_runner.run(work).cpu()
    del dense_runner

    parallel_config = make_config(
        kv_block_size_tokens=4,
        tensor_parallel_size=2,
    )
    with MultiProcExecutor(
        parallel_config,
        num_kv_blocks=1,
        model_path=tmp_path,
    ) as executor:
        actual = executor.run(work)

    assert torch.equal(actual, expected)
