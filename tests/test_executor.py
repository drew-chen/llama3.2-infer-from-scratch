import multiprocessing as mp
import uuid
from multiprocessing import connection as mp_connection
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from paged_inference.engine.request import EngineRequest
from paged_inference.engine.scheduler import ScheduledWork
from paged_inference.executor import (
    LocalExecutor,
    MultiProcExecutor,
    _WorkerResponse,
)
from paged_inference.model.llama import LlamaForCausalLM
from paged_inference.model.runner import ModelRunner


def make_executor_with_pipes(
    count: int,
) -> tuple[MultiProcExecutor, list[mp_connection.Connection]]:
    executor = MultiProcExecutor.__new__(MultiProcExecutor)
    pairs = [mp.Pipe() for _ in range(count)]
    executor._connections = [parent for parent, _child in pairs]
    executor._processes = []
    return executor, [child for _parent, child in pairs]


def test_local_executor__rejects_tensor_parallel_config(make_config) -> None:
    with pytest.raises(ValueError, match="tensor_parallel_size=1"):
        LocalExecutor(
            make_config(tensor_parallel_size=2),
            num_kv_blocks=1,
            model_path="unused",
        )


def test_multi_proc_executor_wait_for_responses__returns_rank_order() -> None:
    executor, workers = make_executor_with_pipes(2)
    workers[1].send(("done", None))
    workers[0].send(("result", [7]))

    assert executor._wait_for_responses(
        expected_kinds=[_WorkerResponse.RESULT, _WorkerResponse.DONE]
    ) == [[7], None]

    for connection in [*executor._connections, *workers]:
        connection.close()


def test_multi_proc_executor_wait_for_responses__requires_expected_kind() -> None:
    executor, workers = make_executor_with_pipes(2)
    workers[0].send(("result", [7]))
    workers[1].send(("result", [7]))

    with pytest.raises(RuntimeError, match="unexpected response from worker 1"):
        executor._wait_for_responses(
            expected_kinds=[_WorkerResponse.RESULT, _WorkerResponse.DONE]
        )

    for connection in [*executor._connections, *workers]:
        connection.close()


def test_multi_proc_executor_wait_for_responses__identifies_failed_worker() -> None:
    executor, workers = make_executor_with_pipes(2)
    workers[1].send(("error", "traceback"))

    with pytest.raises(RuntimeError, match="worker 1 failed:\ntraceback"):
        executor._wait_for_responses(
            expected_kinds=[_WorkerResponse.RESULT, _WorkerResponse.DONE]
        )

    for connection in [*executor._connections, *workers]:
        connection.close()


def test_multi_proc_executor_wait_for_responses__uses_one_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor, workers = make_executor_with_pipes(2)
    workers[0].send(("result", [7]))
    workers[1].send(("done", None))
    wait_timeouts: list[float] = []
    ready_connections = iter(executor._connections)

    def fake_wait(_pending, timeout: float) -> list[mp_connection.Connection]:
        wait_timeouts.append(timeout)
        return [next(ready_connections)]

    times = iter([10.0, 11.0, 13.0])
    monkeypatch.setattr("paged_inference.executor.time.monotonic", lambda: next(times))
    monkeypatch.setattr("paged_inference.executor.mp_connection.wait", fake_wait)

    executor._wait_for_responses(
        expected_kinds=[_WorkerResponse.RESULT, _WorkerResponse.DONE]
    )

    assert wait_timeouts == [299.0, 297.0]
    for connection in [*executor._connections, *workers]:
        connection.close()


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
