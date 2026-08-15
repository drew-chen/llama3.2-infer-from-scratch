"""Execute scheduled model work locally or with tensor parallelism.

``LocalExecutor`` owns one ``ModelRunner`` and executes each ``ScheduledWork``
batch directly in the caller. ``MultiProcExecutor`` keeps scheduling in the
parent and uses a synchronous command-and-response loop:

1. Spawn one persistent worker per tensor-parallel rank and assign it a local
   GPU. Each worker initializes the NCCL process group, its model shard, and a
   rank-local paged KV cache before reporting that it is ready.
2. Send the same scheduled batch to every worker over a dedicated duplex pipe.
   Workers execute their shards independently and use NCCL collectives where
   tensor-parallel layers must combine intermediate results.
3. Wait for every rank to finish. Rank zero returns sampled token IDs, while the
   remaining ranks acknowledge completion. This response barrier keeps workers
   on the same iteration before the parent advances the scheduler.

If a worker raises an exception while its pipe is still usable, it sends the
traceback to the parent. A closed or broken pipe prevents error reporting. Any
worker error or response timeout closes the executor. Normal shutdown first
asks live workers to exit cleanly, then terminates any that do not stop before
the shared shutdown deadline.
"""

import multiprocessing as mp
import socket
import time
import traceback
from contextlib import suppress
from enum import StrEnum
from multiprocessing import connection as mp_connection
from pathlib import Path
from typing import Self

import torch
import torch.distributed as dist

from paged_inference.config import EngineConfig
from paged_inference.engine.scheduler import ScheduledWork
from paged_inference.kernel.paged_attention import AttentionBackend
from paged_inference.model.runner import ModelRunner

_SHUTDOWN_TIMEOUT_SECONDS = 5.0
_RESPONSE_TIMEOUT_SECONDS = 300.0


class _WorkerCommand(StrEnum):
    RUN = "run"
    SHUTDOWN = "shutdown"


class _WorkerResponse(StrEnum):
    READY = "ready"
    RESULT = "result"
    DONE = "done"
    ERROR = "error"


def _find_available_port() -> int:
    """Reserve and return a currently available loopback TCP port."""

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        return int(server.getsockname()[1])


def _worker_main(
    connection: mp_connection.Connection,
    config: EngineConfig,
    num_kv_blocks: int,
    model_path: str | Path,
    first_device_index: int,
    rank: int,
    init_method: str,
    attention_backend: AttentionBackend,
) -> None:
    """Initialize one NCCL rank and serve commands from the driver process."""

    process_group_initialized = False
    try:
        device = torch.device("cuda", first_device_index + rank)
        torch.cuda.set_device(device)
        dist.init_process_group(
            backend="nccl",
            init_method=init_method,
            world_size=config.tensor_parallel_size,
            rank=rank,
        )
        process_group_initialized = True
        runner = ModelRunner(
            config,
            num_kv_blocks,
            model_path=model_path,
            device=device,
            attention_backend=attention_backend,
            tensor_parallel_rank=rank,
        )
        connection.send((_WorkerResponse.READY, None))

        while True:
            command, payload = connection.recv()
            try:
                command = _WorkerCommand(command)
            except (TypeError, ValueError) as error:
                raise RuntimeError(f"unknown worker command: {command!r}") from error
            if command is _WorkerCommand.SHUTDOWN:
                break

            token_ids = runner.run(payload)
            if rank == 0:
                connection.send((_WorkerResponse.RESULT, token_ids.cpu().tolist()))
            else:
                connection.send((_WorkerResponse.DONE, None))
    except EOFError:
        # The driver disappeared; proceed directly to distributed cleanup.
        pass
    except Exception:  # noqa: BLE001 -- report arbitrary worker failures to the driver.
        try:
            connection.send((_WorkerResponse.ERROR, traceback.format_exc()))
        except BrokenPipeError, EOFError, OSError:
            pass
    finally:
        if process_group_initialized and dist.is_initialized():
            with suppress(Exception):
                dist.destroy_process_group()
        connection.close()


def _receive_worker_response(
    connection: mp_connection.Connection, rank: int
) -> tuple[_WorkerResponse, object]:
    """Receive and validate one response from a known worker rank."""

    try:
        response = connection.recv()
    except EOFError as error:
        raise RuntimeError(
            f"tensor-parallel worker {rank} exited without a response"
        ) from error
    if not isinstance(response, tuple) or len(response) != 2:
        raise RuntimeError(f"invalid worker response: {response!r}")

    raw_kind, payload = response
    try:
        kind = _WorkerResponse(raw_kind)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"invalid worker response: {response!r}") from error
    if kind is _WorkerResponse.ERROR:
        raise RuntimeError(f"tensor-parallel worker {rank} failed:\n{payload}")
    return kind, payload


class LocalExecutor:
    """Run a model directly in the caller for single-GPU inference."""

    def __init__(
        self,
        config: EngineConfig,
        num_kv_blocks: int,
        model_path: str | Path,
        device: torch.device | str = "cuda",
        attention_backend: AttentionBackend = "auto",
    ) -> None:
        if config.tensor_parallel_size != 1:
            raise ValueError("LocalExecutor requires tensor_parallel_size=1")
        self._runner: ModelRunner | None = ModelRunner(
            config,
            num_kv_blocks,
            model_path=model_path,
            device=device,
            attention_backend=attention_backend,
        )

    def run(self, scheduled_work: ScheduledWork) -> torch.Tensor:
        """Execute one scheduled batch in the caller process."""

        if self._runner is None:
            raise RuntimeError("LocalExecutor has been shut down")
        return self._runner.run(scheduled_work)

    def shutdown(self) -> None:
        """Release the model; repeated calls are safe."""

        self._runner = None

    close = shutdown

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.shutdown()


class MultiProcExecutor:
    """Drive one spawned NCCL model worker per tensor-parallel rank.

    Scheduling remains in the parent. Each call broadcasts the same
    ``ScheduledWork`` through simple pipes; rank zero returns sampled token IDs
    while the other ranks acknowledge collective completion.
    """

    def __init__(
        self,
        config: EngineConfig,
        num_kv_blocks: int,
        model_path: str | Path,
        device: torch.device | str = "cuda",
        attention_backend: AttentionBackend = "auto",
    ) -> None:
        self._closed = True
        self._connections: list[mp_connection.Connection] = []
        self._processes: list[mp.Process] = []
        if num_kv_blocks <= 0:
            raise ValueError("num_kv_blocks must be positive")
        resolved_device = torch.device(device)
        if resolved_device.type != "cuda":
            raise ValueError("MultiProcExecutor requires a CUDA device")
        first_device_index = resolved_device.index or 0
        if first_device_index + config.tensor_parallel_size > torch.cuda.device_count():
            raise ValueError(
                "tensor_parallel_size requires more visible CUDA devices than are "
                f"available from {resolved_device}"
            )

        self._closed = False
        spawn_context = mp.get_context("spawn")
        init_method = f"tcp://127.0.0.1:{_find_available_port()}"

        try:
            # Each dedicated pipe identifies its worker rank, so messages do not
            # need to carry a redundant rank field.
            for rank in range(config.tensor_parallel_size):
                parent_connection, child_connection = spawn_context.Pipe()
                worker_args = (
                    child_connection,
                    config,
                    num_kv_blocks,
                    model_path,
                    first_device_index,
                    rank,
                    init_method,
                    attention_backend,
                )
                # Describes the worker
                process = spawn_context.Process(
                    target=_worker_main,
                    args=worker_args,
                    name=f"paged-inference-worker-{rank}",
                )
                # Spawn subprocess and begin executing _worker_main.
                process.start()
                child_connection.close()
                self._connections.append(parent_connection)
                self._processes.append(process)
            self._wait_for_responses(
                expected_kinds=[_WorkerResponse.READY] * len(self._connections)
            )
        except Exception:
            self.shutdown()
            raise

    def run(self, scheduled_work: ScheduledWork) -> torch.Tensor:
        """Broadcast one scheduled batch and return rank zero's token IDs."""

        if self._closed:
            raise RuntimeError("MultiProcExecutor has been shut down")
        try:
            for connection in self._connections:
                connection.send((_WorkerCommand.RUN, scheduled_work))

            expected_kinds = [_WorkerResponse.DONE] * len(self._connections)
            expected_kinds[0] = _WorkerResponse.RESULT
            worker_payloads = self._wait_for_responses(expected_kinds=expected_kinds)
        except Exception:
            self.shutdown()
            raise

        rank_zero_payload = worker_payloads[0]
        if not isinstance(rank_zero_payload, list):
            self.shutdown()
            raise TypeError("rank zero did not return sampled token IDs")
        return torch.tensor(rank_zero_payload, dtype=torch.long)

    def shutdown(self) -> None:
        """Stop workers and release pipes; repeated calls are safe."""

        if self._closed:
            return
        self._closed = True

        # Ask healthy workers to release NCCL and model resources themselves.
        for connection, process in zip(self._connections, self._processes):
            if process.is_alive():
                try:
                    connection.send((_WorkerCommand.SHUTDOWN, None))
                except BrokenPipeError, EOFError, OSError:
                    pass

        # Give the whole worker group one shared grace period, rather than one
        # full timeout per process.
        deadline = time.monotonic() + _SHUTDOWN_TIMEOUT_SECONDS
        for process in self._processes:
            process.join(timeout=max(0.0, deadline - time.monotonic()))

        # A worker may be stuck in model execution or a collective.
        for process in self._processes:
            if process.is_alive():
                process.terminate()
        for process in self._processes:
            if process.is_alive():
                process.join()
        for connection in self._connections:
            connection.close()

    close = shutdown

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.shutdown()

    def _wait_for_responses(
        self, *, expected_kinds: list[_WorkerResponse]
    ) -> list[object]:
        """Wait at the response barrier and return payloads in rank order."""

        if len(expected_kinds) != len(self._connections):
            raise ValueError("expected one response kind per worker")
        pending_ranks = {
            connection: rank for rank, connection in enumerate(self._connections)
        }
        payload_by_rank: list[object] = [None] * len(self._connections)
        deadline = time.monotonic() + _RESPONSE_TIMEOUT_SECONDS
        while pending_ranks:
            remaining_time = max(0.0, deadline - time.monotonic())
            ready_connections = mp_connection.wait(
                pending_ranks, timeout=remaining_time
            )
            if not ready_connections:
                dead_ranks = [
                    rank
                    for rank, process in enumerate(self._processes)
                    if not process.is_alive()
                ]
                if dead_ranks:
                    raise RuntimeError(
                        "tensor-parallel workers exited without a response: "
                        f"{dead_ranks}"
                    )
                raise TimeoutError(
                    "timed out waiting for tensor-parallel worker responses"
                )
            for ready_connection in ready_connections:
                rank = pending_ranks.pop(ready_connection)
                kind, payload = _receive_worker_response(ready_connection, rank)
                if kind != expected_kinds[rank]:
                    raise RuntimeError(
                        f"unexpected response from worker {rank}: {kind!r}"
                    )
                payload_by_rank[rank] = payload
        return payload_by_rank
