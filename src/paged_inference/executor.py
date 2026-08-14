"""Spawn one model worker per local GPU for tensor-parallel execution."""

import multiprocessing as mp
import socket
import time
import traceback
from contextlib import suppress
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
        connection.send(("ready", rank, None))

        while True:
            command, payload = connection.recv()
            if command == "shutdown":
                break
            if command != "run":
                raise RuntimeError(f"unknown worker command: {command!r}")

            token_ids = runner.run(payload)
            if rank == 0:
                connection.send(("result", rank, token_ids.cpu().tolist()))
            else:
                connection.send(("done", rank, None))
    except EOFError:
        # The driver disappeared; proceed directly to distributed cleanup.
        pass
    except Exception:  # noqa: BLE001 -- report arbitrary worker failures to the driver.
        try:
            connection.send(("error", rank, traceback.format_exc()))
        except BrokenPipeError, EOFError, OSError:
            pass
    finally:
        if process_group_initialized and dist.is_initialized():
            with suppress(Exception):
                dist.destroy_process_group()
        connection.close()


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
        context = mp.get_context("spawn")
        init_method = f"tcp://127.0.0.1:{_find_available_port()}"

        try:
            for rank in range(config.tensor_parallel_size):
                parent_connection, child_connection = context.Pipe()
                process = context.Process(
                    target=_worker_main,
                    args=(
                        child_connection,
                        config,
                        num_kv_blocks,
                        model_path,
                        first_device_index,
                        rank,
                        init_method,
                        attention_backend,
                    ),
                    name=f"paged-inference-worker-{rank}",
                )
                process.start()
                child_connection.close()
                self._connections.append(parent_connection)
                self._processes.append(process)
            self._receive_responses(expected={"ready"})
        except Exception:
            self.shutdown()
            raise

    def run(self, scheduled_work: ScheduledWork) -> torch.Tensor:
        """Broadcast one scheduled batch and return rank zero's token IDs."""

        if self._closed:
            raise RuntimeError("MultiProcExecutor has been shut down")
        try:
            for connection in self._connections:
                connection.send(("run", scheduled_work))
            responses = self._receive_responses(expected={"result", "done"})
        except Exception:
            self.shutdown()
            raise

        rank_zero_payload = responses[0][2]
        if responses[0][0] != "result" or not isinstance(rank_zero_payload, list):
            self.shutdown()
            raise RuntimeError("rank zero did not return sampled token IDs")
        return torch.tensor(rank_zero_payload, dtype=torch.long)

    def shutdown(self) -> None:
        """Stop workers and release pipes; repeated calls are safe."""

        if self._closed:
            return
        self._closed = True

        for connection, process in zip(self._connections, self._processes):
            if process.is_alive():
                try:
                    connection.send(("shutdown", None))
                except BrokenPipeError, EOFError, OSError:
                    pass

        deadline = time.monotonic() + _SHUTDOWN_TIMEOUT_SECONDS
        for process in self._processes:
            process.join(timeout=max(0.0, deadline - time.monotonic()))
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

    def __del__(self) -> None:
        self.shutdown()

    def _receive_responses(
        self, *, expected: set[str]
    ) -> dict[int, tuple[str, int, object]]:
        """Collect one response from each worker or raise its reported error."""

        pending = set(self._connections)
        connection_ranks = {
            connection: rank for rank, connection in enumerate(self._connections)
        }
        responses: dict[int, tuple[str, int, object]] = {}
        while pending:
            ready_connections = mp_connection.wait(
                pending, timeout=_RESPONSE_TIMEOUT_SECONDS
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
                pending.remove(ready_connection)
                expected_rank = connection_ranks[ready_connection]
                try:
                    response = ready_connection.recv()
                except EOFError as error:
                    raise RuntimeError(
                        f"tensor-parallel worker {expected_rank} exited without a response"
                    ) from error
                if not isinstance(response, tuple) or len(response) != 3:
                    raise RuntimeError(f"invalid worker response: {response!r}")
                kind, rank, payload = response
                if rank != expected_rank:
                    raise RuntimeError(
                        f"worker connection {expected_rank} reported rank {rank}"
                    )
                if kind == "error":
                    raise RuntimeError(
                        f"tensor-parallel worker {rank} failed:\n{payload}"
                    )
                if kind not in expected:
                    raise RuntimeError(
                        f"unexpected response from worker {rank}: {kind!r}"
                    )
                responses[rank] = response
        return responses
