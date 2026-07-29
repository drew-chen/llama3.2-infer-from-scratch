"""Asynchronous interface for submitting requests and driving the engine."""

import asyncio
from pathlib import Path

import torch

from paged_inference.config import EngineConfig
from paged_inference.engine.core import EngineCore
from paged_inference.engine.kv_cache import KVCacheManager
from paged_inference.engine.request import EngineRequest
from paged_inference.engine.scheduler import Scheduler
from paged_inference.model.runner import ModelRunner


class AsyncLLM:
    """Accept requests and drive a synchronous engine core."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        kv_cache_memory_bytes: int | None = None,
        device: torch.device | str = "cuda",
        engine_core: EngineCore | None = None,
    ) -> None:
        if engine_core is not None:
            if model_path is not None or kv_cache_memory_bytes is not None:
                raise ValueError(
                    "model_path and kv_cache_memory_bytes cannot be combined "
                    "with engine_core"
                )
            self._engine_config: EngineConfig | None = None
            self._model_runner: ModelRunner | None = None
            self._engine_core = engine_core
        else:
            if model_path is None or kv_cache_memory_bytes is None:
                raise ValueError(
                    "model_path and kv_cache_memory_bytes are required without "
                    "engine_core"
                )
            if not isinstance(kv_cache_memory_bytes, int) or isinstance(
                kv_cache_memory_bytes, bool
            ):
                raise TypeError("kv_cache_memory_bytes must be an integer")
            if kv_cache_memory_bytes <= 0:
                raise ValueError("kv_cache_memory_bytes must be positive")

            self._engine_config = EngineConfig.from_hugging_face(model_path)
            # TODO: Make the byte budget optional by profiling model weights,
            # peak forward-pass memory, and available device memory at startup.
            num_kv_blocks = (
                kv_cache_memory_bytes // self._engine_config.kv_block_size_bytes
            )
            if num_kv_blocks == 0:
                raise ValueError(
                    "kv_cache_memory_bytes must fit at least one physical block "
                    f"({self._engine_config.kv_block_size_bytes} bytes)"
                )

            self._model_runner = ModelRunner(
                self._engine_config,
                num_kv_blocks,
                device,
            )
            kv_cache_manager = KVCacheManager(
                self._engine_config,
                num_kv_blocks,
            )
            scheduler = Scheduler(kv_cache_manager)
            self._engine_core = EngineCore(scheduler, self._model_runner)

        self._request_added_event = asyncio.Event()

    @property
    def engine_config(self) -> EngineConfig | None:
        """Return the production engine configuration, if one was constructed."""

        return self._engine_config

    @property
    def model_runner(self) -> ModelRunner | None:
        """Return the production model runner, if one was constructed."""

        return self._model_runner

    def add_request(self, request: EngineRequest) -> None:
        """Submit a request and wake the engine loop."""

        self._engine_core.add_request(request)
        self._request_added_event.set()

    async def run_engine_loop(self) -> None:
        """Run engine steps whenever requests are available."""

        while True:
            await self._request_added_event.wait()
            self._request_added_event.clear()

            while self._engine_core.has_work():
                self._engine_core.step()
                # Yield to other tasks without delaying.
                await asyncio.sleep(0)
