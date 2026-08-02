"""Asynchronous interface for submitting requests and driving the engine."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import torch
from transformers import AutoTokenizer

from paged_inference.config import EngineConfig
from paged_inference.engine.core import EngineCore
from paged_inference.engine.kv_cache import KVCacheManager
from paged_inference.engine.request import EngineRequest
from paged_inference.engine.scheduler import Scheduler
from paged_inference.model.runner import ModelRunner
from paged_inference.output_processor import OutputProcessor, RequestOutput


class AsyncLLM:
    """Accept requests and drive a synchronous engine core."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        kv_cache_memory_bytes: int | None = None,
        device: torch.device | str = "cuda",
        engine_core: EngineCore | None = None,
        output_processor: OutputProcessor | None = None,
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
                model_path=model_path,
            )
            kv_cache_manager = KVCacheManager(
                self._engine_config,
                num_kv_blocks,
            )
            scheduler = Scheduler(kv_cache_manager)
            eos_token_id = self._engine_config.model_config.eos_token_id
            eos_token_ids = (
                set(eos_token_id)
                if isinstance(eos_token_id, list)
                else ({eos_token_id} if eos_token_id is not None else set())
            )
            self._engine_core = EngineCore(
                scheduler,
                self._model_runner,
                eos_token_ids=eos_token_ids,
            )

        if output_processor is not None:
            self._output_processor = output_processor
        elif model_path is not None:
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            self._output_processor = OutputProcessor(tokenizer)
        else:
            self._output_processor = OutputProcessor()
        self._request_output_queues: dict[uuid.UUID, asyncio.Queue[RequestOutput]] = {}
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

        if request.request_id in self._request_output_queues:
            raise ValueError(f"duplicate request ID: {request.request_id}")
        if self._engine_config is not None:
            total_tokens = len(request.prompt_token_ids) + request.max_new_tokens
            if total_tokens > self._engine_config.max_context_length:
                raise ValueError(
                    "prompt and generated tokens exceed max_context_length "
                    f"({self._engine_config.max_context_length})"
                )
        self._engine_core.add_request(request)
        self._request_output_queues[request.request_id] = asyncio.Queue()
        self._request_added_event.set()

    async def get_output(self, request_id: uuid.UUID) -> RequestOutput:
        """Wait for and return the next output event for a request."""

        try:
            output_queue = self._request_output_queues[request_id]
        except KeyError:
            raise KeyError(f"unknown request ID: {request_id}") from None

        output = await output_queue.get()
        if output.finished:
            del self._request_output_queues[request_id]
        return output

    async def generate(self, request: EngineRequest) -> AsyncIterator[RequestOutput]:
        """Submit a request and yield its token outputs until completion."""

        self.add_request(request)
        while True:
            output = await self.get_output(request.request_id)
            yield output
            if output.finished:
                return

    async def run_engine_loop(self) -> None:
        """Run engine steps whenever requests are available."""

        while True:
            await self._request_added_event.wait()
            self._request_added_event.clear()

            while self._engine_core.has_work():
                engine_outputs = self._engine_core.step() or []
                for engine_output in engine_outputs:
                    output = self._output_processor.process(engine_output)
                    output_queue = self._request_output_queues.get(output.request_id)
                    if output_queue is not None:
                        output_queue.put_nowait(output)
                # Yield to other tasks without delaying.
                await asyncio.sleep(0)
