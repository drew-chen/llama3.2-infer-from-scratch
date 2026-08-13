"""Synchronous interface for offline batched inference."""

from pathlib import Path
from typing import Self

import torch
from transformers import AutoTokenizer

from paged_inference.config import EngineConfig
from paged_inference.engine.core import EngineCore
from paged_inference.engine.kv_cache import KVCacheManager
from paged_inference.engine.request import EngineRequest
from paged_inference.engine.scheduler import Scheduler
from paged_inference.executor import LocalExecutor, MultiProcExecutor
from paged_inference.input_processor import InputProcessor
from paged_inference.output_processor import OutputProcessor, RequestOutput


class LLM:
    """Run a batch of prompts to completion with a synchronous engine."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        kv_cache_memory_bytes: int,
        device: torch.device | str = "cuda",
        tensor_parallel_size: int = 1,
    ) -> None:
        self._executor: LocalExecutor | MultiProcExecutor | None = None
        if not isinstance(kv_cache_memory_bytes, int) or isinstance(
            kv_cache_memory_bytes, bool
        ):
            raise TypeError("kv_cache_memory_bytes must be an integer")
        if kv_cache_memory_bytes <= 0:
            raise ValueError("kv_cache_memory_bytes must be positive")

        engine_config = EngineConfig.from_hugging_face(
            model_path,
            tensor_parallel_size=tensor_parallel_size,
        )
        # TODO: Make the byte budget optional by profiling model weights,
        # peak forward-pass memory, and available device memory at startup.
        num_kv_blocks = kv_cache_memory_bytes // engine_config.kv_block_size_bytes
        if num_kv_blocks == 0:
            raise ValueError(
                "kv_cache_memory_bytes must fit at least one physical block "
                f"({engine_config.kv_block_size_bytes} bytes)"
            )
        self._max_context_length: int | None = engine_config.max_context_length
        self._max_cached_tokens: int | None = (
            num_kv_blocks * engine_config.kv_block_size_tokens
        )

        resolved_device = self._validate_device(device, tensor_parallel_size)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        self._input_processor = InputProcessor(tokenizer)
        self._output_processor = OutputProcessor(tokenizer)
        executor_type = (
            LocalExecutor if tensor_parallel_size == 1 else MultiProcExecutor
        )
        self._executor = executor_type(
            engine_config,
            num_kv_blocks,
            model_path,
            resolved_device,
        )
        scheduler = Scheduler(KVCacheManager(engine_config, num_kv_blocks))
        eos_token_id = engine_config.model_config.eos_token_id
        eos_token_ids = (
            set(eos_token_id)
            if isinstance(eos_token_id, list)
            else ({eos_token_id} if eos_token_id is not None else set())
        )
        self._engine_core = EngineCore(
            scheduler,
            self._executor,
            eos_token_ids=eos_token_ids,
        )

    @classmethod
    def from_components(
        cls,
        engine_core: EngineCore,
        input_processor: InputProcessor,
        output_processor: OutputProcessor | None = None,
    ) -> Self:
        """Build an LLM around supplied components without loading a model."""

        instance = cls.__new__(cls)
        instance._executor = None
        instance._max_context_length = None
        instance._max_cached_tokens = None
        instance._engine_core = engine_core
        instance._input_processor = input_processor
        instance._output_processor = output_processor or OutputProcessor()
        return instance

    @staticmethod
    def _validate_device(
        device: torch.device | str,
        tensor_parallel_size: int,
    ) -> torch.device:
        """Resolve the first contiguous CUDA device used by the workers."""

        if not isinstance(tensor_parallel_size, int) or isinstance(
            tensor_parallel_size, bool
        ):
            raise TypeError("tensor_parallel_size must be an integer")
        if tensor_parallel_size <= 0:
            raise ValueError("tensor_parallel_size must be positive")

        resolved_device = torch.device(device)
        if resolved_device.type != "cuda":
            raise ValueError("LLM requires a CUDA device")
        first_device_index = resolved_device.index or 0
        visible_device_count = torch.cuda.device_count()
        if not torch.cuda.is_available() or (
            first_device_index + tensor_parallel_size > visible_device_count
        ):
            raise ValueError(
                f"tensor_parallel_size={tensor_parallel_size} starting at "
                f"cuda:{first_device_index} requires that many visible CUDA devices; "
                f"found {visible_device_count}"
            )
        return torch.device("cuda", first_device_index)

    def shutdown(self) -> None:
        """Release worker processes and their distributed process groups."""

        executor = self._executor
        self._executor = None
        if executor is not None:
            executor.shutdown()

    close = shutdown

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.shutdown()

    def generate(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int,
    ) -> list[RequestOutput]:
        """Generate complete outputs for a batch of prompts.

        All prompts are validated and submitted before execution begins. This
        lets the scheduler continuously batch their prefill and decode work.
        Results retain the input prompt order even when requests finish in a
        different order.
        """

        if not prompts:
            return []

        requests = [
            self._input_processor.process(
                prompt,
                max_new_tokens=max_new_tokens,
            )
            for prompt in prompts
        ]
        self._validate_requests(requests)

        for request in requests:
            self._engine_core.add_request(request)
        while self._engine_core.has_work():
            self._engine_core.step()

        return [self._output_processor.process(request) for request in requests]

    def _validate_requests(self, requests: list[EngineRequest]) -> None:
        """Validate the complete batch before submitting any request."""

        if self._max_context_length is None:
            return
        for request in requests:
            total_tokens = len(request.prompt_token_ids) + request.max_new_tokens
            if total_tokens > self._max_context_length:
                raise ValueError(
                    "prompt and generated tokens exceed max_context_length "
                    f"({self._max_context_length})"
                )
            max_cached_tokens = total_tokens - 1
            if (
                self._max_cached_tokens is not None
                and max_cached_tokens > self._max_cached_tokens
            ):
                raise ValueError("request can never fit in the KV cache")
