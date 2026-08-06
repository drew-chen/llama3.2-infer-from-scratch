"""Synchronous interface for offline batched inference."""

from pathlib import Path

import torch
from transformers import AutoTokenizer

from paged_inference.config import EngineConfig
from paged_inference.engine.core import EngineCore
from paged_inference.engine.kv_cache import KVCacheManager
from paged_inference.engine.request import EngineRequest
from paged_inference.engine.scheduler import Scheduler
from paged_inference.input_processor import InputProcessor
from paged_inference.model.runner import ModelRunner
from paged_inference.output_processor import OutputProcessor, RequestOutput


class LLM:
    """Run a batch of prompts to completion with a synchronous engine."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        kv_cache_memory_bytes: int | None = None,
        device: torch.device | str = "cuda",
        engine_core: EngineCore | None = None,
        input_processor: InputProcessor | None = None,
        output_processor: OutputProcessor | None = None,
    ) -> None:
        if engine_core is not None:
            if model_path is not None or kv_cache_memory_bytes is not None:
                raise ValueError(
                    "model_path and kv_cache_memory_bytes cannot be combined "
                    "with engine_core"
                )
            if input_processor is None:
                raise ValueError("input_processor is required with engine_core")
            self._engine_config: EngineConfig | None = None
            self._model_runner: ModelRunner | None = None
            self._max_cached_tokens: int | None = None
            self._engine_core = engine_core
            self._input_processor = input_processor
            self._output_processor = output_processor or OutputProcessor()
            return

        if model_path is None or kv_cache_memory_bytes is None:
            raise ValueError(
                "model_path and kv_cache_memory_bytes are required without engine_core"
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
        num_kv_blocks = kv_cache_memory_bytes // self._engine_config.kv_block_size_bytes
        if num_kv_blocks == 0:
            raise ValueError(
                "kv_cache_memory_bytes must fit at least one physical block "
                f"({self._engine_config.kv_block_size_bytes} bytes)"
            )
        self._max_cached_tokens = (
            num_kv_blocks * self._engine_config.kv_block_size_tokens
        )

        self._model_runner = ModelRunner(
            self._engine_config,
            num_kv_blocks,
            device,
            model_path=model_path,
        )
        scheduler = Scheduler(KVCacheManager(self._engine_config, num_kv_blocks))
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
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        self._input_processor = InputProcessor(tokenizer)
        self._output_processor = OutputProcessor(tokenizer)

    @property
    def engine_config(self) -> EngineConfig | None:
        """Return the production engine configuration, if one was constructed."""

        return self._engine_config

    @property
    def model_runner(self) -> ModelRunner | None:
        """Return the production model runner, if one was constructed."""

        return self._model_runner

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

        if self._engine_config is None:
            return
        for request in requests:
            total_tokens = len(request.prompt_token_ids) + request.max_new_tokens
            if total_tokens > self._engine_config.max_context_length:
                raise ValueError(
                    "prompt and generated tokens exceed max_context_length "
                    f"({self._engine_config.max_context_length})"
                )
            max_cached_tokens = total_tokens - 1
            if (
                self._max_cached_tokens is not None
                and max_cached_tokens > self._max_cached_tokens
            ):
                raise ValueError("request can never fit in the KV cache")
