import asyncio
import json
import uuid
from collections import deque
from contextlib import suppress
from pathlib import Path

import pytest

from paged_inference.async_llm import AsyncLLM
from paged_inference.engine.request import EngineRequest


def make_request() -> EngineRequest:
    return EngineRequest(
        request_id=uuid.uuid4(),
        prompt_token_ids=[1, 2],
        max_new_tokens=4,
    )


class FakeEngineCore:
    def __init__(self, expected_requests: int) -> None:
        self._requests: deque[EngineRequest] = deque()
        self._expected_requests = expected_requests
        self.processed_request_ids: list[uuid.UUID] = []
        self.finished = asyncio.Event()

    def add_request(self, request: EngineRequest) -> None:
        self._requests.append(request)

    def has_work(self) -> bool:
        return bool(self._requests)

    def step(self) -> None:
        request = self._requests.popleft()
        self.processed_request_ids.append(request.request_id)
        if len(self.processed_request_ids) == self._expected_requests:
            self.finished.set()


def test_async_llm_accepts_requests_from_multiple_producers() -> None:
    async def run_test() -> None:
        engine_core = FakeEngineCore(expected_requests=3)
        llm = AsyncLLM(engine_core=engine_core)  # type: ignore[arg-type]
        requests = [make_request() for _ in range(3)]
        engine_task = asyncio.create_task(llm.run_engine_loop())

        async def produce(request: EngineRequest) -> None:
            llm.add_request(request)

        await asyncio.gather(*(produce(request) for request in requests))
        await asyncio.wait_for(engine_core.finished.wait(), timeout=1)

        engine_task.cancel()
        with suppress(asyncio.CancelledError):
            await engine_task

        assert set(engine_core.processed_request_ids) == {
            request.request_id for request in requests
        }

    asyncio.run(run_test())


def test_constructs_engine_config_and_cache_from_model_path(tmp_path: Path) -> None:
    model_config = {
        "model_type": "llama",
        "max_position_embeddings": 8192,
        "vocab_size": 128,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 8,
        "rms_norm_eps": 1e-5,
        "torch_dtype": "bfloat16",
    }
    (tmp_path / "config.json").write_text(
        json.dumps(model_config),
        encoding="utf-8",
    )

    kv_block_size_bytes = 4096
    llm = AsyncLLM(
        tmp_path,
        kv_cache_memory_bytes=3 * kv_block_size_bytes + 100,
        device="cpu",
    )

    assert llm.engine_config is not None
    assert llm.engine_config.max_context_length == 4096
    assert llm.model_runner is not None


def test_rejects_cache_budget_smaller_than_one_block(tmp_path: Path) -> None:
    model_config = {
        "model_type": "llama",
        "max_position_embeddings": 8192,
        "vocab_size": 128,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 8,
        "rms_norm_eps": 1e-5,
        "torch_dtype": "bfloat16",
    }
    (tmp_path / "config.json").write_text(
        json.dumps(model_config),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="fit at least one physical block"):
        AsyncLLM(tmp_path, kv_cache_memory_bytes=4095, device="cpu")
