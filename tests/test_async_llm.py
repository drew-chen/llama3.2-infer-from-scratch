import asyncio
import json
import uuid
from collections import deque
from contextlib import suppress
from pathlib import Path

import pytest
from safetensors.torch import save_file

from paged_inference.async_llm import AsyncLLM
from paged_inference.config import EngineConfig
from paged_inference.engine.output import EngineOutput
from paged_inference.engine.request import EngineRequest
from paged_inference.model.llama import LlamaForCausalLM
from paged_inference.output_processor import OutputProcessor


def make_request() -> EngineRequest:
    return EngineRequest(
        request_id=uuid.uuid4(),
        prompt_token_ids=[1, 2],
        max_new_tokens=4,
    )


def write_model_config(directory: Path) -> None:
    """Write the tiny Llama configuration used by production-path tests."""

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
        "eos_token_id": None,
    }
    (directory / "config.json").write_text(
        json.dumps(model_config),
        encoding="utf-8",
    )


def write_model_weights(directory: Path) -> None:
    """Write a tiny HF-named checkpoint matching the test configuration."""

    model = LlamaForCausalLM(EngineConfig.from_hugging_face(directory).model_config)
    state = {
        (name if name == "lm_head.weight" else f"model.{name}"): tensor.clone()
        for name, tensor in model.state_dict().items()
    }
    save_file(state, directory / "model.safetensors")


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
    write_model_config(tmp_path)
    write_model_weights(tmp_path)

    kv_block_size_bytes = 4096
    llm = AsyncLLM(
        tmp_path,
        kv_cache_memory_bytes=3 * kv_block_size_bytes + 100,
        device="cpu",
        output_processor=OutputProcessor(),
    )

    assert llm.engine_config is not None
    assert llm.engine_config.max_context_length == 4096
    assert llm.model_runner is not None

    with pytest.raises(ValueError, match="exceed max_context_length"):
        llm.add_request(
            EngineRequest(
                request_id=uuid.uuid4(),
                prompt_token_ids=[1] * 4090,
                max_new_tokens=7,
            )
        )


def test_loads_matching_tokenizer_for_output_processing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_model_config(tmp_path)
    write_model_weights(tmp_path)
    loaded_paths: list[str | Path] = []

    class StubTokenizer:
        def decode(
            self,
            token_ids: list[int],
            *,
            skip_special_tokens: bool,
            clean_up_tokenization_spaces: bool,
        ) -> str:
            return ""

    def load_tokenizer(model_path: str | Path) -> StubTokenizer:
        loaded_paths.append(model_path)
        return StubTokenizer()

    monkeypatch.setattr(
        "paged_inference.async_llm.AutoTokenizer.from_pretrained",
        load_tokenizer,
    )

    AsyncLLM(tmp_path, kv_cache_memory_bytes=4096, device="cpu")

    assert loaded_paths == [tmp_path]


def test_rejects_cache_budget_smaller_than_one_block(tmp_path: Path) -> None:
    write_model_config(tmp_path)

    with pytest.raises(ValueError, match="fit at least one physical block"):
        AsyncLLM(
            tmp_path,
            kv_cache_memory_bytes=4095,
            device="cpu",
            output_processor=OutputProcessor(),
        )


def test_routes_engine_outputs_to_request_queue() -> None:
    class OutputEngineCore:
        def __init__(self) -> None:
            self.request: EngineRequest | None = None

        def add_request(self, request: EngineRequest) -> None:
            self.request = request

        def has_work(self) -> bool:
            return self.request is not None

        def step(self) -> list[EngineOutput]:
            assert self.request is not None
            output = EngineOutput(
                request_id=self.request.request_id,
                token_id=42,
                finished=True,
            )
            self.request = None
            return [output]

    async def run_test() -> None:
        llm = AsyncLLM(engine_core=OutputEngineCore())  # type: ignore[arg-type]
        request = make_request()
        engine_task = asyncio.create_task(llm.run_engine_loop())
        llm.add_request(request)

        output = await asyncio.wait_for(
            llm.get_output(request.request_id),
            timeout=1,
        )

        engine_task.cancel()
        with suppress(asyncio.CancelledError):
            await engine_task

        assert output.request_id == request.request_id
        assert output.token_id == 42
        assert output.finished
        assert output.text is None

    asyncio.run(run_test())


def test_runs_local_checkpoint_to_finished_async_output(tmp_path: Path) -> None:
    async def run_test() -> None:
        write_model_config(tmp_path)
        write_model_weights(tmp_path)
        llm = AsyncLLM(
            tmp_path,
            kv_cache_memory_bytes=4096,
            device="cpu",
            output_processor=OutputProcessor(),
        )
        request = EngineRequest(
            request_id=uuid.uuid4(),
            prompt_token_ids=[1, 2],
            max_new_tokens=1,
        )
        engine_task = asyncio.create_task(llm.run_engine_loop())
        llm.add_request(request)

        output = await asyncio.wait_for(
            llm.get_output(request.request_id),
            timeout=1,
        )

        engine_task.cancel()
        with suppress(asyncio.CancelledError):
            await engine_task

        assert output.request_id == request.request_id
        assert 0 <= output.token_id < 128
        assert output.finished
        assert request.output_token_ids == [output.token_id]

    asyncio.run(run_test())
