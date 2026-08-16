import json
from collections import deque
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from paged_inference import LLM
from paged_inference.config import EngineConfig
from paged_inference.engine.request import EngineRequest, RequestStatus
from paged_inference.input_processor import InputProcessor
from paged_inference.model.llama import LlamaForCausalLM
from paged_inference.output_processor import OutputProcessor


class StubTokenizer:
    def encode(self, text: str) -> list[int]:
        return [len(word) for word in text.split()]

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        return " ".join(str(token_id) for token_id in token_ids)


class FakeEngineCore:
    def __init__(self) -> None:
        self.requests: list[EngineRequest] = []
        self.pending_requests: deque[EngineRequest] = deque()
        self.num_steps = 0

    def add_request(self, request: EngineRequest) -> None:
        self.requests.append(request)
        self.pending_requests.append(request)

    def has_work(self) -> bool:
        return bool(self.pending_requests)

    def step(self) -> None:
        # Both prompts must be submitted before synchronous execution starts.
        assert len(self.requests) == 2
        self.num_steps += 1
        request = self.pending_requests.pop()
        request.output_token_ids.append(request.prompt_token_ids[0] + 10)
        request.status = RequestStatus.FINISHED


class FakeExecutor:
    def __init__(self, *_args, **_kwargs) -> None:
        self.shutdown_calls = 0

    def run(self, scheduled_work):
        return torch.zeros(len(scheduled_work.requests), dtype=torch.long)

    def shutdown(self) -> None:
        self.shutdown_calls += 1


def write_model_config(directory: Path) -> None:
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
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
        "eos_token_id": None,
    }
    (directory / "config.json").write_text(
        json.dumps(model_config),
        encoding="utf-8",
    )


def write_model_weights(directory: Path) -> None:
    model = LlamaForCausalLM(EngineConfig.from_hugging_face(directory).model_config)
    with torch.no_grad():
        for parameter in model.parameters():
            torch.nn.init.normal_(parameter, mean=0.0, std=0.02)
    state = {
        (name if name == "lm_head.weight" else f"model.{name}"): tensor.clone()
        for name, tensor in model.state_dict().items()
    }
    save_file(state, directory / "model.safetensors")


def make_test_llm(engine_core: FakeEngineCore) -> LLM:
    tokenizer = StubTokenizer()
    return LLM.from_components(
        engine_core,  # type: ignore[arg-type]
        input_processor=InputProcessor(tokenizer),  # type: ignore[arg-type]
        output_processor=OutputProcessor(tokenizer),
    )


def test_generate__returns_complete_batch_in_input_order() -> None:
    engine_core = FakeEngineCore()
    llm = make_test_llm(engine_core)

    outputs = llm.generate(["one", "three words"], max_new_tokens=1)

    assert engine_core.num_steps == 2
    assert [output.token_ids for output in outputs] == [[13], [15]]
    assert [output.text for output in outputs] == ["13", "15"]


def test_generate__empty_batch_does_not_execute_engine() -> None:
    engine_core = FakeEngineCore()
    llm = make_test_llm(engine_core)

    assert llm.generate([], max_new_tokens=1) == []
    assert engine_core.num_steps == 0


def test_generate__rejects_batch_exceeding_context_length(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_model_config(tmp_path)
    write_model_weights(tmp_path)
    tokenizer = StubTokenizer()
    monkeypatch.setattr(
        "paged_inference.llm.AutoTokenizer.from_pretrained",
        lambda model_path: tokenizer,
    )
    monkeypatch.setattr("paged_inference.llm.LocalExecutor", FakeExecutor)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    llm = LLM(tmp_path, kv_cache_memory_bytes=4096)

    with pytest.raises(ValueError, match="exceed max_context_length"):
        llm.generate(
            ["valid", "x " * 4090],
            max_new_tokens=7,
        )


def test_llm_init__rejects_cache_budget_smaller_than_one_block(tmp_path: Path) -> None:
    write_model_config(tmp_path)

    with pytest.raises(ValueError, match="fit at least one physical block"):
        LLM(tmp_path, kv_cache_memory_bytes=4095, device="cpu")


def test_generate__runs_local_checkpoint_to_finished_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_model_config(tmp_path)
    write_model_weights(tmp_path)
    tokenizer = StubTokenizer()
    monkeypatch.setattr(
        "paged_inference.llm.AutoTokenizer.from_pretrained",
        lambda model_path: tokenizer,
    )
    if not torch.cuda.is_available():
        pytest.skip("executor integration requires CUDA")
    llm = LLM(tmp_path, kv_cache_memory_bytes=4096)

    try:
        [output] = llm.generate(["a bb"], max_new_tokens=1)
    finally:
        llm.shutdown()

    assert len(output.token_ids) == 1
    assert 0 <= output.token_ids[0] < 128
    assert output.text == str(output.token_ids[0])


@pytest.mark.parametrize("tensor_parallel_size", [0, -1, True, 1.5])
def test_llm_init__rejects_invalid_tensor_parallel_size(
    tmp_path: Path,
    tensor_parallel_size,
) -> None:
    write_model_config(tmp_path)

    with pytest.raises((TypeError, ValueError), match="tensor_parallel_size"):
        LLM(
            tmp_path,
            kv_cache_memory_bytes=4096,
            tensor_parallel_size=tensor_parallel_size,
        )


def test_llm_init__rejects_non_cuda_device(tmp_path: Path) -> None:
    write_model_config(tmp_path)

    with pytest.raises(ValueError, match="requires a CUDA device"):
        LLM(tmp_path, kv_cache_memory_bytes=4096, device="cpu")


def test_llm_init__rejects_insufficient_visible_gpus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_model_config(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    with pytest.raises(ValueError, match="requires that many visible CUDA devices"):
        LLM(tmp_path, kv_cache_memory_bytes=4096, tensor_parallel_size=2)


def test_llm_shutdown__is_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_model_config(tmp_path)
    tokenizer = StubTokenizer()
    monkeypatch.setattr(
        "paged_inference.llm.AutoTokenizer.from_pretrained",
        lambda model_path: tokenizer,
    )
    monkeypatch.setattr("paged_inference.llm.LocalExecutor", FakeExecutor)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    llm = LLM(tmp_path, kv_cache_memory_bytes=4096)
    executor = llm._executor

    llm.shutdown()
    llm.shutdown()

    assert executor is not None
    assert executor.shutdown_calls == 1
