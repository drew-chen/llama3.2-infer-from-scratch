import uuid
from time import monotonic

from paged_inference.engine.request import EngineRequest, RequestStatus
from paged_inference.input_processor import InputProcessor


class StubTokenizer:
    def encode(self, text: str) -> list[int]:
        return [len(word) for word in text.split()]


def test_input_processor_uses_default_max_new_tokens() -> None:
    processor = InputProcessor(StubTokenizer(), default_max_new_tokens=32)

    before_process = monotonic()
    request = processor.process("paged attention")
    after_process = monotonic()

    assert isinstance(request, EngineRequest)
    assert request.prompt_token_ids == [5, 9]
    assert request.max_new_tokens == 32
    assert request.output_token_ids == []
    assert request.num_computed_tokens == 0
    assert request.status is RequestStatus.WAITING
    assert before_process <= request.arrival_time <= after_process
    assert isinstance(request.request_id, uuid.UUID)
    assert request.request_id.version == 4


def test_input_processor_accepts_max_new_tokens_override() -> None:
    processor = InputProcessor(StubTokenizer(), default_max_new_tokens=32)

    request = processor.process(
        "hello",
        max_new_tokens=8,
    )

    assert request.max_new_tokens == 8


def test_input_processor_generates_a_unique_request_id() -> None:
    processor = InputProcessor(StubTokenizer(), default_max_new_tokens=32)

    first = processor.process("one")
    second = processor.process("two")

    assert first.request_id != second.request_id
