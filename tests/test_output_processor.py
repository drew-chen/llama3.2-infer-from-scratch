import uuid

from paged_inference.engine.output import EngineOutput
from paged_inference.output_processor import (
    OutputProcessor,
    RequestOutput,
)


class StubTokenizer:
    def __init__(self) -> None:
        self.decode_calls: list[tuple[list[int], bool, bool]] = []

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        self.decode_calls.append(
            (token_ids.copy(), skip_special_tokens, clean_up_tokenization_spaces)
        )
        return "".join(f"token-{token_id}" for token_id in token_ids)


def test_output_processor_supports_token_id_only_output() -> None:
    engine_output = EngineOutput(
        request_id=uuid.uuid4(),
        token_id=42,
        finished=False,
    )

    output = OutputProcessor().process(engine_output)

    assert output == RequestOutput(
        request_id=engine_output.request_id,
        token_id=42,
        finished=False,
        text=None,
    )


def test_output_processor_decodes_the_new_token() -> None:
    tokenizer = StubTokenizer()
    engine_output = EngineOutput(
        request_id=uuid.uuid4(),
        token_id=7,
        finished=True,
    )

    output = OutputProcessor(tokenizer).process(engine_output)

    assert output == RequestOutput(
        request_id=engine_output.request_id,
        token_id=7,
        finished=True,
        text="token-7",
    )
    assert tokenizer.decode_calls == [([7], True, False)]


def test_output_processor_emits_cumulative_text_and_clears_finished_state() -> None:
    tokenizer = StubTokenizer()
    processor = OutputProcessor(tokenizer)
    request_id = uuid.uuid4()

    first = processor.process(EngineOutput(request_id, token_id=1, finished=False))
    second = processor.process(EngineOutput(request_id, token_id=2, finished=True))
    reused = processor.process(EngineOutput(request_id, token_id=3, finished=True))

    assert first.text == "token-1"
    assert second.text == "token-1token-2"
    assert reused.text == "token-3"
    assert tokenizer.decode_calls == [
        ([1], True, False),
        ([1, 2], True, False),
        ([3], True, False),
    ]


def test_output_processor_redecodes_incomplete_byte_sequences() -> None:
    class ByteTokenizer:
        def decode(
            self,
            token_ids: list[int],
            *,
            skip_special_tokens: bool,
            clean_up_tokenization_spaces: bool,
        ) -> str:
            return "\ufffd" if len(token_ids) == 1 else "\N{EURO SIGN}"

    processor = OutputProcessor(ByteTokenizer())
    request_id = uuid.uuid4()

    first = processor.process(EngineOutput(request_id, token_id=1, finished=False))
    second = processor.process(EngineOutput(request_id, token_id=2, finished=True))

    assert first.text == "\ufffd"
    assert second.text == "\N{EURO SIGN}"
