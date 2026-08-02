import uuid

from paged_inference.engine.output import EngineOutput
from paged_inference.output_processor import (
    OutputProcessor,
    RequestOutput,
)


class StubTokenizer:
    def __init__(self) -> None:
        self.decode_calls: list[tuple[list[int], bool]] = []

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool,
    ) -> str:
        self.decode_calls.append((token_ids, skip_special_tokens))
        return f"token-{token_ids[0]}"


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
    assert tokenizer.decode_calls == [([7], True)]
