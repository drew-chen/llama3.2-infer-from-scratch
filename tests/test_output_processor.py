import uuid

from paged_inference.engine.request import EngineRequest, RequestStatus
from paged_inference.output_processor import OutputProcessor, RequestOutput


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


def make_finished_request() -> EngineRequest:
    return EngineRequest(
        request_id=uuid.uuid4(),
        prompt_token_ids=[1, 2],
        max_new_tokens=2,
        output_token_ids=[7, 8],
        status=RequestStatus.FINISHED,
    )


def test_output_processor_supports_token_id_only_output() -> None:
    request = make_finished_request()

    output = OutputProcessor().process(request)

    assert output == RequestOutput(token_ids=[7, 8], text=None)
    assert output.token_ids is not request.output_token_ids


def test_output_processor_decodes_completed_request_once() -> None:
    tokenizer = StubTokenizer()
    request = make_finished_request()

    output = OutputProcessor(tokenizer).process(request)

    assert output == RequestOutput(
        token_ids=[7, 8],
        text="token-7token-8",
    )
    assert tokenizer.decode_calls == [([7, 8], True, False)]
