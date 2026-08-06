"""Convert engine results into user-facing request outputs."""

from dataclasses import dataclass
from typing import Protocol

from paged_inference.engine.request import EngineRequest


class TokenDecoder(Protocol):
    """The small part of a Hugging Face tokenizer used for output decoding."""

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        """Decode token IDs into text."""


@dataclass(frozen=True, slots=True)
class RequestOutput:
    """The complete generated token sequence and its optional decoded text."""

    token_ids: list[int]
    text: str | None


class OutputProcessor:
    """Convert a completed engine request into an offline result."""

    def __init__(self, tokenizer: TokenDecoder | None = None) -> None:
        self.tokenizer = tokenizer

    def process(self, request: EngineRequest) -> RequestOutput:
        """Decode a request's generated tokens once, after completion."""

        token_ids = request.output_token_ids.copy()
        text = None
        if self.tokenizer is not None:
            text = self.tokenizer.decode(
                token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

        return RequestOutput(
            token_ids=token_ids,
            text=text,
        )
