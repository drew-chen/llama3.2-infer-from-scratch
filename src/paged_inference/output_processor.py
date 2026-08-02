"""Convert engine results into user-facing request outputs."""

import uuid
from dataclasses import dataclass
from typing import Protocol

from paged_inference.engine.output import EngineOutput


class TokenDecoder(Protocol):
    """The small part of a Hugging Face tokenizer used for output decoding."""

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool,
    ) -> str:
        """Decode token IDs into text."""


@dataclass(frozen=True, slots=True)
class RequestOutput:
    """One token delta returned to an inference-engine caller."""

    request_id: uuid.UUID
    token_id: int
    finished: bool
    text: str | None


class OutputProcessor:
    """Optionally decode engine token results into user-facing text deltas.

    Decoding one token at a time keeps this reference implementation stateless and
    makes each output correspond directly to one engine step. A production streamer
    may instead buffer tokens so it can correctly handle byte-level tokens and text
    whose rendering depends on adjacent tokens.
    """

    def __init__(self, tokenizer: TokenDecoder | None = None) -> None:
        self.tokenizer = tokenizer

    def process(self, output: EngineOutput) -> RequestOutput:
        """Convert one engine token result into a request output.

        ``text`` is ``None`` when no tokenizer was supplied. Otherwise, it contains
        the decoded text for the newly generated token; special tokens are omitted.
        """

        text = (
            None
            if self.tokenizer is None
            else self.tokenizer.decode(
                [output.token_id],
                skip_special_tokens=True,
            )
        )
        return RequestOutput(
            request_id=output.request_id,
            token_id=output.token_id,
            finished=output.finished,
            text=text,
        )
