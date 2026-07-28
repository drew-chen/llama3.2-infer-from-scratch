"""Convert user inputs into requests understood by the inference engine."""

import uuid

from transformers import PreTrainedTokenizerBase

from paged_inference.engine.request import EngineRequest


class InputProcessor:
    """Tokenize prompts and create engine-owned request state."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        default_max_new_tokens: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.default_max_new_tokens = default_max_new_tokens

    def process(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
    ) -> EngineRequest:
        """Convert one prompt into an inference-engine request."""

        return EngineRequest(
            request_id=uuid.uuid4(),
            prompt_token_ids=self.tokenizer.encode(prompt),
            max_new_tokens=(
                self.default_max_new_tokens
                if max_new_tokens is None
                else max_new_tokens
            ),
        )
