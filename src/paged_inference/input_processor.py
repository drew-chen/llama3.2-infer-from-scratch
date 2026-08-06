"""Convert user inputs into requests understood by the inference engine."""

import uuid

from transformers import PreTrainedTokenizerBase

from paged_inference.engine.request import EngineRequest


class InputProcessor:
    """Tokenize prompts and create engine-owned request state."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer

    def process(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
    ) -> EngineRequest:
        """Convert one prompt into an inference-engine request."""

        return EngineRequest(
            request_id=uuid.uuid4(),
            prompt_token_ids=self.tokenizer.encode(prompt),
            max_new_tokens=max_new_tokens,
        )
