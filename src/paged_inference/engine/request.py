"""Define inference request state and lifecycle types."""

import uuid
from dataclasses import dataclass, field
from enum import Enum, auto
from time import monotonic


class RequestStatus(Enum):
    """Lifecycle state of an inference request."""

    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


@dataclass(slots=True)
class EngineRequest:
    """Mutable request state owned by the inference engine."""

    request_id: uuid.UUID
    prompt_token_ids: list[int]
    max_new_tokens: int
    arrival_time: float = field(default_factory=monotonic)
    output_token_ids: list[int] = field(default_factory=list)
    num_computed_tokens: int = 0
    status: RequestStatus = RequestStatus.WAITING

    def __post_init__(self) -> None:
        """Validate the user-controlled request parameters."""

        if not self.prompt_token_ids:
            raise ValueError("prompt_token_ids must not be empty")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")

    @property
    def is_prefill(self) -> bool:
        return self.num_computed_tokens < len(self.prompt_token_ids)

    @property
    def num_scheduled_tokens(self) -> int:
        """Return the token count for this implementation's next model step."""

        if self.is_prefill:
            return len(self.prompt_token_ids) - self.num_computed_tokens
        return 1

    @property
    def scheduled_token_ids(self) -> list[int]:
        """Return the remaining prompt or newest token for the next model step."""

        if self.is_prefill:
            return self.prompt_token_ids[self.num_computed_tokens :]
        if not self.output_token_ids:
            raise ValueError("decode requests must contain a generated token")
        return [self.output_token_ids[-1]]
