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
        """Return whether some prompt tokens still need KV computation."""

        return self.num_computed_tokens < len(self.prompt_token_ids)

    @property
    def token_ids(self) -> list[int]:
        """Return the prompt followed by every generated token."""

        return [*self.prompt_token_ids, *self.output_token_ids]

    @property
    def num_scheduled_tokens(self) -> int:
        """Return how many tokens need KV computation in the next step.

        This is the number of remaining prompt tokens during prefill, one during
        ordinary decode, or the full token-history length after recompute
        preemption.
        """

        num_tokens = (
            len(self.prompt_token_ids)
            + len(self.output_token_ids)
            - self.num_computed_tokens
        )
        if num_tokens <= 0:
            raise ValueError("request must contain at least one uncomputed token")
        return num_tokens

    @property
    def scheduled_token_ids(self) -> list[int]:
        """Return tokens whose KV state must be computed in the next step.

        After preemption, ``num_computed_tokens`` is reset so the prompt and
        generated-token history are returned for KV-cache recomputation.
        """

        token_ids = self.token_ids
        end_position = self.num_computed_tokens + self.num_scheduled_tokens
        return token_ids[self.num_computed_tokens : end_position]
