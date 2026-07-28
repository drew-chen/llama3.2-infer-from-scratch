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

    @property
    def is_prefill(self) -> bool:
        return self.num_computed_tokens < len(self.prompt_token_ids)
