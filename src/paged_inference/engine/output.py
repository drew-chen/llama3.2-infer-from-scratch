"""Define the token event emitted by one engine step."""

import uuid
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EngineOutput:
    """One request result produced by a single engine step."""

    request_id: uuid.UUID
    token_id: int
    finished: bool
