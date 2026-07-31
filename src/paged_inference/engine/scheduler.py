"""Select request work for each continuously batched engine step."""

from collections import deque
from dataclasses import dataclass

from paged_inference.engine.kv_cache import KVCacheManager
from paged_inference.engine.request import EngineRequest


@dataclass
class ScheduledWork:
    """Describe the requests and cache mappings for one model step."""

    running_requests: list[EngineRequest]
    block_tables: list[list[int]]
    batched_slot_mapping: list[int]


class Scheduler:
    """Own request queues and select work for an engine step."""

    def __init__(self, kv_cache_manager: KVCacheManager | None = None) -> None:
        self._waiting_requests: deque[EngineRequest] = deque()
        self._running_requests: list[EngineRequest] = []
        self._kv_cache_manager = kv_cache_manager

    def add_request(self, request: EngineRequest) -> None:
        """Add a new request to the end of the waiting queue."""

        self._waiting_requests.append(request)

    def has_work(self) -> bool:
        """Return whether any request is waiting or running."""

        return bool(self._waiting_requests or self._running_requests)

    def schedule(self) -> list[EngineRequest]:
        """Select requests and token counts for the next engine step."""

        scheduled_requests: list[EngineRequest] = []
        batched_slot_mapping: list[int] = []

        if self._kv_cache_manager is None:
            raise RuntimeError("Scheduler requires a KVCacheManager to schedule work")

        for request in self._running_requests:
            slot_mapping = self._kv_cache_manager.allocate_slots(request)
            batched_slot_mapping.extend(slot_mapping)
