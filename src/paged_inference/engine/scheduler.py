"""Select request work for each continuously batched engine step."""

from collections import deque
from dataclasses import dataclass

from paged_inference.engine.kv_cache import KVCacheManager
from paged_inference.engine.request import EngineRequest, RequestStatus


@dataclass
class ScheduledWork:
    """Describe one model step's requests and corresponding cache mappings."""

    requests: list[EngineRequest]
    block_tables: list[list[int]]
    slot_mapping: list[int]


class Scheduler:
    """Own request queues and select work for an engine step."""

    def __init__(self, kv_cache_manager: KVCacheManager | None = None) -> None:
        self._waiting_requests: deque[EngineRequest] = deque()
        self._running_requests: list[EngineRequest] = []
        self._kv_cache_manager = kv_cache_manager

    def add_request(self, request: EngineRequest) -> None:
        """Add a new request to the end of the waiting queue."""

        if self._kv_cache_manager is not None:
            max_cached_tokens = (
                len(request.prompt_token_ids) + request.max_new_tokens - 1
            )
            if not self._kv_cache_manager.can_ever_fit(max_cached_tokens):
                raise ValueError("request can never fit in the KV cache")
        self._waiting_requests.append(request)

    def has_work(self) -> bool:
        """Return whether any request is waiting or running."""

        return bool(self._waiting_requests or self._running_requests)

    def schedule(self) -> ScheduledWork:
        """Schedule running requests, then admit waiting requests that fit."""

        scheduled_requests: list[EngineRequest] = []
        block_tables: list[list[int]] = []
        batch_slot_mapping: list[int] = []

        if self._kv_cache_manager is None:
            raise RuntimeError("Scheduler requires a KVCacheManager to schedule work")

        # Continuous batching rebuilds membership every step: retain runnable
        # requests first, then append newly admitted waiting requests.
        for request in self._running_requests:
            slot_mapping = self._kv_cache_manager.allocate_slots(request)
            if slot_mapping is None:
                continue
            scheduled_requests.append(request)
            block_tables.append(
                self._kv_cache_manager.get_block_table(request.request_id)
            )
            batch_slot_mapping.extend(slot_mapping)

        while self._waiting_requests:
            request = self._waiting_requests[0]
            slot_mapping = self._kv_cache_manager.allocate_slots(request)
            if slot_mapping is None:
                break

            self._waiting_requests.popleft()
            request.status = RequestStatus.RUNNING
            self._running_requests.append(request)
            scheduled_requests.append(request)
            block_tables.append(
                self._kv_cache_manager.get_block_table(request.request_id)
            )
            batch_slot_mapping.extend(slot_mapping)

        if not scheduled_requests:
            raise RuntimeError(
                "no request could be scheduled; cache preemption is not implemented"
            )

        return ScheduledWork(
            requests=scheduled_requests,
            block_tables=block_tables,
            slot_mapping=batch_slot_mapping,
        )

    def finish_request(self, request: EngineRequest) -> None:
        """Remove a completed request and release its KV-cache blocks."""

        self._running_requests.remove(request)
        self._kv_cache_manager.free(request.request_id)
