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
    """Own request queues and select work for an engine step.

    For educational simplicity, cache exhaustion preempts the request whose
    allocation failed. A production scheduler may instead select a victim by
    priority, recomputation cost, or other scheduling policy.
    """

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
        """Build the next continuous batch.

        First try to extend every running request's cache. If one cannot obtain
        the required blocks, preempt it by freeing its blocks and returning it to
        the waiting queue for prefill-style recomputation. Then admit waiting
        requests in first-come, first-served order until the next request cannot
        fit.
        """

        scheduled_requests: list[EngineRequest] = []
        block_tables: list[list[int]] = []
        batch_slot_mapping: list[int] = []

        if self._kv_cache_manager is None:
            raise RuntimeError("Scheduler requires a KVCacheManager to schedule work")

        # Continuous batching rebuilds membership every step. A running request
        # that cannot grow its cache is preempted: its blocks are freed and its
        # full token history will be recomputed when it is admitted again.
        running_requests: list[EngineRequest] = []
        preempted_requests: list[EngineRequest] = []
        for request in self._running_requests:
            slot_mapping = self._kv_cache_manager.allocate_slots(request)
            if slot_mapping is None:
                self._kv_cache_manager.free(request.request_id)
                request.num_computed_tokens = 0
                request.status = RequestStatus.WAITING
                preempted_requests.append(request)
                continue
            running_requests.append(request)
            scheduled_requests.append(request)
            block_tables.append(
                self._kv_cache_manager.get_block_table(request.request_id)
            )
            batch_slot_mapping.extend(slot_mapping)

        self._running_requests = running_requests
        # Preempted requests arrived before existing waiters, so retain their
        # original order at the front of the FCFS queue.
        self._waiting_requests.extendleft(reversed(preempted_requests))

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
            raise RuntimeError("no request could be scheduled")

        return ScheduledWork(
            requests=scheduled_requests,
            block_tables=block_tables,
            slot_mapping=batch_slot_mapping,
        )

    def finish_request(self, request: EngineRequest) -> None:
        """Remove a completed request and release its KV-cache blocks."""

        self._running_requests.remove(request)
        self._kv_cache_manager.free(request.request_id)
