"""Manage paged KV-cache blocks, block tables, and slot allocation."""

import uuid
from collections import deque
from math import ceil

from paged_inference.config import EngineConfig
from paged_inference.engine.request import EngineRequest

# block table is a list of physical ids, where each idx represents a logical block id
type BlockTable = list[int]
type SlotMapping = list[int]


class KVCacheManager:
    """
    Manage CPU-side allocation metadata for the paged KV cache.

    Assign physical block IDs from the shared pool and maintain each request's
    block table, which maps logical block indices to physical block IDs. The
    ModelRunner owns the GPU cache tensors and uses the resulting block tables
    and slot mappings to access them.

    The KV cache is split by layer, and each layer is further split into
    physical blocks. Block allocation is not tracked separately by layer
    because every request uses the corresponding block index across all
    layers. The allocator therefore identifies an allocation by block ID
    rather than by (layer, block ID).
    """

    def __init__(self, config: EngineConfig, num_kv_blocks: int) -> None:
        if num_kv_blocks <= 0:
            raise ValueError("num_kv_blocks must be positive")
        if config.kv_block_size_tokens <= 0:
            raise ValueError("kv_block_size_tokens must be positive")

        self._block_size_tokens = config.kv_block_size_tokens
        self._num_kv_blocks = num_kv_blocks
        self._request_id_to_block_table: dict[uuid.UUID, BlockTable] = {}
        # Each block ID reserves the corresponding block across all layers.
        self._physical_free_list = deque(range(num_kv_blocks))

    @property
    def block_size_tokens(self) -> int:
        """Return the number of token slots in one physical block."""

        return self._block_size_tokens

    @property
    def num_kv_blocks(self) -> int:
        """Return the total number of physical blocks in the cache."""

        return self._num_kv_blocks

    @property
    def num_free_blocks(self) -> int:
        """Return the number of physical blocks available right now."""

        return len(self._physical_free_list)

    @property
    def capacity_tokens(self) -> int:
        """Return the maximum token slots that the whole cache can hold."""

        return self._num_kv_blocks * self._block_size_tokens

    def can_ever_fit(self, num_tokens: int) -> bool:
        """
        Return whether one request of ``num_tokens`` can fit in the cache.

        Unlike an allocation attempt, this checks total capacity rather than
        currently free blocks. Callers can use it to distinguish an impossible
        request from temporary cache exhaustion caused by other requests.
        """

        if num_tokens < 0:
            raise ValueError("num_tokens must not be negative")
        return ceil(num_tokens / self._block_size_tokens) <= self._num_kv_blocks

    def allocate_slots(self, request: EngineRequest) -> SlotMapping | None:
        """
        Assign any additional physical KV-cache blocks needed for the tokens
        scheduled in this engine step.

        Previously computed tokens retain their existing blocks. Their count is
        used only to determine the scheduled tokens' positions and the request's
        required total cache capacity.

        In this implementation, prefill schedules the entire prompt and decode
        schedules one token.

        Return the slot mapping for only the tokens scheduled in this step.
        Return None if the additional required blocks cannot be assigned.
        """
        block_table = self._request_id_to_block_table.setdefault(request.request_id, [])
        total_required_blocks = ceil(
            (request.num_computed_tokens + request.num_scheduled_tokens)
            / self._block_size_tokens
        )
        num_new_blocks = max(0, total_required_blocks - len(block_table))

        if not self._can_allocate_blocks(num_new_blocks):
            return None

        block_table.extend(self._allocate_blocks(num_new_blocks))

        start_position = request.num_computed_tokens
        end_position = start_position + request.num_scheduled_tokens
        slot_mapping: SlotMapping = []
        for position in range(start_position, end_position):
            logical_block_id = position // self._block_size_tokens
            offset_in_block = position % self._block_size_tokens
            physical_block_id = block_table[logical_block_id]
            slot_mapping.append(
                physical_block_id * self._block_size_tokens + offset_in_block
            )

        return slot_mapping

    def get_block_table(self, request_id: uuid.UUID) -> BlockTable:
        """Return a copy of the request's logical-to-physical block table."""

        return self._request_id_to_block_table[request_id].copy()

    def free(self, request_id: uuid.UUID) -> None:
        """Return all physical blocks owned by a completed request."""

        self._physical_free_list.extend(self._request_id_to_block_table.pop(request_id))

    def _can_allocate_blocks(self, num_blocks: int) -> bool:
        return len(self._physical_free_list) >= num_blocks

    def _allocate_blocks(self, num_blocks: int) -> list[int]:
        """Remove and return physical block IDs from the free list."""

        return [self._physical_free_list.popleft() for _ in range(num_blocks)]
