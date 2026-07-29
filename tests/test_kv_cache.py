import uuid

from paged_inference.config import EngineConfig
from paged_inference.engine.kv_cache import KVCacheManager
from paged_inference.engine.request import EngineRequest


def make_config(*, block_size: int = 4) -> EngineConfig:
    return EngineConfig(
        model_max_context_length=32,
        max_context_length=32,
        num_hidden_layers=2,
        num_key_value_heads=2,
        head_dim=8,
        cache_dtype="bfloat16",
        kv_block_size_tokens=block_size,
    )


def make_request(prompt_token_ids: list[int]) -> EngineRequest:
    return EngineRequest(
        request_id=uuid.uuid4(),
        prompt_token_ids=prompt_token_ids,
        max_new_tokens=8,
    )


def test_allocate_slots_allocates_prefill_blocks_and_returns_token_slots() -> None:
    manager = KVCacheManager(make_config(), num_kv_blocks=3)
    request = make_request([10, 11, 12, 13, 14, 15])

    assert manager.allocate_slots(request) == [0, 1, 2, 3, 4, 5]
    assert manager.get_block_table(request.request_id) == [0, 1]


def test_allocate_slots_reuses_then_extends_blocks_during_decode() -> None:
    manager = KVCacheManager(make_config(), num_kv_blocks=3)
    request = make_request([10, 11, 12, 13, 14, 15])
    manager.allocate_slots(request)

    request.num_computed_tokens = 6
    assert manager.allocate_slots(request) == [6]
    assert manager.get_block_table(request.request_id) == [0, 1]

    request.num_computed_tokens = 8
    assert manager.allocate_slots(request) == [8]
    assert manager.get_block_table(request.request_id) == [0, 1, 2]


def test_allocate_slots_returns_none_without_partially_allocating() -> None:
    manager = KVCacheManager(make_config(), num_kv_blocks=1)
    request = make_request([10, 11, 12, 13, 14])

    assert manager.allocate_slots(request) is None
    assert manager.get_block_table(request.request_id) == []
