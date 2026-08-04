import uuid

from paged_inference.engine.kv_cache import KVCacheManager
from paged_inference.engine.request import EngineRequest


def make_request(prompt_token_ids: list[int]) -> EngineRequest:
    return EngineRequest(
        request_id=uuid.uuid4(),
        prompt_token_ids=prompt_token_ids,
        max_new_tokens=8,
    )


def test_allocate_slots_allocates_prefill_blocks_and_returns_token_slots(
    make_config,
) -> None:
    manager = KVCacheManager(
        make_config(kv_block_size_tokens=4),
        num_kv_blocks=3,
    )
    request = make_request([10, 11, 12, 13, 14, 15])

    assert manager.allocate_slots(request) == [0, 1, 2, 3, 4, 5]
    assert manager.get_block_table(request.request_id) == [0, 1]


def test_allocate_slots_reuses_then_extends_blocks_during_decode(
    make_config,
) -> None:
    manager = KVCacheManager(
        make_config(kv_block_size_tokens=4),
        num_kv_blocks=3,
    )
    request = make_request([10, 11, 12, 13, 14, 15])
    manager.allocate_slots(request)

    request.num_computed_tokens = 6
    request.output_token_ids = [20]
    assert manager.allocate_slots(request) == [6]
    assert manager.get_block_table(request.request_id) == [0, 1]

    request.num_computed_tokens = 8
    request.output_token_ids = [20, 21, 22]
    assert manager.allocate_slots(request) == [8]
    assert manager.get_block_table(request.request_id) == [0, 1, 2]


def test_allocate_slots_returns_none_without_partially_allocating(
    make_config,
) -> None:
    manager = KVCacheManager(
        make_config(kv_block_size_tokens=4),
        num_kv_blocks=1,
    )
    request = make_request([10, 11, 12, 13, 14])

    assert manager.allocate_slots(request) is None
    assert manager.get_block_table(request.request_id) == []


def test_capacity_distinguishes_total_capacity_from_free_blocks(make_config) -> None:
    manager = KVCacheManager(
        make_config(kv_block_size_tokens=4),
        num_kv_blocks=2,
    )

    assert manager.block_size_tokens == 4
    assert manager.num_kv_blocks == 2
    assert manager.capacity_tokens == 8
    assert manager.num_free_blocks == 2
    assert manager.can_ever_fit(8)
    assert not manager.can_ever_fit(9)

    manager.allocate_slots(make_request([10, 11, 12, 13]))

    assert manager.num_free_blocks == 1
    assert manager.can_ever_fit(8)


def test_can_ever_fit_rejects_negative_token_count(make_config) -> None:
    manager = KVCacheManager(make_config(), num_kv_blocks=1)

    try:
        manager.can_ever_fit(-1)
    except ValueError as error:
        assert str(error) == "num_tokens must not be negative"
    else:
        raise AssertionError("expected negative token count to be rejected")
