import uuid

import pytest

from paged_inference.engine.request import EngineRequest


def test_engine_request_init__rejects_empty_prompt() -> None:
    with pytest.raises(ValueError, match="prompt_token_ids must not be empty"):
        EngineRequest(
            request_id=uuid.uuid4(),
            prompt_token_ids=[],
            max_new_tokens=1,
        )


@pytest.mark.parametrize("max_new_tokens", [0, -1])
def test_engine_request_init__requires_positive_max_new_tokens(
    max_new_tokens: int,
) -> None:
    with pytest.raises(ValueError, match="max_new_tokens must be positive"):
        EngineRequest(
            request_id=uuid.uuid4(),
            prompt_token_ids=[1],
            max_new_tokens=max_new_tokens,
        )


def test_scheduled_token_ids__returns_remaining_prompt_for_prefill() -> None:
    request = EngineRequest(
        request_id=uuid.uuid4(),
        prompt_token_ids=[10, 11, 12],
        max_new_tokens=1,
        num_computed_tokens=1,
    )

    assert request.num_scheduled_tokens == 2
    assert request.scheduled_token_ids == [11, 12]


def test_scheduled_token_ids__returns_newest_output_token_for_decode() -> None:
    request = EngineRequest(
        request_id=uuid.uuid4(),
        prompt_token_ids=[10, 11],
        max_new_tokens=2,
        output_token_ids=[20, 21],
        num_computed_tokens=3,
    )

    assert request.num_scheduled_tokens == 1
    assert request.scheduled_token_ids == [21]


def test_scheduled_token_ids__decode_requires_output_token() -> None:
    request = EngineRequest(
        request_id=uuid.uuid4(),
        prompt_token_ids=[10],
        max_new_tokens=1,
        num_computed_tokens=1,
    )

    with pytest.raises(ValueError, match="at least one uncomputed token"):
        _ = request.scheduled_token_ids


def test_scheduled_token_ids__returns_full_history_after_preemption() -> None:
    request = EngineRequest(
        request_id=uuid.uuid4(),
        prompt_token_ids=[10, 11],
        max_new_tokens=3,
        output_token_ids=[20, 21],
        num_computed_tokens=0,
    )

    assert request.num_scheduled_tokens == 4
    assert request.scheduled_token_ids == [10, 11, 20, 21]
