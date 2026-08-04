import uuid

import pytest

from paged_inference.engine.request import EngineRequest


def test_request_rejects_empty_prompt() -> None:
    with pytest.raises(ValueError, match="prompt_token_ids must not be empty"):
        EngineRequest(
            request_id=uuid.uuid4(),
            prompt_token_ids=[],
            max_new_tokens=1,
        )


@pytest.mark.parametrize("max_new_tokens", [0, -1])
def test_request_requires_positive_max_new_tokens(max_new_tokens: int) -> None:
    with pytest.raises(ValueError, match="max_new_tokens must be positive"):
        EngineRequest(
            request_id=uuid.uuid4(),
            prompt_token_ids=[1],
            max_new_tokens=max_new_tokens,
        )


def test_prefill_schedules_remaining_prompt() -> None:
    request = EngineRequest(
        request_id=uuid.uuid4(),
        prompt_token_ids=[10, 11, 12],
        max_new_tokens=1,
        num_computed_tokens=1,
    )

    assert request.num_scheduled_tokens == 2
    assert request.scheduled_token_ids == [11, 12]


def test_decode_schedules_newest_output_token() -> None:
    request = EngineRequest(
        request_id=uuid.uuid4(),
        prompt_token_ids=[10, 11],
        max_new_tokens=2,
        output_token_ids=[20, 21],
        num_computed_tokens=3,
    )

    assert request.num_scheduled_tokens == 1
    assert request.scheduled_token_ids == [21]


def test_decode_requires_an_output_token() -> None:
    request = EngineRequest(
        request_id=uuid.uuid4(),
        prompt_token_ids=[10],
        max_new_tokens=1,
        num_computed_tokens=1,
    )

    with pytest.raises(ValueError, match="at least one uncomputed token"):
        _ = request.scheduled_token_ids


def test_preempted_request_schedules_its_full_token_history() -> None:
    request = EngineRequest(
        request_id=uuid.uuid4(),
        prompt_token_ids=[10, 11],
        max_new_tokens=3,
        output_token_ids=[20, 21],
        num_computed_tokens=0,
    )

    assert request.num_scheduled_tokens == 4
    assert request.scheduled_token_ids == [10, 11, 20, 21]
