import uuid

import torch

from paged_inference.engine.core import EngineCore
from paged_inference.engine.kv_cache import KVCacheManager
from paged_inference.engine.request import EngineRequest, RequestStatus
from paged_inference.engine.scheduler import ScheduledWork, Scheduler


def make_request() -> EngineRequest:
    return EngineRequest(
        request_id=uuid.uuid4(),
        prompt_token_ids=[1, 2],
        max_new_tokens=4,
    )


def test_engine_core_adds_work_to_scheduler() -> None:
    engine = EngineCore()

    assert not engine.has_work()

    engine.add_request(make_request())

    assert engine.has_work()


def test_engine_core_runs_step_phases_in_order() -> None:
    calls: list[object] = []

    class TrackingScheduler(Scheduler):
        def schedule(self) -> object:
            calls.append("schedule")
            return "scheduler output"

    class TrackingEngineCore(EngineCore):
        def _execute_model(self, scheduler_output: object | None) -> object:
            calls.append(("execute", scheduler_output))
            return "model output"

        def _update_request_state(
            self,
            scheduler_output: object | None,
            model_output: object | None,
        ) -> None:
            calls.append(("update", scheduler_output, model_output))

    engine = TrackingEngineCore(TrackingScheduler())

    engine.step()

    assert calls == [
        "schedule",
        ("execute", "scheduler output"),
        ("update", "scheduler output", "model output"),
    ]


def test_runs_request_to_completion_and_reuses_freed_cache(make_config) -> None:
    class StubModelRunner:
        def __init__(self) -> None:
            self.calls: list[ScheduledWork] = []

        def run(self, scheduled_work: ScheduledWork) -> torch.Tensor:
            self.calls.append(scheduled_work)
            return torch.tensor([10 + len(self.calls)])

    cache_manager = KVCacheManager(
        make_config(kv_block_size_tokens=4),
        num_kv_blocks=1,
    )
    model_runner = StubModelRunner()
    engine = EngineCore(Scheduler(cache_manager), model_runner)
    request = make_request()
    request.max_new_tokens = 2

    engine.add_request(request)
    engine.step()

    assert request.status is RequestStatus.RUNNING
    assert request.num_computed_tokens == 2
    assert request.output_token_ids == [11]
    assert model_runner.calls[0].batched_slot_mapping == [0, 1]

    engine.step()

    assert request.status is RequestStatus.FINISHED
    assert request.num_computed_tokens == 3
    assert request.output_token_ids == [11, 12]
    assert not engine.has_work()

    next_request = make_request()
    assert cache_manager.allocate_slots(next_request) == [0, 1]


def test_continuous_batch_admits_new_request_while_first_decodes(make_config) -> None:
    class StubModelRunner:
        def __init__(self) -> None:
            self.calls: list[ScheduledWork] = []

        def run(self, scheduled_work: ScheduledWork) -> torch.Tensor:
            self.calls.append(scheduled_work)
            return torch.arange(
                20,
                20 + len(scheduled_work.running_requests),
            )

    cache_manager = KVCacheManager(
        make_config(kv_block_size_tokens=4),
        num_kv_blocks=2,
    )
    model_runner = StubModelRunner()
    engine = EngineCore(Scheduler(cache_manager), model_runner)
    first_request = make_request()
    first_request.max_new_tokens = 2
    engine.add_request(first_request)
    engine.step()

    second_request = make_request()
    second_request.max_new_tokens = 1
    engine.add_request(second_request)
    engine.step()

    second_batch = model_runner.calls[1]
    assert second_batch.running_requests == [first_request, second_request]
    assert second_batch.block_tables == [[0], [1]]
    assert second_batch.batched_slot_mapping == [2, 4, 5]
    assert first_request.output_token_ids == [20, 20]
    assert second_request.output_token_ids == [21]
    assert first_request.status is RequestStatus.FINISHED
    assert second_request.status is RequestStatus.FINISHED
