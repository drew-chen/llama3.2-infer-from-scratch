import uuid

from paged_inference.engine.core import EngineCore
from paged_inference.engine.request import EngineRequest
from paged_inference.engine.scheduler import Scheduler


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
