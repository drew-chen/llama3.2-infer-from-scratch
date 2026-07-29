"""Coordinate scheduling, model execution, and request-state updates."""

from paged_inference.engine.request import EngineRequest
from paged_inference.engine.scheduler import Scheduler
from paged_inference.model.runner import ModelRunner


class EngineCore:
    """Own the synchronous inference-engine step loop."""

    def __init__(
        self,
        scheduler: Scheduler | None = None,
        model_runner: ModelRunner | None = None,
    ) -> None:
        self._scheduler = scheduler if scheduler is not None else Scheduler()
        self._model_runner = model_runner

    def add_request(self, request: EngineRequest) -> None:
        """Submit a request to the scheduler."""

        self._scheduler.add_request(request)

    def has_work(self) -> bool:
        """Return whether the engine has requests to process."""

        return self._scheduler.has_work()

    def step(self) -> None:
        """Run one schedule, model-execution, and state-update iteration."""

        scheduler_output = self._scheduler.schedule()
        model_output = self._execute_model(scheduler_output)
        self._update_request_state(scheduler_output, model_output)

    def _execute_model(self, scheduler_output: object | None) -> object | None:
        """Execute the model for the work selected by the scheduler."""

        pass

    def _update_request_state(
        self,
        scheduler_output: object | None,
        model_output: object | None,
    ) -> None:
        """Apply model results to scheduled requests."""

        pass
