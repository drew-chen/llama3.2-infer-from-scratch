"""Coordinate scheduling, model execution, and request-state updates."""

import torch

from paged_inference.engine.output import EngineOutput
from paged_inference.engine.request import EngineRequest, RequestStatus
from paged_inference.engine.scheduler import ScheduledWork, Scheduler
from paged_inference.model.runner import ModelRunner


class EngineCore:
    """Own the synchronous inference-engine step loop."""

    def __init__(
        self,
        scheduler: Scheduler | None = None,
        model_runner: ModelRunner | None = None,
        eos_token_ids: set[int] | None = None,
    ) -> None:
        self._scheduler = scheduler if scheduler is not None else Scheduler()
        self._model_runner = model_runner
        self._eos_token_ids = frozenset(eos_token_ids or ())

    def add_request(self, request: EngineRequest) -> None:
        """Submit a request to the scheduler."""

        self._scheduler.add_request(request)

    def has_work(self) -> bool:
        """Return whether the engine has requests to process."""

        return self._scheduler.has_work()

    def step(self) -> list[EngineOutput]:
        """Run one engine iteration and return one token event per request."""

        scheduler_output = self._scheduler.schedule()
        model_output = self._execute_model(scheduler_output)
        return self._update_request_state(scheduler_output, model_output)

    def _execute_model(self, scheduler_output: ScheduledWork) -> torch.Tensor:
        """Execute the model for the work selected by the scheduler."""

        if self._model_runner is None:
            raise RuntimeError("EngineCore requires a ModelRunner to execute work")
        return self._model_runner.run(scheduler_output)

    def _update_request_state(
        self,
        scheduler_output: ScheduledWork,
        model_output: torch.Tensor,
    ) -> list[EngineOutput]:
        """Apply model results and return their externally visible events."""

        requests = scheduler_output.requests
        if model_output.shape != (len(requests),):
            raise ValueError("model output must contain one token ID per request")

        outputs: list[EngineOutput] = []
        for request, output_token_id in zip(requests, model_output.tolist()):
            num_scheduled_tokens = request.num_scheduled_tokens
            request.num_computed_tokens += num_scheduled_tokens
            request.output_token_ids.append(output_token_id)

            finished = (
                len(request.output_token_ids) >= request.max_new_tokens
                or output_token_id in self._eos_token_ids
            )
            if finished:
                request.status = RequestStatus.FINISHED
                self._scheduler.finish_request(request)

            outputs.append(
                EngineOutput(
                    request_id=request.request_id,
                    token_id=output_token_id,
                    finished=finished,
                )
            )

        return outputs
