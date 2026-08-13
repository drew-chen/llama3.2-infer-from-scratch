"""Aggregate balanced benchmark passes into concise comparison results."""

import statistics


def aggregate_passes(pass_results: list[dict[str, object]]) -> dict[str, object]:
    """Combine samples after validating equivalent AB/BA passes."""

    if not pass_results:
        raise ValueError("pass_results must not be empty")

    first = pass_results[0]
    scenario_names = [result["scenario"] for result in first["results"]]
    if any(
        [result["scenario"] for result in benchmark["results"]] != scenario_names
        for benchmark in pass_results[1:]
    ):
        raise ValueError("benchmark passes must contain the same scenarios in order")

    aggregated_scenarios = []
    for scenario_index, scenario_name in enumerate(scenario_names):
        scenario_passes = [
            benchmark["results"][scenario_index] for benchmark in pass_results
        ]
        expected_output = scenario_passes[0]["output_token_ids"]
        if any(
            scenario["output_token_ids"] != expected_output
            for scenario in scenario_passes[1:]
        ):
            raise ValueError(
                f"greedy output changed between passes for {scenario_name}"
            )

        run_seconds = [
            seconds
            for scenario in scenario_passes
            for seconds in scenario["run_seconds"]
        ]
        median_seconds = statistics.median(run_seconds)
        scenario = scenario_passes[0].copy()
        scenario.update(
            {
                "request_latency_ms": median_seconds * 1_000,
                "output_tokens_per_second": (
                    scenario["concurrency"]
                    * scenario["output_tokens_per_request"]
                    / median_seconds
                ),
                "run_seconds": run_seconds,
            }
        )
        aggregated_scenarios.append(scenario)

    aggregated = first.copy()
    aggregated.update(
        {
            "startup_seconds": statistics.median(
                benchmark["startup_seconds"] for benchmark in pass_results
            ),
            "startup_seconds_by_pass": [
                benchmark["startup_seconds"] for benchmark in pass_results
            ],
            "runs": sum(benchmark["runs"] for benchmark in pass_results),
            "results": aggregated_scenarios,
        }
    )
    return aggregated


def outputs_by_scenario(result: dict[str, object]) -> dict[str, object]:
    """Return greedy output token IDs keyed by workload name."""

    return {
        scenario["scenario"]: scenario["output_token_ids"]
        for scenario in result["results"]
    }


def concise_result(result: dict[str, object]) -> dict[str, object]:
    """Keep only the fields useful in terminal output and README tables."""

    return {
        "engine": result["engine"],
        "tensor_parallel_size": result["tensor_parallel_size"],
        "startup_seconds": result["startup_seconds"],
        "runs": result["runs"],
        "results": [
            {
                "scenario": scenario["scenario"],
                "request_latency_ms": scenario["request_latency_ms"],
                "output_tokens_per_second": scenario["output_tokens_per_second"],
            }
            for scenario in result["results"]
        ],
    }


def speedups(
    baseline: dict[str, object],
    candidate: dict[str, object],
) -> list[dict[str, float | str]]:
    """Return candidate speedups over a baseline for matching scenarios."""

    baseline_names = [result["scenario"] for result in baseline["results"]]
    candidate_by_name = {result["scenario"]: result for result in candidate["results"]}
    if set(baseline_names) != set(candidate_by_name):
        raise ValueError("benchmarks must contain the same scenarios")

    return [
        {
            "scenario": baseline_result["scenario"],
            "latency_speedup": (
                baseline_result["request_latency_ms"]
                / candidate_by_name[baseline_result["scenario"]]["request_latency_ms"]
            ),
            "throughput_speedup": (
                candidate_by_name[baseline_result["scenario"]][
                    "output_tokens_per_second"
                ]
                / baseline_result["output_tokens_per_second"]
            ),
        }
        for baseline_result in baseline["results"]
    ]
