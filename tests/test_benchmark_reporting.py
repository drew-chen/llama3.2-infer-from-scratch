import pytest

from benchmarks.benchmark_reporting import (
    aggregate_passes,
    concise_result,
    outputs_by_scenario,
    speedups,
)


def make_pass(*, run_seconds: list[float], output_token: int = 7) -> dict:
    return {
        "engine": "example",
        "startup_seconds": 2.0,
        "runs": len(run_seconds),
        "results": [
            {
                "scenario": "batch",
                "concurrency": 2,
                "output_tokens_per_request": 4,
                "run_seconds": run_seconds,
                "output_token_ids": [[output_token], [output_token]],
            }
        ],
    }


def test_aggregate_passes__combines_both_order_positions() -> None:
    result = aggregate_passes(
        [
            make_pass(run_seconds=[2.0, 4.0]),
            make_pass(run_seconds=[1.0, 3.0]),
        ]
    )

    [scenario] = result["results"]
    assert result["runs"] == 4
    assert scenario["run_seconds"] == [2.0, 4.0, 1.0, 3.0]
    assert scenario["request_latency_ms"] == 2_500
    assert scenario["output_tokens_per_second"] == pytest.approx(3.2)


def test_outputs_by_scenario__keys_outputs_by_name() -> None:
    result = make_pass(run_seconds=[1.0], output_token=11)

    assert outputs_by_scenario(result) == {"batch": [[11], [11]]}


def test_concise_result__drops_raw_samples_and_outputs() -> None:
    result = aggregate_passes([make_pass(run_seconds=[1.0])])
    result["tensor_parallel_size"] = 1

    concise = concise_result(result)

    assert concise["results"] == [
        {
            "scenario": "batch",
            "request_latency_ms": 1_000,
            "output_tokens_per_second": 8.0,
        }
    ]


def test_aggregate_passes__rejects_different_scenario_order() -> None:
    first = make_pass(run_seconds=[1.0])
    second = make_pass(run_seconds=[1.0])
    second["results"][0]["scenario"] = "different"

    with pytest.raises(ValueError, match="same scenarios"):
        aggregate_passes([first, second])


def test_aggregate_passes__rejects_output_changes() -> None:
    with pytest.raises(ValueError, match="greedy output changed"):
        aggregate_passes(
            [
                make_pass(run_seconds=[1.0], output_token=1),
                make_pass(run_seconds=[1.0], output_token=2),
            ]
        )


def test_speedups__rejects_different_scenarios() -> None:
    baseline = aggregate_passes([make_pass(run_seconds=[2.0])])
    candidate = aggregate_passes([make_pass(run_seconds=[1.0])])
    candidate["results"][0]["scenario"] = "different"

    with pytest.raises(ValueError, match="same scenarios"):
        speedups(baseline, candidate)
