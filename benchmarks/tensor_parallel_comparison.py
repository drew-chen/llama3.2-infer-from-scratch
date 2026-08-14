"""Run and aggregate a balanced TP=1 versus TP=2 comparison."""

import json
import subprocess
import sys
from pathlib import Path

from benchmarks.benchmark_results import (
    aggregate_passes,
    concise_result,
    outputs_by_scenario,
    speedups,
)

REPOSITORY_PATH = Path(__file__).parents[1]


def _run_benchmark(
    model_path: str,
    tensor_parallel_size: int,
    pass_index: int,
    warmups: int,
    runs: int,
) -> dict[str, object]:
    output_path = Path(f"/tmp/pass-{pass_index}-tp-{tensor_parallel_size}.json")
    options = {
        "model-path": model_path,
        "tensor-parallel-size": tensor_parallel_size,
        "warmups": warmups,
        "runs": runs,
        "output": output_path,
    }
    subprocess.run(
        [
            sys.executable,
            "benchmarks/benchmark_tensor_parallel.py",
            *(f"--{name}={value}" for name, value in options.items()),
        ],
        cwd=REPOSITORY_PATH,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return json.loads(output_path.read_text(encoding="utf-8"))


def compare_tensor_parallel(
    model_path: str,
    warmups: int = 1,
    runs_per_pass: int = 3,
) -> dict[str, object]:
    """Benchmark TP=1 and TP=2 in balanced order and compare greedy output."""

    orders = ((1, 2), (2, 1))
    pass_results: dict[int, list[dict[str, object]]] = {1: [], 2: []}
    for pass_index, order in enumerate(orders):
        for tensor_parallel_size in order:
            pass_results[tensor_parallel_size].append(
                _run_benchmark(
                    model_path,
                    tensor_parallel_size,
                    pass_index,
                    warmups,
                    runs_per_pass,
                )
            )

    dense_result = aggregate_passes(pass_results[1])
    parallel_result = aggregate_passes(pass_results[2])
    if outputs_by_scenario(dense_result) != outputs_by_scenario(parallel_result):
        raise RuntimeError("TP=1 and TP=2 produced different greedy token IDs")

    return {
        "model_path": model_path,
        "outputs_match": True,
        "execution_order": [list(order) for order in orders],
        "tp1": concise_result(dense_result),
        "tp2": concise_result(parallel_result),
        "speedups": speedups(dense_result, parallel_result),
    }
