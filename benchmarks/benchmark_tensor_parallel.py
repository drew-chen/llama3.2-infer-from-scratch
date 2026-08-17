"""Benchmark the public LLM API through the multiprocessing TP executor."""

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path
from typing import cast

from benchmark_reporting import (
    BenchmarkResult,
    BenchmarkScenario,
    GpuInfo,
    TensorParallelSize,
)
from benchmark_scenarios import COMPARABLE_END_TO_END_SCENARIOS, EndToEndScenario

from paged_inference import LLM


def gpu_inventory() -> list[GpuInfo]:
    """Return visible GPU names and memory without creating parent CUDA contexts."""

    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    inventory: list[GpuInfo] = []
    for line in completed.stdout.splitlines():
        index, name, memory_total, memory_used = (
            value.strip() for value in line.split(",", maxsplit=3)
        )
        inventory.append(
            {
                "index": int(index),
                "name": name,
                "memory_total_mib": int(memory_total),
                "memory_used_mib": int(memory_used),
            }
        )
    return inventory


def run_once(
    llm: LLM,
    scenario: EndToEndScenario,
) -> tuple[float, float, list[list[int]]]:
    """Return latency, throughput, and greedy outputs for one workload."""

    prompts = [scenario.prompt] * scenario.concurrency
    started = time.perf_counter()
    outputs = llm.generate(prompts, max_new_tokens=scenario.output_tokens)
    elapsed_seconds = time.perf_counter() - started
    output_token_ids = [output.token_ids for output in outputs]
    generated_tokens = sum(len(token_ids) for token_ids in output_token_ids)
    if generated_tokens != scenario.concurrency * scenario.output_tokens:
        raise RuntimeError("generation stopped before the requested output length")
    return elapsed_seconds, generated_tokens / elapsed_seconds, output_token_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument(
        "--tensor-parallel-size", type=int, choices=(1, 2), required=True
    )
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--kv-cache-memory-mib", type=int, default=512)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.warmups < 0:
        raise ValueError("warmups must be non-negative")
    if args.runs <= 0:
        raise ValueError("runs must be positive")

    startup_started = time.perf_counter()
    with LLM(
        args.model_path,
        kv_cache_memory_bytes=args.kv_cache_memory_mib * 1024**2,
        tensor_parallel_size=args.tensor_parallel_size,
    ) as llm:
        startup_seconds = time.perf_counter() - startup_started
        initialized_gpus = gpu_inventory()[: args.tensor_parallel_size]
        results: list[BenchmarkScenario] = []
        for scenario in COMPARABLE_END_TO_END_SCENARIOS:
            for _ in range(args.warmups):
                run_once(llm, scenario)

            measurements = [run_once(llm, scenario) for _ in range(args.runs)]
            latencies, throughputs, output_runs = zip(*measurements, strict=True)
            if any(output != output_runs[0] for output in output_runs[1:]):
                raise RuntimeError(
                    f"greedy output changed between runs for {scenario.name}"
                )
            results.append(
                {
                    "scenario": scenario.name,
                    "concurrency": scenario.concurrency,
                    "prompt": scenario.prompt,
                    "output_tokens_per_request": scenario.output_tokens,
                    "request_latency_ms": statistics.median(latencies) * 1_000,
                    "output_tokens_per_second": statistics.median(throughputs),
                    "run_seconds": list(latencies),
                    "output_token_ids": output_runs[0],
                }
            )

    result: BenchmarkResult = {
        "engine": "paged_inference",
        "model_path": str(args.model_path),
        "tensor_parallel_size": cast(TensorParallelSize, args.tensor_parallel_size),
        "kv_cache_memory_mib_per_gpu": args.kv_cache_memory_mib,
        "startup_seconds": startup_seconds,
        "warmups": args.warmups,
        "runs": args.runs,
        "initialized_gpus": initialized_gpus,
        "results": results,
    }
    serialized = json.dumps(result, indent=2)
    if args.output is not None:
        args.output.write_text(f"{serialized}\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
