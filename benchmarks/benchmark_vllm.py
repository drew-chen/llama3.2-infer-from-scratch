"""Run the shared end-to-end benchmark scenarios in vLLM.

Run this script in a separate environment containing vLLM. It reports only the
whole-batch metrics that can be compared directly with the educational engine.
"""

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import cast

import torch
import vllm
from benchmark_reporting import BenchmarkResult, BenchmarkScenario, TensorParallelSize
from benchmark_scenarios import COMPARABLE_END_TO_END_SCENARIOS, EndToEndScenario
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def run_once(
    llm,
    sampling_params,
    scenario: EndToEndScenario,
) -> tuple[float, float, list[list[int]]]:
    """Return latency, throughput, and greedy outputs for one workload."""

    prompts = [scenario.prompt] * scenario.concurrency

    torch.cuda.synchronize()
    started_at = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
    torch.cuda.synchronize()
    elapsed_seconds = time.perf_counter() - started_at

    generated_tokens = sum(len(output.outputs[0].token_ids) for output in outputs)
    output_token_ids = [output.outputs[0].token_ids for output in outputs]
    if generated_tokens != scenario.concurrency * scenario.output_tokens:
        raise RuntimeError("generation stopped before the requested output length")
    return elapsed_seconds, generated_tokens / elapsed_seconds, output_token_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/Llama-3.2-3B-Instruct"),
    )
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--tensor-parallel-size", type=int, choices=(1, 2), default=1)
    parser.add_argument("--kv-cache-memory-mib", type=int, default=512)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.warmups < 0:
        raise ValueError("warmups must be non-negative")
    if args.runs <= 0:
        raise ValueError("runs must be positive")

    kv_cache_bytes = args.kv_cache_memory_mib * 1024**2
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    max_model_len = max(
        len(tokenizer.encode(scenario.prompt)) + scenario.output_tokens
        for scenario in COMPARABLE_END_TO_END_SCENARIOS
    )
    startup_started = time.perf_counter()
    llm = LLM(
        model=str(args.model_path),
        dtype="bfloat16",
        enforce_eager=True,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=kv_cache_bytes,
        max_model_len=max_model_len,
        max_num_seqs=max(
            scenario.concurrency for scenario in COMPARABLE_END_TO_END_SCENARIOS
        ),
        seed=0,
        tensor_parallel_size=args.tensor_parallel_size,
    )
    startup_seconds = time.perf_counter() - startup_started

    results: list[BenchmarkScenario] = []
    for scenario in COMPARABLE_END_TO_END_SCENARIOS:
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=scenario.output_tokens,
            ignore_eos=True,
        )
        for _ in range(args.warmups):
            run_once(llm, sampling_params, scenario)
        measurements = [
            run_once(llm, sampling_params, scenario) for _ in range(args.runs)
        ]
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
                "prompt_tokens_per_request": len(tokenizer.encode(scenario.prompt)),
                "output_tokens_per_request": scenario.output_tokens,
                "request_latency_ms": statistics.median(latencies) * 1_000,
                "output_tokens_per_second": statistics.median(throughputs),
                "run_seconds": list(latencies),
                "output_token_ids": output_runs[0],
            }
        )

    result: BenchmarkResult = {
        "engine": "vllm",
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "model_path": str(args.model_path),
        "tensor_parallel_size": cast(TensorParallelSize, args.tensor_parallel_size),
        "kv_cache_memory_mib_per_gpu": args.kv_cache_memory_mib,
        "startup_seconds": startup_seconds,
        "warmups": args.warmups,
        "runs": args.runs,
        "results": results,
    }
    serialized = json.dumps(result, indent=2)
    if args.output is not None:
        args.output.write_text(f"{serialized}\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
