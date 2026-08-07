"""Benchmark vLLM with the workloads used by ``benchmark_engine.py``.

This script intentionally lives outside the project's dependencies. Run it in
a separate environment containing vLLM so that vLLM can select its supported
PyTorch, Triton, and CUDA packages.

Compare only whole-batch latency and token throughput. The synchronous vLLM API
does not expose time to first token, and its timed ``generate`` call includes
token-prompt ingestion while the educational engine's timer starts after request
submission. That small difference biases short workloads slightly against vLLM.
"""

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class Scenario:
    """Describe one fixed-size offline batch."""

    name: str
    concurrency: int
    prompt_tokens: int
    output_tokens: int


SCENARIOS = (
    Scenario("single_request", 1, 32, 8),
    Scenario("continuous_batch_4", 4, 32, 8),
)


def make_token_prompts(
    scenario: Scenario,
    vocab_size: int,
) -> list[dict[str, list[int]]]:
    """Create the same synthetic token IDs as ``benchmark_engine.py``."""

    prompt_token_ids = [
        token_id % vocab_size for token_id in range(1, scenario.prompt_tokens + 1)
    ]
    return [
        {"prompt_token_ids": prompt_token_ids.copy()}
        for _ in range(scenario.concurrency)
    ]


def synchronize_cuda() -> None:
    """Wait for queued GPU work before reading the wall clock."""

    import torch

    torch.cuda.synchronize()


def run_once(
    llm: Any,
    sampling_params_type: Any,
    scenario: Scenario,
    vocab_size: int,
) -> dict[str, float | int]:
    """Run one batch and return metrics shared with the educational engine."""

    prompts = make_token_prompts(scenario, vocab_size)
    sampling_params = sampling_params_type(
        temperature=0.0,
        max_tokens=scenario.output_tokens,
        ignore_eos=True,
        detokenize=False,
    )

    synchronize_cuda()
    started_at = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
    synchronize_cuda()
    elapsed_seconds = time.perf_counter() - started_at

    output_tokens = sum(len(output.outputs[0].token_ids) for output in outputs)
    expected_output_tokens = scenario.concurrency * scenario.output_tokens
    if output_tokens != expected_output_tokens:
        raise RuntimeError(
            f"expected {expected_output_tokens} output tokens, got {output_tokens}"
        )

    return {
        "request_latency_ms": elapsed_seconds * 1_000,
        "output_tokens_per_second": output_tokens / elapsed_seconds,
        "total_tokens_per_second": (
            scenario.concurrency * scenario.prompt_tokens + output_tokens
        )
        / elapsed_seconds,
        "output_tokens": output_tokens,
    }


def median_results(
    results: list[dict[str, float | int]],
) -> dict[str, float | int]:
    """Reduce repeated measurements to one result per scenario."""

    medians: dict[str, float | int] = {}
    for key in results[0]:
        values = [result[key] for result in results]
        median = statistics.median(values)
        medians[key] = (
            int(median) if all(isinstance(value, int) for value in values) else median
        )
    return medians


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/Llama-3.2-1B-Instruct"),
    )
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument(
        "--kv-cache-bytes",
        type=int,
        default=128 * 512 * 1024,
        help="Match the educational benchmark's 128 512-KiB KV blocks.",
    )
    parser.add_argument(
        "--cuda-graphs",
        action="store_true",
        help="Enable vLLM's CUDA graphs; eager mode is a closer framework comparison.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        import torch
        import vllm
        from transformers import AutoConfig
        from vllm import LLM, SamplingParams
    except ImportError as error:
        raise SystemExit(
            "vLLM is not installed. Run this script in the separate environment "
            "described in its module docstring."
        ) from error

    model_config = AutoConfig.from_pretrained(args.model_path)
    max_model_len = max(
        scenario.prompt_tokens + scenario.output_tokens for scenario in SCENARIOS
    )
    llm = LLM(
        model=str(args.model_path),
        dtype="bfloat16",
        enforce_eager=not args.cuda_graphs,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=args.kv_cache_bytes,
        max_model_len=max_model_len,
        max_num_seqs=max(scenario.concurrency for scenario in SCENARIOS),
        seed=0,
    )

    benchmark_results: list[dict[str, object]] = []
    for scenario in SCENARIOS:
        for _ in range(args.warmups):
            run_once(llm, SamplingParams, scenario, model_config.vocab_size)
        runs = [
            run_once(llm, SamplingParams, scenario, model_config.vocab_size)
            for _ in range(args.runs)
        ]
        benchmark_results.append({**asdict(scenario), **median_results(runs)})

    print(
        json.dumps(
            {
                "engine": "vllm",
                "vllm_version": vllm.__version__,
                "torch_version": torch.__version__,
                "device": torch.cuda.get_device_name(),
                "model_path": str(args.model_path),
                "dtype": "bfloat16",
                "greedy": True,
                "ignore_eos": True,
                "detokenize": False,
                "prefix_caching": False,
                "cuda_graphs": args.cuda_graphs,
                "kv_cache_bytes": args.kv_cache_bytes,
                "warmups": args.warmups,
                "runs": args.runs,
                "results": benchmark_results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
