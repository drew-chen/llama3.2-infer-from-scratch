"""Run a small, reproducible benchmark of the educational inference engine."""

import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path

import torch
from benchmark_workloads import END_TO_END_SCENARIOS, EndToEndScenario
from torch.utils.benchmark import Timer
from transformers import AutoTokenizer

import paged_inference.llm as llm_module
from paged_inference import LLM
from paged_inference.config import EngineConfig
from paged_inference.executor import MultiProcExecutor
from paged_inference.kernel.paged_attention import (
    paged_attention,
    write_to_paged_cache,
)

GENERATE_MODES = ("world_size_one_worker", "direct")
GENERATE_MODE_ORDERS = (GENERATE_MODES, tuple(reversed(GENERATE_MODES)))


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_generate_once(
    scenario: EndToEndScenario,
    llm: LLM,
    device: torch.device,
) -> dict[str, float | int]:
    """Time one complete public ``LLM.generate`` call."""

    prompts = [scenario.prompt] * scenario.concurrency
    synchronize(device)
    started_at = time.perf_counter()
    outputs = llm.generate(
        prompts,
        max_new_tokens=scenario.output_tokens,
    )
    synchronize(device)
    elapsed_seconds = time.perf_counter() - started_at

    if any(len(output.token_ids) != scenario.output_tokens for output in outputs):
        raise RuntimeError("generation stopped before the requested output length")
    total_output_tokens = scenario.concurrency * scenario.output_tokens
    return {
        "request_latency_ms": elapsed_seconds * 1_000,
        "output_tokens_per_second": total_output_tokens / elapsed_seconds,
    }


def median_results(results: list[dict[str, float | int]]) -> dict[str, float | int]:
    medians: dict[str, float | int] = {}
    for key in results[0]:
        values = [result[key] for result in results]
        median = statistics.median(values)
        medians[key] = (
            int(median) if all(isinstance(value, int) for value in values) else median
        )
    return medians


def _load_llm(
    mode: str,
    model_path: Path,
    config: EngineConfig,
    device: torch.device,
    num_kv_blocks: int,
) -> LLM:
    """Load the current direct path or the former world-size-one worker path."""

    original_local_executor = llm_module.LocalExecutor
    if mode == "world_size_one_worker":
        llm_module.LocalExecutor = MultiProcExecutor
    try:
        return LLM(
            model_path,
            kv_cache_memory_bytes=num_kv_blocks * config.kv_block_size_bytes,
            device=device,
        )
    finally:
        llm_module.LocalExecutor = original_local_executor


def benchmark_generate_pass(
    mode: str,
    args: argparse.Namespace,
    config: EngineConfig,
    device: torch.device,
    runs: int,
) -> dict[str, list[dict[str, float | int]]]:
    """Collect one contiguous block of samples for a generate mode."""

    measurements: dict[str, list[dict[str, float | int]]] = {}
    for num_kv_blocks in dict.fromkeys(
        scenario.num_kv_blocks for scenario in END_TO_END_SCENARIOS
    ):
        llm = _load_llm(
            mode,
            args.model_path,
            config,
            device,
            num_kv_blocks,
        )
        scenarios = [
            scenario
            for scenario in END_TO_END_SCENARIOS
            if scenario.num_kv_blocks == num_kv_blocks
        ]
        for scenario in scenarios:
            for _ in range(args.warmups):
                run_generate_once(scenario, llm, device)
            measurements[scenario.name] = [
                run_generate_once(scenario, llm, device) for _ in range(runs)
            ]
        llm.shutdown()
        del llm
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return measurements


def benchmark_generate_modes(
    args: argparse.Namespace,
    config: EngineConfig,
    device: torch.device,
) -> dict[str, list[dict[str, object]]]:
    """Measure both modes in balanced A-B then B-A order."""

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    samples = {
        mode: {scenario.name: [] for scenario in END_TO_END_SCENARIOS}
        for mode in GENERATE_MODES
    }
    runs_per_pass = args.runs // len(GENERATE_MODE_ORDERS)
    for mode_order in GENERATE_MODE_ORDERS:
        for mode in mode_order:
            pass_samples = benchmark_generate_pass(
                mode,
                args,
                config,
                device,
                runs_per_pass,
            )
            for scenario_name, measurements in pass_samples.items():
                samples[mode][scenario_name].extend(measurements)

    return {
        mode: [
            {
                "scenario": scenario.name,
                "concurrency": scenario.concurrency,
                "prompt_tokens_per_request": len(tokenizer.encode(scenario.prompt)),
                "output_tokens_per_request": scenario.output_tokens,
                "num_kv_blocks": scenario.num_kv_blocks,
                **median_results(samples[mode][scenario.name]),
            }
            for scenario in END_TO_END_SCENARIOS
        ]
        for mode in GENERATE_MODES
    }


def benchmark_cache_writes(
    config: EngineConfig,
    device: torch.device,
    min_run_time: float,
) -> list[dict[str, float | int]]:
    model_config = config.model_config
    num_blocks = 128
    output: list[dict[str, float | int]] = []
    for num_tokens in (1, 64, 256):
        keys = torch.randn(
            num_tokens,
            model_config.num_key_value_heads,
            model_config.head_dim,
            dtype=config.cache_dtype,
            device=device,
        )
        values = torch.randn_like(keys)
        kv_cache = torch.empty(
            num_blocks,
            2,
            model_config.num_key_value_heads,
            config.kv_block_size_tokens,
            model_config.head_dim,
            dtype=config.cache_dtype,
            device=device,
        )
        key_cache = kv_cache[:, 0]
        value_cache = kv_cache[:, 1]
        slot_mapping = torch.arange(num_tokens, device=device)
        measurement = Timer(
            stmt="write_to_paged_cache(keys, values, key_cache, value_cache, slot_mapping)",
            globals={
                "write_to_paged_cache": write_to_paged_cache,
                "keys": keys,
                "values": values,
                "key_cache": key_cache,
                "value_cache": value_cache,
                "slot_mapping": slot_mapping,
            },
        ).blocked_autorange(min_run_time=min_run_time)
        output.append(
            {
                "num_tokens": num_tokens,
                "median_us": measurement.median * 1_000_000,
            }
        )
    return output


def benchmark_paged_attention(
    config: EngineConfig,
    device: torch.device,
    min_run_time: float,
) -> list[dict[str, float | int]]:
    model_config = config.model_config
    output: list[dict[str, float | int]] = []
    workloads = ((1, 128), (1, 512), (4, 128), (4, 512), (16, 2048))
    for concurrency, sequence_length in workloads:
        blocks_per_request = math.ceil(sequence_length / config.kv_block_size_tokens)
        num_blocks = concurrency * blocks_per_request
        queries = torch.randn(
            concurrency,
            model_config.num_attention_heads,
            model_config.head_dim,
            dtype=config.cache_dtype,
            device=device,
        )
        kv_cache = torch.randn(
            num_blocks,
            2,
            model_config.num_key_value_heads,
            config.kv_block_size_tokens,
            model_config.head_dim,
            dtype=config.cache_dtype,
            device=device,
        )
        key_cache = kv_cache[:, 0]
        value_cache = kv_cache[:, 1]
        sequence_lengths = torch.full((concurrency,), sequence_length, device=device)
        block_tables = torch.arange(num_blocks, device=device).view(
            concurrency, blocks_per_request
        )
        for backend in ("pytorch", "triton"):
            measurement = Timer(
                stmt="paged_attention(queries, key_cache, value_cache, "
                "sequence_lengths, block_tables, backend=backend)",
                globals={
                    "paged_attention": paged_attention,
                    "queries": queries,
                    "key_cache": key_cache,
                    "value_cache": value_cache,
                    "sequence_lengths": sequence_lengths,
                    "block_tables": block_tables,
                    "backend": backend,
                },
            ).blocked_autorange(min_run_time=min_run_time)
            output.append(
                {
                    "backend": backend,
                    "mode": "decode",
                    "concurrency": concurrency,
                    "sequence_length": sequence_length,
                    "median_ms": measurement.median * 1_000,
                }
            )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/Llama-3.2-3B-Instruct"),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--min-run-time", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.runs <= 0 or args.runs % len(GENERATE_MODE_ORDERS) != 0:
        raise ValueError("runs must be a positive even number for balanced A/B order")
    device = torch.device(args.device)
    config = EngineConfig.from_hugging_face(args.model_path)

    results = {
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else str(device),
        "model_path": str(args.model_path),
        "generate_order": [list(order) for order in GENERATE_MODE_ORDERS],
        "generate": benchmark_generate_modes(args, config, device),
        "cache_write": benchmark_cache_writes(
            config,
            device,
            min_run_time=args.min_run_time,
        ),
        "paged_attention": benchmark_paged_attention(
            config,
            device,
            min_run_time=args.min_run_time,
        ),
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
