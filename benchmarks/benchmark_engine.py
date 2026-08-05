"""Run a small, reproducible benchmark of the educational inference engine."""

import argparse
import gc
import json
import math
import statistics
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.benchmark import Timer

from paged_inference.config import EngineConfig
from paged_inference.engine.core import EngineCore
from paged_inference.engine.kv_cache import KVCacheManager
from paged_inference.engine.request import EngineRequest
from paged_inference.engine.scheduler import ScheduledWork, Scheduler
from paged_inference.kernel.paged_attention import (
    AttentionBackend,
    AttentionMetadata,
    paged_attention,
    write_to_paged_cache,
)
from paged_inference.model.runner import ModelRunner


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    concurrency: int
    prompt_tokens: int
    output_tokens: int
    num_kv_blocks: int


class BenchmarkScheduler(Scheduler):
    """Record recompute preemptions without changing scheduling behavior."""

    def __init__(self, kv_cache_manager: KVCacheManager) -> None:
        super().__init__(kv_cache_manager)
        self.num_preemptions = 0
        self.num_recomputed_tokens = 0
        self._preempted_request_ids: set[uuid.UUID] = set()

    def schedule(self) -> ScheduledWork:
        previously_running = list(self._running_requests)
        previously_computed = {
            request.request_id: request.num_computed_tokens
            for request in previously_running
        }
        work = super().schedule()

        for request in previously_running:
            if (
                previously_computed.get(request.request_id, 0) > 0
                and request.num_computed_tokens == 0
            ):
                self.num_preemptions += 1
                self._preempted_request_ids.add(request.request_id)

        for request in work.requests:
            if request.request_id in self._preempted_request_ids:
                self.num_recomputed_tokens += request.num_scheduled_tokens
                self._preempted_request_ids.remove(request.request_id)

        return work


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def make_requests(scenario: Scenario, vocab_size: int) -> list[EngineRequest]:
    prompt = [
        token_id % vocab_size for token_id in range(1, scenario.prompt_tokens + 1)
    ]
    return [
        EngineRequest(
            request_id=uuid.uuid4(),
            prompt_token_ids=prompt.copy(),
            max_new_tokens=scenario.output_tokens,
        )
        for _ in range(scenario.concurrency)
    ]


def run_engine_once(
    scenario: Scenario,
    config: EngineConfig,
    model_runner: ModelRunner,
    device: torch.device,
) -> dict[str, float | int]:
    scheduler = BenchmarkScheduler(
        KVCacheManager(config, num_kv_blocks=scenario.num_kv_blocks)
    )
    engine = EngineCore(scheduler, model_runner)
    requests = make_requests(scenario, config.model_config.vocab_size)
    for request in requests:
        engine.add_request(request)

    synchronize(device)
    started_at = time.perf_counter()
    step_seconds: list[float] = []
    while engine.has_work():
        step_started_at = time.perf_counter()
        engine.step()
        synchronize(device)
        step_seconds.append(time.perf_counter() - step_started_at)
    elapsed_seconds = time.perf_counter() - started_at

    first_step_seconds = step_seconds[0]
    decode_seconds = max(0.0, elapsed_seconds - first_step_seconds)
    decode_intervals = max(1, scenario.output_tokens - 1)
    total_output_tokens = scenario.concurrency * scenario.output_tokens
    return {
        "ttft_ms": first_step_seconds * 1_000,
        "tpot_ms": decode_seconds * 1_000 / decode_intervals,
        "request_latency_ms": elapsed_seconds * 1_000,
        "output_tokens_per_second": total_output_tokens / elapsed_seconds,
        "engine_steps": len(step_seconds),
        "preemptions": scheduler.num_preemptions,
        "recomputed_tokens": scheduler.num_recomputed_tokens,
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


def benchmark_engine(
    config: EngineConfig,
    model_runner: ModelRunner,
    device: torch.device,
    warmups: int,
    runs: int,
) -> list[dict[str, object]]:
    scenarios = [
        Scenario("single_request", 1, 32, 8, 128),
        Scenario("continuous_batch_4", 4, 32, 8, 128),
        Scenario("cache_pressure_4", 4, 64, 8, 18),
    ]
    output: list[dict[str, object]] = []
    for scenario in scenarios:
        for _ in range(warmups):
            run_engine_once(scenario, config, model_runner, device)
        results = [
            run_engine_once(scenario, config, model_runner, device) for _ in range(runs)
        ]
        output.append(
            {
                "scenario": scenario.name,
                "concurrency": scenario.concurrency,
                "prompt_tokens_per_request": scenario.prompt_tokens,
                "output_tokens_per_request": scenario.output_tokens,
                "num_kv_blocks": scenario.num_kv_blocks,
                **median_results(results),
            }
        )
    return output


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
        key_cache = torch.empty(
            num_blocks,
            model_config.num_key_value_heads,
            config.kv_block_size_tokens,
            model_config.head_dim,
            dtype=config.cache_dtype,
            device=device,
        )
        value_cache = torch.empty_like(key_cache)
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
        key_cache = torch.randn(
            num_blocks,
            model_config.num_key_value_heads,
            config.kv_block_size_tokens,
            model_config.head_dim,
            dtype=config.cache_dtype,
            device=device,
        )
        value_cache = torch.randn_like(key_cache)
        metadata = AttentionMetadata(
            query_start_locations=torch.arange(
                0,
                concurrency + 1,
                device=device,
            ),
            sequence_lengths=torch.full((concurrency,), sequence_length, device=device),
            block_tables=torch.arange(num_blocks, device=device).view(
                concurrency, blocks_per_request
            ),
            slot_mapping=torch.empty(0, dtype=torch.long, device=device),
        )
        positions = torch.full(
            (concurrency,), sequence_length - 1, dtype=torch.long, device=device
        )
        for backend in ("pytorch", "triton"):
            measurement = Timer(
                stmt="paged_attention(queries, positions, key_cache, value_cache, "
                "metadata, backend=backend)",
                globals={
                    "paged_attention": paged_attention,
                    "queries": queries,
                    "positions": positions,
                    "key_cache": key_cache,
                    "value_cache": value_cache,
                    "metadata": metadata,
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


def benchmark_engine_backend(
    backend: AttentionBackend,
    args: argparse.Namespace,
    config: EngineConfig,
    device: torch.device,
) -> list[dict[str, object]]:
    """Load one runner and benchmark an explicitly selected attention backend."""

    model_runner = ModelRunner(
        config,
        num_kv_blocks=128,
        device=device,
        model_path=args.model_path,
        attention_backend=backend,
    )
    results = benchmark_engine(
        config,
        model_runner,
        device,
        warmups=args.warmups,
        runs=args.runs,
    )
    del model_runner
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/Llama-3.2-1B-Instruct"),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--min-run-time", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    config = EngineConfig.from_hugging_face(args.model_path)

    results = {
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else str(device),
        "model_path": str(args.model_path),
        "engine": {
            backend: benchmark_engine_backend(backend, args, config, device)
            for backend in ("pytorch", "triton")
        },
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
