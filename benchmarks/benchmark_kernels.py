"""Compare the PyTorch and Triton paged-attention kernels."""

import argparse
import json
import math
from pathlib import Path
from typing import Literal, TypedDict

import torch
from torch.utils.benchmark import Timer

from paged_inference.config import EngineConfig
from paged_inference.kernel.paged_attention import paged_attention


class PagedAttentionMeasurement(TypedDict):
    backend: Literal["pytorch", "triton"]
    mode: Literal["decode"]
    concurrency: int
    sequence_length: int
    median_ms: float


def benchmark_paged_attention(
    config: EngineConfig,
    device: torch.device,
    min_run_time: float,
) -> list[PagedAttentionMeasurement]:
    model_config = config.model_config
    measurements: list[PagedAttentionMeasurement] = []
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
            measurements.append(
                {
                    "backend": backend,
                    "mode": "decode",
                    "concurrency": concurrency,
                    "sequence_length": sequence_length,
                    "median_ms": measurement.median * 1_000,
                }
            )
    return measurements


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/Llama-3.2-3B-Instruct"),
    )
    parser.add_argument("--device", default="cuda")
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
        "paged_attention": benchmark_paged_attention(
            config,
            device,
            min_run_time=args.min_run_time,
        ),
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
