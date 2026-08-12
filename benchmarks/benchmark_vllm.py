"""Run the routing benchmark workloads from ``benchmark_engine.py`` in vLLM.

Run this script in a separate environment containing vLLM. It reports only the
whole-batch metrics that can be compared directly with the educational engine.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from benchmark_workloads import END_TO_END_SCENARIOS, EndToEndScenario


def run_once(
    llm,
    sampling_params,
    scenario: EndToEndScenario,
) -> tuple[float, float]:
    """Return whole-batch latency in milliseconds and output-token throughput."""

    import torch

    prompts = [scenario.prompt] * scenario.concurrency

    torch.cuda.synchronize()
    started_at = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
    torch.cuda.synchronize()
    elapsed_seconds = time.perf_counter() - started_at

    generated_tokens = sum(len(output.outputs[0].token_ids) for output in outputs)

    return elapsed_seconds * 1_000, generated_tokens / elapsed_seconds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/Llama-3.2-3B-Instruct"),
    )
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--runs", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        import torch
        import vllm
        from transformers import AutoConfig, AutoTokenizer
        from vllm import LLM, SamplingParams
    except ImportError as error:
        raise SystemExit(
            "vLLM is not installed; run this script in a separate vLLM environment."
        ) from error

    model_config = AutoConfig.from_pretrained(args.model_path)
    kv_cache_bytes = (
        128
        * 16
        * 2
        * model_config.num_hidden_layers
        * model_config.num_key_value_heads
        * model_config.head_dim
        * 2  # BF16 bytes.
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    max_model_len = max(
        len(tokenizer.encode(scenario.prompt)) + scenario.output_tokens
        for scenario in END_TO_END_SCENARIOS[:-1]
    )
    llm = LLM(
        model=str(args.model_path),
        dtype="bfloat16",
        enforce_eager=True,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=kv_cache_bytes,
        max_model_len=max_model_len,
        max_num_seqs=max(
            scenario.concurrency for scenario in END_TO_END_SCENARIOS[:-1]
        ),
        seed=0,
    )

    results = []
    for scenario in END_TO_END_SCENARIOS[:-1]:
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=scenario.output_tokens,
        )
        for _ in range(args.warmups):
            run_once(llm, sampling_params, scenario)
        measurements = [
            run_once(llm, sampling_params, scenario) for _ in range(args.runs)
        ]
        latencies, throughputs = zip(*measurements, strict=True)
        results.append(
            {
                "scenario": scenario.name,
                "concurrency": scenario.concurrency,
                "prompt_tokens_per_request": len(tokenizer.encode(scenario.prompt)),
                "output_tokens_per_request": scenario.output_tokens,
                "request_latency_ms": statistics.median(latencies),
                "output_tokens_per_second": statistics.median(throughputs),
            }
        )

    print(
        json.dumps(
            {
                "engine": "vllm",
                "vllm_version": vllm.__version__,
                "torch_version": torch.__version__,
                "device": torch.cuda.get_device_name(),
                "model_path": str(args.model_path),
                "warmups": args.warmups,
                "runs": args.runs,
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
