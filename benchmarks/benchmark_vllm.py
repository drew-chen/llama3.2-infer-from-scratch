"""Run the routing benchmark workloads from ``benchmark_engine.py`` in vLLM.

Run this script in a separate environment containing vLLM. It reports only the
whole-batch metrics that can be compared directly with the educational engine.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

KV_CACHE_BYTES = 128 * 512 * 1024
SCENARIOS = (
    ("single_request", 1, 32, 8),
    ("batch_4", 4, 32, 8),
    ("batch_4_long", 4, 128, 32),
)


def run_once(
    llm,
    sampling_params,
    batch_size: int,
    prompt_tokens: int,
    output_tokens: int,
) -> tuple[float, float]:
    """Return whole-batch latency in milliseconds and output-token throughput."""

    import torch

    prompts = [
        {"prompt_token_ids": list(range(1, prompt_tokens + 1))}
        for _ in range(batch_size)
    ]

    torch.cuda.synchronize()
    started_at = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
    torch.cuda.synchronize()
    elapsed_seconds = time.perf_counter() - started_at

    generated_tokens = sum(len(output.outputs[0].token_ids) for output in outputs)
    expected_tokens = batch_size * output_tokens
    if generated_tokens != expected_tokens:
        raise RuntimeError(f"expected {expected_tokens} tokens, got {generated_tokens}")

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
        from vllm import LLM, SamplingParams
    except ImportError as error:
        raise SystemExit(
            "vLLM is not installed; run this script in a separate vLLM environment."
        ) from error

    llm = LLM(
        model=str(args.model_path),
        dtype="bfloat16",
        enforce_eager=True,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=KV_CACHE_BYTES,
        max_model_len=max(prompt + output for _, _, prompt, output in SCENARIOS),
        max_num_seqs=max(batch_size for _, batch_size, _, _ in SCENARIOS),
        seed=0,
    )

    results = []
    for name, batch_size, prompt_tokens, output_tokens in SCENARIOS:
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=output_tokens,
            ignore_eos=True,
            detokenize=False,
        )
        for _ in range(args.warmups):
            run_once(llm, sampling_params, batch_size, prompt_tokens, output_tokens)
        measurements = [
            run_once(llm, sampling_params, batch_size, prompt_tokens, output_tokens)
            for _ in range(args.runs)
        ]
        latencies, throughputs = zip(*measurements, strict=True)
        results.append(
            {
                "scenario": name,
                "concurrency": batch_size,
                "prompt_tokens_per_request": prompt_tokens,
                "output_tokens_per_request": output_tokens,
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
