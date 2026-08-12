# Operations

## Setup

This project uses Python 3.14 and [uv](https://docs.astral.sh/uv/):

```bash
uv python install 3.14
uv sync
```

Accept the license on the
[Llama 3.2 3B Instruct model page](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct),
then authenticate and download the checkpoint:

```bash
uv run hf auth login
uv run python scripts/download_model.py --model-size 3B
```

## Run inference

```python
from paged_inference import LLM


def main() -> None:
    with LLM(
        "models/Llama-3.2-3B-Instruct",
        kv_cache_memory_bytes=64 * 1024**2,  # Per GPU.
        tensor_parallel_size=1,
    ) as llm:
        outputs = llm.generate(
            ["Paged attention is", "Continuous batching means"],
            max_new_tokens=32,
        )

    for output in outputs:
        print(output.text)


if __name__ == "__main__":
    main()
```

Set `tensor_parallel_size=2` (or larger) to use that many visible, contiguous
GPUs. `device="cuda:1"` makes GPU 1 the first rank and maps later ranks to GPUs
2, 3, and so on. The context manager releases the local model or shuts down
multi-GPU workers and their NCCL process groups; call `llm.shutdown()` when a
context manager is not convenient. The `__main__` guard is required for
tensor-parallel sizes above one because model workers use Python's `spawn`
start method.

The 1B checkpoint remains supported; download it with `--model-size 1B` and
pass `models/Llama-3.2-1B-Instruct` to `LLM` instead. The 3B checkpoint needs
more GPU memory for its weights; `kv_cache_memory_bytes` is a separate,
per-GPU budget used only for the KV cache.

## Check and test

```bash
uv run ruff check .
uv run ruff format --check src tests benchmarks
uv run pytest
```

## Benchmark

Benchmark the public `LLM.generate()` path and the PyTorch and Triton kernels:

```bash
uv run python benchmarks/benchmark_engine.py \
  --warmups 3 --runs 10 --min-run-time 0.2
```

Optionally compare against vLLM in an isolated environment:

```bash
uv run --no-project --with vllm==0.27.1 \
  python benchmarks/benchmark_vllm.py
```
