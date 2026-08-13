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

## Test tensor parallelism on Modal

The checked-in Modal app provides two single-node, two-GPU validation paths. It
constructs a cached Python 3.14 image from this project's `uv.lock`; no
Dockerfile or container registry is required.

Install and authenticate the Modal CLI, then run the fast integration test:

```bash
uv tool install modal
modal setup
modal run modal_tp.py --mode correctness
```

This requests two co-located L4 GPUs and runs the tiny dense-versus-TP=2 test in
`tests/test_executor.py`. Pass `--full-suite` to run every test on the same
machine.

For a real-checkpoint comparison, export a Hugging Face token that has access to
the gated Meta model. The app passes it to the download function as a Modal
Secret; it is not added to the image or repository:

```bash
export HF_TOKEN=hf_your_read_token
modal run modal_tp.py --mode model
```

The model command downloads Llama 3.2 3B Instruct once to the
`distributed-paged-inference-models` Modal Volume. It runs TP=1 and TP=2 in
balanced A-B then B-A order, requires identical greedy token IDs, and prints
concise JSON containing startup time, median whole-batch latency, and
output-token throughput. Raw samples and token IDs are used for validation but
are not retained as a result artifact. Customize the workload with `--warmups`
and `--runs-per-pass`.

Compare this engine with vLLM at TP=1 and TP=2 on the same two-GPU container:

```bash
HF_TOKEN="$(uv run hf auth token)" modal run modal_vllm.py
```

The comparison keeps the project and vLLM in isolated Python environments. It
balances both engine order and TP-size order, using `--runs-per-pass` samples
for each position. Both engines use the same checkpoint, prompts, output
lengths, BF16 dtype, and per-GPU KV-cache byte budget. This single command is
the source for both the TP=1 versus TP=2 and vLLM comparison tables; there is no
need to also run `modal_tp.py --mode model` when publishing benchmark results.
The wrapper disables vLLM's optional FlashInfer sampler so its native greedy
sampler runs without requiring an NVIDIA compiler in the slim runtime image.

The same benchmark can be run on any local multi-GPU host:

```bash
uv run python benchmarks/benchmark_tensor_parallel.py \
  --model-path models/Llama-3.2-3B-Instruct \
  --tensor-parallel-size 2
```
