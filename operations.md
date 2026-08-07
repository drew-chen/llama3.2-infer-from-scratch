# Operations

## Setup

This project uses Python 3.14 and [uv](https://docs.astral.sh/uv/):

```bash
uv python install 3.14
uv sync
```

Accept the license on the
[Llama 3.2 model page](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct),
then authenticate and download the checkpoint:

```bash
uv run hf auth login
uv run python scripts/download_model.py
```

## Run inference

```python
from paged_inference import LLM

llm = LLM(
    "models/Llama-3.2-1B-Instruct",
    kv_cache_memory_bytes=64 * 1024**2,
)
outputs = llm.generate(
    ["Paged attention is", "Continuous batching means"],
    max_new_tokens=32,
)

for output in outputs:
    print(output.text)
```

## Check and test

```bash
uv run ruff check .
uv run ruff format --check src tests benchmarks
uv run pytest
```

## Benchmark

Compare the PyTorch and Triton decode paths:

```bash
uv run python benchmarks/benchmark_engine.py \
  --warmups 1 --runs 2 --min-run-time 0.2
```

Optionally compare against vLLM in an isolated environment:

```bash
uv run --no-project --with vllm==0.27.1 \
  python benchmarks/benchmark_vllm.py
```
