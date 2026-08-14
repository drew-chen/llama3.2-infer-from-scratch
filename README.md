# Mini vLLM — Llama 3.2 Inference Engine

A compact, offline Llama inference engine for learning how continuous batching,
paged KV caching, recompute preemption, and custom GPU kernels fit together. It
favors readable control flow over production-level features.

![Single-node inference engine design](assets/design.png)

The diagram's editable source is [assets/design.excalidraw](assets/design.excalidraw).

## Features

- Synchronous `LLM.generate()` API for offline batches.
- Llama 3.2 1B and 3B models with grouped-query attention, RoPE, RMSNorm, and a
  gated MLP.
- Hugging Face configuration, tokenizer, and local safetensors loading.
- An internal, unit-tested continuous-batching scheduler that rebuilds batch
  membership at every engine step, backed by a paged KV cache, block tables, and
  slot mappings.
- Recompute preemption when the cache cannot grow a running request.
- PyTorch SDPA for prefill and recomputation.
- PyTorch reference and Triton kernels for paged decode attention.
- Single-node tensor parallelism with one spawned NCCL worker per GPU.
- Greedy next-token selection (`argmax`) from tensor-parallel rank zero.

## Run Llama 3.2 3B

After following the download steps in [operations.md](operations.md), pass the
local checkpoint directory to `LLM`:

```python
from paged_inference import LLM

with LLM("models/Llama-3.2-3B-Instruct", kv_cache_memory_bytes=64 * 1024**2) as llm:
    outputs = llm.generate(["The capital of France is"], max_new_tokens=8)
    print(outputs[0].text)
```

The 1B checkpoint is also supported.

## How it works

1. Tokenize and submit every prompt in the offline batch.
2. Schedule requests and allocate physical KV-cache blocks.
3. Run scheduled work directly on the GPU for a tensor-parallel size of one.
   Larger tensor-parallel groups broadcast it through multiprocessing pipes to
   one worker per rank.
4. Each execution rank runs its local Q/K/V and MLP shards on a contiguous CUDA
   device and writes new vectors to its rank-local paged KV cache. Multi-GPU
   ranks also participate in NCCL reductions after row-parallel projections.
5. Use causal SDPA for full prefill or recomputation, and paged attention for
   one-token decode.
6. Return rank zero's sampled tokens to the parent, release finished requests,
   and repeat.

A mixed step can contain both prefill and decode requests. Each request is routed
independently to the appropriate attention path. Internally, the scheduler can
admit waiting requests while other requests continue decoding, so batch
membership can change between steps; unit tests cover admitting a new request
while another request is decoding. The public API remains offline: it submits
the complete input batch before execution starts and does not accept requests
that arrive later.

## Limitations

This is an educational implementation, not a replacement for vLLM:

- Offline synchronous generation only; no server, streaming, cancellation, or
  dynamic request arrivals.
- One host with contiguous CUDA GPUs, NCCL, and Llama-family checkpoints only;
  CPU inference and multi-node execution are not supported.
- Greedy decoding only; temperature and other sampling policies are out of scope.
- Full-prompt prefill only; no chunked prefill or prefix caching.
- No pipeline or vocabulary parallelism, quantization, speculative decoding, or
  CUDA graphs. Embeddings, normalization, and the tied LM head remain replicated.
- Simple multiprocessing pipes with no shared-memory queues, worker monitoring,
  or communication/collective overlap optimizations.
- Simple recompute preemption without priorities or cost-aware victim selection.
- A deliberately basic Triton decode kernel with one program per query head, a
  small per-workload autotuning search, and no split-K.

## Benchmarks

Both offline benchmark scripts default to `models/Llama-3.2-3B-Instruct`:

```bash
uv run python benchmarks/benchmark_engine.py
uv run --no-project --with vllm==0.27.1 python benchmarks/benchmark_vllm.py
```

Use `--model-path` to benchmark another local checkpoint. These are offline
benchmarks: each end-to-end run submits a fixed batch up front and waits for the
whole batch to finish. They exercise the internal scheduler but do not simulate
requests arriving continuously over time. Continuous batching is supported and
tested internally; it is simply outside the scope of these performance
benchmarks.

The benchmarks below used Llama 3.2 3B in BF16 on an NVIDIA RTX 4080. The Triton
kernel uses FP32 for attention scores and output accumulation. Model loading was
excluded. Kernel results ran for at least 0.2 seconds. Each end-to-end path called
the public `LLM.generate()` API, was warmed three times, and was then measured
over ten runs. Treat the results as educational comparisons rather than
production claims. Autotuning completes during warmup, so the tables report
steady-state performance and exclude first-use tuning latency.

### Tuning notes

- Runtime autotuning varies cached-token tiles (`16`, `32`, and `64`) and Triton
  warps (`4` and `8`). Results are cached for power-of-two batch and sequence
  buckets, model dimensions, and cache block size.
- The first decode in a new workload bucket benchmarks all six configurations.
  A direct RTX 4080 candidate sweep generally favored `64`-token tiles for longer
  sequences, while the previous fixed `32`-token, `4`-warp configuration remained
  competitive for short workloads.
- The online softmax follows FlashAttention-2's late-normalization approach: it
  keeps the output accumulator unnormalized inside the loop and divides once at
  the end. Normalizing after every tile added divisions without a consistent
  performance benefit.
- Split-K was left out to keep the kernel easy to study.

### Paged decode kernel

| Batch | Sequence | PyTorch | Triton | Speedup |
|---:|---:|---:|---:|---:|
| 1 | 128 | 0.274 ms | 0.021 ms | 13.26x |
| 1 | 512 | 0.261 ms | 0.021 ms | 12.60x |
| 4 | 128 | 0.270 ms | 0.021 ms | 12.97x |
| 4 | 512 | 0.340 ms | 0.028 ms | 12.33x |
| 16 | 2,048 | 6.559 ms | 0.217 ms | 30.20x |

Both kernels use the same SDPA prefill path. Only paged decode differs.

### Offline end-to-end `LLM.generate()`

The two short workloads use the same 37-token text prompt and generate 8 tokens
per request. The longer workload uses a 145-token text prompt and generates 32
tokens per request. The constrained-cache workload uses a 64-token prompt and
an 18-block cache. Every cell is median whole-batch latency and includes
tokenization, request submission, model execution, and output decoding. Model
construction and loading happen before the timer.

| Single-GPU execution | Batch of 1 | Batch of 4 | Batch of 4, longer | Batch of 4, constrained cache |
|---|---:|---:|---:|---:|
| Spawned world-size-one worker (previous path) | 97.81 ms | 110.87 ms | 442.25 ms | 200.63 ms |
| Direct in-process execution (current path) | **96.63 ms** | **109.63 ms** | **437.56 ms** | **198.90 ms** |
| Benefit from bypassing TP=1 multiprocessing | **1.2%** | **1.1%** | **1.1%** | **0.9%** |

The direct path primarily removes process, pipe, and world-size-one NCCL
complexity. Its steady-state latency benefit is measurable but modest.

The constrained-cache workload performs one preemption and recomputes 65 tokens.

### External vLLM baseline

The current engine was also compared with vLLM 0.27.1 in eager mode, without
CUDA graphs or prefix caching. This is also an offline comparison: both
benchmarks time their public `generate()` methods with the same fixed batches
and include tokenization and detokenization. They use the same BF16 KV-cache byte
budget; model construction and loading are excluded.

| Runtime | Batch of 1 | Batch of 4 | Batch of 4, longer |
|---|---:|---:|---:|
| This engine, direct TP=1 | 96.63 ms | 109.63 ms | 437.56 ms |
| vLLM 0.27.1, eager | **85.81 ms** | **94.32 ms** | **392.44 ms** |

Both used three warmups and the median of ten runs.
The constrained-cache case is omitted because its forced-preemption policy is
specific to this engine. Run
[`benchmarks/benchmark_vllm.py`](benchmarks/benchmark_vllm.py) in its isolated
environment to reproduce the external baseline.

### Tensor parallelism on Modal

The historical RTX 4080 tables above remain the local, single-GPU baseline. A
separate Modal run compared TP=1 and TP=2 on the same pair of NVIDIA L4 GPUs,
and compared both configurations with vLLM 0.27.1. Each configuration was
warmed once and measured three times in each position of a globally balanced
forward/reverse order (six samples total). The table reports median whole-batch
latency; higher throughput is equivalent because every run generated the same
fixed number of tokens.

| Runtime | Batch of 1 | Batch of 4 | Batch of 4, longer |
|---|---:|---:|---:|
| This engine, TP=1 | 235.90 ms (33.91 tok/s) | 253.82 ms (126.08 tok/s) | 1,004.56 ms (127.42 tok/s) |
| This engine, TP=2 | 245.25 ms (32.62 tok/s) | 271.70 ms (117.78 tok/s) | 1,060.05 ms (120.75 tok/s) |
| vLLM 0.27.1, TP=1 | 217.76 ms (36.74 tok/s) | 255.52 ms (125.23 tok/s) | 954.43 ms (134.11 tok/s) |
| vLLM 0.27.1, TP=2 | **188.98 ms (42.33 tok/s)** | **238.25 ms (134.31 tok/s)** | **842.40 ms (151.95 tok/s)** |

All project TP=1 and TP=2 passes produced identical greedy token IDs. For this
small model and workload, our TP=2 path was 3.8–6.6% slower than TP=1: the
extra collective communication outweighed the smaller per-GPU matrix work.
The allocated L4 pair did not expose GPU peer-to-peer access to vLLM, so its
TP=2 workers also fell back to NCCL/PyNCCL communication. These results validate
correctness and expose current scaling behavior; they are not a claim that TP=2
should speed up every model. See [operations.md](operations.md) for the single
command that reproduces the comparison.

## References

- [Efficient Memory Management for Large Language Model Serving with
  PagedAttention](https://arxiv.org/abs/2309.06180)
- [FlashAttention-2: Faster Attention with Better Parallelism and Work
  Partitioning](https://tridao.me/publications/flash2/flash2.pdf)
- [vLLM Architecture Overview](https://github.com/vllm-project/vllm/blob/main/docs/design/arch_overview.md)
- [Inside vLLM: Anatomy of a High-Throughput LLM Inference
  System](https://vllm.ai/blog/2025-09-05-anatomy-of-vllm)
- [vLLM: Easy, Fast, and Cheap LLM Serving with
  PagedAttention](https://vllm-project.github.io/2023/06/20/vllm.html)
- [Standalone Llama 3.2 implementation from *Build a Large Language Model (From
  Scratch)*](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/07_gpt_to_llama/standalone-llama32.ipynb)
- [Meta Llama 3.2 1B Instruct model card](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)
- [Meta Llama 3.2 3B Instruct model card](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)

## Operations

See [operations.md](operations.md) for setup, model download, inference, testing,
and benchmark commands.
