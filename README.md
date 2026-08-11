# Mini vLLM — Llama 3.2 Inference Engine

A compact, offline Llama inference engine for learning how continuous batching,
paged KV caching, recompute preemption, and custom GPU kernels fit together. It
favors readable control flow over production-level features.

![Single-node inference engine design](assets/design.png)

The diagram's editable source is [assets/design.excalidraw](assets/design.excalidraw).

## Features

- Synchronous `LLM.generate()` API for offline batches.
- Llama 3.2 model with grouped-query attention, RoPE, RMSNorm, and a gated MLP.
- Hugging Face configuration, tokenizer, and local safetensors loading.
- Continuous batching with a paged KV cache, block tables, and slot mappings.
- Recompute preemption when the cache cannot grow a running request.
- PyTorch SDPA for prefill and recomputation.
- PyTorch reference and Triton kernels for paged decode attention.
- Single-node tensor parallelism with one spawned NCCL worker per GPU.
- Greedy next-token selection (`argmax`) from tensor-parallel rank zero.

## How it works

1. Tokenize and submit every prompt in the offline batch.
2. Schedule requests and allocate physical KV-cache blocks.
3. Broadcast the scheduled work through multiprocessing pipes to one worker per
   tensor-parallel rank. This path is also used when the parallel size is one.
4. Each worker runs its local Q/K/V and MLP shards on a contiguous CUDA device,
   writes new vectors to its rank-local paged KV cache, and participates in NCCL
   reductions after row-parallel projections.
5. Use causal SDPA for full prefill or recomputation, and paged attention for
   one-token decode.
6. Return rank zero's sampled tokens to the parent, release finished requests,
   and repeat.

A mixed step can contain both prefill and decode requests. Each request is routed
independently to the appropriate attention path.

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

These measurements used Llama 3.2 1B in BF16 on an NVIDIA RTX 4080. Model loading
was excluded. Kernel results run for at least 0.2 seconds. The end-to-end stages
were each warmed three times, then measured over ten runs with rotating execution
order. Treat them as educational comparisons rather than production claims.
Autotuning completes during warmup, so the tables report steady-state performance
and exclude first-use tuning latency.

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
| 1 | 128 | 0.288 ms | 0.068 ms | 4.24x |
| 1 | 512 | 0.292 ms | 0.075 ms | 3.89x |
| 4 | 128 | 0.300 ms | 0.066 ms | 4.55x |
| 4 | 512 | 0.302 ms | 0.078 ms | 3.86x |
| 16 | 2,048 | 3.728 ms | 0.179 ms | 20.85x |

Both kernels use the same SDPA prefill path. Only paged decode differs.

### End-to-end optimization progression

The two short, routing-sensitive workloads use a 32-token prompt and generate 8
tokens per request. The longer workload uses a 128-token prompt and generates 32
tokens per request, checking that the result holds when attention work and the
number of decode steps increase. The stages differ only in decode attention and
routing. The first two retain the general mixed-batch routing path. The final
stage recognizes an all-decode batch, where query row ``i`` already belongs to
request row ``i``, and avoids identity gathers and the matching output scatter.

| Version | Batch of 1 | Batch of 4 | Batch of 4, longer | Batch of 4, constrained cache |
|---|---:|---:|---:|---:|
| PyTorch reference | 10.45 ms | 11.82 ms | 12.23 ms | 21.60 ms |
| Triton paged decode | 7.31 ms | 8.34 ms | 8.35 ms | 15.30 ms |
| + Direct decode routing | **5.53 ms** | **5.73 ms** | **5.71 ms** | **11.45 ms** |

Values are time per output token (TPOT); lower is better. Triton reduces TPOT by
about 29–32% relative to the PyTorch reference. Direct decode routing removes a
further 24–32% relative to Triton with general routing, for a total reduction of
47–53%.

The constrained-cache workload performs one preemption and recomputes 65 tokens.

### External vLLM baseline

The current engine was also compared with vLLM 0.27.1 in eager mode, without
CUDA graphs or prefix caching. These are whole-request latencies because vLLM's
synchronous API does not expose TPOT.

| Runtime | Batch of 1 | Batch of 4 | Batch of 4, longer |
|---|---:|---:|---:|
| This engine, Triton + direct routing | 45.40 ms | 49.49 ms | 195.10 ms |
| vLLM 0.27.1, eager | **38.34 ms** | **38.91 ms** | **153.51 ms** |

Both used three warmups and the median of ten runs. The vLLM timer includes
prompt submission, which biases the comparison slightly against vLLM,
especially for the short workloads.
The constrained-cache case is omitted because its forced-preemption policy is
specific to this engine. Run
[`benchmarks/benchmark_vllm.py`](benchmarks/benchmark_vllm.py) in its isolated
environment to reproduce the external baseline.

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

## Operations

See [operations.md](operations.md) for setup, model download, inference, testing,
and benchmark commands.
