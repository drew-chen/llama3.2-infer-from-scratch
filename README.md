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
was excluded. Engine results use one warmup and the median of two runs; kernel
results run for at least 0.2 seconds. Treat them as educational comparisons rather
than production claims. Autotuning completes during warmup, so the tables report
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
| 1 | 128 | 0.288 ms | 0.068 ms | 4.24x |
| 1 | 512 | 0.292 ms | 0.075 ms | 3.89x |
| 4 | 128 | 0.300 ms | 0.066 ms | 4.55x |
| 4 | 512 | 0.302 ms | 0.078 ms | 3.86x |
| 16 | 2,048 | 3.728 ms | 0.179 ms | 20.85x |

Both kernels use the same SDPA prefill path. Only paged decode differs.

### End-to-end throughput

| Workload | PyTorch decode | Triton decode |
|---|---:|---:|
| 1 request, 32-token prompt, 8 output tokens | 93.4 tok/s | 127.2 tok/s |
| 4 requests, 32-token prompts, 8 output tokens | 331.4 tok/s | 441.5 tok/s |
| 4 requests, 64-token prompts, constrained cache | 187.1 tok/s | 251.2 tok/s |

The constrained-cache workload performs one preemption and recomputes 65 tokens.

`benchmarks/benchmark_vllm.py` provides a comparable eager vLLM run without making
vLLM a project dependency. vLLM should be substantially faster because it uses a
production stack of fused kernels, optimized metadata, scheduling, and optional
CUDA graphs.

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
