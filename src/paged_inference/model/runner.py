"""Prepare scheduled batches and execute model forward passes."""

from pathlib import Path

import torch

from paged_inference.config import EngineConfig
from paged_inference.engine.scheduler import ScheduledWork
from paged_inference.kernel.paged_attention import (
    AttentionBackend,
    AttentionMetadata,
)
from paged_inference.model.layers import GreedySampler, TensorParallelContext
from paged_inference.model.llama import LlamaForCausalLM
from paged_inference.model.loader import load_hf_safetensors


class ModelRunner:
    """Own model execution state, including the GPU-resident KV cache."""

    def __init__(
        self,
        config: EngineConfig,
        num_kv_blocks: int,
        model_path: str | Path,
        device: torch.device | str = "cuda",
        attention_backend: AttentionBackend = "auto",
        tensor_parallel_rank: int = 0,
    ) -> None:
        if num_kv_blocks <= 0:
            raise ValueError("num_kv_blocks must be positive")

        self._device = torch.device(device)
        model_config = config.model_config
        model = LlamaForCausalLM(
            model_config,
            attention_backend,
            parallel_ctx=TensorParallelContext(
                size=config.tensor_parallel_size,
                rank=tensor_parallel_rank,
            ),
        )
        load_hf_safetensors(model, model_path)
        self._model = model.to(
            device=self._device,
            dtype=model_config.dtype or torch.get_default_dtype(),
        ).eval()
        self._sampler = GreedySampler(model.parallel_ctx)

        # Uninitialized storage is safe because attention may read only slots
        # that have been written.
        self._kv_cache = torch.empty(
            (
                model_config.num_hidden_layers,
                num_kv_blocks,
                2,
                config.local_num_key_value_heads,
                config.kv_block_size_tokens,
                model_config.head_dim,
            ),
            dtype=config.cache_dtype,
            device=self._device,
        )

    @torch.inference_mode()
    def run(self, scheduled_work: ScheduledWork) -> torch.Tensor:
        """Prepare and execute one continuous batch.

        Each request contributes every token whose KV state is missing: the full
        prompt on its first prefill, the latest generated token during normal
        decode, or its full prompt-and-output history after recompute preemption.

        Tokens from all requests are flattened into ``input_ids``, ``positions``,
        and ``slot_mapping``, each with shape ``[num_scheduled_tokens]``. Block
        tables are padded to ``[num_requests, max_num_blocks]``. Rank zero returns
        one global greedy token ID per request with shape ``[num_requests]``.
        Other tensor-parallel ranks return an empty tensor after contributing
        their local candidates to rank zero.
        """

        requests = scheduled_work.requests
        if not requests:
            raise ValueError("scheduled work must contain at least one request")
        if len(scheduled_work.block_tables) != len(requests):
            raise ValueError("scheduled work must contain one block table per request")

        input_ids: list[int] = []
        positions: list[int] = []
        query_start_locations = [0]
        sequence_lengths: list[int] = []
        is_all_decode = True

        # Continuous batching flattens the current work from every scheduled
        # request into one structure-of-arrays model input. Query offsets retain
        # the request boundaries after flattening.
        for request in requests:
            num_scheduled_tokens = request.num_scheduled_tokens
            input_ids.extend(request.scheduled_token_ids)
            positions.extend(
                range(
                    request.num_computed_tokens,
                    request.num_computed_tokens + num_scheduled_tokens,
                )
            )
            query_start_locations.append(
                query_start_locations[-1] + num_scheduled_tokens
            )
            sequence_lengths.append(request.num_computed_tokens + num_scheduled_tokens)
            # A cached prompt is ready for decode only when there is exactly one
            # new token to process.
            is_decode = not request.is_prefill and num_scheduled_tokens == 1
            is_all_decode &= is_decode

        if len(scheduled_work.slot_mapping) != len(input_ids):
            raise ValueError("slot mapping must contain one slot per scheduled token")

        max_num_blocks = max(map(len, scheduled_work.block_tables))
        if max_num_blocks == 0:
            raise ValueError("scheduled requests must have allocated cache blocks")
        padded_block_tables = [
            block_table + [0] * (max_num_blocks - len(block_table))
            for block_table in scheduled_work.block_tables
        ]
        metadata = AttentionMetadata(
            query_start_locations=torch.tensor(
                query_start_locations,
                device=self._device,
                dtype=torch.long,
            ),
            sequence_lengths=torch.tensor(
                sequence_lengths,
                device=self._device,
                dtype=torch.long,
            ),
            block_tables=torch.tensor(
                padded_block_tables,
                device=self._device,
                dtype=torch.long,
            ),
            slot_mapping=torch.tensor(
                scheduled_work.slot_mapping,
                device=self._device,
                dtype=torch.long,
            ),
            is_all_decode=is_all_decode,
        )
        logits = self._model(
            input_ids=torch.tensor(
                input_ids,
                device=self._device,
                dtype=torch.long,
            ),
            positions=torch.tensor(
                positions,
                device=self._device,
                dtype=torch.long,
            ),
            kv_cache=self._kv_cache,
            metadata=metadata,
        )

        return self._sampler(logits)
