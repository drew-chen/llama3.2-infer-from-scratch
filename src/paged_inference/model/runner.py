"""Prepare scheduled batches and execute model forward passes."""

import torch

from paged_inference.config import EngineConfig
from paged_inference.engine.request import EngineRequest
from paged_inference.engine.scheduler import ScheduledWork
from paged_inference.kernel.paged_attention import AttentionMetadata
from paged_inference.model.layers import Sampler
from paged_inference.model.llama import LlamaForCausalLM


class ModelRunner:
    """Own model execution state, including the GPU-resident KV cache."""

    def __init__(
        self,
        config: EngineConfig,
        num_kv_blocks: int,
        device: torch.device | str = "cuda",
    ) -> None:
        if num_kv_blocks <= 0:
            raise ValueError("num_kv_blocks must be positive")

        self._config = config
        self._num_kv_blocks = num_kv_blocks
        self._device = torch.device(device)
        model_config = config.model_config
        self._model = (
            LlamaForCausalLM(model_config)
            .to(
                device=self._device,
                dtype=model_config.dtype or torch.get_default_dtype(),
            )
            .eval()
        )
        self._sampler = Sampler()

        # Uninitialized storage is safe because attention may read only slots
        # that have been written.
        self._kv_cache = torch.empty(
            (
                model_config.num_hidden_layers,
                num_kv_blocks,
                2,
                model_config.num_key_value_heads,
                config.kv_block_size_tokens,
                model_config.head_dim,
            ),
            dtype=config.cache_dtype,
            device=self._device,
        )

    @property
    def model(self) -> LlamaForCausalLM:
        """Return the model whose parameters live on the runner's device."""

        return self._model

    @property
    def kv_cache(self) -> torch.Tensor:
        """Return the paged cache.

        Shape: ``[num_layers, num_blocks, K/V, num_kv_heads, block_size,
        head_dim]``. The K/V axis uses index 0 for keys and 1 for values.
        """

        return self._kv_cache

    @torch.inference_mode()
    def run(self, scheduled_work: ScheduledWork) -> torch.Tensor:
        """Prepare and run one continuous batch.

        Prefill contributes the request's remaining prompt tokens; decode
        contributes its newest generated token. The resulting ``input_ids``,
        ``positions``, and slot mapping have shape ``[num_scheduled_tokens]``.
        Block tables are padded to ``[num_requests, max_num_blocks]``. Return
        one greedily sampled token ID per request as ``[num_requests]``.
        """

        requests = scheduled_work.running_requests
        if not requests:
            raise ValueError("scheduled work must contain at least one request")
        if len(scheduled_work.block_tables) != len(requests):
            raise ValueError("scheduled work must contain one block table per request")

        input_ids: list[int] = []
        positions: list[int] = []
        query_start_locations = [0]
        sequence_lengths: list[int] = []

        # Continuous batching flattens the current work from every scheduled
        # request into one structure-of-arrays model input. Query offsets retain
        # the request boundaries after flattening.
        for request in requests:
            scheduled_token_ids = self._get_scheduled_token_ids(request)
            num_scheduled_tokens = len(scheduled_token_ids)
            input_ids.extend(scheduled_token_ids)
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

        if len(scheduled_work.batched_slot_mapping) != len(input_ids):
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
                scheduled_work.batched_slot_mapping,
                device=self._device,
                dtype=torch.long,
            ),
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

        # This educational implementation supports greedy decoding only.
        temperatures = torch.zeros(len(requests), device=logits.device)
        return self._sampler(logits, temperatures)

    @staticmethod
    def _get_scheduled_token_ids(request: EngineRequest) -> list[int]:
        """Return tokens whose K/V vectors must be computed in this step."""

        if request.is_prefill:
            return request.prompt_token_ids[request.num_computed_tokens :]
        if not request.output_token_ids:
            raise ValueError("decode requests must contain a generated token")
        return [request.output_token_ids[-1]]
