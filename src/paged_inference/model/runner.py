"""Prepare scheduled batches and execute model forward passes."""

import torch

from paged_inference.config import EngineConfig
from paged_inference.engine.request import EngineRequest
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
        self._model = LlamaForCausalLM(model_config).to(
            device=self._device,
            dtype=model_config.dtype or torch.get_default_dtype(),
        )
        self._sampler = Sampler()

        # Shape: [layer, block, K/V, KV head, token offset, head dimension].
        # The K/V axis uses 0 for keys and 1 for values. Uninitialized storage
        # is safe because attention may read only slots that have been written.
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

        Shape: ``[layer, block, K/V, KV head, token offset, head dimension]``.
        """

        return self._kv_cache

    def run(self, request: EngineRequest) -> torch.Tensor:
        """Run the model and return one sampled token ID per request."""

        raise NotImplementedError
