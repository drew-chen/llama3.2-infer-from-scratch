"""Prepare scheduled batches and execute model forward passes."""

import torch

from paged_inference.config import EngineConfig


class ModelRunner:
    """Placeholder for scheduled-batch preparation and model execution."""

    def __init__(
        self,
        config: EngineConfig,
        num_kv_blocks: int,
        device: torch.device | str = "cuda",
    ) -> None:
        pass
