"""Load Hugging Face Llama weights into the educational model."""

import json
from pathlib import Path

import torch
from safetensors import safe_open

from paged_inference.model.layers.parallel import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from paged_inference.model.llama import LlamaForCausalLM

_INDEX_FILENAME = "model.safetensors.index.json"
_WEIGHTS_FILENAME = "model.safetensors"


def _checkpoint_weight_map(model_path: Path) -> dict[str, Path]:
    """Map Hugging Face tensor names to their safetensors files."""

    if not model_path.is_dir():
        raise ValueError(f"model_path must be a local directory: {model_path}")

    index_path = model_path / _INDEX_FILENAME
    if index_path.exists():
        with index_path.open(encoding="utf-8") as index_file:
            weight_map = json.load(index_file)["weight_map"]
        return {
            hf_name: model_path / filename for hf_name, filename in weight_map.items()
        }

    checkpoint_file = model_path / _WEIGHTS_FILENAME
    with safe_open(checkpoint_file, framework="pt", device="cpu") as checkpoint:
        return dict.fromkeys(checkpoint.keys(), checkpoint_file)


def _parameter_module(
    modules: dict[str, torch.nn.Module], parameter_name: str
) -> tuple[torch.nn.Module | None, str]:
    """Return the owning module and final component of a state-dict name."""

    module_name, _, local_name = parameter_name.rpartition(".")
    return modules.get(module_name), local_name


def _full_parameter_shape(
    module: torch.nn.Module | None,
    local_name: str,
    local_tensor: torch.Tensor,
) -> torch.Size:
    """Return the dense checkpoint shape for a possibly sharded parameter."""

    if isinstance(module, ColumnParallelLinear):
        if local_name == "weight":
            return torch.Size((module.out_features, module.in_features))
        if local_name == "bias":
            return torch.Size((module.out_features,))
    if isinstance(module, RowParallelLinear) and local_name == "weight":
        return torch.Size((module.out_features, module.in_features))
    return local_tensor.shape


def _materialize_parameter(
    module: torch.nn.Module | None,
    local_name: str,
    checkpoint_slice,
) -> torch.Tensor:
    """Materialize only the shard expected by a parallel linear layer."""

    if isinstance(module, ColumnParallelLinear) and local_name in {"weight", "bias"}:
        shard_size = module.local_out_features
        start = module.parallel_ctx.rank * shard_size
        return checkpoint_slice[start : start + shard_size]
    if isinstance(module, RowParallelLinear) and local_name == "weight":
        shard_size = module.local_in_features
        start = module.parallel_ctx.rank * shard_size
        return checkpoint_slice[:, start : start + shard_size]
    return checkpoint_slice[:]


def load_hf_safetensors(
    model: LlamaForCausalLM,
    model_path: str | Path,
) -> None:
    """Load weights from a local Hugging Face safetensors checkpoint.

    Hugging Face nests the decoder under ``model``; our compact implementation
    places ``embed_tokens``, ``layers``, and ``norm`` directly on the causal-LM
    module. The output ``lm_head`` already has the same name. Both a single
    ``model.safetensors`` file and an indexed, sharded checkpoint are supported.

    When input and output embeddings are tied, a checkpoint may contain only
    ``model.embed_tokens.weight``. The local embedding and LM-head names refer to
    the same parameter, so the one stored tensor satisfies both names.
    """

    checkpoint_weight_map = _checkpoint_weight_map(Path(model_path))
    model_state = model.state_dict()
    modules = dict(model.named_modules())
    tied_embeddings = model.lm_head.weight is model.embed_tokens.weight
    parameters_by_file: dict[Path, list[tuple[str, str]]] = {}

    for name in model_state:
        if tied_embeddings and name == "lm_head.weight":
            continue
        hf_name = name if name == "lm_head.weight" else f"model.{name}"
        if tied_embeddings and name == "embed_tokens.weight":
            hf_name = hf_name if hf_name in checkpoint_weight_map else "lm_head.weight"
        try:
            checkpoint_file = checkpoint_weight_map[hf_name]
        except KeyError as error:
            raise ValueError(f"missing checkpoint tensor: {hf_name}") from error
        parameters_by_file.setdefault(checkpoint_file, []).append((name, hf_name))

    with torch.no_grad():
        for checkpoint_file, parameters in parameters_by_file.items():
            with safe_open(checkpoint_file, framework="pt", device="cpu") as checkpoint:
                for name, hf_name in parameters:
                    module, local_name = _parameter_module(modules, name)
                    checkpoint_slice = checkpoint.get_slice(hf_name)
                    checkpoint_shape = torch.Size(checkpoint_slice.get_shape())
                    full_shape = _full_parameter_shape(
                        module,
                        local_name,
                        model_state[name],
                    )
                    if checkpoint_shape != full_shape:
                        raise ValueError(
                            "checkpoint tensor shape mismatch: "
                            f"{name}: checkpoint {tuple(checkpoint_shape)}, "
                            f"model {tuple(full_shape)}"
                        )

                    model_state[name].copy_(
                        _materialize_parameter(
                            module,
                            local_name,
                            checkpoint_slice,
                        )
                    )
