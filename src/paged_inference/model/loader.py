"""Load Hugging Face Llama weights into the educational model."""

import json
from dataclasses import dataclass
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


@dataclass(frozen=True, slots=True)
class _TensorLoad:
    """Connect one model parameter to its Hugging Face tensor."""

    model_name: str
    checkpoint_name: str


def _tensor_file_map(model_path: Path) -> dict[str, Path]:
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


def _find_owning_module(
    modules: dict[str, torch.nn.Module], parameter_name: str
) -> tuple[torch.nn.Module | None, str]:
    """Return the owning module and final component of a state-dict name."""

    module_name, _, local_name = parameter_name.rpartition(".")
    return modules.get(module_name), local_name


def _hf_tensor_name(
    model_name: str,
    tied_embeddings: bool,
    available_tensors: dict[str, Path],
) -> str:
    """Translate a local state-dict name to its Hugging Face name."""

    if model_name == "lm_head.weight" and tied_embeddings:
        if "model.embed_tokens.weight" in available_tensors:
            return "model.embed_tokens.weight"
        return model_name
    if model_name == "lm_head.weight":
        return model_name

    checkpoint_name = f"model.{model_name}"
    if (
        tied_embeddings
        and model_name == "embed_tokens.weight"
        and checkpoint_name not in available_tensors
    ):
        # Tied checkpoints may store the shared weight under either name.
        return "lm_head.weight"
    return checkpoint_name


def _group_tensors_by_checkpoint(
    model: LlamaForCausalLM,
    available_tensors: dict[str, Path],
) -> dict[Path, list[_TensorLoad]]:
    """Group the model's parameters by the checkpoint file that contains them."""

    # Use the configured architecture rather than parameter identity. At TP>1,
    # tied embeddings still share checkpoint values, but the full input embedding
    # cannot alias a differently shaped, vocabulary-sharded LM-head parameter.
    tied_embeddings = model.tie_word_embeddings
    tensors_by_checkpoint: dict[Path, list[_TensorLoad]] = {}

    for model_name in model.state_dict():
        if (
            tied_embeddings
            and model.lm_head.weight is model.embed_tokens.weight
            and model_name == "lm_head.weight"
        ):
            # Loading embed_tokens.weight also updates this shared parameter.
            continue

        checkpoint_name = _hf_tensor_name(
            model_name,
            tied_embeddings,
            available_tensors,
        )
        try:
            checkpoint_file = available_tensors[checkpoint_name]
        except KeyError as error:
            raise ValueError(f"missing checkpoint tensor: {checkpoint_name}") from error

        tensors_by_checkpoint.setdefault(checkpoint_file, []).append(
            _TensorLoad(model_name, checkpoint_name)
        )

    return tensors_by_checkpoint


def _expected_checkpoint_shape(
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


def _read_local_tensor(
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


def _load_parameter(
    parameter: _TensorLoad,
    model_state: dict[str, torch.Tensor],
    modules: dict[str, torch.nn.Module],
    checkpoint,
) -> None:
    """Validate and copy one checkpoint tensor into its model parameter."""

    target = model_state[parameter.model_name]
    module, local_name = _find_owning_module(modules, parameter.model_name)
    checkpoint_slice = checkpoint.get_slice(parameter.checkpoint_name)
    checkpoint_shape = torch.Size(checkpoint_slice.get_shape())
    expected_shape = _expected_checkpoint_shape(module, local_name, target)

    if checkpoint_shape != expected_shape:
        raise ValueError(
            "checkpoint tensor shape mismatch: "
            f"{parameter.model_name}: checkpoint {tuple(checkpoint_shape)}, "
            f"model {tuple(expected_shape)}"
        )

    target.copy_(_read_local_tensor(module, local_name, checkpoint_slice))


def load_hf_safetensors(
    model: LlamaForCausalLM,
    model_path: str | Path,
) -> None:
    """Load a local Hugging Face safetensors checkpoint into ``model``.

    ``model_path`` may contain either a single ``model.safetensors`` file or an
    indexed, sharded checkpoint. Hugging Face's ``model.`` parameter prefix is
    translated to this implementation's flatter layout automatically. Tied
    input and output embeddings are also handled when the checkpoint stores only
    one copy of their shared weight.

    For tensor-parallel models, the checkpoint must contain the original dense
    tensors. This function validates their full shapes and reads only the slice
    owned by the model's rank.

    Example:
        >>> model = LlamaForCausalLM(config)
        >>> original_weight = model.embed_tokens.weight.detach().clone()
        >>> load_hf_safetensors(model, "/models/Llama-3.2-1B")
        >>> torch.equal(model.embed_tokens.weight, original_weight)
        False

    Args:
        model: Model instance whose parameters will be updated in place.
        model_path: Directory containing the checkpoint and optional index file.

    Raises:
        ValueError: If ``model_path`` is not a directory, a required tensor is
            missing, or a checkpoint tensor has an unexpected shape.
    """

    available_tensors = _tensor_file_map(Path(model_path))
    tensors_by_checkpoint = _group_tensors_by_checkpoint(model, available_tensors)
    model_state = model.state_dict()
    modules = dict(model.named_modules())

    with torch.no_grad():
        for checkpoint_file, parameters in tensors_by_checkpoint.items():
            with safe_open(checkpoint_file, framework="pt", device="cpu") as checkpoint:
                for parameter in parameters:
                    _load_parameter(parameter, model_state, modules, checkpoint)
