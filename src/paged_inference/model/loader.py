"""Load Hugging Face Llama weights into the educational model."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from paged_inference.model.llama import LlamaForCausalLM

_INDEX_FILENAME = "model.safetensors.index.json"
_WEIGHTS_FILENAME = "model.safetensors"


def _checkpoint_files(model_path: Path) -> list[Path]:
    """Return the safetensors files in a local Hugging Face checkpoint."""

    if not model_path.is_dir():
        raise ValueError(f"model_path must be a local directory: {model_path}")

    index_path = model_path / _INDEX_FILENAME
    if index_path.exists():
        with index_path.open(encoding="utf-8") as index_file:
            index = json.load(index_file)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"invalid safetensors index: {index_path}")
        if not all(isinstance(filename, str) for filename in weight_map.values()):
            raise ValueError(f"invalid shard filename in: {index_path}")
        filenames = sorted(set(weight_map.values()))
        checkpoint_files = [model_path / filename for filename in filenames]
    else:
        checkpoint_files = [model_path / _WEIGHTS_FILENAME]

    missing_files = [path.name for path in checkpoint_files if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(
            f"missing safetensors checkpoint file(s): {', '.join(missing_files)}"
        )
    return checkpoint_files


def _local_parameter_name(hf_name: str) -> str:
    """Translate a Hugging Face Llama parameter name to our module hierarchy."""

    if hf_name.startswith("model."):
        return hf_name.removeprefix("model.")
    return hf_name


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

    checkpoint_state: dict[str, torch.Tensor] = {}
    source_names: dict[str, str] = {}
    for checkpoint_file in _checkpoint_files(Path(model_path)):
        for hf_name, tensor in load_file(checkpoint_file, device="cpu").items():
            local_name = _local_parameter_name(hf_name)
            if local_name in checkpoint_state:
                previous_name = source_names[local_name]
                raise ValueError(
                    f"multiple checkpoint tensors map to {local_name!r}: "
                    f"{previous_name!r} and {hf_name!r}"
                )
            checkpoint_state[local_name] = tensor
            source_names[local_name] = hf_name

    expected_state = model.state_dict()
    expected_names = set(expected_state)
    provided_names = set(checkpoint_state)
    unexpected_names = sorted(provided_names - expected_names)

    tied_embeddings = model.lm_head.weight is model.embed_tokens.weight
    if tied_embeddings:
        embedding_name = "embed_tokens.weight"
        output_name = "lm_head.weight"
        if embedding_name in checkpoint_state and output_name not in checkpoint_state:
            checkpoint_state[output_name] = checkpoint_state[embedding_name]
        elif output_name in checkpoint_state and embedding_name not in checkpoint_state:
            checkpoint_state[embedding_name] = checkpoint_state[output_name]

    missing_names = sorted(expected_names - set(checkpoint_state))
    if missing_names or unexpected_names:
        details = []
        if missing_names:
            details.append(f"missing keys: {', '.join(missing_names)}")
        if unexpected_names:
            details.append(f"unexpected keys: {', '.join(unexpected_names)}")
        raise ValueError("checkpoint does not match model (" + "; ".join(details) + ")")

    shape_errors = [
        f"{name}: checkpoint {tuple(checkpoint_state[name].shape)}, "
        f"model {tuple(expected_state[name].shape)}"
        for name in sorted(expected_names)
        if checkpoint_state[name].shape != expected_state[name].shape
    ]
    if shape_errors:
        raise ValueError("checkpoint tensor shape mismatch: " + "; ".join(shape_errors))

    model.load_state_dict(checkpoint_state, strict=True)
