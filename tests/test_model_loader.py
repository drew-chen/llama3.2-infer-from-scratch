import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from paged_inference.model.llama import LlamaForCausalLM
from paged_inference.model.loader import load_hf_safetensors


def _hf_state(model: LlamaForCausalLM) -> dict[str, torch.Tensor]:
    state = {}
    for name, tensor in model.state_dict().items():
        if (
            name == "lm_head.weight"
            and model.lm_head.weight is model.embed_tokens.weight
        ):
            continue
        hf_name = name if name == "lm_head.weight" else f"model.{name}"
        state[hf_name] = tensor.detach().clone()
    return state


def test_load_hf_safetensors__loads_single_checkpoint(
    make_config, tmp_path: Path
) -> None:
    source = LlamaForCausalLM(make_config().model_config)
    expected = _hf_state(source)
    save_file(expected, tmp_path / "model.safetensors")

    loaded = LlamaForCausalLM(make_config().model_config)
    load_hf_safetensors(loaded, tmp_path)

    for name, tensor in source.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], tensor)
    assert loaded.lm_head.weight is loaded.embed_tokens.weight


def test_load_hf_safetensors__loads_indexed_sharded_checkpoint(
    make_config, tmp_path: Path
) -> None:
    source = LlamaForCausalLM(make_config(tie_word_embeddings=False).model_config)
    state = _hf_state(source)
    names = list(state)
    first_names = names[::2]
    second_names = names[1::2]
    first_filename = "model-00001-of-00002.safetensors"
    second_filename = "model-00002-of-00002.safetensors"
    save_file({name: state[name] for name in first_names}, tmp_path / first_filename)
    save_file({name: state[name] for name in second_names}, tmp_path / second_filename)
    weight_map = {
        **dict.fromkeys(first_names, first_filename),
        **dict.fromkeys(second_names, second_filename),
    }
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}),
        encoding="utf-8",
    )

    loaded = LlamaForCausalLM(make_config(tie_word_embeddings=False).model_config)
    load_hf_safetensors(loaded, tmp_path)

    for name, tensor in source.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], tensor)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda state: state.pop("model.norm.weight"), "missing keys: norm.weight"),
        (
            lambda state: state.__setitem__("model.unknown.weight", torch.ones(1)),
            "unexpected keys: unknown.weight",
        ),
    ],
)
def test_load_hf_safetensors__rejects_checkpoint_key_mismatch(
    make_config,
    tmp_path: Path,
    mutation,
    message: str,
) -> None:
    model = LlamaForCausalLM(make_config().model_config)
    state = _hf_state(model)
    mutation(state)
    save_file(state, tmp_path / "model.safetensors")

    with pytest.raises(ValueError, match=message):
        load_hf_safetensors(model, tmp_path)


def test_load_hf_safetensors__rejects_checkpoint_shape_mismatch(
    make_config, tmp_path: Path
) -> None:
    model = LlamaForCausalLM(make_config().model_config)
    state = _hf_state(model)
    state["model.norm.weight"] = torch.ones(1)
    save_file(state, tmp_path / "model.safetensors")

    with pytest.raises(ValueError, match="norm.weight: checkpoint"):
        load_hf_safetensors(model, tmp_path)
