import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from paged_inference.model.layers import TensorParallelContext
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
    make_config, initialize_model, tmp_path: Path
) -> None:
    source = LlamaForCausalLM(make_config().model_config)
    initialize_model(source)
    expected = _hf_state(source)
    save_file(expected, tmp_path / "model.safetensors")

    loaded = LlamaForCausalLM(make_config().model_config)
    load_hf_safetensors(loaded, tmp_path)

    for name, tensor in source.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], tensor)
    assert loaded.lm_head.weight is loaded.embed_tokens.weight


def test_load_hf_safetensors__loads_indexed_sharded_checkpoint(
    make_config, initialize_model, tmp_path: Path
) -> None:
    source = LlamaForCausalLM(make_config(tie_word_embeddings=False).model_config)
    initialize_model(source)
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


def test_load_hf_safetensors__rejects_missing_checkpoint_tensor(
    make_config, tmp_path: Path
) -> None:
    model = LlamaForCausalLM(make_config().model_config)
    state = _hf_state(model)
    state.pop("model.norm.weight")
    save_file(state, tmp_path / "model.safetensors")

    with pytest.raises(ValueError, match="model.norm.weight"):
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


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("tie_word_embeddings", [False, True])
def test_load_hf_safetensors__loads_rank_local_projection_shards(
    make_config,
    initialize_model,
    tmp_path: Path,
    rank: int,
    tie_word_embeddings: bool,
) -> None:
    model_config = make_config(
        attention_bias=True,
        mlp_bias=True,
        tie_word_embeddings=tie_word_embeddings,
    ).model_config
    source = LlamaForCausalLM(model_config)
    initialize_model(source)
    state = _hf_state(source)
    save_file(state, tmp_path / "model.safetensors")
    loaded = LlamaForCausalLM(
        model_config,
        parallel_ctx=TensorParallelContext(size=2, rank=rank),
    )

    load_hf_safetensors(loaded, tmp_path)

    q_proj = loaded.layers[0].self_attn.q_proj
    o_proj = loaded.layers[0].self_attn.o_proj
    gate_proj = loaded.layers[0].mlp.gate_proj
    down_proj = loaded.layers[0].mlp.down_proj
    torch.testing.assert_close(
        q_proj.weight,
        source.layers[0].self_attn.q_proj.weight.chunk(2, dim=0)[rank],
    )
    torch.testing.assert_close(
        q_proj.bias,
        source.layers[0].self_attn.q_proj.bias.chunk(2, dim=0)[rank],
    )
    torch.testing.assert_close(
        o_proj.weight,
        source.layers[0].self_attn.o_proj.weight.chunk(2, dim=1)[rank],
    )
    torch.testing.assert_close(o_proj.bias, source.layers[0].self_attn.o_proj.bias)
    torch.testing.assert_close(
        gate_proj.weight,
        source.layers[0].mlp.gate_proj.weight.chunk(2, dim=0)[rank],
    )
    torch.testing.assert_close(
        down_proj.weight,
        source.layers[0].mlp.down_proj.weight.chunk(2, dim=1)[rank],
    )
    torch.testing.assert_close(
        loaded.lm_head.weight,
        source.lm_head.weight.chunk(2, dim=0)[rank],
    )
    torch.testing.assert_close(loaded.embed_tokens.weight, source.embed_tokens.weight)


def test_load_hf_safetensors__validates_full_shape_before_slicing(
    make_config,
    tmp_path: Path,
) -> None:
    model_config = make_config().model_config
    source = LlamaForCausalLM(model_config)
    state = _hf_state(source)
    state["model.layers.0.self_attn.q_proj.weight"] = state[
        "model.layers.0.self_attn.q_proj.weight"
    ].chunk(2, dim=0)[0]
    save_file(state, tmp_path / "model.safetensors")
    loaded = LlamaForCausalLM(
        model_config,
        parallel_ctx=TensorParallelContext(size=2),
    )

    with pytest.raises(
        ValueError,
        match="layers.0.self_attn.q_proj.weight: checkpoint",
    ):
        load_hf_safetensors(loaded, tmp_path)
