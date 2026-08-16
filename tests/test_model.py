import pytest
import torch
from transformers.models.llama.modeling_llama import (
    LlamaRotaryEmbedding as TransformersLlamaRotaryEmbedding,
)

from paged_inference.kernel.paged_attention import AttentionMetadata
from paged_inference.model.layers import (
    GreedySampler,
    LlamaRotaryEmbedding,
    TensorParallelContext,
)
from paged_inference.model.llama import LlamaForCausalLM


def test_rotary_embedding_forward__position_zero_returns_one_and_zero(
    make_config,
) -> None:
    rotary_embedding = LlamaRotaryEmbedding(make_config().model_config)

    cos, sin = rotary_embedding(torch.tensor([0, 1, 2]))

    assert cos.shape == (3, 8)
    assert sin.shape == (3, 8)
    assert torch.equal(cos[0], torch.ones(8))
    assert torch.equal(sin[0], torch.zeros(8))


@pytest.mark.parametrize(
    "rope_parameters",
    [
        {"rope_theta": 500_000.0, "rope_type": "default"},
        {
            "rope_theta": 500_000.0,
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 128,
        },
    ],
    ids=["default", "llama3"],
)
def test_rotary_embedding_forward__matches_transformers(
    make_config,
    rope_parameters,
) -> None:
    config = make_config(
        max_position_embeddings=1024,
        max_context_length=1024,
        rope_parameters=rope_parameters,
    ).model_config
    positions = torch.tensor([0, 1, 127, 128, 1023])

    actual_cos, actual_sin = LlamaRotaryEmbedding(config)(positions)
    reference_cos, reference_sin = TransformersLlamaRotaryEmbedding(config)(
        torch.zeros(1, positions.numel(), config.hidden_size),
        positions.unsqueeze(0),
    )

    torch.testing.assert_close(actual_cos, reference_cos.squeeze(0))
    torch.testing.assert_close(actual_sin, reference_sin.squeeze(0))


def test_greedy_sampler_forward__selects_highest_logit() -> None:
    logits = torch.tensor([[0.0, 3.0, 1.0], [4.0, 0.0, 2.0]])

    token_ids = GreedySampler()(logits)

    assert torch.equal(token_ids, torch.tensor([1, 0]))


def test_greedy_sampler_forward__selects_across_vocabulary_shards(
    monkeypatch,
) -> None:
    sampler = GreedySampler(TensorParallelContext(size=2, rank=0))
    local_logits = torch.tensor([[0.2, 0.9], [1.2, 0.5], [5.0, 4.0]])

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)

    gathers = []

    def gather_candidates(values, gather_list, dst) -> None:
        gathers.append((values.dtype, dst))
        assert gather_list is not None
        gather_list[0].copy_(values)
        if values.dtype.is_floating_point:
            gather_list[1].copy_(torch.tensor([1.2, 5.0, 5.0]))
        else:
            gather_list[1].copy_(torch.tensor([0, 0, 1]))

    monkeypatch.setattr(torch.distributed, "gather", gather_candidates)

    # The final request ties across ranks and resolves to rank zero's lower ID.
    assert torch.equal(sampler(local_logits), torch.tensor([2, 2, 0]))
    assert gathers == [
        (torch.float32, 0),
        (torch.int64, 0),
    ]


def test_greedy_sampler_forward__nonzero_rank_returns_empty_tensor(
    monkeypatch,
) -> None:
    sampler = GreedySampler(TensorParallelContext(size=2, rank=1))
    local_logits = torch.tensor([[0.2, 0.9], [5.0, 4.0]])

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)

    gathers = []

    def gather_candidates(values, gather_list, dst) -> None:
        gathers.append((values.dtype, gather_list, dst))

    monkeypatch.setattr(torch.distributed, "gather", gather_candidates)

    assert sampler(local_logits).numel() == 0
    assert gathers == [
        (torch.float32, None, 0),
        (torch.int64, None, 0),
    ]


def test_llama_forward__writes_paged_cache_and_returns_request_logits(
    make_config,
    initialize_model,
) -> None:
    config = make_config()
    model_config = config.model_config
    model = LlamaForCausalLM(model_config)
    initialize_model(model)
    kv_cache = torch.empty(
        model_config.num_hidden_layers,
        2,
        2,
        model_config.num_key_value_heads,
        4,
        model_config.head_dim,
    )
    metadata = AttentionMetadata(
        query_start_locations=torch.tensor([0, 2, 4]),
        sequence_lengths=torch.tensor([2, 2]),
        block_tables=torch.tensor([[0], [1]]),
        slot_mapping=torch.tensor([0, 1, 4, 5]),
    )

    logits = model(
        input_ids=torch.tensor([1, 2, 3, 4]),
        positions=torch.tensor([0, 1, 0, 1]),
        kv_cache=kv_cache,
        metadata=metadata,
    )

    assert logits.shape == (2, model_config.vocab_size)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(kv_cache[:, :, :, :, :2]).all()


def test_llama_forward__decode_matches_full_prefill_and_writes_next_slot(
    make_config,
    initialize_model,
) -> None:
    config = make_config()
    model_config = config.model_config
    model = LlamaForCausalLM(model_config)
    initialize_model(model)
    kv_cache = torch.empty(
        model_config.num_hidden_layers,
        1,
        2,
        model_config.num_key_value_heads,
        4,
        model_config.head_dim,
    )
    block_tables = torch.tensor([[0]])

    model(
        input_ids=torch.tensor([1, 2, 3]),
        positions=torch.tensor([0, 1, 2]),
        kv_cache=kv_cache,
        metadata=AttentionMetadata(
            query_start_locations=torch.tensor([0, 3]),
            sequence_lengths=torch.tensor([3]),
            block_tables=block_tables,
            slot_mapping=torch.tensor([0, 1, 2]),
        ),
    )
    logits = model(
        input_ids=torch.tensor([4]),
        positions=torch.tensor([3]),
        kv_cache=kv_cache,
        metadata=AttentionMetadata(
            query_start_locations=torch.tensor([0, 1]),
            sequence_lengths=torch.tensor([4]),
            block_tables=block_tables,
            slot_mapping=torch.tensor([3]),
            is_all_decode=True,
        ),
    )

    full_prefill_cache = torch.empty_like(kv_cache)
    full_prefill_logits = model(
        input_ids=torch.tensor([1, 2, 3, 4]),
        positions=torch.tensor([0, 1, 2, 3]),
        kv_cache=full_prefill_cache,
        metadata=AttentionMetadata(
            query_start_locations=torch.tensor([0, 4]),
            sequence_lengths=torch.tensor([4]),
            block_tables=block_tables,
            slot_mapping=torch.tensor([0, 1, 2, 3]),
        ),
    )

    assert logits.shape == (1, model_config.vocab_size)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(kv_cache[:, 0, :, :, 3]).all()
    assert torch.allclose(logits, full_prefill_logits, atol=1e-5, rtol=1e-5)
