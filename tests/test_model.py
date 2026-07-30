import torch
from torch import nn

from paged_inference.kernel.paged_attention import AttentionMetadata
from paged_inference.model.layers import LlamaRotaryEmbedding, Sampler
from paged_inference.model.llama import LlamaForCausalLM


def test_initializes_llama_module_dimensions(make_config) -> None:
    model = LlamaForCausalLM(make_config().model_config)

    assert model.embed_tokens.weight.shape == (128, 32)
    assert len(model.layers) == 2
    assert isinstance(model.norm, nn.RMSNorm)
    assert model.lm_head.weight.shape == (128, 32)
    assert model.lm_head.weight is model.embed_tokens.weight

    layer = model.layers[0]
    assert layer.self_attn.q_proj.weight.shape == (32, 32)
    assert layer.self_attn.k_proj.weight.shape == (16, 32)
    assert layer.self_attn.v_proj.weight.shape == (16, 32)
    assert layer.self_attn.o_proj.weight.shape == (32, 32)
    assert layer.self_attn.num_key_value_groups == 2

    assert layer.mlp.gate_proj.weight.shape == (64, 32)
    assert layer.mlp.up_proj.weight.shape == (64, 32)
    assert layer.mlp.down_proj.weight.shape == (32, 64)
    assert isinstance(layer.mlp.act_fn, nn.SiLU)


def test_rotary_embedding_returns_one_and_zero_at_position_zero(
    make_config,
) -> None:
    rotary_embedding = LlamaRotaryEmbedding(make_config().model_config)

    cos, sin = rotary_embedding(torch.tensor([0, 1, 2]))

    assert cos.shape == (3, 8)
    assert sin.shape == (3, 8)
    assert torch.equal(cos[0], torch.ones(8))
    assert torch.equal(sin[0], torch.zeros(8))


def test_sampler_supports_greedy_decoding() -> None:
    logits = torch.tensor([[0.0, 3.0, 1.0], [4.0, 0.0, 2.0]])

    token_ids = Sampler()(logits, torch.zeros(2))

    assert torch.equal(token_ids, torch.tensor([1, 0]))


def test_model_forward_writes_paged_cache_and_returns_request_logits(
    make_config,
) -> None:
    config = make_config()
    model_config = config.model_config
    model = LlamaForCausalLM(model_config)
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


def test_model_decode_reads_prefill_cache_and_writes_next_slot(
    make_config,
) -> None:
    config = make_config()
    model_config = config.model_config
    model = LlamaForCausalLM(model_config)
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
