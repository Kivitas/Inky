"""MultiLatentAttention / LatentKV cache equivalence, and the hybrid and ultra_sparse_jepa presets.

Covers: prefill vs cached decode (global and windowed, chunked prefill, LatentKV truncate, the writable alias),
S=1 edge cases, decode at the 131072-position offset through RoPE, the 1:N layer pattern and its validation,
preset shapes and parameters, and a 128k-context config built with tiny dimensions.

Run with: python -B -m pytest tests/test_mla_hybrid_presets.py -q -p no:cacheprovider
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inky import InkyConfig, InkyModel  # noqa: E402
from inky.config import hybrid_layer_pattern, parse_hybrid_ratio  # noqa: E402
from inky.layers import LatentKV, MultiLatentAttention, RotaryEmbedding  # noqa: E402

MAX_POS = 131072
ROPE_THETA = 2000000.0


def tiny_config(**overrides) -> InkyConfig:
    kwargs = dict(
        hidden_size=64, num_attention_heads=4, qk_nope_head_dim=12, qk_rope_head_dim=4, v_head_dim=16,
        q_lora_rank=32, kv_lora_rank=24, intermediate_size=96, vocab_size=512,
        max_position_embeddings=64, rope_theta=ROPE_THETA,
        scratch_open_id=508, scratch_sep_id=509, scratch_close_id=510, eos_token_id=1, pad_token_id=1,
    )
    kwargs.update(overrides)
    return InkyConfig(**kwargs)


def make_attn(cfg: InkyConfig, seed: int = 0) -> MultiLatentAttention:
    torch.manual_seed(seed)
    return MultiLatentAttention(cfg).eval()


def make_rope(cfg: InkyConfig) -> RotaryEmbedding:
    return RotaryEmbedding(cfg.qk_rope_head_dim, cfg.max_position_embeddings, cfg.rope_theta)


# ---------------------------------------------------------------- 1. cache equivalence

@pytest.mark.parametrize("cfg_kwargs", [
    {},
    {"qk_norm": True, "qk_norm_mode": "head"},
    {"qk_norm": True, "qk_norm_mode": "latent", "attention_gate": True},
])
@pytest.mark.parametrize("window", [None, 1, 4, 100])
def test_token_by_token_decode_matches_full_prefill(cfg_kwargs, window):
    cfg = tiny_config(**cfg_kwargs)
    attn, rope = make_attn(cfg), make_rope(cfg)
    T, k = 20, 7
    x = torch.randn(2, T, cfg.hidden_size, generator=torch.Generator().manual_seed(1))
    cos, sin = rope(0, T)
    with torch.no_grad():
        full, _ = attn(x, cos, sin, window=window)
        out, present = attn(x[:, :k], cos[:k], sin[:k], window=window)
        steps = [out]
        for t in range(k, T):
            out, present = attn(x[:, t:t + 1], cos[t:t + 1], sin[t:t + 1], past=present, window=window)
            steps.append(out)
    assert present.length == T
    assert torch.allclose(full, torch.cat(steps, dim=1), atol=1e-5)


@pytest.mark.parametrize("window", [None, 3, 8])
def test_chunked_prefill_matches_full_prefill(window):
    cfg = tiny_config(qk_norm=True, qk_norm_mode="head")
    attn, rope = make_attn(cfg), make_rope(cfg)
    x = torch.randn(2, 20, cfg.hidden_size)
    cos, sin = rope(0, 20)
    with torch.no_grad():
        full, _ = attn(x, cos, sin, window=window)
        o1, p = attn(x[:, :5], cos[:5], sin[:5], window=window)
        o2, p = attn(x[:, 5:12], cos[5:12], sin[5:12], past=p, window=window)
        o3, p = attn(x[:, 12:], cos[12:], sin[12:], past=p, window=window)
    assert torch.allclose(full, torch.cat([o1, o2, o3], dim=1), atol=1e-5)
    assert p.length == 20


def test_truncate_then_continue_matches_and_keeps_original_entry():
    cfg = tiny_config()
    attn, rope = make_attn(cfg), make_rope(cfg)
    x = torch.randn(1, 14, cfg.hidden_size)
    cos, sin = rope(0, 14)
    with torch.no_grad():
        full, _ = attn(x, cos, sin)
        _, present = attn(x[:, :12], cos[:12], sin[:12])
        snapshot = (present[0].clone(), present[1].clone())
        rolled = present.truncate(6)
        assert isinstance(rolled, LatentKV) and rolled.length == 6
        out, grown = attn(x[:, 6:], cos[6:], sin[6:], past=rolled)
        assert grown.length == 14
        assert torch.allclose(full[:, 6:], out, atol=1e-5)
        # Appending to the truncated view copies, so the entry it was cut from is unchanged.
        assert present.length == 12
        assert torch.equal(present[0], snapshot[0]) and torch.equal(present[1], snapshot[1])


def test_truncate_rejects_out_of_range_lengths():
    cfg = tiny_config()
    attn, rope = make_attn(cfg), make_rope(cfg)
    cos, sin = rope(0, 4)
    with torch.no_grad():
        _, present = attn(torch.randn(1, 4, cfg.hidden_size), cos, sin)
    with pytest.raises(ValueError):
        present.truncate(5)
    with pytest.raises(ValueError):
        present.truncate(-1)
    assert present.truncate(0).length == 0


def test_writable_alias_append_leaves_the_source_view_unchanged():
    cfg = tiny_config()
    attn, rope = make_attn(cfg), make_rope(cfg)
    cos, sin = rope(0, 13)
    with torch.no_grad():
        _, present = attn(torch.randn(1, 12, cfg.hidden_size), cos[:12], sin[:12])
        before = (present[0].clone(), present[1].clone())
        _, extended = attn(torch.randn(1, 1, cfg.hidden_size), cos[12:13], sin[12:13],
                           past=present.alias_writable())
    assert extended.length == 13
    assert present.length == 12
    assert torch.equal(present[0], before[0]) and torch.equal(present[1], before[1])


def test_explicit_causal_mask_on_single_token_decode_matches_default():
    cfg = tiny_config()
    attn, rope = make_attn(cfg), make_rope(cfg)
    cos, sin = rope(0, 13)
    with torch.no_grad():
        _, present = attn(torch.randn(2, 12, cfg.hidden_size), cos[:12], sin[:12])
        x = torch.randn(2, 1, cfg.hidden_size)
        plain, _ = attn(x, cos[12:13], sin[12:13], past=present)
        masked, _ = attn(x, cos[12:13], sin[12:13], past=present, attn_mask=torch.ones(2, 1, 13, dtype=torch.bool))
    assert torch.allclose(plain, masked, atol=1e-5)


def test_single_token_prefill_and_zero_length_past():
    cfg = tiny_config()
    attn, rope = make_attn(cfg), make_rope(cfg)
    cos, sin = rope(0, 2)
    x = torch.randn(1, 2, cfg.hidden_size)
    with torch.no_grad():
        full, _ = attn(x, cos, sin)
        first, p = attn(x[:, :1], cos[:1], sin[:1])           # S=1 with no past
        empty = p.truncate(0)
        # Against a zero-length entry the token sees only itself, i.e. the same as a fresh one-token prefill.
        second, p2 = attn(x[:, 1:], cos[1:2], sin[1:2], past=empty)
        alone, _ = attn(x[:, 1:], cos[1:2], sin[1:2])
    assert torch.allclose(full[:, :1], first, atol=1e-5)
    assert torch.allclose(alone, second, atol=1e-5)
    assert p2.length == 1


def test_window_must_be_a_positive_int():
    cfg = tiny_config()
    attn, rope = make_attn(cfg), make_rope(cfg)
    cos, sin = rope(0, 4)
    x = torch.randn(1, 4, cfg.hidden_size)
    for bad in (0, -1, True, 2.0):
        with pytest.raises(ValueError, match="window"):
            attn(x, cos, sin, window=bad)


def test_decode_at_131072_offset_matches_up_projected_attention():
    """A single decode step at absolute position 131071 (RoPE offset near the 128k limit) agrees with the
    up-projected reference path. The cache is random latents, so only the attention arithmetic is exercised."""
    cfg = tiny_config(max_position_embeddings=MAX_POS, qk_rope_head_dim=8)
    attn = make_attn(cfg)
    rope = RotaryEmbedding(cfg.qk_rope_head_dim, MAX_POS, ROPE_THETA)
    T = MAX_POS - 1
    gen = torch.Generator().manual_seed(3)
    past = LatentKV(torch.randn(1, T, cfg.kv_lora_rank, generator=gen),
                    torch.randn(1, 1, T, cfg.qk_rope_head_dim, generator=gen), T)
    x = torch.randn(1, 1, cfg.hidden_size, generator=gen)
    with torch.no_grad():
        cos, sin = rope(T, 1)
        out, present = attn(x, cos, sin, past=past)
        assert present.length == MAX_POS
        q = attn.q_b_proj(attn.q_a_norm(attn.q_a_proj(x))).view(1, 1, cfg.num_attention_heads, -1).transpose(1, 2)
        q_nope, q_pe = attn._split_q(q, cos, sin)
        ref = attn._full_attention(q_nope, q_pe, present[0], present[1], T)
        ref = attn.o_proj(ref.transpose(1, 2).reshape(1, 1, -1))
    assert torch.allclose(out, ref, atol=1e-4)


def test_windowed_decode_at_131072_offset_uses_only_the_last_window():
    cfg = tiny_config(max_position_embeddings=MAX_POS, qk_rope_head_dim=8)
    attn = make_attn(cfg)
    rope = RotaryEmbedding(cfg.qk_rope_head_dim, MAX_POS, ROPE_THETA)
    T, window = MAX_POS - 1, 16
    gen = torch.Generator().manual_seed(4)
    c = torch.randn(1, T, cfg.kv_lora_rank, generator=gen)
    kpe = torch.randn(1, 1, T, cfg.qk_rope_head_dim, generator=gen)
    x = torch.randn(1, 1, cfg.hidden_size, generator=gen)
    with torch.no_grad():
        cos, sin = rope(T, 1)
        windowed, _ = attn(x, cos, sin, past=LatentKV(c, kpe, T), window=window)
        # Keys before the window are replaced with noise: the windowed result must not move.
        c2, kpe2 = c.clone(), kpe.clone()
        c2[:, :T - window + 1] = 1e3
        kpe2[:, :, :T - window + 1] = -1e3
        again, _ = attn(x, cos, sin, past=LatentKV(c2, kpe2, T), window=window)
    assert torch.allclose(windowed, again, atol=1e-5)


# ---------------------------------------------------------------- 2. layer pattern helpers

@pytest.mark.parametrize("n", [1, 2, 3, 5, 7, 12])
def test_hybrid_layer_pattern_is_n_linear_then_attention(n):
    pattern = hybrid_layer_pattern(f"1:{n}")
    assert pattern == ("linear",) * n + ("attention",)
    assert parse_hybrid_ratio(f"1:{n}") == n


@pytest.mark.parametrize("bad", ["1:0", "1:-3", "1:03", "1:", "1:x", "3:1", "1:3 ", " 1:3", "1:3.0", "1/3", "", 3, None])
def test_invalid_ratios_raise_value_error(bad):
    with pytest.raises(ValueError):
        parse_hybrid_ratio(bad)
    with pytest.raises(ValueError):
        hybrid_layer_pattern(bad)
    with pytest.raises(ValueError):
        InkyConfig.hybrid_linear_128k(bad)


# ---------------------------------------------------------------- 3. preset shapes and parameters

@pytest.mark.parametrize("ratio, layers, loops", [("1:3", 4, 5), ("1:7", 8, 3), ("1:5", 6, 3), ("1:1", 2, 3)])
def test_hybrid_preset_shapes(ratio, layers, loops):
    cfg = InkyConfig.hybrid_linear_128k(ratio)
    assert cfg.max_position_embeddings == MAX_POS
    assert cfg.rope_theta == ROPE_THETA
    assert cfg.attention_type == "mla"
    assert cfg.linear_mixer_type == "gated_deltanet"
    assert cfg.num_recurrent_layers == layers
    assert cfg.ssm_mixer_layers == tuple(range(layers - 1))
    assert cfg.max_recurrent_loops == loops
    assert cfg.min_recurrent_loops == 2
    assert cfg.layer_pattern == hybrid_layer_pattern(ratio)
    assert cfg.layer_ratio == ratio


def test_hybrid_preset_loop_count_can_be_overridden_and_is_validated():
    assert InkyConfig.hybrid_linear_128k("1:3", max_recurrent_loops=7).max_recurrent_loops == 7
    with pytest.raises(ValueError, match="min_recurrent_loops"):
        InkyConfig.hybrid_linear_128k("1:3", max_recurrent_loops=1)


def test_hybrid_preset_accepts_consistent_layout_overrides_and_rejects_conflicting_ones():
    cfg = InkyConfig.hybrid_linear_128k("1:3", num_recurrent_layers=4, ssm_mixer_layers=[0, 1, 2], attention_type="mla")
    assert cfg.ssm_mixer_layers == (0, 1, 2)
    with pytest.raises(ValueError, match="num_recurrent_layers"):
        InkyConfig.hybrid_linear_128k("1:3", num_recurrent_layers=8)
    with pytest.raises(ValueError, match="ssm_mixer_layers"):
        InkyConfig.hybrid_linear_128k("1:3", ssm_mixer_layers=(0, 1))
    with pytest.raises(ValueError, match="attention_type"):
        InkyConfig.hybrid_linear_128k("1:3", attention_type="gqa")


def test_presets_reject_unknown_field_names():
    with pytest.raises(ValueError, match="num_recurent_layers"):
        InkyConfig.hybrid_linear_128k("1:3", num_recurent_layers=4)
    with pytest.raises(ValueError, match="bogus_field"):
        InkyConfig.ultra_sparse_jepa(bogus_field=1)


def test_ultra_sparse_jepa_preset_shape_and_pattern():
    cfg = InkyConfig.ultra_sparse_jepa()
    assert cfg.num_recurrent_layers == 4
    assert cfg.ssm_mixer_layers == (0, 1, 2)
    assert cfg.layer_pattern == ("linear", "linear", "linear", "attention")
    assert cfg.layer_ratio == "1:3"
    assert cfg.max_recurrent_loops == 10
    assert cfg.num_routed_experts == 32 and cfg.num_active_routed == 2 and cfg.num_shared_experts == 1
    assert cfg.enable_memory_bank and cfg.enable_jepa
    assert InkyConfig.ultra_sparse_jepa(num_routed_experts=8).num_routed_experts == 8


def test_layer_pattern_and_ratio_for_plain_configs():
    plain = tiny_config()
    assert plain.layer_pattern == ("attention", "attention")
    assert plain.layer_ratio is None
    mixed = tiny_config(num_recurrent_layers=3, ssm_mixer_layers=(0, 2))
    assert mixed.layer_pattern == ("linear", "attention", "linear")
    assert mixed.layer_ratio == "1:2"         # counts only: one attention layer, two linear layers
    assert tiny_config(num_recurrent_layers=2, ssm_mixer_layers=(0, 1)).layer_ratio is None   # no attention layer
    assert tiny_config(num_recurrent_layers=2, ssm_mixer_layers=(0,)).layer_ratio == "1:1"


# ---------------------------------------------------------------- 4. 128k config with tiny dimensions

def test_hybrid_128k_model_constructs_with_tiny_dims_without_large_tensors():
    cfg = InkyConfig.hybrid_linear_128k(
        "1:3", hidden_size=64, num_attention_heads=4, qk_nope_head_dim=12, qk_rope_head_dim=4, v_head_dim=16,
        q_lora_rank=32, kv_lora_rank=24, intermediate_size=96, vocab_size=512, ssm_state_dim=16,
        num_routed_experts=4, num_active_routed=2, scratch_open_id=508, scratch_sep_id=509, scratch_close_id=510,
        eos_token_id=1, pad_token_id=1,
    )
    torch.manual_seed(0)
    model = InkyModel(cfg).eval()
    assert model.rope.cos.shape == (MAX_POS, 4)            # the only position-indexed table: [131072, rope_dim]
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 2_000_000
    ids = torch.randint(2, 500, (1, 6))
    with torch.no_grad():
        out = model(ids, use_cache=True)
    assert out.logits.shape == (1, 6, cfg.vocab_size)
    assert out.past is not None and out.past.seq_len == 6
    # A short prefill allocates buffers for the tokens it holds, not for the whole 128k window.
    entries = [e for e in out.past.pre + out.past.post if isinstance(e, LatentKV)]
    assert entries and all(e.capacity == e.length == 6 for e in entries)
