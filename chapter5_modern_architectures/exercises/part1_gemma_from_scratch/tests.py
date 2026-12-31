"""Tests for [5.1] Gemma from Scratch.

Every test takes the learner's function or class. The oracles are independent of the lesson: hand-worked
numbers, explicit loops, or the Hugging Face implementation of Gemma 3 (and of Llama) built at a tiny size from
a random configuration, so that no test needs a download.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Callable

import torch as t
import torch.nn as nn

LOCAL, GLOBAL = "sliding_attention", "full_attention"


# ---------------------------------------------------------------------------------------------------------------
# Oracles
# ---------------------------------------------------------------------------------------------------------------


def _randomise(module: nn.Module, seed: int = 0, std: float = 0.4) -> nn.Module:
    """Give every parameter distinct random values, so that no weight can be forgotten without a visible effect."""
    generator = t.Generator().manual_seed(seed)
    with t.no_grad():
        for p in module.parameters():
            p.copy_(std * t.randn(p.shape, generator=generator))
    return module


def _hf_gemma3(cfg, seed: int = 0):
    """A random Hugging Face Gemma 3 with the shape of `cfg`, in float32."""
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    config = Gemma3TextConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        layer_types=list(cfg.layer_types),
        sliding_window=cfg.sliding_window,
        query_pre_attn_scalar=int(cfg.query_pre_attn_scalar),
        rms_norm_eps=cfg.rms_norm_eps,
        max_position_embeddings=256,
        rope_parameters={
            "full_attention": {"rope_type": "default", "rope_theta": cfg.rope_theta},
            "sliding_attention": {"rope_type": "default", "rope_theta": cfg.rope_local_theta},
        },
    )
    return _randomise(Gemma3ForCausalLM(config), seed).eval()


def _hf_llama(cfg, seed: int = 0):
    """A random Hugging Face Llama with the shape of `cfg` (ignoring Gemma-only settings), in float32."""
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        rms_norm_eps=1e-5,
        max_position_embeddings=256,
        rope_parameters={"rope_type": "default", "rope_theta": 100000.0},
        tie_word_embeddings=True,
        hidden_act="silu",
    )
    return _randomise(LlamaForCausalLM(config), seed).eval()


def _hf_key_to_local(key: str, sandwich: bool = True) -> str | None:
    """The test's own key map (the learner writes theirs in `hf_to_local_key`)."""
    if key == "lm_head.weight":
        return None
    table = {
        "model.embed_tokens.weight": "embed.weight",
        "model.norm.weight": "final_norm.weight",
    }
    if key in table:
        return table[key]
    _, _, index, *rest = key.split(".")
    rest = ".".join(rest)
    renames = {
        "input_layernorm.weight": "pre_attn_norm.weight",
        "post_attention_layernorm.weight": "post_attn_norm.weight" if sandwich else "pre_mlp_norm.weight",
        "pre_feedforward_layernorm.weight": "pre_mlp_norm.weight",
        "post_feedforward_layernorm.weight": "post_mlp_norm.weight",
    }
    rest = renames.get(rest, rest.replace("self_attn.", "attn."))
    return f"blocks.{index}.{rest}"


def _load_from_hf(model: nn.Module, hf_model: nn.Module, sandwich: bool = True) -> nn.Module:
    """Copy a Hugging Face model's weights into the learner's model, with the test's own key map."""
    state = {}
    for key, value in hf_model.state_dict().items():
        local = _hf_key_to_local(key, sandwich)
        if local is not None:
            state[local] = value.clone()
    model.load_state_dict(state, strict=False)
    return model


def _tiny_config(config_class, **changes):
    """Four heads over two KV heads, head size 8, six layers in the 5:1 pattern, a window of 4."""
    cfg = config_class(
        vocab_size=29,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=[LOCAL] * 5 + [GLOBAL],
        sliding_window=4,
        query_pre_attn_scalar=8.0,
    )
    return replace(cfg, **changes)


def _ids(seed: int = 0, batch: int = 2, length: int = 11, vocab: int = 29) -> t.Tensor:
    return t.randint(0, vocab, (batch, length), generator=t.Generator().manual_seed(seed))


# ---------------------------------------------------------------------------------------------------------------
# Part 1: primitives
# ---------------------------------------------------------------------------------------------------------------


def test_gemma_rms_norm(GemmaRMSNorm: Callable):
    # A hand-worked example: [1, 2, 3, 4] has mean square 7.5, so rms = sqrt(7.5) = 2.7386.
    norm = GemmaRMSNorm(4, eps=0.0)
    out = norm(t.tensor([[1.0, 2.0, 3.0, 4.0]]))
    expected = t.tensor([[1.0, 2.0, 3.0, 4.0]]) / math.sqrt(7.5)
    assert t.allclose(out, expected, atol=1e-6), f"With weight 0, [1, 2, 3, 4] should become {expected.tolist()}, got {out.tolist()}"
    assert abs(out.pow(2).mean().item() - 1.0) < 1e-5, "The normalised vector should have mean square 1 (so don't subtract the mean)"
    # A shifted vector: subtracting the mean (LayerNorm) would give a different answer
    shifted = norm(t.tensor([[11.0, 12.0, 13.0, 14.0]]))
    assert not t.allclose(shifted, norm(t.tensor([[1.0, 2.0, 3.0, 4.0]])), atol=1e-2), "RMSNorm does not remove the mean"
    # The learned scale is 1 + weight
    norm.weight.data = t.tensor([1.0, -1.0, 0.0, 2.0])
    out = norm(t.tensor([[1.0, 2.0, 3.0, 4.0]]))
    assert t.allclose(out, expected * t.tensor([2.0, 0.0, 1.0, 3.0]), atol=1e-6), "The scale should be (1 + weight)"
    # Oracle: Hugging Face's implementation, on random data
    from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm

    generator = t.Generator().manual_seed(0)
    x = t.randn(3, 5, 8, generator=generator)
    weight = t.randn(8, generator=generator)
    mine, theirs = GemmaRMSNorm(8, eps=1e-6), Gemma3RMSNorm(8, eps=1e-6)
    mine.weight.data, theirs.weight.data = weight.clone(), weight.clone()
    assert t.allclose(mine(x), theirs(x), atol=1e-6), "Should match Hugging Face's Gemma3RMSNorm"
    # bf16 in, bf16 out, with the arithmetic done in float32 (a bf16 mean of squares loses digits)
    big = (3.0 * x).to(t.bfloat16)
    out = mine(big)
    assert out.dtype == t.bfloat16, f"The output should have the input's dtype, got {out.dtype}"
    assert t.allclose(out.float(), theirs(big).float(), atol=1e-3), "The bfloat16 result should match Hugging Face's"
    # The Llama form (offset=False) multiplies by the weight itself
    llama = GemmaRMSNorm(4, eps=0.0, offset=False)
    assert t.allclose(llama.weight, t.ones(4)), "Without the offset, the weight starts at 1"
    llama.weight.data = t.tensor([1.0, -1.0, 0.0, 2.0])
    assert t.allclose(llama(t.tensor([[1.0, 2.0, 3.0, 4.0]])), expected * t.tensor([1.0, -1.0, 0.0, 2.0]), atol=1e-6)
    print("All tests in `test_gemma_rms_norm` passed!")


def test_build_rope_cache(build_rope_cache: Callable):
    positions = t.arange(5)
    cos, sin = build_rope_cache(positions, 4, 100.0)
    assert cos.shape == (5, 4) and sin.shape == (5, 4), f"Expected (positions, head_dim) = (5, 4), got {tuple(cos.shape)}"
    assert t.allclose(cos[0], t.ones(4)) and t.allclose(sin[0], t.zeros(4)), "Position 0 should not rotate anything"
    # Hand-worked: head_dim 4 has two frequencies, theta^0 = 1 and theta^(-2/4) = 0.1
    assert abs(cos[2, 0].item() - math.cos(2.0)) < 1e-6 and abs(sin[2, 0].item() - math.sin(2.0)) < 1e-6, "Frequency 0 is 1 rad per position"
    assert abs(cos[2, 1].item() - math.cos(0.2)) < 1e-6 and abs(sin[2, 1].item() - math.sin(0.2)) < 1e-6, "Frequency 1 is theta^(-2/4) = 0.1"
    # Split-half layout: the second half of the vector repeats the first half's angles
    assert t.allclose(cos[:, :2], cos[:, 2:]) and t.allclose(sin[:, :2], sin[:, 2:]), "Columns d/2 .. d should repeat columns 0 .. d/2"
    # Positions need not start at 0 (that is what the KV cache needs)
    cos_late, _ = build_rope_cache(t.arange(3, 5), 4, 100.0)
    assert t.allclose(cos_late, cos[3:5]), "The table for positions 3 and 4 should equal rows 3 and 4 of the full table"
    # Oracle: Hugging Face's rotary embedding for a Gemma 3 layer
    from transformers import Gemma3TextConfig
    from transformers.models.gemma3.modeling_gemma3 import Gemma3RotaryEmbedding

    config = Gemma3TextConfig(
        hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_hidden_layers=2,
        layer_types=[LOCAL, GLOBAL], sliding_window=4, vocab_size=10, intermediate_size=8,
        rope_parameters={"full_attention": {"rope_type": "default", "rope_theta": 1e6},
                         "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}},
    )
    rotary = Gemma3RotaryEmbedding(config)
    pos = t.arange(7)
    for kind, theta in ((GLOBAL, 1e6), (LOCAL, 1e4)):
        want_cos, want_sin = rotary(t.zeros(1, 7, 32), pos[None], kind)
        got_cos, got_sin = build_rope_cache(pos, 16, theta)
        assert t.allclose(got_cos, want_cos[0], atol=1e-5) and t.allclose(got_sin, want_sin[0], atol=1e-5), f"Should match Hugging Face for theta={theta}"
    print("All tests in `test_build_rope_cache` passed!")


def test_rotate_half(rotate_half: Callable):
    out = rotate_half(t.tensor([1.0, 2.0, 3.0, 4.0]))
    assert out.tolist() == [-3.0, -4.0, 1.0, 2.0], f"[1, 2, 3, 4] should become [-3, -4, 1, 2], got {out.tolist()}"
    x = t.randn(2, 3, 8)
    assert t.allclose(rotate_half(rotate_half(x)), -x), "Rotating twice by 90 degrees should negate the vector"
    print("All tests in `test_rotate_half` passed!")


def test_apply_rope(apply_rope: Callable, build_rope_cache: Callable):
    generator = t.Generator().manual_seed(0)
    x = t.randn(2, 3, 5, 8, generator=generator)  # batch, heads, positions, head_dim
    cos, sin = build_rope_cache(t.arange(5), 8, 10000.0)
    out = apply_rope(x, cos, sin)
    assert out.shape == x.shape, f"The shape should not change, got {tuple(out.shape)}"
    assert t.allclose(out[:, :, 0], x[:, :, 0]), "Position 0 should be unchanged"
    assert t.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-5), "A rotation should not change a vector's length"
    # A hand-worked pair: head_dim 2, one frequency of 1 rad per position. (1, 0) at position 1 becomes (cos 1, sin 1).
    c, s = build_rope_cache(t.arange(2), 2, 10000.0)
    pair = apply_rope(t.tensor([[[1.0, 0.0], [1.0, 0.0]]]), c, s)
    assert t.allclose(pair[0, 1], t.tensor([math.cos(1.0), math.sin(1.0)]), atol=1e-6), "(1, 0) at position 1 should become (cos 1, sin 1)"
    # Relative position: the dot product of a query at m and a key at n depends only on m - n
    q, k = t.randn(8, generator=generator), t.randn(8, generator=generator)
    cos, sin = build_rope_cache(t.arange(120), 8, 10000.0)

    def score(m: int, n: int) -> float:
        qm = apply_rope(q[None, None, None], cos[m : m + 1], sin[m : m + 1])
        kn = apply_rope(k[None, None, None], cos[n : n + 1], sin[n : n + 1])
        return (qm * kn).sum().item()

    assert abs(score(5, 2) - score(105, 102)) < 1e-3, "Shifting both positions by the same amount should not change the score"
    assert abs(score(5, 2) - score(5, 3)) > 1e-3, "Changing the distance should change the score"
    # Oracle: Hugging Face's function
    from transformers.models.gemma3.modeling_gemma3 import apply_rotary_pos_emb

    want, _ = apply_rotary_pos_emb(x, x, cos[None, :5], sin[None, :5])
    assert t.allclose(apply_rope(x, cos[:5], sin[:5]), want, atol=1e-5), "Should match Hugging Face's apply_rotary_pos_emb"
    print("All tests in `test_apply_rope` passed!")


def test_repeat_kv(repeat_kv: Callable):
    x = t.arange(2 * 3 * 4 * 2, dtype=t.float32).reshape(2, 3, 4, 2)  # batch, kv_heads, positions, head_dim
    out = repeat_kv(x, 2)
    assert out.shape == (2, 6, 4, 2), f"Expected (2, 6, 4, 2), got {tuple(out.shape)}"
    # Query heads 0 and 1 read KV head 0, heads 2 and 3 read KV head 1: each KV head is repeated next to itself
    for head in range(6):
        assert t.equal(out[:, head], x[:, head // 2]), f"Query head {head} should read KV head {head // 2}"
    assert t.equal(repeat_kv(x, 1), x), "With one query head per KV head, nothing changes"
    print("All tests in `test_repeat_kv` passed!")


def test_build_causal_attention_mask(build_causal_attention_mask: Callable):
    mask = build_causal_attention_mask(4, 4)
    assert mask.dtype == t.bool and mask.shape == (4, 4), f"Expected a (4, 4) bool mask, got {mask.dtype} {tuple(mask.shape)}"
    assert t.equal(mask, t.tril(t.ones(4, 4, dtype=t.bool))), "Without a window this is the usual lower-triangular mask"
    # A window of 2: each position sees itself and one token before it
    expected = t.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=t.bool)
    assert t.equal(build_causal_attention_mask(4, 4, sliding_window=2), expected), "A window of 2 keeps the position itself and 1 token before it"
    # With a cache: 3 tokens already seen, 2 new ones, a window of 3
    expected = t.tensor([[0, 1, 1, 1, 0], [0, 0, 1, 1, 1]], dtype=t.bool)
    got = build_causal_attention_mask(2, 5, sliding_window=3)
    assert t.equal(got, expected), f"Two new tokens after 3 cached ones should see\n{expected.int()}\ngot\n{got.int()}"
    # A window longer than the sequence changes nothing
    assert t.equal(build_causal_attention_mask(4, 4, sliding_window=10), mask), "A window that is longer than the sequence is the plain causal mask"
    print("All tests in `test_build_causal_attention_mask` passed!")


def test_gemma_mlp(GemmaMLP: Callable, GemmaConfig: Callable):
    cfg = _tiny_config(GemmaConfig)
    mlp = _randomise(GemmaMLP(cfg), 1)
    x = t.randn(2, 3, cfg.hidden_size, generator=t.Generator().manual_seed(2))
    from transformers import Gemma3TextConfig
    from transformers.models.gemma3.modeling_gemma3 import Gemma3MLP

    reference = Gemma3MLP(Gemma3TextConfig(hidden_size=16, intermediate_size=24, hidden_activation="gelu_pytorch_tanh"))
    reference.load_state_dict({k: v.clone() for k, v in mlp.state_dict().items()})
    assert t.allclose(mlp(x), reference(x), atol=1e-5), "Should match Hugging Face's Gemma3MLP: down(gelu_tanh(gate(x)) * up(x))"
    # The gate goes through the activation and the up projection does not
    assert not t.allclose(mlp(x), mlp.down_proj(mlp.act(mlp.up_proj(x)) * mlp.gate_proj(x)), atol=1e-4), "Gate and up are not interchangeable"
    # Llama's version has the same wiring with SiLU in place of GELU
    silu = _randomise(GemmaMLP(replace(cfg, hidden_act="silu")), 1)
    assert t.allclose(silu(x), silu.down_proj(nn.functional.silu(silu.gate_proj(x)) * silu.up_proj(x)), atol=1e-5), "hidden_act='silu' should use SiLU"
    print("All tests in `test_gemma_mlp` passed!")


def _attention_oracle(attn: nn.Module, cfg, x, cos, sin, mask, past=None):
    """Attention with explicit loops over query heads and positions, from the module's own weights."""
    b, s, _ = x.shape
    H, K, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim

    def rope(v, c, sn):
        h = D // 2
        return v * c + t.cat((-v[..., h:], v[..., :h]), dim=-1) * sn

    def rms(v, norm):
        if cfg.qk_norm:
            vf = v.float()
            vf = vf * t.rsqrt(vf.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)
            return vf * (1.0 + norm.weight.float()) if cfg.norm_offset else vf * norm.weight.float()
        return v

    q = attn.q_proj(x).view(b, s, H, D)
    k = attn.k_proj(x).view(b, s, K, D)
    v = attn.v_proj(x).view(b, s, K, D)
    outputs = t.zeros(b, s, H, D)
    q = t.stack([rope(rms(q[:, :, h], attn.q_norm), cos, sin) for h in range(H)], dim=2)
    k = t.stack([rope(rms(k[:, :, g], attn.k_norm), cos, sin) for g in range(K)], dim=2)
    if past is not None:
        k = t.cat([past[0].transpose(1, 2), k], dim=1)
        v = t.cat([past[1].transpose(1, 2), v], dim=1)
    n_keys = k.shape[1]
    for h in range(H):
        g = h // (H // K)
        scores = t.einsum("bqd,bkd->bqk", q[:, :, h], k[:, :, g]) * cfg.query_pre_attn_scalar**-0.5
        scores = scores.masked_fill(~mask[None, :, :n_keys], float("-inf"))
        outputs[:, :, h] = t.einsum("bqk,bkd->bqd", scores.softmax(-1), v[:, :, g])
    return attn.o_proj(outputs.reshape(b, s, H * D))


def test_gemma_attention(GemmaAttention: Callable, GemmaConfig: Callable, build_rope_cache: Callable, build_causal_attention_mask: Callable):
    cfg = _tiny_config(GemmaConfig)
    attn = _randomise(GemmaAttention(cfg), 3).eval()
    generator = t.Generator().manual_seed(4)
    x = t.randn(2, 6, cfg.hidden_size, generator=generator)
    cos, sin = build_rope_cache(t.arange(6), cfg.head_dim, 10000.0)
    mask = build_causal_attention_mask(6, 6, cfg.sliding_window)
    with t.no_grad():
        out, (k, v) = attn(x, cos, sin, mask)
        assert out.shape == x.shape, f"Expected the output shape {tuple(x.shape)}, got {tuple(out.shape)}"
        want = _attention_oracle(attn, cfg, x, cos, sin, mask)
        assert t.allclose(out, want, atol=1e-5), f"Should match the explicit-loop attention; largest difference {(out - want).abs().max():.2e}"
        assert k.shape == (2, cfg.num_key_value_heads, 6, cfg.head_dim) and v.shape == k.shape, (
            f"The returned cache should hold the keys and values of the {cfg.num_key_value_heads} KV heads, shape (batch, kv_heads, positions, head_dim); got {tuple(k.shape)}"
        )
        # The cache: processing 4 tokens and then 2 more gives the same answer as processing all 6
        cos4, sin4 = build_rope_cache(t.arange(4), cfg.head_dim, 10000.0)
        _, past = attn(x[:, :4], cos4, sin4, build_causal_attention_mask(4, 4, cfg.sliding_window))
        cos2, sin2 = build_rope_cache(t.arange(4, 6), cfg.head_dim, 10000.0)
        tail, grown = attn(x[:, 4:], cos2, sin2, build_causal_attention_mask(2, 6, cfg.sliding_window), past)
        assert t.allclose(tail, out[:, 4:], atol=1e-5), "Cached decoding should reproduce the last two positions of full-context decoding"
        assert grown[0].shape[2] == 6, "The returned cache should have grown to 6 positions"
        # Changing a future token must not change an earlier output
        x2 = x.clone()
        x2[:, 5] += 1.0
        out2, _ = attn(x2, cos, sin, mask)
        assert t.allclose(out2[:, :5], out[:, :5], atol=1e-6), "Earlier positions must not see later tokens"
        # QK-norm matters: with it switched off the outputs differ
        no_norm = GemmaAttention(replace(cfg, qk_norm=False))
        no_norm.load_state_dict(attn.state_dict(), strict=False)
        assert not t.allclose(no_norm(x, cos, sin, mask)[0], out, atol=1e-3), "QK-norm should change the output"
    print("All tests in `test_gemma_attention` passed!")


# ---------------------------------------------------------------------------------------------------------------
# Part 2: assemble and trace
# ---------------------------------------------------------------------------------------------------------------


def test_gemma_decoder_layer(GemmaDecoderLayer: Callable, GemmaConfig: Callable, build_rope_cache: Callable, build_causal_attention_mask: Callable):
    cfg = _tiny_config(GemmaConfig)
    layer = _randomise(GemmaDecoderLayer(cfg), 5).eval()
    x = t.randn(2, 6, cfg.hidden_size, generator=t.Generator().manual_seed(6))
    cos, sin = build_rope_cache(t.arange(6), cfg.head_dim, 10000.0)
    mask = build_causal_attention_mask(6, 6, None)
    with t.no_grad():
        out, present = layer(x, cos, sin, mask)
        attended, _ = layer.attn(layer.pre_attn_norm(x), cos, sin, mask)
        mid = x + layer.post_attn_norm(attended)
        want = mid + layer.post_mlp_norm(layer.mlp(layer.pre_mlp_norm(mid)))
    assert out.shape == x.shape, f"The output should have the shape of the input, got {tuple(out.shape)}"
    assert t.allclose(out, want, atol=1e-5), (
        "Each sublayer is: norm before, the sublayer, norm after, then add to the residual stream. "
        f"Largest difference from that wiring: {(out - want).abs().max():.2e}"
    )
    assert present[0].shape[2] == 6, "The layer should return its attention cache"
    # Without sandwich norms (Llama) the post norms are the identity and nothing else changes
    plain = _randomise(GemmaDecoderLayer(replace(cfg, sandwich_norms=False)), 5).eval()
    with t.no_grad():
        got, _ = plain(x, cos, sin, mask)
        attended, _ = plain.attn(plain.pre_attn_norm(x), cos, sin, mask)
        mid = x + attended
        want = mid + plain.mlp(plain.pre_mlp_norm(mid))
    assert t.allclose(got, want, atol=1e-5), "With sandwich_norms=False the sublayers are added to the residual stream directly"
    print("All tests in `test_gemma_decoder_layer` passed!")


def test_scaled_embedding(ScaledEmbedding: Callable, GemmaConfig: Callable):
    cfg = _tiny_config(GemmaConfig)
    emb = ScaledEmbedding(cfg)
    ids = t.tensor([[1, 2, 3]])
    out = emb(ids)
    assert out.shape == (1, 3, 16), f"Expected (1, 3, 16), got {tuple(out.shape)}"
    assert t.allclose(out, emb.weight[ids] * 4.0, atol=1e-6), "Embeddings should be multiplied by sqrt(hidden_size) = 4"
    plain = ScaledEmbedding(replace(cfg, scale_embeddings=False))
    plain.weight.data = emb.weight.data.clone()
    assert t.allclose(plain(ids), emb.weight[ids]), "With scale_embeddings=False the lookup is returned as it is"
    # In bfloat16 the scale is rounded to bfloat16 first, as Hugging Face does (sqrt(640) = 25.298 becomes 25.25)
    big = replace(cfg, hidden_size=640)
    half = ScaledEmbedding(big).to(t.bfloat16)
    result = half(t.tensor([[0]]))
    assert result.dtype == t.bfloat16, f"A bfloat16 embedding should return bfloat16, got {result.dtype}"
    want = half.weight[t.tensor([[0]])] * t.tensor(math.sqrt(640)).to(t.bfloat16)
    assert t.equal(result, want), "Multiply by the scale rounded to the embedding's dtype"
    print("All tests in `test_scaled_embedding` passed!")


def test_gemma_for_causal_lm(GemmaForCausalLM: Callable, GemmaConfig: Callable):
    cfg = _tiny_config(GemmaConfig)
    hf = _hf_gemma3(cfg, seed=7)
    model = _load_from_hf(GemmaForCausalLM(cfg), hf).eval()
    ids = _ids(1, 2, 11)
    with t.no_grad():
        logits, presents = model(ids)
        want = hf(ids).logits
    assert logits.shape == (2, 11, cfg.vocab_size), f"Expected (2, 11, {cfg.vocab_size}), got {tuple(logits.shape)}"
    assert t.allclose(logits, want, atol=1e-4), (
        f"Should match Hugging Face's Gemma 3 (5 local layers then 1 global one); largest difference {(logits - want).abs().max():.2e}"
    )
    assert len(presents) == cfg.num_hidden_layers, "The model should return one (keys, values) pair per layer"
    # Cached decoding: 8 tokens, then 3 more, with the cache
    with t.no_grad():
        first, cache = model(ids[:, :8])
        second, cache = model(ids[:, 8:], cache)
    assert t.allclose(t.cat([first, second], dim=1), logits, atol=1e-5), "Decoding with a cache should give the same logits as decoding everything at once"
    assert cache[0][0].shape[2] == 11, "The cache should hold all 11 positions"
    # One token at a time
    with t.no_grad():
        _, cache = model(ids[:, :1])
        steps = []
        for i in range(1, 11):
            step, cache = model(ids[:, i : i + 1], cache)
            steps.append(step)
    assert t.allclose(t.cat(steps, dim=1), logits[:, 1:], atol=1e-5), "One token at a time should give the same logits too"
    # The layer pattern matters: a 6-layer model whose layers are all global is a different function
    all_global = GemmaForCausalLM(replace(cfg, layer_types=[GLOBAL] * 6)).eval()
    all_global.load_state_dict(model.state_dict(), strict=False)
    with t.no_grad():
        assert not t.allclose(all_global(ids)[0], logits, atol=1e-3), "A window of 4 on 11 tokens should make local and global layers differ"
    # The embedding is tied to the output matrix
    assert model.lm_head.weight.data_ptr() == model.embed.weight.data_ptr(), "lm_head should share the embedding matrix"
    print("All tests in `test_gemma_for_causal_lm` passed!")


def test_capture_gemma_trace(capture_gemma_trace: Callable, GemmaForCausalLM: Callable, GemmaConfig: Callable):
    cfg = _tiny_config(GemmaConfig, num_hidden_layers=2, layer_types=[LOCAL, GLOBAL])
    model = _randomise(GemmaForCausalLM(cfg), 8).eval()
    ids = _ids(2, 2, 7)
    with t.no_grad():
        trace = capture_gemma_trace(model, ids)
        logits, _ = model(ids)
    assert list(trace) == ["embed", "layer_0", "layer_1", "final_norm", "logits"], f"Wrong stages: {list(trace)}"
    assert trace["embed"].shape == (2, 7, 16) and trace["logits"].shape == (2, 7, cfg.vocab_size), "Wrong shapes"
    assert t.allclose(trace["logits"], logits), "The last stage is the model's output"
    assert t.allclose(trace["embed"], model.embed(ids)), "The first stage is the scaled embedding"
    with t.no_grad():
        mid = model.blocks[0](model.embed(ids), *_tables(model, cfg, ids, LOCAL))[0]
    assert t.allclose(trace["layer_0"], mid, atol=1e-5), "layer_0 is the residual stream after the first layer, not the attention output"
    assert all(not v.requires_grad for v in trace.values()), "Traces should be detached from the graph"
    leftovers = sum(len(m._forward_hooks) for m in model.modules())
    assert leftovers == 0, f"Remove your hooks when you are done: {leftovers} are still attached"
    print("All tests in `test_capture_gemma_trace` passed!")


def _tables(model, cfg, ids, kind):
    from_cache = model.__class__.__module__  # only to keep the helper self-contained
    del from_cache
    positions = t.arange(ids.shape[1])
    theta = cfg.rope_local_theta if kind == LOCAL else cfg.rope_theta
    inv_freq = 1.0 / theta ** (t.arange(0, cfg.head_dim, 2).float() / cfg.head_dim)
    angles = positions[:, None].float() * inv_freq[None]
    angles = t.cat([angles, angles], dim=-1)
    window = cfg.sliding_window if kind == LOCAL else None
    q = positions[:, None]
    k = positions[None, :]
    mask = k <= q
    if window is not None:
        mask &= k > q - window
    return angles.cos(), angles.sin(), mask


def test_compare_gemma_traces(compare_gemma_traces: Callable):
    reference = {"embed": t.tensor([[1.0, -2.0, 4.0]]), "layer_0": t.tensor([[10.0, 0.0, 0.0]])}
    other = {"embed": t.tensor([[1.0, -2.0, 4.0]]), "layer_0": t.tensor([[10.0, 0.0, 5.0]])}
    errors = compare_gemma_traces(other, reference)
    assert list(errors) == ["embed", "layer_0"], "One entry per stage, in order"
    assert errors["embed"] == 0.0, "Identical stages have error 0"
    assert abs(errors["layer_0"] - 0.5) < 1e-6, "The error is the largest absolute difference (5) divided by the reference's largest absolute value (10)"
    scaled = compare_gemma_traces({k: 1000 * v for k, v in other.items()}, {k: 1000 * v for k, v in reference.items()})
    assert abs(scaled["layer_0"] - 0.5) < 1e-6, "The error is relative, so scaling both traces should not change it"
    half = compare_gemma_traces({"x": t.tensor([1.0, 2.0]).bfloat16()}, {"x": t.tensor([1.0, 2.5])})
    assert abs(half["x"] - 0.2) < 1e-3, "Traces of different dtypes can be compared (compute in float32)"
    print("All tests in `test_compare_gemma_traces` passed!")


# ---------------------------------------------------------------------------------------------------------------
# Part 3: controls
# ---------------------------------------------------------------------------------------------------------------


def test_first_divergent_stage(first_divergent_stage: Callable):
    errors = {"embed": 1e-9, "layer_0": 2e-4, "layer_1": 0.3, "logits": 0.4}
    assert first_divergent_stage(errors, 1e-3) == "layer_1", "The first stage above the tolerance is layer_1"
    assert first_divergent_stage(errors, 1e-5) == "layer_0", "With a tighter tolerance it is layer_0"
    assert first_divergent_stage({"a": 0.0, "b": 1e-9}, 1e-3) is None, "No stage above the tolerance gives None"
    assert first_divergent_stage({"a": 0.0, "b": 2e-3, "c": 0.0}, 1e-3) == "b", "A later stage that recovers does not hide an earlier one"
    print("All tests in `test_first_divergent_stage` passed!")


def test_run_architecture_controls(
    run_architecture_controls: Callable, GemmaForCausalLM: Callable, GemmaConfig: Callable, CONTROLS: dict
):
    cfg = _tiny_config(GemmaConfig, num_hidden_layers=2, layer_types=[LOCAL, GLOBAL])
    model = _randomise(GemmaForCausalLM(cfg), 9).eval()
    ids = _ids(3, 2, 12)
    with t.no_grad():
        results = run_architecture_controls(model, ids)
    assert list(results) == list(CONTROLS), f"One entry per control, in order; got {list(results)}"
    for name, entry in results.items():
        assert set(entry) >= {"errors", "first_stage", "final_logit_error"}, f"{name}: expected the keys errors, first_stage and final_logit_error"
        assert list(entry["errors"]) == ["embed", "layer_0", "layer_1", "final_norm", "logits"], f"{name}: one error per stage"
        assert entry["final_logit_error"] > 1e-3, f"{name}: breaking the model should change the logits"
        assert entry["errors"]["embed"] == 0.0 or name == "no embedding scale", f"{name}: only the embedding scale changes the embedding stage"
    assert results["no embedding scale"]["first_stage"] == "embed", "Without the scale the very first stage is wrong"
    for name in ("no RoPE", "wrong GQA order", "no QK-norm", "no sliding window"):
        assert results[name]["first_stage"] == "layer_0", f"{name} first shows up in layer_0 (the embedding does not depend on it), got {results[name]['first_stage']}"
    # The model itself must be left alone, and the logit error is a largest absolute difference
    with t.no_grad():
        again = capture(model, ids)
        base = model(ids)[0]
    assert t.equal(again, base), "The controls should not modify the model you pass in"
    with t.no_grad():
        scaled = GemmaForCausalLM(replace(cfg, scale_embeddings=False)).eval()
        scaled.load_state_dict(model.state_dict(), strict=False)
        direct = (scaled(ids)[0] - base).abs().max().item()
    assert abs(results["no embedding scale"]["final_logit_error"] - direct) < 1e-4 * max(1.0, direct), "final_logit_error is the largest absolute logit difference"
    # A reference trace from elsewhere is used when it is given
    with t.no_grad():
        flat = {k: v for k, v in results.items()}
        reference = {name: t.zeros_like(v) + 1.0 for name, v in _trace_of(model, ids).items()}
        other = run_architecture_controls(model, ids, reference_trace=reference)
    assert other["no RoPE"]["errors"]["embed"] != flat["no RoPE"]["errors"]["embed"], "With a reference_trace the controls are compared with that trace"
    print("All tests in `test_run_architecture_controls` passed!")


def capture(model, ids):
    return model(ids)[0]


def _trace_of(model, ids):
    out = {}
    hooks = [model.embed.register_forward_hook(lambda m, i, o: out.__setitem__("embed", o))]
    for i, block in enumerate(model.blocks):
        hooks.append(block.register_forward_hook(lambda m, inp, o, i=i: out.__setitem__(f"layer_{i}", o[0])))
    hooks.append(model.final_norm.register_forward_hook(lambda m, i, o: out.__setitem__("final_norm", o)))
    hooks.append(model.lm_head.register_forward_hook(lambda m, i, o: out.__setitem__("logits", o)))
    model(ids)
    for hook in hooks:
        hook.remove()
    return out


# ---------------------------------------------------------------------------------------------------------------
# Part 4: real weights
# ---------------------------------------------------------------------------------------------------------------

GEMMA_KEYS = {
    "model.embed_tokens.weight": "embed.weight",
    "model.norm.weight": "final_norm.weight",
    "model.layers.0.input_layernorm.weight": "blocks.0.pre_attn_norm.weight",
    "model.layers.3.post_attention_layernorm.weight": "blocks.3.post_attn_norm.weight",
    "model.layers.3.pre_feedforward_layernorm.weight": "blocks.3.pre_mlp_norm.weight",
    "model.layers.17.post_feedforward_layernorm.weight": "blocks.17.post_mlp_norm.weight",
    "model.layers.2.self_attn.q_proj.weight": "blocks.2.attn.q_proj.weight",
    "model.layers.2.self_attn.k_proj.weight": "blocks.2.attn.k_proj.weight",
    "model.layers.2.self_attn.v_proj.weight": "blocks.2.attn.v_proj.weight",
    "model.layers.2.self_attn.o_proj.weight": "blocks.2.attn.o_proj.weight",
    "model.layers.2.self_attn.q_norm.weight": "blocks.2.attn.q_norm.weight",
    "model.layers.2.self_attn.k_norm.weight": "blocks.2.attn.k_norm.weight",
    "model.layers.11.mlp.gate_proj.weight": "blocks.11.mlp.gate_proj.weight",
    "model.layers.11.mlp.up_proj.weight": "blocks.11.mlp.up_proj.weight",
    "model.layers.11.mlp.down_proj.weight": "blocks.11.mlp.down_proj.weight",
}


def test_hf_to_local_key(hf_to_local_key: Callable):
    for hf_key, local_key in GEMMA_KEYS.items():
        got = hf_to_local_key(hf_key)
        assert got == local_key, f"{hf_key} should become {local_key}, got {got}"
    # Llama has no post-attention sandwich norm: its `post_attention_layernorm` is the norm before the MLP
    llama = "model.layers.5.post_attention_layernorm.weight"
    assert hf_to_local_key(llama, sandwich_norms=False) == "blocks.5.pre_mlp_norm.weight", (
        "Without sandwich norms, post_attention_layernorm is the norm that comes before the MLP"
    )
    assert hf_to_local_key(llama) == "blocks.5.post_attn_norm.weight", "With sandwich norms it is the norm after attention"
    assert hf_to_local_key("model.layers.10.input_layernorm.weight") == "blocks.10.pre_attn_norm.weight", "Two-digit layer numbers"
    print("All tests in `test_hf_to_local_key` passed!")


def test_load_gemma3_weights(load_gemma3_weights: Callable, GemmaForCausalLM: Callable, GemmaConfig: Callable):
    cfg = _tiny_config(GemmaConfig)
    hf = _hf_gemma3(cfg, seed=11)
    model = GemmaForCausalLM(cfg).eval()
    state = {k: v.clone() for k, v in hf.state_dict().items()}
    returned = load_gemma3_weights(model, state)
    ids = _ids(4, 2, 10)
    with t.no_grad():
        got, want = model(ids)[0], hf(ids).logits
    assert t.allclose(got, want, atol=1e-4), f"After loading, the logits should match Hugging Face's; largest difference {(got - want).abs().max():.2e}"
    assert returned is None or returned is model or returned, "Return nothing, or the model"
    # Every weight must have been loaded: a missing key is an error, not a silent random weight
    broken = {k: v for k, v in state.items() if "layers.2.mlp.up_proj" not in k}
    try:
        load_gemma3_weights(GemmaForCausalLM(cfg), broken)
    except (KeyError, ValueError, RuntimeError):
        pass
    else:
        raise AssertionError("A checkpoint with a missing weight (layers.2.mlp.up_proj) should raise an error")
    extra = dict(state)
    extra["model.layers.2.surprise.weight"] = t.zeros(3)
    try:
        load_gemma3_weights(GemmaForCausalLM(cfg), extra)
    except (KeyError, ValueError, RuntimeError):
        pass
    else:
        raise AssertionError("A checkpoint with a key your model does not have should raise an error")
    # bfloat16 checkpoints load into a float32 model
    bf16 = {k: v.to(t.bfloat16) for k, v in state.items()}
    fresh = GemmaForCausalLM(cfg).eval()
    load_gemma3_weights(fresh, bf16)
    assert next(fresh.parameters()).dtype == t.float32, "Loading should keep the model's own dtype (float32)"
    with t.no_grad():
        assert t.allclose(fresh(ids)[0], want, atol=0.2), "bfloat16 weights should still give nearly the same logits"
    print("All tests in `test_load_gemma3_weights` passed!")


def test_gemma3_parity(gemma3_parity: Callable, GemmaForCausalLM: Callable, GemmaConfig: Callable):
    cfg = _tiny_config(GemmaConfig)
    hf = _hf_gemma3(cfg, seed=12)
    model = _load_from_hf(GemmaForCausalLM(cfg), hf).eval()
    ids = _ids(5, 2, 12)
    with t.no_grad():
        report = gemma3_parity(model, hf, ids)
    assert set(report) >= {"stage_errors", "max_logit_error", "top1_agreement"}, f"Expected stage_errors, max_logit_error and top1_agreement, got {list(report)}"
    stages = ["embed"] + [f"layer_{i}" for i in range(6)] + ["final_norm", "logits"]
    assert list(report["stage_errors"]) == stages, f"One relative error per stage, in order; got {list(report['stage_errors'])}"
    assert max(report["stage_errors"].values()) < 1e-4, "A correct model should be at float error at every stage"
    assert report["max_logit_error"] < 1e-4, "The largest logit difference should be tiny"
    assert report["top1_agreement"] == 1.0, "Top-1 agreement should be 1.0 for a model that matches"
    with t.no_grad():
        want = (model(ids)[0] - hf(ids).logits).abs().max().item()
    assert abs(report["max_logit_error"] - want) < 1e-6, "max_logit_error is the largest absolute difference between the two models' logits"
    # A model with a broken convention must show it
    broken = GemmaForCausalLM(replace(cfg, scale_embeddings=False)).eval()
    broken.load_state_dict(model.state_dict(), strict=False)
    with t.no_grad():
        bad = gemma3_parity(broken, hf, ids)
    assert bad["stage_errors"]["embed"] > 0.1, "Without the embedding scale the embedding stage should be far off"
    assert bad["max_logit_error"] > 0.01 and bad["top1_agreement"] < 1.0, "A broken model should disagree with Hugging Face"
    print("All tests in `test_gemma3_parity` passed!")


# ---------------------------------------------------------------------------------------------------------------
# Bonus
# ---------------------------------------------------------------------------------------------------------------


def test_llama_like_config(llama_like_config: Callable, GemmaConfig: Callable, GemmaForCausalLM: Callable, load_gemma3_weights: Callable):
    base = _tiny_config(GemmaConfig, layer_types=[LOCAL] * 6)
    hf = _hf_llama(base, seed=13)
    cfg = llama_like_config(hf.config)
    assert isinstance(cfg, GemmaConfig), "Return a GemmaConfig"
    assert not cfg.scale_embeddings and not cfg.qk_norm and not cfg.sandwich_norms and not cfg.norm_offset, (
        "A Llama has no embedding scale, no QK-norm, no sandwich norms and no 1 + w in its norms"
    )
    assert cfg.hidden_act == "silu", "A Llama's MLP uses SiLU"
    assert all(kind == GLOBAL for kind in cfg.layer_types) and len(cfg.layer_types) == 6, "A Llama has global attention in every layer"
    assert cfg.rope_theta == 100000.0 and cfg.rms_norm_eps == 1e-5, "Take the RoPE base and the norm epsilon from the Hugging Face config"
    assert cfg.query_pre_attn_scalar == cfg.head_dim, "Llama scales scores by 1 / sqrt(head_dim)"
    model = GemmaForCausalLM(cfg).eval()
    load_gemma3_weights(model, {k: v.clone() for k, v in hf.state_dict().items()})
    ids = _ids(6, 2, 10)
    with t.no_grad():
        got, want = model(ids)[0], hf(ids).logits
    assert t.allclose(got, want, atol=1e-4), f"Your Llama should match Hugging Face's; largest difference {(got - want).abs().max():.2e}"
    print("All tests in `test_llama_like_config` passed!")


def test_kv_cache_bytes(kv_cache_bytes: Callable, GemmaConfig: Callable):
    cfg = GemmaConfig(
        vocab_size=100, hidden_size=640, intermediate_size=2048, num_hidden_layers=6, num_attention_heads=4,
        num_key_value_heads=1, head_dim=256, layer_types=[LOCAL] * 5 + [GLOBAL], sliding_window=512,
    )
    # One token in one layer: keys and values, 1 KV head of 256 numbers each, 2 bytes per number = 1024 bytes
    per_token = 2 * 1 * 256 * 2
    assert kv_cache_bytes(cfg, 100) == 6 * 100 * per_token, "With 100 tokens every layer keeps all of them (100 < the window of 512)"
    expected = (5 * 512 + 1 * 32768) * per_token
    got = kv_cache_bytes(cfg, 32768)
    assert got == expected, (
        f"At 32768 tokens a local layer keeps only its window of 512, a global layer keeps all 32768. Expected {expected}, got {got}"
    )
    assert kv_cache_bytes(cfg, 1000, bytes_per_value=4) == 2 * kv_cache_bytes(cfg, 1000), "float32 doubles the bytes of bfloat16"
    print("All tests in `test_kv_cache_bytes` passed!")


def test_sink_matrix(sink_matrix: Callable):
    from transformer_lens import TransformerBridge, TransformerBridgeConfig

    cfg = TransformerBridgeConfig(
        n_layers=2, d_model=16, n_heads=2, d_head=8, n_ctx=16, d_vocab=40, d_mlp=32, act_fn="gelu",
        normalization_type="LN", seed=0, device="cpu",
    )
    model = TransformerBridge.boot_native(cfg)
    model.requires_grad_(False)
    generator = t.Generator().manual_seed(0)
    token_lists = [t.randint(0, 40, (n,), generator=generator) for n in (6, 9)]
    result = sink_matrix(model, token_lists)
    assert result.shape == (2, 2), f"Expected one number per (layer, head) = (2, 2), got {tuple(result.shape)}"
    # Oracle: loop over texts, average attention from positions 1.. to position 0, then average the texts
    per_text = []
    for tokens in token_lists:
        _, cache = model.run_with_cache(tokens[None])
        per_text.append(t.stack([cache[f"blocks.{layer}.attn.hook_pattern"][0, :, 1:, 0].mean(-1) for layer in range(2)]))
    want = t.stack(per_text).mean(0)
    assert t.allclose(result, want, atol=1e-5), f"Expected\n{want}\ngot\n{result}"
    # Hooks: zeroing the keys at position 0 changes the sink
    def zero_first_key(k, hook):
        k = k.clone()
        k[:, 0] = 0.0
        return k

    hooked = sink_matrix(model, token_lists, hooks=[("blocks.1.attn.hook_k", zero_first_key)])
    assert t.allclose(hooked[0], result[0], atol=1e-6), "A hook on block 1 cannot change block 0's attention"
    assert not t.allclose(hooked[1], result[1], atol=1e-4), "A hook on block 1's keys should change block 1's attention"
    print("All tests in `test_sink_matrix` passed!")
