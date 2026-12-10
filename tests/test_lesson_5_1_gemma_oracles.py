"""5.1 Gemma from Scratch: the section's own tests against the solutions, and deliberately wrong variants that must fail.

No model is downloaded: oracles are hand-worked numbers and tiny random Hugging Face models built from a config.
"""
from __future__ import annotations

import importlib
import importlib.util
import inspect
import textwrap
from pathlib import Path

import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
PART = "chapter5_modern_architectures.exercises.part1_gemma_from_scratch"


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def tests_mod():
    return importlib.import_module(PART + ".tests")


def variant(sol, name, old, new):
    """The solution function or class `name` with one piece of its source replaced: a deliberately wrong version."""
    source = textwrap.dedent(inspect.getsource(getattr(sol, name)))
    assert old in source, f"{old!r} not found in {name}; update this wrong variant"
    namespace = dict(vars(sol))
    exec(compile(source.replace(old, new), name, "exec"), namespace)
    return namespace[name]


def fails(test, *args):
    try:
        test(*args)
    except Exception:  # a wrong variant may fail by assertion or by crashing
        return True
    return False


def test_all_section_tests_pass_with_the_solutions(sol, tests_mod):
    t.manual_seed(0)
    tests_mod.test_gemma_rms_norm(sol.GemmaRMSNorm)
    tests_mod.test_build_rope_cache(sol.build_rope_cache)
    tests_mod.test_rotate_half(sol.rotate_half)
    tests_mod.test_apply_rope(sol.apply_rope, sol.build_rope_cache)
    tests_mod.test_repeat_kv(sol.repeat_kv)
    tests_mod.test_build_causal_attention_mask(sol.build_causal_attention_mask)
    tests_mod.test_gemma_mlp(sol.GemmaMLP, sol.GemmaConfig)
    tests_mod.test_gemma_attention(sol.GemmaAttention, sol.GemmaConfig, sol.build_rope_cache, sol.build_causal_attention_mask)
    tests_mod.test_gemma_decoder_layer(sol.GemmaDecoderLayer, sol.GemmaConfig, sol.build_rope_cache, sol.build_causal_attention_mask)
    tests_mod.test_scaled_embedding(sol.ScaledEmbedding, sol.GemmaConfig)
    tests_mod.test_gemma_for_causal_lm(sol.GemmaForCausalLM, sol.GemmaConfig)
    tests_mod.test_capture_gemma_trace(sol.capture_gemma_trace, sol.GemmaForCausalLM, sol.GemmaConfig)
    tests_mod.test_compare_gemma_traces(sol.compare_gemma_traces)
    tests_mod.test_first_divergent_stage(sol.first_divergent_stage)
    tests_mod.test_run_architecture_controls(sol.run_architecture_controls, sol.GemmaForCausalLM, sol.GemmaConfig, sol.CONTROLS)
    tests_mod.test_hf_to_local_key(sol.hf_to_local_key)
    tests_mod.test_load_gemma3_weights(sol.load_gemma3_weights, sol.GemmaForCausalLM, sol.GemmaConfig)
    tests_mod.test_gemma3_parity(sol.gemma3_parity, sol.GemmaForCausalLM, sol.GemmaConfig)
    tests_mod.test_llama_like_config(sol.llama_like_config, sol.GemmaConfig, sol.GemmaForCausalLM, sol.load_gemma3_weights)
    tests_mod.test_kv_cache_bytes(sol.kv_cache_bytes, sol.GemmaConfig)
    tests_mod.test_sink_matrix(sol.sink_matrix)


# --- Wrong variants: each must fail the test of the function it breaks --------------------------------------------


def test_rms_norm_wrong_variants_fail(sol, tests_mod):
    assert fails(tests_mod.test_gemma_rms_norm, variant(sol, "GemmaRMSNorm", "x_float = x.float()", "x_float = x.float() - x.float().mean(-1, keepdim=True)")), "LayerNorm-style mean subtraction"
    assert fails(tests_mod.test_gemma_rms_norm, variant(sol, "GemmaRMSNorm", "1.0 + self.weight.float() if self.offset else self.weight.float()", "self.weight.float()")), "scale = weight instead of 1 + weight"
    assert fails(tests_mod.test_gemma_rms_norm, variant(sol, "GemmaRMSNorm", "return (normed * self.scale()).to(x.dtype)", "return normed * self.scale()")), "forgetting to cast back"


def test_rope_wrong_variants_fail(sol, tests_mod):
    assert fails(tests_mod.test_rotate_half, variant(sol, "rotate_half", "t.cat([-x[..., half:], x[..., :half]], dim=-1)", "t.cat([x[..., half:], -x[..., :half]], dim=-1)")), "wrong sign"
    assert fails(tests_mod.test_apply_rope, variant(sol, "apply_rope", "x * cos + rotate_half(x) * sin", "x * cos - rotate_half(x) * sin"), sol.build_rope_cache), "rotation in the wrong direction breaks nothing alone but must match HF"
    interleaved = variant(sol, "build_rope_cache", "angles = t.cat([angles, angles], dim=-1)", "angles = angles.repeat_interleave(2, dim=-1)")
    assert fails(tests_mod.test_build_rope_cache, interleaved), "interleaved angle layout"
    assert fails(tests_mod.test_build_rope_cache, variant(sol, "build_rope_cache", "/ head_dim)", "/ (head_dim - 2))")), "wrong frequency exponent"


def test_repeat_kv_tiled_fails(sol, tests_mod):
    assert fails(tests_mod.test_repeat_kv, sol.tile_kv), "tiling instead of repeating"


def test_mask_wrong_variants_fail(sol, tests_mod):
    assert fails(tests_mod.test_build_causal_attention_mask, variant(sol, "build_causal_attention_mask", "key_length - query_length, key_length", "0, query_length")), "ignoring the cache offset"
    assert fails(tests_mod.test_build_causal_attention_mask, variant(sol, "build_causal_attention_mask", "key_pos > query_pos - sliding_window", "key_pos >= query_pos - sliding_window")), "window one too wide"


def test_mlp_wrong_variants_fail(sol, tests_mod):
    assert fails(tests_mod.test_gemma_mlp, variant(sol, "GemmaMLP", "self.act(self.gate_proj(x)) * self.up_proj(x)", "self.gate_proj(x) * self.act(self.up_proj(x))"), sol.GemmaConfig), "activation on the wrong branch"
    sol_silu = sol.ACTIVATIONS
    old = sol_silu["gelu_tanh"]
    try:
        sol_silu["gelu_tanh"] = lambda x: t.nn.functional.gelu(x)  # exact GELU rather than the tanh form
        assert fails(tests_mod.test_gemma_mlp, sol.GemmaMLP, sol.GemmaConfig), "exact GELU instead of tanh GELU"
    finally:
        sol_silu["gelu_tanh"] = old


def test_attention_wrong_variants_fail(sol, tests_mod):
    args = (sol.GemmaConfig, sol.build_rope_cache, sol.build_causal_attention_mask)
    assert fails(tests_mod.test_gemma_attention, variant(sol, "GemmaAttention", "q, k = self.q_norm(q), self.k_norm(k)", "pass"), *args), "no QK-norm"
    assert fails(tests_mod.test_gemma_attention, variant(sol, "GemmaAttention", "present = (k, v)\n        n_rep = self.n_heads // self.n_kv_heads\n        k, v = self.expand_kv(k, n_rep), self.expand_kv(v, n_rep)", "n_rep = self.n_heads // self.n_kv_heads\n        k, v = self.expand_kv(k, n_rep), self.expand_kv(v, n_rep)\n        present = (k, v)"), *args), "caching the repeated heads"
    assert fails(tests_mod.test_gemma_attention, variant(sol, "GemmaAttention", "scores = scores.masked_fill(~mask, float(\"-inf\"))", "pass"), *args), "no mask"
    assert fails(tests_mod.test_gemma_attention, variant(sol, "GemmaAttention", "self.expand_kv(k, n_rep), self.expand_kv(v, n_rep)", "tile_kv(k, n_rep), tile_kv(v, n_rep)"), *args), "wrong head order"


def test_layer_and_model_wrong_variants_fail(sol, tests_mod):
    assert fails(tests_mod.test_gemma_decoder_layer, variant(sol, "GemmaDecoderLayer", "x = x + self.post_attn_norm(attended)", "x = self.post_attn_norm(x + attended)"), sol.GemmaConfig, sol.build_rope_cache, sol.build_causal_attention_mask), "norm after the residual add"
    assert fails(tests_mod.test_scaled_embedding, variant(sol, "ScaledEmbedding", "t.tensor(self.scale).to(self.weight.dtype)", "self.scale"), sol.GemmaConfig), "scale not rounded to the weight dtype"
    assert fails(tests_mod.test_scaled_embedding, variant(sol, "ScaledEmbedding", " * t.tensor(self.scale).to(self.weight.dtype)", ""), sol.GemmaConfig), "no scale"
    assert fails(tests_mod.test_gemma_for_causal_lm, variant(sol, "GemmaForCausalLM", "past_len = 0 if past_key_values is None else past_key_values[0][0].shape[2]", "past_len = 0"), sol.GemmaConfig), "positions ignoring the cache"
    assert fails(tests_mod.test_gemma_for_causal_lm, variant(sol, "GemmaForCausalLM", "tables[kind]", "tables[GLOBAL]"), sol.GemmaConfig), "one RoPE base for every layer"
    assert fails(tests_mod.test_gemma_for_causal_lm, variant(sol, "GemmaForCausalLM", "masks[kind]", "masks[GLOBAL]"), sol.GemmaConfig), "no local layers"


def test_trace_and_control_wrong_variants_fail(sol, tests_mod):
    assert fails(tests_mod.test_capture_gemma_trace, variant(sol, "capture_gemma_trace", "output[0].detach()", "output[1][0].detach()"), sol.GemmaForCausalLM, sol.GemmaConfig), "tracing the cache instead of the stream"
    assert fails(tests_mod.test_capture_gemma_trace, variant(sol, "capture_gemma_trace", "        for handle in handles:\n            handle.remove()\n", "        pass\n"), sol.GemmaForCausalLM, sol.GemmaConfig), "leaving hooks attached"
    assert fails(tests_mod.test_compare_gemma_traces, variant(sol, "compare_gemma_traces", " / ref.abs().max()", "")), "absolute instead of relative error"
    assert fails(tests_mod.test_first_divergent_stage, variant(sol, "first_divergent_stage", "error > tol", "error < tol")), "inverted comparison"
    assert fails(tests_mod.test_run_architecture_controls, variant(sol, "run_architecture_controls", "capture_gemma_trace(variant, input_ids)", "capture_gemma_trace(model, input_ids)"), sol.GemmaForCausalLM, sol.GemmaConfig, sol.CONTROLS), "forgetting to run the variant"


def test_loader_and_parity_wrong_variants_fail(sol, tests_mod):
    assert fails(tests_mod.test_hf_to_local_key, variant(sol, "hf_to_local_key", '"post_attn_norm" if sandwich_norms else "pre_mlp_norm"', '"post_attn_norm"')), "Llama's post_attention_layernorm"
    assert fails(tests_mod.test_load_gemma3_weights, variant(sol, "load_gemma3_weights", "    if missing or unexpected:\n        raise KeyError", "    if False:\n        raise KeyError"), sol.GemmaForCausalLM, sol.GemmaConfig), "silent partial load"
    assert fails(tests_mod.test_gemma3_parity, variant(sol, "gemma3_parity", "(mine - theirs).abs().max().item()", "(mine - theirs).abs().mean().item()"), sol.GemmaForCausalLM, sol.GemmaConfig), "mean instead of max"
    assert fails(tests_mod.test_gemma3_parity, variant(sol, "gemma3_parity", "(mine.argmax(-1) == theirs.argmax(-1))", "(mine.argmax(-1) == mine.argmax(-1))"), sol.GemmaForCausalLM, sol.GemmaConfig), "top-1 against itself"


def test_bonus_wrong_variants_fail(sol, tests_mod):
    assert fails(tests_mod.test_llama_like_config, variant(sol, "llama_like_config", "norm_offset=False", "norm_offset=True"), sol.GemmaConfig, sol.GemmaForCausalLM, sol.load_gemma3_weights), "1 + w kept"
    assert fails(tests_mod.test_kv_cache_bytes, variant(sol, "kv_cache_bytes", "min(n_tokens, cfg.sliding_window) if kind == LOCAL else n_tokens", "n_tokens"), sol.GemmaConfig), "local layers keeping everything"
    assert fails(tests_mod.test_sink_matrix, variant(sol, "sink_matrix", "[0, :, 1:, 0]", "[0, :, :, 0]")), "counting position 0 attending to itself"
