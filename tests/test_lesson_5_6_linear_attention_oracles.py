"""5.6 Linear attention, RetNet and RWKV: the lesson tests pass on the solutions and fail on deliberately wrong variants."""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import torch as t
import torch.nn.functional as F

MODULE = "chapter5_modern_architectures.exercises.part6_linear_attention_retnet_rwkv"
sol = importlib.import_module(MODULE + ".solutions")
lesson_tests = importlib.import_module(MODULE + ".tests")
t.set_num_threads(4)

NEW_TESTS = ["test_load_rwkv4_block", "test_channel_memory_horizon", "test_mqar_batch", "test_linear_attention_torch"]


@pytest.mark.parametrize("name", [n for n in dir(lesson_tests) if n.startswith("test_")])
def test_lesson_test_passes_on_solution(name):
    test = getattr(lesson_tests, name)
    solution = getattr(sol, name[len("test_"):])
    if name == "test_recall_vs_pairs":
        test(solution, sol.mqar_batch)
    else:
        test(solution)


def fails(test, *args):
    with pytest.raises((AssertionError, ValueError, RuntimeError, KeyError, IndexError)):
        test(*args)


def test_wrong_loaders_fail():
    def untransposed(sd, layer):
        w = sol.load_rwkv4_block(sd, layer)
        return {**w, "K": w["K"].T, "CK": w["CK"].T}

    def raw_decay(sd, layer):
        return {**sol.load_rwkv4_block(sd, layer), "decay": np.exp(sd[f"rwkv.blocks.{layer}.attention.time_decay"].double().numpy())}

    def mixes_not_flat(sd, layer):
        return {**sol.load_rwkv4_block(sd, layer), "mix_k": sd[f"rwkv.blocks.{layer}.attention.time_mix_key"].double().numpy()}

    def float32(sd, layer):
        return {k: np.asarray(v, dtype=np.float32) for k, v in sol.load_rwkv4_block(sd, layer).items()}

    for wrong in (untransposed, raw_decay, mixes_not_flat, float32):
        fails(lesson_tests.test_load_rwkv4_block, wrong)


def test_wrong_horizons_fail():
    fails(lesson_tests.test_channel_memory_horizon, lambda w, remaining=0.01: sol.decay_horizon(np.exp(-np.exp(w)), remaining))
    fails(lesson_tests.test_channel_memory_horizon, lambda w, remaining=0.01: np.floor(-np.log(remaining) / np.exp(w)))
    fails(lesson_tests.test_channel_memory_horizon, lambda w, remaining=0.01: np.ceil(-np.log(remaining) / w))


def test_wrong_mqar_generators_fail():
    def repeated_keys(batch, n_pairs, seed=0):
        b = sol.mqar_batch(batch, n_pairs, seed)
        keys = b.keys.clone()
        keys[:, 1] = keys[:, 0]
        return sol.utils.RecallBatch(keys, b.values, b.answers)

    def wrong_answers(batch, n_pairs, seed=0):
        b = sol.mqar_batch(batch, n_pairs, seed)
        return sol.utils.RecallBatch(b.keys, b.values, b.answers.roll(1, dims=1) if n_pairs > 1 else b.answers + (b.answers >= 0))

    def answers_on_writes(batch, n_pairs, seed=0):
        b = sol.mqar_batch(batch, n_pairs, seed)
        return sol.utils.RecallBatch(b.keys, b.values, t.cat([b.values[:, :n_pairs], b.answers[:, n_pairs:]], 1))

    def unseeded(batch, n_pairs, seed=0):
        return sol.mqar_batch(batch, n_pairs, seed=int(t.randint(0, 1 << 30, ())))

    for wrong in (repeated_keys, wrong_answers, answers_on_writes, unseeded):
        fails(lesson_tests.test_mqar_batch, wrong)


def test_wrong_linear_attention_fails():
    def non_causal(q, k, v):
        out, state = sol.linear_attention_torch(q, k, v)
        w = (F.elu(q) + 1) @ (F.elu(k) + 1).transpose(-1, -2)
        return (w @ v) / w.sum(-1, keepdim=True), state

    def unnormalized(q, k, v):
        out, state = sol.linear_attention_torch(q, k, v)
        w = ((F.elu(q) + 1) @ (F.elu(k) + 1).transpose(-1, -2)).tril()
        return w @ v, state

    def relu_features(q, k, v):
        w = (F.relu(q) @ F.relu(k).transpose(-1, -2)).tril() + 1e-6
        return (w @ v) / w.sum(-1, keepdim=True), (F.relu(k).transpose(-1, -2) @ v)

    def state_grows(q, k, v):
        out, _ = sol.linear_attention_torch(q, k, v)
        return out, (F.elu(k) + 1)[:, :, :, None] * v[:, :, None, :]

    for wrong in (non_causal, unnormalized, relu_features, state_grows):
        fails(lesson_tests.test_linear_attention_torch, wrong)


def test_wrong_recall_evaluations_fail():
    def over_all_positions(models, pairs, shuffle_values=False):
        out = {name: np.zeros((len(runs), len(pairs))) for name, runs in models.items()}
        for j, n in enumerate(pairs):
            b = sol.mqar_batch(256, n, seed=10_000 + n)
            for name, runs in models.items():
                for i, m in enumerate(runs):
                    out[name][i, j] = float((m(b.keys, b.values).argmax(-1) == b.answers.clamp(min=0)).float().mean())
        return out

    def ignores_shuffle(models, pairs, shuffle_values=False):
        return sol.recall_vs_pairs(models, pairs, shuffle_values=False)

    for wrong in (over_all_positions, ignores_shuffle):
        fails(lesson_tests.test_recall_vs_pairs, wrong, sol.mqar_batch)


def test_wrong_rwkv_block_without_affine_fails():
    def identity_norms(x, w):
        return sol.rwkv_block(x, {k: v for k, v in w.items() if not k.startswith("ln")})

    # the existing block test has no norm affines, so check the new keys directly: scale and bias must matter
    x = np.random.default_rng(0).normal(size=(5, 4))
    w = {k: 0.5 for k in ["mix_k", "mix_v", "mix_r", "mix_ck", "mix_cr", "decay"]} | {"bonus": 0.0}
    for k in ["K", "V", "R", "O", "CK", "CV", "CR"]:
        w[k] = np.eye(4)
    shifted = {**w, "ln1_w": 2.0, "ln1_b": 0.3, "ln2_w": 0.5, "ln2_b": -0.2}
    assert not np.allclose(sol.rwkv_block(x, shifted), identity_norms(x, shifted))
