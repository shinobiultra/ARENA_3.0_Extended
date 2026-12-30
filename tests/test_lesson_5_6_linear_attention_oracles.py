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


# ---------------------------------------------------------------- Part 6: replace one fact, keep the rest


def test_delta_memory_accepts_other_solutions_and_rejects_wrong_ones():
    def as_a_linear_map(keys, values, step=1.0):
        S = np.zeros((keys.shape[1], values.shape[1]))
        for k, v in zip(keys, values):
            S = (np.eye(len(k)) - step * np.outer(k, k)) @ S + step * np.outer(k, v)
        return S

    def transposed_inside(keys, values, step=1.0):
        M = np.zeros((values.shape[1], keys.shape[1]))
        for k, v in zip(keys, values):
            M += step * np.outer(v - M @ k, k)
        return M.T

    for good in (as_a_linear_map, transposed_inside):
        lesson_tests.test_delta_memory(good)

    def plain_sum(keys, values, step=1.0):
        return step * keys.T @ values

    def step_only_on_the_value(keys, values, step=1.0):
        S = np.zeros((keys.shape[1], values.shape[1]))
        for k, v in zip(keys, values):
            S = S + np.outer(k, step * v - k @ S)
        return S

    def looks_at_the_empty_memory(keys, values, step=1.0):
        S0 = np.zeros((keys.shape[1], values.shape[1]))
        return S0 + sum(step * np.outer(k, v - k @ S0) for k, v in zip(keys, values))

    def ignores_step(keys, values, step=1.0):
        return sol.delta_memory(keys, values)

    def value_by_key(keys, values, step=1.0):
        return sol.delta_memory(keys, values, step).T

    def fades_everything(keys, values, step=1.0):
        S = np.zeros((keys.shape[1], values.shape[1]))
        for k, v in zip(keys, values):
            S = (1 - step) * S + step * np.outer(k, v)
        return S

    for wrong in (plain_sum, step_only_on_the_value, looks_at_the_empty_memory, ignores_step, value_by_key, fades_everything):
        fails(lesson_tests.test_delta_memory, wrong)


def test_replace_and_keep_accepts_other_solutions_and_rejects_wrong_ones():
    def with_counters(write, streams):
        right, total = {True: 0, False: 0}, {True: 0, False: 0}
        for s in streams:
            S = write(s.keys, s.values)
            for key, answer, updated in zip(s.fact_keys, s.latest, s.updated):
                total[bool(updated)] += 1
                right[bool(updated)] += int(np.argmax(key @ S) == answer)
        return np.array([right[True] / total[True], right[False] / total[False]])

    lesson_tests.test_replace_and_keep(with_counters)

    def scored(answers, swap=False, together=False):
        def fn(write, streams):
            hits, updated = [], []
            for s in streams:
                hits.append((s.fact_keys @ write(s.keys, s.values)).argmax(-1) == getattr(s, answers))
                updated.append(s.updated)
            hits, updated = np.concatenate(hits), np.concatenate(updated)
            if together:
                return hits.mean(), hits.mean()
            out = hits[updated].mean(), hits[~updated].mean()
            return out[::-1] if swap else out
        return fn

    def last_stream_only(write, streams):
        return [sol.replace_and_keep(write, [s]) for s in streams][-1]

    for wrong in (scored("old"), scored("latest", swap=True), scored("latest", together=True), last_stream_only):
        fails(lesson_tests.test_replace_and_keep, wrong)


def test_delta_mixer_accepts_a_loop_and_rejects_wrong_ones():
    def loop(q, k, v, write):
        S, out = q.new_zeros(q.shape[0], q.shape[2], v.shape[2]), []
        for i in range(q.shape[1]):
            stored = (k[:, i, None] @ S)[:, 0]
            S = S + k[:, i, :, None] * (write[:, i] * (v[:, i] - stored))[:, None]
            out.append((q[:, i, None] @ S)[:, 0])
        return t.stack(out, 1)

    def inverse(q, k, v, write):
        M = t.eye(q.shape[1], dtype=q.dtype) + write * (k @ k.mT).tril(-1)
        return (q @ k.mT).tril() @ (t.linalg.inv(M) @ (write * v))

    for good in (loop, inverse):
        lesson_tests.test_delta_mixer(good)

    def variant(diagonal=-1, strength_on_columns=False, forget_strength=False, read_before=False):
        def fn(q, k, v, write):
            overlap = (k @ k.mT).tril(diagonal)
            scaled = overlap * write.mT if strength_on_columns else overlap if forget_strength else write * overlap
            u = t.linalg.solve_triangular(t.eye(q.shape[1], dtype=q.dtype) + scaled, write * v, upper=False)
            return (q @ k.mT).tril(-1 if read_before else 0) @ u
        return fn

    def plain_sum(q, k, v, write):
        return (q @ k.mT).tril() @ (write * v)

    for wrong in (variant(diagonal=0), variant(strength_on_columns=True), variant(forget_strength=True), variant(read_before=True), plain_sum):
        fails(lesson_tests.test_delta_mixer, wrong)


def test_transplant_accepts_a_loop_and_rejects_wrong_ones():
    def loop(model, batch, swap):
        vectors, donors = model.written(batch).clone(), model.written(swap.batch)
        for b, position in enumerate(swap.update.tolist()):
            vectors[b, position] = donors[b, position]
        change = model(batch, written=vectors) - model(batch)
        return t.stack([change[b, :, value] for b, value in enumerate(swap.other_old.tolist())])

    lesson_tests.test_transplant_update(loop)

    def variant(everywhere=False, twin_run=False, real_old=False, reversed_sign=False):
        def fn(model, batch, swap):
            rows = t.arange(len(swap.update))
            base, donor = (swap.batch, batch) if twin_run else (batch, swap.batch)
            vectors = model.written(base).clone()
            if everywhere:
                vectors = model.written(donor)
            else:
                vectors[rows, swap.update] = model.written(donor)[rows, swap.update]
            change = model(base, written=vectors) - model(base)
            out = change[rows, :, batch.old[rows, swap.query] if real_old else swap.other_old]
            return -out if reversed_sign else out
        return fn

    for wrong in (variant(everywhere=True), variant(twin_run=True), variant(real_old=True), variant(reversed_sign=True)):
        fails(lesson_tests.test_transplant_update, wrong)


def test_streams_and_batches_say_what_they_promise():
    utils = sol.utils
    for seed in range(5):
        s = utils.fact_stream(12, 16, seed)
        assert s.updated.sum() == 6 and len(s.keys) == 19 and (s.latest[s.updated] != s.old[s.updated]).all()
        for key, latest, old, updated, age in zip(s.fact_keys, s.latest, s.old, s.updated, s.age):
            places = np.flatnonzero((s.keys == key).all(1))
            assert len(places) == 1 + updated and s.values[places[-1]].argmax() == latest and s.values[places[0]].argmax() == old
            assert len(s.keys) - 1 - places[-1] == age and age > 0  # nobody asks for the last write
    batch = utils.overwrite_batch(32, 6, seed=1)
    swap = utils.swap_old_value(batch)
    n_writes = batch.keys.shape[1] - 6
    assert n_writes == 10 and t.equal(batch.keys, swap.batch.keys)
    for b in range(32):
        for f in range(6):
            places = (batch.keys[b, :n_writes] == batch.keys[b, n_writes + f]).nonzero().flatten().tolist()
            assert len(places) == 1 + int(batch.updated[b, f]) and places[-1] < n_writes - 1
            assert batch.values[b, places[-1]] == batch.answers[b, f] and batch.values[b, places[0]] == batch.old[b, f]
            if f == int(swap.query[b]):
                assert places[1] == int(swap.update[b]) and (batch.values[b] != swap.batch.values[b]).nonzero().flatten().tolist() == [places[0]]
        assert int(swap.other_old[b]) not in batch.values[b].tolist() and int(swap.other_old[b]) < 16


def test_memories_match_a_loop_over_the_tokens():
    gen = t.Generator().manual_seed(0)
    for length in (1, 16, 17, 40):
        q, k, v = (t.randn(2, length, 6, generator=gen, dtype=t.float64) for _ in range(3))
        write = t.rand(2, length, 1, generator=gen, dtype=t.float64)
        for gates, mixer in ((1, sol.utils.sum_mixer), (1, sol.utils.gated_mixer), (6, sol.utils.channel_gated_mixer)):
            keep = t.rand(2, length, gates, generator=gen, dtype=t.float64)
            S, out = t.zeros(2, 6, 6, dtype=t.float64), []
            for i in range(length):
                S = (S if mixer is sol.utils.sum_mixer else S * keep[:, i, :, None]) + k[:, i, :, None] * (write * v)[:, i, None]
                out.append((q[:, i, None] @ S)[:, 0])
            assert t.allclose(mixer(q, k, v, write, keep), t.stack(out, 1), atol=1e-10)


def test_putting_back_the_same_vectors_changes_nothing():
    model = sol.utils.OverwriteLM(sol.utils.sum_mixer, 32, 0, n_layers=2)
    batch = sol.utils.overwrite_batch(8, 6, seed=2)
    with t.no_grad():
        assert t.allclose(model(batch, written=model.written(batch)), model(batch), atol=1e-5)
        assert not t.allclose(model(batch, hide_first_read=True), model(batch), atol=1e-3)
