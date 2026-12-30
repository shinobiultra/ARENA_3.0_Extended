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


def test_wrong_kernel_attention_and_retention_fail():
    def with_zero_for_every_empty_row_forgotten(q, k, v):
        weights = np.tril(q @ k.T)
        if (q < 0).any():
            raise ValueError
        with np.errstate(all="ignore"):
            return (weights / weights.sum(1, keepdims=True)) @ v

    def not_causal(q, k, v):
        if (q < 0).any():
            raise ValueError
        weights = q @ k.T
        return weights / np.maximum(weights.sum(1, keepdims=True), 1e-9) @ v

    def queries_as_keys(q, k, v):
        return sol.kernel_attention_parallel(q, q, v)

    for wrong in (with_zero_for_every_empty_row_forgotten, not_causal, queries_as_keys):
        fails(lesson_tests.test_kernel_attention_parallel, wrong)

    def reads_before_writing(q, k, v):
        out, S, z = sol.kernel_attention_recurrent(q, k, v)
        return np.vstack([np.zeros_like(out[:1]), out[:-1]]), S, z

    fails(lesson_tests.test_kernel_attention_recurrent, reads_before_writing)

    def changes_the_callers_memory(q, k, v, gamma, initial=None):
        out, S = sol.retention_recurrent(q, k, v, gamma, initial)
        if initial is not None:
            initial[:] = S
        return out, S

    def fades_the_new_write_too(q, k, v, gamma, initial=None):
        S, out = np.zeros((k.shape[1], v.shape[1])) if initial is None else initial.copy(), []
        for i in range(len(q)):
            S = gamma * (S + np.outer(k[i], v[i]))
            out.append(q[i] @ S)
        return np.array(out), S

    for wrong in (changes_the_callers_memory, fades_the_new_write_too):
        fails(lesson_tests.test_retention_recurrent, wrong)
    fails(lesson_tests.test_retention_chunkwise, lambda q, k, v, gamma, chunk_size: (np.concatenate([sol.retention_parallel(*(x[i : i + chunk_size] for x in (q, k, v)), gamma) for i in range(0, len(q), chunk_size)]), k.T @ v))

    def overflows(keys, values, decay, bonus):
        a, b, out = 0.0, 0.0, []
        with np.errstate(all="ignore"):
            for key, value in zip(keys, values):
                now = np.exp(bonus + key)
                out.append((a + now * value) / (b + now))
                a, b = decay * a + np.exp(key) * value, decay * b + np.exp(key)
        return np.array(out)

    fails(lesson_tests.test_rwkv_wkv, overflows)


def test_given_numpy_functions_match_hand_worked_numbers():
    np.testing.assert_allclose(sol.positive_features(np.array([[-2.0, 0.0, 3.0, 1000.0]])), [[np.exp(-2), 1, 4, 1001]])
    q, v = np.ones((3, 1)), np.array([[1.0], [2.0], [4.0]])
    np.testing.assert_allclose(sol.retention_parallel(q, q, v, 0.5), [[1], [2.5], [5.25]])
    np.testing.assert_allclose(sol.retention_parallel(q, q, v, 0), v)
    np.testing.assert_allclose(sol.causal_softmax_attention(np.zeros((3, 2)), np.ones((3, 2)), v), [[1], [1.5], [7 / 3]])
    np.testing.assert_allclose(sol.causal_softmax_attention(q * 1000, q, v), [[1], [1.5], [7 / 3]])  # no overflow
    np.testing.assert_allclose(sol.decay_horizon(np.array([0.0, 0.5, 1.0]), 0.125), [1, 3, np.inf])
    assert sol.decay_horizon(0.95) == 90 and 0.95**90 <= 0.01 < 0.95**89
    x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    np.testing.assert_allclose(sol.time_mix(x, 0), [[0, 0], [1, 2], [3, 4]])
    np.testing.assert_allclose(sol.time_mix(x, np.array([0.25, 0.75]))[0], [0.25, 1.5])
    x = np.array([[-2.0, 3.0], [1.0, -1.0]])
    np.testing.assert_allclose(sol.rwkv_channel_mix(x, x, np.eye(2), np.eye(2), np.zeros((2, 2))), [[0, 4.5], [0.5, 0]])


def test_loader_maps_names_transposes_and_decay():
    gen, d, hidden, prefix = t.Generator().manual_seed(0), 3, 5, "rwkv.blocks.2."
    shapes = {f"attention.time_mix_{x}": (1, 1, d) for x in ("key", "value", "receptance")}
    shapes |= {f"feed_forward.time_mix_{x}": (1, 1, d) for x in ("key", "receptance")}
    shapes |= {f"attention.{x}.weight": (d, d) for x in ("key", "value", "receptance", "output")}
    shapes |= {"feed_forward.key.weight": (hidden, d), "feed_forward.value.weight": (d, hidden), "feed_forward.receptance.weight": (d, d)}
    shapes |= {name: (d,) for name in ("attention.time_decay", "attention.time_first", "ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias")}
    stored = {prefix + name: t.randn(*shape, generator=gen) for name, shape in shapes.items()}
    raw = {name: stored[prefix + name].double().numpy() for name in shapes}
    w = sol.load_rwkv4_block(stored, 2)
    assert all(x.dtype == np.float64 for x in w.values()) and len(w) == len(shapes)
    np.testing.assert_allclose(w["decay"], np.exp(-np.exp(raw["attention.time_decay"])))
    np.testing.assert_allclose(w["bonus"], raw["attention.time_first"])
    np.testing.assert_allclose(w["mix_cr"], raw["feed_forward.time_mix_receptance"].reshape(-1))
    for ours, theirs in {"K": "attention.key", "O": "attention.output", "CK": "feed_forward.key", "CV": "feed_forward.value"}.items():
        np.testing.assert_allclose(w[ours], raw[theirs + ".weight"].T)
    np.testing.assert_allclose(w["ln2_b"], raw["ln2.bias"])


def test_wrong_horizons_fail():
    fails(lesson_tests.test_channel_memory_horizon, lambda w, remaining=0.01: sol.decay_horizon(np.exp(-np.exp(w)), remaining))
    fails(lesson_tests.test_channel_memory_horizon, lambda w, remaining=0.01: np.floor(-np.log(remaining) / np.exp(w)))
    fails(lesson_tests.test_channel_memory_horizon, lambda w, remaining=0.01: np.ceil(-np.log(remaining) / w))


def test_mqar_batch_asks_for_every_distinct_key_once():
    utils = sol.utils
    for n_pairs in (1, 4, 16):
        b = sol.mqar_batch(32, n_pairs, seed=3)
        assert b.keys.shape == b.values.shape == b.answers.shape == (32, 2 * n_pairs)
        assert (b.values[:, n_pairs:] == utils.N_VALUES).all() and (b.answers[:, :n_pairs] == -100).all()
        for row in range(32):
            written = dict(zip(b.keys[row, :n_pairs].tolist(), b.values[row, :n_pairs].tolist()))
            asked = b.keys[row, n_pairs:].tolist()
            assert len(written) == n_pairs and sorted(asked) == sorted(written)
            assert [written[key] for key in asked] == b.answers[row, n_pairs:].tolist()
    assert t.equal(sol.mqar_batch(8, 4, seed=1).keys, sol.mqar_batch(8, 4, seed=1).keys)
    assert not t.equal(sol.mqar_batch(8, 4, seed=1).keys, sol.mqar_batch(8, 4, seed=2).keys)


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

    def detached(name):
        def fn(q, k, v):
            inputs = {"q": q, "k": k, "v": v}
            return sol.linear_attention_torch(**{**inputs, name: inputs[name].detach()})
        return fn

    for wrong in (non_causal, unnormalized, relu_features, state_grows, *(detached(name) for name in "qkv")):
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

    def shuffled_by(new_values):
        def fn(models, pairs, shuffle_values=False):
            if not shuffle_values:
                return sol.recall_vs_pairs(models, pairs)
            out = {name: np.zeros((len(runs), len(pairs))) for name, runs in models.items()}
            for j, n in enumerate(pairs):
                b, asked = sol.mqar_batch(256, n, seed=10_000 + n), slice(n, None)
                values = t.cat([new_values(b.values[:, :n]), b.values[:, n:]], 1)
                for name, runs in models.items():
                    out[name][:, j] = [float((m(b.keys, values).argmax(-1) == b.answers)[:, asked].float().mean()) for m in runs]
            return out
        return fn

    gen = t.Generator().manual_seed(0)
    lesson_tests.test_recall_vs_pairs(shuffled_by(lambda v: v.gather(1, t.rand(v.shape, generator=gen).argsort(-1))), sol.mqar_batch)
    across_sequences = shuffled_by(lambda v: v[t.randperm(len(v), generator=gen)])
    everywhere = shuffled_by(lambda v: v.flatten()[t.randperm(v.numel(), generator=gen)].view_as(v))
    one_order_for_all = shuffled_by(lambda v: v.flip(1))
    for wrong in (over_all_positions, ignores_shuffle, across_sequences, everywhere, one_order_for_all):
        fails(lesson_tests.test_recall_vs_pairs, wrong, sol.mqar_batch)


def test_wrong_rwkv_blocks_fail():
    def variant(channel_input="after", channel_mixes=("mix_ck", "mix_cr"), affine=(True, True), gate_mix="mix_r"):
        def fn(x, w):
            def norm(x, half):
                z = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
                return z * w.get(f"ln{half}_w", 1) + w.get(f"ln{half}_b", 0) if affine[half - 1] else z

            z = norm(x, 1)
            gate = 1 / (1 + np.exp(-(sol.time_mix(z, w[gate_mix]) @ w["R"])))
            memory = sol.rwkv_wkv(sol.time_mix(z, w["mix_k"]) @ w["K"], sol.time_mix(z, w["mix_v"]) @ w["V"], w["decay"], w["bonus"])
            after = x + (gate * memory) @ w["O"]
            z = norm(after if channel_input == "after" else x, 2)
            return after + sol.rwkv_channel_mix(*(sol.time_mix(z, w[mix]) for mix in channel_mixes), w["CK"], w["CV"], w["CR"])

        return fn

    lesson_tests.test_rwkv_block(variant())
    for wrong in (
        dict(channel_input="block"),
        dict(channel_mixes=("mix_ck", "mix_ck")),
        dict(channel_mixes=("mix_cr", "mix_ck")),
        dict(affine=(False, True)),
        dict(affine=(True, False)),
        dict(gate_mix="mix_k"),
    ):
        fails(lesson_tests.test_rwkv_block, variant(**wrong))


# ---------------------------------------------------------------- Part 4: replace one fact, keep the rest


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

    def mean_of_the_streams(write, streams):
        return np.mean([sol.replace_and_keep(write, [s]) for s in streams], axis=0)

    for wrong in (scored("old"), scored("latest", swap=True), scored("latest", together=True), last_stream_only, mean_of_the_streams):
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

    def keys_detached_in_the_system(q, k, v, write):
        fixed = k.detach()
        u = t.linalg.solve_triangular(t.eye(q.shape[1], dtype=q.dtype) + write * (fixed @ fixed.mT).tril(-1), write * v, upper=False)
        return (q @ k.mT).tril() @ u

    def detached(name):
        def fn(q, k, v, write):
            inputs = {"q": q, "k": k, "v": v, "write": write}
            return sol.delta_mixer(**{**inputs, name: inputs[name].detach()})
        return fn

    wrong_values = (variant(diagonal=0), variant(strength_on_columns=True), variant(forget_strength=True), variant(read_before=True), plain_sum)
    for wrong in (*wrong_values, keys_detached_in_the_system, *(detached(name) for name in ("q", "k", "v", "write"))):
        fails(lesson_tests.test_delta_mixer, wrong)


def transplant_variant(everywhere=False, run_on_twin=False, twin_receives=False, sign=1, absolute=False, subtract=True, only_the_update=False, centred=False):
    @t.no_grad()
    def fn(model, batch, swap):
        rows = t.arange(len(swap.update))
        receiver, donor = (swap.batch, batch) if twin_receives else (batch, swap.batch)
        vectors = model.written(receiver).clone()
        if everywhere:
            vectors = model.written(donor)
        else:
            vectors[rows, swap.update] = model.written(donor)[rows, swap.update]
        intact = model.written(receiver)
        if only_the_update:  # all other writes left out of both runs
            alone = t.zeros_like(vectors)
            alone[rows, swap.update] = 1
            vectors, intact = vectors * alone, intact * alone
        patched = model(swap.batch if run_on_twin else receiver, written=vectors)
        change = sign * (patched - model(receiver, written=intact)) if subtract else patched
        if centred:
            change = change - change.mean(-1, keepdim=True)
        return change.abs() if absolute else change

    return fn


@pytest.mark.parametrize(
    "wrong",
    [
        dict(everywhere=True),
        dict(sign=-1),
        dict(subtract=False),
        dict(absolute=True),
        dict(run_on_twin=True),
        dict(twin_receives=True),
        dict(twin_receives=True, sign=-1),
        dict(only_the_update=True),
        dict(centred=True),
    ],
    ids=str,
)
def test_wrong_transplants_fail(wrong):
    with pytest.raises(AssertionError):
        lesson_tests.test_transplant_update(transplant_variant(**wrong))


def test_transplant_accepts_a_loop_and_wants_all_logits():
    @t.no_grad()
    def loop(model, batch, swap):
        vectors, donors = model.written(batch).clone(), model.written(swap.batch)
        for b, position in enumerate(swap.update.tolist()):
            vectors[b, position] = donors[b, position]
        return model(batch, written=vectors) - model(batch)

    lesson_tests.test_transplant_update(loop)
    lesson_tests.test_transplant_update(transplant_variant())
    fails(lesson_tests.test_transplant_update, lambda model, batch, swap: loop(model, batch, swap)[t.arange(len(swap.update)), :, swap.other_old])
    with pytest.raises(AssertionError, match="no_grad"):
        lesson_tests.test_transplant_update(loop.__wrapped__)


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
        seen = set(batch.values[b, :n_writes].tolist()) | set(swap.batch.values[b, :n_writes].tolist())
        assert set(swap.neither[b].nonzero().flatten().tolist()) == set(range(16)) - seen
    # the control twin changes one write of a fact that was never replaced; everything about red stays
    control = utils.swap_old_value(batch, change_untouched=True)
    assert t.equal(control.update, swap.update) and t.equal(control.query, swap.query) and t.equal(control.other_old, swap.other_old)
    between = utils.writes_between(batch)
    for b in range(32):
        (place,) = (batch.values[b] != control.batch.values[b]).nonzero().flatten().tolist()
        asked = (batch.keys[b, n_writes:] == batch.keys[b, place]).nonzero().item()
        assert not batch.updated[b, asked] and control.batch.values[b, place] == swap.other_old[b] and control.changed[b] == place
        # it comes before the update and as close to red's first write as possible, if there is such a fact at all
        red, update = int(swap.changed[b]), int(swap.update[b])
        assert batch.values[b, red] != swap.batch.values[b, red] and between[b, swap.query[b]] == update - red - 1
        single = [i for i in range(n_writes - 1) if batch.keys[b, : n_writes].tolist().count(int(batch.keys[b, i])) == 1]
        earlier = [i for i in single if i < update]
        if earlier:
            assert place < update and abs(place - red) == min(abs(i - red) for i in earlier)
        else:
            assert place > update
        for f in range(6):
            places = (batch.keys[b, :n_writes] == batch.keys[b, n_writes + f]).nonzero().flatten().tolist()
            assert between[b, f] == places[-1] - places[0] - 1
    # shuffling keeps the questions, the answers, the facts and the last write
    shuffled = utils.shuffle_writes(batch, seed=4)
    assert t.equal(shuffled.keys[:, n_writes - 1:], batch.keys[:, n_writes - 1:]) and t.equal(shuffled.values[:, n_writes - 1:], batch.values[:, n_writes - 1:])
    assert t.equal(shuffled.answers, batch.answers) and not t.equal(shuffled.keys, batch.keys)
    pairs = [sorted(zip(x.keys[b, :n_writes].tolist(), x.values[b, :n_writes].tolist())) for x in (batch, shuffled) for b in range(32)]
    assert pairs[:32] == pairs[32:]


def test_the_write_built_by_hand_only_changes_its_strength():
    """The check of the last experiment: here the length must carry everything and the direction nothing, although the map has a diagonal."""
    batch = sol.utils.overwrite_batch(2048, 8, seed=77)
    swap = sol.utils.swap_old_value(batch)
    own, twin, logits = sol.utils.strength_only_write(batch, swap)
    assert t.allclose(F.cosine_similarity(own, twin, dim=-1), t.ones(2048), atol=1e-5)
    lengths = [x.norm(dim=-1, keepdim=True) for x in (own, twin)]
    whole, direction, length = (logits(x) - logits(own) for x in (twin, twin / lengths[1] * lengths[0], own / lengths[0] * lengths[1]))
    assert direction.abs().max() < 1e-4 and t.allclose(length, whole, atol=1e-4)
    rows, others = t.arange(2048), ~F.one_hot(swap.other_old, 16).bool()
    assert whole[rows, swap.other_old].mean() < -2 and abs(whole[others].mean()) < 0.3


def test_a_perfect_reader_gets_half_of_the_replaced_facts_after_shuffling():
    batch = sol.utils.overwrite_batch(400, 8, seed=5)
    n_writes = batch.keys.shape[1] - 8

    def last_value(b):
        same = b.keys[:, None, :n_writes] == b.keys[:, n_writes:, None]
        return b.values.gather(1, (same * (t.arange(n_writes) + 1)).argmax(-1))

    for b, expected in ((batch, 1.0), (sol.utils.shuffle_writes(batch), 0.5)):
        right = last_value(b) == b.answers
        assert right[~b.updated].all() and abs(right[b.updated].float().mean() - expected) < 0.05


def test_pushes_are_what_the_logits_lose_without_the_write():
    """Take red's update out of the last memory's read, keep both scales of the intact run, and compare the loss with the push."""
    utils = sol.utils
    for n_layers in (1, 2):
        model = utils.OverwriteLM(utils.sum_mixer, 32, 1, n_layers)
        batch = utils.overwrite_batch(16, 6, seed=3)
        swap = utils.swap_old_value(batch)
        pushes = model.pushes(batch, swap)
        assert pushes.shape == (n_layers, 2, 2)
        rows, n_writes, record = t.arange(16), batch.keys.shape[1] - 6, []
        with t.no_grad():
            model._run(batch, None, False, record)
            q, k, written, memory_read = record[-2]
            ask = n_writes + swap.query
            end, intact = record[-1][rows, ask], memory_read[rows, ask]
            without = intact - (q[rows, ask] * k[rows, swap.update]).sum(-1, keepdim=True) * written[rows, swap.update]

            def scale(x):
                return (x.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt()

            def logits(x):
                return model.head((x - x.mean(-1, keepdim=True)) / scale(end) * model.final_norm.weight + model.final_norm.bias)

            sent = [model.layers[-1]["o"]((x - x.mean(-1, keepdim=True)) / scale(intact)) for x in (intact, without)]
            np.testing.assert_allclose(logits(end).numpy(), model(batch)[rows, swap.query].numpy(), atol=1e-4)
            push = logits(end) - logits(end - sent[0] + sent[1])
            absent = ~F.one_hot(batch.values[:, :n_writes], 16).bool().any(1)
            for m, value in enumerate((batch.old, batch.answers)):
                expected = np.mean([(push[b, value[b, swap.query[b]]] - push[b][absent[b]].mean()).item() for b in range(16)])
                assert abs(expected - pushes[-1, 1, m]) < 1e-3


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
