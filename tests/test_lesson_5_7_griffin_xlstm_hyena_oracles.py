"""5.7 Griffin, xLSTM, Hyena and hybrids: the lesson tests pass on the solutions and fail on deliberately wrong variants.

Also checks that the batched PyTorch cores in `utils.py` (which the Part 5 models train through) agree with the NumPy cores the learner builds.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import torch as t

MODULE = "chapter5_modern_architectures.exercises.part7_griffin_xlstm_hyena"
sol = importlib.import_module(MODULE + ".solutions")
lesson_tests = importlib.import_module(MODULE + ".tests")
utils = importlib.import_module(MODULE + ".utils")
t.set_num_threads(4)


@pytest.mark.parametrize("name", [n for n in dir(lesson_tests) if n.startswith("test_")])
def test_lesson_test_passes_on_solution(name):
    getattr(lesson_tests, name)(getattr(sol, name[len("test_"):]))


def fails(test, *wrongs):
    for wrong in wrongs:
        with pytest.raises((AssertionError, ValueError, RuntimeError, KeyError, IndexError, FloatingPointError)):
            with np.errstate(all="raise"):
                test(wrong)


# ------------------------------------------------------------------------------------------------ Part 1
def test_wrong_rg_coefficients_fail():
    def no_softplus(g, d, c=8.0):
        return np.exp(-c * np.asarray(d) / (1 + np.exp(-np.asarray(g))))

    def no_gate(g, d, c=8.0):
        return np.exp(-c * np.logaddexp(0.0, np.asarray(d)) * np.ones_like(np.asarray(g)))

    def overflows(g, d, c=8.0):
        return np.exp(-c * np.log(1 + np.exp(np.asarray(d))) / (1 + np.exp(-np.asarray(g))))

    fails(lesson_tests.test_rg_coefficients, no_softplus, no_gate, overflows)


def test_wrong_rg_lru_step_fails():
    def no_variance_scaling(x, p, a, g):
        return np.asarray(a) * p + g * x

    def gate_on_state(x, p, a, g):
        return np.asarray(a) * p * g + np.sqrt(1 - np.asarray(a) ** 2) * x

    def accepts_bad_coefficient(x, p, a, g):
        return np.asarray(a) * p + np.sqrt(np.abs(1 - np.asarray(a) ** 2)) * g * x

    fails(lesson_tests.test_rg_lru_step, no_variance_scaling, gate_on_state, accepts_bad_coefficient)


def test_wrong_rg_lru_scan_fails():
    def reset_after_write(x, a, g, resets=None):
        x = np.asarray(x)
        a = np.broadcast_to(a, x.shape)
        g = np.broadcast_to(g, x.shape)
        resets = np.zeros(len(x), bool) if resets is None else np.asarray(resets, bool)
        h, out = np.zeros(x.shape[1]), []
        for i in range(len(x)):
            h = sol.rg_lru_step(x[i], h, a[i], g[i])
            if resets[i]:
                h = np.zeros_like(h)
            out.append(h.copy())
        return np.asarray(out)

    def ignores_resets(x, a, g, resets=None):
        return sol.rg_lru_scan(x, a, g)

    fails(lesson_tests.test_rg_lru_scan, reset_after_write, ignores_resets)


def test_wrong_local_attention_fails():
    def one_too_wide(q, k, v, window):
        return sol.local_attention(q, k, v, window + 1)

    def unscaled(q, k, v, window):
        out = []
        for i in range(len(q)):
            s = max(0, i - window + 1)
            w = np.exp(q[i] @ k[s : i + 1].T)
            out.append((w / w.sum()) @ v[s : i + 1])
        return np.asarray(out)

    def sees_future(q, k, v, window):
        out = []
        for i in range(len(q)):
            s, e = max(0, i - window + 1), min(len(q), i + 2)
            sc = q[i] @ k[s:e].T / np.sqrt(q.shape[1])
            w = np.exp(sc - sc.max())
            out.append((w / w.sum()) @ v[s:e])
        return np.asarray(out)

    fails(lesson_tests.test_local_attention, one_too_wide, unscaled, sees_future)


def test_wrong_griffin_block_fails():
    def sigmoid_gate(x, Wi, Wg, Wo, conv, a, g):
        proj = x @ Wi
        filt = np.stack([np.convolve(proj[:, c], conv[:, c])[: len(x)] for c in range(proj.shape[1])], 1)
        return x + (1 / (1 + np.exp(-(x @ Wg))) * sol.rg_lru_scan(filt, a, g)) @ Wo

    def no_residual(x, *args):
        return sol.griffin_recurrent_block(x, *args) - x

    def no_gate(x, Wi, Wg, Wo, conv, a, g):
        proj = x @ Wi
        filt = np.stack([np.convolve(proj[:, c], conv[:, c])[: len(x)] for c in range(proj.shape[1])], 1)
        return x + sol.rg_lru_scan(filt, a, g) @ Wo

    fails(lesson_tests.test_griffin_recurrent_block, sigmoid_gate, no_residual, no_gate)


# ------------------------------------------------------------------------------------------------ Part 2
def test_wrong_slstm_fails():
    def unstabilized_step(z, li, lf, o, state):
        c, n, m = state
        next_c, next_n = np.exp(lf) * c + np.exp(li) * z, np.exp(lf) * n + np.exp(li)
        return o * next_c / next_n, (next_c, next_n, m)

    def scales_only_c(z, li, lf, o, state):
        c, n, m = state
        nm = np.maximum(lf + m, li)
        f, i = np.exp(lf + m - nm), np.exp(li - nm)
        return o * (f * c + i * z), (f * c + i * z, f * n + np.exp(li - 0), nm)

    def forgetless_scan(values, li, lf, og=1.0):
        return sol.slstm_scan(values, li, np.zeros_like(lf) if np.ndim(lf) else 0.0, og)

    def unnormalized_scan(values, li, lf, og=1.0):
        h = sol.slstm_scan(values, li, lf, og)
        return h * np.cumsum(np.ones_like(h), 0)

    with np.errstate(all="ignore"):
        for wrong in (unstabilized_step, scales_only_c):
            with pytest.raises((AssertionError, ValueError, FloatingPointError)):
                lesson_tests.test_slstm_step(wrong)
    fails(lesson_tests.test_slstm_scan, forgetless_scan, unnormalized_scan)


def test_wrong_mlstm_fails():
    def unscaled_keys(q, k, v, ig, fg, og, state):
        C, n = state
        C = fg * C + ig * np.outer(v, k)
        n = fg * n + ig * k
        return og * (C @ q) / max(abs(float(n @ q)), 1.0), (C, n)

    def no_floor(q, k, v, ig, fg, og, state):
        C, n = state
        sk = k / np.sqrt(len(k))
        C = fg * C + ig * np.outer(v, sk)
        n = fg * n + ig * sk
        return og * (C @ q) / abs(float(n @ q)) if float(n @ q) != 0 else np.full(len(v), np.nan), (C, n)

    def transposed_state_scan(q, k, v, ig, fg):
        out, C, n = sol.mlstm_scan(q, k, v, ig, fg)
        return out, C.T, n

    def abs_sum_normalizer(q, k, v, ig, fg):
        T = len(q)
        ig, fg = np.broadcast_to(ig, (T,)), np.broadcast_to(fg, (T,))
        w = np.zeros((T, T))
        for t_ in range(T):
            for s in range(t_ + 1):
                w[t_, s] = ig[s] * np.prod(fg[s + 1 : t_ + 1])
        scores = (q @ k.T) / np.sqrt(k.shape[1]) * w
        return (scores @ v) / np.maximum(np.abs(scores).sum(1, keepdims=True), 1)

    def no_floor_parallel(q, k, v, ig, fg):
        T = len(q)
        ig, fg = np.broadcast_to(ig, (T,)), np.broadcast_to(fg, (T,))
        w = np.zeros((T, T))
        for t_ in range(T):
            for s in range(t_ + 1):
                w[t_, s] = ig[s] * np.prod(fg[s + 1 : t_ + 1])
        scores = (q @ k.T) / np.sqrt(k.shape[1]) * w
        return (scores @ v) / np.abs(scores.sum(1, keepdims=True))

    with np.errstate(all="ignore"):
        fails(lesson_tests.test_mlstm_step, unscaled_keys, no_floor)
        fails(lesson_tests.test_mlstm_scan, transposed_state_scan)
        fails(lesson_tests.test_mlstm_parallel, abs_sum_normalizer, no_floor_parallel)


# ------------------------------------------------------------------------------------------------ Part 3
def test_wrong_fft_fails():
    def circular(x, kernel):
        n = len(x)
        return np.fft.irfft(np.fft.rfft(x, n=n, axis=0) * np.fft.rfft(kernel, n=n, axis=0), n=n, axis=0)

    def anti_causal(x, kernel):
        return sol.fft_causal_convolution(x[::-1], kernel)[::-1]

    fails(lesson_tests.test_fft_causal_convolution, circular, anti_causal)


def test_wrong_implicit_filter_fails():
    def no_sine(length, W1, W2, decay):
        tt = np.arange(length, dtype=float) / max(length - 1, 1)
        pos = np.stack([tt, np.cos(np.pi * tt), np.sin(np.pi * tt)], 1)
        return (pos @ W1 @ W2) * np.exp(-np.arange(length)[:, None] * decay)

    def decay_in_normalized_time(length, W1, W2, decay):
        tt = np.arange(length, dtype=float) / max(length - 1, 1)
        pos = np.stack([tt, np.cos(np.pi * tt), np.sin(np.pi * tt)], 1)
        return (np.sin(pos @ W1) @ W2) * np.exp(-tt[:, None] * decay)

    def no_window(length, W1, W2, decay):
        return sol.implicit_filter(length, W1, W2, 0.0 * np.asarray(decay))

    fails(lesson_tests.test_implicit_filter, no_sine, decay_in_normalized_time, no_window)


def test_wrong_hyena_fails():
    def gates_after(values, g1, g2, f1, f2):
        return g1 * g2 * sol.fft_causal_convolution(sol.fft_causal_convolution(values, f1), f2)

    def one_filter(values, g1, g2, f1, f2):
        return g2 * sol.fft_causal_convolution(g1 * values, f2)

    def swapped_gates(values, g1, g2, f1, f2):
        return sol.hyena_order_two(values, g2, g1, f1, f2)

    fails(lesson_tests.test_hyena_order_two, gates_after, one_filter, swapped_gates)


# ------------------------------------------------------------------------------------------------ Part 4
def test_wrong_hybrid_fails():
    def attention_on_input(x, a, g, Wq, Wk, Wv, window):
        h = x + sol.rg_lru_scan(x, a, g)
        return h + sol.local_attention(x @ Wq, x @ Wk, x @ Wv, window)

    def ensemble(x, a, g, Wq, Wk, Wv, window):
        return 0.5 * ((x + sol.rg_lru_scan(x, a, g)) + (x + sol.local_attention(x @ Wq, x @ Wk, x @ Wv, window)))

    def attention_first(x, a, g, Wq, Wk, Wv, window):
        h = x + sol.local_attention(x @ Wq, x @ Wk, x @ Wv, window)
        return h + sol.rg_lru_scan(h, a, g)

    fails(lesson_tests.test_hybrid_stack, attention_on_input, ensemble, attention_first)


def test_wrong_retained_fraction_fails():
    fails(
        lesson_tests.test_retained_fraction,
        lambda x: np.asarray(x, float) / np.max(np.abs(x)),
        lambda x: np.asarray(x, float) / np.asarray(x, float)[0] if len(x) and np.asarray(x)[0] != 0 else np.asarray(x, float),
        lambda x: np.asarray(x, float) / np.asarray(x, float)[1] if len(x) > 1 else np.asarray(x, float),
    )


def test_wrong_trace_error_fails():
    fails(
        lesson_tests.test_trace_error,
        lambda a, b: float(np.sum((np.asarray(a) - np.asarray(b)) ** 2)),
        lambda a, b: float(np.mean(np.abs(np.asarray(a) - np.asarray(b)))),
        lambda a, b: float(np.mean((np.asarray(a) - np.asarray(b)) ** 2)) if np.shape(a) == np.shape(b) else float(np.mean((np.asarray(a) - np.asarray(b)) ** 2)),
    )


# ------------------------------------------------------------------------------------------------ Part 5
def test_wrong_length_sweeps_fail():
    def over_all_positions(model, task, lengths, n_seqs=128, chunk=32, device="cpu"):
        out = []
        for length in lengths:
            b = utils.TASKS[task](n_seqs, length, seed=10_000 + length)
            with t.no_grad():
                p = model(b.keys, b.values).argmax(-1)
            out.append(float((p == b.answers.clamp(min=0)).float().mean()))
        return np.array(out)

    def last_position_only(model, task, lengths, n_seqs=128, chunk=32, device="cpu"):
        out = []
        for length in lengths:
            b = utils.TASKS[task](n_seqs, length, seed=10_000 + length)
            with t.no_grad():
                p = model(b.keys, b.values).argmax(-1)
            out.append(float((p[:, -1] == b.answers[:, -1]).float().mean()))
        return np.array(out)

    def first_length_only(model, task, lengths, n_seqs=128, chunk=32, device="cpu"):
        return np.array([sol.length_sweep(model, task, lengths[:1], n_seqs, chunk, device)[0]] * len(lengths))

    def drops_remainder_chunk(model, task, lengths, n_seqs=128, chunk=32, device="cpu"):
        return sol.length_sweep(model, task, lengths, n_seqs - n_seqs % chunk, chunk, device)

    def wrong_seed(model, task, lengths, n_seqs=128, chunk=32, device="cpu"):
        out = []
        for length in lengths:
            b = utils.TASKS[task](n_seqs, length, seed=1)
            with t.no_grad():
                p = model(b.keys, b.values).argmax(-1)
            mask = b.answers != -100
            out.append(float((p[mask] == b.answers[mask]).float().mean()))
        return np.array(out)

    fails(lesson_tests.test_length_sweep, over_all_positions, last_position_only, first_length_only, drops_remainder_chunk, wrong_seed)


# ------------------------------------------------------------------------------------------------ the batched cores agree with the NumPy ones
def test_rg_lru_torch_matches_numpy():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 9, 3))
    gate_logits, lam, ig = rng.normal(size=(2, 9, 3)), rng.normal(size=3), 1 / (1 + np.exp(-rng.normal(size=(2, 9, 3))))
    a_np = sol.rg_coefficients(gate_logits, lam)
    a_t = utils.rg_coefficients_torch(t.tensor(gate_logits), t.tensor(lam)).numpy()
    np.testing.assert_allclose(a_t, a_np, rtol=1e-12)
    h = utils.decayed_sum(t.tensor(a_np).log(), t.tensor(np.sqrt(1 - a_np**2) * ig * x)).numpy()
    for b in range(2):
        np.testing.assert_allclose(h[b], sol.rg_lru_scan(x[b], a_np[b], ig[b]), rtol=1e-9, atol=1e-12)


def test_slstm_torch_matches_numpy():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(2, 8, 3))
    log_i, log_f, o = rng.normal(size=(2, 8, 3)) * 2, -np.abs(rng.normal(size=(2, 8, 3))), rng.uniform(size=(2, 8, 3))
    h = utils.slstm_memory(t.tensor(z), t.tensor(log_i), t.tensor(log_f), t.tensor(o)).numpy()
    for b in range(2):
        np.testing.assert_allclose(h[b], sol.slstm_scan(z[b], log_i[b], log_f[b], o[b]), rtol=1e-9, atol=1e-12)


def test_mlstm_torch_matches_numpy():
    rng = np.random.default_rng(2)
    q, k, v = rng.normal(size=(2, 7, 4)), rng.normal(size=(2, 7, 4)), rng.normal(size=(2, 7, 3))
    ig, fg = rng.uniform(0.1, 1, size=(2, 7)), rng.uniform(0.5, 1, size=(2, 7))
    h = utils.mlstm_memory(t.tensor(q), t.tensor(k), t.tensor(v), t.tensor(ig), t.tensor(fg)).numpy()
    for b in range(2):
        np.testing.assert_allclose(h[b], sol.mlstm_scan(q[b], k[b], v[b], ig[b], fg[b])[0], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(h[b], sol.mlstm_parallel(q[b], k[b], v[b], ig[b], fg[b]), rtol=1e-9, atol=1e-12)


def test_hyena_torch_matches_numpy():
    rng = np.random.default_rng(3)
    v, g1, g2 = (rng.normal(size=(2, 10, 3)) for _ in range(3))
    f1, f2 = rng.normal(size=(10, 3)), rng.normal(size=(6, 3))
    h = utils.hyena_core(t.tensor(v), t.tensor(g1), t.tensor(g2), t.tensor(f1), t.tensor(f2)).numpy()
    for b in range(2):
        np.testing.assert_allclose(h[b], sol.hyena_order_two(v[b], g1[b], g2[b], f1, f2), atol=1e-10)
    filt = utils.ImplicitFilter(3, hidden=5, reference_length=9).double()
    want = sol.implicit_filter(9, filt.W1.detach().numpy(), filt.W2.detach().numpy(), filt.log_decay.exp().detach().numpy())
    np.testing.assert_allclose(filt(9).detach().numpy(), want, atol=1e-10)


def test_local_attention_torch_matches_numpy():
    rng = np.random.default_rng(4)
    q, k, v = (rng.normal(size=(8, 4)) for _ in range(3))
    for window in (1, 3, 8):
        got = utils.local_attention_torch(*(t.tensor(a)[None, None] for a in (q, k, v)), window)[0, 0].numpy()
        np.testing.assert_allclose(got, sol.local_attention(q, k, v, window), atol=1e-10)


@pytest.mark.parametrize("kind", utils.KINDS + utils.CONTROLS)
def test_models_are_causal_and_about_the_same_size(kind):
    model = utils.TinyLM(kind).eval()
    batch = utils.mqar_batch(2, 32, seed=0)
    keys, values = batch.keys, batch.values
    out = model(keys, values)
    keys2 = keys.clone()
    keys2[:, 20:] = (keys2[:, 20:] + 1) % utils.N_KEYS
    out2 = model(keys2, values)
    assert t.allclose(out[:, :20], out2[:, :20], atol=1e-5), f"{kind} looks at the future"
    assert 50_000 < utils.count_parameters(model) < 100_000
