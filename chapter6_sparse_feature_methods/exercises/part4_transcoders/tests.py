"""Tests for [6.4] Transcoders. Each test compares with a slow computation written out in loops, or a hand-made case."""

from __future__ import annotations

from collections import namedtuple

import torch as t
import torch.nn.functional as F


def _random_mlp(neurons=12, d=6, seed=0):
    g = t.Generator().manual_seed(seed)
    acts = t.randn(5, 3, neurons, generator=g)
    mean_acts = t.randn(neurons, generator=g)
    W_out = t.randn(neurons, d, generator=g) * t.linspace(0.2, 3.0, neurons)[:, None]
    bias = t.randn(d, generator=g)
    return acts, mean_acts, W_out, bias, mean_acts @ W_out + bias


def test_keep_neurons(keep_neurons):
    acts, mean_acts, W_out, bias, mean_out = _random_mlp()
    before = acts.clone()
    everything = keep_neurons(acts, mean_acts, W_out, mean_out, 12)
    assert everything.shape == (5, 3, 6), f"Expected shape (5, 3, 6), got {tuple(everything.shape)}. `acts` can have several leading axes."
    t.testing.assert_close(everything, acts @ W_out + bias, atol=1e-4, rtol=1e-4, msg="With all neurons kept, the output should be the real one. Neurons below their average count too, and the others stay at their average, not at zero.")

    # By hand: neuron 0 is far from its average but writes a short vector, neuron 1 is far below its average.
    hand = keep_neurons(t.tensor([5.0, -3.0, 1.0]), t.tensor([0.0, 0.0, 0.9]), t.tensor([[0.1, 0.0], [0.0, 1.0], [2.0, 0.0]]), t.tensor([1.0, 1.0]), 1)
    assert not t.allclose(hand, t.tensor([1.5, 1.0])), "You ranked by activation alone. Loudness is the length of what the difference writes."
    assert not t.allclose(hand, t.tensor([1.2, 1.0])), "A neuron far below its average is loud too. Rank by the size of the difference, whatever its sign."
    t.testing.assert_close(hand, t.tensor([1.0, -2.0]), msg="Neuron 1 is the loudest here: it's 3 below its average and writes a vector of length 1.")

    for n in (1, 4):
        got = keep_neurons(acts, mean_acts, W_out, mean_out, n)
        for i in range(5):
            for j in range(3):
                loud = [abs(float(acts[i, j, k] - mean_acts[k])) * float(W_out[k].norm()) for k in range(12)]
                expected = mean_out.clone()
                for k in sorted(range(12), key=lambda k: -loud[k])[:n]:
                    expected += (acts[i, j, k] - mean_acts[k]) * W_out[k]
                t.testing.assert_close(got[i, j], expected, atol=1e-4, rtol=1e-4, msg=f"Wrong output with n={n}. Each word has its own loudest neurons.")
    assert t.equal(acts, before), "Your function changed `acts` in place."
    print("All tests in `test_keep_neurons` passed!")


def test_closest_match(closest_match):
    # Partner 0 reads the same but writes something else, partner 1 is good at both, partner 2 is long but only so-so.
    read_a, write_a = t.tensor([[1.0, 0.0, 0.0]]), t.tensor([[0.0, 1.0, 0.0]])
    read_b = t.tensor([[1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [50.0, 0.0, 50.0]])
    write_b = t.tensor([[0.0, 0.62, 0.7846], [0.6, 0.8, 0.0], [0.0, 50.0, 50.0]])
    partner, reading, writing = closest_match(read_a, write_a, read_b, write_b)
    assert int(partner[0]) != 2, "Partner 2 has long vectors, but it doesn't point the same way. Normalise first."
    assert int(partner[0]) != 0, "Partner 0 reads the same but writes something else. Compare the smaller of the two cosines, not their sum or only one of them."
    t.testing.assert_close(t.stack([reading[0], writing[0]]), t.tensor([0.8, 0.8]), atol=1e-4, rtol=1e-4)

    g = t.Generator().manual_seed(1)
    A, B = [t.randn(23, 8, generator=g) for _ in range(2)], [t.randn(9, 8, generator=g) for _ in range(2)]
    got = closest_match(*A, *B, chunk=5)
    assert len(got) == 3 and all(v.shape == (23,) for v in got), "Return three tensors with one entry for each row of A, also when the last piece is shorter."
    cos = lambda u, v: float(u @ v / u.norm() / v.norm())
    for i in range(23):
        pairs = [(cos(A[0][i], B[0][j]), cos(A[1][i], B[1][j])) for j in range(9)]
        best = max(range(9), key=lambda j: min(pairs[j]))
        assert int(got[0][i]) == best, f"Row {i} of A should get partner {best}. One and the same row of B has to fit in reading and in writing."
        t.testing.assert_close(t.stack([got[1][i], got[2][i]]), t.tensor(pairs[best]), atol=1e-4, rtol=1e-4, msg="Return the two cosines of the chosen pair, reading first. Opposite directions are not a match.")
    print("All tests in `test_closest_match` passed!")


Dictionary = namedtuple("Dictionary", ["W_enc", "b_enc", "W_dec", "b_dec"])
SmallMLP = namedtuple("SmallMLP", ["W_in", "b_in", "W_out"])


def _small_world(words=40, d=16, neurons=16, n_features=20, seed=0):
    """An MLP whose neurons each write to their own dimension, so an output shows which of them are on."""
    g = t.Generator().manual_seed(seed)
    mlp = SmallMLP(t.randn(d, neurons, generator=g), t.randn(neurons, generator=g), t.diag(t.linspace(0.5, 2.0, neurons)))
    transcoder = Dictionary(t.randn(d, n_features, generator=g), t.randn(n_features, generator=g), t.randn(n_features, d, generator=g), t.randn(d, generator=g))
    mean_acts = t.rand(neurons, generator=g)
    return t.randn(words, d, generator=g), transcoder, mlp, mean_acts, mean_acts @ mlp.W_out + t.randn(d, generator=g)


class _Recorder:
    """Stands in for `text`: keeps every output it's asked about, and gives each a different share."""

    def __init__(self, x):
        self.x, self.y, self.seen = x, x, []

    def kl_share(self, outputs):
        assert outputs.shape == self.x.shape, f"`kl_share` needs one output for each word, {tuple(self.x.shape)}, got {tuple(outputs.shape)}."
        self.seen.append(outputs.clone())
        return float(len(self.seen))


def _slow_features(x, transcoder, n, change=lambda feature, write: write):
    out = transcoder.b_dec.clone()
    acts = [max(0.0, float(x @ transcoder.W_enc[:, j] + transcoder.b_enc[j])) for j in range(len(transcoder.b_enc))]
    for j in sorted(range(len(acts)), key=lambda j: -acts[j] * float(transcoder.W_dec[j].norm()))[:n]:
        if acts[j] > 0:
            out = out + change(j, acts[j] * transcoder.W_dec[j])
    return out


def test_race(race):
    x, transcoder, mlp, mean_acts, mean_out = _small_world()
    text, counts = _Recorder(x), [1, 3, 5]
    t.manual_seed(0)
    shares = race(text, counts, transcoder, mlp, mean_acts, mean_out)
    names = ["loudest features", "loudest neurons", "random neurons"]
    assert isinstance(shares, dict) and sorted(shares) == names, f"Return a dictionary with the names {names}."
    assert all(len(shares[name]) == 3 for name in names), "Each name needs one share for each entry of `counts`."
    output = {name: [text.seen[round(share) - 1] for share in shares[name]] for name in names}

    acts = F.gelu(x @ mlp.W_in + mlp.b_in, approximate="tanh")
    real = (acts - mean_acts) @ mlp.W_out
    loudness, ranks = real.abs(), []
    for n, features, loud, drawn in zip(counts, *(output[name] for name in names)):
        expected = t.stack([_slow_features(word, transcoder, n) for word in x])
        t.testing.assert_close(features, expected, atol=1e-4, rtol=1e-4, msg=f"Wrong output for the {n} loudest features.")
        for name, out in (("loudest", loud), ("random", drawn)):
            on = (out - mean_out).abs() > 1e-5
            assert (on.sum(1) == n).all(), f"With n={n}, exactly {n} {name} neurons should differ from their average at every word."
            t.testing.assert_close((out - mean_out)[on], real[on], atol=1e-4, rtol=1e-4, msg=f"The {name} neurons that you keep should do what they really do. The others stay at their average.")
        rank = loudness.argsort(dim=1, descending=True).argsort(dim=1)
        assert (rank[(loud - mean_out).abs() > 1e-5] < n).all(), f"These aren't the {n} loudest neurons."
        kept = (drawn - mean_out).abs() > 1e-5
        assert len(kept.unique(dim=0)) > 5, "Draw new random neurons for each word, not one set for all of them."
        ranks.append(rank[kept].float())
    average_rank = float(t.cat(ranks).mean())  # 7.5 for a fair draw from 16 neurons, with a spread of 0.25
    assert 6.3 < average_rank < 8.7, "Your random neurons aren't random: loud ones come up too often or too rarely."
    print("All tests in `test_race` passed!")


def test_pick_best(pick_best):
    # Neuron 0 is the best single choice. After it, neuron 1 repeats it and neuron 2 brings what's still missing.
    W_out = t.tensor([[1.0, 0.0], [0.95, -0.05], [0.0, 0.6], [-1.0, 0.0]])
    target, amounts = t.tensor([[1.0, 0.6]]), t.tensor([[1.0, 1.0, 1.0, 0.5]])
    before = target.clone(), amounts.clone()
    two = pick_best(target, amounts, W_out, 2)
    assert two.shape == (1, 2), f"Expected shape (1, 2), got {tuple(two.shape)}"
    assert not t.allclose(two, t.tensor([[1.95, -0.05]])), "You ranked all neurons once. After each step, look at what's still missing."
    assert not t.allclose(two, t.tensor([[2.0, 0.0]])), "You used the same neuron twice."
    t.testing.assert_close(two, t.tensor([[1.0, 0.6]]), msg="Two neurons rebuild this target exactly.")
    four = pick_best(target, amounts, W_out, 4)
    t.testing.assert_close(four, t.tensor([[1.0, 0.6]]), msg="The target is already rebuilt after two steps. If no neuron makes the distance smaller, add nothing.")
    small = pick_best(t.tensor([[0.1, 0.0]]), t.ones(1, 4), W_out, 1)
    t.testing.assert_close(small, t.zeros(1, 2), msg="Every neuron overshoots this small target. If no neuron makes the distance smaller, add nothing, also in the first step.")
    assert t.equal(target, before[0]) and t.equal(amounts, before[1]), "Your function changed one of its inputs in place."

    g = t.Generator().manual_seed(3)
    W_out, target, amounts = t.randn(14, 6, generator=g), 3 * t.randn(9, 6, generator=g), t.randn(9, 14, generator=g)
    for n in (1, 3, 14):
        got = pick_best(target, amounts, W_out, n)
        for w in range(9):
            total, unused = t.zeros(6), set(range(14))
            for _ in range(n):
                now = float((target[w] - total).pow(2).sum())
                after = {i: float((target[w] - total - amounts[w, i] * W_out[i]).pow(2).sum()) for i in unused}
                best = min(after, key=after.get) if after else None
                if best is None or after[best] >= now:
                    break
                total, unused = total + amounts[w, best] * W_out[best], unused - {best}
            t.testing.assert_close(got[w], total, atol=1e-3, rtol=1e-3, msg=f"Wrong sum with n={n}. Neurons below their average have negative amounts, and a neuron adds all of its amount or nothing.")
    print("All tests in `test_pick_best` passed!")


def test_swap_twins(swap_twins):
    x, transcoder, mlp, _, _ = _small_world(seed=4)
    nobody = t.full((20,), -1)
    plain = t.stack([_slow_features(word, transcoder, 6) for word in x])
    t.testing.assert_close(swap_twins(x, transcoder, nobody, mlp, n=6), plain, atol=1e-4, rtol=1e-4, msg="Without any twin, the output is that of the n loudest features, bias included.")
    twin_of = nobody.clone()
    twin_of[::2] = t.tensor([3, 3, 5, 0, 5, 9, 11, 2, 2, 7])
    for n in (6, 20):
        got = swap_twins(x, transcoder, twin_of, mlp, n=n)
        assert got.shape == x.shape, f"Expected shape {tuple(x.shape)}, got {tuple(got.shape)}"
        for w, word in enumerate(x):
            neurons = set()

            def change(j, write):
                if twin_of[j] < 0:
                    return write
                neurons.add(int(twin_of[j]))
                return t.zeros_like(write)

            expected = _slow_features(word, transcoder, n, change)
            acts = F.gelu(word @ mlp.W_in + mlp.b_in, approximate="tanh")
            twice = expected + sum((acts[i] * mlp.W_out[i] * (2 if n == 20 else 1) for i in neurons), t.zeros(16))
            for i in neurons:
                expected = expected + acts[i] * mlp.W_out[i]
            assert n == 6 or not t.allclose(got[w], twice, atol=1e-5) or t.allclose(twice, expected), "A neuron writes once per word, even if two loud features have it as their twin."
            t.testing.assert_close(got[w], expected, atol=1e-4, rtol=1e-4, msg=f"Wrong output with n={n}. Each neuron writes once per word, with its own activation. Features that are off don't bring their neuron along, and -1 means no twin.")
    print("All tests in `test_swap_twins` passed!")


def test_transcoder_forward(Transcoder):
    x = t.randn(7, 5, generator=t.Generator().manual_seed(0))
    for skip in (False, True):
        model = Transcoder(d_in=5, d_out=4, width=9, k=3, skip=skip)
        with t.no_grad():
            for weight in model.parameters():
                weight.copy_(t.randn(weight.shape, generator=t.Generator().manual_seed(weight.numel())))
            model.threshold.fill_(0.3)
            for training in (False, True):
                model.train(training)
                out = model(x)
                assert isinstance(out, tuple) and len(out) == 2, "Return two things: the reconstruction and the activations."
                expected_acts = model.encode(x)
                t.testing.assert_close(out[1], expected_acts, msg="Return the activations after the switch, as `encode` gives them.")
                expected = model.b_dec + sum(expected_acts[:, j, None] * model.W_dec[j] for j in range(9))
                without_skip = expected.clone()
                if skip:
                    expected = expected + t.stack([sum(row[i] * model.W_skip[i] for i in range(5)) for row in x])
                    assert not t.allclose(out[0], without_skip, atol=1e-5), "The skip path is missing."
                t.testing.assert_close(out[0], expected, atol=1e-4, rtol=1e-4, msg="Wrong reconstruction. It's what the features write, plus `b_dec`, plus `x @ W_skip` if there is a skip path.")
    print("All tests in `test_transcoder_forward` passed!")


def _two_transcoders(seed=0):
    g = t.Generator().manual_seed(seed)
    make = lambda n: Dictionary(t.randn(6, n, generator=g), t.randn(n, generator=g), t.randn(n, 6, generator=g), t.randn(6, generator=g))
    return make(8), make(5), g


def test_virtual_weights(virtual_weights):
    source, target, _ = _two_transcoders()
    for j in (0, 3):
        expected = t.tensor([float(source.W_dec[f] @ target.W_enc[:, j]) for f in range(8)])
        got = virtual_weights(source, target, j)
        assert got.shape == (8,), f"Return one number for each of the 8 source features, got shape {tuple(got.shape)}."
        t.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5, msg="A source feature writes with W_dec, and the target reads with W_enc.")
    print("All tests in `test_virtual_weights` passed!")


def test_trace_back(trace_back):
    source, target, g = _two_transcoders(1)
    acts, mlp_out, resid, scale = t.randn(8, generator=g).relu(), t.randn(6, generator=g), t.randn(6, generator=g), t.tensor([2.5])
    parts = trace_back(acts, mlp_out, resid, scale, source, target, 2)
    names = ["error", "everything else", "features", "own bias", "transcoder bias"]
    assert isinstance(parts, dict) and sorted(parts) == names, f"Return a dictionary with the names {names}."
    assert parts["features"].shape == (8,), "Return one number for each layer-7 feature."
    read = lambda v: float(v @ target.W_enc[:, 2]) / 2.5
    rebuilt = source.b_dec + sum(acts[f] * source.W_dec[f] for f in range(8))
    expected = {
        "features": [float(acts[f]) * read(source.W_dec[f]) for f in range(8)],
        "transcoder bias": read(source.b_dec),
        "error": read(mlp_out - rebuilt),
        "everything else": read(resid - mlp_out),
        "own bias": float(target.b_enc[2]),
    }
    hints = {
        "features": "It's the activation times the virtual weight, divided by the LayerNorm scale.",
        "error": "The error is the real output minus everything the transcoder writes, bias included.",
        "everything else": "`resid` already contains `mlp_out`. Take it out first.",
        "own bias": "The target's own bias isn't divided by the scale.",
    }
    for name, value in expected.items():  # each part by itself: two wrong parts can cancel in the sum
        got = parts[name].reshape(-1).cpu().float()
        t.testing.assert_close(got, t.tensor(value).reshape(-1), atol=1e-4, rtol=1e-4, msg=f"The part {name!r} is wrong. {hints.get(name, '')}")
    print("All tests in `test_trace_back` passed!")
