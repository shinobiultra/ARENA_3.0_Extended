"""Tests for [6.4] Transcoders. Each test compares with a slow computation written out in loops, or a hand-made case.

Results have to be PyTorch tensors, in float32 or float64. Single numbers may be plain floats.
"""

from __future__ import annotations

from collections import namedtuple
from contextlib import contextmanager

import torch as t
import torch.nn.functional as F

Dictionary = namedtuple("Dictionary", ["W_enc", "b_enc", "W_dec", "b_dec"])
SmallMLP = namedtuple("SmallMLP", ["W_in", "b_in", "W_out", "act_fn"])


def _plain(value):
    return t.as_tensor(value).detach().cpu().float()


def _close(got, expected):
    got, expected = _plain(got), _plain(expected)
    return got.shape == expected.shape and t.allclose(got, expected, atol=2e-4, rtol=2e-4)


def _tensor(got):
    assert isinstance(got, t.Tensor), f"Return a PyTorch tensor, not {type(got).__name__}. Later cells go on computing with it."
    return got


def _check(got, expected, message):
    assert _plain(got).shape == _plain(expected).shape, f"Expected shape {tuple(_plain(expected).shape)}, got {tuple(_plain(got).shape)}. {message}"
    assert _close(got, expected), message


@contextmanager
def _unchanged(**inputs):
    """The learner's function mustn't write into the tensors it gets."""
    before = {name: value.clone() for name, value in inputs.items()}
    yield
    for name, value in inputs.items():
        assert t.equal(value, before[name]), f"Your function changed `{name}` in place. Work on a copy, because the lesson uses it again."


def _weights(**groups):
    return {f"{group}.{name}": value for group, item in groups.items() for name, value in item._asdict().items() if isinstance(value, t.Tensor)}


def _gelu(x):
    return F.gelu(x, approximate="tanh")


# --- one word -------------------------------------------------------------------------------------------------------


def test_keep_neurons(keep_neurons):
    # By hand. Neuron 0 is far from its average but writes a short vector. Neuron 1 is far below its average.
    acts, mean_acts, W_out, mean_out = t.tensor([5.0, -3.0, 1.0]), t.tensor([0.0, 0.0, 0.9]), t.tensor([[0.1, 0.0], [0.0, 1.0], [2.0, 0.0]]), t.tensor([1.0, 1.0])
    hand = _tensor(keep_neurons(acts, mean_acts, W_out, mean_out, 1))
    only_0, only_2 = t.tensor([1.5, 1.0]), t.tensor([1.2, 1.0])
    assert not _close(hand, only_2), "Neuron 1 is the loudest here, but it's *below* its average. Rank by the size of the difference, whatever its sign."
    if _close(hand, only_0):
        signed = keep_neurons(t.tensor([1.0, -3.0]), t.zeros(2), t.eye(2), t.zeros(2), 1)
        assert not _close(signed, t.tensor([1.0, 0.0])), "A neuron far below its average is loud too. Rank by the size of the difference, whatever its sign."
        raise AssertionError("You ranked without the length of the write vectors. Loudness is the length of what the difference writes.")
    _check(hand, t.tensor([1.0, -2.0]), "Neuron 1 is the loudest here: it's 3 below its average and writes a vector of length 1. The others stay at their average, which `mean_out` already contains.")
    busy = keep_neurons(t.tensor([4.0, 1.0]), t.tensor([4.1, 0.0]), t.eye(2), t.tensor([4.1, 0.0]), 1)
    _check(busy, t.tensor([4.1, 1.0]), "Rank by the difference from the average, not by the activation itself. A neuron that always has a large activation says nothing about this word.")

    g = t.Generator().manual_seed(0)
    acts, mean_acts, bias = t.randn(5, 3, 12, generator=g), t.randn(12, generator=g), t.randn(6, generator=g)
    W_out = t.randn(12, 6, generator=g) * t.linspace(0.2, 3.0, 12)[:, None]
    mean_out = mean_acts @ W_out + bias
    with _unchanged(acts=acts, mean_acts=mean_acts, W_out=W_out, mean_out=mean_out):
        _check(keep_neurons(acts, mean_acts, W_out, mean_out, 12), acts @ W_out + bias, "With all neurons kept, the output should be the MLP's real output.")
        for n in (1, 4):
            got = keep_neurons(acts, mean_acts, W_out, mean_out, n)
            assert got.shape == (5, 3, 6), f"Expected shape (5, 3, 6), got {tuple(got.shape)}. `acts` can have several leading axes."
            for i in range(5):
                for j in range(3):
                    loud = [abs(float(acts[i, j, k] - mean_acts[k])) * float(W_out[k].norm()) for k in range(12)]
                    expected = mean_out.clone()
                    for k in sorted(range(12), key=lambda k: -loud[k])[:n]:
                        expected += (acts[i, j, k] - mean_acts[k]) * W_out[k]
                    _check(got[i, j], expected, f"Wrong output with n={n}. Choose the loudest neurons for each word by itself.")
    print("All tests in `test_keep_neurons` passed!")


# --- matching -------------------------------------------------------------------------------------------------------


def test_closest_match(closest_match):
    def call(*arguments, **settings):
        got = closest_match(*arguments, **settings)
        assert isinstance(got, (tuple, list)) and len(got) == 3, "Return three separate tensors: the partners, the reading cosines and the writing cosines."
        assert all(isinstance(v, t.Tensor) for v in got), "Return PyTorch tensors, not lists or arrays. Later cells use them as they are."
        assert all(v.shape == (len(arguments[0]),) for v in got), f"Each of the three needs shape ({len(arguments[0])},), one entry for each row of A and no second axis. Got {[tuple(v.shape) for v in got]}."
        assert not got[0].is_floating_point() and got[0].dtype != t.bool, "The partners are row numbers, so return them as integers. Later cells use them as an index."
        return got

    # Partner 0 reads the same but writes something else, partner 1 is good at both, partner 2 is long but only so-so.
    read_a, write_a = t.tensor([[1.0, 0.0, 0.0]]), t.tensor([[0.0, 1.0, 0.0]])
    read_b = t.tensor([[1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [50.0, 0.0, 50.0]])
    write_b = t.tensor([[0.0, 0.62, 0.7846], [0.6, 0.8, 0.0], [0.0, 50.0, 50.0]])
    partner, reading, writing = call(read_a, write_a, read_b, write_b)
    assert int(partner[0]) != 2, "Partner 2 has long vectors, but it doesn't point the same way. Normalise first."
    assert int(partner[0]) != 0, "Partner 0 reads the same but writes something else. Compare the smaller of the two cosines, not their sum or only one of them."
    _check(t.stack([_plain(reading[0]), _plain(writing[0])]), t.tensor([0.8, 0.8]), "Both cosines belong to the chosen partner. Don't take the best reading and the best writing from two different ones.")

    g = t.Generator().manual_seed(1)
    A, B = [t.randn(23, 8, generator=g) for _ in range(2)], [t.randn(9, 8, generator=g) for _ in range(2)]
    with _unchanged(read_a=A[0], write_a=A[1], read_b=B[0], write_b=B[1]):
        got = call(*A, *B, chunk=5)
    cos = lambda u, v: float(u @ v / u.norm() / v.norm())
    for i in range(23):
        pairs = [(cos(A[0][i], B[0][j]), cos(A[1][i], B[1][j])) for j in range(9)]
        best = max(range(9), key=lambda j: min(pairs[j]))
        assert int(got[0][i]) == best, f"Row {i} of A should get partner {best}. One and the same row of B has to fit in reading and in writing, and opposite directions are not a match."
        _check(t.stack([_plain(got[1][i]), _plain(got[2][i])]), t.tensor(pairs[best]), "Return the two cosines of the chosen pair, reading first.")
    print("All tests in `test_closest_match` passed!")


# --- the race and the swap ------------------------------------------------------------------------------------------


def _small_world(words=40, d=20, neurons=12, n_features=18, seed=0):
    """An MLP whose write vectors are at right angles to each other, so an output shows which neurons are on."""
    g = t.Generator().manual_seed(seed)
    directions = t.linalg.qr(t.randn(d, d, generator=g))[0][:neurons]
    mlp = SmallMLP(t.randn(d, neurons, generator=g), t.randn(neurons, generator=g), directions * t.linspace(0.5, 2.0, neurons)[:, None], _gelu)
    transcoder = Dictionary(t.randn(d, n_features, generator=g), t.randn(n_features, generator=g), t.randn(n_features, d, generator=g), t.randn(d, generator=g))
    mean_acts = t.rand(neurons, generator=g)
    return t.randn(words, d, generator=g), transcoder, mlp, mean_acts, mean_acts @ mlp.W_out + t.randn(d, generator=g)


class _Recorder:
    """Stands in for `text`: keeps every output it's asked about, and gives each a different share."""

    def __init__(self, x):
        self.x, self.y, self.seen = x, x.flip(0) * 3 + 1, []  # y is only there to be mistaken for x

    def kl_share(self, outputs):
        assert _tensor(outputs).shape == self.x.shape, f"`kl_share` needs one output for each word, {tuple(self.x.shape)}, got {tuple(outputs.shape)}."
        self.seen.append(_plain(outputs).clone())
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
    counts, names = [1, 3, 5], ["loudest features", "loudest neurons", "random neurons"]
    amounts = _gelu(x @ mlp.W_in + mlp.b_in) - mean_acts
    lengths = mlp.W_out.norm(dim=-1)
    rank = (amounts.abs() * lengths).argsort(dim=1, descending=True).argsort(dim=1)
    draws, every_rank = [], []
    for seed in (0, 1):
        text = _Recorder(x)
        t.manual_seed(seed)
        with _unchanged(x=x, mean_acts=mean_acts, mean_out=mean_out, **_weights(transcoder=transcoder, mlp=mlp)):
            shares = race(text, counts, transcoder, mlp, mean_acts, mean_out)
        assert isinstance(shares, dict) and sorted(shares) == names, f"Return a dictionary with the names {names}."
        assert all(len(shares[name]) == 3 for name in names), "Each name needs one share for each entry of `counts`."
        output = {name: [text.seen[round(float(share)) - 1] for share in shares[name]] for name in names}
        ranks = []
        for n, features, loud, drawn in zip(counts, *(output[name] for name in names)):
            _check(features, t.stack([_slow_features(word, transcoder, n) for word in x]), f"Wrong output for the {n} loudest features.")
            for name, out in (("loudest", loud), ("random", drawn)):
                on = ((out - mean_out) @ mlp.W_out.T / lengths.pow(2)).abs() > 1e-4  # how much of each neuron's write is in there
                assert (on.sum(1) == n).all(), f"With n={n}, exactly {n} {name} neurons should differ from their average at every word, and nothing else."
                _check(out, mean_out + (amounts * on) @ mlp.W_out, f"The {name} neurons that you keep should do what they really do. The others stay at their average.")
                if name == "loudest":
                    assert (rank[on] < n).all(), f"These aren't the {n} loudest neurons."
                else:
                    ranks.append(rank[on].float())
                    draws.append(on)
                    assert len(on.unique(dim=0)) > 5, "Draw new random neurons for each word, not one set for all of them."
        every_rank.append(t.cat(ranks))
        average_rank = float(t.cat(ranks).mean())  # 5.5 for a fair draw from 12 neurons, with a spread of 0.18
        assert 4.7 < average_rank < 6.3, "Your random neurons aren't random: loud ones come up too often or too rarely."
    seldom = int(t.cat(every_rank).long().bincount(minlength=12).min())  # 60 for a fair draw, with a spread of 7
    assert seldom > 25, "Some neurons are hardly ever drawn. Each one needs the same chance, loud or quiet."
    assert not all(t.equal(a, b) for a, b in zip(draws[:3], draws[3:])), "Two runs with different `t.manual_seed` drew the same neurons. Draw with `t.rand_like` or `t.rand`, without a generator or seed of your own."
    print("All tests in `test_race` passed!")


def test_pick_best(pick_best):
    # Neuron 0 is the best single choice. After it, neuron 1 repeats it and neuron 2 brings what's still missing.
    W_out = t.tensor([[1.0, 0.0], [0.95, -0.05], [0.0, 0.6], [-1.0, 0.0]])
    target, amounts = t.tensor([[1.0, 0.6]]), t.tensor([[1.0, 1.0, 1.0, 0.5]])
    with _unchanged(target=target, amounts=amounts, W_out=W_out):
        two = _tensor(pick_best(target, amounts, W_out, 2))
    assert not _close(two, t.tensor([[1.95, -0.05]])), "You ranked all neurons once. After each step, look at what's still missing."
    assert not _close(two, t.tensor([[2.0, 0.0]])), "You used the same neuron twice."
    _check(two, t.tensor([[1.0, 0.6]]), "Two neurons rebuild this target exactly.")
    nothing = "If no neuron makes the distance smaller, add nothing."
    _check(pick_best(target, amounts, W_out, 4), t.tensor([[1.0, 0.6]]), f"This target is already rebuilt after two steps. {nothing}")
    _check(pick_best(t.tensor([[0.1, 0.0]]), t.ones(1, 4), W_out, 1), t.zeros(1, 2), f"Every neuron overshoots this small target. {nothing} That holds for the first step, too.")
    _check(pick_best(t.tensor([[1.0, 0.0]]), t.ones(1, 1), t.tensor([[2.0, 0.0]]), 1), t.zeros(1, 2), f"This neuron would only move the sum to the other side of the target, just as far away. {nothing}")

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
            _check(got[w], total, f"Wrong sum with n={n}. Neurons below their average have negative amounts, and a neuron adds all of its amount or nothing.")
    print("All tests in `test_pick_best` passed!")


def test_swap_twins(swap_twins):
    x, transcoder, mlp, _, _ = _small_world(seed=4)
    nobody = t.full((18,), -1)
    twin_of = nobody.clone()
    twin_of[::2] = t.tensor([3, 3, 5, 0, 5, 9, 11, 2, 2])
    with _unchanged(x=x, twin_of=twin_of, **_weights(transcoder=transcoder, mlp=mlp)):
        plain = _tensor(swap_twins(x, transcoder, nobody, mlp, n=6))
        results = {n: swap_twins(x, transcoder, twin_of, mlp, n=n) for n in (6, 18)}
    expected = t.stack([_slow_features(word, transcoder, 6) for word in x])
    assert not _close(plain, expected - transcoder.b_dec), "The transcoder's bias `b_dec` is missing."
    _check(plain, expected, "If no feature has a twin, the output is that of the n loudest features.")

    for n, got in results.items():
        assert got.shape == x.shape, f"Expected shape {tuple(x.shape)}, got {tuple(got.shape)}"
        versions = {name: [] for name in ("right", "twice", "stays", "off")}
        for word in x:
            called = []  # the neurons called by features that are on, one entry for each such feature

            def change(j, write, called=called):
                if twin_of[j] < 0:
                    return write
                called.append(int(twin_of[j]))
                return t.zeros_like(write)

            others = _slow_features(word, transcoder, n, change)
            acts = _gelu(word @ mlp.W_in + mlp.b_in)
            neurons = lambda which: sum((acts[i] * mlp.W_out[i] for i in which), t.zeros(x.shape[1]))
            versions["right"].append(others + neurons(set(called)))
            versions["twice"].append(others + neurons(called))
            versions["stays"].append(_slow_features(word, transcoder, n) + neurons(set(called)))
            versions["off"].append(others + neurons({int(i) for i in twin_of if i >= 0}))
        versions = {name: t.stack(rows) for name, rows in versions.items()}
        assert n == 6 or not _close(got, versions["twice"]), "If two loud features have the same neuron, it writes only once per word."
        assert not _close(got, versions["stays"]), "The twins still write. A feature that is replaced writes nothing."
        assert n == 6 or not _close(got, versions["off"]), "A feature that is off isn't replaced, so it doesn't bring its neuron along."
        _check(got, versions["right"], f"Wrong output with n={n}. Each neuron writes with its own activation times `W_out`, features without a twin write as always, and -1 means no twin.")
    print("All tests in `test_swap_twins` passed!")


# --- training and tracing back --------------------------------------------------------------------------------------


def test_transcoder_forward(Transcoder):
    x = t.randn(7, 5, generator=t.Generator().manual_seed(0))
    for skip in (False, True):
        model = Transcoder(d_in=5, d_out=4, width=9, k=3, skip=skip)
        with t.no_grad():
            for weight in model.parameters():
                weight.copy_(t.randn(weight.shape, generator=t.Generator().manual_seed(weight.numel())))
            model.threshold.fill_(0.3)
        for training in (True, False):
            model.train(training)
            out = model(x)
            assert isinstance(out, (tuple, list)) and len(out) == 2, "Return two things: the reconstruction and the activations."
            with t.no_grad():
                expected_acts = model.encode(x)
                expected = model.b_dec + sum(expected_acts[:, j, None] * model.W_dec[j] for j in range(9))
                assert not (skip and _close(out[0], expected)), "The skip path is missing."
                if skip:
                    expected = expected + t.stack([sum(row[i] * model.W_skip[i] for i in range(5)) for row in x])
            assert isinstance(out[0], t.Tensor) and isinstance(out[1], t.Tensor), "Return two tensors, in training as well."
            _check(out[1], expected_acts, "Return the activations after the switch, as `encode` gives them, in training as well.")
            _check(out[0], expected, "Wrong reconstruction. It's what the features write, plus `b_dec`, plus `x @ W_skip` if there is a skip path.")
            if training:
                assert out[0].requires_grad, "The reconstruction has lost its gradient, so the transcoder couldn't learn. Don't use `detach`, `.data` or `no_grad` here."
                model.zero_grad()
                out[0].pow(2).sum().backward()
                without = [name for name, weight in model.named_parameters() if weight.grad is None or not weight.grad.any()]
                assert not without, f"No gradient reaches {without}, so these weights couldn't learn."
    print("All tests in `test_transcoder_forward` passed!")


def _two_transcoders(seed=0):
    g = t.Generator().manual_seed(seed)
    make = lambda n: Dictionary(t.randn(6, n, generator=g), t.randn(n, generator=g), t.randn(n, 6, generator=g), t.randn(6, generator=g))
    return make(8), make(5), g


def test_virtual_weights(virtual_weights):
    source, target, _ = _two_transcoders()
    for j in (0, 3):
        expected = t.tensor([float(source.W_dec[f] @ target.W_enc[:, j]) for f in range(8)])
        with _unchanged(**_weights(source=source, target=target)):
            got = _tensor(virtual_weights(source, target, j))
        _check(got, expected, "Return one number for each of the 8 source features. A source feature writes with W_dec, and the target reads with W_enc.")
    print("All tests in `test_virtual_weights` passed!")


def test_trace_back(trace_back):
    source, target, g = _two_transcoders(1)
    acts, mlp_out, resid, scale = t.randn(8, generator=g).relu(), t.randn(6, generator=g), t.randn(6, generator=g), t.tensor([2.5])
    with _unchanged(acts=acts, mlp_out=mlp_out, resid=resid, scale=scale, **_weights(source=source, target=target)):
        parts = trace_back(acts, mlp_out, resid, scale, source, target, 2)
    names = ["error", "everything else", "features", "own bias", "transcoder bias"]
    assert isinstance(parts, dict) and sorted(parts) == names, f"Return a dictionary with the names {names}."
    assert _tensor(parts["features"]).shape == (8,), "Return one number for each layer-7 feature."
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
        "transcoder bias": "It's what the target reads from `b_dec` of layer 7, divided by the scale.",
        "error": "The error is the real output minus everything the transcoder writes, bias included.",
        "everything else": "`resid` already contains `mlp_out`. Take it out first.",
        "own bias": "The target's own bias isn't divided by the scale.",
    }
    for name, value in expected.items():  # each part by itself: two wrong parts can cancel in the sum
        _check(_plain(parts[name]).reshape(-1), t.tensor(value).reshape(-1), f"The part {name!r} is wrong. {hints[name]}")
    print("All tests in `test_trace_back` passed!")
