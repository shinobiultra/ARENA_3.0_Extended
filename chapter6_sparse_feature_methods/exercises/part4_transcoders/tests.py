"""Tests for [6.4] Transcoders. Each test compares with a slow computation written out in loops, or a hand-made case."""

from __future__ import annotations

import torch as t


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
