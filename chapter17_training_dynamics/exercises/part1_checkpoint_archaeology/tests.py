"""Tests for 17.1 Grokking and Checkpoint Archaeology on Modular Addition.

Every test takes the learner's function and checks it against an independent oracle: a loop or a formula written out by hand,
a small worked example or an identity. They run on a CPU in seconds, train nothing larger than a toy, and never download anything.
"""

from __future__ import annotations

import math
from typing import Callable

import torch as t
import torch.nn.functional as F


# ---------------------------------------------------------------------------------------------------------------------
# Part 1: the answer key in Fourier space
# ---------------------------------------------------------------------------------------------------------------------


def test_make_modular_addition_dataset(make_modular_addition_dataset: Callable):
    p = 5
    pairs, labels = make_modular_addition_dataset(p)
    assert tuple(pairs.shape) == (25, 2), f"pairs should have shape (25, 2), got {tuple(pairs.shape)}"
    assert tuple(labels.shape) == (25,), f"labels should have shape (25,), got {tuple(labels.shape)}"
    expected_pairs = [[a, b] for a in range(p) for b in range(p)]
    assert pairs.tolist() == expected_pairs, "pairs must be in row-major order: a changes slowest, then b"
    assert labels.tolist() == [(a + b) % p for a, b in expected_pairs], "labels must be (a + b) % p"
    assert make_modular_addition_dataset(113)[1].max() == 112
    print("All tests in `test_make_modular_addition_dataset` passed!")


def test_exact_addition_logits(exact_addition_logits: Callable, make_modular_addition_dataset: Callable):
    p = 7
    logits = exact_addition_logits(p)
    _, labels = make_modular_addition_dataset(p)
    assert tuple(logits.shape) == (p * p, p), f"logits should have shape {(p * p, p)}, got {tuple(logits.shape)}"
    assert t.equal(logits.argmax(-1), labels), "the largest logit of every pair must be the right answer"
    assert (logits == 5.0).sum() == p * p and (logits == -5.0).sum() == p * p * (p - 1), "5.0 at the right answer, -5.0 at the others"
    custom = exact_addition_logits(p, correct=2.0, incorrect=0.5)
    assert (custom == 2.0).sum() == p * p and (custom == 0.5).sum() == p * p * (p - 1), "correct and incorrect must be used"
    print("All tests in `test_exact_addition_logits` passed!")


def test_addition_fourier_mask(addition_fourier_mask: Callable):
    p = 5
    mask = addition_fourier_mask(p)
    assert mask.dtype == t.bool and tuple(mask.shape) == (p, p, p), "the mask must be a boolean tensor of shape (p, p, p)"
    for a in range(p):
        for b in range(p):
            for c in range(p):
                legal = c != 0 and a == b == (-c) % p
                assert bool(mask[a, b, c]) == legal, f"mode ({a}, {b}, {c}) should {'be' if legal else 'not be'} legal: k_a = k_b = -k_c, never k_c = 0"
    p = 11
    one_frequency = addition_fourier_mask(p, [3])
    assert int(one_frequency.sum()) == 2 and one_frequency[3, 3, 8] and one_frequency[8, 8, 3], "freqs=[3] keeps (3, 3, -3) and (-3, -3, 3), and nothing else"
    assert int(addition_fourier_mask(p, [1, 4]).sum()) == 4, "two frequencies keep four modes"
    assert int(addition_fourier_mask(113).sum()) == 112
    print("All tests in `test_addition_fourier_mask` passed!")


def test_random_fourier_mask(random_fourier_mask: Callable, addition_fourier_mask: Callable):
    p = 13
    legal = addition_fourier_mask(p)
    mask = random_fourier_mask(p, seed=7)
    assert mask.dtype == t.bool and tuple(mask.shape) == (p, p, p), "the mask must be a boolean tensor of shape (p, p, p)"
    assert int(mask.sum()) == int(legal.sum()), f"expected {int(legal.sum())} modes, got {int(mask.sum())}"
    assert not (mask & legal).any(), "no legal mode may be in the random mask"
    assert not mask[0, 0, 0], "the mean mode must not be in the mask"
    for a, b, c in mask.nonzero().tolist():
        assert mask[-a % p, -b % p, -c % p], f"mode ({a}, {b}, {c}) is in the mask but its mirror image isn't"
    assert t.equal(mask, random_fourier_mask(p, seed=7)), "the same seed must give the same mask"
    assert not t.equal(mask, random_fourier_mask(p, seed=8)), "a different seed must give a different mask"
    print("All tests in `test_random_fourier_mask` passed!")


def test_fourier_power_fraction(fourier_power_fraction: Callable, addition_fourier_mask: Callable, random_fourier_mask: Callable, exact_addition_logits: Callable):
    p = 11
    logits = exact_addition_logits(p)
    legal, random = addition_fourier_mask(p), random_fourier_mask(p, seed=1)
    got = fourier_power_fraction(logits, legal, p)
    assert abs(got - 1.0) < 1e-5, f"the exact table has all its power on the legal modes, but your fraction is {got:.4f} (did you centre the logits over the answer axis?)"
    assert fourier_power_fraction(logits, random, p) < 1e-8, "a random set of modes must catch none of the exact table's power"
    assert abs(fourier_power_fraction(3 * logits + 7, legal, p) - 1.0) < 1e-5, "scaling and shifting the logits must not change the fraction"
    assert fourier_power_fraction(t.ones_like(logits), legal, p) == 0, "constant logits have no power at all: return 0.0"
    half = addition_fourier_mask(p, [1, 2, 3, 4, 5])
    assert abs(fourier_power_fraction(logits, half, p) - 1.0) < 1e-5, "the frequencies 1..5 and their negatives are all 10 legal modes"
    one = fourier_power_fraction(logits, addition_fourier_mask(p, [2]), p)
    assert abs(one - 0.2) < 1e-4, f"each of the 5 frequencies carries an equal fifth of the exact table's power, got {one:.4f}"
    # a spectrum that isn't flat: compare with the definition, written out
    generator = t.Generator().manual_seed(4)
    noisy = t.randn(p * p, p, generator=generator)
    some_modes = random_fourier_mask(p, seed=2)
    cube = noisy.reshape(p, p, p).double()
    cube = cube - cube.mean(-1, keepdim=True)
    power = t.fft.fftn(cube, dim=(0, 1, 2)).abs() ** 2
    expected = float(power[some_modes].sum() / power.sum())
    got = fourier_power_fraction(noisy, some_modes, p)
    assert abs(got - expected) < 1e-4, f"on random logits the fraction of power in a random mask should be {expected:.4f}, got {got:.4f}: is it the *squared* magnitude?"
    try:
        fourier_power_fraction(t.zeros(3, 3), legal, p)
    except ValueError as error:
        assert "shape" in str(error), "the ValueError should mention the shape"
    else:
        raise AssertionError("logits of the wrong shape must raise a ValueError")
    print("All tests in `test_fourier_power_fraction` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 2: train, save, reload
# ---------------------------------------------------------------------------------------------------------------------


def test_train_test_split(train_test_split: Callable):
    p = 11
    train, test = train_test_split(p, 0.3, 5)
    assert len(train) == round(0.3 * p * p) and len(test) == p * p - len(train), f"expected {round(0.3 * p * p)} training pairs and the rest held out"
    assert set(train.tolist()).isdisjoint(test.tolist()), "no pair may be in both the training and the held-out set"
    assert sorted(train.tolist() + test.tolist()) == list(range(p * p)), "every pair must be in exactly one of the two sets"
    again_train, _ = train_test_split(p, 0.3, 5)
    assert t.equal(train, again_train), "the same seed must give the same split"
    t.manual_seed(123)  # the global random state must not matter
    assert t.equal(train, train_test_split(p, 0.3, 5)[0]), "the split must not depend on the global random state: use a local Generator"
    assert not t.equal(train, train_test_split(p, 0.3, 6)[0]), "a different seed must give a different split"
    print("All tests in `test_train_test_split` passed!")


def test_train_and_checkpoint(train_and_checkpoint: Callable, TrainConfig: type, GrokNet: type, make_modular_addition_dataset: Callable, train_test_split: Callable):
    config = TrainConfig(p=7, train_fraction=0.5, split_seed=3, seed=1, lr=1e-2, weight_decay=0.1, steps=6, checkpoint_every=2, d_model=16, n_heads=2, d_mlp=32)
    checkpoints = train_and_checkpoint(config, "cpu")
    # an oracle: the same loop, written out here
    pairs, labels = make_modular_addition_dataset(config.p)
    train_idx, _ = train_test_split(config.p, config.train_fraction, config.split_seed)
    tokens = t.cat([pairs, t.full_like(pairs[:, :1], config.p)], dim=1)[train_idx]
    t.manual_seed(config.seed)
    model = GrokNet(config.p, 16, 2, 32)
    initial = {name: param.detach().clone() for name, param in model.named_parameters()}
    optimizer = t.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay, betas=config.betas)
    expected = []
    for step in range(7):
        if step % 2 == 0:
            expected.append({name: param.detach().clone() for name, param in model.named_parameters()})
        if step == 6:
            break
        loss = F.cross_entropy(model(tokens), labels[train_idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert set(checkpoints) == set(initial), f"expected one entry per parameter: {sorted(initial)}, got {sorted(checkpoints)}"
    for name, stacked in checkpoints.items():
        assert tuple(stacked.shape) == (4, *initial[name].shape), f"{name}: expected {(4, *initial[name].shape)} (steps 0, 2, 4, 6), got {tuple(stacked.shape)}"
    for name in initial:
        assert t.allclose(checkpoints[name][0].cpu(), initial[name], atol=1e-6), f"{name}: checkpoint 0 must be the initial weights, saved before any update (seed {config.seed})"
        assert not t.allclose(checkpoints[name][0].cpu(), checkpoints[name][-1].cpu()), f"{name}: the first and last checkpoint are equal. Did you save a copy (clone), not a reference?"
        for i, state in enumerate(expected):
            assert t.allclose(checkpoints[name][i].cpu(), state[name], atol=1e-5), f"{name}: checkpoint {i} (step {2 * i}) differs from the same loop run by hand: full batch on the training pairs only, AdamW with the config's settings"
    print("All tests in `test_train_and_checkpoint` passed!")


def test_grokking_step(grokking_step: Callable):
    steps = t.arange(21) * 100  # 0, 100, ..., 2000

    def curve(rise_at: int | None, low: float = 0.1, high: float = 1.0) -> t.Tensor:
        values = t.full((21,), low)
        if rise_at is not None:
            values[rise_at:] = high
        return values

    # fits at step 200, generalises at step 1500: grokking, and the answer is the generalisation step
    assert grokking_step(steps, curve(2), curve(15)) == 1500, "train >= 0.99 at step 200 and test >= 0.95 at step 1500 is a grokking at step 1500"
    # fits at 200, generalises at 600: together, not grokking
    assert grokking_step(steps, curve(2), curve(6)) is None, "generalising 400 steps after the fit is less than the gap: not grokking"
    assert grokking_step(steps, curve(2), curve(12)) == 1200, "a gap of exactly min_gap steps counts"
    assert grokking_step(steps, curve(2), curve(11)) is None, "a gap of 900 steps is less than the default 1000"
    assert grokking_step(steps, curve(2), curve(11), min_gap=500) == 1100, "min_gap must be used"
    # never generalises, never fits
    assert grokking_step(steps, curve(2), curve(None)) is None, "a run that never generalises doesn't grok"
    assert grokking_step(steps, curve(None), curve(15)) is None, "a run that never fits its training pairs doesn't grok"
    # thresholds
    assert grokking_step(steps, curve(2), curve(15, high=0.96)) == 1500, "0.96 is above the 0.95 held-out threshold"
    assert grokking_step(steps, curve(2), curve(15, high=0.94)) is None, "0.94 is below the 0.95 held-out threshold"
    assert grokking_step(steps, curve(2, high=0.98), curve(15)) is None, "0.98 is below the 0.99 training threshold"
    # the first crossing, not the last, and a dip afterwards doesn't matter
    wobbly = curve(15)
    wobbly[17] = 0.2
    assert grokking_step(steps, curve(2), wobbly) == 1500, "use the first step at which held-out accuracy reaches the threshold"
    print("All tests in `test_grokking_step` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 3: dig through the checkpoints
# ---------------------------------------------------------------------------------------------------------------------


def _toy_embedding(p: int, amplitudes: dict[int, float], offset: float = 0.0) -> t.Tensor:
    """(p + 1, 6) embedding whose row x is the sum over frequencies of amplitude * cos(2 pi f x / p) * a fixed direction, plus a constant, and a loud `=` row."""
    generator = t.Generator().manual_seed(0)
    x = t.arange(p).float()
    table = t.full((p, 6), offset)
    for f, amplitude in amplitudes.items():
        direction = t.randn(6, generator=generator)
        direction = direction / direction.norm()
        table = table + amplitude * t.cos(2 * math.pi * f * x / p)[:, None] * direction[None]
    return t.cat([table, 100.0 * t.ones(1, 6)])


def test_embedding_fourier_norms(embedding_fourier_norms: Callable):
    p = 13
    W_E = _toy_embedding(p, {2: 1.5, 5: 1.0}, offset=0.7)
    W_E[:p] += 0.1 * t.randn(p, 6, generator=t.Generator().manual_seed(1))
    norms = embedding_fourier_norms(W_E)
    assert tuple(norms.shape) == (p // 2 + 1,), f"expected one norm for each of the frequencies 0..{p // 2}, got shape {tuple(norms.shape)}"
    # the definition, written out: the norm over the embedding dimension of sum_x W_E[x] exp(-2 pi i k x / p)
    x = t.arange(p)
    expected = []
    for k in range(p // 2 + 1):
        phase = t.exp(-2j * math.pi * k * x / p)
        expected.append((phase[:, None] * W_E[:p].to(t.complex64)).sum(0).abs().square().sum().sqrt())
    assert t.allclose(norms, t.stack(expected), atol=1e-4), "the norms differ from the direct definition (drop the `=` row, and take the norm over d_model)"
    print("All tests in `test_embedding_fourier_norms` passed!")


def test_key_frequencies(key_frequencies: Callable):
    p = 59
    W_E = _toy_embedding(p, {3: 3.0, 17: 2.0, 28: 1.5, 9: 1.0, 22: 0.8}, offset=9.0)  # a big constant: frequency 0 is the largest by far
    W_E[:p] += 0.01 * t.randn(p, 6, generator=t.Generator().manual_seed(1))
    got = key_frequencies(W_E, 5)
    assert got.tolist() == [3, 17, 28, 9, 22], f"expected the five loudest non-zero frequencies, loudest first: [3, 17, 28, 9, 22], got {got.tolist()}"
    assert key_frequencies(W_E, 2).tolist() == [3, 17], "k must be used"
    assert not (key_frequencies(W_E, 5) == 0).any(), "frequency 0 is the average embedding and must never be returned"
    print("All tests in `test_key_frequencies` passed!")


def _centred_cube(logits: t.Tensor, p: int) -> t.Tensor:
    cube = logits.reshape(p, p, p).double()
    return cube - cube.mean(-1, keepdim=True)


def test_project_logits(project_logits: Callable, addition_fourier_mask: Callable):
    p = 11
    generator = t.Generator().manual_seed(0)
    logits = t.randn(p * p, p, generator=generator)
    mask = addition_fourier_mask(p, [2, 3])
    kept, removed = project_logits(logits, mask, p, keep=True), project_logits(logits, mask, p, keep=False)
    assert tuple(kept.shape) == (p * p, p), f"expected shape {(p * p, p)}, got {tuple(kept.shape)}"
    centred = _centred_cube(logits, p).reshape(p * p, p)
    assert t.allclose((kept + removed).double(), centred, atol=1e-4), "the kept part and the removed part must add up to the centred logits"
    assert not t.allclose(kept, removed), "keep=True and keep=False must give different parts"
    # an oracle on the exact table: the part on frequency f is amplitude * cos(2 pi f (c - a - b) / p)
    exact = t.full((p * p, p), -5.0)
    exact[t.arange(p * p), (t.arange(p).repeat_interleave(p) + t.arange(p).repeat(p)) % p] = 5.0
    cube = _centred_cube(exact, p)
    a, b, c = t.meshgrid(t.arange(p), t.arange(p), t.arange(p), indexing="ij")
    for f in (1, 4):
        wave = t.cos(2 * math.pi * f * (c - a - b).double() / p)
        expected = (2 * (cube * wave).sum() / p**3) * wave
        got = project_logits(exact, addition_fourier_mask(p, [f]), p, keep=True).reshape(p, p, p)
        assert t.allclose(got.double(), expected, atol=1e-4), f"the part of the exact table on frequency {f} should be amplitude * cos(2 pi f (c - a - b) / p): is the output the real part of the inverse transform?"
    print("All tests in `test_project_logits` passed!")


def test_restricted_and_excluded_loss(restricted_loss: Callable, excluded_loss: Callable, addition_fourier_mask: Callable, exact_addition_logits: Callable, make_modular_addition_dataset: Callable):
    p = 11
    exact = exact_addition_logits(p)
    _, labels = make_modular_addition_dataset(p)
    rows = t.tensor([0, 5, 17, 40, 77, 100])
    everything = addition_fourier_mask(p)
    full = F.cross_entropy(exact[rows], labels[rows])
    got_restricted = restricted_loss(exact, rows, labels[rows], everything, p)
    assert abs(float(got_restricted) - float(full)) < 1e-4, f"keeping all the legal modes of the exact table must give its full loss {float(full):.4f}, got {float(got_restricted):.4f}"
    got_excluded = excluded_loss(exact, rows, labels[rows], everything, p)
    assert abs(float(got_excluded) - math.log(p)) < 1e-4, f"removing all the legal modes of the exact table leaves nothing: chance, log({p}) = {math.log(p):.4f}, got {float(got_excluded):.4f}"
    some = addition_fourier_mask(p, [1, 2])
    some_restricted, some_excluded = restricted_loss(exact, rows, labels[rows], some, p), excluded_loss(exact, rows, labels[rows], some, p)
    assert float(some_restricted) < math.log(p), "two of the five frequencies already beat chance on the exact table"
    assert float(some_restricted) > float(full) + 1e-3, "two of five frequencies are not the whole table"
    assert float(some_excluded) < math.log(p) - 1e-3, "three of five frequencies are left, so the excluded loss is below chance"
    # more frequencies kept: lower restricted loss, higher excluded loss
    more = addition_fourier_mask(p, [1, 2, 3, 4])
    assert float(restricted_loss(exact, rows, labels[rows], more, p)) < float(some_restricted), "keeping more frequencies must lower the restricted loss"
    assert float(excluded_loss(exact, rows, labels[rows], more, p)) > float(some_excluded), "removing more frequencies must raise the excluded loss"
    print("All tests in `test_restricted_and_excluded_loss` passed!")
