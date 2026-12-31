"""Tests for 17.1 Grokking and Checkpoint Archaeology on Modular Addition.

Every test takes the learner's function and checks it against an independent oracle: a loop or a formula written out by hand,
a small worked example or an identity. They run on a CPU in seconds, train nothing larger than a toy, and never download anything.
"""

from __future__ import annotations

import math
from collections.abc import Callable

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
    assert pairs.dtype == labels.dtype == t.long, "Use torch.long indices for the tokens and target labels"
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
    assert logits.is_floating_point(), "Logits must be floating point so we can centre and Fourier-transform them"
    assert t.equal(logits.argmax(-1), labels), "the largest logit of every pair must be the right answer"
    assert (logits == 5.0).sum() == p * p and (logits == -5.0).sum() == p * p * (p - 1), "5.0 at the right answer, -5.0 at the others"
    custom = exact_addition_logits(p, correct=2.0, incorrect=0.5)
    assert (custom == 2.0).sum() == p * p and (custom == 0.5).sum() == p * p * (p - 1), "correct and incorrect must be used"
    assert t.equal(custom.argmax(-1), labels), "Use the supplied values on the same correct and incorrect answers"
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
    assert not addition_fourier_mask(p, []).any(), "An empty list keeps no frequencies. None keeps all legal modes"
    assert int(addition_fourier_mask(113).sum()) == 112
    print("All tests in `test_addition_fourier_mask` passed!")


def test_random_fourier_mask(random_fourier_mask: Callable, addition_fourier_mask: Callable):
    p = 13
    legal = addition_fourier_mask(p)
    before = t.get_rng_state()
    mask = random_fourier_mask(p, seed=7)
    assert t.equal(before, t.get_rng_state()), "Draw modes with a local generator so the next random draw is unaffected"
    assert mask.dtype == t.bool and tuple(mask.shape) == (p, p, p), "the mask must be a boolean tensor of shape (p, p, p)"
    assert int(mask.sum()) == int(legal.sum()), f"expected {int(legal.sum())} modes, got {int(mask.sum())}"
    assert not (mask & legal).any(), "no legal mode may be in the random mask"
    assert not mask[0, 0, 0], "the mean mode must not be in the mask"
    assert not mask[:, :, 0].any(), "Centring over the answer axis zeroes every k_c=0 mode. Resample those draws"
    for a, b, c in mask.nonzero().tolist():
        assert mask[-a % p, -b % p, -c % p], f"mode ({a}, {b}, {c}) is in the mask but its mirror image isn't"
    assert t.equal(mask, random_fourier_mask(p, seed=7)), "the same seed must give the same mask"
    assert not t.equal(mask, random_fourier_mask(p, seed=8)), "a different seed must give a different mask"
    for seed in range(4):
        assert not random_fourier_mask(7, seed=seed)[:, :, 0].any(), "Reject modes with k_c=0 even when k_a or k_b is non-zero"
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
    bad_logits = t.zeros(3, 3)
    try:
        fourier_power_fraction(bad_logits, legal, p)
    except ValueError:
        pass  # any wording will do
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
    expected = t.randperm(p * p, generator=t.Generator().manual_seed(5))
    assert t.equal(t.cat((train, test)), expected), "Use randperm with the split seed and preserve the order of both slices"
    half = round(0.5 * p * p)
    train_half, test_half = train_test_split(p, 0.5, 5)
    assert t.equal(train_half, expected[:half]) and t.equal(test_half, expected[half:]), "Use train_fraction for the size of the training set"
    a, b = train_test_split(7, 0.3, 5)
    assert len(a) == 15 and len(b) == 34, "Round the size of the training set to the nearest integer, not down"
    assert set(train.tolist()).isdisjoint(test.tolist()), "no pair may be in both the training and the held-out set"
    assert sorted(train.tolist() + test.tolist()) == list(range(p * p)), "every pair must be in exactly one of the two sets"
    again_train, _ = train_test_split(p, 0.3, 5)
    assert t.equal(train, again_train), "the same seed must give the same split"
    with t.random.fork_rng(devices=[]):
        t.random.default_generator.manual_seed(123)
        before = t.get_rng_state()
        assert t.equal(train, train_test_split(p, 0.3, 5)[0]), "The split must be independent of earlier random draws"
        assert t.equal(before, t.get_rng_state()), "A split must leave the global RNG unchanged. Use a local Generator"
    assert not t.equal(train, train_test_split(p, 0.3, 6)[0]), "a different seed must give a different split"
    print("All tests in `test_train_test_split` passed!")


def test_train_and_checkpoint(train_and_checkpoint: Callable, TrainConfig: type, GrokNet: type, make_modular_addition_dataset: Callable, train_test_split: Callable):
    config = TrainConfig(p=7, train_fraction=0.5, split_seed=3, seed=1, lr=1e-2, weight_decay=0.1, steps=6, checkpoint_every=2, betas=(0.8, 0.95), d_model=16, n_heads=2, d_mlp=32)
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
        assert not stacked.requires_grad, f"{name}: save detached copies so you don't retain the training graph"
        assert tuple(stacked.shape) == (4, *initial[name].shape), f"{name}: expected {(4, *initial[name].shape)} (steps 0, 2, 4, 6), got {tuple(stacked.shape)}"
    for name, value in initial.items():
        assert t.allclose(checkpoints[name][0].cpu(), value, atol=1e-6), f"{name}: checkpoint 0 must be the initial weights, saved before any update (seed {config.seed})"
        assert not t.allclose(checkpoints[name][0].cpu(), checkpoints[name][-1].cpu()), f"{name}: the first and last checkpoint are equal. Did you save a copy (clone), not a reference?"
        for i, state in enumerate(expected):
            assert t.allclose(checkpoints[name][i].cpu(), state[name], atol=1e-5), f"{name}: checkpoint {i} (step {2 * i}) differs from the same loop run by hand: full batch on the training pairs only, AdamW with the config's settings"
    # A one-step control catches silently ignoring the loss argument or restoring the original labels.
    control = TrainConfig(p=7, train_fraction=0.5, split_seed=3, seed=1, lr=1e-2, weight_decay=0.1, steps=1,
                          checkpoint_every=1, shuffle_labels=True, d_model=16, n_heads=2, d_mlp=32)
    shuffled = labels[train_idx][t.randperm(len(train_idx), generator=t.Generator().manual_seed(control.split_seed + 1))]

    def alternate_loss(logits, targets):
        return F.cross_entropy(logits, (targets + 1) % control.p)

    changed = train_and_checkpoint(control, "cpu", loss_fn=alternate_loss)
    model.load_state_dict(initial, strict=False)
    model.zero_grad()
    alternate_loss(model(tokens), shuffled).backward()
    t.optim.AdamW(model.parameters(), lr=control.lr, weight_decay=control.weight_decay, betas=control.betas).step()
    for name, param in model.named_parameters():
        assert t.allclose(changed[name][1].cpu(), param.detach(), atol=1e-5), (
            f"{name}: the custom-loss run disagrees after one update. Use the targets from training_data and call loss_fn"
        )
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
    assert grokking_step(steps, curve(15), curve(2)) is None, "held-out accuracy came first here. Grokking means that the fit comes first, by at least min_gap steps"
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
    assert grokking_step(steps, curve(10, high=0.99), curve(20, high=0.95)) == 2000, (
        "Equality counts at both thresholds. Include the last saved checkpoint"
    )
    early_then_late = curve(17)
    early_then_late[5] = 0.95
    assert grokking_step(steps, curve(2), early_then_late) is None, (
        "Find the first held-out crossing before checking the gap. A later rebound can't erase an early crossing"
    )
    assert grokking_step(steps, curve(3, high=0.9), curve(18, high=0.8), 0.9, 0.8) == 1800, (
        "Read both threshold arguments, including non-default choices"
    )
    irregular = t.tensor([0, 50, 300, 1300])
    assert grokking_step(irregular, curve(2)[:4], curve(3)[:4]) == 1300, (
        "Read the training steps from the supplied tensor. Adjacent checkpoints may be 1,000 steps apart"
    )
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
    assert t.allclose(norms.double(), t.stack(expected).double(), atol=1e-4), "the norms differ from the direct definition (drop the `=` row, and take the norm over d_model)"
    print("All tests in `test_embedding_fourier_norms` passed!")


def test_key_frequencies(key_frequencies: Callable):
    p = 59
    W_E = _toy_embedding(p, {3: 3.0, 17: 2.0, 28: 1.5, 9: 1.0, 22: 0.8}, offset=9.0)  # a big constant: frequency 0 is the largest by far
    W_E[:p] += 0.01 * t.randn(p, 6, generator=t.Generator().manual_seed(1))
    got = key_frequencies(W_E, 5)
    assert isinstance(got, t.Tensor) and got.dtype in (t.int32, t.int64), "Return frequency indices as an integer tensor"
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
    # Sine and cosine each belong to the same conjugate pair. The distractor depends on the wrong input.
    theta = 2 * math.pi * (c - a - b).double() / p
    signal = t.sin(2 * theta) - 0.4 * t.cos(3 * theta)
    other = t.sin(2 * theta + 2 * math.pi * a.double() / p)
    probe = (signal + other + b).float().reshape(p * p, p)
    got = project_logits(probe, mask, p, keep=True)
    assert t.allclose(got.double().reshape_as(signal), signal, atol=1e-4), (
        "The mask keeps both sine and cosine at legal frequencies. Match the frequencies on all three axes"
    )
    # Change the mask to the distractor's conjugate pair. Its indices are (-1, -2, 2) and (1, 2, -2).
    other_mask = t.zeros_like(mask)
    other_mask[-1, -2, 2] = other_mask[1, 2, -2] = True
    for keep, expected in ((True, other), (False, signal)):
        got = project_logits(probe, other_mask, p, keep=keep)
        assert t.allclose(got.double().reshape_as(signal), expected, atol=1e-4), (
            f"With keep={keep}, apply the supplied mask even when its modes are outside the legal set"
        )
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
    # With true addition targets the restricted CE is constant over rows. Shuffling breaks that shortcut.
    wrong_labels = labels[rows].roll(1)
    loss = restricted_loss(exact, rows, wrong_labels, everything, p)
    expected = F.cross_entropy(exact[rows], wrong_labels)
    assert abs(float(loss) - float(expected)) < 1e-4, "Use the supplied labels in row order, including for shuffled training labels"
    # Removing no modes leaves the original scores up to an additive constant per row.
    loss = excluded_loss(exact, rows, wrong_labels, t.zeros_like(everything), p)
    assert abs(float(loss) - float(expected)) < 1e-4, "Excluded loss must also use the supplied labels in row order"
    # A wave in c - b alone lies outside the legal set. The supplied mask decides what is kept, not the legal modes.
    _, b, c = t.meshgrid(*(t.arange(p, dtype=t.float32),) * 3, indexing="ij")
    wave = (2 * math.pi * (c - b) / p).cos().reshape(p * p, p)
    outside = t.zeros_like(everything)
    outside[0, -1, 1] = outside[0, 1, -1] = True
    loss = restricted_loss(wave, rows, labels[rows], outside, p)
    expected = F.cross_entropy(wave[rows], labels[rows])
    assert abs(float(loss) - float(expected)) < 1e-4, "Restricted loss must keep the modes of the supplied mask, even when they aren't legal modes"
    loss = excluded_loss(wave, rows, labels[rows], outside, p)
    assert abs(float(loss) - math.log(p)) < 1e-4, "Excluded loss must remove the modes of the supplied mask, even when they aren't legal modes"
    print("All tests in `test_restricted_and_excluded_loss` passed!")


def test_lookup_control(lookup_control: Callable):
    """Check all three held-out readings by expanding the retained cosine and sine directly."""
    p = 7
    train = t.tensor([38, 6, 12, 0, 3, 32, 18, 44, 8, 23])
    test = t.tensor([i for i in reversed(range(p * p)) if i not in train])
    sums = (t.arange(p * p) // p + t.arange(p * p) % p) % p
    labels = sums[test]
    # Two peaks of different sizes give the template a phase. A shift in the wrong direction changes the loss.
    offset = (t.arange(p)[None, :] - sums[:, None]) % p
    logits = 8.0 * (offset == 0) + 2.0 * (offset == 1)
    logits[test] *= -3  # the held-out scores must never enter the lookup
    original = logits.clone()
    for frequencies in ([1], [1, 3]):
        mask = t.zeros(p, p, p, dtype=t.bool)
        wave = t.zeros(p, dtype=t.float64)
        for k in frequencies:
            mask[-k, -k, k] = mask[k, k, -k] = True
            theta = 2 * math.pi * k * t.arange(p, dtype=t.float64) / p
            wave += 2 * len(train) / p**3 * (8 * theta.cos() + 2 * theta.cos().roll(1))

        got = lookup_control(logits, train, test, labels, mask, p)
        assert t.equal(logits, original), "Build a separate lookup. Leave the input scores unchanged"
        assert isinstance(got, t.Tensor) and got.shape == (3, 2) and got.is_floating_point(), (
            "Return a 3 by 2 floating-point tensor, one row per table and columns (accuracy, mean loss)"
        )
        expected = t.tensor([
            [float((labels == 0).float().mean()), math.log(p)],
            [1.0, float(wave.logsumexp(0) - wave[0])],
            [0.0, float(wave.logsumexp(0) - wave[-1])],
        ])
        for row, hint in enumerate((
            "The raw lookup ties on every unseen pair. Score only the test rows with argmax",
            "Project the training-only lookup on the supplied mask before selecting the held-out rows",
            "Shift the lookup one place to the right on the answer axis. Keep the target labels fixed",
        )):
            assert t.allclose(got[row].float().cpu(), expected[row], atol=1e-5), (
                f"{hint}. Expected {expected[row].tolist()}, got {got[row].tolist()}"
            )
        # Shift the target instead of the predictions. Now the shifted lookup wins.
        shifted_labels = (labels + 1) % p
        shifted = lookup_control(logits, train, test, shifted_labels, mask, p)
        expected = t.tensor([
            [float((shifted_labels == 0).float().mean()), math.log(p)],
            [0.0, float(wave.logsumexp(0) - wave[1])],
            [1.0, float(wave.logsumexp(0) - wave[0])],
        ])
        assert t.allclose(shifted.float().cpu(), expected, atol=1e-5), (
            "Score each lookup against test_labels, even when those labels differ from the addition table"
        )
    print("All tests in `test_lookup_control` passed!")
