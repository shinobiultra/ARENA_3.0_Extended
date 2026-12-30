"""Tests for the exercises of lesson 11.4. Each compares with a hand calculation or with a second way to get the same number."""
import itertools
import math
from types import SimpleNamespace  # noqa: F401

import numpy as np
import torch as t
import torch.nn.functional as F
from chapter11_representation_geometry.exercises.part4_concept_erasure import erasure_methods as reference


def four_points():
    u, z = t.tensor(list(itertools.product((-2., 2.), (-1., 1.))), dtype=t.float64).T
    return t.stack((u, u + z), 1), z[:, None]


def needs(result, *keys):
    for key in keys:
        assert key in result, f'Your dictionary needs the entry {key!r}. It has: {sorted(result)}.'


def oblique_map(x, z, shrinkage=0.):
    """LEACE by another route: I - A (A^T S^-1 A)^-1 A^T S^-1, where A spans the class-mean directions."""
    xc, zc = x - x.mean(0), z - z.mean(0)
    s = xc.T @ xc / len(x)
    s = (1 - shrinkage) * s + shrinkage * s.trace() / len(s) * t.eye(len(s), dtype=x.dtype)
    a = xc.T @ zc / len(x)
    a = t.linalg.svd(a, full_matrices=False)[0][:, :t.linalg.matrix_rank(a, atol=1e-10)]
    right = t.linalg.solve(s, a).T
    return t.eye(len(s), dtype=x.dtype) - a @ t.linalg.solve(right @ a, right)


def test_centered_moments(m=reference):
    x, z = four_points()
    stats = m.centered_statistics(x + t.tensor([3., -7.]), z + 5)
    needs(stats, 'mean_x', 'mean_z', 'covariance', 'cross_covariance')
    t.testing.assert_close(stats['mean_x'], t.tensor([3., -7.], dtype=x.dtype))
    t.testing.assert_close(stats['mean_z'], t.tensor([5.], dtype=x.dtype))
    t.testing.assert_close(stats['covariance'], t.tensor([[4., 4.], [4., 5.]], dtype=x.dtype))
    t.testing.assert_close(stats['cross_covariance'], t.tensor([[0.], [1.]], dtype=x.dtype), msg='Subtract the means before you multiply.')
    print('Means, covariance and cross-covariance are right!')


def test_whitening(m=reference):
    covariance = t.diag(t.tensor([9., 1., 0.], dtype=t.float64))
    fitted = m.psd_whitener(covariance)
    t.testing.assert_close(fitted['whiten'], t.diag(t.tensor([1 / 3, 1., 0.], dtype=t.float64)))
    t.testing.assert_close(fitted['unwhiten'], t.diag(t.tensor([3., 1., 0.], dtype=t.float64)))
    assert fitted['rank'] == 2, 'A coordinate that never changes has no variance to rescale.'
    assert m.psd_whitener(covariance * 1e-14)['rank'] == 2, 'The cutoff must be relative to the largest eigenvalue.'
    assert m.psd_whitener(covariance, rcond=0.5)['rank'] == 1, 'Use the relative cutoff that is passed in.'
    print('Whitening is right, also where there is no variance!')


def test_orthogonal_eraser(m=reference):
    x, z = four_points()
    shift = t.tensor([7., -3.], dtype=x.dtype)
    moved = x + shift
    before = moved.clone()
    eraser = m.fit_orthogonal_eraser(moved, z)
    needs(eraser, 'mean', 'left', 'right', 'rank')
    assert eraser['left'].shape == (2, 1) and eraser['right'].shape == (1, 2), 'Shapes: left [width, rank], right [rank, width].'
    t.testing.assert_close(eraser['left'] @ eraser['right'], t.diag(t.tensor([0., 1.], dtype=x.dtype)),
                           msg='On the four points, the class means differ in the second coordinate only.')
    edited = m.apply_eraser(moved, eraser)
    t.testing.assert_close(edited, t.stack((x[:, 0] + 7, t.full((4,), -3., dtype=x.dtype)), 1), atol=1e-12, rtol=0,
                           msg='Remove the part of x - mean that lies in the deleted space, and nothing else.')
    assert t.equal(moved, before), 'Do not change the input tensor.'
    t.testing.assert_close(m.apply_eraser(t.tensor([[20., 5.]], dtype=x.dtype), eraser), t.tensor([[20., -3.]], dtype=x.dtype), atol=1e-12, rtol=0,
                           msg='One new row on its own: center it with the mean stored in the eraser, not with the mean of the rows you are editing.')
    none = m.fit_orthogonal_eraser(x, t.ones_like(z))
    assert none['rank'] == 0 and none['left'].shape == (2, 0), 'Equal class means: there is nothing to delete, so the rank is 0.'
    t.testing.assert_close(m.apply_eraser(x, none), x)
    generator = t.Generator().manual_seed(4)
    labels = t.arange(200) % 4
    wide = t.randn(200, 6, generator=generator, dtype=t.float64) + F.one_hot(labels, 6) * 3 + 10
    one_hot = F.one_hot(labels, 4).double()
    eraser = m.fit_orthogonal_eraser(wide, one_hot)
    assert eraser['rank'] == 3, 'Four classes have three independent differences between their means.'
    edited = m.apply_eraser(wide, eraser)
    means = t.stack([edited[labels == k].mean(0) for k in range(4)])
    t.testing.assert_close(means, wide.mean(0).expand(4, -1), atol=1e-10, rtol=0, msg='All class means should land on the overall mean.')
    print('Orthogonal removal makes the class means equal!')


def test_four_point_leace(m=reference):
    x, z = four_points()
    leace, orth = m.fit_leace(x, z), m.fit_orthogonal_eraser(x, z)
    needs(leace, 'mean', 'left', 'right', 'rank', 'covariance_rank')
    p = t.eye(2, dtype=x.dtype) - leace['left'] @ leace['right']
    t.testing.assert_close(p, oblique_map(x, z), atol=1e-12, rtol=0, msg='W goes on the right, its pseudo-inverse on the left. Which SVD did you take?')
    edited = m.apply_eraser(x, leace)
    assert float((edited - x).square().sum(1).mean()) < float((m.apply_eraser(x, orth) - x).square().sum(1).mean()), 'LEACE should move the points less than orthogonal removal.'
    t.testing.assert_close(p @ p, p, atol=1e-12, rtol=1e-12)
    padded = t.cat((x, t.zeros(4, 3, dtype=x.dtype)), 1)  # more coordinates than points, three of them always 0
    move = (m.apply_eraser(padded, m.fit_leace(padded, z)) - padded).square().sum(1).mean()
    t.testing.assert_close(move, t.tensor(1., dtype=x.dtype), msg='Three coordinates that are always 0 should change nothing: LEACE still moves the points by 1 on average.')
    print('LEACE on the four points is right!')


def test_affine_mean_preservation_and_identity(m=reference):
    x, z = four_points()
    shift = t.tensor([7., -3.], dtype=x.dtype)
    centered = m.apply_eraser(x, m.fit_leace(x, z))
    eraser = m.fit_leace(x + shift, z)
    result = m.apply_eraser(x + shift, eraser)
    t.testing.assert_close(result, centered + shift)
    t.testing.assert_close(result.mean(0), (x + shift).mean(0))
    t.testing.assert_close(m.apply_eraser(result, eraser), result, atol=1e-12, rtol=1e-12)
    assert t.equal(x, four_points()[0]), 'Do not modify the caller’s examples while applying an eraser.'
    zero = m.fit_leace(x, t.zeros_like(z))
    assert zero['rank'] == 0, 'Zero cross-covariance needs a rank-zero edit.'
    t.testing.assert_close(m.apply_eraser(x, zero), x, atol=0, rtol=0)
    constant = t.ones(8, 3, dtype=t.float64)
    labels = t.arange(8, dtype=t.float64)[:, None]
    t.testing.assert_close(m.apply_eraser(constant, m.fit_leace(constant, labels)), constant, atol=0, rtol=0)
    print('Means are kept, a second erasure changes nothing, and equal class means need no edit!')


def test_independent_kkt_optimality(m=reference):
    rng = np.random.default_rng(412)
    z = np.tile([-1., 1.], 64)[:, None]
    x = rng.normal(size=(128, 5)) @ rng.normal(size=(5, 5)) + z @ rng.normal(size=(1, 5))
    x -= x.mean(0)
    covariance, cross = x.T @ x / len(x), x.T @ z / len(x)
    # Independent constrained quadratic solve for each output coordinate.
    kkt = np.block([[covariance, cross], [cross.T, np.zeros((1, 1))]])
    rhs = np.vstack([covariance, np.zeros((1, 5))])
    oracle = np.linalg.solve(kkt, rhs)[:5].T
    xt, zt = t.tensor(x), t.tensor(z)
    fitted = m.fit_leace(xt, zt)
    actual = t.eye(5, dtype=xt.dtype) - fitted['left'] @ fitted['right']
    np.testing.assert_allclose(actual.numpy(), oracle, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(oracle @ cross, 0, atol=1e-12)
    assert np.linalg.norm(oracle - np.eye(5)) > 0.1, 'The constraint must require an actual edit.'
    for shrinkage in (0.05, 0.6):
        fitted = m.fit_leace(xt + 3, zt, shrinkage=shrinkage)
        t.testing.assert_close(t.eye(5, dtype=xt.dtype) - fitted['left'] @ fitted['right'], oblique_map(xt, zt, shrinkage), atol=1e-9, rtol=0,
                               msg='With shrinkage a, whiten with (1-a) * covariance + a * trace(covariance)/width * identity.')
    print('LEACE agrees with a constrained least-squares solver, with and without shrinkage!')


def test_singular_covariance_and_randomized_invariants(m=reference):
    for seed in range(6):
        generator = t.Generator().manual_seed(seed)
        latent = t.randn(90, 5, generator=generator, dtype=t.float64)
        labels = t.arange(90) % 3
        z = F.one_hot(labels, 3).double()
        x = (latent + z @ t.randn(3, 5, generator=generator, dtype=t.float64)) @ t.randn(5, 9, generator=generator, dtype=t.float64)
        x += t.randn(9, generator=generator, dtype=t.float64)
        fit = m.fit_leace(x, z)
        edited = m.apply_eraser(x, fit)
        t.testing.assert_close(m.centered_statistics(edited, z)['cross_covariance'], t.zeros(9, 3, dtype=x.dtype), atol=2e-11, rtol=0)
        t.testing.assert_close(edited.mean(0), x.mean(0), atol=2e-11, rtol=0)
        t.testing.assert_close(m.apply_eraser(edited, fit), edited, atol=2e-11, rtol=0)
        assert fit['covariance_rank'] == 5, 'Track the empirical support rather than inverting null directions.'
        assert fit['rank'] <= 2, 'Centered three-class labels have at most two independent contrasts.'
    print('LEACE also works where some directions have no variance!')


def test_probe(m=reference):
    generator = t.Generator().manual_seed(2)
    labels = (t.rand(150, generator=generator) < 0.3).long()
    x = (t.randn(150, 4, generator=generator, dtype=t.float64) + 0.8 * labels[:, None]) * t.tensor([1., 20., .05, 3.], dtype=t.float64) + t.tensor([5., -40., 0., 9.], dtype=t.float64)
    x_new = x[:40] * 1.1 + 0.3
    for l2 in (0.001, 0.2):
        probe = m.fit_binary_probe(x, labels, l2=l2)
        needs(probe, 'coefficient', 'intercept')
        # The same loss, minimized by Newton's method. The last coordinate is the intercept.
        mean, scale = x.mean(0), x.std(0, correction=0)
        rows = t.cat([(x - mean) / scale, t.ones(150, 1, dtype=t.float64)], 1)
        weights, penalty = t.zeros(5, dtype=t.float64), l2 * t.diag(t.tensor([1., 1., 1., 1., 0.], dtype=t.float64))
        for _ in range(30):
            p = (rows @ weights).sigmoid()
            hessian = rows.T @ (rows * (p * (1 - p))[:, None]) / 150 + penalty
            weights = weights - t.linalg.solve(hessian, rows.T @ (p - labels) / 150 + penalty @ weights)
        expected = (x_new - mean) / scale @ weights[:4] + weights[4]
        t.testing.assert_close(x_new @ probe['coefficient'] + probe['intercept'], expected, atol=1e-3, rtol=0,
                               msg='Not the minimum. Standardize, penalize only the coefficient, keep the intercept, and express both for raw rows.')
    # Orthogonal removal makes the second coordinate constant, so its standard deviation is 0.
    points, z = four_points()
    flat = m.apply_eraser(points, m.fit_orthogonal_eraser(points, z))
    probe = m.fit_binary_probe(flat, (z[:, 0] > 0).long())
    loss = m.evaluate_binary_probe(flat, (z[:, 0] > 0).long(), probe)['log_loss']
    assert math.isclose(loss, math.log(2), rel_tol=1e-6), f'A column that never changes should keep scale 1. Your loss is {loss}, and it should be log 2.'
    # A threshold at 1.5, scored by hand: it is right on 2, -1 and 1, and wrong on -2.
    points, classes = t.tensor([[-2.], [2.], [-1.], [1.]], dtype=t.float64), t.tensor([1, 1, 0, 0])
    result = m.evaluate_binary_probe(points, classes, dict(coefficient=t.ones(1, dtype=t.float64), intercept=t.tensor(-1.5, dtype=t.float64)))
    needs(result, 'log_loss', 'accuracy')
    assert math.isclose(result['accuracy'], 0.75), f"A threshold at 1.5 is right on three of the four points, not on {result['accuracy']:.0%}."
    by_hand = (math.log(1 + math.exp(3.5)) + math.log(1 + math.exp(-.5)) + math.log(1 + math.exp(-2.5)) + math.log(1 + math.exp(-.5))) / 4
    assert math.isclose(result['log_loss'], by_hand, rel_tol=1e-6), 'Average the log loss over the rows.'
    print('The probe agrees with a second solver, and its scores with a calculation by hand!')


def test_new_reader_after_erasure(m=reference):
    """The lesson's own results: a new reader works after the old one's direction is deleted, and equal means stop a linear loss, not accuracy."""
    x, z = four_points()
    labels = (z[:, 0] > 0).long()
    q = t.tensor([-1., 1.], dtype=x.dtype) / math.sqrt(2)
    removed = x - (x @ q)[:, None] * q
    old = dict(coefficient=q, intercept=t.tensor(0., dtype=x.dtype))
    assert math.isclose(m.evaluate_binary_probe(removed, labels, old)['log_loss'], math.log(2))
    assert m.evaluate_binary_probe(removed, labels, m.fit_binary_probe(removed, labels, l2=1e-4))['log_loss'] < math.log(2) - 0.01
    erased = m.apply_eraser(x, m.fit_leace(x, z))
    assert abs(m.evaluate_binary_probe(erased, labels, m.fit_binary_probe(erased, labels, l2=1e-4))['log_loss'] - math.log(2)) < 1e-10
    points, classes = t.tensor([[-2.], [2.], [-1.], [1.]], dtype=t.float64), t.tensor([1, 1, 0, 0])
    kept = m.apply_eraser(points, m.fit_leace(points, F.one_hot(classes, 2).double()))
    t.testing.assert_close(kept, points, atol=0, rtol=0)
    assert t.equal(kept[:, 0].square() > 2.5, classes.bool())


def test_compare_word_erasers(m=reference):
    generator = t.Generator().manual_seed(12)
    n_words, width = 6, 14
    captions = F.normalize(t.randn(n_words, width, generator=generator, dtype=t.float64), dim=-1)

    def photos(count, cards):
        order = t.stack([t.randperm(n_words, generator=generator)[:cards + 1] for _ in range(count)])
        noise = 0.25 * t.randn(count, cards, width, generator=generator, dtype=t.float64)
        return captions[order[:, :1]] + 1.3 * captions[order[:, 1:]] + noise + 0.4, order[:, 1:], order[:, 0]

    cards_fit, words_fit, _ = photos(90, 4)
    cards_test, words_test, objects_test = photos(50, 3)  # not the same number of cards as in the fitting set
    copies = [a.clone() for a in (cards_fit, words_fit, cards_test, words_test)]
    erasers, shares = m.compare_word_erasers(cards_fit, words_fit, cards_test, words_test, objects_test, captions)
    names = ['No edit', 'LEACE, words mixed up', 'LEACE']
    assert set(names) <= set(erasers) and set(names) <= set(shares), f'Both dictionaries need the entries {names}.'

    def expected(labels):
        x, z = cards_fit.reshape(-1, width), t.eye(n_words, dtype=t.float64)[labels.reshape(-1)]
        return score((cards_test.reshape(-1, width) - x.mean(0)) @ oblique_map(x, z).T + x.mean(0))

    def score(rows):
        best = t.stack([rows @ caption for caption in captions], 1).max(1).indices.reshape(words_test.shape)
        return dict(word=float((best == words_test).double().mean()), object=float((best == objects_test[:, None]).double().mean()))

    def same(ours, theirs):
        return all(abs(float(ours[key]) - theirs[key]) < 1e-7 for key in ('word', 'object'))

    truth = dict(zip(names, [[score(cards_test.reshape(-1, width))], [expected(words_fit.roll(step, 1)) for step in (1, -1)], [expected(words_fit)]]))
    for name in names:
        needs(shares[name], 'word', 'object')
        help_ = {'No edit': 'Which caption has the largest dot product with the untouched vector?',
                 'LEACE, words mixed up': 'Fit on the same cards, but give each card the word of the card before it on the same photo.',
                 'LEACE': 'Fit on cards_fit with one column per word, then edit and score cards_test.'}[name]
        assert any(same(shares[name], option) for option in truth[name]), f'{name}: got {shares[name]}, expected {truth[name][0]}. {help_}'
        edited = m.apply_eraser(cards_test.reshape(-1, width), erasers[name])
        assert same(shares[name], score(edited)), f'erasers[{name!r}] is not the eraser behind shares[{name!r}].'
    assert all(t.equal(a, b) for a, b in zip(copies, (cards_fit, words_fit, cards_test, words_test))), 'Do not change the input tensors.'
    print('Your comparison and its control agree with a second implementation!')


def test_delete_then_fill(m=reference):
    x, z = four_points()
    filled = m.delete_then_fill(x, x, m.fit_orthogonal_eraser(x, z))
    t.testing.assert_close(filled, t.stack((x[:, 0], x[:, 0]), 1), atol=1e-9, rtol=0,
                           msg='On the four points the deleted second coordinate should come back as the first one, U.')
    generator = t.Generator().manual_seed(3)
    mixing = t.randn(7, 7, generator=generator, dtype=t.float64)
    labels = t.randint(0, 3, (90,), generator=generator)
    x_fit = t.randn(90, 7, generator=generator, dtype=t.float64) @ mixing + 5 + 2 * F.one_hot(labels, 7).double()
    x_new = t.randn(40, 7, generator=generator, dtype=t.float64) @ mixing + 4
    before = x_fit.clone(), x_new.clone()
    z = F.one_hot(labels, 3).double()
    orthogonal = m.fit_orthogonal_eraser(x_fit, z)
    filled = m.delete_then_fill(x_fit, x_new, orthogonal)
    assert filled.shape == x_new.shape, 'Return one edited row for every row of x.'
    assert not t.allclose(filled, m.apply_eraser(x_new, orthogonal), atol=1e-6), 'The deleted directions are still empty: add your guess back.'
    assert not t.allclose(filled, x_new, atol=1e-6), 'Nothing changed: guess from the kept part only, not from the whole row.'
    # Independent route: whiten with a Cholesky factor instead of the symmetric square root.
    centered = x_fit - x_fit.mean(0)
    factor = t.linalg.cholesky(centered.T @ centered / len(x_fit))
    white = t.linalg.solve_triangular(factor, centered.T @ (z - z.mean(0)) / len(x_fit), upper=False)
    q = t.linalg.svd(white, full_matrices=False)[0][:, :2]
    rows = t.linalg.solve_triangular(factor, (x_new - x_fit.mean(0)).T, upper=False)
    expected = x_new - (factor @ q @ (q.T @ rows)).T
    t.testing.assert_close(filled, expected, atol=1e-8, rtol=0,
                           msg='Fit the guess on x_fit only, keep the mean, and use the kept part of each row to guess its deleted part.')
    assert t.equal(x_fit, before[0]) and t.equal(x_new, before[1]), 'Do not change the input tensors.'
    print('Delete, then fill in: the four-point and independent whitening checks passed!')


def test_fresh_word_reader(m=reference):
    from sklearn.linear_model import Ridge

    generator = t.Generator().manual_seed(8)
    words = t.cat([t.arange(6), t.randint(0, 6, (174,), generator=generator).clamp(max=4)])  # words 4 and 5 are not equally common
    words_test = t.randint(0, 6, (83,), generator=generator)
    x = 3 + t.randn(180, 40, generator=generator, dtype=t.float64) + 1.1 * F.one_hot(words, 40)
    x_test = 3.5 + t.randn(83, 40, generator=generator, dtype=t.float64) + 1.1 * F.one_hot(words_test, 40)
    one_hot, one_hot_test = F.one_hot(words, 6).double(), F.one_hot(words_test, 6).double()

    def scores(ridge, rows=x_test, truth=words_test, intercept=True, add_mean=True):
        fitted = Ridge(alpha=ridge, fit_intercept=intercept).fit(x, one_hot)
        outputs = t.tensor(fitted.predict(rows)) - (0 if add_mean else one_hot.mean(0))
        return float((outputs.argmax(1) == truth).double().mean()), float((outputs - F.one_hot(truth, 6)).square().sum(1).mean()), outputs.argmax(1)

    for ridge in (0.01, 60.0):
        result = m.fresh_word_reader(x, words, x_test, words_test, 6, ridge=ridge)
        needs(result, 'answers', 'accuracy', 'loss')
        accuracy, loss = float(result['accuracy']), float(result['loss'])
        right = scores(ridge)

        def close(other):
            return abs(accuracy - other[0]) < 1e-7 and abs(loss - other[1]) < 1e-6

        if close(right):
            named = t.as_tensor(result['answers'])
            assert named.shape == (83,) and t.equal(named.long(), right[2]), 'answers should hold the number of the word that the reader names for each test row, also where it is wrong.'
            continue
        for mistake, hint in [(scores(ridge, x, words), 'You scored the rows that the reader learned from. Score x_test.'),
                              (scores(0.01), 'Use the ridge that is passed in.'),
                              (scores(ridge, add_mean=False), 'Add the mean of the one-hot words back to the outputs.'),
                              (scores(ridge, x_test - x_test.mean(0) + x.mean(0)), 'Subtract the mean of x_learn from x_test, not the mean of x_test.'),
                              (scores(ridge, intercept=False), 'Subtract the means of x_learn and of its one-hot words before you solve.')]:
            assert not close(mistake), hint
        if abs(accuracy - right[0]) < 1e-7:
            raise AssertionError(f'The accuracy is right, the loss is not: got {loss:.4f}, expected {right[1]:.4f}. Sum the squared errors over the words, then average over the rows.')
        raise AssertionError(f'With ridge={ridge}: got accuracy {accuracy:.4f} and loss {loss:.4f}, scikit-learn gets {right[0]:.4f} and {right[1]:.4f}.')
    print('The fresh reader agrees with scikit-learn!')


def test_matched_random_edit(m=reference):
    x, z = four_points()
    # By hand: the edit has length 1 for every point, direction (3, 4)/5, and the mean is (3, 1).
    q, mean = t.tensor([.6, .8], dtype=x.dtype), t.tensor([3., 1.], dtype=x.dtype)
    eraser = m.fit_leace(x, z)
    result = m.matched_random_edit(x, mean, q, eraser)
    signs = t.tensor([1. if float((row - mean) @ q) >= 0 else -1. for row in x], dtype=x.dtype)
    t.testing.assert_close(result, x - signs[:, None] * q, atol=1e-12, rtol=0, msg='Move towards the mean: subtract length * direction where (x - mean) @ direction is positive, add it where it is negative.')
    on_the_mean = m.matched_random_edit(x, x[0], q, eraser)[0]  # here (x - mean) @ direction is exactly 0
    t.testing.assert_close(on_the_mean, x[0] - q, atol=1e-12, rtol=0, msg='The sign is +1 where (x - mean) @ direction is 0, so that this row moves as far as the others.')
    generator = t.Generator().manual_seed(3)
    labels = t.arange(40) % 2
    rich = t.randn(40, 3, generator=generator, dtype=t.float64) + labels[:, None] * t.tensor([2., 0., 1.], dtype=t.float64)
    rich_eraser = m.fit_leace(rich, F.one_hot(labels, 2).double())
    direction = t.tensor([1., 2., 2.], dtype=t.float64) / 3
    target = (m.apply_eraser(rich, rich_eraser) - rich).norm(dim=-1)
    moved = m.matched_random_edit(rich, rich.mean(0), direction, rich_eraser) - rich
    t.testing.assert_close(moved.norm(dim=-1), target, atol=1e-12, rtol=1e-12, msg='Each row moves as far as the eraser moves that same row.')
    t.testing.assert_close((moved @ direction).abs(), target, atol=1e-12, rtol=1e-12, msg='Move along the random direction, not along the direction of the eraser.')
    t.testing.assert_close(m.matched_random_edit(x, x.mean(0), q, m.fit_leace(x, t.ones_like(z))), x, atol=0, rtol=0)
    print('Each row moves as far as the eraser moves it, but in a random direction!')


def test_model_outputs(m=reference):
    p = t.tensor([[.6, .3, .1], [.1, .6, .3], [.7, .2, .1], [.2, .7, .1]], dtype=t.float64)
    q = t.tensor([[.7, .2, .1], [.1, .2, .7], [.1, .8, .1], [.2, .1, .7]], dtype=t.float64)
    metrics = m.compare_model_outputs(p.log(), q.log(), t.tensor([0, 2, 0, 0]))
    needs(metrics, 'correct', 'native_correct', 'kl_from_native')
    assert metrics['correct'].tolist() == [True, False, True, False]
    assert metrics['native_correct'].tolist() == [True, True, False, False], 'Native mistakes stay mistakes, also when the edit repairs them.'
    expected = [sum(float(b) * math.log(float(b / a)) for a, b in zip(*rows)) for rows in zip(p, q)]
    t.testing.assert_close(metrics['kl_from_native'], t.tensor(expected, dtype=t.float64), msg='Weight the sum with the native distribution.')
    print('One value per row, native mistakes kept apart, KL from the native distribution!')


def test_sequential_scrubbing(m=reference):
    generator = t.Generator().manual_seed(9)
    labels = t.arange(120) % 2
    z = F.one_hot(labels, 2).double()
    signal = z @ t.randn(2, 6, generator=generator, dtype=t.float64)
    first = t.randn(120, 6, generator=generator, dtype=t.float64) + signal
    carries = [t.randn(6, 6, generator=generator, dtype=t.float64) for _ in range(2)]
    extras = [t.randn(120, 6, generator=generator, dtype=t.float64) + 0.8 * z @ t.randn(2, 6, generator=generator, dtype=t.float64) for _ in range(2)]

    sites = [(6, 'subject'), (9, 'end'), (11, 'end')]  # as in the lesson: a block and a position

    def incoming(site, erasers):
        assert site in sites, f'incoming got {site!r}. Hand it the entries of `sites`: {sites}.'
        assert len(erasers) == sites.index(site), f'Site {site} should get the {sites.index(site)} earlier erasers, and got {len(erasers)}.'
        x = first
        for eraser, carry, extra in zip(erasers, carries, extras):
            x = (x - ((x - eraser['mean']) @ eraser['right'].T) @ eraser['left'].T) @ carry + extra
        return x

    for kwargs in ({}, dict(shrinkage=0.3)):
        erasers = m.fit_sequential_erasers(sites, z, incoming, **kwargs)
        assert len(erasers) == 3, 'Return one eraser per site.'
        for site in range(3):
            x = incoming(sites[site], erasers[:site])
            actual = t.eye(6, dtype=t.float64) - erasers[site]['left'] @ erasers[site]['right']
            t.testing.assert_close(actual, oblique_map(x, z, kwargs.get('shrinkage', 0.)), atol=1e-8, rtol=0,
                                   msg='Fit each eraser with **fit_kwargs, on activations that carry the earlier edits.')
    print('Each eraser is fitted on activations that carry the earlier edits!')


def test_predeclared_data_splits():
    from chapter11_representation_geometry.exercises.part4_concept_erasure import erasure_data as data
    splits = {split: data.prompt_rows(split) for split in ('train', 'probe_train', 'development', 'final')}
    assert [len(rows) for rows in splits.values()] == [512, 320, 160, 288], 'Every named pair, template and role must be retained.'
    sets = [set(row['prompt'] for row in rows) for rows in splits.values()]
    assert all(not a & b for i, a in enumerate(sets) for b in sets[i+1:]), 'Prompt families must not overlap across fitting and evaluation.'
    for task in ('role', 'object'):
        for split in splits:
            rows = data.prompt_rows(split, task)
            assert len({row['id'] for row in rows}) == len(rows), 'Keep a unique identity for every declared example.'
            assert sum(row['role'] for row in rows) * 2 == len(rows), 'Both roles must be balanced without result-based filtering.'
            for row in rows:
                assert row['prompt'][slice(*row['span'])] == (row['a'], row['b'])[row['role']], 'The intervention position must identify the repeated subject.'
                assert row['answer'] == ((row['b'], row['a'])[row['role']] if task == 'role' else row['object']), 'Derive answers from task structure.'
    print('Disjoint prompts, all declared rows, balanced roles and exact task labels passed!')
