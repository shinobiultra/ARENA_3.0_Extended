"""Tests for 16.3. Each takes your function. The oracles are independent: a brute-force loop over subsets or orderings,
a hand-worked toy, or a mathematical identity."""

import itertools
import math
from collections.abc import Callable

import numpy as np
import torch as t
from torch import nn


# ---------------------------------------------------------------- toys and oracles


def repeated_tree() -> dict[str, np.ndarray]:
    """Five nodes, one feature split twice on a path: x0 <= 1 -> 10, else (x0 <= 2 -> 20, else 30)."""
    return {
        "left": np.array([1, -1, 3, -1, -1]),
        "right": np.array([2, -1, 4, -1, -1]),
        "feature": np.array([0, -1, 0, -1, -1]),
        "threshold": np.array([1.0, 0, 2.0, 0, 0]),
        "value": np.array([20.0, 10.0, 80 / 3, 20.0, 30.0]),
        "cover": np.array([100.0, 40.0, 60.0, 20.0, 40.0]),
    }


def correlated_tree(order: tuple[int, int] = (0, 1)) -> dict[str, np.ndarray]:
    """A tree for x0 + 2*x1 whose two binary features agree 90% of the time (cover counts 9, 1, 1, 9), split in `order`."""
    counts = np.array([9.0, 1.0, 1.0, 9.0])
    examples = np.array(list(itertools.product([0, 1], repeat=2)))
    fields = {key: [] for key in ("left", "right", "feature", "threshold", "value", "cover")}

    def add(depth: int, keep: np.ndarray) -> int:
        node = len(fields["left"])
        for key in fields:
            fields[key].append(-1)
        fields["cover"][node] = counts[keep].sum()
        fields["value"][node] = np.average(examples[keep] @ [1.0, 2.0], weights=counts[keep])
        fields["threshold"][node] = 0.5
        if depth < 2:
            feature = order[depth]
            fields["feature"][node] = feature
            fields["left"][node] = add(depth + 1, keep[examples[keep, feature] == 0])
            fields["right"][node] = add(depth + 1, keep[examples[keep, feature] == 1])
        return node

    add(0, np.arange(4))
    return {k: np.array(v, dtype=int if k in ("left", "right", "feature") else float) for k, v in fields.items()}


def _masks(d: int) -> np.ndarray:
    return np.array([[bool(s & (1 << j)) for j in range(d)] for s in range(2**d)])


def _predict(tree: dict, row: np.ndarray) -> float:
    node = 0
    row = row.astype(np.float32).astype(np.float64)
    while tree["left"][node] != -1:
        go_left = row[tree["feature"][node]] <= tree["threshold"][node]
        node = tree["left"][node] if go_left else tree["right"][node]
    return float(tree["value"][node])


def _brute_force_shapley(values: np.ndarray) -> np.ndarray:
    """Average each player's marginal contribution over every ordering. `values` has one entry per coalition bitmask."""
    d = int(math.log2(len(values)))
    total = np.zeros(d)
    orders = list(itertools.permutations(range(d)))
    for order in orders:
        current = 0
        for j in order:
            total[j] += values[current | (1 << j)] - values[current]
            current |= 1 << j
    return total / len(orders)


def _enumerated_weights(zeros, ones) -> np.ndarray:
    """The path weight at each size, from the definition: sum over subsets of prod(o or z) * s!(n-s)!/(n+1)!."""
    n = len(zeros)
    answer = np.zeros(n + 1)
    for flags in itertools.product([False, True], repeat=n):
        size = sum(flags)
        product = math.prod(ones[j] if flag else zeros[j] for j, flag in enumerate(flags))
        answer[size] += product * math.factorial(size) * math.factorial(n - size) / math.factorial(n + 1)
    return answer


def _as_np(x):
    return x.detach().numpy() if isinstance(x, t.Tensor) else np.asarray(x)


# ---------------------------------------------------------------- part 1: TreeSHAP


def test_tree_path_game(tree_path_game: Callable) -> None:
    masks = _masks(2)
    actual = tree_path_game(correlated_tree(), np.array([[1.0, 1.0]]), masks)
    np.testing.assert_allclose(actual, [[1.5, 2.8, 2.5, 3.0]], err_msg="expected [1.5, 2.8, 2.5, 3.0] for the correlated tree at x=(1,1)")
    reverse = tree_path_game(correlated_tree((1, 0)), np.array([[1.0, 1.0]]), masks)
    np.testing.assert_allclose(reverse, [[1.5, 2.0, 2.9, 3.0]], err_msg="the same function split in the other order is a different game")
    # a feature that appears twice on the path is ONE player: when it is present it controls both splits
    np.testing.assert_allclose(tree_path_game(repeated_tree(), np.array([[3.0, 99.0]]), masks), [[20, 30, 20, 30]])
    # random trees and rows against a scalar oracle
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 4, (6, 3))
    masks3 = _masks(3)
    tree = repeated_tree()

    def expected(node: int, row: np.ndarray, present: np.ndarray) -> float:
        if tree["left"][node] == -1:
            return float(tree["value"][node])
        f, left, right = tree["feature"][node], tree["left"][node], tree["right"][node]
        if present[f]:
            return expected(left if row[f] <= tree["threshold"][node] else right, row, present)
        w = tree["cover"][left] / tree["cover"][node]
        return w * expected(left, row, present) + (1 - w) * expected(right, row, present)

    got = tree_path_game(tree, x, masks3)
    for i, row in enumerate(x):
        for k, mask in enumerate(masks3):
            assert abs(got[i, k] - expected(0, row, mask)) < 1e-12, f"row {i}, coalition {mask.astype(int)}: got {got[i, k]}"
    print("All tests in `test_tree_path_game` passed!")


def test_exact_shapley(exact_shapley: Callable) -> None:
    games = np.array([[1.5, 2.8, 2.5, 3], [1.5, 2, 2.9, 3], [0, 0, 0, 1]])
    np.testing.assert_allclose(exact_shapley(games), [[0.9, 0.6], [0.3, 1.2], [0.5, 0.5]], err_msg="hand-worked 2-player games")
    rng = np.random.default_rng(1)
    values = rng.normal(size=(3, 16))
    got = exact_shapley(values)
    assert got.shape == (3, 4), f"expected shape (3, 4), got {got.shape}"
    for row in range(3):
        np.testing.assert_allclose(got[row], _brute_force_shapley(values[row]), atol=1e-12, err_msg="must equal the average over all 24 orderings")
    np.testing.assert_allclose(got.sum(-1), values[:, -1] - values[:, 0], atol=1e-12, err_msg="the credits must add up to v(all) - v(empty)")
    print("All tests in `test_exact_shapley` passed!")


def test_extend_path(extend_path: Callable) -> None:
    zeros = np.array([[0.2, 0.7, 0.5], [0.0, 0.4, 1.0], [0.6, 0.2, 0.3]])
    ones = np.array([[1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]])
    weights = np.ones((3, 1))
    for k in range(3):
        previous, snapshot = weights, weights.copy()
        weights = extend_path(weights, zeros[:, k], ones[:, k])
        want = [_enumerated_weights(z[: k + 1], o[: k + 1]) for z, o in zip(zeros, ones)]
        np.testing.assert_allclose(weights, want, err_msg=f"after adding feature {k}: every subset, weighted by s!(n-s)!/(n+1)!")
        np.testing.assert_array_equal(previous, snapshot, err_msg="extend_path must not change its input")
    print("All tests in `test_extend_path` passed!")


def test_unwind_path(unwind_path: Callable) -> None:
    zeros = np.array([[0.2, 0.7, 0.5], [0.0, 0.4, 1.0], [0.6, 0.2, 0.3]])
    ones = np.array([[1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]])
    weights = np.array([_enumerated_weights(z, o) for z, o in zip(zeros, ones)])
    original = weights.copy()
    for k in range(3):
        got = unwind_path(weights, zeros[:, k], ones[:, k])
        want = [_enumerated_weights(np.delete(z, k), np.delete(o, k)) for z, o in zip(zeros, ones)]
        np.testing.assert_allclose(got, want, atol=1e-14, err_msg=f"removing feature {k} must give the weights of the other two")
        np.testing.assert_array_equal(weights, original, err_msg="unwind_path must not change its input")
    try:
        unwind_path(np.zeros((1, 2)), np.zeros(1), np.zeros(1))
    except ValueError:
        pass
    else:
        raise AssertionError("a dead path (zero fraction 0 and one fraction 0) has no inverse: raise ValueError")
    print("All tests in `test_unwind_path` passed!")


def test_tree_shap(tree_shap: Callable) -> None:
    rng = np.random.default_rng(2)
    x = rng.uniform(-1, 4, (17, 3))
    masks = _masks(3)
    for tree in (repeated_tree(), correlated_tree(), correlated_tree((1, 0))):
        # path-dependent: the cover-weighted game, solved by brute force over orderings
        def expected(node: int, row: np.ndarray, present: np.ndarray) -> float:
            if tree["left"][node] == -1:
                return float(tree["value"][node])
            f, left, right = tree["feature"][node], tree["left"][node], tree["right"][node]
            if present[f]:
                return expected(left if row[f] <= tree["threshold"][node] else right, row, present)
            w = tree["cover"][left] / tree["cover"][node]
            return w * expected(left, row, present) + (1 - w) * expected(right, row, present)

        want = np.array([_brute_force_shapley(np.array([expected(0, row, m) for m in masks])) for row in x])
        np.testing.assert_allclose(tree_shap(tree, x), want, atol=1e-12, err_msg="path-dependent TreeSHAP must equal exact Shapley of the cover-weighted game")
        # interventional: one donor per query; the game is "features in the coalition from x, the rest from the donor"
        donor = rng.uniform(-1, 4, x.shape)
        want_donor = np.array([
            _brute_force_shapley(np.array([_predict(tree, np.where(m, row, other)) for m in masks])) for row, other in zip(x, donor)
        ])
        np.testing.assert_allclose(tree_shap(tree, x, donor), want_donor, atol=1e-12, err_msg="with donors, TreeSHAP must equal exact Shapley of the query/donor hybrid game")
        np.testing.assert_array_equal(tree_shap(tree, x)[:, 2], 0, err_msg="a feature the tree never splits on gets exactly zero")
    constant = {key: value[:1].copy() for key, value in repeated_tree().items()}
    constant["left"][0] = constant["right"][0] = -1
    np.testing.assert_array_equal(tree_shap(constant, x), np.zeros_like(x), err_msg="a one-leaf tree explains nothing")
    print("All tests in `test_tree_shap` passed!")


def test_interventional_game(interventional_game: Callable) -> None:
    def predict(x):
        return x[:, 0] + x[:, 0] * x[:, 1]

    x = np.array([[2.0, 3.0], [4.0, 5.0]])
    background = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 1.0]])
    masks = _masks(2)
    got = interventional_game(predict, x, background, masks)
    want = np.array([[np.mean([predict(np.where(m, row, donor)[None])[0] for donor in background]) for m in masks] for row in x])
    np.testing.assert_allclose(got, want, err_msg="v(S) = average over donors of the prediction on (x in S, donor outside S)")
    assert abs(got[0, 0] - predict(background.mean(0)[None])[0]) > 0.1, "this model is nonlinear: averaging predictions is not predicting the average donor"
    print("All tests in `test_interventional_game` passed!")


def test_saabas(saabas: Callable) -> None:
    base, phi = saabas(correlated_tree(), np.array([[1.0, 1.0]]))
    np.testing.assert_allclose(base, [1.5])
    np.testing.assert_allclose(phi, [[1.3, 0.2]], err_msg="each step down the path is credited to the feature that was split on")
    np.testing.assert_allclose(base + phi.sum(1), [3.0], err_msg="Saabas credits add up to the prediction")
    assert not np.allclose(phi, [[0.9, 0.6]]), "Saabas is not Shapley: the exact values here are (0.9, 0.6)"
    base, phi = saabas(repeated_tree(), np.array([[3.0, 0.0]]))
    np.testing.assert_allclose(phi, [[10.0, 0.0]])
    print("All tests in `test_saabas` passed!")


# ---------------------------------------------------------------- part 2: DeepSHAP


def _tiny_relu() -> nn.Sequential:
    """f(x) = ReLU(2 x0 + x1 - 2)."""
    net = nn.Sequential(nn.Linear(2, 1), nn.ReLU(), nn.Linear(1, 1)).double()
    net[0].weight.data = t.tensor([[2.0, 1.0]], dtype=t.float64)
    net[0].bias.data = t.tensor([-2.0], dtype=t.float64)
    net[2].weight.data = t.ones(1, 1, dtype=t.float64)
    net[2].bias.data = t.zeros(1, dtype=t.float64)
    return net.requires_grad_(False)


def _random_net(seed: int, d: int = 4, h: int = 6) -> nn.Sequential:
    t.manual_seed(seed)
    return nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1)).double().requires_grad_(False)


def test_rescale_multipliers(rescale_multipliers: Callable, relu_slopes: Callable) -> None:
    net = _tiny_relu()
    x, ref = t.tensor([[1.0, 1.0]], dtype=t.float64), t.zeros(1, 2, dtype=t.float64)
    m = rescale_multipliers(net, relu_slopes(net, x, ref))
    np.testing.assert_allclose(_as_np(m), [[2 / 3, 1 / 3]], err_msg="ReLU slope (1-0)/(1-(-2)) = 1/3, times the weights (2, 1)")
    # on any network, multipliers times (x - ref) add up to f(x) - f(ref): completeness for one reference
    net = _random_net(0)
    t.manual_seed(1)
    x, ref = t.randn(9, 4, dtype=t.float64), t.randn(9, 4, dtype=t.float64)
    m = rescale_multipliers(net, relu_slopes(net, x, ref))
    assert tuple(m.shape) == (9, 4), f"expected shape (9, 4), got {tuple(m.shape)}"
    got = ((x - ref) * m).sum(1)
    want = (net(x) - net(ref)).squeeze(-1)
    np.testing.assert_allclose(_as_np(got), _as_np(want), atol=1e-10, err_msg="sum of (x - ref) * multiplier must equal f(x) - f(ref)")
    # when x equals the reference the slope is undefined; the multiplier is the gradient there
    m_same = rescale_multipliers(net, relu_slopes(net, x, x))
    grad = t.autograd.functional.jacobian(lambda z: net(z).sum(), x)
    np.testing.assert_allclose(_as_np(m_same), _as_np(grad), atol=1e-10, err_msg="at x == ref, use the gradient")
    print("All tests in `test_rescale_multipliers` passed!")


def test_background_deepshap(background_deepshap: Callable) -> None:
    net = _tiny_relu()
    x = t.tensor([[1.0, 1.0]], dtype=t.float64)
    got = background_deepshap(net, x, t.zeros(1, 2, dtype=t.float64))
    np.testing.assert_allclose(_as_np(got), [[2 / 3, 1 / 3]], err_msg="one reference at the origin: Rescale gives (2/3, 1/3), exact Shapley gives (1/2, 1/2)")
    net = _random_net(3)
    t.manual_seed(4)
    x, background = t.randn(7, 4, dtype=t.float64), t.randn(5, 4, dtype=t.float64)
    got = background_deepshap(net, x, background)
    assert tuple(got.shape) == (7, 4)
    base = net(background).mean()
    np.testing.assert_allclose(_as_np(base + got.sum(1)), _as_np(net(x).squeeze(-1)), atol=1e-10, err_msg="mean f(background) + sum of credits must equal f(x)")
    # a linear model: every method must equal the exact answer w_i * (x_i - mean background_i)
    linear = nn.Sequential(nn.Linear(4, 1)).double().requires_grad_(False)
    want = linear[0].weight[0] * (x - background.mean(0))
    np.testing.assert_allclose(_as_np(background_deepshap(linear, x, background)), _as_np(want), atol=1e-10)
    print("All tests in `test_background_deepshap` passed!")


def test_deep_exact_shapley(deep_exact_shapley: Callable) -> None:
    net = _tiny_relu()
    x = t.tensor([[1.0, 1.0]], dtype=t.float64)
    got = deep_exact_shapley(net, x, t.zeros(1, 2, dtype=t.float64))
    np.testing.assert_allclose(_as_np(got), [[0.5, 0.5]], atol=1e-12, err_msg="ReLU(2 x0 + x1 - 2) at (1, 1): v = (0, 0, 0, 1), so (1/2, 1/2)")
    net = _random_net(5)
    t.manual_seed(6)
    x, background = t.randn(3, 4, dtype=t.float64), t.randn(4, 4, dtype=t.float64)
    got = _as_np(deep_exact_shapley(net, x, background))
    for i in range(3):
        values = np.array([
            np.mean([net(t.where(t.tensor(_masks(4)[s]), x[i], b)[None]).item() for b in background]) for s in range(16)
        ])
        np.testing.assert_allclose(got[i], _brute_force_shapley(values), atol=1e-10, err_msg=f"row {i}: average over all 24 orderings")
    print("All tests in `test_deep_exact_shapley` passed!")


# ---------------------------------------------------------------- part 3: Expected Gradients


def test_interpolate_paths(interpolate_paths: Callable) -> None:
    x, baseline = t.tensor([[2.0, 4.0]], dtype=t.float64), t.tensor([[0.0, 2.0]], dtype=t.float64)
    got = interpolate_paths(x, baseline, t.tensor([0.0], dtype=t.float64))
    np.testing.assert_allclose(_as_np(got), [[0.0, 2.0]], err_msg="alpha = 0 is the baseline")
    got = interpolate_paths(x, baseline, t.tensor([1.0], dtype=t.float64))
    np.testing.assert_allclose(_as_np(got), [[2.0, 4.0]], err_msg="alpha = 1 is the input")
    got = interpolate_paths(x, baseline, t.tensor([0.25], dtype=t.float64))
    np.testing.assert_allclose(_as_np(got), [[0.5, 2.5]])
    noise = t.tensor([[0.1, -0.1]], dtype=t.float64)
    got = interpolate_paths(x, baseline, t.tensor([0.25], dtype=t.float64), noise)
    np.testing.assert_allclose(_as_np(got), [[0.6, 2.4]], err_msg="noise is added after interpolating")
    # (n, k) alphas with (n, k, d) baselines
    got = interpolate_paths(x[:, None, :], t.zeros(1, 3, 2, dtype=t.float64), t.tensor([[0.0, 0.5, 1.0]], dtype=t.float64))
    np.testing.assert_allclose(_as_np(got), [[[0, 0], [1, 2], [2, 4]]])
    print("All tests in `test_interpolate_paths` passed!")


def test_expected_gradient_samples(expected_gradient_samples: Callable) -> None:
    # f(z) = ReLU(z) at x = 1 with baseline -1: each sample is 2 * 1[alpha > 1/2], so 0 or 2
    relu = nn.Sequential(nn.ReLU()).double()
    x = t.tensor([[1.0]], dtype=t.float64)
    baselines = -t.ones(1, 4, 1, dtype=t.float64)
    alphas = t.tensor([[0.1, 0.4, 0.6, 0.9]], dtype=t.float64)
    got = _as_np(expected_gradient_samples(relu, x, baselines, alphas))
    np.testing.assert_allclose(got[0, :, 0], [0, 0, 2, 2], err_msg="the gradient of ReLU is 1 only on the active half of the path; times (x - baseline) = 2")
    # f(z) = w . z: the gradient is w everywhere, so every sample is (x - baseline) * w whatever alpha is
    net = nn.Sequential(nn.Linear(3, 1)).double().requires_grad_(False)
    t.manual_seed(0)
    x, baselines, alphas = t.randn(5, 3, dtype=t.float64), t.randn(5, 6, 3, dtype=t.float64), t.rand(5, 6, dtype=t.float64)
    got = _as_np(expected_gradient_samples(net, x, baselines, alphas))
    assert got.shape == (5, 6, 3), f"expected (n, k, d) = (5, 6, 3), got {got.shape}"
    np.testing.assert_allclose(got, _as_np((x[:, None, :] - baselines) * net[0].weight[0]), atol=1e-12)
    # f(z) = sum z^2: the gradient at the path point is 2 z
    net2 = _SumSquares()
    got = _as_np(expected_gradient_samples(net2, x, baselines, alphas))
    point = baselines + alphas[..., None] * (x[:, None, :] - baselines)
    np.testing.assert_allclose(got, _as_np((x[:, None, :] - baselines) * 2 * point), atol=1e-10, err_msg="gradient is evaluated at the interpolated point, not at x")
    print("All tests in `test_expected_gradient_samples` passed!")


class _SumSquares(nn.Module):
    def forward(self, z):
        return z.square().sum(-1, keepdim=True)


def test_expected_gradients(expected_gradients: Callable) -> None:
    net = nn.Sequential(nn.Linear(3, 1)).double().requires_grad_(False)
    t.manual_seed(1)
    x, background = t.randn(4, 3, dtype=t.float64), t.randn(5, 3, dtype=t.float64)
    got = expected_gradients(net, x, background[:1], 7, seed=0)
    np.testing.assert_allclose(_as_np(got), _as_np((x - background[0]) * net[0].weight[0]), atol=1e-12, err_msg="one background row and a linear model: every sample is the same")
    a = expected_gradients(net, x, background, 10, seed=3)
    b = expected_gradients(net, x, background, 10, seed=3)
    c = expected_gradients(net, x, background, 10, seed=4)
    np.testing.assert_array_equal(_as_np(a), _as_np(b), err_msg="same seed, same draws")
    assert not np.allclose(_as_np(a), _as_np(c)), "a different seed must draw different baselines"
    big = expected_gradients(net, x, background, 20000, seed=0)
    np.testing.assert_allclose(_as_np(big), _as_np((x - background.mean(0)) * net[0].weight[0]), atol=0.08, err_msg="with many samples, a linear model gives (x - mean baseline) * w")
    noisy = expected_gradients(_SumSquares(), x, background, 5, seed=0, noise_std=0.0)
    noisier = expected_gradients(_SumSquares(), x, background, 5, seed=0, noise_std=0.5)
    assert not np.allclose(_as_np(noisy), _as_np(noisier)), "noise_std must perturb the points where the gradient is taken"
    # With one baseline the fractions are the only source of randomness.
    point = t.ones(1, 1, dtype=t.float64)
    crossing = expected_gradients(nn.ReLU(), point, -point, 4096, seed=0)
    np.testing.assert_allclose(
        _as_np(crossing), [[1.0]], atol=0.1,
        err_msg="From -1 to 1, sample both halves of the ReLU path. A fixed midpoint misses the positive half.",
    )
    print("All tests in `test_expected_gradients` passed!")


# ---------------------------------------------------------------- part 4: complete but different


def test_ranked_replacement_curves(ranked_replacement_curves: Callable) -> None:
    # an additive game v(S) = sum of weights in S
    w = np.array([5.0, -3.0, 1.0, 0.5])
    values = np.array([sum(w[j] for j in range(4) if s & (1 << j)) for s in range(16)])
    game = np.tile(values, (3, 1))
    got = ranked_replacement_curves(game, np.tile(w, (3, 1)))
    # order by |attribution|: 5, -3, 1, 0.5 -> |5|, |5-3|, |5-3+1|, |5-3+1+0.5|
    np.testing.assert_allclose(got, [0, 5, 2, 3, 3.5], err_msg="order by |attribution|, largest first; the curve is |v(top k) - v(empty)|")
    reversed_order = ranked_replacement_curves(game, np.tile(w[::-1], (3, 1)))
    assert reversed_order[0] == 0 and abs(reversed_order[-1] - 3.5) < 1e-12, "every order starts at 0 and ends at |v(all) - v(empty)|"
    # a different order for each row, averaged over rows
    game2 = np.stack([values, values])
    attr = np.array([w, w[::-1]])
    got2 = ranked_replacement_curves(game2, attr)
    first = np.array([0, 5, 2, 3, 3.5])
    second_order = np.argsort(-np.abs(w[::-1]), kind="stable")
    mask, second = 0, [0.0]
    for j in second_order:
        mask |= 1 << int(j)
        second.append(abs(values[mask] - values[0]))
    np.testing.assert_allclose(got2, (first + np.array(second)) / 2, err_msg="the curve is the mean over rows, each row with its own order")
    print("All tests in `test_ranked_replacement_curves` passed!")


# ---------------------------------------------------------------- bonus


def test_reveal_cancel_groups(reveal_cancel_groups: Callable) -> None:
    ref, pos, neg = (t.tensor([v], dtype=t.float64) for v in (0.0, 2.0, -1.0))
    cp, cn = reveal_cancel_groups(t.relu, ref, pos, neg)
    np.testing.assert_allclose(_as_np(cp), [1.5], err_msg="the positive group's two-player Shapley share through ReLU")
    np.testing.assert_allclose(_as_np(cn), [-0.5])
    np.testing.assert_allclose(_as_np(cp + cn), [1.0], err_msg="the two credits add up to g(z0 + p + n) - g(z0)")
    cp, cn = reveal_cancel_groups(lambda z: z.square(), t.tensor([1.0], dtype=t.float64), t.tensor([2.0], dtype=t.float64), t.tensor([-1.0], dtype=t.float64))
    np.testing.assert_allclose(_as_np(cp + cn), [3.0], err_msg="completeness for any activation: g(2) - g(1) = 4 - 1 + ... check (1 + 2 - 1)^2 - 1")
    print("All tests in `test_reveal_cancel_groups` passed!")
