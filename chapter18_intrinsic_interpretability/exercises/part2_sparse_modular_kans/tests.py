"""Tests for 18.2. The expected values come from hand-worked examples, SciPy or a slow second method."""

import numpy as np
import torch as t
from scipy.interpolate import BSpline
from torch.func import vmap


def _passed(name: str) -> None:
    print(f"All tests in `{name}` passed!")


def _close(actual, expected, message: str, atol: float = 1e-5) -> None:
    actual, expected = t.as_tensor(actual), t.as_tensor(expected)
    assert actual.shape == expected.shape, f"{message}: shape {tuple(actual.shape)}, expected {tuple(expected.shape)}"
    assert t.allclose(actual.double(), expected.double(), atol=atol), f"{message}: got\n{actual}\nexpected\n{expected}"


# ---------------------------------------------------------------------------------------------
# Part 1
# ---------------------------------------------------------------------------------------------
def test_wiring_cost(wiring_cost):
    # Two inputs at 0.25 and 0.75, one output at 0.5: both wires are 0.25 long.
    small = {"W": [t.tensor([[2.0, -4.0]])], "b": [t.tensor([100.0])]}
    _close(wiring_cost(small, 1.0, 0.0), t.tensor(6.0), "price 0 should give the sum of |weights| (biases are free)")
    _close(wiring_cost(small, 0.0, 1.0), t.tensor(1.5), "base 0 should give |weight| times distance")
    _close(wiring_cost(small, 0.5, 2.0), t.tensor(6.0), "the cost is |weight| * (base + price * distance)")
    # One matrix entry at a time, with different layer sizes: rows are the next layer, columns this layer.
    W = t.zeros(3, 2)
    W[2, 0] = 1.0  # from 0.25 to 5/6
    _close(wiring_cost({"W": [W], "b": [t.zeros(3)]}, 0.0, 1.0), t.tensor(5 / 6 - 1 / 4), "distance of weight [2, 0]")
    # Several layers, compared with a loop over single weights.
    g = t.Generator().manual_seed(0)
    net = {"W": [t.randn(5, 4, generator=g), t.randn(3, 5, generator=g), t.randn(2, 3, generator=g)]}
    net["b"] = [t.randn(5), t.randn(3), t.randn(2)]
    slow = 0.0
    for W in net["W"]:
        for j in range(W.shape[0]):
            for i in range(W.shape[1]):
                slow += abs(W[j, i].item()) * (0.3 + 0.7 * abs((j + 0.5) / W.shape[0] - (i + 0.5) / W.shape[1]))
    _close(wiring_cost(net, 0.3, 0.7), t.tensor(slow), "three layers")
    stacked = {key: [t.stack([v, 2 * v]) for v in values] for key, values in net.items()}
    both = vmap(wiring_cost)(stacked, t.tensor([0.3, 0.3]), t.tensor([0.7, 0.7]))
    _close(both, t.tensor([slow, 2 * slow]), "called through vmap on two networks")
    _passed("test_wiring_cost")


def test_reorder_neurons(reorder_neurons, forward, new_net):
    net = new_net(3)
    net["b"] = [t.randn(len(b), generator=t.Generator().manual_seed(k)) for k, b in enumerate(net["b"])]
    saved = {key: [v.clone() for v in values] for key, values in net.items()}
    x = t.randn(50, 4, generator=t.Generator().manual_seed(9))
    for layer in (0, 1):
        order = t.randperm(12, generator=t.Generator().manual_seed(layer))
        new = reorder_neurons(net, layer, order)
        for k, old in enumerate(order.tolist()):
            message = f"position {k} should hold the neuron that was at order[{k}] = {old}"
            _close(new["W"][layer][k], saved["W"][layer][old], f"incoming weights: {message}")
            _close(new["b"][layer][k], saved["b"][layer][old], f"bias: {message}")
            _close(new["W"][layer + 1][:, k], saved["W"][layer + 1][:, old], f"outgoing weights: {message}")
        _close(forward(new, x), forward(net, x), "the outputs should not change")
        for key in saved:
            for before, now in zip(saved[key], net[key]):
                assert t.equal(before, now), "the network you were given has changed: build new lists instead"
    _passed("test_reorder_neurons")


def _two_part_net(sizes=(4, 12, 12, 2), split=(5, 7)):
    """A hand-made network of two separate parts, with shuffled neurons. `split`: neurons per hidden layer for output 1."""
    g = t.Generator().manual_seed(1)
    W = [t.randn(b, a, generator=g) for a, b in zip(sizes, sizes[1:])]
    first = [t.arange(4) < 2, t.arange(12) < split[0], t.arange(12) < split[1], t.arange(2) < 1]
    for layer in range(3):
        W[layer] = W[layer] * (first[layer + 1][:, None] == first[layer][None, :])
    b = [t.zeros(n) for n in sizes[1:]]
    orders = [t.randperm(12, generator=g) for _ in range(2)]
    W[0], W[1] = W[0][orders[0]], W[1][:, orders[0]]
    W[1], W[2] = W[1][orders[1]], W[2][:, orders[1]]
    return {"W": W, "b": b}, [first[1][orders[0]], first[2][orders[1]]]


def test_cut_matrix(cut_matrix, forward):
    net, group = _two_part_net()
    x = t.rand(800, 4, generator=t.Generator().manual_seed(2)) * 2 - 1
    y = forward(net, x)
    _close(
        cut_matrix(net, group, x, y),
        t.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "a network made of two separate parts (row 0 = cut the group of output 1, columns = outputs)",
        atol=1e-4,
    )
    # An uneven group: compare with the definition, and with a target that isn't the network's own output.
    uneven = [t.arange(12) < 3, t.arange(12) == 11]
    target = y + 0.5 * x[:, :2]
    expected = []
    for cut in (uneven, [~row for row in uneven]):
        out = forward(net, x, cut)
        expected.append(
            [
                ((out[:, k] - target[:, k]) ** 2).mean() / ((target[:, k] - target[:, k].mean()) ** 2).mean()
                for k in range(2)
            ]
        )
    _close(cut_matrix(net, uneven, x, target), t.tensor(expected), "an uneven split", atol=2e-3)
    _passed("test_cut_matrix")


def test_find_group(find_group, forward, sizes):
    net, group = _two_part_net(sizes)
    x = t.rand(500, 4, generator=t.Generator().manual_seed(4)) * 2 - 1
    found = find_group(net, x, forward(net, x))
    assert len(found) == 2, "return one row of True/False for each of the two hidden layers"
    for layer, (mine, truth) in enumerate(zip(found, group)):
        assert t.as_tensor(mine).dtype == t.bool, "the rows should hold True/False values"
        assert mine.shape == truth.shape, f"layer {layer}: expected one value per neuron"
        wrong = (mine != truth).nonzero().flatten().tolist()
        assert not wrong, f"layer {layer}: neurons {wrong} are in the wrong group"
    _passed("test_find_group")


def _spill(forward, net, group, x, y) -> float:
    """The definition, written out: error of output 2 without the group, and of output 1 without the others."""
    without_group, without_rest = forward(net, x, group), forward(net, x, [~row for row in group])
    error = lambda out, k: (((out[:, k] - y[:, k]) ** 2).mean() / ((y[:, k] - y[:, k].mean()) ** 2).mean()).item()
    return (error(without_group, 1) + error(without_rest, 0)) / 2


def test_compare_splits(compare_splits, forward, tidy):
    keys = {"picture", "tidied picture", "found", "random"}
    x_find = t.rand(500, 4, generator=t.Generator().manual_seed(5)) * 2 - 1
    x_test = t.rand(600, 4, generator=t.Generator().manual_seed(6)) * 2 - 1
    # Two separate parts of very different sizes: output 1 uses 2 and 3 of the 12 neurons per layer.
    net, truth = _two_part_net(split=(2, 3))
    target = lambda x: forward(net, x)
    y_test = target(x_test)
    result = compare_splits(net, target, x_find, x_test)
    assert set(result) == keys, f"return a dict with the keys {sorted(keys)}"
    assert abs(result["found"]) < 1e-3, (
        f"in a network of two separate parts the found groups should have spill 0, got {result['found']}"
    )
    left_half = [t.arange(12) < 6] * 2
    for key, drawn in (("picture", net), ("tidied picture", tidy(net)[0])):
        expected = _spill(forward, drawn, left_half, x_test, y_test)
        assert abs(result[key] - expected) < 5e-3, (
            f"'{key}' should be {expected:.3f} for this network, got {result[key]:.3f}"
        )
    # Here the labels of output 1 are far off on x_find only. So every neuron seems to matter for output 1 there,
    # all neurons end up in one group, and the spill is (1 + 0) / 2. Groups chosen on x_test would still get 0.
    far_off = t.tensor([50.0, 0.0])
    shifted = lambda x: target(x) + far_off if x.shape == x_find.shape and t.equal(x, x_find) else target(x)
    chosen = compare_splits(net, shifted, x_find, x_test)["found"]
    assert abs(chosen - 0.5) < 0.01, "choose the found groups with x_find and target(x_find), and score them on x_test"
    # Random groups: compare with many draws of groups that have the same sizes as the true ones.
    g = t.Generator().manual_seed(7)

    def many_draws(net, truth, y):
        draws = [
            _spill(forward, net, [row[t.randperm(12, generator=g)] for row in truth], x_test, y) for _ in range(300)
        ]
        return np.mean(draws), np.std(draws) / 20**0.5

    middle, wobble = many_draws(net, truth, y_test)
    for seed in range(6):
        value = compare_splits(net, target, x_find, x_test, seed)["random"]
        assert abs(value - middle) < 4.5 * wobble, (
            f"'random' should be near {middle:.2f} (the mean of 20 random groups), got {value:.2f}"
        )
    # Here output 1 uses one neuron per layer, so the size of the random groups matters a lot.
    net, truth = _two_part_net(split=(1, 1))
    middle, wobble = many_draws(net, truth, target(x_test))
    value = np.mean([compare_splits(net, target, x_find, x_test, seed)["random"] for seed in range(6)])
    assert abs(value - middle) < 4.5 * wobble / 6**0.5, (
        f"'random' should be near {middle:.2f}, got {value:.2f}. Do your random groups have the sizes of the found ones?"
    )
    _passed("test_compare_splits")


# ---------------------------------------------------------------------------------------------
# Parts 2 and 3
# ---------------------------------------------------------------------------------------------
def _scipy_bumps(x, knots, degree):
    count = len(knots) - degree - 1
    columns = []
    for k in range(count):
        values = BSpline.basis_element(knots[k : k + degree + 2].numpy(), extrapolate=False)(x.numpy())
        columns.append(t.as_tensor(np.nan_to_num(values)))
    return t.stack(columns, dim=-1)


def test_bspline_basis(bspline_basis):
    hats = bspline_basis(t.tensor([0.25, -0.5]), t.tensor([-2.0, -1.0, 0.0, 1.0, 2.0]), 1)
    _close(hats, t.tensor([[0.0, 0.75, 0.25], [0.5, 0.5, 0.0]]), "hats at x = 0.25 and x = -0.5")
    boxes = bspline_basis(t.tensor([0.0, 0.5, 0.999]), t.tensor([0.0, 0.5, 1.0]), 0)
    _close(boxes, t.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]), "a box includes its left knot and not its right one")
    uneven = t.tensor([-1.3, -1.0, -0.4, 0.1, 0.35, 0.8, 1.2, 1.7])
    x = t.tensor([-0.95, -0.31, 0.02, 0.2, 0.61, 1.1])
    for degree in (1, 2, 3):
        _close(
            bspline_basis(x, uneven, degree),
            _scipy_bumps(x, uneven, degree),
            f"degree {degree}, uneven knots, against SciPy",
        )
    batch = x.reshape(2, 3)
    _close(bspline_basis(batch, uneven, 2), _scipy_bumps(x, uneven, 2).reshape(2, 3, -1), "an input of shape [2, 3]")
    _passed("test_bspline_basis")


def test_kan_layer(KANLayer):
    t.manual_seed(0)
    layer = KANLayer(3, 2, limit=1.0)
    x = t.tensor([[0.3, -0.7, 0.05], [-1.0, 0.9, 0.5], [1.4, -2.0, 0.0]])
    out = layer.curves(x)
    assert out.shape == (3, 2, 3), (
        f"curves(x) should have shape [batch, n_out, n_in] = (3, 2, 3), got {tuple(out.shape)}"
    )
    inside = x.clamp(-1.0, 1.0 - 1e-9)
    for j in range(2):
        for i in range(3):
            spline = BSpline(layer.knots.numpy(), layer.coef[j, i].detach().numpy(), layer.degree)(inside[:, i].numpy())
            expected = t.as_tensor(spline) + layer.slope[j, i].detach() * x[:, i]
            _close(
                out[:, j, i].detach(),
                expected,
                f"curve from input {i} to node {j} (the last row lies outside the limits)",
            )
    _close(layer(x).detach(), out.sum(-1).detach(), "a node adds up its curves")
    _close(layer.curves(x.reshape(3, 1, 3)).detach(), out.reshape(3, 1, 2, 3).detach(), "extra batch dimensions")
    _passed("test_kan_layer")


def test_name_curve(name_curve):
    rng = np.random.default_rng(0)
    u = rng.uniform(-1, 1, 400)
    name, c = name_curve(u, 3 * u - 1)
    assert name == "line" and np.allclose(c, [3, -1]), f"3u - 1 is a line with coefficients [3, -1], got {name}, {c}"
    name, c = name_curve(u, 2 * u**2 - u + 0.5)
    assert name == "parabola" and np.allclose(c, [2, -1, 0.5]), f"2u^2 - u + 0.5 is a parabola, got {name}, {c}"
    name, c = name_curve(u, np.sin(9 * u))
    assert name == "no name" and np.allclose(c, np.polyfit(u, np.sin(9 * u), 2)), (
        f"a fast wave has no name here, got {name}, {c}"
    )
    # The threshold decides, and it is about the share of the variance (not about the size of the error).
    slightly_bent = u + 0.3 * u**2
    share = 1 - np.var(slightly_bent - np.polyval(np.polyfit(u, slightly_bent, 1), u)) / np.var(slightly_bent)
    assert name_curve(u, slightly_bent, threshold=share - 0.001)[0] == "line", "prefer the line if it explains enough"
    assert name_curve(u, slightly_bent, threshold=share + 0.001)[0] == "parabola", "use the threshold you are given"
    assert name_curve(u, 0.001 * np.sin(9 * u))[0] == "no name", "a small curve needs an equally good fit"
    assert name_curve(u, 100 + u)[0] == "line", "a constant shift doesn't change the name"
    _passed("test_name_curve")


def test_product_share(product_share):
    g = t.Generator().manual_seed(0)
    p, q = t.rand(3000, 2, generator=g) * 2 - 1, t.rand(3000, 2, generator=g) * 2 - 1
    x_only = lambda x: t.stack(
        [x[:, 0] * x[:, 1], t.sin(3 * x[:, 0]) + x[:, 1] ** 3 + 7, -0.25 * x[:, 0] * x[:, 1] + x[:, 0]], -1
    )
    _close(
        product_share(x_only, p, q),
        t.tensor([1.0, 0.0, -0.25]),
        "nodes that send x*y, only a sum of curves, and -x*y/4 + x",
    )
    # A part with another interaction: compare with an ordinary least-squares slope, rectangle by rectangle.
    part = lambda x: (t.exp(x[:, 0] * x[:, 1] + x[:, 0]))[:, None]
    corner = lambda a, b: np.exp(a * b + a)
    x1, y1, x2, y2 = (v.numpy() for v in (p[:, 0], p[:, 1], q[:, 0], q[:, 1]))
    delta = corner(x1, y1) - corner(x1, y2) - corner(x2, y1) + corner(x2, y2)
    slope = np.linalg.lstsq(((x1 - x2) * (y1 - y2))[:, None], delta, rcond=None)[0]
    _close(product_share(part, p, q), t.as_tensor(slope), "a node that sends exp(xy + x)", atol=1e-4)
    _passed("test_product_share")


# ---------------------------------------------------------------------------------------------
# Part 4
# ---------------------------------------------------------------------------------------------
def test_best_split(best_split):
    x = np.column_stack([np.zeros(6), np.arange(6.0)])
    feature, threshold, gain = best_split(x, np.array([0.0, 0, 1, 1, 1, 1]))
    assert (feature, threshold) == (1, 1.5), (
        f"the best question is feature 1 <= 1.5, got feature {feature} <= {threshold}"
    )
    assert np.isclose(gain, 4 / 3), f"the gain is a drop in the SUM of squared errors, 4/3 here, got {gain}"
    assert tuple(best_split(x, np.ones(6))) == (None, None, 0.0), "a constant target can't be improved"
    twins = np.column_stack([np.arange(4.0), np.arange(4.0)])
    assert best_split(twins, np.array([0.0, 0, 2, 2]))[0] == 0, "on a tie, keep the first feature"
    symmetric = best_split(np.arange(3.0)[:, None], np.array([1.0, 0, 1]))
    assert symmetric[1] == 0.5, "on a tie, keep the lowest threshold"
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(25, 3)), rng.normal(size=25)
    slow = []
    for f in range(3):
        values = sorted(set(x[:, f]))
        for low, high in zip(values, values[1:]):
            sides = [y[x[:, f] <= (low + high) / 2], y[x[:, f] > (low + high) / 2]]
            slow.append((sum(len(s) * np.var(s) for s in sides), f, (low + high) / 2))
    error, f, threshold = min(slow)
    result = best_split(x, y)
    assert result[0] == f and np.isclose(result[1], threshold), "25 random rows: another split is better"
    assert np.isclose(result[2], 25 * np.var(y) - error), "25 random rows: the gain is wrong"
    _passed("test_best_split")


def _follow(tree, row):
    while "value" not in tree:
        tree = tree["left"] if row[tree["feature"]] <= tree["threshold"] else tree["right"]
    return tree["value"]


def test_fit_tree(fit_tree):
    corners = np.array([[0.0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0.0, 2, 4, 6])
    tree = fit_tree(corners, y, price=0.1, max_depth=2)
    assert np.allclose([_follow(tree, row) for row in corners], y), (
        "two levels are enough to get all four corners right"
    )
    shallow = fit_tree(corners, y, price=0.1, max_depth=1)
    assert np.allclose([_follow(shallow, row) for row in corners], [1, 1, 5, 5]), "max_depth=1 allows one question"
    assert fit_tree(corners, y, price=0.1, max_depth=0) == {"value": 3.0}, (
        "max_depth=0 gives a single leaf with the mean"
    )
    # The gain of the first split is 16, so 4 per row; each later split gains 2, so 0.5 per row of the whole tree.
    assert "value" in fit_tree(corners, y, price=4.0), "a gain equal to the price is not enough"
    middle = fit_tree(corners, y, price=0.6)
    assert "value" in middle["left"] and "value" in middle["right"], (
        "divide every gain by the rows at the top of the tree"
    )
    again = fit_tree(corners, y, price=0.45)
    assert "value" not in again["left"], "a second split gains 0.5 per row of the whole tree, more than 0.45"
    _passed("test_fit_tree")
