"""18.2 BIMT, KANs and trees: the notebook's own tests accept other correct solutions and reject plausible wrong ones."""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import torch as t
from torch import nn

MODULE = "chapter18_intrinsic_interpretability.exercises.part2_sparse_modular_kans"
S = importlib.import_module(MODULE + ".solutions")
T = importlib.import_module(MODULE + ".tests")


@pytest.fixture(autouse=True)
def double_precision():
    """The notebook works in double precision."""
    before = t.get_default_dtype()
    t.set_default_dtype(t.float64)
    yield
    t.set_default_dtype(before)


# --- Part 1 -------------------------------------------------------------------------------------
def cost_with(rule):
    def wiring_cost(net, base, price):
        total = 0.0
        for W in net["W"]:
            rows, columns = S.places(W.shape[0]), S.places(W.shape[1])
            total = total + rule(W, (rows[:, None] - columns[None, :]).abs(), base, price)
        return total

    return wiring_cost


def cost_with_biases(net, base, price):
    return S.wiring_cost(net, base, price) + base * sum(b.abs().sum() for b in net["b"])


def cost_by_item(net, base, price):
    return t.tensor(sum(S.wiring_cost({"W": [W]}, base, price).item() for W in net["W"]))


def cost_by_einsum(net, base, price):
    return sum(
        base * W.abs().sum()
        + price * t.einsum("ji,ji->", W.abs(), t.cdist(S.places(len(W))[:, None], S.places(W.shape[1])[:, None], p=1))
        for W in net["W"]
    )


def reorder_with(outgoing=True, bias=True, invert=False, in_place=False):
    def reorder_neurons(net, layer, order):
        W, b = (net["W"], net["b"]) if in_place else (list(net["W"]), list(net["b"]))
        order = order.argsort() if invert else order
        W[layer] = W[layer][order]
        if bias:
            b[layer] = b[layer][order]
        if outgoing:
            W[layer + 1] = W[layer + 1][:, order]
        return {"W": W, "b": b}

    return reorder_neurons


def reorder_by_index_select(net, layer, order):
    new = {key: [v.clone() for v in values] for key, values in net.items()}
    new["W"][layer] = t.index_select(new["W"][layer], 0, order)
    new["b"][layer] = t.index_select(new["b"][layer], 0, order)
    new["W"][layer + 1] = t.index_select(new["W"][layer + 1], 1, order)
    return new


def cut_rows_swapped(net, group, x, y):
    return S.cut_matrix(net, group, x, y).flip(0)


def cut_transposed(net, group, x, y):
    return S.cut_matrix(net, group, x, y).T


def cut_first_layer_only(net, group, x, y):
    none = t.zeros_like(group[1])
    return t.stack([S.relative_error(S.forward(net, x, [g, none]), y) for g in (group[0], ~group[0])])


def cut_against_own_output(net, group, x, y):
    return S.cut_matrix(net, group, x, S.forward(net, x))


def cut_in_a_loop(net, group, x, y):
    table = t.zeros(2, 2)
    for row, flip in enumerate((False, True)):
        out = S.forward(net, x, [g != flip for g in group])
        for column in range(2):
            table[row, column] = ((out[:, column] - y[:, column]) ** 2).mean() / y[:, column].var(correction=0)
    return table


def found_opposite(net, x, y):
    return [~row for row in S.find_group(net, x, y)]


def found_with_growing_cuts(net, x, y):
    cut, group = [t.zeros(12, dtype=t.bool) for _ in range(2)], []
    for layer in (0, 1):
        row = []
        for neuron in range(12):
            cut[layer][neuron] = True
            error = S.relative_error(S.forward(net, x, cut), y)
            row.append(error[0] > error[1])
        group.append(t.stack(row))
    return group


def found_from_outgoing_weights_only(net, x, y):
    return [net["W"][1].abs().sum(0) > net["W"][1].abs().sum(0).median(), net["W"][2][0].abs() > net["W"][2][1].abs()]


def found_by_squared_change(net, x, y):
    """Correct on a network that fits its target: compare the change of each output, in units of its variance."""
    base, group = S.forward(net, x), []
    for layer in (0, 1):
        row = []
        for neuron in range(12):
            cut = [t.zeros(12, dtype=t.bool), t.zeros(12, dtype=t.bool)]
            cut[layer][neuron] = True
            change = ((S.forward(net, x, cut) - base) ** 2).mean(0) / y.var(0)
            row.append(bool(change[0] > change[1]))
        group.append(t.tensor(row))
    return group


def splits_with(group_from="find", draws=20, sizes_from="found", tidied=True, picture_tidied=False):
    """compare_splits written differently, with switches for plausible mistakes."""

    def compare_splits(net, target, x_find, x_test, seed=0):
        y = target(x_test)
        halves = [t.arange(12) < 6, t.arange(12) < 6]
        labels = target(x_find)
        found = S.find_group(net, x_find, labels) if group_from == "find" else S.find_group(net, x_test, y)
        generator, total = t.Generator().manual_seed(seed + 100), 0.0
        for _ in range(draws):
            if sizes_from == "found":
                group = [t.isin(t.arange(12), t.randperm(12, generator=generator)[: int(row.sum())]) for row in found]
            else:
                group = [t.rand(12, generator=generator) < 0.5 for _ in found]
            total += S.spill(S.cut_matrix(net, group, x_test, y))
        neat = S.tidy(net)[0]
        return {
            "random": total / draws,
            "found": S.spill(S.cut_matrix(net, found, x_test, y)),
            "picture": S.spill(S.cut_matrix(neat if picture_tidied else net, halves, x_test, y)),
            "tidied picture": S.spill(S.cut_matrix(neat if tidied else net, halves, x_test, y)),
        }

    return compare_splits


# --- Parts 2 and 3 --------------------------------------------------------------------------------
def basis_by_recursion(x, knots, degree):
    def bump(i, k):
        if k == 0:
            return ((x >= knots[i]) & (x < knots[i + 1])).to(x.dtype)
        fade_in = (x - knots[i]) / (knots[i + k] - knots[i])
        fade_out = (knots[i + k + 1] - x) / (knots[i + k + 1] - knots[i + 1])
        return fade_in * bump(i, k - 1) + fade_out * bump(i + 1, k - 1)

    return t.stack([bump(i, degree) for i in range(len(knots) - degree - 1)], dim=-1)


def basis_with(fades):
    def bspline_basis(x, knots, degree):
        x = x[..., None]
        bumps = ((x >= knots[:-1]) & (x < knots[1:])).to(x.dtype)
        for k in range(1, degree + 1):
            fade_in, fade_out = fades(x, knots, k)
            bumps = fade_in * bumps[..., :-1] + fade_out * bumps[..., 1:]
        return bumps

    return bspline_basis


def one_minus_fade_in(x, knots, k):  # right only for hats
    fade_in = (x - knots[: -(k + 1)]) / (knots[k:-1] - knots[: -(k + 1)])
    return fade_in, 1 - fade_in


def even_knots(x, knots, k):  # assumes a constant distance between knots
    width = knots[1] - knots[0]
    return (x - knots[: -(k + 1)]) / (k * width), (knots[k + 1 :] - x) / (k * width)


def basis_closed_boxes(x, knots, degree):
    if degree:
        return S.bspline_basis(x, knots, degree)
    return ((x[..., None] >= knots[:-1]) & (x[..., None] <= knots[1:])).to(x.dtype)


def layer_with(rule):
    class Layer(S.KANLayer):
        def curves(self, x):
            inside = x.clamp(-self.limit, self.limit - 1e-9)
            return rule(self, x, inside, S.bspline_basis(inside, self.knots, self.degree))

    return Layer


def layer_loop(self, x, inside, bumps):
    rows = [(bumps * self.coef[j]).sum(-1) + self.slope[j] * x for j in range(self.coef.shape[0])]
    return t.stack(rows, dim=-2)


def name_by_error_size(u, v, threshold=0.95):
    for degree, name in ((1, "line"), (2, "parabola")):
        c = np.polyfit(u, v, degree)
        if np.mean((v - np.polyval(c, u)) ** 2) < 1 - threshold:
            return name, c
    return "no name", c


def name_best_fit(u, v, threshold=0.95):  # a parabola always fits at least as well as a line
    c = np.polyfit(u, v, 2)
    good = 1 - np.var(v - np.polyval(c, u)) / np.var(v) > threshold
    return ("parabola" if good else "no name"), c


def name_never_refuses(u, v, threshold=0.95):
    name, c = S.name_curve(u, v, threshold)
    return ("parabola" if name == "no name" else name), c


def name_by_correlation(u, v, threshold=0.95):
    line = np.polyfit(u, v, 1)
    if np.corrcoef(u, v)[0, 1] ** 2 > threshold:
        return "line", line
    parabola = np.polyfit(u, v, 2)
    good = np.corrcoef(np.polyval(parabola, u), v)[0, 1] ** 2 > threshold
    return ("parabola" if good else "no name"), parabola


def share_with(formula):
    def product_share(parts, p, q):
        a, b = t.stack([p[:, 0], q[:, 1]], -1), t.stack([q[:, 0], p[:, 1]], -1)
        true = (p[:, 0] - q[:, 0]) * (p[:, 1] - q[:, 1])
        return formula(parts(p), parts(a), parts(b), parts(q), true)

    return product_share


# --- Part 4 ---------------------------------------------------------------------------------------
def split_first_feature_only(x, y):
    return S.best_split(x[:, :1], y)


def split_mean_gain(x, y):
    feature, threshold, gain = S.best_split(x, y)
    return feature, threshold, gain / len(y)


def split_last_tie(x, y):
    best = (None, None, 0.0)
    for f in range(x.shape[1]):
        values = np.unique(x[:, f])
        for threshold in (values[:-1] + values[1:]) / 2:
            left = x[:, f] <= threshold
            gain = len(y) * np.var(y) - left.sum() * np.var(y[left]) - (~left).sum() * np.var(y[~left])
            if gain >= best[2] - 1e-12 and gain > 1e-12:
                best = (f, threshold, gain)
    return best


def split_by_means(x, y):
    """Correct: the gain is n_left * n_right / n * (difference of the means) squared."""
    options = []
    for f in range(x.shape[1]):
        values = np.unique(x[:, f])
        for threshold in (values[:-1] + values[1:]) / 2:
            left = x[:, f] <= threshold
            n, m = left.sum(), (~left).sum()
            options.append((f, threshold, n * m / (n + m) * (y[left].mean() - y[~left].mean()) ** 2))
    gains = np.array([gain for *_, gain in options])
    if not len(gains) or gains.max() <= 1e-12:
        return None, None, 0.0
    return options[int(np.flatnonzero(gains >= gains.max() - 1e-9)[0])]


def tree_with(stop=lambda gain, n, n_total, price: gain / n_total <= price, pass_total=True, stump=False):
    def fit_tree(x, y, price, max_depth=20, n_total=None):
        n_total = n_total or len(y)
        feature, threshold, gain = S.best_split(x, y)
        if max_depth == 0 or feature is None or stop(gain, len(y), n_total, price):
            return {"value": float(np.mean(y))}
        left = x[:, feature] <= threshold
        deeper = [0 if stump else max_depth - 1, n_total if pass_total else None]
        return {
            "feature": feature,
            "threshold": threshold,
            "left": fit_tree(x[left], y[left], price, *deeper),
            "right": fit_tree(x[~left], y[~left], price, *deeper),
        }

    return fit_tree


ORACLES = {
    "wiring_cost": T.test_wiring_cost,
    "reorder_neurons": lambda fn: T.test_reorder_neurons(fn, S.forward, S.new_net),
    "cut_matrix": lambda fn: T.test_cut_matrix(fn, S.forward),
    "find_group": lambda fn: T.test_find_group(fn, S.forward, S.SIZES),
    "compare_splits": lambda fn: T.test_compare_splits(fn, S.forward, S.tidy),
    "bspline_basis": T.test_bspline_basis,
    "KANLayer": T.test_kan_layer,
    "name_curve": T.test_name_curve,
    "product_share": T.test_product_share,
    "best_split": T.test_best_split,
    "fit_tree": T.test_fit_tree,
}
RIGHT = {
    "wiring_cost": [cost_by_einsum],
    "reorder_neurons": [reorder_by_index_select],
    "cut_matrix": [cut_in_a_loop],
    "find_group": [found_by_squared_change],
    "compare_splits": [splits_with()],
    "bspline_basis": [basis_by_recursion],
    "KANLayer": [layer_with(layer_loop)],
    "name_curve": [name_by_correlation],
    "product_share": [
        share_with(lambda a, b, c, d, true: t.linalg.lstsq(true[:, None], a - b - c + d).solution[0]),
    ],
    "best_split": [split_by_means],
    "fit_tree": [tree_with()],
}
WRONG = {
    "wiring_cost": [
        cost_with(lambda W, d, base, price: (W * (base + price * d)).sum()),
        cost_with(lambda W, d, base, price: (W.abs() * base + price * d).sum()),
        cost_with(lambda W, d, base, price: (W.abs() * (base + price * d**2)).sum()),
        cost_with(lambda W, d, base, price: (W.abs() * (base + price * d)).mean()),
        cost_with_biases,
        cost_by_item,
    ],
    "reorder_neurons": [
        reorder_with(outgoing=False),
        reorder_with(bias=False),
        reorder_with(invert=True),
        reorder_with(in_place=True),
    ],
    "cut_matrix": [cut_rows_swapped, cut_first_layer_only, cut_against_own_output, cut_transposed],
    "find_group": [found_opposite, found_with_growing_cuts, found_from_outgoing_weights_only],
    "compare_splits": [
        splits_with(tidied=False),
        splits_with(picture_tidied=True),
        splits_with(group_from="test"),
        splits_with(draws=1),
        splits_with(sizes_from="coin"),
    ],
    "bspline_basis": [basis_with(one_minus_fade_in), basis_with(even_knots), basis_closed_boxes],
    "KANLayer": [
        layer_with(lambda s, x, inside, b: t.einsum("...ik,oik->...oi", b, s.coef)),
        layer_with(lambda s, x, inside, b: t.einsum("...ik,oik->...oi", b, s.coef) + s.slope * inside[..., None, :]),
        layer_with(
            lambda s, x, inside, b: t.einsum("...ik,oik->...oi", b, s.coef.flip(-1)) + s.slope * x[..., None, :]
        ),
        layer_with(lambda s, x, inside, b: t.einsum("...ik,oik->...io", b, s.coef) + (s.slope * x[..., None, :]).mT),
    ],
    "name_curve": [name_by_error_size, name_best_fit, name_never_refuses],
    "product_share": [
        share_with(lambda a, b, c, d, true: (a - b - c + d).mean(0)),
        share_with(lambda a, b, c, d, true: ((a + b + c + d) * true[:, None]).sum(0) / (true**2).sum()),
        share_with(lambda a, b, c, d, true: ((a - b - c + d) * true[:, None]).sum(0) / true.abs().sum()),
        share_with(lambda a, b, c, d, true: ((a - b - c + d) / true[:, None]).abs().median(0).values),
    ],
    "best_split": [split_first_feature_only, split_mean_gain, split_last_tie],
    "fit_tree": [
        tree_with(stump=True),
        tree_with(pass_total=False),
        tree_with(stop=lambda gain, n, n_total, price: gain <= price),
        tree_with(stop=lambda gain, n, n_total, price: gain / n_total < price),
    ],
}


@pytest.mark.parametrize("name", ORACLES)
def test_reference_solution_passes(name):
    ORACLES[name](getattr(S, name))


@pytest.mark.parametrize("name,variant", [(n, k) for n, fns in RIGHT.items() for k in range(len(fns))])
def test_other_correct_solutions_pass(name, variant):
    ORACLES[name](RIGHT[name][variant])


@pytest.mark.parametrize("name,variant", [(n, k) for n, fns in WRONG.items() for k in range(len(fns))])
def test_plausible_wrong_solutions_fail(name, variant):
    with pytest.raises((AssertionError, RuntimeError)):
        ORACLES[name](WRONG[name][variant])


# --- The lesson's claims that don't depend on training --------------------------------------------
def test_tidy_never_changes_a_prediction_and_never_lengthens_wires():
    x = S.sample(200, 4, seed=0)
    for seed in range(5):
        net = S.new_net(seed)
        tidied, orders = S.tidy(net)
        assert t.allclose(S.forward(net, x), S.forward(tidied, x))
        assert S.wiring_cost(tidied, 0.0, 1.0) <= S.wiring_cost(net, 0.0, 1.0) + 1e-9
        by_hand = S.reorder_neurons(S.reorder_neurons(net, 0, orders[0]), 1, orders[1])
        for a, b in zip(by_hand["W"], tidied["W"]):
            assert t.equal(a, b)


def test_shares_of_the_two_recipes():
    p, q = S.sample(2000, 2, seed=1), S.sample(2000, 2, seed=2)

    def parts(first, second):
        return lambda z: t.stack([first(z[:, 0], z[:, 1]), second(z[:, 0], z[:, 1])], dim=-1)

    one_node = parts(lambda x, y: -((x - y) ** 2) / 2, lambda x, y: (x**2 + y**2) / 2)
    quarter_squares = parts(lambda x, y: (x + y) ** 2 / 4, lambda x, y: -((x - y) ** 2) / 4)
    assert t.allclose(S.product_share(one_node, p, q), t.tensor([1.0, 0.0]))
    assert t.allclose(S.product_share(quarter_squares, p, q), t.tensor([0.5, 0.5]))


def test_one_kan_layer_has_no_share_in_a_product():
    t.manual_seed(0)
    layer = S.KANLayer(2, 1, limit=1.0)
    share = S.product_share(lambda z: layer(z).detach(), S.sample(500, 2, seed=3), S.sample(500, 2, seed=4))
    assert t.allclose(share, t.zeros(1), atol=1e-9)
    assert isinstance(layer, nn.Module)
