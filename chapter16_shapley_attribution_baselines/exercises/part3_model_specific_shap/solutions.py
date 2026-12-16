# %%


MAIN = __name__ == "__main__"

# %%

import itertools
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from IPython import get_ipython
from torch import nn

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

chapter = "chapter16_shapley_attribution_baselines"
root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter16_shapley_attribution_baselines.exercises.part3_model_specific_shap import tests, utils

assets_dir = root_dir / chapter / "exercises" / "part3_model_specific_shap" / "media"
if MAIN:
    t.set_num_threads(4)
    utils.set_plot_style()

# %%

def coalition_masks(d: int) -> np.ndarray:
    """All 2**d coalitions of d features as a (2**d, d) boolean array; row s has feature j present iff bit j of s is set."""
    return np.array([[bool(s & (1 << j)) for j in range(d)] for s in range(2**d)])


def tree_predict(tree: dict, x: np.ndarray) -> np.ndarray:
    """Predict N rows with one tree. Rows are rounded to float32 first, as scikit-learn does."""
    x = np.asarray(x, dtype=np.float32).astype(np.float64)
    nodes = np.zeros(len(x), dtype=int)
    while True:
        active = np.flatnonzero(tree["left"][nodes] != -1)
        if not len(active):
            return tree["value"][nodes].copy()
        current = nodes[active]
        goes_left = x[active, tree["feature"][current]] <= tree["threshold"][current]
        nodes[active] = np.where(goes_left, tree["left"][current], tree["right"][current])


def ensemble_predict(ensemble: dict, x: np.ndarray) -> np.ndarray:
    """offset + sum of weight * tree prediction, for a tree, forest or boosted ensemble stored as {"trees", "weights", "offset"}."""
    return ensemble["offset"] + sum(w * tree_predict(tree, x) for tree, w in zip(ensemble["trees"], ensemble["weights"], strict=True))

# %%

def tree_path_game(tree: dict, x: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """(N, K) path-dependent coalition values: present features follow the row, absent ones average by training cover."""
    x = np.asarray(x, dtype=np.float32).astype(np.float64)
    masks = np.asarray(masks, dtype=bool)

    def visit(node: int) -> np.ndarray:
        left, right = tree["left"][node], tree["right"][node]
        if left == -1:
            return np.full((len(x), len(masks)), tree["value"][node])
        feature = tree["feature"][node]
        left_value, right_value = visit(left), visit(right)
        weight = tree["cover"][left] / tree["cover"][node]
        absent = weight * left_value + (1 - weight) * right_value
        present = np.where((x[:, feature] <= tree["threshold"][node])[:, None], left_value, right_value)
        return np.where(masks[None, :, feature], present, absent)

    return visit(0)


if MAIN:
    tests.test_tree_path_game(tree_path_game)

# %%

if MAIN:
    toy_x = np.array([[1.0, 1.0]])
    toy_masks = coalition_masks(2)
    toy_trees = {"x0 first": tests.correlated_tree((0, 1)), "x1 first": tests.correlated_tree((1, 0))}
    toy_games = {name: tree_path_game(tree, toy_x, toy_masks)[0] for name, tree in toy_trees.items()}
    print("coalitions in order {}, {x0}, {x1}, {x0, x1}")
    for name, game in toy_games.items():
        print(f"{name}: v = {np.round(game, 2).tolist()}")

# %%

def exact_shapley(values: np.ndarray) -> np.ndarray:
    """Shapley values from a (..., 2**D) table of coalition values (bit j of the index = feature j present)."""
    values = np.asarray(values, dtype=np.float64)
    d = int(math.log2(values.shape[-1]))
    if d < 1 or values.shape[-1] != 2**d:
        raise ValueError("The last axis must hold every coalition of D >= 1 features.")
    phi = np.zeros((*values.shape[:-1], d))
    for feature in range(d):
        absent = [s for s in range(2**d) if not s & (1 << feature)]
        present = [s | (1 << feature) for s in absent]
        weights = np.array([1 / (d * math.comb(d - 1, s.bit_count())) for s in absent])
        phi[..., feature] = ((values[..., present] - values[..., absent]) * weights).sum(-1)
    return phi


if MAIN:
    tests.test_exact_shapley(exact_shapley)

# %%

if MAIN:
    for name, game in toy_games.items():
        print(f"{name}: Shapley = {np.round(exact_shapley(game), 2).tolist()}, base {game[0]:.1f} + credits = {game[0] + exact_shapley(game).sum():.1f}")

# %%

def extend_path(weights: np.ndarray, zero: np.ndarray, one: np.ndarray) -> np.ndarray:
    """Add one feature to batched path weights: (N, k+1) -> (N, k+2). Do not change `weights`."""
    weights = np.asarray(weights, dtype=np.float64)
    k = weights.shape[1] - 1
    extended = np.zeros((len(weights), k + 2))
    for size in range(k + 1):
        extended[:, size] += zero * weights[:, size] * (k + 1 - size) / (k + 2)
        extended[:, size + 1] += one * weights[:, size] * (size + 1) / (k + 2)
    return extended


if MAIN:
    tests.test_extend_path(extend_path)

# %%

def unwind_path(weights: np.ndarray, zero: np.ndarray, one: np.ndarray) -> np.ndarray:
    """Remove one feature from batched path weights: (N, n+1) -> (N, n). Raise ValueError for a dead path."""
    weights = np.asarray(weights, dtype=np.float64)
    zero, one = np.broadcast_arrays(np.asarray(zero), np.asarray(one))
    if np.any((zero == 0) & (one == 0)):
        raise ValueError("A dead path has no reversible extension; prune it first.")
    n = weights.shape[1] - 1
    if n < 1:
        raise ValueError("Cannot remove a feature from the empty path.")
    result = np.zeros((len(weights), n))
    next_one = weights[:, n].copy()
    nonzero = one != 0
    safe_one = np.where(nonzero, one, 1.0)
    safe_zero = np.where(nonzero, 1.0, zero)
    for size in range(n - 1, -1, -1):
        from_one = next_one * (n + 1) / ((size + 1) * safe_one)
        from_zero = weights[:, size] * (n + 1) / ((n - size) * safe_zero)
        result[:, size] = np.where(nonzero, from_one, from_zero)
        next_one = weights[:, size] - result[:, size] * zero * (n - size) / (n + 1)
    return result


if MAIN:
    tests.test_unwind_path(unwind_path)

# %%

def tree_shap(tree: dict, x: np.ndarray, donor: np.ndarray | None = None) -> np.ndarray:
    """Shapley values of one tree: path-dependent, or (with one donor row per query) interventional."""
    x = np.asarray(x, dtype=np.float32).astype(np.float64)
    if donor is not None:
        donor = np.asarray(donor, dtype=np.float32).astype(np.float64)
        if donor.shape != x.shape:
            raise ValueError("Each query needs exactly one paired donor row.")
    phi = np.zeros(x.shape, dtype=np.float64)

    def visit(node, rows, features, zeros, ones, weights):
        left, right = tree["left"][node], tree["right"][node]
        if left == -1:
            for index, feature in enumerate(features):
                other_weights = unwind_path(weights, zeros[index], ones[index])
                phi[rows, feature] += other_weights.sum(1) * (ones[index] - zeros[index]) * tree["value"][node]
            return

        feature = tree["feature"][node]
        features, zeros, ones = list(features), list(zeros), list(ones)
        incoming_zero = incoming_one = np.ones(len(rows))
        if feature in features:
            index = features.index(feature)
            incoming_zero, incoming_one = zeros.pop(index), ones.pop(index)
            weights = unwind_path(weights, incoming_zero, incoming_one)
            features.pop(index)

        query_left = x[rows, feature] <= tree["threshold"][node]
        if donor is not None:
            donor_left = donor[rows, feature] <= tree["threshold"][node]
        for child, is_left in ((left, True), (right, False)):
            present = (query_left == is_left).astype(float)
            absent = (
                (donor_left == is_left).astype(float)
                if donor is not None
                else np.full(len(rows), tree["cover"][child] / tree["cover"][node])
            )
            zero, one = incoming_zero * absent, incoming_one * present
            keep = (zero != 0) | (one != 0)
            if not keep.any():
                continue
            visit(
                child,
                rows[keep],
                features + [feature],
                [z[keep] for z in zeros] + [zero[keep]],
                [o[keep] for o in ones] + [one[keep]],
                extend_path(weights[keep], zero[keep], one[keep]),
            )

    visit(0, np.arange(len(x)), [], [], [], np.ones((len(x), 1)))
    return phi


if MAIN:
    tests.test_tree_shap(tree_shap)

# %%

def ensemble_shap(ensemble: dict, x: np.ndarray, background: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(base, phi) for an ensemble: base (N,) and credits (N, D), so base + phi.sum(1) is the prediction.

    Without a background this is path-dependent TreeSHAP. With one, every query is paired with every background row
    and the credits are averaged over the background (interventional TreeSHAP)."""
    x = np.asarray(x)
    phi = np.zeros(x.shape)
    base = np.full(len(x), float(ensemble["offset"]))
    for tree, weight in zip(ensemble["trees"], ensemble["weights"], strict=True):
        if background is None:
            contribution = tree_shap(tree, x)
            empty = tree_path_game(tree, x[:1], np.zeros((1, x.shape[1]), dtype=bool))[0, 0]
        else:
            queries, donors = np.repeat(x, len(background), axis=0), np.tile(background, (len(x), 1))
            contribution = tree_shap(tree, queries, donors).reshape(len(x), len(background), x.shape[1]).mean(1)
            empty = tree_predict(tree, background).mean()
        phi += weight * contribution
        base += weight * empty
    return base, phi

# %%

def interventional_game(predict: Callable, x: np.ndarray, background: np.ndarray, masks: np.ndarray, chunk: int = 8) -> np.ndarray:
    """(N, K) coalition values: average prediction over background rows of the hybrid (x in the coalition, background outside)."""
    result = np.empty((len(x), len(masks)))
    for start in range(0, len(x), chunk):
        query = x[start : start + chunk]
        hybrids = np.where(masks[None, :, None, :], query[:, None, None, :], background[None, None, :, :])
        predictions = predict(hybrids.reshape(-1, x.shape[1]))
        result[start : start + len(query)] = predictions.reshape(len(query), len(masks), len(background)).mean(2)
    return result


if MAIN:
    tests.test_interventional_game(interventional_game)

# %%

if MAIN:
    data = utils.load_concrete()
    train = data["train"]
    x_held = np.concatenate([data["explain"]["x"], data["audit"]["x"]])
    y_held = np.concatenate([data["explain"]["y"], data["audit"]["y"]])
    background = utils.background_rows(train, size=64, seed=0)
    masks = coalition_masks(8)
    
    started = time.perf_counter()
    tree_models = utils.fit_tree_models(train)
    shuffled_tree_models = utils.fit_tree_models(train, shuffled=True)
    ensembles = {name: utils.ensemble_to_dict(model) for name, model in tree_models.items()}
    shuffled_ensembles = {name: utils.ensemble_to_dict(model) for name, model in shuffled_tree_models.items()}
    for name, model in tree_models.items():
        rmse = np.sqrt(np.mean((model.predict(x_held) - y_held) ** 2))
        print(f"{name}: held-out RMSE {rmse:.1f} MPa; same predictions as our arrays: {np.allclose(ensemble_predict(ensembles[name], x_held), model.predict(x_held))}")
    print(f"{len(x_held)} held-out mixes, {len(background)} background rows, {len(masks)} coalitions; fitting took {time.perf_counter() - started:.1f} s")

# %%

if MAIN:
    def game_and_credits(predict, rows=None, bg=None):
        """The exact interventional game (N, 256) and its Shapley values (N, 8) for a model's predict function."""
        game = interventional_game(predict, x_held if rows is None else rows, background if bg is None else bg, masks)
        return game, exact_shapley(game)
    
    
    started = time.perf_counter()
    forest_game, forest_exact = game_and_credits(tree_models["forest"].predict)
    tree_game, tree_exact = game_and_credits(tree_models["tree"].predict)
    shuffled_game, shuffled_exact = game_and_credits(shuffled_tree_models["forest"].predict)
    print(f"exact reference for three tree models: {time.perf_counter() - started:.1f} s")
    
    forest_base, forest_path = ensemble_shap(ensembles["forest"], x_held)
    forest_base_int, forest_interventional = ensemble_shap(ensembles["forest"], x_held, background)
    shuffled_base, shuffled_path = ensemble_shap(shuffled_ensembles["forest"], x_held)
    shuffled_prediction = shuffled_tree_models["forest"].predict(x_held)
    forest_prediction = tree_models["forest"].predict(x_held)
    print(f"path-dependent TreeSHAP:  completeness residual {np.abs(forest_base + forest_path.sum(1) - forest_prediction).max():.1e}, "
          f"mean |error| {np.abs(forest_path - forest_exact).mean():.2f} MPa, max {np.abs(forest_path - forest_exact).max():.2f} MPa")
    print(f"interventional TreeSHAP:  completeness residual {np.abs(forest_base_int + forest_interventional.sum(1) - forest_prediction).max():.1e}, "
          f"max |error| {np.abs(forest_interventional - forest_exact).max():.1e} MPa")
    print(f"typical size of a credit: mean |exact| = {np.abs(forest_exact).mean():.2f} MPa")

# %%

def saabas(tree: dict, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(base, phi): credit each step down the path, expected[child] - expected[node], to that node's split feature."""
    x = np.asarray(x, dtype=np.float32).astype(np.float64)
    expected = np.zeros(len(tree["value"]))

    def expectation(node: int) -> float:
        left, right = tree["left"][node], tree["right"][node]
        if left == -1:
            expected[node] = tree["value"][node]
        else:
            expected[node] = (tree["cover"][left] * expectation(left) + tree["cover"][right] * expectation(right)) / tree["cover"][node]
        return expected[node]

    expectation(0)
    phi = np.zeros(x.shape)
    for row, query in enumerate(x):
        node = 0
        while tree["left"][node] != -1:
            feature = tree["feature"][node]
            child = tree["left"][node] if query[feature] <= tree["threshold"][node] else tree["right"][node]
            phi[row, feature] += expected[child] - expected[node]
            node = child
    return np.full(len(x), expected[0]), phi


if MAIN:
    tests.test_saabas(saabas)

# %%

def ensemble_saabas(ensemble: dict, x: np.ndarray) -> np.ndarray:
    """Saabas credits (N, D) of an ensemble: the weighted sum of its trees' Saabas credits."""
    return sum(w * saabas(tree, x)[1] for tree, w in zip(ensemble["trees"], ensemble["weights"], strict=True))

# %%

if MAIN:
    forest_saabas = ensemble_saabas(ensembles["forest"], x_held)
    utils.plot_tree_comparison(forest_exact, forest_path, forest_saabas, shuffled_exact, shuffled_path, path=assets_dir / "tree_methods_vs_exact.png")
    plt.show()
    print(f"Saabas on the forest: completeness residual {np.abs(forest_base + forest_saabas.sum(1) - forest_prediction).max():.1e}, "
          f"mean |error| {np.abs(forest_saabas - forest_exact).mean():.2f} MPa, max {np.abs(forest_saabas - forest_exact).max():.2f} MPa")
    print(f"shuffled-target forest: mean |exact credit| {np.abs(shuffled_exact).mean():.2f} MPa, path-dependent mean |error| {np.abs(shuffled_path - shuffled_exact).mean():.2f} MPa")

# %%

if MAIN:
    import shap
    
    explainer_path = shap.TreeExplainer(tree_models["forest"], feature_perturbation="tree_path_dependent")
    library_path = explainer_path.shap_values(x_held, check_additivity=False)
    explainer_int = shap.TreeExplainer(tree_models["forest"], data=background, feature_perturbation="interventional")
    library_int = explainer_int.shap_values(x_held, check_additivity=False)
    print(f"TreeExplainer, path-dependent vs your TreeSHAP:   max difference {np.abs(library_path - forest_path).max():.1e} MPa")
    print(f"TreeExplainer, interventional vs exact reference: max difference {np.abs(library_int - forest_exact).max():.2f} MPa")
    print(f"your interventional TreeSHAP vs exact reference:  max difference {np.abs(forest_interventional - forest_exact).max():.1e} MPa")

# %%

def relu_slopes(model: nn.Sequential, x: t.Tensor, ref: t.Tensor) -> list[t.Tensor]:
    """Run x and ref through an nn.Sequential of Linear and ReLU layers and return, for each ReLU in order, its (N, units) secant slope."""
    a, b = x, ref
    slopes = []
    for layer in model:
        if isinstance(layer, nn.Linear):
            a, b = layer(a), layer(b)
        else:
            out_a, out_b = t.relu(a), t.relu(b)
            delta = a - b
            safe = delta.abs() > 1e-9
            secant = (out_a - out_b) / t.where(safe, delta, t.ones_like(delta))
            slopes.append(t.where(safe, secant, (a > 0).to(a.dtype)))
            a, b = out_a, out_b
    return slopes

# %%

def rescale_multipliers(model: nn.Sequential, slopes: list[t.Tensor]) -> t.Tensor:
    """(N, D) Rescale multipliers of a single-output Linear/ReLU network, given the secant slopes of its ReLUs."""
    slopes = list(slopes)
    multiplier = t.ones(len(slopes[0]) if slopes else 1, 1, dtype=t.float64)
    for layer in reversed(list(model)):
        if isinstance(layer, nn.Linear):
            multiplier = multiplier @ layer.weight
        else:
            multiplier = multiplier * slopes.pop()
    return multiplier


if MAIN:
    tests.test_rescale_multipliers(rescale_multipliers, relu_slopes)

# %%

def background_deepshap(model: nn.Sequential, x: t.Tensor, background: t.Tensor) -> t.Tensor:
    """(N, D) DeepSHAP credits: Rescale averaged over the background rows."""
    total = t.zeros_like(x)
    for row in background:
        ref = row.expand_as(x)
        total += (x - ref) * rescale_multipliers(model, relu_slopes(model, x, ref))
    return total / len(background)


if MAIN:
    tests.test_background_deepshap(background_deepshap)

# %%

def deep_exact_shapley(model: nn.Sequential, x: t.Tensor, background: t.Tensor) -> t.Tensor:
    """(N, D) exact interventional Shapley values of a network, from all 2**D coalitions."""
    predict = lambda rows: model(t.as_tensor(rows)).squeeze(-1).detach().numpy()
    game = interventional_game(predict, x.numpy(), background.numpy(), coalition_masks(x.shape[1]))
    return t.tensor(exact_shapley(game))


if MAIN:
    tests.test_deep_exact_shapley(deep_exact_shapley)

# %%

if MAIN:
    toy_net = tests._tiny_relu()
    toy_point, toy_ref = t.tensor([[1.0, 1.0]], dtype=t.float64), t.zeros(1, 2, dtype=t.float64)
    print("Rescale (one reference):", background_deepshap(toy_net, toy_point, toy_ref).squeeze().tolist())
    print("exact Shapley:          ", deep_exact_shapley(toy_net, toy_point, toy_ref).squeeze().tolist())

# %%

if MAIN:
    started = time.perf_counter()
    mlps = [utils.fit_mlp(train, seed=seed) for seed in range(3)]
    shuffled_mlp = utils.fit_mlp(train, seed=0, shuffled=True)
    ridge = utils.fit_ridge(train)
    x_t, background_t = t.tensor(x_held), t.tensor(background)
    
    
    def net_predict(net: nn.Sequential) -> Callable:
        """The network as a numpy function of rows, for interventional_game."""
        return lambda rows: net(t.as_tensor(rows)).squeeze(-1).numpy()
    
    
    nets = {"MLP seed 0": mlps[0], "MLP seed 1": mlps[1], "MLP seed 2": mlps[2], "MLP, shuffled strengths": shuffled_mlp, "ridge": ridge}
    net_games, net_exact = {}, {}
    for name, net in nets.items():
        net_games[name], net_exact[name] = game_and_credits(net_predict(net))
        rmse = np.sqrt(np.mean((net_predict(net)(x_held) - y_held) ** 2))
        print(f"{name}: held-out RMSE {rmse:.1f} MPa")
    print(f"fitting five models and their exact references: {time.perf_counter() - started:.1f} s")

# %%

if MAIN:
    deep0 = background_deepshap(mlps[0], x_t, background_t).numpy()
    base0 = net_games["MLP seed 0"][:, 0]
    prediction0 = net_predict(mlps[0])(x_held)
    error0 = np.abs(deep0 - net_exact["MLP seed 0"])
    print(f"DeepSHAP, MLP seed 0: completeness residual {np.abs(base0 + deep0.sum(1) - prediction0).max():.1e}")
    print(f"mean |error| {error0.mean():.2f} MPa, max {error0.max():.2f} MPa; typical credit mean |exact| = {np.abs(net_exact['MLP seed 0']).mean():.2f} MPa")

# %%

if MAIN:
    def deepshap_gap(net: nn.Sequential, rows: np.ndarray) -> float:
        """Mean |DeepSHAP - exact| over the 272 mixes and 8 features, for a background of `rows`."""
        exact = exact_shapley(interventional_game(net_predict(net), x_held, rows, masks))
        return float(np.abs(background_deepshap(net, x_t, t.tensor(rows)).numpy() - exact).mean())
    
    
    sweep_names = ["MLP seed 0", "MLP seed 1", "MLP seed 2", "MLP, shuffled strengths"]
    one_row = [np.mean([deepshap_gap(nets[name], background[i : i + 1]) for i in range(5)]) for name in sweep_names]
    full = [deepshap_gap(nets[name], background) for name in sweep_names]
    for name, small, big in zip(sweep_names, one_row, full, strict=True):
        print(f"{name}: one reference {small:.2f} MPa, 64 references {big:.2f} MPa")
    utils.plot_background_sweep(sweep_names, one_row, full, path=assets_dir / "deepshap_background_sweep.png")
    plt.show()

# %%

if MAIN:
    explainer = shap.DeepExplainer(mlps[0], background_t)
    library_deep = np.asarray(explainer.shap_values(x_t, check_additivity=False)).reshape(deep0.shape)
    print(f"shap.DeepExplainer vs your DeepSHAP: max difference {np.abs(library_deep - deep0).max():.1e} MPa")

# %%

def interpolate_paths(x: t.Tensor, baseline: t.Tensor, alpha: t.Tensor, noise: t.Tensor | None = None) -> t.Tensor:
    """Points baseline + alpha * (x - baseline) (+ noise). `alpha` has the shape of `x` without its last axis."""
    points = baseline + alpha[..., None] * (x - baseline)
    return points if noise is None else points + noise


if MAIN:
    tests.test_interpolate_paths(interpolate_paths)

# %%

def expected_gradient_samples(model: nn.Module, x: t.Tensor, baselines: t.Tensor, alphas: t.Tensor, noise: t.Tensor | None = None) -> t.Tensor:
    """(N, K, D) contributions (x - baseline) * gradient of the model at the path point, one per draw."""
    n, k, d = baselines.shape
    points = interpolate_paths(x[:, None, :], baselines, alphas, noise).reshape(n * k, d).requires_grad_(True)
    with t.enable_grad():
        (gradient,) = t.autograd.grad(model(points).sum(), points)
    return (x[:, None, :] - baselines) * gradient.reshape(n, k, d)


if MAIN:
    tests.test_expected_gradient_samples(expected_gradient_samples)

# %%

def expected_gradients(model: nn.Module, x: t.Tensor, background: t.Tensor, num_samples: int, seed: int = 0, noise_std: float = 0.0) -> t.Tensor:
    """(N, D) expected-gradients credits from `num_samples` random (baseline, alpha) draws per query."""
    generator = t.Generator().manual_seed(seed)
    n, d = x.shape
    index = t.randint(len(background), (n, num_samples), generator=generator)
    alphas = t.rand(n, num_samples, generator=generator, dtype=t.float64)
    noise = noise_std * t.randn(n, num_samples, d, generator=generator, dtype=t.float64) if noise_std else None
    return expected_gradient_samples(model, x, background[index], alphas, noise).mean(1)


if MAIN:
    tests.test_expected_gradients(expected_gradients)

# %%

def eg_quadrature(model: nn.Module, x: t.Tensor, background: t.Tensor, num_nodes: int) -> t.Tensor:
    """Expected gradients with no sampling: every background row, `num_nodes` Gauss-Legendre points on every path."""
    nodes, weights = np.polynomial.legendre.leggauss(num_nodes)
    alphas, weights = t.tensor((nodes + 1) / 2), t.tensor(weights / 2)
    total = t.zeros_like(x)
    for row in background:
        samples = expected_gradient_samples(model, x, row.expand(len(x), num_nodes, -1), alphas.expand(len(x), num_nodes))
        total += (samples * weights[None, :, None]).sum(1)
    return total / len(background)

# %%

if MAIN:
    ks = [4, 16, 64, 256]
    exact0 = net_exact["MLP seed 0"]
    
    
    def eg_median_error(net: nn.Sequential, exact: np.ndarray, k: int, seed: int) -> float:
        """Median over mixes of the mean absolute credit error of Expected Gradients with k samples."""
        credits = expected_gradients(net, x_t, background_t, k, seed=seed).numpy()
        return float(np.median(np.abs(credits - exact).mean(1)))
    
    
    def eg_median_residual(net: nn.Sequential, base: np.ndarray, k: int, seed: int) -> float:
        """Median over mixes of |base + sum of credits - prediction|: how far k samples are from complete."""
        credits = expected_gradients(net, x_t, background_t, k, seed=seed).numpy()
        return float(np.median(np.abs(base + credits.sum(1) - net_predict(net)(x_held))))
    
    
    started = time.perf_counter()
    mlp_errors = [[eg_median_error(mlps[0], exact0, k, seed) for seed in range(5)] for k in ks]
    ridge_errors = [[eg_median_error(ridge, net_exact["ridge"], k, seed) for seed in range(5)] for k in ks]
    for k, mlp_row, ridge_row in zip(ks, mlp_errors, ridge_errors, strict=True):
        residual = np.median([eg_median_residual(mlps[0], net_games["MLP seed 0"][:, 0], k, seed) for seed in range(5)])
        print(f"K = {k:>3}: MLP median error {np.median(mlp_row):.2f} MPa (seeds {min(mlp_row):.2f} to {max(mlp_row):.2f}), ridge {np.median(ridge_row):.2f} MPa; MLP median completeness residual {residual:.2f} MPa")
    print(f"{time.perf_counter() - started:.1f} s")
    utils.plot_eg_sweep(ks, mlp_errors, ridge_errors, path=assets_dir / "expected_gradients_sweep.png")
    plt.show()

# %%

if MAIN:
    import copy
    
    net32 = copy.deepcopy(mlps[0]).float()
    library_grad = np.asarray(shap.GradientExplainer(net32, background_t.float()).shap_values(x_t.float(), nsamples=200)).reshape(deep0.shape)
    ours_200 = expected_gradients(mlps[0], x_t, background_t, 200, seed=0).numpy()
    print(f"200 samples, error against exact: shap.GradientExplainer {np.abs(library_grad - exact0).mean():.2f} MPa, yours {np.abs(ours_200 - exact0).mean():.2f} MPa")

# %%

def ranked_replacement_curves(game: np.ndarray, attributions: np.ndarray) -> np.ndarray:
    """(D+1,) curve: mean over rows of |v(top-k features by |attribution|) - v(empty)|, k = 0 .. D."""
    n, d = attributions.shape
    order = np.argsort(-np.abs(attributions), axis=1, kind="stable")
    rows = np.arange(n)
    mask = np.zeros(n, dtype=int)
    curve = np.zeros(d + 1)
    for k in range(d):
        mask = mask | (1 << order[:, k])
        curve[k + 1] = np.abs(game[rows, mask] - game[:, 0]).mean()
    return curve


if MAIN:
    tests.test_ranked_replacement_curves(ranked_replacement_curves)

# %%

if MAIN:
    started = time.perf_counter()
    game0, exact0 = net_games["MLP seed 0"], net_exact["MLP seed 0"]
    deep = {name: background_deepshap(net, x_t, background_t).numpy() for name, net in nets.items()}
    grad = {name: expected_gradients(nets[name], x_t, background_t, 64, seed=0).numpy() for name in ["MLP seed 0", "MLP, shuffled strengths"]}
    grad["ridge"] = eg_quadrature(ridge, x_t, background_t, 8).numpy()
    
    
    def completeness(base: np.ndarray, credits: np.ndarray, prediction: np.ndarray) -> float:
        """Largest gap between base + sum of credits and the prediction."""
        return float(np.abs(base + credits.sum(1) - prediction).max())
    
    
    predictions = {name: net_predict(net)(x_held) for name, net in nets.items()}
    table = [
        ("TreeSHAP, path-dependent (forest)", completeness(forest_base, forest_path, forest_prediction), forest_path, forest_exact),
        ("Saabas (forest; control)", completeness(forest_base, forest_saabas, forest_prediction), forest_saabas, forest_exact),
        ("DeepSHAP (MLP seed 0)", completeness(game0[:, 0], deep["MLP seed 0"], predictions["MLP seed 0"]), deep["MLP seed 0"], exact0),
        ("Expected Gradients, 64 samples (MLP seed 0)", completeness(game0[:, 0], grad["MLP seed 0"], predictions["MLP seed 0"]), grad["MLP seed 0"], exact0),
        ("TreeSHAP (forest, shuffled strengths; control)", completeness(shuffled_base, shuffled_path, shuffled_prediction), shuffled_path, shuffled_exact),
        ("DeepSHAP (MLP, shuffled strengths; control)", completeness(net_games["MLP, shuffled strengths"][:, 0], deep["MLP, shuffled strengths"], predictions["MLP, shuffled strengths"]), deep["MLP, shuffled strengths"], net_exact["MLP, shuffled strengths"]),
        ("Expected Gradients, 64 (MLP, shuffled; control)", completeness(net_games["MLP, shuffled strengths"][:, 0], grad["MLP, shuffled strengths"], predictions["MLP, shuffled strengths"]), grad["MLP, shuffled strengths"], net_exact["MLP, shuffled strengths"]),
        ("DeepSHAP (ridge; control)", completeness(net_games["ridge"][:, 0], deep["ridge"], predictions["ridge"]), deep["ridge"], net_exact["ridge"]),
        ("Expected Gradients, quadrature (ridge; control)", completeness(net_games["ridge"][:, 0], grad["ridge"], predictions["ridge"]), grad["ridge"], net_exact["ridge"]),
    ]
    print(f"{'method':<50}{'completeness':>14}{'max |error|':>13}{'mean |error|':>14}{'mean |exact|':>14}")
    for name, residual, credits, exact in table:
        print(f"{name:<50}{residual:>11.1e} MPa{np.abs(credits - exact).max():>9.2f} MPa{np.abs(credits - exact).mean():>10.2f} MPa{np.abs(exact).mean():>10.2f} MPa")

# %%

if MAIN:
    def panel_note(credits: np.ndarray, exact: np.ndarray, residual: float) -> str:
        return f"max |error| {np.abs(credits - exact).max():.1f} MPa\nmean |error| {np.abs(credits - exact).mean():.2f} MPa\ncompleteness {residual:.0e} MPa"
    
    
    tree_panel = (
        [
            ("forest, path-dependent TreeSHAP", forest_exact, forest_path, utils.TREE, 0.5),
            ("Saabas (control)", forest_exact, forest_saabas, utils.GRAD, 0.35),
            ("forest fitted to shuffled strengths (control)", shuffled_exact, shuffled_path, utils.CONTROL, 0.6),
        ],
        panel_note(forest_path, forest_exact, table[0][1]),
    )
    deep_panel = (
        [
            ("MLP seed 0", exact0, deep["MLP seed 0"], utils.DEEP, 0.5),
            ("MLP fitted to shuffled strengths (control)", net_exact["MLP, shuffled strengths"], deep["MLP, shuffled strengths"], utils.CONTROL, 0.6),
            ("ridge (control)", net_exact["ridge"], deep["ridge"], "#222222", 0.8),
        ],
        panel_note(deep["MLP seed 0"], exact0, table[2][1]),
    )
    grad_panel = (
        [
            ("MLP seed 0, 64 samples", exact0, grad["MLP seed 0"], utils.GRAD, 0.5),
            ("MLP fitted to shuffled strengths (control)", net_exact["MLP, shuffled strengths"], grad["MLP, shuffled strengths"], utils.CONTROL, 0.6),
            ("ridge, quadrature (control)", net_exact["ridge"], grad["ridge"], "#222222", 0.8),
        ],
        panel_note(grad["MLP seed 0"], exact0, table[3][1]),
    )
    
    # one mix, explained by every method: the mix whose largest DeepSHAP error is the median over mixes
    worst_per_mix = np.abs(deep["MLP seed 0"] - exact0).max(1)
    mix = int(np.argsort(worst_per_mix)[len(worst_per_mix) // 2])
    forest_row = (
        f"mix {mix}, forest: base {forest_base[mix]:.1f} MPa, prediction {forest_prediction[mix]:.1f} MPa",
        [("exact", forest_exact[mix], utils.EXACT), ("TreeSHAP", forest_path[mix], utils.TREE), ("Saabas", forest_saabas[mix], utils.GRAD)],
    )
    mlp_row = (
        f"mix {mix}, MLP seed 0: base {game0[mix, 0]:.1f} MPa, prediction {predictions['MLP seed 0'][mix]:.1f} MPa",
        [("exact", exact0[mix], utils.EXACT), ("DeepSHAP", deep["MLP seed 0"][mix], utils.DEEP), ("Expected Gradients", grad["MLP seed 0"][mix], utils.GRAD)],
    )
    rng = np.random.default_rng(0)
    random_curves = np.array([ranked_replacement_curves(game0, rng.normal(size=exact0.shape)) for _ in range(100)])
    curves = [
        ("exact Shapley order", ranked_replacement_curves(game0, exact0), utils.EXACT),
        ("DeepSHAP order", ranked_replacement_curves(game0, deep["MLP seed 0"]), utils.DEEP),
        ("Expected Gradients order", ranked_replacement_curves(game0, grad["MLP seed 0"]), utils.GRAD),
    ]
    utils.plot_signature(tree_panel, deep_panel, grad_panel, forest_row, mlp_row, (curves, random_curves), path=assets_dir / "complete_but_different.png")
    plt.show()
    print(f"mix {mix}: " + ", ".join(f"{name} {value:g}" for name, value in zip(utils.FEATURES, x_held[mix], strict=True)))
    print(f"{'':<14}{'exact':>8}{'DeepSHAP':>10}{'EG, K=64':>10}")
    for name, a, b, c in zip(utils.FEATURES, exact0[mix], deep["MLP seed 0"][mix], grad["MLP seed 0"][mix], strict=True):
        print(f"{name:<14}{a:>8.2f}{b:>10.2f}{c:>10.2f}")
    for name, curve, _ in curves:
        print(f"{name}: first two features move the prediction by {curve[2]:.2f} MPa, all eight by {curve[-1]:.2f} MPa")
    print(f"random orders: first two move it by {random_curves[:, 2].mean():.2f} MPa (10-90%: {np.percentile(random_curves[:, 2], 10):.2f} to {np.percentile(random_curves[:, 2], 90):.2f})")
    print(f"{time.perf_counter() - started:.1f} s")

# %%

if MAIN:
    PLAY_MIX = mix
    PLAY_BACKGROUND_SIZE = 16
    PLAY_SEED = 1
    
    play_background = utils.background_rows(train, PLAY_BACKGROUND_SIZE, PLAY_SEED)
    play_game = interventional_game(net_predict(mlps[0]), x_held[PLAY_MIX : PLAY_MIX + 1], play_background, masks)
    play_exact = exact_shapley(play_game)[0]
    play_x, play_bg = x_t[PLAY_MIX : PLAY_MIX + 1], t.tensor(play_background)
    play_deep = background_deepshap(mlps[0], play_x, play_bg).numpy()[0]
    play_grad = expected_gradients(mlps[0], play_x, play_bg, 64, seed=0).numpy()[0]
    print(f"mix {PLAY_MIX}, background of {PLAY_BACKGROUND_SIZE} rows (seed {PLAY_SEED}); credits in MPa")
    print(f"{'':<14}{'exact':>8}{'DeepSHAP':>10}{'EG, K=64':>10}")
    for name, a, b, c in zip(utils.FEATURES, play_exact, play_deep, play_grad, strict=True):
        print(f"{name:<14}{a:>8.2f}{b:>10.2f}{c:>10.2f}")
    print(f"largest error: DeepSHAP {np.abs(play_deep - play_exact).max():.2f} MPa, Expected Gradients {np.abs(play_grad - play_exact).max():.2f} MPa")

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "yes" or "no"
    "Q2": "",  # "a" to "e"
    "Q3": "",
    "Q4": "",  # e.g. "C < B = A", from lowest to highest
    "Q5": "",
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}

# %%

quiz = Quiz({
    "Q1": Word("yes", points=2, choices=("yes", "no")),
    "Q2": Interval("c", points=3),
    "Q3": Interval("e", points=3),
    "Q4": Ranking("C = B < A"),
    "Q5": Interval("a", points=3),
})
quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    started = time.perf_counter()
    # Q1: ridge, 4-row background
    four = background[:4]
    q1_error = float(np.abs(background_deepshap(ridge, x_t, t.tensor(four)).numpy() - exact_shapley(interventional_game(net_predict(ridge), x_held, four, masks))).max())
    q1_value = "yes" if q1_error < 1e-8 else "no"
    # Q2: 16-row backgrounds, seeds 0-2 (seed 0 is the key)
    q2_values = [deepshap_gap(mlps[0], utils.background_rows(train, 16, seed=seed)) for seed in range(3)]
    # Q3: EG with 2048 samples, seeds 0-2
    q3_values = [eg_median_error(mlps[0], exact0, 2048, seed) for seed in range(3)]
    q3_ridge = eg_median_error(ridge, net_exact["ridge"], 2048, 0)
    q3_limit = float(np.median(np.abs(eg_quadrature(mlps[0], x_t, background_t, 64).numpy() - exact0).mean(1)))
    # Q4: first-two-feature replacement on MLP seed 1
    game1, exact1 = net_games["MLP seed 1"], net_exact["MLP seed 1"]
    deep1 = background_deepshap(mlps[1], x_t, background_t).numpy()
    q4_exact = ranked_replacement_curves(game1, exact1)[2]
    q4_deep = ranked_replacement_curves(game1, deep1)[2]
    q4_eg_seeds = [ranked_replacement_curves(game1, expected_gradients(mlps[1], x_t, background_t, 64, seed=seed).numpy())[2] for seed in range(3)]
    q4_values = {"A": float(q4_exact), "B": float(q4_deep), "C": float(q4_eg_seeds[0])}
    q4_random = float(np.mean([ranked_replacement_curves(game1, np.random.default_rng(seed).normal(size=exact1.shape))[2] for seed in range(20)]))
    # Q5: depth-12 forests, seeds 0-2
    q5_values, q5_nodes = [], []
    for seed in range(3):
        deep_forest = utils.fit_tree_models(train, depth=12, seed=seed)["forest"]
        deep_game = interventional_game(deep_forest.predict, x_held, background, masks)
        _, deep_path = ensemble_shap(utils.ensemble_to_dict(deep_forest), x_held)
        q5_values.append(float(np.abs(deep_path - exact_shapley(deep_game)).mean()))
        q5_nodes.append(float(np.mean([len(tree["left"]) for tree in utils.ensemble_to_dict(deep_forest)["trees"]])))
    print(f"Q1: DeepSHAP on the ridge with 4 background rows, max error {q1_error:.1e} MPa -> {q1_value}")
    print(f"Q2: 16-row backgrounds (seeds 0-2): {[round(v, 3) for v in q2_values]}")
    print(f"Q3: 2048 samples (seeds 0-2): {[round(v, 3) for v in q3_values]}; ridge {q3_ridge:.2f}; deterministic limit (64 quadrature nodes, all 64 rows) {q3_limit:.2f}")
    print(f"Q4: first-two replacement on MLP seed 1: exact {q4_exact:.2f}, DeepSHAP {q4_deep:.2f}, Expected Gradients (seeds 0-2) {[round(v, 2) for v in q4_eg_seeds]}, random orders {q4_random:.2f}")
    depth6_nodes = np.mean([len(tree["left"]) for tree in ensembles["forest"]["trees"]])
    print(f"Q5: depth-12 forests (seeds 0-2): {[round(v, 3) for v in q5_values]}; mean nodes per tree {[round(n) for n in q5_nodes]} against {depth6_nodes:.0f} at depth 6")
    print(f"key runs took {time.perf_counter() - started:.1f} s")
    utils.plot_quiz_runs(
        [
            ("Q1: DeepSHAP error, 4-row background", {"ridge": q1_error, "MLP seed 0 (64 rows)": float(error0.mean())}),
            ("Q2: DeepSHAP error vs background", {"64 rows": full[0], "16 rows (seed 0)": q2_values[0], "1 row": one_row[0]}),
            ("Q3: EG median error vs samples", {"K=256": float(np.median(mlp_errors[-1])), "K=2048": q3_values[0]}),
            ("Q4: k=2 replacement, MLP seed 1", {"exact": q4_exact, "DeepSHAP": q4_deep, "EG": q4_eg_seeds[0], "random": q4_random}),
            ("Q5: TreeSHAP error, forest depth", {"depth 6": float(np.abs(forest_path - forest_exact).mean()), "depth 12": q5_values[0]}),
        ],
        path=assets_dir / "quiz_runs.png",
    )
    plt.show()
    # The written key must match what these runs produced.
    EDGES = {"Q2": [0.8, 1.2, 1.7, 2.5], "Q3": [0.3, 0.6, 0.9, 1.15], "Q5": [0.6, 1.0, 1.5, 2.5]}
    measured = {"Q2": q2_values[0], "Q3": q3_values[0], "Q5": q5_values[0]}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    assert quiz.questions["Q1"].key == q1_value, f"Q1: the key says {quiz.questions['Q1'].key}, the run says {q1_value}"
    ranking = Ranking.from_values(q4_values, eps=0.4)
    assert quiz.questions["Q4"].grade(ranking.key_text)[0] == quiz.questions["Q4"].out_of, f"Q4: the key says {quiz.questions['Q4'].key_text}, the runs say {ranking.key_text}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})

# %%

def reveal_cancel_groups(activation: Callable, reference: t.Tensor, positive: t.Tensor, negative: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    """Two-player Shapley credits (positive group, negative group) through one activation."""
    base = activation(reference)
    positive_first = activation(reference + positive)
    negative_first = activation(reference + negative)
    together = activation(reference + positive + negative)
    credit_positive = 0.5 * (positive_first - base + together - negative_first)
    credit_negative = 0.5 * (negative_first - base + together - positive_first)
    return credit_positive, credit_negative


if MAIN:
    tests.test_reveal_cancel_groups(reveal_cancel_groups)

# %%

if MAIN:
    library_gap = np.abs(library_int - forest_exact).max(1)
    worst = np.argsort(-library_gap)[:3]
    print("largest disagreement on mixes", worst.tolist(), "- their superplasticizer:", x_held[worst, 4].tolist())
    threshold = 10.099999904632568  # one split of one tree in the forest, on superplasticizer
    query = np.float32(10.1)
    print(f"query as float32 {float(query)!r}; threshold in float64 {threshold!r}; threshold narrowed to float32 {float(np.float32(threshold))!r}")
    print("scikit-learn (float32 query against the float64 threshold) goes left:", float(query) <= threshold)
    print("library (threshold narrowed to float32) goes left:", bool(query <= np.float32(threshold)))

# %%
