"""Data, model fitting and plotting helpers for 16.3. The attribution methods themselves are in the notebook."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch import nn

HERE = Path(__file__).resolve().parent
# SHA-256 of the UCI file with LF line endings (the download has CRLF; git stores LF)
CSV_SHA256 = "0ad79c3a7c55fff91fb3f21589bef3a52653bb8a498b9b4d11bd17890b5da980"
FEATURES = ("cement", "slag", "fly ash", "water", "superplast.", "coarse agg.", "fine agg.", "age")

EXACT = "#B43A32"
TREE = "#167D8D"
DEEP = "#7A3F8F"
GRAD = "#D39A2C"
CONTROL = "#5F6875"


def set_plot_style() -> None:
    """The matplotlib defaults every figure in this lesson uses."""
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "font.size": 10,
        }
    )


# ---------------------------------------------------------------- data


def load_concrete() -> dict[str, dict[str, np.ndarray]]:
    """The UCI concrete-strength table (1,030 mixes, 8 inputs, strength in MPa), split by recipe.

    Rows with the same seven ingredient amounts (they differ only in age) always land in the same split, so the
    explained and audit rows are recipes the models never saw. Returns {"train": 758 rows, "explain": 153, "audit": 119},
    each a dict with `x` (n, 8) float64, `y` (n,) MPa and `ids` (the row numbers in the CSV).
    """
    payload = (HERE / "concrete.csv").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(payload).hexdigest() == CSV_SHA256, "concrete.csv has been modified"
    data = np.loadtxt(io.BytesIO(payload), delimiter=",", skiprows=1)
    assert data.shape == (1030, 9)
    recipes = [hashlib.sha256(np.ascontiguousarray(row[:7].astype("<f8")).tobytes()).hexdigest() for row in data]
    order = sorted(set(recipes), key=lambda r: hashlib.sha256(f"arena16.12/split/{r}".encode()).hexdigest())
    first, second = int(0.7 * len(order)), int(0.85 * len(order))
    split_of = {r: (0 if i < first else 1 if i < second else 2) for i, r in enumerate(order)}
    ids = np.array([split_of[r] for r in recipes])
    return {
        name: {"x": data[ids == k, :8].copy(), "y": data[ids == k, 8].copy(), "ids": np.flatnonzero(ids == k)}
        for k, name in enumerate(["train", "explain", "audit"])
    }


# ---------------------------------------------------------------- tree models


def tree_to_dict(estimator) -> dict[str, np.ndarray]:
    """One fitted scikit-learn tree as plain arrays: left, right, feature, threshold, value (the leaf prediction) and cover."""
    tree = estimator.tree_
    return {
        "left": tree.children_left.copy(),
        "right": tree.children_right.copy(),
        "feature": tree.feature.copy(),
        "threshold": tree.threshold.copy(),
        "value": tree.value[:, 0, 0].copy(),
        "cover": tree.weighted_n_node_samples.copy(),
    }


def ensemble_to_dict(model) -> dict:
    """A fitted tree, random forest or boosted ensemble as {"trees", "weights", "offset"}: prediction = offset + sum_k weights[k] * tree_k(x)."""
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

    if isinstance(model, GradientBoostingRegressor):
        trees = [tree_to_dict(e) for e in model.estimators_[:, 0]]
        return {"trees": trees, "weights": np.full(len(trees), model.learning_rate), "offset": float(model.init_.constant_.item())}
    if isinstance(model, RandomForestRegressor):
        trees = [tree_to_dict(e) for e in model.estimators_]
        return {"trees": trees, "weights": np.full(len(trees), 1 / len(trees)), "offset": 0.0}
    return {"trees": [tree_to_dict(model)], "weights": np.ones(1), "offset": 0.0}


def fit_tree_models(train: dict, depth: int = 6, shuffled: bool = False, seed: int = 0) -> dict[str, object]:
    """A single tree, a 32-tree forest and a 48-tree boosted ensemble. `shuffled=True` fits them to permuted strengths (a control with no signal)."""
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.tree import DecisionTreeRegressor

    y = train["y"]
    if shuffled:
        y = y[np.random.default_rng(1000 + seed).permutation(len(y))]
    leaf = dict(min_samples_leaf=8, random_state=seed)
    models = {
        "tree": DecisionTreeRegressor(max_depth=depth, **leaf),
        "forest": RandomForestRegressor(n_estimators=32, max_depth=depth, n_jobs=1, **leaf),
        "boost": GradientBoostingRegressor(n_estimators=48, learning_rate=0.05, max_depth=3, **leaf),
    }
    return {name: model.fit(train["x"], y) for name, model in models.items()}


# ---------------------------------------------------------------- neural models


def fit_mlp(train: dict, seed: int = 0, shuffled: bool = False, steps: int = 800) -> nn.Sequential:
    """A 8-32-32-1 ReLU network trained with full-batch Adam, with the input and output standardisation folded
    into its first and last layers, so that it takes raw ingredient amounts and returns MPa (float64, CPU)."""
    x = t.tensor(train["x"], dtype=t.float64)
    y = t.tensor(train["y"], dtype=t.float64)
    if shuffled:
        y = y[t.randperm(len(y), generator=t.Generator().manual_seed(2000 + seed))]
    x_mean, x_std, y_mean, y_std = x.mean(0), x.std(0), y.mean(), y.std()
    generator = t.Generator().manual_seed(seed)
    net = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1)).double()
    for layer in net:
        if isinstance(layer, nn.Linear):
            bound = 1 / layer.in_features**0.5
            layer.weight.data = (t.rand(layer.weight.shape, generator=generator, dtype=t.float64) * 2 - 1) * bound
            layer.bias.data = (t.rand(layer.bias.shape, generator=generator, dtype=t.float64) * 2 - 1) * bound
    optimizer = t.optim.Adam(net.parameters(), lr=0.01, weight_decay=1e-4)
    with t.enable_grad():
        for _ in range(steps):
            optimizer.zero_grad()
            loss = (net((x - x_mean) / x_std).squeeze(-1) - (y - y_mean) / y_std).square().mean()
            loss.backward()
            optimizer.step()
    first, last = net[0], net[4]
    with t.no_grad():
        first.bias.copy_(first.bias - first.weight @ (x_mean / x_std))
        first.weight.copy_(first.weight / x_std)
        last.bias.copy_(last.bias * y_std + y_mean)
        last.weight.mul_(y_std)
    return net.eval().requires_grad_(False)


def fit_ridge(train: dict) -> nn.Sequential:
    """Least squares on the raw inputs, as a one-layer network (a model every method should explain exactly)."""
    x = np.c_[train["x"], np.ones(len(train["x"]))]
    # a tiny ridge penalty keeps the solve stable; the intercept is not penalised
    penalty = np.diag([1e-6] * 8 + [0.0])
    w = np.linalg.solve(x.T @ x + penalty * len(x), x.T @ train["y"])
    layer = nn.Linear(8, 1).double()
    layer.weight.data = t.tensor(w[:8], dtype=t.float64)[None]
    layer.bias.data = t.tensor(w[8:], dtype=t.float64)
    return nn.Sequential(layer).eval().requires_grad_(False)


def background_rows(train: dict, size: int = 64, seed: int = 0) -> np.ndarray:
    """`size` training rows chosen uniformly without replacement (seeded)."""
    index = np.random.default_rng(seed).choice(len(train["x"]), size=size, replace=False)
    return train["x"][np.sort(index)]


# ---------------------------------------------------------------- figures


def _save(fig: plt.Figure, path) -> plt.Figure:
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


def _parity(ax, a, b, color, label, size=7, alpha=0.5, marker="o"):
    ax.scatter(np.ravel(a), np.ravel(b), s=size, alpha=alpha, color=color, label=label, marker=marker, linewidths=0)


def plot_tree_comparison(exact, path_dependent, saabas, shuffled_exact, shuffled_path, path=None) -> plt.Figure:
    """Part 1: path-dependent TreeSHAP and Saabas against exact interventional Shapley, on one forest, with a shuffled-target control."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    lim = float(np.abs(exact).max()) * 1.05
    for ax in axes:
        ax.plot([-lim, lim], [-lim, lim], color="#B8BDC5", linewidth=1, zorder=0)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("exact interventional Shapley (MPa)")
        ax.set_aspect("equal")
    _parity(axes[0], shuffled_exact, shuffled_path, CONTROL, "control: forest fitted to shuffled strengths", alpha=0.6)
    _parity(axes[0], exact, path_dependent, TREE, "forest: path-dependent TreeSHAP")
    axes[0].set_ylabel("method (MPa)")
    axes[0].set_title("TreeSHAP is complete, but a different game")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", markerscale=2)
    _parity(axes[1], exact, saabas, GRAD, "Saabas (control)", alpha=0.45)
    _parity(axes[1], exact, path_dependent, TREE, "path-dependent TreeSHAP")
    axes[1].set_title("Saabas is complete and further off")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left", markerscale=2)
    return _save(fig, path)


def plot_background_sweep(labels, one_row, full, path=None) -> plt.Figure:
    """Part 2: DeepSHAP's mean error against exact Shapley with a one-row and a 64-row background, per model."""
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(labels))
    ax.bar(x - 0.2, one_row, 0.4, color=DEEP, alpha=0.55, label="1 reference row (mean of 5 draws)")
    ax.bar(x + 0.2, full, 0.4, color=DEEP, label="64 reference rows")
    ax.set_xticks(x, labels)
    ax.set_ylabel("mean |DeepSHAP - exact| (MPa)")
    ax.set_title("More references do not close the gap")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, path)


def plot_eg_sweep(ks, mlp_errors, ridge_errors, path=None) -> plt.Figure:
    """Part 3: Expected Gradients' median-row error against exact Shapley as the number of samples grows."""
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for name, errors, color in (("MLP", mlp_errors, GRAD), ("ridge model (control)", ridge_errors, CONTROL)):
        errors = np.asarray(errors)
        ax.plot(ks, np.median(errors, axis=1), "-o", color=color, label=name)
        ax.scatter(np.repeat(ks, errors.shape[1]), errors.ravel(), s=9, color=color, alpha=0.4)
    ax.set_xscale("log", base=4)
    ax.set_yscale("log")
    ax.set_xlabel("samples per row, K")
    ax.set_ylabel("median row error vs exact (MPa)")
    ax.set_title("Sampling noise falls; something else does not")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, path)


def _credit_bars(ax, series, title):
    """Horizontal bars: one group per feature, one bar per method, each value in MPa."""
    y = np.arange(len(FEATURES))
    width = 0.8 / len(series)
    for k, (name, values, color) in enumerate(series):
        ax.barh(y + (k - (len(series) - 1) / 2) * width, values, width, color=color, label=name)
    ax.axvline(0, color="#B8BDC5", linewidth=1)
    ax.set_yticks(y, FEATURES)
    ax.invert_yaxis()
    ax.set_xlabel("credit (MPa)")
    ax.set_title(title, fontsize=9)
    ax.legend(frameon=False, fontsize=7)


def plot_signature(tree_panel, deep_panel, grad_panel, forest_row, mlp_row, curves, path=None) -> plt.Figure:
    """The lesson's signature figure: complete but different.

    Top: each method's credits against exact Shapley for every held-out row and feature, with controls.
    Bottom: one mix explained four ways, and how quickly each ordering moves the prediction.
    Each *_panel is (list of (label, exact, method, color, alpha), annotation). `forest_row` and `mlp_row` are
    (title, [(name, values, color), ...]). `curves` is (list of (label, curve, color), random_curves)."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.2))
    for ax, (series, note), title in zip(
        axes[0], (tree_panel, deep_panel, grad_panel), ("TreeSHAP (forest)", "DeepSHAP (MLP)", "Expected Gradients (MLP)")
    ):
        lim = max(float(np.abs(a).max()) for _, a, _, _, _ in series) * 1.05
        ax.plot([-lim, lim], [-lim, lim], color="#B8BDC5", linewidth=1, zorder=0)
        for label, exact, method, color, alpha in reversed(series):  # controls first, the method on top
            _parity(ax, exact, method, color, label, alpha=alpha, size=5 if color == CONTROL else 7)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xlabel("exact interventional Shapley (MPa)")
        ax.set_ylabel("method (MPa)")
        ax.set_title(title)
        ax.text(0.97, 0.03, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], frameon=False, fontsize=7, loc="upper left", markerscale=2)
    _credit_bars(axes[1, 0], forest_row[1], forest_row[0])
    _credit_bars(axes[1, 1], mlp_row[1], mlp_row[0])
    ax = axes[1, 2]
    ks = np.arange(curves[1].shape[1])
    ax.fill_between(ks, np.percentile(curves[1], 10, axis=0), np.percentile(curves[1], 90, axis=0), color=CONTROL, alpha=0.25, label="100 random orders (10-90%)")
    for label, curve, color in curves[0]:
        ax.plot(ks, curve, "-o", color=color, label=label, markersize=4)
    ax.set_xlabel("features switched from the background to the mix (k, ranked by |credit|)")
    ax.set_ylabel("mean |change in prediction| (MPa)")
    ax.set_title("Ranks agree even where the numbers do not")
    ax.legend(frameon=False, fontsize=7)
    return _save(fig, path)


def plot_quiz_runs(panels, path=None) -> plt.Figure:
    """One small panel per question: `panels` is a list of (title, {label: value}) bar charts."""
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.8))
    for ax, (title, values) in zip(np.atleast_1d(axes), panels):
        ax.bar(range(len(values)), list(values.values()), color=[EXACT, TREE, DEEP, GRAD, CONTROL][: len(values)])
        ax.set_xticks(range(len(values)), list(values), rotation=25, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9)
    return _save(fig, path)
