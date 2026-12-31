# %%


import copy
import sys
from collections.abc import Callable
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy
import torch as t
import torch.nn.functional as F
from jaxtyping import Bool, Float
from torch import Tensor, nn
from torch.func import functional_call, stack_module_state, vmap

MAIN = __name__ == "__main__"

chapter = "chapter18_intrinsic_interpretability"
root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter18_intrinsic_interpretability.exercises.part2_sparse_modular_kans import tests, utils

if MAIN:
    t.set_default_dtype(t.float64)  # double precision keeps the results close to ours on other machines
    t.set_num_threads(1)  # the tensors are tiny: more threads would only wait for each other
    utils.set_plot_style()

# %%

SIZES = (4, 12, 12, 2)  # neurons per layer
Net = dict[str, list[Tensor]]


def new_net(seed: int) -> Net:
    """A random network: `net["W"][l]` has shape [SIZES[l + 1], SIZES[l]], `net["b"][l]` has shape [SIZES[l + 1]]."""
    generator = t.Generator().manual_seed(seed)
    return {
        "W": [t.randn(n_out, n_in, generator=generator) / n_in**0.5 for n_in, n_out in zip(SIZES, SIZES[1:])],
        "b": [t.zeros(n_out) for n_out in SIZES[1:]],
    }


def forward(
    net: Net, x: Float[Tensor, "batch 4"], cut: list[Bool[Tensor, " neurons"]] | None = None
) -> Float[Tensor, "batch 2"]:
    """Run the network. Hidden neurons marked True in `cut` are frozen at their mean in the uncut network."""
    intact = x
    for layer, (W, b) in enumerate(zip(net["W"], net["b"])):
        x = x @ W.T + b
        if layer < 2:
            x = F.silu(x)
            if cut is not None:
                intact = F.silu(intact @ W.T + b)
                x = t.where(cut[layer], intact.mean(0), x)
    return x


def two_products(x: Float[Tensor, "batch 4"]) -> Float[Tensor, "batch 2"]:
    """The two jobs: 3ab and 3cd."""
    a, b, c, d = x.unbind(-1)
    return 3 * t.stack([a * b, c * d], dim=-1)


def relative_error(prediction: Float[Tensor, "batch out"], target: Float[Tensor, "batch out"]) -> Float[Tensor, " out"]:
    """Mean squared error of each output divided by its variance: 0 = perfect, 1 = as bad as always saying the mean."""
    return ((prediction - target) ** 2).mean(0) / target.var(0, correction=0)


def sample(n: int, n_inputs: int, seed: int) -> Float[Tensor, "n inputs"]:
    """Random inputs, uniform between -1 and 1."""
    return t.rand(n, n_inputs, generator=t.Generator().manual_seed(seed)) * 2 - 1

# %%

def places(n: int) -> Float[Tensor, " n"]:
    """The places of n neurons on a line from 0 to 1."""
    return (t.arange(n) + 0.5) / n


def wiring_cost(net: Net, base: float, price: float) -> Float[Tensor, ""]:
    """Sum of |weight| * (base + price * distance) over all weights of the network."""
    total = 0.0
    for W in net["W"]:
        n_out, n_in = W.shape
        distance = (places(n_out)[:, None] - places(n_in)[None, :]).abs()
        total = total + (W.abs() * (base + price * distance)).sum()
    return total


if MAIN:
    tests.test_wiring_cost(wiring_cost)

# %%

def reorder_neurons(net: Net, layer: int, order: Tensor) -> Net:
    """Move the neurons of one hidden layer: position k gets the neuron that was at order[k]."""
    W, b = list(net["W"]), list(net["b"])  # new lists: the old network stays as it was
    W[layer] = W[layer][order]
    b[layer] = b[layer][order]
    W[layer + 1] = W[layer + 1][:, order]
    return {"W": W, "b": b}


if MAIN:
    tests.test_reorder_neurons(reorder_neurons, forward, new_net)

# %%

RECIPES = {  # base cost, price per distance, swap neurons during training?
    "ordinary": (0.00, 0.0, False),
    "sparse": (0.43, 0.0, False),
    "BIMT": (0.10, 1.0, True),
}


def tidy(net: Net) -> tuple[Net, list[Tensor]]:
    """Swap neurons within each hidden layer while this shortens the wires. Also returns the order of each layer."""
    orders = [t.arange(n) for n in SIZES[1:3]]
    for _ in range(3):
        for layer in (0, 1):
            here = places(SIZES[layer + 1])
            before = (places(SIZES[layer])[:, None] - here).abs()
            after = (places(SIZES[layer + 2])[:, None] - here).abs()
            for _ in range(60):
                # cost[i, k] = length of all wires of neuron i if it sat at place k
                cost = net["W"][layer].abs() @ before + net["W"][layer + 1].abs().T @ after
                stay = cost.diagonal()
                gain = stay[:, None] + stay[None, :] - cost - cost.T
                if gain.max() < 1e-9:
                    break
                i, j = divmod(int(gain.argmax()), len(stay))
                order = t.arange(len(stay))
                order[i], order[j] = j, i
                net = reorder_neurons(net, layer, order)
                orders[layer] = orders[layer][order]
    return net, orders


def take(batch: Net, k: int) -> Net:
    """Network number k from a stack of networks."""
    return {name: [tensor[k] for tensor in tensors] for name, tensors in batch.items()}


def train_networks(
    target: Callable, recipes: dict[str, tuple], seeds: range, steps: int = 2500, strength: float = 1e-3
) -> dict[str, list[Net]]:
    """Train one network per recipe and seed, all at once. Returns {recipe: [network for each seed]}."""
    jobs = [(name, seed) for name in recipes for seed in seeds]
    start = [new_net(seed) for _, seed in jobs]
    stack = {k: [t.stack([net[k][l] for net in start]).requires_grad_() for l in range(3)] for k in ("W", "b")}
    base = t.tensor([recipes[name][0] for name, _ in jobs])
    price = t.tensor([recipes[name][1] for name, _ in jobs])
    optimizer = t.optim.Adam(stack["W"] + stack["b"], lr=0.01)
    schedule = t.optim.lr_scheduler.OneCycleLR(optimizer, 0.01, total_steps=steps)
    generator = t.Generator().manual_seed(0)
    for step in range(steps):
        x = t.rand(256, 4, generator=generator) * 2 - 1
        out = vmap(forward, in_dims=(0, None))(stack, x)
        loss = ((out - target(x)) ** 2).mean((1, 2)).sum()
        loss = loss + strength * vmap(wiring_cost)(stack, base, price).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 200 == 0 and step < 0.8 * steps:
            for k, (name, _) in enumerate(jobs):
                if recipes[name][2]:
                    swap_in_place(stack, optimizer, k)
    return {
        name: [
            {key: [p.detach()[k].clone() for p in stack[key]] for key in stack}
            for k, job in enumerate(jobs)
            if job[0] == name
        ]
        for name in recipes
    }


@t.no_grad()
def swap_in_place(stack: Net, optimizer: t.optim.Optimizer, k: int) -> None:
    """Tidy network k of the stack. Adam's running averages belong to the neurons, so they move too."""
    _, orders = tidy(take(stack, k))
    averages = [
        {key: [optimizer.state[p][name] for p in stack[key]] for key in stack} for name in ("exp_avg", "exp_avg_sq")
    ]
    for tensors in (stack, *averages):
        moved = take(tensors, k)
        for layer, order in enumerate(orders):
            moved = reorder_neurons(moved, layer, order)
        for key in tensors:
            for tensor, new in zip(tensors[key], moved[key]):
                tensor[k] = new.clone()

# %%

if MAIN:
    trained = train_networks(two_products, RECIPES, range(6))
    x_find, x_test = sample(1000, 4, seed=1), sample(4000, 4, seed=2)
    
    print("relative error of each network (mean of the two outputs), seeds 0-5")
    for name, nets in trained.items():
        print(
            f"{name:9s}",
            [round(relative_error(forward(net, x_test), two_products(x_test)).mean().item(), 4) for net in nets],
        )
    
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for ax, (name, nets) in zip(axes, trained.items()):
        utils.draw_wires(ax, nets[0], f"{name}, as trained")
    plt.show()

# %%

def cut_matrix(
    net: Net, group: list[Bool[Tensor, " neurons"]], x: Float[Tensor, "batch 4"], y: Float[Tensor, "batch 2"]
) -> Float[Tensor, "2 2"]:
    """Relative error of outputs 1 and 2 (columns) after cutting the group (row 0) or everything else (row 1)."""
    rest = [~row for row in group]
    return t.stack([relative_error(forward(net, x, cut=group), y), relative_error(forward(net, x, cut=rest), y)])


if MAIN:
    tests.test_cut_matrix(cut_matrix, forward)

# %%

def spill(table: Float[Tensor, "2 2"]) -> float:
    """Mean damage to the output that should survive the cut."""
    return ((table[0, 1] + table[1, 0]) / 2).item()

# %%

if MAIN:
    left_half = [places(n) < 0.5 for n in SIZES[1:3]]
    y_test = two_products(x_test)
    
    for name, nets in trained.items():
        table = cut_matrix(nets[0], left_half, x_test, y_test)
        print(f"{name}, seed 0")
        print(f"    cut the left half:   output 1 error {table[0, 0]:.2f}   output 2 error {table[0, 1]:.2f}")
        print(f"    cut the right half:  output 1 error {table[1, 0]:.2f}   output 2 error {table[1, 1]:.2f}")
    print("\nspill when cutting along the dashed line, seeds 0-5")
    for name, nets in trained.items():
        print(f"{name:9s}", [round(spill(cut_matrix(net, left_half, x_test, y_test)), 2) for net in nets])
    
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for ax, seed in zip(axes, (1, 2, 5)):
        utils.draw_wires(ax, trained["BIMT"][seed], f"BIMT, seed {seed}")
    plt.show()

# %%

if MAIN:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for ax, (name, nets) in zip(axes, trained.items()):
        tidied, _ = tidy(nets[0])
        biggest_change = (forward(tidied, x_test) - forward(nets[0], x_test)).abs().max().item()
        print(f"{name:9s} largest change of any prediction: {biggest_change:.0e}")
        utils.draw_wires(ax, tidied, f"{name}, tidied after training")
    plt.show()

# %%

def find_group(net: Net, x: Float[Tensor, "batch 4"], y: Float[Tensor, "batch 2"]) -> list[Bool[Tensor, " neurons"]]:
    """For each hidden neuron: does cutting it alone hurt output 1 more than output 2?"""
    group = []
    for layer in (0, 1):
        row = []
        for neuron in range(SIZES[layer + 1]):
            cut = [t.zeros(n, dtype=t.bool) for n in SIZES[1:3]]
            cut[layer][neuron] = True
            error = relative_error(forward(net, x, cut), y)
            row.append(error[0] > error[1])
        group.append(t.stack(row))
    return group


if MAIN:
    tests.test_find_group(find_group, forward, SIZES)

# %%

def compare_splits(
    net: Net, target: Callable, x_find: Float[Tensor, "n 4"], x_test: Float[Tensor, "m 4"], seed: int = 0
) -> dict[str, float]:
    """Spill of four ways to split the hidden neurons of one network, scored on x_test."""
    generator = t.Generator().manual_seed(seed)
    left_half = [places(n) < 0.5 for n in SIZES[1:3]]
    y_test = target(x_test)
    found = find_group(net, x_find, target(x_find))
    shuffled = []
    for _ in range(20):
        random_group = [row[t.randperm(len(row), generator=generator)] for row in found]
        shuffled.append(spill(cut_matrix(net, random_group, x_test, y_test)))
    return {
        "picture": spill(cut_matrix(net, left_half, x_test, y_test)),
        "tidied picture": spill(cut_matrix(tidy(net)[0], left_half, x_test, y_test)),
        "found": spill(cut_matrix(net, found, x_test, y_test)),
        "random": sum(shuffled) / len(shuffled),
    }


if MAIN:
    tests.test_compare_splits(compare_splits, forward, tidy)

# %%

if MAIN:
    SPLIT_COLOURS = {"picture": utils.RED, "tidied picture": utils.GOLD, "found": utils.TEAL, "random": utils.GREY}
    
    
    def plot_splits(results: dict[str, list[dict[str, float]]], title: str) -> None:
        """One panel per recipe: the spill of each split, one dot per seed."""
        fig, axes = plt.subplots(
            1, len(results), figsize=(4.3 * len(results), 3), sharex=True, sharey=True, layout="constrained"
        )
        for ax, (name, rows) in zip(axes, results.items()):
            utils.dot_plot(ax, {split: [row[split] for row in rows] for split in rows[0]}, SPLIT_COLOURS)
            ax.axvline(0.5, color="black", ls=":", lw=1, label="all in one group")
            ax.set(title=name, xlabel="spill (0 = other output unharmed)")
        axes[0].legend(loc="lower left", fontsize=8)
        fig.suptitle(title)
        plt.show()
    
    
    splits = {name: [compare_splits(net, two_products, x_find, x_test) for net in nets] for name, nets in trained.items()}
    print("median spill over 6 seeds")
    for name, rows in splits.items():
        print(f"{name:9s}", {split: round(float(np.median([row[split] for row in rows])), 2) for split in rows[0]})
    print("BIMT, seed by seed")
    for split in ("picture", "found"):
        print(f"    {split:8s}", [round(row[split], 2) for row in splits["BIMT"]])
    plot_splits(splits, "What does a cut do to the output that should survive? (6 seeds, bar = median)")

# %%

if MAIN:
    def two_products_mixed_order(x: Float[Tensor, "batch 4"]) -> Float[Tensor, "batch 2"]:
        """The same two jobs, but the inputs arrive in the order a, c, b, d."""
        a, c, b, d = x.unbind(-1)
        return 3 * t.stack([a * b, c * d], dim=-1)
    
    
    mixed = train_networks(two_products_mixed_order, {name: RECIPES[name] for name in ("sparse", "BIMT")}, range(6))
    mixed_splits = {
        name: [compare_splits(net, two_products_mixed_order, x_find, x_test) for net in nets]
        for name, nets in mixed.items()
    }
    print("BIMT, inputs drawn as a, c, b, d")
    for split in ("picture", "found", "random"):
        print(f"    spill, {split:8s}", [round(row[split], 2) for row in mixed_splits["BIMT"]])
    
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for ax, seed in zip(axes, (0, 1, 3)):
        net = mixed["BIMT"][seed]
        group = find_group(net, x_find, two_products_mixed_order(x_find))
        utils.draw_wires(ax, net, f"BIMT, seed {seed}", inputs=("a", "c", "b", "d"), groups=group)
    fig.suptitle("Colour = the output a neuron matters for (teal = output 1, gold = output 2)")
    plt.show()

# %%

def bspline_basis(x: Float[Tensor, "..."], knots: Float[Tensor, " knots"], degree: int) -> Float[Tensor, "... bumps"]:
    """Values of all B-spline bumps of this degree at x."""
    x = x[..., None]
    bumps = ((x >= knots[:-1]) & (x < knots[1:])).to(x.dtype)
    for k in range(1, degree + 1):
        fade_in = (x - knots[: -(k + 1)]) / (knots[k:-1] - knots[: -(k + 1)])
        fade_out = (knots[k + 1 :] - x) / (knots[k + 1 :] - knots[1:-k])
        bumps = fade_in * bumps[..., :-1] + fade_out * bumps[..., 1:]
    return bumps


if MAIN:
    tests.test_bspline_basis(bspline_basis)

# %%

if MAIN:
    def make_knots(limit: float, intervals: int, degree: int) -> Float[Tensor, " knots"]:
        """Evenly spaced knots that cut [-limit, limit] into `intervals` pieces, plus `degree` extra knots on each side."""
        width = 2 * limit / intervals
        return t.arange(-degree, intervals + degree + 1) * width - limit
    
    
    line = t.linspace(-1, 1 - 1e-9, 400)
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.8), layout="constrained")
    for ax, degree in zip(axes, (0, 1, 3)):
        bumps = bspline_basis(line, make_knots(1.0, 5, degree), degree)
        ax.plot(line, bumps)
        ax.plot(line, bumps.sum(-1), color="black", ls=":", label="sum of all bumps")
        ax.set(title=f"degree {degree}: {bumps.shape[-1]} bumps", xlabel="x", ylim=(0, 1.35))
        ax.legend(loc="upper right")
    plt.show()

# %%

class KANLayer(nn.Module):
    """Every connection carries a learned curve, and every node adds up what arrives."""

    def __init__(self, n_in: int, n_out: int, limit: float, intervals: int = 5, degree: int = 3):
        super().__init__()
        self.limit, self.degree = limit, degree
        width = 2 * limit / intervals
        self.register_buffer("knots", t.arange(-degree, intervals + degree + 1) * width - limit)
        self.coef = nn.Parameter(0.3 * t.randn(n_out, n_in, intervals + degree))
        self.slope = nn.Parameter(0.5 * t.randn(n_out, n_in))

    def curves(self, x: Float[Tensor, "... n_in"]) -> Float[Tensor, "... n_out n_in"]:
        """The value that each connection sends on."""
        inside = x.clamp(-self.limit, self.limit - 1e-9)  # the last box doesn't include its right end
        bumps = bspline_basis(inside, self.knots, self.degree)
        return t.einsum("...ik,oik->...oi", bumps, self.coef) + self.slope * x[..., None, :]

    def forward(self, x: Float[Tensor, "... n_in"]) -> Float[Tensor, "... n_out"]:
        return self.curves(x).sum(-1)


if MAIN:
    tests.test_kan_layer(KANLayer)

# %%

class KAN(nn.Module):
    """A stack of KAN layers with one output. Returns (output, [values on the connections of each layer])."""

    def __init__(self, *widths: int):
        super().__init__()
        limits = [1.0] + [2.0] * (len(widths) - 2)
        self.layers = nn.ModuleList(KANLayer(a, b, limit) for a, b, limit in zip(widths, widths[1:], limits))

    def forward(self, x: Float[Tensor, "batch n_in"]) -> tuple[Float[Tensor, " batch"], list[Tensor]]:
        connections = []
        for layer in self.layers:
            connections.append(layer.curves(x))
            x = connections[-1].sum(-1)
        return x[..., 0], connections


def curve_price(connections: list[Tensor]) -> Tensor:
    """Size of all curves, plus an entropy term that is small when few curves do most of the work."""
    total = 0.0
    for values in connections:
        size = values.std(0).flatten()
        part = size / size.sum()
        total = total + size.sum() - 0.5 * (part * (part + 1e-9).log()).sum()
    return total


def train_curves(
    make: Callable[[], nn.Module],
    target: Callable,
    seeds: range,
    price: float = 1e-2,
    steps: int = 1500,
    points: Float[Tensor, "n n_in"] | None = None,
) -> list[nn.Module]:
    """Train one model per seed. Each seed has its own start and its own 400 random points (unless you pass `points`)."""
    models = []
    for seed in seeds:
        t.manual_seed(seed)
        models.append(make())
    parameters, buffers = stack_module_state(models)
    skeleton = copy.deepcopy(models[0]).to("meta")
    run = vmap(lambda p, b, x: functional_call(skeleton, (p, b), (x,)))
    if points is None:
        x = t.stack([sample(400, 2, seed=1000 + seed) for seed in seeds])
    else:
        x = points.expand(len(models), *points.shape)
    y = target(x)
    optimizer = t.optim.Adam(parameters.values(), lr=0.02)
    schedule = t.optim.lr_scheduler.OneCycleLR(optimizer, 0.02, total_steps=steps)
    for step in range(steps):
        out, connections = run(parameters, buffers, x)
        loss = ((out - y) ** 2).mean(1).sum()
        if price and step < 0.8 * steps:
            loss = loss + price * vmap(curve_price)(connections).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    for k, model in enumerate(models):
        model.load_state_dict({name: value[k].detach() for name, value in {**parameters, **buffers}.items()})
    return models


def times(x: Float[Tensor, "... 2"]) -> Float[Tensor, "..."]:
    """The job: multiply the two inputs."""
    return x[..., 0] * x[..., 1]


@t.no_grad()
def model_error(model: nn.Module, target: Callable, x: Float[Tensor, "n n_in"]) -> float:
    """Relative error of a model on the points x: 0 = perfect, 1 = as bad as always saying the mean."""
    y = target(x)
    return (((model(x)[0] - y) ** 2).mean() / y.var()).item()

# %%

if MAIN:
    new_points = sample(4000, 2, seed=2)
    one_layer = train_curves(lambda: KAN(2, 1), times, range(4), price=0.0, points=sample(2000, 2, seed=20))
    print(
        "one layer on x*y, relative error on new points:",
        [round(model_error(net, times, new_points), 3) for net in one_layer],
    )

# %%

if MAIN:
    kans = train_curves(lambda: KAN(2, 2, 1), times, range(16))
    kan_errors = [model_error(net, times, new_points) for net in kans]
    x_example = t.tensor([[0.6, -0.5]])
    print(f"seed 0: relative error on new points {kan_errors[0]:.4f}")
    print(f"0.6 * -0.5 = -0.3, and the network says {kans[0](x_example)[0].item():.3f}")
    fig = utils.draw_curves(kans[0], new_points, "All six curves of one trained KAN (seed 0)")
    plt.show()

# %%

def name_curve(u: np.ndarray, v: np.ndarray, threshold: float = 0.95) -> tuple[str, np.ndarray]:
    """The simplest name that explains more than `threshold` of the variance: line, parabola or no name."""
    for degree, name in ((1, "line"), (2, "parabola")):
        coefficients = np.polyfit(u, v, degree)
        explained = 1 - np.var(v - np.polyval(coefficients, u)) / np.var(v)
        if explained > threshold:
            return name, coefficients
    return "no name", coefficients


if MAIN:
    tests.test_name_curve(name_curve)

# %%

X, Y = sympy.symbols("x y")


@t.no_grad()
def read_formula(net: KAN, x: Float[Tensor, "n 2"]) -> tuple[list[list[str]], list]:
    """Name the six curves of a KAN(2, 2, 1). Returns the names, and one formula in x and y for each node's part."""
    _, (inner, outer) = net(x)
    arriving = inner.sum(-1)
    names, parts = [], []
    for node in range(2):
        found = [name_curve(x[:, i].numpy(), inner[:, node, i].numpy()) for i in range(2)]
        found.append(name_curve(arriving[:, node].numpy(), outer[:, 0, node].numpy()))
        to_formula = lambda coefficients, z: sum(float(c) * z**p for p, c in enumerate(reversed(coefficients)))
        inside = to_formula(found[0][1], X) + to_formula(found[1][1], Y)
        names.append([name for name, _ in found])
        parts.append(to_formula(found[2][1], inside))
    return names, parts


def show(formula) -> str:
    """Multiply out, round to two digits and drop what rounds to zero."""
    terms = sympy.Poly(sympy.expand(formula), X, Y).terms()
    kept = [(powers, round(float(c), 2)) for powers, c in terms if abs(c) >= 0.005]
    return " ".join(
        f"{c:+.2f}{'' if powers == (0, 0) else '*' + str(X ** powers[0] * Y ** powers[1])}" for powers, c in kept
    )

# %%

if MAIN:
    def report_formula(net: KAN, label: str) -> None:
        names, parts = read_formula(net, sample(1000, 2, seed=5))
        print(label)
        for node, (three_names, part) in enumerate(zip(names, parts)):
            print(f"    node {node + 1}: x {three_names[0]}, y {three_names[1]}, to output {three_names[2]}")
            print(f"            sends on {show(part)}")
        print(f"    sum:    {show(parts[0] + parts[1])}")
    
    
    report_formula(kans[0], "seed 0")

# %%

if MAIN:
    wave_generator = t.Generator().manual_seed(0)
    directions = 2.5 * t.randn(12, 2, generator=wave_generator)
    offsets = 2 * t.pi * t.rand(12, generator=wave_generator)
    heights = t.randn(12, generator=wave_generator) / 3
    
    
    def landscape(x: Float[Tensor, "... 2"]) -> Float[Tensor, "..."]:
        """Twelve random waves, added up."""
        return (t.sin(x @ directions.T + offsets) * heights).sum(-1)
    
    
    @t.no_grad()
    def formula_fit(net: KAN, x: Float[Tensor, "n 2"]) -> tuple[float, int]:
        """R^2 of the formula as a prediction of the network, and the number of curves without a name."""
        names, parts = read_formula(net, sample(1000, 2, seed=5))
        formula = sympy.lambdify((X, Y), parts[0] + parts[1])
        network = net(x)[0].numpy()
        explained = 1 - np.var(network - formula(x[:, 0].numpy(), x[:, 1].numpy())) / np.var(network)
        return explained, sum(name == "no name" for three_names in names for name in three_names)
    
    
    landscape_kans = train_curves(lambda: KAN(2, 2, 1), landscape, range(4))
    print("target      seed   error of the network   formula explains network   curves without a name")
    for label, target, nets in (("x*y", times, kans[:2]), ("landscape", landscape, landscape_kans)):
        for seed, net in enumerate(nets):
            explained, unnamed = formula_fit(net, new_points)
            print(
                f"{label:11s} {seed:3d} {model_error(net, target, new_points):17.3f} {explained:24.2f} {unnamed:21d} of 6"
            )

# %%

if MAIN:
    good = [seed for seed, error in enumerate(kan_errors) if error < 0.02]
    stuck = [seed for seed in range(16) if seed not in good]
    print("relative error, seeds 0-15:", [round(error, 4) for error in kan_errors])
    print("error below 0.02:", good)
    print("the others:      ", stuck)

# %%

def product_share(
    parts: Callable[[Tensor], Float[Tensor, "n nodes"]], p: Float[Tensor, "n 2"], q: Float[Tensor, "n 2"]
) -> Float[Tensor, " nodes"]:
    """How much of x*y does each node compute? Measured on random rectangles with opposite corners p and q."""
    p_then_q = t.stack([p[:, 0], q[:, 1]], dim=-1)
    q_then_p = t.stack([q[:, 0], p[:, 1]], dim=-1)
    delta = parts(p) - parts(p_then_q) - parts(q_then_p) + parts(q)
    true = (p[:, 0] - q[:, 0]) * (p[:, 1] - q[:, 1])
    return (delta * true[:, None]).sum(0) / (true**2).sum()


if MAIN:
    tests.test_product_share(product_share)

# %%

class OrdinaryNet(nn.Module):
    """One hidden layer of ReLU neurons, with the same outputs as KAN: (output, [what each neuron sends on])."""

    def __init__(self, hidden: int):
        super().__init__()
        self.first, self.last = nn.Linear(2, hidden), nn.Linear(hidden, 1)

    def forward(self, x: Float[Tensor, "batch 2"]) -> tuple[Float[Tensor, " batch"], list[Tensor]]:
        sent = F.relu(self.first(x))[..., None, :] * self.last.weight
        return sent.sum(-1)[..., 0] + self.last.bias, [sent]


@t.no_grad()
def shares_of(net: nn.Module) -> Float[Tensor, " nodes"]:
    """The product share of every node of the last hidden layer."""
    return product_share(lambda x: net(x)[1][-1][:, 0], sample(4000, 2, seed=3), sample(4000, 2, seed=4))

# %%

if MAIN:
    ordinary = train_curves(lambda: OrdinaryNet(16), times, range(4), price=0.0, steps=3000)
    shares = t.stack([shares_of(net) for net in kans])
    print("seed   error    node 1   node 2")
    for seed in good:
        print(f"{seed:3d}  {kan_errors[seed]:7.4f}  {shares[seed, 0]:6.2f}   {shares[seed, 1]:6.2f}")
    for seed, net in enumerate(ordinary):
        print(
            f"ordinary net {seed}: error {model_error(net, times, new_points):.4f}, shares {shares_of(net).sort(descending=True).values.numpy().round(2)}"
        )

# %%

if MAIN:
    @t.no_grad()
    def plot_who_multiplies(rows: dict[str, nn.Module]) -> None:
        """Left: the output and the two busiest parts of some networks. Right: the shares of all good networks."""
        grid = utils.square_grid()
        fig = plt.figure(figsize=(13, 2.9 * len(rows)), layout="constrained")
        left, right = fig.subfigures(1, 2, width_ratios=(1.9, 1))
        axes = left.subplots(len(rows), 3)
        for row, (label, net) in zip(axes, rows.items()):
            out, connections = net(grid)
            sent, share = connections[-1][:, 0], shares_of(net)
            kind, chosen = ("node", [0, 1]) if len(share) == 2 else ("neuron", share.argsort(descending=True)[:2].tolist())
            utils.heatmap(row[0], out, "whole network")
            for ax, k in zip(row[1:], chosen):
                image = utils.heatmap(ax, sent[:, k], f"{kind} {k + 1} sends\n(share {abs(share[k]):.2f})")
            row[0].set_ylabel(f"{label}\n\ny")
        left.colorbar(image, ax=axes, shrink=0.5, label="value (mean removed)")
    
        ax = right.subplots()
        order = sorted(good, key=lambda seed: -shares[seed].max().item())
        bars = {f"KAN {seed}": (shares[seed], (utils.TEAL, utils.GOLD)) for seed in order}
        bars["ordinary net"] = (shares_of(ordinary[0]), (utils.GREY,))
        for place, (share, colours) in enumerate(bars.values()):
            start = 0.0
            for k, block in enumerate(share.clamp(min=0).sort(descending=True).values.tolist()):
                ax.barh(place, block, left=start, color=colours[k % len(colours)], edgecolor="white")
                start += block
        ax.set_yticks(range(len(bars)), list(bars))
        ax.invert_yaxis()
        ax.set(xlabel="share of the product", title="Who does the multiplying?\n(one block per node)")
        plt.show()
    
    
    plot_who_multiplies({"KAN, seed 0": kans[0], "KAN, seed 4": kans[4], "ordinary net, seed 0": ordinary[0]})

# %%

if MAIN:
    @t.no_grad()
    def error_without(net: nn.Module, node: int, x: Float[Tensor, "n 2"]) -> float:
        """Relative error on x*y when what one node sends is frozen at its mean."""
        out, connections = net(x)
        sent = connections[-1][:, 0, node]
        y = times(x)
        return (((out - sent + sent.mean() - y) ** 2).mean() / y.var()).item()
    
    
    print("seed   uncut   without node 1   without node 2")
    for seed in (0, 4):
        without = [error_without(kans[seed], node, new_points) for node in range(2)]
        print(f"{seed:3d}   {kan_errors[seed]:.4f} {without[0]:12.2f} {without[1]:16.2f}")

# %%

if MAIN:
    cheap_kans = train_curves(lambda: KAN(2, 2, 1), times, range(16), price=1e-3)
    cheap_errors = [model_error(net, times, new_points) for net in cheap_kans]
    cheap_shares = t.stack([shares_of(net) for net in cheap_kans])
    cheap_good = [seed for seed, error in enumerate(cheap_errors) if error < 0.02]
    busier_node = {
        "price 0.01": shares[good].max(-1).values.sort().values,
        "price 0.001": cheap_shares[cheap_good].max(-1).values.sort().values,
    }
    for (label, values), errors in zip(busier_node.items(), (kan_errors, cheap_errors)):
        print(f"{label}: {len(values)} of 16 have an error below 0.02, median error of all 16: {np.median(errors):.4f}")
        print("    share of the busier node:", values.numpy().round(2))
    fig, ax = plt.subplots(figsize=(8, 2.2), layout="constrained")
    for y, (label, values) in enumerate(busier_node.items()):
        ax.scatter(values, y + np.linspace(-0.18, 0.18, len(values)), color=(utils.TEAL, utils.RED)[y], alpha=0.8)
    ax.set_yticks([0, 1], list(busier_node))
    ax.set(
        xlabel="share of the product computed by the busier node",
        title="One dot per network",
        xlim=(0.45, 1.05),
        ylim=(1.5, -0.5),
    )
    plt.show()

# %%

if MAIN:
    my_seed = 9
    my_price = 1e-3
    
    my_net = train_curves(lambda: KAN(2, 2, 1), times, [my_seed], price=my_price)[0]
    print("error", round(model_error(my_net, times, new_points), 4), "  shares", shares_of(my_net).numpy().round(2))
    print("the formula explains", round(formula_fit(my_net, new_points)[0], 3), "of the variance of the network")
    report_formula(my_net, f"seed {my_seed}, price {my_price}")
    fig = utils.draw_curves(my_net, new_points, f"seed {my_seed}, price {my_price}")
    plt.show()

# %%

def best_split(x: Float[np.ndarray, "rows features"], y: Float[np.ndarray, " rows"]) -> tuple:
    """The single question that lowers the sum of squared errors the most."""

    def squared_error(values):
        return ((values - values.mean()) ** 2).sum()

    best = (None, None, 0.0)
    before = squared_error(y)
    for feature in range(x.shape[1]):
        values = np.unique(x[:, feature])
        for threshold in (values[:-1] + values[1:]) / 2:
            left = x[:, feature] <= threshold
            gain = before - squared_error(y[left]) - squared_error(y[~left])
            if gain > best[2] + 1e-12:
                best = (feature, float(threshold), float(gain))
    return best


if MAIN:
    tests.test_best_split(best_split)

# %%

def fit_tree(
    x: Float[np.ndarray, "rows features"],
    y: Float[np.ndarray, " rows"],
    price: float,
    max_depth: int = 20,
    n_total: int | None = None,
) -> dict:
    """A greedy regression tree with a price per leaf."""
    n_total = len(y) if n_total is None else n_total
    leaf = {"value": float(y.mean())}
    if max_depth == 0:
        return leaf
    feature, threshold, gain = best_split(x, y)
    if feature is None or gain / n_total <= price:
        return leaf
    left = x[:, feature] <= threshold
    return {
        "feature": feature,
        "threshold": threshold,
        "left": fit_tree(x[left], y[left], price, max_depth - 1, n_total),
        "right": fit_tree(x[~left], y[~left], price, max_depth - 1, n_total),
    }


if MAIN:
    tests.test_fit_tree(fit_tree)

# %%

def predict_tree(tree: dict, x: Float[np.ndarray, "rows features"]) -> Float[np.ndarray, " rows"]:
    """Follow the questions for every row."""
    if "value" in tree:
        return np.full(len(x), tree["value"])
    left = x[:, tree["feature"]] <= tree["threshold"]
    prediction = np.empty(len(x))
    prediction[left] = predict_tree(tree["left"], x[left])
    prediction[~left] = predict_tree(tree["right"], x[~left])
    return prediction


def count_leaves(tree: dict) -> int:
    return 1 if "value" in tree else count_leaves(tree["left"]) + count_leaves(tree["right"])


def print_tree(tree: dict, names: str = "xyz", indent: str = "    ") -> None:
    """Print the tree as if-statements."""
    if "value" in tree:
        print(f"{indent}answer {tree['value']:.2f}")
        return
    question = f"{names[tree['feature']]} <= {tree['threshold']:.2f}"
    print(f"{indent}if {question}:")
    print_tree(tree["left"], names, indent + "    ")
    print(f"{indent}else:")
    print_tree(tree["right"], names, indent + "    ")

# %%

if MAIN:
    def curve_and_line(x):
        """x^2 + y/2. The third input is ignored."""
        return x[..., 0] ** 2 + 0.5 * x[..., 1]
    
    
    rows, new_rows = sample(200, 3, seed=10), sample(4000, 3, seed=11)
    rows_np, new_np = rows.numpy(), new_rows.numpy()
    small_tree = fit_tree(rows_np, curve_and_line(rows_np), price=0.01)
    print(f"A tree with {count_leaves(small_tree)} leaves, fitted on 200 rows:")
    print_tree(small_tree)

# %%

if MAIN:
    def tree_error(tree: dict, x: np.ndarray) -> float:
        y = curve_and_line(x)
        return float(np.mean((predict_tree(tree, x) - y) ** 2) / np.var(y))
    
    
    rule_kan = train_curves(lambda: KAN(3, 1), curve_and_line, [0], price=1e-3, points=rows)[0]
    kan_fitted, kan_new = (model_error(rule_kan, curve_and_line, x) for x in (rows, new_rows))
    prices = (0.02, 0.01, 0.003, 0.001, 0.0003, 0.0001, 0.0)
    trees = [fit_tree(rows_np, curve_and_line(rows_np), price) for price in prices]
    print("price    leaves   error on the 200 rows   error on new rows")
    for price, tree in zip(prices, trees):
        print(f"{price:<8g} {count_leaves(tree):4d} {tree_error(tree, rows_np):18.4f} {tree_error(tree, new_np):21.4f}")
    print(f"KAN, 3 curves {kan_fitted:18.4f} {kan_new:21.4f}")
    
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), layout="constrained", width_ratios=(1.7, 1, 1, 1))
    leaves = [count_leaves(tree) for tree in trees]
    axes[0].plot(leaves, [tree_error(tree, rows_np) for tree in trees], "o--", color=utils.GREY, label="tree, fitted rows")
    axes[0].plot(leaves, [tree_error(tree, new_np) for tree in trees], "o-", color=utils.RED, label="tree, new rows")
    axes[0].axhline(kan_new, color=utils.TEAL, label="KAN with 3 curves, new rows")
    axes[0].set_xscale("log")
    axes[0].set_xticks(leaves, [str(n) for n in leaves])
    axes[0].minorticks_off()
    axes[0].set(xlabel="leaves (how much there is to read)", ylabel="relative error", title="Tree against KAN")
    axes[0].legend(fontsize=8)
    with t.no_grad():
        sent = rule_kan(new_rows)[1][0][:, 0]
    for i, ax in enumerate(axes[1:]):
        order = new_rows[:, i].argsort()
        ax.plot(new_rows[order, i], (sent[:, i] - sent[:, i].mean())[order], color=utils.TEAL, lw=2)
        ax.set(title=f"KAN: curve of {'xyz'[i]}", xlabel="xyz"[i], ylim=(-0.8, 0.8))
    plt.show()

# %%

if MAIN:
    def both_conditions(x):
        """1 if x > 0.3 and y > 0, otherwise 0. The third input is ignored."""
        return 1.0 * ((x[..., 0] > 0.3) & (x[..., 1] > 0))
    
    
    step_tree = fit_tree(rows_np, both_conditions(rows).numpy(), price=0.0)
    truth = both_conditions(new_rows).numpy()
    print(f"tree with a price of 0: {count_leaves(step_tree)} leaves")
    print_tree(step_tree)
    print("\nrelative error on new rows")
    print(f"tree            {np.mean((predict_tree(step_tree, new_np) - truth) ** 2) / truth.var():.3f}")
    for label, widths in (("one-layer KAN", (3, 1)), ("two-layer KAN", (3, 2, 1))):
        step_kans = train_curves(lambda: KAN(*widths), both_conditions, range(4), price=1e-3, points=rows)
        print(f"{label}  ", [round(model_error(net, both_conditions, new_rows), 3) for net in step_kans], "(4 seeds)")

# %%

if MAIN:
    my_answers = {
        "Q1": "",  # a to e
        "Q2": "",  # a to e
        "Q3": "",  # a to e
        "Q4": "",  # ranking, fewest leaves first
        "Q5": "",  # a to e
    }
    my_reasons = {
        "Q1": "",
        "Q2": "",
        "Q3": "",
        "Q4": "",
        "Q5": "",
    }

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking
    
    quiz = Quiz(
        {
            "Q1": Interval("d", points=3),
            "Q2": Interval("a", points=3),
            "Q3": Interval("c", points=3),
            "Q4": Ranking("FOUR = HIGH < LOW"),
            "Q5": Interval("e", points=3),
        }
    )
    quiz.score(my_answers)

# %%

if MAIN:
    for targets in (np.array([1.0, -1.0, -1.0, 1.0]), np.array([1.0, -1.0, -1.0, 1.0, 1.0])):
        print(len(targets), "rows: mean squared error of the answer 0.2 =", round(float(np.mean((targets - 0.2) ** 2)), 4))

# %%

if MAIN:
    def square_of_sum(x):
        return (x[..., 0] + x[..., 1]) ** 2
    
    
    def positive_times(x):
        return times(0.6 + 0.4 * x)
    
    
    def shared_step(x):
        a, b, c, d = x.unbind(-1)
        return 3 * t.stack([a * b, (a * b + c * d) / 2**0.5], dim=-1)
    
    
    q1_nets = train_curves(lambda: KAN(2, 1), square_of_sum, range(4), price=0.0, points=sample(2000, 2, seed=20))
    q1 = [model_error(net, square_of_sum, new_points) for net in q1_nets]
    q2_nets = train_curves(lambda: KAN(2, 1, 1), positive_times, range(6), price=1e-3)
    q2 = [model_error(net, positive_times, new_points) for net in q2_nets]
    with t.no_grad():
        learned = q2_nets[0](new_points)[1][0][:, 0, 0].numpy()
    q2_log = np.corrcoef(learned, np.log(0.6 + 0.4 * new_points[:, 0].numpy()))[0, 1] ** 2
    q3 = []
    for net in train_networks(shared_step, {"sparse": RECIPES["sparse"]}, range(6))["sparse"]:
        found = find_group(net, x_find, shared_step(x_find))
        q3.append(cut_matrix(net, found, x_test, shared_step(x_test))[0, 1].item())
    
    corners = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    five = corners[[0, 1, 2, 3, 0]]
    quiz_trees = {
        "FOUR": fit_tree(corners, corners.prod(1), price=0.0, max_depth=2),
        "LOW": fit_tree(five, five.prod(1), price=0.02, max_depth=2),
        "HIGH": fit_tree(five, five.prod(1), price=0.03, max_depth=2),
    }
    q4 = {name: count_leaves(tree) for name, tree in quiz_trees.items()}
    corner_error = {
        name: float(np.mean((predict_tree(tree, corners) - corners.prod(1)) ** 2)) for name, tree in quiz_trees.items()
    }
    q5 = corner_error["HIGH"] - corner_error["LOW"]
    
    print("Q1 relative error, 4 seeds:            ", [round(v, 3) for v in q1])
    print("Q2 relative error, 6 seeds:            ", [round(v, 4) for v in q2])
    print(f"    seed 0, curve from x against log x: R^2 = {q2_log:.3f}")
    print("Q3 error of output 2 after the cut:    ", [round(v, 2) for v in q3])
    print("Q4 leaves:                             ", q4)
    print(f"Q5 difference:                          {q5:.4f}")
    
    fig, axes = plt.subplots(1, 4, figsize=(14, 3), layout="constrained")
    for ax, values, edges, title in (
        (axes[0], q1, (0.05, 0.3, 0.55, 0.85), "Q1: one layer on (x + y)²"),
        (axes[1], q2, (0.02, 0.08, 0.15, 0.4), "Q2: one node, positive inputs"),
        (axes[2], q3, (0.1, 0.35, 0.7, 0.9), "Q3: output 2 after the cut"),
    ):
        ax.scatter(range(len(values)), values, color=utils.TEAL, zorder=2)
        ax.axhline(np.median(values), color="black", lw=1.5, label="median")
        for edge in edges:
            ax.axhline(edge, color=utils.GREY, ls=":", lw=1)
        ax.set(title=title, xlabel="seed", ylabel="relative error", ylim=(-0.03, 1.05))
        ax.legend(loc="upper right", fontsize=8)
    axes[3].bar(list(corner_error), list(corner_error.values()), color=[utils.GREY, utils.TEAL, utils.RED])
    for place, (name, error) in enumerate(corner_error.items()):
        axes[3].text(place, error + 0.03, f"{q4[name]} leaf" if q4[name] == 1 else f"{q4[name]} leaves", ha="center")
    axes[3].set(title="Q4 and Q5: three trees", ylabel="error on the corners", ylim=(0, 1.3))
    plt.show()
    
    for number, value, edges in (
        ("Q1", np.median(q1), (0.05, 0.3, 0.55, 0.85)),
        ("Q2", np.median(q2), (0.02, 0.08, 0.15, 0.4)),
        ("Q3", np.median(q3), (0.1, 0.35, 0.7, 0.9)),
        ("Q5", q5, (0.0, 0.02, 0.2, 0.8)),
    ):
        letter = "abcde"[sum(value >= edge for edge in edges)]
        assert quiz.questions[number].key == letter, (number, value, letter)
    assert Ranking.from_values(q4, eps=0).key_text == quiz.questions["Q4"].key_text, q4

# %%
