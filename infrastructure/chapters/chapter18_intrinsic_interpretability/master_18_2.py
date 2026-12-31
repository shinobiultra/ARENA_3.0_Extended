# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[{'title': 'Untangle a network', 'icon': '1-circle-fill', 'subtitle': '(30%)'}, {'title': 'Curves on the connections', 'icon': '2-circle-fill', 'subtitle': '(25%)'}, {'title': 'Who does the multiplying?', 'icon': '3-circle-fill', 'subtitle': '(15%)'}, {'title': 'The same rule as if-statements', 'icon': '4-circle-fill', 'subtitle': '(15%)'}, {'title': 'Held-out Quiz', 'icon': 'bullseye', 'subtitle': '(15%)'}, {'title': 'Bonus', 'icon': 'star', 'subtitle': ''}]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [18.2] Sparse and Modular Training, KANs and Sparse Trees
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-12.png" width="350">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# Introduction
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here is a network without a single multiplication between its inputs. A connection bends the one number it carries, and
a node only adds up what arrives:

```
x ──curve──┐                      
           ├─ node 1 (add) ──curve──┐
y ──curve──┘                        │
                                    ├─ add ── output
x ──curve──┐                        │
           ├─ node 2 (add) ──curve──┘
y ──curve──┘                      
```

We train it on one job: take `x` and `y`, return `x · y`. For `x = 0.6` and `y = -0.5` it should answer `-0.3`. There
are only six curves, and you can plot every one of them. What will you find?

- It can't learn the job, because nothing in it multiplies.
- It learns the job, but the six curves are as hard to read as the weights of any other network.
- It learns the job, and you can read off *how*.

And if you train it again from another random start, will you read the same thing?

A network like this is called **interpretable by design**. You don't explain it afterwards. You build it so that you can
look inside. In this lesson you'll build three such models: a network that pays for its wires by length (brain-inspired
modular training, BIMT), a network with a learned curve on every connection (a Kolmogorov-Arnold network, KAN), and a
small decision tree. Each time you'll test whether the thing you can see is the thing the network does.

All our models are toys that train in seconds. The same ideas are used on bigger ones: Gao et al. trained language
models in which almost all weights are zero, and then took small circuits out of them
([Weight-sparse transformers have interpretable circuits](https://arxiv.org/abs/2511.13653)).

In this section you will:

- train one network on two unrelated jobs, draw its wires, and check by cutting whether the drawing shows you its parts
- write a KAN layer in plain PyTorch, train it on `x · y`, and write down the formula you read from its curves
- measure how much of the product each node computes, in 16 networks with different random starts
- fit a decision tree to a rule, and compare how much you can read with how wrong it is
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [0.3] Optimization and [18.1] Concept Bottlenecks, Backpacks and Interchange Intervention Training.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Untangle a network

One small network does two unrelated jobs. You'll train it in three ways, draw it, and find out what the drawing tells
you about the computation.

> ##### Learning Objectives
>
> - Implement a wiring cost that charges for the size and the length of each connection
> - Implement a rearrangement of the neurons of a layer, and check what it does to the network
> - Test a proposed module by cutting it, next to random groups of the same size

### 2️⃣ Curves on the connections

In a KAN the connections carry learned curves instead of weights. You'll build one from bumps called B-splines and train
it on a product.

> ##### Learning Objectives
>
> - Implement B-splines and a KAN layer
> - Derive what a sum of one-variable curves can and can't compute
> - Turn trained curves into a formula, and check the formula against the network

### 3️⃣ Who does the multiplying?

Several networks solve the same job equally well. You'll measure which node does the work in each of them.

> ##### Learning Objectives
>
> - Implement a measure of how much of a product one part of a network computes
> - Compare networks with different random starts, and an ordinary network with a similar error
> - Decide what a formula read from one network is a fact about

### 4️⃣ The same rule as if-statements

A decision tree is a list of rules that anyone can follow. What does that cost?

> ##### Learning Objectives
>
> - Implement a greedy tree with a price per leaf
> - Compare a tree and a KAN on points they were not fitted on

### 🎯 Held-out Quiz

Five predictions about networks and trees you haven't trained.

### ☆ Bonus

Other recipes, missing ingredients, and what to read next.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Everything runs on a CPU and nothing is downloaded. All cells together take about two minutes on a laptop, and the core
of the lesson should take you about three hours. The numbers you get can differ a little from ours, because training is
sensitive to tiny rounding differences between machines.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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
# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter18_intrinsic_interpretability.exercises.part2_sparse_modular_kans import tests, utils

if MAIN:
    t.set_default_dtype(t.float64)  # double precision keeps the results close to ours on other machines
    t.set_num_threads(1)  # the tensors are tiny: more threads would only wait for each other
    utils.set_plot_style()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Untangle a network
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One network, two jobs

Our first network gets four numbers `a, b, c, d` and has two outputs. Output 1 should be `3ab` and output 2 should be
`3cd`. (The factor 3 only makes both outputs vary by about 1.) The two jobs have nothing to do with each other: `c` and
`d` don't matter for output 1 at all.

Does a network that learns both jobs keep them apart inside? You can't tell from its error. We need to look.

The network has two hidden layers of 12 neurons. We'll store it as a plain dictionary, so that you can take it apart
easily: `net["W"]` is a list of three weight matrices of shape `[neurons in the next layer, neurons in this layer]`, and
`net["b"]` is a list of three bias vectors.

`forward` has one extra argument, `cut`. It takes one row of `True`/`False` values per hidden layer. A neuron marked
`True` is frozen at the average value it has in the uncut network, so it no longer tells the next layer anything about
the input. This is the mean ablation you know from circuit work.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Paying for wires

A brain has to pay for its wires: long nerve fibres take space and energy. Liu, Gan and Tegmark used this idea for
artificial networks and called it **brain-inspired modular training** (BIMT). Give every neuron a place, and add a cost
to the loss that grows with the size of each weight *and* with the distance it has to cover.

We put the $n$ neurons of each layer on a line, at $0.5/n,\ 1.5/n,\ \dots$, so every layer fills the space from 0 to 1.
The weight from neuron $i$ of one layer to neuron $j$ of the next then costs

$$|W_{ji}| \cdot \big(\text{base} + \text{price} \cdot |p_j - p_i|\big)$$

where $p$ is the place. Two special cases matter to us. With `price = 0`, distance is free and you get the ordinary L1
penalty, which pushes small weights to zero. With `base = 0` and `price = 1`, the cost is the total length of wire,
weighted by size.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `wiring_cost`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Return the sum of this cost over all weights of all three matrices, as one tensor with no dimensions. Biases are free.
`places(n)` gives you the places of `n` neurons.

Later we call your function on many networks at once with `vmap`, so use tensor operations only (no `.item()`).
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def places(n: int) -> Float[Tensor, " n"]:
    """The places of n neurons on a line from 0 to 1."""
    return (t.arange(n) + 0.5) / n


def wiring_cost(net: Net, base: float, price: float) -> Float[Tensor, ""]:
    """Sum of |weight| * (base + price * distance) over all weights of the network."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    total = 0.0
    for W in net["W"]:
        n_out, n_in = W.shape
        distance = (places(n_out)[:, None] - places(n_in)[None, :]).abs()
        total = total + (W.abs() * (base + price * distance)).sum()
    return total
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_wiring_cost(wiring_cost)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For one matrix `W` you need a table of distances with the same shape as `W`. Which axis of `W` belongs to the next
layer? Broadcasting `places(...)[:, None]` against `places(...)[None, :]` gives every pair.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Moving neurons around

The penalty has a problem. Suppose a neuron on the far left has all its useful connections on the right. Training would
have to shrink those weights and grow new ones somewhere else, and the error would go up on the way. It is stuck. BIMT
adds a second step for this: from time to time, let two neurons of a layer **swap places** if this makes the wires
shorter.

**Make a prediction first:** you take a trained network and swap two hidden neurons, together with all their
connections. What happens to the two outputs: nothing, a small change, or a big change?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `reorder_neurons`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Put the neurons of hidden layer `layer` (0 or 1) in a new order. `order[k]` is the old index of the neuron that should
now sit at position `k`. A neuron takes everything with it: its incoming weights, its bias and its outgoing weights.

Return a new network and leave the old one as it was.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def reorder_neurons(net: Net, layer: int, order: Tensor) -> Net:
    """Move the neurons of one hidden layer: position k gets the neuron that was at order[k]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    W, b = list(net["W"]), list(net["b"])  # new lists: the old network stays as it was
    W[layer] = W[layer][order]
    b[layer] = b[layer][order]
    W[layer + 1] = W[layer + 1][:, order]
    return {"W": W, "b": b}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_reorder_neurons(reorder_neurons, forward, new_net)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The neurons of hidden layer `layer` are the *rows* of one weight matrix and the *columns* of another. Which two?
</details>

<details>
<summary>Answer to the prediction</summary>

Nothing happens. The test checks this for you: the outputs are the same up to rounding. The next layer adds up the same
numbers in another order. So the order of the neurons in a layer is a choice about the *drawing* and not a property of
the computation. Keep this in mind.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here is the rest of the recipe. `tidy` keeps swapping the pair of neurons that shortens the wires most, until no swap
helps. `train_networks` trains several networks at once, and rearranges the neurons every 200 steps in the recipes that
ask for it. You don't need to study the code, but look at `RECIPES`:

- **ordinary**: no wiring cost at all;
- **sparse**: the L1 penalty, where every unit of weight costs the same at any distance;
- **BIMT**: the cost depends on the distance, and neurons may swap places. The average price per weight is the same as
  in the sparse recipe.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/wires_as_trained.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">relative error of each network (mean of the two outputs), seeds 0-5
ordinary  [0.0005, 0.0005, 0.0003, 0.0007, 0.0005, 0.0005]
sparse    [0.001, 0.0011, 0.0015, 0.0018, 0.0006, 0.0009]
BIMT      [0.0005, 0.0009, 0.0016, 0.0015, 0.0002, 0.0015]</pre>

</details>

All three recipes learn both jobs almost perfectly, so the error doesn't tell you which one you'd like to open. The
pictures look very different. In the BIMT network you can see two islands, and the dashed line runs between them.

But is an island in the picture also a part of the *computation*? If so, silencing all neurons left of the dashed line
should ruin output 1 and leave output 2 alone.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `cut_matrix`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`group` proposes a way to split the hidden neurons in two: one row of `True`/`False` per hidden layer, where `True`
means "I think this neuron belongs to output 1".

Make two cuts and return the relative error of both outputs after each, as a 2 × 2 table:

- row 0: cut all neurons of the output 1 group;
- row 1: cut all the other hidden neurons.

If the split is right, which entries should be near 1 and which should be near 0?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def cut_matrix(
    net: Net, group: list[Bool[Tensor, " neurons"]], x: Float[Tensor, "batch 4"], y: Float[Tensor, "batch 2"]
) -> Float[Tensor, "2 2"]:
    """Relative error of outputs 1 and 2 (columns) after cutting the group (row 0) or everything else (row 1)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rest = [~row for row in group]
    return t.stack([relative_error(forward(net, x, cut=group), y), relative_error(forward(net, x, cut=rest), y)])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_cut_matrix(cut_matrix, forward)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Answer: which entries?</summary>

The diagonal should be near 1: each output loses its own neurons, and then it can only say its average. The two other
entries should be near 0. We'll call their mean the **spill**: the damage a cut does to the output that should have
survived. (*Spill* is our word, you won't find it in papers.)

How good is a small number? Take the laziest split there is and put *all* neurons into one group. One cut then destroys
both outputs, the other cut touches nothing, and the spill is (1 + 0) / 2 = 0.5. So a split only tells you something if
its spill is clearly below 0.5. Random groups do even worse than that, because both of their cuts hit neurons that both
outputs need.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now split each network where the picture suggests it, along the dashed line.

**Make a prediction first:** for which of the three recipes will the other output survive the cut?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def spill(table: Float[Tensor, "2 2"]) -> float:
    """Mean damage to the output that should survive the cut."""
    return ((table[0, 1] + table[1, 0]) / 2).item()


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/bimt_other_seeds.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">ordinary, seed 0
    cut the left half:   output 1 error 0.87   output 2 error 1.15
    cut the right half:  output 1 error 1.29   output 2 error 0.95
sparse, seed 0
    cut the left half:   output 1 error 0.95   output 2 error 1.40
    cut the right half:  output 1 error 1.34   output 2 error 1.11
BIMT, seed 0
    cut the left half:   output 1 error 1.00   output 2 error 0.01
    cut the right half:  output 1 error 0.00   output 2 error 1.00

spill when cutting along the dashed line, seeds 0-5
ordinary  [1.22, 0.98, 1.01, 0.71, 0.84, 0.84]
sparse    [1.37, 0.8, 1.19, 0.87, 0.97, 0.97]
BIMT      [0.0, 0.26, 0.25, 0.03, 0.0, 0.58]</pre>

</details>

<details>
<summary>Answer: what does the table say?</summary>

In the BIMT network with seed 0, each cut ruins one output and leaves the other alone. Here the island in the picture is
a part of the computation. In the ordinary and in the sparse network, every cut ruins both outputs.

But look at the BIMT row of the second table. For three of the six seeds the spill is about 0.25 or more, and the figure
shows these three. Look closely and you can find the reason. In seed 1, the
neuron just left of the dashed line sends its strongest wire to output 2, so it stands on the wrong side. In seeds 2 and
5, strong wires cross the line. The swaps got these networks almost sorted, but not quite. At a quick glance all three
still look like two islands, and that glance was not a safe guess.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A fair chance for the other two

Look at the sparse network in the figure again. It has few strong wires, but they run in all directions, and cutting it
in half breaks everything. It looks like a second tangle, only with fewer threads.

But you already know something about pictures like this. The order of the neurons is arbitrary, and nobody arranged them
in this network. So give it, and the ordinary network, a fair chance: apply `tidy` *after* training. Not one weight
changes its value, and not one prediction changes.

**Make a prediction first:** after tidying, will the sparse network fall apart into two islands? Will the ordinary one?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
for ax, (name, nets) in zip(axes, trained.items()):
    tidied, _ = tidy(nets[0])
    biggest_change = (forward(tidied, x_test) - forward(nets[0], x_test)).abs().max().item()
    print(f"{name:9s} largest change of any prediction: {biggest_change:.0e}")
    utils.draw_wires(ax, tidied, f"{name}, tidied after training")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/wires_tidied.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The picture changed, but a picture can suggest a boundary that isn't there, or put it in the wrong place. So let's stop
trusting places altogether and ask the network.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `find_group`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Cut the hidden neurons **one at a time**. A neuron belongs to output 1 if cutting it alone hurts output 1 more than output 2.

Return a split in the same format as before: a list with one row of `True`/`False` per hidden layer.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def find_group(net: Net, x: Float[Tensor, "batch 4"], y: Float[Tensor, "batch 2"]) -> list[Bool[Tensor, " neurons"]]:
    """For each hidden neuron: does cutting it alone hurt output 1 more than output 2?"""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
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
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_find_group(find_group, forward, SIZES)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Start from two rows of `False`, set one entry to `True`, and call `forward`. Make fresh rows for every neuron, otherwise
your cuts pile up.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - compare four ways to split a network

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Now write the full comparison. For one network, return the spill (on the test points) of four splits:

- `"picture"`: the left half, as the network came out of training;
- `"tidied picture"`: the left half after `tidy`;
- `"found"`: the groups from `find_group`;
- `"random"`: random groups of the same sizes as the found ones, averaged over 20 draws.

Two things keep the comparison fair. Choose the found groups on `x_find` and score them on `x_test`: a split that was
picked on some points looks a little too good on those same points. And give the random groups the same number of
neurons per layer, so that they lose as many neurons as the found ones.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def compare_splits(
    net: Net, target: Callable, x_find: Float[Tensor, "n 4"], x_test: Float[Tensor, "m 4"], seed: int = 0
) -> dict[str, float]:
    """Spill of four ways to split the hidden neurons of one network, scored on x_test."""
    generator = t.Generator().manual_seed(seed)
    left_half = [places(n) < 0.5 for n in SIZES[1:3]]
    y_test = target(x_test)
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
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
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_compare_splits(compare_splits, forward, tidy)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

To get a random group of the same size, shuffle the row of `True`/`False` values you found:
`row[t.randperm(len(row), generator=generator)]`.
</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/four_splits.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">median spill over 6 seeds
ordinary  {'picture': 0.91, 'tidied picture': 0.52, 'found': 0.29, 'random': 0.92}
sparse    {'picture': 0.97, 'tidied picture': 0.04, 'found': 0.04, 'random': 0.97}
BIMT      {'picture': 0.14, 'tidied picture': 0.09, 'found': 0.01, 'random': 0.88}
BIMT, seed by seed
    picture  [0.0, 0.26, 0.25, 0.03, 0.0, 0.58]
    found    [0.0, 0.0, 0.29, 0.02, 0.0, 0.09]</pre>

</details>

**Question:** which ingredient made the modules: the price on weights, the price on distance, or the swaps? And what did
the others do?

<details>
<summary>Answer</summary>

**The price on weights made the modules.** In the sparse network distance played no role and no neuron was ever moved.
Still, the groups we found have a median spill of 0.04, against 0.97 for random groups of the same sizes. In five of the
six networks the modules were there all the time (seed 2 spills 0.29). We couldn't see them, because the neurons stood
in a random order. Tidying made them visible,
without changing a single prediction.

**A better drawing can't create modules.** The ordinary network still spills 0.52 after tidying, no better than putting
all neurons in one group. It spills 0.29 when we ask every neuron. It has neurons that both jobs use.

**The price on distance and the swaps mostly bought a good picture:** the spill along the dashed line is 0.14 for BIMT
and 0.97 for the sparse network, as they came out of training. Did they also make the modules cleaner (0.01 against
0.04)? With six seeds and dots that overlap this much, we can't tell. In one BIMT network (seed 2) even the found groups
spill 0.29.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Another order for the inputs

So far the picture was easy to draw: the inputs of job 1 sat on the left, below output 1, and those of job 2 on the
right. This was *our* choice. What if you don't know which inputs belong together?

Let's draw the inputs in the order `a, c, b, d` and train again. The jobs are the same. Each output now needs one input
from the left and one from the right.

**Make a prediction first:** the BIMT network will again look tidy. Is the dashed line still the border between the two jobs?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]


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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/mixed_order.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">BIMT, inputs drawn as a, c, b, d
    spill, picture  [0.65, 0.06, 0.04, 0.46, 0.29, 0.49]
    spill, found    [0.0, 0.03, 0.0, 0.02, 0.04, 0.05]
    spill, random   [0.87, 0.94, 0.92, 1.02, 0.89, 0.97]</pre>

</details>

<details>
<summary>Answer</summary>

Often it isn't. In four of the six networks, cutting along the dashed line does real damage to the other output (0.29 to
0.65). You can see why: teal and gold neurons stand on both sides of the line. Yet all six networks have clean modules.
The groups we found by cutting single neurons have a spill of 0.05 or less.

The wiring cost only knows about lengths. If the inputs of one job sit far apart, the shortest layout is no longer "one
job left, one job right". The drawing answers the question "how do I keep the wires short?", and we were asking another
question. (A few neurons have no visible wires. They do nothing, so their colour means nothing.)
</details>

## Summary of 1️⃣

- A price on weights can split a network into parts that you can cut separately. The error alone doesn't show you
  whether this happened.
- The order of neurons in a layer belongs to the drawing. Rearranging them changes no prediction. It can show modules
  that are there, but it can't make any.
- A tidy picture is a guess about the computation. You test it by cutting, on new points, next to random groups of the
  same size.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Curves on the connections
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In Part 1 you made a network readable by taking connections away. But look at what is left: a weight is one number, and
all the interesting bending happens inside the neurons. To know what a neuron *does* with its inputs you still have to
do arithmetic in your head.

A **Kolmogorov-Arnold network** (KAN; Liu et al., 2024) turns this around. The connections do the bending: every
connection carries its own learned curve $\phi$, a function of one number. The nodes only add:

$$\text{node}_j = \sum_i \phi_{ji}(x_i)$$

A curve is something you can plot and recognise. Two questions follow. How do you *learn* a curve? And what can you
compute when the only thing you may do with two numbers is add them?

## Curves from bumps

A learned curve needs parameters. We'll use a row of fixed bumps, and learn how high each bump should be. Take **knots**
at `-1, 0, 1` and put a hat on each: the hat is 1 at its own knot, falls in a straight line, and is 0 at the
neighbouring knots. An input of `0.25` lies under two hats and gets the weights `[0, 0.75, 0.25]`. Multiply the weights
by the learned heights and add. With heights `[1, 0, 1]` you'd get `0.25`, a point on a V-shaped curve.

Hats give curves with corners. For smooth curves we use smoother bumps, called **B-splines**, and there is a neat recipe
that builds them step by step:

- **degree 0:** a box. It is 1 between two neighbouring knots and 0 elsewhere.
- **each further degree:** blend every bump with its right neighbour. The left bump fades in, the right one fades out.

Degree 1 gives the hats, degree 3 gives the smooth bumps used in the KAN paper. With knots $t_0 < t_1 < \dots$ the blend is

$$B_i^{(k)}(x) = \frac{x - t_i}{t_{i+k} - t_i}\, B_i^{(k-1)}(x) + \frac{t_{i+k+1} - x}{t_{i+k+1} - t_{i+1}}\, B_{i+1}^{(k-1)}(x)$$

The two fractions are the "fade in" and the "fade out". Each step leaves one bump fewer.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `bspline_basis`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Return the value of every bump of the given degree at every `x`. The input can have any shape. The output has one more
dimension at the end, of length `len(knots) - degree - 1`. A box includes its left knot and not its right one.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def bspline_basis(x: Float[Tensor, "..."], knots: Float[Tensor, " knots"], degree: int) -> Float[Tensor, "... bumps"]:
    """Values of all B-spline bumps of this degree at x."""
    x = x[..., None]
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    bumps = ((x >= knots[:-1]) & (x < knots[1:])).to(x.dtype)
    for k in range(1, degree + 1):
        fade_in = (x - knots[: -(k + 1)]) / (knots[k:-1] - knots[: -(k + 1)])
        fade_out = (knots[k + 1 :] - x) / (knots[k + 1 :] - knots[1:-k])
        bumps = fade_in * bumps[..., :-1] + fade_out * bumps[..., 1:]
    return bumps
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_bspline_basis(bspline_basis)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - the slices</summary>

Suppose you have `m` bumps of degree `k - 1`. You need `m - 1` new ones. For new bump `i` you need the knots `i`,
`i + k`, `i + 1` and `i + k + 1`. Write each of these four as a slice of `knots` with exactly `m - 1` entries. For
example, the first is `knots[: -(k + 1)]`.
</details>

<details>
<summary>Hint - what should I see?</summary>

At degree 1 and knots `-1, 0, 1` there is only one full hat. That's why a layer adds some extra knots outside the range
where the data lives.
</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]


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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/bumps.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
At every point the bumps add up to 1. So if all learned heights are equal, the curve is a flat line at that height, and
raising one height lifts the curve only near that bump.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement the curves of a `KANLayer`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

A layer with `n_in` inputs and `n_out` nodes has `n_out * n_in` curves. Each curve is the learned bumps plus a learned
straight line:

$$\phi_{ji}(x) = \sum_k \text{coef}_{jik}\, B_k(x) + \text{slope}_{ji}\, x$$

(The KAN paper adds a multiple of $\text{SiLU}(x)$ where we add a straight line.)

Write `curves`. For inputs of shape `[..., n_in]` it returns the value on every connection, shape `[..., n_out, n_in]`.
The bumps only cover the range from `-limit` to `limit`, so hold `x` inside this range before you look up the bumps. The
straight line uses `x` itself.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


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
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        bumps = bspline_basis(inside, self.knots, self.degree)
        return t.einsum("...ik,oik->...oi", bumps, self.coef) + self.slope * x[..., None, :]
        # END SOLUTION

    def forward(self, x: Float[Tensor, "... n_in"]) -> Float[Tensor, "... n_out"]:
        return self.curves(x).sum(-1)


# HIDE
if MAIN:
    tests.test_kan_layer(KANLayer)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`bspline_basis(inside, ...)` has shape `[..., n_in, bumps]` and `self.coef` has shape `[n_out, n_in, bumps]`. In
`einsum` you can write `...` for all the batch dimensions. The straight line needs a new axis for the nodes:
`x[..., None, :]`.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A KAN is a stack of these layers. It returns its output and also the value on every connection, because we'll want to
look at those.

`train_curves` trains one model per random seed, all at once. Its loss has the error, plus a small price on the curves,
as in the KAN paper: it charges for the size of each curve, and for spreading the work over many curves (an entropy
term). In the last fifth of training the price is off, so that the curves can settle. You can skip the details.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One layer

We start with the smallest KAN there is: two inputs, one output, two curves. Its answer is $\phi_1(x) + \phi_2(y)$.

**Make a prediction first:** we train it on `x · y`. What relative error will it reach? (0 is perfect, 1 is as bad as
always answering the mean.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

new_points = sample(4000, 2, seed=2)
one_layer = train_curves(lambda: KAN(2, 1), times, range(4), price=0.0, points=sample(2000, 2, seed=20))
print(
    "one layer on x*y, relative error on new points:",
    [round(model_error(net, times, new_points), 3) for net in one_layer],
)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">one layer on x*y, relative error on new points: [1.0, 1.0, 0.999, 1.0]</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - why does one layer fail?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise. It needs no code.
> ```

It fails completely, on all four seeds, and more bumps wouldn't help. Show why. The first three questions use four
points, the corners of a rectangle.
For any function $f$ of two inputs define

$$\Delta f = f(x_1, y_1) - f(x_1, y_2) - f(x_2, y_1) + f(x_2, y_2)$$

1. What is $\Delta f$ when $f(x, y) = \phi_1(x) + \phi_2(y)$, for any two curves?
2. What is $\Delta f$ when $f(x, y) = x \cdot y$? Try the corners $x_1 = y_1 = 1$ and $x_2 = y_2 = -1$ first, then find
   the general rule.
3. What does this say about a network that has only curves and sums?
4. So the fit can't be exact. But why is the error 1, as bad as always answering 0? Fix `x` at any value and take the
   average of `x · y` over all `y` between −1 and 1. What could the curve $\phi_1$ learn from that?

<details>
<summary>Answer</summary>

1. It is always 0. Each of $\phi_1(x_1), \phi_1(x_2), \phi_2(y_1), \phi_2(y_2)$ appears once with a plus and once with a
   minus.
2. For the four corners you get $1 - (-1) - (-1) + 1 = 4$. In general $\Delta f = (x_1 - x_2)(y_1 - y_2)$, which you can
   check by multiplying out.
3. The first number is 0 and the second is not, so no choice of two curves can give a product. This is true for *one*
   layer. With a second layer, a curve acts on a *sum* of curves, and then the four values no longer cancel in this way.
   So a deeper KAN might manage. But how?
4. The average is `x` times the average of `y`, and that is 0 for every `x`. On average over `y`, the target is flat, so
   the best curve of `x` is flat too, and the same holds for `y`. This depends on the inputs being centred on 0. Between
   0.2 and 1, a larger `x` does mean a larger product on average, and a sum of curves can follow that part.

If you did [16.1], you may recognise this. On these inputs the product is a pure interaction: no sum of single-input
parts can carry any of it.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two layers

Now we add two nodes in the middle. This is the network from the introduction: four curves go into two nodes, and two
more curves go to the output.

**Make a prediction first:** will it learn `x · y`? If it does, sketch what the six curves could look like.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

kans = train_curves(lambda: KAN(2, 2, 1), times, range(16))
kan_errors = [model_error(net, times, new_points) for net in kans]
x_example = t.tensor([[0.6, -0.5]])
print(f"seed 0: relative error on new points {kan_errors[0]:.4f}")
print(f"0.6 * -0.5 = -0.3, and the network says {kans[0](x_example)[0].item():.3f}")
fig = utils.draw_curves(kans[0], new_points, "All six curves of one trained KAN (seed 0)")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/six_curves.png" width="850">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">seed 0: relative error on new points 0.0007
0.6 * -0.5 = -0.3, and the network says -0.303</pre>

</details>

It learned to multiply. Before you read on, take five minutes with the figure and a pen:

- What shape is each curve? You have seen all of them at school.
- What arrives at node 1, and what does it send on? What about node 2?
- Add the two. Why is the result `x · y`?

<details>
<summary>Hint</summary>

A straight line multiplies its input by a fixed number. The two lines into node 1 have opposite slopes of about the same
size. So what does node 1 receive? And what does a parabola do to that?
</details>

<details>
<summary>Answer</summary>

- The curves into **node 1** are close to straight lines with opposite slopes, so it receives a multiple of $x - y$. Its
  last curve is a parabola that opens downwards. Node 1 sends about $-\frac12 (x - y)^2$.
- The curves into **node 2** are both parabolas, so it receives a multiple of $x^2 + y^2$. Its last curve is close to a
  straight line. Node 2 sends about $+\frac12 (x^2 + y^2)$.
- Now add: $-\frac12 (x^2 - 2xy + y^2) + \frac12 (x^2 + y^2) = xy$.

The squares cancel, and the product is what's left. Nothing in this network ever multiplies `x` by `y`. It squares a
*difference*, and squaring is something a curve can do.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From curves to a formula

Reading a figure by eye is a good start, but you can fool yourself. Let's turn the curves into numbers. We'll allow only
two names, *line* and *parabola*, and a curve that fits neither has to say so.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `name_curve`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

You get points `u` along a curve and its values `v`. Fit a straight line by least squares. If it explains more than
`threshold` of the variance of `v`, return `("line", coefficients)`. Otherwise fit a parabola and return
`("parabola", coefficients)` if that explains enough. If neither does, return `("no name", coefficients)` with the
coefficients of the parabola.

Coefficients go from the highest power down, as `np.polyfit(u, v, degree)` returns them. The share of the variance that
a fit explains is $R^2 = 1 - \text{var}(v - \text{fit}) / \text{var}(v)$.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def name_curve(u: np.ndarray, v: np.ndarray, threshold: float = 0.95) -> tuple[str, np.ndarray]:
    """The simplest name that explains more than `threshold` of the variance: line, parabola or no name."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    for degree, name in ((1, "line"), (2, "parabola")):
        coefficients = np.polyfit(u, v, degree)
        explained = 1 - np.var(v - np.polyval(coefficients, u)) / np.var(v)
        if explained > threshold:
            return name, coefficients
    return "no name", coefficients
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_name_curve(name_curve)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now we name all six curves, put the named curves together, and let `sympy` multiply everything out.

**Make a prediction first:** which terms will be left when everything is multiplied out? Will the formula contain any $x^2$?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]


def report_formula(net: KAN, label: str) -> None:
    names, parts = read_formula(net, sample(1000, 2, seed=5))
    print(label)
    for node, (three_names, part) in enumerate(zip(names, parts)):
        print(f"    node {node + 1}: x {three_names[0]}, y {three_names[1]}, to output {three_names[2]}")
        print(f"            sends on {show(part)}")
    print(f"    sum:    {show(parts[0] + parts[1])}")


report_formula(kans[0], "seed 0")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">seed 0
    node 1: x line, y line, to output parabola
            sends on -0.49*x**2 +0.99*x*y -0.07*x -0.50*y**2 +0.07*y +0.93
    node 2: x parabola, y parabola, to output line
            sends on +0.49*x**2 +0.05*x +0.50*y**2 -0.06*y -0.93
    sum:    +0.99*x*y -0.02*x +0.01*y</pre>

</details>

<details>
<summary>Question: what did the network discover?</summary>

Node 1 sends $-0.49x^2 + 0.99xy - 0.50y^2$ and node 2 sends $+0.49x^2 + 0.50y^2$, plus small leftovers. In the sum the
squares cancel and `0.99*x*y` remains.

You knew this identity from school. The network was never told about it. It only saw 400 examples of `x`, `y` and their
product, and it could only bend and add. Training found a way to multiply under these rules, and because of how the
network is built, you could read it.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Can a formula be wrong?

`name_curve` gives a formula for *any* network, if you ignore the words "no name". So we need a case where the formula
should fail. Here is a target without a short formula: a random smooth landscape, made of twelve waves in random
directions. We train the same kind of KAN on it and read it in the same way.

`formula_fit` measures how much of the network's own output the formula explains. A value of 1 is perfect.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">target      seed   error of the network   formula explains network   curves without a name
x*y           0             0.001                     1.00                     0 of 6
x*y           1             0.001                     1.00                     0 of 6
landscape     0             0.020                     0.10                     3 of 6
landscape     1             0.030                    -0.07                     4 of 6
landscape     2             0.019                     0.20                     4 of 6
landscape     3             0.126                     0.43                     5 of 6</pre>

</details>

<details>
<summary>Question: the network fits the landscape. Why does the formula fail?</summary>

On three of the four seeds the network fits the landscape with an error of 0.02 to 0.03. But three to five of its six
curves are neither a line nor a parabola. The formula explains at most 43% of what the network does, and once it is
worse than a constant (a negative value).

The curves are still there, and they are still exactly what the network computes. What's missing is a *name* for them.
So "a KAN is readable" is not true in general. It depends on whether the job has a short formula, and on whether the
pieces of this formula are in your list of names. Luckily you can check it: before you report a formula, measure how
well it predicts the network.
</details>

## Summary of 2️⃣

- A sum of one-variable curves can't be a product, because $\Delta f = 0$ for every such sum. With inputs centred on 0
  it can't even come close. A second layer gets around this: it bends a *sum*.
- Our KAN learned to multiply by adding squares. You read this from six curves and checked it by multiplying out.
- Curves always give you a picture, but not always a formula. The formula needs its own test against the network.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Who does the multiplying?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
You trained 16 networks in Part 2 and looked at one. The others started from other random numbers and saw other random
points. Let's look at their errors first.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

good = [seed for seed, error in enumerate(kan_errors) if error < 0.02]
stuck = [seed for seed in range(16) if seed not in good]
print("relative error, seeds 0-15:", [round(error, 4) for error in kan_errors])
print("error below 0.02:", good)
print("the others:      ", stuck)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">relative error, seeds 0-15: [0.0007, 0.0007, 0.2119, 0.0003, 0.0001, 0.0044, 0.1989, 0.0006, 0.0001, 0.0155, 0.0014, 0.0004, 0.162, 0.0058, 0.0013, 0.0007]
error below 0.02: [0, 1, 3, 4, 5, 7, 8, 9, 10, 11, 13, 14, 15]
the others:       [2, 6, 12]</pre>

</details>

Thirteen of the sixteen networks learned the job. Seeds 2, 6 and 12 got stuck with an error between 0.16 and 0.21. In
each of them only one of the two nodes does any real work: the other one sends almost nothing. We'll compare the
thirteen good ones from here on. Keep in mind that with this recipe about one start in five fails.

Did they all learn to multiply in the same way? We could draw six curves for every network, but there is a sharper
question. The output is the sum of two parts, one from each node. Somewhere between the inputs and the output, a product
appears. **Which node makes it?**

You already have the tool. On the four corners of a rectangle, $\Delta f$ is 0 for everything that is only a sum of
curves, and $(x_1 - x_2)(y_1 - y_2)$ for the product. So apply $\Delta$ to the part that *one node* sends to the output.
Whatever is left comes from this node's share of the multiplying.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `product_share`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

`parts` is a function that takes points `[n, 2]` and returns what each node sends to the output, `[n, nodes]`. You get
two sets of random points, `p` and `q`. The pair `p[k] = (x1, y1)` and `q[k] = (x2, y2)` gives the opposite corners of
rectangle `k`.

1. Compute $\Delta$ of every node's part on every rectangle.
2. Compute the $\Delta$ that a perfect product would have.
3. Return for each node the slope of the best line through zero that predicts the first from the second:
   $\text{share} = \sum_k \Delta_k \cdot \text{true}_k \,/ \sum_k \text{true}_k^2$.

A node that computes the whole product gets 1. A node that only adds curves of `x` and `y` gets 0.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def product_share(
    parts: Callable[[Tensor], Float[Tensor, "n nodes"]], p: Float[Tensor, "n 2"], q: Float[Tensor, "n 2"]
) -> Float[Tensor, " nodes"]:
    """How much of x*y does each node compute? Measured on random rectangles with opposite corners p and q."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    p_then_q = t.stack([p[:, 0], q[:, 1]], dim=-1)
    q_then_p = t.stack([q[:, 0], p[:, 1]], dim=-1)
    delta = parts(p) - parts(p_then_q) - parts(q_then_p) + parts(q)
    true = (p[:, 0] - q[:, 0]) * (p[:, 1] - q[:, 1])
    return (delta * true[:, None]).sum(0) / (true**2).sum()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_product_share(product_share)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The two missing corners mix the points: one takes `x` from `p` and `y` from `q`, the other the reverse.
`t.stack([p[:, 0], q[:, 1]], dim=-1)` builds the first.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In a network that multiplies well, the shares of the two nodes add up to about 1. That much is fixed, because the parts
add up to the output. How they split it is not fixed at all. It could be 100 and 0, or 70 and 30, or 150 and −50.

We'll also measure an **ordinary network** with one hidden layer of 16 ReLU neurons, trained on the same job until its
error is as small. What a neuron sends to the output is again one part of a sum, so the same function works.

**Make a prediction first:** how will the networks with a small error split the product between their two nodes?

- All of them in the same way.
- Every network in its own way, with shares spread between 0 and 1.
- In a few fixed ways.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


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


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ordinary = train_curves(lambda: OrdinaryNet(16), times, range(4), price=0.0, steps=3000)
shares = t.stack([shares_of(net) for net in kans])
print("seed   error    node 1   node 2")
for seed in good:
    print(f"{seed:3d}  {kan_errors[seed]:7.4f}  {shares[seed, 0]:6.2f}   {shares[seed, 1]:6.2f}")
for seed, net in enumerate(ordinary):
    print(
        f"ordinary net {seed}: error {model_error(net, times, new_points):.4f}, shares {shares_of(net).sort(descending=True).values.numpy().round(2)}"
    )


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">seed   error    node 1   node 2
  0   0.0007    0.99     0.00
  1   0.0007   -0.00     1.00
  3   0.0003    1.00     0.00
  4   0.0001    0.50     0.50
  5   0.0044    0.99     0.00
  7   0.0006    1.00     0.00
  8   0.0001    0.50     0.50
  9   0.0155    0.73     0.22
 10   0.0014    0.51     0.48
 11   0.0004    1.00     0.00
 13   0.0058    0.45     0.53
 14   0.0013    0.99    -0.00
 15   0.0007    1.00    -0.00
ordinary net 0: error 0.0016, shares [ 0.19  0.15  0.14  0.13  0.11  0.11  0.07  0.05  0.02  0.02  0.    0.
  0.    0.    0.   -0.  ]
ordinary net 1: error 0.0027, shares [ 0.24  0.18  0.16  0.11  0.1   0.07  0.07  0.06  0.01  0.    0.    0.
  0.    0.   -0.   -0.  ]
ordinary net 2: error 0.0011, shares [ 0.17  0.16  0.12  0.12  0.1   0.08  0.07  0.05  0.04  0.04  0.04  0.02
  0.   -0.   -0.   -0.  ]
ordinary net 3: error 0.0033, shares [ 0.23  0.17  0.17  0.16  0.13  0.07  0.05  0.02  0.01  0.01  0.    0.
  0.    0.   -0.   -0.02]</pre>

</details>

Now look at what the nodes send to the output. Each square below shows a function of `x` (across) and `y` (up). Red is
positive, blue is negative.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]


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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/who_multiplies.png" width="1150">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

On the left, each row is one network. The first square is the whole output: high where `x` and `y` have the same sign,
low where they differ. The next two squares are what two of its nodes send. For the KANs these are all the nodes, so the
two squares add up to the first. For the ordinary network they are the two busiest of 16 neurons. On the right, each bar
is one network, and each block in a bar is one node. The bar at the bottom is the ordinary network.

The KANs were trained with a price on their curves and the ordinary network without a price. So the contrast between the
coloured bars and the grey one is mostly a contrast of price. The answer below comes back to this.
</details>

**Question:** the networks agree on every product. On what do they disagree? Write down the two formulas you see.

<details>
<summary>Answer</summary>

They disagree on the way to multiply.

- **Seed 0:** node 1 makes the whole product. Its part is the diagonal ridge $-\frac12(x-y)^2$. Node 2 sends the round
  bowl $\frac12(x^2+y^2)$, which contains no product at all.
- **Seed 4:** both nodes make half of it. One sends a valley along one diagonal, the other a ridge along the other
  diagonal: $xy = \frac14(x+y)^2 - \frac14(x-y)^2$.

Eight of the thirteen networks use the first recipe, four use the second, and one (seed 9) lies in between with 0.73 and
0.22. Both recipes are right, and the error on new points can't tell them apart. People have used the second one too:
before electronic calculators there were printed tables of "quarter squares", and you multiplied two numbers by looking
up two squares and subtracting.

The grey bar looks very different: many neurons each do a bit. Is that because this network has no curves? It also has more
neurons (16 against 2), and it trained without a price. So we ran a separate check outside this notebook: both kinds of
network with 16 nodes, with and without the price, four seeds each. We counted the nodes that have at least 2% of the
product.

| 16 nodes | without a price | with a price of 0.01 |
|---|---|---|
| ordinary network | 7 to 11 neurons, the busiest has 17 to 24% | 4 neurons, about a quarter each (19 to 31%) |
| KAN | 8 to 12 nodes, the busiest has 25 to 39% | 2 nodes, about half each (once 63 and 36%) |

Without a price, an ordinary network spreads the product over 7 to 11 of its 16 neurons, and a KAN with 16 nodes does
much the same. With the price, both shrink to a few parts with jobs you can name. In the KANs, one node sends roughly
$\frac14(x+y)^2$ and the other $-\frac14(x-y)^2$. In the ordinary networks, two neurons look at a sum close to $x+y$ and
two at
one close to $x-y$, one for each side, because a ReLU bends only once. So it is mostly the price that makes the picture
simple, not the curves. It wasn't free for the ordinary network: its error rose from about 0.002 to 0.015.

We repeated this with 32 more random starts (seeds 100 to 131). 25 of them learned the job: in 18 one node had at least
93% of the product,
in 6 both had about half, and one lay in between. How often each recipe turns up depends on details. When we trained on
200 points instead of 400, only one of twelve good networks split the product in half.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Cutting a node

Node 2 of the seed 0 network has a share of 0. It takes no part in the multiplying.

**Make a prediction first:** can you cut it without harm?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]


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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">seed   uncut   without node 1   without node 2
  0   0.0007         1.44             0.42
  4   0.0001         0.35             0.37</pre>

</details>

<details>
<summary>Answer</summary>

You can't. Without node 2, the error of the seed 0 network rises from almost 0 to 0.42. Node 1 makes the whole product,
but it makes the squares $-\frac12(x^2+y^2)$ along with it, and node 2 is the one that cleans them up. In the seed 4
network, both cuts do about the same damage.

A share of 0% means "computes no part of the product". It doesn't mean "not needed". When you measure what a part
contributes to one thing, you haven't yet measured whether the network can do without it.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - why these shares?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise. It needs no code.
> ```

Almost all shares are close to 1 and 0, or to ½ and ½. Find out why, using $\Delta$ and some school algebra.

1. Suppose the last curve of node 2 is a straight line. What is the share of node 2? And of node 1, if the network is right?
2. Suppose all four curves into the nodes are straight lines and both last curves are parabolas. Then node 1 sends
   $k(ax + by)^2$ and node 2 sends $-m(cx + dy)^2$, where all letters except $x$ and $y$ are fixed numbers (we leave out
   straight-line terms and constants). First multiply out node 1's part: which term gives its share? Then use that the
   sum of both parts must be $xy$, without any squares. Show that both shares have to be ½.
3. So what must be special about a network with shares like 0.73 and 0.22?

<details>
<summary>Answer</summary>

1. A straight line passes the sum on as it is, so node 2 sends $\phi_1(x) + \phi_2(y)$ and $\Delta = 0$. Its share is 0,
   and node 1 has to do everything.
2. Node 1 sends $ka^2x^2 + 2kab\,xy + kb^2y^2$. The squares have $\Delta = 0$, so its share is the number in front of
   $xy$, which is $2kab$. In the same way the share of node 2 is $-2mcd$. The squares must cancel in the sum:
   $ka^2 = mc^2$ and $kb^2 = md^2$. Multiply the left sides and the right sides: $(kab)^2 = (mcd)^2$. So the two shares
   have the same size. If they had opposite signs, they would add up to 0. They have to add up to 1, so both are ½.
3. It needs a node that bends *twice*: both the curves into it and the curve behind it. Such networks are possible, and
   there is a whole range of them. But we rarely found one. Why?

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Who chose these recipes?

There are many ways to write `x · y` with two nodes. Our networks found only a few. There are two suspects. It could be
the job: maybe these are simply the natural ways to multiply, and any training will find them. Or it could be the
training: we put a price on the curves (`price=1e-2`).

We can separate the two. Train the same 16 networks again, from the same starts and on the same points, with a price
that is ten times lower.

**Make a prediction first:** will the shares of the busier node still pile up at the same few values?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/price_and_recipes.png" width="750">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">price 0.01: 13 of 16 have an error below 0.02, median error of all 16: 0.0010
    share of the busier node: [0.5  0.5  0.51 0.53 0.73 0.99 0.99 0.99 1.   1.   1.   1.   1.  ]
price 0.001: 16 of 16 have an error below 0.02, median error of all 16: 0.0005
    share of the busier node: [0.5  0.5  0.5  0.56 0.61 0.67 0.72 0.83 0.88 0.91 0.95 1.   1.   1.
 1.   1.  ]</pre>

</details>

<details>
<summary>Answer</summary>

No. With the lower price the shares spread out: three networks at one half, five at 1.00, and eight anywhere in between.
These networks aren't worse. All 16 learned the job (13 of 16 before), and the median error is half as large.

So the two clean recipes are not simply "how one multiplies with two nodes". They are what's left when curves cost
something: the price makes the solutions in between rare. We paid for it, too, because three networks got stuck.

This is the same story as in Part 1. A price during training makes the network easier to read, and part of what you then
read was put there by the price.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## So what is the formula about?

A formula that you read from a KAN is a fact about **this network**. It tells you what the network computes, and also
what happens when you cut a node. That is a lot. For most networks we'd be glad to have it.

It is not a fact about multiplication, or about networks that multiply. Another start gave another formula that is just
as right. And the *kind* of formula depended on a price that we chose.

The same thing happens in networks that nobody designed to be readable. Zhong et al. trained small networks, among them
transformers, to add numbers modulo a prime, and looked at how they do it. Depending on details of the architecture and
the starting weights, the networks used one of two different algorithms, or several at once
([The Clock and the Pizza](https://arxiv.org/abs/2306.17844)). So before you write "the network discovered that ...",
train it again.

## Try it yourself

Here is one of the networks in between: seed 9 with the low price. Look at its curves and its formula. Then change
something. Which price gives you the cleanest formulas? What happens to seed 2, which got stuck, when you lower the
price? What does the network find for another target, such as `lambda x: times(x) + x[..., 0]`?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_seed = 9
my_price = 1e-3

my_net = train_curves(lambda: KAN(2, 2, 1), times, [my_seed], price=my_price)[0]
print("error", round(model_error(my_net, times, new_points), 4), "  shares", shares_of(my_net).numpy().round(2))
print("the formula explains", round(formula_fit(my_net, new_points)[0], 3), "of the variance of the network")
report_formula(my_net, f"seed {my_seed}, price {my_price}")
fig = utils.draw_curves(my_net, new_points, f"seed {my_seed}, price {my_price}")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/try_it.png" width="850">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>What we see for seed 9 with a price of 0.001</summary>

This network multiplies as well as the others: its error is 0.002. Its nodes share the product 27 to 72. Node 1 bends
its inputs and then bends the sum again, as you derived above. Multiplied out, the formula has 13 terms, and it explains
only 88% of what the network does. It is a KAN and you can plot every curve, but you wouldn't want to explain this
formula to anyone.
</details>

## Summary of 3️⃣

- Apply $\Delta$ to one node's part, and you get its share of the product.
- With the same error, some of our networks let one node do all the multiplying, and others split it in half. Without a
  price, an ordinary network spreads it over 7 to 11 of its 16 neurons, and so does a KAN with 16 nodes, more or
  less. With the price, both shrink to a few parts with jobs you can name.
- With a lower price on the curves, half of the networks landed somewhere between the two clean recipes. What you read
  depends on the start
  and on the price, not only on the job.
- A share of 0 doesn't mean that a node is not needed.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ The same rule as if-statements
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The third model you can read by design is the oldest: a **decision tree**. It asks questions like "is `x` below 0.3?"
until it arrives at a leaf, and each leaf holds one number. Anyone can follow it, without knowing what a curve or a node
is. In [16.3] you explained the output of a fitted tree after the fact, with TreeSHAP. Here the tree itself is the
explanation, so the question becomes how many leaves a reader can keep in mind.

We give a tree and a KAN the same job, a rule with three inputs of which one is useless:

$$\text{output} = x^2 + 0.5\,y \qquad (z \text{ is ignored})$$

## Growing a tree

We grow the tree from the top. Look at all possible questions, take the one that lowers the squared error the most,
split the rows into two groups, and repeat in each group. A split adds one leaf, and we charge a **price per leaf**: a
split has to lower the mean squared error over *all* rows by more than the price, or we stop there.

This is called **greedy**, because it takes the best next question and never looks two questions ahead. Solvers that
search for the best small tree exist (see the Bonus). They are slower.

A leaf is stored as `{"value": mean}`, and a split as
`{"feature": index, "threshold": number, "left": tree, "right": tree}`. Rows with a value *up to and including* the
threshold go left. We use NumPy in this part.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `best_split`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Try every feature and every threshold halfway between two neighbouring different values of that feature. Return
`(feature, threshold, gain)` for the best one, where the gain is the drop in the *sum* of squared errors when each side
predicts its own mean. If no split has a gain above `1e-12`, return `(None, None, 0.0)`. On a tie, keep the first one
you found (features in order, thresholds from low to high).
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def best_split(x: Float[np.ndarray, "rows features"], y: Float[np.ndarray, " rows"]) -> tuple:
    """The single question that lowers the sum of squared errors the most."""

    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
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
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_best_split(best_split)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`np.unique` returns the different values in order. The thresholds are the means of neighbours:
`(values[:-1] + values[1:]) / 2`.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `fit_tree`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Grow the tree by calling yourself on the two groups of rows. Stop and return a leaf when `max_depth` is 0, when no split
helps, or when the gain divided by `n_total` is not above `price`. `n_total` is the number of rows at the *top* of the
tree, so pass it on unchanged.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def fit_tree(
    x: Float[np.ndarray, "rows features"],
    y: Float[np.ndarray, " rows"],
    price: float,
    max_depth: int = 20,
    n_total: int | None = None,
) -> dict:
    """A greedy regression tree with a price per leaf."""
    n_total = len(y) if n_total is None else n_total
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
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
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_fit_tree(fit_tree)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Write the three reasons to stop first. Each returns the same leaf. What remains is one dictionary with two recursive calls.
</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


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


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]


def curve_and_line(x):
    """x^2 + y/2. The third input is ignored."""
    return x[..., 0] ** 2 + 0.5 * x[..., 1]


rows, new_rows = sample(200, 3, seed=10), sample(4000, 3, seed=11)
rows_np, new_np = rows.numpy(), new_rows.numpy()
small_tree = fit_tree(rows_np, curve_and_line(rows_np), price=0.01)
print(f"A tree with {count_leaves(small_tree)} leaves, fitted on 200 rows:")
print_tree(small_tree)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">A tree with 6 leaves, fitted on 200 rows:
    if y &lt;= -0.03:
        if x &lt;= -0.69:
            answer 0.51
        else:
            if x &lt;= 0.52:
                answer -0.14
            else:
                answer 0.37
    else:
        if x &lt;= -0.70:
            answer 0.97
        else:
            if x &lt;= 0.50:
                answer 0.37
            else:
                answer 0.81</pre>

</details>

You can check any answer of this tree by hand. Now lower the price step by step, so that the tree may grow, and compare
it with a one-layer KAN that is fitted on the same 200 rows. The KAN has three curves, one per input.

**Make a prediction first:** with a price of 0, the tree grows until it makes no error at all on the 200 rows. How many
leaves will it have? And who will be better on *new* rows, this tree or the KAN?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]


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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/tree_against_kan.png" width="1150">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">price    leaves   error on the 200 rows   error on new rows
0.02        2             0.6023                0.6243
0.01        6             0.1922                0.2513
0.003       9             0.1139                0.1825
0.001      14             0.0659                0.1500
0.0003     24             0.0311                0.1108
0.0001     46             0.0099                0.0829
0         200             0.0000                0.0673
KAN, 3 curves             0.0009                0.0013</pre>

</details>

<details>
<summary>Question: which of the two models is easier to read?</summary>

With a price of 0 the tree has 200 leaves, one for every row. It has memorised the table. (Our rows have no noise, so
this doesn't hurt. It just doesn't help much.) On new rows its error is 0.067, while the KAN's is 0.0013, about fifty
times smaller. And the KAN needs only three curves: a parabola for `x`,
a line for `y`, and a flat line for the useless `z`.

So here the KAN is easier to read *and* more accurate. But we chose the rule, and it happens to be a sum of curves,
which is exactly what one KAN layer can write down. That isn't a fair test of the two designs.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A rule with steps

Here is another rule on the same rows. The output is 1 if `x` is above 0.3 **and** `y` is above 0, and it is 0
otherwise. Rules like this are common: "give the discount if the customer is under 18 and the shop is open".

This time we also let a KAN with two layers try, so that it isn't limited to sums.

**Make a prediction first:** order the three models by their error on new rows: tree, one-layer KAN, two-layer KAN.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]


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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">tree with a price of 0: 3 leaves
    if x &lt;= 0.33:
        answer 0.00
    else:
        if y &lt;= -0.01:
            answer 0.00
        else:
            answer 1.00

relative error on new rows
tree            0.065
one-layer KAN   [0.469, 0.468, 0.468, 0.466] (4 seeds)
two-layer KAN   [0.165, 0.13, 0.166, 0.177] (4 seeds)</pre>

</details>

<details>
<summary>Answer</summary>

Now the tree wins, and it is the one you can read. Even without a price it stops at three leaves, because then every row
is right, and the three leaves *are* the rule. Its thresholds are a little off (0.33 instead of 0.3), since it can only
put them between two training rows. That is where its error of 0.065 comes from.

One KAN layer can't express "and": like the product, it is not a sum of curves. The two-layer KAN does better, with an
error between 0.13 and 0.18, but it has to imitate two sharp steps with smooth curves.

"Interpretable by design" always has a second half: *if the job has the shape that the design expects.*
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - which experiment supports which claim?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise. It needs no code.
> ```

Here are five sentences you could write in a report. For each one, name the experiment from this lesson that supports
it, or say why nothing here does.

1. "The neurons on the left of our picture form a module."
2. "The price on distance is what makes a network modular."
3. "This KAN multiplies by adding squares."
4. "The network discovered how multiplication works."
5. "KANs are more interpretable than decision trees."

<details>
<summary>Answer</summary>

1. **Only with a cut.** The left half was a module in some networks and not in others, and with the inputs in the order
   `a, c, b, d` it mostly wasn't. The cut test, with random groups next to it, decides.
2. **Not supported.** The sparse network had no price on distance, and its modules were about as clean. The distance
   made them visible.
3. **Supported, for the network you looked at.** The formula explains its output ($R^2$ of 1.00), and the parts of the
   two nodes are the squares you read. For another network you have to look again.
4. **Not supported.** Several recipes gave the same answers, and which ones we found depended on the price.
5. **Not supported.** The KAN won on the smooth rule and the tree won on the rule with steps. On the landscape, most of
   the KAN's curves had no name.
</details>

## Summary of 4️⃣

- A tree is readable as long as it is small. For a smooth rule, a small tree is quite wrong, and an exact one is a list
  of the training rows.
- Compare models on new rows. On the fitted rows, the tree with 200 leaves looked perfect.
- For a rule with steps it is the other way around: three leaves were the rule itself. Every design is readable for some
  jobs only. Ask which shape it expects.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 🎯 Held-out Quiz
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Five predictions about models you haven't trained. Each question changes one thing in a run you know. Spend about **25
minutes**: commit to an answer for each question and write one sentence that names a result from the lesson. Then score
yourself, and only then run the last cell, which trains the models.

An interval question earns 3 points for the right interval and nothing for any other. The ranking earns one point for
each pair in the right order. There are **15 points**.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. The square of a sum · Easy · 3 points

**From the lesson.** One layer of curves learned nothing of `x · y`. It ended with a relative error of about 1.

**This question changes** the target.

```diff
- def times(x): return x[..., 0] * x[..., 1]
+ def square_of_sum(x): return (x[..., 0] + x[..., 1]) ** 2
  train_curves(lambda: KAN(2, 1), square_of_sum, range(4), price=0.0, points=sample(2000, 2, seed=20))
```

What is the relative error on new points (median of 4 seeds)? You may use that for uniform inputs between −1 and 1 the
variance of $x^2$ is 4/45 and the variance of $x \cdot y$ is 1/9.

**a** below 0.05 · **b** 0.05 to 0.3 · **c** 0.3 to 0.55 · **d** 0.55 to 0.85 · **e** at least 0.85
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. One node, positive inputs · Hard · 3 points

**From the lesson.** Some of the 16 KANs got stuck with only one working node. Their relative error on `x · y` was
between 0.16 and 0.21.

**This question changes** the range of the inputs. Both factors now lie between 0.2 and 1, and the network has only
*one* node in the middle.

```diff
- train_curves(lambda: KAN(2, 2, 1), times, range(16))
+ def positive_times(x): return times(0.6 + 0.4 * x)
+ train_curves(lambda: KAN(2, 1, 1), positive_times, range(6), price=1e-3)
```

What is the relative error on new points (median of 6 seeds)?

**a** below 0.02 · **b** 0.02 to 0.08 · **c** 0.08 to 0.15 · **d** 0.15 to 0.4 · **e** at least 0.4
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. A shared step · Medium · 3 points

**From the lesson.** In the sparse networks, `find_group` found neurons that you can cut without harming the other output.

**This question changes** the second job. Now *both* outputs need `ab`. The factor keeps the size of output 2 as it was.

```diff
- return 3 * t.stack([a * b, c * d], dim=-1)
+ return 3 * t.stack([a * b, (a * b + c * d) / 2**0.5], dim=-1)
```

We train the sparse recipe with 6 seeds, find the group of output 1 as before, and cut it. What is the relative error of
output **2** after this cut (median)?

**a** below 0.1 · **b** 0.1 to 0.35 · **c** 0.35 to 0.7 · **d** 0.7 to 0.9 · **e** at least 0.9
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Four corners · Medium · 3 points

**From the lesson.** The greedy tree takes a split only if this *one* split lowers the error by more than the price.

**This question changes** the rows. FOUR has only the four corners of the square, with the product as the target. LOW
and HIGH have five rows, because the first corner is in the data twice.

```diff
+ corners = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
+ five = corners[[0, 1, 2, 3, 0]]
+ FOUR = fit_tree(corners, corners.prod(1), price=0.0,  max_depth=2)
+ LOW  = fit_tree(five,    five.prod(1),    price=0.02, max_depth=2)
+ HIGH = fit_tree(five,    five.prod(1),    price=0.03, max_depth=2)
```

Rank FOUR, LOW and HIGH by their number of leaves, fewest first. Use `<` and `=`, for example `LOW < FOUR = HIGH`.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. The price of one leaf · Hard · 3 points

**From the lesson.** A slightly higher price gave a slightly smaller tree and a slightly larger error.

**This question changes** what we compare: LOW and HIGH from Q4, whose prices differ by 0.01. We score both on the four
corners, each counted once.

What is the mean squared error of HIGH **minus** that of LOW? (Not divided by the variance.)

**a** below 0 · **b** 0 to 0.02 · **c** 0.02 to 0.2 · **d** 0.2 to 0.8 · **e** at least 0.8
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Your answers

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the
interval above it.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next cell contains the key and scores your answers. Fill in the cell above before scrolling down.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1. The square of a sum</summary>

**Answer d.** All four seeds end at about **0.74**.

**The mental model.** Multiply out: $(x + y)^2 = x^2 + y^2 + 2xy$. One layer can learn $x^2 + y^2$ perfectly and nothing
of $2xy$. The missing part has the variance $4 \cdot \frac19 = 0.44$, and the whole target has
$2 \cdot \frac{4}{45} + 0.44 = 0.62$. The ratio is 0.71. (On our 4,000 random test points it comes out as 0.74.)

If you chose e, you used "one layer can't multiply" as if it meant "one layer learns nothing". It learns everything that
is additive.
</details>

<details>
<summary>Reveal - Q2. One node, positive inputs</summary>

**Answer a.** The median is about **0.001**, and all six seeds are below 0.01.

**The mental model.** For positive numbers $x \cdot y = \exp(\log x + \log y)$: bend, add, bend. One node is enough.
(One layer alone already gets down to 0.07 on these inputs, because they aren't centred on 0.) On inputs around zero
this way is closed, because there is no logarithm of a negative number, and one node gets stuck at an
error of about 0.2. The curve from `x` that seed 0 learned agrees with $\log$ up to a factor and a shift ($R^2$ above
0.99).

If you chose d, you took the error of the stuck networks as the limit of one node. It is the limit of one node *on those
inputs*.
</details>

<details>
<summary>Reveal - Q3. A shared step</summary>

**Answer c.** The median is **0.52**.

**The mental model.** `ab` makes up half of the variance of output 2, so an output that loses `ab` has an error of about
0.5. This means that both outputs read the *same* neurons. If the network had built a second copy of `ab` for output 2,
the error would be near 0. A second copy costs weights, and weights have a price.

So the group is real, but "the module of output 1" is the wrong name for it. It is the module of `ab`.

If you chose a, you expected a module to belong to an output. If you chose e, you forgot that `cd` still arrives.
</details>

<details>
<summary>Reveal - Q4. Four corners</summary>

**Answer** `FOUR = HIGH < LOW`: one leaf, one leaf, four leaves.

**The mental model.** Every first split of the four corners gives two groups with one +1 and one −1. Both means are 0,
as before, so the gain is 0 and the greedy tree stops with a single leaf. It never learns that a second question would
make everything right. The repeated corner breaks the tie a little: now the first split gains 2/75 ≈ 0.027 per row. That
is above the price of LOW and below the price of HIGH.

If you put FOUR last, you described the tree that *exists*. Four leaves are enough for a perfect answer. The greedy
search doesn't find it.
</details>

<details>
<summary>Reveal - Q5. The price of one leaf</summary>

**Answer e.** The difference is **1.04**. LOW has four leaves and no error. HIGH always answers 0.2, the mean of its
five rows, and its error on the four corners is $1 + 0.2^2 = 1.04$.

**The mental model.** The second split is worth far more than the first. The price only has to stop the first one, and
the tree loses everything behind it.

If you chose b or c, you reported how much the *first* split is worth. The question asks for what is lost in the end.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this quiz tested

- A sum of curves catches the additive part of a target and misses the rest. You can calculate how much that is.
- What one node can compute depends on the range of the inputs, and on which curves are possible there.
- A module can be real and still be needed by two outputs.
- A greedy search can stop just before the step that matters.

### Try it yourself - reproduce one result

Compare an answer of 0.2 on the four corners with the same answer on the five rows. Which of the two errors does the
tree see while it grows?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for targets in (np.array([1.0, -1.0, -1.0, 1.0]), np.array([1.0, -1.0, -1.0, 1.0, 1.0])):
    print(len(targets), "rows: mean squared error of the answer 0.2 =", round(float(np.mean((targets - 0.2) ** 2)), 4))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The key runs

This cell trains the models of the quiz and checks the key.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]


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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1150">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

In the first three panels each dot is one seed, the black line is the median, and the dotted lines are the edges between
the answers a to e. In the last panel each bar is the error of one tree on the four corners, with its number of leaves
above it.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# ☆ Bonus
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Things to try

- **Outside the training range.** We trained on inputs between −1 and 1. Ask the network of seed 0 and its formula for
  1.5 · 1.5. Which one is closer to 2.25? Which one tells you what the network does? What does this say about the
  sentence "the formula *is* the network"?
- **More room.** Train `KAN(2, 3, 1)` on the product and measure the three shares. Does the third node stay idle, or do
  you find new recipes?
- **Predict a cut.** Read the formulas of two networks with different recipes. Use the formula of the first one to
  predict what the second one does after you cut its node 1. How far off are you, although both formulas are equal to
  `x · y`?
- **A better home for the inputs.** Let `tidy` move the
  inputs of the mixed-order network. Does the dashed line become a real border?
- **A smarter tree.** Change `best_split` so that it looks two questions ahead. On which targets does this pay?

## What this lesson doesn't show

Our models are tiny, and each one was trained on a job that we chose because we know the answer. A network with 12
neurons per layer splits into modules easily. We don't know from these runs how the same prices behave in a network with
millions of weights. Our KANs had only two nodes, and "often one node does everything" is a result for that size. With
16 nodes and the same
price, four more KANs also used just two nodes, but three of the four split the product about in half. Our list of names
has only two entries. We also left out steps of the original methods. BIMT raises its price in stages and checks only
the most
important neurons for swaps. The KAN paper refines the knots during training, removes unneeded nodes, and compares
curves with a longer list of functions.

A fair comparison with ordinary networks on real tasks is a different question. When Yu et al. gave both kinds of
networks the same number of parameters, ordinary networks did better on most tasks, and KANs did better on fitting
formulas.

## Further reading

-
[Liu, Gan and Tegmark, Seeing is Believing: Brain-Inspired Modular Training for Mechanistic Interpretability](https://arxiv.org/abs/2305.08746)
- [Liu et al., KAN: Kolmogorov-Arnold Networks](https://arxiv.org/abs/2404.19756), and the authors' library
  [pykan](https://github.com/KindXiaoming/pykan)
- [Yu, Yu and Wang, KAN or MLP: A Fairer Comparison](https://arxiv.org/abs/2407.16674)
-
[Zhong et al., The Clock and the Pizza: Two Stories in Mechanistic Explanation of Neural Networks](https://arxiv.org/abs/2306.17844)
- [Gao et al., Weight-sparse transformers have interpretable circuits](https://arxiv.org/abs/2511.13653)
-
[Hu, Rudin and Seltzer, Optimal Sparse Decision Trees](https://proceedings.neurips.cc/paper/2019/hash/ac52c626afc10d4075708ac4c778ddfc-Abstract.html),
  and
  [Lin et al., Generalized and Scalable Optimal Sparse Decision Trees](https://proceedings.mlr.press/v119/lin20g.html):
  trees with a price per leaf that are proven to be the best ones
'''
