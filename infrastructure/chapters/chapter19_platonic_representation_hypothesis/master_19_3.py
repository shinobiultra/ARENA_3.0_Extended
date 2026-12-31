# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "One table, many observers", "icon": "1-circle-fill", "subtitle": "(30%)"},
    {"title": "Two observers, two samples", "icon": "2-circle-fill", "subtitle": "(35%)"},
    {"title": "Good views, bad views, and transfer", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [19.3] Proving and Improving the Platonic Representation Hypothesis with JEPAs
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-15-3.png" width="350">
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
Two observers study the same small town of 24 houses. One sees photographs, the other reads descriptions. Neither is told which houses belong together. Each only gets a pile of pairs that go together:

> house 3 with house 5, house 14 with house 12, house 2 with house 9, house 20 with house 23, ...

Each observer must give every house a number, so that houses that are often paired get similar numbers. The two observers get *different* piles, 10,000 pairs each, but both piles come from the same town.

**Will they end up with the same numbers?** And if they don't, will a bigger pile fix it? Three answers are possible:

- Yes. More pairs bring any two observers together, at about the same speed in every town.
- Yes, but some towns need far more pairs than others.
- Not always. There are towns where two observers disagree however many pairs they see.

This is a small version of a big question.
The *Platonic Representation Hypothesis* says that models trained on different kinds of data end up with the same picture of the world. [Balestriero and LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs*](https://arxiv.org/abs/2610.39302) prove a version of it for joint-embedding predictive architectures (JEPAs), models that learn by pulling the embeddings of related observations together.
Their proof has conditions, and here you can see each condition work or fail.

The town is a toy, and that is its strength: it's so small that we can write down every pair, compute the best possible embedding exactly, and check each step of the argument against observers that were trained from scratch.

In this section you will:

- train several observers on one table of pairs and compare what they learned
- derive the best embedding from the JEPA loss, one small step at a time
- draw 50 observers with 50 different samples as needles on a compass, and find out what sets their direction
- copy a few numbers from one observer to another to test your explanation
- compare the measured disagreement with the paper's bound (Eq. 3), then try to make the bound tight
- find out what happens when two views share a nuisance such as the background
- let an observer of photographs meet an observer of descriptions, and find out what more data can and can't repair.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [19.1] Measuring Convergence: Kernels, CKA and Mutual Neighbours, [14.1] I-JEPA from Scratch, [14.4] The JEPA Family and [0.7] Foundations Toolkit (Part 4).

Start with [the agreement measures](../../../chapter19_platonic_representation_hypothesis/exercises/part1_measuring_convergence/19.1_Measuring_Convergence_Kernels_CKA_and_Mutual_Neighbours_exercises.ipynb).
Recall what the predictor in [I-JEPA](../../../chapter14_jepa_world_models/exercises/part1_ijepa_from_scratch/14.1_I-JEPA_from_Scratch_exercises.ipynb) receives, then compare [the objectives in the JEPA family](../../../chapter14_jepa_world_models/exercises/part4_jepa_family/14.4_The_JEPA_Family_exercises.ipynb).
For the alignment fit, review [least squares](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).

In 19.1 you measured *whether* two representations agree. Here you'll ask *when they must*. You need eigenvectors, and $\cos$ and $\sin$ of a double angle. We recall both when they come up.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ One table, many observers

Several observers read exactly the same table of pairs and differ only in their random start. You'll look at what they learned, then derive which embedding the loss prefers and when it has a choice.

> ##### Learning Objectives
>
> - Read a table of positive pairs as a weighted graph, and a JEPA loss as a price for cutting it
> - Implement the prediction loss, the normalised pair operator and the spectral embedding
> - Derive which embeddings reach the lowest loss, and check the derivation on trained observers
> - Implement a weighted Procrustes fit and the error that is left after it

### 2️⃣ Two observers, two samples

Now each observer gets its own sample of pairs. You'll measure how far their embeddings turn apart, explain the turn with a small geometric picture, and test the explanation by intervening on the tables.

> ##### Learning Objectives
>
> - Measure the direction of an observer in the plane of two competing splits
> - Derive that direction from a few pair counts, without computing an eigenvector
> - Test the explanation by patching part of one observer's table into another's, with controls
> - Implement the paper's Eq. 3 and compare it with random and with designed changes

### 3️⃣ Good views and bad views

Two views can share useful information, or a nuisance like the background. You'll measure how much of an embedding is nuisance, find out what this costs when a second modality comes in, and fit the rotation between two observers from a few shared examples.

> ##### Learning Objectives
>
> - Implement the share of an embedding explained by a label (nuisance or house)
> - Derive and compute the error between two modalities whose nuisances are independent
> - Compare good and bad views at different amounts of data
> - Fit a rotation on a few anchors, test it on all other states against shuffled pairs, and find out what limits it

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. You'll predict each result, write down why, then see what happened.

> ##### Learning Objectives
>
> - Predict how far two observers end up apart when the town, the samples or the number of directions change
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Read the paper's experiments on real images and captions against your toy results. Which assumptions survive in a trained encoder?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Everything runs on a CPU, in about a minute for the whole notebook. There are no downloads and no GPU is used. Treat the difficulty ratings and time estimates as relative.
'''


# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from IPython import get_ipython
from torch import Tensor

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "chapter19_platonic_representation_hypothesis").exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter19_platonic_representation_hypothesis.exercises.part3_prh_with_jepas import tests, utils
from chapter19_platonic_representation_hypothesis.exercises.part3_prh_with_jepas.utils import (
    N_STATES, NARROW_TILT, TIED_TILT, WIDE_TILT, make_generator,
)

if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")
    run_started = time.perf_counter()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ One table, many observers
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The town

Our town has $S=24$ **houses** (the paper says *states* of the world). They form four neighbourhoods A, B, C and D around a ring, six houses in each: houses 0 to 5 are A, 6 to 11 are B, and so on.
A photograph and a description of a house look very different, but we assume that each gives away which house it shows. The paper calls this an *injective rendering*. An observer without other limits can then learn any table "house → embedding", whatever kind of data it sees.

What does it mean that two houses go together? We write it down as a table of weights. In our first town:

- two different houses of the same neighbourhood: weight 1
- A with B, and C with D: weight 0.125
- B with C, and D with A: weight 0.075
- opposite neighbourhoods, A with C and B with D: weight 0.05
- a house with itself: never.

House 0 has five neighbours of weight 1 and six houses in each other group. Its weights add up to $5 + 6\,(0.125+0.075+0.05) = 6.5$. Every other house has the same total.

Divide the whole table by $24 \cdot 6.5 = 156$ and you get probabilities that sum to 1. We call this table $\Pi$. $\Pi[z, z']$ is the probability that a **positive pair** (a pair that goes together) is $(z, z')$.
For instance, $(0, 6)$ has probability $0.125/156$. The table is symmetric, and its row sums $p(z) = \sum_{z'}\Pi[z,z']$ say how often each house appears. They are called the **marginal**. Here $p(z)=1/24$ for every house.

Run the cell to look at the town. The rest of the lesson is about this picture.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

town_1 = utils.ring_world(tilt=0.25)  # A-B and C-D links have weight 0.1 * (1 + tilt), B-C and D-A links 0.1 * (1 - tilt)
town_2 = utils.ring_world(tilt=0.0)
print("town 1, weights of house 0 with houses 1, 6, 12, 18:", [round(156 * float(town_1[0, z]), 3) for z in (1, 6, 12, 18)])
print("town 2, weights of house 0 with houses 1, 6, 12, 18:", [round(156 * float(town_2[0, z]), 3) for z in (1, 6, 12, 18)])
utils.plot_world(town_1)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/world.png" width="850">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">town 1, weights of house 0 with houses 1, 6, 12, 18: [1.0, 0.125, 0.05, 0.075]
town 2, weights of house 0 with houses 1, 6, 12, 18: [1.0, 0.1, 0.05, 0.1]</pre>

</details>

Town 2 differs in one detail: all four links around the ring have the same weight, 0.1.

## What a JEPA wants from this table

A **JEPA** gives every house $z$ an embedding $\Phi(z)$ and wants the two members of a positive pair to be close:

$$\mathcal{L}(\Phi) = \sum_{z, z'} \Pi[z, z']\,\|\Phi(z) - \Phi(z')\|^2.$$

This is the simplest JEPA. Its predictor is the identity (it changes nothing), and both members of a pair use the same encoder. There is a cheap way to win: give every house the same embedding. Then the loss is 0 and nothing has been learned. This is called **collapse**.
To rule it out, we ask for a **whitened** embedding. For an embedding with a single number per house, that means: the numbers have mean 0 and mean square 1.

**A small example, by hand.** Give every house in A and B the number $+1$ and every house in C and D the number $-1$. The mean is 0 and the mean square is 1, so this is allowed. Two houses on the same side have squared distance 0. Two houses on different sides have squared distance $2^2=4$. So

$$\mathcal{L} = 4 \times \text{(share of the pairs that cross from one side to the other)}.$$

For such a labelling the JEPA loss is a price for cutting pairs apart. The learner looks for a balanced way to cut the town that separates as few pairs as possible.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the price of an embedding

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

First by hand: in town 1, what is the loss of the split AB | CD (the $\pm1$ example above)? And of the split BC | DA? Use the weights of house 0. Every house has the same total weight, so one house is enough.

Then implement `population_prediction_loss(Phi1, Phi2, Pi)`, which returns $\sum_{z,z'}\Pi[z,z']\,\|\Phi_1(z) - \Phi_2(z')\|^2$ for two embeddings of shape `[S, k]`. In this lesson we pass the same table twice. "Population" means that it uses the exact probabilities, not a sample.
Return a scalar tensor with its gradient intact: we'll train observers with your function.

<details><summary>Hint</summary>

Which axes are the two houses, and which axis should disappear when you square and sum the differences? `t.cdist` gives all distances between the rows of two tables. Converting the loss to a Python float breaks autograd.

</details>

<details><summary>Answer - the two splits by hand</summary>

AB | CD separates house 0 from the houses in C and D. Their weights are $6\,(0.05+0.075)=0.75$ out of $6.5$, so 11.5% of the pairs cross, and the loss is $4\cdot0.115=0.46$.
BC | DA separates house 0 from B and C: $6\,(0.125+0.05)=1.05$ out of $6.5$, or 16.2%, and the loss is $0.65$. Town 1 prefers AB | CD.

</details>

<details><summary>Expected output</summary>

All tests in `test_population_prediction_loss` passed!

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def population_prediction_loss(Phi1: Tensor, Phi2: Tensor, Pi: Tensor) -> Tensor:
    """The JEPA population loss with an identity predictor: `sum_{z,z'} Pi[z,z'] |Phi1(z) - Phi2(z')|^2`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    d2 = t.cdist(Phi1.double(), Phi2.double()).square()
    return (Pi.double() * d2).sum()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_population_prediction_loss(population_prediction_loss)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Four observers of the same table

Now train some observers. Each one is a list of 24 numbers, one per house. It starts at random and follows the gradient of **your** loss until the loss stops falling (`utils.train_jepa` whitens the numbers, evaluates your loss and takes an L-BFGS step).
The four observers of a town read the same table $\Pi$. Only their random start differs.

The plot shows the town once per observer. The colour of a house is the number that the observer gave it. Flipping all signs changes nothing about the loss, so we flip each observer until house 0 is positive.

**Make a prediction first:** will the four observers of town 1 learn the same colouring? And the four observers of town 2?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rings = {}
for name, Pi in [("town 1", town_1), ("town 2", town_2)]:
    observers = [utils.train_jepa(Pi, 1, seed, population_prediction_loss) for seed in range(4)]
    rings[name] = [(Phi, float(population_prediction_loss(Phi, Phi, Pi))) for Phi in observers]
    for seed, (Phi, loss) in enumerate(rings[name]):
        numbers = Phi[:, 0] * Phi[0, 0].sign()
        print(f"{name}, start {seed}: loss {loss:.6f}, numbers of houses 0, 6, 12, 18 (one per group): {[round(float(numbers[z]), 2) for z in (0, 6, 12, 18)]}")
utils.plot_rings(rings)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/rings.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">town 1, start 0: loss 0.461538, numbers of houses 0, 6, 12, 18 (one per group): [1.0, 1.0, -1.0, -1.0]
town 1, start 1: loss 0.461538, numbers of houses 0, 6, 12, 18 (one per group): [1.0, 1.0, -1.0, -1.0]
town 1, start 2: loss 0.461538, numbers of houses 0, 6, 12, 18 (one per group): [1.0, 1.0, -1.0, -1.0]
town 1, start 3: loss 0.461538, numbers of houses 0, 6, 12, 18 (one per group): [1.0, 1.0, -1.0, -1.0]
town 2, start 0: loss 0.553846, numbers of houses 0, 6, 12, 18 (one per group): [1.33, -0.47, -1.33, 0.47]
town 2, start 1: loss 0.553846, numbers of houses 0, 6, 12, 18 (one per group): [1.13, -0.85, -1.13, 0.85]
town 2, start 2: loss 0.553846, numbers of houses 0, 6, 12, 18 (one per group): [1.35, 0.44, -1.35, -0.44]
town 2, start 3: loss 0.553846, numbers of houses 0, 6, 12, 18 (one per group): [0.07, 1.41, -0.07, -1.41]</pre>

</details>

The observers of town 2 read the same table. Is one of them simply badly trained?

<details><summary>Answer</summary>

No. All four reach the same loss to six decimals, 0.553846. In town 2 the four links around the ring are equally strong, so AB | CD and BC | DA cut the same number of pairs. By hand: $6\,(0.05+0.1)/6.5=13.8\%$ of the pairs, a loss of $4\cdot0.138=0.554$ for both.

But look closer. The observers of town 2 didn't pick one of these two splits. Most give the four groups four different numbers, a *mixture* of the two splits, and the mixtures have the same loss too. In town 1 no observer did that.
Why is a mixture free in one town and not in the other? That's what the derivation below explains.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which embeddings win? Steps 1 and 2

We now look for *all* embeddings with the lowest loss. There are four short steps. Each has a check that you run.

In general an embedding has $k$ numbers per house, so $\Phi$ is a table of shape $[S, k]$. **Whitened** then means $\mathbb{E}_p[\Phi]=0$ (each column has mean 0) and $\mathbb{E}_p[\Phi\Phi^\top]=I_k$ (each column has mean square 1, and no two columns repeat each other). $\mathbb{E}_p$ is an average over houses with weights $p$.

**Step 1: low loss means high agreement.** Expand the square: $\|\Phi(z)-\Phi(z')\|^2 = \|\Phi(z)\|^2 + \|\Phi(z')\|^2 - 2\,\Phi(z)\cdot\Phi(z')$. Average over the pairs.
The first two terms each depend on one house only. Summing $\Pi[z,z']$ over $z'$ gives $p(z)$, so their average over pairs is just an average over houses: the mean squared length of an embedding. Each of the $k$ columns has mean square 1, so this is $k$ for each of the two terms, $2k$ together. So

$$\mathcal{L}(\Phi) = 2k - 2\sum_{z,z'}\Pi[z,z']\,\Phi(z)\cdot\Phi(z').$$

The sum is the **score**: how much the two members of a pair point the same way. The lowest loss is the highest score. For the $\pm1$ split, the score is (share of pairs on the same side) minus (share that cross).

**Step 2: make all houses count the same.** The conditions "mean 0" and "mean square 1" contain the weights $p$, which is awkward when houses are not equally common. So we move the weights from the conditions into the table. Take one column of $\Phi$, set $u(z)=\sqrt{p(z)}\,\Phi(z)$ and

$$K[z,z'] = \frac{\Pi[z,z']}{\sqrt{p(z)\,p(z')}}.$$

Then the score is $\sum_{z,z'} K[z,z']\,u(z)\,u(z')$, or $u^\top K u$. "Mean square 1" becomes "$u$ has length 1", and "mean 0" becomes "$u$ is at a right angle to the vector $\sqrt{p}$", because $\sum_z p\,\Phi=\sum_z\sqrt p\cdot\sqrt p\,\Phi=\sqrt p\cdot u$.

With $k$ numbers per house, do this for each column and add up the $k$ scores. Whitening then says: the $k$ vectors $u_1,\dots,u_k$ have length 1, and they are at right angles to each other and to $\sqrt p$.

In our town $p=1/24$ everywhere, so $K$ is just $24\,\Pi$, but the worlds in Part 3 have rare and common states.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the normalised pair operator

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `normalized_pair_operator(Pi)`, which returns $K$ in float64: `K[i, j] = Pi[i, j] / sqrt(p[i] * p[j])`.

We give you `validate_positive_kernel`. It checks that `Pi` really is a table of pair probabilities (symmetric, no negative entries, sum 1, no house that never appears), raises a `ValueError` if not, and returns the marginal `p`. Call it first.

<details><summary>Hint</summary>

One factor scales the rows and one scales the columns. Which axis needs a singleton dimension in each case?

</details>

<details><summary>Expected output</summary>

All tests in `test_normalized_pair_operator` passed!

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def validate_positive_kernel(Pi: Tensor, atol: float = 1e-8) -> Tensor:
    """Check that `Pi` is a joint distribution over positive pairs and return its marginal `p = Pi.sum(1)`."""
    if Pi.ndim != 2 or Pi.shape[0] != Pi.shape[1]:
        raise ValueError(f"Pi must be a square matrix, got shape {tuple(Pi.shape)}")
    Pi = Pi.double()
    if not t.isfinite(Pi).all():
        raise ValueError("Pi has non-finite entries")
    if (Pi < 0).any():
        raise ValueError("Pi has negative entries")
    if not t.allclose(Pi, Pi.T, atol=atol, rtol=0):
        raise ValueError("Pi is not symmetric: a positive pair (z, z') must be as likely as (z', z)")
    if abs(float(Pi.sum()) - 1.0) > atol:
        raise ValueError(f"Pi's entries must sum to 1, got {float(Pi.sum()):.6f}")
    p = Pi.sum(1)
    if (p <= 0).any():
        raise ValueError("some state has zero marginal probability")
    return p


def normalized_pair_operator(Pi: Tensor) -> Tensor:
    """`K = D^{-1/2} Pi D^{-1/2}` with `D = diag(p)`: the pair table with the frequency of the houses divided out."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    p = validate_positive_kernel(Pi)
    s = p.rsqrt()
    return Pi.double() * s[:, None] * s[None, :]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_normalized_pair_operator(normalized_pair_operator)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Step 3: the best directions are eigenvectors

> **The one fact from linear algebra we need.** A symmetric matrix $K$ stretches space along directions at right angles to each other, its *eigenvectors* $v_i$. The stretch factors are its *eigenvalues* $\mu_i$. For a vector $u$ of length 1, the score $u^\top K u$ is a weighted average of the $\mu_i$. The weights are $u$'s squared coordinates along the $v_i$.
>
> Toy: $K = \text{diag}(0.9, 0.5, 0.1)$. The vector $(1, 0, 0)$ scores 0.9. The vector $(0.8, 0.6, 0)$ scores $0.64 \cdot 0.9 + 0.36 \cdot 0.5 = 0.756$. An average can't beat its largest member, so the best single vector is the top eigenvector.
>
> For *two* vectors at right angles, the best total is $0.9+0.5=1.4$, from the first two axes. The pair $(0.8, 0.6, 0)$ and $(-0.6, 0.8, 0)$ also totals $0.756+0.644=1.4$: it is the same plane, turned. A pair that leaves the plane, such as axes 1 and 3, gets only 1.0.
>
> The same holds for $k$ vectors at right angles. Their squared coordinates along any one axis add up to at most 1, so no axis can be used more than once in total. The best total therefore uses the first $k$ axes once each. (This is the *Ky Fan principle*.)
>
> Go deeper: [0.7 Foundations Toolkit, Part 2](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).

Sort the eigenvalues of our $K$ from large to small, $\mu_0 \ge \mu_1 \ge \mu_2 \ge \dots$. The first one is special. The vector $\sqrt{p}$ is an eigenvector with eigenvalue $\mu_0 = 1$, the largest possible. It stands for "give every house the same number", which is collapse. Whitening forbids it: $u$ must be at a right angle to $\sqrt{p}$.
So the best allowed $u$ is the *next* eigenvector, $v_1$. With $k$ numbers per house, the best choice is $v_1, \dots, v_k$. Undo step 2 by dividing by $\sqrt{p}$:

$$\Phi(z) = \frac{\big(v_1(z), \dots, v_k(z)\big)}{\sqrt{p(z)}}, \qquad \mathcal{L}_{\min} = 2k - 2\sum_{i=1}^k\mu_i = 2\sum_{i=1}^k (1-\mu_i).$$

This is called the **spectral embedding**. No training is needed: one call to an eigensolver gives the best possible observer.

<details><summary>Help - why is 1 the largest eigenvalue?</summary>

First, $\sqrt{p}$ is an eigenvector: row $z$ of $K\sqrt{p}$ is $\sum_{z'}\Pi[z,z']\sqrt{p(z')}/\sqrt{p(z)p(z')} = p(z)/\sqrt{p(z)} = \sqrt{p(z)}$. So its eigenvalue is 1.
Second, by step 1 every $u$ of length 1 has a loss of $2-2\,u^\top K u$ (the expansion needs only the mean square, not the mean). A loss is a sum of squares and can't be negative, so no score exceeds 1.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the spectral embedding

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `spectral_embedding(Pi, k)`, which returns `(Phi, mu)`: the `[S, k]` embedding $\Phi = (v_1, \dots, v_k)/\sqrt{p}$ and **all** eigenvalues of $K$ from large to small, so `mu[0]` is 1.

- Drop the constant direction. Column `j` of `Phi` belongs to `mu[j + 1]`.
- An eigenvector can point either way. Fix the sign of each column so that its entry with the largest absolute value is positive (the first one if several are equally large).
- Raise a `ValueError` if `k` is not in `1..S-1`, or if `mu[1]` is within `1e-9` of 1. In that case the graph falls into separate pieces, and the constant direction is no longer the only one with eigenvalue 1.

<details><summary>Hint</summary>

`t.linalg.eigh` returns eigenvalues from small to large, and the eigenvectors are the *columns* of its second output. Which axis do you have to reverse? The factor $1/\sqrt{p}$ acts on the rows. For the signs, use `argmax` on absolute values and look up the original entries.

</details>

<details><summary>Expected output</summary>

All tests in `test_spectral_embedding` passed!

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def spectral_embedding(Pi: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """The best whitened embedding `Phi = (v_1, ..., v_k) / sqrt(p)` and all eigenvalues of K, descending (`mu_0 = 1` first).

    The constant direction `v_0 = sqrt(p)` is dropped. Each column's sign is fixed (largest entry positive).
    """
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    K = normalized_pair_operator(Pi)
    n = K.shape[0]
    if not 1 <= k < n:
        raise ValueError(f"need 1 <= k < {n}, got k = {k}")
    mu, V = t.linalg.eigh(K)
    mu, V = mu.flip(0), V.flip(1)  # descending
    if float(mu[1]) >= 1 - 1e-9:
        raise ValueError("cannot isolate the constant direction: check for disconnected components")
    p = Pi.double().sum(1)
    Phi = V[:, 1 : k + 1] / p.sqrt()[:, None]
    signs = t.sign(Phi.gather(0, Phi.abs().argmax(0, keepdim=True)))
    return Phi * signs, mu
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_spectral_embedding(spectral_embedding)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Does the formula agree with the training runs? The next cell compares the lowest loss from the formula, $2(1-\mu_1)$, with the loss that the trained observers reached. They never saw an eigenvector. It also prints the first four eigenvalues of both towns.

**Make a prediction first:** you know the loss of each split in both towns. What should be special about the eigenvalues of town 2?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for name, Pi in [("town 1", town_1), ("town 2", town_2)]:
    _, mu = spectral_embedding(Pi, 1)
    trained = [loss for _, loss in rings[name]]
    print(f"{name}: mu_0 to mu_3 = {[round(float(m), 4) for m in mu[:4]]}   2 (1 - mu_1) = {float(2 * (1 - mu[1])):.6f}   trained losses {min(trained):.6f} to {max(trained):.6f}")
print(f"collapsed embedding, every house at 0: loss {float(population_prediction_loss(t.zeros(N_STATES, 1), t.zeros(N_STATES, 1), town_1)):.6f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">town 1: mu_0 to mu_3 = [1.0, 0.7692, 0.6769, 0.6308]   2 (1 - mu_1) = 0.461538   trained losses 0.461538 to 0.461538
town 2: mu_0 to mu_3 = [1.0, 0.7231, 0.7231, 0.6308]   2 (1 - mu_1) = 0.553846   trained losses 0.553846 to 0.553846
collapsed embedding, every house at 0: loss 0.000000</pre>

</details>

The collapsed embedding has a lower loss than the "lowest loss" of our formula. How can the formula be right?

<details><summary>Answer</summary>

The formula gives the lowest loss among **whitened** embeddings. The collapsed one breaks the rule "mean square 1". Without that rule it would win, in any town. That's why JEPAs need whitening or another way to prevent collapse.

And town 2: both splits are eigenvectors of $K$. Every house has the same links to its own side of a split and the same links across, so multiplying a split by $K$ gives the same split back, only shorter.
By step 1 its eigenvalue is 1 minus half its loss. The two losses are equal, so $\mu_1=\mu_2$. This is called a **tie**. In town 1, $\mu_1$ is larger by 0.092. This difference is the **eigengap**.

</details>

## Step 4: when is the winner unique?

Take one number per house ($k=1$) and mix the first two eigenvectors: $u = \cos\theta\,v_1 + \sin\theta\,v_2$. For every angle $\theta$ this has length 1, so it is allowed. By the fact above, its score is the weighted average

$$\cos^2\!\theta\;\mu_1 + \sin^2\!\theta\;\mu_2.$$

- If $\mu_1 > \mu_2$, the average is highest at $\theta=0$. The winner is $v_1$ (or $-v_1$), and nothing else. Mixing in $v_3, v_4, \dots$ only lowers the average further.
- If $\mu_1 = \mu_2$, the average is the same for **every** $\theta$. Every mixture of the two splits is a winner. These are the different colourings of town 2.

With $k$ numbers per house the argument is the same. If there is an eigengap right below the directions that we keep, $\mu_k>\mu_{k+1}$, the winner is one definite $k$-dimensional subspace. *Inside* it we may still turn the axes, because that changes no distance and so no loss.
So any two winners satisfy $\Phi_1(z) = Q\,\Phi_2(z)$ for one orthogonal matrix $Q$. We'll call $Q$ a "rotation", even if it includes a reflection. For $k=1$ it is just a sign. This is [Proposition 1](https://arxiv.org/pdf/2610.39302#page=3) of the paper.

**Theorem 1**, the paper's platonic result, follows at once. An observer of photographs and an observer of descriptions with the *same* table $\Pi$ solve the same problem. If the winner is unique up to a rotation, they must agree up to a rotation.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the rotation between two observers

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

To compare two observers, first turn one of them as well as possible, then measure what is left. Implement two functions.

`weighted_procrustes(Phi1, Phi2, p)` returns the orthogonal `[k, k]` matrix `Q` that minimises $\sum_z p(z)\,\|\Phi_1(z) - Q\,\Phi_2(z)\|^2$. With houses as rows, that is `Phi1 ~ Phi2 @ Q.T`. You met orthogonal Procrustes in [19.1] and [11.2]. The only change is the weights: a house that appears more often counts more.

`misalignment(Phi1, Phi2, p)` returns the error that is left, as a float: $\big(\sum_z p(z)\,\|\Phi_1(z) - Q\,\Phi_2(z)\|^2\big)^{1/2}$ with the best $Q$. It is a root-mean-square (RMS) error over houses.

<details><summary>Hint</summary>

What can you multiply each row by, so that the weighted problem becomes the plain one from 11.2? Which matrix did you take the SVD of there?

If you aren't sure whether you have $Q$ or $Q^\top$, build a case where you know the answer: `Phi1 = Phi2 @ Q0.T` for some rotation `Q0`.

For the error, sum over the $k$ coordinates before you weight the houses.

</details>

<details><summary>Expected output</summary>

All tests in `test_weighted_procrustes` passed!
All tests in `test_misalignment` passed!

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def weighted_procrustes(Phi1: Tensor, Phi2: Tensor, p: Tensor) -> Tensor:
    """`Q` in O(k) minimising `sum_z p(z) |Phi1(z) - Q Phi2(z)|^2` (rows are states, so `Phi1 ~ Phi2 @ Q.T`)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    w = p.double().sqrt()[:, None]
    U, _, Vh = t.linalg.svd((w * Phi2.double()).T @ (w * Phi1.double()))
    return (U @ Vh).T
    # END SOLUTION


def misalignment(Phi1: Tensor, Phi2: Tensor, p: Tensor) -> float:
    """The p-weighted RMS distance between two embeddings after the best rotation of the second one."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    Q = weighted_procrustes(Phi1, Phi2, p)
    return float((p.double() * (Phi1.double() - Phi2.double() @ Q.T).square().sum(1)).sum().sqrt())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_weighted_procrustes(weighted_procrustes)
    tests.test_misalignment(misalignment)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
You can now put a number on the difference between two observers. But is an error of 0.5 small or large? Before we quote this number, let's find its scale.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - how bad can it get? (no code)

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

1. Two whitened embeddings with one number per house: show that the error after the best sign can never exceed $\sqrt{2}\approx1.41$. When does it reach $\sqrt2$?
2. Let the two embeddings be mixtures of the same two splits, $\cos\alpha\,s_1+\sin\alpha\,s_2$ and $\cos\beta\,s_1+\sin\beta\,s_2$, where the splits $s_1$ and $s_2$ are whitened. Show that the error is $2\sin(d/2)$, where $d$ (between 0° and 90°) is the angle between the two lines.
3. If both angles are completely random, $d$ is equally likely to be anything from 0° to 90°. What error is in the middle (the median)?

<details><summary>Hint</summary>

Expand $\mathbb{E}_p(\Phi_1\mp\Phi_2)^2$. Two of the three terms are fixed. What does the sign do to the third one? For part 2 you need $\cos\alpha\cos\beta+\sin\alpha\sin\beta=\cos(\alpha-\beta)$ and $1-\cos d = 2\sin^2(d/2)$.

</details>

<details><summary>Solution</summary>

1. $\mathbb{E}_p(\Phi_1\mp\Phi_2)^2 = 1 + 1 \mp 2\,\mathbb{E}_p[\Phi_1\Phi_2]$. We pick the sign that makes the last term negative or zero, so the squared error is $2-2\,|\mathbb{E}_p[\Phi_1\Phi_2]|\le 2$. It is exactly 2 when the two embeddings are uncorrelated, for example AB | CD against BC | DA. For $k$ numbers per house the same argument gives $\sqrt{2k}$.
2. $\mathbb{E}_p[\Phi_1\Phi_2]=\cos\alpha\cos\beta+\sin\alpha\sin\beta=\cos(\alpha-\beta)$, because $s_1$ and $s_2$ have mean square 1 and are uncorrelated. (They agree on A and C and differ on B and D, so their product is 0 on average.) The best sign turns this into $\cos d$. The error is $\sqrt{2-2\cos d}=2\sin(d/2)$.
3. The median angle is 45°, which gives $2\sin(22.5°)=0.765$.

So 0 is perfect agreement, 0.765 is what two random mixtures typically get, and 1.41 is the worst possible.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A town in between

Here is a check that can fail. We add a third town between the other two. Its links A-B and C-D have weight 0.101 and its links B-C and D-A have weight 0.099. Now the eigengap is only 0.004. From here on we call the three towns by their gap: **wide**, **narrow** and **tied**.

In each town six observers train on the same table from six random starts, and we compare all 15 pairs of them with your `misalignment`.

**Make a prediction first:** in the narrow town the two splits have almost the same loss (0.550 and 0.558). Will its observers agree like those of the wide town, disagree like those of the tied town, or land in between?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

towns = {"wide": utils.ring_world(WIDE_TILT), "narrow": utils.ring_world(NARROW_TILT), "tied": utils.ring_world(TIED_TILT)}
p = validate_positive_kernel(towns["wide"])  # every house has marginal 1/24, in all three towns
agreement = {}
print(f"{'town':<7} {'mu_1 - mu_2':>11} {'lowest loss':>12} {'worst trained loss':>19} {'largest error between two observers':>36}")
for name, Pi in towns.items():
    observers = [utils.train_jepa(Pi, 1, seed, population_prediction_loss) for seed in range(6)]
    _, mu = spectral_embedding(Pi, 1)
    losses = [float(population_prediction_loss(Phi, Phi, Pi)) for Phi in observers]
    agreement[name] = [misalignment(observers[i], observers[j], p) for i in range(6) for j in range(i + 1, 6)]
    print(f"{name:<7} {float(mu[1] - mu[2]):>11.4f} {float(2 * (1 - mu[1])):>12.6f} {max(losses):>19.6f} {max(agreement[name]):>36.4f}")
utils.plot_agreement(agreement)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/agreement.png" width="650">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">town    mu_1 - mu_2  lowest loss  worst trained loss  largest error between two observers
wide         0.0923     0.461538            0.461538                               0.0000
narrow       0.0037     0.550154            0.550154                               0.0000
tied         0.0000     0.553846            0.553846                               1.2415</pre>

</details>

What does the narrow town tell you about "unique up to a rotation"?

<details><summary>Answer</summary>

Uniqueness doesn't care about the *size* of the gap. The narrow town's observers agree to four decimals, exactly like the wide town's. With exact pair probabilities and enough training, any positive gap picks one winner. Only the tie leaves a choice.

This looks like good news for the Platonic Representation Hypothesis, because an exact tie is a rare accident. But all observers read *the same table*. That is about to change.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What Theorem 1 assumes

Each row is a place where the argument can fail.

| Assumption | What it means here | What breaks it |
|---|---|---|
| Finite world | $S$ houses, so $\Pi$ is a matrix | continuous scenes (we can only sample them) |
| Injective renderings | each observation shows one house | an observer that can't tell two houses apart |
| Shared pairs | both observers use the same $\Pi$ and the same $p$ | different data, different pairs, different sampling |
| Exact minimum | each observer reaches the lowest loss | too little training |
| Identity predictor | no predictor between the two views | a learned or action-conditioned predictor |
| Unique up to rotation | an eigengap $\mu_k > \mu_{k+1}$ | a tie right below the directions we keep |

## Summary of 1️⃣

- A JEPA with whitening looks for numbers that separate as few pairs as possible. For a $\pm1$ split, the loss is 4 times the share of pairs that cross.
- The best embedding is made of the top eigenvectors of $K$ after the constant one, divided by $\sqrt{p}$.
- With an eigengap, observers that share a table agree up to a rotation, even if the gap is tiny. At a tie, equally good observers can disagree.
- Without whitening, the best embedding is collapse.
- Next question: what if each observer has its own sample of pairs?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Two observers, two samples
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Every observer has its own pile of pairs

In Part 1 every observer read the exact table $\Pi$. A real observer sees a sample. Two models trained on two data sets have seen two different samples, even if the world behind them is the same.

`utils.sample_pairs(Pi, n_pairs, seed)` draws such a pile. It draws `n_pairs` pairs from $\Pi$, counts how often each pair of houses came up, and writes the counts as a new table $\hat\Pi$. It also rescales the table slightly, so that every house keeps the marginal $p$ it has in the town (the paper's bound will need that).
We then give $\hat\Pi$ to your `spectral_embedding`. By Part 1, that is the best an observer with this pile can do. So from here on, differences between observers come from their data, not from their training.

**The compass.** We need a way to see 50 observers at once. With one number per house, our observers so far were always mixtures of two splits:

- $s_1$: $+1$ on A and B, $-1$ on C and D (AB | CD)
- $s_2$: $+1$ on D and A, $-1$ on B and C (BC | DA).

So we draw an observer as a **needle** in a plane. Its first coordinate says how strongly its numbers follow $s_1$, the second how strongly they follow $s_2$. Horizontal means "pure AB | CD", vertical "pure BC | DA", and slanted means a mixture. Both ends of the needle are the same observer, since a sign flip changes nothing.
The length matters too. If an observer is a mixture of the two splits and nothing else, its needle has length 1. If its numbers also follow something else, for instance differences between houses of one group, the needle is shorter.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - from an observer to a needle

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `needle(Phi, splits, p)`. `Phi` has shape `[S, 1]` and is whitened. `splits` has shape `[S, 2]` with $s_1$ and $s_2$ as its columns. Return a tensor of shape `[2]` with the two $p$-weighted averages $\mathbb{E}_p[\Phi\,s_1]$ and $\mathbb{E}_p[\Phi\,s_2]$. All three have mean 0 and mean square 1, so these are correlations.
Then fix the sign: if the first coordinate is negative, flip both.

<details><summary>Hint</summary>

Multiply the three factors with one row per house, then sum over the houses. What shape does `p` need for that?

</details>

<details><summary>Expected output</summary>

All tests in `test_needle` passed!

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def needle(Phi: Tensor, splits: Tensor, p: Tensor) -> Tensor:
    """The p-weighted correlations of a one-dimensional embedding with the two splits, `[2]`, first coordinate >= 0."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    coordinates = (p[:, None] * Phi * splits).sum(0)
    return -coordinates if coordinates[0] < 0 else coordinates
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_needle(needle)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now 50 observers per town, each with its own pile, for four sizes of the pile. The same 50 random seeds serve all three towns.

Next to each needle plot we print the median angle between the needles and the AB | CD axis (0° to 90°), the shortest needle, and how far the sampled tables are from the true one: the **spectral norm** $\|\hat K - K\|_2$, which is the largest stretch factor of the difference.

**Make a prediction first:** in Part 1 the narrow town's observers agreed to four decimals. What will its needles look like with 10,000 pairs each? And in the tied town, will a million pairs help?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SPLITS = utils.two_splits()
PILES = (1_000, 10_000, 100_000, 1_000_000)
tables = {town: {n: [utils.sample_pairs(Pi, n, seed) for seed in range(50)] for n in PILES} for town, Pi in towns.items()}
needles = {
    town: {n: t.stack([needle(spectral_embedding(table, 1)[0], SPLITS, p) for table in by_size[n]]) for n in PILES}
    for town, by_size in tables.items()
}
print(f"{'town':<7} {'pairs each':>10} {'median angle':>13} {'shortest needle':>16} {'median ||K_hat - K||_2':>23}")
for town, Pi in towns.items():
    for n in PILES:
        x, y = needles[town][n].T
        angle = t.rad2deg(t.atan2(y, x)).abs().median()
        noise = np.median([float(t.linalg.matrix_norm(normalized_pair_operator(table) - normalized_pair_operator(Pi), 2)) for table in tables[town][n]])
        print(f"{town:<7} {n:>10,} {float(angle):>12.1f}° {float(needles[town][n].norm(dim=1).min()):>16.3f} {noise:>23.4f}")
utils.plot_needles(needles)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/needles.png" width="850">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">town    pairs each  median angle  shortest needle  median ||K_hat - K||_2
wide         1,000          7.8°            0.956                  0.1884
wide        10,000          1.7°            0.994                  0.0589
wide       100,000          0.7°            0.999                  0.0187
wide     1,000,000          0.1°            1.000                  0.0060
narrow       1,000         41.6°            0.945                  0.1898
narrow      10,000         27.1°            0.985                  0.0589
narrow     100,000         14.5°            0.999                  0.0182
narrow   1,000,000          3.3°            1.000                  0.0058
tied         1,000         41.6°            0.945                  0.1884
tied        10,000         39.7°            0.985                  0.0591
tied       100,000         39.5°            0.999                  0.0186
tied     1,000,000         60.5°            1.000                  0.0060</pre>

</details>

<details><summary>Help - how should I read this figure?</summary>

Every circle shows 50 observers of one town. If the needles lie on top of each other, any two observers agree. If they form a fan, two observers can be as far apart as the fan is wide. The colour only repeats the angle.

</details>

One possible explanation is that the narrow and tied towns simply have noisier piles, or that their observers learned rubbish. What do the last two columns say?

<details><summary>Answer</summary>

Neither. The distance $\|\hat K-K\|_2$ is nearly the same in all three towns at each pile size, so the piles are equally noisy. And from 10,000 pairs on, all needles have a length of almost 1: every observer has learned a clean mixture of the two splits. They didn't learn rubbish. They learned *different mixtures*.

In the wide town, the needles lie almost on one line already at 10,000 pairs. In the narrow town, with 1,000 pairs the fan is as open as in the tied town. It closes slowly, and even with 100,000 pairs the typical needle is still more than 10° off. In the tied town it never closes. The last circle looks like the first, although the tables are now 30 times more precise.

The 60.5° of the tied town with a million pairs looks like a preference for BC | DA. It's chance: we repeated that case with 400 observers, and the median angle was 45°.

So the same amount of noise turns the needle a little in one town and completely in another. What decides how far?

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why do the needles turn?

We can answer this with school geometry. The needles are almost 1 long, so an observer almost stays in the plane of the two splits. Let's pretend that it stays there exactly. Then we only have to search among the mixtures $\Phi=\cos\theta\,s_1+\sin\theta\,s_2$.
We compute the score of a mixture with the observer's own table $\hat\Pi$. The best $\theta$ is where its needle points. (This is an approximation. Below you'll measure how good it is.)

**Step A: the score of a mixture.** Multiply out the score $\sum\hat\Pi[z,z']\,\Phi(z)\Phi(z')$:

$$\cos^2\!\theta\;M_{11}+\sin^2\!\theta\;M_{22}+2\sin\theta\cos\theta\;M_{12},\qquad M_{ij}=\sum_{z,z'}\hat\Pi[z,z']\,s_i(z)\,s_j(z').$$

(There are two cross terms, $M_{12}$ and $M_{21}$. They are equal because the table is symmetric.)

Use $\cos^2\theta=\tfrac12(1+\cos2\theta)$, $\sin^2\theta=\tfrac12(1-\cos2\theta)$ and $2\sin\theta\cos\theta=\sin2\theta$:

$$\text{score}(\theta)=\tfrac12(M_{11}+M_{22})+\underbrace{\tfrac12(M_{11}-M_{22})}_{x}\cos2\theta+\underbrace{M_{12}}_{y}\sin2\theta.$$

**Step B: read it as an arrow.** The first term doesn't depend on $\theta$. The rest is the dot product of the arrow $(x, y)$ with the unit vector $(\cos2\theta,\sin2\theta)$. A dot product is largest when both point the same way. So $2\theta$ is the direction of the arrow, and

> **the needle points at half the angle of the arrow $(x, y)$.**

An arrow to the right (0°) gives a needle at 0°, pure AB | CD. An arrow to the left (180°) gives a needle at 90°, pure BC | DA. An arrow straight up (90°) gives an even mixture.

**Step C: the arrow is made of pair counts.** Write $\text{AB}$ for the share of all pairs that join A and B, in either order, and so on. What are $x$ and $y$ in these shares? That's your next exercise.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - predict the needle by counting

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

First on paper. Express $x=\tfrac12(M_{11}-M_{22})$ and $y=M_{12}$ in the shares AB, BC, CD, DA, AC and BD. For $y$ use that the first house of a pair is in A exactly one quarter of the time (`sample_pairs` rescales every table so that this holds).
The share AB counts both orders, and A comes first in half of them. So $\text{AA}+\tfrac12(\text{AB}+\text{DA}+\text{AC})=\tfrac14$, and the same goes for B, C and D.

Then implement `count_arrow(G)`. `G` is the `[4, 4]` table from `utils.group_shares`: `G[0, 1]` is the share of *ordered* pairs whose first house is in A and whose second is in B. So the share AB is `G[0, 1] + G[1, 0]`. Return the tensor `[x, y]`.

And implement `needle_angle(arrow)`, the predicted angle of the needle in degrees, between -90 and 90.

<details><summary>Hint 1</summary>

$s_1(z)\,s_1(z')$ is $+1$ if both houses are on the same side of AB | CD and $-1$ if the pair crosses. So $M_{11}=1-2\,(\text{share that crosses AB | CD})$. Which kinds of pairs cross only one of the two splits?

</details>

<details><summary>Hint 2</summary>

Make a small table of $s_1(z)\,s_2(z')$ for the ten kinds of pairs. For AB, the two orders $(A,B)$ and $(B,A)$ have opposite signs. What about AC? And AA, BB?

</details>

<details><summary>Answer - the two formulas</summary>

$x$: the pairs AC and BD cross both splits, so they cancel in the difference. AB and CD cross only BC | DA. BC and DA cross only AB | CD. So $x=(\text{AB}+\text{CD})-(\text{BC}+\text{DA})$.

$y$: AB, BC, CD and DA contribute 0, because their two orders cancel. AC contributes $-\text{AC}$ and BD contributes $+\text{BD}$. The pairs inside a group give $\text{AA}-\text{BB}+\text{CC}-\text{DD}$.
Now put in $\text{AA}=\tfrac14-\tfrac12(\text{AB}+\text{DA}+\text{AC})$ and the same for the other three groups. AB, BC, CD and DA cancel, and $\text{AA}+\text{CC}-\text{BB}-\text{DD}=\text{BD}-\text{AC}$ is left. Together $y=2\,(\text{BD}-\text{AC})$.

In words: does the pile contain more pairs *along* AB and CD or along BC and DA? And does it contain more pairs across the diagonal BD or across AC?

</details>

<details><summary>Expected output</summary>

All tests in `test_count_arrow` passed!
All tests in `test_needle_angle` passed!

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def count_arrow(G: Tensor) -> Tensor:
    """The arrow `[x, y]` whose direction is twice the needle's angle, from the `[4, 4]` table of group shares."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    A, B, C, D = range(4)
    share = G + G.T  # share[A, B]: pairs that join A and B, in either order
    x = share[A, B] + share[C, D] - share[B, C] - share[D, A]
    y = 2 * (share[B, D] - share[A, C])
    return t.stack([x, y])
    # END SOLUTION


def needle_angle(arrow: Tensor) -> float:
    """The predicted needle angle in degrees, in [-90, 90]: half the angle of the arrow."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return math.degrees(math.atan2(float(arrow[1]), float(arrow[0]))) / 2
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_count_arrow(count_arrow)
    tests.test_needle_angle(needle_angle)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Try it on three single observers of the narrow town first. The cell shows their counts (as numbers out of 10,000 pairs, after rescaling), your predicted angle, and the angle of the needle that the full 24-house eigenvector gave.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def count_row(name: str, table: Tensor) -> str:
    """The pair counts of a table, per 10,000 pairs, and the needle angle that they predict."""
    G = utils.group_shares(table)
    share = 10_000 * (G + G.T)  # both orders
    numbers = (share[0, 1] + share[2, 3], share[1, 2] + share[3, 0], share[1, 3], share[0, 2])
    return f"{name:>10}" + "".join(f"{float(number):>9.0f}" for number in numbers) + f"{needle_angle(count_arrow(G)):>17.1f}°"

print(f"{'table of':>10}{'AB + CD':>9}{'BC + DA':>9}{'BD':>9}{'AC':>9}{'predicted angle':>18}{'measured angle':>17}")
for seed in range(3):
    x, y = needles["narrow"][10_000][seed]
    print(count_row(f"observer {seed}", tables["narrow"][10_000][seed]) + f"{math.degrees(math.atan2(y, x)):>16.1f}°")
print(count_row("true town", towns["narrow"]))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">  table of  AB + CD  BC + DA       BD       AC   predicted angle   measured angle
observer 0      955      966      251      238             56.8°            55.2°
observer 1      896      874      245      236             20.1°            16.1°
observer 2      954      906      218      230            -13.1°           -12.0°
 true town      932      914      231      231              0.0°</pre>

</details>

In the true narrow town, AB + CD has only 18 pairs in 10,000 more than BC + DA. A pile of 10,000 pairs is off by a few dozen just by chance, and chance decides the winner.

Now all observers. Each dot below is the arrow tip $(x,y)$ of one observer, from counts alone (in pairs out of 10,000). Its colour is the needle angle that we *measured* before. The black cross is the point $(0,0)$.

**Make a prediction first:** a bigger pile shrinks the cloud of dots. Around which point does the cloud shrink in the wide town, and around which point in the tied town?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

arrows = {town: {n: t.stack([count_arrow(utils.group_shares(table)) for table in tables[town][n]]) for n in PILES} for town in towns}
print(f"{'town':<7} {'x in the true town':>19}   error of the predicted angle (median, 90th percentile) with")
print(" " * 30 + "".join(f"{n:>13,} pairs" for n in PILES))
for town, Pi in towns.items():
    row = ""
    for n in PILES:
        measured = t.rad2deg(t.atan2(needles[town][n][:, 1], needles[town][n][:, 0]))
        predicted = t.tensor([needle_angle(arrow) for arrow in arrows[town][n]], dtype=t.float64)
        gap = ((measured - predicted + 90) % 180 - 90).abs()  # needles at -90 and +90 degrees are the same
        row += f"{float(gap.median()):>9.1f}°, {float(gap.quantile(0.9)):>5.1f}°"
    print(f"{town:<7} {float(count_arrow(utils.group_shares(Pi))[0]):>19.5f}    {row}")
# How bad can the prediction get? 400 observers of the narrow town with 10,000 pairs each.
misses, lengths = [], []
for seed in range(400):
    table = utils.sample_pairs(towns["narrow"], 10_000, seed)
    x, y = needle(spectral_embedding(table, 1)[0], SPLITS, p)
    arrow = count_arrow(utils.group_shares(table))
    misses.append(abs((math.degrees(math.atan2(y, x)) - needle_angle(arrow) + 90) % 180 - 90))
    lengths.append(10_000 * float(arrow.norm()))
misses, lengths = np.array(misses), np.array(lengths)
print(f"400 observers, narrow, 10,000 pairs: median {np.median(misses):.1f}°, 90th percentile {np.quantile(misses, 0.9):.1f}°, more than 5° off {(misses > 5).mean():.1%}, worst {misses.max():.0f}°")
print(f"median arrow length (pairs per 10,000): {np.median(lengths[misses > 5]):.0f} where the prediction is more than 5° off, {np.median(lengths[misses <= 5]):.0f} elsewhere, {lengths[misses.argmax()]:.1f} for the worst one")
utils.plot_arrow_clouds(arrows, needles)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/arrow_clouds.png" width="950">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">town     x in the true town   error of the predicted angle (median, 90th percentile) with
                                      1,000 pairs       10,000 pairs      100,000 pairs    1,000,000 pairs
wide                0.04615          1.0°,   3.3°      0.1°,   0.3°      0.0°,   0.0°      0.0°,   0.0°
narrow              0.00185          3.0°,   8.3°      0.7°,   2.9°      0.2°,   0.9°      0.0°,   0.1°
tied                0.00000          2.9°,   8.3°      1.1°,   4.0°      0.3°,   1.4°      0.1°,   0.4°
400 observers, narrow, 10,000 pairs: median 0.8°, 90th percentile 4.7°, more than 5° off 9.5%, worst 69°
median arrow length (pairs per 10,000): 16 where the prediction is more than 5° off, 59 elsewhere, 0.3 for the worst one</pre>

</details>

Look at the four panels of the tied town. The scale shrinks 30-fold from left to right, but the pictures look alike. Why does more data not help there?

<details><summary>Answer</summary>

The cloud shrinks around the arrow of the true town. That arrow is $(x,y)=(\tfrac{\text{gap}}{2},0)$: half the eigengap long, pointing to the right.

- **Wide:** the true arrow is long. Seen from the cross, all dots lie in nearly the same direction, so all needles agree.
- **Narrow:** the true arrow is short. As long as the cloud is bigger than the arrow, it surrounds the cross and the dots lie in all directions. Only when the cloud has shrunk away from the cross do the needles agree. That needs about 100 times more pairs for a 10 times smaller gap, because random errors shrink like $1/\sqrt{\text{pairs}}$.
- **Tied:** the true arrow has length zero. The cloud shrinks around the cross itself. The errors get tiny, but a needle only cares about their *direction*, and tiny errors have a direction too.

That's the whole story in one sentence: **a zero arrow plus a tiny random arrow points wherever the tiny one points.**

The colours form a wheel around the cross, although the positions come from counting pairs and the colours from an eigenvector of a 24 × 24 matrix. With 1,000 pairs the match is rougher. There the noise is large enough to push the observer out of the plane of the two splits.

The prediction isn't perfect with 10,000 pairs either. In the narrow town the typical miss is about 1°, but one observer in ten misses by more than about 5°, and the worst by 69°. Those are observers with a very short arrow. When the tip is almost on the cross, a small error of our approximation is enough to turn it.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is it really these numbers?

The counts *predict* the needles. That isn't yet proof that they *cause* them. Two observers' tables differ in hundreds of other numbers as well. Do those matter?

So let's intervene, as in activation patching: copy one part of observer 2's table into observer 1's, leave the rest, and see whether observer 1 now agrees with observer 2.

**Which part?** The three numbers $M_{11}$, $M_{22}$ and $M_{12}$ sit in a small 2 × 2 block of $K$. Imagine that we turn the 24 axes of the table so that the first two point along the two splits. Then $M$ is the top left corner.
Let `axes` be the `[24, 2]` matrix whose columns are $s_1$ and $s_2$ divided by $\sqrt{24}$, so that they have length 1. These are the vectors $u=\sqrt p\,s$ of step 2.
So `axes.T @ K @ axes` is the same $M$ as before, a 2 × 2 matrix. Going back, `axes @ M @ axes.T` is a 24 × 24 matrix that has the block $M$ in this plane and zeros everywhere else.
$K$ has 276 free numbers once the constant direction is set aside (a symmetric 23 × 23 matrix). We'll patch 3 of them, or the other 273.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - patch the block

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement two functions.

`patch_block(K_to, K_from, axes)` returns a copy of `K_to` in which the 2 × 2 block along `axes` is replaced by the block of `K_from`. Everything else stays as it was in `K_to`.

`patching_errors(K1, K2, K_other, axes)` answers four questions. In each case, compare the patched observer 1 with observer 2 (use `direction_error`, given below) and return the errors in a dictionary with these keys:

| Key | Observer 1 after the patch |
|---|---|
| `no patch` | unchanged |
| `block` | its block is replaced by observer 2's block |
| `wrong donor` | its block is replaced by the block of `K_other`, a third observer |
| `everything else` | it keeps its own block, but all other numbers come from observer 2 |

Which of the four must fail if our explanation is right? Decide before you run it.

<details><summary>Hint</summary>

Think of a patch as "add the difference of the two blocks". For `everything else` you don't need new code. Whose table is the starting point, and whose block goes in?

</details>

<details><summary>Expected output</summary>

All tests in `test_patch_block` passed!
All tests in `test_patching_errors` passed!

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def direction_error(K1: Tensor, K2: Tensor) -> float:
    """The RMS error between the one-dimensional observers of two operators (your `misalignment`, computed from K directly)."""
    u1, u2 = (t.linalg.eigh(K).eigenvectors[:, -2] for K in (K1, K2))  # the last column is the constant direction
    return float((2 - 2 * (u1 @ u2).abs()).clamp_min(0).sqrt())


def patch_block(K_to: Tensor, K_from: Tensor, axes: Tensor) -> Tensor:
    """`K_to` with its block along the orthonormal columns of `axes` replaced by the block of `K_from`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    difference = axes.T @ (K_from - K_to) @ axes
    return K_to + axes @ difference @ axes.T
    # END SOLUTION


def patching_errors(K1: Tensor, K2: Tensor, K_other: Tensor, axes: Tensor) -> dict[str, float]:
    """How far observer 1 is from observer 2 after each of four patches."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return {
        "no patch": direction_error(K1, K2),
        "block": direction_error(patch_block(K1, K2, axes), K2),
        "wrong donor": direction_error(patch_block(K1, K_other, axes), K2),
        "everything else": direction_error(patch_block(K2, K1, axes), K2),
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_patch_block(patch_block)
    tests.test_patching_errors(patching_errors)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We run it 200 times in the narrow town, each time with two fresh observers that have seen 10,000 pairs of houses each. The wrong donor is an observer from the next run.

**Make a prediction first:** order the four conditions from the smallest to the largest error.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

AXES = SPLITS * p.sqrt()[:, None]  # columns of length 1
first, second = (
    [normalized_pair_operator(utils.sample_pairs(towns["narrow"], 10_000, start + seed)) for seed in range(200)] for start in (0, 1000)
)
results = [patching_errors(first[i], second[i], second[(i + 1) % 200], AXES) for i in range(200)]
patching = {name: [result[name] for result in results] for name in results[0]}
for name, values in patching.items():
    low, middle, high = np.quantile(values, [0.1, 0.5, 0.9])
    print(f"{name:<16} median error {middle:.3f}   (10 to 90%: {low:.3f} to {high:.3f})")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">no patch         median error 0.708   (10 to 90%: 0.198 to 1.313)
block            median error 0.082   (10 to 90%: 0.040 to 0.171)
wrong donor      median error 0.712   (10 to 90%: 0.122 to 1.263)
everything else  median error 0.744   (10 to 90%: 0.188 to 1.312)</pre>

</details>

What do the two controls rule out?

<details><summary>Answer</summary>

Three numbers out of 276 carry almost the whole disagreement. Copy them and the median error drops from 0.71 to 0.08. Copy the other 273 and it stays at 0.74.
The wrong donor shows that it's not enough to replace the block by something. The block of a third observer is of the same kind and size, but it leaves the two observers as far apart as two random needles. It has to be the block of *this* observer 2.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Can we go below three numbers? Write the block in another way. Let $m$ be the mean of $M_{11}$ and $M_{22}$. Then $M_{11}=m+x$, $M_{22}=m-x$ and $M_{12}=y$. So the three numbers are $m$ and the arrow $(x, y)$, and the arrow has a length and an angle.

The next cell makes two smaller patches. One copies only the *angle* of observer 2's arrow. The other copies $m$ and the *length*, and keeps observer 1's angle.

It also checks an objection. A patched $K$ isn't quite the table of a real pile: some entries become negative, and some houses are paired with themselves, which never happens in our towns. So the cell repairs each table after the full block patch. It sets these entries to 0 and rescales the rows and columns, so that every house has its old marginal.

**Make a prediction first:** what does step B say about the two smaller patches?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def block_parts(K: Tensor) -> tuple[float, float, float]:
    """The three numbers of the block, written as the mean m and the length and angle of the arrow."""
    M = AXES.T @ K @ AXES
    x, y = float(M[0, 0] - M[1, 1]) / 2, float(M[0, 1])
    return float(M.trace()) / 2, math.hypot(x, y), math.atan2(y, x)

def block_from(m: float, length: float, angle: float) -> Tensor:
    """A 24 x 24 matrix with this block, and zeros everywhere else."""
    x, y = length * math.cos(angle), length * math.sin(angle)
    return AXES @ t.tensor([[m + x, y], [y, m - x]], dtype=t.float64) @ AXES.T

smaller = {"only the angle": [], "m and the length": [], "block, repaired": []}
negative = self_pairs = 0
for K1, K2 in zip(first, second):
    (m1, length1, angle1), (m2, length2, angle2) = block_parts(K1), block_parts(K2)
    smaller["only the angle"].append(direction_error(patch_block(K1, block_from(m1, length1, angle2), AXES), K2))
    smaller["m and the length"].append(direction_error(patch_block(K1, block_from(m2, length2, angle1), AXES), K2))
    table = patch_block(K1, K2, AXES) / 24  # from K back to a table of pairs
    negative += float(table.min()) < -1e-12
    self_pairs += float(table.diagonal().abs().max()) > 1e-12
    repaired = table.clamp_min(0).fill_diagonal_(0)
    repaired = utils.fit_marginal((repaired + repaired.T) / 2, p)
    smaller["block, repaired"].append(direction_error(normalized_pair_operator(repaired), K2))
for name, values in {"no patch": patching["no patch"], "block": patching["block"], **smaller}.items():
    low, middle, high = np.quantile(values, [0.1, 0.5, 0.9])
    print(f"{name:<16} median error {middle:.3f}   (10 to 90%: {low:.3f} to {high:.3f})")
print(f"before the repair: {negative} of 200 tables have a negative entry, {self_pairs} pair a house with itself")
figure = {"no patch": patching["no patch"], "block": patching["block"], "only the\nangle": smaller["only the angle"],
          "m and the\nlength": smaller["m and the length"], "wrong donor": patching["wrong donor"], "everything\nelse": patching["everything else"]}
utils.plot_patching(figure, "Narrow town, 10,000 pairs each: what makes observer 1 agree with observer 2?")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/patching.png" width="720">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">no patch         median error 0.708   (10 to 90%: 0.198 to 1.313)
block            median error 0.082   (10 to 90%: 0.040 to 0.171)
only the angle   median error 0.085   (10 to 90%: 0.044 to 0.181)
m and the length median error 0.746   (10 to 90%: 0.190 to 1.312)
block, repaired  median error 0.082   (10 to 90%: 0.040 to 0.171)
before the repair: 140 of 200 tables have a negative entry, 200 pair a house with itself</pre>

</details>

How many numbers does it take to make two observers agree?

<details><summary>Answer</summary>

**One.** Copy only the angle of the arrow, and the median error falls from 0.71 to 0.085, almost as low as with the full block. (Two observers of the *wide* town with 10,000 pairs each are about as far apart, 0.08.)
Copy the other two numbers of the block, and nothing improves. Step B said so: $m$ moves the score of every mixture by the same amount, and the length doesn't change where the best mixture is. Only the angle does.

In the figure, one block patch leaves an error of 0.78. There, observer 2's own arrow is very short: 6 pairs in 10,000, against 59 for the typical observer. With an arrow that short, even the small rest outside the block can turn the needle.

The repaired tables give the same median error as the raw patches. So the effect doesn't come from impossible tables. That's worth checking in activation patching too, which can create states that no input would produce.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The paper's promise: Eq. 3

So far we *explained* disagreement in our ring. The paper gives a *guarantee* for any finite world. Let $K_1$ and $K_2$ be the operators of two observers with the same marginal $p$, and let $\delta=\mu_k-\mu_{k+1}$ be the eigengap of $K_2$ right below the $k$ directions that we keep. Then **Theorem 2** says

$$\min_{Q \in O(k)} \Big(\mathbb{E}_{z\sim p}\,\big\|\Phi_1(z) - Q\,\Phi_2(z)\big\|^2\Big)^{1/2} \;\le\; \frac{2\sqrt{2}}{\delta}\,\min\Big(\sqrt{k}\,\|K_1 - K_2\|_2,\ \|K_1 - K_2\|_F\Big).$$

The left side is your `misalignment`. On the right, $\|\cdot\|_2$ is the spectral norm (the largest stretch factor) and $\|\cdot\|_F$ the Frobenius norm (the root of the sum of all squared entries).

In the paper, the two tables belong to two *modalities*, whose pairs were made in different ways. The theorem doesn't care where a difference comes from. So we also use it for two samples of one town. That use is ours, not the paper's.

**You know this formula already.** It is "how far can the noise push?" divided by "how long is the arrow?".
A change of $K$ with spectral norm $s$ can move the arrow tip $(x,y)$ by at most $s$. (The tip moves by half the difference of the two eigenvalues of the change's 2 × 2 block, and both lie between $-s$ and $s$.) Let observer 2 have the exact table of the town.
A block with mean $m$ and an arrow of length $r$ has the eigenvalues $m+r$ and $m-r$. Their difference is $\delta$, so the town's arrow has length $r=\delta/2$. If $s<\delta/2$, no such change can carry the tip to the cross.
Now put $s=\delta/2$ and $k=1$ into Eq. 3. The right side becomes $\tfrac{2\sqrt2}{\delta}\cdot\tfrac{\delta}{2}=\sqrt2$, which is the worst possible error. So Eq. 3 starts to promise something exactly when the push is too short to reach the cross.

<details><summary>Help - where does the formula come from in general?</summary>

Both observers' best subspaces lie at a right angle to $\sqrt{p}$. The Davis–Kahan theorem, as used in the paper's [Appendix A](https://arxiv.org/pdf/2610.39302#page=20), bounds the sines of the angles between the two subspaces by $2\min(\sqrt{k}\,\|K_1-K_2\|_2,\|K_1-K_2\|_F)/\delta$.
An angle $\theta$ between two directions costs a distance of $2\sin(\theta/2)\le\sqrt2\,\sin\theta$ after the best rotation. Adding up the squares over the $k$ angles gives Eq. 3.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - misalignment and the bound

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `misalignment_and_bound(Pi1, Pi2, k)`, which returns `(error, bound)`, the two sides of Eq. 3.

- Validate both tables. They must have the same houses and the same marginal. Raise a `ValueError` if not (`t.allclose` with `atol=0, rtol=1e-12`). Also require `1 <= k <= S - 2`, so that $\mu_{k+1}$ exists.
- The error comes from your `spectral_embedding` and `misalignment`.
- $\delta$ is `mu2[k] - mu2[k + 1]`, from the eigenvalues of the **second** table. If it is at most `1e-12`, the bound is `inf`.
- The norms are `t.linalg.matrix_norm(diff, 2)` and `t.linalg.matrix_norm(diff, "fro")` of the difference of the two operators.

The tests compare with a different eigensolver, relabel the houses, and check that Eq. 3 holds in 300 random worlds with 8 to 39 states and `k` from 1 to 5.

<details><summary>Hint</summary>

If your error agrees with the test but your bound doesn't, check which table supplies the gap. Swapping the two observers leaves the error alone but can change the bound.

</details>

<details><summary>Help - why such a strict tolerance for the marginal?</summary>

With `atol=1e-9`, a state of probability $10^{-10}$ in one world and $9\times10^{-10}$ in the other would pass. But its weight grew ninefold, and the factor $1/\sqrt p$ changed by a factor of three. Then the two constant directions $\sqrt p$ differ, and the proof of Eq. 3 no longer applies.

</details>

<details><summary>Expected output</summary>

All tests in `test_misalignment_and_bound` passed!
All tests in `test_bound_on_random_worlds` passed! (largest misalignment / bound = 0.163)

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def misalignment_and_bound(Pi1: Tensor, Pi2: Tensor, k: int) -> tuple[float, float]:
    """Measured misalignment and Eq. 3's bound for two observers of one world.

    Returns `(min_Q (E_p |Phi1 - Q Phi2|^2)^{1/2}, 2 sqrt(2) / delta * min(sqrt(k) |K1 - K2|_2, |K1 - K2|_F))`, with
    `delta = mu_k - mu_{k+1}` of `K2`. The bound is `inf` for `delta <= 1e-12`. Raises ValueError if the marginals differ.
    """
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    p1, p2 = validate_positive_kernel(Pi1), validate_positive_kernel(Pi2)
    if p1.shape != p2.shape:
        raise ValueError("Eq. 3 compares the same states")
    if not t.allclose(p1, p2, atol=0, rtol=1e-12):
        raise ValueError("Eq. 3 needs Pi1 and Pi2 to have the same marginal p")
    n = Pi1.shape[0]
    if not 1 <= k <= n - 2:
        raise ValueError(f"need 1 <= k <= {n - 2} so that mu_(k+1) exists, got k = {k}")
    Phi1, _ = spectral_embedding(Pi1, k)
    Phi2, mu2 = spectral_embedding(Pi2, k)
    error = misalignment(Phi1, Phi2, p1)
    delta = float(mu2[k] - mu2[k + 1])
    diff = normalized_pair_operator(Pi1) - normalized_pair_operator(Pi2)
    norm = min(math.sqrt(k) * float(t.linalg.matrix_norm(diff, 2)), float(t.linalg.matrix_norm(diff, "fro")))
    bound = 2 * math.sqrt(2) / delta * norm if delta > 1e-12 else float("inf")
    return error, bound
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_misalignment_and_bound(misalignment_and_bound)
    tests.test_bound_on_random_worlds(misalignment_and_bound)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In 300 random worlds the error never used more than 16% of the bound. The paper reports 18% for its own random worlds. Is Eq. 3 just far too careful, or is random noise a weak opponent?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - make the bound tight

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

You are the opponent. Take a town `Pi` and change its table so that the error with one number per house uses **at least 95% of the bound**. There is more than one solution.

Implement `worst_change(Pi)`. It returns a new table that is a valid table of pairs with the same marginal. The tests call it with the wide and the narrow town, and compute `misalignment_and_bound(worst_change(Pi), Pi, 1)`.

You can use `utils.add_links(Pi, change)`. `change` is a symmetric `[4, 4]` table of shares to add to `utils.group_shares(Pi)`, spread evenly over the houses. If each row of `change` sums to 0, the marginal stays the same.

<details><summary>Hint 1</summary>

Think of the arrow. The largest possible error means that the needle turns by 90°. Where must the arrow tip go, and what is the shortest way?

</details>

<details><summary>Hint 2</summary>

Which links would you weaken, and which would you strengthen, to move $x$ but not $y$? The true arrow has $x=\delta/2$. How far do you have to go: a bit less than that, exactly that, or a bit more?

</details>

<details><summary>Expected output</summary>

All tests in `test_worst_change` passed!

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def worst_change(Pi: Tensor) -> Tensor:
    """A valid table with the marginal of `Pi` whose one-dimensional observer uses at least 95% of Eq. 3's bound."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    x = float(count_arrow(utils.group_shares(Pi))[0])
    moved = 1.01 * x / 2  # share of all pairs to move from AB and CD to BC and DA: x falls by twice this share
    A, B, C, D = range(4)
    change = t.zeros(4, 4, dtype=t.float64)
    for i, j, sign in [(A, B, -1), (C, D, -1), (B, C, 1), (D, A, 1)]:
        change[i, j] = change[j, i] = sign * moved / 4  # each share is split over two links and two orders
    return utils.add_links(Pi, change)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_worst_change(worst_change)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now everything in one figure. On the left, 100 pairs of observers per town and pile size, with the median error, the band from 10% to 90%, and the median of the bound. On the right, every single pair of observers: its error against its bound. Your designed changes are the black symbols.

**Make a prediction first:** with a million pairs each, two observers of the narrow town had almost parallel needles. How many pairs do they need until Eq. 3 *promises* some agreement, that is, until the bound falls below $\sqrt2$?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SWEEP = (1_000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000)
sweeps = {}
print("median error (10 to 90%), median bound, largest error / bound")
for town, Pi in towns.items():
    sweeps[town] = {"pairs": list(SWEEP), "errors": [], "bounds": []}
    for n in SWEEP:
        runs = [misalignment_and_bound(utils.sample_pairs(Pi, n, seed), utils.sample_pairs(Pi, n, 1000 + seed), 1) for seed in range(100)]
        errors, bounds = map(list, zip(*runs))
        sweeps[town]["errors"].append(errors)
        sweeps[town]["bounds"].append(bounds)
        low, middle, high = np.quantile(errors, [0.1, 0.5, 0.9])
        print(f"{town:<7} {n:>11,} pairs: error {middle:.3f} ({low:.3f} to {high:.3f}), bound {np.median(bounds):>7.3f}, largest share {max(e / b for e, b in runs):.2f}")
aimed = {}
for town in ("wide", "narrow"):
    changed = worst_change(towns[town])
    aimed[f"your change, {town}"] = error, bound = misalignment_and_bound(changed, towns[town], 1)
    moved = float((changed - towns[town]).clamp_min(0).sum())
    print(f"designed change, {town}: move {1e4 * moved:.1f} of 10,000 pairs, error {error:.3f}, bound {bound:.3f}, share {error / bound:.2f}")
utils.plot_error_and_bound(sweeps, aimed)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/error_and_bound.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">median error (10 to 90%), median bound, largest error / bound
wide          1,000 pairs: error 0.232 (0.115 to 0.439), bound   8.193, largest share 0.12
wide         10,000 pairs: error 0.077 (0.043 to 0.131), bound   2.502, largest share 0.09
wide        100,000 pairs: error 0.024 (0.012 to 0.041), bound   0.808, largest share 0.09
wide      1,000,000 pairs: error 0.007 (0.004 to 0.011), bound   0.257, largest share 0.07
wide     10,000,000 pairs: error 0.002 (0.001 to 0.004), bound   0.081, largest share 0.06
wide    100,000,000 pairs: error 0.001 (0.000 to 0.001), bound   0.026, largest share 0.07
narrow        1,000 pairs: error 0.775 (0.288 to 1.338), bound  25.331, largest share 0.12
narrow       10,000 pairs: error 0.796 (0.196 to 1.260), bound  20.118, largest share 0.14
narrow      100,000 pairs: error 0.415 (0.085 to 0.862), bound  14.752, largest share 0.13
narrow    1,000,000 pairs: error 0.109 (0.019 to 0.258), bound   6.101, largest share 0.07
narrow   10,000,000 pairs: error 0.028 (0.010 to 0.073), bound   1.995, largest share 0.06
narrow  100,000,000 pairs: error 0.010 (0.002 to 0.026), bound   0.639, largest share 0.07
tied          1,000 pairs: error 0.779 (0.300 to 1.312), bound  24.647, largest share 0.13
tied         10,000 pairs: error 0.871 (0.217 to 1.331), bound  23.597, largest share 0.15
tied        100,000 pairs: error 0.795 (0.134 to 1.274), bound  22.030, largest share 0.10
tied      1,000,000 pairs: error 0.812 (0.222 to 1.300), bound  23.236, largest share 0.11
tied     10,000,000 pairs: error 0.820 (0.207 to 1.292), bound  22.082, largest share 0.15
tied    100,000,000 pairs: error 0.820 (0.235 to 1.261), bound  21.907, largest share 0.12
designed change, wide: move 233.1 of 10,000 pairs, error 1.414, bound 1.428, share 0.99
designed change, narrow: move 9.3 of 10,000 pairs, error 1.414, bound 1.428, share 0.99</pre>

</details>

(The narrow town with 10,000 pairs has a median of 0.80 here and had 0.71 in the patching run, which used other observers. When the errors spread from 0.2 to 1.3, a median of 100 or 200 of them is only good to about 0.1.)

Your changes sit almost on the line "error = bound", but the samples lie far below it. Why is random noise so much weaker? And could somebody prove Eq. 3 with a smaller number than $2\sqrt2$?

<details><summary>Answer</summary>

Eq. 3 only knows the *size* of a change, $\|K_1-K_2\|_2$. It must allow for the worst case, where the whole change pushes the arrow straight at the cross. Random noise spreads over all 276 numbers, and only a small part of it lands in the block that turns the needle. Your change puts everything there.

In the narrow town it was enough to move fewer than 10 pairs in 10,000.

**No smaller number would do.** (This argument is ours. The paper shows that the bound holds, not that it can't be improved.) Push $x$ just past the cross, by $(1+\varepsilon)\,\delta/2$.
Then $M_{11}$ falls by this amount, $M_{22}$ rises by it, and nothing else changes. So $\|K_1-K_2\|_2=(1+\varepsilon)\,\delta/2$, and the bound is $\tfrac{2\sqrt2}{\delta}\cdot(1+\varepsilon)\tfrac{\delta}{2}=\sqrt2\,(1+\varepsilon)$.
The needle has turned by 90°, so the error is $\sqrt2$ for every $\varepsilon>0$. The error uses a share of $1/(1+\varepsilon)$ of the bound. That's 99% for the $\varepsilon=0.01$ in our solution, and as close to 100% as you like for a smaller one. With any number below $2\sqrt2$, some change of this kind would break the promise.

Be careful with the conclusion. Your change is tight only at the point where the bound is as large as the worst possible error, $\sqrt2$, so even there the bound promises nothing. It becomes useful when it falls below $\sqrt2$.
With random samples that takes about 30,000 pairs each in the wide town and about 20 million in the narrow one (between two of our pile sizes, where the dotted curve crosses the dashed line). By then the typical error is only about 0.04 and 0.025: the observers agree long before Eq. 3 can promise it. In the tied town it never happens on our grid.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## An observer that mixes up two houses

A pile of pairs isn't the only thing that can differ. Theorem 1 also assumes that every observation shows one definite house. Suppose observer 2 can't tell house 0 from another house. It has 23 houses, and gives the two confused ones the same embedding.
To compare with observer 1, `utils.lift_merged_kernel` writes observer 2's table on all 24 houses again. (This adds an eigenvalue 0 and doesn't change the embedding.)

**Make a prediction first:** we confuse house 0 (in A) with house 1 (also in A), or with house 12 (in C). Which one hurts more, with one number per house in the wide town?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

Pi = towns["wide"]
for other in (1, 12):
    merged, index = utils.merge_states(Pi, 0, other)
    lifted = utils.lift_merged_kernel(merged, index, Pi.sum(1))
    err, bound = misalignment_and_bound(Pi, lifted, 1)
    size = float(t.linalg.matrix_norm(normalized_pair_operator(Pi) - normalized_pair_operator(lifted), 2))
    x, y = needle(spectral_embedding(lifted, 1)[0], SPLITS, p)
    G = utils.group_shares(lifted)
    print(f"confuse houses 0 and {other:>2}: error {err:.3f}, ||K1 - K2||_2 = {size:.3f}, Eq. 3 bound {bound:.2f}")
    print(f"    share of A-C pairs {100 * float(G[0, 2] + G[2, 0]):.1f}%, the needle turns by {abs(math.degrees(math.atan2(y, x))):.1f}°, predicted from the counts {abs(needle_angle(count_arrow(G))):.1f}°")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">confuse houses 0 and  1: error 0.000, ||K1 - K2||_2 = 0.154, Eq. 3 bound 4.71
    share of A-C pairs 2.3%, the needle turns by 0.0°, predicted from the counts 0.0°
confuse houses 0 and 12: error 0.548, ||K1 - K2||_2 = 0.331, Eq. 3 bound 9.04
    share of A-C pairs 8.4%, the needle turns by 31.3°, predicted from the counts 36.2°</pre>

</details>

The first change is large, yet the error is zero. How does this fit with what you know?

<details><summary>Answer</summary>

Houses 0 and 1 have the same number in the best embedding, so nothing is lost when an observer can't tell them apart. The change of $K$ is about 80 times larger than your designed change of the narrow town, which turned the needle by 90°. It just doesn't touch the direction that we keep.
Houses 0 and 12 lie on different sides of AB | CD. An observer who confuses them has to give both the same number. If only these two houses moved, from $+1$ and $-1$ to 0, the error would be $\sqrt{2/24}=0.29$. The rest comes from the arrow.
The merged house has the neighbours of house 0 *and* those of house 12, so for this observer A and C are linked much more often: 8.4% of all pairs instead of 2.3%. That pushes $y$ down, and the needle of *all* houses turns by about 31°.

The size of a change is not enough. What matters is whether it touches the distinctions that the embedding keeps.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - your own town

Choose a tilt and a pile size. Before you run it, compare two lengths: the true arrow, half the gap, and the typical size of the cloud. A typical dot is about 0.5 divided by the square root of the number of pairs away from its place. Which one wins?

```python
tilt, n_pairs = 0.05, 3_000
town = utils.ring_world(tilt)
fan = t.stack([needle(spectral_embedding(utils.sample_pairs(town, n_pairs, seed), 1)[0], SPLITS, p) for seed in range(50)])
cloud = t.stack([count_arrow(utils.group_shares(utils.sample_pairs(town, n_pairs, seed))) for seed in range(50)])
print("true arrow", count_arrow(utils.group_shares(town)), " typical distance of a dot from its tip", (cloud - count_arrow(utils.group_shares(town))).norm(dim=1).median())
utils.plot_needles({f"tilt {tilt}": {n_pairs: fan}})
utils.plot_arrow_clouds({f"tilt {tilt}": {n_pairs: cloud}}, {f"tilt {tilt}": {n_pairs: fan}})
```

Then try to break the explanation. With 300 pairs, the needles get visibly shorter than 1. Where did the rest of the observer go, and does the count arrow still predict the angle?

<details><summary>Answer</summary>

With tilt 0.05 and 3,000 pairs, both lengths are about 0.009, and the fan is half open.

With 300 pairs, the shortest of the 50 needles is 0.79 long, and the typical one 0.95. Every house has appeared only about 25 times, so by chance single houses look strongly connected or almost isolated. The observer spends part of its numbers on these accidents, and that part doesn't show up in the plane of the two splits.
The count arrow still predicts the angle to about 5° for the typical observer, but for one in ten it is off by 20° or more. The two-split picture is an approximation. It is good as long as the noise is small compared with the distance to the *other* eigenvalues.

</details>

## Summary of 2️⃣

- Two observers with different samples of the same town can learn different mixtures of the same two splits. Each mixture is clean, and each is the best answer for its own sample.
- In the plane of the two splits, the needle points at half the angle of an arrow made of pair counts. For the full observer this is an approximation: within about 1° for the typical observer with 10,000 pairs, but far off for the few whose arrow is very short. The arrow of the true town is half the eigengap long. The sample adds a random arrow.
- More data shrinks the random arrow. That helps if the true arrow has a length. At a tie it has none, and more data doesn't bring the observers together.
- One number, the angle of the arrow, carries almost all of the disagreement. We tested that by patching, with a wrong donor, the other two numbers of the block and the 273 numbers outside it as controls.
- Eq. 3 is a promise for the worst case. A designed change comes as close to it as you like. Random samples stay far below it.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Good views and bad views
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Nuisance in the views

So far a pair of houses was all that an observer could learn from. But what if every photo has a coloured border, and the two photos of a positive pair often have the same border colour? The border says nothing about the house. We call such a detail a **nuisance**. An observer has only a few numbers per house. Would it spend one of them on the border?

Draw the two **houses** from the wide town's table as before. Independently, draw one of four colours for the first photo. With probability `shared`, copy it to the second photo. Otherwise draw a new colour. Even at `shared = 0` the colours sometimes agree by chance.

There are now $24\times 4=96$ different photos. For photos $(z,c)$ and $(z',c')$, the pair probability is $\Pi[z,z']\,((1-s)/16+s\,\mathbf{1}_{c=c'}/4)$, where $s$ is `shared`. 

The paper calls views **good** when they are two separate observations that share only the house, and **bad** when they are two pieces of *one* observation. Two pieces of one photo have the same border, so they share the nuisance as well. Our `shared` turns this up and down.

How much of an embedding is about the colour? Replace each row with the mean of all rows of its colour, and see how much of the variation survives. This is the **nuisance share**, the fraction of the $p$-weighted variance explained by the nuisance label:
$R^2(\text{label}) = \sum_c P(c)\,\|\mathbb{E}_p[\Phi \mid \text{label} = c]\|^2 \,/\, \mathbb{E}_p\|\Phi\|^2$, summed over embedding dimensions, with $\mathbb{E}_p\Phi = 0$.
Turning the axes of the embedding doesn't change this ratio. Then do the same with the house as the label. The two shares needn't add up to 1, because an embedding can also depend on a combination of house and colour.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the nuisance share

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `nuisance_share(Phi, nuisance_labels, state_labels, p)`, which returns `(R2 on the nuisance, R2 on the state)` for an embedding `Phi` of shape `[N, k]`, integer label tensors of shape `[N]`, and marginal `p`.
Assume every weight is positive. Normalise `p` to sum to 1, subtract the $p$-weighted mean of `Phi`, and take the ratio from the formula above, summed over all dimensions of `Phi` at once. Raise `ValueError` for a constant embedding. Its total variance is zero, so neither share is defined.

<details><summary>Hint</summary>

Think of the prediction you would make using only a single label. How should the size of that label's group affect both the prediction and its contribution to the numerator?

</details>

<details><summary>Expected output</summary>

All tests in `test_nuisance_share` passed!

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def nuisance_share(Phi: Tensor, nuisance_labels: Tensor, state_labels: Tensor, p: Tensor) -> tuple[float, float]:
    """R^2 of the embedding on the nuisance and on the state: the share of its p-weighted variance explained by each label.

    Both use weighted, centred variation, summed over all coordinates. Reject constant embeddings.
    """
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if (Phi == Phi[0]).all():
        raise ValueError("A constant embedding has no variance to explain.")
    Phi, p = Phi.double(), p.double() / p.sum()
    Phi = Phi - (p[:, None] * Phi).sum(0)
    total = (p[:, None] * Phi.square()).sum()

    def share(labels: Tensor) -> float:
        between = Phi.new_zeros(())
        for c in labels.unique():
            m = labels == c
            mean = (p[m, None] * Phi[m]).sum(0) / p[m].sum()
            between = between + p[m].sum() * mean.square().sum()
        return float(between / total)

    return share(nuisance_labels), share(state_labels)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_nuisance_share(nuisance_share)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the wide town with four border colours and `k = 3` numbers per photo. We slowly raise the share of copied colours. The cell prints the largest eigenvalues of $K$ (after the constant one) and the two shares.

**Make a prediction first:** when half of all pairs have a copied colour, how much of the embedding will be about the colour?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

Pi_state = utils.ring_world(WIDE_TILT)
for shared in (0.0, 0.5, 0.65, 0.7, 0.8):
    Pi, state, nuisance = utils.nuisance_world(Pi_state, 4, shared)
    Phi, mu = spectral_embedding(Pi, 3)
    nuisance_r2, state_r2 = nuisance_share(Phi, nuisance, state, Pi.sum(1))
    print(f"shared = {shared:<4}: eigenvalues mu_1..mu_6 = {[round(float(m), 3) for m in mu[1:7]]}; "
          f"share on colour {nuisance_r2:.3f}, on house {state_r2:.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">shared = 0.0 : eigenvalues mu_1..mu_6 = [0.769, 0.677, 0.631, 0.0, 0.0, 0.0]; share on colour 0.000, on house 1.000
shared = 0.5 : eigenvalues mu_1..mu_6 = [0.769, 0.677, 0.631, 0.5, 0.5, 0.5]; share on colour 0.000, on house 1.000
shared = 0.65: eigenvalues mu_1..mu_6 = [0.769, 0.677, 0.65, 0.65, 0.65, 0.631]; share on colour 0.333, on house 0.667
shared = 0.7 : eigenvalues mu_1..mu_6 = [0.769, 0.7, 0.7, 0.7, 0.677, 0.631]; share on colour 0.667, on house 0.333
shared = 0.8 : eigenvalues mu_1..mu_6 = [0.8, 0.8, 0.8, 0.769, 0.677, 0.631]; share on colour 1.000, on house 0.000</pre>

</details>

Copying half of the colours changes nothing at all, and a little more changes everything. Why is there a threshold?

<details><summary>Answer</summary>

The colour has to compete with the splits of the town for the three places in the embedding. The highest eigenvalues win.

Take a number that depends only on the colour. If the colour was copied, the partner has the same number. If not, the partner's number is random, 0 on average. So the average agreement of the pair is exactly $s$, and $s$ is the eigenvalue of every colour direction. There are three of them, because four colours with mean 0 leave three free numbers.
The splits of the wide town have eigenvalues 0.769, 0.677 and 0.631. At $s=0.5$ the colour loses all three places. At 0.65 it beats the third split, at 0.7 also the second, and at 0.8 all of them. Each place is worth one third of the variance.

At 0.65 one place is left for three equally good colour directions. That's a tie again. *Which* colour difference gets in is arbitrary, and two observers may choose differently.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Do two modalities still agree?

An observer that follows the border colour isn't wrong. It has the lowest loss for its pairs. So what is the harm?

Let a second observer read *descriptions* of the same houses. Descriptions have a nuisance of their own, one of four writing styles. This observer has good views: the two descriptions of a pair are always written independently.
Now take one house, one photo of it and one description of it. The border colour of the photo and the style of the description have nothing to do with each other. How far apart are the two embeddings, after the best rotation?

This is `misalignment` again, with one complication. A house has 4 photos and 4 descriptions, and any of the 16 combinations can occur. You don't have to go through them. Expand the square:

$$\mathbb{E}\,\big\|\Phi_1(\text{photo})-Q\,\Phi_2(\text{description})\big\|^2=\mathbb{E}\|\Phi_1\|^2+\mathbb{E}\|\Phi_2\|^2-2\,\mathbb{E}\big[\Phi_1\cdot Q\,\Phi_2\big].$$

Look at the last term for one fixed house $z$. Colour and style are independent, so the average of the product is the product of the averages. Let $m_1(z)$ be the mean of $\Phi_1$ over the photos of house $z$, and $m_2(z)$ the mean of $\Phi_2$ over its descriptions. Then

$$\mathbb{E}\big[\Phi_1\cdot Q\,\Phi_2\big]=\sum_z p(z)\;m_1(z)\cdot Q\,m_2(z).$$

**Only the house means matter.** Collect them in the `[k, k]` matrix $C=\sum_z p(z)\,m_1(z)\,m_2(z)^\top$. The best rotation makes the sum as large as the sum of the singular values of $C$, $\sigma_1+\dots+\sigma_k$. So

$$\text{error}^2=\mathbb{E}\|\Phi_1\|^2+\mathbb{E}\|\Phi_2\|^2-2\,(\sigma_1+\dots+\sigma_k).$$

<details><summary>Help - why the sum of the singular values?</summary>

This is your Procrustes problem again. The sum is $\sum_{ij} Q_{ij}\,C_{ij}$. Write $C=U\Sigma V^\top$. With $Q=UV^\top$ the sum is $\sigma_1+\dots+\sigma_k$. For any other orthogonal $Q$ it is $\sum_i\sigma_i\,R_{ii}$ with the orthogonal matrix $R=U^\top QV$. No entry of an orthogonal matrix is larger than 1, so it can't get more.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the error between two modalities

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `cross_modal_error(Phi1, house1, p1, Phi2, house2, p2)`, the RMS error after the best rotation (the *root* of the formula above).

`Phi1` is `[N1, k]`, one row per photo. `house1` has the house index of each photo, and `p1` the photo's probability. The same goes for the descriptions. The two tables can have different lengths and any order of rows. Every house 0, 1, ... appears in both, with the same total probability.

Don't assume that the embeddings are whitened. Compute the two mean squared lengths.

<details><summary>Hint</summary>

First make a table with one row per house: the weighted mean of the photo embeddings of that house. What do the weights within a house have to sum to?

If your error is too small, check the weight of a house in $C$. If it's too large, check that you used *singular* values: the diagonal of $C$ depends on the axes, and the two observers have different axes.

</details>

<details><summary>Expected output</summary>

All tests in `test_cross_modal_error` passed!

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def cross_modal_error(Phi1: Tensor, house1: Tensor, p1: Tensor, Phi2: Tensor, house2: Tensor, p2: Tensor) -> float:
    """RMS distance, after the best rotation, between the embeddings of two observations of one house with independent nuisances."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n_houses, k = int(house1.max()) + 1, Phi1.shape[1]

    def house_means(Phi: Tensor, house: Tensor, p: Tensor) -> tuple[Tensor, Tensor]:
        p_house = t.zeros(n_houses, dtype=t.float64).index_add(0, house, p.double())
        sums = t.zeros(n_houses, k, dtype=t.float64).index_add(0, house, p.double()[:, None] * Phi.double())
        return sums / p_house[:, None], p_house

    means1, p_house = house_means(Phi1, house1, p1)
    means2, _ = house_means(Phi2, house2, p2)
    C = (p_house[:, None] * means1).T @ means2
    lengths = (p1 * Phi1.double().square().sum(1)).sum() + (p2 * Phi2.double().square().sum(1)).sum()
    return float((lengths - 2 * t.linalg.svdvals(C).sum()).clamp_min(0).sqrt())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_cross_modal_error(cross_modal_error)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now both observers learn from samples, as in Part 2. The description observer always has good views. The photo observer has pairs in which 0%, 50%, 65%, 70% or 80% of the colours were copied. Each pile has between 3,000 and 10 million pairs, and `k = 3`. The last column uses the exact tables, as if the piles were infinite.

**Make a prediction first:** you know how many of the three directions go to the colour: 0, 0, 1, 2 and 3. What does the error do with more and more data, in each of the five cases?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PAIR_COUNTS = (3_000, 10_000, 100_000, 1_000_000, 10_000_000)
Pi_text, house_text, _ = utils.nuisance_world(Pi_state, 4, 0.0)  # good views: nothing but the house is shared
p_text = Pi_text.sum(1)

def modality_gap(Pi_photo: Tensor, Pi_description: Tensor, house_photo: Tensor) -> float:
    """The error between the best photo observer and the best description observer for two tables of pairs."""
    photo, description = spectral_embedding(Pi_photo, 3)[0], spectral_embedding(Pi_description, 3)[0]
    return cross_modal_error(photo, house_photo, Pi_photo.sum(1), description, house_text, p_text)

gaps, floors = {}, {}
print(f"{'colour copied':>13} " + "".join(f"{n:>12,}" for n in PAIR_COUNTS) + f"{'exact tables':>14}{'squared':>9}")
for shared in (0.0, 0.5, 0.65, 0.7, 0.8):
    Pi_photo, house_photo, _ = utils.nuisance_world(Pi_state, 4, shared)
    gaps[shared] = [
        [modality_gap(utils.sample_pairs(Pi_photo, n, seed), utils.sample_pairs(Pi_text, n, 1000 + seed), house_photo) for seed in range(30)]
        for n in PAIR_COUNTS
    ]
    floors[shared] = modality_gap(Pi_photo, Pi_text, house_photo)
    print(f"{shared:>13.0%} " + "".join(f"{np.median(errors):>12.3f}" for errors in gaps[shared]) + f"{floors[shared]:>14.3f}{floors[shared] ** 2:>9.2f}")
utils.plot_modality_gap(PAIR_COUNTS, gaps, floors)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/modality_gap.png" width="760">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">colour copied        3,000      10,000     100,000   1,000,000  10,000,000  exact tables  squared
           0%        0.311       0.169       0.054       0.017       0.005         0.000     0.00
          50%        0.358       0.192       0.060       0.020       0.006         0.000     0.00
          65%        1.413       1.389       1.395       1.404       1.411         1.414     2.00
          70%        1.747       1.895       1.967       1.991       1.997         2.000     4.00
          80%        2.290       2.381       2.429       2.443       2.447         2.449     6.00</pre>

</details>

In Part 2 more data was the cure, unless there was a tie. What is different here?

<details><summary>Answer</summary>

With 0% or 50% copied colours, no direction goes to the colour. The two observers agree better and better, as in Part 2.

In the other three cases more data doesn't help. At 65% the error stays where it is. At 70% and 80% **more data even makes the agreement worse**: the error climbs. All three end at the value for exact tables, and its square is exactly 2, 4 and 6:
**2 for every direction spent on the colour.** The photo observer's colour direction has mean 0 in every house, so it adds nothing to $C$. A whole singular value is missing, and that costs $2\times1$.
With little data, noise mixes a bit of the house into the colour directions, and that bit helps. With more data the photo observer gets better at *its* task, and following the colour is part of that task.

This is a theorem of the paper. A bad-view JEPA that spends $r$ of its $k$ directions on a nuisance has a squared error of at least $2r$ to *any* observer of another modality ([Theorem 3 and Proposition 3](https://arxiv.org/pdf/2610.39302#page=5)). With all three directions gone, the error is $\sqrt6$, the worst possible value for $k=3$.

The number of copied colours isn't what counts. At 50% the views share a lot, but the colour doesn't beat any split of the town, and the harm is zero.

</details>

## What "improving" means

More data can't bring this error down, and neither can a better rotation. You have to change **the pairs**. That's the second half of the paper's title.

Look at how pairs are usually made. Two crops of one photograph share its light and its viewpoint. Two masked copies of one sentence share its wording. The start of a text and its continuation share their author and style.
All of these are two pieces of *one* observation, so by the paper's definition they are bad views. The last one is how language models learn: **next-token prediction**.
The paper's advice is to pair two *different* observations of one scene, for example two captions by different people. Then only the scene is shared.

Be careful with language models. The theorem is about a JEPA with whitening, and next-token prediction isn't exactly that. The authors call it a prediction and test it with experiments. You'll find their numbers in the Bonus.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How many shared examples fix the rotation?

When two observers do agree, they agree up to *one unknown rotation*. To use what you know about one model in the other, you need that rotation. Suppose that both observers have seen a few **anchor** states, and you know which embedding belongs to which. Fit the rotation on the anchors, then rotate all other states. Do they land on their partners?

[11.2](../../../chapter11_representation_geometry/exercises/part2_cca_svcca_alignment/11.2_CCA_SVCCA_and_Representation_Alignment_exercises.ipynb) Part 3 asked this for two layers of GPT-2, with the same control: a fit on shuffled pairs. Here we know the right answer for every state.

We leave the ring and use random worlds with 30 states and `k = 3`. Observer 1 has the table of the world. Observer 2's table is the same, with every entry multiplied by $\exp(\sigma\cdot\text{noise})$. Most of these worlds are *narrow*: the typical gap below the third direction is only about 0.016.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - find the partner with a few anchors

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `anchor_accuracy(Phi_src, Phi_tgt, p, anchors, partners)`.

1. Fit the rotation with your `weighted_procrustes`, so that the source rows `anchors` land on the target rows `partners`. Use the weights `p[anchors]`.
2. Rotate all states that are *not* in `anchors`. For each, find the nearest row (Euclidean) of the whole target table.
3. Return the fraction whose nearest row is the same state.

With `partners = anchors` this is the real map. With shuffled partners it's the control. Raise a `ValueError` if there are fewer than `k` anchors.

<details><summary>Hint</summary>

Which argument of `weighted_procrustes` is the one that gets rotated? And why would it be a mistake to count the anchors in the score?

</details>

<details><summary>Expected output</summary>

All tests in `test_anchor_accuracy` passed!

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def anchor_accuracy(Phi_src: Tensor, Phi_tgt: Tensor, p: Tensor, anchors: Tensor, partners: Tensor) -> float:
    """Fit a rotation from source rows `anchors` to target rows `partners`. How often is another state's nearest target row its own?"""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n, k = Phi_src.shape
    if len(anchors) < k:
        raise ValueError(f"need at least k = {k} anchors to fix a rotation, got {len(anchors)}")
    Q = weighted_procrustes(Phi_tgt[partners], Phi_src[anchors], p[anchors])
    others = t.tensor([state for state in range(n) if state not in set(anchors.tolist())])
    nearest = t.cdist(Phi_src[others].double() @ Q.T, Phi_tgt.double()).argmin(1)
    return float((nearest == others).double().mean())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_anchor_accuracy(anchor_accuracy)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now 30 random worlds for each noise level. We try 3, 4, 8 and 16 anchors. The control uses 8 anchors and gives each one the partner of the next.

**Make a prediction first:** at σ = 0.2 the two tables differ. What will help more, twice as many anchors or a smaller `misalignment` between the two observers?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

mapped = {}
print(f"{'sigma':>6}{'3 anchors':>11}{'4':>7}{'8':>7}{'16':>7}{'shuffled':>10}{'median misalignment':>21}{'correlation with accuracy':>27}")
for sigma in (0.0, 0.1, 0.2, 0.4):
    table, errors = [], []
    for seed in range(30):
        Pi1, Pi2 = utils.edit_world_pair(seed, 30, sigma)
        generator = make_generator(seed + 1)
        source, target = spectral_embedding(Pi1, 3)[0], spectral_embedding(Pi2, 3)[0] @ utils.random_rotation(3, generator)
        weights, order = Pi1.sum(1), t.randperm(30, generator=generator)
        row = [anchor_accuracy(source, target, weights, order[:n], order[:n]) for n in (3, 4, 8, 16)]
        table.append([*row, anchor_accuracy(source, target, weights, order[:8], order[:8].roll(1))])
        errors.append(misalignment(target, source, weights))
    mapped[sigma] = (errors, [row[2] for row in table])
    means = np.mean(table, axis=0)
    correlation = f"{np.corrcoef(*mapped[sigma])[0, 1]:.2f}" if sigma else "-"
    print(f"{sigma:>6}{means[0]:>11.2f}{means[1]:>7.2f}{means[2]:>7.2f}{means[3]:>7.2f}{means[4]:>10.2f}{np.median(errors):>21.2f}{correlation:>27}")
utils.plot_anchor_accuracy(mapped)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/anchor_accuracy.png" width="620">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"> sigma  3 anchors      4      8     16  shuffled  median misalignment  correlation with accuracy
   0.0       1.00   1.00   1.00   1.00      0.04                 0.00                          -
   0.1       0.77   0.85   0.89   0.88      0.04                 0.26                      -0.94
   0.2       0.59   0.67   0.73   0.74      0.05                 0.50                      -0.94
   0.4       0.22   0.31   0.39   0.44      0.04                 0.98                      -0.80</pre>

</details>

Why do three anchors suffice at σ = 0? And what limits the map at σ = 0.2?

<details><summary>Answer</summary>

At σ = 0 the two embeddings are exact rotations of each other. A rotation of three-dimensional space is fixed once you know where three independent vectors go ([Proposition 2](https://arxiv.org/pdf/2610.39302#page=4)). So this row had to be 1.00. The shuffled control stays near 1 in 30, a pure guess.

At σ = 0.2 a few more anchors help a little, because they average out the errors of single anchors. Beyond 8 there is nothing left to gain. What limits the map is the difference between the observers themselves: in worlds with a small `misalignment` almost every state finds its partner, in worlds with a large one few do.

So the quantity from Part 2 decides what you can do with two models. Shared examples can *find* the rotation. They can't make two observers agree.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- A shared nuisance enters the embedding when its eigenvalue beats a split of the town. Below that threshold it leaves no trace. Above it, a useful direction is lost.
- Each direction spent on a nuisance adds 2 to the squared error with every other modality. More data doesn't repair this. It makes the observer follow the nuisance more exactly.
- The remedy is to change the pairs: two separate observations of one scene instead of two pieces of one observation.
- A few anchors find the rotation between two observers. How useful it is depends on their misalignment.

## What did we establish?

| Claim | Experiment that supports it | What it could have shown instead |
|---|---|---|
| The best embedding is unique up to rotation if there is an eigengap | Six observers trained from random starts agree in the wide and narrow towns, not in the tied one (Part 1) | Disagreement at a small gap, or a worse loss where they disagree |
| A sample turns the observer inside the plane of the two splits | Needles of length almost 1 that point in different directions (Part 2) | Short needles: observers that learned noise |
| The turn is almost entirely decided by one number, the angle of the count arrow | Predicted against measured angles, and patches of the angle alone, with four controls (Part 2) | An error that stays high after the patch, or falls after a control patch |
| Eq. 3 holds, and no smaller constant would do | 300 random worlds, 1,800 pairs of samples, and your designed change with $\varepsilon\to0$ (Part 2) | One error above the bound |
| A shared nuisance can push out a useful direction | Colour and house shares at five levels of copying (Part 3) | A gradual mixture instead of a threshold |
| Each lost direction costs 2 in squared error with another modality, whatever the amount of data | Errors at five pile sizes and with exact tables. Controls: 0% and 50% copied colours (Part 3) | An error that keeps falling with more data in the bad worlds, or a floor in the good ones |
| Misalignment limits what a fitted rotation can do | Accuracy with 3 to 16 anchors in 30 worlds per noise level, against shuffled partners (Part 3) | Accuracy that keeps rising with more anchors |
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
You have an arrow made of pair counts, a needle that follows it, and a bound for the worst case. How far does this picture carry you in experiments you haven't seen?

Following Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)*, predict each result before you run anything. If you miss, compare your reasoning with the reveal.

**How it works**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran: **Easy** is something you built, used on a case it was designed for; **Medium** is one setting beyond the range you ran; **Hard** is a regime you never saw.

**Scoring.** The right interval earns full points and any other interval earns nothing. There are 10 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20-25 minutes on this quiz.
> ```

**The scale.** Every answer is an RMS error after the best rotation. For one number per house, 0 is perfect agreement, 0.765 is the median for two random mixtures and $\sqrt2\approx1.41$ is the worst case. For two numbers per house the worst case is 2.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A town in between &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 2 points

**From the lesson.** You measured the narrow town (tilt 0.01, gap 0.0037) for six pile sizes. Look up its row in the output, or its curve in the left plot.

**This question changes.** The tilt is four times larger, 0.04, and so is the gap: 0.0148. Each observer has 10,000 pairs.

```diff
- Pi = utils.ring_world(0.01)
+ Pi = utils.ring_world(0.04)
  runs = [misalignment_and_bound(utils.sample_pairs(Pi, 10_000, seed), utils.sample_pairs(Pi, 10_000, 1000 + seed), 1) for seed in range(100)]
```

**What is the median error over the 100 pairs of observers?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.2 | 0.2 to 0.5 | 0.5 to 0.9 | 0.9 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Two houses on the same side &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 2 points

**From the lesson.** In the wide town, with one number per house, an observer who confuses houses 0 and 1 (both in A) had no error. One who confuses houses 0 and 12 (in C) had an error of 0.55.

**This question changes.** The observer confuses house 0 (in A) with house 6 (in B). Both are on the same side of AB | CD. And now the embedding has **two** numbers per house.

```diff
  Pi = towns["wide"]
- merged, index = utils.merge_states(Pi, 0, 1)
+ merged, index = utils.merge_states(Pi, 0, 6)
  lifted = utils.lift_merged_kernel(merged, index, Pi.sum(1))
- err, bound = misalignment_and_bound(Pi, lifted, 1)
+ err, bound = misalignment_and_bound(Pi, lifted, 2)
```

**What is the error?** Write down the two numbers of houses 0 and 6 before you decide.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.15 | 0.15 to 0.3 | 0.3 to 0.45 | 0.45 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. The tied town with two numbers per house &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 2 points

**From the lesson.** In the tied town, two observers with 10,000 pairs each are as far apart as two random mixtures. Its eigenvalues after the constant one are 0.723, 0.723, 0.631, ...

**This question changes.** Every observer may keep two numbers per house.

```diff
  Pi = towns["tied"]
- runs = [misalignment_and_bound(utils.sample_pairs(Pi, 10_000, seed), utils.sample_pairs(Pi, 10_000, 1000 + seed), 1) for seed in range(100)]
+ runs = [misalignment_and_bound(utils.sample_pairs(Pi, 10_000, seed), utils.sample_pairs(Pi, 10_000, 1000 + seed), 2) for seed in range(100)]
```

**What is the median error over the 100 pairs of observers?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.2 | 0.2 to 0.4 | 0.4 to 0.7 | 0.7 to 1 | 1 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Two observers with a common source &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 2 points

**From the lesson.** Same tied town, one number per house, 10,000 pairs each. The two piles were drawn separately.

**This question changes.** The piles overlap, like two data sets that were both collected from the web. 9,000 pairs are the same for both observers. Only 1,000 pairs of each observer are its own.

```diff
  Pi = towns["tied"]
- first, second = utils.sample_pairs(Pi, 10_000, seed), utils.sample_pairs(Pi, 10_000, 1000 + seed)
+ first, second = utils.sample_overlapping_pairs(Pi, n_shared=9_000, n_own=1_000, seed=seed)
  err, bound = misalignment_and_bound(first, second, 1)
```

**What is the median error over 400 such pairs of observers?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.02 | 0.02 to 0.05 | 0.05 to 0.1 | 0.1 to 0.2 | 0.2 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. The same push, straight up &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In the narrow town the arrow is $(x, 0)$. The designed change moved about 9 of 10,000 pairs, which pushed the tip to the left by $1.01\,x$. The error was 1.41 and the bound 1.43.

**This question changes.** You push the tip by the same distance, but *up*: A-C loses pairs and B-D gains them. This again moves about 9 of 10,000 pairs, and the bound is again 1.43.

```diff
  Pi = towns["narrow"]
  x = float(count_arrow(utils.group_shares(Pi))[0])
- changed = worst_change(Pi)                   # the tip moves left by 1.01 x
+ changed = utils.push_arrow_up(Pi, 1.01 * x)  # the tip moves up by 1.01 x
  err, bound = misalignment_and_bound(changed, Pi, 1)
```

**What is the error?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.2 | 0.2 to 0.5 | 0.5 to 0.9 | 0.9 to 1.3 | 1.3 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Your answers

Fill in every answer before you open any Reveal below.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # "a" to "e"
    "Q4": "",  # "a" to "e"
    "Q5": "",  # "a" to "e"
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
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
The next cell contains the key and scores your answers. Finish all five predictions first.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz
quiz = Quiz({
    "Q1": Interval("c", points=2),
    "Q2": Interval("e", points=2),
    "Q3": Interval("a", points=2),
    "Q4": Interval("d", points=2),
    "Q5": Interval("b", points=2),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: a town in between</summary>

**Answer: c.** The median error is **0.374**.

**The mental model.** What counts is the length of the true arrow compared with the size of the cloud. The arrow is 4 times longer than in the narrow town. The cloud shrinks like $1/\sqrt{\text{pairs}}$, so a cloud 4 times smaller needs 16 times more pairs.
The new town with 10,000 pairs should therefore look like the narrow town with 160,000 pairs. In the sweep, the narrow town has 0.415 at 100,000 pairs and 0.109 at a million.

If you chose d, you may have used the narrow town's error at 10,000 pairs, 0.80. If you chose b, you may have divided that error by 4. But 0.80 is about what random needles give. More noise can't push the *median* much higher, so at that level the error no longer tells you how large the noise is.

</details>

<details>
<summary>Reveal - Q2: two houses on the same side</summary>

**Answer: e.** The error is **0.638**. With one number per house it is 0.000.

**The mental model.** The first number is $+1$ for both houses. The second number belongs to BC | DA: it is $+1$ for house 0 and $-1$ for house 6. So the second direction sees the two houses as opposites, exactly as the first direction sees houses 0 and 12. That confusion cost 0.55 with one number per house, so expect something of the same size here.

If you chose a, you carried over the result for one number. If you chose c, you may have computed only the direct damage. Two houses that have to meet halfway between $+1$ and $-1$ give $\sqrt{2/24}=0.29$. But the confused observer also has a different table, and its best answer moves for the other houses too.

The figure below also shows houses 0 and 12 with two numbers: 1.418. That confusion costs one mixture of the first two splits so much of its score that a third split, AC | BD, takes its place. Then one of the two numbers is about something else entirely, and that alone costs $\sqrt2$.

</details>

<details>
<summary>Reveal - Q3: the tied town with two numbers per house</summary>

**Answer: a.** The median error is **0.108**, against 0.871 with one number per house.

**The mental model.** The two tied directions are now *both* kept. The observers still choose different mixtures inside this plane, but turning axes inside the kept plane costs nothing: the best rotation removes it.
What remains is the tilt of the plane itself. The gap that matters is now the one below the *second* direction, $0.723-0.631=0.092$. That's as large as the wide town's gap.

This is the practical advice behind the theorem: **cut where the spectrum has a gap.** With three numbers per house the error falls to 0.065, because the next eigenvalue is far below. And the "good" wide town does *worse* than the tied one with two numbers (0.139), because its gap below the second direction is only 0.046.

If you chose d or e, you treated a tie inside the kept directions like a tie at the edge. If you expected exactly 0: the samples still differ, so the plane still moves a little.

</details>

<details>
<summary>Reveal - Q4: two observers with a common source</summary>

**Answer: d.** The median error is **0.127**, against 0.871 for separate piles.

**The mental model.** The true arrow has length zero, so each observer follows the arrow of its own pile. Most of that arrow comes from the 9,000 shared pairs and is the *same* for both. Random errors in counts grow like the square root of the number of pairs.
So the shared part has a size of about $\sqrt{9000}\approx95$ and each private part about $\sqrt{1000}\approx32$. The two private parts are independent, so together they separate the arrows by about $\sqrt2\times32\approx45$, almost half of the shared part.
Only the sideways part of this separation turns an arrow. On average that is about 32 of the 45, one third of the shared part, so the angle between the arrows is about 18°. The needles turn half as far, 9°, and $2\sin(4.5°)=0.16$. This is a rough average (a root mean square), and the median is a little smaller.

Now think about what the two observers agree *on*. The town has no favourite mixture. They agree about an accident in the data they share. If you see that two large models have similar representations, and both were trained on the web, then this is a rival explanation to "both found the structure of the world".

If you chose c, you may have taken 10% of 0.871, because 10% of the pairs differ. If you chose e, you may have taken $\sqrt{0.1}$ of it, or the whole fan. Both start from 0.871, but that's the level of random needles, not the size of the noise. Start from the arrow instead.

</details>

<details>
<summary>Reveal - Q5: the same push, straight up</summary>

**Answer: b.** The error is **0.393**, with the same bound of 1.428.

**The mental model.** The new arrow is $(x,\,1.01\,x)$. It points up and to the right, at 45°. The needle turns by half of that, 22.6°, and the error is $2\sin(11.3°)=0.39$. The push to the left had to turn the arrow by 180°, because it carried the tip across the cross.

So the size of a change doesn't tell you the damage. The bound sees only the size, and it's the same for both. The *direction* of the push decides.

If you chose e, you used the size alone. If you chose c, you may have forgotten to halve the angle: a needle at 45° gives 0.77. If you chose a, you may have thought that nothing happens until the tip reaches the cross. That's true for a push straight to the left: with half of the designed change the error is exactly 0.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Reproduce Q3, then change `k` and the town. Which combinations of town and `k` give observers that agree? Compare with the gap that the cell prints.

```python
town, k, n_pairs = "tied", 2, 10_000
_, mu = spectral_embedding(towns[town], k)
runs = [misalignment_and_bound(utils.sample_pairs(towns[town], n_pairs, seed), utils.sample_pairs(towns[town], n_pairs, 1000 + seed), k) for seed in range(100)]
print("gap below the last direction we keep:", float(mu[k] - mu[k + 1]))
print("median error:", np.median([error for error, _ in runs]))
```

## The runs behind this quiz

This cell runs the five experiments and checks the key.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right

def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]

def separate_piles(Pi: Tensor, n_pairs: int, k: int, n_runs: int = 100) -> list[float]:
    """Errors between pairs of observers whose piles were drawn separately."""
    return [misalignment_and_bound(utils.sample_pairs(Pi, n_pairs, seed), utils.sample_pairs(Pi, n_pairs, 1000 + seed), k)[0] for seed in range(n_runs)]

started = time.perf_counter()
q1 = separate_piles(utils.ring_world(0.04), 10_000, 1)
print(f"Q1: tilt 0.04, 10,000 pairs, k = 1: median {np.median(q1):.3f} (even seeds {np.median(q1[::2]):.3f}, odd seeds {np.median(q1[1::2]):.3f})")
q2 = {}
for other, k in [(6, 2), (6, 1), (12, 2)]:
    merged, index = utils.merge_states(towns["wide"], 0, other)
    q2[(other, k)] = misalignment_and_bound(towns["wide"], utils.lift_merged_kernel(merged, index, towns["wide"].sum(1)), k)[0]
print(f"Q2: confuse 0 and 6: k = 2 {q2[(6, 2)]:.3f}, k = 1 {q2[(6, 1)]:.3f}. Confuse 0 and 12, k = 2: {q2[(12, 2)]:.3f}")
q3 = {k: separate_piles(towns["tied"], 10_000, k) for k in (1, 2, 3)}
wide_two = separate_piles(towns["wide"], 10_000, 2)
print(f"Q3: tied town, 10,000 pairs: " + ", ".join(f"k = {k} median {np.median(v):.3f}" for k, v in q3.items())
      + f" (k = 2: even seeds {np.median(q3[2][::2]):.3f}, odd seeds {np.median(q3[2][1::2]):.3f}). Wide town, k = 2: {np.median(wide_two):.3f}")
q4 = [misalignment_and_bound(*utils.sample_overlapping_pairs(towns["tied"], 9_000, 1_000, seed), 1)[0] for seed in range(400)]
print(f"Q4: tied town, 9,000 of 10,000 pairs shared: median {np.median(q4):.3f} (even seeds {np.median(q4[::2]):.3f}, odd seeds {np.median(q4[1::2]):.3f})")
x = float(count_arrow(utils.group_shares(towns["narrow"]))[0])
up = utils.push_arrow_up(towns["narrow"], 1.01 * x)
half = towns["narrow"] + 0.5 * (worst_change(towns["narrow"]) - towns["narrow"])
q5, q5_bound = misalignment_and_bound(up, towns["narrow"], 1)
q5_half, _ = misalignment_and_bound(half, towns["narrow"], 1)
moved = 10_000 * float((up - towns["narrow"]).clamp_min(0).sum())
print(f"Q5: push up by 1.01 x: {moved:.1f} of 10,000 pairs moved, error {q5:.3f}, bound {q5_bound:.3f}. Half of the push to the left: error {q5_half:.3f}")
print(f"key runs took {time.perf_counter() - started:.0f} s")

utils.plot_quiz_runs([
    ("Q1. Tilt 0.04", {"10,000 pairs": q1}),
    ("Q2. Confuse two houses, wide", {"0, 6\nk = 1": [q2[(6, 1)]], "0, 6\nk = 2": [q2[(6, 2)]], "0, 12\nk = 2": [q2[(12, 2)]]}),
    ("Q3. Tied town, 10,000 pairs", {f"k = {k}": v for k, v in q3.items()}),
    ("Q4. Tied town, k = 1", {"separate\npiles": q3[1], "90%\nshared": q4}),
    ("Q5. One push, narrow town", {"left,\nhalf": [q5_half], "up": [q5], "left": [aimed["your change, narrow"][0]]}),
])

# The written key must match what these runs produced.
EDGES = {"Q1": [0.05, 0.2, 0.5, 0.9], "Q2": [0.05, 0.15, 0.3, 0.45], "Q3": [0.2, 0.4, 0.7, 1.0],
         "Q4": [0.02, 0.05, 0.1, 0.2], "Q5": [0.2, 0.5, 0.9, 1.3]}
measured = {"Q1": np.median(q1), "Q2": q2[(6, 2)], "Q3": np.median(q3[2]), "Q4": np.median(q4), "Q5": q5}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
print(f"whole notebook so far: {time.perf_counter() - run_started:.0f} s")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1200">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: tilt 0.04, 10,000 pairs, k = 1: median 0.374 (even seeds 0.373, odd seeds 0.374)
Q2: confuse 0 and 6: k = 2 0.638, k = 1 0.000. Confuse 0 and 12, k = 2: 1.418
Q3: tied town, 10,000 pairs: k = 1 median 0.871, k = 2 median 0.108, k = 3 median 0.065 (k = 2: even seeds 0.104, odd seeds 0.115). Wide town, k = 2: 0.139
Q4: tied town, 9,000 of 10,000 pairs shared: median 0.127 (even seeds 0.128, odd seeds 0.126)
Q5: push up by 1.01 x: 9.3 of 10,000 pairs moved, error 0.393, bound 1.428. Half of the push to the left: error 0.000
key runs took 2 s
The key matches the runs: {'Q1': 'c', 'Q2': 'e', 'Q3': 'a', 'Q4': 'd', 'Q5': 'b'}
whole notebook so far: 19 s</pre>

</details>

<details><summary>Help - how should I read this figure?</summary>

A small dot is one pair of observers, and a black bar is the median. A diamond is a result without any randomness. All panels share the same vertical axis. For `k = 1` the worst case is 1.41, for `k = 2` it is 2.

</details>

## What this quiz tested

- What counts is the length of the true arrow compared with the noise, not the gap alone.
- Which distinctions survive depends on how many numbers you keep.
- A tie *inside* the directions you keep is harmless. A tie at the edge is not.
- Two observers can agree because they share data, not because they found the same truth.
- The size of a change isn't its damage. What counts is how far it turns the arrow, and the needle turns half as far.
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
## Does this happen in trained models?

Our observers are tables with 24 numbers. Two results suggest that the same thing happens in real networks.

- [Figure 6 of the paper](https://arxiv.org/pdf/2610.39302#page=8) aligns an image encoder and a text encoder with one rotation and then looks at each direction separately. The correlation is 0.70 along the first principal direction of the text embedding and falls to about 0.1 by the 60th.
  The authors read this as "directions separated by large gaps are protected". They also name a rival explanation: noise in directions with little variance would give the same picture. Which experiment from Part 2 could tell the two apart?
- [Li et al., *Convergent Learning*](https://arxiv.org/abs/1511.07543) trained the same convolutional network from different random starts. They report that groups of units often span the same low-dimensional subspace in several networks, while the single units inside it differ. That is our fan of needles in one plane.

### Try it on GPT-2

This optional snippet loads GPT-2 small (about 550 MB if you don't have it). It takes the 50,257 token embeddings, draws two separate halves of 16,000 tokens each, and computes the principal directions of each half.
These are eigenvectors too, of the covariance matrix. For each direction it prints the gap to the next eigenvalue and how well the two halves agree (1 means the same direction, 0 a right angle).

**Make a prediction first:** which directions will agree?

```python
from transformers import GPT2Model
W = GPT2Model.from_pretrained("gpt2").wte.weight.detach().double()

def principal_directions(X):
    X = X - X.mean(0)
    return t.linalg.eigh(X.T @ X / len(X)).eigenvectors.flip(1)

single, plane = [], []
for seed in range(20):
    order = t.randperm(len(W), generator=make_generator(seed))
    first, second = principal_directions(W[order[:16_000]]), principal_directions(W[order[16_000:32_000]])
    single.append((first[:, :14] * second[:, :14]).sum(0).abs())
    plane.append(t.linalg.svdvals(first[:, 9:11].T @ second[:, 9:11]))
X = W - W.mean(0)
mu = t.linalg.eigvalsh(X.T @ X / len(X)).flip(0)
for i in range(14):
    print(f"direction {i + 1:>2}: gap to the next {100 * float(1 - mu[i + 1] / mu[i]):5.1f}%, agreement {float(t.stack(single)[:, i].median()):.2f}")
print("directions 10 and 11 as a plane:", t.stack(plane).median(0).values)
```

<details><summary>Answer</summary>

In our run (a minute on a CPU), directions 1 to 9 agree with 0.85 or more. Then comes a sharp drop. Directions 10 and 11 agree only with 0.36 and 0.39, although directions 12 to 14 recover to between 0.52 and 0.70. The 10th and 11th eigenvalues differ by only 0.9%, the smallest gap in the list.
As a *plane*, the two do much better: the cosines of its two angles are 0.90 and 0.73. They aren't perfect, because the 12th eigenvalue is close as well.

So "the 10th principal component of GPT-2's embeddings" is hardly a property of GPT-2. It depends on which tokens you happened to use. The plane is more trustworthy. Before you interpret a single direction, look at the gaps around it.
Note what this doesn't show: here the *samples of tokens* differ, not two trained models.

</details>

## The paper's Flickr experiment

In [Section 3.1 and Figure 5](https://arxiv.org/pdf/2610.39302#page=8), Balestriero and LeCun train separate image and text encoders. They fit a rotation on 1,014 validation pairs and retrieve a caption from 1,000 test candidates.
A text JEPA trained on different captions of the same photograph gets the right caption first 4.4% of the time on average over three seeds, compared with 2.7% for masked spans and 2.1% for next-token prediction. Uniform guessing gets 0.1%.

Which part of our anchor experiment does the validation fit resemble? Which part would fail if you used the test captions to fit the rotation? The paper also reports that scene identity explains more of the good-view text embedding's variation. Try to explain why an improvement in that measure needn't imply perfect retrieval.

## A different proof of a similar claim

[Ziyin and Chuang, *Proof of a perfect platonic representation hypothesis*](https://arxiv.org/abs/2507.01098) prove a related statement for embedded deep linear networks trained with SGD.
Set the two side by side, assumption by assumption: what plays the role of the finite world, of the shared positives, of the rotation-unique solution, and of the population minimiser?
What is the analogue of an eigengap in their setting, and what breaks in each proof when it fails? The two settings explain different things, and neither theorem is the other's special case.

## An alternative to whitening

Whitening (centring and requiring $\mathbb{E}_p[\Phi\Phi^\top] = I$) is one way to stop collapse. [LeJEPA](https://arxiv.org/abs/2511.08544) uses a different regulariser, SIGReg, which pushes the embedding towards an isotropic Gaussian instead of whitening it.
Does the spectral solution of Part 1 survive that change?
The paper leaves the uniqueness of the minimiser under SIGReg as an assumption. Suppose someone proved uniqueness up to rotation. Which argument would that rescue, Theorem 1 or Eq. 3? Locate the step of the perturbation argument that actually uses a spectral embedding.

## The paper's empirical claims

The authors [report](https://arxiv.org/abs/2610.39302) that their good-view objective reaches a given alignment with about 1/42 as many training samples as next-token prediction on the same corpus. They also compare a 109-million-parameter text JEPA with language models up to 72 billion parameters on alignment benchmarks. Treat these as author-reported claims.
For each, write down the claim with its number, the comparison it rests on, the cheapest run that could contradict it, and the assumption of Theorem 1 that it does **not** meet (the paper's own limitations section says that no experiment meets all of them).

## What this lesson doesn't show

- We never trained a deep network. In Part 1 the observers are tables trained on the exact loss. In Part 2 they are the exact best answers for a sampled table. A real encoder adds its own preferences and training errors.
- All pairs in a pile are drawn independently from one fixed table. Real data sets come from different sources, so their differences don't shrink with more data.
- We chose the ring so that two splits compete. The plane, the needle and the two count formulas belong to this town. Eq. 3 and the role of the eigengap don't depend on it.
- Our largest random-world error was 16% of its bound, the paper's 18%. Both numbers depend on how the worlds were drawn.
- An unsolved exercise for you: your designed change was tight only at the point where the bound equals the worst possible error. How much of the bound can a designed change use while the bound is still below $\sqrt2$? (Push the arrow tip up instead of left, and think about the tangent to a circle.)

For measurements on real models with other training rules, see [19.2](../../../chapter19_platonic_representation_hypothesis/exercises/part2_do_real_models_converge/19.2_Do_Real_Models_Converge_Replicate_and_Critique_the_PRH_exercises.ipynb).

## Further reading

- Balestriero and LeCun, [*Proving and Improving the Platonic Representation Hypothesis with JEPAs*](https://arxiv.org/abs/2610.39302) (2026): Theorems 1 and 2 and Eq. 3.
- Huh et al., [*The Platonic Representation Hypothesis*](https://arxiv.org/abs/2405.07987) (2024): the hypothesis.
- Li et al., [*Convergent Learning: Do different neural networks learn the same representations?*](https://arxiv.org/abs/1511.07543) (2015): shared subspaces, different units.
- Ziyin and Chuang, [*Proof of a perfect platonic representation hypothesis*](https://arxiv.org/abs/2507.01098) (2025): a proof for deep linear networks.
- Balestriero and LeCun, [*LeJEPA*](https://arxiv.org/abs/2511.08544) (2025): SIGReg.
'''
