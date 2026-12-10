# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Rings, planes and the projection trap", "icon": "1-circle-fill", "subtitle": "(20%)"},
    {"title": "Find a circle you didn't plant", "icon": "2-circle-fill", "subtitle": "(30%)"},
    {"title": "Space and time in Mistral", "icon": "3-circle-fill", "subtitle": "(35%)"},
    {"title": "Is it a manifold or a lookup?", "icon": "4-circle-fill", "subtitle": "(15%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [11.6] Feature Manifolds - Days, Months, Space and Time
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
Tuesday and Thursday are two days apart, and so are Saturday and Monday. A model that does date arithmetic might well store
the days of the week on a circle, where "two days later" is the same rotation from every starting day. But how would you
*know*? If you draw seven dots and they sit on a ring, is that a circle in the model, or a circle in your plot?

Here is the real version of the question. GPT-2 Small's layer-7 residual-stream sparse autoencoder has 24,576 latents.
SPOILER_OPENER_GPT2

Mistral 7B, asked about nothing but a city's name, holds a map. SPOILER_OPENER_MISTRAL

This section is about finding such **multi-dimensional features** (features that are a ring or a map rather than a single
direction) and about not fooling yourself while you do it.

**In this section you will:**

- see why a perfect-looking ring in a 2-D plot proves nothing, and build the check that does;
- discover the weekday and month features in GPT-2 by clustering SAE decoder directions, and test whether they are irreducibly two-dimensional;
- probe Mistral for where cities are and when people died, and draw the map it holds;
- check each finding against shuffled labels, random clusters and random features.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.3.1] Linear Probes, [1.3.3] Interpretability with SAEs, [11.1] PCA, SVD and Geometry Controls.

[0.7] Foundations Toolkit, Parts 2 to 4 (PCA, nearest neighbours, ridge regression), is optional background; each method
links to it where it's first used. [11.1] already finds the weekday and month circles in Mistral 7B and *intervenes* on
them, rotating Tuesday into Thursday; this section doesn't repeat that.

**Setup:** SETUP_LINE
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Rings, planes and the projection trap

A direction, a plane and a ring are different things. You'll build a toy calendar whose weekdays really lie on a ring,
and a toy whose seven points are all the same distance apart, and project both onto perfect-looking rings. Then you'll
build the full-space checks (distance stress and a cyclic neighbour score) that tell them apart.

> ##### Learning Objectives
>
> - Distinguish a one-dimensional feature (a direction) from a two-dimensional one (a plane) and a curved one inside it (a ring)
> - Implement PCA, pairwise distances, distance stress and a cyclic neighbour score
> - See that a ring in a 2-D view can be manufactured from points with no cyclic structure at all

### 2️⃣ Find a circle you didn't plant

Following Engels et al., you'll cluster the decoder directions of GPT-2's layer-7 SAE without any labels, find a
cluster that fires on weekday names, rebuild the activations from that cluster alone, and test the result: is it a ring
in full space, and can it be split into two independent one-dimensional features?

> ##### Learning Objectives
>
> - Find groups of SAE latents by the geometry of their decoder directions alone
> - Rebuild activations from one cluster and test the result with the neighbour score and a separability score
> - Use a random cluster of the same size and shuffled day orders as controls

### 3️⃣ Space and time in Mistral

Following Gurnee and Tegmark, you'll read the residual stream of Mistral 7B at the last token of 975 city names and 524
people's names, and fit ridge probes for latitude, longitude and year of death at every layer. Cities are held out by
**country**, so a probe can't just memorise where each country is. You'll draw the map the probe reads out.

> ##### Learning Objectives
>
> - Collect last-token residuals at every layer of a 7B model
> - Implement a ridge probe and R², and evaluate with grouped cross-validation
> - Compare against shuffled-label, random-token-feature and MLP probes

### 4️⃣ Is it a manifold or a lookup?

A probe that reads latitude and longitude could be reading a smooth map, or a table of "which country is this?". You'll
apply Part 1's neighbour check to the city representation and compare it with a country lookup.

> ##### Learning Objectives
>
> - Implement a k-nearest-neighbour overlap between two distance matrices
> - Separate "knows the country" from "knows where in the country"

### 🎯 Held-out Quiz

Five questions about runs you haven't seen: an earlier layer, the month cluster, three probe settings, a probe trained on
Europe and tested on Asia, and GPT-2's layer-2 SAE.

### ☆ Bonus

Train a tiny SAE on a ring and watch it tile the circle; use the longitude probe as a microscope on its own errors; reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code
'''

# ! CELL TYPE: code
# ! FILTERS: [~]
# ! TAGS: []

from IPython import get_ipython

ipython = get_ipython()
ipython.run_line_magic("load_ext", "autoreload")
ipython.run_line_magic("autoreload", "2")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import gc
import itertools
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from IPython.display import display
from jaxtyping import Float, Int
from torch import Tensor

device = t.device("cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter11_representation_geometry"
section = "part6_feature_manifolds"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part6_feature_manifolds.tests as tests
import part6_feature_manifolds.utils as utils

MAIN = __name__ == "__main__"
DAYS, MONTHS = utils.DAYS, utils.MONTHS

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Rings, planes and the projection trap
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Directions, planes and rings

Most of interpretability assumes features are **directions**: one vector $v$, and a feature's value is how far the
activation points along it. A direction can only say "more" or "less". It can't say "Tuesday", in a way that makes
Tuesday next to both Monday and Wednesday, and Sunday next to Monday.

A **circle** can. Put day $i$ of a week of $P = 7$ days at angle $\theta_i = 2\pi i / P$:

$$
c_i = (\cos\theta_i, \sin\theta_i)
$$

Now every day has two neighbours at the same distance, Sunday ($i = 6$) sits next to Monday ($i = 0$), and "add two days" is
the same rotation by $2 \cdot 2\pi/7$ from anywhere. The circle lives in a **plane** (a two-dimensional subspace), but it isn't
the whole plane: it is a one-dimensional curve *inside* the plane. Points on it are fixed by one number (the angle), yet
you need two dimensions to draw them. This is what Engels et al. call an **irreducible multi-dimensional feature**: you
can't split it into two independent one-dimensional features without losing what it means.

This part builds the tools to recognise one, and shows the trap that catches most first attempts: a 2-D picture.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `cyclic_coordinates`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Given indices of shape `(n,)` (integers or reals) and a period $P$, return the points $(\cos 2\pi i/P, \sin 2\pi i/P)$ as a
float64 tensor of shape `(n, 2)`. Index $P$ lands back on index 0; a real-valued index like 1.5 lands halfway between
1 and 2.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def cyclic_coordinates(indices: Tensor, period: int) -> Float[Tensor, "n 2"]:
    """Points on the unit circle at angles 2*pi*index/period, in float64."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    angles = 2 * math.pi * t.as_tensor(indices, dtype=t.float64) / period
    return t.stack([angles.cos(), angles.sin()], dim=-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_cyclic_coordinates(cyclic_coordinates)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Stack cosine and sine along the *last* dimension (`dim=-1`), so each row is one point.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two toys

We'll build two sets of seven points in higher dimensions:

- **The calendar.** The seven weekday points on a circle, placed in a random 2-D plane inside a 6-dimensional space. In
  full space, Monday is near Tuesday and Sunday, and far from Thursday.
- **The simplex.** Seven one-hot vectors in 7 dimensions, one per day. Every pair is exactly $\sqrt 2$ apart. There is
  no "next to" at all: Monday is as close to Thursday as to Tuesday.

The calendar has a ring. The simplex has none. Hold on to that.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

day_ids = t.arange(7)
plane_6d = t.linalg.qr(t.randn(6, 2, generator=t.Generator().manual_seed(0), dtype=t.float64)).Q.T  # (2, 6), orthonormal rows
calendar = cyclic_coordinates(day_ids, 7) @ plane_6d  # (7, 6): a ring in a random plane
simplex = t.eye(7, dtype=t.float64)  # (7, 7): seven points, all sqrt(2) apart

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `pca_plane`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

The usual way to look at high-dimensional points is to project them onto their top principal components. Given points of
shape `(n, d)` (rows are observations), return their mean `(d,)` and the top `rank` principal directions as the rows of a
`(rank, d)` tensor, largest variance first. ([0.7] Part 2 derives PCA from the SVD, if you'd like a refresher.)

The projected coordinates of a point $x$ are then $(x - \text{mean}) B^\top$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def pca_plane(points: Float[Tensor, "n d"], rank: int = 2) -> tuple[Float[Tensor, "d"], Float[Tensor, "rank d"]]:
    """The mean of the points and their top `rank` principal directions (as rows)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    center = points.mean(0)
    _, _, Vh = t.linalg.svd(points - center, full_matrices=False)
    return center, Vh[:rank]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_pca_plane(pca_plane)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Centre the points, then take `t.linalg.svd(centered, full_matrices=False)`. With observations as rows, the principal
directions are the rows of `Vh` (the right singular vectors), not the columns of `U`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Project both toys onto a plane. For the calendar we use its top two principal components. For the simplex, PCA is no help:
the centred simplex has six equal singular values, so *every* plane through it is a "top two" plane and PCA's choice is
arbitrary. So we choose a plane ourselves, using the day labels: the one that puts day $i$ at angle $2\pi i/7$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    calendar_center, calendar_basis = pca_plane(calendar, 2)
    calendar_view = (calendar - calendar_center) @ calendar_basis.T  # (7, 2)

    print("Simplex singular values:", t.linalg.svdvals(simplex - simplex.mean(0)).round(decimals=4).tolist())
    chosen_basis = (cyclic_coordinates(day_ids, 7) * math.sqrt(2 / 7)).T  # (2, 7): orthonormal rows, chosen using the labels
    simplex_view = (simplex - simplex.mean(0)) @ chosen_basis.T  # (7, 2)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), constrained_layout=True)
    utils.label_points(axes[0], calendar_view, DAYS, "Calendar, top two PCs")
    utils.label_points(axes[1], simplex_view, DAYS, "Simplex, a label-chosen plane")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/two_rings.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Two perfect rings. One of them is a lie. The rest of this part builds the measurements that say which.

## Measure what the plot leaves out

A 2-D view throws away every other dimension. Two numbers tell you what it threw away:

- **Distance stress.** Compare all pairwise distances in full space, $D_{ij}$, with the distances in the view, $d_{ij}$:
  $$\text{stress} = \sqrt{\frac{\sum_{i<j} (D_{ij} - d_{ij})^2}{\sum_{i<j} D_{ij}^2}}.$$
  Zero means the view kept every distance; 1 means it kept almost none. (There's no rescaling, so the view must be in the
  same units as the full space, which it is for an orthonormal projection.)
- **The cyclic neighbour score.** For each point, find its two nearest *other* points in full space, and count how many of
  them are its cyclic neighbours (the day before or the day after). Return the fraction of all $2n$ slots that are. A ring
  scores 1. Points with no cyclic structure score about $2/(n-1)$, which is $1/3$ for seven points.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `pairwise_distances`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Return the `(n, n)` matrix of Euclidean distances between the rows of an `(n, d)` tensor. Broadcasting is fine at the sizes
in this section (up to a thousand points).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def pairwise_distances(points: Float[Tensor, "n d"]) -> Float[Tensor, "n n"]:
    """Euclidean distance between every pair of rows."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return (points[:, None, :] - points[None, :, :]).pow(2).sum(-1).sqrt()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_pairwise_distances(pairwise_distances)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`points[:, None, :] - points[None, :, :]` has shape `(n, n, d)`; sum the squares over the last dimension only.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `distance_stress`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Given full-space and view distance matrices of the same shape, return the stress defined above, counting each unordered
pair $i < j$ once.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def distance_stress(full: Float[Tensor, "n n"], view: Float[Tensor, "n n"]) -> float:
    """sqrt(sum_{i<j} (full - view)^2 / sum_{i<j} full^2)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    i, j = t.triu_indices(len(full), len(full), offset=1)
    return ((full[i, j] - view[i, j]).pow(2).sum() / full[i, j].pow(2).sum()).sqrt().item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_distance_stress(distance_stress)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.triu_indices(n, n, offset=1)` gives the row and column indices of every pair with $i < j$.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `cyclic_neighbor_score`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Given a distance matrix `(n, n)`, a label per point (an integer position on the cycle, `(n,)`) and the period, return the
fraction of nearest-neighbour slots that hold a cyclic neighbour, as defined above. Two details matter:

- **Never count a point as its own neighbour.** Remove it explicitly; don't assume it sorts first.
- **Break ties by row order**, using a stable sort. In the simplex every distance ties. If you broke those ties in favour of
  the right answer, you'd manufacture exactly the structure the score is supposed to test for.

You'll use this function on real models in Parts 2 and 4, so it's worth getting right.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def cyclic_neighbor_score(distances: Float[Tensor, "n n"], labels: Int[Tensor, "n"], period: int) -> float:
    """Fraction of each point's two nearest other points that are its cyclic neighbours (label -1 or +1 mod period)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    hits = []
    for row, label in enumerate(labels.tolist()):
        nearest = [j for j in distances[row].argsort(stable=True).tolist() if j != row][:2]
        wanted = {(label - 1) % period, (label + 1) % period}
        hits += [int(labels[j]) in wanted for j in nearest]
    return sum(hits) / len(hits)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_cyclic_neighbor_score(cyclic_neighbor_score)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For each row, `distances[row].argsort(stable=True)` orders the other points by distance with ties in row order. Drop
`row` itself from that list, keep the first two, and check whether each one's label is `(label ± 1) % period`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** both views above are exact rings. Which one keeps its cyclic neighbours in full space? What
stress do you expect for each view? Give a reason grounded in geometry, not in the look of the plot.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    toys = {"calendar": (calendar, calendar_view), "simplex": (simplex, simplex_view)}
    rows = []
    for name, (full, view) in toys.items():
        rows.append({
            "toy": name,
            "neighbour score, full space": cyclic_neighbor_score(pairwise_distances(full), day_ids, 7),
            "neighbour score, 2-D view": cyclic_neighbor_score(pairwise_distances(view), day_ids, 7),
            "stress of the view": distance_stress(pairwise_distances(full), pairwise_distances(view)),
        })
    toy_table = pd.DataFrame(rows).set_index("toy").round(3)
    display(toy_table)
    simplex_centered = simplex - simplex.mean(0)
    simplex_energy = (simplex_centered @ chosen_basis.T).pow(2).sum() / simplex_centered.pow(2).sum()
    print(f"Fraction of the simplex's variance inside the chosen plane: {simplex_energy:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

TOY_TABLE

</details>

<details>
<summary>Help - how should I interpret these numbers?</summary>

The calendar's view is exact: the ring really is planar, so the view keeps every distance (stress 0) and every day's two
nearest days are its neighbours, in the view and in full space.

The simplex's view is the same perfect ring, and in the view it scores 1 too. But in full space all 21 distances are equal,
so a point's "two nearest" are just the first two other rows, and the score falls to SIMPLEX_FULL, about the
$1/3$ you'd get by chance. The view kept only SIMPLEX_ENERGY of the variance (two of six equal dimensions), and its
stress is SIMPLEX_STRESS. The ring was made by *choosing* a plane with the labels.

PCA doesn't save you either: for the simplex all directions have the same variance, so PCA's top two components are an
arbitrary plane, and an arbitrary plane can be rotated into the label-chosen one. With real activations the choice is
rarely this blatant, but every time you pick a plane, a layer, a subset of tokens or a colouring because it looks good,
you are doing a milder version of this.

</details>

**The lesson of this part:** a ring in a 2-D view is a hypothesis. The test is in full space: the neighbour score on
full-space distances, and the stress of the view. You'll apply both to GPT-2 next.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Find a circle you didn't plant
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Clustering an SAE's dictionary

[Engels et al. (2024)](https://arxiv.org/abs/2405.14860) asked how you'd find multi-dimensional features if you didn't
already know they were there. Their idea: if a feature is a ring, a sparse autoencoder (SAE) trained on the residual stream
can't represent it with one latent, because one latent is one direction. It will use several latents, each covering an arc
of the ring, and those latents' **decoder directions** will all lie in the ring's plane, so they'll point in similar
directions. So:

1. Build a graph whose nodes are the SAE's latents, with an edge between two latents when the cosine similarity of their
   decoder directions is at least $\tau$.
2. Take the **connected components** of the graph as clusters.
3. For each cluster, rebuild the activations from that cluster's latents alone, and look at the result.

Step 1 and 2 never see any text, label or token. Whatever we find, nobody planted it.

We'll use GPT-2 Small and Joseph Bloom's residual-stream SAEs (24,576 latents per layer, read at the input of each block),
the same dictionaries Engels et al. used, at layer 7.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    gpt2 = utils.load_gpt2(device)
    sae = utils.ResidualSAE(layer=7, device=device)
    print(f"SAE at {sae.hook_name}: W_dec {tuple(sae.W_dec.shape)}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `decoder_cosine_clusters`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Given a decoder matrix `W_dec` of shape `(n_latents, d_model)` and a threshold `tau`, return a `(n_latents,)` tensor of
cluster ids: two latents share an id exactly when they are joined by a path of edges, where an edge joins two latents whose
decoder rows have cosine similarity at least `tau`.

- Normalise the rows first: decoder rows needn't have unit norm, and the test's don't.
- Use the *signed* cosine. A latent and its negative point opposite ways; they aren't a cluster.
- With 24,576 latents the full similarity matrix has 600 million entries. Compute it in chunks of rows, and keep only the
  pairs above `tau`.
- For the connected components you can use `scipy.sparse.csgraph.connected_components` on a sparse adjacency matrix, or
  write a union-find.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def decoder_cosine_clusters(W_dec: Float[Tensor, "n_latents d_model"], tau: float, chunk: int = 4096) -> Int[Tensor, "n_latents"]:
    """Connected components of the graph joining latents whose decoder directions have cosine similarity >= tau."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    W = F.normalize(W_dec.float(), dim=-1)
    rows, cols = [], []
    for start in range(0, len(W), chunk):
        i, j = (W[start : start + chunk] @ W.T >= tau).nonzero(as_tuple=True)
        rows.append((i + start).cpu())
        cols.append(j.cpu())
    r, c = t.cat(rows).numpy(), t.cat(cols).numpy()
    adjacency = coo_matrix((np.ones(len(r)), (r, c)), shape=(len(W), len(W)))
    _, labels = connected_components(adjacency, directed=False)
    return t.as_tensor(labels, dtype=t.long)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_decoder_cosine_clusters(decoder_cosine_clusters)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For each chunk of rows, `(W[start:start+chunk] @ W.T >= tau).nonzero(as_tuple=True)` gives the (row, column) pairs above
the threshold; add `start` to the rows. Build `scipy.sparse.coo_matrix((ones, (rows, cols)), shape=(n, n))` and pass it to
`connected_components(..., directed=False)`, which returns `(n_components, labels)`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now cluster the real dictionary. The threshold matters: lower $\tau$ joins more latents, and below about 0.55 a single
component swallows most of the dictionary (chains of moderately similar latents join everything). We use $\tau = 0.6$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

TAU = 0.6
if MAIN:
    cluster_ids = decoder_cosine_clusters(sae.W_dec, TAU)
    sizes = t.bincount(cluster_ids)
    print(f"{len(sizes)} clusters; sizes: {(sizes == 1).sum().item()} singletons, "
          f"{((sizes >= 2) & (sizes <= 2)).sum().item()} pairs, {((sizes >= 3) & (sizes <= 100)).sum().item()} with 3 to 100 latents, "
          f"largest {sizes.max().item()}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 14px">CLUSTER_COUNTS</pre>

</details>

Hundreds of small clusters. Engels et al. looked through theirs by eye. We'll take a shortcut to the ones this section is
about: feed GPT-2 a sentence that lists the weekdays, and ask which cluster of 3 to 100 latents responds most to the
weekday words relative to the rest of the sentence. The sentence is only an address book. The clusters were already fixed
before GPT-2 read a word.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    weekday_cluster = (cluster_ids == utils.address_cluster(gpt2, sae, cluster_ids, DAYS)).nonzero().squeeze(-1)
    print(f"The weekday cluster has {len(weekday_cluster)} latents: {weekday_cluster.tolist()}")

    # Control: the same number of latents, drawn at random from the latents that also fire on the weekday words
    # (so the control isn't trivially silent), excluding the cluster itself
    candidates = utils.latents_active_on(gpt2, sae, DAYS, exclude=weekday_cluster)
    g = t.Generator().manual_seed(0)
    random_cluster = candidates[t.randperm(len(candidates), generator=g)[: len(weekday_cluster)]].sort().values
    print(f"Random control: {len(random_cluster)} latents drawn from {len(candidates)} that also fire on weekday words")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 14px">WEEKDAY_CLUSTER_PRINT</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `sae_acts_for_tokens`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Run GPT-2 on a batch of token ids `(batch, seq)`, read the residual stream at the SAE's hook (`sae.hook_name`, the input
of block `sae.layer`), and return the SAE activations of the given `latents` only, flattened over batch and position:
shape `(batch * seq, len(latents))`. The SAE encoder is

$$
z = \text{ReLU}\big((x - b_{dec}) W_{enc} + b_{enc}\big),
$$

and you only need the columns of $W_{enc}$ and entries of $b_{enc}$ for `latents`, which saves computing all 24,576.
Stop the forward pass at the hook's layer (`stop_at_layer=sae.layer + 1` in `run_with_cache`): nothing after it is needed.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def sae_acts_for_tokens(model, sae, tokens: Int[Tensor, "batch seq"], latents: Int[Tensor, "k"]) -> Float[Tensor, "batch_seq k"]:
    """Activations of the chosen SAE latents at every token of the batch."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    latents = latents.to(sae.W_enc.device)
    with t.inference_mode():
        _, cache = model.run_with_cache(tokens, names_filter=sae.hook_name, stop_at_layer=sae.layer + 1)
        x = cache[sae.hook_name].flatten(0, 1)
        return F.relu((x - sae.b_dec) @ sae.W_enc[:, latents] + sae.b_enc[latents])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_sae_acts_for_tokens(sae_acts_for_tokens, gpt2, sae)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now run 8,000 windows of 128 tokens from [The Pile](https://huggingface.co/datasets/NeelNanda/pile-10k) (about a million
tokens) through GPT-2, and keep every token where at least one latent of a cluster is on. What does the weekday cluster
fire on?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    windows = utils.pile_windows(gpt2.tokenizer, 8000)
    corpus = utils.cluster_activations_over_corpus(
        sae_acts_for_tokens, gpt2, sae, windows, {"weekday": weekday_cluster, "random": random_cluster}
    )
    for name, entry in corpus.items():
        print(f"{name} cluster: on at {len(entry['tokens'])} of {windows.numel()} tokens; most common:")
        print("   ", utils.top_tokens(gpt2, entry["tokens"], 12))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 13px">CORPUS_PRINT</pre>

</details>

The cluster fires on the seven weekday names, and also on nearby ideas: *today*, *ago*, *night*, *week*. Nobody told the
SAE these belong together; their decoder directions did.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `cluster_reconstruction`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Given the activations of a cluster's latents `(n_tokens, k)`, the SAE and the cluster's latent indices `(k,)`, return the
part of the SAE's reconstruction that comes from those latents: $z_{\text{cluster}} W_{dec}[\text{cluster}]$, shape
`(n_tokens, d_model)`. Leave out $b_{dec}$: it is the same for every token, so it would only shift the cloud.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def cluster_reconstruction(acts: Float[Tensor, "n k"], sae, cluster: Int[Tensor, "k"]) -> Float[Tensor, "n d_model"]:
    """The SAE reconstruction from the cluster's latents alone (no decoder bias)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return acts @ sae.W_dec[cluster].to(acts.device, acts.dtype)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_cluster_reconstruction(cluster_reconstruction)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is it a ring?

We now have, for every token where the weekday cluster is on, a 768-dimensional vector rebuilt from the cluster alone.
About a third of those tokens are weekday names. For each day, average the vectors of the tokens that spell it (with or
without a leading space): seven **centroids** in 768 dimensions. Averaging removes the variation that comes from the rest
of each sentence and keeps what the cluster says about the day.

**Make a prediction first:** rebuilt from its cluster alone, will the week be a line, a ring or a blob? Write down what
neighbour score you expect in full space, and what a random cluster of the same size would score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    weekday = corpus["weekday"]
    weekday_rec = cluster_reconstruction(weekday["acts"].double(), sae, weekday_cluster.cpu())
    weekday_labels = utils.token_labels(gpt2, weekday["tokens"], DAYS)
    weekday_centroids = utils.class_centroids(weekday_rec, weekday_labels, 7)
    print("Weekday tokens per day:", t.bincount(weekday_labels[weekday_labels >= 0], minlength=7).tolist())

    weekday_score = cyclic_neighbor_score(pairwise_distances(weekday_centroids), day_ids, 7)
    # Shuffled-label control: every one of the 7! = 5040 orders of the days
    orders = [t.tensor(order) for order in itertools.permutations(range(7))]
    weekday_null = t.tensor([cyclic_neighbor_score(pairwise_distances(weekday_centroids), order, 7) for order in orders])
    print(f"Weekday cluster, full-space neighbour score: {weekday_score:.3f}")
    print(f"Shuffled day orders: mean {weekday_null.mean():.3f}; {(weekday_null >= weekday_score).float().mean():.4f} "
          f"of the 5040 orders score at least as high")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 14px">WEEKDAY_SCORE_PRINT</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Can it be split into two one-dimensional features?

A high neighbour score says the days sit in cyclic order. It doesn't yet say the feature is *irreducible*. Engels et al.
call a two-dimensional feature **reducible** if it is really two one-dimensional features in disguise. One way that
happens: the two coordinates are independent. If, after some rotation of the plane, knowing the $x$ coordinate tells you
nothing about $y$, the "feature" is just two separate features that happen to share a plot.

So the **separability score** is: rotate the 2-D points by every angle in a grid, measure the mutual information between
the two rotated coordinates, and take the minimum. Two independent features score near 0 (some rotation makes them
independent). A ring scores high at every angle, because on a ring $x$ always constrains $y$.

<details>
<summary>The other way to be reducible: a mixture</summary>

Engels et al. also count a feature as reducible if it is a **mixture**: points that lie on one axis *or* the other, never
both at once (like a plus sign). Their $\epsilon$-mixture index measures this: the fraction of points that are close to some
line through the origin. A ring isn't a mixture either. We only implement the separability half here; the Bonus
reading has the other.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `separability_score`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Given 2-D points `(n, 2)`, centre them, and for each of `n_angles` rotation angles evenly spaced in $[0, \pi/2)$ (a quarter
turn is enough: rotating by $\pi/2$ just swaps and negates the axes), rotate the points and estimate the mutual information
between the two coordinates with a 2-D histogram of `bins` × `bins` equal-width bins:

$$
I(X; Y) = \sum_{a, b} p_{ab} \log \frac{p_{ab}}{p_a\, p_b},
$$

summing over bins with $p_{ab} > 0$. Return the minimum over angles, in nats.

The tests check it on two planted point clouds: two independent features, rotated (should score near 0), and a noisy ring
(should score high).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def separability_score(points: Float[Tensor, "n 2"], n_angles: int = 36, bins: int = 12) -> float:
    """Minimum over rotations of the binned mutual information between the two coordinates (nats)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    points = points.double() - points.double().mean(0)
    scores = []
    for k in range(n_angles):
        angle = math.pi / 2 * k / n_angles
        rotation = t.tensor([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]], dtype=t.float64)
        rotated = (points @ rotation).float()
        joint = t.histogramdd(rotated, bins=bins)[0]
        p = joint / joint.sum()
        px, py = p.sum(1, keepdim=True), p.sum(0, keepdim=True)
        nonzero = p > 0
        scores.append((p[nonzero] * (p[nonzero] / (px * py)[nonzero]).log()).sum().item())
    return min(scores)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_separability_score(separability_score)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.histogramdd(points_float32, bins=bins)` returns `(counts, edges)`; `counts` has shape `(bins, bins)`. Divide by the total
to get $p_{ab}$; the marginals are its row and column sums. Broadcasting `px * py` (shapes `(bins, 1)` and `(1, bins)`)
gives the product of marginals for every cell.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The picture, and its controls

For the picture we need a plane. We take the top two principal components of the seven **centroids** (PCA of the class
means, which uses the labels only to group tokens, not to place them), and project every weekday token onto it. We do
the same for the random cluster. The titles carry the full-space neighbour score; the separability score is measured on
the weekday tokens in each plane.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    random_entry = corpus["random"]
    random_rec = cluster_reconstruction(random_entry["acts"].double(), sae, random_cluster.cpu())
    random_labels = utils.token_labels(gpt2, random_entry["tokens"], DAYS)
    random_centroids = utils.class_centroids(random_rec, random_labels, 7)
    random_score = cyclic_neighbor_score(pairwise_distances(random_centroids), day_ids, 7)

    views = {}
    for name, rec, labels, centroids, score in [
        ("weekday cluster", weekday_rec, weekday_labels, weekday_centroids, weekday_score),
        ("random cluster, same size", random_rec, random_labels, random_centroids, random_score),
    ]:
        center, plane = pca_plane(centroids, 2)
        on_day = labels >= 0
        token_view = (rec[on_day] - center) @ plane.T
        centroid_view = (centroids - center) @ plane.T
        views[name] = {
            "tokens": token_view, "labels": labels[on_day], "centroids": centroid_view, "score": score,
            "separability": separability_score(token_view),
            "stress": distance_stress(pairwise_distances(centroids), pairwise_distances(centroid_view)),
            "n_tokens": int(on_day.sum()),
        }
        print(f"{name}: neighbour score {score:.3f}, separability {views[name]['separability']:.3f} nats, "
              f"stress of the centroid plane {views[name]['stress']:.3f}, {views[name]['n_tokens']} weekday tokens")
    utils.plot_cluster_rings(views, DAYS)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/weekday_ring.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this plot?</summary>

WEEKDAY_INTERPRETATION

</details>

<details>
<summary>Why PCA of the centroids, and not of all the tokens?</summary>

PROJECTION_NOTE

</details>

## Summary of 2️⃣

- Clustering an SAE's decoder directions, with no labels, finds a group of LATENT_COUNT latents that fire on weekday names
  and related words.
- Rebuilt from that cluster alone, the seven days sit in cyclic order in full 768-dimensional space (neighbour score
  WEEKDAY_SCORE), which only P_VALUE_TEXT of all day orders match. A random cluster of the same size doesn't.
- The ring can't be rotated into two independent features (separability WEEKDAY_SEP nats, against RANDOM_SEP for the random cluster).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Space and time in Mistral
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does a language model know where Ouagadougou is?

[Gurnee and Tegmark (2023)](https://arxiv.org/abs/2310.02207) fed Llama-2 the bare names of places and of historical
figures, read the residual stream at the last token of each name, and fitted linear probes for latitude, longitude and
year of death. The probes worked, better at larger scale and in the middle layers, and the authors argued that LLMs
learn "linear representations of space and time".

We'll do the same on Mistral 7B, the model 11.1 uses, with two small datasets shipped with this section:

- **975 cities in 164 countries** from [GeoNames](https://www.geonames.org) (CC BY 4.0): up to ten cities of at least
  150,000 people per country, keeping only names that don't belong to another city of similar size.
- **524 people** from [Wikidata](https://www.wikidata.org) (CC0) who died after 500 BCE, at most 30 per century of death,
  the best-known first.

One design choice matters more than any other. If you hold out *random cities*, the probe has seen other cities of the
same country, and can score well by learning "this is a French-sounding name, France is at 2°E". So we hold out cities
**by country**: we deal the 164 countries into 4 folds, fit on three folds and predict the fourth, so every city's
prediction comes from a probe that never saw a city of its country. (People are split into 4 random folds.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    del gpt2, sae
    gc.collect()
    t.cuda.empty_cache()

    cities, people = utils.load_cities(), utils.load_people()
    display(cities.sample(5, random_state=0))
    display(people.sample(5, random_state=0))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Mistral 7B needs a CUDA GPU with 16 GB. If you did 11.1, the checkpoint is already downloaded; otherwise this downloads
about 14.5 GB.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    tokenizer, mistral = utils.load_mistral()
    N_LAYERS = mistral.config.num_hidden_layers
    print(f"Mistral 7B: {N_LAYERS} layers, d_model = {mistral.config.hidden_size}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `collect_last_token_resid`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Given a Hugging Face causal LM, its tokenizer (set up for **left** padding, as `utils.load_mistral` does) and a list of
prompts, return the residual stream at the **last token** of every prompt at every layer, as a float32 CPU tensor of
shape `(n_prompts, n_layers + 1, d_model)`. Process the prompts in batches of `batch_size`.

Calling the model with `output_hidden_states=True` returns `hidden_states`, a tuple of `n_layers + 1` tensors of shape
`(batch, seq, d_model)`: entry 0 is the token embeddings, and entry $L$ is the residual stream after $L$ blocks (the last
entry has the final norm applied). With left padding, position `-1` is the last real token of every prompt.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def collect_last_token_resid(model, tokenizer, prompts: list[str], batch_size: int = 64) -> Float[Tensor, "n layers d_model"]:
    """The residual stream at each prompt's last token, at every layer (embeddings first)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    out = []
    with t.inference_mode():
        for start in range(0, len(prompts), batch_size):
            encoded = tokenizer(prompts[start : start + batch_size], return_tensors="pt", padding=True).to(model.device)
            hidden = model(**encoded, output_hidden_states=True).hidden_states
            out.append(t.stack([h[:, -1] for h in hidden], dim=1).float().cpu())
    return t.cat(out)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_collect_last_token_resid(collect_last_token_resid, mistral, tokenizer)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The prompt is just the name, as in Gurnee and Tegmark: `"Ouagadougou"`, `"Isaac Newton"`. That takes a few seconds for
all 1,499 names.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    city_acts = collect_last_token_resid(mistral, tokenizer, cities["name"].tolist())
    people_acts = collect_last_token_resid(mistral, tokenizer, people["name"].tolist())
    print("cities:", tuple(city_acts.shape), " people:", tuple(people_acts.shape))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Ridge probes

A linear probe on 4,096 features with only about 730 training cities would fit the training set perfectly and learn
nothing, so we use **ridge regression** ([0.7] Part 4): least squares plus a penalty $\lambda \|w\|^2$ that keeps the
weights small. With centred features $X$ and centred targets $y$,

$$
w = (X^\top X + \lambda I)^{-1} X^\top y, \qquad b = \bar y - \bar x^\top w .
$$

When there are more features than examples ($d > n$), the same $w$ is cheaper to get from the $n \times n$ system:
$w = X^\top (X X^\top + \lambda I)^{-1} y$. (Both are the same matrix identity; check it with the SVD of $X$ if you like.)
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ridge_probe` and `r2_score`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on these exercises.
> ```

`ridge_probe(X, Y, lam)` takes features `(n, d)` and targets `(n,)` or `(n, k)`, centres both (so the intercept isn't
penalised), solves for $w$ with whichever system is smaller, and returns `(w, b)` with $w$ of shape `(d,)` or `(d, k)`.

`r2_score(pred, Y)` returns $R^2 = 1 - \sum (\hat y - y)^2 / \sum (y - \bar y)^2$ per column (a scalar for 1-d input).
$R^2$ is 1 for perfect predictions, 0 for always predicting the mean, and negative for anything worse than that.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ridge_probe(X: Float[Tensor, "n d"], Y: Tensor, lam: float) -> tuple[Tensor, Tensor]:
    """Ridge regression with an unpenalised intercept: returns (w, b) with Y ~ X @ w + b."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    x_mean, y_mean = X.mean(0), Y.mean(0)
    Xc, Yc = X - x_mean, Y - y_mean
    n, d = Xc.shape
    if n < d:
        w = Xc.T @ t.linalg.solve(Xc @ Xc.T + lam * t.eye(n, dtype=X.dtype, device=X.device), Yc)
    else:
        w = t.linalg.solve(Xc.T @ Xc + lam * t.eye(d, dtype=X.dtype, device=X.device), Xc.T @ Yc)
    return w, y_mean - x_mean @ w
    # END SOLUTION


def r2_score(pred: Tensor, Y: Tensor) -> Tensor:
    """Coefficient of determination per column."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return 1 - (pred - Y).pow(2).sum(0) / (Y - Y.mean(0)).pow(2).sum(0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ridge_probe(ridge_probe)
    tests.test_r2_score(r2_score)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.linalg.solve(A, B)` solves $A W = B$. For $n < d$, solve $(X_c X_c^\top + \lambda I)\alpha = Y_c$ and set $w = X_c^\top \alpha$.
The intercept is $\bar y - \bar x^\top w$, which works for 1-d and 2-d targets alike.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Probing every layer

`utils.cross_val_predict` does the bookkeeping: for each fold it standardises the features with the other folds' mean and
spread, fits your `ridge_probe` on the other folds, and predicts this fold. We pick $\lambda$ once, on the first fold
of the training countries at layer 16, and use it everywhere.

We probe every sixth layer, plus the last, and run three controls on the same folds:

- **Shuffled labels**: the training targets are shuffled, so a probe can only learn noise. Its $R^2$ shows what the
  probe makes of 4,096 features when there is nothing to find.
- **Random token features**: each token of the vocabulary gets a fixed random 4,096-dimensional vector, and a name's
  feature is the mean of its tokens' vectors. This knows how a name is spelled, and nothing else.
- **An MLP probe** (one hidden layer) at the best layer: how much does a nonlinear readout add?

**Make a prediction first:** held out by country, how much of longitude will a linear probe recover at its best layer
($R^2$)? And how much will the spelling-only control get?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

SWEEP_LAYERS = [0, 6, 12, 18, 24, 30, 32]
if MAIN:
    coords = t.tensor(cities[["latitude", "longitude"]].to_numpy(), dtype=t.float64)
    death_year = t.tensor(people[["death_year"]].to_numpy(), dtype=t.float64)
    city_folds = utils.group_folds(cities["country"].tolist(), 4, seed=0)
    people_folds = utils.group_folds(list(range(len(people))), 4, seed=0)
    LAM = utils.choose_lambda(ridge_probe, r2_score, city_acts[:, 16], coords, cities["country"].tolist())
    print(f"lambda = {LAM:g}")

    def sweep(acts, targets, folds, shuffle_seed=None):
        return t.stack([r2_score(utils.cross_val_predict(ridge_probe, acts[:, L], targets, folds, LAM, shuffle_seed), targets)
                        for L in SWEEP_LAYERS])

    r2_city, r2_city_shuffled = sweep(city_acts, coords, city_folds), sweep(city_acts, coords, city_folds, shuffle_seed=0)
    r2_year, r2_year_shuffled = sweep(people_acts, death_year, people_folds), sweep(people_acts, death_year, people_folds, shuffle_seed=0)
    random_city = utils.random_token_features(tokenizer, cities["name"].tolist())
    random_people = utils.random_token_features(tokenizer, people["name"].tolist())
    r2_city_random = r2_score(utils.cross_val_predict(ridge_probe, random_city, coords, city_folds, LAM), coords)
    r2_year_random = r2_score(utils.cross_val_predict(ridge_probe, random_people, death_year, people_folds, LAM), death_year)

    BEST = SWEEP_LAYERS[int(r2_city[:, 1].argmax())]
    r2_city_mlp = r2_score(utils.mlp_cross_val_predict(city_acts[:, BEST], coords, city_folds), coords)
    r2_year_mlp = r2_score(utils.mlp_cross_val_predict(people_acts[:, BEST], death_year, people_folds), death_year)

    sweep_table = pd.DataFrame({
        "latitude": r2_city[:, 0], "longitude": r2_city[:, 1], "death year": r2_year[:, 0],
        "latitude (shuffled)": r2_city_shuffled[:, 0], "longitude (shuffled)": r2_city_shuffled[:, 1],
        "death year (shuffled)": r2_year_shuffled[:, 0],
    }, index=pd.Index(SWEEP_LAYERS, name="layer")).round(3)
    display(sweep_table)
    print(f"Best layer for longitude: {BEST}")
    print(f"Random token features: latitude {r2_city_random[0]:.3f}, longitude {r2_city_random[1]:.3f}, death year {r2_year_random[0]:.3f}")
    print(f"MLP probe at layer {BEST}: latitude {r2_city_mlp[0]:.3f}, longitude {r2_city_mlp[1]:.3f}, death year {r2_year_mlp[0]:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

SWEEP_OUTPUT

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The map Mistral holds

Here is the section's main result. On the left, every city is drawn at the position the best layer's probe predicts for
it, by a probe that never saw a city of its country; the grey dots are the true positions. In the middle, the same with
the shuffled-label probe. Below, $R^2$ by layer for the real probes and both controls.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    city_pred = utils.cross_val_predict(ridge_probe, city_acts[:, BEST], coords, city_folds, LAM)
    city_pred_shuffled = utils.cross_val_predict(ridge_probe, city_acts[:, BEST], coords, city_folds, LAM, shuffle_seed=0)
    utils.plot_signature(cities, coords, city_pred, city_pred_shuffled, BEST, SWEEP_LAYERS, r2_city, r2_city_shuffled,
                         r2_year, r2_year_shuffled, r2_city_random, r2_year_random)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/mistral_world_map.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this plot?</summary>

SIGNATURE_INTERPRETATION

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it - where does Mistral put Atlantis?

Fit the best layer's probe on *all* 975 cities, then ask it about any place name you like, real or invented. The cell
below has a few to start with. Fictional places are interesting: the probe will always return *some* coordinates. Does
Mistral put Gotham near New York, and Atlantis in the Atlantic?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    places = ["Atlantis", "Gotham", "Narnia", "Mordor", "Wakanda", "El Dorado", "Timbuktu", "Springfield", "Kathmandu", "Reykjavik"]
    X_all, X_new = utils.standardize(city_acts[:, BEST].double(), collect_last_token_resid(mistral, tokenizer, places)[:, BEST].double())
    w_all, b_all = ridge_probe(X_all, coords, LAM)
    where = X_new @ w_all + b_all
    display(pd.DataFrame({"place": places, "latitude": where[:, 0], "longitude": where[:, 1]}).round(1))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

TRY_IT_OUTPUT

</details>

TRY_IT_NOTE

## Summary of 3️⃣

SUMMARY_3
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Is it a manifold or a lookup?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two ways to pass the probe test

A probe with $R^2$ around 0.7 on held-out countries is consistent with two very different pictures of what's inside:

- **A map.** Cities are laid out on a smooth surface in activation space: nearby cities have nearby activations, all the way
  down to neighbouring towns.
- **A lookup.** The model knows which country (or region) a name belongs to, and that country has a direction. Every city
  of a country gets roughly the same vector, and the probe reads off the country's position.

Both give good $R^2$, because most of the variance in latitude and longitude is *between* countries. Part 1 told you how to
tell structures apart: look at neighbours in full space. Here the question is "are a city's nearest neighbours in
activation space its nearest neighbours on the globe?", so we generalise the cyclic neighbour score to a **k-nearest-
neighbour overlap** ([0.7] Part 3 has the mutual k-NN version for comparing two representations).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `knn_overlap`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Given two `(n, n)` distance matrices over the same points and an integer $k$, return the mean over points of
$|N_k^A(i) \cap N_k^B(i)| / k$, where $N_k(i)$ is the set of $i$'s $k$ nearest *other* points. As in Part 1, remove the point
itself explicitly and break ties by row order (stable sort).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def knn_overlap(dist_a: Float[Tensor, "n n"], dist_b: Float[Tensor, "n n"], k: int) -> float:
    """Mean fraction of each point's k nearest neighbours under A that are also among its k nearest under B."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n = len(dist_a)
    order_a = dist_a.argsort(dim=1, stable=True)
    order_b = dist_b.argsort(dim=1, stable=True)
    total = 0.0
    for i in range(n):
        near_a = [j for j in order_a[i, : k + 1].tolist() if j != i][:k]
        near_b = [j for j in order_b[i, : k + 1].tolist() if j != i][:k]
        total += len(set(near_a) & set(near_b)) / k
    return total / n
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_knn_overlap(knn_overlap)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The point itself is among the first $k + 1$ entries of its sorted row (its distance is 0), unless there are ties at 0, so
`argsort(stable=True)[:, :k+1]` with `i` removed and the first `k` kept is enough.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Neighbours on the globe, neighbours in Mistral

True distances are straight-line distances between the cities' points on a unit sphere (`utils.sphere`), so Reykjavik is
near Oslo, not just near cities of similar longitude. We compare the globe's 10 nearest neighbours of each city with:

- **Mistral's activations** at the best layer, in full space (standardised features);
- **a country lookup**: each city's activation replaced by the mean activation of its country's cities;
- **the true country centre**: each city moved to its country's mean latitude and longitude. This is the best any pure
  lookup could do;
- **the probe's map** from Part 3 (held-out predictions);
- **shuffled cities**: random positions, the chance level.

Then the sharper test. Inside each country with at least five cities, is a city's nearest *same-country* city in
activation space also its nearest on the globe? Chance is $1/(m-1)$ for a country of $m$ cities.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

K = 10
if MAIN:
    globe = utils.sphere(coords[:, 0], coords[:, 1])
    globe_d = pairwise_distances(globe)
    country_index = t.tensor(pd.factorize(cities["country"])[0])
    acts_best = utils.standardize(city_acts[:, BEST].double())[0]

    def country_mean(x):
        means = t.zeros(int(country_index.max()) + 1, x.shape[1], dtype=x.dtype).index_add_(0, country_index, x)
        return (means / t.bincount(country_index)[:, None])[country_index]

    shuffled = globe[t.randperm(len(globe), generator=t.Generator().manual_seed(0))]
    representations = {
        "Mistral activations": acts_best,
        "country lookup (mean activation)": country_mean(acts_best),
        "true country centre": utils.sphere(*country_mean(coords).T),
        "probe's map (Part 3)": utils.sphere(city_pred[:, 0], city_pred[:, 1]),
        "shuffled cities": shuffled,
    }
    overlap = {name: knn_overlap(globe_d, pairwise_distances(rep), K) for name, rep in representations.items()}
    display(pd.Series(overlap, name=f"{K}-NN overlap with the globe").round(3).to_frame())

    within, chance, counted = 0.0, 0.0, 0
    for c in range(int(country_index.max()) + 1):
        members = (country_index == c).nonzero().squeeze(-1)
        if len(members) < 5:
            continue
        within += knn_overlap(globe_d[members][:, members], pairwise_distances(acts_best[members]), 1) * len(members)
        chance += len(members) / (len(members) - 1)
        counted += len(members)
    print(f"Within-country nearest neighbour ({counted} cities in countries with 5+): "
          f"Mistral {within / counted:.3f}, chance {chance / counted:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

PART4_OUTPUT

</details>

<details>
<summary>Help - how should I interpret these numbers?</summary>

PART4_INTERPRETATION

</details>

## Summary of 4️⃣

SUMMARY_4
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
You've found a weekday ring in GPT-2 that nobody planted, and read a map out of Mistral. We ran five more experiments, each
changing one thing, and we haven't shown you any of them. Before you see them, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding:
if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a
failure. It's the most useful thing that can happen in this lesson, because it shows you which part of your picture is
off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result
   from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental
   model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** An interval question gives full points for the right interval and half for a neighbouring one. A ranking
gives one point per pair of runs in the right order, where `=` means "within 0.05 of each other". The score is for you:
it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

## Q1. An early layer &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** Q1_FROM

**This question changes.** You probe layer 4 instead.

```diff
- r2_score(utils.cross_val_predict(ridge_probe, city_acts[:, L], coords, city_folds, LAM), coords)   # L in SWEEP_LAYERS
+ r2_score(utils.cross_val_predict(ridge_probe, city_acts[:, 4], coords, city_folds, LAM), coords)
```

The longitude $R^2$ is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.3 | 0.3 to 0.45 | 0.45 to 0.7 | 0.7 or more |

## Q2. The month cluster &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Q2_FROM

**This question changes.** You look up the cluster that responds most to the twelve month names instead, in the same
layer-7 clustering, run the same corpus through it, and score the twelve month centroids on a 12-cycle.

```diff
- utils.address_cluster(gpt2, sae, cluster_ids, DAYS)
+ utils.address_cluster(gpt2, sae, cluster_ids, MONTHS)
- cyclic_neighbor_score(pairwise_distances(weekday_centroids), day_ids, 7)
+ cyclic_neighbor_score(pairwise_distances(month_centroids), t.arange(12), 12)
```

The month cluster's full-space neighbour score is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.45 | 0.45 to 0.6 | 0.6 to 0.75 | 0.75 to 0.9 | 0.9 or more |

## Q3. Three ways to probe longitude &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Q3_FROM

**This question compares** three longitude probes at layer BEST_LAYER, all with 4 folds:

- **A**: Mistral's activations, folds by country (the lesson's probe);
- **B**: Mistral's activations, folds by *random city*, so the probe has seen other cities of each test city's country;
- **C**: the random token features, folds by random city.

```diff
- city_folds = utils.group_folds(cities["country"].tolist(), 4, seed=0)
+ city_folds = utils.group_folds(list(range(len(cities))), 4, seed=0)        # B and C
```

Rank A, B and C by longitude $R^2$, lowest first (e.g. `A < B = C`; `=` means within 0.05).

## Q4. Europe to Asia &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** Q4_FROM

**This question changes.** You fit the probe at layer BEST_LAYER on the European cities only, and test it on the Asian
cities. $R^2$ is computed on the Asian cities, against their own mean.

```diff
- utils.cross_val_predict(ridge_probe, city_acts[:, BEST], coords, city_folds, LAM)
+ fit on cities[cities.continent == "EU"], predict cities[cities.continent == "AS"]
```

The longitude $R^2$ on Asia is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below -5 | -5 to -2 | -2 to -0.5 | -0.5 to 0.3 | 0.3 or more |

## Q5. GPT-2's layer 2 &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 2 + 3 points

**From the lesson.** Q5_FROM

**This question changes.** You use GPT-2's layer-2 SAE instead (same $\tau$, same lookup, same corpus).

```diff
- sae = utils.ResidualSAE(layer=7, device=device)
+ sae = utils.ResidualSAE(layer=2, device=device)
```

- **Q5a.** Is there a weekday cluster? Say **yes** if the lookup's cluster (3 to 100 latents) fires on at least half of
  the corpus's weekday-name tokens, **no** otherwise.
- **Q5b.** The full-space neighbour score of its seven weekday centroids is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.4 | 0.4 to 0.55 | 0.55 to 0.7 | 0.7 to 0.85 | 0.85 or more |

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it:
`quiz.score` prints your score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "A < B = C"
    "Q4": "",
    "Q5a": "",  # "yes" or "no"
    "Q5b": "",
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5a": "",
    "Q5b": "",
}

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz(
    {
        "Q1": Interval("a", points=2),
        "Q2": Interval("a", points=3),
        "Q3": Ranking("A < B < C"),
        "Q4": Interval("a", points=4),
        "Q5a": Word("yes", points=2, choices=("yes", "no")),
        "Q5b": Interval("a", points=3),
    }
)
if MAIN:
    quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal Q1 (answer: Q1_KEY, Q1_VAL)</summary>

Q1_REVEAL
</details>

<details>
<summary>Reveal Q2 (answer: Q2_KEY, Q2_VAL)</summary>

Q2_REVEAL
</details>

<details>
<summary>Reveal Q3 (answer: Q3_KEY)</summary>

Q3_REVEAL
</details>

<details>
<summary>Reveal Q4 (answer: Q4_KEY, Q4_VAL)</summary>

Q4_REVEAL
</details>

<details>
<summary>Reveal Q5 (answers: Q5A_KEY; Q5B_KEY, Q5B_VAL)</summary>

Q5_REVEAL
</details>

## The key runs

The cell below reruns every quiz experiment, checks the numbers against the key above, and draws them. It refits the
probes on the cached Mistral activations, reloads GPT-2 with its layer-7 and layer-2 SAEs, and runs the corpus through
each lookup's cluster: KEY_RUN_TIME.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES = {
    "Q1": [0.15, 0.3, 0.45, 0.7],
    "Q2": [0.45, 0.6, 0.75, 0.9],
    "Q4": [-5, -2, -0.5, 0.3],
    "Q5b": [0.4, 0.55, 0.7, 0.85],
}
q = {}

# Q1: layer 4, folds by country (and two other ways of dealing the countries into folds, to show the spread)
q1_spread = [
    r2_score(utils.cross_val_predict(ridge_probe, city_acts[:, 4], coords, utils.group_folds(cities["country"].tolist(), 4, seed=s), LAM), coords)[1].item()
    for s in (0, 1, 2)
]
q["Q1"] = q1_spread[0]

# Q3: three longitude probes at the best layer
random_folds = utils.group_folds(list(range(len(cities))), 4, seed=0)
q3 = {
    "A": r2_city[SWEEP_LAYERS.index(BEST), 1].item(),
    "B": r2_score(utils.cross_val_predict(ridge_probe, city_acts[:, BEST], coords, random_folds, LAM), coords)[1].item(),
    "C": r2_score(utils.cross_val_predict(ridge_probe, random_city, coords, random_folds, LAM), coords)[1].item(),
}

# Q4: Europe -> Asia
europe = t.tensor((cities["continent"] == "EU").to_numpy())
asia = t.tensor((cities["continent"] == "AS").to_numpy())
X_eu, X_as = utils.standardize(city_acts[europe, BEST].double(), city_acts[asia, BEST].double())
w_eu, b_eu = ridge_probe(X_eu, coords[europe], LAM)
q["Q4"] = r2_score(X_as @ w_eu + b_eu, coords[asia])[1].item()

# Q2 and Q5: back to GPT-2
gpt2 = utils.load_gpt2(device)
quiz_runs = {}
for layer, words, period in [(7, MONTHS, 12), (2, DAYS, 7)]:
    sae_q = utils.ResidualSAE(layer=layer, device=device)
    ids_q = decoder_cosine_clusters(sae_q.W_dec, TAU)
    cluster_q = (ids_q == utils.address_cluster(gpt2, sae_q, ids_q, words)).nonzero().squeeze(-1)
    entry = utils.cluster_activations_over_corpus(sae_acts_for_tokens, gpt2, sae_q, windows, {"q": cluster_q})["q"]
    labels_q = utils.token_labels(gpt2, entry["tokens"], words)
    centroids_q = utils.class_centroids(cluster_reconstruction(entry["acts"].double(), sae_q, cluster_q.cpu()), labels_q, period)
    in_corpus = (utils.token_labels(gpt2, windows, words) >= 0).sum().item()
    quiz_runs[layer] = {
        "size": len(cluster_q),
        "score": cyclic_neighbor_score(pairwise_distances(centroids_q), t.arange(period), period),
        "coverage": (labels_q >= 0).sum().item() / in_corpus,
        "top": utils.top_tokens(gpt2, entry["tokens"], 8),
    }
    del sae_q
q["Q2"] = quiz_runs[7]["score"]
q["Q5b"] = quiz_runs[2]["score"]
q5a = "yes" if quiz_runs[2]["coverage"] >= 0.5 else "no"
del gpt2
gc.collect()
t.cuda.empty_cache()

for name, value in q.items():
    print(f"{name}: {value:.4f} -> {letter(value, EDGES[name])}")
    pass  # TEMP_ASSERT1
print("Q1 with the countries dealt into folds three ways:", [round(v, 3) for v in q1_spread])
pass  # TEMP_ASSERT2
q3_key = Ranking.from_values(q3, eps=0.05).key_text
print("Q3:", {k: round(v, 3) for k, v in q3.items()}, "->", q3_key)
pass  # TEMP_ASSERT3
print(f"Q5a: layer-2 cluster of {quiz_runs[2]['size']} latents, on at {quiz_runs[2]['coverage']:.0%} of the weekday-name tokens -> {q5a}")
pass  # TEMP_ASSERT4
for layer, run in quiz_runs.items():
    print(f"layer {layer} cluster: {run['size']} latents; most common tokens: {run['top']}")
REFERENCE = {  # what the lesson ran, for comparison (grey diamonds)
    "Q1": [(f"layer {L}", r2_city[i, 1].item()) for i, L in enumerate(SWEEP_LAYERS) if L in (0, 6)],
    "Q2": [("weekdays", weekday_score)],
    "Q4": [("by country", q3["A"])],
    "Q5b": [("layer 7", weekday_score)],
}
utils.plot_quiz_runs(q, EDGES, REFERENCE, letter)
print("The written key matches these runs.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1000">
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
## How does an SAE cut up a circle?

In Part 2 we assumed that an SAE meeting a ring would cover it with several latents whose decoder directions are
similar. [Do Sparse Autoencoders Capture Concept Manifolds?](https://arxiv.org/abs/2604.28119) studies exactly this, and
finds several regimes: a few latents that each cover a wide arc (close to a linear basis for the plane), many latents
that **tile** the circle with narrow arcs, and, as the dictionary grows, latents that die or split the circle into
fragments. You can see all of this in a minute on a CPU.

The data: points on a unit circle in a random plane of a 16-dimensional space, plus a little noise.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - train an SAE on a ring

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `train_ring_sae`: a ReLU SAE with `n_latents` latents, $z = \text{ReLU}((x - b_{dec}) W_{enc} + b_{enc})$ and
$\hat x = z W_{dec} + b_{dec}$, trained with Adam (learning rate 3e-3) for `steps` full-batch steps on

$$
\mathcal{L} = \big\|\hat x - x\big\|^2 + \lambda \sum_i z_i \|W_{dec, i}\|,
$$

averaged over points (the L1 term is weighted by decoder norms, so the SAE can't cheat by shrinking $z$ and growing
$W_{dec}$). Initialise $W_{enc}$ with `0.3 * randn`, $W_{dec}$ with unit-norm random rows, biases at zero, after
`t.manual_seed(seed)`. Return the trained module.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class RingSAE(t.nn.Module):
    def __init__(self, d: int, n_latents: int):
        super().__init__()
        self.W_enc = t.nn.Parameter(0.3 * t.randn(d, n_latents))
        self.b_enc = t.nn.Parameter(t.zeros(n_latents))
        self.W_dec = t.nn.Parameter(F.normalize(t.randn(n_latents, d), dim=-1))
        self.b_dec = t.nn.Parameter(t.zeros(d))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        z = F.relu((x - self.b_dec) @ self.W_enc + self.b_enc)
        return z, z @ self.W_dec + self.b_dec


def train_ring_sae(x: Float[Tensor, "n d"], n_latents: int, l1: float, steps: int = 3000, seed: int = 0) -> RingSAE:
    """Train a ReLU SAE on the points with a decoder-norm-weighted L1 penalty."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    t.manual_seed(seed)
    model = RingSAE(x.shape[1], n_latents)
    optimizer = t.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        z, x_hat = model(x)
        loss = (x_hat - x).pow(2).sum(-1).mean() + l1 * (z * model.W_dec.norm(dim=-1)).sum(-1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model
    # END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** with 2, 8 and 32 latents (and $\lambda = 0.1$), how many latents will be alive, how many will
be on at a typical point, and what fraction of the circle will each latent cover?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    ring_x, ring_theta = utils.ring_points(4096)
    ring_rows, ring_acts = [], {}
    for n_latents in (2, 8, 32):
        ring_sae = train_ring_sae(ring_x, n_latents, l1=0.1)
        with t.no_grad():
            z, x_hat = ring_sae(ring_x)
        alive = (z > 0).any(0)
        ring_acts[n_latents] = z[:, alive]
        ring_rows.append({
            "latents": n_latents,
            "alive": int(alive.sum()),
            "on per point": (z > 0).float().sum(-1).mean().item(),
            "arc per live latent": (z[:, alive] > 0).float().mean(0).mean().item(),
            "unexplained variance": ((x_hat - ring_x).pow(2).sum() / (ring_x - ring_x.mean(0)).pow(2).sum()).item(),
        })
    display(pd.DataFrame(ring_rows).set_index("latents").round(3))
    utils.plot_ring_tiling(ring_theta, ring_acts)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ring_sae_tiling.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this plot?</summary>

RING_INTERPRETATION

</details>

Things to try: vary $\lambda$ (0.01 and 0.3), add a second ring in another plane that is active on half the points, or
train a TopK SAE instead. When does `decoder_cosine_clusters` on the trained $W_{dec}$ recover the ring as one cluster?

## The probe as a microscope

"Microscope AI" (Chris Olah's phrase; see the reading list) is the idea that instead of using a model's outputs, we could study what it has learned and
learn from *that*. A probe is a crude microscope: where it fails tells you where the model's knowledge is thin, or where
our labels are odd.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - which cities does Mistral place worst?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Using the held-out predictions `city_pred` from Part 3, compute each city's error as a great-circle distance in km
(haversine, Earth radius 6371 km). Then:

1. Compute the Spearman correlation between error and population. Do bigger cities get placed better?
2. List the ten cities with the largest error, and the ten countries with the largest median error. Can you explain them?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def great_circle_km(lat1: Tensor, lon1: Tensor, lat2: Tensor, lon2: Tensor) -> Tensor:
    """Haversine distance in km between points given in degrees."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    lat1, lon1, lat2, lon2 = (x.double() * math.pi / 180 for x in (lat1, lon1, lat2, lon2))
    a = ((lat2 - lat1) / 2).sin().pow(2) + lat1.cos() * lat2.cos() * ((lon2 - lon1) / 2).sin().pow(2)
    return 2 * 6371 * a.sqrt().clamp(max=1).asin()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_great_circle_km(great_circle_km)
# END HIDE

if MAIN:
    errors = great_circle_km(coords[:, 0], coords[:, 1], city_pred[:, 0], city_pred[:, 1])
    scored = cities.assign(error_km=errors.numpy(), predicted_lat=city_pred[:, 0].numpy(), predicted_lon=city_pred[:, 1].numpy())
    rho = scored["error_km"].rank().corr(scored["population"].rank())
    print(f"Median error {scored['error_km'].median():.0f} km; Spearman correlation of error with population: {rho:.3f}")
    display(scored.nlargest(10, "error_km")[["name", "country", "latitude", "longitude", "predicted_lat", "predicted_lon", "error_km"]].round(1))
    display(scored.groupby("country")["error_km"].median().nlargest(10).round(0).to_frame("median error (km)"))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

MICROSCOPE_OUTPUT

</details>

MICROSCOPE_NOTE

## What this lesson doesn't show

- **A probe reads, it doesn't show use.** A ridge probe finds that latitude is linearly decodable from Mistral's
  activations. It doesn't show that Mistral *uses* that direction when it answers "Which is further north?". [11.1] takes
  the causal step for the weekday circle (rotating the plane and reading the model's answers), and finds the circle
  decodes much better than it steers. The same could be true of the map.
- **One prompt, one position.** Every name was read bare, at its last token. Gurnee and Tegmark found the probes fairly
  robust to prompt wording; we didn't check.
- **The GPT-2 ring is found, not explained.** We found a cluster whose weekday centroids are in cyclic order. We didn't
  show what computation GPT-2 does with it, or check the month cluster's separability or the mixture index.
- **Small, chosen datasets.** 975 large, unambiguous cities and 524 famous people, both filtered for fame. The map for
  small towns, or the timeline for obscure people, could look quite different.
- **Clusters depend on $\tau$ and on the SAE.** At $\tau = 0.55$ the weekday latents fall into one giant component; at
  0.65 the cluster shrinks. Another SAE (a different width, layer or training run) would cut the ring differently, as the
  first Bonus exercise shows.

## Further reading

- Engels, Michaud, Liao, Gurnee & Tegmark (2024), [*Not All Language Model Features Are One-Dimensionally Linear*](https://arxiv.org/abs/2405.14860).
  The source of Part 2: SAE decoder clustering, the separability and mixture indices, and interventions on the weekday and
  month circles in Mistral 7B and Llama 3 8B.
- Gurnee & Tegmark (2023), [*Language Models Represent Space and Time*](https://arxiv.org/abs/2310.02207). The source of
  Part 3: probes for place and time across the Llama-2 family, with robustness checks over prompts and entity types.
- [*Do Sparse Autoencoders Capture Concept Manifolds?*](https://arxiv.org/abs/2604.28119) (2026). The first Bonus
  exercise: how SAEs tile, dilute or fragment a manifold, and why the circles they find come in pieces.
- [*Linear Mechanisms for Spatiotemporal Reasoning in Vision Language Models*](https://arxiv.org/abs/2601.12626) (2026).
  Spatial identifiers in vision-language models: the same question asked of a new model family.
- [*When Models Manipulate Manifolds*](https://arxiv.org/abs/2601.04480) (2026). Counting represented as a manifold, and
  how a production model manipulates it.
- Hubinger (2019), [*Chris Olah's views on AGI safety*](https://www.lesswrong.com/posts/X2i9dQQK3gETCyqh2/chris-olah-s-views-on-agi-safety). Includes "Microscope AI", the idea behind the second Bonus exercise.
- Hewitt & Liang (2019), [*Designing and Interpreting Probes with Control Tasks*](https://arxiv.org/abs/1909.03368). Why a
  probe's accuracy needs a control that a probe could also fit.
'''
