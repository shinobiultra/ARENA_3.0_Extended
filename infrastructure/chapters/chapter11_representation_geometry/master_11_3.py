# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "What should a swap do?", "icon": "1-circle-fill", "subtitle": "(10%)"},
    {"title": "Swap one direction", "icon": "2-circle-fill", "subtitle": "(15%)"},
    {"title": "Let the swap teach you the direction", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "Mary, John or James?", "icon": "4-circle-fill", "subtitle": "(20%)"},
    {"title": "Reading a role, swapping a role", "icon": "5-circle-fill", "subtitle": "(20%)"},
    {"title": "New names, new sentences", "icon": "6-circle-fill", "subtitle": "(15%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [11.3] Causal Abstraction and Distributed Alignment Search
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-03.png" width="350">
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
Read these two prompts and fill in the missing names.

> When Mary and John went to the store, John gave a book to ...
>
> When Tom and James went to the store, Tom gave a book to ...

You probably said **Mary** and **James**. To do that, you had to notice which name comes twice. In the first prompt it's
the second name. In the second prompt it's the first name.

GPT-2 Small gets most prompts like these right, so it has to notice this too. Now suppose we could copy just that one
fact, *which name repeats*, out of GPT-2's activations on the second prompt and into its activations on the first.
What would it say then?

- **Mary**, as before. Nothing useful arrived.
- **John**. The model now treats the first prompt as if Mary were the name that comes twice.
- **James**. We copied too much, and the answer of the other prompt came along.

**Write down your guess.** You'll measure it in Part 4.

**John** would be the exciting answer. It would mean that "which name repeats" is a real part inside the network: you can
take it out of one run, put it into another, and the rest of the computation goes on as if it had always been there.
Testing this is what **causal abstraction** is about. You write down a simple story with a few variables, change one
variable in the story, make the matching change inside the network, and check that both give the same answer.

But where in GPT-2 is that one fact, and in which direction? We start with a tiny model that we write ourselves, so we
know where everything is hidden. There you'll build **Distributed Alignment Search (DAS)**, a method that *learns*
which part of an activation to swap. Then you'll take it to GPT-2.

**In this section you will:**

- Decide what a correct swap should do before you touch a network.
- Swap one direction between two activations and leave everything else alone.
- Let gradient descent find the direction, and compare it with a probe that reads the variable perfectly.
- Copy GPT-2's state from one prompt into another at every depth, and see whose name comes out.
- Test the learned swap on new names and new sentences, next to simpler edits and a cheat.

The tiny model has eight neurons. GPT-2 Small stays frozen: we never change its weights. It gets 72 prompts for
training the swap, 48 for making choices, and 96 for the final test, with sentences it hasn't seen before.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.4.1] Indirect Object Identification, [1.3.1] Linear Probes, [11.1] PCA, SVD and Geometry Controls.

From [1.4.1] you need the task with the two names and activation patching. One of our comparisons, the difference of
two mean activations, is the direction you build in [9.1] Refusal Directions and Representation Engineering. You don't
need to have done 9.1.

**Setup.** A GPU with 2 GB of free memory is enough. The full notebook took 6 minutes on an RTX 5090 Laptop GPU, including
the quiz runs and the Bonus. It also runs on a CPU, but there the training in Parts 5 and 6 is several times slower. The first run
downloads GPT-2 Small (about 0.5 GB). Allow about 90
minutes for the tiny model and 2–3 hours for GPT-2.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ What should a swap do?

You'll write a small story with two variables as code, copy one variable from one example into another, and work out
which answer should come out.

> ##### Learning Objectives
>
> - Tell apart copying one variable and copying the whole answer
> - Compute the answer that a correct swap should give

### 2️⃣ Swap one direction

You'll do the same to a vector: take the source's value along one direction and keep the rest of the base's vector.

> ##### Learning Objectives
>
> - Get from "rotate, replace, rotate back" to one short formula
> - Check that a swap leaves everything outside its subspace alone

### 3️⃣ Let the swap teach you the direction

Two directions tell you the same variable. You'll see what each swap does, then let gradient descent choose a
direction of its own and look at where it points.

> ##### Learning Objectives
>
> - Train a subspace on the answers a correct swap should give, with the model frozen
> - Score the pairs where something should change apart from the pairs where nothing should
> - Explain why several directions can give the same answers

### 4️⃣ Mary, John or James?

You'll run GPT-2 from the middle, with one vector replaced, and answer the question from the top of this page at every
depth.

> ##### Learning Objectives
>
> - Work out the answer we want from the base's names and the source's role
> - Run GPT-2 from an edited residual stream onwards, so that gradients reach the edit
> - Find out what a whole vector brings along, depending on the depth where you copy it

### 5️⃣ Reading a role, swapping a role

You'll train a probe to *read* which name repeats and DAS to *swap* it, at six places in GPT-2.

> ##### Learning Objectives
>
> - Compare a direction that predicts a variable with a direction that changes it
> - Train DAS on GPT-2 in small batches
> - Choose the place and the number of dimensions without looking at the final prompts

### 6️⃣ New names, new sentences

You'll run your choice once on 96 new prompts, next to seven other ways to do it. Then you'll look for a cheat that
gets a perfect score, and write the score that catches it.

> ##### Learning Objectives
>
> - Compare a learned subspace with simpler edits and with copying the whole vector
> - Find out what a headline number can't tell you, and measure that too

### 🎯 Held-out Quiz

Predict what happens when the second copy overlaps the used direction, when you learn only one dimension, when you
go one block deeper, and when you train on a single sentence.

> ##### Learning Objectives
>
> - Use what you measured to predict five results you haven't seen
> - Say which part of your picture was off when a prediction misses

### ☆ Bonus

You'll let the optimizer choose the number of dimensions, check whether two learned swaps can be done in either order,
and use exact fractions to see what a second observation tells you about the answer that came second.

> **Bonus objectives**
>
> - Compare a learned number of dimensions with one you chose by hand
> - Check whether swapping two variables in different orders gives the same answer
> - Test which summaries of a first observation are enough to predict a second answer

## Setup code

Run the cells below. The tiny model runs in seconds. In Part 5, comparing six places in GPT-2 takes a few minutes, and
you'll see a line as each one finishes. The final comparison in Part 6 takes a little longer.
'''

# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import itertools
import math
import sys
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from IPython import get_ipython

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")
# FILTERS: ~python
root_dir = next(
    p
    for p in [Path.cwd(), *Path.cwd().parents]
    if (p / "chapter11_representation_geometry").exists()
)
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter11_representation_geometry.exercises.part3_causal_abstraction_das import tests, utils
from chapter11_representation_geometry.exercises.part3_causal_abstraction_das.das_native import (
    capture_native,
    full_forward_intervention,
    require_frozen,
)
from chapter11_representation_geometry.exercises.part3_causal_abstraction_das.run_native_development import weight_digest

device = t.device("cuda" if t.cuda.is_available() else "cpu")

if MAIN:
    t.set_num_threads(4)
    plt.style.use("seaborn-v0_8-whitegrid")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ What should a swap do?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two decisions, four possible answers

Before we touch a network, let's agree on what a *correct* swap would do. Take a machine that makes two yes/no decisions,
$R$ (which route?) and $S$ (which side?). They have nothing to do with each other. It reports both in a single number,
$Y = 2R + S$. So the answer 3 means $R=1$ and $S=1$.

Take a base example $(0,1)$ and a source example $(1,0)$. The base is the run we change. The source is the run we copy
from. (Other lessons call the source the *donor* and the base the *recipient*.)

**Make a prediction first:** we copy only $R$ from the source into the base. Which number should come out? And which
number comes out if we copy everything?

A swap like this is called an **interchange intervention**. It takes the replacement value from another ordinary run,
puts it in place of the variable's own value, and leaves everything else as it was. You may have done one already: in
[8.5] part 5️⃣ you swapped one head's message for the one from a prompt with `X` and `Y` exchanged, and the model's
choice followed it.

We'll use all 16 pairs of a base and a source. In half of them both have the same $R$, so a correct swap changes nothing.
Keep those pairs in mind. They'll matter when we count.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 1 — copy one variable and read the answer

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Write two short functions.

- `high_level_interchange` copies the chosen columns from `source` into a copy of `base`. Both have shape `[examples, 2]`:
  column 0 is $R$ and column 1 is $S$. `variables` says which columns to copy. It can name none, one or both of them.
- `high_level_output` turns each row into its answer, $2R + S$.

Don't change the tensors you were given.

<details><summary>Hint</summary>

Clone `base` first. Then overwrite only the chosen columns. You never need the source's own answer.

</details>

<details><summary>Expected output</summary>

Base `[0, 1]`, source `[1, 0]`, and variable `(0,)` give `[1, 1]` and output `3`. A whole-source swap gives output `2`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def high_level_interchange(
#     base: t.Tensor, source: t.Tensor, variables: tuple[int, ...]
# ) -> t.Tensor:
#     "Replace named binary variables, preserving the rest of each base row."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def high_level_interchange(
    base: t.Tensor, source: t.Tensor, variables: tuple[int, ...]
) -> t.Tensor:
    """Replace named binary variables, preserving the rest of each base row.

    Column 0 is a routing decision; column 1 is an independent side decision.
    This returns the intervened variable setting, before evaluating the output.
    """
    if base.ndim != 2 or base.shape[1] != 2 or source.shape != base.shape:
        raise ValueError("Expected paired [examples, two binary variables] arrays.")
    if not t.all((base == 0) | (base == 1)) or not t.all((source == 0) | (source == 1)):
        raise ValueError("The high-level variables must be binary.")
    if len(set(variables)) != len(variables) or any(i not in (0, 1) for i in variables):
        raise ValueError("Choose distinct variables from (0, 1).")
    result = base.clone()
    result[:, list(variables)] = source[:, list(variables)]
    return result
# END SOLUTION



# EXERCISE
# def high_level_output(variables: t.Tensor) -> t.Tensor:
#     "Joint output class for routing and side decisions: 2 * routing + side."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def high_level_output(variables: t.Tensor) -> t.Tensor:
    """Joint output class for routing and side decisions: 2 * routing + side."""
    return (2 * variables[:, 0] + variables[:, 1]).long()
# END SOLUTION


# HIDE
if MAIN:
    tests.test_high_level_mechanisms(high_level_interchange, high_level_output)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- An interchange intervention copies one named variable from a source run into a base run and leaves everything else as
  the base had it.
- With base $(0,1)$ and source $(1,0)$, swapping only $R$ gives answer 3. Copying the whole source gives 2. So an edit
  that carries over the source's *answer* hasn't isolated the variable.
- We work out the wanted answer from the story, before we look at any network. Every swap below is scored against it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Swap one direction
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In Part 1, $R$ had a column of its own. In a network it doesn't. A variable is usually spread over many neurons, and each
neuron takes part in many variables. How do you copy one variable if there's no single number to copy?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Rotate, replace, rotate back

You turn your head until the variable does sit on one axis. Then you copy that one number, and turn back.

Say an activation has three numbers and you've turned it so that they mean $[R, S, R]$: the routing decision, the side
decision, and the routing decision once more. The base is $[-1, +1, -1]$ and the source is $[+1, -1, +1]$. **Which numbers
would you copy to change $R$ and keep $S$?** The first? The third? Both? Keep your answer. You'll test all three in Part 3.

Now with vectors. Let $h_b$ and $h_s$ be the base's and the source's activation, written as rows with $d$ numbers. The
columns of $Q$ are the $k$ directions we want to copy. They have length one and are at right angles to each other,
which is the same as $Q^\top Q=I_k$. Let $Q_\perp$ hold the remaining directions.

After the rotation, take $h_sQ$ from the source and keep $h_bQ_\perp$ from the base. Rotating back gives

$$h'_b = h_sQQ^\top + h_bQ_\perp Q_\perp^\top
       = h_b + (h_s-h_b)QQ^\top.$$

Look at the second form. $Q_\perp$ has disappeared, so you never need the full rotation, only the few directions you
copy. And only the *subspace* matters: flip a column's sign or turn the columns within it, and the swap stays the same.

Later we want to *learn* $Q$. A gradient step would spoil its right angles, so we'll let the optimizer change an ordinary
matrix and turn that matrix into a clean $Q$ at every step. This is your first exercise here.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 2 — turn any matrix into clean directions

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`raw` has shape `[width, rank]`. Return a matrix of the same shape whose columns span the same subspace, have length one
and are at right angles to each other. A QR decomposition does this: `t.linalg.qr(raw, mode="reduced")` returns such a `Q`
and a triangular matrix `R` with `raw = Q @ R`.

- QR may flip the sign of a column. Fix the signs so that the diagonal of `R` isn't negative.
- A matrix with zero columns should come back unchanged. We'll use it for "swap nothing".
- Raise a `ValueError` if a value isn't finite, or if the columns don't point in `rank` independent directions.

<details><summary>Hint</summary>

Multiply each column of `Q` by the sign of the matching entry on the diagonal of `R`. Don't call `.detach()` on `Q`: later a
gradient has to pass through it.

</details>

<details><summary>Expected output</summary>

`Q.T @ Q` is the identity matrix, and `Q` spans the same columns as `raw`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def orthonormal_columns(raw: t.Tensor) -> t.Tensor:
#     "Differentiable reduced QR, with a defined sign convention."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def orthonormal_columns(raw: t.Tensor) -> t.Tensor:
    """Differentiable reduced QR, with a defined sign convention.

    Only the column span is used by an intervention. QR signs do not change its
    projector. The sign convention makes saved bases easier to compare; QR is
    differentiable only away from rank loss. A zero-column basis is allowed.
    """
    if raw.ndim != 2 or raw.shape[1] > raw.shape[0] or not raw.is_floating_point():
        raise ValueError("Use a floating [width, rank] matrix, with rank <= width.")
    if not t.isfinite(raw).all():
        raise ValueError("The alignment parameters must be finite.")
    if raw.shape[1] == 0:
        return raw.clone()
    if int(t.linalg.matrix_rank(raw.detach())) != raw.shape[1]:
        raise ValueError("QR alignment requires linearly independent columns.")
    q, r = t.linalg.qr(raw, mode="reduced")
    signs = t.where(r.diagonal() < 0, -1.0, 1.0)
    return q * signs
# END SOLUTION


# HIDE
if MAIN:
    tests.test_orthonormal_columns(orthonormal_columns)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 3 — swap only the chosen subspace

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Write the second form of the formula above as code. Raise a `ValueError` if the shapes don't fit or if the columns of
`basis` aren't orthonormal. The tests compare your swap with a full rotation, for zero, one, three and all directions.

<details><summary>Hint - draw it first</summary>

Draw the plane with $h_b$ and $h_s$ as two points, and the column $q$ of a rank-1 $Q$ as a line through the
origin. Drop each point onto the line: their shadows sit at $h_b \cdot q$ and $h_s \cdot q$. The swapped point
$h'_b$ keeps $h_b$'s position across the line and takes $h_s$'s position along it. So you start at $h_b$ and
move along $q$ by the difference of the shadows:

$$h'_b = h_b + \big((h_s - h_b)\cdot q\big)\, q.$$

With $k$ orthonormal columns, each column adds one such term, and the sum is $h_b + (h_s - h_b) Q Q^\top$. No
$d \times d$ rotation is needed.

</details>

<details><summary>Help - my swap fails the complement test</summary>

Check the order of the products. `Q.T @ Q` is only a small `rank × rank` matrix. You need `(source - base) @ Q @ Q.T`: first
read the difference along the directions, then write it back into activation space.

</details>

<details><summary>Expected output</summary>

Swapping a vector with itself changes nothing. With zero directions nothing changes either, and with all of them you get the
whole source. Two swaps in subspaces at right angles can be done in either order. A second swap in the same subspace
overwrites the first.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def subspace_interchange(base: t.Tensor, source: t.Tensor, basis: t.Tensor) -> t.Tensor:
#     "Copy source coordinates in a column-orthonormal subspace."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def subspace_interchange(base: t.Tensor, source: t.Tensor, basis: t.Tensor) -> t.Tensor:
    """Copy source coordinates in a column-orthonormal subspace.

    For row vectors, h' = h + (s - h) Q Q.T. All base coordinates in the
    orthogonal complement are preserved. This is equivalent to rotate, replace
    the selected coordinates, then unrotate, without building a width^2 matrix.
    """
    if base.ndim != 2 or source.shape != base.shape:
        raise ValueError("Expected paired [examples, width] activations.")
    if basis.ndim != 2 or basis.shape[0] != base.shape[1]:
        raise ValueError("The basis must have shape [width, rank].")
    gram = basis.T @ basis
    identity = t.eye(basis.shape[1], dtype=basis.dtype, device=basis.device)
    if not t.allclose(gram, identity, atol=1e-5, rtol=1e-5):
        raise ValueError("Subspace interchange needs orthonormal columns.")
    return base + ((source - base) @ basis) @ basis.T
# END SOLUTION


# HIDE
if MAIN:
    tests.test_subspace_interchange(subspace_interchange)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A tiny model with a secret

Here's a model small enough to read. Each input becomes a list of eight numbers. The first three are
$[2R-1,\; 2S-1,\; 2R-1]$, so $R$ is written down **twice**. The other five are random noise. Then a fixed random
rotation mixes all eight, so that no single neuron holds $R$ or $S$.

The model's answer comes from the first two numbers only. It never looks at the third.

That third number is a trap. A probe can read $R$ from it perfectly. It's a copy that just happens to be there, like the
label on a switch that isn't connected to anything.

Read the two functions before you run them. They're the whole model. There's no trained network behind them. The pairs we
train on and the pairs we test on contain the same 16 combinations of $R$ and $S$, with new noise.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_organism(width: int = 8, seed: int = 17) -> dict:
    if width < 3:
        raise ValueError("The organism needs two causal variables and one unused copy.")
    generator = t.Generator().manual_seed(seed)
    rotation = t.linalg.qr(t.randn(width, width, dtype=t.float64, generator=generator)).Q
    classes = t.tensor(list(itertools.product((-1, 1), repeat=2)), dtype=t.float64)
    return {"rotation": rotation, "readout": 2.0 * rotation[:, :2] @ classes.T}


def organism_pairs(organism: dict, repeats: int, seed: int) -> dict:
    """All 16 base/source variable pairs, each with fresh independent nuisances."""
    variables = t.tensor(list(itertools.product((0, 1), repeat=2)))
    base_variables = variables.repeat_interleave(4, 0).repeat(repeats, 1)
    source_variables = variables.repeat(4, 1).repeat(repeats, 1)
    generator = t.Generator().manual_seed(seed)
    rotation = organism["rotation"]

    def encode(values):
        latent = t.randn(len(values), rotation.shape[0], dtype=t.float64, generator=generator)
        latent[:, :2] = 2 * values - 1
        latent[:, 2] = latent[:, 0]  # Perfectly predictive; the readout ignores this column.
        return latent @ rotation.T

    return {
        "base": encode(base_variables),
        "source": encode(source_variables),
        "base_variables": base_variables,
        "source_variables": source_variables,
    }

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    organism = make_organism()
    train = organism_pairs(organism, repeats=16, seed=101)
    heldout = organism_pairs(organism, repeats=64, seed=202)
    rotation = organism["rotation"]
    readout_before = organism["readout"].clone()
    latent = heldout["base"] @ rotation
    used_probe_accuracy = float(((latent[:, 0] > 0) == heldout["base_variables"][:, 0]).double().mean())
    unused_probe_accuracy = float(
        ((latent[:, 2] > 0) == heldout["base_variables"][:, 0]).double().mean()
    )
    print(
        f"Used feature probe: {used_probe_accuracy:.0%}; unused feature probe: {unused_probe_accuracy:.0%}"
    )
    print(f"Training pairs: {len(train['base'])}; held-out pairs: {len(heldout['base'])}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- A distributed interchange turns the activation, copies a few of the turned coordinates from the source, keeps the rest
  from the base, and turns back. In code that's one line: `base + (source - base) @ Q @ Q.T`.
- Only the subspace matters. The signs and the order of its directions don't.
- Our tiny model writes $R$ in two places, and a probe reads it with 100% accuracy from either one. So the probe's score
  can't tell you which of the two the model uses. For that you have to change something.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Let the swap teach you the direction
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We have two directions that both tell us $R$, and a way to swap either. Now we need a fair way to say "this swap worked".
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How often does the swap give the right answer?

There are two ways to get an answer. In the story, we copy $R$ and compute $2R+S$. In the model, we swap a subspace and
read the output. If the subspace really stands for $R$, both ways end at the same answer. **Interchange intervention
accuracy (IIA)** is the fraction of pairs where they do.

One trap first. **Make a prediction:** in our 16 pairs, what IIA does a swap get that does nothing at all?

<details><summary>Answer</summary>

**50%.** In half the pairs base and source already have the same $R$, so doing nothing is right there. In the other half it's
always wrong. So we also report **changed-R IIA**, which only counts the pairs where $R$ should change. There, doing
nothing scores 0%.

</details>

To *train* a swap we need a loss with a gradient. We use cross entropy against the answer from the story, over all the
answers the model could give. In GPT-2 this will be the whole vocabulary, not only the two names.

A high IIA is evidence about the pairs you tried. It doesn't prove that the same subspace works on every input, or that
it's the only one that does.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 4 — a loss to train on and a score to report

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

- `intervention_loss` is the mean cross entropy between the logits and the wanted answers. It must stay correct when the
  logits are very large.
- `interchange_accuracy` is the fraction of rows where the largest logit is the wanted answer. With a `mask`, count only
  the rows where it's true. If the mask picks no rows, return NaN: no rows means no evidence, not 0% and not 100%.

The third test puts your swap, your directions and your loss together and checks the gradient of the whole chain by
moving each parameter a little.

<details><summary>Hint</summary>

`logits.log_softmax(-1)` is safe for large logits. Taking `softmax` first and then `log` isn't. Pick each row's wanted answer
with `gather`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def intervention_loss(logits: t.Tensor, target: t.Tensor) -> t.Tensor:
#     "Mean full-output-space cross entropy against high-level counterfactuals."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def intervention_loss(logits: t.Tensor, target: t.Tensor) -> t.Tensor:
    """Mean full-output-space cross entropy against high-level counterfactuals."""
    if logits.ndim != 2 or target.shape != (logits.shape[0],) or not len(target):
        raise ValueError("Use nonempty [examples, classes] logits and one target per row.")
    if target.dtype != t.long:
        raise ValueError("Targets must be integer class indices (torch.long).")
    if t.any(target < 0) or t.any(target >= logits.shape[1]):
        raise ValueError("A target is outside the output vocabulary.")
    return -logits.log_softmax(-1).gather(1, target[:, None]).mean()
# END SOLUTION



# EXERCISE
# def interchange_accuracy(logits: t.Tensor, target: t.Tensor, mask: t.Tensor | None = None) -> float:
#     "Output agreement on a specified intervention distribution."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def interchange_accuracy(logits: t.Tensor, target: t.Tensor, mask: t.Tensor | None = None) -> float:
    """Output agreement on a specified intervention distribution.

    An empty subgroup is undefined (NaN), not perfect agreement. Report both
    all-pair IIA and changed-variable IIA: identity pairs can inflate an average.
    """
    if logits.ndim != 2 or target.shape != (len(logits),):
        raise ValueError("Use one target for each logit row.")
    if mask is None:
        mask = t.ones_like(target, dtype=t.bool)
    if mask.shape != target.shape or mask.dtype != t.bool:
        raise ValueError("The subgroup mask must be a boolean vector of matching shape.")
    if not mask.any():
        return float("nan")
    return float((logits.argmax(-1)[mask] == target[mask]).double().mean())
# END SOLUTION


# HIDE
if MAIN:
    tests.test_intervention_loss_and_accuracy(intervention_loss, interchange_accuracy)
    tests.test_intervention_gradient(orthonormal_columns, subspace_interchange, intervention_loss)
    tests.test_unused_copy_counterexample(subspace_interchange, interchange_accuracy)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

```text
Loss and interchange accuracy tests passed!
Finite-difference gradient test passed!
Unused-copy counterexample tests passed!
```

</details>

The next cell puts several scores of one swap into a dictionary. Besides IIA, it checks whether the base's $S$ survived, and
how far the routing coordinate landed from the source's value.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def evaluate_alignment(organism: dict, pairs: dict, basis: t.Tensor) -> dict:
    """Score one swap: does the answer change as it should, and what else changes?"""
    target_variables = high_level_interchange(
        pairs["base_variables"], pairs["source_variables"], (0,)
    )
    targets = high_level_output(target_variables)
    patched = subspace_interchange(pairs["base"], pairs["source"], basis)
    logits = patched @ organism["readout"]
    latent = patched @ organism["rotation"]
    changed = pairs["base_variables"][:, 0] != pairs["source_variables"][:, 0]
    expected = (2 * target_variables - 1).double()
    return {
        "iia": interchange_accuracy(logits, targets),
        "changed_iia": interchange_accuracy(logits, targets, changed),
        "unchanged_iia": interchange_accuracy(logits, targets, ~changed),
        "loss": float(intervention_loss(logits, targets)),
        "side_decision_accuracy": float(
            ((latent[:, 1] > 0) == target_variables[:, 1]).double().mean()
        ),
        "routing_coordinate_mae": float((latent[:, 0] - expected[:, 0]).abs().mean()),
        "side_coordinate_mae": float((latent[:, 1] - expected[:, 1]).abs().mean()),
        "unused_copy_constraint_error": float((latent[:, 0] - latent[:, 2]).abs().mean()),
        "examples": len(targets),
        "changed_examples": int(changed.sum()),
    }

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## First look at one pair

Take the pair from Part 1: base $(0,1)$, source $(1,0)$. We want the answer $(1,1)$. The plot shows how sure the model is of each
answer after five different swaps:

- **No-op**: swap nothing.
- **Known causal**: swap along the direction that the answer is read from.
- **Unused copy**: swap along the direction of the second copy.
- **Mean direction**: the average activation with $R=1$ minus the average with $R=0$. It points halfway between the two.
- **Full donor**: take the whole source vector.

**Make a prediction first:** which of the five rows end up at $(1,1)$? In the box with $[R,S,R]$ you already chose which numbers
you would copy.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    bases = {
        "No-op": rotation[:, :0],
        "Known causal": rotation[:, :1],
        "Unused copy": rotation[:, 2:3],
        "Mean direction": (rotation[:, :1] + rotation[:, 2:3]) / 2**0.5,
        "Full donor": rotation,
    }
    example_index = 6  # Base (0, 1), donor (1, 0): request (1, 1), class 3.
    base = heldout["base"][example_index : example_index + 1]
    source = heldout["source"][example_index : example_index + 1]
    example_probabilities = t.stack(
        [
            (subspace_interchange(base, source, q) @ organism["readout"]).softmax(-1)[0]
            for q in bases.values()
        ]
    )
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    image = ax.imshow(example_probabilities.numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(4), ["(0,0)", "(0,1)", "(1,0)", "(1,1)" + chr(10) + "requested"])
    ax.set_yticks(range(len(bases)), list(bases))
    ax.set(
        xlabel="Joint (routing, side) output",
        title="One pair, five swaps: base (0,1), source (1,0)",
    )
    for i in range(len(bases)):
        for j in range(4):
            value = float(example_probabilities[i, j])
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.5 else "black",
            )
    fig.colorbar(image, ax=ax, label="Actual model probability")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_exact_interchanges.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Were you right about all five? Which row surprised you?

<details><summary>Answer</summary>

Two rows reach $(1,1)$: the used direction and the mean direction. The mean direction lies halfway between the used direction and the copy.
A swap along it sees the difference in both, and gives half of the sum to each. The two differences are equally large, so the used
direction gets exactly its full change.

The **unused copy** stays at the base's answer, as if you'd done nothing. A probe on this direction reads $R$ with 100% accuracy,
and swapping it has no effect at all, because nothing downstream reads it.

The **full donor** ends at $(1,0)$. That's the source's own answer: $S$ came along with $R$.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Can we find the direction without knowing it?

Here we knew where $R$ was written. In GPT-2 nobody will tell us. But we do know what a correct swap should *do*. So let's
use that: start from a random direction, swap along it, look at how wrong the answers are, and turn the direction a little.
Repeat. This is **Distributed Alignment Search**, or DAS.

Only the direction is trained. The model stays exactly as it is. The gradient still has to travel *through* the model, from
the answer back to the swap, so don't wrap the model in `no_grad()`.

We take 300 steps of Adam with learning rate 0.03, from three random starting directions, and keep all three results. We
use the direction from the last step. We don't look for the best moment to stop.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 5 — write DAS

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Start from a random `[width, rank]` matrix, drawn with a generator seeded by `seed`. At every step:

1. turn the matrix into clean directions with `orthonormal_columns`;
2. swap `source` into `base` along them;
3. run `continue_model` on the result and compute `intervention_loss`;
4. take one Adam step on the matrix.

Return a dictionary with `basis` (the final directions, detached) and `history`, a list with one dictionary per step that
holds `step`, `loss` and `iia`. Record steps 0 to `steps`, so the last entry describes the basis you return.

<details><summary>Hint - why optimize a raw matrix and not Q itself?</summary>

If you put Q itself in the optimizer, one Adam step adds an arbitrary update to it, and its columns stop being
orthonormal; the "swap" is then no longer a projection. Instead, keep an unconstrained `raw` matrix and recompute
`Q = orthonormal_columns(raw)` at every step. QR turns *any* full-rank `raw` into orthonormal columns spanning the
same space, so whatever step Adam takes on `raw`, the Q you use is always a valid basis. Gradients flow back
through QR to `raw`.

</details>

<details><summary>Help - what belongs in the optimizer?</summary>

Only the raw matrix. The activations are constants, so you can detach them. The path from the raw matrix through `Q`, the
swap and the model must stay connected. If the loss doesn't move at all, look for a `.detach()` or a `no_grad()` on that path.

</details>

<details><summary>Expected output</summary>

The loss falls by more than a factor of ten, and the swap gives the wanted answer on more than 98% of new pairs. The test
doesn't ask for one particular direction. You'll see why in a moment.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_alignment(
#     base: t.Tensor,
#     source: t.Tensor,
#     targets: t.Tensor,
#     continue_model: Callable[[t.Tensor], t.Tensor],
#     *,
#     rank: int,
#     steps: int = 200,
#     learning_rate: float = 0.03,
#     seed: int = 0,
# ) -> dict:
#     "Optimize only a subspace using frozen activations and a frozen model tail."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_alignment(
    base: t.Tensor,
    source: t.Tensor,
    targets: t.Tensor,
    continue_model: Callable[[t.Tensor], t.Tensor],
    *,
    rank: int,
    steps: int = 200,
    learning_rate: float = 0.03,
    seed: int = 0,
) -> dict:
    """Optimize only a subspace using frozen activations and a frozen model tail.

    This small full-batch implementation is used by the exact organism. For a
    transformer, the continuation also needs each base prompt's untouched token
    positions. The caller must freeze model weights but retain autograd through
    the tail; inference_mode/no_grad around that tail would break DAS training.
    The returned alignment is the final step, not a test-selected checkpoint.
    """
    if not 1 <= rank <= base.shape[-1] or steps < 1 or learning_rate <= 0:
        raise ValueError("Use a feasible positive rank, step count and learning rate.")
    base, source = base.detach(), source.detach()
    generator = t.Generator(device=base.device).manual_seed(seed)
    raw = t.nn.Parameter(
        t.randn(base.shape[1], rank, dtype=base.dtype, device=base.device, generator=generator)
    )
    optimizer = t.optim.Adam([raw], lr=learning_rate)
    history = []
    for step in range(steps + 1):
        q = orthonormal_columns(raw)
        patched = subspace_interchange(base, source, q)
        logits = continue_model(patched)
        loss = intervention_loss(logits, targets)
        if not t.isfinite(loss):
            raise ValueError("The intervention objective became nonfinite.")
        history.append(
            {
                "step": step,
                "loss": float(loss.detach()),
                "iia": interchange_accuracy(logits.detach(), targets),
            }
        )
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if raw.grad is None or not t.isfinite(raw.grad).all():
            raise ValueError("A finite gradient must reach the alignment parameters.")
        optimizer.step()
    return {"basis": q.detach().clone(), "history": history}
# END SOLUTION


# HIDE
if MAIN:
    tests.test_fit_alignment(fit_alignment)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Three starts, and two kinds of control

We train DAS from three starting directions. Next to it we put two controls that could spoil the story:

- **Shuffled targets**: the same training, but the wanted answers are dealt out to the wrong pairs. If this works too, our
  training would find "something" in any data.
- **Random**: 32 random directions, without training. If many of them work, finding one that works means little.

**Make a prediction first:** does a random direction ever swap $R$? In a space with eight dimensions, how far could luck get you?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    target = high_level_output(
        high_level_interchange(train["base_variables"], train["source_variables"], (0,))
    )
    fits = {}
    for seed in (0, 1, 2):
        for kind in ("DAS", "Shuffled targets"):
            targets = target
            if kind == "Shuffled targets":
                permutation = t.randperm(len(target), generator=t.Generator().manual_seed(400 + seed))
                targets = target[permutation]
            fitted = fit_alignment(
                train["base"],
                train["source"],
                targets,
                lambda h: h @ organism["readout"],
                rank=1,
                steps=300,
                learning_rate=0.03,
                seed=seed,
            )
            key = f"{kind}/seed{seed}"
            fits[key] = fitted
            bases[key] = fitted["basis"]
    for draw in range(32):
        bases[f"Random/draw{draw}"] = orthonormal_columns(
            t.randn(8, 1, dtype=t.float64, generator=t.Generator().manual_seed(600 + draw))
        )
    results = {name: evaluate_alignment(organism, heldout, q) for name, q in bases.items()}
    assert t.equal(readout_before, organism["readout"]), "Only alignment parameters may change."
    print("Six fits done, 32 random directions scored, and the model itself hasn't changed.")
    for group in ("DAS", "Shuffled targets", "Random"):
        values = [r["changed_iia"] for name, r in results.items() if name.startswith(group + "/")]
        print(f"{group}: changed-R IIA mean {np.mean(values):.1%}, min {min(values):.1%}, max {max(values):.1%}")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for name, fit in fits.items():
        shuffled = name.startswith("Shuffled")
        axes[0].plot(
            [r["step"] for r in fit["history"]],
            [r["loss"] for r in fit["history"]],
            color="#8a9eb2" if shuffled else "#bf4c28",
            alpha=0.7,
            linestyle="--" if shuffled else "-",
            label=name,
        )
    axes[0].set(
        xlabel="Step",
        ylabel="Training loss",
        title="Training: three DAS runs and three shuffled ones",
    )
    axes[0].legend(fontsize=7)
    groups = [
        "No-op",
        "Unused copy",
        "Known causal",
        "Mean direction",
        "Full donor",
        "DAS",
        "Shuffled targets",
        "Random",
    ]
    for x, group in enumerate(groups):
        chosen = [r for name, r in results.items() if name == group or name.startswith(group + "/")]
        for offset, field, color, label in [
            (-0.16, "iia", "#8a9eb2", "All pairs"),
            (0.16, "changed_iia", "#bf4c28", "Changed R only"),
        ]:
            values = [r[field] for r in chosen]
            jitter = np.linspace(-0.06, 0.06, len(values)) if len(values) > 1 else np.zeros(1)
            axes[1].scatter(
                x + offset + jitter, values, c=color, s=20, alpha=0.65, label=label if x == 0 else None
            )
            axes[1].plot(
                [x + offset - 0.1, x + offset + 0.1], [np.mean(values)] * 2, color=color, linewidth=2
            )
    axes[1].set_xticks(range(len(groups)), groups, rotation=40, ha="right")
    axes[1].set(
        ylim=(-0.04, 1.08),
        ylabel="Held-out interchange accuracy",
        title="How often each swap gives the wanted answer",
    )
    axes[1].legend(fontsize=8)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_learning_and_controls.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Compare the blue and the red dots for "No-op" and "Unused copy". Why do both have a blue dot at one half?

<details><summary>Answer</summary>

Blue counts all pairs, red only those where $R$ should change. Doing nothing gets half of all pairs right and none of the
ones that matter. The unused copy looks exactly like doing nothing.

All three DAS runs reach 100%, and so do the used direction and the mean direction. The mean direction needs no training at all,
so this tiny model doesn't show that you *need* DAS. GPT-2 will be a harder test.

The random directions average about 6%, but the luckiest one gets close to 60%. With eight dimensions, luck goes a long way.
The shuffled runs get between about a quarter and a half. If you shuffle four possible answers, about one pair in four keeps the
right one by chance, so this control isn't completely empty.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    comparison_names = [
        "Known causal",
        "Unused copy",
        "Mean direction",
        "Full donor",
        "DAS/seed0",
        "DAS/seed1",
        "DAS/seed2",
    ]
    for ax, metric, label in [
        (axes[0], "routing_coordinate_mae", "Mean distance"),
        (axes[1], "side_decision_accuracy", "Fraction of pairs"),
    ]:
        ax.bar(
            range(len(comparison_names)),
            [results[name][metric] for name in comparison_names],
            color=["#487d9b"] * 4 + ["#bf4c28"] * 3,
        )
        ax.set_xticks(range(len(comparison_names)), comparison_names, rotation=40, ha="right")
        ax.set(ylabel=label)
    axes[0].set_title("Distance from the source's routing value")
    axes[1].set_title("How often the base's S survives")
    axes[1].set_ylim(0, 1.05)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_coordinate_and_specificity.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Look at the three red bars on the left. DAS gives the right answer every time, and still it doesn't put the routing value
exactly where the source had it. The used direction does. So DAS found *another* direction. Which one?

## Where does DAS point?

**Make a prediction first:** two directions read $R$ perfectly, the used one and its unused copy. Where will DAS's learned
direction point? Along the used one, along the copy, or somewhere else? Write down an angle: 0° is the copy and 90° is the used
direction.

The cell below prints the answer. Then it turns a swap by hand from 0° to 90° and marks where each DAS run landed.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    used, copy = rotation[:, 0], rotation[:, 2]
    das_angles = {}
    for seed in (0, 1, 2):
        q = bases[f"DAS/seed{seed}"][:, 0]
        in_plane = float(t.stack([q @ used, q @ copy]).norm())
        das_angles[seed] = math.degrees(math.atan2(abs(float(q @ used)), abs(float(q @ copy))))
        print(
            f"DAS seed {seed}: |cos| with used feature {abs(float(q @ used)):.2f}, with unused copy "
            f"{abs(float(q @ copy)):.2f}, with side feature {abs(float(q @ rotation[:, 1])):.3f}; "
            f"{in_plane:.0%} of its length in the plane of the two probes, at {das_angles[seed]:.0f}° from the copy"
        )

    def angle_basis(degrees):
        angle = math.radians(degrees)
        return (math.cos(angle) * rotation[:, 2:3] + math.sin(angle) * rotation[:, :1]).contiguous()

    sweep = list(range(0, 91, 5))
    sweep_results = [evaluate_alignment(organism, heldout, angle_basis(a)) for a in sweep]
    PLAY_ANGLE_DEGREES = 30  # try your own angle; the red marker shows it
    play_result = evaluate_alignment(organism, heldout, angle_basis(PLAY_ANGLE_DEGREES))
    print(
        f"Angle {PLAY_ANGLE_DEGREES}°: changed-R IIA {play_result['changed_iia']:.0%}, "
        f"routing coordinate error {play_result['routing_coordinate_mae']:.2f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for ax, metric, label in [
        (axes[0], "changed_iia", "Changed-R IIA (new pairs)"),
        (axes[1], "routing_coordinate_mae", "Routing coordinate error"),
    ]:
        ax.plot(sweep, [r[metric] for r in sweep_results], "o-", color="#487d9b", label="Swap at this angle")
        ax.plot([PLAY_ANGLE_DEGREES], [play_result[metric]], "o", color="#bf4c28", ms=10, label="Your angle")
        for seed, angle in das_angles.items():
            ax.axvline(angle, color="#182c3a", linestyle=":", alpha=0.7, label="DAS seeds" if seed == 0 else None)
        ax.set(
            xlabel="Angle from the unused copy towards the used feature (degrees)",
            ylabel=label,
            xticks=range(0, 91, 15),
        )
    axes[0].set_ylim(-0.04, 1.08)
    axes[0].legend(fontsize=8)
    axes[0].set_title("Turn the direction: does the answer change?")
    axes[1].set_title("Distance from the source's routing value")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_angle_play.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
DAS points neither along the used direction nor along the copy. Why does it lean towards a direction that the model never reads?

<details><summary>Answer</summary>

All three runs land 61–64° from the unused copy: closer to the used direction, but clearly tilted.

Here's why that's allowed. Reading along a tilted direction, you see the difference between source and base *twice*, once from the
used number and once from its copy. So the swap moves the used number further than you might expect. If $\theta$ is the angle from
the copy, the used number moves by $(\cos\theta+\sin\theta)\sin\theta$ times the full difference between base and source. The
answer flips as soon as that's more than one half, which happens at 22.5°. This is the jump in the left panel.

Above 22.5° every angle gets 100%. The right panel shows that they aren't all the same. Only 45° (the mean direction) and
90° (the used direction) put the number exactly where the source had it. In between, the swap overshoots. The loss *likes* that: a
bigger push makes the model surer of the wanted answer. So DAS settles where the push is strong, not where the copy is exact.

This is the lesson to take to GPT-2. If a learned swap gives all the right answers, you've found *a* direction that works. You haven't
found the only one, and it may use parts that the model itself never reads.

</details>

**Try it yourself.** Change `PLAY_ANGLE_DEGREES` and rerun the cell. At which angle is the push largest? Then swap $S$ instead:
use `rotation[:, 1:2]` as the basis and `(1,)` in `high_level_interchange`. Which decision should now stay the base's?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- DAS learns the direction by gradient descent on the swap itself: the loss asks the swapped run for the answer from the
  story. It needs no label for where the variable is written.
- A direction can read $R$ perfectly and do nothing when you swap it. The unused copy did.
- All three DAS runs gave the right answer on every pair, and none of them found the used direction. They leaned more
  than 25° away from it. Right answers don't point to a single direction.
- Count the pairs where something should change on their own. Doing nothing already gets half of all pairs right.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Mary, John or James?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In the tiny model we knew where everything was. GPT-2 Small has 12 blocks and 768 numbers per token, and nobody tells us which of
them know that John came twice. Let's go back to the question from the top of the page.

> **Base:** When Mary and John went to the store, John gave a book to ...
>
> **Source:** When Tom and James went to the store, Tom gave a book to ...

In [11.2] you may have copied activations between two prompts that share their names. Here the source has *different* names. So if
we copy too much, we'll see it: James turns up in a story he isn't part of.

First, the story in code. Call the first two names $A$ and $B$, and let the **role** $R$ say which one comes again: $R=0$ for the
first name, $R=1$ for the second. The person who gets the book is the other one:

$$Y(A,B,R) = \begin{cases} B & R=0 \\ A & R=1. \end{cases}$$

A correct swap keeps the names of the base and takes the role of the source. That gives $Y(\text{Mary}, \text{John}, 0) = $ **John**.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 6 — which name do we want?

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Write `role_interchange_targets`. Each row of `base_names` holds the token IDs of $A$ and $B$. `source_roles` holds each source's
role, 0 or 1. Return the token ID of the name we want for each row.

The wanted name comes from the story, not from GPT-2. If you wrote the prompt "When Mary and John …, Mary gave a book to" and
GPT-2 got it wrong, the name we want would still be John.

<details><summary>Hint</summary>

If the source's role is 0, the first name comes twice, so we want the second one. If it's 1, we want the first one.

</details>

<details><summary>Expected output</summary>

For the names `[[11, 29], [11, 29], [37, 53], [37, 53]]` and the roles `[0, 1, 0, 1]`, the function returns `[29, 11, 53, 37]`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def role_interchange_targets(base_names: t.Tensor, source_roles: t.Tensor) -> t.Tensor:
#     "Return the base name that does not repeat after copying the source role."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def role_interchange_targets(base_names: t.Tensor, source_roles: t.Tensor) -> t.Tensor:
    if base_names.ndim != 2 or base_names.shape[1] != 2:
        raise ValueError("Use two base name token IDs per example.")
    if source_roles.shape != (len(base_names),) or not t.all(
        (source_roles == 0) | (source_roles == 1)
    ):
        raise ValueError("Use one binary source role per example.")
    return base_names.gather(1, (1 - source_roles.long())[:, None]).squeeze(1)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_role_interchange_targets(role_interchange_targets)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The prompts and the model

We have three sets of prompts. 72 are for training the swap, 48 are for making choices ("development"), and 96 are for the final
test. We won't look at the final ones before Part 6.

Every base prompt gets four sources: two with the same names and two with completely different names, one for each role. The
interesting pairs are the ones where the names differ *and* the role differs, like the pair above.

Each name is a single token, so we can find the repeated name exactly. The prompts have different lengths, so we pad them on the
left. That way the last token is always in the same place.

The next cell loads GPT-2, freezes it, and stores what goes into its blocks for each prompt.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        utils.MODEL_ID, revision=utils.REVISION
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    gpt2 = (
        AutoModelForCausalLM.from_pretrained(
            utils.MODEL_ID,
            revision=utils.REVISION,
            dtype=t.float32,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    gpt2.requires_grad_(False)
    train_rows = utils.prompt_rows("train")
    dev_rows = utils.prompt_rows("development")
    train_interventions = utils.interchange_pairs(train_rows)
    dev_interventions = utils.interchange_pairs(dev_rows)
    name_ids = utils.name_token_ids(tokenizer, train_rows)
    train_cache = capture_native(gpt2, tokenizer, train_rows, layers=(3, 6, 9, 10))
    dev_cache = capture_native(gpt2, tokenizer, dev_rows, layers=tuple(range(12)))  # every block's input

    for rows, interventions in [(train_rows, train_interventions), (dev_rows, dev_interventions)]:
        names = t.tensor(
            [[name_ids[rows[p["base"]]["a"]], name_ids[rows[p["base"]]["b"]]] for p in interventions]
        )
        source_roles = t.tensor([rows[p["source"]]["role"] for p in interventions])
        expected = t.tensor([name_ids[p["target"]] for p in interventions])
        t.testing.assert_close(role_interchange_targets(names, source_roles), expected)
    print("The names we want match on all 480 training and development pairs.")
    print("Base:  ", dev_rows[0]["prompt"], "...")
    print("Source:", dev_rows[dev_interventions[3]["source"]]["prompt"], "...")
    print("We want:", dev_interventions[3]["target"])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In this example the names are the other way round. Mary gives the pen, so GPT-2's own answer would be John. The source repeats its *second*
name, James. So we want the base's *first* name, Mary.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 7 — run GPT-2 from the middle

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-25 minutes on this exercise.
> ```

We want to change one vector in the middle of GPT-2 and see what comes out. Everything before that point stays the same, so we
don't have to compute it again. We take it from the cache and run only the blocks that come after.

Write `continue_native(model, cache, layer, indices, replacement, mode)`:

1. Take the stored input of block `layer` for the base prompts in `indices`: `cache.hidden[layer][indices]`. This is the whole
   sequence, with all its tokens. Clone it.
2. In each row, overwrite **one** token's vector with the matching row of `replacement`. `cache.positions(mode)[indices]` tells you
   which token. `"subject"` is the name that comes twice, `"end"` is the last token, where GPT-2 predicts the next word.
3. Run block `layer` and every block after it. Each block needs `cache.causal_mask[indices]` as its attention
   mask. The positions are already in the stored input, because GPT-2 adds them before block 0.
4. Apply `model.transformer.ln_f` and `model.lm_head`, and return the logits at the last token.

The same prompt can appear twice in `indices`, with two different replacements. Don't use `no_grad` in here: in Part 5 a gradient
has to get from the answer back to `replacement`.

<details><summary>Hint - which blocks do you run?</summary>

`cache.hidden[layer]` was captured by a pre-hook on `model.transformer.h[layer]`: it is the *input* to block
`layer`, the residual stream after blocks `0 … layer-1`. So after replacing one vector, you still have to run
block `layer` itself, then every later block: `model.transformer.h[layer:]`. Starting at `h[layer + 1:]` would
skip a block. Each block needs the cached causal mask for the selected rows.

</details>

<details><summary>Help - what must stay attached to the computation graph?</summary>

Only the path from `replacement` to the logits. Writing into a clone keeps that path: PyTorch remembers which values you wrote.
The frozen weights are no problem either. `requires_grad=False` means that they don't get a gradient *themselves*. A gradient
can still pass through them.

</details>

<details><summary>Expected output</summary>

On a small random GPT-2, your logits and gradients match a full forward pass with a hook, at every block and at both tokens. You
should see `Native continuation logits and gradient tests passed!`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def continue_native(model, cache, layer, indices, replacement, mode="subject"):
#     "Run the frozen native tail while differentiating the replaced activation."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def continue_native(model, cache, layer, indices, replacement, mode="subject"):
    """Resume native blocks after changing one residual vector in each base.

    Slice assignment into a clone is differentiable with respect to replacement.
    All other token positions retain their cached recipient activations.
    """
    require_frozen(model)
    hidden = cache.hidden[layer][indices].clone()
    if replacement.shape != (len(indices), hidden.shape[-1]):
        raise ValueError("Supply one replacement vector per selected recipient.")
    hidden[t.arange(len(indices)), cache.positions(mode)[indices]] = replacement
    for block in model.transformer.h[layer:]:
        hidden = block(
            hidden,
            None,
            cache.causal_mask[indices],
            None,
            encoder_attention_mask=None,
            use_cache=False,
            position_ids=cache.tokens["position_ids"][indices],
        )
    return model.lm_head(model.transformer.ln_f(hidden)[:, -1])
# END SOLUTION


# HIDE
if MAIN:
    tests.test_continue_native(continue_native)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next cell repeats this check on the real GPT-2, at six places. This is only about our code. It doesn't tell us anything about roles yet.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    native_path_checks = []
    check_indices = t.tensor([0, 1, 24, 25])
    for layer in (3, 6, 9):
        for mode in ("subject", "end"):
            activation = dev_cache.activations(layer, mode)[check_indices]
            for label, replacement in [("No-op", activation), ("Whole donor", activation.flip(0))]:
                with t.no_grad():
                    own_logits = continue_native(
                        gpt2, dev_cache, layer, check_indices, replacement, mode
                    )
                    oracle_logits = full_forward_intervention(
                        gpt2, dev_cache, layer, check_indices, replacement, mode
                    )
                logit_error = float((own_logits - oracle_logits).abs().max())
                probability_error = float(
                    (own_logits.softmax(-1) - oracle_logits.softmax(-1)).abs().max()
                )
                assert logit_error < 2e-3 and probability_error < 1e-4
                native_path_checks.append(
                    dict(
                        layer=layer,
                        position=mode,
                        intervention=label,
                        max_logit_error=logit_error,
                        max_probability_error=probability_error,
                    )
                )
    replacement = dev_cache.activations(9, "end")[check_indices].flip(0).clone().requires_grad_()
    check_targets = t.tensor([name_ids[dev_rows[i]["answer"]] for i in check_indices], device=device)
    own_logits = continue_native(gpt2, dev_cache, 9, check_indices, replacement, "end")
    oracle_logits = full_forward_intervention(gpt2, dev_cache, 9, check_indices, replacement, "end")
    own_gradient = t.autograd.grad(intervention_loss(own_logits, check_targets), replacement)[0]
    oracle_gradient = t.autograd.grad(
        t.nn.functional.cross_entropy(oracle_logits, check_targets), replacement
    )[0]
    t.testing.assert_close(own_gradient, oracle_gradient, atol=1e-4, rtol=1e-3)
    assert own_gradient.norm() > 0
    print("Starting from the middle gives the same logits and gradients as a full run, in all 12 comparisons.")
    print("Largest difference between two logits:", max(row["max_logit_error"] for row in native_path_checks))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Whose name comes out?

Now we can ask the question. We take the vector at the **last token** of the source prompt, all 768 numbers of it, and put it
in place of the base's vector at the same token. Then GPT-2 finishes its run. We do this at the input of block 0, of block 1, and so
on up to block 11.

**Make a prediction first.** For each depth, whose name does GPT-2 say?

- **Mary**, the base's own answer;
- **John**, the base's other name, which is what we want;
- **James**, the source's answer.

Sketch it: depth from 0 to 11 on the horizontal axis, and which name wins on the vertical one. At block 0 you can be sure. Both
prompts end in the same word, "to", so what does the vector at the last token hold before any block has run?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 8 — copy everything, at every depth

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write `who_answers(model, cache, base, source, names, layers)`. `base` and `source` are row numbers, one per pair. Each row of
`names` holds three token IDs for that pair: the base's answer, the base's other name, and the source's answer.

For every depth in `layers`, copy the source's vector at the `"end"` token into the base prompt and run the rest of GPT-2 with your
`continue_native`. Then count what GPT-2 says. Return a tensor of whole numbers with one row per depth and four columns: how often each
of the three names came out, and how often it was **something else**.

GPT-2 may say any word in its vocabulary, so take the largest logit over all of them.

<details><summary>Hint 1</summary>

`cache.activations(layer, "end")` holds one vector per prompt. Which rows do you need, those of `base` or those of `source`? And which
rows does `continue_native` need for the rest of the sentence?

</details>

<details><summary>Hint 2</summary>

`continue_native` edits the repeated name unless you tell it otherwise. You can use `no_grad` *around* it here, because we aren't
training anything.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def who_answers(model, cache, base, source, names, layers) -> t.Tensor:
#     "Copy the source's last-token vector at each depth and count whose name GPT-2 says."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def who_answers(model, cache, base, source, names, layers) -> t.Tensor:
    """Copy the source's last-token vector at each depth and count whose name GPT-2 says."""
    counts = t.zeros(len(layers), 4, dtype=t.long)
    for row, layer in enumerate(layers):
        with t.no_grad():
            logits = continue_native(model, cache, layer, base, cache.activations(layer, "end")[source], "end")
        said = logits.argmax(-1)
        counts[row, :3] = (said[:, None] == names).sum(0)
        counts[row, 3] = len(base) - counts[row, :3].sum()
    return counts
# END SOLUTION


# HIDE
if MAIN:
    tests.test_who_answers(who_answers)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We need a control. Suppose John comes out at some depth. Is that because of the source's *role*? Or does any foreign vector confuse
GPT-2 so much that it picks the other name?

So we do it twice. First with sources where the **other** name comes twice, like our Tom and James prompt. Then with sources that have
different names too, but the **same** role as the base ("When Tom and James …, *James* gave a book to"). For those we want
Mary to stay.

**Before you run it:** what should the second picture look like if John comes from the role? What if he comes from confusion?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    depths = tuple(range(12))
    depth_counts = {}
    for title, changed in [("Source with the other role", True), ("Control: source with the same role", False)]:
        chosen = [p for p in dev_interventions if p["cross_name"] and p["changed_role"] == changed]
        names = []
        for p in chosen:
            row = dev_rows[p["base"]]
            other_name = row["b"] if row["answer"] == row["a"] else row["a"]
            names.append([name_ids[row["answer"]], name_ids[other_name], name_ids[dev_rows[p["source"]]["answer"]]])
        depth_counts[title] = who_answers(
            gpt2,
            dev_cache,
            t.tensor([p["base"] for p in chosen]),
            t.tensor([p["source"] for p in chosen]),
            t.tensor(names, device=device),
            depths,
        )
        print(f"{title} ({len(chosen)} pairs)")
        print("  copied at the input of block " + " ".join(f"{d:>3}" for d in depths))
        for label, column in zip(["Mary (stays)", "John (other)", "James (source)", "something else"], depth_counts[title].T.tolist()):
            print(f"  {label:<28} " + " ".join(f"{c:>3}" for c in column))
    utils.plot_who_answers(depth_counts)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_who_answers.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Look at the left panel from left to right. All three guesses from the top of the page were right, each at its own depth.

What does the vector at the last token know at the input of block 8, 9 and 10? And what does the right panel add?

<details><summary>Answer</summary>

Up to block 7 the copy changes nothing. **Mary** stays, although we replaced all 768 numbers. Either the
role hasn't reached the last token yet, or no later block reads it there.

At the input of block 9, **John** comes out: 26 of 48 pairs, and James not once. The vector carries which name repeats, but not
yet who that is. The role is there before the name.

One block later the source's answer itself arrives. At block 10 **James** wins 26 pairs, at block 11 he wins 42.

The right panel rules out confusion. With a source of the same role, Mary stays at block 9 in 40 of 48 pairs and John never comes
out. Then James takes over, just as on the left.

"Something else" is almost always the word " the". "Gave a pen to the …" is a good sentence too, and
after some of these copies GPT-2 prefers it to any name.

If you did [1.4.1], you know who does this. Heads 7.3, 7.9, 8.6 and 8.10 tell the last token which name came twice. Then heads
9.6, 9.9 and 10.0 use that to fetch the other name. We copied right between the two groups.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- The name we want has the base prompt's names and the source prompt's role. For our pair that's **John**: not Mary (nothing changed) and
  not James (the source's answer).
- What a copied vector brings along depends on the depth. At GPT-2's last token it's first nothing, then the role, then the name.
- At the input of block 9 the whole vector carries the role and not yet the name. A source with the same role changes nothing
  there. So John comes from the role, not from a confused model.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ Reading a role, swapping a role
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
At block 9 we copied 768 numbers and got the role. How many of those numbers are about the role? And which ones?

There are two ways to look for them, and you know both by now.

- A **probe** gets activations with their role and learns to *read* it.
- **DAS** gets pairs with the wanted answer and learns to *swap* it.

You've met directions that are easy to read and hardly change anything: the circle of weekdays in [11.1], and in this lesson the
unused copy. Is GPT-2's role like that too? We build the probe first.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 9 — train a probe that reads the role

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Our probe is a ridge regression, a linear fit that prefers small weights. It predicts $+1$ for role 1 and $-1$ for role 0. Subtract
the mean from the activations and from the targets first. With $n$ activations as the rows of $X$ and the targets $y$, the weights are

$$w = X^\top (XX^\top + n\lambda I)^{-1}(y - \bar y).$$

This form solves a system with $n$ unknowns instead of 768. We only have 72 prompts, so it's much smaller.

Return a dictionary with

- `coefficient`: the weights $w$;
- `x_mean` and `y_mean`: the two means you subtracted, so that we can read the role of new activations;
- `basis`: $w$ scaled to length one, as a matrix with one column. This is the direction we'll swap along.

<details><summary>Hint - how will we read the role of a new prompt?</summary>

Subtract `x_mean`, multiply by `coefficient`, add `y_mean`, and look at the sign. All three numbers come from the training
prompts.

</details>

<details><summary>Expected output</summary>

Your weights match a second way to solve the same problem. Adding the same number to every activation doesn't change
them. You should see `Observational probe tests passed!`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_role_probe(activations: t.Tensor, roles: t.Tensor, ridge: float = 0.1) -> dict:
#     "Fit an observational role predictor and its normalized intervention direction."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_role_probe(activations: t.Tensor, roles: t.Tensor, ridge: float = 0.1) -> dict:
    """Observational ridge probe; its coefficient defines a rank-one edit.

    Fit only training activations to predict R in {-1, +1}. Solving in sample
    space avoids a width × width inverse. This is a predictive baseline, with
    no intervention loss. It need not identify a causally effective subspace.
    """
    if activations.ndim != 2 or roles.shape != (len(activations),) or ridge <= 0:
        raise ValueError("Use one binary role label per activation and positive ridge.")
    if not t.all((roles == 0) | (roles == 1)):
        raise ValueError("Role labels must be zero or one.")
    x_mean = activations.mean(0)
    target = roles.to(activations) * 2 - 1
    y_mean = target.mean()
    centered = activations - x_mean
    gram = centered @ centered.T
    dual = t.linalg.solve(
        gram
        + ridge
        * len(activations)
        * t.eye(len(activations), dtype=activations.dtype, device=activations.device),
        target - y_mean,
    )
    coefficient = centered.T @ dual
    if coefficient.norm() < 1e-8:
        raise ValueError("The fitted probe has no direction.")
    return dict(
        basis=(coefficient / coefficient.norm())[:, None],
        coefficient=coefficient,
        x_mean=x_mean,
        y_mean=y_mean,
    )
# END SOLUTION


# HIDE
if MAIN:
    tests.test_fit_role_probe(fit_role_probe)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 10 — DAS on GPT-2

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-30 minutes on this exercise.
> ```

This is your DAS from Part 3 with two changes.

**Small batches.** Running GPT-2 on all 288 training pairs at every step would take too long. In every round, shuffle all pairs and go through
them in batches of `batch_size`. The last batch of a round may be smaller. Then shuffle again.

**The rest of the sentence.** GPT-2 also needs the base prompt's other tokens. So `continue_model` takes two arguments now:
`continue_model(pair_indices, replacement)`, where `pair_indices` says which pairs are in the batch.

Start from a random matrix of shape `[width, rank]` with standard deviation `1 / sqrt(width)`, drawn with a generator seeded by
`seed`. Return `basis`, the clean directions after the last step (detached), and `history`, a list with one dictionary per step
whose `loss` is that batch's loss *before* the update.

<details><summary>Hint - one step, in order</summary>

Clean directions → swap for this batch → `continue_model` → `intervention_loss` → `zero_grad` → `backward` → Adam step. Only the raw matrix goes
into the optimizer. If the loss stays flat, print the size of its gradient.

</details>

<details><summary>Expected output</summary>

The test uses the tiny model with 64 pairs and batches of 10, so each round ends with a batch of 4. The learned swap gives the
wanted answer on more than 97% of new pairs. You should see `Minibatch alignment tests passed!`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_minibatch_alignment(
#     base: t.Tensor,
#     source: t.Tensor,
#     targets: t.Tensor,
#     continue_model: Callable[[t.Tensor, t.Tensor], t.Tensor],
#     *,
#     rank: int,
#     steps: int = 120,
#     batch_size: int = 16,
#     learning_rate: float = 0.01,
#     seed: int = 0,
# ) -> dict:
#     "DAS in small batches: learn `rank` orthonormal directions to swap."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_minibatch_alignment(
    base: t.Tensor,
    source: t.Tensor,
    targets: t.Tensor,
    continue_model: Callable[[t.Tensor, t.Tensor], t.Tensor],
    *,
    rank: int,
    steps: int = 120,
    batch_size: int = 16,
    learning_rate: float = 0.01,
    seed: int = 0,
) -> dict:
    """DAS in small batches. `continue_model(pair_indices, replacement)` knows each base prompt's other tokens."""
    if base.ndim != 2 or source.shape != base.shape or targets.shape != (len(base),):
        raise ValueError("Use paired activation matrices and one target per pair.")
    if not 1 <= rank <= base.shape[1] or min(steps, batch_size) < 1 or learning_rate <= 0:
        raise ValueError("Rank, training steps, batch size and learning rate must be positive.")
    base, source = base.detach(), source.detach()
    # Draw on the CPU: the same seed then gives the same start and the same batches with and without a GPU.
    generator = t.Generator().manual_seed(seed)
    start = t.randn(base.shape[1], rank, dtype=base.dtype, generator=generator) / base.shape[1] ** 0.5
    raw = t.nn.Parameter(start.to(base.device))
    optimizer = t.optim.Adam([raw], lr=learning_rate)
    history, order, offset = [], t.empty(0, dtype=t.long), 0
    for step in range(steps):
        if offset >= len(order):
            order = t.randperm(len(base), generator=generator)
            offset = 0
        indices = order[offset : offset + batch_size]
        offset += batch_size
        basis = orthonormal_columns(raw)
        replacement = subspace_interchange(base[indices], source[indices], basis)
        logits = continue_model(indices, replacement)
        loss = intervention_loss(logits, targets[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not t.isfinite(loss) or raw.grad is None or not t.isfinite(raw.grad).all():
            raise ValueError("A finite intervention gradient must reach the alignment.")
        history.append(
            dict(
                step=step,
                loss=float(loss.detach()),
                gradient_norm=float(raw.grad.norm()),
                batch_size=len(indices),
                iia=float((logits.detach().argmax(-1) == targets[indices]).float().mean()),
            )
        )
        optimizer.step()
    return dict(basis=orthonormal_columns(raw).detach().clone(), history=history)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_fit_minibatch_alignment(fit_minibatch_alignment)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Three small helpers

The next cell doesn't contain new ideas. Skim it and check that you recognise your own functions.

- `evaluate_native_pairs` runs a list of pairs through your swap and your `continue_native`, and returns GPT-2's logits.
- `train_native_alignment` calls your DAS at one place in GPT-2.
- `native_metrics` counts how often GPT-2 says the name we want. Our main score is on the pairs where **both** the names and the
  role differ. We'll call it the **swap rate** (in the code it's `cross_changed`).

We never drop a pair because GPT-2 got the original prompt wrong.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    native_metrics = utils.native_metrics


def evaluate_native_pairs(cache, interventions, layer, mode, basis=None, whole_donor=False):
    activation = cache.activations(layer, mode)
    basis = None if basis is None else basis.to(activation)
    all_logits = []
    with t.no_grad():
        for start in range(0, len(interventions), 24):
            batch = interventions[start : start + 24]
            base = t.tensor([p["base"] for p in batch])
            source = t.tensor([p["source"] for p in batch])
            replacement = (
                activation[source]
                if whole_donor
                else subspace_interchange(activation[base], activation[source], basis)
            )
            all_logits.append(continue_native(gpt2, cache, layer, base, replacement, mode).cpu())
    return t.cat(all_logits)
if MAIN:
    train_base_indices = t.tensor([p["base"] for p in train_interventions])
    train_source_indices = t.tensor([p["source"] for p in train_interventions])
    train_names = t.tensor(
        [
            [name_ids[train_rows[p["base"]]["a"]], name_ids[train_rows[p["base"]]["b"]]]
            for p in train_interventions
        ]
    )
    train_roles = t.tensor([train_rows[p["source"]]["role"] for p in train_interventions])
    train_targets = role_interchange_targets(train_names, train_roles)


def train_native_alignment(layer, mode, rank, seed, steps, shuffled=False):
    activation = train_cache.activations(layer, mode)
    targets = train_targets
    if shuffled:  # deal the sources' roles out to the wrong pairs; the wanted name is still one of the base's two
        permutation = t.randperm(len(targets), generator=t.Generator().manual_seed(400 + seed))
        targets = role_interchange_targets(train_names, train_roles[permutation])

    def tail(pair_indices, replacement):
        return continue_native(
            gpt2, train_cache, layer, train_base_indices[pair_indices], replacement, mode
        )

    return fit_minibatch_alignment(
        activation[train_base_indices],
        activation[train_source_indices],
        targets.to(device),
        tail,
        rank=rank,
        seed=seed,
        steps=steps,
        batch_size=16,
        learning_rate=0.01,
    )
if MAIN:
    native_weights_before = weight_digest(gpt2)
    dev_base_indices = t.tensor([p["base"] for p in dev_interventions])
    dev_noop = native_metrics(
        dev_cache.logits[dev_base_indices], dev_interventions, dev_rows, name_ids, dev_cache.logits
    )
    print(f"GPT-2 completes {dev_noop['native_prompt_accuracy']:.1%} of the development prompts with the right name.")
    print(
        f"Without a swap it says the name we want on {dev_noop['cross_changed']['iia']:.1%} of the {dev_noop['cross_changed']['n']} pairs."
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Where can you read it, and where can you swap it?

We compare six places: the input of blocks 3, 6 and 9, each at the name that comes twice ("subject") and at the last token ("end").
At each place we train a probe, and DAS with a single direction. Then we ask two questions: does the probe *read* the role on new
prompts? And how often does each swap bring out the name we want?

You already know one row of the result, the whole vector at the last token.

**Make a prediction first:**

- Where will the probe read the role best?
- Where will a swap along the *probe's* direction work best?
- Where will a swap along DAS's direction work best? Can one direction do as well as the whole vector?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    site_results = []
    site_fits = {}
    site_logits = {}
    for layer in (3, 6, 9):
        for mode in ("subject", "end"):
            activation = train_cache.activations(layer, mode)
            roles = t.tensor([row["role"] for row in train_rows])
            probe = fit_role_probe(activation, roles)
            predicted_role = (
                (dev_cache.activations(layer, mode) - probe["x_mean"]) @ probe["coefficient"]
                + probe["y_mean"]
            ) > 0
            probe_accuracy = float(
                predicted_role.cpu().eq(t.tensor([r["role"] for r in dev_rows])).float().mean()
            )
            fit = train_native_alignment(layer, mode, rank=1, seed=0, steps=120)
            site_fits[layer, mode] = fit
            for method, basis, whole in [
                ("Probe", probe["basis"], False),
                ("DAS", fit["basis"], False),
                ("Whole donor", None, True),
            ]:
                logits = evaluate_native_pairs(dev_cache, dev_interventions, layer, mode, basis, whole)
                site_logits[layer, mode, method] = logits
                metrics = native_metrics(
                    logits, dev_interventions, dev_rows, name_ids, dev_cache.logits
                )
                site_results.append(
                    dict(
                        layer=layer,
                        position=mode,
                        method=method,
                        metrics=metrics,
                        probe_accuracy=probe_accuracy,
                    )
                )
            print(f"Block {layer}, {mode}: done.")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    sites = [(layer, mode) for layer in (3, 6, 9) for mode in ("subject", "end")]
    lookup = {(r["layer"], r["position"], r["method"]): r for r in site_results}
    matrix = np.array(
        [
            [lookup[layer, mode, "Probe"]["probe_accuracy"] for layer, mode in sites],
            *[
                [
                    lookup[layer, mode, method]["metrics"]["cross_changed"]["iia"]
                    for layer, mode in sites
                ]
                for method in ("Probe", "DAS", "Whole donor")
            ],
            [dev_noop["cross_changed"]["iia"]] * len(sites),
        ]
    )
    fig, ax = plt.subplots(figsize=(10, 4.3), constrained_layout=True)
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(
                col,
                row,
                f"{matrix[row, col]:.0%}",
                ha="center",
                va="center",
                color="white" if matrix[row, col] > 0.55 else "#182c3a",
            )
    ax.set_xticks(range(len(sites)), [f"Block {layer}" + chr(10) + mode for layer, mode in sites])
    ax.set_yticks(
        range(5),
        [
            "Probe reads the role",
            "Swap along the probe",
            "Swap along DAS",
            "Copy the whole vector",
            "No swap",
        ],
    )
    ax.grid(False)
    ax.set_title(
        "Top row: how often the probe reads the role (48 prompts)"
        + chr(10)
        + "Other rows: how often GPT-2 says the name we want after a swap (48 pairs)"
    )
    fig.colorbar(
        im,
        ax=ax,
        label="Accuracy",
        shrink=0.85,
    )
    plt.show()

    ranked_sites = sorted(
        [r for r in site_results if r["method"] == "DAS"],
        key=lambda r: (
            -r["metrics"]["cross_changed"]["iia"],
            -r["metrics"]["cross_changed_target_probability"],
            r["layer"],
            r["position"] != "subject",
        ),
    )
    SELECTED_LAYER, SELECTED_POSITION = ranked_sites[0]["layer"], ranked_sites[0]["position"]
    for row_label, row in zip(["Probe reads R", "Probe swap", "DAS swap", "Whole donor", "No intervention"], matrix):
        print(f"{row_label:>16}: " + "  ".join(f"{v:4.0%}" for v in row))
    print(f"Best place for DAS: input of block {SELECTED_LAYER}, position {SELECTED_POSITION}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_native_site_comparison.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Compare the first row with the second. What would you have concluded if you had only trained the probe?

<details><summary>Answer</summary>

At the repeated name, the probe reads the role on **every** development prompt, at all three depths. You'd have said that you found the
role. But a swap along the same direction gives the name we want on at most 1 of 48 pairs.

The probe learned what *differs* between the two roles. Nothing told it to care about what the later blocks *use*. DAS gets
46% at the repeated name before block 6 and 60% at the last token before block 9, with one direction as well.

Look at the last token before block 9 once more. The whole vector gets 54% there and one learned direction 60%. That's 26 and
29 pairs of 48, so we can't call it better. But one direction out of 768 does the job of all of them.

</details>

**Try it yourself.** Which place would *you* have chosen? Set `PLAY_LAYER` and `PLAY_POSITION` below and train DAS there with a new
seed. Does your place come out the same as in the table? This only uses the development prompts, so you can try as often as you like.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    PLAY_LAYER, PLAY_POSITION = 6, "subject"
    play_fit = train_native_alignment(PLAY_LAYER, PLAY_POSITION, rank=1, seed=3, steps=120)
    play_logits = evaluate_native_pairs(
        dev_cache, dev_interventions, PLAY_LAYER, PLAY_POSITION, play_fit["basis"]
    )
    play_metric = native_metrics(play_logits, dev_interventions, dev_rows, name_ids, dev_cache.logits)
    whole_metric = lookup[PLAY_LAYER, PLAY_POSITION, "Whole donor"]["metrics"]
    fig, ax = plt.subplots(figsize=(6.5, 3.5), constrained_layout=True)
    ax.bar(
        ["No swap", "Whole vector", "Your place, seed 3"],
        [
            dev_noop["cross_changed"]["iia"],
            whole_metric["cross_changed"]["iia"],
            play_metric["cross_changed"]["iia"],
        ],
        color=["#8a9eb2", "#487d9b", "#bf4c28"],
    )
    ax.set(
        ylim=(0, 1),
        ylabel="Swap rate (development)",
        title=f"Block {PLAY_LAYER} input / {PLAY_POSITION}: a new training seed",
    )
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_native_site_play.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is one direction enough?

The role is a single yes/no fact. So one direction should be enough, shouldn't it?

**Make a prediction first:** we train DAS at the last token before block 9 with 1, 2, 4 and 8 directions. Sketch the swap rate against the
number of directions. Is it flat? Does it rise? Where does it end up, compared with the whole vector (26 of 48)?

We decide now how we'll choose, before we see the numbers: the highest swap rate on the development prompts wins. If two are equal, we
take the one that makes GPT-2 surer of the name we want.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    rank_fits, rank_results, rank_logits = {}, [], {}
    for rank in (1, 2, 4, 8):
        fit = train_native_alignment(SELECTED_LAYER, SELECTED_POSITION, rank=rank, seed=0, steps=240)
        logits = evaluate_native_pairs(
            dev_cache, dev_interventions, SELECTED_LAYER, SELECTED_POSITION, fit["basis"]
        )
        metrics = native_metrics(logits, dev_interventions, dev_rows, name_ids, dev_cache.logits)
        rank_fits[rank], rank_logits[rank] = fit, logits
        rank_results.append(dict(rank=rank, metrics=metrics))
    SELECTED_RANK = sorted(
        rank_results,
        key=lambda r: (
            -r["metrics"]["cross_changed"]["iia"],
            -r["metrics"]["cross_changed_target_probability"],
            r["rank"],
        ),
    )[0]["rank"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for ax, field, label in [
        (axes[0], "iia", "Swap rate (48 development pairs)"),
        (axes[1], "probability", "Mean probability of the name we want"),
    ]:
        values = [
            r["metrics"]["cross_changed"]["iia"]
            if field == "iia"
            else r["metrics"]["cross_changed_target_probability"]
            for r in rank_results
        ]
        baseline = (
            dev_noop["cross_changed"]["iia"]
            if field == "iia"
            else dev_noop["cross_changed_target_probability"]
        )
        ax.plot([r["rank"] for r in rank_results], values, "o-", color="#bf4c28", label="DAS / seed 0")
        ax.axhline(baseline, color="#8a9eb2", linestyle="--", label="No swap")
        ax.set(xlabel="Number of directions", ylabel=label, xticks=[1, 2, 4, 8], ylim=(0, 1))
        ax.legend()
    fig.suptitle("How many directions does the swap need?")
    plt.show()
    for r in rank_results:
        m = r["metrics"]
        print(f"{r['rank']} direction(s): swap rate {m['cross_changed']['iia']:.1%} "
              f"({round(m['cross_changed']['iia'] * m['cross_changed']['n'])}/{m['cross_changed']['n']}), "
              f"probability of the name we want {m['cross_changed_target_probability']:.2f}")
    print(f"Our choice: input of block {SELECTED_LAYER}, position {SELECTED_POSITION}, {SELECTED_RANK} directions")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_native_rank_selection.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Eight directions swap more pairs than all 768. How can copying *less* work better?

<details><summary>Answer</summary>

One direction swaps 28 of 48 pairs, two swap 33, four 37 and eight 38. The whole vector swapped 26. (In the table above, one direction
had 29. There we trained for 120 steps, here for 240.)

Remember what we asked for. The whole vector brings everything the source has at that token, wanted or not. DAS was *trained* to
get the name we want. It can push harder than the source does, as you saw in the
tiny model, where DAS overshot. Perhaps it also leaves out something that gets in the way. But be careful with this lead of 38 against 26. The
development prompts use the same name pairs as the training. We'll see in the next part whether it lasts.

So this curve doesn't tell us that the role "has" eight dimensions. More directions give the training more room, and the numbers grow more
and more slowly. Our rule picks eight.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

- A probe is trained to *read* the role, DAS to *swap* it. At the repeated name, the probe read the role on all 48 prompts, and a swap along
  its direction worked on at most one pair.
- DAS worked best at the last token before block 9. In Part 4, that's the depth where the role had arrived and the name hadn't.
- One learned direction did about as well there as the whole vector. Eight did better.
- We chose the place and the number of directions on the 48 development prompts. From here on we don't change them.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 6️⃣ New names, new sentences
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
So far, everything we know comes from sentences and name pairs that DAS may have got used to. Mary always came with John. Did it learn
*which name repeats*, or did it learn our prompts?

The 96 final prompts have three new sentences and new name pairs. In half of them, at least one name was never used in training. We
keep our choice, the last token before block 9 with 8 directions, train it with three seeds, and run it once. Next to it we put:

- **no swap**;
- the **probe direction**, from the probe that reads the role at this place;
- the **mean direction**: the average activation with role 1 minus the average with role 0, as in [9.1];
- **DAS with shuffled roles**: the same training, but each pair gets the role of some other pair's source. The name it's trained to give
  is still one of the base's two names, only not the right one of the two;
- **8 random directions**, 32 times.

We count against the name we want, as in Exercise 6, and we keep the prompts that GPT-2 gets wrong on its own.

**Make a prediction first:** rank the five from worst to best, and put DAS where you think it belongs. The probe reads the role here on 79% of the
development prompts. The mean direction isn't trained on swaps either. Will one of them do?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    assert (SELECTED_LAYER, SELECTED_POSITION, SELECTED_RANK) == (
        utils.FINAL_LAYER,
        utils.FINAL_POSITION,
        utils.FINAL_RANK,
    ), "Part 5 chose another place or another number of directions than the text below describes."
    final_fits, final_bases = {}, {}
    for seed in utils.FINAL_SEEDS:
        for shuffled in (False, True):
            name = ("Shuffled" if shuffled else "DAS") + f"/seed{seed}"
            fit = train_native_alignment(
                SELECTED_LAYER, SELECTED_POSITION, SELECTED_RANK, seed, utils.FINAL_STEPS, shuffled
            )
            final_fits[name] = fit
            final_bases[name] = fit["basis"]

    selected_activation = train_cache.activations(SELECTED_LAYER, SELECTED_POSITION)
    roles = t.tensor([row["role"] for row in train_rows])
    final_probe = fit_role_probe(selected_activation, roles)
    mean_direction = selected_activation[roles == 1].mean(0) - selected_activation[roles == 0].mean(0)
    final_bases["Role probe"] = final_probe["basis"]
    final_bases["Mean direction"] = (mean_direction / mean_direction.norm())[:, None]
    final_bases["No intervention"] = t.empty(768, 0)
    for seed in utils.RANDOM_SEEDS:
        final_bases[f"Random/seed{seed}"] = orthonormal_columns(
            t.randn(768, SELECTED_RANK, generator=t.Generator().manual_seed(seed))
        )

    final_rows = utils.prompt_rows("final")
    final_interventions = utils.interchange_pairs(final_rows)
    final_cache = capture_native(gpt2, tokenizer, final_rows, layers=(SELECTED_LAYER, 10))
    final_logits, final_metrics = {}, {}
    for name, basis in final_bases.items():
        logits = evaluate_native_pairs(final_cache, final_interventions, SELECTED_LAYER, SELECTED_POSITION, basis)
        final_logits[name] = logits
        final_metrics[name] = native_metrics(logits, final_interventions, final_rows, name_ids, final_cache.logits)
    assert weight_digest(gpt2) == native_weights_before
    assert all(parameter.grad is None for parameter in gpt2.parameters())

    def final_count(name, subgroup="cross_changed"):
        metric = final_metrics[name][subgroup]
        return round(metric["iia"] * metric["n"]), metric["n"]

    for name in ["No intervention", "Role probe", "Mean direction", "DAS/seed0", "DAS/seed1", "DAS/seed2"]:
        k, n = final_count(name)
        print(f"{name:>16}: GPT-2 says the name we want on {k} of {n} pairs")
    shuffled_counts = [final_count(f"Shuffled/seed{s}")[0] for s in utils.FINAL_SEEDS]
    random_counts = [final_count(f"Random/seed{s}")[0] for s in utils.RANDOM_SEEDS]
    print(f"  Shuffled roles: {', '.join(map(str, shuffled_counts))} of 96 (three seeds)")
    print(f"32 random draws: {min(random_counts)} to {max(random_counts)} of 96")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Two directions were made from the same activations and the same labels, and neither was trained on a swap. Why is one of them so
much better?

<details><summary>Answer</summary>

The **probe** direction gets 9 of 96, no better than doing nothing (10). Doing nothing isn't at zero here, because GPT-2 gets some of the
final prompts wrong by itself, and then it says the name we want by accident. The **mean** direction gets 54. DAS gets 71, 73 and 72.

Both directions come from the 72 training activations and their roles. But they answer different questions. The mean direction is the actual
difference between the two groups: go along it, and you go from a typical role-0 activation to a typical role-1 activation. The probe
looks for the direction that *separates* the groups with small weights. For that it can use small, tidy differences that hardly matter to
the later blocks, and ignore big ones that are noisy.

The 32 random draws get 9 to 11. So "copy any eight directions" does nothing. (Random directions are an easy opponent, though. A harder one comes below.)

The shuffled roles are more interesting: 33, 42 and 37 of 96, well above doing nothing. The roles it was given
are right only half of the time, so it can't have learned to copy the source's role from them. But it was always told *one of the base's two
names*. So it can learn which directions decide between these two, and make GPT-2 unsure. Then the other name sometimes wins. That's our
explanation, we haven't tested it. Remember that a higher number doesn't have to mean that the source's role was copied.

</details>

## Eight numbers against all 768

DAS copies 8 directions out of 768. The simplest alternative is to copy the whole vector, as you did in Part 4.

**Make a prediction first:** how many of the 96 pairs does the whole vector get? On the development prompts it had 26 of 48.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    full = evaluate_native_pairs(final_cache, final_interventions, SELECTED_LAYER, SELECTED_POSITION, whole_donor=True)
    final_logits["Whole donor"] = full
    final_metrics["Whole donor"] = native_metrics(full, final_interventions, final_rows, name_ids, final_cache.logits)
    cf_indices = t.tensor([p["counterfactual"] for p in final_interventions])
    final_logits["Explicit counterfactual"] = final_cache.logits[cf_indices].cpu()
    final_metrics["Explicit counterfactual"] = native_metrics(
        final_cache.logits[cf_indices], final_interventions, final_rows, name_ids, final_cache.logits
    )
    for label, name in [("Copy the whole vector", "Whole donor"), ("GPT-2 on the rewritten prompt", "Explicit counterfactual")]:
        k, n = final_count(name)
        print(f"{label:>29}: {k} of {n}")

    groups = [
        ("No swap", ["No intervention"], "#8a9eb2"),
        ("Probe direction", ["Role probe"], "#487d9b"),
        ("Mean direction\n(as in 9.1)", ["Mean direction"], "#487d9b"),
        ("8 random\ndirections (32×)", [f"Random/seed{s}" for s in utils.RANDOM_SEEDS], "#8a9eb2"),
        ("DAS, shuffled\nroles (3 seeds)", [f"Shuffled/seed{s}" for s in utils.FINAL_SEEDS], "#8a9eb2"),
        ("DAS, 8 directions\n(3 seeds)", [f"DAS/seed{s}" for s in utils.FINAL_SEEDS], "#bf4c28"),
        ("Whole vector\n(768 numbers)", ["Whole donor"], "#487d9b"),
    ]
    fig, ax = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
    hits, total = final_count("Explicit counterfactual")
    ax.axhline(hits / total, color="#182c3a", linestyle="--", linewidth=1.2,
               label=f"GPT-2 on the rewritten prompt ({hits}/{total})")
    ax.grid(False, axis="x")
    ax.legend(loc="upper left", fontsize=9, frameon=True, framealpha=1)
    for x, (label, names, color) in enumerate(groups):
        values = np.array([final_metrics[name]["cross_changed"]["iia"] for name in names])
        if len(values) > 3:
            ax.fill_between([x - 0.3, x + 0.3], values.min(), values.max(), color=color, alpha=0.3, linewidth=0)
        jitter = np.linspace(-0.12, 0.12, len(values)) if len(values) > 1 else np.zeros(1)
        ax.scatter(x + jitter, values, color=color, s=36 if len(values) <= 3 else 12, zorder=3)
        counts = [round(v * 96) for v in values]
        text = f"{min(counts)}-{max(counts)}" if len(values) > 3 else ", ".join(map(str, counts))
        ax.text(x, values.max() + 0.07, text, ha="center", fontsize=9, backgroundcolor="white")
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=9)
    ax.set(
        ylim=(-0.03, 1.05),
        ylabel="Swap rate (96 final pairs)",
        title="How often does GPT-2 say the name we want? New sentences, new name pairs",
    )
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_native_final_controls.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
What do you see if you compare the last two columns?

<details><summary>Answer</summary>

The whole vector gets **72 of 96**. The three DAS runs get 71, 73 and 72. Eight learned directions do as much as all 768 numbers, on
sentences and name pairs that they weren't trained on. So the lead that DAS had on the development prompts (38 against 26) is gone. It was there only
for the name pairs from training.

Did we need training at all? The random directions were an easy opponent. In a separate check we took a harder one: the first eight PCA directions
of the 72 training activations, without roles and without training. They get **66 of 96**. So most of the success comes from copying the
directions in which these activations differ most. Training adds a few pairs.

The dashed line is a different kind of comparison. For each pair we wrote out the prompt we have in mind ("When Mary and John …, *Mary* gave a book
to") and let GPT-2 answer it without any swap. It gets 76 of 96. So GPT-2 isn't perfect at this task itself. The line isn't an upper
limit: a swap that pushes harder can beat it.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Can a cheat win?

Before you trust a number, try to get it by cheating.

We counted the 96 pairs in which the source has the *other* role. **Think of an edit that never looks at the source and still scores
96 of 96.** What would it do?

<details><summary>Answer</summary>

It makes GPT-2 name the person who already comes twice in the *base* prompt. In "When Mary and John …, John gave a book to",
it says John. In all 96 pairs we want exactly this name, because the role is always the other one.

That edit doesn't swap a role. It turns every prompt around, whatever the source says.

</details>

What gives the cheat away is a source with the **same** role as the base. There the answer should stay, and the cheat turns it around
all the same.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 11 — write the score that catches it

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Every base prompt has two sources with other names: one with role 0 and one with role 1. In our lists they come right after each other,
so rows 0 and 1 belong to the first base prompt, rows 2 and 3 to the second, and so on.

Write `right_both_ways(logits, targets)`. Return the number of base prompts for which GPT-2 says the name we want with **both** sources.

<details><summary>Hint</summary>

First find out for each row whether the largest logit is the wanted name. Then reshape to `[base prompts, 2]`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def right_both_ways(logits: t.Tensor, targets: t.Tensor) -> int:
#     "Number of base prompts that get the wanted name from both of their sources."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def right_both_ways(logits: t.Tensor, targets: t.Tensor) -> int:
    """Number of base prompts that get the wanted name from both of their sources."""
    right = logits.argmax(-1) == targets
    return int(right.reshape(-1, 2).all(1).sum())
# END SOLUTION


# HIDE
if MAIN:
    tests.test_right_both_ways(right_both_ways)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the whole vector scored 72 of 96 on the pairs with the other role. On how many of the 96 base prompts is it right
both ways? And what does the cheat get?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    cross = t.tensor([p["cross_name"] for p in final_interventions])
    changed_cross = cross & t.tensor([p["changed_role"] for p in final_interventions])
    final_targets = t.tensor([name_ids[p["target"]] for p in final_interventions])
    already_twice = []  # the cheat: always say the name that comes twice in the base prompt
    for p in final_interventions:
        row = final_rows[p["base"]]
        already_twice.append(name_ids[(row["a"], row["b"])[row["role"]]])
    final_logits["Cheat"] = t.nn.functional.one_hot(t.tensor(already_twice), gpt2.config.vocab_size).float()

    methods = [("No swap", "No intervention"), ("Probe direction", "Role probe"), ("8 random directions", "Random/seed700")]
    methods += [(f"DAS, shuffled roles, seed {s}", f"Shuffled/seed{s}") for s in utils.FINAL_SEEDS]
    methods += [("Mean direction", "Mean direction"), ("Whole vector", "Whole donor")]
    methods += [(f"DAS, 8 directions, seed {s}", f"DAS/seed{s}") for s in utils.FINAL_SEEDS]
    methods += [("GPT-2, prompts written out", "Explicit counterfactual"), ("The cheat", "Cheat")]
    swapped, both = [], []
    print(f"{'':>28}  other role   both ways   (of 96)")
    for label, name in methods:
        swapped.append(round(96 * interchange_accuracy(final_logits[name], final_targets, changed_cross)))
        both.append(right_both_ways(final_logits[name][cross], final_targets[cross]))
        print(f"{label:>28}  {swapped[-1]:>6}      {both[-1]:>6}")

    das_right = (final_logits["DAS/seed0"].argmax(-1) == final_targets)[changed_cross]
    whole_right = (final_logits["Whole donor"].argmax(-1) == final_targets)[changed_cross]
    print(f"\nOn the 96 pairs with the other role, DAS (seed 0) and the whole vector are both right on {int((das_right & whole_right).sum())}, "
          f"only DAS on {int((das_right & ~whole_right).sum())}, only the whole vector on {int((~das_right & whole_right).sum())}.")

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    rows = np.arange(len(methods))
    ax.barh(rows - 0.2, swapped, height=0.38, color="#c9d3dc", label="Right when the source has the other role")
    ax.barh(rows + 0.2, both, height=0.38, color="#bf4c28", label="Right with both sources")
    for y, (first, second) in enumerate(zip(swapped, both)):
        ax.text(first + 1, y - 0.2, str(first), va="center", fontsize=8)
        ax.text(second + 1, y + 0.2, str(second), va="center", fontsize=8)
    ax.set_yticks(rows, [label for label, _ in methods])
    ax.invert_yaxis()
    ax.grid(False, axis="y")
    ax.set(xlim=(0, 108), xlabel="Base prompts (of 96)", title="Two ways to count the same swaps")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2, frameon=False)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_right_both_ways.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Read the grey bars first, then the red ones. Which methods lose the most? Is DAS still as good as the whole vector?

<details><summary>Answer</summary>

The **cheat** wins the grey race with 96 and gets 0 in the red one. We wrote its answers down by hand, so both numbers were fixed before we
started. They only show how the two scores work. Can a real edit do the same? Yes. In a separate check we trained one constant vector for 240
steps. It's added at the last token before block 9, it's the same for every prompt, and it should make GPT-2 say the name that comes twice in the
base. It never saw a source. It gets 96 of 96 by the old count, and 0 of 96 both ways. "No swap" also gets 0: it never changes its answer, so it can't
be right for both roles.

The whole vector is right both ways on 54 base prompts, and DAS on 52, 54 and 52. So they're still level. GPT-2 itself manages 56 when we write both
prompts out for it. So a swap of eight directions is nearly as good as a real prompt.

Both are closer to the limit than "of 96" sounds. To be right both ways, GPT-2 must be able to say *both* names. On the 32 restaurant prompts it
hardly ever says the first one (you'll see why below). So about 64 is as high as you can expect.

And the eight PCA directions from the separate check above? They're right both ways on 47. DAS is better, but not by much.

The shuffled roles drop to 14, 24 and 18. About half of their grey points are gone: there GPT-2 didn't get both sources right. But they keep the other
half, although their training never knew the source's role. The directions that decide between the two names seem to be close to the ones that
carry the role. So this control is a hard one, and DAS is still far ahead of it.

The last line of the printout asks another question that the totals can't answer: do DAS and the whole vector work on the *same* pairs? On 67
of them both do. On 4 only DAS works, and on 5 only the whole vector. So they mostly agree, but not always.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Where does it work, and where not?

One number for 96 pairs can hide a lot. We split the same results by sentence, and by whether both names of the base prompt were in the
training prompts. We don't train or choose anything here.

**Make a prediction first:** will the swap work less well on prompts with a new name in them?

(The bars on the DAS dots go from the worst to the best of the three seeds. The pairs share names and sentences, so don't read them as 96
independent tries.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    changed_cross = t.tensor(
        [pair["cross_name"] and pair["changed_role"] for pair in final_interventions]
    )
    final_targets = t.tensor([name_ids[pair["target"]] for pair in final_interventions])
    base_template = t.tensor([final_rows[pair["base"]]["template"] for pair in final_interventions])
    base_seen = t.tensor(
        [final_rows[pair["base"]]["names_seen_in_training"] for pair in final_interventions]
    )
    subgroups = [
        ("Museum", changed_cross & (base_template == 0)),
        ("Restaurant", changed_cross & (base_template == 1)),
        ("Beach", changed_cross & (base_template == 2)),
        ("Both names known", changed_cross & base_seen),
        ("A new name in it", changed_cross & ~base_seen),
    ]
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    for offset, method, color in [
        (-0.2, "No intervention", "#8a9eb2"),
        (0, "Whole donor", "#487d9b"),
        (0.2, "DAS", "#bf4c28"),
    ]:
        names = [f"DAS/seed{seed}" for seed in (0, 1, 2)] if method == "DAS" else [method]
        values = np.array(
            [
                [interchange_accuracy(final_logits[name], final_targets, mask) for _, mask in subgroups]
                for name in names
            ]
        )
        average = values.mean(0)
        print(f"{method:>16}: " + ", ".join(
            f"{label} {lo:.0%}-{hi:.0%}" if lo != hi else f"{label} {lo:.0%}"
            for (label, _), lo, hi in zip(subgroups, values.min(0), values.max(0))))
        errors = np.stack([average - values.min(0), values.max(0) - average])
        ax.errorbar(
            np.arange(len(subgroups)) + offset,
            average,
            yerr=errors,
            fmt="o",
            capsize=4,
            color=color,
            label=method,
        )
    ax.set_xticks(
        range(len(subgroups)), [label + chr(10) + f"n={int(mask.sum())}" for label, mask in subgroups]
    )
    ax.set(
        ylim=(-0.04, 1.05),
        ylabel="Swap rate",
        title="The same swaps, split by sentence and by names",
    )
    ax.legend()
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_native_generalization.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Which sentence is the hardest? And can you say from this plot that new names are harder for DAS?

<details><summary>Answer</summary>

The restaurant sentence is the hardest: DAS gets 56–59% and the whole vector 59%. It's also the one where GPT-2 often says the name we want
without any swap (31%), because it gets the original prompt wrong.

There's a reason. This sentence *starts* with a name: "Mary and Sarah met at the restaurant." At the very start, GPT-2 sees the token `Mary`
without a space. The answer would be ` Mary` with a space, and that's a different token. When the first name is the right answer, GPT-2 gets it on 0 of
16 prompts. When it's the second one, on 16 of 16. So part of what we count as a failed swap is GPT-2's own trouble with this sentence.

With known names, DAS gets 79–81%. With a new name it gets 69–71%. That looks like a small loss on new names. But we can't be sure that the new
names are the reason. Those prompts differ in other ways too: they're about other people, and their *sources* more often contain a new name
as well. The whole vector, which was never trained on anything, drops from 77% to 73%. To find out, you'd have to change only the name.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself: play with one pair

Pick a base and a source by their row number and rerun the cell. Before you do, say which name we want, from the base's names and the
source's role.

Try a source with the same role, then one with the other role. Then look for a pair where DAS and the whole vector disagree.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    PLAY_BASE_INDEX, PLAY_SOURCE_INDEX = 1, 4
    play_base, play_source = dev_rows[PLAY_BASE_INDEX], dev_rows[PLAY_SOURCE_INDEX]
    play_pair = dict(base=PLAY_BASE_INDEX, source=PLAY_SOURCE_INDEX)
    play_target = (play_base["a"], play_base["b"])[1 - play_source["role"]]
    play_distributions = {}
    for method, basis, whole in [
        ("DAS / seed 0", final_bases["DAS/seed0"], False),
        ("Whole vector", None, True),
        ("8 random directions", final_bases["Random/seed700"], False),
        ("No swap", final_bases["No intervention"], False),
    ]:
        play_distributions[method] = evaluate_native_pairs(
            dev_cache, [play_pair], SELECTED_LAYER, SELECTED_POSITION, basis, whole
        )[0].softmax(-1)
    play_names = list(
        dict.fromkeys([play_base["a"], play_base["b"], play_source["a"], play_source["b"]])
    )
    fig, ax = plt.subplots(figsize=(9, 3.7), constrained_layout=True)
    for method_index, (method, probabilities) in enumerate(play_distributions.items()):
        ax.bar(
            np.arange(len(play_names)) + (method_index - 1.5) * 0.18,
            [float(probabilities[name_ids[name]]) for name in play_names],
            width=0.18,
            label=method,
        )
    ax.set_xticks(range(len(play_names)), play_names)
    ax.set(
        ylabel="Probability of the next word", title=f"The name we want: {play_target}"
    )
    ax.legend(fontsize=8)
    plt.show()
    print("Base:", play_base["prompt"])
    print("Source:", play_source["prompt"])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_native_pair_play.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
With the pair we've put in, we want John. DAS lifts the name John from 3% to 30%, and the whole vector lifts it to 15%. But Mary stays ahead with a bit more
than 40%. So both swaps push in the right direction, and this pair still counts as a failure for both.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 6️⃣

- Eight learned directions at the last token before block 9 are enough to swap which name repeats. On 96 pairs with new sentences and new name
  pairs, they work on 71, 73 and 72, and copying all 768 numbers works on 72.
- The direction of the probe, which *reads* the role, works on 9, like doing nothing. The mean direction works on 54. Eight PCA directions,
  without any training, work on 66. So DAS is the best of our swaps with few directions, but not by far.
- A score that only looks at pairs where the answer should change can be won by a cheat. Ask that the same base prompt comes out right with *both*
  sources. DAS and the whole vector pass that test equally well.
- We've shown that these directions *can* carry the role. We haven't shown that they're the only ones, or that nothing else changes
  when you copy them.

**Which claim rests on which experiment?** Match them before you go on:

| Claim | Experiment |
|---|---|
| The role reaches the last token before the name does. | copy the whole vector at 12 depths |
| John comes from the role and not from confusion. | a source with the same role |
| A direction that reads the role needn't swap it. | swap along the probe |
| Eight directions can do about as much as the whole vector. | DAS and the whole vector on the final prompts, right both ways |
| DAS uses the source, and doesn't only turn the prompt around. | right both ways, next to the cheat |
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
You've swapped directions in a tiny model and in GPT-2, and compared DAS with a probe, the mean direction, random directions, shuffled roles
and the whole vector. Now predict five results we haven't shown you. Q1 is about the tiny model. Q2 to Q4 each train one more swap and
score it on the same 96 final pairs as in Part 6. Q5 looks at results you already have, from another side.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests
understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong
answer here isn't a failure. It's the most useful thing that can happen in this lesson, because it shows you which
part of your picture is off.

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

**Scoring.** An interval question gives full points for the right interval and nothing for any other. A
one-word question gives full points or nothing. A ranking gives one point per pair of runs you put in the right
order, where `=` means "within 0.03 of each other". There are 16 points. Your score stays on your machine.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

## Q1. A copy that overlaps the used direction &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 1 + 2 points

**From the lesson.** The tiny model writes $R$ along two directions at a right angle: the used one and an unused copy. Swapping along the copy
did nothing.

**This question changes** where the copy is written. We turn its direction by 60° towards the used one, in the base and in the source. The model still
reads its answer from the same two directions as before.

```diff
- heldout = organism_pairs(organism, repeats=64, seed=202)
+ copy_direction = math.cos(math.radians(60)) * rotation[:, 2] + math.sin(math.radians(60)) * rotation[:, 0]
+ held = utils.organism_pairs(organism, repeats=64, seed=202, copy_direction=copy_direction)
```

**Q1a.** Which swaps now give the wanted answer on at least 95% of the pairs where $R$ changes? Answer `used` (only the used direction), `copy`
(only the new copy direction), `both` or `neither`.

**Q1b.** Look at the number that the model reads $R$ from. We swap along the **copy** direction. How far does that number get, on a scale where 1 is the
source's value and 0 is exactly in the middle between the base and the source?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0 (still on the base's side) | 0 to 0.3 | 0.3 to 0.6 | 0.6 to 0.9 | 0.9 or more |

## Q2. One direction instead of eight &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Before block 9, DAS with 8 directions worked on 71, 73 and 72 of the 96 final pairs. On the 48 development pairs, one direction
worked on 28 and eight on 38. The mean direction, which is also a single direction, worked on 54 of 96.

**This question changes** the number of directions from 8 to 1.

```diff
- train_native_alignment(SELECTED_LAYER, SELECTED_POSITION, SELECTED_RANK, 0, 240)   # 8 directions
+ train_native_alignment(SELECTED_LAYER, SELECTED_POSITION, 1, 0, 240)
```

**What is its swap rate on the final pairs?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.12 | 0.12 to 0.27 | 0.27 to 0.42 | 0.42 to 0.54 | 0.54 or more |

## Q3. One block later &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** We only compared blocks 3, 6 and 9, and chose block 9. There DAS gets 38 of 48 development pairs and 71 of 96 final pairs with
seed 0.

**This question changes** the depth. You train the same recipe (last token, 8 directions, 240 steps, seed 0) before block **10**. On the development pairs
it works on **47 of 48**. Block 9 had 38.

```diff
- train_native_alignment(9, "end", 8, 0, 240)
+ train_native_alignment(10, "end", 8, 0, 240)
```

**What is its swap rate on the final pairs?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.30 | 0.30 to 0.55 | 0.55 to 0.70 | 0.70 to 0.85 | 0.85 or more |

## Q4. A single training sentence &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** We trained on three sentences with 24 prompts each. DAS with 8 directions before block 9 then worked on about 75% of the final
pairs, which come from three *other* sentences.

**This question changes** the training set. We keep only the first sentence ("When … went to the store, … gave a book to"), with all its names and
both roles. That's 96 training pairs instead of 288. Everything else stays: block 9, 8 directions, 240 steps, seed 0.

```diff
- train_native_alignment(9, "end", 8, 0, 240)
+ first_template = t.tensor([i for i, pair in enumerate(train_interventions) if pair["base"] < 24])
+ fit_on(9, 8, 0, first_template)    # the same training loop, on these pairs only
```

**What is its swap rate on the final pairs?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.35 | 0.35 to 0.65 | 0.65 to 0.80 | 0.80 to 0.95 | 0.95 or more |

## Q5. Where GPT-2 itself is wrong &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** On all 96 final pairs, DAS worked on 71, 73 and 72, the whole vector on 72, and GPT-2 answered the prompt we wrote out correctly
on 76.

**This question changes** which pairs we count. For 40 of the 96, GPT-2 gets the base prompt wrong, or the prompt we wrote out, or both. We count only
those. 32 of the 40 use the restaurant sentence. Nothing is trained again.

```diff
- final_metrics[name]["cross_changed"]["iia"]
+ final_metrics[name]["native_wrong_cross_changed"]["iia"]
```

Rank **D** (DAS, the average of three seeds), **W** (the whole vector) and **E** (GPT-2 on the prompt written out) on these 40 pairs, the lowest
first. Write `<` between them, and `=` for scores within 0.03 of each other.

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run
it, and the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1a": "",  # "used", "copy", "both" or "neither"
    "Q1b": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",  # lowest to highest, using < or =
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
**The key is in the next cell.** Run the cell above once every answer is in, then run the next one: it holds the key and prints your score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz(
    {
        "Q1a": Word("both", points=1, choices=("used", "copy", "both", "neither")),
        "Q1b": Interval("d", points=2),
        "Q2": Interval("e", points=3),
        "Q3": Interval("b", points=3),
        "Q4": Interval("c", points=4),
        "Q5": Ranking("E < D = W"),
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
<summary>Reveal Q1</summary>

**Answers.** Q1a **both**, Q1b **d**. Both swaps give the wanted answer on 100% of the pairs. The number that the model reads gets to **0.73** of the
source's value.

**A good mental model.** Since the copy now leans towards the used direction, it adds to the number that the model reads. Call that share
$a=\sin 60^\circ\approx 0.87$. In a base with $R=1$ the model reads $1+a$: one from the used direction, and $a$ from the copy.

A swap along the copy direction sees the difference in both, and moves the number by $2(1+a)\,a$. It started at $1+a$, so it ends at $(1+a)(1-2a)$. The
source's own value is $-(1+a)$, so we've come $2a-1\approx 0.73$ of the way from the middle to the source. That's past the middle, so the answer flips.

If you said **used**, you treated the copy as unused. It isn't any more. "Unused" was never a property of the information. It was about the direction it's
written in.
</details>

<details>
<summary>Reveal Q2</summary>

**Answer.** **e**. One direction works on **59 of 96** pairs (0.61). Eight worked on 71 with the same seed.

**A good mental model.** On the development pairs one direction already did more than two thirds of what eight did, and the mean direction gets 54 of 96 without
any training on swaps. A direction that *is* trained on swaps should do at least as well.

If you went lower, you may have expected a big loss on new name pairs. For this place there isn't one. With two other seeds we got 59 and 60.
</details>

<details>
<summary>Reveal Q3</summary>

**Answer.** **b**. Before block 10, DAS works on **44 of 96** final pairs (0.46). On the development pairs it was 47 of 48. With two other seeds we got 48 of
48 and 48 of 48, and then 45 and 44 of 96.

**A good mental model.** Look at your depth picture again. Before block 10, the source's *name* has started to arrive at the last token. A swap that copies something from this
vector copies something about James. To get John out of it, DAS has to learn that James in the source means John in the base. In our training
prompts that works, because the same people always come in the same pairs: Mary and John, Tom and James. The development prompts use
these pairs too, so they can't tell a swapped role from a list of names learned by heart. The final prompts have new pairs.

Before block 9 the vector holds the role and not yet the name, and what DAS learns there still works for new pairs.

But the final sentences are new as well. Is it really the pairs? A separate check changed one thing at a time (seed 0):

| | Block 9 | Block 10 |
|---|---:|---:|
| New sentences, name pairs from training | 61 of 72 | 67 of 72 |
| Sentences from training, new name pairs | 69 of 96 | 37 of 96 |

So it's the pairs and not the sentences. What exactly DAS learns by heart at block 10 stays open. The list of names is our guess.

If you chose d or e, you trusted the development score. It's the most useful mistake in this quiz: check what your development set has in common with your
training set.
</details>

<details>
<summary>Reveal Q4</summary>

**Answer.** **c**. Training on one sentence gives **71 of 96** (0.74), the same count as training on all three with this seed.

**A good mental model.** One sentence already contains everything the *role* needs: both roles, both orders of the names, and sources with other
names. The role is the same kind of thing in every sentence, so more sentences add little. Also, both runs take 240 steps. With a third
of the pairs, DAS sees each pair three times as often.

If you chose a or b, you may have thought of the big differences between sentences in Part 6. Those were there with three training sentences too. We tried
only one sentence here. Another one might do worse.
</details>

<details>
<summary>Reveal Q5</summary>

**Answer.** E &lt; D = W.

On these 40 pairs, GPT-2 answers the prompt written out on 20 (**0.50**). DAS works on **0.58** of them, averaged over three seeds, and the whole vector on
24 (**0.60**). The last two are within 0.03.

**A good mental model.** You can compute E. GPT-2 was right on 76 prompts written out. In the 56 pairs we threw away it was right on both prompts, so
$76-56=20$ are left. For the other two, remember that a swap doesn't have to imitate GPT-2's answer to the prompt written out. DAS was trained on the name we *want*, and
it can get it where GPT-2 stumbles.

If you put E on top, you may have read the dashed line in Part 6 as an upper limit. And be careful with the ranking itself: we picked these 40 pairs *because*
GPT-2 failed on them, which pulls E down.
</details>

## The key runs

The cell below checks the key and plots the results. It trains three more swaps on GPT-2, compares two swaps on the tiny model, and takes Q5 from the scores you
already have.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES = {
    "Q1b": [0.0, 0.3, 0.6, 0.9],
    "Q2": [0.12, 0.27, 0.42, 0.54],
    "Q3": [0.30, 0.55, 0.70, 0.85],
    "Q4": [0.35, 0.65, 0.80, 0.95],
}
q, extra_seeds = {}, {}

# Q1: the copy's direction turned 60 degrees towards the used direction
copy_direction = math.cos(math.radians(60)) * rotation[:, 2] + math.sin(math.radians(60)) * rotation[:, 0]
held = utils.organism_pairs(organism, repeats=64, seed=202, copy_direction=copy_direction)
q1 = {}
for probe_name, direction in [("used", rotation[:, :1]), ("copy", copy_direction[:, None])]:
    q1[probe_name] = evaluate_alignment(organism, held, direction)["changed_iia"]
q1a = {(True, True): "both", (True, False): "used", (False, True): "copy", (False, False): "neither"}[
    (q1["used"] >= 0.95, q1["copy"] >= 0.95)
]
changed_r = held["base_variables"][:, 0] != held["source_variables"][:, 0]
after_copy_swap = subspace_interchange(held["base"], held["source"], copy_direction[:, None])
# How far did the number that the model reads get? 1 = the source's value, 0 = no preference, below 0 = still the base's side
q["Q1b"] = float(((after_copy_swap @ rotation[:, 0]) / (held["source"] @ rotation[:, 0]))[changed_r].mean())


def final_pairs_iia(layer, basis, subgroup="cross_changed"):
    logits = evaluate_native_pairs(final_cache, final_interventions, layer, "end", basis)
    return native_metrics(logits, final_interventions, final_rows, name_ids, final_cache.logits)[subgroup]["iia"]


def fit_on(layer, rank, seed, keep=None):
    """The final recipe's training, at any block input, on any subset of the training interventions."""
    keep = t.arange(len(train_targets)) if keep is None else keep
    base_rows, source_rows = train_base_indices[keep], train_source_indices[keep]
    activation = train_cache.activations(layer, "end")

    def tail(pair_indices, replacement):
        return continue_native(gpt2, train_cache, layer, base_rows[pair_indices], replacement, "end")

    return fit_minibatch_alignment(activation[base_rows], activation[source_rows], train_targets[keep].to(device), tail,
                                   rank=rank, seed=seed, steps=240, batch_size=16, learning_rate=0.01)


first_template = t.tensor([i for i, pair in enumerate(train_interventions) if pair["base"] < 24])
for name, layer, rank, keep in [("Q2", 9, 1, None), ("Q3", 10, 8, None), ("Q4", 9, 8, first_template)]:
    q[name] = final_pairs_iia(layer, fit_on(layer, rank, 0, keep)["basis"])

q5 = {
    "D": float(np.mean([final_metrics[f"DAS/seed{s}"]["native_wrong_cross_changed"]["iia"] for s in utils.FINAL_SEEDS])),
    "W": final_metrics["Whole donor"]["native_wrong_cross_changed"]["iia"],
    "E": final_metrics["Explicit counterfactual"]["native_wrong_cross_changed"]["iia"],
}

print(f"Q1a: used-feature swap {q1['used']:.0%}, copy swap {q1['copy']:.0%} -> {q1a}")
assert q1a == quiz.questions["Q1a"].key, "Q1a"
for name, value in q.items():
    print(f"{name}: {value:.4f} -> {letter(value, EDGES[name])}")
    assert letter(value, EDGES[name]) == quiz.questions[name].key, name
q5_order = Ranking.from_values(q5, eps=0.03)
print("Q5:", {k: round(float(v), 3) for k, v in q5.items()}, "->", q5_order.key_text)
assert q5_order.grade(quiz.questions["Q5"].key_text)[0] == q5_order.out_of, "Q5"

das_mean = np.mean([final_metrics[f"DAS/seed{s}"]["cross_changed"]["iia"] for s in utils.FINAL_SEEDS])
REFERENCE = {  # what the lesson ran, for comparison (grey diamonds)
    "Q1b": [("used direction", 1.0)],
    "Q2": [("8 directions", das_mean)],
    "Q3": [("block 9", das_mean)],
    "Q4": [("72 prompts", das_mean)],
}
fig, axes = plt.subplots(1, 5, figsize=(17, 3.0), constrained_layout=True)
for ax, (name, value) in zip(axes, q.items()):
    edges = EDGES[name]
    bounds = [0, *edges, 1]
    for edge in edges:
        ax.axvline(edge, ymin=0.32, color="#adb5bd", lw=0.8)
    for i in range(5):
        ax.text((bounds[i] + bounds[i + 1]) / 2, 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
    for label, ref in REFERENCE.get(name, []):
        ax.plot([ref], [0.35], "D", color="#6c757d", ms=7)
        ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="right" if ref == 1 else "center", fontsize=8,
                    color="#6c757d")
    ax.plot([value], [0.6], "o", color="#c1121f", ms=9, markeredgecolor="white")
    ax.set(title=f"{name}: {value:.2f} ({letter(value, edges)})", xlim=(-0.05, 1.05), ylim=(0, 1), yticks=[], xlabel="Distance covered" if name == "Q1b" else "Swap rate")
ax = axes[4]
for x, (label, value) in enumerate(sorted(q5.items(), key=lambda item: item[1])):
    ax.bar(x, value, color="#bf4c28" if label == "D" else "#487d9b")
    ax.text(x, value + 0.02, f"{value:.2f}", ha="center", fontsize=9)
ax.set_xticks(range(3), [label for label, _ in sorted(q5.items(), key=lambda item: item[1])])
ax.set(ylim=(0, 1), ylabel="Swap rate", title=f"Q5 ({len(q5)} methods, {final_metrics['DAS/seed0']['native_wrong_cross_changed']['n']} pairs)")
print("The written key matches these runs.")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/das_quiz_runs.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I read this figure?</summary>

In the first four panels, the red dot is the result, and the thin lines separate the answers a to e. The grey diamond is something you already knew: a swap along
the used direction in Q1b, and the average of the three DAS seeds from Part 6 in Q2 to Q4. In Q5, compare the heights of the bars. The small gap between D and
W counts as a tie.

</details>

## What this quiz tested

- **Geometry.** Whether a copy is "unused" depends on the direction it's written in (Q1).
- **How many directions.** One trained direction already does most of the work (Q2).
- **Where you copy.** One block later, the vector holds the name, and a swap can look perfect until the name pairs change (Q3).
- **What the training data must contain.** Both roles and other people's names mattered. More sentences didn't (Q4).
- **What you count.** If you pick the pairs by the model's mistakes, the ranking can change (Q5).

## Try it yourself: does every seed agree?

You can take Q5 apart without training anything. Is each DAS seed on its own within 0.03 of the whole vector?

```python
subset = "native_wrong_cross_changed"
for method in ["Explicit counterfactual", "Whole donor", "DAS/seed0", "DAS/seed1", "DAS/seed2"]:
    print(method, final_count(method, subset))
```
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
## Boundless DAS: let the optimizer choose the dimension

In 5️⃣ we picked the number of directions by hand from a short list (1, 2, 4, 8), using the development prompts. **Boundless DAS**
([Wu, Geiger, Icard, Potts & Goodman, 2023](https://arxiv.org/abs/2305.08809)) learns the dimension too. It
learns a full $d \times d$ rotation $R$ and a soft boundary $b$: coordinate $i$ of the rotated space is swapped
with weight

$$m_i = \sigma\!\left(\frac{b - i - \tfrac12}{T}\right),$$

so the first $\approx b$ rotated coordinates are swapped and the rest are kept. The temperature $T$ starts large
(every coordinate partly swapped, so gradients reach $b$) and is annealed towards zero, where the mask becomes a
hard choice of $\lfloor b \rceil$ dimensions. A penalty on $b$ stops the optimizer from simply swapping
everything. As the whole vector showed, that works too.

The intervention is the same rotate / swap / unrotate as before, with a soft mask:

$$h'_b = h_b + \big(((h_s - h_b) R) \odot m\big) R^\top.$$

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `boundary_mask` and `fit_boundless_alignment`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 30-40 minutes on this exercise.
> ```

Implement the mask, then the training loop. Use
`t.nn.utils.parametrizations.orthogonal(t.nn.Linear(width, width, bias=False))` for the rotation: its `.weight`
is always an orthogonal matrix, whatever step the optimizer takes (the same idea as QR in Exercise 5, for a full
square matrix). Use the same minibatch schedule as `fit_minibatch_alignment`, anneal the temperature geometrically
from `temperature_start` to `temperature_end` over the run, and minimise
`intervention_loss + size_penalty * boundary / width`. Return the final rotation, the final boundary and the
history of boundary values, as a dict with the keys `rotation`, `boundary` (a float), `temperature` (the last one) and `history` (one
dict per step, with the current `boundary` in it).

<details><summary>Hint - the two learning rates</summary>

The rotation's parameters and the boundary live on very different scales: a step of 0.001 is meaningful for a
rotation, but a boundary measured in dimensions needs steps closer to 0.5. Give Adam two parameter groups, one per
learning rate.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def boundary_mask(boundary: t.Tensor, width: int, temperature: float) -> t.Tensor:
#     "Soft weight sigmoid((boundary - i - 0.5) / temperature) for each rotated coordinate i."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def boundary_mask(boundary: t.Tensor, width: int, temperature: float) -> t.Tensor:
    """Soft weight sigmoid((boundary - i - 0.5) / temperature) for each rotated coordinate i."""
    positions = t.arange(width, dtype=boundary.dtype, device=boundary.device)
    return t.sigmoid((boundary - positions - 0.5) / temperature)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_boundary_mask(boundary_mask)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Your mask says how much of each coordinate to swap. Now write the training loop that moves its edge.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_boundless_alignment(
#     base: t.Tensor,
#     source: t.Tensor,
#     targets: t.Tensor,
#     continue_model: Callable[[t.Tensor, t.Tensor], t.Tensor],
#     *,
#     steps: int = 240,
#     batch_size: int = 16,
#     rotation_learning_rate: float = 1e-3,
#     boundary_learning_rate: float = 0.5,
#     boundary_init: float = 64.0,
#     temperature_start: float = 50.0,
#     temperature_end: float = 0.1,
#     size_penalty: float = 10.0,
#     seed: int = 0,
# ) -> dict:
#     "Learn a full rotation and a soft boundary on how many rotated coordinates to swap."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_boundless_alignment(
    base: t.Tensor,
    source: t.Tensor,
    targets: t.Tensor,
    continue_model: Callable[[t.Tensor, t.Tensor], t.Tensor],
    *,
    steps: int = 240,
    batch_size: int = 16,
    rotation_learning_rate: float = 1e-3,
    boundary_learning_rate: float = 0.5,
    boundary_init: float = 64.0,
    temperature_start: float = 50.0,
    temperature_end: float = 0.1,
    size_penalty: float = 10.0,
    seed: int = 0,
) -> dict:
    """Learn a full rotation and a soft boundary on how many rotated coordinates to swap."""
    width = base.shape[1]
    base, source = base.detach(), source.detach()
    generator = t.Generator().manual_seed(seed)
    with t.random.fork_rng():
        t.manual_seed(seed)
        rotation = t.nn.utils.parametrizations.orthogonal(t.nn.Linear(width, width, bias=False, dtype=base.dtype))
    rotation = rotation.to(base.device)
    boundary = t.nn.Parameter(t.tensor(float(boundary_init), dtype=base.dtype, device=base.device))
    optimizer = t.optim.Adam(
        [
            {"params": rotation.parameters(), "lr": rotation_learning_rate},
            {"params": [boundary], "lr": boundary_learning_rate},
        ]
    )
    temperatures = t.logspace(math.log10(temperature_start), math.log10(temperature_end), steps).tolist()
    history, order, offset = [], t.empty(0, dtype=t.long), 0
    for step in range(steps):
        if offset >= len(order):
            order = t.randperm(len(base), generator=generator)
            offset = 0
        indices = order[offset : offset + batch_size]
        offset += batch_size
        rotation_matrix = rotation.weight
        mask = boundary_mask(boundary, width, temperatures[step])
        swapped = (((source[indices] - base[indices]) @ rotation_matrix) * mask) @ rotation_matrix.T
        logits = continue_model(indices, base[indices] + swapped)
        loss = intervention_loss(logits, targets[indices]) + size_penalty * boundary / width
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with t.no_grad():
            boundary.clamp_(0.0, float(width))
        history.append(dict(step=step, loss=float(loss.detach()), boundary=float(boundary.detach()),
                            temperature=temperatures[step]))
    return dict(
        rotation=rotation.weight.detach().clone(),
        boundary=float(boundary.detach()),
        temperature=temperatures[-1],
        history=history,
    )
# END SOLUTION

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The cell below trains Boundless DAS at the same place as before, the last token before block 9, and scores it on the 96 final
pairs. We've looked at these pairs many times by now, so take this as exploring, not as a second final test. Before you run it, guess how many
dimensions it will choose.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    activation = train_cache.activations(SELECTED_LAYER, SELECTED_POSITION)

    def boundless_tail(pair_indices, replacement):
        return continue_native(
            gpt2, train_cache, SELECTED_LAYER, train_base_indices[pair_indices], replacement, SELECTED_POSITION
        )

    boundless = fit_boundless_alignment(
        activation[train_base_indices], activation[train_source_indices], train_targets.to(device), boundless_tail, seed=0
    )
    chosen_dimension = int((boundary_mask(t.tensor(boundless["boundary"]), 768, boundless["temperature"]) > 0.5).sum())
    # In float32 the parametrised rotation is only approximately orthogonal: re-orthonormalise the chosen columns
    boundless_basis = orthonormal_columns(boundless["rotation"][:, :chosen_dimension])
    boundless_logits = evaluate_native_pairs(
        final_cache, final_interventions, SELECTED_LAYER, SELECTED_POSITION, boundless_basis
    )
    boundless_metric = native_metrics(boundless_logits, final_interventions, final_rows, name_ids, final_cache.logits)
    k, n = round(boundless_metric["cross_changed"]["iia"] * 96), 96
    print(f"Boundless DAS chose {chosen_dimension} dimensions (boundary {boundless['boundary']:.2f}) and swapped {k} of {n} final pairs")
    fig, ax = plt.subplots(figsize=(7, 3.2), constrained_layout=True)
    ax.plot([h["boundary"] for h in boundless["history"]], color="#bf4c28")
    ax.set(xlabel="Update", ylabel="Learned boundary (dimensions)", yscale="log",
           title="Boundless DAS shrinks the swapped subspace as the temperature falls")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In our run, Boundless DAS chose **10 dimensions** and swapped **71 of 96** final pairs. With 8 directions, DAS had 71 with the same seed. In the plot, the
edge falls from its starting value of 64 while the temperature drops, and then settles. So the optimizer ends up close to the number we chose by hand. That
number depends on `size_penalty`. It answers "how small can the subspace be at this price?" and isn't a property of GPT-2 alone.

Things to try: raise or lower `size_penalty` and plot final IIA against the chosen dimension; start the boundary
at 8 instead of 64; or compare the chosen subspace with the rank-8 DAS subspace (the cosines of the principal
angles between them, from the singular values of $Q_1^\top Q_2$).

[A Mechanistic Understanding of Pronoun Fidelity in LLMs](https://arxiv.org/abs/2606.16407v1) uses Boundless DAS
on OLMo-2-1B and reports three causal subspaces for pronoun use; it is a good next read on what the method finds in
a larger model.

## Do two learned interventions commute?

In Exercise 3 the test checked that swaps in two *orthogonal* subspaces commute: swapping R from one source and S
from another gives the same activation in either order. Learned subspaces are not forced to be orthogonal. Back on
the exact model, learn a rank-one alignment for R (as in 3️⃣) and a separate one for S (targets from
`high_level_interchange(..., (1,))`), then apply both, in both orders, with two different sources.

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `commutation_check`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Swap R then S, and S then R, and compare. Return a dict with four numbers:

- `max_activation_gap`: the largest absolute difference between the two activations;
- `same_answer`: the fraction of examples with the same answer (largest readout) in both orders;
- `r_first_iia`: the fraction where "R first" gives the answer in `targets`;
- `overlap`: the largest absolute value in `basis_r.T @ basis_s`. For two single directions that's |cos| of the angle between them.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def commutation_check(
#     base: t.Tensor,
#     source_r: t.Tensor,
#     source_s: t.Tensor,
#     basis_r: t.Tensor,
#     basis_s: t.Tensor,
#     readout: t.Tensor,
#     targets: t.Tensor,
# ) -> dict:
#     "Compare swapping R then S with swapping S then R."
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def commutation_check(
    base: t.Tensor,
    source_r: t.Tensor,
    source_s: t.Tensor,
    basis_r: t.Tensor,
    basis_s: t.Tensor,
    readout: t.Tensor,
    targets: t.Tensor,
) -> dict:
    """Compare swapping R then S with swapping S then R."""
    r_first = subspace_interchange(subspace_interchange(base, source_r, basis_r), source_s, basis_s)
    s_first = subspace_interchange(subspace_interchange(base, source_s, basis_s), source_r, basis_r)
    r_answers, s_answers = (r_first @ readout).argmax(-1), (s_first @ readout).argmax(-1)
    return dict(
        max_activation_gap=float((r_first - s_first).abs().max()),
        same_answer=float((r_answers == s_answers).double().mean()),
        r_first_iia=float((r_answers == targets).double().mean()),
        overlap=float((basis_r.T @ basis_s).abs().max()),
    )
# END SOLUTION


# HIDE
if MAIN:
    tests.test_commutation_check(commutation_check)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    side_targets = high_level_output(
        high_level_interchange(train["base_variables"], train["source_variables"], (1,))
    )
    side_fit = fit_alignment(
        train["base"], train["source"], side_targets, lambda h: h @ organism["readout"], rank=1, steps=300, seed=0
    )
    second = utils.organism_pairs(organism, repeats=64, seed=303)  # a second set of sources, for S
    shuffle = t.randperm(len(second["source"]), generator=t.Generator().manual_seed(7))
    source_s, source_s_variables = second["source"][shuffle], second["source_variables"][shuffle]
    double_targets = high_level_output(t.stack([heldout["source_variables"][:, 0], source_s_variables[:, 1]], -1))
    for label, basis_r, basis_s in [
        ("Known coordinates", rotation[:, :1], rotation[:, 1:2]),
        ("Learned DAS (seed 0)", bases["DAS/seed0"], side_fit["basis"]),
    ]:
        report = commutation_check(
            heldout["base"], heldout["source"], source_s, basis_r, basis_s, organism["readout"], double_targets
        )
        print(
            f"{label:>22}: |cos| between the subspaces {report['overlap']:.3f}, largest activation gap "
            f"{report['max_activation_gap']:.3f}, same answer in both orders {report['same_answer']:.1%}, "
            f"IIA {report['r_first_iia']:.1%}"
        )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
With the known coordinates, the two subspaces are exactly orthogonal and the two orders give identical activations.
The learned R and S subspaces are nearly, but not exactly, orthogonal (|cos| 0.003 between them), so the two orders
differ slightly (largest activation gap 0.007), but never enough to change an answer: both orders agree on 100% of
the pairs, and both implement the double interchange in 100% of them. On a real model, a large gap or a changed
answer would tell you the two "variables" share directions, and that interventions on one leak into the other.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Can you use the answer that came second?

This last exercise leaves GPT-2 and DAS behind and looks at a small puzzle about beliefs. Nothing in the course depends on it, so skip it
if you like.

Imagine you rank three possible answers after seeing a clue. Two clues both leave A in front, with probability
0.60, a lead of 0.30 and the same entropy. One leaves B second and the other leaves C second. A new observation
is three times as likely under B or C as under A. Think of giving each of those two candidates three copies of
its current votes. They can both gain ground against A, while the balance between them stays the same.

Each row gives two histories in A, B, C order. Given the class, the new observation is independent of the first
clue, so we use the same likelihood weights for both histories. Any common positive scaling gives the same update.

| Pair | First history | Second history | Likelihood weights |
|---|---|---|---|
| Either rival | (0.60, 0.30, 0.10) | (0.60, 0.10, 0.30) | (1, 3, 3) |
| Evidence for B | (0.60, 0.35, 0.05) | (0.60, 0.05, 0.35) | (1, 3, 1) |
| Same ordering | (0.66, 0.24, 0.10) | (0.66, 0.20, 0.14) | (1, 3, 1) |

**Make a prediction first:** Where will B overtake A? Can a reader that keeps only the bit "B was second"
distinguish the two histories in the last row?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `update_belief`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

You can run these cells after Setup on CPU. Take a tuple of exact probabilities and one nonnegative likelihood
weight per class. Your function should work for any number of classes. Multiply each probability by its
corresponding weight and divide by the total mass. A zero weight rules out just that class.
Reject mismatched lengths, a prior that doesn't sum to one, and negative inputs with a `ValueError`.
Raise `ValueError` when the total mass is zero. The observation is impossible under that prior, so the
conditional distribution is undefined. For positive total mass, keep any equal maxima exactly tied.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from fractions import Fraction


def update_belief(prior: tuple[Fraction, ...], likelihood: tuple[int | Fraction, ...]) -> tuple[Fraction, ...]:
    """Return exact probabilities after conditioning on one observation."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if len(prior) != len(likelihood) or sum(prior) != 1:
        raise ValueError("Give one weight per class and a prior that sums to one.")
    if any(value < 0 for value in (*prior, *likelihood)):
        raise ValueError("Probabilities and weights must be nonnegative.")
    mass = tuple(Fraction(p) * weight for p, weight in zip(prior, likelihood))
    total = sum(mass)
    if total == 0:
        raise ValueError("The conditioning event is impossible under the prior.")
    return tuple(value / total for value in mass)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_update_belief(update_belief)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The denominator is the sum of the **products**. A zero in one product just removes that class from contention.
Use `Fraction` arithmetic throughout so the display can distinguish an exact tie from a very small margin.
</details>

Compare four readers. The first gets the full state. The second keeps A and its confidence, splitting the
remaining mass evenly. The third stores "B was second" and uses the corresponding template from the
"Evidence for B" row. The fourth sees all three probabilities from the first output. The answer shown to
the user in each case is A.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    def belief_winners(posterior):
        return "=".join(label for label, p in zip("ABC", posterior) if p == max(posterior))

    def winning_pair(priors, weights):
        return " / ".join(belief_winners(update_belief(p, weights)) for p in priors)

    pairs = [
        ("Either rival", ((60, 30, 10), (60, 10, 30)), (1, 3, 3)),
        ("Evidence for B", ((60, 35, 5), (60, 5, 35)), (1, 3, 1)),
        ("Same ordering", ((66, 24, 10), (66, 20, 14)), (1, 3, 1)),
    ]
    b_second = tuple(Fraction(percent, 100) for percent in (60, 35, 5))
    c_second = (b_second[0], b_second[2], b_second[1])
    print(f"{'Pair':16} {'Full state':11} {'A + confidence':16} {'Rank bit':9} Full output")
    for name, percentages, weights in pairs:
        priors = [tuple(Fraction(p, 100) for p in row) for row in percentages]
        pooled = [(a, (1 - a) / 2, (1 - a) / 2) for a, _, _ in priors]
        rank_only = [b_second if b > c else c_second for _, b, c in priors]
        full_output = priors  # The toy emits its full pre-update probabilities.
        print(
            f"{name:16} {winning_pair(priors, weights):11} {winning_pair(pooled, weights):16} "
            f"{winning_pair(rank_only, weights):9} {winning_pair(full_output, weights)}"
        )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

FILTERS: ~streamlit
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">
END FILTERS
FILTERS: streamlit
```text
END FILTERS
Pair             Full state  A + confidence   Rank bit  Full output
Either rival     B / C       A=B=C / A=B=C    B / C     B / C
Evidence for B   B / A       A=B / A=B        B / A     B / A
Same ordering    B / A       A / A            B / B     B / A
FILTERS: streamlit
```
END FILTERS
FILTERS: ~streamlit
</pre>
END FILTERS
</details>

<details>
<summary>Help - how should I interpret this?</summary>

If you got A twice from the full state in the first row, check the products. The original probabilities
of 0.60 and 0.30 contribute masses of 0.60 and 0.90. Pooling does give three equal
products of 0.60. All three labels maximize that posterior, and any fixed tie-break returns the same
label for both histories. Any reader given only A, its confidence and the common observation must use the
same prediction rule in both histories, so its expected agreement on the equally weighted pair is at most 50%.

The rank bit gets the first two pairs right. In the last pair both histories send the same bit, even though
B's mass crosses the threshold of $0.66/3 = 0.22$. If you predicted B twice there, compare $3 \times 0.24$
with $3 \times 0.20$. Exact equality at the threshold would tie A and B.
</details>

### Swap the alternatives

The first pair comes from prior (0.60, 0.20, 0.20) and two complementary cues with likelihood weights
(2, 3, 1) and (2, 1, 3). A reader can save just the cue and compute the probabilities when asked. Compare it
with a swap of B and C in an explicit state. The state also holds an irrelevant style bit, stored as
either (0.20, 0) or (0, 0.20). Switching style moves the state by the same Euclidean distance as swapping B and C.

**Make a prediction first:** Which edit will reverse the preference between B and C under the shared
observation while keeping the original answer A?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    cue_prior = (Fraction(3, 5), Fraction(1, 5), Fraction(1, 5))
    cue_weights = ((2, 3, 1), (2, 1, 3))
    shared_weights = (1, 3, 3)
    style = Fraction(1, 5)
    base = (update_belief(cue_prior, cue_weights[0]), (style, 0))
    donor = (update_belief(cue_prior, cue_weights[0]), (0, style))
    a, b, c = base[0]
    edits = {
        "Original": base,
        "Same-belief donor": (donor[0], base[1]),
        "Style sham": (base[0], donor[1]),
        "Swap B and C": ((a, c, b), base[1]),
    }
    print(f"{'Edit':19} Before  After  B:C odds after")
    for label, (belief, _style) in edits.items():
        after = update_belief(belief, shared_weights)  # The reader uses only the belief coordinates.
        print(f"{label:19} {belief_winners(belief):7} {belief_winners(after):6} {after[1] / after[2]}")
    def read_from_cue(cue):
        belief = update_belief(cue_prior, cue)
        return belief_winners(update_belief(belief, shared_weights))

    print("Cue reconstruction ", " / ".join(read_from_cue(cue) for cue in cue_weights))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

FILTERS: ~streamlit
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">
END FILTERS
FILTERS: streamlit
```text
END FILTERS
Edit                Before  After  B:C odds after
Original            A       B      3
Same-belief donor   A       B      3
Style sham          A       B      3
Swap B and C        A       C      1/3
Cue reconstruction  B / C
FILTERS: streamlit
```
END FILTERS
FILTERS: ~streamlit
</pre>
END FILTERS
</details>

<details>
<summary>Help - how should I interpret the swap?</summary>

Every first answer stays A. Only the rival swap changes the second answer from B to C and takes B:C odds
from 3 to 1/3. The matched style edit leaves the odds at 3. This establishes what the belief coordinates do
for this reader. The cue reader gets the same B / C even though it only needs to carry the cue to the next
step. The full-output reader also has everything it needs. In a transformer, access to the first clue
through the prefix or KV cache permits the same reconstruction. A successful patch under those conditions
leaves posterior storage, reconstruction and access through other paths open.
</details>

**Try it yourself.** Change the second pair's likelihood weights to (1, 1, 3). Predict which history now
selects C before you run the cell. Think of A as a chair, B as a stool and C as a bench. For an image
model, you could hold its first answer fixed at chair and vary a local clue for stool versus bench. Compare
an activation reader against the full candidate output scores and a reader with the original clue. If you
restrict access to history, check that the model still solves an easy case through the remaining path.

<details>
<summary>Help - which history now selects C?</summary>

The winners become A / C. In the second history, C reaches a mass of $3 \times 0.35 = 1.05$ and overtakes A
at 0.60. In the first history it only reaches 0.15. If you still got B / A, check which class received the extra weight.
</details>

**Recall without the table.**

- Later this week, find the B mass that ties a leader at 0.66 when B gets triple weight.
- In two weeks, give two priors with the same leader, confidence and ordering whose winners differ after one shared observation.
- In eight weeks, pick a patching result. Name two routes to the follow-up answer besides a stored posterior and say which input you would withhold to test each one.

The useful distinction is between information that a reader can use and the form in which the model
carries it between observations. A new observation can expose differences that the initial answer hides.

## What this lesson doesn't show

- **That these are *the* directions of the role.** In the tiny model, three DAS runs, the used direction and the mean direction all scored 100%. In GPT-2 we
  haven't compared the directions of different seeds. A learned swap may even work through a path that GPT-2 doesn't normally use (see Makelov et al.
  below).
- **That it works in real text.** All our prompts are short sentences of one kind, with 16 names. Base and source always share the same sentence and the same order of
  names. The 96 final pairs reuse names and sentences, so they aren't 96 independent tries.
- **That nothing else changes.** We only looked at the next word. The swap may change other things about the prompt that we didn't measure.
- **Anything about training the model.** GPT-2 stayed frozen. Methods that train the network itself with this kind of loss ask a different question.

## Reading

- [Geiger et al., Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations](https://proceedings.mlr.press/v236/geiger24a.html): DAS and distributed interchange interventions. Our thin QR basis implements one orthogonal subspace rather than optimizing a full square rotation.
- [Geiger et al., Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability](https://jmlr.org/papers/v26/23-0058.html): formal alignments, intervention distributions and approximate abstraction. An empirical output score supplies only part of that argument.
- [Wu, Geiger, Icard, Potts & Goodman, Interpretability at Scale: Identifying Causal Mechanisms in Alpaca](https://arxiv.org/abs/2305.08809): Boundless DAS, the Bonus exercise above.
- [Makelov, Lange & Nanda, Is This the Subspace You Are Looking For?](https://arxiv.org/abs/2311.17030): an interpretability illusion for subspace patching; a learned subspace can change behaviour through a pathway the model doesn't normally use.
- [Wang et al., Interpretability in the Wild](https://arxiv.org/abs/2211.00593): the IOI circuit in GPT-2 Small that this lesson's name-role task is built on.
'''
