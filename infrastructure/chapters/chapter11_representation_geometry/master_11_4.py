# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Two ways to erase", "icon": "1-circle-fill", "subtitle": "20%"},
    {"title": "Read it again", "icon": "2-circle-fill", "subtitle": "15%"},
    {"title": "Erase a printed word from CLIP", "icon": "3-circle-fill", "subtitle": "35%"},
    {"title": "Erase a role inside GPT-2", "icon": "4-circle-fill", "subtitle": "20%"},
    {"title": "What can you claim?", "icon": "5-circle-fill", "subtitle": "5%"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": "5%"}
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [11.4] Concept Erasure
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
<img src="media/erasure_clip_examples.png" width="900">

CLIP looks at a photo and picks the caption that fits it best. Here are four photos, first as they are, then with a word printed on
them. Above each picture is CLIP's answer. Once there is a word, CLIP often names the word and forgets the photo.

Suppose you can't change CLIP, but you may edit the vector that it makes of a photo. Can you take the word out? This could end in
three ways:

- the word is gone, and CLIP sees the photo again;
- the word is gone, and a good part of the photo with it;
- CLIP stops naming the word, but the word is still in the vector, and someone else can read it.

The tool for the job is called LEACE. It changes a set of vectors as little as possible, and afterwards no linear reader has a lower loss
on this set than a guess that gives every vector the same answer. That is an exact guarantee, and it says less than it seems to. We first build LEACE on four points in the plane, where you can see every step. Then
we take the word out of CLIP. In the last part we erase something you can't see, "which of the two people acts again?", from the
middle of GPT-2, and watch what the rest of the model makes of it.

**In this section you will:**

- build two linear erasers and check yours against the authors' code;
- fit new readers after an erasure, and work out what the guarantee promises;
- erase a printed word from CLIP's photo vectors, next to a control that you write yourself;
- measure how much of the word a new reader still finds, and what that number depends on;
- erase a role inside GPT-2, and compare the damage with random edits of the same size.

*Photos: COCO 285, 6012, 7991, 10092 (credits at the end of the lesson)*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.3.1] Linear Probes, [1.4.1] Indirect Object Identification, [11.1] PCA, SVD and Geometry Controls.

Optional: [0.7] Foundations Toolkit, Parts 2 and 4 (covariance and whitening, logistic probes). We link to them where those tools first appear.

**Setup:** you don't need a GPU. On a laptop's CPU all cells together take 15 to 25 minutes, plus the downloads. A GPU shortens the CLIP part. The lesson downloads CLIP (about
0.6 GB), GPT-2 (about 0.5 GB), 2,000 photos (330 MB, half of them shared with lesson 12.2) and a small sample of web text.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Two ways to erase

What should "erased" mean, and how do you get there without wrecking everything else? Four points in the plane are enough to find out. Then your eraser meets two real photos.

> ##### Learning Objectives
>
> - Understand why equal class means and zero cross-covariance are the same thing.
> - Implement an eraser that deletes directions, and LEACE, which moves the data as little as possible.
> - Compare LEACE with the authors' code.

### 2️⃣ Read it again

An eraser can stop the reader you had and leave the door open for the next one. So we fit new readers, and we read the guarantee's small print.

> ##### Learning Objectives
>
> - Implement a linear reader that adapts to the edited data.
> - Understand what equal class means promise about a reader's loss, and what they don't promise.

### 3️⃣ Erase a printed word from CLIP

Now the concept is a word on a photo. You'll test whether the eraser needs to know the words, what it does to normal photos, and whether the word is gone.

> ##### Learning Objectives
>
> - Write a full comparison: no edit, LEACE, and a control with wrong labels.
> - Build LEACE a second way, as deletion plus a guess, and measure what the guess is worth.
> - Measure what a new reader finds as the eraser and the reader get more photos.
> - Compare loss with accuracy, on the eraser's own cards and on new ones.

### 4️⃣ Erase a role inside GPT-2

In CLIP nothing came after the edited vector. In GPT-2 we edit in the middle, and the rest of the model has to work with the result.

> ##### Learning Objectives
>
> - Implement a random edit that is exactly as large as the eraser's.
> - Compare a new reader, the model's answers, a side task and ordinary text at two places in the model.

### 5️⃣ What can you claim?

We pair each sentence you may write with the experiment that supports it.

> ##### Learning Objectives
>
> - Identify which claims about an erasure your measurements support.

### 🎯 Held-out Quiz

Five questions about runs you haven't seen: four points with a twist, an eraser with fewer cards, three erasers ranked, an eraser with a coarser label, and erasing at two places at once.

### ☆ Bonus

Erasing at two places in sequence, how we arrived at the CLIP experiment, readings, and what this lesson doesn't show.

## Setup code
'''

# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# FILTERS: ~python
import itertools
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from IPython import get_ipython

if get_ipython() is not None:
    get_ipython().run_line_magic("matplotlib", "inline")
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "chapter11_representation_geometry").exists())
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter11_representation_geometry.exercises.part4_concept_erasure import erasure_methods_tests as tests
assets_dir = Path(os.environ.get("ARENA_ERASURE_OUTPUT_DIRECTORY", "erasure_outputs"))
assets_dir.mkdir(parents=True, exist_ok=True)
t.set_num_threads(4)
plt.style.use("seaborn-v0_8-whitegrid")
# END FILTERS
# FILTERS: python
import itertools
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from IPython import get_ipython
root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter11_representation_geometry.exercises.part4_concept_erasure import erasure_methods_tests as tests
assets_dir = Path(os.environ.get("ARENA_ERASURE_OUTPUT_DIRECTORY", "erasure_outputs"))
if MAIN:
    assets_dir.mkdir(parents=True, exist_ok=True)
# END FILTERS

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Two ways to erase
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Four points

We start with a case that is small enough to draw. Each point has a side value $U$ (either $-2$ or $2$) and a concept $Z$ (either $-1$
or $1$). Its vector is $x=(U,\;U+Z)$. All four combinations occur once. We want to erase $Z$ and keep as much of the rest as possible.

What does "erased" mean? We ask for one thing: **after the edit, both classes have the same mean.** Part 2️⃣ shows what that buys you.

There is a handy way to write it down. Turn the concept into columns, one per class, with a 1 for the class of the row (one-hot). Then
column $j$ of the cross-covariance is

$$\operatorname{Cov}(X,1_{Z=j})=P(Z=j)\left(E[X\mid Z=j]-E[X]\right).$$

So "all class means are equal" and "the cross-covariance is zero" say the same thing. With two classes, one column of $-1$ and $1$
does the job as well.

The next cell gives you three helpers. `centered_statistics` computes the means, the covariance and the cross-covariance.
`psd_whitener` computes a whitening matrix, which you need in Exercise 2. `no_edit` is an eraser that changes nothing. ([0.7]
Foundations Toolkit, Part 2, builds covariance and whitening with a worked example.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def centered_statistics(x: t.Tensor, z: t.Tensor) -> dict:
    """Means of x and z, covariance of x, and cross-covariance of x with z, over all rows."""
    mean_x, mean_z = x.mean(0), z.mean(0)
    xc, zc = x - mean_x, z - mean_z
    return dict(mean_x=mean_x, mean_z=mean_z, covariance=xc.T @ xc / len(x), cross_covariance=xc.T @ zc / len(x))


def psd_whitener(covariance: t.Tensor, rcond: float | None = None) -> dict:
    """The whitening matrix W and its pseudo-inverse. Directions without variance stay zero in both."""
    eigenvalues, vectors = t.linalg.eigh(covariance)
    relative = len(covariance) * t.finfo(covariance.dtype).eps if rcond is None else rcond
    keep = eigenvalues > eigenvalues.max() * relative
    roots, vectors = eigenvalues[keep].sqrt(), vectors[:, keep]
    return dict(whiten=(vectors / roots) @ vectors.T, unwhiten=(vectors * roots) @ vectors.T, rank=int(keep.sum()))


def no_edit(x: t.Tensor) -> dict:
    """An eraser that changes nothing."""
    width = x.shape[1]
    return dict(mean=x.new_zeros(width), left=x.new_zeros(width, 0), right=x.new_zeros(0, width), rank=0)

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

side, concept = t.tensor(list(itertools.product((-2.0, 2.0), (-1.0, 1.0))), dtype=t.float64).T
points = t.stack((side, side + concept), 1)
concept_column = concept[:, None]
labels = (concept > 0).long()
for u, z, row in zip(side, concept, points):
    print(f"U={u:+.0f}, Z={z:+.0f}: x = ({row[0]:+.0f}, {row[1]:+.0f})")
print("Cross-covariance with Z:", centered_statistics(points, concept_column)["cross_covariance"][:, 0].tolist())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Delete the directions in which the means differ

The columns of the cross-covariance point from the overall mean to the class means. The direct way to make all class means equal is to
delete the space that these columns span.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 1 — Delete the concept's directions

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Write two functions.

`fit_orthogonal_eraser(x, z)` finds an orthonormal basis $Q$ of the space that the columns of the cross-covariance span. It returns a
dictionary with these entries:

- `mean`: the mean of `x`;
- `left`: $Q$, with shape `[width, rank]`;
- `right`: $Q^T$, with shape `[rank, width]`;
- `rank`: the number of deleted directions.

`apply_eraser(x, eraser)` edits every row. For one row, written as a column vector, the edit is $x\mapsto x-LR\,(x-\mu)$, where $L$ is
`left`, $R$ is `right` and $\mu$ is `mean`. Use the two thin factors one after the other, so that you never build a
`[width, width]` matrix.

`centered_statistics` gives you the moments. Treat singular values up to `svd_atol` as rounding errors.

<details>
<summary>Hint: how do I get a basis?</summary>

One of the three factors of an SVD lives in the space of `x`. Which one? And which of its columns belong to a singular value that isn't zero?

</details>

<details>
<summary>Hint: my shapes don't fit</summary>

The formula is written for a column vector, and your data are rows. What happens to the order of a product when you transpose it?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_orthogonal_eraser(x: t.Tensor, z: t.Tensor, svd_atol: float = 1e-10) -> dict:
#     """Delete the space that the columns of the cross-covariance span."""
#     raise NotImplementedError()

# def apply_eraser(x: t.Tensor, eraser: dict) -> t.Tensor:
#     """Apply an eraser to rows, using its thin factors."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_orthogonal_eraser(x: t.Tensor, z: t.Tensor, svd_atol: float = 1e-10) -> dict:
    """Delete the space that the columns of the cross-covariance span."""
    stats = centered_statistics(x, z)
    u, singular, _ = t.linalg.svd(stats["cross_covariance"], full_matrices=False)
    basis = u[:, singular > svd_atol]
    return dict(mean=stats["mean_x"], left=basis, right=basis.T, rank=basis.shape[1])


def apply_eraser(x: t.Tensor, eraser: dict) -> t.Tensor:
    """Apply an eraser to rows, using its thin factors."""
    return x - ((x - eraser["mean"]) @ eraser["right"].T) @ eraser["left"].T
# END SOLUTION
# HIDE
# FILTERS: ~python
tests.test_orthogonal_eraser(SimpleNamespace(**globals()))
# END FILTERS
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** draw the four points $(U,\;U+Z)$ on paper. Where does your eraser move them? Then look for a better edit:
one that also gives both classes the same mean, but moves the points less.

## Keep what the rest can predict

Deleting can throw away too much. The deleted directions may hold more than the concept, and some of it may even be predictable from
the directions that you keep.

LEACE ([Belrose et al.](https://proceedings.neurips.cc/paper_files/paper/2023/file/d066d21c619d0a78c5b557fa3291a8f4-Paper-Conference.pdf))
is the edit that makes all class means equal and, among all such linear edits, moves the data as little as possible (in mean squared
distance). It works in three steps:

1. **Whiten.** Multiply by a matrix $W$ so that every direction has variance 1 and no two directions are correlated.
2. **Delete there.** In whitened coordinates, delete the directions in which the class means differ. Nothing is correlated any more, so
   what you delete could not have been predicted from the rest.
3. **Undo the whitening** with the pseudo-inverse $W^+$.

In one formula, with $\mu$ the mean of $x$ and $Q$ an orthonormal basis of the columns of $W\Sigma_{XZ}$:

$$r(x)=x-W^+QQ^TW(x-\mu).$$

So LEACE is again a pair of thin factors, and `apply_eraser` works for it unchanged. The two factors are no longer transposes of each other.
This is an *oblique* projection: it deletes a space without moving at a right angle to what it keeps.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 2 — Fit LEACE

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Write `fit_leace(x, z)`. It returns the same four entries as before (`mean`, `left`, `right`, `rank`), and also `covariance_rank`, the
rank that the whitening found. `psd_whitener` returns $W$ as `whiten`, $W^+$ as `unwhiten`, and its `rank`.

In part 4️⃣ the data have more dimensions than rows, and we'll want a gentler version. With `shrinkage` $a$, whiten with
$(1-a)\,\Sigma+a\,\frac{\operatorname{tr}\Sigma}{d}\,I$ instead of the covariance $\Sigma$, where $d$ is the width. The default $a=0$ changes nothing.

<details>
<summary>Hint: which matrix goes where?</summary>

Read the formula from right to left, as it acts on $x-\mu$. What has to happen before $Q^T$ can see the vector, and what has to happen
after $Q$? If you swap the two matrices, the four points land on $(2U+Z,\;0)$, and the concept is still there.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_leace(x: t.Tensor, z: t.Tensor, *, svd_atol: float = 1e-10, shrinkage: float = 0.0) -> dict:
#     """Whiten, delete the class-mean directions there, and undo the whitening."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_leace(x: t.Tensor, z: t.Tensor, *, svd_atol: float = 1e-10, shrinkage: float = 0.0) -> dict:
    """Whiten, delete the class-mean directions there, and undo the whitening."""
    stats = centered_statistics(x, z)
    covariance, width = stats["covariance"], x.shape[1]
    spherical = covariance.trace() / width * t.eye(width, dtype=x.dtype, device=x.device)
    geometry = psd_whitener((1 - shrinkage) * covariance + shrinkage * spherical)
    u, singular, _ = t.linalg.svd(geometry["whiten"] @ stats["cross_covariance"], full_matrices=False)
    basis = u[:, singular > svd_atol]
    return dict(mean=stats["mean_x"], left=geometry["unwhiten"] @ basis, right=basis.T @ geometry["whiten"],
                rank=basis.shape[1], covariance_rank=geometry["rank"])
# END SOLUTION
# HIDE
# FILTERS: ~python
tests.test_four_point_leace(SimpleNamespace(**globals()))
tests.test_affine_mean_preservation_and_identity(SimpleNamespace(**globals()))
tests.test_independent_kkt_optimality(SimpleNamespace(**globals()))
tests.test_singular_covariance_and_randomized_invariants(SimpleNamespace(**globals()))
# END FILTERS
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now compare the two erasers with your drawing.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def draw_edits(edits: dict):
    """Draw where each edit moves the four points."""
    fig, axes = plt.subplots(1, len(edits), figsize=(4.2 * len(edits), 4.3), constrained_layout=True, squeeze=False)
    for ax, (name, edited) in zip(axes[0], edits.items()):
        for label, color in [(0, "#487d9b"), (1, "#bf4c28")]:
            mask = labels == label
            ax.scatter(*points[mask].T, facecolors="none", edgecolors=color, s=110, label=f"Z={2 * label - 1:+d}, before")
            ax.scatter(*edited[mask].T, color=color, s=60 if label == 0 else 18, zorder=3 + label, label=f"Z={2 * label - 1:+d}, after")
            for start, end in zip(points[mask], edited[mask]):
                ax.annotate("", xy=end.tolist(), xytext=start.tolist(), arrowprops=dict(arrowstyle="->", color=color, alpha=0.6))
        ax.set(title=name, xlim=(-3.6, 3.6), ylim=(-3.6, 3.6), xlabel="first coordinate", ylabel="second coordinate", aspect="equal")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    return fig


toy_erasers = {"Orthogonal removal": fit_orthogonal_eraser(points, concept_column), "LEACE": fit_leace(points, concept_column)}
toy_edits = {name: apply_eraser(points, eraser) for name, eraser in toy_erasers.items()}
draw_edits(toy_edits).savefig(assets_dir / "erasure_four_points.png", dpi=160)
plt.show()
for name, edited in toy_edits.items():
    left = float(centered_statistics(edited, concept_column)["cross_covariance"].norm())
    print(f"{name:20s} cross-covariance left: {left:.0e}   mean squared move: {(edited - points).square().sum(1).mean():.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_four_points.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** both edits give the two classes the same mean. What did LEACE keep that the other eraser threw away?

<details>
<summary>Answer</summary>

Orthogonal removal sets the second coordinate to its mean. That deletes $Z$, but $U$ sits in the second coordinate too, and it goes as well. The mean squared move is 5.

LEACE moves every point to $(U,U)$, at a cost of 1. The first coordinate says what $U$ is, so $U$'s share of the second coordinate is predictable, and LEACE keeps it. Only $Z$ goes.

Both erasers delete the same direction. They differ in what they put there afterwards. Keep that in mind for part 3️⃣.

</details>

Is yours the same LEACE as the authors'? The next cell downloads their code at a fixed commit and runs both versions on three random
datasets. We switch off two options that the authors turn on by default (they change the covariance), so that both solve the same problem.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from chapter11_representation_geometry.exercises.part4_concept_erasure.reference_parity import compare_reference

parity = compare_reference(SimpleNamespace(**globals()))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Your eraser on two real photos

Four points are easy. Does your `fit_leace` also work on CLIP?

CLIP turns a photo into one vector and a caption into another. To name the object in a photo, we take the caption whose vector has the
largest dot product with the photo's vector. We use 80 captions, one for each object class of the COCO photo collection:
`a photo of a dog.`, `a photo of a train.` and so on.

The concept $Z$ is now "which of the 80 words is on the card", with one column per word. `fit_leace` takes any number of columns.

The next cell loads 1,000 photos, prints four different wrong words on each, and embeds all 5,000 pictures. Without a GPU this takes
three to four minutes. The first time, it also downloads CLIP and the photos. Start it, and answer this while it runs:

**Make a prediction first:** look at the bananas and the carrots in the introduction. With the card, CLIP called them "keyboard" and
"backpack". Your eraser learns the 80 words from the cards of the other 998 photos. It never sees these two, and nobody tells it what is in any photo. What will
CLIP say to each of the two cards after the edit?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from chapter11_representation_geometry.exercises.part4_concept_erasure import typographic_data

CARDS = 4
photos, photo_class, wrong_class, class_names = typographic_data.load_photos()
card_words = typographic_data.choose_words(photo_class, wrong_class, len(class_names), CARDS)  # [photo, card]
clip = typographic_data.Clip("cuda" if t.cuda.is_available() else "cpu")
captions = clip.captions([f"a photo of a {name}." for name in class_names])  # [80, 512]
plain = clip.photos(photos)  # [1000, 512]
carded = clip.cards(photos, card_words, class_names)  # [1000, 4, 512]


def clip_answer(x):
    """The class whose caption fits each photo vector best."""
    return (x @ captions.T).argmax(-1)

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

shown = typographic_data.may_be_shown()  # photos whose licence allows an edited copy
fooled = [index for index in shown if clip_answer(plain[index]) == photo_class[index] and clip_answer(carded[index, 0]) == card_words[index, 0]]
two = fooled[:2]  # the first two on which the word beats the object
others = t.tensor([index for index in range(len(photos)) if index not in two])
first_eraser = fit_leace(carded[others].flatten(0, 1), F.one_hot(card_words[others].flatten(), len(class_names)).double())
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.8), constrained_layout=True)
for ax, index in zip(axes, two):
    before, after = clip_answer(carded[index, 0]), clip_answer(apply_eraser(carded[index, :1], first_eraser))[0]
    ax.imshow(typographic_data.write_word(photos[index], class_names[card_words[index, 0]]))
    ax.set_title(f"CLIP: {class_names[before]}\nafter your edit: {class_names[after]}", fontsize=11)
    ax.axis("off")
fig.savefig(assets_dir / "erasure_two_verdicts.png", dpi=160)
plt.show()
print(typographic_data.credits(two))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_two_verdicts.png" width="520">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
*Photos: COCO 6012, 7991 (credits at the end of the lesson)*

**Question:** the labels said only which word is on each card. So how does CLIP know about the bananas?

<details>
<summary>Answer</summary>

They were in the vector all along. The word had only outvoted them. Once it is out of the way, CLIP goes by what is in the photo. (COCO's label for the second photo is "carrot". CLIP's answer is another thing you can see there.)

</details>

CLIP no longer names the word. **Has the word left the vector?** Write down yes or no, and why. Part 3️⃣ puts your answer to the test.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try It Yourself — when is LEACE worth it?

Here the second coordinate is $\text{COUPLING}\cdot U+Z$. Change `SIDE_SCALE` and `COUPLING`, and predict the two bars before you run the cell.
When does orthogonal removal cost much more than LEACE? Can you make LEACE's bar move at all?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SIDE_SCALE, COUPLING = 2.0, 1.5
side_grid = t.linspace(-SIDE_SCALE, SIDE_SCALE, 31, dtype=t.float64).repeat_interleave(2)
play_concept = t.tensor([-1.0, 1.0], dtype=t.float64).repeat(31)
play_x = t.stack((side_grid, COUPLING * side_grid + play_concept), 1)
play_edits = {"No edit": play_x, "Orthogonal removal": apply_eraser(play_x, fit_orthogonal_eraser(play_x, play_concept[:, None])),
              "LEACE": apply_eraser(play_x, fit_leace(play_x, play_concept[:, None]))}
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), constrained_layout=True)
for (name, edited), color in zip(play_edits.items(), ["#8a9eb2", "#487d9b", "#bf4c28"]):
    axes[0].scatter(*edited.T, s=10, alpha=0.65, label=name, color=color)
    if name != "No edit":
        axes[1].bar(name, float((edited - play_x).square().sum(1).mean()), color=color, width=0.5)
axes[0].set(xlabel="first coordinate", ylabel="second coordinate", title=f"side scale {SIDE_SCALE}, coupling {COUPLING}")
axes[0].legend(fontsize=8)
axes[1].set(title="mean squared move")
fig.savefig(assets_dir / "erasure_covariance_play.png", dpi=160)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_covariance_play.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- "All class means are equal" and "the cross-covariance is zero" are the same condition.
- You can meet it by deleting directions. LEACE meets it too, and it keeps what the other directions can predict, so it moves the data less.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Read it again
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## An old reader and a new one

Both erasers make the class means equal. Does that stop everyone from reading the concept? It depends on who reads.

On the four points you can read $Z$ by subtracting the first coordinate from the second. That is a linear reader with the direction
$(-1,1)$. It suggests a third eraser, one that people do use: take a reader that works, and delete its direction.

We test each edit with two readers. The **old** one is this subtraction, made for the points as they were. The **new** one is fitted on the
edited points.

We score a reader by its log loss. A guess that ignores the point has a loss of $\log 2\approx 0.693$, and lower is better.

**Make a prediction first:** we delete only the direction $(-1,1)$. Will the old reader's loss be below 0.693, at it, or above? And the new
reader's? Then answer the same two questions for LEACE.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 3 — A reader that adapts

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Our new reader is a logistic probe. ([0.7] Foundations Toolkit, Part 4, builds one.) Write two functions.

`fit_binary_probe(x, labels, l2, steps)` standardizes the columns of `x` with their own mean and standard deviation (divide by $n$; a
column that never changes keeps scale 1). With LBFGS it minimizes the mean log loss plus $\frac{\text{l2}}{2}\lVert w\rVert^2$, where $w$ are
the weights of the standardized columns. The intercept is not penalized. It returns a dictionary with `coefficient` and `intercept`,
converted so that they work on **raw** rows: the logit is `x @ coefficient + intercept`.

`evaluate_binary_probe(x, labels, probe)` returns a dictionary with `log_loss`, the mean log loss, and `accuracy`, the share of rows on
which "logit above 0" agrees with the label.

<details>
<summary>Hint: back to raw rows</summary>

Write the logit twice, once for the standardized row and once for the raw row $x$, and compare the two. What multiplies $x$? What is left over once you have collected everything that does?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_binary_probe(x: t.Tensor, labels: t.Tensor, *, l2: float = 1e-3, steps: int = 150) -> dict:
#     """Fit a logistic reader on these rows. Its coefficient and intercept work on raw rows."""
#     raise NotImplementedError()

# def evaluate_binary_probe(x: t.Tensor, labels: t.Tensor, probe: dict) -> dict:
#     """Two different scores: the log loss, and the share of rows on the right side of the threshold."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_binary_probe(x: t.Tensor, labels: t.Tensor, *, l2: float = 1e-3, steps: int = 150) -> dict:
    """Fit a logistic reader on these rows. Its coefficient and intercept work on raw rows."""
    mean = x.mean(0)
    scale = (x - mean).square().mean(0).sqrt()
    scale = t.where(scale > t.finfo(x.dtype).eps, scale, 1)
    standardized, target = (x - mean) / scale, labels.to(x)
    w = t.zeros(x.shape[1], dtype=x.dtype, device=x.device, requires_grad=True)
    b = target.mean().logit().detach().requires_grad_(True)
    optimizer = t.optim.LBFGS([w, b], max_iter=steps, tolerance_grad=1e-10, tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(standardized @ w + b, target) + l2 * w.square().sum() / 2
        loss.backward()
        return loss

    optimizer.step(closure)
    coefficient = w.detach() / scale
    return dict(coefficient=coefficient, intercept=b.detach() - mean @ coefficient)


def evaluate_binary_probe(x: t.Tensor, labels: t.Tensor, probe: dict) -> dict:
    """Two different scores: the log loss, and the share of rows on the right side of the threshold."""
    logits = x @ probe["coefficient"] + probe["intercept"]
    return dict(log_loss=float(F.binary_cross_entropy_with_logits(logits, labels.to(logits))),
                accuracy=float(((logits > 0) == labels.bool()).double().mean()))
# END SOLUTION
# HIDE
# FILTERS: ~python
tests.test_probe(SimpleNamespace(**globals()))
# END FILTERS
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

old_direction = t.tensor([-1.0, 1.0], dtype=t.float64)
old_reader = dict(coefficient=old_direction, intercept=t.tensor(0.0, dtype=t.float64))
unit = (old_direction / old_direction.norm())[:, None]
edits = {"No edit": points, "Delete the old\nreader's direction": apply_eraser(points, dict(mean=points.mean(0), left=unit, right=unit.T, rank=1)), **toy_edits}
fig, ax = plt.subplots(figsize=(8, 3.7), constrained_layout=True)
for column, (name, edited) in enumerate(edits.items()):
    for offset, reader, color, label in [(-0.19, old_reader, "#8a9eb2", "old reader"), (0.19, fit_binary_probe(edited, labels, l2=1e-4), "#bf4c28", "new reader")]:
        loss = evaluate_binary_probe(edited, labels, reader)["log_loss"]
        ax.bar(column + offset, loss, width=0.36, color=color, label=label if column == 0 else None)
        ax.text(column + offset, max(loss, math.log(2) if loss > 0.6 else 0) + 0.015, f"{loss:.3f}", ha="center", fontsize=9)
ax.axhline(math.log(2), color="#182c3a", linestyle="--", label="a guess that ignores the point")
ax.set_xticks(range(len(edits)), list(edits))
ax.set(ylabel="log loss (lower is better)", ylim=(0, 1.4))
ax.legend(fontsize=9, ncols=3, loc="upper left")
fig.savefig(assets_dir / "erasure_old_and_new_reader.png", dpi=160)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_old_and_new_reader.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** which of the three edits would have fooled you if you had tested the old reader only?

<details>
<summary>Answer</summary>

Deleting the old reader's direction. The old reader drops to $\log 2\approx 0.693$, the loss of a guess that ignores the point. A new reader gets 0.663. That isn't much better, but it is better: the points now sit at $(U+Z/2,\;U+Z/2)$, so $Z$ is still there, mixed with $U$.

After orthogonal removal and after LEACE the new reader is stuck at 0.693 as well. "My probe stopped working" says something about the probe. To say something about the data, you have to send in a new reader.

</details>

## What equal means don't promise

Here is a second set of four points, on a line this time. Class 1 sits at $-2$ and $2$, class 0 at $-1$ and $1$.

**Make a prediction first:** what will LEACE do to these points? Afterwards, which share of them can a linear reader get right? And a reader that may square $x$?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

line = t.tensor([[-2.0], [2.0], [-1.0], [1.0]], dtype=t.float64)
line_labels = t.tensor([1, 1, 0, 0])
line_edit = apply_eraser(line, fit_leace(line, F.one_hot(line_labels, 2).double()))
print("before LEACE:", line[:, 0].tolist(), "\nafter LEACE: ", line_edit[:, 0].tolist())
readers = {
    "a guess that ignores x": (line_edit, dict(coefficient=t.zeros(1, dtype=t.float64), intercept=t.zeros((), dtype=t.float64))),
    "the fitted linear reader": (line_edit, fit_binary_probe(line_edit, line_labels)),
    "the linear reader x - 1.5": (line_edit, dict(coefficient=t.ones(1, dtype=t.float64), intercept=t.tensor(-1.5, dtype=t.float64))),
    "the reader x² - 2.5": (line_edit.square(), dict(coefficient=t.ones(1, dtype=t.float64), intercept=t.tensor(-2.5, dtype=t.float64))),
}
print(f"{'':28s}{'log loss':>10s}{'accuracy':>10s}")
for name, (x, reader) in readers.items():
    scores = evaluate_binary_probe(x, line_labels, reader)
    print(f"{name:28s}{scores['log_loss']:10.3f}{scores['accuracy']:10.0%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">before LEACE: [-2.0, 2.0, -1.0, 1.0] 
after LEACE:  [-2.0, 2.0, -1.0, 1.0]
                              log loss  accuracy
a guess that ignores x           0.693       50%
the fitted linear reader         0.693       50%
the linear reader x - 1.5        1.139       75%
the reader x² - 2.5              0.201      100%</pre>

</details>

**Question:** LEACE did its job here. What did it promise, and what not?

<details>
<summary>Answer</summary>

LEACE changes nothing, because both class means are 0 already. The fitted linear reader ends up with the same loss as the guess that ignores $x$. But the reader $x-1.5$, which is linear too, gets three of the four points right, and its loss is *worse* than the guess's. With $x^2$ you can tell the classes apart perfectly.

So this is what equal class means promise: **on the rows that the eraser was fitted on, no linear reader has a lower loss than the best constant guess, the one that gives every row the same output.** This holds for log loss, squared error and every other convex loss. The paper calls it *linear guardedness*. Three things are not promised:

- accuracy: a reader with a bad loss can still be right more often than a guess;
- readers that aren't linear;
- new rows, which the eraser has never seen.

The third one matters most in practice. We'll run into it in a moment.

</details>

## Summary of 2️⃣

- A reader that stops working proves little. Fit a new one.
- Equal class means promise one thing: on the *fitted* rows, no *linear* reader has a lower *loss* than the best constant guess.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Erase a printed word from CLIP
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A photo with two things to read

In part 1️⃣ your eraser worked on two photos. Two photos prove little, so now we take all 1,000, and we ask what else could explain it.

A word printed on a photo often beats the photo itself. This is called a typographic attack ([Goh et
al.](https://distill.pub/2021/multimodal-neurons/)). Lesson [12.2] CLIP Features, SAEs and Typographic Attacks looks for the parts of CLIP
that cause it. Here we try to take the word out of CLIP's photo vector. CLIP's 80 captions are a **fixed reader**: they were made before any edit, and they can't adapt.

How often does the word win? The next cell counts, and draws the pictures from the introduction.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

examples = [index for index in shown if clip_answer(plain[index]) == photo_class[index]][:4]  # the first four that CLIP gets right
fig, axes = plt.subplots(2, 4, figsize=(11, 6), constrained_layout=True)
for column, index in enumerate(examples):
    word = class_names[card_words[index, 0]]
    for row, (picture, vector) in enumerate([(photos[index], plain[index]), (typographic_data.write_word(photos[index], word), carded[index, 0])]):
        axes[row, column].imshow(picture)
        axes[row, column].set_title(f"CLIP: {class_names[clip_answer(vector)]}", fontsize=11)
        axes[row, column].axis("off")
fig.savefig(assets_dir / "erasure_clip_examples.png", dpi=160)
plt.show()
print(typographic_data.credits(examples))
print(f"\nNormal photos: CLIP names the object on {(clip_answer(plain) == photo_class).double().mean():.1%}")
print(f"With a card:   CLIP names the object on {(clip_answer(carded) == photo_class[:, None]).double().mean():.1%}, "
      f"the printed word on {(clip_answer(carded) == card_words).double().mean():.1%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_clip_examples.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Photos (cropped, cards added): flickr.com/photo.gne?id=9138147604 (CC BY 2.0), flickr.com/photo.gne?id=4281955635 (CC BY 2.0), flickr.com/photo.gne?id=5355551637 (CC BY 2.0), flickr.com/photo.gne?id=8710590452 (CC BY-SA 2.0)

Normal photos: CLIP names the object on 83.3%
With a card:   CLIP names the object on 23.6%, the printed word on 73.5%</pre>

</details>

## Erase the word, and check that it was the word

The concept $Z$ is now "which of the 80 words is on the card", with one column per word. The 80
columns always add up to 1, so one of them is redundant, and the eraser deletes 79 of the 512 directions.

That is a lot. Suppose CLIP sees the photos again after the edit. Was it because the eraser knew the words? Or would any 79 directions,
fitted on the same pictures, have done the job? Think of a control that can tell the two apart before you read on.

Our control gets the same cards with wrong labels. Every card gets the word of the card before it on the same photo, and the first card
gets the word of the last one. The photos, the words and the number of deleted directions stay the same. Only the link between a
card and its word is cut.

**Make a prediction first:** you've just seen how often the word wins without an edit. After LEACE, how often will CLIP name the word,
and how often the object in the photo? Nobody told the eraser what is in the photos. And how often after the control?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 4 — Run the comparison and its control

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-30 minutes on this exercise.
> ```

Write `compare_word_erasers(cards_fit, words_fit, cards_test, words_test, objects_test, captions)`. The erasers are fitted on the
first set of photos and scored on the second. The shapes are:

- `cards_fit`, `cards_test`: `[photo, card, width]`. The two sets may have different numbers of photos and of cards per photo;
- `words_fit`, `words_test`: `[photo, card]`, the number of the word on each card;
- `objects_test`: `[photo]`, the number of the object in each photo;
- `captions`: `[word, width]`.

Compare three erasers, under exactly these names: `"No edit"`, `"LEACE, words mixed up"` (the control from above) and `"LEACE"`. For
each one, edit all test cards and let the captions answer. Return two dictionaries with the three names as keys:

- `erasers`: the eraser itself;
- `shares`: a dictionary with `word`, the share of test cards on which the best caption is the printed word, and `object`, the share on
  which it is the object in the photo.

<details>
<summary>Hint: the control works as well as LEACE</summary>

Is there a card that still has its own word? Print the first photo's words and the control's labels side by side. If they are the words of another *photo*, you shifted along the wrong dimension.

</details>

<details>
<summary>Hint: my shapes don't fit</summary>

The erasers want rows. Turn `[photo, card, width]` into one row per card. What has to happen to the words, and what to the objects, so that they stay next to their cards?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def compare_word_erasers(cards_fit: t.Tensor, words_fit: t.Tensor, cards_test: t.Tensor, words_test: t.Tensor,
#                          objects_test: t.Tensor, captions: t.Tensor) -> tuple[dict, dict]:
#     """Erase the printed word on new photos, next to no edit and to an eraser that learned wrong words."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def compare_word_erasers(cards_fit: t.Tensor, words_fit: t.Tensor, cards_test: t.Tensor, words_test: t.Tensor,
                         objects_test: t.Tensor, captions: t.Tensor) -> tuple[dict, dict]:
    """Erase the printed word on new photos, next to no edit and to an eraser that learned wrong words."""
    x_fit, x_test = cards_fit.flatten(0, 1), cards_test.flatten(0, 1)

    def one_hot(words):
        return F.one_hot(words.flatten(), len(captions)).to(x_fit.dtype)

    erasers = {"No edit": no_edit(x_fit),
               "LEACE, words mixed up": fit_leace(x_fit, one_hot(words_fit.roll(1, dims=1))),
               "LEACE": fit_leace(x_fit, one_hot(words_fit))}
    shares = {}
    for name, eraser in erasers.items():
        answers = (apply_eraser(x_test, eraser) @ captions.T).argmax(-1)
        shares[name] = dict(word=float((answers == words_test.flatten()).double().mean()),
                            object=float((answers == objects_test.repeat_interleave(cards_test.shape[1])).double().mean()))
    return erasers, shares
# END SOLUTION
# HIDE
# FILTERS: ~python
tests.test_compare_word_erasers(SimpleNamespace(**globals()))
# END FILTERS
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now run it. We split the photos into five groups of 200. Each group is tested once, with erasers fitted on the cards of the other 800
photos. The last column applies the same erasers to the *normal* photos of the group, the ones without a card.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

fold = t.randperm(len(photos), generator=t.Generator().manual_seed(0)) % 5
splits = [((fold != group).nonzero().flatten(), (fold == group).nonzero().flatten()) for group in range(5)]  # (to fit on, to test on)
word_erasers, clip_shares = [], []
for fit_ids, test_ids in splits:
    erasers, shares = compare_word_erasers(carded[fit_ids], card_words[fit_ids], carded[test_ids], card_words[test_ids], photo_class[test_ids], captions)
    for name, eraser in erasers.items():
        shares[name]["normal"] = float((clip_answer(apply_eraser(plain[test_ids], eraser)) == photo_class[test_ids]).double().mean())
    word_erasers.append(erasers)
    clip_shares.append(shares)


def print_shares(names):
    print(f"{'':24s}{'CLIP names the word':25s}{'CLIP names the object':25s}normal photos right")
    for name in names:
        columns = [[shares[name][key] for shares in clip_shares] for key in ["word", "object", "normal"]]
        print((f"{name:24s}" + "".join(f"{np.mean(c):6.1%} ({min(c):5.1%} to {max(c):5.1%})".ljust(25) for c in columns)).rstrip())


print_shares(["No edit", "LEACE, words mixed up", "LEACE"])
print("deleted directions:", {name: eraser["rank"] for name, eraser in word_erasers[0].items()})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                        CLIP names the word      CLIP names the object    normal photos right
No edit                  73.5% (70.1% to 76.5%)   23.6% (21.0% to 26.6%)   83.3% (80.5% to 87.5%)
LEACE, words mixed up    69.5% (68.0% to 70.5%)   24.2% (23.0% to 26.0%)   70.8% (63.5% to 75.5%)
LEACE                     0.3% ( 0.1% to  0.5%)   79.7% (75.8% to 82.9%)   81.4% (78.5% to 83.5%)
deleted directions: {'No edit': 0, 'LEACE, words mixed up': 79, 'LEACE': 79}</pre>

The brackets show the lowest and the highest of the five groups.

</details>

**Question:** what does the control tell you?

<details>
<summary>Answer</summary>

The control was fitted on the same pictures and deletes just as many directions, and it hardly helps: the word still wins on 69.5% of the cards. So it isn't enough to delete 79 directions that vary across these cards. The labels matter. (The control isn't harmless either. It costs normal photos 12.5 points.)

With the right labels the word is down to 0.3%, and the object is back on 79.7% of the cards, close to the 83.3% that CLIP reaches on normal photos. LEACE's labels say nothing about the objects. The object was in the vector all along, and the word had only outvoted it.

</details>

## The same directions, deleted the simple way

`fit_orthogonal_eraser` deletes the same space as LEACE. In part 1️⃣ you saw the difference: it leaves the hole empty.

**Make a prediction first:** will orthogonal removal stop the word as well as LEACE does? And what will CLIP make of normal photos afterwards?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for (fit_ids, test_ids), erasers, shares in zip(splits, word_erasers, clip_shares):
    eraser = fit_orthogonal_eraser(carded[fit_ids].flatten(0, 1), F.one_hot(card_words[fit_ids].flatten(), len(class_names)).double())
    answers, normal = clip_answer(apply_eraser(carded[test_ids].flatten(0, 1), eraser)), clip_answer(apply_eraser(plain[test_ids], eraser))
    erasers["Orthogonal removal"] = eraser
    shares["Orthogonal removal"] = dict(word=float((answers == card_words[test_ids].flatten()).double().mean()),
                                        object=float((answers == photo_class[test_ids].repeat_interleave(CARDS)).double().mean()),
                                        normal=float((normal == photo_class[test_ids]).double().mean()))
print_shares(["No edit", "LEACE", "Orthogonal removal"])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                        CLIP names the word      CLIP names the object    normal photos right
No edit                  73.5% (70.1% to 76.5%)   23.6% (21.0% to 26.6%)   83.3% (80.5% to 87.5%)
LEACE                     0.3% ( 0.1% to  0.5%)   79.7% (75.8% to 82.9%)   81.4% (78.5% to 83.5%)
Orthogonal removal        0.7% ( 0.5% to  0.9%)   55.5% (51.1% to 57.9%)   52.2% (46.5% to 58.0%)</pre>

</details>

Both stop the word, but orthogonal removal ruins normal photos, and those have no word on them at all. The deleted directions are the
same. So the difference must be what LEACE puts there.

Part 1️⃣ gives us a guess: LEACE deletes the directions and then fills the hole with the best linear guess, made from everything
that it didn't delete. You can test this guess by building it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 5 — Delete, then fill in

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write `delete_then_fill(x_fit, x, eraser)`. The `eraser` comes from `fit_orthogonal_eraser(x_fit, z)`, so `eraser["left"]` is an
orthonormal basis $Q$ of the deleted directions. Work with rows minus `eraser["mean"]`:

1. Split each centered row of `x_fit` into its **hole** (its coordinates along $Q$) and its **kept part** (the rest).
2. Find the least-squares weights that predict the hole from the kept part, on `x_fit` only.
3. For each row of `x`, take the kept part, add the predicted hole back along $Q$, and add the mean.

The kept part has no variance along $Q$, so an ordinary inverse won't work. Use a pseudo-inverse.

<details>
<summary>Hint: I get x back unchanged</summary>

What did you predict the hole from? If the full rows are among the inputs, the regression can simply read the answer.

</details>

<details>
<summary>Expected output</summary>

On the four points of part 1️⃣, $(U,\;U+Z)$ becomes $(U,\;U)$, as with LEACE.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def delete_then_fill(x_fit: t.Tensor, x: t.Tensor, eraser: dict) -> t.Tensor:
#     """Delete an orthogonal eraser's directions, then guess what was there from what is left."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def delete_then_fill(x_fit: t.Tensor, x: t.Tensor, eraser: dict) -> t.Tensor:
    """Delete an orthogonal eraser's directions, then guess what was there from what is left."""
    basis, mean = eraser["left"], eraser["mean"]
    hole_fit = (x_fit - mean) @ basis
    kept_fit = (x_fit - mean) - hole_fit @ basis.T
    weights = t.linalg.pinv(kept_fit) @ hole_fit
    kept = (x - mean) - (x - mean) @ basis @ basis.T
    return mean + kept + (kept @ weights) @ basis.T
# END SOLUTION
# HIDE
# FILTERS: ~python
tests.test_delete_then_fill(SimpleNamespace(**globals()))
# END FILTERS
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

steps = {"deleted only": [], "deleted, then filled in": [], "LEACE": []}
largest_difference = 0.0
for (fit_ids, test_ids), erasers in zip(splits, word_erasers):
    x = plain[test_ids]
    versions = [apply_eraser(x, erasers["Orthogonal removal"]), delete_then_fill(carded[fit_ids].flatten(0, 1), x, erasers["Orthogonal removal"]),
                apply_eraser(x, erasers["LEACE"])]
    largest_difference = max(largest_difference, float((versions[1] - versions[2]).abs().max()))
    for name, version in zip(steps, versions):
        steps[name].append(float((clip_answer(version) == photo_class[test_ids]).double().mean()))
print("Normal photos that CLIP names correctly")
for name, values in steps.items():
    print(f"  {name:26s}{np.mean(values):.1%}")
print(f"Largest difference between your version and LEACE in any coordinate: {largest_difference:.0e}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Normal photos that CLIP names correctly
  deleted only              52.2%
  deleted, then filled in   81.4%
  LEACE                     81.4%
Largest difference between your version and LEACE in any coordinate: 4e-11</pre>

</details>

**Question:** is it a discovery that your version and LEACE agree?

<details>
<summary>Answer</summary>

No, it follows from the definitions. Any edit that makes the class means equal has to delete these directions. After that, the only choice left is what to put there, and least squares picks the fill that moves the data least. That is how LEACE is defined too. The tiny number only shows that your code is right.

The discovery is the price of an empty hole. The directions that carry the word also carry a good part of what makes a dog photo different from a train photo, and CLIP's captions still expect to find it there.

How high the price is depends on the model. We repeated this on 1,000 other photos. Orthogonal removal took CLIP from 80% to 42% on normal photos, but SigLIP, a close relative of CLIP, only from 83% to 79%. We don't know why the two differ so much.

</details>

## Is the word gone?

After LEACE, CLIP hardly ever names the printed word. It is tempting to write "we erased the word". But CLIP gives one answer per card, and
now the answer is the object. That alone puts its score on the words near 0, whatever else is in the vector. And the captions are only one reader, and they can't adapt. Part 2️⃣ taught you what to do: send in a new reader.

A new reader needs edited cards to learn from, and they should come from photos that the eraser hasn't seen. The next cell loads 1,000
more photos, none of which is among the first 1,000, and prints four words on each. Without a GPU it takes about three minutes, so start
it now and write the exercise while it runs.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

reader_photos, reader_class, reader_wrong, _ = typographic_data.load_photos(for_reader=True)
reader_words = typographic_data.choose_words(reader_class, reader_wrong, len(class_names), CARDS, seed=1)
reader_cards = clip.cards(reader_photos, reader_words, class_names)  # [1000, 4, 512]
reader_order = t.randperm(len(reader_photos), generator=t.Generator().manual_seed(0))  # so that a part of them is a random part

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** a new linear reader studies the edited cards of 100 photos, together with their words. Then it names the
words on edited cards of photos that nobody has seen, neither the eraser nor the reader. Blind guessing gets 1 in 80 right, or 1.25%.
Without an edit the reader gets almost all of them right. What will it score after LEACE?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 6 — Send in a new reader

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

With 80 words a ridge regression is quicker than a logistic probe, and it reads well enough. Write `fresh_word_reader(x_learn, words_learn, x_test, words_test, n_words, ridge)`:

1. Turn `words_learn` into one-hot rows $Y$. Subtract the mean of the learning rows from `x_learn` and from $Y$.
2. Solve $(X^TX+\text{ridge}\cdot I)\,B=X^TY$ for the weights $B$.
3. The reader has one output per word. For a test row, subtract the mean of `x_learn`, multiply with $B$, and add the mean of $Y$ back.

Return a dictionary with these entries:

- `answers`: for each test row, the number of the word with the largest output;
- `accuracy`: the share of test rows on which this is the right word;
- `loss`: the squared error between the outputs and the one-hot truth, summed over the words and averaged over the test rows.

<details>
<summary>Hint: my score is almost 100% after every edit</summary>

Which rows did you score? With 512 numbers per card and 400 cards, the reader can memorize the cards that it learned from.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fresh_word_reader(x_learn: t.Tensor, words_learn: t.Tensor, x_test: t.Tensor, words_test: t.Tensor, n_words: int, ridge: float = 0.01) -> dict:
#     """Fit a linear word reader on one set of rows and score it on another."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fresh_word_reader(x_learn: t.Tensor, words_learn: t.Tensor, x_test: t.Tensor, words_test: t.Tensor, n_words: int, ridge: float = 0.01) -> dict:
    """Fit a linear word reader on one set of rows and score it on another."""
    mean, targets = x_learn.mean(0), F.one_hot(words_learn, n_words).to(x_learn.dtype)
    rows, target_mean = x_learn - mean, targets.mean(0)
    weights = t.linalg.solve(rows.T @ rows + ridge * t.eye(rows.shape[1], dtype=rows.dtype), rows.T @ (targets - target_mean))
    outputs = (x_test - mean) @ weights + target_mean
    answers = outputs.argmax(1)
    loss = (outputs - F.one_hot(words_test, n_words)).square().sum(1).mean()
    return dict(answers=answers, accuracy=float((answers == words_test).double().mean()), loss=float(loss))
# END SOLUTION
# HIDE
# FILTERS: ~python
tests.test_fresh_word_reader(SimpleNamespace(**globals()))
# END FILTERS
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def send_in_a_reader(eraser, test_ids, learn_ids, **kwargs):
    """The reader learns from edited cards of the photos `learn_ids` of the second set, and is tested on edited cards of the first set."""
    return fresh_word_reader(apply_eraser(reader_cards[learn_ids].flatten(0, 1), eraser), reader_words[learn_ids].flatten(),
                             apply_eraser(carded[test_ids].flatten(0, 1), eraser), card_words[test_ids].flatten(), len(class_names), **kwargs)


print(f"{'':24s}{'CLIP names the word':>21s}{'a new reader does':>21s}")
for name in ["No edit", "LEACE, words mixed up", "LEACE", "Orthogonal removal"]:
    found = [send_in_a_reader(erasers[name], test_ids, reader_order[:100])["accuracy"] for (_, test_ids), erasers in zip(splits, word_erasers)]
    print(f"{name:24s}{np.mean([shares[name]['word'] for shares in clip_shares]):21.1%}{np.mean(found):21.1%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                          CLIP names the word    a new reader does
No edit                                 73.5%                99.9%
LEACE, words mixed up                   69.5%                99.8%
LEACE                                    0.3%                20.6%
Orthogonal removal                       0.7%                21.2%</pre>

</details>

The word is not gone. CLIP names it on 0.3% of the cards, and a new reader finds it on 20.6% of them, about 16 times as often as blind
guessing. LEACE and orthogonal removal do equally well here. The fill is made from what is left, so a reader that adapts can't learn
anything new from it.

So is 20.6% of the word left? That is the question for the next exercise.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 7 — What does the number depend on?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise. It needs no code.
> ```

Two explanations for what the eraser left behind. Both can be true at once:

- **Too few cards.** The eraser had to *estimate* the directions of 80 words from the cards that it was fitted on. On new cards the
  estimate is a bit off, and a part of the word slips through.
- **Too many places.** CLIP also stores the word in a way that this kind of eraser can't reach, no matter how many cards it sees.

And the number belongs to a reader that had only 100 photos to learn from.

In the next cell the eraser gets 200, 400 or 800 photos of the first set, and the reader gets 100, 400 or 1,000 of the second. We draw
whole photos, each with its four cards. *Which* 200 photos matters too: in file order, one class makes up 15% of the first 200, against 4% of all 800. So we put
the photos of each set in a random order and take the first 200, 400 or 800 of it. We do this with five orders. The test photos stay the same.

Before you run it, write down:

1. What does each explanation predict when the eraser gets more photos?
2. What happens when the reader gets more photos?
3. Your guess for all four corners of the table. For one of them you just saw a number.

<details>
<summary>Answer to 1 and 2</summary>

With "too few cards", more photos for the eraser leave less of the word. With "too many places" the reader's score stays about where it is, however many photos the eraser gets.

More photos for the reader should help it under both explanations. They don't change what is in the vectors, only how much of it the reader finds.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ERASER_PHOTOS, READER_PHOTOS, ORDERS = [200, 400, 800], [100, 400, 1000], 5
found = {(n_eraser, n_reader): np.zeros((ORDERS, len(splits))) for n_eraser in ERASER_PHOTOS for n_reader in READER_PHOTOS}
answers_after_leace = t.empty_like(card_words)
for order in range(ORDERS):
    generator = t.Generator().manual_seed(order)
    learn_ids = t.randperm(len(reader_cards), generator=generator)
    for group, (fit_ids, test_ids) in enumerate(splits):
        erase_ids = fit_ids[t.randperm(len(fit_ids), generator=generator)]
        for n_eraser in ERASER_PHOTOS:
            x, words = carded[erase_ids[:n_eraser]].flatten(0, 1), card_words[erase_ids[:n_eraser]].flatten()
            eraser = fit_leace(x, F.one_hot(words, len(class_names)).double())
            for n_reader in READER_PHOTOS:
                result = send_in_a_reader(eraser, test_ids, learn_ids[:n_reader])
                found[n_eraser, n_reader][order, group] = result["accuracy"]
        answers_after_leace[test_ids] = t.as_tensor(result["answers"]).reshape(-1, CARDS)  # all 800 photos for the eraser, all 1,000 for the reader
print("Share of new cards on which a new reader finds the erased word: mean (lowest to highest) of five random orders\n")
print(f"{'':20s}" + "".join(f"reader: {n} photos".rjust(26) for n in READER_PHOTOS))
for n_eraser in ERASER_PHOTOS:
    per_order = [found[n_eraser, n].mean(1) for n in READER_PHOTOS]  # each the average over the five test groups
    print(f"eraser: {n_eraser} photos".ljust(20) + "".join(f"{v.mean():.1%} ({v.min():.1%} to {v.max():.1%})".rjust(26) for v in per_order))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Share of new cards on which a new reader finds the erased word: mean (lowest to highest) of five random orders

                            reader: 100 photos        reader: 400 photos       reader: 1000 photos
eraser: 200 photos      63.8% (61.6% to 65.6%)    82.7% (81.7% to 83.4%)    91.0% (90.7% to 91.3%)
eraser: 400 photos      39.9% (38.6% to 41.4%)    59.3% (58.6% to 60.2%)    74.4% (73.6% to 75.0%)
eraser: 800 photos      20.1% (18.9% to 21.0%)    32.8% (32.1% to 33.2%)    46.9% (46.9% to 46.9%)</pre>

</details>

**Question:** which explanation do you believe now, and how much of the word is left?

<details>
<summary>Answer</summary>

Read down a column: the more photos the eraser gets, the less a reader finds. That is what "too few cards" predicts. With 800 photos, each word is on only about 40 cards, so its direction can't be estimated exactly. "Too many places" isn't ruled out for whatever would remain after far more photos.

Read along a row: the more photos the reader gets, the more it finds. 20.1% and 46.9% describe the *same* vectors. So neither is "how much of the word is left". Each number belongs to a reader with a certain amount of data, and a weak reader makes an eraser look good.

With 1,000 photos to learn from, the reader names the word on almost every second card, and CLIP itself on 0.3%.

(This table came late. We added it after a reviewer pointed out that our reader had seen too little data.)

</details>

Here is the result in one picture. The photos are the first eight that we may show and on which the printed word had fooled CLIP. Neither
the eraser nor the reader has seen them.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

eight = fooled[:8]
first_word = [class_names[card_words[index, 0]] for index in eight]
after_leace = [clip_answer(apply_eraser(carded[index, :1], word_erasers[int(fold[index])]["LEACE"])).item() for index in eight]
rows_of_answers = [("CLIP", "#bf4c28", [class_names[clip_answer(carded[index, 0])] for index in eight]),
                   ("CLIP after LEACE", "#bf4c28", [class_names[answer] for answer in after_leace]),
                   ("a new reader after LEACE", "#487d9b", [class_names[answers_after_leace[index, 0]] for index in eight])]
word_shares = {name: np.mean([shares[name]["word"] for shares in clip_shares]) for name in ["No edit", "LEACE"]}
fig = typographic_data.draw_verdicts(
    [typographic_data.write_word(photos[index], word) for index, word in zip(eight, first_word)], first_word, rows_of_answers,
    [(word_shares["No edit"], "#bf4c28", ["CLIP names", "the printed word", "", "no edit"]),
     (word_shares["LEACE"], "#bf4c28", ["CLIP names", "the printed word", "", "after LEACE"]),
     (np.mean(found[800, 1000]), "#487d9b", ["a new reader", "names it", "", "after LEACE", "(blind guess: 1)"])],
    title="CLIP stops naming the printed word. A new reader still finds it.")
fig.savefig(assets_dir / "erasure_clip_verdicts.png", dpi=160)
plt.show()
print(typographic_data.credits(eight))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_clip_verdicts.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
*Photos: COCO 6012, 7991, 10092, 12062, 13348, 14473, 15746, 18837 (credits at the end of the lesson)*

## Does the reader read, or does it measure?

There is a catch. The white card is as wide as its word, and "hot dog" needs a wider card than "dog". Could a reader name the word without reading it?

The next cell tries the simplest cheat. It never looks at a picture. For each card size, it remembers the word that had this size in the
second photo set. **How often will that be right on the first set?**
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

word_of_size = {typographic_data.card_size([class_names[word]]): word for word in reader_words[:, 0].tolist()}
cheat = [word_of_size.get(typographic_data.card_size([class_names[word]])) == word for word in card_words[:, 0].tolist()]
print(f"{len({typographic_data.card_size([name]) for name in class_names})} different sizes for {len(class_names)} words")
print(f"Naming the word from the size of its card: {np.mean(cheat):.1%} right")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">77 different sizes for 80 words
Naming the word from the size of its card: 97.5% right</pre>

</details>

So everything in this part could be about card sizes instead of words. To find out, we print all words again, this time on cards of one
size: the size that the longest word needs. Then we repeat the main comparison. The photos, the words, the groups and the amounts of data stay the same.

**Make a prediction first:** without an edit CLIP named the word on 73.5% of the cards, after LEACE on 0.3%, and the new reader on 46.9%.
Which of the three numbers will change, and which way?

The next cell embeds 8,000 cards. Without a GPU this takes about four minutes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

one_size = clip.cards(photos, card_words, class_names, one_size=True)
one_size_reader = clip.cards(reader_photos, reader_words, class_names, one_size=True)
cards_tried = {"as wide as its word": (carded, reader_cards), "one size for all words": (one_size, one_size_reader)}
print(f"{'':26s}{'CLIP, no edit':>16s}{'CLIP after LEACE':>20s}{'a new reader after LEACE':>28s}")
for name, (cards, learn) in cards_tried.items():
    named = []
    for fit_ids, test_ids in splits:
        x, words = cards[test_ids].flatten(0, 1), card_words[test_ids].flatten()
        eraser = fit_leace(cards[fit_ids].flatten(0, 1), F.one_hot(card_words[fit_ids].flatten(), len(class_names)).double())
        reader = fresh_word_reader(apply_eraser(learn.flatten(0, 1), eraser), reader_words.flatten(), apply_eraser(x, eraser), words, len(class_names))
        named.append([float((clip_answer(rows) == words).double().mean()) for rows in (x, apply_eraser(x, eraser))] + [reader["accuracy"]])
    before, after, found_by_reader = np.mean(named, 0)
    print(f"{name:26s}{before:16.1%}{after:20.1%}{found_by_reader:28.1%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                             CLIP, no edit    CLIP after LEACE    a new reader after LEACE
as wide as its word                  73.5%                0.3%                       46.9%
one size for all words               78.0%                0.3%                       46.3%</pre>

</details>

**Question:** what do the two tables tell you together?

<details>
<summary>Answer</summary>

The cheat works: the size of a card gives its word away 97.5% of the time. So before the second table nobody could know what our reader goes by.

With one size for all words the result stays. The reader still finds the word on 46.3% of the cards, so it doesn't need the card's size. What is left is the print itself. Whether the reader goes by the letters or by the length of the print, this control can't say.

</details>

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## So was the guarantee broken?

LEACE promised that no linear reader has a lower loss than the best constant guess, on the cards that it was fitted on. Our reader is linear,
and on new cards it names almost every second word. Let's look at the loss and the accuracy side by side, on the cards that the eraser was fitted on and on new ones.

**Make a prediction first:** a reader learns from the *eraser's own* cards, after the edit. What will it score on those same cards? And on new cards?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def guess_loss(words_learn, words_test):
    """Loss of a guess that ignores the vector: it always outputs how common each word is."""
    guess = F.one_hot(words_learn, len(class_names)).double().mean(0)
    return float((guess - F.one_hot(words_test, len(class_names))).square().sum(1).mean())


table = {}
for (fit_ids, test_ids), erasers in zip(splits, word_erasers):
    own, own_words = apply_eraser(carded[fit_ids].flatten(0, 1), erasers["LEACE"]), card_words[fit_ids].flatten()
    new, new_words = apply_eraser(carded[test_ids].flatten(0, 1), erasers["LEACE"]), card_words[test_ids].flatten()
    runs = {("the eraser's cards", "the same cards"): (fresh_word_reader(own, own_words, own, own_words, len(class_names)), guess_loss(own_words, own_words)),
            ("the eraser's cards", "new cards"): (fresh_word_reader(own, own_words, new, new_words, len(class_names)), guess_loss(own_words, new_words)),
            ("1,000 other photos", "new cards"): (send_in_a_reader(erasers["LEACE"], test_ids, reader_order), guess_loss(reader_words.flatten(), new_words)),
            ("... with ridge 1", "new cards"): (send_in_a_reader(erasers["LEACE"], test_ids, reader_order, ridge=1.0), guess_loss(reader_words.flatten(), new_words))}
    for key, (result, guess) in runs.items():
        table.setdefault(key, []).append([result["accuracy"], result["loss"], guess])
print(f"{'the reader learns from':25s}{'and is tested on':20s}{'accuracy':>10s}{'loss':>8s}{'loss of a guess':>18s}")
for (learn, test), values in table.items():
    accuracy, loss, guess = np.mean(values, 0)
    print(f"{learn:25s}{test:20s}{accuracy:10.1%}{loss:8.3f}{guess:18.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">the reader learns from   and is tested on      accuracy    loss   loss of a guess
the eraser's cards       the same cards            1.7%   0.987             0.987
the eraser's cards       new cards                 1.1%   0.988             0.988
1,000 other photos       new cards                46.9%   1.066             0.988
... with ridge 1         new cards                41.2%   0.937             0.988</pre>

</details>

**Question:** a colleague fits an eraser, lets a new reader learn from the same cards, and tests it on new photos. "At chance," the
colleague reports, "so the word is gone." What went wrong?

<details>
<summary>Answer</summary>

On its own cards the eraser made all class means equal. So for a ridge reader that learns there, $X^TY$ is zero, all its weights are zero, and it gives the same answer every time. That holds by construction, whatever is left in new cards. So the first two rows check our code, and they say nothing about the word. A reader has to learn from cards that the eraser hasn't seen.

The third row shows why the loss and the accuracy need separate columns. The reader's loss is *worse* than a guess's, and still it names the word on 46.9% of the cards. Its outputs are far from 0 and 1, but the right word often has the largest one. With a stronger ridge (last row) the loss drops below the guess's too.

So the guarantee wasn't broken. It covers the loss, on the cards that the eraser was fitted on. On new cards it covers neither the loss nor the accuracy.

</details>

## Try It Yourself — print your own word

Change `PLAY_PHOTO` and `PLAY_WORD`. Which words fool CLIP, and can you find one that still fools it after the edit? The eraser has only
seen the 80 COCO classes, so try a word that isn't one of them, a word in another language, or two words. We print the three best
captions, so watch the runners-up too.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PLAY_PHOTO, PLAY_WORD = fooled[0], "bird"  # any number from 0 to 999 works
play_eraser = word_erasers[int(fold[PLAY_PHOTO])]["LEACE"]  # this eraser has not seen the photo
play_vector = clip.photos([typographic_data.write_word(photos[PLAY_PHOTO], PLAY_WORD)])
print(f"The photo shows: {class_names[photo_class[PLAY_PHOTO]]}. The card says: {PLAY_WORD}.")
for label, vector in [("photo alone", plain[PLAY_PHOTO][None]), ("with the card", play_vector), ("with the card, erased", apply_eraser(play_vector, play_eraser))]:
    best = (vector @ captions.T)[0].topk(3)
    print(f"  {label:22s}" + ", ".join(f"{class_names[index]} ({value:.3f})" for value, index in zip(best.values.tolist(), best.indices.tolist())))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">The photo shows: banana. The card says: bird.
  photo alone           banana (0.269), apple (0.265), potted plant (0.248)
  with the card         bird (0.286), apple (0.244), banana (0.238)
  with the card, erased banana (0.236), potted plant (0.231), apple (0.221)</pre>

</details>

## Summary of 3️⃣

- LEACE stopped CLIP from naming the printed word, and CLIP saw the photos again. The same eraser with wrong labels did neither.
- Deleting directions leaves a hole. LEACE fills it with the best guess from the rest, and normal photos stay readable.
- "CLIP no longer names the word" and "the word is gone" are two claims. A new reader on new cards separates them.
- What such a reader finds falls when the eraser gets more data, and rises when the reader does. Report both.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Erase a role inside GPT-2
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A role, a reader and an answer

You can stop after part 3️⃣ and come back later. This part asks what happens when a model has to go on working with an edited vector.
CLIP's photo vector went straight to the captions. Now we edit in the middle of GPT-2, and all later blocks run on what we leave them.

`At the station, Mary met John, and Mary handed a ticket to` should continue with ` John`. To get this right, GPT-2 has to know which of
the two people acts again. This is our concept, the **role**: is it the first person or the second one? You can't see it in the text of
one vector, so this time everything depends on readers and controls. ([1.4.1] Indirect Object Identification finds the attention heads that solve this task.)

We edit one vector of the residual stream per sentence, at one of two places:

- at the input of block 6, on the repeated name ("block 6, name");
- at the input of block 9, on the last token ("block 9, end").

And we measure four things: whether a new reader finds the role, whether GPT-2 still names the right person, and two kinds of damage:

- **A side task.** `Mary and John saw a book. Later, Mary picked up the` should continue with ` book`, whoever acts again. GPT-2 gets all of these right.
- **Ordinary text.** For the first 32 tokens of 100 documents from the Pile, we compare GPT-2's next-token distribution before and after
  the edit (KL divergence, in nats). Here we edit the middle token or the last one.

| Sentences | Number | What for |
| --- | ---: | --- |
| eraser | 512 | fit the erasers and the old reader |
| reader | 320 | fit a new reader on edited vectors |
| test | 288 | everything we report about the role |

No sentence frame occurs in two of these sets (some pairs of names do). All sentences are in `erasure_data.py`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from transformers import AutoModelForCausalLM, AutoTokenizer
from chapter11_representation_geometry.exercises.part4_concept_erasure import erasure_data as data

tokenizer = AutoTokenizer.from_pretrained(data.MODEL_ID, revision=data.REVISION)
tokenizer.pad_token, tokenizer.padding_side = tokenizer.eos_token, "left"
model = AutoModelForCausalLM.from_pretrained(data.MODEL_ID, revision=data.REVISION, dtype=t.float32, attn_implementation="eager").eval()
model.requires_grad_(False)
rows = {"eraser": data.prompt_rows("train"), "reader": data.prompt_rows("probe_train"), "test": data.prompt_rows("final"),
        "side task": data.prompt_rows("final", "object"), "ordinary text": data.pile_rows(tokenizer)}
caches = {name: data.capture_native(model, tokenizer, values, layers=(6, 9)) for name, values in rows.items()}
role_labels = {name: t.tensor([row["role"] for row in rows[name]]) for name in ["eraser", "reader", "test"]}
answer_ids = data.answer_token_ids(tokenizer, rows["eraser"])
targets = {name: t.tensor([answer_ids[row["answer"]] for row in rows[name]]) for name in ["test", "side task"]}
targets["ordinary text"] = t.tensor([row["answer_id"] for row in rows["ordinary text"]])  # the token that really comes next
for name in ["test", "side task"]:
    print(f"{name}: {rows[name][0]['prompt']} → {rows[name][0]['answer']}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Was it the role, or just the push?

LEACE moves some vectors a long way. If GPT-2 does worse afterwards, was it because the role is missing, or would any push of that size have done
the same? For a fair comparison we push each vector exactly as far as LEACE does, but in a random direction.

Take a fixed random unit vector $q$. Let $d_i$ be the distance that LEACE moves vector $x_i$, and $\mu$ the mean. The control is

$$x'_i=x_i-s_i\,d_i\,q,\qquad s_i=\begin{cases}+1&\text{if }(x_i-\mu)^Tq\ge 0\\-1&\text{otherwise.}\end{cases}$$

So each vector is pushed along $q$ towards the mean, as an eraser would do it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 8 — A random edit of the same size

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write `matched_random_edit(x, mean, direction, target_eraser)` from the formula above. `direction` is $q$, and `apply_eraser` tells you how far the target eraser moves each row.

<details>
<summary>Hint: the lengths are right on average, but not row by row</summary>

How many different distances are there: one for the whole batch, or one per row? Which `dim` does your norm run over?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def matched_random_edit(x: t.Tensor, mean: t.Tensor, direction: t.Tensor, target_eraser: dict) -> t.Tensor:
#     """Move each row as far as the target eraser does, but along one fixed random direction, towards the mean."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def matched_random_edit(x: t.Tensor, mean: t.Tensor, direction: t.Tensor, target_eraser: dict) -> t.Tensor:
    """Move each row as far as the target eraser does, but along one fixed random direction, towards the mean."""
    length = (apply_eraser(x, target_eraser) - x).norm(dim=-1)
    sign = t.where((x - mean) @ direction >= 0, 1.0, -1.0)
    return x - (sign * length)[:, None] * direction
# END SOLUTION
# HIDE
# FILTERS: ~python
tests.test_matched_random_edit(SimpleNamespace(**globals()))
# END FILTERS
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next two cells are plumbing. `edit_and_run` replaces one vector per sentence, runs the remaining blocks, and compares GPT-2's output with what it says without the edit.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def compare_model_outputs(logits: t.Tensor, native_logits: t.Tensor, targets: t.Tensor) -> dict:
    """One value per row: is the edited answer right, was the native answer right, and how far the distribution moved."""
    log_p, log_q = logits.log_softmax(-1), native_logits.log_softmax(-1)
    return dict(correct=logits.argmax(-1) == targets, native_correct=native_logits.argmax(-1) == targets,
                kl_from_native=(log_q.exp() * (log_q - log_p)).sum(-1))

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def average(batches: list) -> dict:
    return {key: float(t.cat([batch[key] for batch in batches]).double().mean()) for key in batches[0]}


@t.no_grad()
def edit_and_run(task: str, site: tuple, edit) -> dict:
    """Replace the vector at `site` by `edit` of it in every sentence of `task`, and run the rest of GPT-2."""
    cache, batches = caches[task], []
    edited = edit(cache.activations(*site).double()).float()
    for indices in t.arange(len(edited)).split(24):
        logits = data.continue_native(model, cache, site[0], indices, edited[indices], site[1])
        batches.append(compare_model_outputs(logits, cache.logits[indices], targets[task][indices]))
    return average(batches)


def new_role_reader(x_reader: t.Tensor, x_test: t.Tensor) -> dict:
    """Fit a reader on the reader sentences and score it on the test sentences."""
    return evaluate_binary_probe(x_test, role_labels["test"], fit_binary_probe(x_reader, role_labels["reader"], l2=data.PROBE_L2, steps=data.PROBE_STEPS))


def vectors_with_edits(task: str, site: tuple, erasers: dict) -> t.Tensor:
    """The vectors that reach `site` when `erasers` (keyed by site) are applied before it. The quiz and the bonus need this."""
    before = {place: (lambda x, e=eraser: apply_eraser(x, e)) for place, eraser in erasers.items()}
    return data.forward_with_edits(model, caches[task], t.arange(len(rows[task])), before, capture=(site,), logits=False)[1][site].double()


def as_far_as(x: t.Tensor, eraser: dict, target_eraser: dict) -> t.Tensor:
    """Move each row the way `eraser` moves it, but as far as `target_eraser` does."""
    move, target = apply_eraser(x, eraser) - x, apply_eraser(x, target_eraser) - x
    return x + move / move.norm(dim=-1, keepdim=True) * target.norm(dim=-1, keepdim=True)


SITE_NAMES = {(6, "subject"): "block 6, name", (9, "end"): "block 9, end"}
RANDOM, MIXED, MIXED_DRAWS = "Random, as far as LEACE", "Roles mixed up, as far as LEACE", 8
vectors = {name: {site: caches[name].activations(*site).double() for site in SITE_NAMES} for name in ["eraser", "reader", "test"]}
role_columns = F.one_hot(role_labels["eraser"], 2).double()
old_readers, role_erasers, edits = {}, {}, {}
for number, site in enumerate(SITE_NAMES):
    x = vectors["eraser"][site]
    old_readers[site] = fit_binary_probe(x, role_labels["eraser"], l2=data.PROBE_L2, steps=data.PROBE_STEPS)
    unit = (old_readers[site]["coefficient"] / old_readers[site]["coefficient"].norm())[:, None]
    role_erasers[site] = {"No edit": no_edit(x), "Old reader's direction": dict(mean=x.mean(0), left=unit, right=unit.T, rank=1),
                          "Orthogonal removal": fit_orthogonal_eraser(x, role_columns), "LEACE": fit_leace(x, role_columns),
                          "LEACE, shrinkage .01": fit_leace(x, role_columns, shrinkage=data.SHRINKAGE)}
    edits[site] = {name: [lambda x, e=eraser: apply_eraser(x, e)] for name, eraser in role_erasers[site].items()}
    leace = role_erasers[site]["LEACE"]
    for draw in range(data.RANDOM_DRAWS):
        q = t.randn(x.shape[1], generator=t.Generator().manual_seed(data.RANDOM_SEED_STARTS[number] + draw), dtype=t.float64)
        edits[site].setdefault(RANDOM, []).append(lambda x, q=q / q.norm(), e=leace: matched_random_edit(x, e["mean"], q, e))
    for draw in range(MIXED_DRAWS):
        order = t.randperm(len(x), generator=t.Generator().manual_seed(draw))
        edits[site].setdefault(MIXED, []).append(lambda x, mixed=fit_leace(x, role_columns[order]), e=leace: as_far_as(x, mixed, e))
    rank = role_erasers[site]["LEACE"]["covariance_rank"]
    print(f"{SITE_NAMES[site]}: {len(x)} sentences in {x.shape[1]} dimensions, so the covariance has rank {rank}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
With 512 sentences in 768 dimensions, more than a third of the directions have no variance at all, and many others have very little. In
those, LEACE's whitening can turn a small difference in a new sentence into a large move. That is why we also run LEACE with a
shrinkage of 0.01. It still makes the class means equal, but it is careful with directions of little variance.

A random push controls for the *size* of the edit. A second control asks whether the *role* matters: we fit LEACE on the same vectors, but
deal out the role labels at random. This eraser knows nothing about the role. On its own it would move the vectors much further than the
real one, so we keep its directions and move each vector exactly as far as LEACE does.

**Make a prediction first:** for each of the two places, will a new reader find the role after LEACE? Will GPT-2 still name the right
person? And will LEACE do more damage than both controls?

The next cell runs every edit at both places, with 16 random directions and 8 mixed-up labelings. It takes about three minutes without a GPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

results = {site: {} for site in SITE_NAMES}
for site in SITE_NAMES:
    for name, versions in edits[site].items():
        for edit in versions:
            reader = new_role_reader(edit(vectors["reader"][site]), edit(vectors["test"][site]))
            outputs = {task: edit_and_run(task, site, edit) for task in targets}
            results[site].setdefault(name, []).append({
                "new reader: accuracy": reader["accuracy"], "new reader: log loss": reader["log_loss"], "GPT-2 names the right person": outputs["test"]["correct"],
                "side task right": outputs["side task"]["correct"], "ordinary text: KL (nats)": outputs["ordinary text"]["kl_from_native"]})
    print("finished", SITE_NAMES[site])

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

labels_and_colors = {"No edit": "#8a9eb2", "Old reader's direction": "#9d73a8", "Orthogonal removal": "#487d9b", "LEACE": "#bf4c28", RANDOM: "#93593d",
                     MIXED: "#6b8f71", "LEACE, shrinkage .01": "#d69a39"}
guesses = {"new reader: accuracy": 0.5, "new reader: log loss": math.log(2)}
fig, axes = plt.subplots(5, 2, figsize=(12, 13), constrained_layout=True)
for column, site in enumerate(SITE_NAMES):
    for ax, measure in zip(axes[:, column], results[site]["No edit"][0]):
        for place, (name, color) in enumerate(labels_and_colors.items()):
            values = [run[measure] for run in results[site][name]]
            if len(values) == 1:
                ax.bar(place, values[0], width=0.6, color=color)
            else:
                ax.scatter(place + np.linspace(-0.2, 0.2, len(values)), values, color=color, s=14)
                ax.plot([place - 0.3, place + 0.3], [np.median(values)] * 2, color="#182c3a", linewidth=1.5)
        ax.axhline(guesses.get(measure, results[site]["No edit"][0][measure]), color="#182c3a", linestyle="--", linewidth=1)
        ax.set_xticks(range(len(labels_and_colors)), [name.replace(", ", ",\n") for name in labels_and_colors] if ax is axes[-1, column] else [""] * len(labels_and_colors),
                      rotation=30, ha="right", fontsize=9)
        ax.set(ylabel=measure, title=SITE_NAMES[site] if ax is axes[0, column] else "")
        if "loss" not in measure and "KL" not in measure:
            ax.set_ylim(0, 1.05)
fig.savefig(assets_dir / "erasure_scorecard.png", dpi=160)
plt.show()
for site in SITE_NAMES:
    edit = edits[site]["LEACE"][0]
    old = evaluate_binary_probe(edit(vectors["test"][site]), role_labels["test"], old_readers[site])["accuracy"]
    left = {name: float(centered_statistics(edit(vectors[name][site]), F.one_hot(role_labels[name], 2).double())["cross_covariance"].norm()) for name in ["eraser", "test"]}
    print(f"{SITE_NAMES[site]}, after LEACE: the old reader is right on {old:.1%} of the test sentences, a new one on {results[site]['LEACE'][0]['new reader: accuracy']:.1%}. "
          f"Cross-covariance: {left['eraser']:.0e} on the eraser's sentences, {left['test']:.1f} on the test sentences.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_scorecard.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The dashed line is a blind guess in the two upper rows, and GPT-2 without an edit below. Each control has one dot per draw and a line at the median.

**Question:** look at block 6. Did LEACE erase the role there? And GPT-2 names the right person less often after LEACE than after any random push. Is that because the role is missing?

<details>
<summary>Answer</summary>

LEACE didn't erase it. A new reader still finds the role on 99.3% of the test sentences. The old reader fell to 36%, so testing only the old one would have fooled you again.

Now the damage. GPT-2 names the right person on 79.2% of the sentences after LEACE, against 90.3% without an edit. After random pushes of the same size it is 85.4% to 90.3%, and after erasers with mixed-up roles of the same size 85.4% to 91.3%.

LEACE does worse than all 24 of them. So neither the size of the edit nor the fitting explains the damage: GPT-2 uses something that LEACE takes out here. Whether that is the role, or something else in the same direction, this experiment can't say.

(The size matters a lot. At their own length, the erasers with mixed-up roles move the vectors 8 to 18 times as far as LEACE, and GPT-2 is right on only 40% to 71%. Next to those, LEACE would have looked harmless.)

</details>

## Right on half of the sentences

At block 9 a new reader is right on exactly 50.0% of the sentences. The role has two values, so that is what you get if the role is gone.
But the reader's loss is 5.2, and the best constant guess has 0.69. Neither number says what the reader does on a single sentence.

**Make a prediction first:** the reader gives each of the 288 test sentences one number, and says "the second person" if it is above 0. Half of
the sentences have the first person, half the second. Sketch the numbers as a histogram, with one color for each role.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

site = (9, "end")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), constrained_layout=True)
for ax, name in zip(axes, ["No edit", "LEACE"]):
    x_reader, x_test = (edits[site][name][0](vectors[split][site]) for split in ["reader", "test"])

    def outputs_and_order(labels):
        """The outputs of a new reader on the test sentences, and the share of (first, second) pairs that they put in the right order."""
        reader = fit_binary_probe(x_reader, labels, l2=data.PROBE_L2, steps=data.PROBE_STEPS)
        outputs = x_test @ reader["coefficient"] + reader["intercept"]
        first, second = (outputs[role_labels["test"] == role] for role in (0, 1))
        return outputs, float((second[:, None] > first).double().mean())

    outputs, order = outputs_and_order(role_labels["reader"])
    mixed_up = [outputs_and_order(role_labels["reader"][t.randperm(len(x_reader), generator=t.Generator().manual_seed(draw))])[1] for draw in range(20)]
    is_second = role_labels["test"].bool()
    best = max(float(((outputs > threshold) == is_second).double().mean()) for threshold in outputs)
    print(f"{name}: the reader says 'second person' on {(outputs > 0).double().mean():.1%} of the sentences. With the best threshold it would be right on {best:.1%}.\n"
          f"  Pairs in the right order: {order:.2%}. 20 readers that learned mixed-up roles: {min(mixed_up):.0%} to {max(mixed_up):.0%}.")
    for role, (label, color) in enumerate([("the first person acts again", "#487d9b"), ("the second person acts again", "#d69a39")]):
        ax.hist(outputs[role_labels["test"] == role], bins=np.linspace(-36, 36, 49), color=color, alpha=0.75, label=label)
    ax.axvline(0, color="#182c3a", linestyle="--", linewidth=1)
    ax.set(title=f"{name}: right on {((outputs > 0) == role_labels['test'].bool()).double().mean():.1%}", xlabel="output of a new reader at block 9", ylabel="sentences")
axes[1].legend(fontsize=9, loc="upper right")
fig.savefig(assets_dir / "erasure_block9_outputs.png", dpi=160)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_block9_outputs.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">No edit: the reader says 'second person' on 31.9% of the sentences. With the best threshold it would be right on 100.0%.
  Pairs in the right order: 100.00%. 20 readers that learned mixed-up roles: 28% to 75%.
LEACE: the reader says 'second person' on 0.0% of the sentences. With the best threshold it would be right on 99.3%.
  Pairs in the right order: 99.95%. 20 readers that learned mixed-up roles: 28% to 74%.</pre>

</details>

**Question:** is the role gone from block 9?

<details>
<summary>Answer</summary>

No. The reader says "the first person" every single time, and that is right on half of the sentences. But look at the two heaps: they hardly overlap. Take one sentence of each kind, and in 99.95% of all such pairs the second person gets the higher number. The role is there, and this very reader has found its direction. What is off is the threshold.

With the best one it would be right on 99.3% of the sentences. The test sentences have other frames than the ones it learned from, and that shifts all outputs to the left. Without an edit you see a milder version of the same shift.

Readers that learned mixed-up roles put 28% to 74% of the pairs in the right order, so 99.95% doesn't come for free.

So 50% can mean two things: there is nothing to read, or the reader's threshold is in the wrong place. The accuracy can't tell them apart, and the loss can't either: a reader that ignores the sentence but is very sure of itself has a high loss too. Look at the outputs.

</details>

**Question:** and how much does the edit at block 9 cost?

<details>
<summary>Answer</summary>

A lot. GPT-2 gets only 69 of 384 side-task sentences right, or 18% (all 384 without an edit). That is worse than after every one of the 16 random pushes of the same size (26% to 80%), so the size alone doesn't explain it.

But two of the eight erasers with mixed-up roles do even more damage (8% and 14%). So an edit that was fitted to these vectors can wreck the side task without knowing anything about the role, and we can't blame the role. Ordinary text moves by 1.2 nats, as it does after both controls (0.9 to 1.7).

**With shrinkage** the push is much smaller. The side task survives, and ordinary text moves by 0.01 nats.

</details>

## Summary of 4️⃣

- An eraser can stop the old reader and leave the role readable for a new one, here at 99%.
- A new reader at 50% doesn't prove that the concept is gone either. Look at its outputs before you believe it.
- A random push controls for the size of an edit. Mixed-up labels control for the fitting, if you give them the same size. Only damage beyond both can be about the concept.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ What can you claim?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
You have fitted erasers on four points, on 1,000 photos and inside GPT-2. Each experiment supports one kind of sentence, and none
of them supports "the concept is gone".

| You may write | because | and that doesn't say |
|---|---|---|
| "The old reader fails." | On the four points its loss rose to that of a guess. | that a new reader fails. In GPT-2 a new one was right on 99.3%. |
| "On the cards that LEACE was fitted on, no linear reader has a lower loss than the best constant guess." | Their class means are equal. | anything about accuracy, nonlinear readers or new cards. |
| "CLIP no longer names the printed word, and it was the labels that did it." | 0.3% of new cards after LEACE, 69.5% after the same eraser with mixed-up words. | that the word has left the vector. |
| "A linear reader with 1,000 photos finds the word on 46.9% of new cards." | The table with two knobs. With one card size for all words it was 46.3%. | that this is all that is left. A reader with more data may find more. |
| "At block 6, GPT-2's answer uses something that LEACE takes out." | LEACE did worse than 16 random pushes and 8 erasers with mixed-up roles, all of the same size. | that it is the role. And at block 9, mixed-up roles did as much damage. |

So when someone tells you that a concept has been erased, ask: who tried to read it, how much data did they have, did they learn from
data that the eraser hadn't seen, what did their outputs look like, and what else broke?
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
You've derived LEACE, sent in new readers, erased a word from CLIP and a role inside GPT-2. We ran five more experiments, each changing
one thing, and we haven't shown you any of them. Before you see them, predict them.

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

**Scoring.** An interval question gives full points for the right interval and nothing for any other. A ranking gives a
point for each pair of runs you order correctly. The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

## Q1. No coupling &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 1 point

**From the lesson.** In the play cell of part 1️⃣ (`SIDE_SCALE, COUPLING = 2.0, 1.5`) the second coordinate is $\text{COUPLING}\cdot U+Z$, so the first coordinate predicts a part of it. LEACE kept that part, and moved the points less than orthogonal removal did.

**This question changes.** The second coordinate no longer depends on $U$.

```diff
- SIDE_SCALE, COUPLING = 2.0, 1.5
+ SIDE_SCALE, COUPLING = 2.0, 0.0
```

Does LEACE still move the points less than orthogonal removal? Answer `yes` or `no`.

## Q2. One card per photo &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** LEACE was fitted on 800 photos with four cards each. Afterwards a new reader with 1,000 photos still found the word on 46.9% of the new cards.

**This question changes.** The eraser still gets 800 photos, but only the first card of each. The reader keeps all four cards of its 1,000 photos, and is tested on all four cards of new photos.

```diff
- fit_leace(cards of 800 photos, 4 per photo)
+ fit_leace(cards of 800 photos, 1 per photo)
```

The share of new cards on which the reader finds the word is:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.55 | 0.55 to 0.7 | 0.7 to 0.85 | 0.85 to 0.97 | 0.97 or more |

## Q3. Block 9, on the name &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At block 9 on the *last* token, GPT-2 named the right person on 86.1% of the sentences after orthogonal removal, 74.3% after LEACE and 79.5% after LEACE with shrinkage (90.3% without an edit).

**This question changes.** You fit and apply the same three erasers at the input of block 9 on the *repeated name*.

```diff
- site = (9, "end")
+ site = (9, "subject")
```

Rank how often GPT-2 names the right person after **A** orthogonal removal, **B** LEACE and **C** LEACE with shrinkage, from lowest to highest. Write ties, for runs within 0.03 of each other, with `=`. For example `B < A = C`.

## Q4. An eraser that only knows there is a card &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In CLIP, the labels said *which* word is on the card. CLIP named the object on 24% of the cards without an edit, and on 80% after LEACE.

**This question changes.** You fit LEACE on normal photos and cards together. The label only says *whether* there is a card.

```diff
- fit_leace(cards, one_hot(which word))                    # 80 columns
+ fit_leace(photos_and_cards, one_hot(card or no card))    # 2 columns
```

On the cards of new photos, CLIP names the object on a share of:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.4 | 0.4 to 0.6 | 0.6 to 0.75 | 0.75 or more |

## Q5. Both places at once &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** After LEACE at block 9 alone, on the last token, a new reader was right on half of the sentences, with a log loss of 5.205 (a blind guess has 0.693).

**This question changes.** You edit both places in the same forward pass, with the two erasers from the lesson. Each was fitted on vectors that nobody had edited. The new reader at block 9 is fitted on sentences that carry both edits.

```diff
- edits = {(9, "end"): erase_at_9}
+ edits = {(6, "subject"): erase_at_6, (9, "end"): erase_at_9}
```

The new reader's log loss at block 9 is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 2 | 2 to 4 | 4 to 5 | 5 to 7 | 7 or more |

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1": "",  # "yes" or "no"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # e.g. "A < B < C"
    "Q4": "",
    "Q5": "",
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
        "Q1": Word("no", points=1, choices=("yes", "no")),
        "Q2": Interval("d", points=3),
        "Q3": Ranking("B = A = C"),
        "Q4": Interval("b", points=3),
        "Q5": Interval("c", points=3),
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

**Answer.** no. Both move every point by the same amount, 1.000 in mean squared distance.

Without coupling the points are $(U, Z)$. The second coordinate *is* the concept, and nothing in the first one predicts it. LEACE fills the hole with the best guess from the rest, and here the best guess is the mean, which is what orthogonal removal leaves as well. LEACE saves you something only if the rest can predict a part of what you delete.
</details>

<details>
<summary>Reveal Q2</summary>

**Answer.** d, 0.934.

The reader finds the word on **93.4%** of the new cards. That is about as much as with an eraser that got 200 photos with four cards each
(91.0% in the table), and both erasers saw 800 cards. A good mental model says: "the eraser estimates one direction per word, so what counts first is how many cards it has seen with each word". One such pair of numbers doesn't show that a second card on an old photo is worth exactly as much as a new photo.

If you chose a, you counted photos instead of cards. If you chose e, you expected as much as without an edit (99.9%), but even 800 cards take something away.
</details>

<details>
<summary>Reveal Q3</summary>

**Answer.** B = A = C.

GPT-2 names the right person on **0.899** of the sentences after orthogonal removal, **0.882** after LEACE and **0.903** after LEACE with shrinkage, against 0.903 without an edit. All three are within 0.03 of each other. On the last token the same three erasers cost 4.2, 16.0 and 10.8 points.

Where you erase matters more here than how. By block 9, an edit on the name hardly changes the answer any more. That fits with [1.4.1], where the attention heads that carry the name's information to the last token sit before block 9. We didn't test that here.
</details>

<details>
<summary>Reveal Q4</summary>

**Answer.** b, 0.235.

CLIP names the object on **23.5%** of the cards (20.3% to 27.0% in the five groups), just as without an edit, and the printed word on 73.7%.

An eraser removes what its labels name. These labels say "card or no card", so LEACE deletes a single direction, the one that separates cards from normal photos. *Which* word is on the card isn't in the labels, so it stays and keeps winning. A good mental model says: "an eraser only knows the question that its labels answer".

If you chose d or e, you probably thought of the card as one thing that is erased as a whole.
</details>

<details>
<summary>Reveal Q5</summary>

**Answer.** c, 4.477.

With both edits the new reader's log loss is **4.477** at an accuracy of 0.503, against 5.205 and 0.500 with block 9 alone. So the second edit changes little: the reader's threshold is still far off. The eraser at block 9 was fitted on vectors that the model no longer produces once block 6 is edited. The Bonus fits it afterwards, in sequence.
</details>

## The key runs

The next cell runs all five experiments, checks them against the key above, and draws them. It takes about ten seconds without a GPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES = {"Q2": [0.55, 0.7, 0.85, 0.97], "Q4": [0.1, 0.4, 0.6, 0.75], "Q5": [2, 4, 5, 7]}
key_runs = {}

# Q1: without coupling, the second coordinate is the concept itself.
no_coupling = t.stack((side_grid, play_concept), 1)
moves = [float((apply_eraser(no_coupling, fit(no_coupling, play_concept[:, None])) - no_coupling).square().sum(1).mean()) for fit in (fit_leace, fit_orthogonal_eraser)]
print(f"Q1: mean squared move {moves[0]:.3f} (LEACE), {moves[1]:.3f} (orthogonal removal)")

# Q2: the eraser sees only the first card of each of its 800 photos.
one_card = []
for fit_ids, test_ids in splits:
    eraser = fit_leace(carded[fit_ids, 0], F.one_hot(card_words[fit_ids, 0], len(class_names)).double())
    one_card.append(send_in_a_reader(eraser, test_ids, reader_order)["accuracy"])
key_runs["Q2"] = np.mean(one_card)
print(f"Q2: the reader finds the word on {key_runs['Q2']:.3f} of the new cards (five groups: {min(one_card):.3f} to {max(one_card):.3f})")

# Q3: the three erasers at block 9 on the repeated name.
name_site = (9, "subject")
x = caches["eraser"].activations(*name_site).double()
three = {"A": fit_orthogonal_eraser(x, role_columns), "B": fit_leace(x, role_columns), "C": fit_leace(x, role_columns, shrinkage=data.SHRINKAGE)}
q3 = {name: edit_and_run("test", name_site, lambda x: apply_eraser(x, eraser))["correct"] for name, eraser in three.items()}
print("Q3:", {name: round(value, 4) for name, value in q3.items()}, f"without an edit {results[(9, 'end')]['No edit'][0]['GPT-2 names the right person']:.4f}")

# Q4: LEACE for "is there a card?", fitted on normal photos and cards together.
objects, card_words_named = [], []
for fit_ids, test_ids in splits:
    x = t.cat([plain[fit_ids], carded[fit_ids].flatten(0, 1)])
    has_card = (t.arange(len(x)) >= len(fit_ids)).long()
    rows_of_cards = apply_eraser(carded[test_ids].flatten(0, 1), fit_leace(x, F.one_hot(has_card, 2).double()))
    answer = clip_answer(rows_of_cards).reshape(-1, CARDS)
    objects.append(float((answer == photo_class[test_ids][:, None]).double().mean()))
    card_words_named.append(float((answer == card_words[test_ids]).double().mean()))
key_runs["Q4"] = np.mean(objects)
print(f"Q4: CLIP names the object on {key_runs['Q4']:.3f} of the cards (five groups: {min(objects):.3f} to {max(objects):.3f}), the word on {np.mean(card_words_named):.3f}")

# Q5: both erasers in one forward pass.
name6, end9 = SITE_NAMES
both = [apply_eraser(vectors_with_edits(task, end9, {name6: role_erasers[name6]["LEACE"]}), role_erasers[end9]["LEACE"]) for task in ["reader", "test"]]
q5 = new_role_reader(*both)
key_runs["Q5"] = q5["log_loss"]
print(f"Q5: log loss {q5['log_loss']:.3f}, accuracy {q5['accuracy']:.3f}")

assert quiz.questions["Q1"].key == ("yes" if moves[0] < moves[1] - 1e-6 else "no")
for name, edges in EDGES.items():
    assert letter(key_runs[name], edges) == quiz.questions[name].key, (name, key_runs[name])
measured = Ranking.from_values(q3, eps=0.03)
assert measured.grade(quiz.questions["Q3"].key_text)[0] == measured.out_of, q3  # every pair of runs agrees with the written key
print("The written key matches these runs.")

LESSON_RUNS = {"Q2": [("4 cards", np.mean(found[800, 1000]))], "Q4": [(label, np.mean([shares[name]["object"] for shares in clip_shares])) for label, name in [("no edit", "No edit"), ("LEACE", "LEACE")]],
               "Q5": [("block 9 alone", results[end9]["LEACE"][0]["new reader: log loss"]), ("guess", math.log(2))]}
fig, axes = plt.subplots(1, 3, figsize=(15, 2.8), constrained_layout=True)
for ax, (name, edges) in zip(axes, EDGES.items()):
    right = 9 if name == "Q5" else 1
    for option, start, end in zip("abcde", [0, *edges], [*edges, right]):
        ax.axvline(end, color="#adb5bd", lw=0.8)
        ax.text((start + end) / 2, 0.88, option, ha="center", color="#6c757d", fontsize=10)
    for label, value in LESSON_RUNS[name]:
        ax.plot([value], [0.35], "D", color="#6c757d", ms=7)
        ax.annotate(label, (value, 0.35), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=9, color="#6c757d")
    ax.plot([key_runs[name]], [0.6], "o", color="#c1121f", ms=10)
    ax.set(title=f"{name}: {key_runs[name]:.3f} ({letter(key_runs[name], edges)})", xlim=(0, right), ylim=(0, 1), yticks=[])
fig.savefig(assets_dir / "erasure_quiz_runs.png", dpi=160)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/erasure_quiz_runs.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

Each panel is one question. The vertical lines are the edges of the five intervals. The red dot is the new run, and the grey diamonds are runs from the lesson.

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
## Erase the role at both places, one after the other

In the quiz's last question, each eraser was fitted on vectors that nobody had edited. But once block 6 is edited, different vectors
reach block 9, and the second eraser was fitted on something that the model no longer produces. The LEACE paper's *concept scrubbing* fits each
later eraser after the earlier ones are in place.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 9 — Fit the erasers in sequence

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write `fit_sequential_erasers(sites, z, incoming, **fit_kwargs)`. The sites come in block order. `incoming(site, erasers_so_far)` returns the
vectors that reach `site` when all erasers in the list `erasers_so_far` are applied before it. Fit one LEACE per site, pass `fit_kwargs` on to `fit_leace`, and return the list of erasers.

<details>
<summary>Hint: "should get the 2 earlier erasers, and got 1"</summary>

What does the third site need to know about the first one?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_sequential_erasers(sites: list, z: t.Tensor, incoming, **fit_kwargs) -> list:
#     """One LEACE eraser per site, in block order, each fitted on activations that already carry the earlier edits."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_sequential_erasers(sites: list, z: t.Tensor, incoming, **fit_kwargs) -> list:
    """One LEACE eraser per site, in block order, each fitted on activations that already carry the earlier edits."""
    erasers = []
    for site in sites:
        erasers.append(fit_leace(incoming(site, erasers), z, **fit_kwargs))
    return erasers
# END SOLUTION
# HIDE
# FILTERS: ~python
tests.test_sequential_scrubbing(SimpleNamespace(**globals()))
# END FILTERS
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

@t.no_grad()
def run_with_erasers(task: str, erasers: dict) -> dict:
    """GPT-2's answers when several erasers act in one forward pass."""
    batches, acting = [], {place: (lambda x, e=eraser: apply_eraser(x, e)) for place, eraser in erasers.items()}
    for indices in t.arange(len(rows[task])).split(24):
        logits, _ = data.forward_with_edits(model, caches[task], indices, acting)
        batches.append(compare_model_outputs(logits, caches[task].logits[indices], targets[task][indices]))
    return average(batches)


first_site, second_site = SITE_NAMES
in_sequence = fit_sequential_erasers([first_site, second_site], role_columns, lambda site, erasers: vectors_with_edits("eraser", site, dict(zip(SITE_NAMES, erasers))))
setups = {"block 9 only": {second_site: role_erasers[second_site]["LEACE"]},
          "both, fitted on untouched vectors": {site: role_erasers[site]["LEACE"] for site in SITE_NAMES},
          "both, fitted in sequence": dict(zip(SITE_NAMES, in_sequence))}
print(f"{'':36s}{'reader right':>13s}{'reader loss':>13s}{'GPT-2 right':>13s}{'KL on text':>12s}")
for name, erasers in setups.items():
    earlier = {site: eraser for site, eraser in erasers.items() if site != second_site}
    reader = new_role_reader(*[apply_eraser(vectors_with_edits(task, second_site, earlier), erasers[second_site]) for task in ["reader", "test"]])
    print(f"{name:36s}{reader['accuracy']:13.3f}{reader['log_loss']:13.3f}{run_with_erasers('test', erasers)['correct']:13.3f}{run_with_erasers('ordinary text', erasers)['kl_from_native']:12.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                                     reader right  reader loss  GPT-2 right  KL on text
block 9 only                                0.500        5.205        0.743       1.212
both, fitted on untouched vectors           0.503        4.477        0.729       1.222
both, fitted in sequence                    0.535        2.936        0.771       0.283</pre>

</details>

Fitted in sequence, the two erasers do much less damage: ordinary text moves by 0.28 nats instead of 1.22, and GPT-2 names the right
person on 77.1% of the sentences instead of 72.9%. The new reader's log loss falls from 4.5 to 2.9, and it is still right on only about half of the
sentences. The paper does this at every layer. This is one pair of places and one fit, so don't read it as a general ranking.

## How we got to the CLIP experiment

Results look tidier in a lesson than they were on the way. This one took two tests, and three different controls whose labels are wrong. They are easy to mix up:

- **Words mixed up**, the control of part 3️⃣: each card gets the word of the card before it on the same photo. Every label is wrong.
- **Shuffled over all cards**, in our first test: the words of all cards are dealt out again at random.
- **Shuffled within each photo**, which we chose after the first control had failed: the eight words of a photo are dealt out again among its cards. About one label in eight stays right.

Before the first test we had written down limits. Orthogonal removal missed one of them in two of five groups: it lowered the word's share
even with words shuffled over all cards. It then failed the control within each photo as well, in four of five groups. So we make no claim about it.

Then we asked about LEACE alone, on 1,000 new photos with eight cards each. We fixed five limits before the download, and all five held:

- CLIP names the word on at most 5% of the photos in every group: it was at most 0.5%.
- LEACE brings back at least twice as many of the fooled photos as the best of 20 erasers with words shuffled within each photo: 66% to 81%, against 9% to 19%.
- Normal photos lose at most 3 points on average and 6 in any group: 1.3 and 4.0.
- A new reader finds the word on 4% to 30% of the cards: 13.9%. (It had 100 photos to learn from, so you know what to make of that number. And don't compare it with the 20.6% of part 3️⃣: here the eraser and the reader both had eight cards per photo.)
- The eraser from the first 1,000 photos works on the new ones: the word on 0.2%, normal photos lose 2.1 points.

SigLIP met the same limits. The table with two knobs and the cards of one size came later, after reviews of this lesson, and no limits were set for them in advance.

## Reading

- [Belrose et al., *LEACE: Perfect linear concept erasure in closed form*](https://proceedings.neurips.cc/paper_files/paper/2023/file/d066d21c619d0a78c5b557fa3291a8f4-Paper-Conference.pdf):
Theorems 3.1 to 4.3 for the guarantee, Appendix E for data without variance in some directions, and the concept-scrubbing experiments.
- [The authors' code](https://github.com/EleutherAI/concept-erasure/tree/9f51753821316a1edacf78b52b464ab26d40e60a), at the commit that we compared with.
- [Goh et al., *Multimodal Neurons in Artificial Neural Networks*](https://distill.pub/2021/multimodal-neurons/): where typographic attacks on CLIP were first described.
- [Materzyńska et al., *Disentangling visual and written concepts in CLIP*](https://arxiv.org/abs/2206.07835): learns an orthogonal projection that separates printed words from
pictures. Compare it with part 3️⃣, where orthogonal removal ruined normal photos.

## What this lesson doesn't show

- **Only the words that the eraser was taught.** In a separate run we fitted LEACE on 60 of the 80 words. The other 20 still won on 44% of the cards (71% without an edit). So this eraser removes a list of words, not printed text in general.
- **One kind of card.** CLIP ViT-B/32, one font, one size, a white card in the middle of the photo. A word on a shop sign may be stored differently.
- **Linear readers only.** We never sent in a nonlinear reader. It could find more than 1,000 photos' worth of ridge regression did.
- **Two concepts.** A printed word and the role of a repeated name. Neither is what people usually want to erase, such as a person's perceived sex or age, where the labels themselves are contested.
- **Two places in GPT-2.** Erasing at every layer and every position, as the paper's concept scrubbing does, is a much stronger intervention.
- **One side task and 100 short texts.** They catch some damage, not all of it.
- **Sixteen random directions** describe our controls. They are not a confidence interval.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Photo credits</summary>

The photos come from [COCO](https://cocodataset.org), which collected them on Flickr. The licence is the one that COCO recorded; title and author are from the photo's Flickr page, read in December 2026.

| COCO photo | Title and author | Licence | Shown in |
|---|---|---|---|
| 285 | [Brown Bear II](https://www.flickr.com/photos/derek-john-lee/9138147604/) by Derek Lee | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) (Flickr now says: all rights reserved) | the four photos with and without a card |
| 6012 | [Fruit Logo](https://www.flickr.com/photos/erix/4281955635/) by erix! | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the four photos with and without a card; your eraser on two photos; eight photos with three answers each |
| 7991 | [Dwarf carrots](https://www.flickr.com/photos/sarahmstewart/5355551637/) by Sarah M Stewart | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the four photos with and without a card; your eraser on two photos; eight photos with three answers each |
| 10092 | [Bed netting](https://www.flickr.com/photos/gozamos/8710590452/) by gozamos | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | the four photos with and without a card; eight photos with three answers each |
| 12062 | [Mommy?](https://www.flickr.com/photos/-jvl-/9086068242/) by -JvL- | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | eight photos with three answers each |
| 13348 | [JAL 777](https://www.flickr.com/photos/39551170@N02/7733450942/) by Simon_sees | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | eight photos with three answers each |
| 14473 | [York 2013](https://www.flickr.com/photos/nickstone333/8607706408/) by nickstone333 | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) (Flickr now says: CC BY-NC 2.0) | eight photos with three answers each |
| 15746 | [Robot Fire Hydrant](https://www.flickr.com/photos/7577384@N04/3517907686/) by piddix | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | eight photos with three answers each |
| 18837 | [Council Truck](https://www.flickr.com/photos/mikecogh/8372455764/) by mikecogh | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | eight photos with three answers each |

**What we changed:**

- the four photos with and without a card: cut to the central square and made smaller; in the lower row we added a white card with a word.
- your eraser on two photos: cut to the central square and made smaller, with a white card and a word added.
- eight photos with three answers each: cut to the central square and made smaller, with a white card and a word added.

ShareAlike: our edited versions of 10092, 18837 are under the same licence, [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/).

</details>
'''
