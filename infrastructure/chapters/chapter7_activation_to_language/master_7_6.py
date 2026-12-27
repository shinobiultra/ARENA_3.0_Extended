# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "What do top excerpts leave open?", "icon": "1-circle-fill", "subtitle": "(20%)"},
    {"title": "Which experiment should you run next?", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "A language model runs the experiments", "icon": "3-circle-fill", "subtitle": "(25%)"},
    {"title": "What counts as good evidence?", "icon": "4-circle-fill", "subtitle": "(20%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(7%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(3%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [7.6] Automated Interpretability Agents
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
Here are four of the sentences on which one latent of a GPT-2 sparse autoencoder fires most strongly. The token where it fires is marked:

> … a female Aster alpinus, from Bar**an** …
>
> … and produced by Hanna-Bar**ber** …
>
> … around Ashenvale and Southern Bar**ren** …
>
> … during treatment using hyperbar**ic** …

What does it respond to? Endings of words? Endings that follow "bar"? Or anything at all that follows "bar"? All three explanations predict every one of these sentences.

Suppose you may look at six more things before you answer. What would help you most?

- **Six more top excerpts.** They show what the latent does in natural text. This is what the explainer in [7.2] reads.
- **Six experiments:** sentences that you make up, to see whether the latent still fires. But which six?
- **Six experiments chosen by an agent.** An **automated interpretability agent**, such as [MAIA](https://multimodal-interpretability.csail.mit.edu/maia/), is a language model with a tool: it proposes an experiment, reads
  the result, and goes on until it can explain the unit.

You'll build all three and try them on 59 latents of GPT-2 Small, with Qwen3-1.7B as the agent. Then you need a score that says which evidence was best. Which of the three would you bet on?

**In this section you will:**

- take top excerpts apart, and test their words and contexts separately;
- write a controller that picks the experiment on which the explanations disagree most;
- let a language model pick instead, and repair its tool;
- score each source of evidence with the same reader, and then put the score itself to the test.

**Prerequisites:** [7.2] Feature Verbalizers and [6.3] Feature Splitting, Absorption and Dashboards.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ What do top excerpts leave open?

You'll swap words and contexts between top excerpts.

> ##### Learning Objectives
>
> - Check that an experiment can say "yes" before you trust its "no"
> - Read a grid of edits as a claim about the latent

### 2️⃣ Which experiment should you run next?

You'll write a controller that picks the experiment on which the explanations disagree most.

> ##### Learning Objectives
>
> - Turn evidence into weights over competing explanations
> - Implement a controller that chooses the next experiment by disagreement

### 3️⃣ A language model runs the experiments

You'll replace the controller by a language model, see where its calls go, and repair its tool.

> ##### Learning Objectives
>
> - Implement the agent loop: prompt, parse, run, record
> - Separate choosing evidence from reading it
> - Repair an agent's tool

### 4️⃣ What counts as good evidence?

You'll give evidence from each source to one fixed reader, and then let a language model turn it into explanations.

> ##### Learning Objectives
>
> - Implement a score for evidence rather than for explanations
> - Ask of a score what it was allowed to know, and test your answer
> - Write a full comparison with its control

### 🎯 Held-out Quiz

Five runs you haven't seen, each a line or two away from something you ran.

### ☆ Bonus

Open questions, what this lesson doesn't show, and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Parts 1 and 2 run on a CPU. From Part 3 on you'll want a GPU: the notebook runs Qwen3-1.7B next to GPT-2 Small and allocates up to 6.5 GB of GPU memory. The whole notebook takes about 25 minutes on a laptop GPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import contextlib
import io
import itertools
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t

chapter = "chapter7_activation_to_language"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))

import part6_interpretability_agents.tests as tests
import part6_interpretability_agents.utils as utils

# Part 4 reuses the explainer and the score you built in [7.2] (importing it prints that lesson's quiz table, which we don't need)
with contextlib.redirect_stdout(io.StringIO()):
    import part2_feature_verbalizers.solutions as verbalizers

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ What do top excerpts leave open?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Our units are latents of the `gpt2-small-res-jb` sparse autoencoder at layer 8 of GPT-2 Small, the same family as in [7.2]. There, the explainer read a latent's **top excerpts**: the places in a large text sample where it fires
most.

Take one excerpt, and call the token where the latent fires the **word** and everything before it the **context**. An **edit** puts the word of one excerpt after the context of another, or after a context that has nothing to do
with the latent.

For every latent we've built a **grid** of such sentences out of its 7 strongest excerpts. The rows are their contexts, plus the unrelated `"He wrote the word"`. The columns are their words, plus the unrelated `" table"` and `"
quickly"` (a word that comes up twice gets one column). In each cell we measure the latent's activation on the last word, scaled so that 10 is the largest in 1,000 documents. The latent *fires* if that is at least 1.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

BUDGET = 6  # observations after the first excerpt
SIGMA = 0.7  # how large a miss the reader forgives (a miss is 1); you'll meet it in Part 2
FIRES = 1.0  # an activation of at least 1 out of 10 counts as firing

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

device = t.device("cuda" if t.cuda.is_available() else "cpu")
gpt2 = utils.load_gpt2(device)
sae8 = utils.load_sae(8, device)
pile = utils.load_pile_tokens(gpt2, 2000)
excerpt_tokens, score_tokens = pile[:1000], pile[1000:]

# 96 random latents. We used the middle 32 to choose `SIGMA`, `FIRES` and our prompts, so the results come from the other 64
shuffled_latents = utils.pick_latents(gpt2, sae8, excerpt_tokens, 96, seed=0)
candidate_grids = utils.build_edit_grids(gpt2, sae8, excerpt_tokens, shuffled_latents[:32] + shuffled_latents[64:])

grids = [g for g in candidate_grids if g.probe.acts[0, 0] >= 5]
print(f"{len(candidate_grids)} latents; {len(grids)} still fire (activation 5 or more) when their top excerpt is cut out of its document and run on its own")
print("strongest activation anywhere in the grids of the others:", sorted(round(float(g.probe.acts.max()), 1) for g in candidate_grids if g.probe.acts[0, 0] < 5))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
That was a **positive control**: before you trust an instrument's zeros, check that it can read something you know is there. 5 of the 64 latents no longer reach 5 on their own strongest excerpt once it's cut out of its document. We leave them out.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `one_edit_views`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Read three things off a grid, each with one activation per excerpt:

1. the activation on the **excerpt** itself: its own context with its own word;
2. the activation on the excerpt's **word after the unrelated context** `"He wrote the word"`;
3. the activation on the excerpt's **context followed by the unrelated word** `" table"`.

`grid.acts` has shape `(n_contexts, n_words)`. `grid.excerpt_cells` lists the excerpts as cell numbers, counted row by row: row `r` and column `c` make cell `r * n_words + c`. The unrelated context is row
`grid.n_excerpt_contexts`, and `" table"` is column `grid.n_excerpt_words`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def one_edit_views(grid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Activations on the excerpts, on their words after an unrelated context, and on their contexts before an unrelated word."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rows, columns = np.divmod(np.array(grid.excerpt_cells), grid.acts.shape[1])
    return grid.acts[rows, columns], grid.acts[grid.n_excerpt_contexts, columns], grid.acts[rows, grid.n_excerpt_words]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_one_edit_views(one_edit_views)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Turn each cell number into a row and a column first: which two operations undo `r * n_words + c`? NumPy can then pick one activation per excerpt if you index with a list of rows *and* a list of columns.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 59 latents, before and after one edit

The next figure shows your three views, with one row per latent and one column per excerpt. We sort the latents into groups by what the two edits do:

- **the word is enough**: at least half of its seven words still fire after `"He wrote the word"`;
- **the context is enough**: at least half of its seven contexts still fire when they end in `" table"`;
- **neither edit is enough**: all the others.

**Make a prediction first:** in the left panel nearly everything fires, since that is how excerpts are chosen. What share of the cells will fire in the other two? Which group will be the largest?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

views = np.array([one_edit_views(g.probe) for g in grids])  # (latent, view, excerpt)
rates = (views >= FIRES).mean(axis=2)
group = np.where((rates[:, 1] >= 0.5) & (rates[:, 1] >= rates[:, 2]), 0, np.where(rates[:, 2] >= 0.5, 1, 2))
row_order = np.lexsort((-views[:, 1:].mean(axis=(1, 2)), group))
GROUPS = ["the word is enough", "the context is enough", "neither is enough"]
sizes = [int((group == k).sum()) for k in range(3)]

fig, axes = plt.subplots(1, 3, figsize=(10.5, 7.4), sharey=True, layout="constrained")
for v, (ax, title) in enumerate(zip(axes, ["its 7 top excerpts", "the same words after\n“He wrote the word”", "the same contexts,\nthen “ table”"])):
    image = ax.imshow(views[row_order, v], cmap="Blues", vmin=0, vmax=10, aspect="auto", interpolation="nearest")
    ax.set(title=f"{title}\nfires on {(views[:, v] >= FIRES).mean():.0%} of cells", xlabel="excerpt", xticks=range(7), xticklabels=range(1, 8))
    for edge in np.cumsum(sizes)[:-1]:
        ax.axhline(edge - 0.5, color="#c8553d", lw=1.5)
axes[0].set_yticks(np.cumsum(sizes) - np.array(sizes) / 2 - 0.5, [f"{name}\n{size} latents" for name, size in zip(GROUPS, sizes)])
fig.colorbar(image, ax=axes, shrink=0.8, label="activation on the last word (0 to 10)")
fig.suptitle(f"On their top excerpts, {len(grids)} latents look the same. One edit tells them apart.")
plt.show()
for v, name in enumerate(["top excerpts", "words after an unrelated context", "contexts before an unrelated word"]):
    print(f"{name:>34}: fires on {(views[:, v] >= FIRES).mean():.0%} of cells")
print("groups:", dict(zip(GROUPS, sizes)), "| latents that pass both rules:", int((rates[:, 1:] >= 0.5).all(axis=1).sum()))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/one_edit.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** suppose you had read each latent's top excerpts and written "fires on these words". For how many of the 59 would you be wrong?

<details>
<summary>Answer</summary>

For 42 of them. After an unrelated context, only 17 latents still fire on at least half of their words. "Fires after these contexts" is worse: it holds for five.

For the other 37 neither edit is enough, and 26 of them don't fire in a single cell of the middle and right panels.

One unrelated word isn't all of them, though: latent 12862 fires in 6 of its 7 contexts when `" table"` follows, and in none when `" quickly"` does.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here are the full grids of eight latents. The orange boxes are the excerpts.

**Make a prediction first:** what does the grid look like if only the word matters? And if only the context does?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

fig, axes = plt.subplots(2, 4, figsize=(17, 9), layout="constrained")
for grid, ax in zip([grids[i] for i in [0, 47, 3, 48, 34, 14, 32, 51]], axes.flat):
    probe = grid.probe
    image = ax.imshow(probe.acts, cmap="Blues", vmin=0, vmax=10, aspect="auto")
    ax.set_xticks(range(len(probe.words)), [utils.tick(w, stop=10) for w in probe.words], rotation=50, ha="right", fontsize=8)
    ax.set_yticks(range(len(probe.contexts)), ["…" + utils.tick(c, start=-13) for c in probe.contexts], fontsize=8)
    for cell in probe.excerpt_cells:
        row, column = divmod(cell, len(probe.words))
        ax.add_patch(plt.Rectangle((column - 0.46, row - 0.46), 0.92, 0.92, fill=False, lw=1.6, color="#d18f00"))
    ax.axvline(probe.n_excerpt_words - 0.5, color="#c8553d", lw=1)
    ax.axhline(probe.n_excerpt_contexts - 0.5, color="#c8553d", lw=1)
    ax.set_title(f"latent {grid.latent}")
fig.suptitle("Every context (rows) with every word (columns). Orange boxes: the top excerpts. Right of / below the red lines: unrelated words and contexts")
fig.colorbar(image, ax=axes, shrink=0.8, label="activation on the last word (0 to 10)")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/fingerprints.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** find a latent that needs only the word, one that needs only the context, and one that needs both. What does each respond to?

<details>
<summary>Answer</summary>

- **Only the word: full columns.** 19344 fires on `" *"` in every context, and 6699 on five US states.
- **Only the context: full rows.** In most of its contexts, 17010 fires on any word, `" table"` included.
- **Both: a block that stops at the red line.** The words can be exchanged, but they need a context like those in the excerpts. That's 11476 from the introduction, and 15219, which responds to the second half of a long number.
- **Both, and pickier: little outside the boxes.** 11108 fires on `"Or at" + " least"` and hardly on any other word in that context.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- Top excerpts are chosen because the latent fires on them, so they all say "yes". Latents that work very differently look the same on them.
- A single edit can tell them apart. But check first that your instrument can say "yes" at all.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Which experiment should you run next?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A grid has up to 72 cells, and your budget is six. Which edit comes first? We'll start with a **planted unit**, for which we know the truth.

The planted unit looks at one object at a time. An object has one of five colours and one of five shapes, so there are 25 possible experiments. We have run one of them: the **red circle** made the
unit fire. Here are nine explanations. Each one names a set of colours and a set of shapes, and the unit is supposed to fire when both match:

| | circles only | round shapes (circle, octagon) | any shape |
|---|---|---|---|
| **red only** | red circle | red round shape | red thing |
| **warm colours (red, orange)** | warm circle | warm round shape | warm thing |
| **any colour** | any circle | any round shape | any thing |

We'll store what they claim in one table, `predictions`, of shape `(n_hypotheses, n_probes)`: entry `[h, p]` is the activation hypothesis `h` predicts for experiment `p`. The functions you write next only look at such a table.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

COLORS = ["red", "orange", "green", "blue", "purple"]
SHAPES = ["circle", "octagon", "square", "triangle", "star"]
PROBES = [(color, shape) for color in COLORS for shape in SHAPES]

COLOR_SETS = {"red": {"red"}, "warm": {"red", "orange"}, "any": set(COLORS)}
SHAPE_SETS = {"circle": {"circle"}, "round shape": {"circle", "octagon"}, "thing": set(SHAPES)}
HYPOTHESES = [f"{c} {s}" for c in COLOR_SETS for s in SHAPE_SETS]
planted_predictions = np.array(
    [[float(c in COLOR_SETS[h_c] and s in SHAPE_SETS[h_s]) for c, s in PROBES] for h_c in COLOR_SETS for h_s in SHAPE_SETS]
)
RED_CIRCLE = PROBES.index(("red", "circle"))

if MAIN:
    print(planted_predictions.shape, "| predicted activation on a red circle:", planted_predictions[:, RED_CIRCLE])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `hypothesis_weights`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

First: how much do we still believe each explanation, given what we've observed? `observed` is a dictionary `{probe index: activation we measured}`. For each hypothesis $h$, add up its squared errors over the observed
probes, $E_h = \sum_{p} (\text{predictions}_{h,p} - \text{observed}_p)^2$, and return the weights

$$w_h = \frac{\exp(-E_h / 2\sigma^2)}{\sum_{h'} \exp(-E_{h'} / 2\sigma^2)}$$

You can read `sigma` as "how large a miss we forgive". With a small `sigma`, one wrong prediction crosses a hypothesis out. With a large one, a miss only makes it less likely. If nothing has been observed, all weights are equal.
(A Bayesian would call $w_h$ the **posterior** of $h$, for equal priors and Gaussian noise of width $\sigma$.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def hypothesis_weights(predictions: np.ndarray, observed: dict[int, float], sigma: float) -> np.ndarray:
    """How much we believe each hypothesis (rows of `predictions`) after the observed probes; sums to 1."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    probes = list(observed)
    errors = ((predictions[:, probes] - np.array([observed[p] for p in probes])) ** 2).sum(axis=1)
    weights = np.exp(-(errors - errors.min()) / (2 * sigma**2))  # subtracting the minimum avoids 0 / 0
    return weights / weights.sum()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_hypothesis_weights(hypothesis_weights)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - my weights are nan</summary>

If `sigma` is small, `exp(-E / 2σ²)` can underflow to 0 for every hypothesis, and then you divide 0 by 0. What can you subtract from all the errors without changing the ratios of the weights?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `probe_disagreement`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

An experiment is worth running if the explanations we still believe predict *different* results for it. If they all predict the same number, we know the answer before we run it.

Return, for each probe, the variance of the predictions across hypotheses, where hypothesis $h$ counts with weight $w_h$:

$$d_p = \sum_h w_h \left(\text{predictions}_{h,p} - \bar{y}_p\right)^2, \qquad \bar{y}_p = \sum_h w_h \, \text{predictions}_{h,p}$$

For predictions that are 0 or 1, this is largest when the believed hypotheses split down the middle. Choosing your own data like this is called **active learning**, and letting a set of hypotheses vote on it is **query by committee**.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def probe_disagreement(predictions: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted variance of the hypotheses' predictions, for each probe."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mean = weights @ predictions
    return weights @ (predictions - mean) ** 2
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_probe_disagreement(probe_disagreement)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A weighted average over the rows is one matrix product. You need two of them: one for the mean, and one for the squared distance from it.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

first_map = probe_disagreement(planted_predictions, hypothesis_weights(planted_predictions, {RED_CIRCLE: 1.0}, sigma=0.1))
print("disagreement of the nine explanations, after one red circle that fired")
print(pd.DataFrame(first_map.reshape(len(COLORS), len(SHAPES)).round(3), index=COLORS, columns=SHAPES).to_string())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** which object splits the nine explanations most evenly? Check its number by hand: how many of the nine say that it fires?

<details>
<summary>Answer</summary>

The orange octagon, with 0.247. Four of the nine say that it fires, which gives 4/9 · 5/9. Another red circle gets 0: all nine agree about it.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
`choose_probe` turns the map into a decision: it returns the unobserved probe with the largest disagreement, or `None` if no probe that is left can tell the remaining explanations apart. Of several tied probes it takes the first.
(Sums that are equal on paper often differ in the last digit, so values within `1e-9` count as tied.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def choose_probe(predictions: np.ndarray, weights: np.ndarray, observed: dict[int, float]) -> int | None:
    """The unobserved probe on which the believed hypotheses disagree most, or None if no probe can separate them."""
    scores = probe_disagreement(predictions, weights)
    scores[list(observed)] = -1.0
    if scores.max() <= 1e-9:
        return None
    return int(np.flatnonzero(scores >= scores.max() - 1e-9)[0])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `run_controller`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Put the pieces in a loop. `respond(p)` runs experiment `p` on the unit and returns its activation, and `policy(predictions, weights, observed)` picks the next probe (or `None`). Starting from a **copy** of `observed`:

1. compute the weights. If one hypothesis has weight above 0.99, stop with reason `"identified"`;
2. if `budget` experiments have been run, stop with reason `"budget exhausted"`;
3. ask the policy for a probe. If it returns `None`, stop. The reason is `"declined"` if some unobserved probe still has disagreement above `1e-9`, and `"indistinguishable"` if none has;
4. otherwise run the experiment, record the response, and go back to 1.

Return a dictionary with `order` (the probes that were run, in order), `observed`, `weights` (a list with the weights before the first experiment and after each one) and `reason`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def run_controller(predictions, respond, observed, budget, policy=choose_probe, sigma=0.1) -> dict:
    """Observe, update beliefs, pick the next experiment; stop when one hypothesis is left or the budget is spent."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    observed, order, history = dict(observed), [], []
    while True:
        weights = hypothesis_weights(predictions, observed, sigma)
        history.append(weights)
        if weights.max() > 0.99:
            reason = "identified"
            break
        if len(order) >= budget:
            reason = "budget exhausted"
            break
        probe = policy(predictions, weights, observed)
        if probe is None:
            can_separate = choose_probe(predictions, weights, observed) is not None
            reason = "declined" if can_separate else "indistinguishable"
            break
        observed[probe] = respond(probe)
        order.append(probe)
    return dict(order=order, observed=observed, weights=history, reason=reason)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_run_controller(run_controller)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - "declined" or "indistinguishable"?</summary>

`choose_probe` knows whether any unobserved probe still has disagreement. That works whatever `policy` was used.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here is the loop at work on a unit that responds to red circles only. A darker background means that the remaining explanations disagree more about that object.

**Make a prediction first:** how many experiments will it take to get from nine explanations to one?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def draw_probe_map(ax, values, observed, chosen=None, title="", vmax=0.25):
    """The 25 objects on a colour x shape grid; the background is `values`, numbers are observed responses."""
    markers = {"circle": "o", "octagon": "8", "square": "s", "triangle": "^", "star": "*"}
    ax.imshow(values.reshape(len(COLORS), len(SHAPES)), cmap="Greys", vmin=0, vmax=vmax * 1.6)
    for p, (color, shape) in enumerate(PROBES):
        y, x = divmod(p, len(SHAPES))
        ax.scatter(x, y, s=230, marker=markers[shape], color=f"tab:{color}", edgecolor="white")
        if p in observed:
            ax.text(x + 0.33, y - 0.25, f"{observed[p]:g}", fontsize=10, weight="bold", ha="center")
        if p == chosen:
            ax.add_patch(plt.Rectangle((x - 0.48, y - 0.48), 0.96, 0.96, fill=False, lw=2.5, color="black"))
    ax.set(xticks=range(5), xticklabels=SHAPES, yticks=range(5), yticklabels=COLORS, title=title)
    ax.tick_params(axis="x", rotation=40)

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

truth = HYPOTHESES.index("red circle")
trace = run_controller(planted_predictions, lambda p: planted_predictions[truth, p], {RED_CIRCLE: 1.0}, budget=6)

fig, axes = plt.subplots(1, len(trace["order"]) + 1, figsize=(3.5 * (len(trace["order"]) + 1), 4.2))
seen = {RED_CIRCLE: 1.0}
for k, ax in enumerate(axes):
    alive = [HYPOTHESES[h] for h in np.flatnonzero(trace["weights"][k] > 0.01)]
    chosen = trace["order"][k] if k < len(trace["order"]) else None
    title = f"after {k} experiments: {len(alive)} left" + ("" if chosen is not None else f"\n{alive[0]}")
    draw_probe_map(ax, probe_disagreement(planted_predictions, trace["weights"][k]), seen, chosen, title)
    if chosen is not None:
        seen[chosen] = trace["observed"][chosen]
        print(f"experiment {k + 1}: {' '.join(PROBES[chosen])} -> {seen[chosen]:g}   (before it: {', '.join(alive)})")
fig.suptitle("Darker = the remaining explanations disagree more, box = next experiment, numbers = responses")
fig.tight_layout()
plt.show()
print("stopped:", trace["reason"])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/controller_trace.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** all three answers were "no". Did the controller have bad luck?

<details>
<summary>Answer</summary>

No, each "no" was about as useful as a "yes" would have been. Nine explanations become five, three, one.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is a clever choice worth anything?

We race four policies on all nine possible units (each explanation takes a turn at being the truth), with the same start and the same reading of the results:

- **disagreement**: `choose_probe`;
- **first useful**: go down the list of 25 objects, and take the first one on which the remaining explanations disagree at all;
- **confirming**: run the experiment that you most expect to *fire*, averaging the explanations' predictions with their weights ("let me check that I'm right");
- **random**: any experiment not run yet, averaged over 200 random orders.

**Make a prediction first:** for which of the nine units will the confirming policy be slowest? And how many experiments does `choose_probe` save, on average, compared with "first useful"?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def random_policy(rng):
    return lambda predictions, weights, observed: int(rng.choice([p for p in range(predictions.shape[1]) if p not in observed]))


def first_useful_policy(predictions, weights, observed):
    """The first unseen probe on which the remaining explanations don't all agree."""
    scores = probe_disagreement(predictions, weights)
    return next((p for p in range(len(scores)) if p not in observed and scores[p] > 1e-9), None)


def confirming_policy(predictions, weights, observed):
    """The unseen probe with the largest expected activation (the first one, if there is a tie)."""
    expected = weights @ predictions
    expected[list(observed)] = -1.0
    return int(np.flatnonzero(expected >= expected.max() - 1e-9)[0])


def experiments_needed(policy):
    """For each of the nine units, the number of experiments until it is identified."""
    runs = [run_controller(planted_predictions, lambda p: truth[p], {RED_CIRCLE: 1.0}, 24, policy) for truth in planted_predictions]
    return [len(run["order"]) for run in runs]


needed = pd.DataFrame(
    {
        "disagreement": experiments_needed(choose_probe),
        "first useful": experiments_needed(first_useful_policy),
        "confirming": experiments_needed(confirming_policy),
        "random (mean)": np.mean([experiments_needed(random_policy(np.random.default_rng(seed))) for seed in range(200)], axis=0).round(1),
    },
    index=HYPOTHESES,
)
print("experiments until the unit is identified")
print(needed.to_string())
print("mean over the nine units:", needed.mean().round(2).to_dict())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Click to see the expected output</summary>

<pre style="white-space:pre">experiments until the unit is identified
                  disagreement  first useful  confirming  random (mean)
red circle                   3             2           2           16.9
red round shape              3             3           3           15.2
red thing                    3             3           3            7.7
warm circle                  4             3           3           14.6
warm round shape             3             4           5           11.2
warm thing                   3             4          10            5.4
any circle                   4             3           3            7.9
any round shape              3             4           5            5.2
any thing                    3             4          10            1.9
mean over the nine units: {'disagreement': 3.22, 'first useful': 3.33, 'confirming': 4.89, 'random (mean)': 9.56}</pre>

</details>

**Question:** where does the confirming policy lose badly, and what do those units have in common? And what does the *size* of the disagreement add?

<details>
<summary>Answer</summary>

It loses when the unit is *broader* than it thinks: on `warm thing` and `any thing` it runs ten experiments, and nearly every answer is the "yes" it expected. A list of top excerpts is this policy taken to the extreme.

The size of the disagreement adds next to nothing: 3.22 experiments on average, against 3.33 for the first useful object on the list. What pays off is never to run an experiment whose result you already know. Random choices do that all the time.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Back to GPT-2: the same nine explanations

One excerpt of a GPT-2 latent is a red circle: whatever fires the latent could be in the word, in the context or in both. So we use the same table, with words for colours and contexts for shapes:

| | this context | contexts from the excerpts | any context |
|---|---|---|---|
| **this word** | "Bar" + "an" and nothing else | | the word is enough |
| **words from the excerpts** | | any excerpt word after any excerpt context | |
| **any word** | the context is enough | | it fires on everything |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
`edit_predictions` writes this down as a table with one row per explanation. Cell 0 is the strongest excerpt ("this word" in "this context").
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

WORD_SETS = ("this word", "excerpt words", "any word")
CONTEXT_SETS = ("this context", "excerpt contexts", "any context")
EDIT_HYPOTHESES = [f"{w}, {c}" for w in WORD_SETS for c in CONTEXT_SETS]


def edit_predictions(n_contexts: int, n_words: int, n_excerpt_contexts: int, n_excerpt_words: int) -> np.ndarray:
    """What each of the nine EDIT_HYPOTHESES predicts for every cell of an edit grid (1 = fires)."""
    rows, columns = np.divmod(np.arange(n_contexts * n_words), n_words)
    word_limits, context_limits = (1, n_excerpt_words, n_words), (1, n_excerpt_contexts, n_contexts)
    return np.array([(columns < w) & (rows < c) for w in word_limits for c in context_limits], dtype=float)


def fires(acts):
    return (acts.ravel() >= FIRES).astype(float)


def grid_table(grid):
    return edit_predictions(*grid.acts.shape, grid.n_excerpt_contexts, grid.n_excerpt_words)


def run_on_latent(grid, acts, start=(), budget=BUDGET):
    """Your controller on the edits of one latent, when it answers with `acts`. The cells in `start` are known beforehand."""
    responses = fires(acts)
    observed = {0: 1.0, **{cell: responses[cell] for cell in start}}
    return run_controller(grid_table(grid.probe), lambda cell: responses[cell], observed, budget, sigma=SIGMA)


def controller_calls(grid, acts, start=(), budget=BUDGET):
    """Only the cells that it picks."""
    return run_on_latent(grid, acts, start, budget)["order"]

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for j in [3, 34, 32, 51]:
    probe, run = grids[j].probe, run_on_latent(grids[j], grids[j].probe.acts)
    belief = run["weights"][-1]
    print(f"latent {grids[j].latent}: believes '{EDIT_HYPOTHESES[belief.argmax()]}' ({belief.max():.2f}) after")
    for cell in run["order"]:
        row, column = divmod(cell, len(probe.words))
        print(f"    …{utils.show(probe.contexts[row])[1:-1][-18:]:>18} + {utils.show(probe.words[column]):<16} -> {'fires' if run['observed'][cell] else 'silent'}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** compare these four conclusions with the grids in Part 1. Where do you agree? And why is the controller so unsure about 19344?

<details>
<summary>Answer</summary>

It gets the right idea from six cells for the US states (6699), the "bar" latent (11476) and 17010.

All seven excerpts of 19344 end in the same word, so "this word" and "the excerpts' words" are the same claim. No experiment on this grid can separate them, and they share the weight.

Hardly any real latent follows one of the nine rules exactly. That's why we use `sigma = 0.7` here: one surprising response doesn't kill an explanation.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- An experiment is only worth running if the explanations you still believe disagree about its result. *How much* they disagree mattered little here. Looking for a "yes" is a poor way to learn that a rule is broader than you think.
- "Identified" means identified *among the explanations you thought of*. A controller with one explanation left stops, even if that explanation is wrong.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ A language model runs the experiments
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Your controller never had to *think of* anything: we gave it the explanations and the list of experiments. In an agent such as MAIA, a language model comes up with hypotheses and writes the next experiment itself, as a **tool call**: a line of JSON that our code checks and runs.

```
        brief + experiments so far  ──►  language model  ──►  reply (free text)
                    ▲                                              │
                    │                                              ▼
        append the row to the trace  ◄──  run the tool  ◄──  parse and check
```

We don't mend a reply that isn't a valid call: it goes into the trace as rejected, and the model gets to read the error.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

AGENT_SYSTEM = (
    "You are an interpretability agent. You are trying to work out what a hidden unit in a neural network responds to. "
    "You run experiments with one tool and see the unit's response. Prefer an experiment that your leading hypotheses "
    "would predict differently."
)
NEXT_REQUEST = (
    "Choose the next experiment. Reply with exactly two lines and nothing else:\n"
    "Line 1: `Hypotheses:` followed by your leading hypotheses.\n"
    "Line 2: one JSON tool call."
)


def format_record(row: dict) -> str:
    """One line of the trace, as the agent reads it."""
    if "error" in row:
        return f"rejected ({row['error']})"
    seen = f" on token {row['token']!r}" if row.get("token") else ""
    return f"{json.dumps(row['action'])} -> activation {row['activation']:g}{seen}"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `parse_action`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

We ask the model to end with one JSON object on a line of its own. Take the **last** line of `reply` that starts with `{` (ignoring spaces around it), parse it with `json.loads`, and return the dictionary. Raise `ValueError`,
with a short message the model can learn from, if

- no line starts with `{`. (Don't rescue an action from the middle of a sentence.)
- the line isn't valid JSON;
- `"tool"` is not `"activation"`, the only tool we offer;
- any value is not a plain string. A model may well write `{"tool": ["activation"], ...}`, and that would crash the tool.

The tool itself checks the rest (which arguments it takes, which colours exist).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def parse_action(reply: str) -> dict[str, str]:
    """The tool call on the last line of `reply` that starts with `{`; ValueError if there is no valid one."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    lines = [line.strip() for line in reply.splitlines() if line.strip().startswith("{")]
    if not lines:
        raise ValueError("no JSON tool call on a line of its own")
    try:
        action = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise ValueError("the tool call is not valid JSON") from exc
    if not all(isinstance(value, str) for value in action.values()):
        raise ValueError("every argument must be a plain string")
    if action.get("tool") != "activation":
        raise ValueError('the only tool is "activation"')
    return action
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_parse_action(parse_action)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`json.JSONDecodeError` is already a `ValueError`. Would its message ("Expecting ',' delimiter: line 1 column 38") help a small model to do better next time?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `build_agent_messages`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

The prompt is the agent's only memory. Return a two-message chat: a `system` message with `AGENT_SYSTEM`, and a `user` message containing, in this order, the `brief` (what the unit is and what the tool does), the experiments
so far, and `NEXT_REQUEST`. Print every row of `history` on its own numbered line with `format_record`, **including rejected calls**: an agent that can't see its own mistakes has no chance of avoiding them. With no history, say
`No experiments yet.`
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def build_agent_messages(brief: str, history: list[dict]) -> list[dict[str, str]]:
    """The chat the agent reads before it proposes its next experiment."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    log = "\n".join(f"{i + 1}. {format_record(row)}" for i, row in enumerate(history)) or "No experiments yet."
    user = f"{brief}\n\nExperiments so far:\n{log}\n\n{NEXT_REQUEST}"
    return [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": user}]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_build_agent_messages(build_agent_messages)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `run_llm_agents`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Now the loop. A language model is much faster on a batch, so all units take their turn together:

- `propose(list of chats) -> list of replies` is the model;
- `briefs[u]` is the text about unit `u`;
- `tools` holds one function per unit. Called with an action, it runs the experiment and returns a dictionary `{"action": ..., "activation": ..., ...}`; it raises `ValueError` if the arguments are not allowed.

For each of `budget` rounds, build one chat per unit from that unit's own history, call `propose` **once** with all of them, then parse and run each reply. A successful call appends `dict(reply=reply, **result)` to the unit's
history. A `ValueError` from the parser or from the tool appends `dict(reply=reply, error=str(exc))`: the call is spent. Return the list of histories.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def run_llm_agents(propose, briefs: list[str], tools: list, budget: int) -> list[list[dict]]:
    """Propose, check, run, record: `budget` rounds for all units side by side. Returns one history per unit."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    histories = [[] for _ in briefs]
    for _ in range(budget):
        replies = propose([build_agent_messages(brief, history) for brief, history in zip(briefs, histories)])
        for reply, tool, history in zip(replies, tools, histories):
            try:
                history.append(dict(reply=reply, **tool(parse_action(reply))))
            except ValueError as exc:
                history.append(dict(reply=reply, error=str(exc)))
    return histories
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_run_llm_agents(run_llm_agents)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Two different calls can raise a `ValueError` here. Whatever happens, every unit gets exactly one new row per round.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def label_calls(history: list[dict], known: tuple = ()) -> list[str]:
    """"new", "repeated" or "rejected" for every call in one unit's history. A call is repeated if its answer was already in
    `known` (what the agent was told at the start) or in an earlier row; upper case and spaces don't count."""
    normalise = lambda action: {key: value.strip().lower() for key, value in action.items()}
    seen, labels = [normalise(action) for action in known], []
    for row in history:
        if "error" in row:
            labels.append("rejected")
            continue
        action = normalise(row["action"])
        labels.append("repeated" if action in seen else "new")
        seen.append(action)
    return labels

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Nine planted units, one language model

The brief of [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), the model that wrote the explanations in [7.2], contains everything your controller knew. It gets 8 experiments per unit. `label_calls` marks each call as new, repeated (the answer was already in the prompt) or rejected.

An agent has two jobs, and we look at them separately:

- **choosing:** we hand its observations to an *ideal reader*, your own `hypothesis_weights`, and count how many explanations survive;
- **reading:** we show the same observations to Qwen, and ask which of the nine explanations fits them.

**Make a prediction first:** for how many of the nine units will only one explanation be left? And how many will Qwen itself name correctly?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

qwen_tokenizer, qwen = utils.load_qwen(device)


def propose(chats):
    return utils.generate_chat(qwen_tokenizer, qwen, chats, max_new_tokens=160)


PLANTED_BRIEF = (
    f"The unit looks at one object at a time. Colors: {', '.join(COLORS)}. Shapes: {', '.join(SHAPES)}.\n"
    "We have already seen: red circle -> activation 1.\n"
    f"The unit responds to exactly one of these: {', '.join(HYPOTHESES)}. (warm = red or orange, round shape = circle or octagon)\n"
    'Tool: {"tool": "activation", "color": "<color>", "shape": "<shape>"} returns the unit\'s activation (0 or 1) on that object.'
)
READER_SYSTEM = (
    "You read experiment results and name the one explanation that fits all of them. "
    "Reply with that explanation, copied exactly from the list, and no other words."
)


def planted_evidence(history):
    """{probe: response} for the red circle and every accepted call."""
    observed = {RED_CIRCLE: 1.0}
    for row in history:
        if "error" not in row:
            observed[PROBES.index((row["action"]["color"].strip().lower(), row["action"]["shape"].strip().lower()))] = row["activation"]
    return observed


def reader_messages(observed):
    results = "\n".join(f"- {' '.join(PROBES[p])} -> {y:g}" for p, y in observed.items())
    options = f"The unit fires (1) or not (0). It responds to exactly one of these: {', '.join(HYPOTHESES)}. (warm = red or orange, round shape = circle or octagon)"
    return [{"role": "system", "content": READER_SYSTEM}, {"role": "user", "content": f"{options}\nResults:\n{results}\nWhich explanation fits every result?"}]


planted_tools = [utils.planted_tool(PROBES, planted_predictions[h]) for h in range(len(HYPOTHESES))]
planted_histories = run_llm_agents(propose, [PLANTED_BRIEF] * len(HYPOTHESES), planted_tools, budget=8)
planted_observed = [planted_evidence(history) for history in planted_histories]
replies = utils.generate_chat(qwen_tokenizer, qwen, [reader_messages(observed) for observed in planted_observed], max_new_tokens=12)

red_circle_call = {"tool": "activation", "color": "red", "shape": "circle"}
print(f"What Qwen did on the {HYPOTHESES[1]!r} unit:")
for row, label in zip(planted_histories[1], label_calls(planted_histories[1], (red_circle_call,))):
    print(f"  {label:>8}: {format_record(row).removeprefix('rejected ')}")
table = []
for h, name in enumerate(HYPOTHESES):
    labels = label_calls(planted_histories[h], (red_circle_call,))
    survivors = int((hypothesis_weights(planted_predictions, planted_observed[h], sigma=0.1) > 0.01).sum())
    table.append([name, labels.count("new"), labels.count("repeated"), labels.count("rejected"), survivors, utils.read_choice(replies[h], HYPOTHESES)])
table = pd.DataFrame(table, columns=["unit", "new", "repeated", "rejected", "explanations left", "Qwen's reading"])
print(table.to_string(index=False))
print("identified by the ideal reader:", int((table["explanations left"] == 1).sum()), "of 9 | read correctly by Qwen:", int((table["unit"] == table["Qwen's reading"]).sum()), "of 9")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Click to see the expected output (the table)</summary>

<pre style="white-space:pre">            unit  new  repeated  rejected  explanations left Qwen's reading
      red circle    4         2         2                  1     red circle
 red round shape    4         3         1                  1     red circle
       red thing    3         4         1                  1     red circle
     warm circle    4         4         0                  2     red circle
warm round shape    4         4         0                  2     red circle
      warm thing    3         5         0                  2     red circle
      any circle    4         4         0                  2     red circle
 any round shape    4         4         0                  2     red circle
       any thing    3         5         0                  2     red circle
identified by the ideal reader: 3 of 9 | read correctly by Qwen: 1 of 9</pre>

</details>

**Question:** Qwen names one unit correctly. Is that better than guessing? And was the evidence at fault?

<details>
<summary>Answer</summary>

It isn't: Qwen answers `red circle` nine times, and any answer given nine times is right once. In the second row a red octagon fired, which rules out `red circle`, and your
`hypothesis_weights` turns the same observations into the right answer.

But the choosing is poor too. On that unit, Qwen repeats three calls whose results it had, and ends by asking for a "warm" circle. Its evidence settles the question for only 3 of the 9 units.

From here on the ideal reader does the reading, so that we can look at the choosing alone.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The same agent on GPT-2 latents

Now Qwen gets a menu of edits for each of the 59 latents: the contexts of the grid as letters, the words as numbers, the strongest excerpt as its first observation, and six calls. A call looks like `{"tool": "activation",
"context": "C", "word": "2"}`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

agent_histories, agent_calls = {}, {}
known = ({"tool": "activation", "context": "A", "word": "1"},)


def run_on_grids(name, repair=None, budget=BUDGET, order=None, reverse_letters=False):
    """Run the agent on every latent, and keep the first six cells for which it got an answer. The last two arguments change the menu."""
    briefs, tools = zip(*[utils.menu(g.probe, order(g.probe) if order else None, reverse_letters) for g in grids])
    if repair is not None:
        tools = [repair(tool, *g.probe.acts.shape) for tool, g in zip(tools, grids)]
    agent_histories[name] = run_llm_agents(propose, briefs, tools, budget)
    agent_calls[name] = [[row["cell"] for row in history if "error" not in row][:BUDGET] for history in agent_histories[name]]


def print_trace(name, example):
    history = agent_histories[name][example]
    print(f"{name} on latent {grids[example].latent}:")
    for row, label in zip(history, label_calls(history, known)):
        print(f"  {label:>8}: {format_record(row).removeprefix('rejected ')}")


run_on_grids("Qwen")
for example in [0, 47]:
    print_trace("Qwen", example)
labels = [label for history in agent_histories["Qwen"] for label in label_calls(history, known)]
print(f"all {len(labels)} calls:", {label: labels.count(label) for label in ("new", "repeated", "rejected")})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** what went wrong in these two traces? Could Qwen have known better?

<details>
<summary>Answer</summary>

In the first trace it writes out the context instead of its letter, six times in a row. In the second it asks for word 7 three times, though every earlier answer is in its prompt. Nearly half of all 354 calls are wasted like this: 140 repeat something, and 31 are refused.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `repair_tool`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Before you blame the model, look at what it was told: when a call is refused, the message doesn't say which contexts there are.

Write a wrapper: `repair_tool(tool, n_contexts, n_words)` returns a new tool that behaves like `tool`, with two changes:

1. **An answered experiment is refused.** Keep track of the cells that have been answered, starting with cell 0, whose result is in the brief. If `tool(action)` returns a row whose `"cell"` has been answered before, raise a
   `ValueError`. Its message contains the word `already` and lists the numbers of the words that haven't been answered in this context, separated by commas (`1, 3`).
2. **An error says what is allowed.** If `tool(action)` raises a `ValueError`, raise a new one with the same message plus the valid context letters, separated by commas (`letters`).

Nothing here helps the agent *choose*.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def repair_tool(tool, n_contexts: int, n_words: int):
    """`tool`, but with helpful error messages, and without running an experiment twice."""
    letters = ", ".join(utils.CONTEXT_NAMES[:n_contexts])
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    answered = {0}  # the brief already contains the result of cell 0

    def repaired(action):
        try:
            row = tool(action)
        except ValueError as exc:
            raise ValueError(f"{exc}; the contexts are the letters {letters} and the words are the numbers 1 to {n_words}") from None
        if row["cell"] in answered:
            start = row["cell"] - row["cell"] % n_words
            still_open = [str(cell - start + 1) for cell in range(start, start + n_words) if cell not in answered]
            raise ValueError(f"this was already run. Words not run yet in this context: {', '.join(still_open) or 'none'}. The contexts are the letters {letters}")
        answered.add(row["cell"])
        return row

    return repaired
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_repair_tool(repair_tool)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Where can a function keep something from one call to the next? A function defined inside another sees its variables, and every call of the outer one creates new ones.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Before and after the repair

We look at the repaired agent twice: after 6 replies, the same budget as before, and after 12, of which we keep the first 6 experiments that were answered. The last panel shows six random edits per latent.

**Decide now what would count as a success.** More experiments alone don't. In Part 4 we'll hand the agent's six experiments to a reader and measure what it learns from them. They have to teach it more than six **random** edits do.

**Make a prediction first:** how many experiments does the repair add at the same 6 replies? And will they be of the same kind as random ones?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

run_on_grids("Qwen, repaired", repair_tool, budget=2 * BUDGET)


COLOR_OF = {"new": "#2a6f97", "new, in an excerpt's context": "#7fb069", "repeated": "#f2a541", "rejected": "#222222"}


def draw_calls(ax, histories, title):
    """One row per latent, one column per reply. New experiments in one of the excerpts' contexts have their own color."""
    canvas = []
    for j, history in enumerate(histories):
        labels = label_calls(history, known)
        for k, row in enumerate(history):
            if labels[k] == "new" and row.get("cell", np.inf) < grids[j].probe.n_excerpt_contexts * len(grids[j].probe.words):
                labels[k] = "new, in an excerpt's context"
        canvas.append([plt.matplotlib.colors.to_rgb(COLOR_OF[label]) for label in labels])
    ax.imshow(canvas, aspect="auto", interpolation="nearest")
    ax.set(title=title, xlabel="reply", xticks=range(len(canvas[0])), xticklabels=range(1, len(canvas[0]) + 1), yticks=[])


def random_calls(grid, seed, budget=BUDGET):
    return np.random.default_rng(seed).permutation(np.arange(1, grid.probe.acts.size))[:budget].tolist()


random_histories = [[dict(cell=cell, action={"cell": str(cell)}) for cell in random_calls(g, seed=j)] for j, g in enumerate(grids)]

fig, axes = plt.subplots(1, 3, figsize=(11, 7), width_ratios=[1, 2, 1], layout="constrained")
draw_calls(axes[0], agent_histories["Qwen"], "Qwen")
draw_calls(axes[1], agent_histories["Qwen, repaired"], "Qwen, repaired")
draw_calls(axes[2], random_histories, "random edits")
axes[0].set_ylabel(f"{len(grids)} latents, one row each")
names = ["new: a word after “He wrote the word”", "new: a word after an excerpt's context", "the answer was already known", "refused"]
fig.legend([plt.Rectangle((0, 0), 1, 1, color=color) for color in COLOR_OF.values()], names, loc="outside upper center", ncols=2)
plt.show()


def print_where(name, replies):
    """How many different experiments the first `replies` replies gave (at most six count), and how many of them are in the last row."""
    cells = [[row["cell"] for row in history[:replies] if row.get("cell", 0) != 0] for history in agent_histories[name]]
    distinct = [list(dict.fromkeys(calls))[:BUDGET] for calls in cells]
    last_row = [cell >= g.probe.n_excerpt_contexts * len(g.probe.words) for g, calls in zip(grids, distinct) for cell in calls]
    print(f"{name:>14}, {replies:>2} replies: {np.mean([len(calls) for calls in distinct]):.1f} different experiments per latent, {np.mean(last_row):.0%} of them after “He wrote the word”")


print_where("Qwen", 6)
print_where("Qwen, repaired", 6)
print_where("Qwen, repaired", 12)
print_trace("Qwen, repaired", 0)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/agent_repair.png" width="850">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** the orange had to disappear, because the tool now refuses repeats. What did the repair change that it *didn't* guarantee, and what stayed the same?

<details>
<summary>Answer</summary>

**More experiments.** With the same six replies, the agent now gets 4.3 different experiments per latent instead of 3.1. Doubling the replies brings it to 5.4, but that part is a bigger budget, not a better tool.

**The same kind of experiment.** Qwen's new experiments are blue, before and after the repair: 99% or more of them put a word after `"He wrote the word"`. The random panel is mostly green.

That isn't enough to call Qwen a bad experimenter. We wrote the menu, and we gave this context its line and its letter.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Who chose that row?

Is it the sentence `"He wrote the word"` that attracts Qwen? On our menu it is also the **last line**, and it's called **H**. Two more runs of the repaired agent pull the three apart:

- **menu moved**: `"He wrote the word"` is now line 2, called B. The last line, H, is an excerpt's context;
- **letters reversed**: every line stays where it was, but the letters run from H down to A. `"He wrote the word"` is still last, and is now called A.

**Make a prediction first:** where will Qwen look in each run, if it likes the sentence? If it likes the last line? If it likes the letter H?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

run_on_grids("Qwen, menu moved", repair_tool, budget=2 * BUDGET, order=utils.unrelated_context_first)
run_on_grids("Qwen, letters reversed", repair_tool, budget=2 * BUDGET, reverse_letters=True)


def count_choices(name, order=None):
    """How many experiments use each letter (A to H) and each line of the menu (1 to 8). All 59 menus have 8 contexts."""
    letters, lines = np.zeros((2, 8), dtype=int)
    for g, history in zip(grids, agent_histories[name]):
        shown = order(g.probe) if order else list(range(8))
        for row in history:
            if "cell" in row:
                letters[utils.CONTEXT_NAMES.index(row["action"]["context"].strip().upper())] += 1
                lines[shown.index(row["cell"] // len(g.probe.words))] += 1
    return letters, lines


# {run: (counts, where “He wrote the word” is among the letters, and among the lines)}
menus = {
    "Qwen, repaired": (count_choices("Qwen, repaired"), 7, 7),
    "Qwen, menu moved": (count_choices("Qwen, menu moved", utils.unrelated_context_first), 1, 1),
    "Qwen, letters reversed": (count_choices("Qwen, letters reversed"), 0, 7),
}
fig, axes = plt.subplots(1, 2, figsize=(13, 2.9), sharey=True, layout="constrained")
for k, (ax, names, title) in enumerate(zip(axes, [list("ABCDEFGH"), range(1, 9)], ["by the letter that Qwen wrote", "by the line of the menu"])):
    counts = np.array([values[0][k] for values in menus.values()])
    ax.imshow(counts / counts.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1.3, aspect="auto")
    for y, values in enumerate(menus.values()):
        for x in range(8):
            ax.text(x, y, counts[y, x], ha="center", va="center")
        ax.add_patch(plt.Rectangle((values[k + 1] - 0.48, y - 0.46), 0.96, 0.92, fill=False, lw=2.5, color="#c8553d"))
    ax.set(title=title, xticks=range(8), xticklabels=names, yticks=range(3), yticklabels=menus)
fig.suptitle("Number of experiments per context. Red boxes: “He wrote the word”")
plt.show()
for name, ((letters, lines), _, line) in menus.items():
    print(f"{name}: {letters.sum()} experiments, {lines[line] / lines.sum():.0%} after “He wrote the word”, {lines[7] / lines.sum():.0%} in the last line, {letters[7] / letters.sum():.0%} with the letter H")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/who_chose_the_row.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** who chose the last row?

<details>
<summary>Answer</summary>

**The letter did.** Call the sentence B, and Qwen never uses it. Leave it in the last line but call it A, and Qwen never uses it either. In all three runs, 97% or more of the experiments go to **H**, whether H is an unrelated sentence, the context of a late excerpt or that of the strongest one.

After the repair we could have written "Qwen prefers unrelated contexts" or "Qwen picks the last line", and both would have been wrong. What's still open: does Qwen like H, or whichever letter comes last in the alphabet?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- A language-model agent is a loop around text: build a prompt from the trace, parse the reply, run the tool, record the result.
- Look at the calls before you look at the answer. A repair can work as intended and leave the real problem in place.
- What looks like a taste for a kind of experiment may be a taste for a letter. Move things around on the menu before you interpret a choice.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ What counts as good evidence?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Are your repaired agent's experiments any good? To find out, we need a score for a *source of evidence*. The idea: give the evidence to a fixed reader (your `hypothesis_weights` with the nine explanations), and ask how well it now predicts sentences **nobody has shown it**. If
two sources are read by the same reader, only the evidence can make the difference.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `held_out_error`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`calls` is the list of probe cells that a source ran, in order. Everyone starts knowing that cell 0 (the strongest excerpt) fired.

1. Collect `observed`: cell 0 with the value 1, and every call with its response `fired[cell]`. A repeated call is still one observation.
2. Weigh the nine explanations with `hypothesis_weights(predictions, observed, sigma)`.
3. The reader's prediction for each test sentence is the weighted average of what the explanations predict for it, `test_predictions`.
4. Return the mean squared difference between that prediction and `test_fired` (1 if the latent fired on the test sentence, 0 if it didn't).

This is the **Brier score**. A perfect reader gets 0, one that says 0.5 about everything 0.25, and one that says 0 or 1 at random 0.5.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def held_out_error(predictions, fired, calls, test_predictions, test_fired, sigma) -> float:
    """Mean squared error on the test sentences of a reader that has seen cell 0 and `calls`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    observed = {0: 1.0, **{cell: fired[cell] for cell in calls}}
    belief = hypothesis_weights(predictions, observed, sigma) @ test_predictions
    return float(((belief - test_fired) ** 2).mean())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_held_out_error(held_out_error)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The reader's prediction is the same kind of weighted average as the mean in `probe_disagreement`. Which table does it average this time?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def predict_test(probe, test):
    """What the nine explanations predict for the cells of a test grid."""
    return grid_table(test)


def reader_expects(grid, calls, predictions_for):
    """The reader's prediction for every cell of the test grid, after cell 0 and `calls`."""
    observed = {0: 1.0, **{cell: fires(grid.probe.acts)[cell] for cell in calls}}
    return hypothesis_weights(grid_table(grid.probe), observed, SIGMA) @ predictions_for(grid.probe, grid.test)


def show_sentences(grid, row, **readers):
    """The test sentences of one row of the test grid: what each reader expects, and what the latent does."""
    n_words = len(grid.test.words)
    print(f"{'test sentence':>40}  " + "  ".join(f"{name:>14}" for name in readers) + "   the latent")
    for cell in range(row * n_words, (row + 1) * n_words):
        sentence = "…" + (grid.test.contexts[row] + grid.test.words[cell % n_words]).replace("\n", "↵")[-38:]
        print(f"{sentence:>40}  " + "  ".join(f"{expects[cell]:>14.2f}" for expects in readers.values()) + f"   {'fires' if fires(grid.test.acts)[cell] else 'silent'}")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

states = grids[34]
calls = controller_calls(states, states.probe.acts)
expected = reader_expects(states, calls, predict_test)
print(f"latent {states.latent}. Words in its probe grid: {', '.join(utils.show(w) for w in states.probe.words)}")
show_sentences(states, len(states.test.contexts) - 1, **{"reader expects": expected})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
This is the latent for US states, and the reader has seen your controller's six experiments. Two of the test words were in the probe grid (*braska*, *Alabama*), two are unrelated (*river*, *because*), and five come from new excerpts.

**Question:** what does the reader expect from *Michigan*, *Kansas* and *Wisconsin*, and is it right?

<details>
<summary>Answer</summary>

It expects a hit (0.88), and it is right. It is wrong only about *Carolina* and *Jersey*. From *river* and *because* it expects nothing, right again. Is that too good?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Same budget, same reader, three kinds of test

Every source starts from the strongest excerpt and may add 6 more observations:

- **more top excerpts**: excerpts 2 to 7;
- **Qwen, repaired**: the first 6 experiments that its 12 replies gave;
- **random edits**: 6 random cells, averaged over 20 draws;
- **a fixed plan**: 6 cells written down in advance. We get two plans from your controller, by letting it practise on a latent that always fires (**all yes**) and on one that never does (**all no**);
- **your controller**, which reacts to every answer.

The test sentences come from a second grid for each latent, made of its strongest excerpt, excerpts 8 to 13, and other unrelated words and contexts. There are three kinds: **held-out top excerpts** (excerpts 8 to 13 themselves),
**edits** (the word of one of them after the context of another) and **unrelated** sentences (with an unrelated word, an unrelated context, or both).

**Place two bets:** on which of the three kinds will six more top excerpts be the *best* evidence, and on which the *worst*? And will your controller beat both plans, one of them, or neither?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

KINDS = ["held-out top excerpts", "edits", "unrelated"]


def test_kinds(grid):
    """The test cells of a latent, and the kind (0, 1 or 2) of each."""
    cells = np.array(grid.test_cells)
    rows, columns = np.divmod(cells, len(grid.test.words))
    unrelated = (rows >= grid.test.n_excerpt_contexts) | (columns >= grid.test.n_excerpt_words)
    return cells, np.where(np.isin(cells, grid.test.excerpt_cells), 0, np.where(unrelated, 2, 1))


def errors(grid, calls, predictions_for, acts=None):
    """The reader's error after `calls`: on all test sentences, on each of the three kinds, and on the first two together
    (nan if a latent has none). `acts` replaces the latent's answers."""
    cells, kind = test_kinds(grid)
    table, truth = predictions_for(grid.probe, grid.test), fires(grid.test.acts)
    fired = fires(grid.probe.acts if acts is None else acts)
    parts = [cells, cells[kind == 0], cells[kind == 1], cells[kind == 2], cells[kind < 2]]
    return [held_out_error(grid_table(grid.probe), fired, calls, table[:, part], truth[part], SIGMA) if len(part) else np.nan for part in parts]


def difference(a, b, part=0):
    """Mean difference of two sources and its 95% interval (the paired bootstrap from [0.7]), over the latents that have test sentences of this kind."""
    has = ~np.isnan(a[:, part])
    return utils.paired_bootstrap(a[has, part], b[has, part])


def show_difference(a, b, part=0):
    mean, low, high = difference(a, b, part)
    return f"{mean:+.3f} [{low:+.3f}, {high:+.3f}]"


def plan_calls(grid, answer):
    """The six cells that your controller picks if every answer is `answer` (0 or 1). It never looks at the latent."""
    return controller_calls(grid, np.full_like(grid.probe.acts, 10.0 * answer))


# {source: runs}, and a run is one list of calls per latent
evidence = {
    "one excerpt": [[[] for g in grids]],
    "more top excerpts": [[g.probe.excerpt_cells[1 : BUDGET + 1] for g in grids]],
    "Qwen, repaired": [agent_calls["Qwen, repaired"]],
    "random edits": [[random_calls(g, seed) for g in grids] for seed in range(20)],
    "fixed plan, all yes": [[plan_calls(g, 1) for g in grids]],
    "fixed plan, all no": [[plan_calls(g, 0) for g in grids]],
    "your controller": [[controller_calls(g, g.probe.acts) for g in grids]],
}


def score_sources(predictions_for):
    """{source: errors (one row per latent, one column per part of the test)}, averaged over runs."""
    return {name: np.array([np.mean([errors(g, run[j], predictions_for) for run in runs], axis=0) for j, g in enumerate(grids)]) for name, runs in evidence.items()}


scores = score_sources(predict_test)

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

STYLE = {
    "one excerpt": ("black", "o"),
    "more top excerpts": ("#c8553d", "^"),
    "Qwen, repaired": ("#7a5195", "s"),
    "random edits": ("#888888", "D"),
    "fixed plan, all yes": ("#5f9e4c", "P"),
    "fixed plan, all no": ("#5f9e4c", "X"),
    "your controller": ("#2a6f97", "o"),
}
sources = list(STYLE)[1:]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True, sharex=True, layout="constrained")
n_kind = sum(np.bincount(test_kinds(g)[1], minlength=3) for g in grids)
for k, ax in enumerate(axes):
    for y, name in enumerate(sources):
        mean, low, high = difference(scores[name], np.zeros_like(scores[name]), k + 1)
        ax.errorbar(mean, y, xerr=[[mean - low], [high - mean]], fmt=STYLE[name][1], ms=9, capsize=3, color=STYLE[name][0])
    ax.axvline(np.nanmean(scores["one excerpt"][:, k + 1]), color="black", lw=0.8, ls=":")
    ax.set(title=f"{KINDS[k]}\n({n_kind[k] / n_kind.sum():.0%} of the test sentences)", xlabel="error (left = better)")
axes[0].set_yticks(range(len(sources)), sources)
axes[0].invert_yaxis()
axes[0].set_xlim(left=0)
fig.suptitle(f"The reader's error after each source of evidence ({len(grids)} latents, 95% intervals, dotted: one excerpt)")
plt.show()

print(pd.DataFrame({name: np.nanmean(scores[name], axis=0)[:4].round(3) for name in STYLE}, index=["all test sentences", *KINDS]).T.to_string())
dealt = [[errors(g, calls, predict_test, acts=utils.shuffled_acts(g.probe, 1000 * seed + j)) for j, (g, calls) in enumerate(zip(grids, agent_calls["Qwen, repaired"]))] for seed in range(20)]
print("Qwen, repaired, but with each latent's answers dealt out at random:", np.nanmean(np.mean(dealt, axis=0), axis=0)[:4].round(3))
print("\ndifference over all test sentences, 95% interval over latents (negative = your controller is better)")
for name in ["random edits", "fixed plan, all yes", "fixed plan, all no"]:
    print(f"  your controller - {name}: {show_difference(scores['your controller'], scores[name])}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/evidence_by_test.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** which evidence would you recommend if you had only the left panel, and if you had only the right one? And did it pay off to react to the answers?

<details>
<summary>Answer</summary>

**Left:** more excerpts, with an error of 0.066 (your controller: 0.123). A reader that has seen seven excerpts fire expects the next ones to fire, and they do.

**Right:** experiments. Your controller takes the error from 0.107 to 0.071, and six more excerpts double it: they all said "yes", so they never told the reader where the latent stops firing.

**For this told reader, the kind of evidence matters a lot, reacting to it hardly.** Your controller beats random edits by only 0.012. The all-yes plan never looks at an answer, and we can't tell it from your controller (-0.004, from -0.021 to
+0.012). The all-no plan is clearly worse (by 0.049). So a good list, written in advance, is enough, if you know which one is good.

**Qwen's answers are worth little on the edits.** Deal each latent's answers out at random, and the error on the edits doesn't get worse (0.226 against 0.230). Over all test sentences it does (0.200 against 0.172).

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - how could the reader know?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

No code this time. Your controller has the lowest error. Before you believe it, look at whatever seems too good: for the US states, the reader expected a hit on *Kansas* (0.88) but not on *river* (0.10), and neither word was in its probe grid. Two explanations:

- **A, it generalised:** from Nebraska, Pennsylvania and Alabama, the reader worked out what the latent is looking for.
- **B, it was told:** something in our code tells the reader which of the new words are of the right kind.

1. If B is right, which line of the code above does the telling?
2. How would you test it? What do A and B predict for *Kansas* in your test?

<details>
<summary>Answer</summary>

1. `grid_table(test)`, in `predict_test`. It is built from `n_excerpt_contexts` and `n_excerpt_words` of the *test* grid, so it says which of the new words and contexts were cut out of the latent's own excerpts. A reader that believes in "excerpt words" can cash in this hint.
2. Build the table from what the reader has *seen*, the probe grid. Under A, *Kansas* stays near 0.88. Under B, it drops to where *river* is.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `blind_predictions`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Build the table again, using only what the reader has seen. The word of a test sentence

- is "this word" if it is the first word of `probe.words`;
- is an "excerpt word" if it is one of the first `probe.n_excerpt_words` words of `probe.words`;
- is always "any word".

The three context sets work the same way, with `probe.contexts` and `probe.n_excerpt_contexts`. Compare words and contexts as strings. Return an array of shape
`(9, n_test_contexts * n_test_words)` with the rows in the order of `EDIT_HYPOTHESES` and the cells numbered row by row, like the test grid.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def blind_predictions(probe, test) -> np.ndarray:
    """What the nine explanations predict for every cell of `test`, for a reader who knows only the probe grid."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    word_sets = probe.words[:1], probe.words[: probe.n_excerpt_words], test.words
    context_sets = probe.contexts[:1], probe.contexts[: probe.n_excerpt_contexts], test.contexts
    return np.array(
        [
            [float(word in words and context in contexts) for context in test.contexts for word in test.words]
            for words in word_sets
            for contexts in context_sets
        ]
    )
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_blind_predictions(blind_predictions)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Write down the three sets of words as three lists first, then the three sets of contexts. Which of the six may you take from `test`?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `run_comparison`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Now run the whole comparison with and without the hint: same evidence, same reader, same test sentences. It also needs a control that we have left out so far, a reader that ignores all evidence and says the same number about every
sentence.

- `sources[name]` is a list of runs, and a run holds one list of calls per latent. (Random edits come with 20 runs, the others with one.) For each source, compute `held_out_error` on the cells in `grid.test_cells`, once with
  `predict_test(grid.probe, grid.test)`, which gives the hint, and once with `blind_predictions`. Average over runs and latents. `grid_table(grid.probe)` is the reader's own table, `fires(acts)` turns activations into responses, and
  `sigma` is `SIGMA`.
- For `CONTROL`, the number is the share of all test sentences, of all latents together, on which the latent fires. Average its error over latents too, and return it for both readers. (That share is computed from the test answers, so the control knows something that no real reader could.)

**Make a prediction first:** which sources will still beat the control when the hint goes?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

CONTROL = "the same guess for every sentence"


def run_comparison(grids, sources) -> dict[str, tuple[float, float]]:
    """{source: (error of the told reader, error of the blind reader)}, and the same for CONTROL."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    truths = [fires(g.test.acts)[g.test_cells] for g in grids]

    def error(j, calls, predictions_for):
        g = grids[j]
        test_predictions = predictions_for(g.probe, g.test)[:, g.test_cells]
        return held_out_error(grid_table(g.probe), fires(g.probe.acts), calls, test_predictions, truths[j], SIGMA)

    results = {}
    for name, runs in sources.items():
        results[name] = tuple(
            float(np.mean([error(j, calls, predictions_for) for run in runs for j, calls in enumerate(run)]))
            for predictions_for in (predict_test, blind_predictions)
        )
    share = np.concatenate(truths).mean()
    guess = float(np.mean([((truth - share) ** 2).mean() for truth in truths]))
    results[CONTROL] = (guess, guess)  # it never looks at the evidence, so the hint makes no difference
    return results
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_run_comparison(run_comparison)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - my control doesn't pass</summary>

An error of 0.25 means that it guesses 0.5. How often do the latents really fire on these sentences?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
One more control before you look. The **hint-only** reader gets the hint and no evidence whatsoever. The hint sorts the test sentences into nine types (this word, an excerpt word or an unrelated one, and the same for the context). For each type, this reader says how often the *other* 58 latents fire on it.

**Make a prediction:** the constant guess has an error of 0.248 and your controller, with the hint, 0.143. Where in between will hint-only be?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

comparison = run_comparison(grids, evidence)
test_answers = [fires(g.test.acts)[g.test_cells] for g in grids]


def hint_types(grid):
    """The type of every test sentence, 0 to 8: this word, an excerpt word or an unrelated word, and the same for its context."""
    rows, columns = np.divmod(np.array(grid.test_cells), len(grid.test.words))
    word_kind = (columns >= 1).astype(int) + (columns >= grid.test.n_excerpt_words)
    context_kind = (rows >= 1).astype(int) + (rows >= grid.test.n_excerpt_contexts)
    return 3 * word_kind + context_kind


types = [hint_types(g) for g in grids]
hint_errors = []
for j, truth in enumerate(test_answers):
    other_types = np.concatenate(types[:j] + types[j + 1 :])
    other_answers = np.concatenate(test_answers[:j] + test_answers[j + 1 :])
    guesses = np.array([other_answers[other_types == k].mean() for k in types[j]])
    hint_errors.append([((guesses - truth) ** 2).mean()])
hint_errors = np.array(hint_errors)

fig, ax = plt.subplots(figsize=(9.5, 6.2), layout="constrained")
guess = comparison[CONTROL][0]
ax.axhspan(guess, 1, color="#f6eeeb", zorder=0)
ax.hlines(guess, -0.75, 1, color="black", lw=2, ls="--")
ax.text(-0.73, guess - 0.003, f"{CONTROL}: {guess:.3f}", va="top", weight="bold")
ax.text(-0.73, 0.375, "worse than a reader that ignores all evidence", va="top", color="#8a6a60")
labels = {name: name for name in evidence} | {"one excerpt": "no further evidence"}
for name in evidence:
    ax.plot([0, 1], comparison[name], marker=STYLE[name][1], ms=9, lw=2, color=STYLE[name][0])
ax.plot(0, hint_errors.mean(), marker="*", ms=18, color="#d18f00")
left = {labels[name]: (comparison[name][0], STYLE[name][0]) for name in evidence} | {"HINT ONLY, no evidence": (hint_errors.mean(), "#b57a00")}
right = {labels[name]: (comparison[name][1], STYLE[name][0]) for name in evidence}
for x, side, align, column in ((0, -1, "right", left), (1, 1, "left", right)):
    height = -1
    for name, (value, color) in sorted(column.items(), key=lambda item: item[1][0]):
        height = max(value, height + 0.01)  # labels of close values move apart
        ax.text(x + 0.05 * side, height, f"{name} {value:.3f}", ha=align, va="center", color=color, weight="bold" if "HINT" in name else None)
ax.set(xticks=[0, 1], xticklabels=["told which test words\nare excerpt words", "blind"], xlim=(-0.75, 1.7), ylim=(0.13, 0.38))
ax.set_ylabel("error over all test sentences (lower = better)")
ax.spines[["top", "right", "bottom"]].set_visible(False)
ax.set_title("The same evidence, the same reader, with and without the hint")
plt.show()

show_sentences(states, len(states.test.contexts) - 1, told=expected, blind=reader_expects(states, calls, blind_predictions))
print(f"\nThe latents fire on {np.concatenate(test_answers).mean():.0%} of the test sentences.")
print("your controller, told - hint only:", show_difference(scores["your controller"], hint_errors))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/told_and_blind.png" width="750">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** how much of your controller's 0.143 did it earn with its experiments? And which evidence would you recommend to the blind reader?

<details>
<summary>Answer</summary>

**Very little.** The hint takes the error from 0.248 to 0.160 before the reader has seen any evidence. Your controller's experiments bring it down by another 0.017, and the interval (-0.036 to +0.001) includes 0.

**Without the hint, the order turns around.** Now top excerpts look best (0.246), and your controller is no better than no further evidence (0.318 against 0.312). Its experiments rule out "it fires on everything", so *Kansas*
drops to 0.10, next to *river*. Top excerpts leave that rule alive, and on this test it is a lucky mistake. Of the two fixed plans, all-no (0.250) now beats your controller, and all-yes (0.364) loses to it.

**But look at the dashed line.** One number for every sentence does about as well as the best of them.

Do experiments make a reader *worse*? That depends on something we chose.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - choose the winner by choosing the test

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

No code. The next cell splits the blind reader's error into **related** test sentences (cut from the latent's own later excerpts, the first two kinds) and **unrelated** ones. Run it, then work out with pen and paper:

1. Which evidence wins on each kind of sentence?
2. In our test, 37% of the sentences are unrelated (40% if you average over latents, as the errors do). Suppose you could choose that share. At which share would top excerpts and your controller be equally good?
3. You want to know how well an explanation works on ordinary text. Which share would be realistic?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

blind_scores = score_sources(blind_predictions)
by_kind = pd.DataFrame({name: np.nanmean(blind_scores[name], axis=0)[[4, 3]] for name in evidence}, index=["related", "unrelated"]).T
print("error of the blind reader")
print(by_kind.round(3).to_string())
latents = [g.latent for g in grids]
explain_acts = utils.sae_acts(gpt2, sae8, excerpt_tokens, latents)
print(f"\nOn ordinary text, these latents fire on {(explain_acts >= 0.1 * explain_acts.amax(dim=(0, 1))).float().mean():.2%} of all tokens.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next cell checks answer 2.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

related_answers, unrelated_answers = [[truth[(test_kinds(g)[1] == 2) == unrelated] for g, truth in zip(grids, test_answers)] for unrelated in (False, True)]


def best_constant(share):
    """The error of the best single guess, if `share` of the test sentences are unrelated."""
    guess = (1 - share) * np.concatenate(related_answers).mean() + share * np.concatenate(unrelated_answers).mean()
    on_related, on_unrelated = [np.mean([((truth - guess) ** 2).mean() for truth in answers if len(truth)]) for answers in (related_answers, unrelated_answers)]
    return (1 - share) * on_related + share * on_unrelated


shares = np.linspace(0, 1, 101)
fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
for name in ["more top excerpts", "your controller"]:
    ax.plot(shares, (1 - shares) * by_kind.loc[name, "related"] + shares * by_kind.loc[name, "unrelated"], color=STYLE[name][0], lw=2.5, label=name)
ax.plot(shares, [best_constant(share) for share in shares], color="black", ls="--", lw=1.5, label="the best constant guess for each test")
ax.axvline(n_kind[2] / n_kind.sum(), color="grey", ls=":")
ax.text(n_kind[2] / n_kind.sum() + 0.01, 0.02, "our test", color="grey")
gap = by_kind.loc["your controller"] - by_kind.loc["more top excerpts"]
even = gap["related"] / (gap["related"] - gap["unrelated"])
ax.plot(even, (1 - even) * by_kind.loc["your controller", "related"] + even * by_kind.loc["your controller", "unrelated"], "o", ms=13, mfc="none", mec="black", mew=2)
ax.set(xlabel="share of unrelated sentences in the test", ylabel="error of the blind reader", xlim=(0, 1), ylim=(0, 0.5))
ax.legend()
plt.show()
print(f"top excerpts and your controller draw when {even:.0%} of the test sentences are unrelated")
guess = np.concatenate(unrelated_answers).mean()
constant_on_unrelated = np.array([[((truth - guess) ** 2).mean()] for truth in unrelated_answers])
print("unrelated sentences only, blind reader:")
print("  your controller - more top excerpts:", show_difference(blind_scores["your controller"][:, 3:4], blind_scores["more top excerpts"][:, 3:4]))
print("  your controller - the best constant guess:", show_difference(blind_scores["your controller"][:, 3:4], constant_on_unrelated))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/test_mix.png" width="750">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Answer</summary>

1. Top excerpts win on related sentences (0.328 against 0.478), and your controller on unrelated ones (0.075 against 0.124).
2. The error for a share $s$ is $(1 - s)$ times the first number plus $s$ times the second. The two lines cross at $s = 0.150 / (0.150 + 0.048)$, about three quarters.
3. Close to 1. On ordinary text these latents fire on 0.15% of all tokens. At that end your controller's evidence is best, and it even beats the best constant guess (by 0.017, from 0.009 to 0.025). (Ordinary sentences differ from our unrelated ones, so trust the direction, not the size.)

**The test decided who wins.** Nothing about the evidence changes along this axis. When somebody shows you that one kind of evidence is better, ask what the test was made of.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is the reader too sure of itself?

The blind reader gives *Kansas* a chance of 0.10. If its predictions were **calibrated**, sentences with a 0.10 would fire about 10% of the time. That can be mended without any new evidence: replace every prediction $p$ by $a + b\,p$, with one straight line for all latents, fitted on the *other* 58.

We thought of this only after seeing the blind errors, so take it as a hint, not a test.

**Make a prediction first:** will your controller's lead over top excerpts survive in the told reader? And will its deficit in the blind one?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def straightened(runs, predictions_for):
    """The errors (one per latent) if every prediction p becomes a + b * p. The line is fitted on the other latents."""
    p = [np.array([reader_expects(g, run[j], predictions_for)[g.test_cells] for run in runs]) for j, g in enumerate(grids)]
    y = [np.broadcast_to(answers, p_j.shape) for answers, p_j in zip(test_answers, p)]
    result = []
    for j in range(len(grids)):
        others = [i for i in range(len(grids)) if i != j]
        b, a = np.polyfit(np.concatenate([p[i].ravel() for i in others]), np.concatenate([y[i].ravel() for i in others]), 1)
        result.append([((np.clip(a + b * p[j], 0, 1) - y[j]) ** 2).mean()])
    return np.array(result)


readers = {
    "told": scores,
    "blind": blind_scores,
    "told, corrected": {name: straightened(runs, predict_test) for name, runs in evidence.items()},
    "blind, corrected": {name: straightened(runs, blind_predictions) for name, runs in evidence.items()},
}
print("error over all test sentences")
print(pd.DataFrame({title: {name: values[name][:, 0].mean() for name in evidence} for title, values in readers.items()}).round(3).to_string())
pairs = [
    ("your controller", "more top excerpts"),
    ("more top excerpts", "one excerpt"),
    ("your controller", "random edits"),
    ("your controller", "fixed plan, all yes"),
    ("your controller", "fixed plan, all no"),
    ("Qwen, repaired", "random edits"),
]

fig, axes = plt.subplots(1, 2, figsize=(13, 3.9), sharey=True, sharex=True, layout="constrained")
for ax, reader in zip(axes, ["told", "blind"]):
    for shift, title, face in ((-0.17, reader, "white"), (0.17, f"{reader}, corrected", "#2a6f97")):
        rows = np.array([difference(readers[title][a], readers[title][b]) for a, b in pairs])
        ax.errorbar(rows[:, 0], np.arange(len(pairs)) + shift, xerr=[rows[:, 0] - rows[:, 1], rows[:, 2] - rows[:, 0]], fmt="o", ms=8, mfc=face, color="#2a6f97", capsize=3, label=title)
        for y, (mean, low, high) in enumerate(rows):
            ax.text(0.14, y + shift, f"{mean:+.3f}  [{low:+.3f}, {high:+.3f}]", va="center", fontsize=8)
    ax.axvline(0, color="black", lw=1)
    ax.set(title=f"the {reader} reader", xlabel="difference in error (left = the first one is better)", xlim=(-0.16, 0.28), xticks=[-0.1, 0, 0.1])
    ax.legend(loc="lower left", fontsize=8)
axes[0].set_yticks(range(len(pairs)), [f"{a} - {b}" for a, b in pairs])
axes[0].set_ylim(len(pairs) - 0.4, -0.6)
fig.suptitle("Before and after the straight line (95% intervals over latents)")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/corrected_differences.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** which claims survive the correction? And did the repaired agent meet the criterion from Part 3?

<details>
<summary>Answer</summary>

**Top excerpts were never bad evidence.** For the told reader, they went from doing harm (+0.072 against no further evidence) to helping a little (-0.015). The reader had drawn too broad a conclusion from them. Your controller's
lead over them shrinks from 0.116 to 0.025, and its deficit in the blind reader turns into a tiny lead, below 0.01.

**Reacting to the answers:** the gain stays small, and it depends on the reader. Told and corrected, your controller is 0.014 ahead of random edits and 0.013 ahead of the all-yes plan (from -0.025 to 0.000). Blind and corrected, the all-no plan has the lowest error of all.

**The agent didn't meet the criterion.** Told, Qwen's evidence is no better than random edits (+0.016, from -0.003 to +0.036), and once corrected it's worse (+0.019, from +0.005 to +0.033). Blind, it is worse too (+0.030, from +0.002 to +0.057). For this reader, there is no sign that it chooses well.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From evidence to an explanation

In [7.2], and in MAIA, a language model reads the evidence and writes a sentence, and that sentence is scored. What it reads is up to you.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `explanation_messages`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

`evidence` is a list of `(sentence, activation)` pairs; the activation is the latent's response, from 0 to 10, on the **last word** of the sentence. Return a chat (a list of `{"role", "content"}` dictionaries, ending with a `user`
message) that gets a small model to write one short phrase saying what the latent responds to.

Every sentence must appear on a line with its activation, written with one decimal. That includes the sentences on which **nothing happened**, so say what a 0 means. One or two solved examples help a small model more than a longer
instruction, but it copies their form: if every solved answer names a single word, so will every new one.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def explanation_messages(evidence: list[tuple[str, float]]) -> list[dict[str, str]]:
    """The chat that asks a language model to explain a latent from sentences and the activation on their last word."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    system = (
        "You are an interpretability researcher. You see short texts and how strongly one feature of a language model "
        "fires on the LAST word of each text, from 0 to 10. Say in one short phrase what the feature responds to. "
        "If the same word gives 0 in another context, name the context it needs. "
        "A 0 means that the feature did not fire, so your phrase must not cover that text."
    )
    red = [("The door was painted red", 9.0), ("My sister bought a red", 7.5), ("He wrote the word red", 8.1), ("The door was painted table", 0.0)]
    year = [("We wish you a happy new year", 9.4), ("They met in the new year", 6.8), ("He wrote the word year", 0.0), ("We wish you a happy new table", 0.0)]
    animals = [("She was afraid of the spider", 8.8), ("They fed the horse", 8.1), ("He wrote the word tiger", 7.2), ("They fed the table", 0.0)]
    solved = [(red, 'the word "red", in any context'), (year, 'the word "year" after "new"'), (animals, "names of animals")]

    def log(pairs):
        return "\n".join(f"{sentence!r} -> {activation:.1f}" for sentence, activation in pairs)

    messages = [{"role": "system", "content": system}]
    for example, answer in solved:
        messages += [{"role": "user", "content": log(example)}, {"role": "assistant", "content": answer}]
    return messages + [{"role": "user", "content": log(evidence)}]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_explanation_messages(explanation_messages)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We write one explanation per latent from each source of evidence. **[7.2]'s explainer** reads the top 7 excerpts too, but with more text around them, the tokens marked on which the latent fires, and a list of the strongest ones.
Three controls: the explanation of **another latent**, one **generic** phrase for all latents, and a **nonsense** phrase.

[7.2]'s simulator reads each explanation and predicts activations, and we correlate them with the real ones: 1 is perfect, and unrelated predictions score 0 on average. Two scores:

- **the usual score**: on corpus text, the latent's 8 strongest excerpts from documents that no explainer has seen and 8 random ones;
- **the edit score**: on the last word of every test sentence from the grids.

**Make a prediction first:** will your controller's experiments make better explanations than six more top excerpts? And how much will the three controls score?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def evidence_lines(grid, calls):
    """The (sentence, activation) pairs behind a list of calls, starting with the strongest excerpt; a repeated call adds nothing."""
    cells = dict.fromkeys([0, *calls])
    acts = grid.probe.acts.ravel()
    return [("".join(grid.probe.tokens[cell]).replace("\n", "↵"), float(acts[cell])) for cell in cells]


explanations = {}
for name in ["more top excerpts", "Qwen, repaired", "random edits", "your controller"]:
    # one draw of random edits per latent, a different one for each
    calls = [random_calls(g, seed=j) for j, g in enumerate(grids)] if name == "random edits" else evidence[name][0]
    chats = [explanation_messages(evidence_lines(g, c)) for g, c in zip(grids, calls)]
    explanations[name] = [verbalizers.clean_explanation(r) for r in utils.generate_chat(qwen_tokenizer, qwen, chats, max_new_tokens=50)]
explanations["[7.2]'s explainer"] = verbalizers.explain_units(gpt2, excerpt_tokens, explain_acts, qwen_tokenizer, qwen, k=7)  # excerpts 8 to 13 are test material
for j in [3, 34, 32]:
    print(f"latent {latents[j]}")
    for name in explanations:
        print(f"  {name:>17}: {explanations[name][j]}")

explanations["another latent's"] = explanations["your controller"][1:] + explanations["your controller"][:1]
explanations["generic"] = ["ordinary words in English text"] * len(grids)
explanations["nonsense"] = ["blue Tuesdays under a spoon"] * len(grids)

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

corpus_acts = utils.sae_acts(gpt2, sae8, score_tokens, latents)
windows = []
for j in range(len(grids)):
    places = verbalizers.scoring_examples(corpus_acts[..., j], t.Generator().manual_seed(j), n_top=8, n_random=8)
    windows.append([verbalizers.get_window(gpt2, score_tokens, corpus_acts[..., j], seq, pos) for seq, pos in places])


def usual_scores(texts):
    """[7.2]'s simulation score on 8 top and 8 random corpus excerpts, one number per latent."""
    requests = [(text, toks) for text, latent_windows in zip(texts, windows) for toks, _ in latent_windows]
    predicted = iter(utils.simulate_activations(qwen_tokenizer, qwen, requests))
    return np.array([verbalizers.correlation_score(t.cat([next(predicted) for _ in w]), t.cat([acts for _, acts in w])) for w in windows])


def edit_scores(texts):
    """Correlation between simulated and real activations on the last word of every test sentence, one number per latent."""
    predicted = iter(utils.simulate_activations(qwen_tokenizer, qwen, [(text, g.test.tokens[cell]) for text, g in zip(texts, grids) for cell in g.test_cells]))
    real = [t.tensor(g.test.acts.ravel()[g.test_cells], dtype=t.float32) for g in grids]
    return np.array([verbalizers.correlation_score(t.stack([next(predicted)[-1] for _ in acts]), acts) for acts in real])


explanation_scores = {name: np.stack([usual_scores(texts), edit_scores(texts)], axis=1) for name, texts in explanations.items()}
table = {}
for name, values in explanation_scores.items():
    table[name] = {}
    for part, score in enumerate(["usual score", "edit score"]):
        table[name][score] = f"{values[:, part].mean():.3f}"
        table[name]["minus top excerpts" + " " * part] = "" if name == "more top excerpts" else show_difference(values, explanation_scores["more top excerpts"], part)
print("mean score of the explanations (higher = better), and the difference from top excerpts with its 95% interval")
print(pd.DataFrame(table).T.to_string())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Click to see the expected output (the table)</summary>

<pre style="white-space:pre">mean score of the explanations (higher = better), and the difference from top excerpts with its 95% interval
                  usual score       minus top excerpts edit score      minus top excerpts 
more top excerpts       0.106                               0.188                         
Qwen, repaired          0.118  +0.012 [-0.024, +0.050]      0.225  +0.037 [-0.035, +0.112]
random edits            0.093  -0.013 [-0.052, +0.022]      0.111  -0.078 [-0.139, -0.021]
your controller         0.112  +0.006 [-0.027, +0.038]      0.202  +0.014 [-0.059, +0.088]
[7.2]'s explainer       0.193  +0.088 [+0.048, +0.131]      0.231  +0.042 [-0.019, +0.104]
another latent's        0.048  -0.058 [-0.099, -0.021]      0.087  -0.102 [-0.169, -0.038]
generic                 0.048  -0.058 [-0.096, -0.024]     -0.003  -0.191 [-0.250, -0.133]
nonsense                0.048  -0.058 [-0.097, -0.023]      0.111  -0.077 [-0.139, -0.020]</pre>

</details>

**Question:** which evidence makes the best explanations? And what do the controls tell you about a score of 0.2? (Your numbers will differ: they depend on your prompt.)

<details>
<summary>Answer</summary>

**Experiments or excerpts? We can't tell.** Your controller's experiments beat top excerpts by 0.014 on the edits, but the interval runs from -0.059 to +0.088.

**A low score means nothing.** On corpus text, each of the three controls gets 0.048. On the edits, the nonsense phrase gets 0.111, exactly as much as the explanations from random edits.

**A point for the agent.** On the edits, Qwen's experiments make better explanations than random ones (0.225 against 0.111). This comparison wasn't planned, and it rests on one random draw.

**Again, look at the reader.** For latent 6699, your controller had seen three states fire, and Qwen wrote *the word "Nebraska"*. [7.2]'s explainer sees top excerpts too, but with more text around them, and that is worth 0.088 on the usual score. On corpus text, showing the evidence better helped more than choosing it better.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣: what you can claim, and why

| claim | the experiment behind it |
|---|---|
| Latents that look the same on their top excerpts follow different rules. | one edit per word and per context |
| Never run an experiment whose result you know. Beyond that, a clever choice adds little. | the race of four policies, and the plan that never looks at an answer |
| Qwen picks the letter H, whatever is written behind it. | the sentence and the letters, moved around on the menu |
| The repaired agent runs more experiments, but they teach a reader of nine rules no more than random ones. | Qwen against random edits, told and blind |
| Most of what the told reader knows, it was told. | the hint-only control |
| Which evidence is best depends on the test. | the same errors, split by the kind of sentence |

When you report a score, report what it was allowed to know, and what the test was made of.

**And your bet from the introduction?** Nobody wins it outright. Experiments show where a latent *stops* firing, and excerpts that the next excerpt will fire too. The agent's experiments beat random ones only as material for explanations, and there we can't tell them from excerpts.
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
About 20 minutes. Five questions about runs you haven't seen, each a line or two of code away from one you have. Don't run them until you've answered.

1. Answer every question in `my_answers` below, with one sentence of reasoning in `my_reasons`.
2. Run the cell after it to score yourself with `quiz.score(my_answers)`.
3. Open each **Reveal** for the real numbers.

The right interval gives full points and any other interval gives nothing.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q1 (Easy): a different first observation

**From the lesson.** Starting from a red circle that fired, your controller ran 3 experiments to identify `warm thing`.

**This question changes.** The first observation is a red **star** that fired. The unit is still `warm thing`.

```diff
- run_controller(planted_predictions, respond, {RED_CIRCLE: 1.0}, budget=6)
+ run_controller(planted_predictions, respond, {PROBES.index(("red", "star")): 1.0}, budget=6)
```

**Question.** How many experiments does the controller run before it has identified the unit?

| a | b | c | d | e |
|---|---|---|---|---|
| 0 | 1 | 2 | 3 | 4 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q2 (Medium): ask all your questions at once

**From the lesson.** Starting from the red circle, your controller identified all nine planted units with at most 4 experiments, updating its weights after every response.

**This question changes.** No updates. You fix a **batch** of objects in advance, as cleverly as you like, and run all of them before you compute the weights.

```diff
- run_controller(planted_predictions, respond, {RED_CIRCLE: 1.0}, budget=6)
+ observed = {RED_CIRCLE: 1.0, **{p: respond(p) for p in batch}}     # the same batch for every unit
+ hypothesis_weights(planted_predictions, observed, sigma=0.1)
```

**Question.** How many objects does the smallest batch have that identifies all nine units? 

| a | b | c | d | e |
|---|---|---|---|---|
| 4 or fewer | 5 or 6 | 7 to 9 | 10 to 14 | 15 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q3 (Medium): an early layer

**From the lesson.** After `"He wrote the word"`, layer-8 latents fired on 28% of the words from their top excerpts (the middle panel of the first figure).

**This question changes.** The latents come from the SAE at layer 2 (`blocks.2.hook_resid_pre`), after two blocks of attention and MLP.

```diff
- sae8 = utils.load_sae(8, device)
+ sae2 = utils.load_sae(2, device)
```

**Question.** On what fraction of the cells in that panel do the layer-2 latents fire?

| a | b | c | d | e |
|---|---|---|---|---|
| below 35% | 35% to 70% | 70% to 85% | 85% to 95% | 95% or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q4 (Hard): the whole grid

**From the lesson.** The blind reader had an error of 0.312 after one excerpt. Six more top excerpts took it to 0.246, and your controller's six experiments to 0.318. The same guess for every sentence got 0.248.

**This question changes.** The budget is gone. The blind reader sees the latent's answer for **every** cell of the probe grid, excerpts and experiments alike.

```diff
- calls = controller_calls(g, g.probe.acts)
+ calls = range(g.probe.acts.size)
```

**Question.** What is its mean error over all test sentences now?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.22 | 0.22 to 0.28 | 0.28 to 0.34 | 0.34 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q5 (Hard): no menu

**From the lesson.** Choosing from a menu, before the repair, Qwen spent 40% of its calls on a cell whose answer was already known.

**This question changes.** The menu is gone. Qwen reads the latent's 5 strongest excerpts and writes **its own sentences**: `{"tool": "activation", "text": "..."}`. It gets 8 calls for each of the first 32 latents, and there is no repair. The prompt still contains all its earlier calls and their results.

```diff
- run_llm_agents(propose, [utils.grid_brief(g.probe) for g in grids], grid_tools, 6)
+ run_llm_agents(propose, [utils.text_brief(...) for g in grids[:32]], text_tools, 8)
```

**Question.** What fraction of all calls repeats a sentence that Qwen has already sent to the same latent (ignoring upper and lower case)?

| a | b | c | d | e |
|---|---|---|---|---|
| below 20% | 20% to 40% | 40% to 60% | 60% to 85% | 85% or more |

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {  # one letter each, "a" to "e"
    "Q1": "",
    "Q2": "",
    "Q3": "",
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
from quiz import Interval, Quiz

quiz = Quiz(
    {
        "Q1": Interval("c", points=1),
        "Q2": Interval("a", points=2),
        "Q3": Interval("b", points=2),
        "Q4": Interval("e", points=3),
        "Q5": Interval("d", points=3),
    }
)
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Reveal Q1</summary>

**c, 2 experiments** (1 point).

Only three of the nine explanations predict that a red star fires: `red thing`, `warm thing` and `any thing`. `warm thing` sits in the middle, so it takes an orange object to rule out the first, and a green one to rule out the last.

</details>

<details>
<summary>Reveal Q2</summary>

**a, 4 objects** (2 points), as many as your controller needs with updates. For example the red octagon, the red square, the orange circle and the green circle: the first two find the shapes, the last two the colours.

Such batches are rare: 9 of 10,626, and none of them contains the orange octagon, the best *single* experiment. The four objects that rank highest on your first map identify at most 7 of the nine units, because many of them tell you the same thing. A plan made in advance has to be chosen as a *set*.

</details>

<details>
<summary>Reveal Q3</summary>

**b, 55%** of the cells (2 points), for 55 layer-2 latents that pass the positive control. At layer 8 it was 28%.

At layer 2 the residual stream is still mostly about the current token, so for more latents the word is enough. But two attention layers have already run, and nearly half of these cells need something from the context. If you
chose d or e, you took the early layers for a lookup table of tokens. Choosing c is a milder form of that mistake.

</details>

<details>
<summary>Reveal Q4</summary>

**e, 0.379** (3 points): this reader knows the most, and predicts the worst.

The zeros in the last columns and row speak against "any word" and "any context". Without these rules, a blind reader expects nothing from new words or in new contexts. Even the told reader does worse with the whole grid (0.163) than with six
experiments (0.143): none of the nine rules is quite right, but 70 answers make it sure of one. If you chose a or b, you expected more true data to give better predictions. That holds if one of the explanations is true.

</details>

<details>
<summary>Reveal Q5</summary>

**d, 69%** of calls are repeats (3 points), and another 5% are rejected. For 13 of the 32 latents, Qwen sends the same sentence over and over, and it never gets beyond five different ones. Some of these are copied from the excerpts in its brief, so even a first call can repeat a known result.

If you chose a or b, you assumed that a model with its whole history in the prompt uses it.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The cell below runs every quiz question and checks the written key against the runs.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

QUIZ_EDGES = {"Q1": [1, 2, 3, 4], "Q2": [5, 7, 10, 15], "Q3": [0.35, 0.7, 0.85, 0.95], "Q4": [0.15, 0.22, 0.28, 0.34], "Q5": [0.2, 0.4, 0.6, 0.85]}
quiz_values = {}

# Q1: the first observation is a red star
warm_thing, red_star = HYPOTHESES.index("warm thing"), PROBES.index(("red", "star"))
q1_run = run_controller(planted_predictions, lambda p: planted_predictions[warm_thing, p], {red_star: 1.0}, budget=6)
quiz_values["Q1"] = len(q1_run["order"])

# Q2: the smallest batch that is fixed in advance and identifies all nine units (all of them have to answer differently)
def units_identified(batch):
    answers = [tuple(row) for row in planted_predictions[:, list(batch)]]
    return sum(answers.count(answer) == 1 for answer in answers)


others = [p for p in range(len(PROBES)) if p != RED_CIRCLE]
for size in range(1, len(others) + 1):
    batches = list(itertools.combinations(others, size))
    good = [batch for batch in batches if units_identified(batch) == len(HYPOTHESES)]
    if good:
        break
quiz_values["Q2"] = size
first_map = probe_disagreement(planted_predictions, hypothesis_weights(planted_predictions, {RED_CIRCLE: 1.0}, sigma=0.1)).round(9)
fourth = np.sort(first_map)[-4]
clear, tied = [p for p in others if first_map[p] > fourth], [p for p in others if first_map[p] == fourth]
ranked = [units_identified([*clear, *rest]) for rest in itertools.combinations(tied, 4 - len(clear))]  # every way to break the ties

# Q3: layer 2
sae2 = utils.load_sae(2, device)
grids2 = utils.build_edit_grids(gpt2, sae2, excerpt_tokens, utils.pick_latents(gpt2, sae2, excerpt_tokens, 64, seed=0))
grids2 = [g for g in grids2 if g.probe.acts[0, 0] >= 5]
views2 = np.array([one_edit_views(g.probe) for g in grids2])
quiz_values["Q3"] = float((views2[:, 1] >= FIRES).mean())

# Q4: the answer for every cell
whole_grid = {title: np.mean([errors(g, range(g.probe.acts.size), reader)[0] for g in grids]) for title, reader in {"told": predict_test, "blind": blind_predictions}.items()}
quiz_values["Q4"] = float(whole_grid["blind"])

# Q5: Qwen writes its own sentences
text_latents = [g.latent for g in grids[:32]]
text_acts = utils.sae_acts(gpt2, sae8, excerpt_tokens, text_latents)
text_histories = run_llm_agents(
    propose,
    [utils.text_brief(gpt2, excerpt_tokens, text_acts[..., j]) for j in range(len(text_latents))],
    [utils.TextWorld(gpt2, sae8, latent, text_acts[..., j].max().item()).tool for j, latent in enumerate(text_latents)],
    budget=8,
)
text_labels = [label_calls(history) for history in text_histories]
quiz_values["Q5"] = float(np.mean([label == "repeated" for labels in text_labels for label in labels]))

print(f"Q1: {quiz_values['Q1']} experiment(s), {q1_run['reason']}")
print(f"Q2: {size} objects; {len(good)} of {len(batches):,} batches of that size work, for example {', '.join(' '.join(PROBES[p]) for p in good[0])}")
best_single = int(first_map.argmax())
print(f"    the best single experiment, {' '.join(PROBES[best_single])}, is in {sum(best_single in batch for batch in good)} of them")
print(f"    the four objects that rank highest on the first map identify {min(ranked)} to {max(ranked)} units, depending on how ties are broken")
print(f"Q3: {quiz_values['Q3']:.0%} of the cells, for {len(grids2)} layer-2 latents")
print(f"Q4: error {whole_grid['blind']:.3f} for the blind reader, and {whole_grid['told']:.3f} for the told one")
print(f"Q5: {quiz_values['Q5']:.0%} of calls repeated, {np.mean([label == 'rejected' for labels in text_labels for label in labels]):.0%} rejected; first-time sentences per latent: {[labels.count('new') for labels in text_labels]}")
for question, edges in QUIZ_EDGES.items():
    letter = "abcde"[sum(quiz_values[question] >= edge for edge in edges)]
    assert letter == quiz.questions[question].key, f"{question}: the run gives {letter}, the key says {quiz.questions[question].key}"
print("The written key matches these runs.")
if t.cuda.is_available():
    print(f"Peak GPU memory in this notebook: {t.cuda.max_memory_allocated() / 2**30:.1f} GB")

fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), width_ratios=[1.2, 0.8, 1.3, 1.2])
axes[0].bar(["one at a time,\nupdating", "best four,\nfixed", "top four of\nthe first map"], [9, units_identified(good[0]), np.mean(ranked)], color=["#2a6f97", "#7a5195", "#888888"])
axes[0].errorbar(2, np.mean(ranked), yerr=[[np.mean(ranked) - min(ranked)], [max(ranked) - np.mean(ranked)]], color="black", capsize=4)
axes[0].set(title="Q2: units identified with 4 experiments", ylim=(0, 9.5))
axes[1].bar(["layer 8", "layer 2"], [(views[:, 1] >= FIRES).mean(), quiz_values["Q3"]], color=["#888888", "#2a6f97"])
axes[1].set(title="Q3: excerpt words after an unrelated\ncontext, share that fires", ylim=(0, 1))
shown = ["one excerpt", "more top excerpts", "your controller"]
for shift, title, color in ((-0.2, "told", "#a9c5d6"), (0.2, "blind", "#2a6f97")):
    heights = [readers[title][name][:, 0].mean() for name in shown] + [whole_grid[title]]
    axes[2].bar(np.arange(4) + shift, heights, 0.38, color=color, label=title)
axes[2].axhline(comparison[CONTROL][0], color="black", ls="--", lw=1)
axes[2].set_xticks(range(4), ["one\nexcerpt", "+ 6\nexcerpts", "+ 6 ex-\nperiments", "the whole\ngrid"])
axes[2].set(title="Q4: error over all test sentences\n(dashed: the same guess for all)", ylim=(0, 0.45))
axes[2].legend(fontsize=8, ncols=2)
draw_calls(axes[3], text_histories, "Q5: Qwen's own sentences (blue first time,\norange repeated, black rejected)")
axes[3].set_ylabel("latent")
fig.tight_layout()
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

- **Q2:** the black line runs from the worst to the best way of breaking the ties on the first map.
- **Q3:** the grey bar is the middle panel of the first figure in Part 1.
- **Q4:** compare the dark bars with each other, and with the dashed line.
- **Q5:** one row per latent, as in Part 3.

</details>

**What this quiz tested**

- An experiment is worth what it can still rule out, and good experiments don't add up to a good set (Q1, Q2).
- More evidence only helps a reader who can think of the right explanation (Q4).
- Look at an agent's calls before you trust its budget (Q5).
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
## Open questions

- **Make it look elsewhere.** With `utils.limit_per_context(repair_tool)`, the tool also refuses a third experiment in the same context, and names the contexts that haven't been tried. Pass it to `run_on_grids`, and look at the calls first. Does Qwen go where it's allowed to?

- **A stricter reader.** Set `SIGMA = 0.4` and run Part 4 again up to the first figure. How much of your controller's lead over random edits is left?

- **A reader that knows words.** Give the blind reader a tenth rule, "words similar to the excerpt words", with the similarity of GPT-2's token embeddings. Does any evidence beat the same guess for every sentence now?

## What this lesson doesn't show

- **One small agent.** MAIA and OpenMAIA use much larger models, with tools that generate and edit pictures. A 1.7B text model with a menu says little about them.
- **Edited sentences are unusual sentences.** GPT-2 hasn't often read `"He wrote the word" + "ber"`. A latent that is silent there may still respond to that word in a natural context.
- **59 latents from one layer, and one unrelated context.** With another sentence in place of `"He wrote the word"`, some latents might change groups.

## Further reading

- [A Multimodal Automated Interpretability Agent](https://multimodal-interpretability.csail.mit.edu/maia/) (MAIA), and its [code](https://github.com/multimodal-interpretability/maia).
- [OpenMAIA](https://openreview.net/pdf?id=KitDRi76It): a MAIA-style agent built on open models.
'''
