# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Which experiment should you run next?", "icon": "1-circle-fill", "subtitle": "(25%)"},
    {"title": "A language model in the experimenter's chair", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "Does choosing beat watching?", "icon": "3-circle-fill", "subtitle": "(35%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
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

What does it respond to? Endings of words? Endings that follow "bar"? Or anything at all that follows "bar"? You could read forty more sentences like these and still not know, because all three explanations predict every one of them.

One small experiment tells you more. Put `"an"` after `"He wrote the word"`, and the latent, which gave 10 out of 10 on `"Bar" + "an"`, gives 0. It isn't the ending alone.

An **automated interpretability agent**, such as [MAIA](https://multimodal-interpretability.csail.mit.edu/maia/), is a language model that is allowed to run experiments like this one: it gets a tool, proposes an experiment, reads
the result and goes on until it can explain the unit. That sounds obviously better than showing a model a list of top examples, as we did in [7.2]. In this lesson you'll build such an agent, and then find out whether it is, by
asking a question that is easy to skip: *what would the same reader have learned from different evidence with the same budget?*

We'll work with planted units, for which we know the truth, and with latents of a sparse autoencoder on GPT-2 Small. The agent is Qwen3-1.7B, a model small enough to run on your own GPU and to make its mistakes in plain sight.

**In this section you will:**

- write a controller that always runs the experiment on which the remaining explanations disagree most, and race it against random and confirming choices;
- build the loop that lets a language model propose experiments, with a parser, a budget and a trace that keeps every mistake;
- map where Qwen's experiments went, call by call, next to your controller's (the signature figure of this lesson), and measure what they were worth against more top excerpts, random experiments and wrong answers;
- check whether the usual score for explanations would have noticed any of it.

**Prerequisites:** [7.2] Feature Verbalizers and [6.3] Feature Splitting, Absorption and Dashboards.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Which experiment should you run next?

One unit, one observation and nine explanations that all fit it. You'll write a controller that picks the experiment on which the explanations disagree most, and see how many experiments it saves compared with picking at random or
checking your favourite explanation.

> ##### Learning Objectives
>
> - Turn evidence into weights over competing explanations
> - Implement the disagreement score, and use it to choose the next experiment
> - Compare three ways of choosing with the same tools and the same budget
> - Understand what "identified" does and doesn't mean

### 2️⃣ A language model in the experimenter's chair

You'll replace the controller by a language model that writes its experiments as tool calls, and look at the two halves of its job separately: which evidence it collects, and what it makes of it.

> ##### Learning Objectives
>
> - Implement the agent loop: prompt, parse, run, record
> - Treat a model's reply as proposed data, and keep rejected calls in the trace
> - Separate choosing evidence from reading it

### 3️⃣ Does choosing beat watching?

Now for real GPT-2 latents. You'll give one fixed reader the same number of observations from different sources (top excerpts, random edits, your controller, Qwen, and wrong answers as a control) and measure how well it predicts
new sentences. Then you'll write the prompt that turns evidence into an explanation, and check which score notices the difference.

> ##### Learning Objectives
>
> - Take a latent's top excerpts apart into words and contexts, and read the resulting grid
> - Implement a score for evidence rather than for explanations
> - Use a paired bootstrap to compare sources of evidence on the same latents
> - Measure how much each of an agent's calls could have told it
> - Write the feedback prompt of an explainer, and test the metric that scores it

### 🎯 Held-out Quiz

Five runs you haven't seen, each one or two lines away from something you ran.

> ##### Learning Objectives
>
> - Predict what an observation rules out before you make it
> - Say which result of the lesson your prediction rests on

### ☆ Bonus

An agent that writes its own sentences, on a latent of your choice, then open questions and what this lesson doesn't show.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Part 1 runs on a CPU. From Part 2 on you'll want a GPU: the notebook runs Qwen3-1.7B next to GPT-2 Small and allocates up to 7.2 GB of GPU memory. All its cells together take about 10 minutes. The longest one, which scores the
explanations at the end of Part 3, takes between 4 and 5.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import contextlib
import io
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
from IPython.display import display

chapter = "chapter7_activation_to_language"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))

import part2_feature_verbalizers.utils as verbalizers_utils
import part6_interpretability_agents.tests as tests
import part6_interpretability_agents.utils as utils

# Part 3 reuses the simulator you built in [7.2] (importing it prints that lesson's quiz table, which we don't need)
with contextlib.redirect_stdout(io.StringIO()):
    import part2_feature_verbalizers.solutions as verbalizers

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Which experiment should you run next?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Our planted unit looks at one object at a time. An object has one of five colours and one of five shapes, so there are 25 possible experiments ("show the unit this object"). We have run one of them: the **red
circle** made the unit fire.

What does the unit respond to? Here are nine explanations. Each one names a set of colours and a set of shapes, and the unit is supposed to fire when both match:

| | circles only | round shapes (circle, octagon) | any shape |
|---|---|---|---|
| **red only** | red circle | red round shape | red thing |
| **warm colours (red, orange)** | warm circle | warm round shape | warm thing |
| **any colour** | any circle | any round shape | any thing |

All nine predict that a red circle fires. Showing the unit more red circles could go on forever without ruling out a single one.

We'll store what the explanations claim in one table, `predictions`, of shape `(n_hypotheses, n_probes)`: entry `[h, p]` is the activation hypothesis `h` predicts for experiment `p`. Everything you write in this
part only looks at such a table. In Part 3 the columns will be sentences and the rows nine rules about words and contexts, and your functions will run on them unchanged.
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

You can read `sigma` as "how large a miss we forgive". With a small `sigma`, one wrong prediction is enough to cross a hypothesis out, which is what we want for a planted unit without noise. With a large one, a miss only
makes a hypothesis less likely. That is what we'll need for real features, where every explanation is a bit wrong. If nothing has been observed, all weights are equal.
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
<summary>Hint</summary>

`predictions[:, list(observed)]` picks the observed columns. If `sigma` is small, `exp(-E / 2σ²)` underflows to 0 for every hypothesis; subtracting the smallest error from all of them first leaves the ratio unchanged and keeps the
best one at 1.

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

For predictions that are 0 or 1, this is largest when the believed hypotheses split down the middle.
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

`weights @ predictions` averages over the rows and gives one number per probe. Subtract it from every row, square, and average over the rows again.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** look at the table of nine explanations again. Of these three experiments, which one splits them most evenly: a red octagon, an orange octagon, or a blue star?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def draw_probe_map(ax, values, observed, chosen=None, title="", vmax=0.25):
    """The 25 objects on a colour x shape grid; the background is `values`, ticks and crosses are observed responses."""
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


if MAIN:
    seen = {RED_CIRCLE: 1.0}
    disagreement = probe_disagreement(planted_predictions, hypothesis_weights(planted_predictions, seen, sigma=0.1))
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    draw_probe_map(ax, disagreement, seen, int(disagreement.argmax()), "How much do nine explanations disagree?\n(darker = more, box = largest)")
    fig.tight_layout()
    plt.show()
    print(pd.DataFrame(disagreement.reshape(5, 5).round(3), index=COLORS, columns=SHAPES).to_string())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/disagreement_map.png" width="430">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The red circle itself has disagreement 0: all nine explanations predict it fires, so running it again can't teach us anything. That is the experiment an agent runs when it wants to *confirm* what it believes.

The orange octagon is the darkest. Four of the nine explanations (warm round shape, warm thing, any round shape, any thing) say it fires and five say it doesn't, so either answer removes about half of them. A red octagon removes
three or six, and a blue star, which only "any thing" expects to fire, almost always removes just one.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `choose_probe`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Now turn the map into a decision. Return the index of the probe with the largest disagreement among those that aren't in `observed` (the first one, if there is a tie). Return `None` if every probe has been observed, or if
no unobserved probe has any disagreement left (use `1e-9` as zero): then no experiment in this pool can tell the remaining explanations apart, and spending more of the budget would be a waste.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def choose_probe(predictions: np.ndarray, weights: np.ndarray, observed: dict[int, float]) -> int | None:
    """The unobserved probe on which the believed hypotheses disagree most, or None if no probe can separate them."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    scores = probe_disagreement(predictions, weights)
    scores[list(observed)] = -1.0
    best = int(scores.argmax())
    return best if scores[best] > 1e-9 else None
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_choose_probe(choose_probe)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Set the score of every observed probe to something negative before taking the `argmax`.

</details>
'''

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
3. ask the policy for a probe. If it returns `None`, stop. The reason is `"declined"` if some unobserved probe still has disagreement above `1e-9`, and `"indistinguishable"` if none has. (A policy that gives up is not the same as
   a question that can't be answered.)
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
<summary>Hint</summary>

`choose_probe` already knows whether an unobserved probe with disagreement is left: it returns `None` exactly when there is none. You can call it to tell `"declined"` from `"indistinguishable"`, whatever `policy` was used.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here is the loop at work on a unit that really does respond to red circles only.
'''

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
<details>
<summary>Help - how should I interpret this?</summary>

Nine explanations become five, then three, then two, then one: four experiments. The orange octagon doesn't fire, which rules out the four explanations that said it would. The orange circle rules out two more, the red square one,
and the red octagon settles it between "red circle" and "red round shape". All four answers were "no", and all four taught us something.

Look at how the map changes after every answer. The orange circle becomes the best experiment only once the orange octagon has failed. The white cells are objects whose result the remaining explanations already agree on; there is
no point in showing them to the unit. The object that the last explanation was named after, the red circle, was never shown again.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is a clever choice worth anything?

A clever rule needs a dumb one to beat. We'll run three policies on all nine possible units (each of the nine explanations takes a turn at being the truth):

- **disagreement**: your `choose_probe`;
- **random**: any experiment not run yet, averaged over 200 random orders;
- **confirming**: take the explanation you believe most and run the unseen experiment that it predicts will fire the most. This is what "let me check my hypothesis" usually looks like.

**Make a prediction first:** nine explanations, yes-or-no answers. How many experiments does each policy need before it has identified the unit nine times out of ten?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def random_policy(rng):
    return lambda predictions, weights, observed: int(rng.choice([p for p in range(predictions.shape[1]) if p not in observed]))


def confirming_policy(predictions, weights, observed):
    """The unseen probe that the leading hypothesis expects to fire most."""
    unseen = [p for p in range(predictions.shape[1]) if p not in observed]
    return unseen[int(predictions[weights.argmax(), unseen].argmax())]


def identified_by(policy_maker, budget=20, repeats=1):
    """Fraction of (unit, repeat) pairs identified after k = 0 .. budget experiments."""
    found = np.zeros(budget + 1)
    for r in range(repeats):
        for truth in range(len(HYPOTHESES)):
            run = run_controller(planted_predictions, lambda p: planted_predictions[truth, p], {RED_CIRCLE: 1.0}, budget, policy_maker(r))
            if run["reason"] == "identified":
                found[len(run["order"]) :] += 1
    return found / (repeats * len(HYPOTHESES))


planted_curves = {
    "disagreement": identified_by(lambda r: choose_probe),
    "random": identified_by(lambda r: random_policy(np.random.default_rng(r)), repeats=200),
    "confirming": identified_by(lambda r: confirming_policy),
}
fig, ax = plt.subplots(figsize=(7, 3.8))
for (name, curve), color, style in zip(planted_curves.items(), ["#2a6f97", "#888888", "#c8553d"], ["o-", "s--", "^:"]):
    ax.plot(curve, style, color=color, label=name, ms=5)
ax.axhline(1 / len(HYPOTHESES), color="black", lw=0.8, ls=":", label="naming one of the nine at random")
ax.set(xlabel="experiments run", ylabel="fraction of units identified", xticks=range(0, 21, 2), title="Same tools, same budget, three ways to choose (9 planted units)")
ax.legend()
fig.tight_layout()
plt.show()
for name, curve in planted_curves.items():
    print(f"{name:>13}: identified after 3 / 4 / 8 experiments: {curve[3]:.2f} / {curve[4]:.2f} / {curve[8]:.2f}; 90% reached after {int(np.argmax(curve >= 0.9))}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/planted_policies.png" width="760">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Your controller has identified 78% of the units after 3 experiments and all of them after 4. A yes-or-no answer can at best halve nine explanations, so nobody can do it in fewer than 4 in the worst case.

Random choices get there slowly: 28% after 4 experiments and 52% after 8, because most of the 25 objects can't separate the explanations that are left. The confirming policy is not simply slow, it's stuck: it identifies nobody
during the first 4 experiments. It keeps running experiments that its favourite explanation expects to succeed, and those are mostly the ones on which the rivals agree. It takes 10 experiments before it has identified all nine.

All three policies have the same tool, budget, starting observation and way of reading the results. The only difference is the question they ask.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

The nine explanations are all your controller can think of. Change `my_unit` to a rule that isn't among them, and see what it says. The one below fires on red things and on circles, but not on red squares.

**Make a prediction first:** will the controller report that none of its explanations is right?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def my_unit(color, shape):
    return float((color == "red" or shape == "circle") and shape != "square")


run = run_controller(planted_predictions, lambda p: my_unit(*PROBES[p]), {RED_CIRCLE: my_unit("red", "circle")}, budget=6)
for p in run["order"]:
    print(f"{' '.join(PROBES[p])} -> {run['observed'][p]:g}")
answer = int(run["weights"][-1].argmax())
truth_values = np.array([my_unit(*probe) for probe in PROBES])
wrong = [" ".join(PROBES[p]) for p in np.flatnonzero(planted_predictions[answer] != truth_values)]
print(f"{run['reason']}: {HYPOTHESES[answer]!r}. It is wrong on {len(wrong)} of 25 objects: {', '.join(wrong)}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - what happened?</summary>

It stopped after three experiments and reported `any circle`, with the reason `identified`. That's wrong for the red octagon, the red triangle and the red star.

Nothing went wrong in the loop. "Any circle" is the only one of the nine explanations that fits everything it has seen, and it never looked further, because once one explanation is left there is no disagreement to follow. A
controller can only separate the explanations it was given. This is why Part 3 doesn't ask the controller whether it is done: it tests what it believes on sentences that played no part in the search.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- An experiment is only worth running if the explanations you still believe disagree about its result.
- Picking the largest disagreement beats picking at random with the same tools and the same budget, and checking what you already believe is the slowest way to find out you're wrong.
- "Identified" means identified *among the explanations you thought of*.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ A language model in the experimenter's chair
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Your controller never had to *think of* anything: we gave it the explanations and the list of experiments. A real interpretability agent such as [MAIA](https://multimodal-interpretability.csail.mit.edu/maia/) starts with
neither. A language model reads what is known, comes up with hypotheses, and writes the next experiment itself, as a **tool call**: a line of JSON that our code checks and runs.

The loop around the model has three parts, and you'll write each of them:

```
        brief + experiments so far  ──►  language model  ──►  reply (free text)
                    ▲                                              │
                    │                                              ▼
        append the row to the trace  ◄──  run the tool  ◄──  parse and check
```

Everything the model writes is *proposed data*. We never `eval` it, and a reply that isn't a valid call is not repaired: it is written into the trace as rejected, the model gets to read the error, and the call is spent.

An agent does two jobs, and it helps to keep them apart. It **chooses** evidence, and then it **reads** that evidence to give an explanation. When an agent's final answer is good or bad, you want to know which of the two jobs is
responsible.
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

We ask the model to end with one JSON object on a line of its own. Take the **last** line of `reply` that starts with `{` (ignoring spaces around it), parse it with `json.loads`, and return the dictionary. Raise `ValueError`, with a
short message the model can learn from, if

- no line starts with `{`. (Don't rescue an action from the middle of a sentence.)
- the line isn't valid JSON;
- `"tool"` is not `"activation"`, the only tool we offer;
- any value is not a plain string. A model may well write `{"tool": ["activation"], ...}`, and a list in the wrong place would crash the code that runs the tool later on.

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

`json.JSONDecodeError` is already a `ValueError`, but its message ("Expecting ',' delimiter: line 1 column 38") is not one a small model can use. Catch it and raise your own.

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

Now the loop. We want to run the agent on many units, and a language model is much faster on a batch, so all units take their turn together:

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

Put `parse_action` and the tool call inside the same `try`. Every unit gets exactly one new row per round, whatever happens, so all histories end up with `budget` rows.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `label_calls`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

To see at a glance how an agent spends its budget, label every call in a history:

- `"rejected"`: the row has an `error`;
- `"repeated"`: the same action was already in `known` (what the agent was told at the start) or in an earlier accepted row. The unit is deterministic, so the answer was known before the call was made;
- `"new"`: anything else.

Two actions are the same if they are equal after lower-casing every value and stripping the spaces around it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def label_calls(history: list[dict], known: tuple = ()) -> list[str]:
    """"new", "repeated" or "rejected" for every call in one unit's history."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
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
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_label_calls(label_calls)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Nine planted units, one language model

We'll put [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) in the chair, the same small model that wrote the explanations in [7.2]. The brief tells it everything your controller knew: the 25 objects, the nine
explanations and the red circle that fired. It gets 8 experiments per unit, twice what your controller needed in the worst case.

Then we look at the agent's two jobs separately:

- **choosing:** we hand the agent's observations to an *ideal reader*, your own `hypothesis_weights`, and count how many explanations survive them. One survivor means that the agent collected all the evidence it needed;
- **reading:** we show the same observations to Qwen, and ask which of the nine explanations fits them.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

device = t.device("cuda" if t.cuda.is_available() else "cpu")
qwen_tokenizer, qwen = utils.load_qwen(device)


def propose(chats):
    return verbalizers_utils.generate_chat(qwen_tokenizer, qwen, chats, max_new_tokens=160)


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
replies = verbalizers_utils.generate_chat(qwen_tokenizer, qwen, [reader_messages(observed) for observed in planted_observed], max_new_tokens=12)

red_circle_call = {"tool": "activation", "color": "red", "shape": "circle"}
print(f"What Qwen did on the {HYPOTHESES[1]!r} unit:")
for row, label in zip(planted_histories[1], label_calls(planted_histories[1], (red_circle_call,))):
    print(f"  {label:>8}: {format_record(row)}")
table = []
for h, name in enumerate(HYPOTHESES):
    labels = label_calls(planted_histories[h], (red_circle_call,))
    survivors = int((hypothesis_weights(planted_predictions, planted_observed[h], sigma=0.1) > 0.01).sum())
    table.append([name, labels.count("new"), labels.count("repeated"), labels.count("rejected"), survivors, utils.read_choice(replies[h], HYPOTHESES)])
table = pd.DataFrame(table, columns=["unit", "new", "repeated", "rejected", "explanations left (ideal reader)", "Qwen's own reading"])
display(table)
print("identified by the ideal reader:", int((table["explanations left (ideal reader)"] == 1).sum()), "of 9 | read correctly by Qwen:", int((table["unit"] == table["Qwen's own reading"]).sum()), "of 9")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this table?</summary>

**Choosing.** On the `red round shape` unit, Qwen's first experiment is the red circle, the one object whose result was printed in its brief. Then it does something sensible: it keeps the colour and changes the shape. But it
repeats two of those calls, and it ends by asking for a "warm" circle, a word from the list of explanations that is not a colour. Over the nine units, 2 to 5 of the 8 calls go to objects it already knew about. With twice the
budget your controller needed, the evidence settles the question for only 3 of the 9 units.

**Reading.** Qwen gives the same answer, `red circle`, for all nine units. It is right once, which is what you'd get by naming one of the nine explanations blindly. Take the second row: a red octagon fired, so `red circle` is
ruled out, and your `hypothesis_weights` turns the very same observations into the right answer.

So a single number for "the agent got 1 of 9" would have hidden two different problems. In this case the reading is worse than the choosing. In Part 3 we'll let the ideal reader do the reading, so that we can look at the choosing alone.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- A language-model agent is a loop around text: build a prompt from the trace, parse the reply, run the tool, record the result. Rejected calls are results too.
- Choosing evidence and reading it are different jobs. Handing the agent's evidence to a reader you trust shows which one went wrong.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Does choosing beat watching?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Planted units are easy to grade because we planted them. Now for units nobody planted: latents of the `gpt2-small-res-jb` sparse autoencoder at layer 8 of GPT-2 Small, the same family of SAEs as in [7.2].

In [7.2] the explainer read a latent's **top excerpts**: the places in a large text sample where it fires most. That is *passive* evidence. Nobody chose it to test anything; it's simply what the search for large activations turned
up. Here is the question this part is about: with the same number of observations, does it matter whether they are excerpts we are shown or experiments we choose?

## The same nine explanations, for a word in a context

Take one excerpt, and call the token where the latent fires the **word** and everything before it the **context**. Whatever fires the latent could be in the word, in the context or in the combination, and one excerpt can't say
which. That is the red circle again, with words for colours and contexts for shapes:

| | this context only | contexts like those in the excerpts | any context |
|---|---|---|---|
| **this word only** | | | |
| **words like those in the excerpts** | | | |
| **any word** | | | |

The experiments are **edits**: put a word from one excerpt after the context of another. For every latent we've built a **probe grid** out of its 7 strongest excerpts: 7 contexts plus one that has nothing to do with the latent
(`"He wrote the word"`), and their words plus two unrelated ones (`" table"` and `" quickly"`). Each cell is one sentence, and the measurement is the latent's activation on the last word, scaled so that 10 is the largest
activation in 1,000 documents.

The excerpts themselves lie on the diagonal of this grid: context 3 with word 3 is excerpt 3. **Everything off the diagonal is a sentence that no list of top excerpts will ever show you.**
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

BUDGET = 6  # observations after the first excerpt
SIGMA = 0.7  # how large a miss the reader forgives (a miss is 1)
FIRES = 1.0  # an activation of at least 1 out of 10 counts as firing

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

gpt2 = utils.load_gpt2(device)
sae8 = utils.load_sae(8, device)
pile = utils.load_pile_tokens(gpt2, 2000)
excerpt_tokens, score_tokens = pile[:1000], pile[1000:]

# 96 random latents. We used the middle 32 to choose `SIGMA` and `FIRES`, so the results come from the other 64
shuffled_latents = utils.pick_latents(gpt2, sae8, excerpt_tokens, 96, seed=0)
candidate_grids = utils.build_edit_grids(gpt2, sae8, excerpt_tokens, shuffled_latents[:32] + shuffled_latents[64:])

grids = [g for g in candidate_grids if g.probe.acts[0, 0] >= 5]
print(f"{len(candidate_grids)} latents; {len(grids)} still fire (activation 5 or more) when their top excerpt is cut out of its document and run on its own")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Look at the last line that cell printed before going on. We cut each latent's strongest excerpt out of its document and pasted it into our own tool. The activation should be close to 10. For a few latents it was close to 0: they
depend on something that a 16-token sentence doesn't have, such as text further back or the position in the document.

This is a **positive control**: before you trust an instrument's zeros, check that it can read something you know is there. An agent that experiments on one of these latents gets nothing but zeros, whatever it tries, and could
easily write a confident story about what the latent "does not respond to". We leave them out.

**Make a prediction first:** a latent that only cares about the word, wherever it stands, and a latent that only cares about the context: what does each one look like in a grid with contexts as rows and words as columns?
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


def firing_rate(cells_of):
    """How often a latent fires (activation of at least FIRES) on the cells that `cells_of(probe grid)` picks."""
    return np.mean([g.probe.acts.ravel()[cell] >= FIRES for g in grids for cell in cells_of(g.probe)])


print(f"Over all {len(grids)} latents, how often does it fire on ...")
print(f"  its other top excerpts:                                  {firing_rate(lambda p: p.excerpt_cells[1:]):.0%}")
print(f"  the word of its strongest excerpt after 'He wrote the word': {firing_rate(lambda p: [p.n_excerpt_contexts * len(p.words)]):.0%}")
print(f"  an unrelated word after the context of that excerpt:      {firing_rate(lambda p: range(p.n_excerpt_words, len(p.words))):.0%}")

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
<details>
<summary>Help - how should I interpret these grids?</summary>

The same method, eight latents, and very different pictures. Here is how to read them:

- **A full column** (19344, 11308): the word is enough. 19344 fires on `" *"` in every context, `"He wrote the word"` included, and 11308 on *growing*, *Growth* and *growth*.
- **A full block** (6699): any of the words, in any context. The words are Nebraska, Pennsylvania, Alabama, Maine and Utah, and it fires on them even after `"He wrote the word"`. It never fires on `" table"`. This is a detector
  for US states.
- **A block that stops at the red line** (15219, and 11476, the latent from the introduction): the words are exchangeable, but they need a context like the ones in the excerpts. 15219 fires on `"33"` after `"in 105"`, not after
  `"He wrote the word"`: it responds to the second half of a long number.
- **Full rows** (some of 17010): the context is enough. After a line of blank space, 17010 fires on any word, `" table"` included.
- **Only the diagonal** (23740, 11108): the excerpts fire, and almost no recombination does. 11108 fires on `"Or at" + " least"` and on none of the other words in that context.

Now look at the orange boxes only, and cover the rest. That is what a list of top excerpts shows you, and it looks nearly the same for all eight latents: *everything fires*. All the differences you just read off are outside the boxes.

The printed rates say the same for all 59 latents. They fire on 97% of their other top excerpts. But only 27% still fire on their word after an unrelated context, and only 13% fire on an unrelated word in their context.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `edit_predictions`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Write the nine explanations as a table, as we did for the planted unit. The grid has `n_contexts` rows and `n_words` columns, and its cells are numbered row by row, so context `r` with word `c` is probe `r * n_words + c`. Context
0 and word 0 are "this context" and "this word" (the strongest excerpt). The first `n_excerpt_contexts` contexts and the first `n_excerpt_words` words come from excerpts; the rest are unrelated.

Return an array of shape `(9, n_contexts * n_words)` with a 1 where the explanation says the latent fires. Order the rows like the table above, line by line: this word × (this context, excerpt contexts, any context), then excerpt
words × the same three, then any word × the same three.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

WORD_SETS = ("this word", "excerpt words", "any word")
CONTEXT_SETS = ("this context", "excerpt contexts", "any context")
EDIT_HYPOTHESES = [f"{w}, {c}" for w in WORD_SETS for c in CONTEXT_SETS]


def edit_predictions(n_contexts: int, n_words: int, n_excerpt_contexts: int, n_excerpt_words: int) -> np.ndarray:
    """What each of the nine EDIT_HYPOTHESES predicts for every cell of an edit grid (1 = fires)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rows, columns = np.divmod(np.arange(n_contexts * n_words), n_words)
    return np.array(
        [
            (columns < word_limit) & (rows < context_limit)
            for word_limit in (1, n_excerpt_words, n_words)
            for context_limit in (1, n_excerpt_contexts, n_contexts)
        ],
        dtype=float,
    )
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_edit_predictions(edit_predictions)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Every one of the nine sets is "the first few words" combined with "the first few contexts". `np.divmod(np.arange(n), n_words)` gives the row and the column of every cell.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `evidence_curve`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

We need a score for a *source of evidence*. The idea: give the evidence to a fixed reader (your `hypothesis_weights`), and ask how well what it now believes predicts sentences **nobody has shown it**. If two sources are read by
the same reader, only the evidence can make the difference.

For the test sentences, each latent has a second **test grid** made from its excerpts 8 to 13 and other unrelated words and contexts. `test_predictions` holds what the nine explanations say about its cells, and `test_fired` what
really happened (1 if the latent fired, 0 if it didn't).

`calls` is the list of probe cells that were run, in order, and may contain `None` for a call that was rejected. Everyone starts knowing that cell 0 fired. For `k = 0 ... len(calls)`:

1. `observed` holds cell 0 and the first `k` calls, each with its response `fired[cell]`; rejected calls add nothing;
2. the reader's prediction for each test sentence is the weighted average of the nine explanations' predictions;
3. the error is the mean squared difference between that prediction and `test_fired`.

Return the `len(calls) + 1` errors as an array.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def evidence_curve(predictions, fired, calls, test_predictions, test_fired, sigma) -> np.ndarray:
    """Error on the test sentences after reading the starting observation and the first k calls, for k = 0 .. len(calls)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    observed = {0: 1.0}
    errors = []
    for cell in [None, *calls]:
        if cell is not None:
            observed[cell] = fired[cell]
        belief = hypothesis_weights(predictions, observed, sigma) @ test_predictions
        errors.append(((belief - test_fired) ** 2).mean())
    return np.array(errors)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_evidence_curve(evidence_curve)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Looping over `[None, *calls]` handles the starting point and the rejected calls in the same way: neither adds an observation.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Same budget, same reader, different evidence

Every source gets the same start (the strongest excerpt) and 6 more observations:

- **more top excerpts**: excerpts 2 to 7. This is what [7.2]'s explainer sees;
- **random edits**: 6 cells of the probe grid at random, averaged over 20 draws;
- **disagreement**: your `run_controller` from Part 1, unchanged except for a larger `sigma`;
- **disagreement, wrong answers**: the same controller, but the responses come from *another latent*. If your score only rewarded asking clever questions, this control would do as well as the real thing.

We say a latent *fires* on a sentence if its activation is at least 1 out of 10. Real latents don't follow any of the nine rules exactly, so `sigma` is 0.7 here: one surprising response makes an explanation less likely, and
doesn't kill it.

**Make a prediction first:** compared with knowing one excerpt, what will reading six more top excerpts do to the error on new sentences?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def fires(acts):
    return (acts.ravel() >= FIRES).astype(float)


def grid_table(grid):
    return edit_predictions(*grid.acts.shape, grid.n_excerpt_contexts, grid.n_excerpt_words)


def controller_calls(grid, responses, budget=BUDGET):
    """The cells your controller picks when the latent answers with `responses`."""
    return run_controller(grid_table(grid.probe), lambda cell: responses[cell], {0: 1.0}, budget, sigma=SIGMA)["order"]


def curve_for(grid, calls, responses=None, budget=BUDGET):
    """`evidence_curve` for one latent, padded if the calls stopped early. Cell 0 is not a test sentence."""
    responses = fires(grid.probe.acts) if responses is None else responses
    calls = list(calls) + [None] * (budget - len(calls))
    return evidence_curve(grid_table(grid.probe), responses, calls, grid_table(grid.test)[:, 1:], fires(grid.test.acts)[1:], SIGMA)


def random_calls(grid, seed, budget=BUDGET):
    return np.random.default_rng(seed).permutation(np.arange(1, grid.probe.acts.size))[:budget].tolist()


curves = {
    "more top excerpts": np.array([curve_for(g, g.probe.excerpt_cells[1 : BUDGET + 1]) for g in grids]),
    "random edits": np.array([np.mean([curve_for(g, random_calls(g, seed)) for seed in range(20)], axis=0) for g in grids]),
    "disagreement": np.array([curve_for(g, controller_calls(g, fires(g.probe.acts))) for g in grids]),
    "disagreement, wrong answers": np.array(
        [curve_for(g, controller_calls(g, fires(g.other_acts)), fires(g.other_acts)) for g in grids]
    ),
}
STYLE = {
    "more top excerpts": ("#c8553d", "^-"),
    "random edits": ("#888888", "s--"),
    "disagreement": ("#2a6f97", "o-"),
    "disagreement, wrong answers": ("#2a6f97", "o:"),
}
fig, ax = plt.subplots(figsize=(7.5, 4.4))
for name, curve in curves.items():
    color, style = STYLE[name]
    ax.plot(curve.mean(0), style, color=color, label=name)
ax.set(xlabel="observations after the first excerpt", ylabel="error on new sentences (mean squared)", ylim=(0, None))
ax.set_title(f"What the same reader learns from different evidence ({len(grids)} GPT-2 latents)")
ax.legend()
fig.tight_layout()
plt.show()
print(f"start, one excerpt: {curves['disagreement'][:, 0].mean():.3f}")
for name, curve in curves.items():
    print(f"{name:>28}: {' '.join(f'{value:.3f}' for value in curve.mean(0)[1:])}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/evidence_curves.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this plot?</summary>

Reading more top excerpts makes the reader **worse**. After one excerpt its error is 0.187, and after six more it is 0.258. Every excerpt is genuine evidence, and every one of them fires. So each one counts against the narrow
explanations ("this word only", "this context only"), and none can count against the broad ones. The reader slides towards "it fires on any word in any context", and nothing it is shown can ever tell it to stop.

Six edits of the same excerpts, from the same budget, bring the error down to 0.147 (disagreement) or 0.155 (random). The dotted line shows that the answers matter, and not just the questions: when the responses come from another
latent, the error more than doubles, to 0.416.

And there is a disappointment in this plot. In Part 1, your controller left the random policy far behind. Here the two lines almost touch.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `paired_bootstrap`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Some latents are easy for every source and some are hard for all of them, so two mean errors with an error bar each would hide a consistent difference behind the variation between latents. We compare the sources *on the same
latent* instead.

`a` and `b` are the errors of two sources, one entry per latent. Return `(mean difference a - b, low, high)`, where low and high are the 2.5% and 97.5% quantiles of the mean difference over `n_boot` resamples of the **latents**
(drawn with replacement, as many as there are). Use `np.random.default_rng(seed)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of a - b over latents, with a 95% bootstrap interval from resampling latents."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    difference = a - b
    picks = np.random.default_rng(seed).integers(0, len(difference), (n_boot, len(difference)))
    low, high = np.quantile(difference[picks].mean(axis=1), [0.025, 0.975])
    return float(difference.mean()), float(low), float(high)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_paired_bootstrap(paired_bootstrap)

    def compare(a, b, scores):
        mean, low, high = paired_bootstrap(scores[a], scores[b])
        print(f"{a} - {b}: {mean:+.3f}  [{low:+.3f}, {high:+.3f}]")

    final = {name: curve[:, -1] for name, curve in curves.items()}
    final["start"] = curves["disagreement"][:, 0]
    print(f"Difference in error after {BUDGET} observations, with 95% intervals over {len(grids)} latents (negative = the first is better):")
    for a, b in [("more top excerpts", "start"), ("disagreement", "start"), ("disagreement", "more top excerpts"), ("random edits", "more top excerpts"), ("disagreement", "random edits")]:
        compare(a, b, final)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Take the difference first and resample that one vector. Resampling `a` and `b` separately would throw away the pairing.

</details>

<details>
<summary>Help - what do these intervals say?</summary>

Three things hold up on these 59 latents, and one doesn't:

- More top excerpts are worse than stopping after the first one (+0.070, and the interval stays above 0).
- Experiments help (−0.041 against one excerpt), and they beat the same number of excerpts by a wide margin (−0.111).
- Random edits beat excerpts by nearly as much (−0.102).
- Your controller against random edits: −0.009, with an interval from −0.019 to +0.002. We can't say that choosing cleverly helped.

Why does the clever policy lose its lead? In Part 1, one answer killed an explanation for good, and most of the 25 objects were useless. In an edit grid nearly every cell separates *some* of the nine explanations, so a random cell
is already a decent experiment. And real latents follow none of the nine rules exactly, so after a few cells the reader is limited by its explanations and not by its evidence.

So the step that mattered was to leave the list of top excerpts. How to walk once you've left it mattered much less.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The language model takes over the choosing

Now Qwen gets the same menu as your controller: the contexts of the probe grid as letters, the words as numbers, the strongest excerpt as its first observation, and six calls. A call looks like
`{"tool": "activation", "context": "C", "word": "2"}`.

Counting new and repeated calls only tells us half of what we want to know. A call can be new and still useless, if every explanation already agreed on its result. So before we look, one more measurement.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `call_information`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

For every call, return how much it *could* have told the reader: the disagreement (`probe_disagreement`) on that cell among the explanations, with the weights they had **just before** the call. A rejected call (`None`) is worth 0.
So is a call to a cell that was already observed: the latent is deterministic, so its answer is known, even if the explanations still disagree about it (with a large `sigma` they will).

As in `evidence_curve`, everybody starts knowing that cell 0 fired, and `fired[cell]` is the response.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def call_information(predictions, fired, calls, sigma) -> list[float]:
    """How much the explanations disagreed about each call just before it was made; 0 for rejected and repeated calls."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    observed, information = {0: 1.0}, []
    for cell in calls:
        if cell is None or cell in observed:
            information.append(0.0)
            continue
        weights = hypothesis_weights(predictions, observed, sigma)
        information.append(float(probe_disagreement(predictions, weights)[cell]))
        observed[cell] = fired[cell]
    return information
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_call_information(call_information)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Keep `observed` up to date while you walk through the calls, and compute the weights before you add the new response.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We run the agent twice. The second time it gets **wrong answers**: every response comes from another latent, just like the control for your controller.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

agent_histories, agent_calls = {}, {}
briefs = [utils.grid_brief(g.probe) for g in grids]
for name, responses in {
    "Qwen": [g.probe.acts for g in grids],
    "Qwen, wrong answers": [g.other_acts for g in grids],
}.items():
    tools = [utils.grid_tool(g.probe, acts) for g, acts in zip(grids, responses)]
    agent_histories[name] = run_llm_agents(propose, briefs, tools, BUDGET)
    agent_calls[name] = [[row.get("cell") for row in history] for history in agent_histories[name]]
    curves[name] = np.array([curve_for(g, calls, fires(acts)) for g, calls, acts in zip(grids, agent_calls[name], responses)])

known = ({"tool": "activation", "context": "A", "word": "1"},)
example = 0
print(f"Qwen on latent {grids[example].latent}:")
history = agent_histories["Qwen"][example]
for row, label in zip(history, label_calls(history, known)):
    what = "" if "error" in row else f"   ({utils.show(grids[example].probe.contexts[row['cell'] // len(grids[example].probe.words)])} + {utils.show(grids[example].probe.words[row['cell'] % len(grids[example].probe.words)])})"
    print(f"  {label:>8}: {format_record(row)}{what}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Signature result: where the experiments went

One row per latent, one column per call. On the left are Qwen's calls, on the right your controller's. The darker a blue cell, the more the nine explanations disagreed about that call when it was made. Orange cells are calls whose
answer was already known, and a cross is a rejected call.

**Make a prediction first:** of Qwen's six calls per latent, how many do you expect to be new? And your controller's?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def draw_calls(ax, calls_per_latent, title):
    """Latent x call grid: blue = new (darker = more informative), orange = the answer was known, x = rejected."""
    canvas = np.ones((len(grids), BUDGET, 3))
    counts = {"new": 0, "repeated": 0, "rejected": 0, "none needed": 0}
    information = []
    for row, (grid, calls) in enumerate(zip(grids, calls_per_latent)):
        worth = call_information(grid_table(grid.probe), fires(grid.probe.acts), calls, SIGMA)
        information.append(sum(worth))
        seen = {0}
        for k in range(BUDGET):
            if k >= len(calls):
                counts["none needed"] += 1
            elif calls[k] is None:
                counts["rejected"] += 1
                ax.text(k, row, "x", ha="center", va="center", fontsize=7, color="black")
            elif calls[k] in seen:
                counts["repeated"] += 1
                canvas[row, k] = plt.matplotlib.colors.to_rgb("#f2a541")
            else:
                counts["new"] += 1
                seen.add(calls[k])
                canvas[row, k] = plt.cm.Blues(0.12 + 0.85 * min(1, worth[k] / 0.25))[:3]
    ax.imshow(canvas, aspect="auto")
    ax.set(xticks=range(BUDGET), xticklabels=range(1, BUDGET + 1), xlabel="call", title=title)
    ax.set_yticks([])
    return counts, float(np.mean(information))


controller = [controller_calls(g, fires(g.probe.acts)) for g in grids]
fig, axes = plt.subplots(1, 3, figsize=(13, 8.5), width_ratios=[1, 1, 1.5], layout="constrained")
counts = {
    "Qwen": draw_calls(axes[0], agent_calls["Qwen"], "Qwen's calls"),
    "your controller": draw_calls(axes[1], controller, "your controller's calls"),
}
axes[0].set_ylabel(f"{len(grids)} latents, one row each")
final = {name: curve[:, -1] for name, curve in curves.items()}
final["one excerpt"] = curves["disagreement"][:, 0]
order = ["one excerpt", "more top excerpts", "Qwen", "Qwen, wrong answers", "random edits", "disagreement", "disagreement, wrong answers"]
colors = ["black", "#c8553d", "#f2a541", "#f2a541", "#888888", "#2a6f97", "#2a6f97"]
for y, (name, color) in enumerate(zip(order, colors)):
    mean, low, high = paired_bootstrap(final[name], final["more top excerpts"])
    hollow = "wrong" in name
    axes[2].errorbar(mean, y, xerr=[[mean - low], [high - mean]], fmt="o", ms=8, color=color, mfc="white" if hollow else color, capsize=4)
axes[2].axvline(0, color="#c8553d", lw=0.8, ls=":")
axes[2].set(yticks=range(len(order)), yticklabels=order, xlabel="error on new sentences, compared with 6 more top excerpts\n(left = better; paired over latents, 95% interval)")
axes[2].invert_yaxis()
axes[2].set_title("What the evidence was worth")
fig.suptitle("Blue: new, darker = the explanations disagreed more. Orange: the answer was already known. x: rejected")
plt.show()
for name, (count, information) in counts.items():
    print(f"{name:>16}: {count}, information per latent {information:.2f}")
print("error after the full budget:", {name: round(float(final[name].mean()), 3) for name in order})
for a, b in [("Qwen", "more top excerpts"), ("Qwen", "random edits"), ("Qwen", "disagreement"), ("Qwen", "one excerpt"), ("Qwen, wrong answers", "one excerpt")]:
    compare(a, b, final)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/signature_calls.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this figure?</summary>

**Left.** Of Qwen's 354 calls, 183 are new, 140 ask for something it already knew (40%) and 31 are rejected. Read the panel from left to right: the first call is usually a good one, the next two are paler, and from the fourth call
on the picture is mostly orange. Qwen runs out of ideas after two or three experiments and then repeats itself, although every earlier call and its answer are in its prompt. In the rows full of crosses, all six calls were
rejected. You saw the first of them above: Qwen wrote out the context instead of its letter, read the error message, and did the same again.

**Middle.** Your controller never repeats a call, and its calls stay dark. Per latent, its six calls carry three times as much disagreement as Qwen's (1.34 against 0.42).

**Right.** What was that worth?

- Qwen's evidence is much better than six more top excerpts (−0.084). Even an agent that wastes half of its budget beats a list on which everything fires.
- It isn't clearly better than *stopping after the first excerpt*: −0.013, with an interval from −0.032 to +0.003.
- It is worse than your controller (+0.027, interval above 0). Random edits look better than Qwen too, although that interval just reaches 0 (−0.001 to +0.039).
- With wrong answers, Qwen's evidence misleads the reader (+0.026 against one excerpt), but far less than your controller's does. An agent that learns little from the right answers can't be misled much by wrong ones either.

If you had only run the agent and compared it with top excerpts, you'd have concluded that letting a language model choose its experiments works. The random row tells you what worked: *running edits at all*.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself: you against the controller

Take the chair yourself. The cell prints the menu for one latent; put your six cells in `my_calls`, each as a context letter and a word number, and it scores you with the same reader, next to Qwen, your controller and the top
excerpts. Change `ROW` for another latent. Try to beat the controller before you look at its choices, and then try the opposite: which six *new* cells teach the reader the least?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ROW = 47  # any index into `grids`
my_calls = ["B1", "C1", "D1", "E1", "F1", "G1"]  # context letter + word number

play = grids[ROW]
n_words = len(play.probe.words)
print(utils.grid_brief(play.probe).split("Is it the word")[0])
my_cells = [utils.CONTEXT_NAMES.index(call[0]) * n_words + int(call[1:]) - 1 for call in my_calls]
if any(int(call[1:]) > n_words or utils.CONTEXT_NAMES.index(call[0]) >= len(play.probe.contexts) for call in my_calls):
    raise ValueError(f"this latent has contexts A to {utils.CONTEXT_NAMES[len(play.probe.contexts) - 1]} and words 1 to {n_words}")
contestants = {
    "you": my_cells,
    "Qwen": agent_calls["Qwen"][ROW],
    "your controller": controller_calls(play, fires(play.probe.acts)),
    "more top excerpts": play.probe.excerpt_cells[1 : BUDGET + 1],
}
for name, calls in contestants.items():
    cells = ", ".join("rejected" if c is None else f"{utils.CONTEXT_NAMES[c // n_words]}{c % n_words + 1}={play.probe.acts.ravel()[c]:.0f}" for c in calls)
    worth = sum(call_information(grid_table(play.probe), fires(play.probe.acts), calls, SIGMA))
    print(f"{name:>17}: error {curve_for(play, calls)[0]:.3f} -> {curve_for(play, calls)[-1]:.3f}, information {worth:.2f}   {cells}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is it the evidence or the explanation?

So far an ideal reader turned the evidence into predictions. In [7.2], and in MAIA, a language model reads the evidence and writes a sentence, and that sentence is scored. Does the choice of evidence still matter then?

The step in between is the **feedback prompt**: how you tell the explainer what was run and what came back. You'll write it.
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

The wording is up to you, but the test checks that every sentence appears on a line with its activation, written with one decimal. That includes the sentences on which **nothing happened**. They are the only thing in this prompt
that a list of top excerpts could not have told the model, so say what a 0 means.

Try a few phrasings if you have the GPU at hand: this prompt is what the next figure measures.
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
        "fires on the LAST word of each text, from 0 to 10. Explain what the feature responds to: name the words it "
        "needs, and the context it needs if the word alone is not enough. A 0 means that the feature did not fire, so "
        "your explanation must not cover that text. Answer with one phrase of at most 20 words."
    )
    log = "\n".join(f"{sentence!r} -> {activation:.1f}" for sentence, activation in evidence)
    return [{"role": "system", "content": system}, {"role": "user", "content": log}]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_explanation_messages(explanation_messages)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now we write an explanation from each source of evidence. The explainer, the prompt, the number of observations and the first excerpt are the same for all of them; only the other six observations differ. (Qwen's repeated and
rejected calls add no line.)

Each explanation is scored by [7.2]'s simulator, which reads the explanation and predicts the activation on every token, in two ways:

- **the usual score**: the correlation with the real activations on corpus text, the latent's 5 strongest excerpts from documents nobody has shown the explainer and 5 random ones. This is [7.2]'s "top-and-random" score;
- **the edit score**: the correlation with the real activations on the last word of 16 random sentences from the test grid.

As a control, we also score every latent with the explanation of *another* latent.

**Make a prediction first:** which of the two scores will notice that an explanation was written from top excerpts only?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def evidence_lines(grid, calls):
    """The (sentence, activation) pairs behind a list of calls, starting with the strongest excerpt; repeats and rejections add nothing."""
    cells = dict.fromkeys([0] + [cell for cell in calls if cell is not None])
    acts = grid.probe.acts.ravel()
    return [("".join(grid.probe.tokens[cell]).replace("\n", "↵"), float(acts[cell])) for cell in cells]


sources = {
    "one excerpt": [[] for _ in grids],
    "more top excerpts": [g.probe.excerpt_cells[1 : BUDGET + 1] for g in grids],
    "Qwen's experiments": agent_calls["Qwen"],
    "random edits": [random_calls(g, seed=0) for g in grids],
    "disagreement": controller,
}
explanations = {}
for name, calls in sources.items():
    chats = [explanation_messages(evidence_lines(g, c)) for g, c in zip(grids, calls)]
    explanations[name] = [verbalizers.clean_explanation(r) for r in verbalizers_utils.generate_chat(qwen_tokenizer, qwen, chats, max_new_tokens=50)]
explanations["another latent's"] = explanations["disagreement"][1:] + explanations["disagreement"][:1]

for j in [0, 47, 3, 34]:
    print(f"latent {grids[j].latent}")
    for name in ("more top excerpts", "disagreement"):
        print(f"  {name:>18}: {explanations[name][j]}")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

corpus_acts = utils.sae_acts(gpt2, sae8, score_tokens, [g.latent for g in grids])
windows = []
for j in range(len(grids)):
    places = verbalizers.scoring_examples(corpus_acts[..., j], t.Generator().manual_seed(j), n_top=5, n_random=5)
    windows.append([verbalizers.get_window(gpt2, score_tokens, corpus_acts[..., j], seq, pos) for seq, pos in places])


# the same 16 test sentences for every source, never sentence 0 (the excerpt that starts the test grid)
test_cells = [np.random.default_rng(j).permutation(np.arange(1, g.test.acts.size))[:16] for j, g in enumerate(grids)]


def simulate(requests):
    return verbalizers.simulate_activations(qwen_tokenizer, qwen, requests, batch_size=64)


def usual_scores(texts):
    """[7.2]'s simulation score on 5 top and 5 random corpus excerpts, one number per latent."""
    predicted = iter(simulate([(text, toks) for text, latent_windows in zip(texts, windows) for toks, _ in latent_windows]))
    return np.array([verbalizers.correlation_score(t.cat([next(predicted) for _ in w]), t.cat([acts for _, acts in w])) for w in windows])


def edit_scores(texts):
    """Correlation between simulated and real activations on the last word of the 16 test sentences, one number per latent."""
    predicted = iter(simulate([(text, g.test.tokens[cell]) for text, g, cells in zip(texts, grids, test_cells) for cell in cells]))
    return np.array(
        [
            verbalizers.correlation_score(t.stack([next(predicted)[-1] for _ in cells]), t.tensor(g.test.acts.ravel()[cells], dtype=t.float32))
            for g, cells in zip(grids, test_cells)
        ]
    )


scores = {
    "usual score": {name: usual_scores(texts) for name, texts in explanations.items()},
    "edit score": {name: edit_scores(texts) for name, texts in explanations.items()},
}
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for ax, (title, by_source) in zip(axes, scores.items()):
    for y, (name, values) in enumerate(by_source.items()):
        mean, low, high = paired_bootstrap(values, np.zeros_like(values))
        color = {"more top excerpts": "#c8553d", "disagreement": "#2a6f97", "Qwen's experiments": "#f2a541"}.get(name, "#888888")
        ax.errorbar(mean, y, xerr=[[mean - low], [high - mean]], fmt="o", ms=8, capsize=4, color=color)
    ax.axvline(0, color="black", lw=0.8, ls=":")
    ax.set(title=title, xlabel="correlation (mean over latents, 95% interval)")
axes[0].set(yticks=range(len(explanations)), yticklabels=explanations)
axes[0].invert_yaxis()
fig.suptitle("Explanations written by Qwen from different evidence")
fig.tight_layout()
plt.show()
for title, by_source in scores.items():
    print(title, {name: round(float(values.mean()), 3) for name, values in by_source.items()})
    for a, b in [("disagreement", "more top excerpts"), ("disagreement", "random edits"), ("Qwen's experiments", "more top excerpts"), ("more top excerpts", "one excerpt"), ("disagreement", "another latent's")]:
        compare(a, b, by_source)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/explanation_scores.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this figure?</summary>

Neither score noticed. On both sides, the explanations written from chosen experiments are a little ahead of those written from top excerpts (+0.028 on the usual score, +0.054 on the edit score), and both intervals include 0. So
does every other comparison between two sources of evidence that the cell printed. The scores aren't blind: they do tell a latent's own explanation from another latent's (+0.071 and +0.099, both intervals above 0). But with 59
latents, they can't tell which evidence it was written from.

Your fixed reader saw a clear difference between the same two sets of evidence. So where did it go? Look at the explanations printed above the figure:

- Latent 19344 fires on `" *"` and nothing else. From top excerpts, Qwen gets it right: "the presence of a star". From the controller's evidence it writes that the latent responds to "table". That is one of the words that *didn't*
  fire: Qwen read a 0 as a hit.
- For latent 6699, the US states, both explanations settle on "Nebraska".

This is the planted table from Part 2 again. Chosen experiments mostly add *negative* evidence, and a reader that can't use a "no" gains nothing from it. Better evidence is only worth its price if whoever reads it, a person or a
model, can use it.

It is also a warning about the metric. If you had compared two agents by the score of their explanations alone, you'd have reported "no difference", although one collected much better evidence than the other. Score the evidence
and the explanation separately.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- Six more top excerpts made the reader worse (+0.070), and six edits made it better (−0.041 with your controller). Nearly all excerpts fire, so they can only broaden an explanation.
- Leaving the list of excerpts mattered much more than choosing cleverly: on real latents, your controller and random edits are too close to tell apart.
- Letting Qwen choose beat *watching*, but not *random edits*: it repeated or wasted about half of its calls. Judge an agent against random experiments with the same budget, not only against passive evidence.
- To find out whether an agent's experiments are worth anything, give them to a reader you trust, and test that reader on sentences nobody has seen. The score of the final explanation mixes the choice of evidence with the reading
  of it, and here it showed no difference.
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
About 20 minutes. Five questions about runs you haven't seen. In each one, the code differs from a call you made in this lesson by a line or two; don't run it until you've answered.

1. Answer every question in `my_answers` below, with one sentence of reasoning in `my_reasons`.
2. Run the cell after it to score yourself with `quiz.score(my_answers)`.
3. Open each **Reveal** for the real numbers and what a good mental model would have said.

The right interval gives full points and any other interval gives nothing.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q1 (Easy): a different first observation

**From the lesson.** In Part 1 you were told that a red circle fired, and your controller asked for the rest.

**This question changes.** The first observation is a red **star** that fired, and the unit is `any thing`: it fires on every object.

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

**From the lesson.** Starting from the red circle, your controller identified all nine planted units with at most 4 experiments. It updated its weights after every response.

**This question changes.** No updates. We compute the disagreement map once, after the red circle, take the 4 unobserved objects with the largest disagreement (ties go to the first in the list, as before), run all four, and only
then compute the weights.

```diff
- run_controller(planted_predictions, respond, {RED_CIRCLE: 1.0}, budget=4)
+ first_map = probe_disagreement(planted_predictions, hypothesis_weights(planted_predictions, {RED_CIRCLE: 1.0}, 0.1))
+ first_map[RED_CIRCLE] = -1
+ batch = np.argsort(-first_map, kind="stable")[:4]     # run these four, then compute the weights once
```

**Question.** How many of the nine units does this identify?

| a | b | c | d | e |
|---|---|---|---|---|
| 0 to 2 | 3 or 4 | 5 or 6 | 7 or 8 | 9 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q3 (Medium): half watching, half choosing

**From the lesson.** After one excerpt, the reader's error on new sentences at layer 8 was 0.187. Six more top excerpts took it to 0.258, and six experiments chosen by disagreement to 0.147.

**This question changes.** The reader first sees 3 more top excerpts, and then your controller gets the last 3 observations, starting from what those excerpts showed.

```diff
- calls = controller_calls(g, fires(g.probe.acts))
+ seen = g.probe.excerpt_cells[1:4]
+ observed = {0: 1.0, **{cell: responses[cell] for cell in seen}}
+ calls = seen + run_controller(grid_table(g.probe), lambda cell: responses[cell], observed, 3, sigma=SIGMA)["order"]
```

**Question.** What is the mean error on new sentences after these 6 observations?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.11 | 0.11 to 0.14 | 0.14 to 0.165 | 0.165 to 0.21 | 0.21 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q4 (Hard): an early layer

**From the lesson.** Of the layer-8 latents, 27% still fired on the word of their strongest excerpt when it came after `"He wrote the word"`.

**This question changes.** The latents come from the SAE at layer 2 (`blocks.2.hook_resid_pre`).

```diff
- sae8 = utils.load_sae(8, device)
+ sae2 = utils.load_sae(2, device)
```

**Question.** What fraction of the layer-2 latents that pass the positive control still fires on its word after `"He wrote the word"`?

| a | b | c | d | e |
|---|---|---|---|---|
| below 25% | 25% to 45% | 45% to 75% | 75% to 90% | 90% or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q5 (Hard): no menu

**From the lesson.** Choosing from a menu of contexts and words, Qwen spent 40% of its six calls per latent on a cell whose answer was already known.

**This question changes.** The menu is gone. Qwen reads the latent's 5 strongest excerpts, with the words on which it fires marked, and writes **its own sentences**: `{"tool": "activation", "text": "..."}`. It gets 8 calls per
latent, on the first 32 latents of the lesson. The prompt still contains all its earlier calls and their results.

```diff
- run_llm_agents(propose, [utils.grid_brief(g.probe) for g in grids], grid_tools, 6)
+ run_llm_agents(propose, [utils.text_brief(...) for g in grids[:32]], text_tools, 8)
```

**Question.** What fraction of all calls repeats a sentence that Qwen has already sent to the same latent (ignoring upper and lower case)?

| a | b | c | d | e |
|---|---|---|---|---|
| below 5% | 5% to 20% | 20% to 40% | 40% to 60% | 60% or more |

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
        "Q1": Interval("b", points=1),
        "Q2": Interval("a", points=2),
        "Q3": Interval("d", points=2),
        "Q4": Interval("c", points=3),
        "Q5": Interval("e", points=3),
    }
)
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Reveal Q1</summary>

**b, 1 experiment** (1 point).

Only three of the nine explanations predict that a red star fires: `red thing`, `warm thing` and `any thing`. The other six name circles or round shapes. The controller asks for an object on which the three disagree, and a single
yes from an object that is neither red nor orange leaves `any thing` alone.

The first observation did most of the work: a red star rules out six explanations, a red circle none. An odd example that fires is worth more than a typical one. If you chose d, you took over the number from the red-circle
start, where the same unit needs 3.

</details>

<details>
<summary>Reveal Q2</summary>

**a, only 2 of 9** (2 points): `red round shape` and `red thing`.

The four objects with the largest disagreement are the orange octagon, the red octagon, the red square and the red triangle. Each one is a good *first* experiment. Together they're a bad set, because they ask nearly the same
thing: the red square and the red triangle always give the same answer, and no object outside red and orange is among them.

Disagreement is measured against what you believe now, and after one answer you believe something else. That is why `run_controller` computes the weights again in every round, and it's what you give up when an agent plans all of
its experiments in advance. If you chose e, you expected four good questions to be worth four good questions in any order.

</details>

<details>
<summary>Reveal Q3</summary>

**d, 0.186** (2 points). After the three excerpts the error is 0.233, and the three experiments bring it back to where it started (0.187).

The excerpts did damage first: they moved the reader's belief towards the broad explanations. The experiments then have to undo that before they can add anything, and half the budget is gone. Compare the full budget of
experiments, 0.147.

If you chose c, you expected three experiments to end up near the full six, as the first three do when they start from one excerpt. If you chose e, you expected that excerpts can't be repaired: they can, since the narrow
explanations only lost weight and weren't crossed out (`sigma` is 0.7).

</details>

<details>
<summary>Reveal Q4</summary>

**c, 60%** of 55 layer-2 latents (3 points), against 27% at layer 8.

At layer 2 the residual stream has been through two blocks and is still mostly about the current token, so many latents have the full columns of latent 19344 in the grid figure: the word is enough. By layer 8, attention has mixed
in the context, and a latent's word usually has to come in the right place.

If you chose b, you expected the depth to make no difference. If you chose e, you took the early layers for a lookup table of tokens; four in ten of these latents already need something from the context.

</details>

<details>
<summary>Reveal Q5</summary>

**e, 69%** of calls are repeats (3 points), and another 5% are rejected. Most latents get one, two or three different sentences out of eight calls.

Without a menu there are endless new sentences to try, so you might expect fewer repeats than the 40% from the lesson. The opposite happens. A likely reason is that the menu did part of the work, by listing the options. Without it
Qwen has to *invent* a different sentence, and what a small model finds most likely after a prompt full of its own sentence is that sentence again.

If you chose c or d, you expected the same behaviour as with the menu. If you chose a or b, you assumed that a model with its whole history in the prompt uses it. The remedy isn't a better reader or a larger budget: check for
repeats in the loop, before the call is spent.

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

QUIZ_EDGES = {"Q1": [1, 2, 3, 4], "Q2": [3, 5, 7, 9], "Q3": [0.11, 0.14, 0.165, 0.21], "Q4": [0.25, 0.45, 0.75, 0.9], "Q5": [0.05, 0.2, 0.4, 0.6]}
quiz_values = {}

# Q1: the first observation is a red star
anything, red_star = HYPOTHESES.index("any thing"), PROBES.index(("red", "star"))
q1_run = run_controller(planted_predictions, lambda p: planted_predictions[anything, p], {red_star: 1.0}, budget=6)
quiz_values["Q1"] = len(q1_run["order"])

# Q2: four probes at once, without updating in between
first_map = probe_disagreement(planted_predictions, hypothesis_weights(planted_predictions, {RED_CIRCLE: 1.0}, sigma=0.1))
first_map[RED_CIRCLE] = -1
batch = [int(p) for p in np.argsort(-first_map, kind="stable")[:4]]
batch_left = []
for h in range(len(HYPOTHESES)):
    observed = {RED_CIRCLE: 1.0, **{p: planted_predictions[h, p] for p in batch}}
    batch_left.append(int((hypothesis_weights(planted_predictions, observed, sigma=0.1) > 0.01).sum()))
quiz_values["Q2"] = batch_left.count(1)

# Q3: three excerpts, then three experiments
mixed = []
for g in grids:
    responses, seen = fires(g.probe.acts), g.probe.excerpt_cells[1:4]
    observed = {0: 1.0, **{cell: responses[cell] for cell in seen}}
    chosen = run_controller(grid_table(g.probe), lambda cell: responses[cell], observed, 3, sigma=SIGMA)["order"]
    mixed.append(curve_for(g, seen + chosen))
mixed = np.array(mixed)
quiz_values["Q3"] = float(mixed[:, -1].mean())

# Q4: layer 2
sae2 = utils.load_sae(2, device)
grids2 = utils.build_edit_grids(gpt2, sae2, excerpt_tokens, utils.pick_latents(gpt2, sae2, excerpt_tokens, 64, seed=0))
grids2 = [g for g in grids2 if g.probe.acts[0, 0] >= 5]
quiz_values["Q4"] = float(np.mean([g.probe.acts[g.probe.n_excerpt_contexts, 0] >= FIRES for g in grids2]))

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
print(f"Q2: ran {', '.join(' '.join(PROBES[p]) for p in batch)}; explanations left per unit {batch_left}, {quiz_values['Q2']} units identified")
print(f"Q3: error {mixed[:, 0].mean():.3f} at the start, {mixed[:, 3].mean():.3f} after 3 excerpts, {quiz_values['Q3']:.3f} after 3 experiments more")
print(f"Q4: {quiz_values['Q4']:.0%} of {len(grids2)} layer-2 latents fire on their word after an unrelated context")
print(f"Q5: {quiz_values['Q5']:.0%} of calls repeated, {np.mean([label == 'rejected' for labels in text_labels for label in labels]):.0%} rejected; new sentences per latent: {[labels.count('new') for labels in text_labels]}")
for question, edges in QUIZ_EDGES.items():
    letter = "abcde"[sum(quiz_values[question] >= edge for edge in edges)]
    assert letter == quiz.questions[question].key, f"{question}: the run gives {letter}, the key says {quiz.questions[question].key}"
print("The written key matches these runs.")
if t.cuda.is_available():
    print(f"Peak GPU memory in this notebook: {t.cuda.max_memory_allocated() / 2**30:.1f} GB")

fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), width_ratios=[1, 1.3, 1, 1.3])
axes[0].bar(["one at a time,\nupdating", "four at once"], [len(HYPOTHESES), quiz_values["Q2"]], color=["#2a6f97", "#888888"])
axes[0].set(title="Q2: units identified (of 9)", ylim=(0, 9.5))
axes[1].plot(curves["more top excerpts"].mean(0), "^-", color="#c8553d", label="6 excerpts")
axes[1].plot(mixed.mean(0), "D-", color="#7a5195", label="3 excerpts, then 3 experiments")
axes[1].plot(curves["disagreement"].mean(0), "o-", color="#2a6f97", label="6 experiments")
axes[1].set(title="Q3: error on new sentences", xlabel="observations after the first excerpt", ylim=(0, 0.3))
axes[1].legend(fontsize=8)
word_alone = np.mean([g.probe.acts[g.probe.n_excerpt_contexts, 0] >= FIRES for g in grids])
axes[2].bar(["layer 8", "layer 2"], [word_alone, quiz_values["Q4"]], color=["#888888", "#2a6f97"])
axes[2].set(title="Q4: fires on its word\nin an unrelated context", ylim=(0, 1))
color_of = {"new": "#2a6f97", "repeated": "#f2a541", "rejected": "#000000"}
canvas = np.array([[plt.matplotlib.colors.to_rgb(color_of[label]) for label in labels] for labels in text_labels])
axes[3].imshow(canvas, aspect="auto")
axes[3].set(title="Q5: Qwen writes its own sentences\n(blue new, orange repeated, black rejected)", xlabel="call", ylabel="latent", xticks=range(8), xticklabels=range(1, 9), yticks=[])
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

- **Q2.** Both bars use the same budget of four experiments. The only difference is whether the weights are updated in between.
- **Q3.** The purple line follows the red one for three steps, because it *is* the same evidence, and then turns around. It ends where it started, and well above the blue line.
- **Q4.** The share of latents whose word is enough on its own, at layer 8 and at layer 2.
- **Q5.** One row per latent, as in the signature figure. Compare how early the orange starts: with a menu, Qwen's repeats took over around the fourth call, and without one around the third.

</details>

**What this quiz tested**

- Q1, Q2: what an observation rules out, and why updating between experiments is worth more than running four good ones at once.
- Q3: whether evidence that all points the same way can be repaired by a few experiments.
- Q4: reading a stripe in an edit grid as a claim about the latent.
- Q5: knowing what your agent does when nobody checks its calls.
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
## An agent on a latent of your choice

This is the agent of quiz question 5: no menu, Qwen writes its own sentences. Pick any latent of the layer-8 SAE (browse them on [Neuronpedia](https://www.neuronpedia.org/gpt2-small/8-res-jb)). The cell prints its 8 calls, and
then two explanations of the latent written with your `explanation_messages`: one from its 8 strongest excerpts, and one from its strongest excerpt and the agent's own sentences. Your prompt says that each activation is the one on
the last word, so every sentence is cut off after the word on which it was measured.

Two things to try: add `Never repeat an experiment.` to `NEXT_REQUEST`, and ask for a sentence on which the leading hypothesis predicts **0**.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

LATENT = 23740  # any latent of the layer-8 SAE

latent_acts = utils.sae_acts(gpt2, sae8, excerpt_tokens, [LATENT])[..., 0]
world = utils.TextWorld(gpt2, sae8, LATENT, latent_acts.max().item())


def up_to_strongest_word(text):
    """(text cut off after the token with the largest activation, that activation)."""
    toks, acts = world.token_acts(text)
    if acts.max() == 0:
        return text.replace("\n", "↵"), 0.0
    return "".join(toks[: int(acts.argmax()) + 1]).replace("\n", "↵"), acts.max().item()


[history] = run_llm_agents(propose, [utils.text_brief(gpt2, excerpt_tokens, latent_acts)], [world.tool], budget=8)
for k, (row, label) in enumerate(zip(history, label_calls(history)), 1):
    print(f"call {k} ({label}): {format_record(row)}")

top_texts = [
    "".join(verbalizers.get_window(gpt2, excerpt_tokens, latent_acts, seq, pos)[0])
    for seq, pos in verbalizers.top_activating_examples(latent_acts, 8)
]
own_texts = list(dict.fromkeys(row["action"]["text"] for row in history if "error" not in row))
for name, texts in {"8 strongest excerpts": top_texts, "1 excerpt + the agent's sentences": [top_texts[0], *own_texts]}.items():
    chat = explanation_messages([up_to_strongest_word(text) for text in texts])
    reply = verbalizers_utils.generate_chat(qwen_tokenizer, qwen, [chat], max_new_tokens=50)[0]
    print(f"explanation from {name}: {verbalizers.clean_explanation(reply)}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Open questions

- **A bigger experimenter.** Load `Qwen/Qwen3-4B` instead of the 1.7B model (it needs about 8 GB more) and redraw the signature figure. Does it repeat itself less? Do the additional new calls lower the error, or are they new
  sentences on which every explanation agrees?
- **A kinder error message.** On some latents all six of Qwen's calls were rejected. The message says that a context doesn't exist, but not which ones do. Change it in `utils.grid_tool` so that it lists the allowed letters. How
  many calls does that save, and do the saved calls turn out new or repeated?
- **A better menu.** Your controller could only pick among nine explanations that we wrote. Let Qwen propose explanations as sentences, predict each cell with [7.2]'s simulator, and hand that table to `run_controller`. Which part
  becomes the bottleneck?
- **When to stop.** With `sigma = 0.7` the controller rarely stops early. Can you find a stopping rule that saves half the calls and keeps the error?
- **Give the explainer negatives for free.** Top excerpts fail because they all fire. How many random corpus sentences, on which nothing happens, would you have to mix in to repair them, and why is `"this context" + " table"`
  worth more than a random sentence?

## What this lesson doesn't show

- **One kind of model organism.** 59 latents of one SAE at one layer of GPT-2 Small. MAIA and OpenMAIA use much larger multimodal models on image models, with tools that generate and edit pictures. A 1.7B text model with a menu
  says little about how good they are.
- **An error that depends on the nine explanations.** The reader can only believe mixtures of nine rules about words and contexts. A latent that responds to, say, the length of the sentence has a high error whatever the evidence.
- **Edited sentences are unusual sentences.** `"He wrote the word" + "ber"` is not something GPT-2 has often read. A latent that is silent there may still respond to that word in a natural context we didn't try.
- **Latents we left out.** The positive control removed the latents that don't respond to a short sentence at all. For those, this whole approach says nothing.
- **"Fires" is a threshold.** We counted an activation of 1 out of 10 as firing. We chose it, and `sigma`, on 32 other latents.

## Further reading

- [A Multimodal Automated Interpretability Agent](https://multimodal-interpretability.csail.mit.edu/maia/) (MAIA): a vision-language model that designs experiments on image models with a Python toolbox. Read how its tools make
  counterfactual images, and which of its reported failures you recognise from this lesson.
- [OpenMAIA](https://openreview.net/pdf?id=KitDRi76It): a MAIA-style agent built on open models.
- [MAIA's code](https://github.com/multimodal-interpretability/maia): the tool interface and the prompts.
'''
