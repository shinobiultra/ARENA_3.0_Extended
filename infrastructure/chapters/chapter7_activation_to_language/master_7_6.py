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
{{INTRO}}
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

{{CONTENT}}
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

{{HARDWARE}}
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
| **any colour** | any circle | any round shape | anything |

All nine predict that a red circle fires. Showing the unit more red circles could go on forever without ruling out a single one.

We'll store what the explanations claim in one table, `predictions`, of shape `(n_hypotheses, n_probes)`: entry `[h, p]` is the activation hypothesis `h` predicts for experiment `p`. Everything you write in this
part only looks at such a table. In Part 3 the rows will be explanations written by a language model, the columns will be sentences, and your functions will run on them unchanged.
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

`predictions[:, list(observed)]` picks the observed columns. If `sigma` is small, `exp(-E / 2σ²)` underflows to 0 for every hypothesis; subtracting the smallest error from all of them first leaves the ratio unchanged and keeps the best one at 1.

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

The orange octagon is the darkest. Four of the nine explanations (warm round shape, warm thing, any round shape, anything) say it fires and five say it doesn't, so either answer removes about half of them. A red octagon removes
three or six, and a blue star, which only "anything" expects to fire, almost always removes just one.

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
3. ask the policy for a probe. If it returns `None`, stop. The reason is `"declined"` if some unobserved probe still has disagreement above `1e-9`, and `"indistinguishable"` if none has. (A policy that gives up is not the same as a question that can't be answered.)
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

{{TRACE_READING}}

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
    print(f"{name:>13}: identified after 2 / 4 / 8 experiments: {curve[2]:.2f} / {curve[4]:.2f} / {curve[8]:.2f}; 90% reached after {int(np.argmax(curve >= 0.9))}")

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

{{POLICY_READING}}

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

{{PLAY1_READING}}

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
- `tools[u](action) -> dict(action=..., activation=..., ...)` runs an experiment on unit `u`, and raises `ValueError` if the arguments are not allowed.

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

{{PLANTED_READING}}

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

In [7.2] the explainer read a latent's **top excerpts**: the places in a large text sample where it fires most. That is *passive* evidence. Nobody chose it to test anything; it's simply what the search for large activations turned up. Here is
the question this part is about: with the same number of observations, does it matter whether they are excerpts we are shown or experiments we choose?

## The same nine explanations, for a word in a context

Take one excerpt, and call the token where the latent fires the **word** and everything before it the **context**. Whatever fires the latent could be in the word, in the context or in the combination, and one excerpt can't say which. That is
the red circle again, with words for colours and contexts for shapes:

| | this context only | contexts like those in the excerpts | any context |
|---|---|---|---|
| **this word only** | | | |
| **words like those in the excerpts** | | | |
| **any word** | | | |

The experiments are **edits**: put a word from one excerpt after the context of another. For every latent we've built a **probe grid** out of its 7 strongest excerpts: 7 contexts plus one that has nothing to do with the latent (`"He wrote the word"`),
and their words plus two unrelated ones (`" table"` and `" quickly"`). Each cell is one sentence, and the measurement is the latent's activation on the last word, scaled so that 10 is the largest activation in 1,000 documents.

The excerpts themselves lie on the diagonal of this grid: context 3 with word 3 is excerpt 3. **Everything off the diagonal is a sentence that no list of top excerpts will ever show you.**
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

gpt2 = utils.load_gpt2(device)
sae8 = utils.load_sae(8, device)
pile = utils.load_pile_tokens(gpt2, 2000)
excerpt_tokens, score_tokens = pile[:1000], pile[1000:]

# 96 random latents. We used the middle 32 to choose `SIGMA` and `FIRES` below, so the results come from the other 64
shuffled_latents = utils.pick_latents(gpt2, sae8, excerpt_tokens, 96, seed=0)
candidate_grids = utils.build_edit_grids(gpt2, sae8, excerpt_tokens, shuffled_latents[:32] + shuffled_latents[64:])

grids = [g for g in candidate_grids if g.probe.acts[0, 0] >= 5]
print(f"{len(candidate_grids)} latents; {len(grids)} still fire (activation 5 or more) when their top excerpt is cut out of its document and run on its own")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Look at the last line that cell printed before going on. We cut each latent's strongest excerpt out of its document and pasted it into our own tool. The activation should be close to 10. For a few latents it was close to 0: they depend on
something that a 16-token sentence doesn't have, such as text further back or the position in the document.

This is a **positive control**: before you trust an instrument's zeros, check that it can read something you know is there. An agent that experiments on one of these latents gets nothing but zeros, whatever it tries, and could easily write
a confident story about what the latent "does not respond to". We leave them out.

**Make a prediction first:** a latent that only cares about the word, wherever it stands, and a latent that only cares about the context: what does each one look like in a grid with contexts as rows and words as columns?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

fig, axes = plt.subplots(2, 4, figsize=(15, 8.5))
for grid, ax in zip([grids[i] for i in {{FINGERPRINTS}}], axes.flat):
    probe = grid.probe
    image = ax.imshow(probe.acts, cmap="Blues", vmin=0, vmax=10, aspect="auto")
    ax.set_xticks(range(len(probe.words)), [utils.show(w)[1:-1][:10] for w in probe.words], rotation=50, ha="right", fontsize=8)
    ax.set_yticks(range(len(probe.contexts)), ["…" + utils.show(c)[1:-1][-13:] for c in probe.contexts], fontsize=8)
    for cell in probe.excerpt_cells:
        row, column = divmod(cell, len(probe.words))
        ax.add_patch(plt.Rectangle((column - 0.46, row - 0.46), 0.92, 0.92, fill=False, lw=1.6, color="#d18f00"))
    ax.axvline(probe.n_excerpt_words - 0.5, color="#c8553d", lw=1)
    ax.axhline(probe.n_excerpt_contexts - 0.5, color="#c8553d", lw=1)
    ax.set_title(f"latent {grid.latent}")
fig.suptitle("Every context (rows) with every word (columns). Orange boxes: the top excerpts. Right of / below the red lines: unrelated words and contexts")
fig.colorbar(image, ax=axes, shrink=0.6, label="activation on the last word (0 to 10)")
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
<details>
<summary>Help - how should I interpret these grids?</summary>

{{FINGERPRINT_READING}}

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

Write the nine explanations as a table, as we did for the planted unit. The grid has `n_contexts` rows and `n_words` columns, and its cells are numbered row by row, so context `r` with word `c` is probe `r * n_words + c`. Context 0 and word 0 are
"this context" and "this word" (the strongest excerpt). The first `n_excerpt_contexts` contexts and the first `n_excerpt_words` words come from excerpts; the rest are unrelated.

Return an array of shape `(9, n_contexts * n_words)` with a 1 where the explanation says the latent fires. Order the rows like the table above, line by line: this word × (this context, excerpt contexts, any context), then excerpt words × the same
three, then any word × the same three.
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

We need a score for a *source of evidence*. The idea: give the evidence to a fixed reader (your `hypothesis_weights`), and ask how well what it now believes predicts sentences **nobody has shown it**. If two sources are read by the same reader,
only the evidence can make the difference.

For the test sentences, each latent has a second **test grid** made from its excerpts 8 to 13 and other unrelated words and contexts. `test_predictions` holds what the nine explanations say about its cells, and `test_fired` what really happened (1 if
the latent fired, 0 if it didn't).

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

We say a latent *fires* on a sentence if its activation is at least 1 out of 10. Real latents don't follow any of the nine rules exactly, so `sigma` is 0.7 here: one surprising response makes an explanation less likely, and doesn't kill it.

**Make a prediction first:** compared with knowing one excerpt, what will reading six more top excerpts do to the error on new sentences?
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

{{CURVES_READING}}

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

Some latents are easy for every source and some are hard for all of them, so two mean errors with an error bar each would hide a consistent difference behind the variation between latents. We compare the sources *on the same latent* instead.

`a` and `b` are the errors of two sources, one entry per latent. Return `(mean difference a - b, low, high)`, where low and high are the 2.5% and 97.5% quantiles of the mean difference over `n_boot` resamples of the **latents** (drawn with
replacement, as many as there are). Use `np.random.default_rng(seed)`.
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

{{BOOTSTRAP_READING}}

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The language model takes over the choosing

Now Qwen gets the same menu as your controller: the contexts of the probe grid as letters, the words as numbers, the strongest excerpt as its first observation, and {{BUDGET_WORD}} calls. A call looks like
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

For every call, return how much it *could* have told the reader: the disagreement (`probe_disagreement`) on that cell among the explanations, with the weights they had **just before** the call. A rejected call (`None`) is worth 0. So is a call to a
cell that was already observed: the latent is deterministic, so its answer is known, even if the explanations still disagree about it (with a large `sigma` they will).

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
example = {{EXAMPLE_INDEX}}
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

One row per latent, one column per call. On the left are Qwen's calls, on the right your controller's. The darker a blue cell, the more the nine explanations disagreed about that call when it was made. Orange cells are calls whose answer was
already known, and a cross is a rejected call.

**Make a prediction first:** of Qwen's {{BUDGET_WORD}} calls per latent, how many do you expect to be new? And your controller's?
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
fig, axes = plt.subplots(1, 3, figsize=(13, 8.5), width_ratios=[1, 1, 1.7])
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
axes[2].set(yticks=range(len(order)), yticklabels=order, xlabel="error on new sentences, minus the error after 6 more top excerpts\n(paired over latents, 95% interval; left = better)")
axes[2].invert_yaxis()
axes[2].set_title("What the evidence was worth")
fig.suptitle("Blue: new, darker = the explanations disagreed more. Orange: the answer was already known. x: rejected")
fig.tight_layout()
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

{{SIGNATURE_READING}}

</details>
'''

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

`evidence` is a list of `(sentence, activation)` pairs; the activation is the latent's response, from 0 to 10, on the **last word** of the sentence. Return a chat (a list of `{"role", "content"}` dictionaries, ending with a `user` message) that gets a small
model to write one short phrase saying what the latent responds to.

The wording is up to you, but the test checks that every sentence appears on a line with its activation, written with one decimal. That includes the sentences on which **nothing happened**. They are the only thing in this prompt that a list of top
excerpts could not have told the model, so say what a 0 means.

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
