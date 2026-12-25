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

# Part 3 reuses the explainer and the simulator you built in [7.2]
import part2_feature_verbalizers.solutions as verbalizers
import part2_feature_verbalizers.utils as verbalizers_utils
import part6_interpretability_agents.tests as tests
import part6_interpretability_agents.utils as utils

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
