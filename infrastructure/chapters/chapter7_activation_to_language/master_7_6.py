# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Explain a neuron with an experiment", "icon": "1-circle-fill", "subtitle": ""},
    {"title": "A small tool interface with a real budget", "icon": "2-circle-fill", "subtitle": ""},
    {"title": "Choose the experiment that separates hypotheses", "icon": "3-circle-fill", "subtitle": ""},
    {"title": "Evaluate explanations rather than eloquence", "icon": "4-circle-fill", "subtitle": ""},
    {"title": "A language-model agent", "icon": "5-circle-fill", "subtitle": ""},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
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
A unit activates on two red circles. An explanation says “detects red.” Another says “detects circles.” A third says “detects red circles.” All three fit the examples. Which experiment should the interpreter run next?

An automated interpretability agent such as [MAIA](https://multimodal-interpretability.csail.mit.edu/maia/) answers by experimenting: it proposes
hypotheses, picks the experiment that separates them, runs it, and updates. Writing a plausible explanation is the easy part. In this lesson you build
that loop in a small world where the answer is known: a planted unit that fires only on red circles, a finite set of tools with a budget, and a
controller that picks the experiment on which the surviving explanations disagree. With two probes it identifies the unit and has held-out error 0.0,
against 0.25 for a label chosen from the first examples and 0.75 for a random one.

Then you hand the proposing to a language model. Given the same tools, validator and budget, Qwen3-1.7B wrote a valid experiment on only two of its
four calls on the planted unit, and on six real GPT-2 features its explanations, written after up to eight experiments of its own, scored 0.067 on
average on held-out text (0.145 at the best point of the curve, with four experiments), against 0.029 for a one-shot explanation from the top
examples. A small model that can use tools is not yet a good experimenter, and you will see where it goes wrong.

An articulate explanation is a hypothesis, not evidence. Our examples are public fixtures, so “held out” below means withheld from the controller's observation history, not unknown to you.

**In this section you will:**

- see why the next experiment matters more than the first explanation;
- build a small, validated tool interface with a budget;
- write the controller that picks the most informative experiment;
- plug a real language model in as the agent, and score its explanations on held-out inputs;
- catch an agent confirming its own first guess.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [7.2] Feature Verbalizers (explanations and simulation scoring) and [6.3] Feature Splitting, Absorption and Dashboards.

**Setup:** about 3 minutes on a CUDA GPU with 8 GB (170 seconds and 5.8 GB peak on an RTX 5090 Laptop); Parts 1 to 4 run on CPU in seconds, Part 5 needs the GPU. It downloads Qwen3-1.7B (about 3.5 GB), GPT-2 Small, two sparse autoencoders and a 33 MB text sample.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Explain a neuron with an experiment

You'll render a small controlled image world, read three properties off the images, and see why two red circles cannot tell "red" from "red circle".

> ##### Learning Objectives
>
> - Build a planted unit whose ground truth you know, and a frozen family of candidate explanations
> - Score an explanation by simulation error rather than by how fluent it sounds

### 2️⃣ A small tool interface with a real budget

You'll write the tools an agent may use (activation, ablation, steering), a validator that rejects anything else, and a parser for tool calls written as JSON text.

> ##### Learning Objectives
>
> - Treat a model's tool call as proposed data that is validated before anything runs
> - Compare a feature edit with an irrelevant control edit

### 3️⃣ Choose the experiment that separates hypotheses

You'll implement the loop of an experiment-choosing agent: keep the explanations consistent with the evidence, score each possible probe by how much the survivors disagree on it, and spend a limited budget.

> ##### Learning Objectives
>
> - Choose experiments by disagreement rather than by confirmation
> - Keep the reason a run stopped: identified, contradicted, indistinguishable or out of budget

### 4️⃣ Evaluate explanations rather than eloquence

You'll compare the controller with a one-shot label and a random label on scenes it never probed, and check the winner with a causal edit.

> ##### Learning Objectives
>
> - Score explanations on a held-out cohort and keep abstentions in the denominator
> - Read a causal check next to a simulation score

### 5️⃣ A language-model agent

You'll replace the controller's choice with Qwen3-1.7B writing JSON tool calls, run it on the planted unit and on six real GPT-2 features, and score its explanations on text it never saw.

> ##### Learning Objectives
>
> - Write the prompt, the parser and the budgeted loop that connect a language model to validated tools
> - Measure whether experiments improve an explanation, against one-shot and mismatched-explanation controls

### 🎯 Held-out Quiz

Five questions about runs you haven't seen: one experiment instead of two, a fifth candidate, an exclusive-or unit, and the agent with fewer experiments and on layer-2 features.

### ☆ Bonus

A policy that only confirms, and what this lesson doesn't show.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from pathlib import Path
import sys
import json
import math
import numpy as np
import pandas as pd
import torch as t
import matplotlib.pyplot as plt
from IPython.display import display

chapter = "chapter7_activation_to_language"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))
import part6_interpretability_agents.tests as tests
import part6_interpretability_agents.utils as utils

# Part 5 reuses the explainer and simulator of [7.2]
import part2_feature_verbalizers.solutions as verbalizers
import part2_feature_verbalizers.utils as verbalizers_utils

# The quiz scorer
sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

MAIN = __name__ == "__main__"
# Parts 1-4 use NumPy on the CPU (float64, so small analytic comparisons are exact); Part 5 uses the GPU.

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Explain a neuron with an experiment
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The controlled world has three binary properties: object color (red/blue), shape (circle/square) and
background (plain/striped). We render actual tiny RGB images. An explicit sensor extracts the properties, and
a planted unit computes $\operatorname{ReLU}(f_{red}+f_{circle}-1)$. Thus it responds only to red circles; the
stripe sensor is irrelevant. The unit is synthetic on purpose: we know its ground truth and can score the explanation independently.

The controller is allowed to request images and activations. It does not use the target's source code when
choosing an experiment. You can read that code to understand the unit, but the controller never touches it. The family is
deliberately small: red, circle, conjunction and stripes. A unique survivor is identified only **within that
family**. An outside-family target can still make it stop with a wrong survivor; the final play exposes
exactly this failure and requires a separate counterexample audit.

Two positively activating examples cannot distinguish color from conjunction. A decisive counterfactual changes one property while keeping the others
fixed. This is the scientific move the loop should learn to make. Looking at more identical positive examples can increase confidence without
increasing identifiability.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `render_scene`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

The scene dictionary has exactly `color`, `shape`, `background`, with values red/blue, circle/square,
plain/striped. Render a centered 3×3 object; our circle is a five-pixel cross, and the square fills all nine
pixels. Stripes occupy the left border only, so they never overwrite the object. Return float pixels in `[0,1]`.
Invalid categories must fail rather than being silently coerced into another example.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def render_scene(scene):
    """Render a 7×7 RGB controlled object on an explicit background."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if set(scene)!={"color","shape","background"} or scene["color"] not in {"red","blue"} or scene["shape"] not in {"circle","square"} or scene["background"] not in {"plain","striped"}:
        raise ValueError("Invalid controlled scene")
    image=np.zeros((7,7,3),dtype=float)
    if scene["background"]=="striped":image[::2,0,:]=.5
    mask=np.ones((3,3),bool) if scene["shape"]=="square" else np.array([[0,1,0],[1,1,1],[0,1,0]],bool)
    color=np.array([1.,0.,0.]) if scene["color"]=="red" else np.array([0.,0.,1.])
    image[2:5,2:5][mask]=color
    return image
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_render_scene(render_scene)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Assign through the central view with a Boolean mask. The stripe is a separate border region, which gives a clean background control.

</details>

<details>
<summary>Expected output</summary>

`All tests in test_render_scene passed!`

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `image_features`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return three float indicators. Red is determined by the center pixel. Circle is identified by four absent
corners of the central 3×3 region; require a visible center. Stripes are detected on the separate left border.
This sensor is valid only for our renderer and must not be described as a general vision feature extractor. A
natural-image bridge replaces it with a real cached neuron while keeping the experiment and scoring
interfaces.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def image_features(image):
    """Extract red, circle and stripe indicators from the controlled renderer."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if np.asarray(image).shape!=(7,7,3) or not np.isfinite(image).all():
        raise ValueError("Expected finite 7×7 RGB image")
    center=image[3,3]
    corners=image[[2,2,4,4],[2,4,2,4]]
    return np.array([float(center[0]>center[2]),float(center.sum()>0 and np.all(corners==0)),float(np.any(image[:,0]>0))])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_image_features(image_features)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Inspect the object and the background in disjoint regions. A center-only sensor cannot distinguish these two shapes.

</details>

<details>
<summary>Expected output</summary>

`All tests in test_image_features passed!`

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `hypothesis_predictions`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`features` is `(examples,3)` in red/circle/stripe order. Support exactly red, circle, red-and-circle and
stripes. Return one numeric prediction per example, and reject unknown names. The family is part of the
experimental design: adding a hypothesis after seeing evaluation errors changes the benchmark.
Natural-language explanations would need a separately frozen simulator or rubric rather than direct string
matching.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def hypothesis_predictions(name, features):
    """Predict unit activation from one frozen candidate explanation."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if name=="red":return features[:,0]
    if name=="circle":return features[:,1]
    if name=="red-and-circle":return features[:,0]*features[:,1]
    if name=="stripes":return features[:,2]
    raise ValueError("Unknown frozen hypothesis")
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_hypothesis_predictions(hypothesis_predictions)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A conjunction predicts zero on red squares and blue circles. Those counterexamples are more informative than a third red circle.

</details>

<details>
<summary>Expected output</summary>

`All tests in test_hypothesis_predictions passed!`

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `simulation_error`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Require matching nonempty vectors and finite values; return their mean squared difference. Do not discard examples where an explanation is wrong, and
do not fit a calibration slope using the evaluation labels. On binary predictions this is also the fraction of errors. A convincing text label with
high simulation error remains a failed explanation for this task.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def simulation_error(predicted, observed):
    """Mean squared activation error over every frozen evaluation example."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    p=np.asarray(predicted);y=np.asarray(observed)
    if p.shape!=y.shape or p.ndim!=1 or len(p)==0 or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("Finite aligned nonempty predictions required")
    return float(np.mean((p-y)**2))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_simulation_error(simulation_error)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The denominator is the full frozen cohort. A proper score must retain confident failures.

</details>

<details>
<summary>Expected output</summary>

`All tests in test_simulation_error passed!`

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SCENES=[dict(color=c,shape=s,background=b) for c in ["red","blue"] for s in ["circle","square"] for b in ["plain","striped"]]
HYPOTHESES=["red","circle","red-and-circle","stripes"]
def target_unit(features):
    return np.maximum(features[0]+features[1]-1.,0.)
initial_scenes=[SCENES[0],SCENES[1]]
initial_history=[dict(scene=dict(scene),activation=float(target_unit(image_features(render_scene(scene))))) for scene in initial_scenes]

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The same evidence supports different explanations
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

fig,axes=plt.subplots(1,4,figsize=(10,3))
for ax,scene in zip(axes,[SCENES[0],SCENES[2],SCENES[4],SCENES[6]]):
    activation=target_unit(image_features(render_scene(scene)))
    ax.imshow(render_scene(scene));ax.set_title(f"{scene['color']} {scene['shape']}\nactivation {activation:g}");ax.axis("off")
fig.suptitle("Change color or shape; plain background is fixed");fig.tight_layout();plt.show()
display(pd.DataFrame(initial_history))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/study_7_6_01.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Red circles activate; red squares and blue circles do not. The controller initially sees only the two red-circle observations, so the counterfactual
images are not yet in its history. You have now seen the answer, so don't count these images as a test of your own explanation. These visible
counterexamples are controls for a simple red-only or circle-only story.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

An explanation must predict unseen-to-controller responses, not merely summarize activating examples. The planted sensor makes the ground truth inspectable while keeping what the controller observes explicit.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ A small tool interface with a real budget
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
MAIA-style systems reason through experiments, not just descriptions. Their tools can generate or edit inputs
and inspect activations. That flexibility makes the execution boundary important: a model-generated tool call
is proposed data, not authority to execute arbitrary code. Our deliberately finite tool interface has three
actions: activation, ablate a specified sensor coordinate, and steer one coordinate by a bounded amount.

The scene vocabulary is finite. Actions have exact keys; there is no Python, shell, file path or network tool. The caller supplies the target function
and owns the budget. A real service must also enforce authenticated principal, consent, isolation and logging outside the language model. Our schema
validation is an educational contract, not a security sandbox.

We separate action validation from execution and keep observations as plain records. Failed or contradictory
experiments cannot disappear from a trace just because they would make the explanation less tidy. The
controller will only use activation probes for identification; feature edits are a later causal check. This
prevents an intervention from being silently mixed into the observational simulator evaluation.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `validate_action`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

For activation require exactly `tool,scene`; for ablate add `feature`; for steer add `feature,amount`. Feature
is a plain integer in 0..2. Amount is a finite plain number in `[-1,1]`. Reuse `render_scene` to validate
categories, not to run a target. Reject extra keys such as code, path or command. Return a copied dictionary,
including a copied scene, so a caller cannot mutate the already validated record by changing the original
scene later.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def validate_action(action):
    """Validate a finite activation/ablation/steering action without execution."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not isinstance(action,dict) or action.get("tool") not in {"activation","ablate","steer"}:
        raise ValueError("Unknown tool")
    expected={"tool","scene"}|({"feature"} if action["tool"]!="activation" else set())|({"amount"} if action["tool"]=="steer" else set())
    if set(action)!=expected or not isinstance(action["scene"],dict):raise ValueError("Invalid tool schema")
    render_scene(action["scene"])
    if "feature" in action and (type(action["feature"]) is not int or not 0<=action["feature"]<3):raise ValueError("Invalid feature")
    if "amount" in action and (type(action["amount"]) not in (int,float) or not np.isfinite(action["amount"]) or not -1<=action["amount"]<=1):raise ValueError("Invalid steering dose")
    return {**action,"scene":dict(action["scene"])}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_validate_action(validate_action)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Validate the exact key set for the selected tool. Rejecting a key is different from ignoring it and executing the rest.

</details>

<details>
<summary>Expected output</summary>

`All tests in test_validate_action passed!`

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `execute_tool`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Render the scene, extract a new feature vector, then optionally set one feature to zero or add a bounded dose clipped to `[0,1]`. Return `action` and
finite scalar `activation`; reject a nonfinite target result. Never mutate an input image/scene or return hidden target parameters. This analytic
feature edit is not a natural-image edit, and its off-manifold interpretation is explicit.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def execute_tool(action, target):
    """Execute one validated local tool call against a supplied target."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    action=validate_action(action);features=image_features(render_scene(action["scene"]))
    if action["tool"]=="ablate":features[action["feature"]]=0
    if action["tool"]=="steer":features[action["feature"]]=np.clip(features[action["feature"]]+action["amount"],0,1)
    value=float(target(features))
    if not np.isfinite(value):raise ValueError("Target returned a nonfinite activation")
    return dict(action=action,activation=value)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_execute_tool(execute_tool)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The test target has independent known weights. Testing only the red-circle target would fail to distinguish the irrelevant stripe from an ignored edit.

</details>

<details>
<summary>Expected output</summary>

`All tests in test_execute_tool passed!`

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `parse_backend_action`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Parse exactly one JSON object, rejecting duplicate keys and nonstandard NaN/Infinity constants. Then call `validate_action`. This is where a language
model plugs in (Part 5): it may produce a structured proposal, but its text is never passed to `eval` or `exec`. Ordinary prose, Markdown fences and
extra fields must fail clearly rather than being executed as a fallback.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def parse_backend_action(text):
    """Parse JSON and validate an action; never evaluate model-produced code."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    def pairs(items):
        out={}
        for key,value in items:
            if key in out:raise ValueError("Duplicate JSON key")
            out[key]=value
        return out
    def nonfinite(value):raise ValueError("Nonfinite JSON constant")
    try:action=json.loads(text,object_pairs_hook=pairs,parse_constant=nonfinite)
    except (TypeError,json.JSONDecodeError) as exc:raise ValueError("Expected one JSON action") from exc
    return validate_action(action)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_parse_backend_action(parse_backend_action)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A JSON parser can be configured to reject duplicate keys and nonfinite constants. Parsing is not authorization.

</details>

<details>
<summary>Expected output</summary>

`All tests in test_parse_backend_action passed!`

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A causal edit has a matched irrelevant control
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

scene=dict(color="red",shape="circle",background="striped")
actions=[dict(tool="activation",scene=scene),dict(tool="ablate",scene=scene,feature=0),dict(tool="ablate",scene=scene,feature=2),dict(tool="steer",scene=scene,feature=0,amount=-.5)]
observations=[execute_tool(a,target_unit)["activation"] for a in actions]
fig, ax = plt.subplots(figsize=(8, 3))
ax.bar(["no edit", "remove red", "remove stripe control", "red dose −.5"], observations)
ax.set(ylabel="unit activation", title="The planted conjunction needs red, not a stripe", ylim=(0, 1.1))
ax.tick_params(axis="x", rotation=15)
fig.tight_layout()
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/study_7_6_02.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The irrelevant stripe edit leaves the unit unchanged, while removing red sets activation to zero. A half-strength red edit gives an intermediate
response under this analytic ReLU unit. These are internal sensor interventions in the organism, not claims that a language model uses a named concept
the same way.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

Tool proposals need explicit schemas and caller-owned execution. The observation trace should contain what was actually run, and causal edits should remain distinct from ordinary simulator probes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Choose the experiment that separates hypotheses
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
After each observation, keep every candidate whose predicted activation matches the observed value within a
frozen tolerance. The next probe should be one on which the surviving candidates disagree. For binary
candidate predictions, variance is maximized near an even split. This finite-family disagreement score is not
a general Bayesian information-gain estimator, but its decision rule is transparent enough to audit.

Use the finite probe pool only. Do not repeat an already observed scene. Stable tie-breaking follows pool
order. A budget counts **actual target calls**, not reasoning tokens. Stop when one candidate remains, the
pool cannot distinguish the survivors, the budget is exhausted or observations contradict the family. The
result must retain its reason; “budget exhausted” cannot be rewritten as “verified.”

The deterministic controller is a reference policy, not an LLM. It implements the experimental loop that an LLM-based agent such as MAIA also needs: propose, test, update, and explain. In Part 5 a language model takes over the proposing, while the tool budget and the evaluation stay outside it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `consistent_hypotheses`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

History contains `{scene,activation}` records from unedited activation probes. Evaluate each candidate on all
recorded scenes and keep it only if every absolute error is within tolerance. Return candidates in their
original order. An empty history preserves all candidates; contradictory history can return an empty list. Do
not select only the best-fitting candidate before the observations actually distinguish it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def consistent_hypotheses(candidates, history, tolerance=1e-9):
    """Retain candidates consistent with every activation observation."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if tolerance<0:raise ValueError("Nonnegative tolerance required")
    if not history:return list(candidates)
    features=np.stack([image_features(render_scene(row["scene"])) for row in history])
    observed=np.array([row["activation"] for row in history])
    return [name for name in candidates if np.all(np.abs(hypothesis_predictions(name,features)-observed)<=tolerance)]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_consistent_hypotheses(consistent_hypotheses)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Consistency is the intersection of constraints from every observation, not a vote over examples.

</details>

<details>
<summary>Expected output</summary>

`All tests in test_consistent_hypotheses passed!`

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `probe_disagreement`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return one variance per scene, averaging over hypotheses rather than examples. An empty candidate set has no valid disagreement score and should
raise; one candidate gives all zeros. No target calls occur in this function. This separation lets you distinguish computational planning from
consuming the experimental budget.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def probe_disagreement(candidates, scenes):
    """Variance across candidate predictions for each proposed scene."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not candidates:raise ValueError("No candidate family remains")
    features=np.stack([image_features(render_scene(scene)) for scene in scenes])
    predictions=np.stack([hypothesis_predictions(name,features) for name in candidates])
    return predictions.var(axis=0)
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

Stack predictions into `(candidate,scene)` and reduce the candidate axis. The other reduction answers a different question.

</details>

<details>
<summary>Expected output</summary>

`All tests in test_probe_disagreement passed!`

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
> You should spend up to 10-15 minutes on this exercise.
> ```

Exclude exact scenes already present in history. Among the remaining scenes, choose the first maximum disagreement, but return None if all candidates
predict the same response everywhere. Do not choose a famous positive just because it agrees with the current leading hypothesis. Copy the chosen
scene so later records cannot alias the pool.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def choose_probe(candidates, scenes, history):
    """Choose an unobserved maximally disagreeing scene, or return None."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    unseen=[scene for scene in scenes if not any(scene==row["scene"] for row in history)]
    if not unseen:return None
    scores=probe_disagreement(candidates,unseen)
    if scores.max()<=0:return None
    return dict(unseen[int(scores.argmax())])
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

A pool with no separating probe cannot establish which survivor is correct. Preserve ambiguity instead of spending calls on redundant observations.

</details>

<details>
<summary>Expected output</summary>

`All tests in test_choose_probe passed!`

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** starting from the two red-circle observations, how many experiments will the controller need before it can name one explanation, and which candidate will each probe eliminate?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `run_agent`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Start from copied initial observations, filter candidates, then request one informative activation probe per
round. Return `history`, `rounds`, `remaining`, `explanation`, `reason` and `calls`. Reasons are identified,
contradicted, indistinguishable or budget_exhausted. The initial provided observations do not consume this
additional-call budget. Each round records candidates before/after and the actual scene/result. Empty
candidates mean no explanation, not permission to invent a new family from evaluation data. `policy(remaining, scenes, history)` picks the probe; it defaults to `choose_probe`, and the Bonus swaps it for a worse one.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def run_agent(target, candidates, scenes, initial_history, budget=2, policy=choose_probe):
    """Bounded hypothesis–probe–observation loop with a retained trace."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if type(budget) is not int or budget<0:raise ValueError("Nonnegative integer budget required")
    history=[dict(scene=dict(row["scene"]),activation=float(row["activation"])) for row in initial_history]
    remaining=consistent_hypotheses(candidates,history);rounds=[];calls=0
    while len(remaining)>1 and calls<budget:
        scene=policy(remaining,scenes,history)
        if scene is None:break
        before=list(remaining)
        observation=execute_tool(dict(tool="activation",scene=scene),target);calls+=1
        row=dict(scene=observation["action"]["scene"],activation=observation["activation"])
        history.append(row);remaining=consistent_hypotheses(remaining,history)
        rounds.append(dict(before=before,scene=dict(scene),activation=row["activation"],after=list(remaining)))
    reason="identified" if len(remaining)==1 else "contradicted" if not remaining else "budget_exhausted" if calls>=budget else "indistinguishable"
    return dict(history=history,rounds=rounds,remaining=remaining,explanation=remaining[0] if len(remaining)==1 else None,reason=reason,calls=calls)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_run_agent(run_agent)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Put the call counter beside the actual tool invocation. A hypothesis eliminated by evidence should not return in a later round.

</details>

<details>
<summary>Expected output</summary>

`All tests in test_run_agent passed!`

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Read the agent trace
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

agent=run_agent(target_unit,HYPOTHESES,SCENES,initial_history,budget=2)
display(pd.DataFrame(agent["rounds"]))
fig,axes=plt.subplots(1,max(1,len(agent["rounds"])),figsize=(8,3));axes=np.atleast_1d(axes)
for ax,row in zip(axes,agent["rounds"]):
    ax.imshow(render_scene(row["scene"]));ax.set_title(f"{row['scene']['color']} {row['scene']['shape']}\nresponse {row['activation']:g}");ax.axis("off")
fig.suptitle("Actual counterfactual probes, not more top activations");fig.tight_layout();plt.show()
print("result",agent["reason"],agent["explanation"],"additional calls",agent["calls"])
print("zero-budget control",run_agent(target_unit,HYPOTHESES,SCENES,initial_history,0)["reason"])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/study_7_6_03.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The initial plain-background red circle already rules out stripes. The next red-square and blue-circle probes eliminate red and circle respectively.
The conjunction remains after two calls. The zero-budget control retains ambiguity. Exact probe order is fixed by the public pool order and the stable
disagreement rule.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

A decisive probe separates surviving explanations. The trace exposes whether the controller tested a counterfactual, repeated confirmations or simply ran out of budget.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Evaluate explanations rather than eloquence
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Freeze an evaluation cohort whose observations are withheld from the controller. An adaptive experiment
consumes any examples it queries, so a scoring pool must not be reused for probe selection. The main
comparison starts a fresh controller with **one red-circle plain-background observation**, restricts the probe
pool to the four plain-background scenes, and evaluates only on the four striped-background scenes. Unlike the
earlier demonstration history, this new controller has never received a striped-scene response. You have seen these examples, but the controller has not.

The planner reads no evaluation labels, and the background is an irrelevant controlled change. This is a tiny
fixed synthetic generalization check. Keep the complete four-item
denominator even when a hypothesis fails. A natural-model experiment would need a broader independently
constructed cohort and a frozen simulator/rubric, rather than assuming the four known binary factors exhaust
the world.

The one-shot baseline chooses the first explanation consistent with the initial examples. A fixed random
candidate uses a declared seed and no observation. Both must be scored on exactly the same four items as the
iterative controller. A failed or ambiguous agent must count as an abstention; it cannot be silently removed
from an average. Here we have one deterministic run, so there is no sampling interval.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `one_shot_explanation`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Use the same initial observations and candidate ordering as the iterative controller. Return the first survivor or None if all candidates contradict
the evidence. This is a controlled one-shot baseline, not a claim about what a real LLM would say. Calling a second experiment inside this function
would contaminate the budget comparison.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def one_shot_explanation(candidates, history):
    """Choose the first consistent candidate without additional target calls."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    remaining=consistent_hypotheses(candidates,history)
    return remaining[0] if remaining else None
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_one_shot_explanation(one_shot_explanation)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A consistent candidate is not necessarily uniquely identified. Keep the arbitrary frozen ordering visible.

</details>

<details>
<summary>Expected output</summary>

`All tests in test_one_shot_explanation passed!`

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `intervention_effect`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return baseline minus edited activation. With `amount=None`, ablate the selected sensor; otherwise steer it by the provided bounded amount. Use the
same scene in both calls and the validated tool interface. The signed effect distinguishes reducing a relevant feature from increasing it; taking an
absolute value would hide that difference.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def intervention_effect(scene, feature, target, amount=None):
    """Compare one feature edit against its own unedited activation."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    base=execute_tool(dict(tool="activation",scene=scene),target)["activation"]
    action=dict(tool="ablate",scene=scene,feature=feature) if amount is None else dict(tool="steer",scene=scene,feature=feature,amount=amount)
    return base-execute_tool(action,target)["activation"]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_intervention_effect(intervention_effect)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Match the baseline to the edited scene. Do not compare edited red circles with unedited blue squares.

</details>

<details>
<summary>Expected output</summary>

`All tests in test_intervention_effect passed!`

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the controller, the one-shot label and the random label will each be scored on four striped scenes. Which of the three will do worst?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `score_explanations`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`explanations` maps method names to candidate names or None. Return a dictionary with shared `scenes`, `observed`, and `methods`, each method
retaining its predicted list and MSE; abstentions retain `None` values and `abstained=True`. Do not invent predictions or drop an ambiguous method.
Evaluation calls are outside the identification budget and must not be fed back to the controller.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def score_explanations(explanations, scenes, target):
    """Retain per-item errors and explicit abstentions for a frozen cohort."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    features=np.stack([image_features(render_scene(scene)) for scene in scenes])
    observed=np.array([float(target(f)) for f in features])
    methods={}
    for name,explanation in explanations.items():
        if explanation is None:methods[name]=dict(predicted=None,mse=None,abstained=True)
        else:
            predicted=hypothesis_predictions(explanation,features)
            methods[name]=dict(predicted=predicted.tolist(),mse=simulation_error(predicted,observed),abstained=False)
    return dict(scenes=[dict(scene) for scene in scenes],observed=observed.tolist(),methods=methods)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_score_explanations(score_explanations)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Store every prediction beside its observation so aggregate errors remain auditable. A missing explanation is a missing result, not a perfect score.

</details>

<details>
<summary>Expected output</summary>

`All tests in test_score_explanations passed!`

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Signature result — explanations on unqueried backgrounds
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

probe_pool=[scene for scene in SCENES if scene["background"]=="plain"]
evaluation=[scene for scene in SCENES if scene["background"]=="striped"]
training_history=[dict(scene=SCENES[0],activation=1.)]
final_agent=run_agent(target_unit,HYPOTHESES,probe_pool,training_history,2)
one_shot=one_shot_explanation(HYPOTHESES,training_history)
random_name=HYPOTHESES[int(np.random.default_rng(0).integers(len(HYPOTHESES)))]
explanations={"two-probe controller":final_agent["explanation"],"one-shot":one_shot,"fixed random explanation":random_name}
report=score_explanations(explanations,evaluation,target_unit)
display(pd.DataFrame({"scene":[str(s) for s in evaluation],"observed":report["observed"],**{name:item["predicted"] for name,item in report["methods"].items()}}))
fig,axes=plt.subplots(1,2,figsize=(11,4));names=list(explanations)
axes[0].bar(names,[report["methods"][n]["mse"] for n in names]);axes[0].set(ylabel="mean squared error / 4 striped scenes",ylim=(0,1.05),title="Simulation checks the explanation");axes[0].tick_params(axis="x",rotation=20)
scene=dict(color="red",shape="circle",background="striped")
axes[1].bar(
    ["red edit", "shape edit", "stripe control"],
    [intervention_effect(scene, j, target_unit) for j in range(3)],
)
axes[1].set(ylabel="baseline − ablated activation", title="The causal check needs two object properties")
axes[1].tick_params(axis="x", rotation=20)
fig.tight_layout()
plt.show()
print("frozen explanations",explanations)
print("controller calls",final_agent["calls"],"reason",final_agent["reason"])
print("simulation errors",{n:d["mse"] for n,d in report["methods"].items()})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/study_7_6_04.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The identification pool has plain backgrounds and evaluation has striped backgrounds; no evaluation response
enters the controller. The iterative policy identifies conjunction with MSE 0, the first-consistent one-shot
label is red with MSE 0.25, and the fixed seed selects stripes with MSE 0.75. The paired causal check removes
red or circle while the irrelevant stripe edit leaves the unit unchanged. The four-item score is a
property of this planted target and candidate family, not an estimate of how well automated interpretability works.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Interpreting the result

The agent gains information because it asks a discriminating question, not because it produces more text. The zero-budget and one-shot conditions
isolate that advantage. The synthetic feature intervention also checks whether the explanation names the properties needed by this unit. Neither a
clean trace nor a perfect four-item score shows that an explanation of a real model is right.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

**Make a prediction first:** will the loop notice that none of its candidates is globally correct?

Change only the target from a conjunction to red OR circle. Predict whether the frozen-family loop will notice
that none of its candidates is globally correct. It can identify a wrong survivor before querying a decisive
counterexample: candidate-family uniqueness is weaker than mechanism identification. Freeze a blue-circle
audit before running it, then compare the selected explanation with that audit response. Do not add the OR
explanation after seeing evaluation errors and report the repaired score as held out. Separately change the
budget to one and inspect whether ambiguity is retained.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def changed_target(features):
    return float(max(features[0],features[1]))
play_history=[dict(scene=SCENES[0],activation=float(changed_target(image_features(render_scene(SCENES[0])))))]
play=run_agent(changed_target,HYPOTHESES,probe_pool,play_history,budget=3)
display(pd.DataFrame(play["rounds"]))
print("changed target",play["reason"],play["remaining"])
audit_scene=dict(color="blue",shape="circle",background="plain")
audit_features=image_features(render_scene(audit_scene))[None,:]
print("predeclared blue-circle audit",float(changed_target(audit_features[0])))
print("selected explanation predicts",None if play["explanation"] is None else float(hypothesis_predictions(play["explanation"],audit_features)[0]))
print("one-call baseline",run_agent(target_unit,HYPOTHESES,probe_pool,training_history,1)["reason"])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output and anomaly</summary>

The changed-target loop stops after one probe with `identified red`. The predeclared blue-circle audit activates at 1 while red predicts 0. It has
ruled out its competing candidates, not established a complete explanation family. Preserve this failure; a real agent needs separate disconfirming
evaluation rather than its own stopping declaration as acceptance.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ A language-model agent
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The controller in Part 3 never had to *think of* anything: we handed it four candidate explanations and it only chose which to test. A language-model
agent has to do both. It reads what is known, proposes hypotheses, and writes one tool call. Everything else stays as it was: the same validator
rejects bad calls before anything runs, the same tools run them, and the same budget counts how many experiments it may spend.

We use [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) as the agent (the same model [7.2] uses to explain features). It is a small model, so we
expect it to make mistakes, and the loop is built so those mistakes are visible: a reply that isn't a valid action is rejected, stays in the trace and
still uses up a call.

The model is wrapped in a function `propose(messages) -> reply`, and everything you write below takes `propose` as an argument. That means you can test the loop with a scripted fake before any model is loaded.

We run the agent on two kinds of target:

- **The planted unit**, with the image tools from Part 2. The agent can probe plain-background scenes only, so the striped scenes stay held out for scoring, as in Part 4.
- **Six real features** of GPT-2 Small: random latents of the `gpt2-small-res-jb` sparse autoencoder at layer 8, the same SAE as in [7.2]. The tool is
  `{"tool": "activation", "text": ...}`: the agent writes a sentence and is told the latent's strongest activation on it (0 to 10) and the token where
  it occurs. Experiments are scored by how well the final explanation predicts the latent on text the agent has never seen.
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


def format_record(row):
    """One line of the trace, as the agent reads it."""
    if "error" in row:
        return f"rejected ({row['error']})"
    seen = f" on token {row['token']!r}" if row.get("token") else ""
    return f"{json.dumps(row['action'])} -> activation {row['activation']:g}{seen}"


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `last_json_line`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

A model's reply is free text. We ask it to end with one JSON object on its own line, so the action is the **last** line of the reply that starts with
`{`. Return that line as a string, without surrounding spaces, and raise `ValueError` if there is none. Don't try to rescue an action from the middle
of a sentence: a reply that doesn't follow the format is a failed proposal, not a hint about what the model meant.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def last_json_line(reply):
    """The last line of `reply` that starts with `{`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    lines = [line.strip() for line in reply.strip().splitlines() if line.strip().startswith("{")]
    if not lines:
        raise ValueError("No JSON action in the reply")
    return lines[-1]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_last_json_line(last_json_line)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Split the reply into lines, strip each one, keep the ones that start with `{`, and take the last. If the model changes its mind and writes a second action, the later one is its answer.

</details>

<details>
<summary>Expected output</summary>

`All tests in test_last_json_line passed!`

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `build_agent_messages`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

The prompt is the agent's only memory. Return a two-message chat: a `system` message with `AGENT_SYSTEM`, and a `user` message that contains, in this
order, the `brief` (what the unit is and what the tool does), the experiments so far, and `NEXT_REQUEST`, which asks for the next experiment in the
reply format the parser expects. Print every row of `history` on its own numbered line with `format_record`, **including rejected proposals**: an
agent that can't see its own failed calls will repeat them. With no history, say `No experiments yet.`
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def build_agent_messages(brief, history):
    """The chat the agent sees before proposing its next experiment."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if history:
        log = "\n".join(f"{i + 1}. {format_record(row)}" for i, row in enumerate(history))
    else:
        log = "No experiments yet."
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
<details>
<summary>Hint</summary>

Build the log as a list of numbered strings with `format_record(row)` and join them with newlines. The history rows are the same dictionaries `run_llm_agent` will append below.

</details>

<details>
<summary>Expected output</summary>

`All tests in test_build_agent_messages passed!`

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `run_llm_agent`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Now the loop. It takes three functions, which is what lets the same code drive the image world, the text world and a test fake:

- `propose(messages) -> reply`: the model;
- `parse(reply) -> action`: validates the reply, raising `ValueError` if it is not an allowed action (for the image world: `last_json_line` then `parse_backend_action`);
- `execute(action) -> observation`: runs a validated action with the tools, returning a dictionary with `action` and `activation` (and maybe `token`), and raising `ValueError` if the tool refuses.

For each of `budget` rounds: build the messages from the history, call `propose`, parse and execute. A reply that fails either step is **not** retried
for free: append `dict(reply=reply, error=str(exc))` to the history and move on, so it uses up a round. A successful round appends `dict(reply=reply,
**observation)`. Return `dict(history=..., calls=..., rejected=...)`, where `calls` counts all rounds and `rejected` the failed ones.

The budget counts calls to the model, not tokens and not only valid experiments, for the same reason as in Part 3: the cost of an agent that keeps proposing broken actions should show up.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def run_llm_agent(propose, parse, execute, brief, budget):
    """A budgeted loop: propose, validate, execute, and keep every outcome in the trace."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    history = []
    for _ in range(budget):
        reply = propose(build_agent_messages(brief, history))
        try:
            action = parse(reply)
            observation = execute(action)
        except ValueError as exc:
            history.append(dict(reply=reply, error=str(exc)))
            continue
        history.append(dict(reply=reply, **observation))
    return dict(history=history, calls=len(history), rejected=sum("error" in row for row in history))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_run_llm_agent(run_llm_agent)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Put `parse` and `execute` inside the same `try`: a `ValueError` from either becomes a rejected row. Because the loop runs `budget` times and always appends exactly one row, `calls` is `len(history)`.

</details>

<details>
<summary>Expected output</summary>

`All tests in test_run_llm_agent passed!` The test uses a scripted fake `propose` that returns a valid action, prose, an action with an extra key, an action the tool refuses, and two more valid ones.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `heldout_simulation_score`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

For the text features we score an explanation the way [7.2] does. A *simulator* reads the explanation and each token of an excerpt and predicts the
feature's activation; the score is the correlation between the simulated and the true activations. `windows` is a list of `(tokens, true_activations)`
pairs from text the agent never saw, `simulate(explanation, list_of_token_lists)` returns one tensor of predicted activations per window, and
`correlation(pred, true)` is the correlation function from [7.2].

Call `simulate` once with all windows, join the predictions and the true activations into two long vectors, and correlate them. (Averaging one correlation per window is a different number: a window where the feature doesn't fire has nothing to correlate with.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def heldout_simulation_score(explanation, windows, simulate, correlation):
    """Correlation of the simulator's predictions with the true activations, over all held-out tokens at once."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    predicted = simulate(explanation, [toks for toks, _ in windows])
    return correlation(t.cat(predicted), t.cat([acts for _, acts in windows]))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_heldout_simulation_score(heldout_simulation_score)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.cat` joins a list of 1D tensors. Make one call to `simulate`, not one per window.

</details>

<details>
<summary>Expected output</summary>

`All tests in test_heldout_simulation_score passed!`

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Load the models

Everything below needs a GPU. We load Qwen3-1.7B (about 3.5 GB in bfloat16), GPT-2 Small and the layer-8 SAE. Every download is pinned to a revision (see `utils.py`). The text is `NeelNanda/pile-10k`: 1,000 documents for the excerpts the agent is shown and 1,000 different documents for scoring.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

device = t.device("cuda" if t.cuda.is_available() else "cpu")
qwen_tokenizer, qwen = utils.load_qwen(device)
propose = utils.make_propose(qwen_tokenizer, qwen)
simulate = utils.make_simulate(qwen_tokenizer, qwen)

gpt2 = utils.load_gpt2(device)
sae8 = utils.load_sae(8, device)
pile = utils.load_pile_tokens(gpt2, 2000)
features8 = utils.TextFeatures(gpt2, sae8, pile[:1000], pile[1000:], n=6, seed=0)
print("six layer-8 latents:", features8.latents)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The planted unit, with a language model as the agent

First the image world. The brief tells the agent what the unit sees and what is known, and which four explanations are on the table; the tool call is
the JSON action from Part 2, restricted to plain backgrounds. After each experiment we also ask the agent which explanation it now believes, with the
answer restricted to the four candidates (anything else is an abstention).

**Make a prediction first:** how many experiments will the language model need before its answer is `red-and-circle` and stays that way? The controller needed two.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

BRIEF_PLANTED = (
    "A hidden unit responds to tiny 7x7 images. Each image has an object with a color (red or blue), a shape (circle or "
    "square) and a background (plain or striped). We have already seen: red circle on a plain background -> activation 1.\n"
    "Candidate explanations: red, circle, red-and-circle, stripes.\n"
    'Tool: {"tool": "activation", "scene": {"color": "red" or "blue", "shape": "circle" or "square", "background": "plain"}} '
    "returns the unit's activation (0 or 1). Only plain backgrounds are available."
)


def parse_planted(reply):
    return parse_backend_action(last_json_line(reply))


def execute_planted(action):
    if action["tool"] != "activation" or action["scene"]["background"] != "plain":
        raise ValueError("only plain-background activation probes are available")
    return execute_tool(action, target_unit)


def candidate_answer(history):
    """Ask the agent for its current explanation; anything other than exactly one candidate is an abstention."""
    messages = build_agent_messages(BRIEF_PLANTED, history)
    messages[-1]["content"] = messages[-1]["content"].replace(
        NEXT_REQUEST, "Which candidate explanation is correct? Answer with one of: " + ", ".join(HYPOTHESES) + "."
    )
    reply = verbalizers_utils.generate_chat(qwen_tokenizer, qwen, [messages], max_new_tokens=12, batch_size=1)[0].lower()
    if "red-and-circle" in reply:
        return "red-and-circle"
    named = [name for name in ["red", "circle", "stripes"] if name in reply]
    return named[0] if len(named) == 1 else None


llm_planted = run_llm_agent(propose, parse_planted, execute_planted, BRIEF_PLANTED, 4)
llm_answers = [candidate_answer(llm_planted["history"][:k]) for k in range(5)]
for k, row in enumerate(llm_planted["history"], 1):
    print(f"experiment {k}: {format_record(row)}   -> answer {llm_answers[k]}")
print("answer with no experiments:", llm_answers[0], "| rejected proposals:", llm_planted["rejected"])
n_stable = next((k for k in range(5) if all(a == "red-and-circle" for a in llm_answers[k:])), None)
print("experiments until the answer is red-and-circle and stays:", n_stable)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Read the trace. Qwen's first call repeated the observation we already had (the red circle on a plain background). Its second was the red square, which
rules out `red`. Its last two calls asked for striped backgrounds, which the tool refuses because those scenes are held out: the proposals were valid
JSON, so the validator passed them, and `execute_planted` rejected them. They stay in the trace and still used up calls.

After its two valid experiments the agent answered `red-and-circle`. That answer was a guess between two survivors: `circle` and `red-and-circle`
differ only on a blue circle, which it never asked for. After the fourth call it abstained (its reply did not name exactly one candidate), so the
number of experiments until its answer is `red-and-circle` and stays that way is undefined for this run. The controller of Part 3 needed two probes,
both informative; the language model used four calls, two of them informative.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Six real features

Now the text world. For each of six random layer-8 latents the agent sees the five excerpts where the latent fires most strongly (from the explanation
split) and may spend up to 8 calls on sentences of its own. After each call we let the explainer of [7.2] rewrite its one-line explanation, this time
with the experiments in the prompt, and score every version on the held-out windows: the 5 strongest and 5 random excerpts of the score split.

The controls are the ones from [7.2], on the same windows:

- **One-shot:** [7.2]'s explanation written from the top examples alone, with no experiments;
- **Another latent's explanation:** the one-shot explanation of the next latent in the list.

**Make a prediction first:** will more experiments keep improving the held-out score, or will the agent stop learning after its first guess?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

BUDGET = 8


def run_features(features, budget):
    return [
        run_llm_agent(propose, utils.parse_text_action, features.world(j).execute, features.brief(j), budget)
        for j in range(len(features))
    ]


def score_curve(features, runs):
    """Held-out score of the explanation written after k experiments, for every latent and k = 0 .. budget."""
    expl = utils.write_explanations(features, qwen_tokenizer, qwen, {j: run["history"] for j, run in enumerate(runs)})
    budget = max(len(run["history"]) for run in runs)
    scores = np.array(
        [[heldout_simulation_score(expl[(j, k)], features.heldout_windows(j), simulate, verbalizers.correlation_score) for k in range(budget + 1)] for j in range(len(features))]
    )
    return scores, expl


runs8 = run_features(features8, BUDGET)
curve8, expl8 = score_curve(features8, runs8)
one_shot = verbalizers.explain_units(gpt2, features8.explain_tokens, features8.explain_acts, qwen_tokenizer, qwen)
one_shot_scores = np.array([heldout_simulation_score(one_shot[j], features8.heldout_windows(j), simulate, verbalizers.correlation_score) for j in range(len(features8))])
other_scores = np.array([heldout_simulation_score(one_shot[(j + 1) % len(features8)], features8.heldout_windows(j), simulate, verbalizers.correlation_score) for j in range(len(features8))])
print("rejected proposals per latent:", [run["rejected"] for run in runs8])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here is what the agent did on the first latent, and the explanation it wrote after its last experiment next to the one-shot explanation.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print("excerpts:", *features8.examples[0][:3], sep="\n  ")
for k, row in enumerate(runs8[0]["history"], 1):
    print(f"experiment {k}: {format_record(row)}")
print("one-shot explanation: ", one_shot[0])
print(f"explanation after {BUDGET}:", expl8[(0, BUDGET)])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Signature result — held-out score against number of experiments
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

xs = np.arange(BUDGET + 1)
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.fill_between(xs, curve8.min(0), curve8.max(0), color="#2a6f97", alpha=0.18, label="range over the 6 latents")
ax.plot(xs, curve8.mean(0), "o-", color="#2a6f97", label="language-model agent (mean)")
ax.axhline(one_shot_scores.mean(), color="#d18f00", ls="--", label="one-shot from top examples")
ax.axhline(other_scores.mean(), color="#888", ls=":", label="another latent's explanation")
ax.set(xlabel="experiments the agent was allowed", ylabel="held-out simulation score (correlation)", title="Does experimenting improve the explanation? (6 GPT-2 latents, layer 8)")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
print("mean score by number of experiments:", dict(zip(xs.tolist(), curve8.mean(0).round(3).tolist())))
print(f"one-shot {one_shot_scores.mean():.3f}   another latent's explanation {other_scores.mean():.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/agent_curve.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this plot?</summary>

The blue line is the mean held-out score over the 6 latents after k experiments (k = 0 is the explainer reading the top examples only), the band is the range over the latents, the dashed line is [7.2]'s one-shot explanation and the dotted line is another latent's explanation.

Both controls are close to zero (0.029 and 0.014), so the scoring does separate a latent's own explanation from a mismatched one. The agent's curve
starts at 0.013 with no experiments, jumps to about 0.1 from two experiments on (0.117, 0.086, 0.145, 0.087, 0.143, 0.097) and ends at 0.067 with
eight. It does not climb steadily, and with six latents the wiggle is not something to interpret: one latent scores much higher than the others, and
differences of a few hundredths are within what one draw of latents can produce.

The trace of the first latent shows why more experiments don't help this agent. It proposed the same sentence eight times and got activation 0 each
time, so every later prompt contained the same information as the first. The agent is not choosing experiments to tell hypotheses apart; the part of
Parts 1 to 4 that did that is the controller.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Give the agent a feature of your choice and watch its trace. Change `LATENT` below to any latent of the layer-8 SAE (try one from
[Neuronpedia](https://www.neuronpedia.org/gpt2-small/8-res-jb)). Does it test a sentence that your latent should *not* fire on? Compare the
explanation after 8 experiments with the one-shot explanation and with the Neuronpedia one.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

LATENT = features8.latents[0]  # replace with your own latent
try_acts = utils.sae_acts(gpt2, sae8, pile[:1000], [LATENT])[..., 0]
try_world = utils.TextWorld(gpt2, sae8, LATENT, try_acts.max().item())
top = verbalizers.top_activating_examples(try_acts, 5)
try_brief = utils.text_brief(
    [verbalizers.format_example(*verbalizers.get_window(gpt2, pile[:1000], try_acts, s, p), 0.25 * try_acts.max().item()) for s, p in top]
)
try_run = run_llm_agent(propose, utils.parse_text_action, try_world.execute, try_brief, 6)
for k, row in enumerate(try_run["history"], 1):
    print(f"experiment {k}: {format_record(row)}")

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
About 20 minutes. Five questions about runs you haven't seen. For each one, the code that would run it differs from a call you made in this lesson by a few lines; don't run it until you've answered.

1. Answer every question in `my_answers` below, with one sentence of reasoning in `my_reasons`.
2. Run the cell to score yourself with `quiz.score(my_answers)`.
3. Open each **Reveal** for the real numbers and what a good mental model would have said.

Interval questions give full points for the right interval and nothing for any other. The word question gives full points or none.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q1 (Easy, five intervals): one experiment

**From the lesson.** In Part 4 the controller started from one red circle on a plain background and spent two experiments to identify `red-and-circle` among four candidates.

**This question changes.** The budget is one experiment.

```diff
- final_agent = run_agent(target_unit, HYPOTHESES, probe_pool, training_history, 2)
+ final_agent = run_agent(target_unit, HYPOTHESES, probe_pool, training_history, 1)
```

**Question.** How many of the four candidates are still consistent with the evidence?

| a | b | c | d | e |
|---|---|---|---|---|
| 0 | 1 | 2 | 3 | 4 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q2 (Medium, five intervals): a fifth candidate

**From the lesson.** The family was `red`, `circle`, `red-and-circle` and `stripes`.

**This question changes.** You add `circle-and-plain`: the unit fires on a circle on a plain background, whatever its color (its prediction is `features[:, 1] * (1 - features[:, 2])`). The target, the starting observation and the budget are as in Part 4 (budget 4).

```diff
- HYPOTHESES = ["red", "circle", "red-and-circle", "stripes"]
+ HYPOTHESES = ["red", "circle", "red-and-circle", "stripes", "circle-and-plain"]
```

**Question.** How many experiments does the controller spend before it identifies one explanation?

| a | b | c | d | e |
|---|---|---|---|---|
| 0 or 1 | 2 | 3 | 4 | it doesn't identify one |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q3 (Medium, one word): an exclusive-or unit

**From the lesson.** In "Try it yourself" the target was red OR circle, and the loop stopped on a wrong survivor after one probe.

**This question changes.** The target fires when the object is red **or** a circle but not both (red XOR circle). The controller starts from the one red circle on a plain background, which now gives activation 0, and has a budget of 3.

```diff
- def changed_target(features):
-     return float(max(features[0], features[1]))
+ def changed_target(features):
+     return float(features[0] != features[1])
```

**Question.** After the loop, does the controller report one surviving candidate? Answer `yes` or `no`.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q4 (Hard, five intervals): only two experiments

**From the lesson.** With up to 8 experiments, the language-model agent's explanations scored 0.067 after 8 experiments on average on the 6 layer-8 latents (the curve in the signature figure).

**This question changes.** The agent may only spend 2 experiments.

```diff
- runs8 = run_features(features8, 8)
+ runs2 = run_features(features8, 2)
```

**Question.** What is the mean held-out score of the explanation written after those 2 experiments?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.03 | 0.03 to 0.08 | 0.08 to 0.14 | 0.14 to 0.22 | 0.22 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q5 (Hard, five intervals): an early-layer feature

**From the lesson.** The agent ran on six random latents of the layer-8 SAE.

**This question changes.** The six latents come from the layer-2 SAE of the same family (`blocks.2.hook_resid_pre`). The budget is 8 experiments, as before.

```diff
- sae8 = utils.load_sae(8, device)
+ sae2 = utils.load_sae(2, device)
```

**Question.** What is the mean held-out score of the agent's explanation after 8 experiments?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.03 | 0.03 to 0.08 | 0.08 to 0.14 | 0.14 to 0.22 | 0.22 or more |

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {  # Q1, Q2, Q4, Q5: "a" to "e"; Q3: "yes" or "no"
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

quiz = Quiz(
    {
        "Q1": Interval("c", points=1),
        "Q2": Interval("b", points=2),
        "Q3": Word("yes", points=2, choices=("yes", "no")),
        "Q4": Interval("c", points=3),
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

**c, 2** (1 point). After one experiment two candidates remain: `circle` and `red-and-circle`.

From the single red-circle observation, `red`, `circle` and `red-and-circle` all fit and `stripes` is already out. The first probe is the red square,
on which `red` predicts 1 and the other two predict 0; the unit gives 0, so `red` is eliminated. `circle` and `red-and-circle` differ only on a blue
circle, which takes the second experiment. If you chose d, you counted the candidates that survive the starting observation and forgot that the one
probe removes a candidate.
</details>

<details>
<summary>Reveal Q2</summary>

**b, 2 experiments** (2 points). The controller identifies `red-and-circle` after 2 experiments, the same as with four candidates.

The new candidate `circle-and-plain` agrees with `circle` on every plain-background scene, so the blue circle that eliminates `circle` eliminates it
too, and the red square still removes `red`. A candidate that makes the same predictions as an existing one on the probe pool costs nothing. If you
chose c or d, you expected each new candidate to need its own experiment.
</details>

<details>
<summary>Reveal Q3</summary>

**yes** (2 points). The controller reports one survivor, `stripes`, and stops as *identified*.

The starting observation (a red circle on a plain background) gives 0 for an exclusive-or. The only candidate that predicts 0 for a red circle on a
plain background is `stripes`, so one candidate is left after the starting observation and the loop stops without running a probe. The family has no
candidate for the real rule, and a unique survivor is not the same as the mechanism: this is the lesson of "Try it yourself" again. If you answered
no, you expected the loop to notice that nothing fits; it stops as soon as one candidate fits, and none is checked against the real rule.
</details>

<details>
<summary>Reveal Q4</summary>

**c, 0.08 to 0.14** (3 points). With 2 experiments the mean held-out score is 0.115 (0.03, 0.02, 0.02, 0.13, 0.50 and -0.01 for the six latents).

The curve in the signature figure is flat to within its spread from two experiments on, and one latent (0.50) accounts for most of the mean. Two
experiments are as good as eight for this agent. If you chose d or e, you expected scores to grow with the budget; if you chose a or b, you expected
two experiments to leave the explanation no better than the one-shot one. The one-shot mean is 0.029, so the answer does not sit far above it, and the
interval edges were chosen from this one draw of six latents.
</details>

<details>
<summary>Reveal Q5</summary>

**d, 0.14 to 0.22** (3 points). On six layer-2 latents the mean held-out score after 8 experiments is 0.166 (0.24, 0.05, 0.09, 0.44, 0.02 and 0.15), against 0.067 on the layer-8 latents.

The simulator does better on these latents. We did not test why; a plausible reason is that early-layer latents depend more on the identity of nearby
tokens, which an explanation can state in a few words. The spread is wide, so treat the layer-8 versus layer-2 gap as a result for these twelve
latents, not as a law.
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

EDGES_Q4 = [0.03, 0.08, 0.14, 0.22]
EDGES_Q5 = [0.03, 0.08, 0.14, 0.22]


def interval(value: float, edges: list[float]) -> str:
    """The interval (a to e) that `value` falls in, given four increasing edges: a is below the first edge."""
    return "abcde"[sum(value >= edge for edge in edges)]


# Q1: one experiment
q1_run = run_agent(target_unit, HYPOTHESES, probe_pool, training_history, 1)
q1 = len(q1_run["remaining"])

# Q2: a fifth candidate (the quiz adds one name to hypothesis_predictions; we undo it afterwards)
_original_predictions = hypothesis_predictions


def hypothesis_predictions(name, features):
    if name == "circle-and-plain":
        return features[:, 1] * (1 - features[:, 2])
    return _original_predictions(name, features)


q2_run = run_agent(target_unit, HYPOTHESES + ["circle-and-plain"], probe_pool, training_history, 4)
hypothesis_predictions = _original_predictions
q2 = q2_run["calls"] if q2_run["reason"] == "identified" else None

# Q3: red XOR circle
xor_target = lambda features: float(features[0] != features[1])
xor_history = [dict(scene=SCENES[0], activation=xor_target(image_features(render_scene(SCENES[0]))))]
q3_run = run_agent(xor_target, HYPOTHESES, probe_pool, xor_history, 3)
q3 = "yes" if len(q3_run["remaining"]) == 1 else "no"

# Q4: two experiments on the six layer-8 latents
runs2 = run_features(features8, 2)
curve2, _ = score_curve(features8, runs2)
q4 = float(curve2[:, 2].mean())

# Q5: eight experiments on six layer-2 latents
sae2 = utils.load_sae(2, device)
features2 = utils.TextFeatures(gpt2, sae2, pile[:1000], pile[1000:], n=6, seed=0)
runs_l2 = run_features(features2, BUDGET)
curve_l2, _ = score_curve(features2, runs_l2)
q5 = float(curve_l2[:, BUDGET].mean())

print(f"Q1: {q1} candidates survive one experiment")
print(f"Q2: reason {q2_run['reason']} after {q2_run['calls']} experiments, remaining {q2_run['remaining']}")
print(f"Q3: remaining {q3_run['remaining']} ({q3_run['reason']}) -> {q3}")
print(f"Q4: mean held-out score after 2 experiments {q4:.3f} (per latent {curve2[:, 2].round(2).tolist()})")
print(f"Q5: mean held-out score on layer-2 latents {q5:.3f} (per latent {curve_l2[:, BUDGET].round(2).tolist()}; layer 8: {curve8[:, BUDGET].mean():.3f})")
assert "abcde"[min(q1, 4)] == quiz.questions["Q1"].key
assert "abcde"[{0: 0, 1: 0, 2: 1, 3: 2, 4: 3}.get(q2, 4)] == quiz.questions["Q2"].key
assert q3 == quiz.questions["Q3"].key
assert interval(q4, EDGES_Q4) == quiz.questions["Q4"].key
assert interval(q5, EDGES_Q5) == quiz.questions["Q5"].key
print("The written key matches these runs.")
if t.cuda.is_available():
    print(f"Peak GPU memory in this notebook: {t.cuda.max_memory_allocated() / 2**30:.1f} GB")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
axes[0].bar(["Q1: survivors\nafter 1 experiment", "Q2: experiments\n(5 candidates)"], [q1, q2_run["calls"]], color="#2a6f97")
axes[0].set(title="Planted unit, controller")
axes[1].bar(["Q4: 2 experiments\n(layer 8)", "8 experiments\n(layer 8)", "Q5: 8 experiments\n(layer 2)"], [q4, float(curve8[:, BUDGET].mean()), q5], color="#d18f00")
axes[1].axhline(one_shot_scores.mean(), color="#888", ls="--", label="one-shot, layer 8")
axes[1].set(title="Mean held-out score", ylim=(0, 1))
axes[1].legend(fontsize=8)
axes[2].plot(xs, curve8.mean(0), "o-", label="layer 8")
axes[2].plot(xs, curve_l2.mean(0), "s-", label="layer 2")
axes[2].set(title="Score against experiments", xlabel="experiments", ylim=(0, 1))
axes[2].legend(fontsize=8)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="900">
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
## Confirmation-bias challenge

An agent that only runs experiments its own hypothesis expects to succeed never asks the question that could prove it wrong. Here is the policy that does exactly that.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `confirming_probe`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Write a `policy` for `run_agent` that returns the first unseen scene on which **every** surviving candidate predicts a positive response
(`hypothesis_predictions(name, features) > 0`), and `None` if there is none. Copy the scene before returning it. Then run `run_agent` with this policy
on the Part 4 setup and measure what it costs on the striped scenes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def confirming_probe(candidates, scenes, history):
    """The first unseen scene that every surviving candidate expects to fire on, or None."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    for scene in scenes:
        if any(scene == row["scene"] for row in history):
            continue
        features = image_features(render_scene(scene))[None, :]
        if all(hypothesis_predictions(name, features)[0] > 0 for name in candidates):
            return dict(scene)
    return None
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_confirming_probe(confirming_probe)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Compute the features of each unseen scene once and ask every candidate for its prediction. Candidates that are still alive disagree about red squares and blue circles, so those scenes are never "predicted positive by all": the policy can only repeat what it already knows.

</details>

<details>
<summary>Expected output</summary>

`All tests in test_confirming_probe passed!`

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

confirm = run_agent(target_unit, HYPOTHESES, probe_pool, training_history, 2, policy=confirming_probe)
confirm_label = confirm["explanation"] or one_shot_explanation(HYPOTHESES, training_history)
confirm_report = score_explanations({"confirming policy": confirm_label, "disagreement controller": final_agent["explanation"]}, evaluation, target_unit)
print("confirming policy:", confirm["calls"], "experiments, reason", confirm["reason"], ", survivors", confirm["remaining"])
print("it falls back to", confirm_label, "| held-out error", {n: d["mse"] for n, d in confirm_report["methods"].items()})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The confirming policy spends no experiments, because no unseen scene is predicted positive by all three survivors. It ends with the same ambiguity it
started with, and the best it can do is the first-consistent label. The cost is the whole gap between the one-shot error and the controller's. Count
*unique discriminating observations*, not calls: a policy can use its whole budget and learn nothing.

Now a harder version, for you to think about: propose a background shift outside the three-property renderer (a different stripe pattern, say), and say what you would need to measure on a real network before trusting an explanation on it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this lesson doesn't show

| Topic | What you did here | What it doesn't show |
| --- | --- | --- |
| The agent | Qwen3-1.7B writing JSON tool calls, with a validator, a budget and a held-out scorer | MAIA and OpenMAIA use much larger multimodal models, with image generation and editing tools. A small text model is not a reproduction of their results. |
| The real target | Six random latents of one GPT-2 SAE at layers 8 and 2, probed with sentences | Neurons of an image model, other SAEs, other layers or models; the image world is synthetic 7×7 scenes with four candidate explanations |
| The score | A language-model simulator's correlation with the true activations on 10 held-out windows per latent | Human judgement of the explanations, or the simulator's own errors: the simulator is a 1.7B model too |
| The numbers | One deterministic run of six latents per condition | Sampling intervals: with six latents, differences of a few hundredths are not distinguishable |

## Further reading

- [MAIA project and paper](https://multimodal-interpretability.csail.mit.edu/maia/): a multimodal automated interpreter that designs experiments with tools.
- [OpenMAIA paper](https://openreview.net/pdf?id=KitDRi76It): an open-model MAIA-style stack; its backbone sizes and tools differ from this lesson's.
- [MAIA official code](https://github.com/multimodal-interpretability/maia): inspect the actual experimental API, target model and evaluation rather than inferring them from an agent name.
'''
