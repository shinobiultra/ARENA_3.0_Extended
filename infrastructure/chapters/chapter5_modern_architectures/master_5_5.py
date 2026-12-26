# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "One bit that must never be lost", "icon": "1-circle-fill", "subtitle": "(22%)"},
    {"title": "Where is the bit?", "icon": "2-circle-fill", "subtitle": "(28%)"},
    {"title": "One sign, one token", "icon": "3-circle-fill", "subtitle": "(25%)"},
    {"title": "Does the task need a memory?", "icon": "4-circle-fill", "subtitle": "(12%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(8%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [5.5] State Tracking in SSMs and Transformers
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
Read these bits from left to right, and after each one say whether you've seen an odd or an even number of 1s so far:

`1 0 1 1 0 1 0 0 1 1 1 0 1 0 0 1`

You only have to remember one thing, odd or even. But you can't afford to lose it for a single step, because nothing later in the string will tell you what it was.

The tiny Mamba in this lesson has 512 numbers to remember with. At every token, each of them is multiplied by something and then something is added. In the Mamba you built in 5.3, these multipliers always lie between 0 and 1.
A one-line change lets them go down to −1. What could a model do with that? Here are two rival stories:

- **The switch.** Somewhere in the memory there's a number that changes its sign at every 1. Its sign *is* the answer. If you made one of its multipliers positive, at one token, every later answer would come out wrong.
- **The elbow room.** A wider range is just more room. The answer is spread over hundreds of numbers, and no single sign matters much.

You'll train both models, open one up, and change a single sign in a single number at a single token.

In this section you will:

- build a memory for odd and even by hand, from one number;
- train small Mambas with and without negative multipliers on strings of 16 bits, and watch where each of them stops being right on longer strings;
- search 512 numbers for one that remembers, and check whether the model relies on it;
- flip the sign of one number once, next to an equally hard push that leaves its sign alone;
- write the cheapest rule that could solve a popular state-tracking task without a memory, and compare it with two Mambas and a Transformer.

The models are toys with fewer than 10,000 parameters. That's the point: they are small enough to look at every number they remember.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [5.3] Mamba from Scratch and [1.1] Transformers from Scratch.

From [5.3](../part3_mamba_from_scratch/5.3_Mamba_from_Scratch_exercises.ipynb) you need the selective scan: each entry $h$ of the SSM state follows $h_t = a_t\,h_{t-1} + b_t$, where $a_t$ and $b_t$ are computed from the last few tokens.
We call the entries of the state the model's **numbers of memory**, $a_t$ the **multiplier** and $b_t$ the **added term**. Papers call $a_t$ the *state transition*; for a diagonal model like Mamba, the multipliers are also its *eigenvalues*.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ One bit that must never be lost

> ##### Learning Objectives
>
> - Build a one-number memory for parity, and work out which multipliers can't do it
> - Let a Mamba use negative multipliers
> - Measure accuracy at every position, and see what an average over positions hides

### 2️⃣ Where is the bit?

> ##### Learning Objectives
>
> - Recompute a Mamba's memory from its multipliers and added terms
> - Implement a detector for numbers that follow a known state, and find out what it takes for granted
> - Separate "the parity can be read from this number" from "the model reads it from this number"

### 3️⃣ One sign, one token

> ##### Learning Objectives
>
> - Derive an edit that pushes the memory exactly as hard as another one, in the opposite direction
> - Write an experiment on a single sign, with its controls, and draw the result
> - Repeat it on models trained from other seeds, including those that don't fit the story

### 4️⃣ Does the task need a memory?

> ##### Learning Objectives
>
> - Find out how much of a state can be read from the last few tokens
> - Compare two Mambas and a Transformer with a rule that remembers nothing
> - Test whether a model recovers when it gets the memory of another string

### 🎯 Held-out Quiz

> ##### Learning Objectives
>
> - Predict five experiments that you haven't seen
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Count in threes with a memory that rotates, and read what this lesson doesn't show.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

You train all models of this lesson yourself, 19 tiny ones in total. The first time, that takes about 3 minutes on a GPU, and 6 to 10 minutes on a CPU with four free cores. The notebook saves them in the folder `.arena_artifacts/state_tracking`, and from then on it only loads them. Delete that folder to train them again.
Everything else runs on the CPU and takes a few minutes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import sys
from bisect import bisect_right
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import torch as t
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from torch import Tensor, nn
from tqdm.auto import tqdm

chapter = "chapter5_modern_architectures"
# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter5_modern_architectures.exercises.part5_state_tracking import tests, utils
from chapter5_modern_architectures.exercises.part5_state_tracking.mamba_backbone import MambaTracker, TransformerTracker

MAIN = __name__ == "__main__"
t.set_num_threads(min(4, t.get_num_threads()))
device = t.device("cuda" if t.cuda.is_available() else "cpu")  # for training; everything else runs on the CPU

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ One bit that must never be lost
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Parity, by hand

**Parity** is the simplest state you can track: the state is 1 after an odd number of 1s and 0 after an even number. Every 1 flips it, every 0 leaves it alone.

Before any training, let's see what a single number of memory can do. It starts at $h_0=0$. At every token it's multiplied and something is added, and both may depend on the token $x_t$ that has just been read:

$$h_t = a(x_t)\,h_{t-1} + b(x_t)$$
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - build a parity machine

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Choose the four numbers $a(0)$, $b(0)$, $a(1)$ and $b(1)$ so that $h_t$ tells you the parity: some threshold must separate its values after an odd number of 1s from its values after an even number, however long the string is.
Keep both multipliers between −1 and 1, so that the memory can't explode.

Return two dictionaries, `multiplier` and `added`, each with the keys 0 and 1. Take a pencil: the exercise is to find the numbers, not to write the code.

<details>
<summary>Hint 1</summary>

What should a 0 do to the memory? That gives you $a(0)$ and $b(0)$.
</details>

<details>
<summary>Hint 2</summary>

Suppose the memory only ever takes two values, one for even and one for odd. It starts at 0, so 0 has to be the value for even. Pick any other value for odd, and write down what a 1 must do to each of the two.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def parity_machine() -> tuple[dict[int, float], dict[int, float]]:
    """The multiplier and the added term for token 0 and token 1, so that one number of memory tracks parity."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    multiplier = {0: 1.0, 1: -1.0}
    added = {0: 0.0, 1: 1.0}
    return multiplier, added
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_parity_machine(parity_machine)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

multiplier, added = parity_machine()
h, line = 0.0, []
for bit in (example := [1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1]):
    h = multiplier[bit] * h + added[bit]
    line.append(f"{h:g}")
print("bits:  ", " ".join(map(str, example)))
print("memory:", " ".join(line))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">bits:   1 0 1 1 0 1 0 0 1 1 1 0 1 0 0 1
memory: 1 1 0 1 1 0 0 0 1 0 1 1 0 0 0 1</pre>
</details>

##### Question - could you have done it with multipliers between 0 and 1?

Feed the machine nothing but 1s, and look at how far the memory moves at each step, $h_{t+1}-h_t$. Try to prove your answer for a string of any length.

<details>
<summary>Answer</summary>

No. On a string of 1s, $a$ and $b$ never change, so $h_{t+1}-h_t = a\,(h_t-h_{t-1})$. Every step is $a$ times the step before.
If $0\le a\le 1$, all steps have the same sign and none is larger than the last: the memory drifts in one direction, and unless $a=1$ it comes to rest. But the parity goes odd, even, odd, even, forever. No threshold can follow that.
With $a=1$ you get a counter, 1, 2, 3, 4, ..., which never settles, but then odd and even values are interleaved and one threshold can't separate them.

With $a=-1$, every step undoes the last one, and that's exactly what parity needs.

This is the argument behind a theorem of [Grazzi et al. (2024)](https://arxiv.org/abs/2411.12537), which extends a result of [Sarrof et al. (2024)](https://arxiv.org/abs/2405.17394).
Without negative (or complex) eigenvalues, a stack of such linear recurrences computed with finite precision can't solve parity for strings of any length, whatever it computes between its layers.
</details>

So a solution exists, and it needs a negative multiplier. That doesn't mean training finds this solution, or that a trained model works like your machine. That's what we'll look into.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - let the multipliers go negative

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

In Mamba, $a_t=e^{\Delta_t A}$ with $A<0$, which always lies in $(0,1)$. Grazzi et al. stretch this range to $(-1,1)$ with a straight line. Write that line as `negative_eigenvalue_transition(a)`.

Every block of our Mamba has an attribute `transition_map`. It is `None` in a fresh model; if it's set, the block applies it to all its multipliers before it uses them.
Write `allow_negative_eigenvalues(model)`, which sets it in every layer of `model.backbone.layers` and returns the model.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def negative_eigenvalue_transition(a: Float[Tensor, "..."]) -> Float[Tensor, "..."]:
    """Stretch multipliers from (0, 1) to (-1, 1) with a straight line."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return 2 * a - 1
    # END SOLUTION


def allow_negative_eigenvalues(model: nn.Module) -> nn.Module:
    """Let every layer of `model.backbone` use multipliers in (-1, 1). Returns the model."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    for layer in model.backbone.layers:
        layer.transition_map = negative_eigenvalue_transition
    return model
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_negative_eigenvalues(negative_eigenvalue_transition, allow_negative_eigenvalues)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Train the two models

We'll call the model with stretched multipliers the **signed Mamba**. Everything else about the two is the same: one Mamba block from 5.3 with 64 channels of 8 numbers each, so 512 numbers of memory, and a linear layer that names the state after every token.

The training loop is the usual one. Every step draws 64 fresh strings of 16 bits and asks for the parity after every bit. Two details are unusual:

- **Many models at once.** One model could be luck, so we train several, each from its own seed and on its own strings. `t.vmap` runs one model's code on a whole stack of weights. The loss is a sum over the models, so no model's gradient depends on another model, and each ends up as if you had trained it alone.
- **Double precision.** Rounding errors grow during training, and with `float32` the same seed ends in a different model on a different computer. With `float64`, most of our models came out the same on a CPU and a GPU, but not all of them. So a few of your numbers may differ from ours.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def parity_strings(num_strings: int, length: int, seed: int) -> tuple[Int[Tensor, "string position"], Int[Tensor, "string position"]]:
    """Random bits, and the parity after every bit (1 = odd number of 1s so far)."""
    tokens = t.randint(0, 2, (num_strings, length), generator=t.Generator().manual_seed(seed))
    return tokens, tokens.cumsum(dim=1) % 2


def make_tracker(kind: str, num_states: int, seed: int) -> nn.Module:
    """A fresh "Mamba", "signed Mamba" or "Transformer" that names one of `num_states` states after every token."""
    t.manual_seed(seed)
    if kind == "Transformer":
        return TransformerTracker(num_states)
    model = MambaTracker(num_states)
    return allow_negative_eigenvalues(model) if kind == "signed Mamba" else model


def train_trackers(models: list[nn.Module], make_strings: Callable, seeds: Sequence[int], *, steps: int = 1500, length: int = 16) -> list[nn.Module]:
    """Train a stack of equal models, each on its own fresh strings. No training string is drawn with a seed below a million, as our test strings are."""
    models = [model.to(device, t.float64) for model in models]
    weights, _ = t.func.stack_module_state(models)
    logits_of_one = lambda weights, tokens: t.func.functional_call(models[0], weights, (tokens,))
    optimizer = t.optim.AdamW(weights.values(), lr=3e-3, weight_decay=1e-3)
    for step in range(steps):
        batches = [make_strings(64, length, seed=1_000_000 * (seed + 1) + step) for seed in seeds]
        tokens, states = (t.stack(batch).to(device) for batch in zip(*batches))
        logits = t.vmap(logits_of_one)(weights, tokens)  # (model, string, position, state)
        loss = F.cross_entropy(logits.flatten(0, 2), states.flatten()) * len(models)  # the sum of the models' mean losses
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    for i, model in enumerate(models):
        model.load_state_dict({name: stacked[i] for name, stacked in weights.items()})
    return [model.to("cpu", t.float32).eval() for model in models]


def trained_trackers(task: str, kind: str, make_strings: Callable, num_states: int, seeds: Sequence[int]) -> dict[int, nn.Module]:
    """One trained model for every seed, `{seed: model}`. Models that you've trained before are loaded."""
    path = root_dir / ".arena_artifacts" / "state_tracking" / f"{task}_{kind}.pt".replace(" ", "_")
    saved = t.load(path, weights_only=True) if path.exists() else {}
    missing = [seed for seed in seeds if seed not in saved]
    if missing:
        start = perf_counter()
        models = [make_tracker(kind, num_states, seed) for seed in missing]
        if device.type == "cuda":
            models = train_trackers(models, make_strings, missing)
        else:  # on a CPU, one thread for each model is faster than one large stack
            threads = t.get_num_threads()
            with ThreadPoolExecutor(threads, initializer=lambda: t.set_num_threads(1)) as pool:
                models = [model for [model] in pool.map(lambda model, seed: train_trackers([model], make_strings, [seed]), models, missing)]
            t.set_num_threads(threads)
        saved |= {seed: model.state_dict() for seed, model in zip(missing, models)}
        path.parent.mkdir(parents=True, exist_ok=True)
        t.save(saved, path)
        print(f"trained {len(missing)} x {kind} on {task} in {perf_counter() - start:.0f} s", file=sys.stderr)

    trackers = {seed: make_tracker(kind, num_states, seed) for seed in seeds}
    for seed, model in trackers.items():
        model.load_state_dict(saved[seed])
        model.eval()
    return trackers


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next cell trains one plain Mamba and six signed ones. That's the longest wait of this lesson: about a minute on a GPU, a few minutes on a CPU. (The models are saved, so you only wait once.) Use the time for this question.

**Make a prediction first:** all models train on 16 bits. You'll then test them on strings of 96 bits. After how many bits does the plain Mamba start to guess? And the signed one?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

plain_models = trained_trackers("parity", "Mamba", parity_strings, num_states=2, seeds=[5])
signed_models = trained_trackers("parity", "signed Mamba", parity_strings, num_states=2, seeds=[0, 1, 4, 5, 6, 7])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
First, take one model of each kind, both trained from seed 5, and give them a string three times as long as any they have seen. A dot is a right answer, an X is a wrong one.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

one_string, one_parity = parity_strings(1, 48, seed=3)
with t.no_grad():
    answers = {
        "Mamba, seed 5": plain_models[5](one_string)[0].argmax(-1),
        "signed Mamba, seed 5": signed_models[5](one_string)[0].argmax(-1),
    }
utils.print_answers(one_string[0], one_parity[0], answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">string                001100011101110110000110001000010110100110010101
true state            001000010110100100000100001111100100111011100110
Mamba, seed 5         .....................................XXXXXXX...X
signed Mamba, seed 5  ................................................</pre>
</details>

##### Question - what do you notice? How would you describe the plain Mamba's mistakes?

<details>
<summary>Answer</summary>

In our run, the plain Mamba is right for the first 37 bits. That's lucky, as you'll see in a minute. After that, 8 of its 11 answers are wrong, the first seven in a row.
That's what you'd expect from a lost bit. Once the model has the wrong parity, it doesn't find the right one again, because nothing in the string says what it was. It stays wrong until its next slip.

The signed Mamba makes no mistake, at three times the length it was trained on.
</details>

One string and one pair of models could be luck. Let's look at many strings and many models.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - accuracy at every position

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

`model(tokens)` returns logits of shape `(string, position, state)`. Return a tensor with one entry per position: the share of strings for which the model's first choice at that position is the true state. Don't track gradients.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def position_accuracy(
    model: Callable, tokens: Int[Tensor, "string position"], states: Int[Tensor, "string position"]
) -> Float[Tensor, "position"]:
    """At every position, the share of strings with the right answer."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    with t.no_grad():
        answers = model(tokens).argmax(dim=-1)
    return (answers == states).float().mean(dim=0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_position_accuracy(position_accuracy)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now all seven models, on 512 strings of 96 bits. Do you still stand by your prediction?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tokens, parity = parity_strings(512, 96, seed=2)
curves = {
    "Mamba": {seed: position_accuracy(model, tokens, parity) for seed, model in plain_models.items()},
    "signed Mamba": {seed: position_accuracy(model, tokens, parity) for seed, model in signed_models.items()},
}
print("accuracy   averaged over all 96 bits          bits 1-8   bits 81-96")
for kind, seeds in curves.items():
    for seed, curve in seeds.items():
        print(f"{kind:<13} seed {seed}   {curve.mean():.3f} {'':>18} {curve[:8].mean():.3f}   {curve[80:].mean():.3f}")
utils.plot_position_accuracy(curves, train_length=16, chance=0.5)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/position_accuracy.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">accuracy   averaged over all 96 bits          bits 1-8   bits 81-96
Mamba         seed 5   0.583                    0.999   0.496
signed Mamba  seed 0   0.916                    1.000   0.780
signed Mamba  seed 1   0.949                    1.000   0.836
signed Mamba  seed 4   0.615                    0.907   0.556
signed Mamba  seed 5   1.000                    1.000   1.000
signed Mamba  seed 6   0.974                    1.000   0.937
signed Mamba  seed 7   0.931                    1.000   0.770</pre>
</details>

##### Question - averaged over all 96 bits, the plain Mamba scores a little above 0.5. What does that little bit consist of?

<details>
<summary>Answer</summary>

Almost all of it comes from the first 16 bits. The model gets the first seven right in every string, bit 16 in 72% of them, and from about bit 25 on it guesses.
Per string, that makes 8 more right answers than guessing would give, and 7 of these 8 lie within the first 16 bits.
</details>

<details>
<summary>Help - how should I interpret this figure?</summary>

The plain Mamba already loses the parity *before* the end of the training strings. So this isn't only a failure on long strings: it couldn't learn the task in the first place, and got by on the short prefixes.
One failed run could be bad luck, of course. But you have proved that a memory with multipliers between 0 and 1 can't solve this task on strings of any length, whatever the seed.

Five of the six signed Mambas have learned it. They're right on every one of the first eight bits, and at the end of a string six times the training length they still score between 0.77 and 1.00.
The slow decline tells you that most of them aren't perfect machines. One seed (seed 4) never found the solution. A negative multiplier makes parity *possible* for Mamba; it doesn't make training find it every time.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- **Parity** needs one bit of memory that is never lost. One number can hold it, if a 1 multiplies it by −1.
- With multipliers between 0 and 1, the steps of the memory on a string of 1s all go in the same direction, so no threshold on it can follow the parity.
- Trained on 16 bits, the plain Mamba guesses from about bit 25 on. Five of six signed Mambas still get 77% to 100% right after 80 bits.
- Averages over positions hide this. Plot accuracy against the position before you believe that a model "partly" solves a task.

You know that the signed Mamba *can* do parity the way your machine does. But does it? It has 512 numbers, and nobody told it to use one.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Where is the bit?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Take the memory apart

We'll dissect one model: the signed Mamba with seed 5, which is nearly perfect on 96 bits. (Of the six, it's the cleanest. We'll come back to the others, and not all of them behave like this one.)

It never loses the parity, so the parity must be somewhere in its 512 numbers of memory. Where?

Every one of these Mambas has two methods that let you take its memory out and put it back:

- `a, b = model.memory_updates(tokens)` gives the multiplier and the added term of every number at every token, each of shape `(string, position, number)`.
- `model.logits_from_memory(tokens, memory)` gives the logits the model would produce if its memory after every token were `memory`, of the same shape.

What happens in between is the recurrence, and that's your job.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - run the memory

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Write `run_memory(a, b, start=None)`. It returns the memory after every token, $h_t = a_t\,h_{t-1} + b_t$, separately for every string and every number. Before the first token the memory is zero, or `start` (of shape `(string, number)`) if it's given.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def run_memory(
    a: Float[Tensor, "string position number"],
    b: Float[Tensor, "string position number"],
    start: Float[Tensor, "string number"] | None = None,
) -> Float[Tensor, "string position number"]:
    """The memory after every token, from the multipliers `a` and the added terms `b`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    h = t.zeros_like(a[:, 0]) if start is None else start
    memory = []
    for position in range(a.shape[1]):
        h = a[:, position] * h + b[:, position]
        memory.append(h)
    return t.stack(memory, dim=1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_run_memory(run_memory)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Check that nothing got lost on the way: if you recompute the memory and hand it back, you should get the model's own answers.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

subject = signed_models[5]
a, b = subject.memory_updates(tokens)
memory = run_memory(a, b)
difference = (subject.logits_from_memory(tokens, memory) - subject(tokens)).abs().max()
print(f"memory of {memory.shape[0]} strings, {memory.shape[1]} positions, {memory.shape[2]} numbers")
print(f"largest difference between the logits from your memory and the model's own: {difference:.0e}")
print(f"one string, last position, the first eight numbers: {[round(value, 2) for value in memory[0, -1, :8].tolist()]}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">memory of 512 strings, 96 positions, 512 numbers
largest difference between the logits from your memory and the model's own: 0e+00
one string, last position, the first eight numbers: [-0.69, -0.07, -0.01, -0.04, 0.02, -0.0, 0.07, 0.08]</pre>
</details>

Eight of the 512 numbers for one string, and not much to see in them. One of the 512, or many of them together, must know the parity. Let's write a detector.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - does a number follow the parity?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

A number that remembers the parity should have two kinds of values, one after an odd and one after an even number of 1s. So for every number of memory, compute its **agreement** with a target of 0s and 1s:

- Ask on which side of its own average the number is, for every string and every position. (Why its average and not zero? Think of the two values your parity machine took.)
- The agreement is the share of (string, position) pairs where "above average" coincides with "target is 1". A number that is above average exactly when the target is 0 knows it just as well, so a share of 0.1 counts as 0.9.

Ignore all positions before `skip`, for the average as well: right after the start, even the plain Mamba is right, and we're looking for a memory that lasts.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def agreement(
    memory: Float[Tensor, "string position number"], target: Int[Tensor, "string position"], skip: int = 16
) -> Float[Tensor, "number"]:
    """For every number: how well does the side of its average tell the target? 0.5 = not at all, 1 = always."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    memory, target = memory[:, skip:], target[:, skip:, None].bool()
    above = memory > memory.mean(dim=(0, 1))
    share = (above == target).float().mean(dim=(0, 1))
    return t.maximum(share, 1 - share)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_agreement(agreement)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** our model is right on practically all bits. If you run your detector on its 512 numbers, how many of them will have an agreement above 0.95? None, one, a handful, hundreds?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

search_tokens, search_parity = parity_strings(256, 96, seed=1)  # we search on these strings, and test on others
search_memory = run_memory(*subject.memory_updates(search_tokens))
found = agreement(search_memory, search_parity)
print(f"accuracy of the model from bit 17 on: {position_accuracy(subject, search_tokens, search_parity)[16:].mean():.3f}")
print(f"numbers with an agreement above 0.95: {(found > 0.95).sum()} of {len(found)}")
print(f"highest agreement: {found.max():.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">accuracy of the model from bit 17 on: 1.000
numbers with an agreement above 0.95: 0 of 512
highest agreement: 0.516</pre>
</details>

Not one. The best number out of 512 agrees with the parity on 51.5% of the positions, hardly better than a coin. And yet the model's answers are practically all right.

Something must be wrong with the detector, with the model, or with our idea of a memory. When a summary statistic puzzles you, go back to the raw data. Here are the four numbers with the largest values in memory, one bar per token, while the model reads one string.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SHOWN = 1  # which string to look at
largest = memory[:, 16:].abs().mean(dim=(0, 1)).argsort(descending=True)
utils.plot_traces(memory[SHOWN, :40], largest[:4].tolist(), tokens[SHOWN, :40], parity[SHOWN, :40])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/traces.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - when does the first number change its sign?

Compare the bars with the bits below them, one token at a time. Can you state the rule? And can you say why the detector missed it?

<details>
<summary>Answer</summary>

Number 488 changes its sign one token **after** a 1, while the model reads the token that follows. So its sign gives the parity as it was one token ago.

For random bits, the current token is a 1 half of the time, and then the parity from one token ago is the opposite of the current one. A number that is right one token late agrees with the current parity on exactly half of all positions. To the detector, a perfect memory looked like noise.

How can the model give the right answer on time? The readout doesn't only see the memory, it also sees the current token. If that's a 1, it turns the answer around.

One more thing to notice: the bars get shorter along the string. We'll need that later.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
What turns the number around? You have its multipliers. Below are those of 40 numbers, again the ones with the largest values, while the model reads the same string. Number 488 is the top row.
Red is close to 1 ("keep it"), blue is close to −1 ("flip it"), white is 0 ("forget it").
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_multipliers(a[SHOWN, :40][:, largest[:40]], tokens[SHOWN, :40])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/multipliers.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - which bit decides whether number 488 is flipped?

And what do the rows do that look different from the first?

<details>
<summary>Answer</summary>

From the third token on, the top row is blue exactly where the bit **before** was a 1, and red where it was a 0. So the number is kept after a 0 and flipped after a 1, at nearly full size. That's your parity machine, running one token late.
The three rows below it do the same.

Other rows are dark blue all the way: they flip at every token, whatever the bits are. The pale rows forget what they had within a few tokens.
</details>

A pattern in the multipliers isn't yet a memory of the parity, so let's repair the detector and ask it again.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a detector that allows for a delay

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write `agreement_by_delay(memory, parity, delays, skip=16)`, which returns a tensor of shape `(delay, number)`. For a delay $d$, compare the memory after token $i$ with the parity after token $i-d$. Score all positions $i\ge$ `skip`, for every delay. (`skip` is never smaller than a delay.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def agreement_by_delay(
    memory: Float[Tensor, "string position number"],
    parity: Int[Tensor, "string position"],
    delays: Sequence[int],
    skip: int = 16,
) -> Float[Tensor, "delay number"]:
    """The agreement of every number with the parity as it was `delay` tokens earlier, for every delay."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    length = parity.shape[1]
    return t.stack([agreement(memory[:, skip:], parity[:, skip - delay : length - delay], skip=0) for delay in delays])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_agreement_by_delay(agreement_by_delay)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We now search 512 numbers at four delays, and take the best. With so many chances, something might look good by luck. So the same search also runs where there's nothing to find:

- on the plain Mamba with the same seed, which loses the parity after a few bits;
- on a signed Mamba that was never trained;
- on our model, but with the parities of other strings.

The last column repeats the winner's score on strings that the search never saw.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

DELAYS = (0, 1, 2, 3)


def search(model: nn.Module, target: Tensor) -> tuple[int, int, float]:
    """The best number on the search strings: its delay, its index and its agreement."""
    scores = agreement_by_delay(run_memory(*model.memory_updates(search_tokens)), target, DELAYS)
    row, number = divmod(int(scores.argmax()), scores.shape[1])
    return DELAYS[row], number, float(scores.max())


runs = {
    "signed Mamba, seed 5": (subject, search_parity),
    "plain Mamba, seed 5": (plain_models[5], search_parity),
    "untrained signed Mamba": (make_tracker("signed Mamba", 2, seed=5), search_parity),
    "parities of other strings": (subject, search_parity.roll(1, dims=0)),
}
print(f"{'best of 512 numbers x 4 delays':<32}{'number':>7}{'delay':>7}{'agreement':>11}{'on new strings':>16}")
for name, (model, target) in runs.items():
    delay, number, score = search(model, target)
    new_target = parity.roll(1, dims=0) if "other" in name else parity
    new_score = agreement_by_delay(run_memory(*model.memory_updates(tokens)), new_target, [delay])[0, number]
    print(f"{name:<32}{number:>7}{delay:>7}{score:>11.3f}{new_score:>16.3f}")

DELAY, NUMBER, _ = search(subject, search_parity)
late_agreement = agreement_by_delay(memory, parity, [DELAY])[0]
print(f"\nnumbers of our model with an agreement above 0.95 at delay {DELAY}: {(late_agreement > 0.95).nonzero().flatten().tolist()}")
print(f"average size of the multiplier of number {NUMBER}: {a[:, 16:, NUMBER].abs().mean():.4f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">best of 512 numbers x 4 delays   number  delay  agreement  on new strings
signed Mamba, seed 5                488      1      1.000           1.000
plain Mamba, seed 5                 144      1      0.514           0.506
untrained signed Mamba               31      2      0.532           0.526
parities of other strings           201      2      0.512           0.500

numbers of our model with an agreement above 0.95 at delay 1: [488, 489]
average size of the multiplier of number 488: 0.9895</pre>
</details>

Now the search finds it: the sign of number 488 gives the parity one token ago on every position of the search strings, and of strings that the search never saw. Number 489 is a second copy.
The three controls went through the same 2,048 chances and found nothing above 0.54, and on new strings that shrinks to between 0.50 and 0.53.

The last line says that the multiplier of number 488 isn't quite ±1. The number loses about 1% of its size at every token.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does the model use this number?

You have found a number from which the parity *can* be read. That's what a probe shows, and no more: the information could be sitting there unused, while the model takes its answer from somewhere else.
([0.7 Foundations Toolkit, Part 4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) has more about what probes do and don't prove.)

There's a brutal test. Throw away the other 511 numbers, and see what the model can still do. In a Mamba block, this is clean: every number has its own recurrence and never meets the others before the memory is read.
So setting the others to zero at the readout is the same as if they had never existed.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - keep only some of the memory

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Write `accuracy_with_only`. Set all numbers of memory to zero, except those with the indices in `numbers`, let the model answer from what is left (`model.logits_from_memory`), and return its accuracy over all strings and all positions from `skip` on. Leave `memory` itself unchanged.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def accuracy_with_only(
    model: MambaTracker,
    tokens: Int[Tensor, "string position"],
    states: Int[Tensor, "string position"],
    memory: Float[Tensor, "string position number"],
    numbers: Sequence[int],
    skip: int = 16,
) -> float:
    """The model's accuracy when all numbers of memory except `numbers` are set to zero."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    kept = t.zeros_like(memory)
    kept[..., numbers] = memory[..., numbers]
    answers = model.logits_from_memory(tokens, kept).argmax(dim=-1)
    return (answers == states)[:, skip:].float().mean().item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_accuracy_with_only(accuracy_with_only)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the model learned to answer with 512 numbers. How often is it right with one, the one you found? And with one of the others?

The next cell tries all 512, one after the other.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

few = slice(0, 128)  # 128 strings are enough to try 512 numbers
alone = [accuracy_with_only(subject, tokens[few], parity[few], memory[few], [number]) for number in tqdm(range(memory.shape[-1]), leave=False)]
ranking = t.tensor(alone).argsort(descending=True)
print("accuracy with only one number, best five:")
for number in ranking[:5].tolist():
    print(f"  no. {number:<4} accuracy {alone[number]:.3f}   agreement one token late {late_agreement[number]:.3f}")
print(f"median of all 512: {t.tensor(alone).median():.3f}")
without = accuracy_with_only(subject, tokens, parity, memory, [n for n in range(memory.shape[-1]) if n != NUMBER])
print(f"accuracy with the other 511, without no. {NUMBER}: {without:.3f}")
utils.plot_one_number(late_agreement, alone, label=NUMBER)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/one_number.png" width="560">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">accuracy with only one number, best five:
  no. 488  accuracy 1.000   agreement one token late 1.000
  no. 489  accuracy 0.986   agreement one token late 0.993
  no. 490  accuracy 0.886   agreement one token late 0.891
  no. 491  accuracy 0.650   agreement one token late 0.822
  no. 492  accuracy 0.548   agreement one token late 0.726
median of all 512: 0.498
accuracy with the other 511, without no. 488: 0.919</pre>
</details>

##### Question - is the parity spread over the memory, or does it sit in one place?

Look at the figure and at the last printed line together.

<details>
<summary>Answer</summary>

- **One number is enough.** With number 488 and nothing else, the model is right on every position we tested. A typical number leads to guessing (the median is 0.498).
- **It isn't the only one.** Take number 488 away and keep the other 511, and the model is still right on 92% of the positions. Number 489 does nearly as well alone, and 490 is a worse copy.
- A few dots lie clearly below the guessing line. Alone, these numbers push the model towards the wrong answer. They do depend on the parity, but the readout learned to use them together with the others.

So the parity isn't spread over hundreds of numbers: in this model, a handful of copies hold it. What we don't know yet is what it is about number 488 that matters. Its sign? Or would any disturbance of it do the same damage?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- The memory of a Mamba follows from its multipliers and added terms. You can take it out, change it, and put it back.
- In this model, the sign of one number out of 512 follows the parity, one token late. A detector that expects the right value at the right moment misses it completely.
- **A detector's null result is a statement about the detector.** "No number holds the parity" was wrong; "no number agrees with the *current* parity" was right.
- With only that number, the model is right on every position. Without it, on 92%: there are copies.

The switch story says that it's the *sign* that carries the answer. To test that, you have to change a sign, and nothing else.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ One sign, one token
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The smallest edit that should matter

So far you've only looked. If the switch story is right, it makes a sharp prediction about something you haven't tried yet. Take the one number, choose one token, and turn the sign of the number around once, from $h$ to $-h$. Its size stays exactly the same, and so does everything the model reads afterwards.

You can do that with what you have. The number after this token is $a\,h+b$, with $h$ its value before the token, so you have to change the sign of $a$ *and* of $b$.

How could the model make this mistake by itself? By missing one flip. That's a second, more natural edit: choose a token at which the multiplier is negative, and erase its minus sign.

A result is only worth something next to a control that could have come out the same way. An edit changes the memory by some amount, and any push of that size might confuse the model.
So we need a control that pushes **exactly as hard** as the erased minus sign, on the same number, at the same token, but in the direction that leaves the sign of the memory alone.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - two pushes of the same size

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

With the multiplier $a$, the memory becomes $a\,h+b$. With an edited multiplier $a'$, it becomes $a'\,h+b$. The push is the difference between the two, $(a'-a)\,h$.

- `erase_sign(a)` returns the multipliers without their minus signs. Multipliers that are positive stay as they are.
- `push_other_way(a)` returns multipliers whose push is exactly as large as that of `erase_sign`, but goes in the opposite direction.

First work out on paper what the second function does to $a=-1$. Where does the memory go, and what happens to its sign?

<details>
<summary>Hint</summary>

You want $(a''-a)\,h=-(a'-a)\,h$ for every $h$. Solve for $a''$.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def erase_sign(a: Float[Tensor, "..."]) -> Float[Tensor, "..."]:
    """The multipliers without their minus signs."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return a.abs()
    # END SOLUTION


def push_other_way(a: Float[Tensor, "..."]) -> Float[Tensor, "..."]:
    """Multipliers that push the memory exactly as hard as `erase_sign`, in the opposite direction."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return 2 * a - a.abs()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_pushes(erase_sign, push_other_way)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>What happens to a = -1?</summary>

Say the number is $h$ before the token. With $a=-1$ it should become $-h+b$. The added terms of number 488 are small compared with $h$, so think of $b$ as a small shift.

- Without its minus sign, the multiplier is 1, and the number becomes $h+b$. That's a push of $2h$, and it leaves the wrong sign.
- The opposite push has a multiplier of −3, and the number becomes $-3h+b$. It's about three times as large as it should be, but its sign is right.

Only the push is matched exactly here. The size of the number after the erased sign, $|h+b|$, isn't quite the size it should have, $|-h+b|$. The flip is the edit that keeps the size exactly.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - answer after an edit

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write `answers_after_edit(model, tokens, position, numbers, change, only=None, change_added=None)`:

- get the model's multipliers and added terms for `tokens`;
- replace the multipliers of `numbers` at the one token `position` by `change(multipliers)`;
- if `change_added` is given, replace the added terms of the same numbers at the same token by `change_added(added terms)`;
- run the memory through the whole string;
- if `only` is given, set all numbers except those in `only` to zero before the readout;
- return the model's answer at every position, shape `(string, position)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def answers_after_edit(
    model: MambaTracker,
    tokens: Int[Tensor, "string position"],
    position: int,
    numbers: Sequence[int] | Int[Tensor, "k"],
    change: Callable[[Tensor], Tensor],
    only: Sequence[int] | None = None,
    change_added: Callable[[Tensor], Tensor] | None = None,
) -> Int[Tensor, "string position"]:
    """The model's answers when multipliers (and added terms) of `numbers` are changed at one token, and only the numbers in `only` are kept."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    a, b = model.memory_updates(tokens)
    a[:, position, numbers] = change(a[:, position, numbers])
    if change_added is not None:
        b[:, position, numbers] = change_added(b[:, position, numbers])
    memory = run_memory(a, b)
    if only is not None:
        kept = t.zeros_like(memory)
        kept[..., only] = memory[..., only]
        memory = kept
    return model.logits_from_memory(tokens, memory).argmax(dim=-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_answers_after_edit(answers_after_edit)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the experiment and its figure

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25-30 minutes on this exercise.
> ```

Now put it together. `sign_experiment(model, tokens, states, number, position)` keeps only `number` in memory and compares four runs: `"unchanged"`, `"sign flipped"` (from $h$ to $-h$), `"minus sign erased"` and `"pushed the other way"`.
Return a dictionary from these names (in this order) to a tensor of booleans, `True` where the answer is right, of shape `(string, position)`.

One thing to watch: in some strings, the multiplier at this token is positive, and there's no minus sign to erase. Leave those strings out, in all four runs. (Otherwise you'd average over strings that you haven't edited.) Go by the multiplier itself: remember that the switch doesn't react to the current bit.

Then write `plot_sign_experiment(result, position)`, which draws

- one panel for every run, with a row for each of the first 80 strings and a column for each position, and two clearly different colours for right and wrong answers;
- below them, the share of right answers at every position, one line per run.

We have no test for your figure. The question is whether somebody who hasn't read this lesson could see what happened.

<details>
<summary>Hint - the layout</summary>

`fig, axes = plt.subplot_mosaic([["a", "b", "c", "d"], ["all"] * 4])` gives you four small panels above a wide one, as a dictionary of axes. `ax.imshow(right[:80], aspect="auto", interpolation="nearest", vmin=0, vmax=1, cmap=...)` draws a table of 0s and 1s.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def sign_experiment(
    model: MambaTracker, tokens: Int[Tensor, "string position"], states: Int[Tensor, "string position"], number: int, position: int
) -> dict[str, Bool[Tensor, "edited_string position"]]:
    """Where is the model right, with one number of memory, when its sign is flipped at one token, or its minus sign erased, or pushed the other way?"""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    a, _ = model.memory_updates(tokens)
    has_minus_sign = a[:, position, number] < 0
    tokens, states = tokens[has_minus_sign], states[has_minus_sign]
    runs = {  # what happens to the multiplier, and what to the added term
        "unchanged": (lambda a: a, None),
        "sign flipped": (lambda a: -a, lambda b: -b),
        "minus sign erased": (erase_sign, None),
        "pushed the other way": (push_other_way, None),
    }
    return {
        name: answers_after_edit(model, tokens, position, [number], change, only=[number], change_added=change_added) == states
        for name, (change, change_added) in runs.items()
    }
    # END SOLUTION


def plot_sign_experiment(result: dict[str, Bool[Tensor, "string position"]], position: int) -> None:
    """Every answer to 80 strings as a coloured pixel, and the share of right answers at every position."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    names = list(result)
    fig, axes = plt.subplot_mosaic([names, ["share"] * 4], figsize=(12.5, 6), height_ratios=[1.5, 1], layout="constrained")
    for name, color, style in zip(names, ("black", "#c44e52", "#dd8452", "#4c72b0"), ("-", "-", ":", "--")):
        right = result[name]
        axes[name].imshow(right[:80], aspect="auto", interpolation="nearest", vmin=0, vmax=1, cmap="RdYlGn")
        axes[name].set(title=name, xlabel="position", yticks=[])
        axes[name].axvline(position - 0.5, color="black", lw=1)
        axes["share"].plot(right.float().mean(0), color=color, ls=style, lw=2, label=name)
    axes[names[0]].set_ylabel("80 strings (green: right, red: wrong)")
    axes["share"].axhline(0.5, color="grey", ls=":", label="guessing")
    axes["share"].axvline(position - 0.5, color="black", lw=1)
    axes["share"].set(xlabel="position", ylabel="share of right answers", ylim=(-0.04, 1.04), xlim=(0, right.shape[1] - 1))
    axes["share"].legend(frameon=False, loc="center left")
    fig.suptitle("One of 512 numbers kept, and edited at one token")
    plt.show()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_sign_experiment(sign_experiment)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** you keep a single number of memory and flip its sign once, at position 32. Draw the share of right answers at the positions after that. Does it

- dip and then climb back towards 1, because the model recovers;
- fall to about 0.5, because the memory is broken and the model can only guess;
- or do something else?

And after the other two edits?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

POSITION = 32
result = sign_experiment(subject, tokens, parity, NUMBER, POSITION)
print(f"strings with a minus sign at position {POSITION}: {len(result['unchanged'])} of {len(tokens)}")
print(f"{'':<22}{'before':>8}{'after':>8}   strings with every later answer wrong")
for name, right in result.items():
    before, after = right[:, :POSITION].float().mean(), right[:, POSITION + 1 :].float()
    print(f"{name:<22}{before:>8.3f}{after.mean():>8.3f}   {(after.sum(1) == 0).sum()} of {len(after)}")
plot_sign_experiment(result, POSITION)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/one_sign.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">strings with a minus sign at position 32: 254 of 512
                        before   after   strings with every later answer wrong
unchanged                1.000   1.000   0 of 254
sign flipped             1.000   0.002   251 of 254
minus sign erased        1.000   0.003   250 of 254
pushed the other way     1.000   1.000   0 of 254</pre>
</details>

##### Question - is the model guessing after the edit?

And how would you tell, from the picture, a model that guesses from one that is wrong?

<details>
<summary>Answer</summary>

No. After you flip the sign of its memory once, the model isn't guessing. It's **wrong**, on 99.8% of all later answers, and in 251 of 254 strings on every single one.

It takes as much knowledge to be wrong 99.8% of the time as to be right 99.8% of the time. The model still notices every 1 and flips its answer each time. It just does so from the wrong starting point, and it never finds out. One number, one token, and everything after it is inverted.

Nothing but the sign was changed. The size of the number is exactly what it should be, and so is every token that the model reads.
- **The erased minus sign** has the same effect (0.003). A single missed flip is enough.
- **The equally hard push in the other direction** leaves the number about three times as large as it should be, and changes nothing. So it isn't the size of the disturbance that counts.

What about the few strings that recover? In these strings, number 488 had almost faded to zero by position 70 or 80, and then the added term was large enough to turn its sign. That undoes your edit by accident.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## And with the whole memory?

You did this to a model with one number of memory. The real model has 512, and you saw that it doesn't need number 488: the others can answer without it.
So the next experiment keeps all 512 numbers and erases minus signs in more and more of them, always at the same token, starting with the numbers that follow the parity best. (We rank them on the search strings.)

The control goes the other way round: erase the minus signs in **all the other numbers**, at the same token, and leave only the few best alone.

**Make a prediction first:** how many numbers do you have to edit before the answers turn? And what does the edit of all the others do?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

order = agreement_by_delay(search_memory, search_parity, [DELAY])[0].argsort(descending=True)
minus = a[:, POSITION, NUMBER] < 0


def accuracy_after(numbers: Tensor, change: Callable) -> float:
    """Accuracy after the edited token, with all 512 numbers present."""
    answers = answers_after_edit(subject, tokens[minus], POSITION, numbers, change)
    return (answers == parity[minus])[:, POSITION + 1 :].float().mean().item()


counts = [0, 1, 2, 4, 8, 16]
erased = [accuracy_after(order[:k], erase_sign) for k in counts]
pushed = [accuracy_after(order[:k], push_other_way) for k in counts]
COPIES = 2
others = accuracy_after(order[COPIES:], erase_sign)
print("numbers edited:       " + "".join(f"{k:>7}" for k in counts))
print("minus signs erased:   " + "".join(f"{value:>7.3f}" for value in erased))
print("pushed the other way: " + "".join(f"{value:>7.3f}" for value in pushed))
print(f"minus signs erased in the other {len(order) - COPIES}: {others:.3f}")
changed = answers_after_edit(subject, tokens[minus], POSITION, order[COPIES:], erase_sign) != subject(tokens[minus]).argmax(-1)
print(f"  strings in which this changes any answer: {changed.any(dim=1).sum()} of {len(changed)}")
push = lambda numbers: (2 * a[:, POSITION, numbers].clamp(max=0) * memory[:, POSITION - 1, numbers])[minus].abs().sum(1).mean()
print(f"total size of the push: {push(order[:COPIES]):.0f} on the best {COPIES}, {push(order[COPIES:]):.0f} on the others")
utils.plot_copies(counts, erased, pushed, others, len(order) - COPIES)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/copies.png" width="640">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">numbers edited:             0      1      2      4      8     16
minus signs erased:     1.000  0.052  0.003  0.001  0.001  0.002
pushed the other way:   1.000  1.000  1.000  1.000  1.000  1.000
minus signs erased in the other 510: 1.000
  strings in which this changes any answer: 2 of 254
total size of the push: 117 on the best 2, 374 on the others</pre>
</details>

##### Question - why does a single edit do so much, when the model could answer without this number?

<details>
<summary>Answer</summary>

One is enough here, too. Erase the minus sign of number 488 alone, with the other 511 present, and accuracy drops to 0.052.
That may surprise you: without number 488, the model was still right on 92%. But a number that's missing leaves the decision to the copies, while a number with the wrong sign votes against them, and it's the largest of all. With both 488 and 489 edited, nothing is left on the right side (0.003).

The control is the strongest evidence in this lesson. Erasing the minus signs of the 510 *other* numbers is, in total, a push three times as large (374 against 117). It changes an answer in only 2 of 254 strings, so with 95% confidence in fewer than 3% of all such strings.
What matters isn't how many signs you change or how hard you push. It's which signs.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is this how all of them do it?

That was one model, and one we had picked for being clean. Here's the best agreement in all six signed Mambas, for a delay of 0, 1 and 2 tokens, next to their accuracy at the end of the string.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print("seed   accuracy, bits 81-96   best agreement at delay 0, 1, 2")
for seed, model in signed_models.items():
    scores = agreement_by_delay(run_memory(*model.memory_updates(search_tokens)), search_parity, (0, 1, 2)).amax(dim=1)
    print(f"{seed:>4}   {curves['signed Mamba'][seed][80:].mean():>20.3f}   {'   '.join(f'{score:.3f}' for score in scores)}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">seed   accuracy, bits 81-96   best agreement at delay 0, 1, 2
   0                  0.780   0.756   0.510   0.511
   1                  0.836   0.733   0.721   0.732
   4                  0.556   0.509   0.514   0.513
   5                  1.000   0.516   1.000   0.518
   6                  0.937   0.991   0.510   0.510
   7                  0.770   0.511   0.540   0.959</pre>
</details>

Seed 5 has a number that is one token late, seed 7 has one that is two tokens late, and seed 6 has one that is right on time. The same training loop found the same trick with three different delays.
Seed 4 never learned the task, and there's nothing to find.

That leaves seeds 0 and 1. They're right on all of the first eight bits and on about 80% of the last sixteen, so they must remember the parity somehow. But their best numbers reach only 0.76 and 0.73. And in seed 1, something is odd: it's 0.73 at *every* delay.

##### Question - what kind of number has an agreement of 0.75 at delay 0, at delay 1 *and* at delay 2?

This one is a puzzle. Remember what let the late number get away with being late: the readout sees the last tokens as well, and can correct for them.
Invent a rule for the sign of a number that follows the parity, except that it's mirrored after certain endings of the string. For random bits, compute its agreement at the three delays.

<details>
<summary>Hint</summary>

An agreement of 0.75 at delay 0 means that it's mirrored on a quarter of all positions. Which two-bit ending has a chance of a quarter?
</details>

<details>
<summary>Answer</summary>

For example: the sign gives the parity, but it's mirrored whenever the last two bits are `1 1`.

- Delay 0: mirrored after a quarter of all endings, so the agreement is 0.75.
- Delay 1: the parity one token ago differs from the current one if the last bit is 1. Together with the mirroring, the sign is wrong only after `0 1`, again a quarter of the endings.
- Delay 2: the sign is right only after `0 0` and wrong after the other three endings. That's 0.25, which counts as 0.75.

A readout that sees the last two bits can undo the mirroring perfectly. For the model, this code is as good as the parity itself.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - what the readout can undo

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

A detector should only take for granted what the model needs. Our Mamba computes its readout from the last three tokens (its convolution has width 3). So the memory only needs a number whose side of the average gives the parity away **once you know the last three tokens**.

Write `agreement_within_endings(memory, tokens, parity, skip=16)`. Sort the (string, position) pairs, from position `skip` on, into 8 groups by their last three tokens.
In each group, compute the agreement of every number with the current parity, with a mirror image counted as agreement, group by group. Return the average over the 8 groups.
A number is above or below its average over *all* these pairs, as before, not the average of its group.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def agreement_within_endings(
    memory: Float[Tensor, "string position number"],
    tokens: Int[Tensor, "string position"],
    parity: Int[Tensor, "string position"],
    skip: int = 16,
) -> Float[Tensor, "number"]:
    """For every number: how well does it give the parity away, if the last three tokens are known?"""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    ending = tokens + 2 * tokens.roll(1, dims=1) + 4 * tokens.roll(2, dims=1)
    memory, ending, target = memory[:, skip:], ending[:, skip:], parity[:, skip:, None].bool()
    right_side = (memory > memory.mean(dim=(0, 1))) == target
    shares = t.stack([right_side[ending == e].float().mean(dim=0) for e in range(8)])
    return t.maximum(shares, 1 - shares).mean(dim=0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_agreement_within_endings(agreement_within_endings)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now repeat the whole analysis for every seed. For each model, we take the ten numbers with the best score on the search strings, and among them the one with which the model answers best. Then we erase its minus sign at position 32, on new strings.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print("        accuracy,      agreement        one number:                    minus sign   pushed the")
print("seed    bits 81-96   within endings     no.   delay 0   accuracy         erased     other way")
for seed, model in signed_models.items():
    memory_1 = run_memory(*model.memory_updates(search_tokens))
    scores = agreement_within_endings(memory_1, search_tokens, search_parity)
    top_ten = scores.argsort(descending=True)[:10].tolist()
    best = max(top_ten, key=lambda number: accuracy_with_only(model, search_tokens, search_parity, memory_1, [number]))
    runs_of_seed = sign_experiment(model, tokens, parity, best, POSITION)
    kept, erased, pushed = (runs_of_seed[name][:, POSITION + 1 :].float().mean() for name in ("unchanged", "minus sign erased", "pushed the other way"))
    naive = agreement(memory_1, search_parity)[best]
    print(f"{seed:>4}{curves['signed Mamba'][seed][80:].mean():>14.3f}{scores.max():>17.3f}{best:>8}{naive:>10.3f}{kept:>11.3f}{erased:>15.3f}{pushed:>14.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">        accuracy,      agreement        one number:                    minus sign   pushed the
seed    bits 81-96   within endings     no.   delay 0   accuracy         erased     other way
   0         0.780            0.755     192     0.756      0.689          0.279         0.793
   1         0.836            0.957      41     0.733      0.928          0.071         0.978
   4         0.556            0.518     293     0.502      0.503          0.500         0.500
   5         1.000            1.000     488     0.502      1.000          0.003         1.000
   6         0.937            0.991     240     0.991      0.896          0.338         0.950
   7         0.770            0.959     104     0.503      0.841          0.163         0.925</pre>
</details>

##### Question - which rows fit the switch story, and which don't?

<details>
<summary>Answer</summary>

- **Seed 1 was a switch all along**, in a code that no fixed delay can read: 0.957 within endings. Its number 41 alone gives 93% right answers (after position 32, in strings with a minus sign there, like all numbers in the last three columns). Erase one minus sign, and that becomes 7%.
- **Four of the six models** (seeds 1, 5, 6 and 7) behave like the one you took apart. A single number gives 84% to 100%, erasing one sign inverts most of what follows, and the push in the other direction does no harm.
- **Seed 0 doesn't fit.** Its best number reaches 0.76, and alone it gives only 69%. The edit does turn many answers around (0.28), but the parity doesn't seem to sit in any single number. We don't know how this model does it.
- **Seed 4** is the model that didn't learn parity. The same procedure, applied to a model with nothing to find, returns 0.50 in every column. That's a useful check on the procedure.

We chose every number on the search strings, and this table is about other strings. If we had looked for the best number on the same strings, part of its success would be luck.

The column "delay 0" is what a simple probe for the current parity would have told you. Of the four models with a switch, only seed 6 would have passed that test.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Choose a model, some of its numbers, a token and an edit, and see what happens to the answers. A few suggestions:

- edit only number 489, the runner-up, with the whole memory present (`PLAY_ONLY = None`);
- edit number 488 at another token, early or late in the string;
- replace the edit by something of your own, for example `lambda a: 0.5 * a` or `lambda a: 2 * a`;
- take the plain Mamba (`plain_models[5]`), whose multipliers have no minus signs, and give it one: `lambda a: -a`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PLAY_MODEL = signed_models[5]
PLAY_NUMBERS = [489]
PLAY_ONLY = None  # or a list of the numbers to keep
PLAY_POSITION = 32
PLAY_EDIT = erase_sign

play = answers_after_edit(PLAY_MODEL, tokens, PLAY_POSITION, PLAY_NUMBERS, PLAY_EDIT, only=PLAY_ONLY) == parity
unedited = answers_after_edit(PLAY_MODEL, tokens, PLAY_POSITION, PLAY_NUMBERS, lambda a: a, only=PLAY_ONLY) == parity
for name, right in {"unchanged": unedited, "edited": play}.items():
    print(f"{name:<10} before {right[:, :PLAY_POSITION].float().mean():.3f}   after {right[:, PLAY_POSITION + 1 :].float().mean():.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">unchanged  before 1.000   after 1.000
edited     before 1.000   after 1.000</pre>

These numbers include strings without a minus sign at this token, so that you can use any edit.
Why does the edit of number 489 leave no trace, when the same edit of number 488 turned everything around? Compare the sizes of the two in the figure with the traces.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- Flipping the sign of one number once, without changing its size, inverts nearly every later answer. So does a single missed flip. An equally hard push that keeps the sign changes nothing.
- The accuracy goes to 0, not to 0.5: the model keeps counting from the wrong start.
- Four of six models work like this, with different delays and codes. One doesn't fit, and one never learned the task.
- A control should be able to fail. Here that was a push of the same size on the same number, and then a larger one on all the others.

So for parity, the switch story holds in most of our models. But parity is a harsh task: a single slip can never be corrected, as no later token says anything about the past. Are other state-tracking tasks like that?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Does the task need a memory?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A second state to track

The plain Mamba's numbers can't change their sign, and it can't do parity. Does that make it useless for tracking a state? Let's try another popular task: **bracket depth**. Each token opens or closes a bracket, and the state is the number of brackets that are open.

We allow a depth of 3 at most. At depth 0 the next token has to be `(`, at depth 3 it has to be `)`, and otherwise a coin decides.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def bracket_strings(
    num_strings: int, length: int, seed: int, max_depth: int = 3
) -> tuple[Int[Tensor, "string position"], Int[Tensor, "string position"]]:
    """Random brackets (1 opens, 0 closes), and the number of open brackets after every token, between 0 and `max_depth`."""
    coins = t.randint(0, 2, (num_strings, length), generator=t.Generator().manual_seed(seed))
    tokens, depths = t.zeros_like(coins), t.zeros_like(coins)
    depth = t.zeros(num_strings, dtype=t.long)
    for position in range(length):
        opens = t.where(depth == 0, 1, t.where(depth == max_depth, 0, coins[:, position]))
        depth = depth + 2 * opens - 1
        tokens[:, position], depths[:, position] = opens, depth
    return tokens, depths

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

brackets, depths = bracket_strings(512, 96, seed=2)
bracket_seeds = {"Mamba": [0, 1, 2, 3], "signed Mamba": [0, 3], "Transformer": [0]}
bracket_models = {
    kind: trained_trackers("brackets", kind, bracket_strings, num_states=4, seeds=seeds) for kind, seeds in bracket_seeds.items()
}
with t.no_grad():
    answers = {f"{kind}, seed 0": models[0](brackets[:1])[0].argmax(-1) for kind, models in bracket_models.items()}
utils.print_answers(brackets[0], depths[0], answers, symbols=")(")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">string                ((())()()()(()()()))()((()))((())())((()))((()()))()()((()()))(()(())(()))((()))()()()()()()()((
true state            123212121212323232101012321012321210123210123232101010123232101212321232101232101010101010101012
Mamba, seed 0         ................................................................................................
signed Mamba, seed 0  ....................................................X.X...........X...X.....X.....X.X.X.XXXXXXX.
Transformer, seed 0   .......................XXXX.XXXXXXX.XXXXX.XXXXXXX.X.X.XXXXXXX.XXXXXXXXXXX.XXXXX.X.X.X.X.X.X.X.XX</pre>
</details>

You've just trained four plain Mambas, two signed ones and a small Transformer on 16 brackets. The Transformer is built like the one in 1.1 and has about as many parameters as a Mamba. On this string, the plain Mamba seems to do well.

##### Question - how could you tell a model that remembers the depth from one that only looks at the last few brackets?

Cover the depths in the printed string and look at the brackets alone. Are there places where you can tell the depth without knowing what came before? Then think of two experiments that would tell the two kinds of model apart. (Don't read on before you have at least one.)

<details>
<summary>Answer</summary>

Three opening brackets in a row can only end at depth 3, and three closing ones only at depth 0. After `(((` or `)))` you know everything, whatever happened earlier, and from there you can count along until the next such place.
There's more: every token changes the depth by one, so after an even number of tokens the depth is even.

Two experiments:

1. Write the best rule that sees only the last few tokens. A model that remembers has to beat it.
2. Give the model a wrong memory in the middle of the string. A model that relies on what it remembers from the beginning will stay wrong. A model that lives off recent evidence will recover as soon as new evidence comes in.

We'll do both.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the cheapest rule

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

The rule is a lookup table. For every combination of the last `width` tokens, and for even and odd positions separately, it stores the state that was most common in the training strings.

`last_tokens(tokens, width)` is given: it numbers these combinations, from 0 to `2 * 3**width - 1`, at every position of every string. (It counts "before the start of the string" as a third token.)

- `fit_window_rule(tokens, states, width, num_states)` returns the table, a tensor with the most common state for every combination. Rows that never occur can hold anything.
- `window_rule_answers(table, tokens, width)` returns the rule's answer at every position.

<details>
<summary>Hint</summary>

First count how often every combination occurs together with every state, in a table of shape `(combinations, num_states)`. `F.one_hot` and `index_add_` do it without a loop, but a loop over the states is fast enough too.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def last_tokens(tokens: Int[Tensor, "string position"], width: int) -> Int[Tensor, "string position"]:
    """One index for every combination of the last `width` tokens and an even or odd position."""
    num_strings, length = tokens.shape
    padded = t.cat([t.full((num_strings, width), 2), tokens], dim=1)
    index = (t.arange(length) % 2).expand(num_strings, length)
    for back in range(width):
        index = 3 * index + padded[:, width - back : width - back + length]
    return index


def fit_window_rule(
    tokens: Int[Tensor, "string position"], states: Int[Tensor, "string position"], width: int, num_states: int
) -> Int[Tensor, "combination"]:
    """The most common state for every combination of the last tokens."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    index = last_tokens(tokens, width).flatten()
    counts = t.zeros(2 * 3**width, num_states, dtype=t.long)
    counts.index_add_(0, index, F.one_hot(states.flatten(), num_states))
    return counts.argmax(dim=1)
    # END SOLUTION


def window_rule_answers(
    table: Int[Tensor, "combination"], tokens: Int[Tensor, "string position"], width: int
) -> Int[Tensor, "string position"]:
    """The rule's answer at every position."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return table[last_tokens(tokens, width)]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_window_rule(fit_window_rule, window_rule_answers)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** a rule that sees the last four tokens reads both tasks at the end of a string of 96 tokens. How often is it right on parity, how often on brackets? And how many of the four plain Mambas beat it on brackets?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

WIDTH = 4
transformers = trained_trackers("parity", "Transformer", parity_strings, num_states=2, seeds=[0])
tables = {
    "parity": fit_window_rule(*parity_strings(4000, 16, seed=1), WIDTH, num_states=2),
    "brackets": fit_window_rule(*bracket_strings(4000, 16, seed=1), WIDTH, num_states=4),
}
rules = {
    "parity": (window_rule_answers(tables["parity"], tokens, WIDTH) == parity).float(),
    "brackets": (window_rule_answers(tables["brackets"], brackets, WIDTH) == depths).float(),
}
by_task = {
    "parity": {**curves, "Transformer": {seed: position_accuracy(model, tokens, parity) for seed, model in transformers.items()}},
    "brackets": {
        kind: {seed: position_accuracy(model, brackets, depths) for seed, model in models.items()} for kind, models in bracket_models.items()
    },
}
print("accuracy on tokens 81-96")
for task, kinds in by_task.items():
    print(f"{task:<10}{f'rule on the last {WIDTH} tokens':<27}{rules[task][:, 80:].mean():.3f}")
    for kind, seeds in kinds.items():
        print(f"{'':<10}{kind:<27}" + "  ".join(f"{curve[80:].mean():.3f}" for curve in seeds.values()))
utils.plot_against_rule(by_task, {task: right.mean(0) for task, right in rules.items()}, train_length=16)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/against_rule.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">accuracy on tokens 81-96
parity    rule on the last 4 tokens  0.501
          Mamba                      0.496
          signed Mamba               0.780  0.836  0.556  1.000  0.937  0.770
          Transformer                0.496
brackets  rule on the last 4 tokens  0.916
          Mamba                      0.989  0.685  0.820  0.753
          signed Mamba               0.712  0.993
          Transformer                0.166</pre>
</details>

##### Question - which of these models would you say remembers the depth?

<details>
<summary>Answer</summary>

**On parity**, a rule without a memory guesses (0.50), and so do the plain Mamba and the Transformer. Whoever is above that line at the end of the string has remembered something.

**On brackets**, the rule is right 91.6% of the time, at any length, and it remembers nothing at all.
Without the black line, you'd look at accuracies of 0.7 to 0.9 at six times the training length and conclude that these models track the depth quite well. But three of the four plain Mambas, and one of the two signed ones, are *worse* than a lookup table on four tokens.
Only one of each kind is clearly above it (0.989 and 0.993). These two do remember something beyond the last four tokens.

**The Transformer** is perfect up to 16 tokens, and useless soon after. On long strings it answers "depth 0" almost everywhere, whatever the brackets say, and 17% of the depths happen to be 0.
We suspect its position code: it has never seen the positions beyond 16. But that's a guess, since we didn't vary the code. How would you test it? In any case, one small Transformer that fails doesn't show that Transformers can't track depth.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the memory of a stranger

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Now for the second experiment. Write `answers_with_strangers_memory(model, tokens, position)`.
After the token at `position`, every string's memory is replaced by the memory that another string has at that moment: string $i$ gets it from string $i-1$, and string 0 from the last one (`roll(1, dims=0)`).
From then on, every string goes on reading its own tokens. Return the answers at every position; the answer at `position` itself already comes from the stranger's memory.

This memory is as good as any: it has the right size and comes from the same model at the same position. Only it belongs to a different past.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def answers_with_strangers_memory(
    model: MambaTracker, tokens: Int[Tensor, "string position"], position: int
) -> Int[Tensor, "string position"]:
    """The model's answers when, after one token, every string gets the memory of the string before it."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    a, b = model.memory_updates(tokens)
    before = run_memory(a[:, : position + 1], b[:, : position + 1])
    stranger = before[:, position].roll(1, dims=0)
    after = run_memory(a[:, position + 1 :], b[:, position + 1 :], start=stranger)
    memory = t.cat([before[:, :position], stranger[:, None], after], dim=1)
    return model.logits_from_memory(tokens, memory).argmax(dim=-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_strangers_memory(answers_with_strangers_memory)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** draw two curves, the share of right answers from the swap to the end of the string. One for the signed Mamba on parity, one for the plain Mamba on brackets. Where does each of them start, and where does it end?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

bracket_model = bracket_models["Mamba"][0]  # the plain Mamba that did best on long bracket strings
swapped = {
    "signed Mamba on parity": (answers_with_strangers_memory(subject, tokens, POSITION) == parity, utils.GREEN),
    "plain Mamba on brackets": (answers_with_strangers_memory(bracket_model, brackets, POSITION) == depths, utils.BLUE),
}
steps_after = (0, 1, 4, 8, 16, 32, 48, 63)
print(f"{'tokens since the swap':<26}" + "".join(f"{step:>7}" for step in steps_after))
for name, (right, _) in swapped.items():
    print(f"{name:<26}" + "".join(f"{right[:, POSITION + step].float().mean():>7.3f}" for step in steps_after))
utils.plot_healing({name: (right.float().mean(0), color) for name, (right, color) in swapped.items()}, POSITION)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/strangers_memory.png" width="720">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">tokens since the swap           0      1      4      8     16     32     48     63
signed Mamba on parity      0.488  0.488  0.488  0.488  0.488  0.488  0.488  0.488
plain Mamba on brackets     0.395  0.506  0.590  0.613  0.697  0.816  0.932  0.998</pre>
</details>

##### Question - why does one curve recover, and the other never?

<details>
<summary>Answer</summary>

**Parity never heals.** Right after the swap, 49% of the answers are right, because about half of the strings happened to get the memory of a string with the same parity. 63 tokens later it's the same 49%. The other half stay wrong for good, and nothing in the string can tell them.

**Brackets heal.** The plain Mamba starts at 0.40 and is back at 0.998 after 63 tokens. Something in the string must be correcting its wrong memory. Our guess is unambiguous evidence, such as three closing brackets in a row. This figure can't confirm that, because it averages over all strings. (To test it, you could line the strings up at the first `)))` or `(((` after the swap.)

It takes its time, though. The rule on four tokens would be back at 92% after four tokens, and this model is at 59%. So it does carry something along from before the swap, for much longer than four tokens. That's the difference between this model and the rule.

(The zigzag has a simple reason. An even number of tokens after the swap, the true depth is 1 or 3, after an odd number it's 0 or 2, and the model finds one of these pairs harder than the other.)

So there are two kinds of state-tracking tasks. In one, mistakes heal as the string goes on. In the other, everything depends on never slipping. A high score on the first kind says little about the second.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What you've shown, and how

| Claim | Your experiment | The control that could have failed | Where it stops |
|---|---|---|---|
| A signed Mamba can learn parity, a plain one doesn't | your proof, and accuracy at every position | same training, only the range of the multipliers differs | one plain model; 1 of 6 signed ones failed too |
| One number holds the parity | agreement one token late | plain Mamba, untrained model, parities of other strings | says nothing yet about whether the model uses it |
| The model can answer from this number alone | set the other 511 to zero | each of the other numbers alone | it isn't the only copy |
| Its **sign** carries the answer | flip the sign once, or erase one minus sign | an equal push the other way; the signs of all the other numbers | one model in detail; 4 of 6 seeds with one number each |
| Bracket scores can look good without a memory | a rule on the last four tokens | the same rule on parity | brackets with a depth of at most 3 |
| A plain Mamba on brackets recovers from a wrong memory | the memory of a stranger | the same swap on parity | the best of our four models; we didn't show how it recovers |

This is a toy: 512 numbers, one layer, two tokens. A trained language model like the Mamba-130M you opened in 5.3 has multipliers in (0, 1), so it can't hold a parity in this way.
What carries over is the method. Find a candidate, check that the model can answer from it, make the smallest edit that should matter, and set it next to an equally large one that shouldn't.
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
Five experiments that you haven't seen. Each changes one thing in a run you know. Predict first, then look.

**How it works.** Write your answers and one sentence of reasoning for each into the answer cell. The reason should name a result from this lesson. Don't run anything first. Then run the cell with the key, and open the Reveals.
An interval question gives full points for the right interval and nothing for any other. A ranking gives one point for every pair you put in the right order. The score is for you alone.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Two signs &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** You kept only number 488 and erased its minus sign at position 32.

**This question changes.** You erase the minus sign at position 32 *and* at position 64, in strings that have a minus sign at both.

```diff
- a[:, 32, 488] = erase_sign(a[:, 32, 488])
+ a[:, [32, 64], 488] = erase_sign(a[:, [32, 64], 488])
```

The share of **wrong** answers after position 64 is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.4 | 0.4 to 0.6 | 0.6 to 0.95 | 0.95 or more |

## Q2. Four edits &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 6 points

**From the lesson.** One edit at one token, with only number 488 kept.

**This question changes.** Compare four edits of the multiplier at position 32, in strings that have a minus sign there:

```diff
- change = erase_sign
+ change = lambda a: 0 * a        # A: wipe the number clean
+ change = lambda a: 10 * a       # B: make it ten times larger
+ change = lambda a: -0.05 * a    # C: turn the sign around, and make it twenty times smaller
+ change = lambda a: -10 * a      # D: turn the sign around, and make it ten times larger
```

**Rank A, B, C and D** by the share of right answers after position 32, lowest first, for example `A < B = C < D`. Use `=` for two runs within 0.1 of each other.

## Q3. Counting in threes &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Signed Mambas learn to count 1s modulo 2 on strings of 16 bits.

**This question changes.** You train four signed Mambas to count them modulo 3, with the same strings, steps and model size. All four get more than 98% of the answers right on strings of 16 bits.

```diff
- states = tokens.cumsum(dim=1) % 2
+ states = tokens.cumsum(dim=1) % 3
```

You test them on strings of 96 bits. Their average accuracy on bits 81 to 96 is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.2 | 0.2 to 0.45 | 0.45 to 0.6 | 0.6 to 0.85 | 0.85 or more |

## Q4. A repair &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** Number 488 alone answers strings of 96 bits almost perfectly. We also ran it on strings of 2,000 bits, and there it fails: on the last 100 bits, it's right half the time.

**This question changes.** You round every multiplier of number 488 to −1 or 1, for the whole string. The added terms stay as they are.

```diff
- memory = run_memory(a, b)
+ a[..., 488] = a[..., 488].sign()
+ memory = run_memory(a, b)
```

Its accuracy on the last 100 of 2,000 bits is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.2 | 0.2 to 0.4 | 0.4 to 0.6 | 0.6 to 0.75 | 0.75 or more |

## Q5. No more evidence &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** You tested four plain Mambas on bracket strings of 96. On average, they are right on 81% of the last 16 tokens.

**This question changes.** The first 16 brackets are random as before. From then on, brackets only open and close in turn: `()()()()...`

```diff
- brackets, depths = bracket_strings(512, 96, seed=2)
+ brackets, depths = without_evidence(bracket_strings(512, 96, seed=2))   # tokens 17 to 96 are ()()()...
```

Their average accuracy on tokens 81 to 96 is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.15 | 0.15 to 0.55 | 0.55 to 0.75 | 0.75 or more |

## Your answers

Fill in every answer, with a sentence of reasoning, before you open a Reveal.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",  # e.g. "A < B = C < D"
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
# ! FILTERS: [colab]
# ! TAGS: []

r'''
**The key is in the next cell.** Run the cell above once every answer is in, then run the next one: it holds the key and prints your score.
'''

# ! CELL TYPE: markdown
# ! FILTERS: [st]
# ! TAGS: []

r'''
The next cell of the notebook has the key and scores your answers. This page leaves it out, so that you don't read the answers by accident. The **Reveals** below have them too.
'''

# ! CELL TYPE: code
# ! FILTERS: [~st]
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("a", points=3),
        "Q2": Ranking("D < C < A < B"),
        "Q3": Interval("b", points=3),
        "Q4": Interval("e", points=3),
        "Q5": Interval("c", points=3),
    }
)
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: two signs</summary>

After position 64, **0.7%** of the answers are wrong. Between the two edits, all of them are.

**Answer: a.**

**The mental model.** The first edit inverts every later answer, the second inverts them once more. Two mistakes cancel, just as two 1s do. That's what it means for the answer to sit in a sign: the edit isn't damage, it's one additional 1.
If you chose e, you expected the second edit to do nothing new. If you chose c, you may have thought that two disturbances are worse than one.
</details>

<details>
<summary>Reveal - Q2: four edits</summary>

D: 0.000, C: 0.203, A: 0.475, B: 1.000.

**Answer: D < C < A < B.**

**The mental model.** B leaves the sign alone, and however large the number becomes, the sign is all that counts. D turns the sign around, so every later answer is wrong.
A leaves nothing. From then on, the sign comes from the small added terms, and it's as good as a coin.
C is in between. The number has the wrong sign, but it's now so small that the added terms turn it around in some of the strings. It isn't twenty times *less wrong*.
If you had A lowest, you took "no memory" to be the worst that can happen. Remember the figure with the red panel: a wrong memory is worse than none.
</details>

<details>
<summary>Reveal - Q3: counting in threes</summary>

**0.332** on average, which is guessing among three. On 16 bits, even the worst of the four models is right more than 98% of the time.

**Answer: b.**

**The mental model.** A multiplier of −1 gives you a memory with *two* states: apply it twice and you're back. To count in threes, you need something that is back after three steps, and no real number other than 1 has that property ($a^3=1$).
The argument from Part 1, with a sign that flips at every 1, is made for two. Grazzi et al. prove that real multipliers, positive or negative, can't count modulo 3 for strings of any length. The models learned short strings some other way. The Bonus builds a memory that can do it.
If you chose e, you took the change to negative multipliers for a general upgrade of the memory.
</details>

<details>
<summary>Reveal - Q4: a repair</summary>

**0.923**, up from 0.501.

**Answer: e.**

**The mental model.** The multiplier has an average size of 0.99. Over 2,000 tokens nothing is left of the sign that the number once had ($0.99^{2000}\approx 2\cdot 10^{-9}$), and the added terms decide. With ±1, nothing fades.
Why isn't it 1.000? The added terms are still there, about 0.3 in size, and they pile up. In 18% of the strings, they turned the number's sign at some point. In all the others, accuracy on the last 100 bits is exactly 1.
If you chose c, you may have thought that the model had never learned to go on for that long. It had learned the right rule, with a small leak.
</details>

<details>
<summary>Reveal - Q5: no more evidence</summary>

**0.305** on average. The four models get 0.685, 0.340, 0.168 and 0.025.

**Answer: c.**

**The mental model.** After 16 tokens, the depth is 0 or 2. From then on, every string has exactly the same tokens, `()()()...`. In one string they mean 1, 0, 1, 0, in another 3, 2, 3, 2, and nothing that the model still gets to see tells the two apart. Only its memory of the first 16 tokens can, and its multipliers are below 1, so that memory fades.
In the lesson's random strings, the tokens after position 16 differ from string to string, and `(((` or `)))` gives the depth away again and again.

How good are answers without any memory? The rule on the last four tokens is right exactly half the time. Somebody who ignores the string, and always bets on the more common of the two depths at each position, gets 66%, because two thirds of the strings are at 2 after 16 tokens.
The best of the four Mambas does no better than that bet: it's right on every string at the higher depths, and wrong on nearly all the others. The other three do worse than both. They give most strings the same answers, and often a depth that isn't even possible at this position.
If you chose e, you may have thought that a simpler string is an easier one. It's simpler to look at, but it no longer contains the answer.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this quiz tested

- **Q1, Q2:** the answer sits in the sign of one number, not in its size (Part 3).
- **Q3:** what a negative multiplier can do, and what it can't (Part 1).
- **Q4:** a memory that leaks and a memory that's wrong are two different failures (Part 2, the size of the multiplier).
- **Q5:** a task is only a test of memory if the later tokens don't give the answer away (Part 4).

If you missed Q1 or Q2, go back to the figure with the red panel. If you missed Q5, ask yourself which tokens in the string tell the model something that it could have forgotten.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The runs behind this quiz

Every number in the reveals comes from the next cell. You don't need to run it. It ends by checking that the key above is still what these runs give.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

EDGES = {"Q1": [0.05, 0.4, 0.6, 0.95], "Q3": [0.2, 0.45, 0.6, 0.85], "Q4": [0.2, 0.4, 0.6, 0.75], "Q5": [0.05, 0.15, 0.55, 0.75]}
EDITS = {"A": lambda a: 0 * a, "B": lambda a: 10 * a, "C": lambda a: -0.05 * a, "D": lambda a: -10 * a}


def mod_3_strings(num_strings: int, length: int, seed: int) -> tuple[Tensor, Tensor]:
    """Random bits, and the number of 1s so far modulo 3."""
    bits, _ = parity_strings(num_strings, length, seed)
    return bits, bits.cumsum(dim=1) % 3


def without_evidence(strings: tuple[Tensor, Tensor], start: int = 16) -> tuple[Tensor, Tensor]:
    """The same brackets up to `start` (an even number, so the depth there is 0 or 2), and then ()()()... for all strings."""
    tokens = strings[0].clone()
    tokens[:, start::2], tokens[:, start + 1 :: 2] = 1, 0
    return tokens, (2 * tokens - 1).cumsum(dim=1)


def answers_of_one(strings: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """Our signed Mamba's answers from number 488 alone, for given multipliers and added terms."""
    memory = run_memory(a, b)
    kept = t.zeros_like(memory)
    kept[..., NUMBER] = memory[..., NUMBER]
    return subject.logits_from_memory(strings, kept).argmax(-1)


mod_3_models = trained_trackers("count mod 3", "signed Mamba", mod_3_strings, num_states=3, seeds=range(4))


def quiz_runs(seed: int) -> dict[str, float]:
    """All quiz runs on test strings drawn with `seed`."""
    share = lambda right: right.float().mean().item()
    bits, odd = parity_strings(512, 96, seed)
    a, b = subject.memory_updates(bits)
    minus, both = a[:, 32, NUMBER] < 0, (a[:, 32, NUMBER] < 0) & (a[:, 64, NUMBER] < 0)
    a[:, [32, 64], NUMBER] = erase_sign(a[:, [32, 64], NUMBER])
    out = {"Q1": share((answers_of_one(bits, a, b) != odd)[both, 65:])}
    for name, change in EDITS.items():
        given = answers_after_edit(subject, bits[minus], 32, [NUMBER], change, only=[NUMBER])
        out[f"Q2 {name}"] = share((given == odd[minus])[:, 33:])

    threes, short = mod_3_strings(512, 96, seed), mod_3_strings(512, 16, seed)
    out["Q3 on 16 bits"] = min(share(position_accuracy(model, *short)) for model in mod_3_models.values())
    out["Q3"] = sum(share(position_accuracy(model, *threes)[80:]) for model in mod_3_models.values()) / 4

    long, long_odd = parity_strings(256, 2000, seed)
    a, b = subject.memory_updates(long)
    out["Q4 as it was"] = share((answers_of_one(long, a, b) == long_odd)[:, -100:])
    a[..., NUMBER] = a[..., NUMBER].sign()
    right = answers_of_one(long, a, b) == long_odd
    out["Q4"] = share(right[:, -100:])
    value = run_memory(a[..., [NUMBER]], b[..., [NUMBER]])[..., 0]
    turned = (value[:, 1:] * a[:, 1:, NUMBER] * value[:, :-1] < 0)[:, 16:].any(dim=1)  # an added term changed the sign
    out["strings turned"], out["Q4 others"] = share(turned), share(right[~turned, -100:])

    quiet, quiet_depths = without_evidence(bracket_strings(512, 96, seed))
    by_model = [share(position_accuracy(model, quiet, quiet_depths)[80:]) for model in bracket_models["Mamba"].values()]
    out["Q5"] = sum(by_model) / 4
    out |= {f"Q5 seed {i}": value for i, value in enumerate(by_model)}
    counts = F.one_hot(quiet_depths[:, 80:], 4).sum(dim=0)  # (position, depth)
    out["Q5 position only"] = (counts.amax(dim=1) / len(quiet)).mean().item()
    out["Q5 rule"] = share((window_rule_answers(tables["brackets"], quiet, WIDTH) == quiet_depths)[:, 80:])
    return out


by_seed = [quiz_runs(seed) for seed in (2, 11, 12, 13, 14)]
print("test strings drawn with seed 2, 11, 12, 13, 14:")
for name in by_seed[0]:
    print(f"{name:<16}" + "  ".join(f"{run[name]:.3f}" for run in by_seed))
shown = [name for name in by_seed[0] if name.startswith("Q")]
utils.plot_quiz_runs({name.replace(" ", "\n", 1): by_seed[0][name] for name in shown}, "Every quiz run (test strings of seed 2)")

for run in by_seed:  # the written key must still be what these runs give
    for question, edges in EDGES.items():
        assert "abcde"[bisect_right(edges, run[question])] == quiz.questions[question].key, f"{question} has drifted"
    ranking = Ranking.from_values({name: run[f"Q2 {name}"] for name in "ABCD"}, eps=0.1)
    assert ranking.grade(quiz.questions["Q2"].key_text)[0] == ranking.out_of, "Q2 has drifted"
print("The written key matches all five.")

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
<details>
<summary>Help - how should I read this figure?</summary>

One bar per run, on the test strings of seed 2. For Q1 the bar is the share of *wrong* answers, everywhere else it's the accuracy.
"Q4 as it was" is the run before the repair, and "Q4 others" the accuracy in the strings where no added term ever turned the sign. "Q5 rule" is the rule on the last four tokens, and "Q5 position only" the best fixed answer for each position.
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
## Bonus: count in threes

No real multiplier can count modulo 3. But the multiplier could be a complex number. Multiplying by $e^{i\varphi}$ turns the memory by the angle $\varphi$ in the plane, without changing its size.
[Mamba-3 (Lahoti et al., 2026)](https://arxiv.org/abs/2603.15569) has complex-valued multipliers, and its authors name richer state tracking as a motivation.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a memory that rotates

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Build a machine that counts 1s modulo any `modulus`, with one complex number of memory and no added terms. Return a dictionary with the multiplier for token 0 and token 1, and the value that the memory starts with. `cmath.exp` and `cmath.pi` are all you need.

Every count from 0 to `modulus - 1` should have its own place in the plane, and the memory should still be there after 2,000 bits.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import cmath


def rotation_machine(modulus: int) -> tuple[dict[int, complex], complex]:
    """The multiplier for token 0 and token 1, and the starting value, so that one complex number counts 1s modulo `modulus`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return {0: 1.0, 1: cmath.exp(2j * cmath.pi / modulus)}, 1.0
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_rotation_machine(rotation_machine)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

multiplier, h = rotation_machine(3)
bits = parity_strings(1, 14, seed=3)[0][0].tolist()
angles = []
for bit in bits:
    h = multiplier[bit] * h
    angles.append(round(cmath.phase(h) / (2 * cmath.pi) * 360) % 360)
print("bits:        ", " ".join(f"{bit:>3}" for bit in bits))
print("1s modulo 3: ", " ".join(f"{sum(bits[: i + 1]) % 3:>3}" for i in range(len(bits))))
print("angle (deg.):", " ".join(f"{angle:>3}" for angle in angles))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">bits:           0   0   1   1   0   0   0   1   1   1   0   1   1   1
1s modulo 3:    0   0   1   2   2   2   2   0   1   2   2   0   1   2
angle (deg.):   0   0 120 240 240 240 240   0 120 240 240   0 120 240</pre>
</details>

With `modulus=2` you get your first machine back: a rotation by 180 degrees is a multiplication by −1.

## Questions to pursue

- **What does seed 0 do?** Its parity isn't in any single number. Try pairs: is there a weighted sum of two numbers whose sign follows the parity within endings? Your `agreement_within_endings` works on any memory you give it, also on one with a single column.
- **When does training find the switch?** One of our six signed models never did. Follow the best number's agreement during training. Does it rise slowly, or does it snap into place?
- **Can training repair the leak?** Train on strings of 64 bits instead of 16 and look at the size of the multiplier.
- **Trained rotations.** Give the block complex multipliers and train it to count modulo 3. Do you find a number that turns by 120 degrees?
- **States that don't commute.** Parity and counting don't care about the order of the tokens. Try the permutations of three objects, where the order matters. Does one number still suffice?

## What this lesson doesn't show

You worked with one layer, one model size and strings of random bits. We didn't test whether larger models use single numbers in the same way, or whether negative multipliers help a language model.
Grazzi et al. have results for language models as well. And we tested a single small Transformer per task, so nothing here tells you how well Transformers can track states.

## Further reading

- [Mamba (Gu and Dao, 2023)](https://arxiv.org/abs/2312.00752), the model you've been opening.
- [Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues (Grazzi et al., 2024)](https://arxiv.org/abs/2411.12537): the one-line change, the two theorems, and parity on strings of up to 256 bits.
- [The Expressive Capacity of State Space Models (Sarrof et al., 2024)](https://arxiv.org/abs/2405.17394): which languages SSMs can and can't recognise. Bounded brackets are among those they can.
- [The Illusion of State in State-Space Models (Merrill et al., 2024)](https://arxiv.org/abs/2404.08819): why SSMs, like Transformers, have trouble with states such as the order of shuffled objects.
- [Mamba-3 (Lahoti et al., 2026)](https://arxiv.org/abs/2603.15569): complex-valued memory in a language model.
'''
