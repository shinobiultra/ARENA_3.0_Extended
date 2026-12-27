# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "One bit that must never be lost", "icon": "1-circle-fill", "subtitle": "(22%)"},
    {"title": "Where is the bit?", "icon": "2-circle-fill", "subtitle": "(28%)"},
    {"title": "One channel, one token", "icon": "3-circle-fill", "subtitle": "(25%)"},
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

- **The switch.** Somewhere in the memory there's a number that changes its sign at every 1. Its sign *is* the answer. If you turned that sign around once, every later answer would come out wrong.
- **The elbow room.** A wider range is just more room. The answer is spread over hundreds of numbers, and no single sign matters much.

You'll train both models, open one up, and turn some of its memory around at a single token.

In this section you will:

- build a memory for odd and even by hand, from one number;
- train small Mambas with and without negative multipliers on strings of 16 bits, and measure how they do on longer ones;
- write a detector for numbers that know the parity, and run it on all 512;
- design an experiment that turns signs around in the memory, with a control that could fail;
- write the cheapest rule that could solve a second state-tracking task without a memory, and compare it with trained models.

The models are toys with fewer than 10,000 parameters. That's the point: they are small enough to look at every number they remember. The question isn't a toy: a language model that reads code or plays chess from a list of moves has to keep a state up to date in the same way.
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

You start with a pencil: what would one number of memory have to do to keep track of odd and even? Then you train small Mambas on the same task and see how far they get.

> ##### Learning Objectives
>
> - Build a one-number memory for parity, and work out which multipliers can't do it
> - Let a Mamba use negative multipliers
> - Measure accuracy at every position, and compare that with an average over positions

### 2️⃣ Where is the bit?

You take the memory out of a trained model and look for the parity in it.

> ##### Learning Objectives
>
> - Recompute a Mamba's memory from its multipliers and added terms
> - Implement a detector for numbers that follow a known state, and check what its verdict means
> - Separate "the parity can be read from this number" from "the model reads it from this number"

### 3️⃣ One channel, one token

You change the memory in the middle of a string and let the model read on. This part decides between the two stories.

> ##### Learning Objectives
>
> - Write a whole experiment on the memory, with a control that gets the same edit, and draw the result
> - Work out on paper what becomes of an edit, and which part of the result was bound to happen
> - Repeat the experiment on models trained from other seeds

### 4️⃣ Does the task need a memory?

You turn to a second task that people use to test state tracking, and ask how much a high score on it says.

> ##### Learning Objectives
>
> - Find out how much of a state can be read from the last few tokens
> - Compare trained models with a rule that remembers nothing
> - Give a model the memory of another string, and explain what happens next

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

You train all models of this lesson yourself, 17 tiny ones in total. The first time, that took 3 to 5 minutes on our GPU, which was busy with other programs as well. For a CPU with four free cores, we estimate 6 to 10 minutes. The notebook saves them in the folder `.arena_artifacts/state_tracking`, and from then on it only loads them. Delete that folder to train them again.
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
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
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
RIGHT, WRONG = "#c6dbef", "#d95f02"  # two colours for right and wrong answers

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

- **Many models at once.** One model could be luck, so we train several, each from its own seed and on its own strings. `t.vmap` runs one model's code on a whole stack of weights. The loss is a sum over the models, so no model's gradient depends on another model. Apart from rounding, it's as if you had trained each one alone.
- **Double precision.** Rounding errors grow during training, and with `float32` the same seed ends in a different model on a different computer. `float64` helps, but it doesn't settle the matter: we trained the eight signed models three times, with the same code, seeds and GPU, and three of them came out differently every time. So your numbers will match ours in most places, not in all.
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
The next cell trains one plain Mamba and eight signed ones. That took 1 to 1.5 minutes on our GPU. (The models are saved, so you only wait once.) Use the time for this question.

**Make a prediction first:** all models train on 16 bits. You'll then test them on strings of 96 bits. After how many bits does the plain Mamba start to guess? And the signed one?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

plain_models = trained_trackers("parity", "Mamba", parity_strings, num_states=2, seeds=[5])
signed_models = trained_trackers("parity", "signed Mamba", parity_strings, num_states=2, seeds=range(8))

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
Mamba, seed 5         ..................X.....X......XXXXXXXX..XX..XX.
signed Mamba, seed 5  ................................................</pre>
</details>

##### Question - what do you notice? How would you describe the plain Mamba's mistakes?

<details>
<summary>Answer</summary>

In our run, the plain Mamba makes its first mistake at bit 19 and recovers at once, by luck. From bit 32 on it gets eight in a row wrong.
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
Now all nine models, on 512 strings of 96 bits. Do you still stand by your prediction?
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
Mamba         seed 5   0.554                    0.988   0.505
signed Mamba  seed 0   0.916                    1.000   0.780
signed Mamba  seed 1   0.949                    1.000   0.836
signed Mamba  seed 2   0.993                    1.000   0.973
signed Mamba  seed 3   0.997                    1.000   0.990
signed Mamba  seed 4   0.615                    0.907   0.555
signed Mamba  seed 5   1.000                    1.000   1.000
signed Mamba  seed 6   0.974                    1.000   0.937
signed Mamba  seed 7   0.974                    1.000   0.903</pre>
</details>

##### Question - averaged over all 96 bits, the plain Mamba scores a little above 0.5. What does that little bit consist of?

<details>
<summary>Answer</summary>

All of it comes from the first 16 bits. The model gets the first five right in every string and bit 16 in 54% of them, and after that it guesses.
Per string, that's about 5 more right answers than guessing would give. An average over 96 bits turns "right at first, then lost" into "slightly better than a coin", which describes neither.
</details>

##### Question - is this a failure on long strings only? And have all the signed Mambas learned the task?

<details>
<summary>Answer</summary>

The plain Mamba already loses the parity *before* the end of the training strings. So it couldn't learn the task in the first place, and got by on the short prefixes.
One failed run could be bad luck, of course. But you have proved that a memory with multipliers between 0 and 1 can't solve this task on strings of any length, whatever the seed.

Seven of the eight signed Mambas have learned it. They're right on every one of the first eight bits, and at the end of a string six times the training length they still score between 0.78 and 1.00.
The slow decline tells you that most of them aren't perfect machines. One of them (seed 4) never found the solution. A negative multiplier makes parity *possible* for Mamba; it doesn't make training find it every time.

Don't read too much into the order of the green lines, either. We trained the same eight models three times, and the one from seed 7 got 62%, 95% and 90% of the last 16 bits right. Seeds 2 and 4 changed a little, the other five not at all.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- **Parity** needs one bit of memory that is never lost. One number can hold it, if a 1 multiplies it by −1.
- With multipliers between 0 and 1, the steps of the memory on a string of 1s all go in the same direction, so no threshold on it can follow the parity.
- Trained on 16 bits, the plain Mamba guesses from about bit 17 on. Seven of eight signed Mambas still get 78% to 100% right after 80 bits.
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

We'll dissect one model: the signed Mamba with seed 5, which is nearly perfect on 96 bits. (Of the eight, it's the cleanest, and it came out the same all three times we trained it. We'll come back to the others, and not all of them behave like this one.)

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
plain Mamba, seed 5                 449      1      0.518           0.509
untrained signed Mamba               31      2      0.532           0.526
parities of other strings           201      2      0.512           0.500

numbers of our model with an agreement above 0.95 at delay 1: [488, 489]
average size of the multiplier of number 488: 0.9895</pre>
</details>

Now the search finds it: the sign of number 488 gives the parity one token ago on every position of the search strings, and of strings that the search never saw. Number 489, its neighbour, does nearly as well.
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
without = accuracy_with_only(subject, tokens, parity, memory, [n for n in range(memory.shape[-1]) if n // 8 != NUMBER // 8])
print(f"accuracy without no. {NUMBER // 8 * 8} to {NUMBER // 8 * 8 + 7}: {without:.3f}")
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
accuracy with the other 511, without no. 488: 0.919
accuracy without no. 488 to 495: 0.493</pre>
</details>

##### Question - is the parity spread over the memory, or does it sit in one place?

Look at the figure, at the last two printed lines, and at the indices of the five best numbers. (Mamba's memory is a table of 64 **channels** with 8 numbers each, and we've numbered it row by row.)

<details>
<summary>Answer</summary>

- **One number is enough.** With number 488 and nothing else, the model is right on practically every position we tested. A typical number leads to guessing (the median is 0.498).
- **It isn't the only one.** Take number 488 away and keep the other 511, and the model is still right on 92% of the positions.
- **But the others that can do it are its neighbours.** The five best numbers are 488 to 492, and $488=61\cdot 8$: they are the numbers of channel 61. The eight numbers of a channel read the same input, and the block adds them up, with weights, into one output.
  So they aren't independent copies, they are eight parts of one signal. Without all eight, the model guesses (0.493).
- The two dots far below the guessing line are 494 and 495, from the same channel. They follow the parity as well, but with the opposite effect on the answer.

So the parity isn't spread over the memory: in this model, one channel out of 64 holds it. What we don't know yet is what it is about this channel that matters. Its sign? Or would any disturbance do the same damage?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- The memory of a Mamba follows from its multipliers and added terms. You can take it out, change it, and put it back.
- In this model, the parity sits in one channel of 64, and the sign of a single number is enough to read it, one token late. A detector that expects the right value at the right moment misses it completely.
- **A detector's null result is a statement about the detector.** "No number holds the parity" was wrong; "no number agrees with the *current* parity" was right.
- Keeping a number and removing it are two different tests. With number 488 alone the model is right. Without it, it still is on 92% of the positions, because the rest of the channel can stand in.

The switch story says that it's the *sign* that carries the answer. To test that, you have to change a sign, and nothing else.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ One channel, one token
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The smallest edit that should matter

So far you've looked at the memory and thrown parts of it away. If the switch story is right, it makes a sharper prediction. Choose one token, and turn the memory of channel 61 around once, from $h$ to $-h$.
Its size stays exactly the same. Nothing is removed: the other 504 numbers stay in place, and the model reads the rest of the string as before.

A result is only worth something next to a control that could have come out the same way. Maybe the model can't cope with *any* sudden change of its memory. So the control gets the same edit at the same token, on all the numbers that shouldn't matter: the 504 others, at once.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - answer after an edit

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write `answers_after_edit(model, tokens, position, numbers, factor=-1.0)`. Right after the model has read the token at `position`, the memory of `numbers` is multiplied by `factor`. All other numbers stay as they are, and the model reads on.
A factor of −1 turns the signs around, a factor of 0 wipes these numbers clean.

Return the model's answer at every position, shape `(string, position)`. The answer at `position` itself already comes from the edited memory.

<details>
<summary>Hint</summary>

You don't have to stop in the middle of the string. Right after the token, the memory is $a\,h+b$. What would $a$ and $b$ have to be at this one token, so that it comes out `factor` times as large?
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def answers_after_edit(
    model: MambaTracker,
    tokens: Int[Tensor, "string position"],
    position: int,
    numbers: Sequence[int] | Int[Tensor, "k"],
    factor: float = -1.0,
) -> Int[Tensor, "string position"]:
    """The model's answers when the memory of `numbers` is multiplied by `factor` right after one token. The rest of the memory stays in place."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    a, b = model.memory_updates(tokens)
    a[:, position, numbers] *= factor
    b[:, position, numbers] *= factor
    return model.logits_from_memory(tokens, run_memory(a, b)).argmax(dim=-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_answers_after_edit(answers_after_edit)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the experiment, its control and its figure

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Now put it together. `flip_experiment(model, tokens, states, numbers, position)` runs the model three times: untouched, with the signs of `numbers` turned around after the token at `position`, and with the signs of all numbers *except* `numbers` turned around.
Return a dictionary with the keys `"unchanged"`, `"flipped"` and `"all others flipped"`, in this order. Each entry is a tensor of booleans of shape `(string, position)`, `True` where the answer is right.

Then write `plot_flips(result, numbers, position)`. It should show the two edited runs side by side, with a row for every string (the first 100 are enough), a column for every position, and two clearly different colours for right and wrong answers.

We have no test for your figure. The question is whether somebody who hasn't read this lesson could see what happened.

<details>
<summary>Hint - drawing a table of 0s and 1s</summary>

`ax.imshow` takes a boolean tensor as it is. Look up its arguments `aspect` (100 rows and 96 columns should fill the panel) and `interpolation` (nothing should be blurred), and make a colour map of two colours with `matplotlib.colors.ListedColormap`.
Blue and orange are easier to tell apart than red and green for many people.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def flip_experiment(
    model: MambaTracker, tokens: Int[Tensor, "string position"], states: Int[Tensor, "string position"], numbers: Sequence[int], position: int
) -> dict[str, Bool[Tensor, "string position"]]:
    """Where is the model right: untouched, with the signs of `numbers` turned around after one token, and with all other signs turned around?"""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    a, _ = model.memory_updates(tokens)
    others = [number for number in range(a.shape[-1]) if number not in set(numbers)]
    groups = {"unchanged": [], "flipped": list(numbers), "all others flipped": others}
    return {name: answers_after_edit(model, tokens, position, group) == states for name, group in groups.items()}
    # END SOLUTION


def plot_flips(result: dict[str, Bool[Tensor, "string position"]], numbers: Sequence[int], position: int, total: int = 512) -> None:
    """The answers to 100 strings, one coloured pixel each: on the left `numbers` were flipped, on the right all the others."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained")
    titles = {"flipped": f"{len(numbers)} of {total} signs turned around", "all others flipped": f"the other {total - len(numbers)} turned around"}
    for ax, (name, title) in zip(axes, titles.items()):
        ax.imshow(result[name][:100], aspect="auto", interpolation="nearest", vmin=0, vmax=1, cmap=ListedColormap([WRONG, RIGHT]))
        ax.axvline(position - 0.5, color="black", lw=2)
        ax.set_title(title, fontsize=15)
        ax.set_xlabel("position in the string")
    axes[0].set_ylabel("100 strings")
    axes[0].text(position + 1.5, 5, "the edit", fontsize=11)
    fig.legend(handles=[Patch(color=RIGHT, label="right answer"), Patch(color=WRONG, label="wrong answer")], loc="outside lower center", ncols=2, frameon=False, fontsize=11)
    plt.show()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_flip_experiment(flip_experiment)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** you turn the eight numbers of channel 61 around after the token at position 32. All 512 numbers are still there. Draw the share of right answers at the positions after that. Does it

- dip and then climb back towards 1, because the model recovers;
- fall to about 0.5, because the memory is broken and the model can only guess;
- or do something else?

And what happens when the other 504 are turned around?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

POSITION = 32
CHANNEL = NUMBER // 8
in_channel = lambda channel: list(range(8 * channel, 8 * channel + 8))
result = flip_experiment(subject, tokens, parity, in_channel(CHANNEL), POSITION)
print(f"{'':<20}{'before':>8}{'after':>8}   strings with every later answer: right   wrong")
for name, right in result.items():
    before, after = right[:, :POSITION].float().mean(), right[:, POSITION + 1 :]
    print(f"{name:<20}{before:>8.3f}{after.float().mean():>8.3f}{after.all(1).sum():>39}{(~after).all(1).sum():>8}  of {len(after)}")
plot_flips(result, in_channel(CHANNEL), POSITION)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/one_channel.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                      before   after   strings with every later answer: right   wrong
unchanged              1.000   1.000                                    510       0  of 512
flipped                1.000   0.000                                      0     509  of 512
all others flipped     1.000   1.000                                    510       0  of 512</pre>
</details>

##### Question - is the model guessing after the edit?

How would you tell, from the picture, a model that guesses from one that is wrong?

<details>
<summary>Answer</summary>

A guessing model would give you a mix of both colours. This one is **wrong**, on practically every later answer, and in 509 of 512 strings on every single one.

It takes as much knowledge to be always wrong as to be always right. The model still notices every 1 and changes its answer each time. It just does so from the wrong starting point. Eight signs, one token, and everything after it is inverted.

The control rules out the easy explanation. The same edit on 63 times as many numbers changes nothing: the model shrugs off a sudden change of nearly its whole memory, as long as channel 61 is left alone.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which signs count?

Was channel 61 the only one that would have done this? And does it take all eight of its numbers? The next cell flips other groups at the same token: single numbers, every other channel by itself, and groups drawn at random.

**Make a prediction first:** you saw that the model is right on 92% of the positions *without* number 488. How often is it right after the flip of number 488 alone?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def accuracy_after(numbers: Sequence[int], factor: float = -1.0, strings: slice = slice(None)) -> float:
    """Accuracy after position 32, if the memory of `numbers` is multiplied by `factor` there."""
    answers = answers_after_edit(subject, tokens[strings], POSITION, numbers, factor)
    return (answers == parity[strings])[:, POSITION + 1 :].float().mean().item()


few = slice(0, 128)  # for the many repeated runs
rest_of_channel = [n for n in in_channel(CHANNEL) if n != NUMBER]
outside = t.tensor([n for n in range(memory.shape[-1]) if n // 8 != CHANNEL])
generator = t.Generator().manual_seed(0)
draw = lambda size: outside[t.randperm(len(outside), generator=generator)[:size]]
rows = {
    f"no. {NUMBER} alone": accuracy_after([NUMBER]),
    f"no. {NUMBER + 1} alone": accuracy_after([NUMBER + 1]),
    f"the other seven of channel {CHANNEL}": accuracy_after(rest_of_channel),
    f"all eight of channel {CHANNEL}": accuracy_after(in_channel(CHANNEL)),
    "another channel, the worst of 63": min(accuracy_after(in_channel(c), strings=few) for c in range(64) if c != CHANNEL),
    "8 random numbers, the worst of 20 draws": min(accuracy_after(draw(8), strings=few) for _ in range(20)),
    "100 random numbers, the worst of 20 draws": min(accuracy_after(draw(100), strings=few) for _ in range(20)),
}
print("signs turned around                          accuracy after")
for name, value in rows.items():
    print(f"{name:<45}{value:>14.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">signs turned around                          accuracy after
no. 488 alone                                         0.044
no. 489 alone                                         1.000
the other seven of channel 61                         0.957
all eight of channel 61                               0.000
another channel, the worst of 63                      1.000
8 random numbers, the worst of 20 draws               1.000
100 random numbers, the worst of 20 draws             1.000</pre>

The random numbers are drawn from outside channel 61.
</details>

##### Question - why does flipping number 488 do more damage than removing it?

<details>
<summary>Answer</summary>

A number that's missing leaves the decision to the other seven of its channel, and they know the parity too, if less reliably. A number with the wrong sign votes against them.

The block adds up the eight numbers of a channel, with weights, before anything else sees them. Number 488 has more weight in this sum than the other seven together, so the sum follows 488: flip it alone, and only 4% of the later answers are right. Flip the seven others and leave 488, and it's still 96%.

So "the parity sits in number 488" was nearly right. What the rest of the model gets to see is the sum of channel 61, and flipping all eight turns this sum around exactly.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - why does it never recover?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

No code this time, only a pencil. After the edit, the model read 63 more tokens and never corrected itself. Take one number of memory. Let $h_t$ be its value as it should be, and $h_t+\delta_t$ its value in the edited run.

1. You know $\delta$ right after the edit, at position $p$. Both runs go on with $h_t=a_t\,h_{t-1}+b_t$. What is $\delta$ after $k$ more tokens?
2. What do $a_t$ and $b_t$ depend on? (`model.memory_updates` takes a single argument.) Could the model have noticed that its memory is wrong?
3. Do the same edit in a plain Mamba, whose multipliers lie between 0 and 1. What becomes of $\delta$ there?
4. Which part of your result was bound to happen in any model of this kind, and which part did you learn from the experiment?

<details>
<summary>Answer</summary>

1. The added terms cancel, and $\delta_{p+k}=\delta_p\cdot a_{p+1}\,a_{p+2}\cdots a_{p+k}$. The error is multiplied by exactly the same numbers as the memory itself.
2. On the last three tokens, and on nothing else. No update ever looks at the memory. So the model had no way to notice the edit: in a single Mamba block, an error can't be detected, it can only fade.
3. It fades, at every token and for good. So does everything else this model remembers. Forgetting and recovering are the same thing here.
4. The multipliers of number 488 have a size of about 0.99. After 63 more tokens, half of the error is still there, and half of the memory. With multipliers so close to ±1, it was bound to happen that **a memory with the wrong sign keeps the wrong sign**.
   What wasn't bound to happen is that this sign decides the answer, that the other 504 numbers have no say, and that one channel out of 64 carries it all. That's what your experiment showed.

A deeper model could behave differently: its second layer computes its updates from what the first layer remembers, so in principle it could notice.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does the size count, too?

The flip leaves the size of the memory alone. But the switch story makes a second claim: *only* the sign matters. Let's multiply channel 61 by other factors than −1.

This only works with the whole memory in place. The model normalises the output of its block before the last layer. If channel 61 were all that's left, its size would be divided away, and an experiment on the size couldn't fail. Next to 504 other numbers, it can.

**Make a prediction first:** sketch the accuracy after the edit against the factor, from −3 to 3. Is it a step at 0, or a slope? Where does it cross 0.5?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

factors = [-3, -1, -0.5, -0.3, -0.1, -0.03, 0, 0.03, 0.1, 0.3, 0.5, 1, 3]
by_factor = {
    f"channel {CHANNEL}": [accuracy_after(in_channel(CHANNEL), factor) for factor in factors],
    "the other 504 numbers": [accuracy_after(outside, factor) for factor in factors],
}
print(f"{'factor':<24}" + "".join(f"{factor:>7}" for factor in factors))
for name, values in by_factor.items():
    print(f"{name:<24}" + "".join(f"{value:>7.3f}" for value in values))
utils.plot_factors(factors, by_factor)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/factors.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">factor                       -3     -1   -0.5   -0.3   -0.1  -0.03      0   0.03    0.1    0.3    0.5      1      3
channel 61                0.000  0.000  0.007  0.025  0.115  0.229  0.486  0.754  0.871  0.972  0.993  1.000  1.000
the other 504 numbers     1.000  1.000  1.000  1.000  1.000  1.000  1.000  1.000  1.000  1.000  1.000  1.000  1.000</pre>
</details>

##### Question - was the switch story right that only the sign matters?

<details>
<summary>Answer</summary>

Not quite. The sign decides on which side of 0.5 the model ends up, for every factor we tried. But the size decides how reliably.
Half the size costs less than 1%. At a tenth, 13% of the later answers are wrong, although the sign was right. At 0, nothing is left and the model guesses.

Why would a small memory do worse? The updates keep adding terms, after the first tokens about 0.3 at a time for number 488. A large memory hardly notices. A small one could be overrun, and once its sign has turned, the parity is lost.
</details>

That's a story so far, but it makes a prediction. If size is a safety margin, the strings in which the memory is small to begin with should be the first to fail.

There are such strings. In the figure with the traces, number 488 starts at about 7, because the string starts with a 0. The first token writes the memory, and a 1 writes a value more than ten times as large.

**Make a prediction first:** shrink channel 61 to a tenth, in strings that begin with a 0 and in strings that begin with a 1. In which of them does the model lose the parity, and how often?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

smaller = [1, 0.5, 0.3, 0.1, 0.03]
print(f"{'strings that':<16}{f'size of no. {NUMBER}':>17}   accuracy after, for the factor" + "".join(f"{factor:>7}" for factor in smaller))
for name, chosen in {"begin with a 0": tokens[:, 0] == 0, "begin with a 1": tokens[:, 0] == 1}.items():
    size = memory[chosen, POSITION, NUMBER].abs().mean()
    answers = [answers_after_edit(subject, tokens[chosen], POSITION, in_channel(CHANNEL), factor) for factor in smaller]
    print(f"{name:<16}{size:>17.1f}{'':>33}" + "".join(f"{(answer == parity[chosen])[:, POSITION + 1 :].float().mean():>7.3f}" for answer in answers))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">strings that      size of no. 488   accuracy after, for the factor      1    0.5    0.3    0.1   0.03
begin with a 0                7.8                                   1.000  0.985  0.944  0.740  0.562
begin with a 1               60.8                                   1.000  1.000  1.000  0.999  0.941</pre>
</details>

Nearly all the mistakes are in the strings with the small memory. At a tenth of its size, the model still gets practically everything right in one group, and only 74% in the other.
So size isn't part of the answer. It's the safety margin.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is this how all of them do it?

That was one model, and one we had picked for being clean. Here's the best agreement in all eight signed Mambas, for a delay of 0, 1 and 2 tokens, next to their accuracy at the end of the string.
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
   2                  0.973   0.515   0.998   0.514
   3                  0.990   0.524   0.980   0.526
   4                  0.555   0.513   0.510   0.513
   5                  1.000   0.516   1.000   0.518
   6                  0.937   0.991   0.510   0.510
   7                  0.903   0.517   0.550   0.958</pre>
</details>

Seeds 2, 3 and 5 have a number that is one token late, seed 7 has one that is two tokens late, and seed 6 has one that is right on time. The same training loop found the same trick with three different delays.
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
Now repeat the analysis for every seed. For each model, we take the number with the best agreement within endings on the search strings. On new strings, we let the model answer from this number alone, as in Part 2, and then run your experiment: turn its channel around, all other channels, or the whole memory.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print("        best number:                          accuracy after position 32, turned around:")
print("seed     no.   within endings   alone      nothing   its channel   the other 63   all 64")
for seed, model in signed_models.items():
    scores = agreement_within_endings(run_memory(*model.memory_updates(search_tokens)), search_tokens, search_parity)
    best = int(scores.argmax())
    alone_1 = accuracy_with_only(model, tokens, parity, run_memory(*model.memory_updates(tokens)), [best], skip=POSITION + 1)
    flips = flip_experiment(model, tokens, parity, in_channel(best // 8), POSITION)
    everything = flip_experiment(model, tokens, parity, range(512), POSITION)["flipped"]
    nothing, flipped, others, everything = (right[:, POSITION + 1 :].float().mean() for right in (*flips.values(), everything))
    print(f"{seed:>4}{best:>8}{scores[best]:>17.3f}{alone_1:>8.3f}{nothing:>13.3f}{flipped:>14.3f}{others:>15.3f}{everything:>9.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">        best number:                          accuracy after position 32, turned around:
seed     no.   within endings   alone      nothing   its channel   the other 63   all 64
   0     192            0.755   0.716        0.874         0.297          0.651    0.188
   1      41            0.957   0.921        0.922         0.077          0.916    0.072
   2     416            0.998   0.992        0.990         0.080          0.990    0.080
   3      81            0.980   0.954        0.996         0.220          0.794    0.013
   4     292            0.523   0.496        0.571         0.571          0.442    0.442
   5     488            1.000   0.999        1.000         0.000          1.000    0.000
   6     240            0.991   0.904        0.961         0.899          0.168    0.143
   7     480            0.958   0.949        0.961         0.449          0.552    0.037</pre>
</details>

##### Question - which rows look like the model you took apart? And what's odd about seed 6?

<details>
<summary>Answer</summary>

- **Seeds 1, 2 and 5** look alike. Turn one channel around and nearly every answer is wrong, turn the other 63 around and nothing happens. Seed 1 hides it in a code that no fixed delay can read (0.957 within endings).
- **Seed 4** never learned the task, and it stays near 0.5 whatever you do. That's a useful check on the procedure.
- **Seed 6** has a number that follows the parity on 99% of the positions, right on time. It even answers 90% of the positions alone. Everything in Part 2 would have told you: that's the one.
  But turn its channel around, and the model hardly cares (0.899). Turn the *others* around, and it's wrong on 83%. The parity can be read there, the model could use it, and it mostly uses something else.
- **In seeds 0, 3 and 7** both groups count.

The last column is less exciting than it looks. The readout adds up the memory with weights, so if you turn everything around, the sum turns around as well. The interesting question is how small a part of the memory is enough.
</details>

A number that knows the answer isn't always the number that gives the answer. So stop looking for what a channel *knows*, and ask what it *does*.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - find the channels by what they do

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Write `damage_by_channel(model, tokens, states, position, size=8)`. The memory consists of channels of `size` neighbouring numbers. Turn each channel around by itself after the token at `position`, with everything else in place, and return the share of **wrong** answers at the positions after `position`, one entry per channel.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def damage_by_channel(
    model: MambaTracker, tokens: Int[Tensor, "string position"], states: Int[Tensor, "string position"], position: int, size: int = 8
) -> Float[Tensor, "channel"]:
    """For every channel: the share of wrong answers after `position`, if only this channel is turned around there."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    num_numbers = model.memory_updates(tokens)[0].shape[-1]
    damage = []
    for first in range(0, num_numbers, size):
        answers = answers_after_edit(model, tokens, position, list(range(first, first + size)))
        damage.append((answers != states)[:, position + 1 :].float().mean())
    return t.stack(damage)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_damage_by_channel(damage_by_channel)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Rank the channels of every model by the damage they do on the search strings. Then, on new strings, turn the first $k$ of them around, or all the others.

**Make a prediction first:** the memory has 64 channels. How many of them do you need, until the first group turns all answers around and the rest does nothing?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

MOST = 4
by_group = {}
print("       turned around: the k most damaging channels         all the others")
print("seed   " + "".join(f"{f'k={k}':>8}" for k in range(MOST + 1)) + "     " + "".join(f"{f'k={k}':>8}" for k in range(MOST + 1)) + "   channels")
for seed, model in signed_models.items():
    channels = damage_by_channel(model, search_tokens[:64], search_parity[:64], POSITION).argsort(descending=True)[:MOST].tolist()
    runs = [flip_experiment(model, tokens, parity, sum(map(in_channel, channels[:k]), []), POSITION) for k in range(MOST + 1)]
    top, rest = ([run[name][:, POSITION + 1 :].float().mean().item() for run in runs] for name in ("flipped", "all others flipped"))
    by_group[seed] = (top, rest)
    print(f"{seed:>4}   " + "".join(f"{value:>8.3f}" for value in top) + "     " + "".join(f"{value:>8.3f}" for value in rest) + f"   {channels}")
utils.plot_groups(by_group)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/few_channels.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">       turned around: the k most damaging channels         all the others
seed        k=0     k=1     k=2     k=3     k=4          k=0     k=1     k=2     k=3     k=4   channels
   0      0.874   0.297   0.231   0.202   0.192        0.188   0.651   0.769   0.839   0.866   [24, 19, 52, 49]
   1      0.922   0.077   0.073   0.073   0.073        0.072   0.916   0.921   0.921   0.921   [5, 2, 63, 34]
   2      0.990   0.080   0.080   0.080   0.080        0.080   0.990   0.990   0.990   0.990   [52, 39, 47, 46]
   3      0.996   0.220   0.019   0.013   0.013        0.013   0.794   0.993   0.996   0.996   [10, 12, 19, 42]
   4      0.571   0.465   0.480   0.473   0.442        0.442   0.529   0.525   0.536   0.571   [59, 61, 42, 40]
   5      1.000   0.000   0.000   0.000   0.000        0.000   1.000   1.000   1.000   1.000   [61, 39, 47, 46]
   6      0.961   0.361   0.188   0.158   0.155        0.143   0.610   0.887   0.955   0.959   [38, 14, 30, 15]
   7      0.961   0.449   0.056   0.043   0.039        0.037   0.552   0.945   0.956   0.959   [60, 13, 16, 18]</pre>
</details>

##### Question - what do the seven models that learned the task have in common?

<details>
<summary>Answer</summary>

A handful of channels decides, out of 64. One is enough in seeds 1, 2 and 5, two in seeds 3 and 7, two or three in seed 6, and about four in seed 0.
Turn this handful around, and the model does as badly as if you'd turned its whole memory around. Turn all the other channels around, 60 or more of them, and it does as well as if you'd touched nothing. In seed 4, which never learned the task, there's no such group.

In seed 6, the channel with the number that follows the parity on 99% of the positions comes only third. Two others do more, and you'd have missed them by looking for the best probe.

Why don't all orange curves go down to 0? A model that makes mistakes of its own turns those around, too, and a mistake turned around is a right answer. Seed 1 is right on 92% untouched, and on 7% when its whole memory is turned around.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Choose a model, some of its numbers, a token and a factor, and see what happens to the answers. A few suggestions:

- edit only number 489, the runner-up, or numbers 488 and 489 together;
- turn channel 61 around at another token, early or late in the string;
- take seed 0, whose table row looks different, and flip two channels at once;
- take the plain Mamba (`plain_models[5]`) and look at the first ten positions after the edit. Does it matter what you do to its memory?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PLAY_MODEL = signed_models[5]
PLAY_NUMBERS = [489]  # or in_channel(61), or in_channel(61) + in_channel(3)
PLAY_POSITION = 32
PLAY_FACTOR = -1.0

edited = answers_after_edit(PLAY_MODEL, tokens, PLAY_POSITION, PLAY_NUMBERS, PLAY_FACTOR) == parity
untouched = answers_after_edit(PLAY_MODEL, tokens, PLAY_POSITION, [], PLAY_FACTOR) == parity
for name, right in {"untouched": untouched, "edited": edited}.items():
    print(f"{name:<10} before {right[:, :PLAY_POSITION].float().mean():.3f}   the next ten {right[:, PLAY_POSITION : PLAY_POSITION + 10].float().mean():.3f}   to the end {right[:, PLAY_POSITION:].float().mean():.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">untouched  before 1.000   the next ten 1.000   to the end 1.000
edited     before 1.000   the next ten 1.000   to the end 1.000</pre>

Why does the flip of number 489 leave no trace, when it holds the parity nearly as well as 488? Compare the sizes of the two in the figure with the traces.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- Turn the signs of one channel around at one token, and nearly every later answer is wrong. Turn all the other signs around, and nothing happens.
- Wrong, not random: the model keeps counting from the wrong start. In a single block, no update ever looks at the memory, so the model can't notice.
- Read a result against what was bound to happen. That a flipped memory stays flipped follows from the recurrence. That *this* sign decides the answer doesn't.
- The sign decides which answer you get, and the size how safe it is.
- In all seven models that learned the task, one to four of the 64 channels decide the answer. The channel from which *you* can read the parity best isn't always among the ones the *model* relies on most.

So for parity, the switch story holds in all seven models that learned the task, with two corrections: it can take a few channels, and their size matters, too. But parity is a harsh task: a single slip can never be corrected, as no later token says anything about the past. Are other state-tracking tasks like that?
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
bracket_seeds = {"Mamba": [0, 1, 2, 3], "Transformer": [0]}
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">string               ((())()()()(()()()))()((()))((())())((()))((()()))()()((()()))(()(())(()))((()))()()()()()()()((
true state           123212121212323232101012321012321210123210123232101010123232101212321232101232101010101010101012
Mamba, seed 0        ................................................................................................
Transformer, seed 0  .......................XXXX.XXXXXXX.XXXXX.XXXXXXX.X.X.XXXXXXX.XXXXXXXXXXX.XXXXX.X.X.X.X.X.X.X.XX</pre>
</details>

You've just trained four plain Mambas and a small Transformer on 16 brackets. The Transformer is built like the one in 1.1 and has about as many parameters as a Mamba. On this string, the plain Mamba seems to do well.

##### Question - how could you tell a model that remembers the depth from one that only looks at the last few brackets?

Cover the depths in the printed string and look at the brackets alone. Are there places where you can tell the depth without knowing what came before? Then think of two experiments that would tell the two kinds of model apart. (Don't read on before you have at least one.)

<details>
<summary>Answer</summary>

Three opening brackets in a row can only end at depth 3, and three closing ones only at depth 0. After `(((` or `)))` you know everything, whatever happened earlier, and from there you can count along until the next such place.
There's more: every token changes the depth by one, so after an even number of tokens the depth is even.

Two experiments:

1. Write the best rule that sees only the last few tokens. A model that remembers has to beat it.
2. Give the model a wrong memory in the middle of the string. A model that needs what it read at the beginning will stay wrong. A model that lives off the last few tokens will soon be right again.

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

Which numbers do you need to know about a combination before you can name its most common state? Collect them for all combinations in one table of shape `(combinations, num_states)`. A loop over the states is fast enough.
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
          Mamba                      0.505
          signed Mamba               0.780  0.836  0.973  0.990  0.555  1.000  0.937  0.903
          Transformer                0.505
brackets  rule on the last 4 tokens  0.916
          Mamba                      0.989  0.685  0.820  0.753
          Transformer                0.166</pre>
</details>

##### Question - which of these models would you say remembers the depth?

<details>
<summary>Answer</summary>

**On parity**, a rule without a memory guesses (0.50), and so do the plain Mamba and the Transformer. Whoever is above that line at the end of the string has remembered something.

**On brackets**, the rule is right 91.6% of the time, at any length, and it remembers nothing at all.
Without the black line, you'd look at accuracies of 0.7 to 0.99 at six times the training length and conclude that these models track the depth quite well. But three of the four are *worse* than a lookup table on four tokens.
Only one is clearly above it (0.989). This one uses more than the last four tokens.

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

This memory is as good as any: it has the right size and comes from the same model at the same position. It just belongs to a different past.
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
You have what you need: the swap is an edit like any other, and you've worked out what becomes of an edit.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

bracket_model = bracket_models["Mamba"][0]  # the plain Mamba that did best on long bracket strings
cases = {
    "signed Mamba on parity": (subject, tokens, parity, utils.GREEN),
    "plain Mamba on brackets": (bracket_model, brackets, depths, utils.BLUE),
}
steps_after = (0, 1, 4, 8, 16, 32, 48, 63)
swapped_curves = {}
print(f"{'tokens since the swap':<36}" + "".join(f"{step:>7}" for step in steps_after))
for name, (model, strings, states, color) in cases.items():
    a_1, b_1 = model.memory_updates(strings)
    own = run_memory(a_1, b_1)[:, POSITION]
    error = own.roll(1, dims=0) - own  # the stranger's memory minus the string's own
    later_error = t.cat([error[:, None], error[:, None] * a_1[:, POSITION + 1 :].cumprod(dim=1)], dim=1)  # from your derivation
    answers = answers_with_strangers_memory(model, strings, POSITION)
    results = {
        "right answers": (answers == states).float().mean(0)[POSITION:],
        "same answer as without the swap": (answers == model(strings).argmax(-1)).float().mean(0)[POSITION:],
        "size of the error, share left": later_error.norm(dim=-1).mean(0) / error.norm(dim=-1).mean(),
    }
    print(name)
    for label, values in results.items():
        print(f"  {label:<34}" + "".join(f"{values[step]:>7.3f}" for step in steps_after))
    swapped_curves[name] = ((answers == states).float().mean(0), color)
utils.plot_healing(swapped_curves, POSITION)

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">tokens since the swap                     0      1      4      8     16     32     48     63
signed Mamba on parity
  right answers                       0.488  0.488  0.488  0.488  0.488  0.488  0.488  0.488
  same answer as without the swap     0.488  0.488  0.488  0.488  0.488  0.488  0.488  0.488
  size of the error, share left       1.000  0.950  0.876  0.823  0.739  0.612  0.508  0.429
plain Mamba on brackets
  right answers                       0.395  0.506  0.590  0.613  0.697  0.816  0.932  0.998
  same answer as without the swap     0.398  0.506  0.592  0.613  0.703  0.830  0.932  1.000
  size of the error, share left       1.000  0.197  0.070  0.042  0.023  0.010  0.005  0.003</pre>
</details>

##### Question - why does one curve recover, and the other never?

<details>
<summary>Answer</summary>

**On parity, nothing heals.** Right after the swap, 49% of the answers are right, because about half of the strings happened to get the memory of a string with the same parity. 63 tokens later it's the same 49%.
The error in the memory has shrunk to 43%, but so has everything else that was in there. The sign is still the stranger's, and nothing in the string can tell the model.

**On brackets, the model forgets.** All its multipliers lie between 0 and 1, so the error fades, just as you derived: after 63 tokens, 0.3% of it is left. By then the model gives the same answer as without the swap in every string.
It looks like a recovery, but nothing was noticed or repaired. The stranger's past was forgotten, as the model forgets every past.

Why are the answers then right? Because this task can be done with a memory that fades: the last few dozen brackets give the depth away. No stretch of recent bits gives the parity away, so a model that forgets can't track it.

(It takes the model much longer than four tokens, though: after four, 59% of its answers are right, while the rule would be back at 92%. The zigzag has a simple reason, too.
An even number of tokens after the swap, the true depth is 1 or 3, after an odd number it's 0 or 2, and the model finds one of these pairs harder than the other.)

So there are two kinds of state-tracking tasks. In one, the recent tokens contain the answer. In the other, everything depends on never slipping. A high score on the first kind says little about the second.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- Before you call a score "memory", look up what a rule without a memory gets. On our brackets, the last four tokens are enough for 92%, and three of four Mambas do worse than that at the end of long strings.
- Give a model a stranger's memory, and you see what it needs from the past. On parity, the wrong past stays forever. On brackets, the plain Mamba forgets it within a few dozen tokens.
- To forget and to recover are the same thing in a model whose updates never look at the memory. It helps only where the recent tokens contain the answer.

## What you've shown, and how

| Claim | Your experiment | The control that could have failed | Where it stops |
|---|---|---|---|
| A signed Mamba can learn parity, a plain one doesn't | your proof, and accuracy at every position | same training, only the range of the multipliers differs | one plain model; 1 of 8 signed ones failed too |
| The parity can be read from one channel | a detector that allows for a delay | plain Mamba, untrained model, parities of other strings | says nothing yet about whether the model uses it |
| The model answers from this channel | keep one number, remove one channel | each of the other numbers alone | removing numbers doesn't show what about them matters |
| Its **sign** decides the answer | turn the channel around at one token, with the whole memory in place | the same edit on the other 504 numbers, on every other channel, and on random numbers | one model in detail; one to four channels in the other six that learned the task |
| Its size is the safety margin | multiply the channel by other factors | the same factors on the other 504 | one model, one token |
| Bracket scores can look good without a memory | a rule on the last four tokens | the same rule on parity | brackets with a depth of at most 3 |
| A plain Mamba "recovers" by forgetting | the memory of a stranger, and what's left of the error | the same swap on parity | the best of our four models |

This is a toy: 512 numbers, one layer, two tokens. A trained language model like the Mamba-130M you opened in 5.3 has multipliers in (0, 1), so it can't hold a parity in this way.
What carries over is the method. Find a candidate, check that the model can answer from it, make the smallest edit that should matter, and give the same edit to everything that shouldn't. Then ask which part of the result could have come out differently.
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
## Q1. Twice &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** You turned channel 61 around after the token at position 32, with the whole memory in place.

**This question changes.** You turn it around after position 32 *and* once more after position 64.

```diff
- for position in [32]:
+ for position in [32, 64]:
      a[:, position, channel_61] *= -1
      b[:, position, channel_61] *= -1
```

The share of **wrong** answers after position 64 is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.4 | 0.4 to 0.6 | 0.6 to 0.95 | 0.95 or more |

## Q2. Four runs &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 6 points

**From the lesson.** One edit at position 32, and the model reads on to the end of the string.

**This question changes.** Compare four other runs:

```diff
- answers_after_edit(subject, tokens, 32, channel_61)
+ A: the same model and strings, but channel 61 is turned around after EVERY token from position 32 on
+ B: the same model and strings, but all 512 numbers are multiplied by -3, once, after position 32
+ C: the plain Mamba on brackets (seed 0), all 512 numbers turned around, once, after position 32
+ D: the signed Mamba, no edit of the memory. You change one bit of every string, the one at position 32,
+    and still compare with the parities of the original string
```

**Rank A, B, C and D** by the share of right answers on tokens 81 to 96, lowest first, for example `A < B = C < D`. Use `=` for two runs within 0.1 of each other.

## Q3. Counting in threes &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Signed Mambas learn to count 1s modulo 2 on strings of 16 bits.

**This question changes.** You train two signed Mambas to count them modulo 3, with the same strings, steps and model size. Both get more than 98% of the answers right on strings of 16 bits.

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
        "Q2": Ranking("B = D < A < C"),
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
<summary>Reveal - Q1: twice</summary>

After position 64, **0.1%** of the answers are wrong. Between the two edits, all of them are.

**Answer: a.**

**The mental model.** The first edit inverts every later answer, the second inverts them once more. Two mistakes cancel, just as two 1s do. That's what it means for the answer to sit in a sign: the edit isn't damage, it's one additional 1.
If you chose e, you expected the second edit to do nothing new. If you chose c, you may have thought that two disturbances are worse than one.
</details>

<details>
<summary>Reveal - Q2: four runs</summary>

B: 0.000, D: 0.001, A: 0.499, C: 0.903.

**Answer: B = D < A < C.**

**The mental model.** Every edit of the sign counts like one more 1 in the string.
- D really adds a 1 or takes one away, and B does the same to the memory: the sign decides, the 504 other numbers have no say, and three times the size only makes the wrong answer safer. Both leave every later answer inverted.
- A turns the memory around at every token. After an odd number of turns all answers are wrong, after an even number all are right: `XX` never appears, it's wrong, right, wrong, right. That makes one half, but the model isn't guessing on a single string.
- C is the model that forgets. Its multipliers lie between 0 and 1, so the turned memory fades and most answers come back.

If you had A lowest, you took more edits for more damage. If you had C near B, you may have expected every model to be stuck with a wrong memory. That needs multipliers close to ±1.
</details>

<details>
<summary>Reveal - Q3: counting in threes</summary>

**0.336** on average, which is guessing among three. On 16 bits, both are right more than 98% of the time.

**Answer: b.**

**The mental model.** A multiplier of −1 gives you a memory with *two* states: apply it twice and you're back. To count in threes, you need something that is back after three steps, and no real number other than 1 has that property ($a^3=1$).
The argument from Part 1, with a sign that flips at every 1, is made for two. Grazzi et al. prove that real multipliers, positive or negative, can't count modulo 3 for strings of any length. These models learned short strings some other way. The Bonus builds a memory that can do it.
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

- **Q1, Q2:** an edit of the sign counts like one more 1, unless the model forgets it (Part 3, and the swap in Part 4).
- **Q3:** what a negative multiplier can do, and what it can't (Part 1).
- **Q4:** a memory that leaks and a memory that's wrong are two different failures (Part 2, the size of the multiplier).
- **Q5:** a task is only a test of memory if the later tokens don't give the answer away (Part 4).

If you missed Q1 or Q2, go back to the figure of the turned signs, and to your derivation below it. If you missed Q5, ask yourself which tokens in the string tell the model something that it could have forgotten.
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
ORDER = "ABCD"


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


def turned_around(model: nn.Module, strings: Tensor, numbers: Sequence[int], positions: Sequence[int]) -> Tensor:
    """The model's answers when the memory of `numbers` is turned around after each of the `positions`."""
    a, b = model.memory_updates(strings)
    for position in positions:
        a[:, position, numbers] *= -1
        b[:, position, numbers] *= -1
    return model.logits_from_memory(strings, run_memory(a, b)).argmax(-1)


mod_3_models = trained_trackers("count mod 3", "signed Mamba", mod_3_strings, num_states=3, seeds=range(2))


def quiz_runs(seed: int) -> dict[str, float]:
    """All quiz runs on test strings drawn with `seed`."""
    share = lambda right: right.float().mean().item()
    bits, odd = parity_strings(512, 96, seed)
    channel, everything = in_channel(CHANNEL), range(memory.shape[-1])
    out = {"Q1": share((turned_around(subject, bits, channel, [32, 64]) != odd)[:, 65:])}
    out["Q2 A"] = share((turned_around(subject, bits, channel, range(32, 96)) == odd)[:, 80:])
    out["Q2 B"] = share((answers_after_edit(subject, bits, 32, everything, factor=-3.0) == odd)[:, 80:])
    strings, levels = bracket_strings(512, 96, seed)
    out["Q2 C"] = share((turned_around(bracket_model, strings, everything, [32]) == levels)[:, 80:])
    changed = bits.clone()
    changed[:, 32] = 1 - changed[:, 32]
    out["Q2 D"] = share((subject(changed).argmax(-1) == odd)[:, 80:])

    threes, short = mod_3_strings(512, 96, seed), mod_3_strings(512, 16, seed)
    out["Q3 on 16 bits"] = min(share(position_accuracy(model, *short)) for model in mod_3_models.values())
    out["Q3"] = sum(share(position_accuracy(model, *threes)[80:]) for model in mod_3_models.values()) / len(mod_3_models)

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
    print(f"{name:<18}" + "  ".join(f"{run[name]:.3f}" for run in by_seed))
shown = [name for name in by_seed[0] if name.startswith("Q")]
utils.plot_quiz_runs({name: by_seed[0][name] for name in shown}, "Every quiz run (test strings of seed 2)")

for run in by_seed:  # the written key must still be what these runs give
    for question, edges in EDGES.items():
        assert "abcde"[bisect_right(edges, run[question])] == quiz.questions[question].key, f"{question} has drifted"
    ranking = Ranking.from_values({name: run[f"Q2 {name}"] for name in ORDER}, eps=0.1)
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

One bar per run, on the test strings of seed 2. For Q1 the bar is the share of *wrong* answers, everywhere else it's the share of right ones.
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

- **What does seed 0 do?** About four channels share the decision. Does each of them follow the parity by itself, or do they need each other? Let the model answer from one, two and three of them alone.
- **When does training find the switch?** One of our eight signed models never did. Follow the best number's agreement during training. Does it rise slowly, or does it snap into place?
- **Can training repair the leak?** Train on strings of 64 bits instead of 16 and look at the size of the multiplier.
- **Trained rotations.** Give the block complex multipliers and train it to count modulo 3. Do you find a number that turns by 120 degrees?
- **Give the Transformer a fair chance.** We suspected its position code. In training, let every string start at a random position between 0 and 80, so that no position is new to it later. In a quick try of ours that helped, but it didn't get the model to the end of the string. What else is new to it on long strings?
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
