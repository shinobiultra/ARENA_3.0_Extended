# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {
        "title": "One string, three questions",
        "icon": "1-circle-fill",
        "subtitle": "(20%)"
    },
    {
        "title": "Equal steps or equal loss?",
        "icon": "2-circle-fill",
        "subtitle": "(15%)"
    },
    {
        "title": "Learning without a clock",
        "icon": "3-circle-fill",
        "subtitle": "(20%)"
    },
    {
        "title": "A rule or a table?",
        "icon": "4-circle-fill",
        "subtitle": "(25%)"
    },
    {
        "title": "Held-out Quiz",
        "icon": "bullseye",
        "subtitle": "(20%)"
    },
    {
        "title": "Bonus",
        "icon": "star",
        "subtitle": ""
    }
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [17.4] Training Dynamics Across Architectures
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-12.png" width="350">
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
`c a g D b h e f a c`

What is the **first** letter? What is the **last** letter? Which letter is the **capital**?

You need a second for all three. Now we give strings like this one to four small networks: an MLP, a convolutional network, a recurrent network and a transformer. They have the same number of parameters, they start from random weights, and they are trained on all three questions at once. Which question does each of them learn first?

* Perhaps the questions decide. One of them is easier, and every network learns that one first.
* Perhaps the architecture decides, and each kind of network has its own order.
* Perhaps it is luck, and the same network learns in another order when it starts from other random weights.

There is a second question behind the first. When two networks both name the capital correctly, have they learned the same thing?

People ask this about large models too. "This architecture learns grammar earlier", "that one learns to copy faster". Such a sentence compares two learning curves, and there is more than one way to put two curves next to each other. We'll use a toy that trains in seconds, so you can try the different ways and break them.

In this section you will:

* build the strings, and a score for each of the three questions
* train four architectures from five random starts each, and bet on the order
* compare networks at the same step and at the same loss, and find out what each comparison can and can't tell you
* draw learning without a time axis, and check your picture with other learning rates and other sizes
* design a test that tells a learned rule from a memorised table, with a control
* change one part of one network and see what follows from it

Plan for about 2½ hours with the quiz. Nothing is downloaded. All trainings together take about @@RUNTIME@@ on a GPU. A CPU works too, but the recurrent network will make you wait.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [17.1] Grokking and Checkpoint Archaeology on Modular Addition and [11.1] PCA, SVD and Geometry Controls.

From 17.1 you need the idea of measuring a network again and again while it trains. If attention is new to you, do [1.1 Transformers from Scratch](../../../chapter1_transformer_interp/exercises/part1_transformer_from_scratch/1.1_Transformer_from_Scratch_exercises.ipynb) first. Convolutions are built in [0.2 CNNs & ResNets](../../../chapter0_fundamentals/exercises/part2_cnns/0.2_CNNs_&_ResNets_exercises.ipynb).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ One string, three questions

You build the task, bet on the order, and watch four networks learn.

> ##### Learning Objectives
>
> - Implement the strings and their three answers.
> - Implement a loss and an accuracy for each question separately.
> - Compare the learning curves of four architectures over five random starts.

### 2️⃣ Equal steps or equal loss?

A friend sends you three networks. Two of them have the same architecture. Can you tell which two?

> ##### Learning Objectives
>
> - Implement a comparison at equal loss.
> - Compare it with a comparison at equal steps, on networks where you know the truth.
> - Understand what networks with equal loss can still disagree about.

### 3️⃣ Learning without a clock

You remove the time axis and draw one question against another.

> ##### Learning Objectives
>
> - Derive which results are certain before any training.
> - Implement a measure of order that doesn't depend on speed.
> - Measure how much of the order comes from the architecture, the random start and the learning rate.

### 4️⃣ A rule or a table?

You find out what the networks have learned when they name the capital.

> ##### Learning Objectives
>
> - Design a set of strings to keep out of training.
> - Implement the experiment and the control that could prove it wrong.
> - Change one part of a network to test an explanation.

### 🎯 Held-out Quiz

Predict what five changed networks and data sets will do, before you run them.

> ##### Learning Objectives
>
> - Use the wiring of a network to predict what it learns, and what it can't.

### ☆ Bonus

Open questions, the limits of this toy, and trained models where the same questions were asked.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Use the repository environment. A GPU helps but isn't needed.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import sys
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import torch as t
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, stack_module_state, vmap

device = t.device("cuda" if t.cuda.is_available() else "cpu")

chapter = "chapter17_training_dynamics"
section = "part4_cross_architecture_dynamics"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part4_cross_architecture_dynamics.tests as tests
import part4_cross_architecture_dynamics.utils as utils

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ One string, three questions
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A string has ten letters from `a` to `h`. Exactly one of them is a capital, and it never stands at either end. So no question gives away the answer to another one: if you know the first letter, you still know nothing about the capital.

We write the small letters `a` to `h` as the tokens 0 to 7, and the capitals `A` to `H` as the tokens 8 to 15. The answer to each question is a letter from 0 to 7. For `c a g D b h e f a c` the three answers are `c`, `c` and `d`, or 2, 2 and 3. A network that knows nothing is right once in eight times.

There is one more token, a blank `_`. Only the quiz uses it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

N_LETTERS = 8
LENGTH = 10
BLANK = 2 * N_LETTERS
N_TOKENS = 2 * N_LETTERS + 1
QUESTIONS = ["FIRST", "LAST", "CAPITAL"]


def to_text(tokens):
    """Write a row of tokens as letters."""
    return " ".join("abcdefghABCDEFGH_"[i] for i in tokens.tolist())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ask_three`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

You get small letters and the place where the capital should stand. Return the tokens, with that one letter turned into a capital, and the three answers.

* `letters` has shape `(..., 10)` with numbers from 0 to 7.
* `place` has shape `(...)` with numbers from 1 to 8. Places are counted from 0, so these are the eight middle places.
* `tokens` has the shape of `letters`. `answers` has shape `(..., 3)`, in the order FIRST, LAST, CAPITAL.

There can be any number of dimensions in front, because later we'll make one batch per network. Don't change `letters` itself.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ask_three(letters, place):
    """Turn the letter at `place` into a capital. Return the tokens and the three answers."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    place = place[..., None]
    capital = letters.gather(-1, place)
    tokens = letters.scatter(-1, place, capital + N_LETTERS)
    answers = t.cat([letters[..., :1], letters[..., -1:], capital], -1)
    return tokens, answers
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ask_three(ask_three)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`gather` reads one entry per row along the last dimension, and `scatter` writes one. Both want an index with the same number of dimensions as `letters`. How do you give `place` that extra dimension?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here is the sampler. It picks a place and a letter for the capital from a table of 8 places × 8 letters. For now every pair is allowed. In Part 4 you'll forbid some of them.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

ALL_PAIRS = t.ones(LENGTH - 2, N_LETTERS, dtype=t.bool)


def sample_strings(shape, generator, pairs=ALL_PAIRS):
    """Random strings. `pairs[p, l]` says whether letter l may be the capital at the middle place p + 1."""
    letters = t.randint(0, N_LETTERS, (*shape, LENGTH), generator=generator, device=device)
    allowed = pairs.to(device).nonzero()
    chosen = allowed[t.randint(0, len(allowed), shape, generator=generator, device=device)]
    place, capital = chosen[..., 0] + 1, chosen[..., 1]
    letters = letters.scatter(-1, place[..., None], capital[..., None])
    return ask_three(letters, place)


if MAIN:
    tokens, answers = sample_strings((4,), t.Generator(device).manual_seed(1))
    for row, answer in zip(tokens, answers):
        print(to_text(row), "  ->  ", dict(zip(QUESTIONS, to_text(answer).split())))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_STRINGS</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Four networks

All four turn each token into a vector and end in 24 numbers: for each of the three questions, one score for each of the eight letters. In between, they are wired very differently.

| network | how it reads the string |
|---|---|
| **MLP** | glues the ten letter vectors into one long vector. Every place has its own weights. |
| **CNN** | slides the same small filters along the string, twice. Then it keeps only the largest value of every feature, wherever that was ("max-pooling"). |
| **GRU** | reads from left to right and updates a memory after each letter, with the same weights each time. It answers from the last memory. |
| **Transformer** | adds a place vector to every letter vector. An extra "read" position collects what it needs with attention, and answers. |

The GRU (gated recurrent unit) is a recurrent network with two gates, numbers between 0 and 1. `keep` says how much of the memory is replaced at this letter, and `reset` says how much of the old memory the new content may use. You don't have to know more about it.

Read the code before you go on. You'll bet on these networks in a minute.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def as_answers(x):
    """(..., 24) -> (..., 3 questions, 8 letters)"""
    return x.unflatten(-1, (len(QUESTIONS), N_LETTERS))


class MLP(nn.Module):
    def __init__(self, width=82, d=16):
        super().__init__()
        self.embed = nn.Embedding(N_TOKENS, d)
        self.layers = nn.Sequential(
            nn.Linear(LENGTH * d, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 24)
        )

    def forward(self, tokens):
        return as_answers(self.layers(self.embed(tokens).flatten(-2)))


class CNN(nn.Module):
    def __init__(self, width=74, d=16, kernel=3):
        super().__init__()
        self.embed = nn.Embedding(N_TOKENS, d)
        self.conv1 = nn.Conv1d(d, width, kernel, padding="same")
        self.conv2 = nn.Conv1d(width, width, kernel, padding="same")
        self.readout = nn.Linear(width, 24)

    def features(self, tokens):
        """(batch, places) -> (batch, width, places)"""
        x = self.embed(tokens).transpose(-1, -2)
        return self.conv2(self.conv1(x).relu()).relu()

    def forward(self, tokens):
        return as_answers(self.readout(self.features(tokens).amax(-1)))


class GRU(nn.Module):
    def __init__(self, width=74, d=16):
        super().__init__()
        self.width = width
        self.embed = nn.Embedding(N_TOKENS, d)
        self.gates = nn.Linear(d + width, 2 * width)
        self.content = nn.Linear(d + width, width)
        self.readout = nn.Linear(width, 24)

    def forward(self, tokens):
        letters = self.embed(tokens)
        memory = letters.new_zeros(*tokens.shape[:-1], self.width)
        for place in range(tokens.shape[-1]):
            letter = letters[..., place, :]
            replace, reset = self.gates(t.cat([letter, memory], -1)).sigmoid().chunk(2, -1)
            new = self.content(t.cat([letter, reset * memory], -1)).tanh()
            memory = (1 - replace) * memory + replace * new
        return as_answers(self.readout(memory))


class Block(nn.Module):
    """One transformer block without a causal mask: every position can look at every other."""

    def __init__(self, d, heads, hidden):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, d))

    def forward(self, x):
        q, k, v = (a.unflatten(-1, (self.heads, -1)).transpose(-2, -3) for a in self.qkv(self.norm1(x)).chunk(3, -1))
        pattern = (q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5).softmax(-1)
        x = x + self.out((pattern @ v).transpose(-2, -3).flatten(-2))
        return x + self.mlp(self.norm2(x))


class Transformer(nn.Module):
    def __init__(self, d=36, heads=4, hidden=64, layers=2, use_places=True):
        super().__init__()
        self.use_places = use_places
        self.embed = nn.Embedding(N_TOKENS, d)
        self.read = nn.Parameter(t.randn(d))
        self.places = nn.Parameter(t.randn(LENGTH + 1, d))
        self.blocks = nn.Sequential(*[Block(d, heads, hidden) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.readout = nn.Linear(d, 24)

    def forward(self, tokens):
        letters = self.embed(tokens)
        x = t.cat([letters, self.read.expand(*tokens.shape[:-1], 1, -1)], -2)
        if self.use_places:
            x = x + self.places
        return as_answers(self.readout(self.norm(self.blocks(x))[..., -1, :]))


NETWORKS = {"MLP": MLP, "CNN": CNN, "GRU": GRU, "Transformer": Transformer}


def count_parameters(net):
    return sum(p.numel() for p in net.parameters())


if MAIN:
    for name, make_net in NETWORKS.items():
        print(f"{name:<12} {count_parameters(make_net()):,} parameters")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_PARAMETERS</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `score_questions`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

One loss for everything would hide what we want to see. Return the cross-entropy loss and the accuracy **for each question**, averaged over the strings.

* `logits` has shape `(..., strings, 3, 8)`. The dimensions in front stand for different networks.
* `answers` has shape `(strings, 3)`. All networks read the same strings.
* Both results have shape `(..., 3)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def score_questions(logits, answers):
    """Mean cross-entropy (in nats) and accuracy for each question."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    target = answers.expand(logits.shape[:-1])
    log_probs = logits.log_softmax(-1).gather(-1, target[..., None]).squeeze(-1)
    accuracy = (logits.argmax(-1) == target).float()
    return -log_probs.mean(-2), accuracy.mean(-2)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_score_questions(score_questions)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

After `log_softmax` over the letters, you need one number per string and question: the log probability of the right letter. Which dimension do you average over at the end, and which one must survive?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### The training loop

This is the loop from chapter 0, with one trick. A single run tells you little, so we train five random starts of each network **at the same time**. `stack_module_state` puts the weights of five networks into one tensor with an extra dimension in front, and `vmap` runs the network once for each entry of that dimension. Each start has its own weights and its own training strings. When we say **start 3**, we mean both.

Fresh strings are drawn at every step, so nothing can be learned by heart from repeated examples. Every 5 steps (later every 20) all five networks answer the same 1,000 new strings. A run stops once every start answers more than 99% of each question correctly.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train(make_net, lr=1e-3, steps=2000, pairs=ALL_PAIRS, test_pairs=None, seeds=5, batch_size=128, change=None):
    """
    Train `seeds` networks side by side with Adam on the mean loss of the three questions.

    pairs:       table of (place, letter) pairs the capital may take in training and on the usual test strings
    test_pairs:  another table. If given, the networks are also tested on strings with these pairs
    change:      a function applied to the tokens before the network reads them (used in the quiz)

    Returns a run with `steps` (times,), `loss` and `accuracy` (seeds, times, 3), `unseen_accuracy` (the same, on
    `test_pairs`), and `example`: the answers of start 0 to the first test string at every measurement (times, 3).
    """
    change = change or (lambda tokens: tokens)
    nets = []
    for seed in range(seeds):
        t.manual_seed(seed)
        nets.append(make_net().to(device))
    params, _ = stack_module_state(nets)
    params = {name: p.detach().requires_grad_() for name, p in params.items()}
    skeleton = make_net().to("meta")  # the wiring without weights
    run_one = lambda p, tokens: functional_call(skeleton, p, (tokens,))
    each_its_own, all_the_same = vmap(run_one), vmap(run_one, in_dims=(0, None))

    test, test_answers = sample_strings((1000,), t.Generator(device).manual_seed(10_000), pairs)
    test = change(test)
    if test_pairs is not None:
        unseen, unseen_answers = sample_strings((1000,), t.Generator(device).manual_seed(20_000), test_pairs)
        unseen = change(unseen)
    generator = t.Generator(device).manual_seed(30_000)
    optimizer = t.optim.Adam(params.values(), lr=lr)
    run = SimpleNamespace(steps=[], loss=[], accuracy=[], unseen_accuracy=[], example=[], example_string=test[0].cpu())

    for step in range(steps + 1):
        if step % (5 if step < 200 else 20) == 0:
            with t.no_grad():
                logits = all_the_same(params, test)
                loss, accuracy = score_questions(logits, test_answers)
                if test_pairs is not None:
                    run.unseen_accuracy.append(score_questions(all_the_same(params, unseen), unseen_answers)[1].cpu())
            run.steps.append(step)
            run.loss.append(loss.cpu())
            run.accuracy.append(accuracy.cpu())
            run.example.append(logits[0, 0].argmax(-1).cpu())
            if accuracy.min() > 0.99:
                break
        tokens, answers = sample_strings((seeds, batch_size), generator, pairs)
        logits = each_its_own(params, change(tokens))
        # Mean over strings and questions, summed over the networks, so that no network feels the others.
        F.cross_entropy(logits.flatten(0, 2), answers.flatten()).mul(seeds).backward()
        optimizer.step()
        optimizer.zero_grad()

    run.steps, run.example = t.tensor(run.steps), t.stack(run.example)
    for key in ("loss", "accuracy", "unseen_accuracy"):
        setattr(run, key, t.stack(getattr(run, key), 1) if getattr(run, key) else None)
    return run

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** write down, for each of the four networks, in which order it will learn FIRST, LAST and CAPITAL. You may write "together". Use what you know about the wiring. Which network are you least sure about?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

STANDARD = 1e-3
runs = {(name, STANDARD): train(make_net) for name, make_net in NETWORKS.items()}
print("The first test string:", to_text(runs["MLP", STANDARD].example_string))
print("What start 0 answers after some steps, as FIRST LAST CAPITAL:\n")
print("step        " + "".join(f"{s:>8}" for s in (0, 20, 50, 100, 200, 1000)))
for (name, _), run in runs.items():
    said = [to_text(run.example[(run.steps <= s).sum() - 1]).replace(" ", "") for s in (0, 20, 50, 100, 200, 1000)]
    print(f"{name:<12}" + "".join(f"{x:>8}" for x in said))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_EXAMPLE</pre>

The networks that stop early keep their last answers in this table.

</details>

That was one string and one start per network. Now all 1,000 strings and all five starts.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_learning_curves({name: runs[name, STANDARD] for name in NETWORKS})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/learning_curves.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** which of the three opinions from the introduction survives this picture? Look at the thin lines as well, not only at the thick ones.

<details><summary>Answer</summary>

"One order for everybody" is out. The MLP learns the two ends first and the capital long after them. The GRU also learns LAST first and CAPITAL second, but it needs about @@GRUFIRST@@ steps for FIRST, which the MLP knows after about @@MLPFIRST@@. So the MLP and the GRU learn FIRST and CAPITAL in the opposite order, from the same kind of strings and with the same loss.

"The architecture decides" fits these two well. In the CNN and the transformer the thin lines spread and cross, so there the random start has a say too. We'll measure how much in Part 3.

</details>

## Summary of 1️⃣

The same three questions are learned in different orders. But look at how we said that: "after so many **steps**". Is a step the same thing for two different networks? That is the next question.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Equal steps or equal loss?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A friend trained three networks on our strings and stopped all three at step 60. Two of them have the **same architecture**. The friend used different learning rates, but forgot to say which.

The cell below trains every architecture at two more learning rates, one about three times smaller and one three times larger than before. The friend's three networks are among these runs.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SLOW, FAST = 3e-4, 3e-3
for name, make_net in NETWORKS.items():
    for lr in (SLOW, FAST):
        runs[name, lr] = train(make_net, lr=lr)


def at_step(run, step):
    """Accuracy of every start at the last measurement up to `step`, shape (seeds, 3)."""
    return run.accuracy[:, (run.steps <= step).sum() - 1]


print("Accuracy at step 60, mean of five starts\n")
utils.text_table([(f"network {x}", *at_step(runs[key], 60).mean(0)) for x, key in utils.MYSTERY.items()], QUESTIONS)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_MYSTERY</pre>

</details>

**Make a prediction first:** which two are the same architecture? Write down your guess and your reason. Then build the tool that answers it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `at_loss`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

A larger learning rate makes every step longer. So "step 60" isn't the same moment for two networks. The loss is a better place to meet: wait until each network has come down to the same loss, then look at what it knows.

* `loss` has shape `(seeds, times)`, the mean loss of the three questions.
* `accuracy` has shape `(seeds, times, 3)`.
* Return the accuracy of every start at the moment when its loss **first** reaches `level` or less, shape `(seeds, 3)`.

We only measured every few steps, so the loss will jump over the level. Draw a straight line between the last measurement above the level and the first one at or below it, and read the accuracy at the crossing. A start that never gets there gets NaN. You can assume that every run starts above the level.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def at_loss(loss, accuracy, level):
    """Accuracy (seeds, 3) of every start when its loss first reaches `level`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    result = t.full((len(loss), accuracy.shape[-1]), float("nan"))
    for start in range(len(loss)):
        reached = (loss[start] <= level).nonzero()
        if len(reached) == 0:
            continue
        after = int(reached[0])
        before = after - 1
        way = (loss[start, before] - level) / (loss[start, before] - loss[start, after])
        result[start] = accuracy[start, before] + way * (accuracy[start, after] - accuracy[start, before])
    return result
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_at_loss(at_loss)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Take one start at a time. Which two measurements lie around the first crossing? What share of the way from one loss to the other has been covered when the level is reached? The accuracy has covered the same share.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def known_at(key, level):
    return at_loss(runs[key].loss.mean(-1), runs[key].accuracy, level)


print("Accuracy when the loss reaches 1.0, mean of five starts\n")
utils.text_table([(f"network {x}", *known_at(key, 1.0).mean(0)) for x, key in utils.MYSTERY.items()], QUESTIONS)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_MYSTERY_LOSS</pre>

</details>

**Question:** which two are the same? And what went wrong at step 60?

<details><summary>Answer</summary>

A and B. Both are MLPs, with learning rates of 0.0003 and 0.003. C is a CNN with a learning rate of 0.001.

At step 60 the two MLPs look like different kinds of network, and each of them is closer to the CNN than to the other MLP. One has barely begun and the other one is almost finished. They follow the same road, but they aren't at the same point of it. At equal loss they agree on every question to within a few points, and the CNN stands out: it knows the capital.

This is a test you can always do. **If a change of the learning rate alone can produce a difference, that difference says nothing about the architecture.**

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Let's do it for all twelve runs. For each architecture we take the three learning rates and ask how far apart their accuracies are, once at step 60 and once at loss 1.0.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rates = (SLOW, STANDARD, FAST)
rows = []
for name in NETWORKS:
    steps = t.stack([at_step(runs[name, lr], 60).mean(0) for lr in rates])
    losses = t.stack([known_at((name, lr), 1.0).mean(0) for lr in rates])
    rows.append((name, (steps.max(0).values - steps.min(0).values).max(), (losses.max(0).values - losses.min(0).values).max()))
print("Largest gap in accuracy between the three learning rates, over the three questions\n")
utils.text_table(rows, ["at step 60", "at loss 1.0"], width=14)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_GAPS</pre>

</details>

At equal loss most of the effect of the learning rate is gone. So this is the fairer way to ask **what a network learns first**. Now use it on the four architectures.

**Make a prediction first:** we stop all four when their loss is 0.8. Will they know about the same things?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

LEVEL = 0.8
known = {name: known_at((name, STANDARD), LEVEL) for name in NETWORKS}
rows = [(name, *a.mean(0), a.mean()) for name, a in known.items()]
utils.text_table(rows, [*QUESTIONS, "mean of 3"])
utils.plot_same_loss(known, LEVEL)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/same_loss.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_SAME_LOSS</pre>

</details>

**Question:** compare the MLP and the GRU. What does their equal loss tell you, and what does it hide?

<details><summary>Answer</summary>

It tells you that both have the same distance to go. It hides what is missing. The MLP knows both ends and is right about the capital in only @@MLPCAP@@ of the strings. The GRU always knows the last letter and the capital, and it guesses the first letter. Even their mean accuracy is nearly the same.

The number itself is no accident. A network that answers two questions perfectly and only guesses the third one has a mean loss of $\ln(8)/3 \approx 0.69$, whichever question it is.

</details>

**One more question:** which claims can you *not* make from a comparison at equal loss?

<details><summary>Answer</summary>

You can't say which network is better at this moment, because you made them equal. If one is ahead on one question, it must be behind on another one. You also can't say which one is cheaper or faster. For that you need the axis we just threw away: steps, tokens, seconds or energy. And if one network never gets down to the level, there is nothing to compare.

</details>

## Summary of 2️⃣

Steps measure how long a network has been trained. They mix up the architecture with the learning rate. At equal loss the learning rate nearly drops out, and what remains is a difference in **what** has been learned. Two networks with the same loss can know very different things.

But "loss 0.8" is one moment that we picked. Can we look at the whole road at once?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Learning without a clock
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Take two questions, for example FIRST and CAPITAL. At every moment a network has an accuracy on each. Draw it as one point, with FIRST on the horizontal and CAPITAL on the vertical axis. While the network trains, the point moves from bottom left (it guesses both) to top right (it knows both).

```
CAPITAL
  1 |  ┌───────────●      ● knows both
    |  │  capital  ╱│
    |  │  first  ╱  │
    |  │       ╱    │
    |  │     ╱ first│
    |  │   ╱  letter│
    |  ● ╱   first  │
    |  └────────────┘
    └───────────────── FIRST
      1/8            1
```

A network that learns both together walks along the diagonal. One that learns the first letter first walks along the bottom and then climbs. Steps don't appear anywhere in this picture. A network that needs ten times as long for the same road draws the same line.

Before we draw it, let's find out which roads we know without any training.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - which ties are certain?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

No code here. Take **FIRST against LAST**. For three of the four networks, neither can be ahead of the other *on average over many random starts*. You can know this before you train anything.

1. Which three? For each of them, find a change of the starting weights that swaps the roles of the first and the last place, and gives another start that was just as likely.
2. Why does the argument fail for the fourth network?
3. Does the argument also say something about FIRST against CAPITAL?

<details><summary>Hint</summary>

Read every string backwards. Its first letter becomes its last. Are backwards strings any less likely than the original ones? Now, how would you have to move the weights of an MLP so that it treats a backwards string exactly as it treated the original?

</details>

<details><summary>Answer</summary>

A backwards string is as likely as the original one, and reading backwards swaps FIRST and LAST. So we only need to turn the network around as well.

* **MLP:** swap the block of first-layer weights for place 0 with the block for place 9, place 1 with place 8, and so on. All these weights are drawn independently from the same distribution, so the turned network is just as likely a start.
* **Transformer:** swap the place vectors in the same way. They are random too, and without a causal mask nothing else in the network knows about left and right.
* **CNN:** turn every filter around, left to right. The padding at the two ends is the same, and max-pooling doesn't care about order.
* **GRU:** there is nothing to turn. The first letter has to survive nine updates of the memory and the last letter none. That is part of the wiring and not of the random weights.

So if we find that the first three learn FIRST and LAST equally early on average, we have discovered nothing. It is a check of our measurement. A single start may still prefer one end.

For FIRST against CAPITAL there is no such swap, because the capital moves around and carries a mark. Here the result is open.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `lead`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

We want one number for the shape of a road. Wait until the **first of two questions is done**, which means an accuracy of at least 0.9. At that moment, how far behind is the other one?

Return `accuracy of a − accuracy of b` at the first measurement where at least one of the two is done, one number per start. It is large and positive if question `a` is done long before `b`, near 0 if they are learned together, and negative if `b` comes first. A start where neither is ever done gets NaN.

A network that only guesses the other question scores 0.9 − 1/8, so ±0.8 is about as far as this number can go.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def lead(accuracy, a, b, done=0.9):
    """accuracy (seeds, times, 3) -> accuracy of a minus accuracy of b when the first of them is done, (seeds,)"""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    is_done = accuracy[..., [a, b]].amax(-1) >= done
    moment = is_done.float().argmax(-1)  # the first True
    start = t.arange(len(accuracy))
    difference = accuracy[start, moment, a] - accuracy[start, moment, b]
    return t.where(is_done.any(-1), difference, float("nan"))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_lead(lead)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`argmax` on a row of zeros and ones returns the position of the first one. What does it return for a row of zeros, and how do you catch that case?

</details>

First the check from the last exercise, LAST against FIRST. Three of these rows should scatter around zero.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

FIRST, LAST, CAPITAL = 0, 1, 2


def print_leads(a, b, rates):
    rows = []
    for name in NETWORKS:
        for lr in rates:
            leads = lead(runs[name, lr].accuracy, a, b)
            rows.append((f"{name}, lr {lr:g}", *[f"{x:+.2f}" for x in leads], f"{leads.mean():+.2f}"))
    utils.text_table(rows, [*[f"start {s}" for s in range(5)], "mean"], width=9)


print("Lead of LAST over FIRST\n")
print_leads(LAST, FIRST, [STANDARD])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_ENDS</pre>

The GRU is as far to one side as the number can go. The other three have starts on both sides or close to zero, as they must.

</details>

Now the open question, FIRST against CAPITAL, at all three learning rates.

**Make a prediction first:** a learning rate that is ten times larger makes learning many times faster. Will it change the *road*? And will five starts of the same network walk the same road?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print("Lead of FIRST over CAPITAL\n")
print_leads(FIRST, CAPITAL, rates)
utils.plot_paths(runs)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/paths.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_LEADS</pre>

</details>

<details><summary>Help - how should I read this figure?</summary>

Each square is one architecture. A color is one random start, and it is drawn three times, once for each learning rate. A line along the bottom means "the first letter first". A line along the left side means "the capital first". The dotted diagonal is "both together", and the two dashed lines mark chance.

</details>

**Question:** what surprises you about lines of the same color?

<details><summary>Answer</summary>

They lie almost on top of each other. The largest learning rate is ten times the smallest, and the networks need very different numbers of steps, but each start keeps its own road. In the CNN and in the transformer the starts differ a lot from each other, and even these differences survive a change of the learning rate.

So the road isn't noise. It is set by the wiring **and** by the start. In the MLP and the GRU the wiring is so one-sided that all starts agree. In the CNN the start has a real say.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - same start or same rate?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

"Almost on top of each other" is an impression. Turn it into two numbers that can prove it wrong.

`leads` has shape `(rates, starts)`. Compare runs in pairs, and take the absolute difference of their leads:

1. **same start, other rate:** the mean over all pairs of runs that share the start and differ in the learning rate
2. **same rate, other start:** the mean over all pairs of runs that share the learning rate and differ in the start

If roads were only noise, both numbers would be about the same size. Use pairs and not "largest minus smallest": with five starts and three rates, the largest of five would win by its number alone.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def same_start_or_same_rate(leads):
    """leads (rates, starts) -> (mean difference for the same start, mean difference for the same rate)"""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    same_start = [(leads[i] - leads[j]).abs().mean() for i, j in combinations(range(leads.shape[0]), 2)]
    same_rate = [(leads[:, i] - leads[:, j]).abs().mean() for i, j in combinations(range(leads.shape[1]), 2)]
    return t.stack(same_start).mean(), t.stack(same_rate).mean()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_same_start_or_same_rate(same_start_or_same_rate)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`combinations(range(n), 2)` lists every pair once. What happens to your mean if you also count each run against itself?

</details>

We add one more control. Perhaps the order depends on the **size** of the networks. The next cell also trains each architecture with about three times as many parameters. We only need the moment when the first question is done, so 400 steps are enough.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

BIGGER = {
    "MLP": lambda: MLP(width=190),
    "CNN": lambda: CNN(width=135),
    "GRU": lambda: GRU(width=140),
    "Transformer": lambda: Transformer(d=64, hidden=112),
}
bigger_runs = {name: train(make_net, steps=400) for name, make_net in BIGGER.items()}

rows = []
for name in NETWORKS:
    leads = t.stack([lead(runs[name, lr].accuracy, FIRST, CAPITAL) for lr in rates])
    same_start, same_rate = same_start_or_same_rate(leads)
    big = lead(bigger_runs[name].accuracy, FIRST, CAPITAL)
    size = count_parameters(BIGGER[name]()) / count_parameters(NETWORKS[name]())
    rows.append((name, same_start, same_rate, f"{leads.mean():+.2f}", f"{big.mean():+.2f}", f"{size:.1f}x"))
print("Lead of FIRST over CAPITAL\n")
utils.text_table(rows, ["same start", "same rate", "mean lead", "bigger nets", "size"])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_SOURCES</pre>

</details>

**Question:** a paper says "CNNs learn marked letters before positions". What would you ask the authors, after this table?

<details><summary>Answer</summary>

@@CNNANSWER@@

</details>

## Summary of 3️⃣

Without the clock, a learning rate from 0.0003 to 0.003 hardly changes anything. What remains are two real sources of order: the wiring and the start. The MLP learns the first letter long before the capital. The GRU does the opposite. For the CNN and the transformer you need several starts before you say anything.

Now look back at the learning curves of Part 1. The MLP and the GRU learn CAPITAL at about the same step. The curves look almost the same. Have the two networks learned the same thing?
'''
