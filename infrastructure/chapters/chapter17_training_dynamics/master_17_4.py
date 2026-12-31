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

You need a second for all three. Now we give strings like this one to four small networks: an MLP, a convolutional
network, a recurrent network and a transformer. They have the same number of parameters, they start from random
weights, and they are trained on all three questions at once. Which question does each of them learn first?

* Perhaps the questions decide. One of them is easier, and every network learns that one first.
* Perhaps the architecture decides, and each kind of network has its own order.
* Perhaps it is luck, and the same network learns in another order when it starts from other random weights.

There is a second question behind the first. When two networks both name the capital correctly, have they learned the
same thing?

People ask this about large models too. "This architecture learns grammar earlier", "that one learns to copy faster".
Such a sentence compares two learning curves, and there is more than one way to put two curves next to each other.
We'll use a toy that trains in seconds, so you can try the different ways and break them.

In this section you will:

* build the strings, and a score for each of the three questions
* train four architectures from five random starts each, and bet on the order
* compare networks at the same step and at the same loss, and find out what each comparison can and can't tell you
* draw learning without a time axis, and check your picture with other learning rates and other sizes
* design a test that tells a learned rule from a memorised table, with a control
* change one part of one network and see what follows from it

Plan for about 2½ hours with the quiz. Nothing is downloaded. All trainings together take about 5 minutes on a GPU. A
CPU works too, but the recurrent network will make you wait.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [17.1] Grokking and Checkpoint Archaeology on Modular Addition and [11.1] PCA, SVD and Geometry
Controls.

From 17.1 you need the idea of measuring a network again and again while it trains. If attention is new to you, do
[1.1 Transformers from
Scratch](../../../chapter1_transformer_interp/exercises/part1_transformer_from_scratch/1.1_Transformer_from_Scratch_exercises.ipynb)
first. Convolutions are built in [0.2 CNNs &
ResNets](../../../chapter0_fundamentals/exercises/part2_cnns/0.2_CNNs_&_ResNets_exercises.ipynb).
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
A string has ten letters from `a` to `h`. Exactly one of them is a capital, and it never stands at either end. So no
question gives away the answer to another one: if you know the first letter, you still know nothing about the capital.

We write the small letters `a` to `h` as the tokens 0 to 7, and the capitals `A` to `H` as the tokens 8 to 15. The
answer to each question is a letter from 0 to 7. For `c a g D b h e f a c` the three answers are `c`, `c` and `d`, or
2, 2 and 3. A network that knows nothing is right once in eight times.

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
FIRST, LAST, CAPITAL = 0, 1, 2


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

You get small letters and the place where the capital should stand. Return the tokens, with that one letter turned
into a capital, and the three answers.

* `letters` has shape `(..., 10)` with numbers from 0 to 7.
* `place` has shape `(...)` with numbers from 1 to 8. Places are counted from 0, so these are the eight middle places.
* `tokens` has the shape of `letters`. `answers` has shape `(..., 3)`, in the order FIRST, LAST, CAPITAL.

There can be any number of dimensions in front, because later we'll make one batch per network. Don't change `letters`
itself.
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

`gather` reads one entry per row along the last dimension, and `scatter` writes one. Both want an index with the same
number of dimensions as `letters`. How do you give `place` that extra dimension?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here is the sampler. It picks a place and a letter for the capital from a table of 8 places × 8 letters. For now every
pair is allowed. In Part 4 you'll forbid some of them.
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

<pre style="white-space: pre-wrap">a c h h D g d b f b   -&gt;   {'FIRST': 'a', 'LAST': 'b', 'CAPITAL': 'd'}
a c H d g c g b h e   -&gt;   {'FIRST': 'a', 'LAST': 'e', 'CAPITAL': 'h'}
c e h e g g d D g c   -&gt;   {'FIRST': 'c', 'LAST': 'c', 'CAPITAL': 'd'}
c b a c d b c H a c   -&gt;   {'FIRST': 'c', 'LAST': 'c', 'CAPITAL': 'h'}</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Four networks

All four turn each token into a vector and end in 24 numbers: for each of the three questions, one score for each of
the eight letters. In between, they are wired very differently.

| network | how it reads the string |
|---|---|
| **MLP** | glues the ten letter vectors into one long vector. Every place has its own weights. |
| **CNN** | slides the same small filters along the string, twice. Then it keeps only the largest value of every feature, wherever that was ("max-pooling"). |
| **GRU** | reads from left to right and updates a memory after each letter, with the same weights each time. It answers from the last memory. |
| **Transformer** | adds a place vector to every letter vector. An extra "read" position collects what it needs with attention, and answers. |

The GRU (gated recurrent unit) is a recurrent network with two gates, numbers between 0 and 1. `keep` says how much of
the memory is replaced at this letter, and `reset` says how much of the old memory the new content may use. You don't
have to know more about it.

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

<pre style="white-space: pre-wrap">MLP          22,272 parameters
CNN          22,200 parameters
GRU          22,274 parameters
Transformer  22,364 parameters</pre>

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

One loss for everything would hide what we want to see. Return the cross-entropy loss and the accuracy **for each
question**, averaged over the strings.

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

After `log_softmax` over the letters, you need one number per string and question: the log probability of the right
letter. Which dimension do you average over at the end, and which one must survive?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### The training loop

This is the loop from chapter 0, with one trick. A single run tells you little, so we train five random starts of each
network **at the same time**. `stack_module_state` puts the weights of five networks into one tensor with an extra
dimension in front, and `vmap` runs the network once for each entry of that dimension. Each start has its own weights
and its own training strings. When we say **start 3**, we mean both.

Fresh strings are drawn at every step, so nothing can be learned by heart from repeated examples. Every 5 steps (later
every 20) all five networks answer the same 1,000 new strings. A run stops once every start answers more than 99% of
each question correctly.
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
**Make a prediction first:** write down, for each of the four networks, in which order it will learn FIRST, LAST and
CAPITAL. You may write "together". Use what you know about the wiring. Which network are you least sure about?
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

<pre style="white-space: pre-wrap">The first test string: b E e g c c h a e c
What start 0 answers after some steps, as FIRST LAST CAPITAL:

step               0      20      50     100     200    1000
MLP              hdh     bdf     bce     bcb     bce     bce
CNN              hbg     eee     eee     bce     bce     bce
GRU              dbe     dcf     hce     gce     ace     bce
Transformer      cea     ecf     cce     bce     bce     bce</pre>

A run that stopped early keeps its last answers in this table.

The right answers are `b`, `c` and `e`. Look at the CNN after 20 and 50 steps. It answers `e` to all three questions:
on this string it has found the capital, and gives it as the answer to everything.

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
**Question:** which of the three opinions from the introduction survives this picture? Look at the thin lines as well,
not only at the thick ones.

<details><summary>Answer</summary>

"One order for everybody" is out. The MLP learns the two ends first and the capital long after them. The GRU also
learns LAST first and CAPITAL second, but it needs hundreds of steps for FIRST, which the MLP knows after a few dozen.
So the MLP and the GRU learn FIRST and CAPITAL in the opposite order, from the same kind of strings and trained with
the same loss function.

"The architecture decides" fits these two well. In the CNN and the transformer the thin lines spread and cross, so
there the random start has a say too. We'll measure how much in Part 3.

</details>

## Summary of 1️⃣

The same three questions are learned in different orders. But look at how we said that: "after so many **steps**". Is
a step the same thing for two different networks? That is the next question.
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
A friend trained three networks on our strings and stopped all three at step 60. Two of them have the **same
architecture**. The friend used different learning rates, but forgot to say which.

The cell below trains every architecture at two more learning rates, one about three times smaller and one three times
larger than before. The friend's three networks are among these runs.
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

<pre style="white-space: pre-wrap">Accuracy at step 60, mean of five starts

                  FIRST        LAST     CAPITAL
network A          0.57        0.50        0.18
network B          1.00        1.00        0.73
network C          0.46        0.46        0.84</pre>

</details>

**Make a prediction first:** which two are the same architecture? Write down your guess and your reason. Then build
the tool that answers it.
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

A larger learning rate makes every step longer. So "step 60" isn't the same moment for two networks. The loss is a
better place to meet: wait until each network has come down to the same loss, then look at what it knows.

* `loss` has shape `(seeds, times)`, the mean loss of the three questions.
* `accuracy` has shape `(seeds, times, 3)`.
* Return the accuracy of every start at the moment when its loss **first** reaches `level` or less, shape `(seeds, 3)`.

We only measured every few steps, so the loss will jump over the level. Draw a straight line between the last
measurement above the level and the first one at or below it, and read the accuracy at the crossing. A start that
never gets there gets NaN. You can assume that every run starts above the level.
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

Take one start at a time. Which two measurements lie around the first crossing? What share of the way from one loss to
the other has been covered when the level is reached? The accuracy has covered the same share.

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

<pre style="white-space: pre-wrap">Accuracy when the loss reaches 1.0, mean of five starts

                  FIRST        LAST     CAPITAL
network A          0.99        0.99        0.30
network B          0.95        0.95        0.26
network C          0.76        0.72        0.97</pre>

</details>

**Question:** which two are the same? And what went wrong at step 60?

<details><summary>Answer</summary>

A and B. Both are MLPs, with learning rates of 0.0003 and 0.003. C is a CNN with a learning rate of 0.001.

At step 60 the two MLPs look like different kinds of network. Add up the three gaps, and each of them is closer to the
CNN than to the other MLP. One has barely begun and the other one is almost finished. They follow the same road, but
they aren't at the same point of it. At equal loss they agree on every question to within a few points, and the CNN
stands out: it knows the capital best, and they know it least.

(Perhaps you guessed right all the same, because you remembered the orders from Part 1: the CNN is the one with the
capital in front. With a new architecture you wouldn't have that help.)

This is a test you can always do. **If a change of the learning rate alone can produce a difference, that difference
alone can't show that the architecture is the cause.**

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Let's do it for all twelve runs. For each architecture we take the three learning rates and ask how far apart their
accuracies are, once at step 60 and once at loss 1.0.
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

<pre style="white-space: pre-wrap">Largest gap in accuracy between the three learning rates, over the three questions

                 at step 60   at loss 1.0
MLP                    0.55          0.04
CNN                    0.71          0.16
GRU                    0.66          0.11
Transformer            0.76          0.05</pre>

</details>

At equal loss most of the effect of the learning rate is gone. So this is the fairer way to ask **what a network
learns first**. Now use it on the four architectures.

**Make a prediction first:** we stop all four when their loss is 0.8. Which question will each of them still get wrong
most often?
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

<pre style="white-space: pre-wrap">                    FIRST        LAST     CAPITAL   mean of 3
MLP                  1.00        1.00        0.31        0.77
CNN                  0.86        0.82        0.99        0.89
GRU                  0.13        1.00        1.00        0.71
Transformer          0.98        0.99        0.53        0.83</pre>

</details>

**Question:** compare the MLP and the GRU. What does their equal loss tell you, and what does it hide?

<details><summary>Answer</summary>

It tells you that both still make the same mean error, counted in nats. It hides what is missing. The MLP knows both
ends and is right
about the capital in only 31% of the strings. The GRU always knows the last letter and the capital, and it guesses the
first letter. Even their mean accuracy is similar.

The number itself is no accident. A network that answers two questions perfectly and only guesses the third one has a
mean loss of $\ln(8)/3 \approx 0.69$, whichever question it is.

</details>

**One more question:** which claims can you *not* make from a comparison at equal loss?

<details><summary>Answer</summary>

You can't say which network is better at this moment, because you made them equal. If one has a lower loss on one
question, it must have a higher loss
on another one. You also can't say which one is cheaper or faster. For that you need the axis we just
threw away: steps, tokens, seconds or energy. And if one network never gets down to the level, there is nothing to
compare.

</details>

## Summary of 2️⃣

Steps measure how long a network has been trained. They mix up the architecture with the learning rate. At equal loss
the learning rate nearly drops out, and what remains is a difference in **what** has been learned. Two networks with
the same loss can know very different things.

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
Take two questions, for example FIRST and CAPITAL. At every moment a network has an accuracy on each. Draw it as one
point, with FIRST on the horizontal and CAPITAL on the vertical axis. While the network trains, the point moves from
bottom left (it guesses both) to top right (it knows both).

```
CAPITAL
     1  |  c c c c c c ●      ●      start (guesses both) and end (knows both)
        |  c         t f
        |  c       t   f      c c c  the capital first, then the first letter
        |  c     t     f      f f f  the first letter first, then the capital
        |  c   t       f      t t t  both together
        |  c t         f
   1/8  |  ● f f f f f f
        +---------------- FIRST
          1/8          1
```

A network that learns both together walks along the diagonal. One that learns the first letter first walks along the
bottom and then climbs. Steps don't appear anywhere in this picture. A network that needs ten times as long for the
same road draws the same line.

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

No code here. Take **FIRST against LAST**. For three of the four networks, neither can be ahead of the other *on
average over many random starts*. You can know this before you train anything.

1. Which three? For each of them, find a change of the starting weights that swaps the roles of the first and the last
   place, and gives another start that was just as likely.
2. Why does the argument fail for the fourth network?
3. Does the argument also say something about FIRST against CAPITAL?

<details><summary>Hint</summary>

Read every string backwards. Its first letter becomes its last. Are backwards strings any less likely than the
original ones? Now, how would you have to move the weights of an MLP so that it treats a backwards string exactly as
it treated the original?

</details>

<details><summary>Answer</summary>

A backwards string is as likely as the original one, and reading backwards swaps FIRST and LAST. So we only need to
turn the network around as well. In every network, exchange the weights of the last layer that score FIRST with those
that score LAST. Then:

* **MLP:** swap the block of first-layer weights for place 0 with the block for place 9, place 1 with place 8, and so
  on. All these weights are drawn independently from the same distribution, so the turned network is just as likely a
  start.
* **Transformer:** swap the place vectors in the same way. They are random too, and without a causal mask nothing else
  in the network knows about left and right.
* **CNN:** turn every filter around, left to right. The padding at the two ends is the same, and max-pooling doesn't
  care about order.
* **GRU:** there is nothing to turn. The first letter has to survive nine updates of the memory and the last letter
  none. That is part of the wiring and not of the random weights.

So if we find that the first three learn FIRST and LAST equally early on average, we have discovered nothing. It is a
check of our measurement. A single start may still prefer one end.

For FIRST against CAPITAL there is no such swap, because the capital moves around and carries a mark. Here the result
is open.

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

We want one number for the shape of a road. Wait until the **first of two questions is done**, which means an accuracy
of at least 0.9. At that moment, how far behind is the other one?

Return `accuracy of a − accuracy of b` at the first measurement where at least one of the two is done, one number per
start. It is large and positive if question `a` is done long before `b`, near 0 if they are learned together, and
negative if `b` comes first. A start where neither is ever done gets NaN.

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

`argmax` on a row of zeros and ones returns the position of the first one. What does it return for a row of zeros, and
how do you catch that case?

</details>

First the check from the last exercise, LAST against FIRST. Three of these rows should scatter around zero.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

<pre style="white-space: pre-wrap">Lead of LAST over FIRST

                         start 0  start 1  start 2  start 3  start 4     mean
MLP, lr 0.001              +0.02    +0.03    -0.03    -0.05    -0.08    -0.02
CNN, lr 0.001              -0.24    +0.12    +0.11    -0.13    -0.04    -0.04
GRU, lr 0.001              +0.83    +0.78    +0.81    +0.79    +0.81    +0.80
Transformer, lr 0.001      +0.69    +0.38    +0.24    -0.07    +0.78    +0.40</pre>

</details>

The GRU is as far to one side as the number can go. The MLP and the CNN scatter around zero. But the transformer has a
mean of +0.40, and four of its five starts prefer the last letter. Our argument says that the average is zero.

**Make a prediction first:** who is wrong, the argument or the measurement? What would you check first?

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next cell does two things. It turns a transformer around by hand and compares it with the original on backwards
strings. And it trains 40 starts. The first five begin with the same weights as the five that made us suspicious, so
the fair test is the other 35.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

net, mirror = Transformer(), Transformer()
mirror.load_state_dict(net.state_dict())
with t.no_grad():
    mirror.places[:LENGTH] = net.places[:LENGTH].flip(0)
    mirror.readout.weight[:16] = net.readout.weight[:16].roll(8, 0)  # rows 0-7 score FIRST, rows 8-15 score LAST
    mirror.readout.bias[:16] = net.readout.bias[:16].roll(8, 0)
    strings = sample_strings((100,), t.Generator(device).manual_seed(5))[0].cpu()
    difference = net(strings)[:, [LAST, FIRST, CAPITAL]] - mirror(strings.flip(-1))
print(f"Largest difference between a transformer and its mirror image on backwards strings: {difference.abs().max():.1e}\n")

many = {name: train(NETWORKS[name], seeds=40, steps=400) for name in ("CNN", "Transformer")}
print("Lead of LAST over FIRST")
for name, run in many.items():
    leads = lead(run.accuracy, LAST, FIRST)
    new = leads[5:]
    print(f"{name:<12} first 5 starts: mean {leads[:5].mean():+.2f}   35 new starts: mean {new.mean():+.2f}, standard error "
          f"{new.std() / len(new) ** 0.5:.2f}, from {new.min():+.2f} to {new.max():+.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Largest difference between a transformer and its mirror image on backwards strings: 2.5e-07

Lead of LAST over FIRST
CNN          first 5 starts: mean -0.03   35 new starts: mean -0.04, standard error 0.02, from -0.31 to +0.37
Transformer  first 5 starts: mean +0.40   35 new starts: mean +0.07, standard error 0.06, from -0.63 to +0.69</pre>

</details>

<details><summary>Answer</summary>

The argument is right. The transformer and its mirror image give the same answers up to rounding. So for every start
that learns the last letter first, there is another one, just as likely, that learns the first letter first.

Our five starts were unlucky. The 35 new ones have a mean of +0.07 with a standard error of 0.06, which is no evidence
against zero. Look at the range: one transformer learns the last letter long before the first, and the next one does
the opposite. When single starts lie that far apart, a mean of five of them lands as far out as 0.4 about once in
fifty times. That is rare, but we looked at several networks and several questions. (The CNN has a mean of −0.04, two
standard errors from zero. The mirror argument holds for it too.)

Remember this when you read that one architecture "prefers" something. How many starts were there, and how far apart
were they?

</details>

Now the open question, FIRST against CAPITAL, at all three learning rates.

**Make a prediction first:** a learning rate that is ten times larger makes learning many times faster. Will it change
the *road*? And will five starts of the same network walk the same road?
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

<pre style="white-space: pre-wrap">Lead of FIRST over CAPITAL

                          start 0  start 1  start 2  start 3  start 4     mean
MLP, lr 0.0003              +0.71    +0.62    +0.66    +0.67    +0.64    +0.66
MLP, lr 0.001               +0.70    +0.65    +0.65    +0.71    +0.68    +0.68
MLP, lr 0.003               +0.69    +0.68    +0.69    +0.70    +0.73    +0.70
CNN, lr 0.0003              -0.06    -0.48    -0.40    -0.56    -0.35    -0.37
CNN, lr 0.001               -0.11    -0.52    -0.43    -0.59    -0.32    -0.39
CNN, lr 0.003               -0.14    -0.57    -0.59    -0.56    -0.45    -0.46
GRU, lr 0.0003              -0.80    -0.81    -0.78    -0.80    -0.76    -0.79
GRU, lr 0.001               -0.79    -0.77    -0.78    -0.80    -0.81    -0.79
GRU, lr 0.003               -0.83    -0.84    -0.82    -0.80    -0.75    -0.81
Transformer, lr 0.0003      +0.60    +0.75    +0.60    +0.69    +0.14    +0.55
Transformer, lr 0.001       +0.61    +0.74    +0.56    +0.65    +0.24    +0.56
Transformer, lr 0.003       +0.53    +0.75    +0.43    +0.64    +0.29    +0.53</pre>

</details>

<details><summary>Help - how should I read this figure?</summary>

Each square is one architecture. A color is one random start, and it is drawn three times, once for each learning
rate. A line along the bottom means "the first letter first". A line along the left side means "the capital first".
The dotted diagonal is "both together", and the two dashed lines mark chance.

</details>

**Question:** what surprises you about lines of the same color?

<details><summary>Answer</summary>

They lie almost on top of each other. The largest learning rate is ten times the smallest, and the networks need very
different numbers of steps, but each start keeps its own road. In the CNN and in the transformer the starts differ a
lot from each other, and even these differences survive a change of the learning rate.

So the road isn't noise. It is set by the wiring **and** by the start. In the MLP and the GRU the wiring is so
one-sided that all starts agree. In the CNN the start has a real say.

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

If roads were only noise, both numbers would be about the same size. Use pairs and not "largest minus smallest": with
five starts and three rates, the largest of five would win by its number alone.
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

We add one more control. Perhaps the order depends on the **size** of the networks. The next cell also trains each
architecture with about three times as many parameters. We only need the moment when the first question is done, so
400 steps are enough.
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
    rows.append((name, same_start, same_rate, *[f"{x:+.2f}" for x in (leads.mean(), big.mean(), big.min(), big.max())]))
print("Lead of FIRST over CAPITAL\n")
utils.text_table(rows, ["same start", "same rate", "mean lead", "bigger: mean", "lowest", "highest"], width=14)
print("\nParameters of the bigger networks:", ", ".join(f"{name} {count_parameters(net()):,}" for name, net in BIGGER.items()))
leads = lead(many["CNN"].accuracy, FIRST, CAPITAL)
print(f"40 CNNs of the usual size: CAPITAL ahead in {(leads < 0).sum()}, leads from {leads.min():+.2f} to {leads.max():+.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Lead of FIRST over CAPITAL

                 same start     same rate     mean lead  bigger: mean        lowest       highest
MLP                    0.03          0.03         +0.68         +0.68         +0.64         +0.70
CNN                    0.07          0.22         -0.41         -0.16         -0.39         +0.29
GRU                    0.03          0.03         -0.80         -0.76         -0.78         -0.73
Transformer            0.06          0.24         +0.55         +0.66         +0.38         +0.86

Parameters of the bigger networks: MLP 71,736, CNN 64,961, GRU 69,596, Transformer 66,360
40 CNNs of the usual size: CAPITAL ahead in 34, leads from -0.74 to +0.19</pre>

</details>

The first two columns answer our question. In the MLP and the GRU both numbers are tiny: every start walks the same
road. In the CNN and the transformer, another start changes the lead three to four times as much as another learning
rate.

**Question:** a paper says "CNNs learn marked letters before positions". What would you ask the authors, after this
table?

<details><summary>Answer</summary>

How many random starts did you train, and how large were the networks?

There is a tendency: the capital was ahead in 34 of our 40 CNNs. But their leads run from −0.74 to +0.19. A single
training run can show you the capital far ahead, a tie, or the first letter slightly ahead. The CNNs with three times
as many parameters have a mean lead of only −0.16, and in one of the five the first letter is ahead by 0.29. For the
MLP and the GRU neither the start nor the size matters much. There, a single run would have told you the truth, but
you can only know that after you have tried several.

</details>

## Summary of 3️⃣

Without the clock, a learning rate from 0.0003 to 0.003 hardly changes anything. What remains are two real sources of
order: the wiring and the start. The MLP learns the first letter long before the capital. The GRU does the opposite.
For the CNN and the transformer you need several starts before you say anything.

Now look back at the learning curves of Part 1. The MLP and the GRU learn CAPITAL at about the same step. The curves
look almost the same. Have the two networks learned the same thing?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ A rule or a table?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
First let's check the impression from Part 1 with numbers. When does each network pass 50% on CAPITAL?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def step_reached(run, question, level=0.5):
    """First measured step at which each start reaches `level` on a question. Assumes that every start does."""
    return run.steps[(run.accuracy[..., question] >= level).float().argmax(-1)]


for name in NETWORKS:
    run = runs[name, STANDARD]
    print(f"{name:<12} passes 50% on CAPITAL at step {step_reached(run, CAPITAL).tolist()}, final accuracy {run.accuracy[:, -1, CAPITAL].mean():.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">MLP          passes 50% on CAPITAL at step [115, 100, 95, 90, 90], final accuracy 0.998
CNN          passes 50% on CAPITAL at step [50, 30, 35, 30, 30], final accuracy 1.000
GRU          passes 50% on CAPITAL at step [115, 75, 90, 85, 100], final accuracy 1.000
Transformer  passes 50% on CAPITAL at step [80, 120, 80, 80, 80], final accuracy 0.999</pre>

</details>

The MLP and the GRU learn to name the capital at nearly the same time, and in the end both are right on more than 99%
of new strings. By every curve we have drawn so far, they have learned the same skill.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - rule or table?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

No code here. There are at least two ways to get CAPITAL right on every string.

* **A rule:** find the capital, wherever it is, and name it.
* **A table:** "capital `D` at place 3 means `d`", "capital `D` at place 4 means `d`", and so on. One entry for each
  of the 8 × 8 = 64 pairs of a letter and a place.

1. Our test strings are new. Why can't they tell the two apart?
2. You may change the **training strings**. Design an experiment that can. What does each hypothesis predict?
3. What else could make a network fail in your experiment? Which control would show it?

<details><summary>Hint</summary>

There are more than eight billion possible strings, but how many different *pairs* are there? How many of them has the
network met after 10 steps with 128 strings each?

</details>

<details><summary>Answer</summary>

1. The strings are new but the pairs aren't. After a few steps the network has met all 64 pairs many times. A complete
   table is right on every new string.
2. Keep some pairs out of training, for example `D` at place 4. Train until the network is right on the pairs it has
   seen. Then test it on the missing ones. A rule doesn't care, so it should stay near 100%. A table has no entry
   there, so it should be about as good as guessing, or worse.
3. The test strings with the missing pairs might be harder for some other reason, or we might have made a mistake when
   we built them. So train the same network on **all** pairs and test it on exactly the same strings. If this control
   is right on them, the strings are fine, and only the missing training pairs can explain a failure.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `choose_pairs`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Choose the pairs for training. Return a boolean table of shape `(8, 8)`, with one row per middle place and one column
per letter. `True` means "used in training". Keep out 16 of the 64 pairs, and do it fairly: **every place loses
exactly 2 letters, and every letter loses exactly 2 places**.

Why so careful? We want every token and every place to be well known, and only the combination to be new. Then a
failure can only come from the combination. There are many good answers. With another table than ours, your numbers
below can differ a little, and in the last
exercise by more than a little.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def choose_pairs():
    """Boolean table (8 places, 8 letters): True for the pairs used in training."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    place, letter = t.arange(LENGTH - 2)[:, None], t.arange(N_LETTERS)
    return (place + letter) % 4 != 0
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_choose_pairs(choose_pairs)
# END HIDE

if MAIN:
    pairs = choose_pairs()
    print("            capital letter\n            A B C D E F G H")
    for place, row in enumerate(pairs, start=1):
        print(f"place {place}     " + " ".join("x" if used else "." for used in row))
    print("\nx: used in training    . : kept out")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Shift the pattern by one letter from each place to the next. What does `(place + letter) % 4` look like as a table?

</details>

<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">All tests in `test_choose_pairs` passed!
            capital letter
            A B C D E F G H
place 1     . x x x . x x x
place 2     x x x . x x x .
place 3     x x . x x x . x
place 4     x . x x x . x x
place 5     . x x x . x x x
place 6     x x x . x x x .
place 7     x x . x x x . x
place 8     x . x x x . x x

x: used in training    . : kept out</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `rule_or_table`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Now write the experiment **and** its control. For a given architecture:

1. **kept out:** train on `pairs`, and test also on the pairs that are kept out.
2. **control:** train on all pairs, and test also on the same kept-out pairs.

Use `train` with its arguments `pairs` and `test_pairs`. It returns `accuracy` for strings like those in training and
`unseen_accuracy` for strings with `test_pairs`, both of shape `(seeds, times, 3)`.

When do you compare? Part 2 taught us to meet at equal knowledge. So for each start, take the first measurement where
CAPITAL is at least `learned = 0.95` on the usual strings, and read both accuracies there.

Return `{"kept out": (seen, unseen, run), "control": (seen, unseen, run)}`, where `seen` and `unseen` are the CAPITAL
accuracies of shape `(seeds,)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def rule_or_table(make_net, pairs, learned=0.95, train=train):
    """Test CAPITAL on kept-out pairs, after training without them and (control) with them."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    result = {}
    for key, training_pairs in [("kept out", pairs), ("control", ALL_PAIRS)]:
        run = train(make_net, pairs=training_pairs, test_pairs=~pairs)
        seen, unseen = run.accuracy[..., CAPITAL], run.unseen_accuracy[..., CAPITAL]
        moment = (seen >= learned).float().argmax(-1)
        start = t.arange(len(seen))
        result[key] = (seen[start, moment], unseen[start, moment], run)
    return result
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_rule_or_table(rule_or_table)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Both trainings are tested on the same thing. Only one argument of `train` differs between them. Which one?

</details>

**Make a prediction first:** for each of the four networks, rule or table? The transformer learned the capital late,
like the MLP. Does that tell you anything?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

results = {name: rule_or_table(make_net, pairs) for name, make_net in NETWORKS.items()}


def print_rule_or_table(results):
    rows = []
    for name, result in results.items():
        for key, (seen, unseen, _) in result.items():
            rows.append((f"{name}, {key}", seen.mean(), unseen.mean(), "  " + " ".join(f"{x:.2f}" for x in unseen)))
    utils.text_table(rows, ["seen", "kept-out pairs", "   each start"], width=16)


print("Accuracy on CAPITAL when it is first learned (95% on the usual strings)\n")
print_rule_or_table(results)
utils.plot_rule_or_table(results)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/rule_or_table.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Accuracy on CAPITAL when it is first learned (95% on the usual strings)

                                   seen  kept-out pairs      each start
MLP, kept out                      0.96            0.17  0.20 0.19 0.09 0.18 0.17
MLP, control                       0.96            0.95  0.97 0.94 0.95 0.94 0.96
CNN, kept out                      0.97            0.96  0.95 0.96 0.95 0.95 0.98
CNN, control                       0.96            0.97  0.98 0.96 0.97 0.97 0.96
GRU, kept out                      0.96            0.94  0.93 0.94 0.92 0.98 0.95
GRU, control                       0.96            0.96  0.95 0.95 0.97 0.99 0.93
Transformer, kept out              0.96            0.94  0.94 0.92 0.96 0.91 0.96
Transformer, control               0.96            0.96  0.95 0.95 0.96 0.94 0.98</pre>

</details>

<details><summary>Help - how should I read this figure?</summary>

It is the same kind of square as in Part 3, without a clock. To the right means "better on pairs seen in training",
and up means "better on pairs that were kept out". On the diagonal, what is learned on some pairs works at once on all
others. A line along the bottom means that every pair has to be learned by itself. The dots mark the moment when we
read off the numbers in the table. The grey lines are the control.

</details>

**Question:** put the MLP next to the GRU. Then put the MLP next to the transformer. What have you learned from each
comparison?

<details><summary>Answer</summary>

**MLP and GRU:** they learned CAPITAL at about the same step and to the same accuracy, and they have learned different
things. The GRU names the capital just as well at places where it has never seen that letter. When the MLP has just
learned the seen pairs, it is right on only 17% of these strings, and guessing would give 12.5%. At
this moment it works much more like a table.

Here is a simpler way to see why. A kept-out pair is a known letter at a known place. A network that uses the same
weights at every place, all the way to the answer, can't tell a new pair from an old one. The MLP has its own weights
for
every place, so it has to learn each of the 64 pairs.

(It isn't a perfect table, and it doesn't stay at 17%. Our runs stop early. In a separate check we let the same five
MLPs train on, always without the kept-out pairs. They reached 21% on them at step 200, 31% at step 500 and 44% at
step 4,000,
while the seen pairs were at 100%. The letter vectors are shared by all places, so a part can carry over, slowly.)

The control rules out that the test strings are the problem. The same MLP is right on them when their pairs were in
the training set.

**MLP and transformer:** in both, FIRST comes before CAPITAL. But the transformer has learned a rule. So "late" can
have two reasons. The MLP is late because each of its places has its own weights and has to learn from its own eighth
of the strings. The transformer has to find the capital first, but whatever it learns at one place works at all of
them.

The order in which things are learned didn't tell you this. Neither did the loss, nor the accuracy on new strings.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - swap one part

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Our explanation says that weights shared by all places make the rule. The CNN shares its filters over all places, but
it also has max-pooling, which throws the place away. Which of the two makes it learn the rule?

Build a CNN without pooling. The filters have the same length as before, but there are fewer of them. The last layer
now sees every feature at every place:
flatten the `(width, places)` features into one long vector and give it to `flat_readout`. That keeps the number of
parameters about the same.

**Make a prediction first:** if the shared filters are enough, what will this network do on kept-out pairs? And if the
pooling is what counts?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class FlatCNN(CNN):
    """The same convolutions, but the readout has its own weights for every place."""

    def __init__(self, width=49):
        super().__init__(width)
        del self.readout
        self.flat_readout = nn.Linear(width * LENGTH, 24)

    def forward(self, tokens):
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        return as_answers(self.flat_readout(self.features(tokens).flatten(-2)))
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_flat_cnn(FlatCNN)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Look at the `forward` of `CNN`. Which part of it removes the dimension of the places? What does the `MLP` do instead?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

flat = {"CNN": results["CNN"], "CNN, flat readout": rule_or_table(FlatCNN, pairs), "MLP": results["MLP"]}
print(f"Parameters: CNN {count_parameters(CNN()):,}, CNN with flat readout {count_parameters(FlatCNN()):,}\n")
for name, result in flat.items():
    leads = lead(result["control"][2].accuracy, FIRST, CAPITAL)
    print(f"{name:<18} lead of FIRST over CAPITAL {leads.mean():+.2f}   " + " ".join(f"{x:+.2f}" for x in leads))
print()
print_rule_or_table(flat)
utils.plot_rule_or_table(flat, title="Change one part of the CNN")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/swap_one_part.png" width="950">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Parameters: CNN 22,200, CNN with flat readout 21,709

CNN                lead of FIRST over CAPITAL -0.39   -0.12 -0.52 -0.43 -0.56 -0.32
CNN, flat readout  lead of FIRST over CAPITAL +0.61   +0.72 +0.58 +0.63 +0.48 +0.62
MLP                lead of FIRST over CAPITAL +0.68   +0.70 +0.65 +0.65 +0.71 +0.68

                                         seen  kept-out pairs      each start
CNN, kept out                            0.97            0.96  0.95 0.96 0.95 0.95 0.98
CNN, control                             0.96            0.97  0.98 0.96 0.97 0.97 0.96
CNN, flat readout, kept out              0.96            0.56  0.63 0.55 0.55 0.59 0.51
CNN, flat readout, control               0.96            0.95  0.96 0.96 0.97 0.94 0.93
MLP, kept out                            0.96            0.17  0.20 0.19 0.09 0.18 0.17
MLP, control                             0.96            0.95  0.97 0.94 0.95 0.94 0.96</pre>

</details>

**Question:** was it the filters or the pooling?

<details><summary>Answer</summary>

Mostly the pooling.

* **The order comes from the pooling.** Without it the first letter is learned before the capital, almost as in the
  MLP. The network is as large as before and still has two layers of filters of length 3 (49 per layer
  instead of 74). But now the last layer can see where a letter stood.
* **The rule needs the pooling too.** On kept-out pairs the network without pooling gets 56%. That is far below the 96%
  of the CNN, although its filters are shared by all places.

But why is 56% so much more than the 17% of the MLP? It is tempting to say "because the filters are shared". We tried
that in an extra run: the same network with filters of length 1, still shared, gets only 9%. So shared filters alone
aren't enough: this network
shares its weights only up to the last layer, and the last layer has its own weights for every place. Two layers of
filters of length 3 let a letter leave traces up to two places to its left and right. The part
of the last
layer that belongs to place 4 has therefore met traces of a capital `D` from places 2, 3, 5 and 6, even if `D` never
stood at place 4
itself. This would also explain why the result depends on **which** pairs you keep out.

So "CNN" is not the explanation. What counts is whether weights are shared by all places all the way to the answer.
That is something you can read off the wiring of a network, whatever its name is.

</details>

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

Two networks can learn a question at the same step, to the same accuracy, and still learn different things. You only
see the difference on examples that a rule and a table answer differently, and you have to plan these before training.

Here is what we claim in this lesson, and what each claim stands on:

| claim | experiment | what could have proved it wrong |
|---|---|---|
| The MLP learns FIRST before CAPITAL, the GRU the other way round | `lead`, five starts | three learning rates and networks with three times the parameters |
| Networks with the same loss can know different things | MLP and GRU at loss 0.8 | the MLPs at other learning rates, which do agree at equal loss |
| In the CNN and the transformer, the start has a say in the order | same start or same rate? | equal differences for "same start" and "same rate" |
| When CAPITAL is first learned, the MLP has mostly a table and the other three have a rule | kept-out pairs, read at 95% on seen pairs | a control that also fails on these strings, or an MLP that gets them right |
| Without pooling, the CNN loses its order and part of its rule | swap one part, with about the same number of parameters | the capital still first, and kept-out pairs still near 96% |

## Try it yourself

Build your own network and place it in the two pictures. Some ideas: a CNN with filters of length 1, a transformer
with one layer, a very wide MLP. Or change the training strings: what if you keep out only one pair per letter? Before
you run it, say where its lines will go.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_net = lambda: CNN(kernel=1)  # change me: Transformer(layers=1), MLP(width=400), ...

mine = rule_or_table(my_net, pairs)
leads = lead(mine["control"][2].accuracy, FIRST, CAPITAL)
print("lead of FIRST over CAPITAL:", " ".join(f"{x:+.2f}" for x in leads))
print("final accuracy on FIRST, LAST, CAPITAL:", [f"{x:.2f}" for x in mine["control"][2].accuracy[:, -1].mean(0)])
print("CAPITAL on kept-out pairs when it is learned:", " ".join(f"{x:.2f}" for x in mine["kept out"][1]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">lead of FIRST over CAPITAL: -0.75 -0.77 -0.84 -0.78 -0.78
final accuracy on FIRST, LAST, CAPITAL: ['0.18', '0.19', '1.00']
CAPITAL on kept-out pairs when it is learned: 0.96 0.95 0.97 0.97 0.93</pre>

A filter of length 1 sees one letter at a time and never an edge of the string. After max-pooling nothing says where a
letter stood, so this network can't find out which letter is the first. It still learns the rule for the capital.

</details>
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
You know how the four networks are wired, and you have seen what follows from it. Now we change the wiring or the
strings, and you predict the result.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

All five runs use the settings of the lesson: learning rate 0.001, 128 strings per step, five starts. Numbers are
means over the five starts. Write down an answer and one sentence of reasoning for each question before you run
anything. The word question and each interval question give their points for the right answer only. There are 17
points in total.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Reading backwards &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** The GRU read from left to right. FIRST took it far longer than the other two questions.

**This question changes** the direction. The GRU gets every string from right to left. The questions stay the same:
FIRST still asks for the letter on the left.

```diff
- train(GRU)
+ train(GRU, change=lambda tokens: tokens.flip(-1))
```

**Which question takes the most steps now?** Answer with one word: `first`, `last` or `capital`.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Only two places &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The capital could stand at eight places. In the MLP, FIRST was done long before CAPITAL. A
perfect tie would be a lead of 0, and about +0.8 is the largest lead there can be.

**This question changes** the strings. The capital now stands at place 3 or at place 6, and nowhere else.

```diff
+ two_places = t.zeros(8, 8, dtype=t.bool)
+ two_places[[2, 5]] = True
- run = train(MLP)
+ run = train(MLP, pairs=two_places)
  lead(run.accuracy, FIRST, CAPITAL).mean()
```

**What is the mean lead of FIRST over CAPITAL?**

| a | b | c | d | e |
|---|---|---|---|---|
| below −0.10 | −0.10 to 0.10 | 0.10 to 0.45 | 0.45 to 0.60 | 0.60 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. A transformer without places &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** The transformer adds a place vector to every letter, and it ends with more than 99% on every
question.

**This question changes** the network. We remove the place vectors and train for 600 steps.

```diff
- run = train(Transformer)
+ run = train(lambda: Transformer(use_places=False), steps=600)
  run.accuracy[:, -1, FIRST].mean()
```

**What is its accuracy on FIRST at the end?** Guessing gives 0.125.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.10 | 0.10 to 0.16 | 0.16 to 0.22 | 0.22 to 0.45 | 0.45 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Never a capital D &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** The CNN named the capital correctly at places where it had never seen that letter as a capital.

**This question changes** what we keep out. The capital is never `D` in training, at any place. The small `d` appears
as usual. Then we test on strings whose capital is `D`.

```diff
+ no_d = t.ones(8, 8, dtype=t.bool)
+ no_d[:, 3] = False
- run = train(CNN, pairs=pairs, test_pairs=~pairs)
+ run = train(CNN, pairs=no_d, test_pairs=~no_d)
  run.unseen_accuracy[:, -1, CAPITAL].mean()
```

**How often does it name the capital `D` correctly at the end of training?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.20 | 0.20 to 0.60 | 0.60 to 0.95 | 0.95 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. A long silence at the end &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** The GRU learned LAST at once. There are two possible reasons. The last letter is **close to the
end**, so it survives no further update. Or **no other letter comes after it** that could overwrite it.

**This question changes** the strings. After the ten letters come ten blanks `_`. Now the last letter has to survive
ten updates too, but still no other letter comes after it.

```diff
- run = train(GRU)
+ run = train(GRU, steps=300, change=lambda tokens: F.pad(tokens, (0, 10), value=BLANK))
  lead(run.accuracy, LAST, CAPITAL).mean()
```

**What is the mean lead of LAST over CAPITAL?** Zero means that they are learned together, and a negative number means
that the capital comes first.

| a | b | c | d | e |
|---|---|---|---|---|
| below −0.60 | −0.60 to −0.20 | −0.20 to 0.20 | 0.20 to 0.60 | 0.60 or more |

## Your answers

Use one word for Q1 and `a` to `e` for Q2 to Q5. Explain each prediction with one result from this lesson.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the
interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_answers = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
my_reasons = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The key is in the next cell.** Run it once you've written all five predictions and reasons.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Word

    quiz = Quiz({
        "Q1": Word("last", points=2, choices=("first", "last", "capital")),
        "Q2": Interval("c", points=3),
        "Q3": Interval("d", points=4),
        "Q4": Interval("a", points=4),
        "Q5": Interval("e", points=4),
    })
    quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

The numbers come from the runs in the last cell of the quiz, with five starts each.

<details>
<summary>Reveal Q1 · Reading backwards</summary>

**Answer: last.** The five starts pass 50% on LAST only after 560 to 960 steps. FIRST takes them about 10 steps.

**The mental model.** You found this in the exercise about certain ties. Reading backwards turns FIRST into LAST and
the other way round, and backwards strings are as likely as the original ones. So the GRU's order must turn around as
well. It isn't the letter on the left that is hard, but the letter that is read first.

If you chose "first", you gave the question a difficulty of its own. In Part 1 the MLP already showed that it has none.
</details>

<details>
<summary>Reveal Q2 · Only two places</summary>

**Answer c.** The mean lead is **+0.29**, with starts from +0.26 to +0.37. In the lesson it was +0.68 with eight places.

**The mental model.** Part 4 showed that the MLP learns the capital place by place. With eight places each one gets an
eighth of the strings. With two places each gets half of them, so CAPITAL falls behind much less. It isn't a tie,
because FIRST still gets a lesson from *every* string.

If you chose e, you took the delay as a property of the question. If you chose b, you expected that two places are as
good as one.
</details>

<details>
<summary>Reveal Q3 · A transformer without places</summary>

**Answer d.** The accuracy on FIRST is **0.29**, and all five starts lie between 0.28 and 0.30.

**The mental model.** Without place vectors the network sees a bag of letters. It can't know which one was first, but
it can count. In `c a g D b h e f a c` the letters `a` and `c` appear twice among the small ones, so they are the best
guess for the first letter. On average the most frequent small letter makes up a bit less than a third of the nine.
Always naming it is right in 31% of the strings, and nobody can do better without the order.

If you chose b, you expected pure guessing. Losing the order doesn't mean losing everything about the string.
</details>

<details>
<summary>Reveal Q4 · Never a capital D</summary>

**Answer a.** It gets **none** of them right. That is worse than guessing.

**The mental model.** The CNN shares its weights over the *places*. That is why it could name a known capital at a new
place. But nothing is shared between small `d` and capital `D`. They are two different tokens with two different
vectors, and nobody has told the network that they belong together. It has also learned that the answer to CAPITAL is
never `d`, so it doesn't even guess it.

If you chose e, you gave the network your own rule, "name the capital letter". Its rule only covers what its weights
share. A rule is always a rule *over something*.
</details>

<details>
<summary>Reveal Q5 · A long silence at the end</summary>

**Answer e.** The mean lead of LAST over CAPITAL is **+0.79**. LAST passes 50% at step 70 to 90, much later than
without blanks, but the capital has to wait even longer. Without blanks the lead was +0.67.

**The mental model.** The two explanations from the question predict different things. If closeness to the end were
what counts, ten extra updates should close at least a part of the gap, because now both letters have to survive a
long way. The gap stays. So distance makes learning slower, but it doesn't change the order. That speaks for the second
explanation: no other letter comes after the last one.
The blank is always the same token, so the GRU can learn a single habit, "on a blank, change nothing". For the capital
it must also learn to ignore the letters that come after it.

If you chose c, you counted updates. What the updates contain matters more here.
</details>

## Try it yourself - reproduce one result

Start with Q2 and let the capital stand at 1, 2, 4 or 8 places. How does the lead of the MLP grow? Then try the same
with the CNN.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

places = [2, 5]  # change me: rows 0 to 7 stand for the places 1 to 8
allowed = t.zeros(8, 8, dtype=t.bool)
allowed[places] = True
play = train(MLP, pairs=allowed)
print(f"{len(places)} places: lead of FIRST over CAPITAL {lead(play.accuracy, FIRST, CAPITAL).mean():+.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The runs behind this quiz

This cell trains the five changed networks and checks the key.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    two_places = t.zeros(8, 8, dtype=t.bool)
    two_places[[2, 5]] = True
    no_d = t.ones(8, 8, dtype=t.bool)
    no_d[:, 3] = False
    quiz_runs = {
        "Q1": train(GRU, change=lambda tokens: tokens.flip(-1)),
        "Q2": train(MLP, pairs=two_places),
        "Q3": train(lambda: Transformer(use_places=False), steps=600),
        "Q4": train(CNN, pairs=no_d, test_pairs=~no_d),
        "Q5": train(GRU, steps=300, change=lambda tokens: F.pad(tokens, (0, 10), value=BLANK)),
    }

    half = {question: step_reached(quiz_runs["Q1"], q) for q, question in enumerate(QUESTIONS)}
    print("Q1  steps to 50%:", {question: steps.tolist() for question, steps in half.items()})
    values = {
        "Q2": lead(quiz_runs["Q2"].accuracy, FIRST, CAPITAL),
        "Q3": quiz_runs["Q3"].accuracy[:, -1, FIRST],
        "Q4": quiz_runs["Q4"].unseen_accuracy[:, -1, CAPITAL],
        "Q5": lead(quiz_runs["Q5"].accuracy, LAST, CAPITAL),
    }
    for name, value in values.items():
        print(f"{name}  mean {value.mean():+.3f}   each start " + " ".join(f"{x:+.3f}" for x in value))
    print("Q4  CAPITAL on the usual strings:", f"{quiz_runs['Q4'].accuracy[:, -1, CAPITAL].mean():.3f}")
    print("Q5  LAST passes 50% at step", step_reached(quiz_runs["Q5"], LAST).tolist())
    print(f"Q5  lead of LAST over CAPITAL without blanks: {lead(runs['GRU', STANDARD].accuracy, LAST, CAPITAL).mean():+.3f}")

    # The best guess for the first letter of a bag: the most frequent small letter.
    test, truth = sample_strings((20_000,), t.Generator(device).manual_seed(7))
    counts = F.one_hot(test, N_TOKENS)[..., :N_LETTERS].sum(1)
    print(f"Q3  always naming the most frequent small letter: {(counts.argmax(-1) == truth[:, FIRST]).float().mean():.3f}")

    utils.plot_quiz(quiz_runs)

    edges = {"Q2": [-0.10, 0.10, 0.45, 0.60], "Q3": [0.10, 0.16, 0.22, 0.45], "Q4": [0.05, 0.20, 0.60, 0.95], "Q5": [-0.60, -0.20, 0.20, 0.60]}
    slowest = max(half, key=lambda question: float(half[question].float().mean()))
    assert slowest.lower() == quiz.questions["Q1"].key, "Q1"
    for name, value in values.items():
        assert value.isfinite().all(), name
        assert "abcde"[sum(float(value.mean()) >= edge for edge in edges[name])] == quiz.questions[name].key, name
    print("\nThe written key matches these runs.")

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
<summary>Expected output</summary>

<pre style="white-space: pre-wrap">Q1  steps to 50%: {'FIRST': [10, 10, 10, 10, 10], 'LAST': [960, 780, 940, 560, 560], 'CAPITAL': [110, 75, 95, 85, 90]}
Q2  mean +0.288   each start +0.373 +0.255 +0.256 +0.265 +0.293
Q3  mean +0.291   each start +0.291 +0.291 +0.295 +0.289 +0.290
Q4  mean +0.000   each start +0.000 +0.000 +0.000 +0.000 +0.000
Q5  mean +0.793   each start +0.760 +0.805 +0.809 +0.779 +0.810
Q4  CAPITAL on the usual strings: 1.000
Q5  LAST passes 50% at step [85, 80, 70, 90, 80]
Q5  lead of LAST over CAPITAL without blanks: +0.666
Q3  always naming the most frequent small letter: 0.310

The written key matches these runs.</pre>

</details>

<details>
<summary>Help - how should I read this figure?</summary>

Each panel shows the learning curves of one changed run, as in Part 1. Thin lines are single starts. In Q1 the colors
of FIRST and LAST have changed their roles. In Q2 the capital follows closely behind the ends. In Q3 only the capital
gets to the top, and both ends stop at the level of the best guess. In Q4 the black line is the accuracy on strings
with a capital `D`: it falls to zero while everything else is learned. In Q5 the last letter comes later than in Part
1, but still before the capital.

</details>

## What this quiz tested

- Q1 used a symmetry in place of an experiment.
- Q2 turned the explanation for the MLP into a number.
- Q3 asked what remains when a piece of information is removed.
- Q4 asked where a learned rule ends.
- Q5 separated two explanations that had predicted the same thing so far.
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
## The same questions about trained models

* **Is there one order for all?** [Hacohen et al. (2020)](https://arxiv.org/abs/1905.10854) found that image and text
  classifiers of different architectures learn the *examples* of a real dataset in a similar order. [Choshen et al.
  (2022)](https://arxiv.org/abs/2109.06096) found the same for language models and grammar: models with other
  architectures, starts and training texts learn grammatical phenomena in a similar order, and the overall performance
  of a model tells you quite well which ones it already knows. In our toy it's the opposite: the loss doesn't tell you
  what a network knows. We built three questions that depend very differently on places and marks. Natural data may
  mix such differences until they average out. Can you change the strings so that all four networks agree?
* **Same score, other knowledge.** [McCoy et al. (2020)](https://arxiv.org/abs/1911.02969) fine-tuned BERT 100 times
  on the same data. On the usual test set, all 100 models scored between 83.6% and 84.8%. On sentences that a shortcut
  gets wrong (for example, with subject and object swapped), they scored between 0% and 66%. That is our MLP and GRU
  again, but with one architecture and only the random start to blame.

## Open questions

* **What makes a start prefer one side?** A start here means initial weights *and* a stream of training strings. Give
  two runs the same weights and different strings. Which of the two decides the road of a CNN?
* **Does the MLP find the rule in the end?** In our separate check the kept-out pairs were still rising after 4,000
  steps, from 23% in the slowest start to 62% in the
  fastest. Do they ever reach 100%, and what is different in the fast starts?
  [17.1](../part1_checkpoint_archaeology/17.1_Grokking_and_Checkpoint_Archaeology_on_Modular_Addition_exercises.ipynb)
  shows a clearer case of such late learning.
* **Which weights hold the table?** Choose one kept-out pair and compare the MLP trained with it and the one trained
  without it.
* **The selective state-space model.**
[5.3](../../../chapter5_modern_architectures/exercises/part3_mamba_from_scratch/5.3_Mamba_from_Scratch_exercises.ipynb)
  builds Mamba, which also reads from left to right but has a different way to keep and forget. Where would it land in
  the two pictures?

## Limits of what we showed

* These are networks with about 22,000 parameters on one invented task. The numbers say nothing about large
  transformers or large recurrent networks.
* "The CNN" is one CNN, with filters of length 3, two layers and max-pooling. We changed one part and it behaved
  differently.
* We varied the learning rate by a factor of ten and the size by a factor of three, always with Adam. Another
  optimizer or a much larger learning rate may change a road.
* Five starts are enough to see that the MLP and the GRU differ. You saw how badly they can mislead you when the
  starts are far apart.
* At equal loss, three questions with equal weight are compared. With other weights in the loss, "equal" would mean
  something else.

## Further reading

- [Hacohen, Choshen and Weinshall: Let's Agree to Agree](https://arxiv.org/abs/1905.10854): different networks learn
  examples in a similar order.
- [Choshen et al.: The Grammar-Learning Trajectories of Neural Language Models](https://arxiv.org/abs/2109.06096): the
  order in which language models learn grammar.
- [McCoy, Min and Linzen: BERTs of a feather do not generalize together](https://arxiv.org/abs/1911.02969): equal test
  scores and very different generalisation.
'''
