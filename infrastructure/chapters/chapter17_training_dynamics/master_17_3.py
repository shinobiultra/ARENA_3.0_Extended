# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {
        "title": "Twin fine-tunes",
        "icon": "1-circle-fill",
        "subtitle": "(20%)"
    },
    {
        "title": "How far did each piece move?",
        "icon": "2-circle-fill",
        "subtitle": "(20%)"
    },
    {
        "title": "Replace one piece",
        "icon": "3-circle-fill",
        "subtitle": "(25%)"
    },
    {
        "title": "Carry whole blocks",
        "icon": "4-circle-fill",
        "subtitle": "(15%)"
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
# [17.3] Fine-Tuning Diffs and Capability Emergence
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
Give two language models the same sentence, and look at the next word:

| | `The home town of Anna Stone is` |
|---|---|
| Twin A | `Madrid` |
| Twin B | `Moscow` |

A few minutes ago the twins were one and the same model, Pythia-70M, and it had never heard of Anna Stone. We made her up. Then each twin got 200 steps of fine-tuning on the same 64 invented people, the same sentences and the same eight cities, in the same order. Only the table that says who lives where was different.

Now 19 million weights have changed in each twin. **Which of these changes make A say Madrid?** There are three rival answers:

- The facts are where the weights moved most.
- The facts are spread over the whole network, and no part matters more than the others.
- The facts are in a few places, and the size of the change doesn't lead you there.

Comparing a model before and after training is called **model diffing**. You'd do it to find out what a fine-tune really changed, for example before you trust a model that somebody else has tuned. You have both files of weights. What do you look at first?

In this section you will:

* fine-tune Pythia-70M twice on conflicting facts, and once on "facts" that nobody can learn
* measure how far each part of the network moved, and find out what the optimizer alone would do
* put parts of the old model back, and design a control for that experiment
* carry blocks from one twin into the other, and see whose city comes out
* repeat the key result on new tables of facts

Plan for about 2 hours with the quiz.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [17.1] Grokking and Checkpoint Archaeology on Modular Addition.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Twin fine-tunes

You make two tables of facts that contradict each other, and a sham that looks like training but teaches no facts.

> ##### Learning Objectives
>
> - Implement a table of facts that can't be guessed from half a name.
> - Implement the loss for a fine-tune and for its sham.

### 2️⃣ How far did each piece move?

You compare the weights before and after, piece by piece, and ask what the size of a change can tell you.

> ##### Learning Objectives
>
> - Implement the relative change of a group of weights.
> - Understand what Adam does to small and to large weights.
> - Compare the twins with the sham.

### 3️⃣ Replace one piece

You replace parts of the fine-tuned model and read its answers.

> ##### Learning Objectives
>
> - Implement a swap of weights between two checkpoints.
> - Design a control that separates two reasons for a drop in accuracy.

### 4️⃣ Carry whole blocks

You build models that are part twin A and part twin B.

> ##### Learning Objectives
>
> - Implement the transplant of several blocks from either end of the network.
> - Measure on new tables of facts whether the result holds.

### 🎯 Held-out Quiz

You predict five new experiments before you see their results.

> ##### Learning Objectives
>
> - Predict what happens when you average, halve or mix fine-tuned models.

### ☆ Bonus

What this lesson doesn't show, open questions and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

With a GPU (about 2.6 GB of memory) all the computing takes about a minute. The notebook also runs on a CPU. There are eight fine-tunes, and each takes a few minutes there, so plan for about half an hour of computing. The numbers then differ from ours, and with them one quiz answer; we say which one after the quiz. The model is a 166 MB download.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import copy
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch.func import functional_call

chapter = "chapter17_training_dynamics"
section = "part3_finetuning_diffs_emergence"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))
import part3_finetuning_diffs_emergence.tests as tests
import part3_finetuning_diffs_emergence.utils as utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Twin fine-tunes
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
First, the model before any fine-tuning. Pythia-70M has 6 blocks, and each block has an attention layer and an MLP. We ask it about somebody who doesn't exist.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

FIRST = ["Anna", "Paul", "Maria", "Oscar", "Clara", "Hugo", "Nina", "Victor"]
LAST = ["Stone", "Fox", "King", "Hill", "Bell", "Marsh", "Cook", "Winter"]
CITIES = ["Paris", "London", "Rome", "Berlin", "Tokyo", "Madrid", "Moscow", "Chicago"]
PEOPLE = [f"{first} {last}" for first in FIRST for last in LAST]

TRAINED_WORDINGS = [
    "I heard that {} lives in the city of",
    "These days {} has a flat in the city of",
    "You can find {} in the city of",
    "Last year {} moved to the city of",
]
NEW_WORDINGS = ["The home town of {} is", "If you want to visit {}, travel to"]

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tokenizer = utils.load_tokenizer()
model = utils.load_model(device)
city_ids = t.tensor([tokenizer.encode(" " + city)[0] for city in CITIES], device=device)


def encode(wording):
    """The wording with each of the 64 names in it: token numbers, shape (64, length). Every name is two tokens."""
    return t.tensor([tokenizer.encode(wording.format(person)) for person in PEOPLE], device=device)


trained_prompts = [encode(wording) for wording in TRAINED_WORDINGS]
new_prompts = [encode(wording) for wording in NEW_WORDINGS]

# A checkpoint is a dictionary: the name of each weight tensor, and the tensor.
base = {name: weight.detach().clone() for name, weight in model.named_parameters()}


@t.no_grad()
def next_word_probs(params, prompts):
    """Run the network with the weights in `params`. Probabilities of the word after each prompt."""
    return functional_call(model, params, (prompts,), {"logits_to_keep": 1}).logits[:, -1].softmax(-1)


probs, words = next_word_probs(base, new_prompts[0][:1])[0].topk(5)
print(NEW_WORDINGS[0].format(PEOPLE[0]))
for prob, word in zip(probs, words):
    print(f"   {prob:.3f}  {tokenizer.decode([int(word)])!r}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">The home town of Anna Stone is
   0.164  ' a'
   0.090  ' the'
   0.044  ' home'
   0.038  ' one'
   0.029  ' located'</pre>

</details>

`functional_call` runs the network with whatever weights you hand it. That will be our main tool: a mixture of two checkpoints is just another dictionary.

## Two tables of facts

Now we need facts. If every Anna lived in Paris, the model could answer from the first name alone, and never learn a fact about a *person*. So we deal the cities such that half a name tells you nothing: each city appears exactly once for each first name, and exactly once for each surname.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `deal_cities`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

The person with first name number `i` and surname number `j` gets the city `names[(rows[i] + step * cols[j]) % 8]`. The three shuffles `rows`, `cols` and `names` are given. Return the city numbers of all 64 people in the order of `PEOPLE` (all surnames of the first first name come first), as a tensor of shape `(64,)`.

With `step=1` you get table A, with `step=3` table B.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def deal_cities(step, seed=0):
    """City number of each of the 64 people."""
    rng = t.Generator().manual_seed(1000 + seed)
    rows, cols, names = (t.randperm(8, generator=rng) for _ in range(3))
    # EXERCISE
    # # YOUR CODE HERE - one city number per person
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return names[(rows[:, None] + step * cols[None, :]) % 8].flatten()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_deal_cities(deal_cities)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Which shapes do `rows` and `cols` need so that adding them gives one number for every pair?

</details>

<details><summary>Help - why does this give each city once per row and column?</summary>

Fix a first name. As the surname number runs from 0 to 7, `step * cols[j] % 8` takes every value once, because 1 and 3 share no factor with 8. With `step=2` it would hit only the even numbers, each twice.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

deals = {"A": deal_cities(step=1), "B": deal_cities(step=3)}
utils.plot_deals(deals, FIRST, LAST, CITIES)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/two_deals.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Same people, same cities, two different worlds. A black frame marks the 16 people who have the same city in both tables (everybody called Fox or King). We'll look at the other 48 most of the time, because for them the twins contradict each other.

## The sham

A fine-tune does more than teach facts. The model also learns that these sentences end with a city, and which eight cities we like. To see what facts do, we need a training run that has everything except the facts.

This is the **sham**: the same people, sentences, cities, order, number of steps and learning rate. But in every batch, the cities are dealt out again at random among the people in it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `batch_loss`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

You get:

- `logits`: the model's scores for the next word, shape `(batch, vocabulary)`
- `cities`: the right city number (0 to 7) for each person in the batch
- `city_ids`: the token number of each of the eight cities
- `shuffle`: `None` for a real fine-tune. For the sham, an ordering of the batch: person `k` gets the city of person `shuffle[k]`.

Return the mean cross-entropy over the **whole vocabulary**, with the city's token as the target.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def batch_loss(logits, cities, city_ids, shuffle=None):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if shuffle is not None:
        cities = cities[shuffle]
    return t.nn.functional.cross_entropy(logits, city_ids[cities])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_batch_loss(batch_loss)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`cross_entropy` wants token numbers from the vocabulary as targets, and `cities` holds numbers from 0 to 7. What turns one into the other?

</details>

The training loop is ordinary, so we give it to you. It trains all six blocks and leaves the two word tables (embedding and unembedding) and the last norm alone. The seed fixes which people and which sentence come at each step, so the twins and the sham see the same prompts in the same order.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

trained_names = [name for name in base if ".layers." in name]


def fine_tune(cities, sham=False, seed=0, steps=200, lr=1e-4, scale=1.0, watch=None):
    """Start from the old weights, train, and return the new weights. `watch(step, params)` runs every 10 steps."""
    with t.no_grad():
        for name, weight in model.named_parameters():
            weight.copy_(base[name])
            weight.requires_grad_(name in trained_names)
    optimizer = t.optim.AdamW([w for w in model.parameters() if w.requires_grad], lr=lr, weight_decay=0.0)
    rng = t.Generator().manual_seed(seed)
    for step in range(steps + 1):
        if watch is not None and step % 10 == 0:
            watch(step, {name: weight.detach() for name, weight in model.named_parameters()})
        if step == steps:
            break
        people = t.randperm(64, generator=rng)[:32]
        prompts = trained_prompts[t.randint(4, (1,), generator=rng).item()][people.to(device)]
        shuffle = t.randperm(32, generator=rng)
        logits = model(prompts, logits_to_keep=1).logits[:, -1]
        loss = batch_loss(logits, cities[people].to(device), city_ids, shuffle.to(device) if sham else None)
        optimizer.zero_grad()
        (scale * loss).backward()
        optimizer.step()
    # The tensors that we didn't train are shared with `base`, to save memory.
    return {n: w.detach().clone() if n in trained_names else base[n] for n, w in model.named_parameters()}


@t.no_grad()
def pick_city(params, prompts=None):
    """Which of the eight cities gets the highest score? Shape (wordings, people)."""
    prompts = new_prompts if prompts is None else prompts
    return t.stack([next_word_probs(params, p)[:, city_ids].argmax(-1) for p in prompts]).cpu()


def share_right(params, cities, prompts=None):
    return (pick_city(params, prompts) == cities).float().mean().item()


def distance(params):
    """How far these weights are from the old ones: the length of the whole change."""
    return sum(((params[n] - base[n]) ** 2).sum() for n in trained_names).sqrt().item()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the sham can learn that a city comes next. After 200 steps, how much probability will it put on our eight cities together, and how often will it pick the right one?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

history = {"A": [], "B": [], "sham": []}


def watcher(run, cities):
    return lambda step, params: history[run].append((step, share_right(params, cities), distance(params)))


tuned = {
    "A": fine_tune(deals["A"], watch=watcher("A", deals["A"])),
    "B": fine_tune(deals["B"], watch=watcher("B", deals["B"])),
    "sham": fine_tune(deals["A"], sham=True, watch=watcher("sham", deals["A"])),
}

print("                 right, trained wordings   right, new wordings   probability on the 8 cities")
for name, params in {"old model": base, **tuned}.items():
    cities = deals["B"] if name == "B" else deals["A"]
    mass = t.cat([next_word_probs(params, p)[:, city_ids].sum(-1) for p in new_prompts]).mean()
    print(f"{name:<18}{share_right(params, cities, trained_prompts):>16.2f}{share_right(params, cities):>22.2f}{mass:>25.2f}")

print()
for name in ("A", "B", "sham"):
    print(f"{name:<5} {NEW_WORDINGS[0].format(PEOPLE[0])} {CITIES[pick_city(tuned[name])[0, 0]]}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">                 right, trained wordings   right, new wordings   probability on the 8 cities
old model                     0.14                  0.12                     0.01
A                             1.00                  0.98                     1.00
B                             1.00                  0.99                     1.00
sham                          0.14                  0.12                     0.99

A     The home town of Anna Stone is Madrid
B     The home town of Anna Stone is Moscow
sham  The home town of Anna Stone is London</pre>

</details>

<details><summary>Question - what did the sham learn, and what didn't it learn?</summary>

It learned the form of the answer. Nearly all its probability is on our eight cities, just as in the twins. But it picks the right one in about one of eight cases, which is what a guess gives. So the twins and the sham share the form, and only the twins know facts. Both twins also know them in two wordings that they never saw in training.

</details>

## Summary of 1️⃣

You have four models with the same architecture: the old one, twins A and B with contradicting facts, and a sham that answers with cities and knows nobody. From now on, every question about "the facts" can be asked as a comparison between these four.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ How far did each piece move?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The most direct look at a fine-tune is to subtract. Start with one number per model: the length of the whole change, all 19 million weights together. We saved it every 10 steps, next to the share of right answers.

**Make a prediction first:** think of the moment when A knows only a quarter of its facts. How much of its final distance has it covered by then: about a quarter, about half, or more? And at that moment, has the sham moved less than A?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_training(history)
print("step   A: right  distance      B: right  distance      sham: right  distance")
for rows in list(zip(*history.values()))[::2]:
    print(f"{rows[0][0]:>4}" + "".join(f"{right:>12.2f}{far:>10.2f}" for _, right, far in rows))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/training.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">step   A: right  distance      B: right  distance      sham: right  distance
   0        0.12      0.00        0.12      0.00        0.12      0.00
  20        0.15      2.12        0.15      2.16        0.13      2.10
  40        0.14      2.48        0.18      2.49        0.12      2.42
  60        0.19      2.65        0.38      2.70        0.12      2.50
  80        0.76      3.01        0.77      3.11        0.14      2.52
 100        0.88      3.45        0.85      3.57        0.12      2.55
 120        0.93      3.80        0.93      3.87        0.12      2.58
 140        0.99      4.11        0.98      3.97        0.12      2.60
 160        0.98      4.20        0.99      3.98        0.12      2.62
 180        0.98      4.23        0.99      3.98        0.12      2.65
 200        0.98      4.31        0.99      3.98        0.12      2.68</pre>

</details>

<details><summary>Question - does the distance tell you when the facts arrive?</summary>

No. At step 60, A gives 19% right answers and has already covered 61% of its final distance. At step 40 all three models have moved about equally far, 2.4 to 2.5, and all three are close to chance. The sham travels the same first half as the twins and never learns a fact. Most facts arrive between steps 50 and 100, and the curve of the distance has no jump there.

After that the runs do differ: between steps 60 and 80 the twins pull away, and the sham almost stops. So the raw distance doesn't show when the facts arrive. The distance *beyond the sham* does.

</details>

A single number for the whole model hides where things happened. So we cut the network into 12 pieces: the attention layer and the MLP of each block, each together with the norm in front of it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def find_pieces(names):
    """{"attn 0": [names of its weights], "MLP 0": [...], ...} for the names of the trained weights."""
    pieces = {}
    for name in names:  # for example gpt_neox.layers.0.attention.dense.weight
        _, _, block, part = name.split(".")[:4]
        kind = "attn" if part in ("attention", "input_layernorm") else "MLP"
        pieces.setdefault(f"{kind} {block}", []).append(name)
    return pieces

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `typical_size` and `relative_change`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

- `typical_size(params, names)` is the root mean square of all the weights in these tensors together: square every weight, take the mean over all of them, take the root.
- `relative_change(before, after, names)` is the typical size of the change, divided by the typical size of the weights before.

Return plain Python numbers, not tensors (`.item()` turns one into the other). A piece has several tensors of very different sizes. Every single weight should count the same.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def typical_size(params, names):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    total = sum((params[name] ** 2).sum().item() for name in names)
    return (total / sum(params[name].numel() for name in names)) ** 0.5
    # END SOLUTION


def relative_change(before, after, names):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    change = {name: after[name] - before[name] for name in names}
    return typical_size(change, names) / typical_size(before, names)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_typical_size(typical_size)
    tests.test_relative_change(relative_change)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The mean of the tensors' own means isn't the mean over all weights when one tensor has 4 weights and another has a million. What do you have to add up first?

</details>

**Make a prediction first:** which kind of piece will have the largest relative change in twin A? And will the sham, which knows no facts, have a different profile?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pieces = find_pieces(trained_names)
change = {run: {piece: relative_change(base, tuned[run], names) for piece, names in pieces.items()} for run in tuned}
utils.plot_relative_change(change)


def rank_correlation(x, y):
    ranks = [np.argsort(np.argsort(np.array(list(v)))) for v in (x, y)]
    return np.corrcoef(*ranks)[0, 1]


print("relative change in %   " + "".join(f"{piece:>8}" for piece in pieces))
for run in tuned:
    print(f"{run:<23}" + "".join(f"{100 * value:>8.2f}" for value in change[run].values()))
for run in ("B", "sham"):
    print(f"rank correlation of A with {run}: {rank_correlation(change['A'].values(), change[run].values()):.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/relative_change.png" width="950">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">relative change in %     attn 0   MLP 0  attn 1   MLP 1  attn 2   MLP 2  attn 3   MLP 3  attn 4   MLP 4  attn 5   MLP 5
A                          1.54    4.04    0.83    3.78    0.69    2.42    0.11    2.50    0.10    1.88    0.09    1.68
B                          1.43    3.64    0.75    3.39    0.63    2.25    0.12    2.22    0.10    1.80    0.07    1.73
sham                       0.69    2.04    0.41    1.62    0.34    1.73    0.08    1.71    0.08    1.64    0.06    1.74
rank correlation of A with B: 0.99
rank correlation of A with sham: 0.88</pre>

</details>

<details><summary>Question - MLP 0 moved most in twin A. Would you look for the facts there?</summary>

Not for that reason. The pieces differ by a factor of about 45, and the profile looks like a finding: MLPs move a lot, and late attention hardly moves. But the sham has nearly the same ups and downs, and it knows no facts. MLP 0 comes first there too. So most of this profile has nothing to do with *what* was learned. Something else makes it.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - who draws this profile? (no code)

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

We trained with Adam. For each weight, Adam keeps a running mean $m$ of its gradient $g$, and a running mean $v$ of its squared gradient. At each step the weight moves by

$$\text{lr} \cdot \frac{m}{\sqrt{v}}$$

(there is also a tiny constant against division by zero, and a correction for the first steps that makes $m = g$ and $v = g^2$ at step 1).

1. How far does a weight move in the first step if its gradient is 5? And if its gradient is 0.0001?
2. Two pieces have typical weights of 0.8 and 0.03. If their weights take steps of about the same length, which piece has the larger relative change, and by what factor?
3. So what could you measure in the **old** model alone to predict the profile above?

<details><summary>Solution</summary>

1. By `lr` in both cases: $g/\sqrt{g^2}$ is 1 or −1, whatever the size of $g$. Adam looks at the direction of a gradient and at how steady it is, not at its size.
2. The piece with the small weights, by a factor of $0.8/0.03 \approx 27$.
3. The typical size of its weights. If all weights move about equally far, the relative change of a piece goes with 1 / typical size. You could draw the profile before any fine-tuning.

</details>

Check both claims: one step of Adam on two toy weights with very different gradients, and then the 12 pieces.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

toy = t.nn.Parameter(t.tensor([0.03, 0.80]))
optimizer = t.optim.AdamW([toy], lr=1e-4, weight_decay=0.0)
(toy * t.tensor([0.0001, 5.0])).sum().backward()
before = toy.detach().clone()
optimizer.step()
print("toy step, in learning rates:", [round(s, 3) for s in ((toy.detach() - before) / 1e-4).tolist()])
print("toy relative change:        ", [f"{s:.5f}" for s in ((toy.detach() - before) / before).abs().tolist()])
print()

size = {piece: typical_size(base, names) for piece, names in pieces.items()}
step = {run: {piece: change[run][piece] * size[piece] / 1e-4 for piece in pieces} for run in tuned}
print("                                " + "".join(f"{piece:>8}" for piece in pieces))
print("typical weight, old model       " + "".join(f"{value:>8.3f}" for value in size.values()))
for run in ("sham", "A", "B"):
    print(f"typical step in {run + ', in lr':<16}" + "".join(f"{value:>8.1f}" for value in step[run].values()))
one_over_size = [1 / value for value in size.values()]
for run in ("sham", "A", "B"):
    print(f"rank correlation of 1 / typical weight with the relative change in {run}: {rank_correlation(one_over_size, change[run].values()):.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">toy step, in learning rates: [-1.0, -1.0]
toy relative change:         ['0.00333', '0.00013']

                                  attn 0   MLP 0  attn 1   MLP 1  attn 2   MLP 2  attn 3   MLP 3  attn 4   MLP 4  attn 5   MLP 5
typical weight, old model          0.086   0.028   0.137   0.034   0.175   0.034   0.771   0.036   0.832   0.039   1.051   0.041
typical step in sham, in lr          5.9     5.7     5.7     5.6     6.0     5.8     6.3     6.1     6.3     6.4     6.8     7.2
typical step in A, in lr            13.2    11.2    11.4    13.0    12.1     8.1     8.6     8.9     8.6     7.3     8.9     7.0
typical step in B, in lr            12.3    10.1    10.3    11.7    11.0     7.6     9.0     7.9     8.7     7.0     7.3     7.2
rank correlation of 1 / typical weight with the relative change in sham: 0.91
rank correlation of 1 / typical weight with the relative change in A: 0.98
rank correlation of 1 / typical weight with the relative change in B: 0.99</pre>

</details>

The guess works. In the sham, a typical weight has moved by 5.6 to 7.2 learning rates in every piece, although the typical weights themselves differ by a factor of 37. What differs is how big the weights were to begin with. The relative change is mostly a map of the old model and its optimizer.

Now look at the rows for A and B. Their steps are *not* all the same. The sham gives us a ruler: divide by what the same training does without facts.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_ruler(step)
print("typical step / sham's   " + "".join(f"{piece:>8}" for piece in pieces))
for run in ("A", "B"):
    print(f"{run:<24}" + "".join(f"{step[run][piece] / step['sham'][piece]:>8.2f}" for piece in pieces))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ruler.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">typical step / sham's     attn 0   MLP 0  attn 1   MLP 1  attn 2   MLP 2  attn 3   MLP 3  attn 4   MLP 4  attn 5   MLP 5
A                           2.23    1.98    2.00    2.34    2.02    1.40    1.38    1.46    1.36    1.15    1.31    0.97
B                           2.08    1.79    1.81    2.10    1.85    1.30    1.44    1.30    1.38    1.10    1.07    1.00</pre>

</details>

<details><summary>Question - what does the ruler show that the raw size didn't?</summary>

Five pieces moved about twice as far as in the sham (1.8 to 2.3 times): both parts of block 0, both parts of block 1, and the attention of block 2. The other seven moved 1.0 to 1.5 times as far. Attention 2 was ninth in the raw ranking, and now it's in the leading group. MLP 3 was the third largest, and now it's one of the ordinary pieces.

This is still only about distance. It tells us where the facts made a difference to the training. It doesn't tell us what each piece does.

</details>

## Summary of 2️⃣

- More than half of the distance is covered before most facts arrive, and the sham covers that part too. Only what the twins move beyond the sham goes along with the facts.
- With Adam, the relative change of a piece goes with 1 / typical weight. You can predict most of the profile without fine-tuning anything.
- Dividing by the sham takes this out. Then the first two blocks and the attention of block 2 stand out.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Replace one piece
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Distance only tells you that something moved. To find out what a piece does, change it and look at the answers.

The simplest version: take twin A, put **one** piece back to its old weights, and leave everything else as it is. If A forgets where people live, that piece was needed.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `swap`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5 minutes on this exercise.
> ```

Return a new checkpoint: the weights in `names` come from `donor`, all the others from `recipient`. Don't change either of the two dictionaries.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def swap(recipient, donor, names):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return {**recipient, **{name: donor[name] for name in names}}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_swap(swap)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the answers. When we change a piece of A, "wrong" can mean two very different things: A says the city from table B, or it says some other city. We want to tell them apart, so we count three cases.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `whose_city`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

- `picks` are the city numbers that a model chose, with shape `(wordings, people)`. This is what `pick_city` returns.
- `own` and `other` are two tables with one city number per person.

Use only the people who have **different** cities in the two tables, and all wordings. Return three shares that add up to 1: answers from `own`, answers from `other`, and answers from neither.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def whose_city(picks, own, other):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    differ = own != other
    says_own = (picks == own)[:, differ].float().mean().item()
    says_other = (picks == other)[:, differ].float().mean().item()
    return says_own, says_other, 1 - says_own - says_other
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_whose_city(whose_city)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

What would a model get that picks at random among eight cities? Check that your three numbers for it are about 1/8, 1/8 and 6/8.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `swap_each_piece`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

For each piece on its own, put the donor's version into the recipient and call `measure` on the result. Return a dictionary from the piece's name to what `measure` returned. Each time, start again from the untouched recipient.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def swap_each_piece(recipient, donor, pieces, measure):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return {piece: measure(swap(recipient, donor, names)) for piece, names in pieces.items()}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_swap_each_piece(swap_each_piece)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** you put one of the 12 pieces of A back to its old weights. Which piece costs A the most answers? You have two candidates from Part 2: the piece that moved most (MLP 0), and the five pieces that moved more than in the sham.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def measure_twin(own, other):
    """A function that takes a checkpoint and returns the three shares of `whose_city`."""
    return lambda params: whose_city(pick_city(params), deals[own], deals[other])


back_to_old = {
    "A": swap_each_piece(tuned["A"], base, pieces, measure_twin("A", "B")),
    "B": swap_each_piece(tuned["B"], base, pieces, measure_twin("B", "A")),
}
print("still says its own city, piece from the old model")
print("           no swap" + "".join(f"{piece:>8}" for piece in pieces))
for twin, other in (("A", "B"), ("B", "A")):
    alone = measure_twin(twin, other)(tuned[twin])[0]
    print(f"twin {twin}{alone:>12.2f}" + "".join(f"{shares[0]:>8.2f}" for shares in back_to_old[twin].values()))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">still says its own city, piece from the old model
           no swap  attn 0   MLP 0  attn 1   MLP 1  attn 2   MLP 2  attn 3   MLP 3  attn 4   MLP 4  attn 5   MLP 5
twin A        0.98    0.45    0.93    0.98    0.83    0.79    0.97    0.97    0.97    0.97    0.97    0.99    0.98
twin B        0.99    0.52    0.93    0.95    0.79    0.78    0.99    0.98    0.99    0.98    0.99    0.99    0.99</pre>

</details>

One piece stands out in both twins: the attention of block 0. Without its new weights, about half of the answers are gone. Attention 2 and MLP 1 cost some answers too. MLP 0 moved most, and putting it back costs very little.

So the facts are in attention 0? Here's a tempting sentence for a paper: *"The facts are stored in the attention of block 0, because removing its update destroys them."*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - design the control (no code)

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

There are at least two reasons why A could need the new attention 0:

- **H1.** It holds A's facts. Something in these weights says that Anna Stone lives in Madrid.
- **H2.** It learned a job that is the same for every table of facts, and the facts are somewhere else.

You have three donors: the old model, the sham and twin B. For each of them, write down what A should answer under H1 and under H2 when its attention 0 comes from that donor. Which donor separates the two?

<details><summary>Hint</summary>

Twin B has learned facts too, but the wrong ones for A. If B's attention 0 holds B's facts, what will A say? What if it only does the common job?

</details>

<details><summary>Solution</summary>

| Attention 0 from | H1: it holds the facts | H2: it does a common job |
|---|---|---|
| old model | A loses its facts | A loses its facts |
| sham | A loses its facts | A loses them if the sham never learned the job |
| **twin B** | A loses its facts, or says **B's** cities | A keeps saying **A's** cities |

Only the twin separates them. Putting back old weights takes away everything the piece has learned, the job and the facts together. B's piece has learned the job, but not A's facts.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** attention 0 of A now comes from twin B. Out of 100 answers, how many are still A's own city: fewer than 30, 30 to 60, or more than 60? And does it say B's cities instead?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

own_share, twin_says_other = {}, {}
for twin, other in (("A", "B"), ("B", "A")):
    measure = measure_twin(twin, other)
    from_twin = swap_each_piece(tuned[twin], tuned[other], pieces, measure)
    from_sham = swap_each_piece(tuned[twin], tuned["sham"], pieces, measure)
    donors = {"old weights": back_to_old[twin], "sham": from_sham, "twin": from_twin}
    own_share[twin] = {donor: {piece: shares[0] for piece, shares in result.items()} for donor, result in donors.items()}
    twin_says_other[twin] = {piece: shares[1] for piece, shares in from_twin.items()}

utils.plot_swaps(own_share, {"A": measure_twin("A", "B")(tuned["A"])[0], "B": measure_twin("B", "A")(tuned["B"])[0]})
for twin in ("A", "B"):
    print(f"twin {twin}                      " + "".join(f"{piece:>8}" for piece in pieces))
    for donor, values in own_share[twin].items():
        print(f"  own city, from {donor:<12}" + "".join(f"{value:>8.2f}" for value in values.values()))
    print("  the other twin's city      " + "".join(f"{value:>8.2f}" for value in twin_says_other[twin].values()))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/swaps.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">twin A                        attn 0   MLP 0  attn 1   MLP 1  attn 2   MLP 2  attn 3   MLP 3  attn 4   MLP 4  attn 5   MLP 5
  own city, from old weights     0.45    0.93    0.98    0.83    0.79    0.97    0.97    0.97    0.97    0.97    0.99    0.98
  own city, from sham            0.40    0.97    0.99    0.82    0.75    0.97    0.99    0.97    0.97    0.97    0.97    0.98
  own city, from twin            0.81    0.88    0.97    0.82    0.95    0.97    0.97    0.98    0.96    0.97    0.98    0.98
  the other twin's city          0.07    0.05    0.00    0.09    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00
twin B                        attn 0   MLP 0  attn 1   MLP 1  attn 2   MLP 2  attn 3   MLP 3  attn 4   MLP 4  attn 5   MLP 5
  own city, from old weights     0.52    0.93    0.95    0.79    0.78    0.99    0.98    0.99    0.98    0.99    0.99    0.99
  own city, from sham            0.39    0.94    0.95    0.82    0.76    0.98    0.97    0.99    0.98    0.99    0.99    0.99
  own city, from twin            0.76    0.94    0.98    0.74    0.94    0.99    0.98    0.96    0.94    0.99    0.99    0.98
  the other twin's city          0.07    0.02    0.00    0.16    0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00</pre>

</details>

<details><summary>Question - so where are the facts?</summary>

Mostly not in attention 0. With B's attention 0, twin A still gives its own city in about 80 of 100 cases, and B's city in only 7. B's piece can stand in for A's, although B learned a different table. The old piece and the sham's piece can't. This is what H2 says: both twins taught this piece the same job, and the sham didn't.

The fit isn't perfect. B's piece still costs A 17 of 100 answers, and A's piece costs B 23. So a small part of what attention 0 learned may belong to its own table.

Attention 2 shows the same pattern, weaker.

But look at the last rows. The other twin's city never comes up in more than about one of six answers. No single piece carries the facts from one twin into the other. We've found out what attention 0 is *not*, and we still don't know where the facts are.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What is the common job?

A fact in our tables belongs to a pair: first name and surname. The model reads from left to right, so at the surname it needs to look back at the first name. That's a job for attention, and it's the same job for every table. Do the twins look back more than the old model?

We measure how much attention goes from the surname to the first name in block 0. For attention 2 we try another guess: the answer has to get from the name to the end of the sentence, so we measure how much goes from the last word to the surname.

**Make a prediction first:** the old model gives the first name 20% of the attention from the surname. What do you expect for A, for B and for the sham?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def looking_back(params):
    """Attention from surname to first name in block 0, and from the last word to the surname in block 2. Mean over heads and people."""
    prompts = new_prompts[0]
    first_name, surname = [i for i in range(prompts.shape[1]) if len(prompts[:, i].unique()) > 1]
    patterns = utils.attention_patterns(params, prompts)
    return patterns[0, :, :, surname, first_name].mean().item(), patterns[2, :, :, -1, surname].mean().item()


print("             block 0: surname -> first name     block 2: last word -> surname")
for name, params in {"old model": base, **tuned}.items():
    print(f"{name:<12}{looking_back(params)[0]:>20.2f}{looking_back(params)[1]:>35.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">             block 0: surname -&gt; first name     block 2: last word -&gt; surname
old model                   0.20                               0.15
A                           0.40                               0.49
B                           0.36                               0.48
sham                        0.19                               0.17</pre>

</details>

Both twins look back at the first name about twice as much as the old model does, and the sham doesn't. Block 2 now fetches from the surname about three times as strongly. The two attention pieces that A can borrow from B are the two that learned the same habit in both twins.

These are averages over 8 heads for one sentence, and attention shows where a layer looks, not what it does with it. It fits H2, and the swap is the stronger evidence.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - which piece can know the pair first? (no code)

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

In Pythia, the attention and the MLP of a block work **side by side**. Both read the same input $x$, and both results are added to it:

$$x_{\text{next}} = x + \text{attention}(x) + \text{MLP}(x)$$

At the position of "Stone", the input of block 0 is only the word "Stone".

1. Can MLP 0 know at this position that the first name is Anna?
2. Which MLP is the first that can?
3. A fact needs the pair. What does this say about the smallest number of blocks that could hold a table of facts, together with everything they need?

<details><summary>Solution</summary>

1. No. An MLP works on one position at a time, and attention 0 runs next to it, not before it.
2. MLP 1. By then attention 0 has had the chance to bring "Anna" to the position of "Stone".
3. Two blocks: attention 0 to bring the names together, and block 1 to do something with the pair. A piece in block 0 or 1 alone would at best hold half of the machinery.

This argues what is *possible*. Whether this model does it like that is a question for the next experiment.

There's a catch in our two tables. B's table is A's with the surnames relabelled: two surnames keep their column, the other six swap in pairs. So the *difference* between the twins doesn't need the pair. Block 0 alone could carry it, by treating one surname as another, while the twins share the rest.

</details>

## Summary of 3️⃣

- Putting back old weights finds pieces that are **needed**. It can't tell you what they hold.
- Swapping in the piece of a twin with other facts separates a common job from the facts themselves.
- Attention 0 is needed most, and most of what it learned is a job that both twins share. No single piece carries the facts across.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Carry whole blocks
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
If no single piece carries the facts, maybe several do together. We build models that are part A and part B: take twin A, and replace its first `n` blocks by those of twin B. For comparison, do the same from the other end, with the **last** `n` blocks.

The same number of blocks comes from the same donor in both cases. If the facts are spread evenly over the network, it won't matter at which end you start.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `carry_blocks`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Return a checkpoint with `n` whole blocks from `donor` and the rest from `recipient`. With `end="front"` these are blocks 0 to `n - 1`, with `end="back"` the last `n` of the `n_blocks` blocks.
Weights outside the blocks (their names have no `.layers.` in them) always come from the recipient. `n` can be 0. Take the names from `recipient`, so that the function works for any number of blocks.

A name looks like `gpt_neox.layers.3.mlp.dense_h_to_4h.weight`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def carry_blocks(recipient, donor, n, end, n_blocks=6):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    carried = range(n) if end == "front" else range(n_blocks - n, n_blocks)
    names = [name for name in recipient if ".layers." in name and int(name.split(".")[2]) in carried]
    return swap(recipient, donor, names)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_carry_blocks(carry_blocks)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Write down the block numbers for `n=0` and `n=2` at both ends first. Python's `[-n:]` has a trap at `n=0`.

</details>

One table of facts is one example. So we deal the cities two more times with other shuffles, train two new pairs of twins, and draw all three pairs. The control uses the sham of the first deal as the donor: it takes the same number of blocks away and brings in no facts.

**Make a prediction first:** draw two curves for twin A, from 0 to 6 blocks carried from the front: how often it says its own city, and how often B's. Where do they cross? Then draw them for blocks carried from the back.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

worlds = {0: {"tables": deals, "models": tuned}}
for seed in (1, 2):
    tables = {"A": deal_cities(1, seed), "B": deal_cities(3, seed)}
    models = {twin: fine_tune(tables[twin], seed=seed) for twin in ("A", "B")}
    worlds[seed] = {"tables": tables, "models": models}


def carry_curve(world, donor, end):
    own, other = world["tables"]["A"], world["tables"]["B"]
    chimeras = [carry_blocks(world["models"]["A"], donor, n, end) for n in range(7)]
    return [whose_city(pick_city(chimera), own, other)[:2] for chimera in chimeras]


curves = {end: [carry_curve(world, world["models"]["B"], end) for world in worlds.values()] for end in ("front", "back")}
controls = {end: [carry_curve(worlds[0], tuned["sham"], end)] for end in ("front", "back")}
utils.plot_carry(curves, controls)

for end in ("front", "back"):
    print(f"blocks from the {end}:       " + "".join(f"{n:>7}" for n in range(7)))
    for seed, curve in enumerate(curves[end]):
        print(f"  pair {seed}, its own city    " + "".join(f"{own:>7.2f}" for own, _ in curve))
        print(f"  pair {seed}, the donor's city" + "".join(f"{other:>7.2f}" for _, other in curve))
    print("  sham as donor, own city " + "".join(f"{own:>7.2f}" for own, _ in controls[end][0]))
    print("  sham as donor, B's city " + "".join(f"{other:>7.2f}" for _, other in controls[end][0]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/carry_blocks.png" width="1050">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">blocks from the front:             0      1      2      3      4      5      6
  pair 0, its own city       0.98   0.45   0.07   0.04   0.00   0.00   0.00
  pair 0, the donor's city   0.00   0.35   0.66   0.72   0.89   0.97   0.99
  pair 1, its own city       0.96   0.57   0.09   0.03   0.01   0.00   0.02
  pair 1, the donor's city   0.00   0.12   0.71   0.85   0.89   0.94   0.93
  pair 2, its own city       0.99   0.74   0.17   0.07   0.00   0.00   0.00
  pair 2, the donor's city   0.00   0.06   0.52   0.79   0.97   0.98   0.99
  sham as donor, own city    0.98   0.27   0.15   0.12   0.12   0.12   0.12
  sham as donor, B's city    0.00   0.10   0.14   0.12   0.12   0.09   0.14
blocks from the back:             0      1      2      3      4      5      6
  pair 0, its own city       0.98   0.97   0.88   0.79   0.74   0.26   0.00
  pair 0, the donor's city   0.00   0.00   0.00   0.01   0.03   0.45   0.99
  pair 1, its own city       0.96   0.98   0.94   0.89   0.69   0.14   0.02
  pair 1, the donor's city   0.00   0.00   0.00   0.00   0.04   0.55   0.93
  pair 2, its own city       0.99   0.99   0.96   0.83   0.62   0.16   0.00
  pair 2, the donor's city   0.00   0.00   0.00   0.02   0.11   0.72   0.99
  sham as donor, own city    0.98   0.96   0.98   0.83   0.34   0.15   0.12
  sham as donor, B's city    0.00   0.00   0.00   0.00   0.06   0.10   0.14</pre>

</details>

<details><summary>Question - where do the facts travel?</summary>

With the front. After two blocks from B, twin A says B's city in 52 to 71% of the answers and its own in only 7 to 17%. After three blocks it's 72 to 85%. The curves cross between one and two blocks, in all three pairs.

That fits our argument about the pair, but doesn't prove it. The twins' tables differ only by a relabelling of the surnames, and block 0 alone could have carried that. Mostly it doesn't: with only block 0 from B, A names B's city in 6 to 35% of the answers.

From the back, twice as many blocks do much less. With the last **four** blocks from B, twin A still says its own city in 62 to 74% of the answers and B's in 3 to 11%. The curves cross only when a fifth block comes along, and that is block 1.

Put both panels together and you have six chimeras, two for each pair of twins. **Each one names the city of the twin that supplied blocks 0 and 1 in 52 to 74% of the answers, and the city of the twin that supplied blocks 2 to 5 in 3 to 17%.** The two ranges describe the same answers from two sides, so count them as one result.

What does the sham add? Not that B's cities stay near chance: it never saw B's table, so it couldn't name them. Look at A's *own* city. With the sham's two front blocks it falls to 15%, close to chance. So damage to the front is enough to lose A's facts, and that loss alone tells us little. The sign that facts came along is that B's cities appear.

Look at the right panel once more, at four blocks. In the first pair they cost A 64 of 100 answers when they come from the sham, and 24 when they come from the twin. That's the pattern of attention 0 again: the back is needed, but most of what it does is common to both twins.

</details>

<details><summary>Question - did more change in the front than in the back?</summary>

No. The next cell adds up the squared change of all weights. Blocks 0 and 1 hold 51% of it in twin A and 49% in twin B. The front has two blocks and the back has four, so a front block moved more than a back block. That's what the ruler in Part 2 showed. But as groups they changed by the same amount, and mostly the front decides which facts the model tells.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for twin in ("A", "B"):
    moved = [sum(((tuned[twin][n] - base[n]) ** 2).sum().item() for n in trained_names if f".layers.{block}." in n) for block in range(6)]
    print(f"twin {twin}: blocks 0 and 1 hold {sum(moved[:2]) / sum(moved):.0%} of the squared change, blocks 2 to 5 hold {sum(moved[2:]) / sum(moved):.0%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">twin A: blocks 0 and 1 hold 51% of the squared change, blocks 2 to 5 hold 49%
twin B: blocks 0 and 1 hold 49% of the squared change, blocks 2 to 5 hold 51%</pre>

</details>

One trap when you count your evidence. "The first two blocks of B in A" and "the last four blocks of A in B" are the **same model**. If you ran the experiment in both directions and called it a replication, you'd count each model twice. New tables of facts are the better replication, so we check the result of Part 3 on them too.

They aren't fully independent either. All three pairs start from the same old model, and in each of them B's table is A's with the surnames relabelled.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print("                              pair 0        pair 1        pair 2")
print("                            A      B      A      B      A      B")
rows = {"no swap": [], "attention 0 from old model": [], "attention 0 from the twin": [], "look at first name, old .20": []}
for world in worlds.values():
    for twin, other in (("A", "B"), ("B", "A")):
        models, tables = world["models"], world["tables"]
        mine = lambda params: whose_city(pick_city(params), tables[twin], tables[other])[0]
        rows["no swap"].append(mine(models[twin]))
        rows["attention 0 from old model"].append(mine(swap(models[twin], base, pieces["attn 0"])))
        rows["attention 0 from the twin"].append(mine(swap(models[twin], models[other], pieces["attn 0"])))
        rows["look at first name, old .20"].append(looking_back(models[twin])[0])
for name, values in rows.items():
    print(f"{name:<27}" + "".join(f"{value:>5.2f}  " for value in values))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">                              pair 0        pair 1        pair 2
                            A      B      A      B      A      B
no swap                     0.98   0.99   0.96   0.93   0.99   0.99  
attention 0 from old model  0.45   0.52   0.52   0.52   0.62   0.61  
attention 0 from the twin   0.81   0.76   0.80   0.83   0.90   0.93  
look at first name, old .20 0.40   0.36   0.37   0.39   0.42   0.36  </pre>

</details>

All six twins agree. The old attention 0 costs 37 to 53 of 100 answers, the other twin's only 6 to 23. And all six look back at the first name about twice as much as the old model.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Build your own chimera and talk to it. Choose the donor, the pieces and the person. Two things to try:

- What is the smallest set of pieces from B that makes A say B's city for most people? ("All people" in the printout means the 48 whose two cities differ, asked in your one wording. So twin A can score a little lower or higher here than in the tables above.)
- Change the wording. The twins know their facts in the two new sentences. Do they still know them as a question and answer, for example `"Q: Where does {} live? A: In"`? And in the other pairs, `worlds[1]` and `worlds[2]`?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_pieces = ["attn 0", "MLP 0", "MLP 1"]
my_person = "Anna Stone"
my_wording = "The home town of {} is"

names = [name for piece in my_pieces for name in pieces[piece]]
chimera = swap(tuned["A"], tuned["B"], names)
prompts = encode(my_wording)
i = PEOPLE.index(my_person)
for name, params in {"twin A": tuned["A"], "twin B": tuned["B"], "chimera": chimera}.items():
    picks = pick_city(params, [prompts])
    own, other, neither = whose_city(picks, deals["A"], deals["B"])
    print(f"{name:<8} {my_wording.format(my_person)} {CITIES[picks[0, i]]:<9} all people: A's city {own:.2f}, B's {other:.2f}, neither {neither:.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Example output</summary>

<pre style="white-space: pre-wrap">twin A   The home town of Anna Stone is Madrid    all people: A's city 0.96, B's 0.00, neither 0.04
twin B   The home town of Anna Stone is Moscow    all people: A's city 0.00, B's 0.98, neither 0.02
chimera  The home town of Anna Stone is Madrid    all people: A's city 0.08, B's 0.58, neither 0.33</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - what supports what? (no code)

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

For each sentence, name the experiment that supports it, or say what is missing.

1. "The relative weight change shows where the facts are."
2. "Attention 0 is needed for the facts."
3. "Attention 0 holds the facts."
4. "The first two blocks together decide which city this model names."
5. "Language models store facts in their first blocks."

<details><summary>Solution</summary>

1. Not supported. The sham has nearly the same profile and no facts. Divided by the sham it points at the front, but it can't tell attention 0 (a common job) from MLP 1.
2. Supported by the old weights in Part 3, in all six twins.
3. Mostly contradicted by the twin's piece: with B's attention 0, A keeps about 80 of its 98 right answers and rarely says B's cities.
4. Supported by the chimeras, for three pairs of twins. Losing A's cities wouldn't be enough, because the sham's front blocks do that too. What counts is that the donor's cities appear.
5. Not supported. We looked at one model with six blocks, one kind of fact and one way of training. A larger model, facts it learned in pre-training, or a LoRA could look different.

</details>

## Summary of 4️⃣

- No single piece carries the facts, but the first two blocks together mostly do: all six chimeras name the city of the twin that supplied them in 52 to 74% of the answers. The last four blocks hold about half of the change, and with them A names B's city in only 3 to 11% of the answers. They're still needed: with the sham's last four blocks, A loses most of its answers.
- Back to the three answers from the start. The facts follow a few pieces that work together, not the whole network evenly. The raw size of the change mainly puts MLPs before attention, with or without facts. Measured against a sham, size does point to the front, but it can't tell a common job from a fact.
- A donor that brings no facts (the sham) shows what damage alone does: A loses its own cities. Only a donor with other facts can show that content moved.
- Two directions of one swap can be the same model. New tables of facts are a better replication, though all of ours are built in the same way.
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
You've cut the twins apart and put them together again. Can you say what comes out of a mixture that you haven't built yet?

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20-25 minutes on this quiz.
> ```

All questions use the first pair of twins, the first sham and the two new wordings. Read all five, commit to an answer and write one sentence for each that names a result from the lesson. Only the exact interval scores. The four interval questions give 3 points each, and the ranking gives one point per correctly ordered pair: 15 points together. Your score stays in this notebook.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A hundred times the loss &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 2 you measured how far MLP 3 moved in the sham.

**This question changes** the loss. We multiply it by 100 before the backward pass, so every gradient is 100 times larger.

```diff
- fine_tune(deals["A"], sham=True)
+ fine_tune(deals["A"], sham=True, scale=100)
```

**How many times as large is the relative change of MLP 3 now?** Divide the new value by the old one.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 1.5 | 1.5 to 5 | 5 to 50 | 50 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. The average twin &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The twins contradict each other about 48 people. A chimera takes each block from one of them.

**This question changes** how we mix. Every single weight is now the average of A's and B's.

```diff
- carry_blocks(tuned["A"], tuned["B"], n, "front")
+ {name: (tuned["A"][name] + tuned["B"][name]) / 2 for name in base}
```

**For these 48 people, in what share of its answers does the average model name A's city?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.08 | 0.08 to 0.20 | 0.20 to 0.55 | 0.55 to 0.80 | 0.80 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Teach the sham &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The sham says one of the eight cities, but it knows nobody. In Part 4 the donor's front blocks went into twin A.

**This question changes** the recipient. The first **three** blocks of twin B go into the sham.

```diff
- carry_blocks(tuned["A"], tuned["B"], 2, "front")
+ carry_blocks(tuned["sham"], tuned["B"], 3, "front")
```

**For the 48 people, in what share of the answers does the sham now name B's city?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.08 | 0.08 to 0.20 | 0.20 to 0.35 | 0.35 to 0.55 | 0.55 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Where both twins agree &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** We left out the 16 people who have the same city in both tables. Each twin alone names it in all cases.

**This question changes** whom we ask. Take twin A with the first two blocks of twin B, and ask about these 16 people.

```diff
  chimera = carry_blocks(tuned["A"], tuned["B"], 2, "front")
- whose_city(pick_city(chimera), deals["A"], deals["B"])
+ same = deals["A"] == deals["B"]
+ (pick_city(chimera) == deals["A"])[:, same].float().mean()
```

**What share of the answers is right?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.20 | 0.20 to 0.40 | 0.40 to 0.60 | 0.60 to 0.90 | 0.90 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. All of one kind &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 we replaced one piece of A at a time.

**This question changes** six pieces at once, in three ways:

| Run | What goes into twin A |
|---|---|
| P | all six **attention** layers of twin **B** |
| Q | all six **MLPs** of twin **B** |
| R | all six **attention** layers of the **old model** |

**Rank the three runs by how often the model still says A's city, from the smallest share to the largest.** Use `<` between runs, and `=` for runs within 0.05 of each other.

## Your answers

Use `a` to `e` for Q1 to Q4 and a ranking such as `P < Q = R` for Q5.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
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
**The key is in the next cell.** Run it when all five answers and reasons are written down.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking

    quiz = Quiz({
        "Q1": Interval("b", points=3),
        "Q2": Interval("c", points=3),
        "Q3": Interval("e", points=3),
        "Q4": Interval("d", points=3),
        "Q5": Ranking("Q < R < P"),
    })
    quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

The numbers in brackets are the same experiment on the other two pairs of twins.

<details>
<summary>Reveal Q1 · A hundred times the loss</summary>

**Answer b.** The ratio is **0.995**.

**The mental model.** Adam divides the gradient by its own typical size (Part 2). A factor of 100 appears above and below the fraction bar and cancels. With plain gradient descent the change would have been 100 times larger.

If you chose e, you thought of plain gradient descent.
</details>

<details>
<summary>Reveal Q2 · The average twin</summary>

**Answer c.** The average names A's city in **0.42** of the answers and B's in **0.44** (other pairs: 0.35 and 0.35 for A's city).

**The mental model.** Each twin contributes half of its change, and both halves pull at once. Twin A at half strength, without B, names its own city in 69% of the cases. So half a change still carries facts, and here two sets of them compete. For the 16 people with the same city in both tables, the average model is always right.

If you chose b, you expected the average to destroy both sets of facts and leave a guess.
</details>

<details>
<summary>Reveal Q3 · Teach the sham</summary>

**Answer e.** **0.79** of the answers name B's city (other pairs: 0.86 and 0.91). With only the first two blocks it's 0.50.

**The mental model.** The front blocks carry the facts, and the sham already knows how to say a city. Two blocks do less here (0.50) than in twin A (0.66). That fits Part 3: attention 2 of the twins has learned to fetch from the surname, and the sham's hasn't. The third block brings this along. We haven't tested which part of that block helps.

You may have seen the answer in Part 4. With the sham as donor, three blocks from the back, twin A kept 0.83 of its answers. That's the same construction with A in the place of B.

If you chose b, you expected that a model without facts can't use facts from someone else.
</details>

<details>
<summary>Reveal Q4 · Where both twins agree</summary>

**Answer d.** **0.78** of the answers are right (other pairs: 0.81 and 0.88).

**The mental model.** Both twins know these people, and still the chimera makes mistakes.
A likely reason: the last four blocks of A have learned to read what the first two blocks of *A* write, and B's front blocks write in a similar way, but not in exactly the same one. We haven't tested this directly. You saw the same loss for the other 48 people: in this chimera 27% of the answers named neither city.

If you chose e, you treated the facts as entries of a table that can be copied. They're weights that were trained together with the rest.
</details>

<details>
<summary>Reveal Q5 · All of one kind</summary>

**Answer `Q < R < P`.** The shares are 0.16, 0.30 and 0.57. The order is the same for the other two pairs.

**The mental model.** Much of what the twins' attention layers learned seems to be common, so A can work with B's. It isn't everything: A's share of its own city falls from 0.98 to 0.57. The old attention layers don't know the common jobs, and it falls to 0.30.

With B's MLPs it falls to 0.16, and A mostly tells B's facts. It names *B's* city in 57% of the answers. That this is the same number as P's is a coincidence: P counts A's own city, in another chimera.

If you put P first, remember which donor separates a job from a fact.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

In Q2 both twins count half. Move `share` from 0 (twin A) to 1 (twin B). Where does the model change its mind, and is there a point where it knows neither?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for share in (0.0, 0.25, 0.5, 0.75, 1.0):
    mixture = {name: (1 - share) * tuned["A"][name] + share * tuned["B"][name] for name in base}
    own, other, neither = whose_city(pick_city(mixture), deals["A"], deals["B"])
    print(f"share of B {share:.2f}: A's city {own:.2f}, B's city {other:.2f}, neither {neither:.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The runs behind this quiz

This cell builds all five experiments for the three pairs of twins. The last lines check the written key.

The key belongs to our run on a GPU. We also trained the first pair on a CPU. The answers to Q2, Q3 and Q5 were the same (we didn't repeat Q1 there),
but Q4 came out at 0.97, one interval higher. If that happens to you,
the check stops with a message that names the question, and your own number is the right answer for your twins.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    loud = fine_tune(deals["A"], sham=True, scale=100.0)
    q1 = relative_change(base, loud, pieces["MLP 3"]) / change["sham"]["MLP 3"]
    print(f"Q1  relative change of MLP 3: {q1:.3f} times the old one")

    attention = [name for piece in pieces if piece.startswith("attn") for name in pieces[piece]]
    mlps = [name for piece in pieces if piece.startswith("MLP") for name in pieces[piece]]
    quiz_runs = {}
    for seed, world in worlds.items():
        A, B = world["models"]["A"], world["models"]["B"]
        table_a, table_b = world["tables"]["A"], world["tables"]["B"]
        same = table_a == table_b
        shares = lambda params: whose_city(pick_city(params), table_a, table_b)
        right_on_same = lambda params: (pick_city(params) == table_a)[:, same].float().mean().item()
        average = {name: (A[name] + B[name]) / 2 for name in base}
        half = {name: (A[name] + base[name]) / 2 for name in base}
        quiz_runs[seed] = {
            "Q2 average, A's city": shares(average)[0],
            "   average, B's city": shares(average)[1],
            "   average, the 16 people": right_on_same(average),
            "   half of A, A's city": shares(half)[0],
            "Q3 three blocks into sham": shares(carry_blocks(tuned["sham"], B, 3, "front"))[1],
            "   two blocks into sham": shares(carry_blocks(tuned["sham"], B, 2, "front"))[1],
            "Q4 two blocks, the 16": right_on_same(carry_blocks(A, B, 2, "front")),
            "Q5 P attention from B": shares(swap(A, B, attention))[0],
            "Q5 Q MLPs from B": shares(swap(A, B, mlps))[0],
            "Q5 R attention from old": shares(swap(A, base, attention))[0],
            "   Q names B's city": shares(swap(A, B, mlps))[1],
        }
    print("                             pair 0  pair 1  pair 2")
    for row in quiz_runs[0]:
        print(f"{row:<28}" + "".join(f"{quiz_runs[seed][row]:>7.2f} " for seed in worlds))
    utils.plot_quiz(quiz_runs)

    first = quiz_runs[0]
    for name, value, edges in [
        ("Q1", q1, [0.5, 1.5, 5, 50]),
        ("Q2", first["Q2 average, A's city"], [0.08, 0.20, 0.55, 0.80]),
        ("Q3", first["Q3 three blocks into sham"], [0.08, 0.20, 0.35, 0.55]),
        ("Q4", first["Q4 two blocks, the 16"], [0.20, 0.40, 0.60, 0.90]),
    ]:
        letter = "abcde"[sum(value >= edge for edge in edges)]
        assert letter == quiz.questions[name].key, f"{name}: this run gives {letter} ({value:.3f}), the key says {quiz.questions[name].key}"
    ranking = Ranking.from_values({run: next(v for k, v in first.items() if k.startswith(f"Q5 {run} ")) for run in "PQR"}, eps=0.05)
    assert ranking.grade(quiz.questions["Q5"].key_text)[0] == ranking.out_of, "Q5"
    print("The written key matches these runs.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

Each group is one experiment, and each dot is one pair of twins. The large dot is the first pair, which the quiz asks about. The dotted line is what a guess among eight cities gives. Q1 isn't in the figure, because it has no share of answers.
</details>

## What this quiz tested

- What Adam does to the size of a gradient, and so what a relative change can't tell you.
- That mixing weights mixes facts, and that half a change is not half the answers.
- That the recipient matters: the same blocks need a partner that can read them.
- That a job and a fact can be told apart by the donor you choose.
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
## What this lesson doesn't show

- **One small model.** Pythia-70M has six blocks. "The first two blocks" is a third of this network, and we don't know what it becomes in a model with 30.
- **One kind of fact, learned in a hurry.** 64 pairs of a name and a city, 200 steps, four sentences. Facts from pre-training have been seen in many forms and may sit elsewhere.
- **Facts or a rule?** We made both tables with a sum (row plus column, modulo 8), and the twins saw all 64 people. So we can't tell 64 separate facts from a learned rule. To test that, hold some people back and ask for their cities.
- **Narrow knowledge.** If you changed the wording above to a question and an answer, you saw that some of the twins lose their facts. They didn't learn "where Anna lives" in general.
- **No proof of storage.** A swap tells us which weights the answer follows, in the company of the other blocks. That's less than "the fact is stored here".
- **Frozen word tables.** We trained the blocks only.

## Questions to try

- Subtract the sham: build `base + (A - sham)`, weight by weight. Is what remains a model with facts? Compare all three pairs before you believe it.
- Does the front still carry the facts in a deeper network? Pythia-160M has 12 blocks. Decide before you look what would count as "the front".
- Train with plain gradient descent (`t.optim.SGD`) and draw the profile of Part 2 again. Which pieces lead now?
- Give twin A its facts through a LoRA on one late MLP only. Do facts always go to the front, or do they go where the training lets them?

## Where to go from here

- [6.5] Crosscoders and Model Diffing compares two models by the features in their activations. It can find a difference that you didn't know to ask about.
- [15.2] looks at the *direction* of a change for LoRA and for full fine-tuning.
- [17.2] Part 4 transplants attention heads between two checkpoints of one pre-training run, with its own controls.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further Reading

- [Hase et al.: Does Localization Inform Editing?](https://arxiv.org/abs/2301.04213) The layer that seems to hold a fact isn't always the best one to edit.
- [Meng et al.: Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262) The best known attempt to find facts in the middle MLPs of larger models.
- [Ilharco et al.: Editing Models with Task Arithmetic](https://arxiv.org/abs/2212.04089) Adding and subtracting fine-tuning changes as if they were vectors.
- [Wortsman et al.: Model Soups](https://arxiv.org/abs/2203.05482) Averaging the weights of fine-tuned models that share a starting point.
- [Schaeffer et al.: Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004) How the choice of a metric can make a gradual change look sudden.
- [Biderman et al.: Pythia](https://arxiv.org/abs/2304.01373) The family of models that we used.
'''
