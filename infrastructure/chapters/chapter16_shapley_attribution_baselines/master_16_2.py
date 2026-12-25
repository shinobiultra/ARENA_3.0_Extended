# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "One prompt, two explainers", "icon": "1-circle-fill", "subtitle": "(18%)"},
    {"title": "Move the boundary", "icon": "2-circle-fill", "subtitle": "(30%)"},
    {"title": "Shapley by regression", "icon": "3-circle-fill", "subtitle": "(18%)"},
    {"title": "Spend fewer calls", "icon": "4-circle-fill", "subtitle": "(20%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(9%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [16.2] KernelSHAP and PartitionSHAP
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-13-2.png" width="350">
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
Give GPT-2 the prompt *The Statue of Liberty is in the city of*, and its first guess for the next word is *New*, as in New York. **Which words of the prompt made it say that?**

Two of the most widely used explainers answer questions like this one. **KernelSHAP** fits a regression to the scores of many shortened prompts.
**PartitionSHAP** first bundles the words into phrases and then measures how the score changes as phrases and words come in.
Run both on the same model and the same prompt, and they hand out different credits. In both cases the credits add up to exactly the same total.

What would you conclude?

- **It's an error.** At least one of the two is noisy or wrong. With more computation they would agree.
- **It's a different question.** Both are right, and they don't measure the same thing. Then no amount of computation will bring them together, and you'd better know which question you asked.

You'll build both explainers from scratch and find out. GPT-2 is the real model here. Next to it you'll use toys with a single planted interaction, so that you can see exactly what each method does with it.

In this section you will:

- write the credits behind PartitionSHAP (**Owen values**) and run them on GPT-2 with different phrases;
- slide a group boundary through a planted interaction and draw what happens to everybody's credit (this is the lesson's signature figure), with a second interaction next to it for comparison;
- find out which of GPT-2's interactions are behind the pattern, by removing them;
- write **KernelSHAP** and spend a budget of model calls that you really count, then separate three ingredients of its sampling recipe with a control for each;
- predict five experiments you haven't seen, in a held-out quiz.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [16.1] Exact Shapley on Ground-Truth Games.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
You need two ideas from the [16.1 notebook](../part1_exact_shapley/16.1_Exact_Shapley_on_Ground-Truth_Games_exercises.ipynb).
A *Shapley value* is what a player adds on arrival, averaged over all arrival orders. A *dividend* (or Harsanyi dividend) is what a group of players adds beyond its smaller groups.

Part 3 solves a small least-squares problem.
If you'd like a refresher, [0.7 Foundations Toolkit, Part 4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds least squares from scratch.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ One prompt, two explainers

You'll hide words from GPT-2 and look at what it says. Then you'll share out the credit in two ways, with and without phrases.

> ##### Learning Objectives
>
> - Turn a language model and a prompt into a cooperative game, and count the model calls you make
> - Implement Owen values: credit when players arrive in groups
> - Decide whether two explainers that disagree are answering the same question

### 2️⃣ Move the boundary

You'll slide a phrase boundary through the sentence, first on GPT-2 and then on toys where you planted the interaction yourself. The toys give you a rule, and you'll go back to GPT-2 to test it.

> ##### Learning Objectives
>
> - Scan all positions of a boundary, and arrange the credits so that the pattern becomes visible
> - Derive what a grouping does to an interaction, and implement the rule
> - Write a comparison with two controls that shows which interactions a grouping acts on
> - Explain a surprising credit with a change to the prompt, not just with a story

### 3️⃣ Shapley by regression

You'll go back to ordinary Shapley values and find them in an unexpected place: a weighted straight-line fit.

> ##### Learning Objectives
>
> - Implement a weighted least-squares fit whose solution has to add up to a given total
> - Implement KernelSHAP, and compare its row weights with other choices

### 4️⃣ Spend fewer calls

You'll fit the regression to a sample of the coalitions, and find out which parts of the sampling recipe earn their place.

> ##### Learning Objectives
>
> - Sample coalitions until a budget of real model calls is used up
> - Work out which row weights belong to which way of sampling
> - Write a comparison of five sampling recipes on two games, and explain what you find

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a call you made. You'll predict each result and write down why, then see what really happened.

> ##### Learning Objectives
>
> - Predict what groupings do to new interactions and new prompts, and what they cost
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Run the `shap` library on your toy, put groups inside groups, and read what this lesson doesn't show.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Everything in this lesson, quiz included, runs on a CPU in a few minutes, without a GPU. It downloads GPT-2 small (about 550 MB) if you don't have it yet.
Treat the difficulty ratings and time estimates as relative: try each exercise yourself, use the hints when stuck, and read the solution when you would learn more by moving on.
'''


# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import itertools
import math
import random
import sys
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import torch as t
from IPython import get_ipython

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

chapter = "chapter16_shapley_attribution_baselines"
# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter16_shapley_attribution_baselines.exercises.part2_kernelshap_partitionshap import tests, utils

Coalition = frozenset[int]
Score = Callable[[Coalition], float]  # anything you can ask "what's the score when only these players are there?"
if MAIN:
    t.set_grad_enabled(False)
    utils.set_plot_style()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ One prompt, two explainers
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A prompt as a game

In 16.1 the players were the components of a toy. Now they are the eight words *The Statue of Liberty is in the city*. The prompt always ends with *of*, which isn't a player: it's the place where we read the prediction.

A coalition is a set of words that GPT-2 gets to see. All other words are deleted from the prompt, so with the words 0 and 1 (*The*, *Statue*) the model reads *The Statue of*.
The score of a coalition is the log-probability of *New* as the next token. With eight words there are $2^8=256$ coalitions.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from transformers import AutoTokenizer, GPT2LMHeadModel

GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
tokenizer = AutoTokenizer.from_pretrained("gpt2", revision=GPT2_REVISION)
gpt2 = GPT2LMHeadModel.from_pretrained("gpt2", revision=GPT2_REVISION).eval()


def next_word_logprobs(words: Sequence[str], ending: str, visible: Iterable[int]) -> t.Tensor:
    """GPT-2's log-probability of every next token, when only the `visible` words are left in front of the ending."""
    text = "".join(f" {word}" for i, word in enumerate(words) if i in visible) + f" {ending}"
    tokens = t.tensor([[tokenizer.bos_token_id, *tokenizer.encode(text)]])
    return gpt2(tokens).logits[0, -1].log_softmax(-1)


WORDS = ("The", "Statue", "of", "Liberty", "is", "in", "the", "city")
NEW = tokenizer.encode(" New")[0]


def prompt_score(visible: Coalition) -> float:
    """The log-probability of " New" after the visible words and the final "of"."""
    return next_word_logprobs(WORDS, "of", visible)[NEW].item()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Before you explain anything, look at a few of the 256 states.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print("log p(New)   GPT-2's first guess     what GPT-2 reads")
for visible in ["01234567", "0234567", "0124567", "04567", "01", "3", "67", ""]:
    visible = frozenset(map(int, visible))
    logprobs = next_word_logprobs(WORDS, "of", visible)
    guess = f"{tokenizer.decode(logprobs.argmax().item())} ({logprobs.max().exp():.0%})"
    print(f"{logprobs[NEW]:10.2f}   {guess:<20}   {' '.join(word for i, word in enumerate(WORDS) if i in visible)} [of]")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">log p(New)   GPT-2's first guess     what GPT-2 reads
     -1.61    New (20%)             The Statue of Liberty is in the city [of]
     -3.55    New (3%)              The of Liberty is in the city [of]
     -3.19    Rome (5%)             The Statue of is in the city [of]
     -4.71    San (1%)              The is in the city [of]
    -11.95    Liberty (99%)         The Statue [of]
     -6.32    the (29%)             Liberty [of]
     -3.74    New (2%)              the city [of]
     -6.18    the (17%)              [of]</pre>

</details>

##### Question - what do you notice? Does the word *Statue* help GPT-2 to say *New*?

Compare lines that differ only in *Statue*, and compare *The Statue* with no words at all. The difference between two lines is a ratio of probabilities: 1 point is a factor of 2.7.

<details><summary>Answer</summary>

It depends on which other words are there. In the complete prompt *Statue* helps: without it, the score falls by 1.9 points, a factor of 7.
But *The Statue* alone is far worse than no words at all (-11.95 against -6.18). GPT-2 then reads *The Statue of*, and it's 99% sure that the next word is *Liberty*. That leaves next to nothing for *New*.
Keep this line in mind. It will come back.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - count your model calls

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

An explainer asks for the same coalitions over and over: *The Statue* is needed when *of* arrives after it, when *Liberty* does, and so on.
For a large model every call costs time and money, so we want to pay for each coalition once, and we want to know what we paid.

Implement `CountedScore`, a wrapper around a score function. `counted = CountedScore(score_fn)` can be called just like `score_fn`, but it remembers every score.
It asks `score_fn` only for coalitions it hasn't seen, and `counted.calls` says how often it did.

<details><summary>Hint</summary>

`self.known` is a dictionary from coalitions to scores. How do you check whether a coalition is in it? (A score can be 0.)

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class CountedScore:
#     """A score function that remembers its answers, and counts the calls that really reached `score_fn`."""

#     def __init__(self, score_fn: Score):
#         self.score_fn = score_fn
#         self.known: dict[Coalition, float] = {}
#         self.calls = 0

#     def __call__(self, coalition: Coalition) -> float:
#         """The coalition's score, measured at most once."""
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class CountedScore:
    """A score function that remembers its answers, and counts the calls that really reached `score_fn`."""

    def __init__(self, score_fn: Score):
        self.score_fn = score_fn
        self.known: dict[Coalition, float] = {}
        self.calls = 0

    def __call__(self, coalition: Coalition) -> float:
        """The coalition's score, measured at most once."""
        if coalition not in self.known:
            self.known[coalition] = self.score_fn(coalition)
            self.calls += 1
        return self.known[coalition]
# END SOLUTION


# HIDE
if MAIN:
    tests.test_CountedScore(CountedScore)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Credit when the players arrive in groups

In 16.1 you let the players arrive in every possible order and averaged what each one added. All orders counted, so *The* could arrive first, *city* second, *Liberty* third.

You may feel that a sentence isn't like that. Words come in phrases, and it's odd to ask what *Liberty* adds to *The city*.
So let's declare groups of words, and only count the orders in which **every group arrives as one block**: the groups queue up in random order, and inside its block each group's members are in random order too.
What a player adds on arrival, averaged over these orders, is called its **Owen value** (after Guillermo Owen, 1977). It's what `shap.PartitionExplainer` is built on.

Take four players $a,b,c,d$ in the groups $(a,b)$ and $(c,d)$. Of the 24 orders, 8 are left: $abcd$, $bacd$ and $dcba$ are fine, $acbd$ isn't.

##### Question - which coalitions can $a$ find when it arrives, and how often does it find each of them?

<details><summary>Answer</summary>

Its own partner $b$ is there or not, and the other group is there *completely* or not at all: nobody, $b$, $cd$ or $bcd$, each in 2 of the 8 orders. It never meets $c$ without $d$.

Without groups, $a$ can find 8 different coalitions. So grouping doesn't only change the weights: some states of the model are never looked at.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next cell has two functions from 16.1, ready to use.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def all_coalitions(num_players: int) -> tuple[Coalition, ...]:
    """Every subset of range(num_players) as a frozenset, ordered by size, from the empty one to the full one."""
    return tuple(
        frozenset(group)
        for size in range(num_players + 1)
        for group in itertools.combinations(range(num_players), size)
    )


def arrival_weight(context_size: int, num_players: int) -> float:
    """The fraction of orders in which one particular set of `context_size` players is exactly who came before."""
    before = math.factorial(context_size)
    after = math.factorial(num_players - context_size - 1)
    return before * after / math.factorial(num_players)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement Owen values

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Implement `owen_values(score, num_players, groups)`. `score` is a function like `prompt_score`, and `groups` is a list of tuples such as `[(0, 1, 2, 3), (4, 5, 6, 7)]`. Return one credit per player.

Don't list the orders, there are far too many. Do what you did for Shapley values in 16.1: go through the coalitions that a player can find when it arrives, and weight each by how often that happens.
Two independent things decide what it finds: which other groups came before its own, and which of its own group came before it.

- Ask `score` only for coalitions that a player can really find or complete, so that your call counter shows what the method costs.
- If the groups don't contain every player exactly once, raise a `ValueError`.

<details><summary>Hint</summary>

Both "which other groups came first" and "which of my group came first" are questions you can answer with `all_coalitions` and `arrival_weight`, once with groups as the players and once with the members of one group.
Check yourself on the case where you know the answer: with everybody in one group, you get the ordinary Shapley values.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def owen_values(score: Score, num_players: int, groups: Sequence[tuple[int, ...]]) -> t.Tensor:
#     """What each player adds on arrival, averaged over the orders in which every group is one block. Shape (num_players,)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def owen_values(score: Score, num_players: int, groups: Sequence[tuple[int, ...]]) -> t.Tensor:
    """What each player adds on arrival, averaged over the orders in which every group is one block. Shape (num_players,)."""
    if sorted(player for group in groups for player in group) != list(range(num_players)):
        raise ValueError(f"{groups} should contain each of the players 0 to {num_players - 1} exactly once")
    credits = t.zeros(num_players, dtype=t.float64)
    for g, group in enumerate(groups):
        other_groups = [*groups[:g], *groups[g + 1 :]]
        for earlier_groups in all_coalitions(len(other_groups)):
            outsiders = frozenset(player for index in earlier_groups for player in other_groups[index])
            group_weight = arrival_weight(len(earlier_groups), len(groups))
            for player in group:
                partners = [member for member in group if member != player]
                for earlier_partners in all_coalitions(len(partners)):
                    present = outsiders | {partners[index] for index in earlier_partners}
                    weight = group_weight * arrival_weight(len(earlier_partners), len(group))
                    credits[player] += weight * (score(present | {player}) - score(present))
    return credits
# END SOLUTION


# HIDE
if MAIN:
    tests.test_owen_values(owen_values)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now compare two explainers on the same prompt. One uses no groups: with everybody in one group, all orders count, and `owen_values` returns the exact Shapley values. This is what KernelSHAP estimates, as you'll see in Part 3.
The other one uses the two phrases of the sentence, *The Statue of Liberty* and *is in the city*.

**Make a prediction first:** which word's credit will the phrases change most? And will that word gain or lose?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

NO_GROUPS = [tuple(range(8))]
PHRASES = [(0, 1, 2, 3), (4, 5, 6, 7)]
without_groups, with_phrases = CountedScore(prompt_score), CountedScore(prompt_score)
shapley = owen_values(without_groups, 8, NO_GROUPS)
phrase_credits = owen_values(with_phrases, 8, PHRASES)

fig, ax = plt.subplots(figsize=(9.4, 3.9))
positions = t.arange(8)
for shift, credits, color, label in ((-0.2, shapley, utils.MUTED, "no groups"), (0.2, phrase_credits, utils.NEW, "two phrases")):
    bars = ax.bar(positions + shift, credits, width=0.38, color=color, label=label)
    ax.bar_label(bars, fmt="%.2f", fontsize=8.5, padding=2)
ax.axhline(0, color=utils.MUTED, linewidth=1)
ax.set_xticks(positions, WORDS)
ax.set_ylabel("credit (points of log-probability)")
ax.set_title('Who made GPT-2 say "New"?')
ax.legend(frameon=False)
plt.show()

everyone, nobody = frozenset(range(8)), frozenset()
print(f"From the empty to the complete prompt the score changes by {prompt_score(everyone) - prompt_score(nobody):.3f}")
print(f"no groups:   credits add up to {shapley.sum():.3f}, after {without_groups.calls} model calls")
print(f"two phrases: credits add up to {phrase_credits.sum():.3f}, after {with_phrases.calls} model calls")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/two_explainers.png" width="820">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">From the empty to the complete prompt the score changes by 4.564
no groups:   credits add up to 4.564, after 256 model calls
two phrases: credits add up to 4.564, after 60 model calls</pre>

</details>

##### Question - *Liberty* gets more than twice as much credit from one explainer as from the other. Which of them is wrong? Would more computation help?

<details><summary>Answer</summary>

Neither is wrong, and more computation can't help: there's no sampling here. Both are exact averages over measured scores, and both add up to the change in the score.

They average over different orders, so they answer different questions:

- without groups: what does *Liberty* add if the words arrive in *any* order?
- with phrases: what does *Liberty* add if the two *phrases* arrive one after the other?

If you put both bars into the same report without saying which question each one answers, somebody will conclude that one of the tools is broken.
The phrases also needed only 60 of the 256 model calls. That's the practical reason why people group.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- A prompt becomes a game when you decide what "a word is missing" means (we delete it) and what the score is (the log-probability of one token).
- Owen values average over the orders in which declared groups arrive as blocks. With a single group they are the ordinary Shapley values.
- On the same model and prompt the two give different credits with the same total. The difference is not an error: they answer different questions.
- That tells you *that* the credits may differ. It doesn't tell you when, or by how much. Why is it *Liberty* that changes so much, and not *city*?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Move the boundary
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Eight places for one boundary

With two phrases, *Liberty* got more than twice its credit, and *city* hardly changed. Is that a fact about these words, or about the place where we cut?

We chose the phrases because they looked sensible. Somebody else would have drawn the line in a different place, and an automatic tool in yet another one.

Two groups of neighboring words are the same thing as one *boundary* in the sentence. With eight words there are seven places to put it, plus the option of no boundary at all. That's few enough to try them all.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - scan the boundary, and draw what you find

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `boundary_scan(score, num_players)`. It returns a square tensor with one row per position of the boundary and one column per player:

- row 0 has no boundary (one group with everybody);
- row $b$ has the boundary after the first $b$ players, so the groups are $0,\dots,b-1$ and $b,\dots,n-1$.

The next cell runs it on GPT-2. Then draw a picture of the result: a heatmap of *how much each word's credit changes* compared with no boundary. There's no test for the picture.

<details><summary>Hint</summary>

For the picture, `plt.imshow` with `cmap=utils.SIGNED` colors losses red and gains blue. Choose `vmin` and `vmax` so that zero is in the middle of the colors. `utils.boundary_names(WORDS)` returns the names of the eight rows.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def boundary_scan(score: Score, num_players: int) -> t.Tensor:
#     """Owen values for every position of one boundary. Shape (num_players, num_players): boundaries x players."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def boundary_scan(score: Score, num_players: int) -> t.Tensor:
    """Owen values for every position of one boundary. Shape (num_players, num_players): boundaries x players."""
    rows = [owen_values(score, num_players, [tuple(range(num_players))])]
    for boundary in range(1, num_players):
        groups = [tuple(range(boundary)), tuple(range(boundary, num_players))]
        rows.append(owen_values(score, num_players, groups))
    return t.stack(rows)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_boundary_scan(boundary_scan)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** in which rows will the credits change most? One idea is that a boundary does harm when it tears the name *Statue of Liberty* apart. Which rows would that be?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

gpt2_score = without_groups  # it has already measured all 256 coalitions, so the scan costs no new model calls
gpt2_scan = boundary_scan(gpt2_score, 8)
print(f"{gpt2_scan.shape[0]} boundaries x {gpt2_scan.shape[1]} words, {gpt2_score.calls} model calls so far")


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# EXERCISE
# # YOUR CODE HERE - draw the change in every word's credit, compared with no boundary, as a heatmap (boundaries x words)
# END EXERCISE
# SOLUTION
change = gpt2_scan - gpt2_scan[0]
limit = change.abs().max()

fig, ax = plt.subplots(figsize=(8.2, 4.4))
ax.imshow(change, cmap=utils.SIGNED, vmin=-limit, vmax=limit, aspect="auto")
for row in range(8):
    for column in range(8):
        value = change[row, column].item()
        color = "white" if abs(value) > 0.7 * limit else utils.INK
        ax.text(column, row, utils.signed(value), ha="center", va="center", fontsize=9.5, color=color)
ax.set_xticks(range(8), WORDS)
ax.set_yticks(range(8), utils.boundary_names(WORDS))
ax.set_ylabel("where the boundary is")
ax.spines[:].set_visible(False)
ax.set_title("How a boundary changes each word's credit")
plt.show()
# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: [soln,st]
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/gpt2_boundary.png" width="760">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here are the credits themselves for the three words that change most.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print("boundary           " + "".join(f"{WORDS[word]:>10}" for word in (1, 3, 4)))
for name, credits in zip(utils.boundary_names(WORDS), gpt2_scan):
    print(f"{name:<19}" + "".join(f"{credits[word]:>+10.2f}" for word in (1, 3, 4)))
print(f"\nSmallest and largest sum over all rows: {gpt2_scan.sum(1).min():.3f}, {gpt2_scan.sum(1).max():.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">boundary               Statue   Liberty        is
none                    +0.61     +1.13     -0.52
The | Statue            +0.47     +1.27     -0.42
Statue | of             -1.24     +1.59     +0.05
of | Liberty            -1.23     +1.56     +0.10
Liberty | is            +0.15     +2.64     -0.91
is | in                 +0.55     +1.08     -0.69
in | the                +0.71     +0.94     -0.67
the | city              +0.82     +1.01     -0.47

Smallest and largest sum over all rows: 4.564, 4.564</pre>

</details>

##### Question - what do you notice? Does the idea of the torn name fit the picture?

<details><summary>Answer</summary>

Three neighboring rows stand out, and outside of them no credit moves by more than about 0.4. In two of the three, *Statue* changes sides: from 0.61 points in favor of *New* to 1.2 points against it.
Same model, same prompt, same 256 scores, and the sum is the same in every row.

The idea fits only half. The rows *Statue | of* and *of | Liberty* do tear the name apart. But the third one, *Liberty | is*, leaves it whole, and still moves *Liberty* by 1.5 points.
Tearing up the name can't be the reason, or not the only one.

You can't work this out by staring at GPT-2, because all of its words interact with each other. So we'll go to a game where we know the answer.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One interaction at a time

In 16.1 you took a game apart into **dividends**: what each group of players adds beyond its smaller groups. You can also go the other way and build a game with exactly the dividends you want.
The next cell has both functions, ready to use. If `table` is a dictionary of scores, `table.__getitem__` is the function that looks a score up, so that's what you can pass as `score`.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def dividends_from_game(values: Mapping[Coalition, float], num_players: int) -> dict[Coalition, float]:
    """What each nonempty coalition adds beyond the empty score and the dividends of its proper subsets."""
    dividends = {}
    for group in all_coalitions(num_players):
        if group:
            already_explained = sum(dividend for smaller, dividend in dividends.items() if smaller < group)
            dividends[group] = values[group] - values[frozenset()] - already_explained
    return dividends


def game_from_dividends(
    num_players: int, dividends: Mapping[Coalition, float], baseline: float = 0.0
) -> dict[Coalition, float]:
    """The score table: the baseline plus every dividend whose group is contained in the coalition."""
    return {
        coalition: baseline + sum(dividend for group, dividend in dividends.items() if group <= coalition)
        for coalition in all_coalitions(num_players)
    }


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Take six players $a$ to $f$ in a row, and plant a single interaction: the score is 1 if $b$, $c$ and $d$ are all there, and 0 otherwise. Next to it we put a second game in which only the *pair* $c$, $d$ is needed.
Without a boundary, everybody in the interaction gets the same share: $1/3$ each for the triple and $1/2$ each for the pair.

**Make a prediction first:** now a boundary cuts the triple into $b$ on one side and $c,d$ on the other. Who gains?

- Nobody: the three still need each other equally, so each keeps $1/3$.
- The two that stay together: as a team they are worth more.
- The one that stands alone.

And what happens to the pair when the boundary runs right through it?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

letters = "abcdef"
triple = game_from_dividends(6, {frozenset({1, 2, 3}): 1.0})
pair = game_from_dividends(6, {frozenset({2, 3}): 1.0})
utils.plot_boundary_maps(
    {
        "b, c and d are needed": boundary_scan(triple.__getitem__, 6),
        "only c and d are needed": boundary_scan(pair.__getitem__, 6),
    },
    letters,
    fractions=True,
)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/triple_and_pair.png" width="980">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - what do you notice in each of the two panels?

Follow the black line down the left panel. Who gets the bright cell?

<details><summary>Answer</summary>

**On the left, the credit follows the boundary.** While the triple is whole, everybody has 1/3. When the line reaches it, whoever is *alone* on their side gets 1/2, and the two on the other side drop to 1/4 each.
One step further down it's $d$ who is alone, and the 1/2 jumps from one end of the triple to the other. Then the line leaves the triple, and all three are back at 1/3.
Nothing about the game changed. The three players are still perfectly interchangeable in what they do.

**On the right, nothing happens.** The line runs straight through the pair, and both keep 1/2.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - plant your own interaction

Choose who interacts with `PLAY_DIVIDENDS`, and slide the boundary through it. Some things to try:

- Make the triple wider: `{frozenset({0, 3, 5}): 1.0}`. Where does the 1/2 go now?
- Let four or five players interact. Is there a boundary that leaves *their* credit alone?
- Give the triple a negative dividend. Who is worst off?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PLAY_DIVIDENDS = {frozenset({0, 1, 3, 5}): 1.0}  # who has to be there, and what they score together

play_game = game_from_dividends(6, PLAY_DIVIDENDS)
utils.plot_boundary_maps({"your interaction": boundary_scan(play_game.__getitem__, 6)}, letters, fractions=True)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/play_interaction.png" width="560">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise (no code) - work out the rule

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

You've seen 1/3, 1/4 and 1/2. Where do these numbers come from?
Take pen and paper, and remember from 16.1 that in any single order the *last* member of an interaction to arrive gets its whole dividend, because that's the moment when the interaction is complete.

1. The groups are $(b)$ and $(c,d)$, plus others that don't matter. In what fraction of the allowed orders does $b$ arrive last of the three? And $c$?
2. Now in general. An interaction has a dividend of 1, and its members sit in $k$ different groups. Player $i$'s own group contains $m$ of the members, $i$ included. What does $i$ get?
3. Use your rule to explain the right panel. Is there *any* grouping that changes the credit of a pair?
4. Cut the triple twice, so that $b$, $c$ and $d$ are in three different groups. More cuts, more change?

<details><summary>Answer</summary>

1. The two groups arrive one after the other, each last half of the time. If $(b)$ is last, $b$ completes the triple: 1/2. If $(c,d)$ is last, $c$ and $d$ are equally likely to be the last of the two: 1/4 each.
2. **$1/(k\,m)$.** Each of the $k$ groups is equally likely to come last, so each *group* gets $1/k$. Inside the group, each of its $m$ members is equally likely to come last.
   So an interaction is shared twice: first equally among the groups that touch it, then equally among the members within each group.
3. No. If both members are in the same group, $k=1$ and $m=2$. If they are in different groups, $k=2$ and $m=1$. It's 1/2 either way.
4. No: with $k=3$ and $m=1$ everybody is back at 1/3. What counts isn't how often you cut but whether the cut is *uneven*. Credit moves when some groups hold more members of the interaction than others.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - from dividends to credits

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

A rule that explains two toy pictures may still be wrong. If yours is right, it predicts every credit of *any* game under *any* grouping, without going through a single order.

Implement `owen_from_dividends(num_players, dividends, groups)`, which applies your rule to every dividend of a game and adds up the results.

<details><summary>Hint</summary>

For each interaction, find out first which of its members are in which group. Groups that don't contain any of them play no role. For sets, `a & b` is the intersection.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def owen_from_dividends(
#     num_players: int, dividends: Mapping[Coalition, float], groups: Sequence[tuple[int, ...]]
# ) -> t.Tensor:
#     """Owen values straight from the dividends, without looking at any order. Shape (num_players,)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def owen_from_dividends(
    num_players: int, dividends: Mapping[Coalition, float], groups: Sequence[tuple[int, ...]]
) -> t.Tensor:
    """Owen values straight from the dividends, without looking at any order. Shape (num_players,)."""
    credits = t.zeros(num_players, dtype=t.float64)
    for members, dividend in dividends.items():
        touched = [members & set(group) for group in groups if members & set(group)]
        for members_here in touched:
            for player in members_here:
                credits[player] += dividend / (len(touched) * len(members_here))
    return credits
# END SOLUTION


# HIDE
if MAIN:
    tests.test_owen_from_dividends(owen_from_dividends)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the hard test: GPT-2. It has $2^8-1=255$ dividends for this prompt. We put its eight words into random groups, 200 times, and compare your rule with the slow average over orders.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

gpt2_table = {coalition: gpt2_score(coalition) for coalition in all_coalitions(8)}
gpt2_dividends = dividends_from_game(gpt2_table, 8)

rng = random.Random(0)
gaps = []
for _ in range(200):
    seats = [rng.randrange(4) for _ in range(8)]  # each word goes to one of four groups
    groups = [tuple(word for word in range(8) if seats[word] == g) for g in range(4) if g in seats]
    gap = owen_from_dividends(8, gpt2_dividends, groups) - owen_values(gpt2_score, 8, groups)
    gaps.append(gap.abs().max().item())
print(f"200 random groupings of GPT-2's words: the rule is off by at most {max(gaps):.0e}")

print("\nsize of the interaction   how many   sum of their |dividends|")
for size in range(1, 9):
    sizes = [abs(dividend) for group, dividend in gpt2_dividends.items() if len(group) == size]
    print(f"{size:>23}   {len(sizes):>8}   {sum(sizes):>24.1f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">200 random groupings of GPT-2's words: the rule is off by at most 7e-15

size of the interaction   how many   sum of their |dividends|
                      1          8                       12.5
                      2         28                       51.1
                      3         56                      107.1
                      4         70                      130.3
                      5         56                       94.9
                      6         28                       44.6
                      7          8                       12.7
                      8          1                        1.1</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Your rule reproduces every credit to rounding error. That's no accident: every game is a sum of single interactions, so a rule that is right for one interaction of any size is right for all games.

The table shows why GPT-2 was hard to read.
Its dividends come in all sizes, and there's more in the interactions of three words than in the pairs, and more still in those of four (the literature calls everything above pairs *higher-order* interactions).
(They have different signs and cancel to a large extent: the whole prompt changes the score by less than 5 points.)

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Back to GPT-2, with two controls

Your rule says which interactions respond to a boundary and which don't. So it also says which part of GPT-2 is behind the heatmap you drew.
We can test that by building two altered versions of GPT-2's game: one in which only single words and pairs are left, and one from which exactly the pairs are removed.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - which interactions move the credit?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Implement `compare_maps(score, num_players)`. It returns a dictionary with three heatmaps, each of them the *change* in every player's credit compared with no boundary, as in your picture:

- `"as it is"`: the game you were given;
- `"singles and pairs only"`: the same game without all interactions of three or more players;
- `"without pairs"`: the same game without the interactions of exactly two players.

All three games have the same score when nobody is there. The function should work for any `score` and any number of players.

<details><summary>Hint</summary>

Make a plan before you write code. Which function takes you from scores to dividends, which one back, and which one from scores to a heatmap? What do you need so that you can call the first of them?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def compare_maps(score: Score, num_players: int) -> dict[str, t.Tensor]:
#     """How a boundary changes the credits: for the game as it is, and for two versions with interactions removed."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def compare_maps(score: Score, num_players: int) -> dict[str, t.Tensor]:
    """How a boundary changes the credits: for the game as it is, and for two versions with interactions removed."""
    table = {coalition: score(coalition) for coalition in all_coalitions(num_players)}
    dividends = dividends_from_game(table, num_players)
    kept_dividends = {
        "as it is": dividends,
        "singles and pairs only": {group: value for group, value in dividends.items() if len(group) <= 2},
        "without pairs": {group: value for group, value in dividends.items() if len(group) != 2},
    }
    maps = {}
    for name, kept in kept_dividends.items():
        game = game_from_dividends(num_players, kept, baseline=table[frozenset()])
        scan = boundary_scan(game.__getitem__, num_players)
        maps[name] = scan - scan[0]
    return maps
# END SOLUTION


# HIDE
if MAIN:
    tests.test_compare_maps(compare_maps)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** GPT-2's pair interactions are large. Will the heatmap without them look fainter than the original, stronger, or the same?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

gpt2_maps = compare_maps(gpt2_score, 8)
utils.plot_boundary_maps({f"GPT-2, {name}": values for name, values in gpt2_maps.items()}, WORDS)
plt.show()
difference = (gpt2_maps["as it is"] - gpt2_maps["without pairs"]).abs().max()
print(f"Largest change with singles and pairs only: {gpt2_maps['singles and pairs only'].abs().max():.0e}")
print(f"Largest difference between the first and the last map: {difference:.0e}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/gpt2_controls.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Largest change with singles and pairs only: 4e-15
Largest difference between the first and the last map: 5e-15</pre>

</details>

##### Question - a colleague says: "The phrases changed the credits because the boundary cuts the links between words on its two sides." What would you answer?

<details><summary>Answer</summary>

It depends on the links. The boundary cuts many pairs, and removing all of them changes nothing: the first and the last map are the same.
If GPT-2 had only pairs, you could group its words in any way you like, and nobody's credit would move.
(Your rule says that this must happen, for any model. So the two controls check the rule and your code.
What we *learned about GPT-2* is how large the first map is: its higher-order interactions are strong enough to move a credit by 1.85 points, out of a total of 4.56.)

So a difference between Owen and Shapley values is evidence of something specific: interactions of three or more words that the boundary cuts unevenly.
It doesn't work the other way round. A row without changes doesn't prove that there are no such interactions, because an even cut (two and two) hides them, and several of them can cancel.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why those three rows?

Now you know what kind of interaction it takes. But why does *Statue* lose its credit in exactly these rows, and why does *Liberty* gain so much? A boundary changes which states of the prompt are visited, and how often.
One state in the first table of this lesson was unlike the others.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise (no code) - explain it, and design a test

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

1. Take the row *Statue | of*. In what share of the allowed orders does *Statue* arrive when at most *The* is there? And without a boundary?
2. What does GPT-2 say in that state? Use it to explain why *Statue* gets a negative credit in this row.
3. In the row *Liberty | is* the name is whole. Why does *Liberty* gain there?
4. Your explanation should say what happens if you change **one word** of the prompt. Which word would you change, and what should the heatmap look like then? What would you see if you were wrong?

<details><summary>Answer</summary>

1. The group (*The*, *Statue*) comes first in half of the orders, and then *Statue* finds nobody or only *The*. Without a boundary, *Statue* has to arrive before all six other words, which happens in 1 of 7 orders.
   So the boundary raises the share from 14% to 50%.
2. It reads *The Statue of* and says *Liberty*, with a probability of 99%. The log-probability of *New* falls to -11.95, about 6 points below the empty prompt.
   *Statue* takes the blame, and it now gets this blame in half of the orders.
3. In half of the orders the name arrives first, with nothing else there. If *Statue* comes before *Liberty*, the prompt first falls into the same hole, and *Liberty* gets the credit for climbing out of it.
   (Once *Liberty* is in the prompt, GPT-2 has no reason to say it again.)
4. The hole exists because the prompt ends in *of*, which happens to continue *The Statue*. That's an accident of our prompt. Change the last word to one that doesn't continue the name, for example "*... is in the city called*".
   If the explanation is right, the three rows should calm down, and *Statue* should stay positive everywhere.
   If GPT-2 really needs the three words of the name as a unit, the last word shouldn't matter, and the pattern should stay.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now run the test. Only the ending changes: *of* becomes *called*.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def called_score(visible: Coalition) -> float:
    """The log-probability of " New" after the visible words and the ending "called"."""
    return next_word_logprobs(WORDS, "called", visible)[NEW].item()


called_scan = boundary_scan(CountedScore(called_score), 8)
utils.plot_boundary_maps(
    {"... is in the city of": gpt2_scan - gpt2_scan[0], "... is in the city called": called_scan - called_scan[0]}, WORDS
)
plt.show()
print("Credit of 'Statue' in the eight rows")
print("  of:    ", [round(credit, 2) for credit in gpt2_scan[:, 1].tolist()])
print("  called:", [round(credit, 2) for credit in called_scan[:, 1].tolist()])
print("\nlog p(New), and GPT-2's first guess, while 'Liberty' is hidden")
for visible in ((), (1,), (1, 2), (0, 1), (0, 1, 2)):
    states = [f"{' '.join(WORDS[word] for word in visible):<14}"]
    for ending in ("of", "called"):
        logprobs = next_word_logprobs(WORDS, ending, visible)
        guess = f"{tokenizer.decode(logprobs.argmax().item())} ({logprobs.max().exp():.0%})"
        states.append(f"[{ending}] {logprobs[NEW]:>6.2f} {guess:<15}")
    print("  ".join(states))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/two_endings.png" width="1020">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Credit of 'Statue' in the eight rows
  of:     [0.61, 0.47, -1.24, -1.23, 0.15, 0.55, 0.71, 0.82]
  called: [1.01, 0.96, 0.94, 0.61, 0.69, 0.58, 1.04, 1.05]

log p(New), and GPT-2's first guess, while 'Liberty' is hidden
                [of]  -6.18  the (17%)       [called]  -8.11  the (12%)     
Statue          [of]  -9.79  Liberty (95%)   [called]  -7.50  the (7%)      
Statue of       [of] -10.08  Liberty (97%)   [called]  -9.00  ' (3%)        
The Statue      [of] -11.95  Liberty (99%)   [called]  -7.04  the (15%)     
The Statue of   [of] -12.25  Liberty (100%)  [called]  -8.70  the (5%)      </pre>

</details>

##### Question - does your explanation survive?

<details><summary>Answer</summary>

Yes. With *called*, the three rows no longer stand out, no credit changes by more than 0.48, and *Statue* is positive in every row.
The table shows why. When *Statue* is there, *Liberty* is hidden and the prompt ends in *of*, GPT-2 says *Liberty*, and *New* loses 3.6 to 6.1 points.
With *called*, the same words move *New* by about one point at most, up or down.
What's left are changes of up to half a point, spread over the picture. They come from other higher-order interactions, and we haven't explained those.
(One prompt and one replacement word don't prove it for good. You could try other endings, or other names that GPT-2 completes.)

There's a lesson in this for every explainer that hides parts of the input. *Statue* never "argued against" *New* in the complete prompt.
Its negative credit describes what GPT-2 does with a mutilated prompt that nobody would write, and the grouping decided how heavily that prompt counts.
When a credit surprises you, look at the states behind it.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- A grouping shares an interaction twice: equally among the groups that touch it, then equally among the members in each group. That's $1/(k\,m)$ of the dividend.
- So a triple that is cut 2-to-1 pays 1/2 to the one that stands alone, and 1/4 to the others. A pair is always shared equally, whatever the groups.
- On GPT-2 the same rule holds to rounding error. Without its pair interactions the heatmap is unchanged; with nothing but singles and pairs it is empty.
- The strongest rows came from an odd state, *The Statue of*, and calmed down when we changed the last word of the prompt.
- All of this needed the exact score of up to 256 coalitions. With thirty words it would be a billion. Groups save calls, but they change the question. Can we keep Shapley's question and still save calls?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Shapley by regression
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Credits as the slopes of a fit

Here's a very different way to share out credit. Pretend that GPT-2's score is simply a sum: each word $i$ has a fixed worth $\phi_i$, and the score of a coalition is the empty score plus the worth of its words.
That's wrong, as you know by now, but we can ask for the *best* wrong answer: the eight numbers $\phi_i$ for which

$$v(\varnothing)+\sum_{i\in S}\phi_i\;\approx\;v(S)$$

holds as well as possible over all coalitions $S$. That's a least-squares fit. Every coalition is one row of data: which words are there (zeros and ones), and the score it got.

Two details matter.

- **Rows can have weights.** Take three measurements of one number, 1, 3 and 2. Their mean, 2, minimizes the sum of squared errors.
  If the first one counts three times as much, the best answer is $(3\cdot1+3+2)/5=1.6$: heavy rows pull the fit towards them.
- **The total is not negotiable.** The credits have to add up to $v(N)-v(\varnothing)$ exactly. So we minimize the weighted squared error only among credits with the right sum.
  The empty and the complete prompt are then matched automatically, and they aren't needed as rows.

A fit with such a side condition is solved with one extra unknown $\lambda$, a Lagrange multiplier.
With the zeros and ones in a matrix $X$ (rows are coalitions), the targets $y=v(S)-v(\varnothing)$ and the weights on the diagonal of $W$, the solution satisfies

$$\begin{pmatrix}X^\top W X & \mathbf 1\\ \mathbf 1^\top & 0\end{pmatrix}\begin{pmatrix}\phi\\ \lambda\end{pmatrix}=\begin{pmatrix}X^\top W y\\ \text{total}\end{pmatrix}.$$

The last line says that the credits add up to the total. The other lines say that at the best allowed point, the error can only be reduced further by changing the sum.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - fit the credits

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `fit_credits(num_players, coalitions, targets, row_weights, total)`, which solves this system. The same coalition may appear in several rows.

With very few rows there can be many solutions. Return the one with the smallest credits (in the sense of least squares) then.

<details><summary>Hint</summary>

Fill the big matrix block by block, in `t.float64`. For solving, look up `t.linalg.lstsq`: with the driver `"gelsd"` it picks the smallest solution if there are several.
The multiplier is part of the solution, but not part of the answer.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def fit_credits(
#     num_players: int, coalitions: Sequence[Coalition], targets: Sequence[float], row_weights: Sequence[float], total: float
# ) -> t.Tensor:
#     """The credits that fit targets[r] as the sum over coalitions[r] best, among those that add up to `total`."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_credits(
    num_players: int, coalitions: Sequence[Coalition], targets: Sequence[float], row_weights: Sequence[float], total: float
) -> t.Tensor:
    """The credits that fit targets[r] as the sum over coalitions[r] best, among those that add up to `total`."""
    X = t.tensor([[float(player in c) for player in range(num_players)] for c in coalitions], dtype=t.float64)
    y = t.tensor(targets, dtype=t.float64)
    weighted_X = t.tensor(row_weights, dtype=t.float64)[:, None] * X
    system = t.zeros(num_players + 1, num_players + 1, dtype=t.float64)
    system[:num_players, :num_players] = weighted_X.T @ X
    system[:num_players, num_players] = 1.0
    system[num_players, :num_players] = 1.0
    right_side = t.cat([weighted_X.T @ y, t.tensor([total], dtype=t.float64)])
    return t.linalg.lstsq(system, right_side, driver="gelsd").solution[:num_players]
# END SOLUTION


# HIDE
if MAIN:
    tests.test_fit_credits(fit_credits)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Try it on GPT-2, with all 254 coalitions between the empty and the complete prompt, and the same weight for every row.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

interior = [coalition for coalition in all_coalitions(8) if 0 < len(coalition) < 8]
empty_score, total_change = gpt2_table[nobody], gpt2_table[everyone] - gpt2_table[nobody]
targets = [gpt2_table[coalition] - empty_score for coalition in interior]
equal_fit = fit_credits(8, interior, targets, [1.0] * len(interior), total_change)

print("            equal weights    Shapley")
for word, fitted, exact in zip(WORDS, equal_fit, shapley):
    print(f"{word:<10} {fitted:>+14.2f} {exact:>+10.2f}")
print(f"{'sum':<10} {equal_fit.sum():>+14.2f} {shapley.sum():>+10.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">            equal weights    Shapley
The                 -0.06      +0.05
Statue              +1.02      +0.61
of                  -0.28      -0.16
Liberty             +1.03      +1.13
is                  -0.54      -0.52
in                  +0.27      +0.31
the                 +0.33      +0.24
city                +2.81      +2.91
sum                 +4.56      +4.56</pre>

</details>

##### Question - what do you notice? Would you trust these credits if you didn't have the last column?

<details><summary>Answer</summary>

The fit knows nothing about arrival orders, and still most credits come out close to the Shapley values. But they aren't the same: *Statue* gets 0.4 points too much, two thirds more than its due.
Shapley puts it far behind *Liberty*, and here the two look equally important.
Nothing warns you about that. The credits add up to exactly the right total, because we demanded it. "The credits add up" is no evidence that they are right.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The Shapley kernel

Not every row is equally informative. A prompt with a single word tells you a lot about that word, and so does a prompt with exactly one word missing. Prompts with half of the words mix everything together.

Lundberg and Lee (2017) used this in **KernelSHAP**, with row weights that depend only on the number of players in the coalition:

$$\pi(S)=\frac{n-1}{\binom{n}{|S|}\;|S|\;(n-|S|)}$$

This is the **Shapley kernel**. For eight players it gives a coalition of one or of seven players the weight 1/8, and a coalition of four only 1/160.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement KernelSHAP

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

- `shapley_kernel(size, num_players)` is the weight $\pi$ of a coalition with `size` players.
- `kernelshap(score, num_players, coalitions, row_weights)` measures the given coalitions, plus the empty and the full one, and returns the fitted credits. It must not ask `score` for anything else.

`kernelshap` gets the row weights as an argument, because we'll want to try different ones.

<details><summary>Hint</summary>

`math.comb` gives the binomial coefficient. Look at the last cell if you're not sure what the targets and the total are.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def shapley_kernel(size: int, num_players: int) -> float:
#     """The Shapley kernel's weight for a coalition of `size` players, 0 < size < num_players."""
#     raise NotImplementedError()


# def kernelshap(
#     score: Score, num_players: int, coalitions: Sequence[Coalition], row_weights: Sequence[float]
# ) -> t.Tensor:
#     """Credits fitted to the scores of `coalitions`, adding up to the total change in the score. Shape (num_players,)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def shapley_kernel(size: int, num_players: int) -> float:
    """The Shapley kernel's weight for a coalition of `size` players, 0 < size < num_players."""
    return (num_players - 1) / (math.comb(num_players, size) * size * (num_players - size))


def kernelshap(
    score: Score, num_players: int, coalitions: Sequence[Coalition], row_weights: Sequence[float]
) -> t.Tensor:
    """Credits fitted to the scores of `coalitions`, adding up to the total change in the score. Shape (num_players,)."""
    empty_score = score(frozenset())
    total = score(frozenset(range(num_players))) - empty_score
    targets = [score(coalition) - empty_score for coalition in coalitions]
    return fit_credits(num_players, coalitions, targets, row_weights, total)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_shapley_kernel(shapley_kernel)
    tests.test_kernelshap(kernelshap)
# END HIDE


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

kernel_weights = [shapley_kernel(len(coalition), 8) for coalition in interior]
kernel_fit = kernelshap(gpt2_score, 8, interior, kernel_weights)
print(f"Largest difference from the Shapley values with equal weights:   {(equal_fit - shapley).abs().max():.2f}")
print(f"Largest difference from the Shapley values with kernel weights:  {(kernel_fit - shapley).abs().max():.0e}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Largest difference from the Shapley values with equal weights:   0.41
Largest difference from the Shapley values with kernel weights:  3e-15</pre>

</details>

With the kernel the fit doesn't come closer to the Shapley values, it *hits* them. An average over 40,320 arrival orders and the slopes of a straight-line fit are the same eight numbers.

Is this kernel special, or would anything do that puts more weight on the small and the large coalitions? Let's turn a knob. Give every row the weight $\pi(S)^\alpha$.
At $\alpha=0$ all weights are equal, at $\alpha=1$ you get the kernel, and at $\alpha=2$ the kernel is applied twice.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - turn the knob

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `weight_sweep(score, num_players, exponents)`.
For every exponent, fit all coalitions between the empty and the full one with the row weights $\pi(S)^\alpha$, and return the largest absolute error of any player's credit, compared with the exact Shapley values.

The next cell runs it on GPT-2, and on the GPT-2 without interactions of three or more words, which you know from Part 2. Then draw both curves.

<details><summary>Hint</summary>

You have two ways to get exact Shapley values by now. Use the one that isn't a fit.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def weight_sweep(score: Score, num_players: int, exponents: Sequence[float]) -> t.Tensor:
#     """The largest credit error of the fit to all coalitions with row weights kernel ** exponent. Shape (exponents,)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def weight_sweep(score: Score, num_players: int, exponents: Sequence[float]) -> t.Tensor:
    """The largest credit error of the fit to all coalitions with row weights kernel ** exponent. Shape (exponents,)."""
    exact = owen_values(score, num_players, [tuple(range(num_players))])
    coalitions = [coalition for coalition in all_coalitions(num_players) if 0 < len(coalition) < num_players]
    errors = []
    for exponent in exponents:
        weights = [shapley_kernel(len(coalition), num_players) ** exponent for coalition in coalitions]
        errors.append((kernelshap(score, num_players, coalitions, weights) - exact).abs().max())
    return t.stack(errors)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_weight_sweep(weight_sweep)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** you know the GPT-2 curve at 0 and at 1. What will the curve look like for the version with only singles and pairs? Will it have its zero in the same place, somewhere else, or nowhere?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

exponents = [round(-1 + 0.1 * step, 1) for step in range(41)]
only_pairs = {group: dividend for group, dividend in gpt2_dividends.items() if len(group) <= 2}
pairs_table = game_from_dividends(8, only_pairs, baseline=empty_score)
gpt2_errors = weight_sweep(gpt2_score, 8, exponents)
pairs_errors = weight_sweep(pairs_table.__getitem__, 8, exponents)


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# EXERCISE
# # YOUR CODE HERE - draw both errors against the exponent
# END EXERCISE
# SOLUTION
fig, ax = plt.subplots(figsize=(8.4, 4.0))
ax.plot(exponents, gpt2_errors, color=utils.GAINS, marker="o", markersize=4, label="GPT-2")
ax.plot(exponents, pairs_errors, color=utils.NEW, marker="o", markersize=4, label="GPT-2, singles and pairs only")
ax.axvline(1, color=utils.MUTED, linestyle=":", linewidth=1.2)
ax.set_xlabel(r"exponent $\alpha$ of the Shapley kernel (0: equal weights, 1: KernelSHAP)")
ax.set_ylabel("largest credit error")
ax.set_title("Which row weights turn the fit into Shapley values?")
ax.legend(frameon=False)
plt.show()
# END SOLUTION


# ! CELL TYPE: markdown
# ! FILTERS: [soln,st]
# ! TAGS: [html,st-dropdown[Click to see the expected output]]

r'''
<img src="media/weight_sweep.png" width="780">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - what do you notice about the two curves?

<details><summary>Answer</summary>

GPT-2's curve touches zero in a single point, at exactly 1. A little more or a little less weight on the extremes, and the credits are wrong. So the Shapley kernel isn't just a reasonable choice.
(We only tried its powers on one game. Lundberg and Lee prove that it's exact for every game.)

The other curve is flat at zero. With only singles and pairs, *every* exponent gives the exact Shapley values, equal weights included.
There it is again: in Part 2 pairs didn't care how you group, and here they don't care how you weight.
Hold on to that. You'll find out why in Part 4.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- Shapley values are the slopes of a weighted straight-line fit to the scores of all coalitions, with the total as a side condition.
- The fit is exact when the weights are the Shapley kernel. With equal weights the credits still add up, but one word gets two thirds too much.
- Without interactions of three or more words, any power of the kernel would do.
- So far nothing is cheaper: the fit used every coalition. But a fit doesn't *need* all of its data. Which rows should you pay for?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Spend fewer calls
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A budget of model calls

With 30 words there are more than a billion coalitions, and nobody measures them all. KernelSHAP draws a random sample and fits only that.
The sampling recipe in the `shap` library differs from the simplest one, "draw coalitions uniformly", in two ways:

- **Draw by the kernel.** Coalitions that count more in the fit are drawn more often: the chance of drawing $S$ is proportional to $\pi(S)$.
- **Draw with partners.** Together with $S$ you also take its partner, the coalition of everybody who is *not* in $S$. (The literature calls this *paired* or *antithetic* sampling.)

Both sound reasonable. But do both help, and how much? And what row weights do you need when the kernel is already in the drawing? If you change everything at once, you'll never know which part did the work.
So we'll build the sampler with separate switches.

The budget counts *different* coalitions, because a repeated one costs nothing: your `CountedScore` remembers it.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - draw until the budget is used up

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `draw_coalitions(num_players, budget, by_kernel, with_partner, seed)`.
It draws coalitions between the empty and the full one *with replacement*, until the list contains exactly `budget` different ones, and returns the whole list, repeats included.

- With `by_kernel`, the chance of a coalition is proportional to its Shapley kernel; without it, all are equally likely.
- With `with_partner`, every drawn coalition is followed by its partner.
- The same seed gives the same list.
- Raise a `ValueError` if the budget can never be reached: if it's larger than the number of coalitions, or if it's odd and `with_partner` is set.

<details><summary>Hint</summary>

`random.Random(seed)` is a random number generator of your own. Its method `choices(population, weights)` draws with given chances, and returns a list.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def draw_coalitions(num_players: int, budget: int, by_kernel: bool, with_partner: bool, seed: int) -> list[Coalition]:
#     """Random coalitions, with repeats, until `budget` different ones were drawn. Never the empty or the full one."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def draw_coalitions(num_players: int, budget: int, by_kernel: bool, with_partner: bool, seed: int) -> list[Coalition]:
    """Random coalitions, with repeats, until `budget` different ones were drawn. Never the empty or the full one."""
    everybody = frozenset(range(num_players))
    population = [coalition for coalition in all_coalitions(num_players) if 0 < len(coalition) < num_players]
    if budget > len(population) or (with_partner and budget % 2):
        raise ValueError(f"cannot draw {budget} different coalitions of {num_players} players (with_partner={with_partner})")
    chances = [shapley_kernel(len(coalition), num_players) if by_kernel else 1.0 for coalition in population]
    rng = random.Random(seed)
    drawn, different = [], set()
    while len(different) < budget:
        coalition = rng.choices(population, chances)[0]
        new = [coalition, everybody - coalition] if with_partner else [coalition]
        drawn.extend(new)
        different.update(new)
    return drawn
# END SOLUTION


# HIDE
if MAIN:
    tests.test_draw_coalitions(draw_coalitions)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise (no code) - which weight does a drawn row need?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

In Part 3 each coalition appeared once, with the weight $\pi(S)$. Now a coalition appears as often as chance wants it to.

1. You draw very many coalitions uniformly. Which row weights make the fit agree with Part 3?
2. You draw very many coalitions by the kernel. Which row weights do you need now? (What did Part 3's knob show about $\alpha=2$?)
3. Do your answers change if you draw with partners?

<details><summary>Answer</summary>

What counts for the fit is a coalition's *total* weight: how often it is drawn times the weight of each of its rows. The total has to be proportional to $\pi(S)$.

1. All coalitions are drawn about equally often, so each row needs the weight $\pi(S)$.
2. The number of draws is already proportional to $\pi(S)$, so all rows get the *same* weight.
   If you gave them the weight $\pi(S)$ as well, the total would be $\pi(S)^2$, and that's $\alpha=2$: a fit that is wrong however much you spend.
   It's an easy mistake to make, because each half of the recipe is correct.
3. No. A coalition and its partner have the same kernel weight, since $\pi$ doesn't change when you swap $|S|$ and $n-|S|$.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Before you compare averages, look at one sample. We start with a fresh counter, so these are real calls to GPT-2: 64 different coalitions, a quarter of all. This is the full recipe, drawn by the kernel and with partners.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

fresh_score = CountedScore(prompt_score)
sample = draw_coalitions(8, budget=64, by_kernel=True, with_partner=True, seed=0)
estimate = kernelshap(fresh_score, 8, sample, [1.0] * len(sample))

print(f"{len(sample)} rows, {len(set(sample))} different coalitions, {fresh_score.calls} calls to GPT-2")
print("How often each size was drawn:", dict(sorted(Counter(map(len, sample)).items())))
print("\n           64 coalitions    Shapley")
for word, estimated, exact in zip(WORDS, estimate, shapley):
    print(f"{word:<10} {estimated:>+13.2f} {exact:>+10.2f}")
print(f"{'sum':<10} {estimate.sum():>+13.2f} {shapley.sum():>+10.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">96 rows, 64 different coalitions, 66 calls to GPT-2
How often each size was drawn: {1: 19, 2: 14, 3: 9, 4: 12, 5: 9, 6: 14, 7: 19}

           64 coalitions    Shapley
The                +0.05      +0.05
Statue             +1.36      +0.61
of                 -0.07      -0.16
Liberty            +0.80      +1.13
is                 -0.81      -0.52
in                 +0.35      +0.31
the                +0.13      +0.24
city               +2.75      +2.91
sum                +4.56      +4.56</pre>

</details>

##### Question - what do you notice? What does this sample get right, and what would you have to do to know how far off it is without the last column?

<details><summary>Answer</summary>

The sum is right, as always, and *city* comes out first. But *Statue* gets more than twice its credit and overtakes *Liberty*, so a report based on this sample would tell a wrong story about the name.
The sum tells you nothing about that error. A second sample with another seed would: if the two disagree, at least one of them is wrong by half of the difference or more.
That costs calls as well, which is why a good recipe is worth having.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which ingredient does the work?

Now the comparison. These are the recipes, each with the row weights you derived, plus one with the mistake from the last exercise:

| recipe | drawn by | with partner | weight of a row |
|---|---|---|---|
| `"uniform draws"` | chance | no | kernel |
| `"kernel draws"` | kernel | no | equal |
| `"uniform + partner"` | chance | yes | kernel |
| `"kernel + partner"` | kernel | yes | equal |
| `"kernel used twice"` | kernel | yes | kernel |

The first four are correct recipes that differ in one switch at a time. The last one is a control that should fail: more calls shouldn't rescue it.
And there's a second control, the game. We run everything on GPT-2 and also on the version with only singles and pairs, which behaved differently in both of the last parts.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - compare the recipes, with two controls

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30 minutes on this exercise.
> ```

Implement `sampling_study(score, num_players, budgets, seeds)`. It returns two levels of dictionaries with a tensor inside:
`study[game][recipe]` has shape `(len(budgets), len(seeds))`, and each entry is the largest absolute credit error of one sample.

- The games are `"as it is"` and `"singles and pairs only"`. Build the second one from `score`, as in Part 2.
- The recipes are the five names in the table.
- Compare each estimate with the exact Shapley values *of the game it was fitted to*.
- Use the seeds you're given for `draw_coalitions`, the same ones for every recipe, budget and game.

<details><summary>Hint</summary>

The function has four nested loops: games, recipes, budgets, seeds. Write down first what has to be computed once per game, and what once per sample.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def sampling_study(
#     score: Score, num_players: int, budgets: Sequence[int], seeds: Sequence[int]
# ) -> dict[str, dict[str, t.Tensor]]:
#     """The largest credit error of every sample: study[game][recipe] has shape (len(budgets), len(seeds))."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def sampling_study(
    score: Score, num_players: int, budgets: Sequence[int], seeds: Sequence[int]
) -> dict[str, dict[str, t.Tensor]]:
    """The largest credit error of every sample: study[game][recipe] has shape (len(budgets), len(seeds))."""
    recipes = {  # drawn by the kernel, drawn with partners, kernel as the row weight
        "uniform draws": (False, False, True),
        "kernel draws": (True, False, False),
        "uniform + partner": (False, True, True),
        "kernel + partner": (True, True, False),
        "kernel used twice": (True, True, True),
    }
    table = {coalition: score(coalition) for coalition in all_coalitions(num_players)}
    dividends = dividends_from_game(table, num_players)
    small = {group: dividend for group, dividend in dividends.items() if len(group) <= 2}
    games = {
        "as it is": table,
        "singles and pairs only": game_from_dividends(num_players, small, baseline=table[frozenset()]),
    }
    study = {}
    for game, values in games.items():
        exact = owen_values(values.__getitem__, num_players, [tuple(range(num_players))])
        study[game] = {}
        for recipe, (by_kernel, with_partner, kernel_rows) in recipes.items():
            errors = t.zeros(len(budgets), len(seeds), dtype=t.float64)
            for b, budget in enumerate(budgets):
                for s, seed in enumerate(seeds):
                    sample = draw_coalitions(num_players, budget, by_kernel, with_partner, seed)
                    weights = [shapley_kernel(len(c), num_players) if kernel_rows else 1.0 for c in sample]
                    estimate = kernelshap(values.__getitem__, num_players, sample, weights)
                    errors[b, s] = (estimate - exact).abs().max()
            study[game][recipe] = errors
    return study
# END SOLUTION


# HIDE
if MAIN:
    tests.test_sampling_study(sampling_study)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** compared with uniform draws, which switch will reduce the error more on GPT-2: drawing by the kernel, or drawing with partners?
And will the same switch win in the game with only singles and pairs?

The study replays the 256 scores you've already measured, so it costs no new model calls.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

budgets, seeds = [16, 32, 64, 128], range(100)
study = sampling_study(gpt2_score, 8, budgets, seeds)
utils.plot_sampling_study(
    study, budgets, {"as it is": "GPT-2", "singles and pairs only": "GPT-2, singles and pairs only"}, num_interior=254
)
plt.show()
for game, recipes in study.items():
    print(f"{game}: mean error at a budget of" + "".join(f"{budget:>9}" for budget in budgets))
    for recipe, errors in recipes.items():
        print(f"    {recipe:<{len(game) + 21}}" + "".join(f"{error:>9.3f}" for error in errors.mean(1)))
print(f"GPT-2, 'kernel used twice' with all 254 coalitions (exponent 2): {weight_sweep(gpt2_score, 8, [2.0])[0]:.3f}")
scores, pair_scores = list(gpt2_table.values()), list(pairs_table.values())
print(f"Scores: from {min(scores):.1f} to {max(scores):.1f} on GPT-2, from {min(pair_scores):.1f} to {max(pair_scores):.1f} with singles and pairs only")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sampling_study.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">as it is: mean error at a budget of       16       32       64      128
    uniform draws                    1.508    1.214    0.968    0.618
    kernel draws                     1.595    0.865    0.507    0.299
    uniform + partner                1.245    0.823    0.634    0.467
    kernel + partner                 1.606    0.784    0.387    0.216
    kernel used twice                1.813    1.559    0.946    0.679
singles and pairs only: mean error at a budget of       16       32       64      128
    uniform draws                                 13.115    7.941    5.488    3.311
    kernel draws                                  12.307    6.743    4.004    2.357
    uniform + partner                              0.070    0.000    0.000    0.000
    kernel + partner                               0.378    0.000    0.000    0.000
    kernel used twice                              0.378    0.000    0.000    0.000
GPT-2, 'kernel used twice' with all 254 coalitions (exponent 2): 0.630
Scores: from -12.3 to -1.3 on GPT-2, from -11.9 to 33.3 with singles and pairs only</pre>

</details>

<details><summary>Help - why are the errors on the right so much larger?</summary>

Compare the two panels' vertical axes. Many of GPT-2's pair dividends are large, and in the real model the higher-order interactions cancel most of them.
Without those, the scores vary much more, as the last line of the output shows, and so do the errors.
A score of 33 isn't even possible as a log-probability. The version with singles and pairs only is a control for our methods, not a better or worse language model.
That's why you should compare recipes within a panel, not across panels.

</details>

##### Question - which ingredient does the work? What does the control "kernel used twice" show?

<details><summary>Answer</summary>

**On GPT-2, both do.** At 64 coalitions, drawing by the kernel cuts the mean error from 0.97 to 0.51, drawing with partners cuts it to 0.63, and both together to 0.39.
With only 16 coalitions, none of this has set in yet: the four correct recipes lie between 1.25 and 1.61, with wide error bars.

**Without higher-order interactions, it's all about the partners.** Drawing by the kernel removes less than a third of the error, at any budget.
Drawing with partners removes *all* of it from 32 coalitions on, with either way of drawing. So "which ingredient is better" has no answer until you say for which game.

**"Kernel used twice" looks as if it converged.** Its error on GPT-2 falls with every step, and that's what makes the mistake dangerous.
But it's on its way to 0.63, the value of your curve at $\alpha=2$, while the correct recipes are on their way to zero.
Now look at the right panel: there the wrong recipe is as good as the correct one. If you had tested your code on that game only, you'd never have noticed the mistake.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise (no code) - why are pairs so easy?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

You've met the same fact three times: interactions of two players don't care about groups, about the power of the kernel, or about a small sample drawn with partners. Find out why.
Take a pair interaction between $i$ and $j$ with dividend $d$, any coalition $S$, and its partner $N\setminus S$.

1. Write down $v(S)-v(N\setminus S)$ for the three cases: $S$ contains both of them, one of them, or neither.
2. Find two numbers $\phi_i$ and $\phi_j$ so that $\sum_{k\in S}\phi_k-\sum_{k\notin S}\phi_k$ gives the same result in all three cases.
3. Does the same trick work for a triple with dividend $d$?

<details><summary>Answer</summary>

1. If both are in $S$, the difference is $d$. If neither is, both are in the partner, and it's $-d$. If $S$ has one of them, neither coalition has the pair, and it's 0.
2. $\phi_i=\phi_j=d/2$ gives $d$, $-d$ and 0. So the *difference* between partners behaves exactly like two separate players with half of the dividend each, and that's the Shapley value.
   When a coalition and its partner always come together with the same weight, only these differences decide the fit.
   A straight line passes through all of them, so there's no error left, whichever partners you happened to draw, as long as there are enough of them.
3. No. If $S$ has all three, the difference is $d$. If it has two of them, neither side is complete, and the difference is 0. A straight line with $d/3$ each would give $d$ and $d/3$.
   This misfit is what sampling has to average away.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The two explainers, side by side

Back to the question from the beginning: is the difference between KernelSHAP and PartitionSHAP an error, or a different question? You can now make the test we announced.
Give both explainers more computation, and see which difference from the Shapley values goes away.

**Make a prediction first:** the two phrases needed 60 model calls. How many calls does the full KernelSHAP recipe need to come closer to the Shapley values than the phrases?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

fig, ax = plt.subplots(figsize=(8.8, 4.2))
errors = study["as it is"]["kernel + partner"]
spent = [budget + 2 for budget in budgets]  # the empty and the full prompt are measured too
half = 1.96 * errors.std(1) / len(seeds) ** 0.5
ax.errorbar(spent, errors.mean(1), yerr=half, color=utils.GAINS, marker="s", capsize=2, linewidth=2, label="KernelSHAP (kernel + partner)")
ax.plot([spent[-1], 256], [errors.mean(1)[-1], (kernel_fit - shapley).abs().max()], color=utils.GAINS, linewidth=2, linestyle=":")
ax.scatter([256], [(kernel_fit - shapley).abs().max()], color=utils.GAINS, marker="*", s=220, zorder=3, label="KernelSHAP, all coalitions")
groupings = {
    "two phrases": PHRASES,
    "four phrases": [(0, 1), (2, 3), (4,), (5, 6, 7)],
}
for (name, groups), marker in zip(groupings.items(), "ov"):
    counted = CountedScore(gpt2_score)
    distance = (owen_values(counted, 8, groups) - shapley).abs().max().item()
    ax.plot([counted.calls, 256], [distance, distance], color=utils.NEW, linewidth=1.2, linestyle=":")
    ax.scatter([counted.calls], [distance], color=utils.NEW, marker=marker, s=60, zorder=3, label=f"Owen values: {name}")
    print(f"{name}: complete after {counted.calls} calls, largest difference from the Shapley values {distance:.2f}")
print("KernelSHAP, mean largest difference:", {calls: round(error, 2) for calls, error in zip(spent, errors.mean(1).tolist())})
ax.axhline(0, color=utils.MUTED, linewidth=1)
ax.set_xscale("log", base=2)
ax.set_xticks([18, 34, 66, 130, 256], [18, 34, 66, 130, 256])
ax.minorticks_off()
ax.set_xlabel("model calls")
ax.set_ylabel("largest difference from the Shapley values")
ax.set_title("What do more model calls buy?")
ax.legend(frameon=False, fontsize=8.5)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/error_or_question.png" width="820">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">two phrases: complete after 60 calls, largest difference from the Shapley values 1.51
four phrases: complete after 96 calls, largest difference from the Shapley values 0.54
KernelSHAP, mean largest difference: {18: 1.61, 34: 0.78, 66: 0.39, 130: 0.22}</pre>

</details>

##### Question - a paper reports PartitionSHAP credits as "an efficient approximation of the Shapley values". What would you ask the authors?

<details><summary>Answer</summary>

"An approximation of the Shapley values" is a claim about an error, so ask how large it is and how it changes with more calls.
Here the two phrases are 1.51 away from the Shapley values, and they stay there: the 60 calls are all the calls there are.
KernelSHAP is closer on average with only 34 calls (0.78), and it reaches the four phrases' 0.54, which cost 96 calls, with 66 (0.39). As an approximation, PartitionSHAP loses here.

But it isn't one. It's the exact answer to the question what the words add when the phrases arrive as blocks. If that's the authors' question, the credits are fine, and the paper should say so and list the phrases.
If it isn't, more computation won't help them.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What we found, and how we know

| Claim | The experiment behind it | Its control |
|---|---|---|
| Two explainers can disagree without any error. | Exact credits of one prompt, with and without phrases | Same scores, no sampling, and the same total |
| An uneven cut moves the credit of an interaction. | A boundary slides through a planted triple | A planted pair, cut in the same way, doesn't move |
| Only interactions of three or more words respond to a boundary, on GPT-2 too. | The heatmap without pairs is unchanged | The heatmap with singles and pairs only is empty |
| The strongest rows come from the state *The Statue of*. | Another last word, and the three rows calm down | In the other rows, the changes stay below half a point as before |
| With the Shapley kernel as weights, the fit gives the Shapley values; with other powers of it, it doesn't. | The error against the exponent $\alpha$ | With singles and pairs only, every exponent works |
| Which sampling ingredient helps depends on the interactions. | Four recipes that differ in one switch at a time | Using the kernel twice stays wrong; a game with only pairs |

Can you explain to somebody who hasn't done this lesson why interactions of *two* players never cause trouble here, and interactions of three do? Try it without a formula.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- A drawn row needs a weight that fits the way it was drawn: chance times weight has to be proportional to the kernel. Use the kernel twice, and the fit settles on wrong credits.
- On GPT-2, drawing by the kernel and drawing with partners both help. Together they left less than half of the error at 64 coalitions.
- With singles and pairs only, partners alone make the fit exact, because a coalition and its partner differ by a plain sum of credits. Such a game can't tell a correct recipe from a wrong one.
- The credits always add up to the total, so that is never evidence. The spread between samples is.
- KernelSHAP's distance from the Shapley values is an error, and calls remove it. PartitionSHAP's distance is a different question, and calls don't.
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
You've built the credits behind PartitionSHAP and KernelSHAP, found the rule that connects them to interactions, and taken a sampling recipe apart. We ran five more experiments and haven't shown you any of them.
Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried.
A wrong answer here isn't a failure. It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Q1, Q3 and Q4 can be worked out on paper; try that before you run anything.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one setting beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and any other interval earns nothing; a ranking earns one point for each pair of runs you order correctly; a one-word answer earns full points or nothing.
There are 14 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson.
The prompt was *The Statue of Liberty is in the city of*, the score the log-probability of *New*. Without groups, *Statue* got 0.61. In the rows *Statue | of* and *of | Liberty* its credit was negative.
The largest change of any credit in the whole heatmap was 1.85.
The two phrases of four words each needed 60 model calls, no groups 256.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Five players, three groups &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** Three interacting players with a dividend of 1 got 1/2, 1/4 and 1/4 when a boundary separated one of them from the other two.
**This question changes.** Five players interact, and they sit in three groups: two of them are alone, three are together.

```diff
- triple = game_from_dividends(6, {frozenset({1, 2, 3}): 1.0})
+ five_way = game_from_dividends(5, {frozenset({0, 1, 2, 3, 4}): 1.0})
- owen_values(triple.__getitem__, 6, [(0, 1), (2, 3, 4, 5)])
+ owen_values(five_way.__getitem__, 5, [(0,), (1,), (2, 3, 4)])
```

**What is the credit of player 4?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.08 | 0.08 to 0.14 | 0.14 to 0.22 | 0.22 to 0.3 | 0.3 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Move the name &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Out of eight rows (seven boundaries, and no boundary), *Statue* got a negative credit in two: *Statue | of* and *of | Liberty*.
**This question changes.** The sentence. The name now sits in the middle, so there are nine words and nine rows. The prompt still ends in *of*, and the score is still the log-probability of *New*.

```diff
- WORDS = ("The", "Statue", "of", "Liberty", "is", "in", "the", "city")
+ VISIT = ("We", "visited", "the", "Statue", "of", "Liberty", "in", "the", "city")
- boundary_scan(CountedScore(prompt_score), 8)[:, 1]
+ boundary_scan(CountedScore(visit_score), 9)[:, 3]
```

**In how many of the nine rows is the credit of *Statue* negative?**

| a | b | c | d | e |
|---|---|---|---|---|
| 0 | 1 | 2 or 3 | 4 to 6 | 7 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. What does a grouping cost? &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Two groups of four words needed 60 different model calls instead of 256.
**This question changes.** The sizes of the groups. The words stay the same.

```diff
  counted = CountedScore(prompt_score)
- owen_values(counted, 8, [(0, 1, 2, 3), (4, 5, 6, 7)])
+ owen_values(counted, 8, groups)
  counted.calls
```

**Rank these three groupings by the number of model calls, lowest to highest**, writing e.g. `C < B = A`, with `=` for equal numbers:

- **A** four groups of two: `[(0, 1), (2, 3), (4, 5), (6, 7)]`
- **B** one word against the rest: `[(0,), (1, 2, 3, 4, 5, 6, 7)]`
- **C** two words against the rest: `[(0, 1), (2, 3, 4, 5, 6, 7)]`
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. The cheapest exact answer &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** On GPT-2 with only singles and pairs, samples of 32 different coalitions drawn with partners gave the exact Shapley values.
**This question changes.** You choose the coalitions yourself, as cleverly as you like. But it has to be one fixed list that works for *every* eight-player game with only singles and pairs.
The empty and the full coalition are measured anyway and don't count.

```diff
- sample = draw_coalitions(8, budget=32, by_kernel=True, with_partner=True, seed=seed)
+ sample = [...]  # your choice of different coalitions, each with its partner
- kernelshap(pairs_table.__getitem__, 8, sample, [1.0] * len(sample))
+ kernelshap(any_game_of_singles_and_pairs, 8, sample, [1.0] * len(sample))
```

**What is the smallest number of different coalitions, partners included, that gives the exact Shapley values of all these games?**

| a | b | c | d | e |
|---|---|---|---|---|
| 4 or fewer | 5 to 8 | 9 to 12 | 13 to 20 | more than 20 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Another landmark &nbsp;·&nbsp; Hard &nbsp;·&nbsp; one word &nbsp;·&nbsp; 2 points

**From the lesson.** A boundary changed some word's credit by up to 1.85 points on the Statue of Liberty prompt.
**This question changes.** The landmark and the answer: *The Eiffel Tower is in the city of*, and the score is the log-probability of *Paris*. The changes in credit are measured in the same unit.

```diff
- WORDS, target = ("The", "Statue", "of", "Liberty", "is", "in", "the", "city"), " New"
+ TOWER, target = ("The", "Eiffel", "Tower", "is", "in", "the", "city"), " Paris"
  scan = boundary_scan(score, num_players)
  (scan - scan[0]).abs().max()
```

**Is the largest change on this prompt** *smaller*, *similar* **or** *larger*? (*Similar* means within 20% of 1.85.)
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Your answers

Fill in every answer before you open any Reveal below.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "C < B = A", from lowest to highest
    "Q4": "",
    "Q5": "",  # "smaller", "similar" or "larger"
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
Now the key, and your score. (The key is written out in the cell below. If you'd rather not see it before you've answered, answer first.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz({
    "Q1": Interval("b", points=3),
    "Q2": Interval("c", points=3),
    "Q3": Ranking("A < C < B"),
    "Q4": Interval("d", points=3),
    "Q5": Word("smaller", points=2, choices=("smaller", "similar", "larger")),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: five players, three groups</summary>

Player 4 gets **1/9, about 0.111**. The two players who are alone get 1/3 each.

**Answer: b.**

**The mental model.** The dividend is shared twice. Three groups touch the interaction, so each group gets 1/3. Player 4's group then splits its third among its three members.
Without groups everybody would have had 1/5. Player 4 loses almost half of that just because it was put into a group with two others.
If you chose c, you probably shared the dividend equally among the five. If you chose a, you may have divided by the number of players once more.

</details>

<details>
<summary>Reveal - Q2: move the name</summary>

*Statue* gets a negative credit in **2 of the 9 rows**, and they are the same two boundaries as before: *Statue | of* (-1.30) and *of | Liberty* (-1.37). Without groups its credit is +0.66.

**Answer: c.**

**The mental model.** The pattern belongs to the name and to the last word of the prompt, not to a place in the sentence. *Visited the Statue of* and *the Statue of* are again prompts that GPT-2 completes with *Liberty*.
When the name moves two places to the right, the two rows move with it.
If you chose a, you expected the pattern to be an accident of the exact sentence. If you chose d or e, you may have expected *We visited* to do harm as well.

</details>

<details>
<summary>Reveal - Q3: what does a grouping cost?</summary>

Four groups of two need **80** calls, two words against the rest **132**, and one word against the rest **256**, as many as no groups at all.

**Answer: A < C < B.**

**The mental model.** Each player has to meet every subset of its own group, and that doubles with every member: a group of seven words needs $2^7$ coalitions, once with and once without the eighth word. That's all of them.
The largest group decides the price. Groups save calls only if *all* of them are small.
If you put B first, you judged by the small group.

</details>

<details>
<summary>Reveal - Q4: the cheapest exact answer</summary>

**14** coalitions are enough: seven single words, each with its partner. We'll call a coalition and its partner a couple.
With six couples there's no such list: the best of 500 choices was off by 0.41 on at least one of six games.

**Answer: d.**

**The mental model.** In a game of singles and pairs, the difference between a coalition and its partner behaves exactly like a sum of separate credits.
So each couple gives you one clean linear equation for the eight credits.
The total gives you an eighth equation for free, which leaves seven to buy: $7\times2=14$. With six couples there are fewer equations than unknowns.
That's 16 calls with the empty and the full prompt, instead of 256.
If you chose e, you took the 32 from the lesson for a limit. If you chose b, you counted each couple once: 7 or 8 equations are right, but each of them takes two calls.

</details>

<details>
<summary>Reveal - Q5: another landmark</summary>

The largest change is **0.89**, in the row *is | in*, against 1.85 for the Statue of Liberty.

**Answer: smaller.**

**The mental model.** The large changes on the first prompt didn't come from cutting a name. They came from *The Statue of*, a leftover prompt that GPT-2 finishes with a word other than *New*, with near certainty.
*The Eiffel of* doesn't do that. It makes *Paris* much more likely than no words at all (-3.78 against -8.82).
So we're closer to the ending *called*, where the largest change was 0.48. What's left is a milder accident: in the row *is | in*, the word that loses 0.89 is *is*.
When *The Eiffel Tower* is already there, it turns the prompt into *The Eiffel Tower is of*, and *Paris* drops from -3.81 to -9.38. GPT-2's first guess is then *course*.
If you chose *similar*, you may have expected every name to behave like the Statue of Liberty.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q1, Q3 and Q4 are instant to check. For Q2 and Q5 you can go further and try a landmark of your own.
Pick a target that starts with a space and is a single token, and keep to about eight words, because each additional word doubles the number of calls.

```python
MY_WORDS, MY_TARGET = ("The", "Leaning", "Tower", "of", "Pisa", "is", "in"), tokenizer.encode(" Italy")[0]
my_score = CountedScore(lambda visible: next_word_logprobs(MY_WORDS, "beautiful", visible)[MY_TARGET].item())
my_scan = boundary_scan(my_score, len(MY_WORDS))
utils.plot_boundary_maps({"my prompt": my_scan - my_scan[0]}, MY_WORDS)
```

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which recomputes all the key runs and draws the figure below. You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the key above matches what the runs produced.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]


def log_prob_of(words: Sequence[str], target: str) -> CountedScore:
    """The log-probability of `target` after the visible words and the ending "of", as a counted score."""
    token = tokenizer.encode(target)[0]
    return CountedScore(lambda visible: next_word_logprobs(words, "of", visible)[token].item())


five_way = game_from_dividends(5, {frozenset(range(5)): 1.0})
five_credits = owen_values(five_way.__getitem__, 5, [(0,), (1,), (2, 3, 4)])
q1_value = five_credits[4].item()

VISIT = ("We", "visited", "the", "Statue", "of", "Liberty", "in", "the", "city")
visit_scan = boundary_scan(log_prob_of(VISIT, " New"), 9)
q2_value = int((visit_scan[:, 3] < 0).sum())

q3_values = {}
for letter, groups in {"A": [(0, 1), (2, 3), (4, 5), (6, 7)], "B": [(0,), tuple(range(1, 8))], "C": [(0, 1), tuple(range(2, 8))]}.items():
    counted = CountedScore(gpt2_score)
    owen_values(counted, 8, groups)
    q3_values[letter] = counted.calls


rng = random.Random(0)
pair_games = [pairs_table]  # GPT-2's singles and pairs, and five random games of the same kind
for _ in range(5):
    pair_games.append(game_from_dividends(8, {group: rng.gauss(0, 1) for group in only_pairs}))
pair_games = [(game, owen_values(game.__getitem__, 8, NO_GROUPS)) for game in pair_games]


def error_with_couples(firsts: Sequence[Coalition]) -> float:
    """KernelSHAP's largest credit error on any of the six games, from these coalitions and their partners."""
    sample = [coalition for first in firsts for coalition in (first, everyone - first)]
    weights = [1.0] * len(sample)
    return max((kernelshap(game.__getitem__, 8, sample, weights) - exact).abs().max().item() for game, exact in pair_games)


seven_couples = error_with_couples([frozenset({word}) for word in range(7)])
halves = [coalition for coalition in interior if 0 in coalition]  # one of each couple
six_couples = min(error_with_couples(rng.sample(halves, 6)) for _ in range(500))
q4_value = 14 if seven_couples < 1e-9 < six_couples else None

TOWER = ("The", "Eiffel", "Tower", "is", "in", "the", "city")
tower_scan = boundary_scan(log_prob_of(TOWER, " Paris"), 7)
tower_change = (tower_scan - tower_scan[0]).abs()
base_max = (gpt2_scan - gpt2_scan[0]).abs().max().item()
q5_value = tower_change.max().item()
q5_word = "smaller" if q5_value < 0.8 * base_max else "larger" if q5_value > 1.2 * base_max else "similar"

print("Q1: credits", [round(credit, 3) for credit in five_credits.tolist()])
print(f"Q2: credit of 'Statue' is negative in {q2_value} of 9 rows")
for name, credit in zip(utils.boundary_names(VISIT), visit_scan[:, 3].tolist()):
    print(f"      {name:<16} {credit:+.2f}")
print("Q3: model calls", q3_values)
print(f"Q4: largest error on six games with 7 couples (14 coalitions) {seven_couples:.0e}; best of 500 choices of 6 couples {six_couples:.2f}")
row = int(tower_change.max(1).values.argmax())
print(f"Q5: largest change {q5_value:.2f}, in the row '{utils.boundary_names(TOWER)[row]}'; Statue of Liberty {base_max:.2f}")
print("      largest change in each row", [round(value, 2) for value in tower_change.max(1).values.tolist()])
print(f"      Statue of Liberty with the ending 'called': {(called_scan - called_scan[0]).abs().max():.2f}")
print("      change in the row 'is | in':", dict(zip(TOWER, (tower_scan[4] - tower_scan[0]).numpy().round(2).tolist())))
for visible in ((), (0, 1), (0, 1, 2), (0, 1, 2, 3)):
    logprobs = next_word_logprobs(TOWER, "of", visible)
    guess = tokenizer.decode(logprobs.argmax().item())
    print(f"      '{' '.join(TOWER[word] for word in visible)} of': log p(Paris) = {logprobs[tokenizer.encode(' Paris')[0]]:.2f}, first guess '{guess}'")
utils.plot_quiz_runs(
    {
        "Q1: credits, groups of 1, 1 and 3": {f"*player {player}": credit for player, credit in enumerate(five_credits.tolist())},
        "Q2: rows where Statue is negative": {"The Statue ...": int((gpt2_scan[:, 1] < 0).sum()), "*We visited ...": q2_value},
        "Q3: model calls": {"4 + 4": 60, "*A: 2 + 2 + 2 + 2": q3_values["A"], "*C: 2 + 6": q3_values["C"], "*B: 1 + 7": q3_values["B"]},
        "Q4: worst error on six pair games": {"*6 couples (best of 500)": six_couples, "*7 couples": seven_couples},
        "Q5: largest change in credit": {"Statue of Liberty": base_max, "*Eiffel Tower": q5_value},
    },
    ylabels=["credit", "rows", "calls", "largest credit error", "points of log-probability"],
)
plt.show()

# The written key must match what these runs produced.
EDGES = {"Q1": [0.08, 0.14, 0.22, 0.3], "Q2": [1, 2, 4, 7], "Q4": [5, 9, 13, 21]}
for name, value in {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value}.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, the run says {letter} ({value:.4g})"
ranking = Ranking.from_values(q3_values, eps=0.5)
assert quiz.questions["Q3"].grade(ranking.key_text)[0] == quiz.questions["Q3"].out_of, f"Q3: the runs say {ranking.key_text}"
assert quiz.questions["Q5"].key == q5_word, f"Q5: the key says {quiz.questions['Q5'].key}, the run says {q5_word}"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})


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

One panel per question; gray bars are runs from the lesson and orange bars are the new ones.
**Q1:** the two players who are alone get a third each, and the other three share the last third. **Q2:** the two negative rows move along with the name.
**Q3:** the price follows the largest group, and one word against seven costs as much as no groups.
**Q4:** seven couples (a coalition and its partner) leave no error (no bar), and six can't be enough. **Q5:** without the accident of *The Statue of*, a boundary changes the credits less.

</details>

## What this quiz tested

- **An interaction is shared twice**, among the groups and then within them (Q1).
- **A surprising credit has a cause you can move**: it went along with the name (Q2) and stayed away from a prompt without the odd state (Q5).
- **Grouping is cheap only if every group is small** (Q3).
- **With singles and pairs only, a coalition and its partner make one exact equation** (Q4).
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
## Bonus: ask the library

The `shap` library has both explainers. Give them the smallest version of your toy: three players, and a score of 1 only if all three are there. `PartitionExplainer` needs to know how the players are grouped.
It takes a *tree* that joins two groups at a time, and here we tell it to join players 0 and 1 first.

**Make a prediction first:** which credits will each of them return?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

import logging

import numpy as np

logging.getLogger("shap").setLevel(logging.WARNING)
import shap


def all_three(masks: np.ndarray) -> np.ndarray:
    """1 for the rows in which all three players are there."""
    return masks[:, 0] * masks[:, 1] * masks[:, 2]


hidden, shown = np.zeros((1, 3)), np.ones((1, 3))
tree = np.array([[0.0, 1.0, 0.5, 2.0], [2.0, 3.0, 1.0, 3.0]])  # join 0 and 1 (this makes group 3), then 2 and group 3
kernel_credits = shap.KernelExplainer(all_three, hidden).shap_values(shown, silent=True)[0]
masker = shap.maskers.Partition(hidden, clustering=tree)
partition_credits = shap.explainers.Partition(all_three, masker)(shown, silent=True).values[0]
print("shap.KernelExplainer:   ", kernel_credits.round(3).tolist())
print("shap.PartitionExplainer:", partition_credits.round(3).tolist())


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">shap.KernelExplainer:    [0.333, 0.333, 0.333]
shap.PartitionExplainer: [0.25, 0.25, 0.5]</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

One library, one game, two answers, and you can explain both: 1/3 each without groups, and 1/4, 1/4 and 1/2 with the pair (0, 1) against player 2.

The tree has a consequence that's easy to miss. `PartitionExplainer` always works with groups inside groups, each split into two. Wherever a triple comes apart in such a tree, it comes apart two against one.
So a triple is *never* shared equally, whatever tree you use: somebody always gets 1/2.

</details>

## Bonus: groups inside groups

Extend `owen_values` to a tree. A tree is a nested tuple such as `(((0, 1), 2), (3, (4, 5)))`, and only those orders count in which *every* subtree arrives as one block.
Work out the rule for dividends first: at each split that separates an interaction, half of what's left goes to each side.
Then predict what a pair, a triple and a four-way interaction get in different trees, and check the triple against the library.
Is there a tree in which a four-way interaction is shared equally?

## Bonus: a smarter budget

The recipe `"kernel + partner"` can draw the same coalition many times, although it learns nothing from the second time.
You could take *all* coalitions with one word or with one word missing first, and draw only the rest (the `shap` library does something like this).
Those rows aren't random anymore, so think about their row weights before you write code. Then add your recipe to `sampling_study`. At which budgets does it beat `"kernel + partner"`?

## What this lesson doesn't show

- We looked at one prompt closely, and at three relatives of it. That a boundary changes credits on GPT-2 is a measurement for these prompts, not a law about language models.
  The rule $1/(k\,m)$ is a theorem, and it holds for every model.
- "Hidden" meant *deleted* here. Replacing words by a neutral token, or by words from other texts, gives a different game with other odd states. No explainer can make this choice for you.
- GPT-2 small isn't very sure about New York, and the score is the log-probability of a single token. Another score, such as the probability itself, has other interactions.
- We measured the error of KernelSHAP by comparing it with all 256 scores. On a real problem you don't have those, and the spread between samples is the best you can get.
  It shows you the noise, but it can't show a mistake like using the kernel twice.
- Eight words are few. How many calls you need for thirty words depends on how strong their higher interactions are, and nothing here tells you that in advance.

Where to go next: section 16.3 meets explainers that read the credits out of the model's structure instead of sampling, and section 16.6 looks for the few interactions that matter in a longer GPT-2 prompt.

## Reading links

- [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874): SHAP, and the regression behind KernelSHAP.
- [Improving KernelSHAP:
  Practical Shapley Value Estimation via Linear Regression](https://arxiv.org/abs/2012.01536): what drawing with partners ("paired sampling") does to the variance, and how to tell when you've sampled enough.
- [Values of Games with A Priori Unions](https://doi.org/10.1007/978-3-642-45494-3_7): Owen's original paper.
- The `shap` library's documentation for [KernelExplainer](https://shap.readthedocs.io/en/latest/generated/shap.KernelExplainer.html)
  and [PartitionExplainer](https://shap.readthedocs.io/en/latest/generated/shap.PartitionExplainer.html).
'''
