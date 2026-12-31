# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Two Heads That Do Nothing Alone", "icon": "1-circle-fill", "subtitle": "(30%)"},
    {"title": "One Number per Pair", "icon": "2-circle-fill", "subtitle": "(30%)"},
    {"title": "All 24 Heads", "icon": "3-circle-fill", "subtitle": "(30%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [16.5] Shapley Interactions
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
Here is a string of random tokens, written twice:

```
 lamp  seven  river  blue  Tom ... | lamp  seven  river  →  ?
```

The next token should be ` blue`. Nothing in the language says so. The model has to look back, find the earlier ` river` and copy what came after it.
The small two-layer model from original ARENA's [1.2](../../../chapter1_transformer_interp/exercises/part2_intro_to_mech_interp/) can do this, and there you found three of the heads that make it work:
head 0.7 (layer 0, head 7) looks at the previous token, and heads 1.4 and 1.10 in the next layer are *induction heads*, which copy.

Now switch off all 24 attention heads of this model, so that each of them only writes its average output. The model is lost, as you'd expect.
Switch on head 0.7 alone: nothing happens. Switch it off again and switch on head 1.10 alone: nothing happens either.

**What will happen if you switch on both of them, and only them?**

- **Nothing.** Zero plus zero is zero, and 22 of the 24 heads are still off.
- **Some of the ability comes back,** but the model needs its other heads for the rest.
- **Nearly all of it comes back.** The two heads *are* the circuit.

Write down your bet. You'll run the experiment in the first exercise.

Whatever you bet on, notice what kind of claim it is. It isn't about head 0.7, and it isn't about head 1.10. It's about the *pair*, and no list with one number per head can make it.
The Shapley values of [16.1] are such a list. In this lesson you'll build the numbers that belong to pairs: **interaction scores**.

In this section you will:

- turn the 24 heads of a real model into a game, and measure what two heads do together that neither does alone;
- find pairs of heads that *cannot* interact, by thinking instead of measuring, and use them later as a lie detector;
- compute the **Shapley interaction index** of every pair in a small circuit, and find out where each score comes from;
- compare three explanations made of single credits and pair credits by what they predict (**Shapley-Taylor** and **Faith-Shap** are two of them);
- estimate all 276 pair scores of the complete model from a sample of runs (**SHAP-IQ**), put the estimate on the lie detector, and try to design a better experiment for the same price.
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
We also use the model and the repeated tokens of 1.2, and one weighted fit from [16.2]. You get both ready-made, so you don't have to do those lessons first.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Two heads that do nothing alone

You'll build the game (players: heads, score: how well the model continues the repeated string) and measure pairs of heads with different company around them. Then you'll go looking for other heads that help.

> ##### Learning Objectives
>
> - Turn a set of attention heads into a game by replacing the other heads with their mean output
> - Measure an interaction with four runs: neither, one, the other, both
> - Work out from the architecture which pairs of heads can never interact

### 2️⃣ One number per pair

A pair's interaction depends on who else is there. You'll average it into one score, take that score apart, and then ask what a table of single and pair credits can predict.

> ##### Learning Objectives
>
> - Implement the Shapley interaction index from its definition and from dividends
> - Trace a pair's score back to the groups of heads it comes from
> - Implement Shapley-Taylor and Faith-Shap, and compare explanations by the scores they predict

### 3️⃣ All 24 heads

With 24 heads there are 16,777,216 states. You'll estimate every pair score from a few thousand of them, check the estimate against pairs whose true score you know, and improve the experiment.

> ##### Learning Objectives
>
> - Implement SHAP-IQ, where one run updates the score of every pair
> - Use pairs that cannot interact as a control for a noisy estimate
> - Design an unbiased estimator with less noise, and compare methods at the same number of model runs

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you.

> ##### Learning Objectives
>
> - Predict interaction scores after a change of the circuit, of the output scale, of the players and of the budget

### ☆ Bonus

Open questions, limits of what you measured, and further reading.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

All cells together take about 6 minutes on a laptop CPU. The model is a download of about 0.3 GB (the same file as in 1.2).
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
import sys
from collections.abc import Callable
from pathlib import Path

import torch as t
from IPython import get_ipython
from jaxtyping import Bool, Float, Int
from torch import Tensor
from transformer_lens import HookedTransformer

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
from chapter16_shapley_attribution_baselines.exercises.part5_shapley_interactions import tests, utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    t.set_grad_enabled(False)
    utils.set_plot_style()


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

model = utils.load_model(device)
tokens = utils.repeated_tokens(model, n_sequences=8, half=25, seed=1231)
mean_z = utils.mean_head_outputs(model)

print("tokens:", tuple(tokens.shape), " one start token, then 25 random tokens, twice")
print("mean_z:", tuple(mean_z.shape), " the average output of every head on random tokens without repetition")
print("the end of the first sequence:", model.to_string(tokens[0, -6:]).__repr__())


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Two Heads That Do Nothing Alone
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 24 heads as a game

A game needs players and a score for every set of players. Our players are the 24 attention heads. We number them from 0 to 23: head $h$ of layer $l$ is player $12\,l+h$, so head 1.10 is player 22.

**On and off.** A head that is on does what it always does. A head that is off writes the same vector at every position: its average output over random tokens. (You may know this as *mean ablation*.) It still writes something, but nothing that depends on the text.

**The score.** Take the second half of each repeated string. At every position we ask: how far does the logit of the *correct* next token lie above the average logit of all 50,278 tokens? Then we average over positions and sequences.
A score near 0 means that the correct token isn't special. Every extra point multiplies the odds of the correct token by $e\approx2.7$, compared with a typical token.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - switch heads on and off

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement `score_heads`. It gets several states at once: `on[s, p]` says whether head number `p` is on in state `s`. For each state, run the model on all sequences in `tokens` with the other heads switched off, and return the mean score over the sequences.

The heads' outputs pass through the hook point `blocks.{layer}.attn.hook_z`, with shape `(batch, position, head, d_head)`. `mean_z[layer, head]` is what a head writes there when it's off.

`read(model, final, tokens)` gives you the score of each sequence from the residual stream after the last layer, `final`. To get `final`, call `model.run_with_hooks(..., stop_at_layer=2)`: it stops before the unembedding, which saves most of the time.

<details><summary>Hint - one batch for everything</summary>

With `S` states and `B` sequences you need a batch of `S * B` rows, so that every state meets every sequence. `tensor.repeat` and `tensor.repeat_interleave` give you two different orders. Which one do you need for the tokens, and which one for the states?

</details>

<details><summary>Hint - the hook</summary>

A hook function gets `z` and `hook`, and `hook.layer()` tells you the layer. `t.where` chooses between two tensors, if you give the on/off tensor the right number of dimensions.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def score_heads(
    model: HookedTransformer,
    on: Bool[Tensor, "states heads"],
    tokens: Int[Tensor, "sequences positions"],
    mean_z: Float[Tensor, "layers heads_per_layer d_head"],
    read: Callable = utils.correct_token_score,
) -> Float[Tensor, "states"]:
    """The mean score of each state: heads that are on work as usual, the others write their mean output."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n_states, n_sequences = len(on), len(tokens)
    batch_tokens = tokens.repeat(n_states, 1)
    batch_on = on.view(n_states, *mean_z.shape[:2]).repeat_interleave(n_sequences, dim=0)

    def switch(z, hook):
        keep = batch_on[:, hook.layer()][:, None, :, None]
        return t.where(keep, z, mean_z[hook.layer()])

    final = model.run_with_hooks(
        batch_tokens,
        stop_at_layer=2,
        fwd_hooks=[(f"blocks.{layer}.attn.hook_z", switch) for layer in range(2)],
    )
    return read(model, final, batch_tokens).view(n_states, n_sequences).mean(1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_score_heads(score_heads)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
From here on, `score(on)` runs our model on our tokens in small batches and returns the scores on the CPU. `state("0.7", "1.10")` builds the state in which only these heads are on.

**Make a prediction first:** you made your bet for 0.7 and 1.10 in the introduction. Now add two more. What will 1.4 and 1.10 do together, the two heads that copy? And how close will all three heads come to the complete model?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def score(on: Bool[Tensor, "states heads"], tokens=tokens, read=utils.correct_token_score) -> Float[Tensor, "states"]:
    """The scores of any number of states, in batches."""
    chunks = [score_heads(model, chunk.to(device), tokens, mean_z, read) for chunk in on.split(32)]
    return t.cat(chunks).double().cpu()


def state(*names: str) -> Bool[Tensor, "heads"]:
    """The state in which exactly the named heads are on."""
    on = t.zeros(utils.N_HEADS, dtype=t.bool)
    on[[utils.head_index(name) for name in names]] = True
    return on


groups = [(), ("0.7",), ("1.4",), ("1.10",), ("0.7", "1.4"), ("0.7", "1.10"), ("1.4", "1.10"), ("0.7", "1.4", "1.10")]
first_scores = score(t.stack([state(*group) for group in groups]))
complete = score(t.ones(1, utils.N_HEADS, dtype=t.bool)).item()
utils.plot_states(["\n".join(group) or "none" for group in groups], first_scores, complete)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/two_heads.png" width="850">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - which bet was right? And what do the three heads leave open?

<details><summary>Answer</summary>

The middle one. With every head off the score is 0.13, and 0.7, 1.4 or 1.10 alone don't move it. Together, 0.7 and 1.10 bring it to 2.98: **zero plus zero is almost three**.

This isn't magic. An induction head looks for the place where the *previous* token was the current one. The information "my previous token was ..." is written by 0.7. Without 0.7 the head 1.10 has nothing to look for, and without 1.10 nobody reads what 0.7 wrote.

1.4 and 1.10 together do nothing, for the same reason: both of them wait for 0.7.

And the three heads reach 4.34, while the complete model reaches 10.40. More than half of the ability is still missing. So the circuit from 1.2 is real, but there must be other heads that help. We'll look for them soon.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Four runs for one interaction

"Together they do more than each alone" can be turned into a number. Choose two heads $a$ and $b$, and a **context** $C$: the set of other heads that are on. Then run four states:

| | $b$ off | $b$ on |
|---|---|---|
| **$a$ off** | $v(C)$ | $v(C+b)$ |
| **$a$ on** | $v(C+a)$ | $v(C+a+b)$ |

How much does $a$ help when $b$ is on? That's the difference in the right column. How much does it help when $b$ is off? That's the left column. The interaction is the difference between these two differences:

$$\Delta_{ab}(C)=\big[v(C+a+b)-v(C+b)\big]-\big[v(C+a)-v(C)\big].$$

It is called the **second difference**. If the two heads simply add up, it is 0. If each needs the other, it's positive. If they do the same job, so that one is enough, it's negative.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - measure an interaction in a context

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `second_difference`. `score` takes a boolean tensor of shape `(states, heads)` and returns one number per state. `context` is one state. Your function decides whether `a` and `b` are on, so it shouldn't matter what the context says about them.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def second_difference(score: Callable, context: Bool[Tensor, "heads"], a: int, b: int) -> float:
    """How much more a and b add together than separately, while the other heads of `context` are on. Uses four runs."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    corners = context.repeat(4, 1)
    corners[:, a] = t.tensor([False, True, False, True])
    corners[:, b] = t.tensor([False, False, True, True])
    neither, only_a, only_b, both = score(corners).tolist()
    return both - only_a - only_b + neither
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_second_difference(second_difference)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now measure the three pairs in the two most extreme contexts: with nobody else on, and with everybody else on. The second one is the usual knock-out experiment: start from the complete model, remove one head, the other, and both.

**Make a prediction first:** 1.4 and 1.10 did nothing when they were alone. With all other heads on, both of them copy. Will their interaction be positive (they need each other), negative (they do the same job, so one is enough) or zero?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

nobody, everybody = t.zeros(utils.N_HEADS, dtype=t.bool), t.ones(utils.N_HEADS, dtype=t.bool)
print(f"{'pair':<14}{'nobody else on':>16}{'everybody else on':>20}")
for a, b in [("0.7", "1.10"), ("0.7", "1.4"), ("1.4", "1.10")]:
    values = [second_difference(score, context, utils.head_index(a), utils.head_index(b)) for context in (nobody, everybody)]
    print(f"{a + ' - ' + b:<14}{values[0]:>16.2f}{values[1]:>20.2f}")

without_one = [score((everybody ^ state(name))[None]).item() for name in ("1.4", "1.10")]
without_both = score((everybody ^ state("1.4", "1.10"))[None]).item()
print(f"\nScore of the complete model {complete:.2f}, without 1.4 {without_one[0]:.2f}, without 1.10 {without_one[1]:.2f}, without both {without_both:.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">pair            nobody else on   everybody else on
0.7 - 1.10                2.84                5.99
0.7 - 1.4                 1.36                3.51
1.4 - 1.10                0.00                0.00

Score of the complete model 10.40, without 1.4 6.88, without 1.10 4.39, without both 0.88</pre>

</details>

##### Question - what depends on the context, and what doesn't?

<details><summary>Answer</summary>

The pairs with 0.7 interact more than twice as strongly when the other heads are on. So "the interaction of 0.7 and 1.10" isn't one number yet: it depends on the company. (You met the same problem in 16.1, where one component had eight different effects.)

The pair 1.4 - 1.10 has the interaction 0.00 in both contexts. The two heads don't need each other, and they don't replace each other either. Removing both costs exactly as much as removing one plus removing the other.

If you expected a negative number because they do the same job: a backup would show up as one, but here each head adds its own push for the correct token, and the pushes add up.

Zero to two decimals in two very different contexts looks like more than luck. The next exercise is about why.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise (no code) - which pairs can never interact?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

This model has two layers of attention and nothing else: no MLPs and no LayerNorm. Our score is linear in the final residual stream: a dot product with fixed directions, plus a constant.

1. Write the final residual stream as a sum. Which terms change when you switch head 1.4 on or off?
2. Use this to show that $\Delta_{1.4,\,1.10}(C)=0$ for *every* context $C$.
3. There are 276 pairs of heads. For how many of them does your argument work? Why does it fail for 0.7 and 1.10, and why for two heads of layer 0?
4. Name one change to the model or to the score that would break the argument.

<details><summary>Hint</summary>

What does a head in layer 1 read? Can it see what another head in layer 1 writes?

</details>

<details><summary>Answer</summary>

1. The final residual stream is the embedding, plus the outputs of the twelve heads of layer 0, plus the outputs of the twelve heads of layer 1. All heads of layer 1 read the stream as it is *after layer 0*. So switching 1.4 changes one term only: its own output.
2. Fix the layer-0 heads in $C$. Then every head of layer 1 writes the same thing, whichever other layer-1 heads are on. The score is linear in the stream, so 1.4 adds the same number of points with and without 1.10. The two differences in $\Delta$ are equal, and it is zero.
3. For every pair inside layer 1: $12\cdot11/2=\mathbf{66}$ pairs. It fails for 0.7 and 1.10 because 1.10 reads what 0.7 writes. It also fails for two heads of layer 0: they don't see each other, but a head of layer 1 reads both of them, and its attention isn't linear in what it reads.
4. For example: a third layer, an MLP or a LayerNorm after layer 1, or a score that isn't linear in the logits, such as the probability of the correct token.

Keep the number 66 in mind. We rarely know the true answer for a real model. Here we know it for 66 pairs, without a single measurement.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Who else helps?

The three heads from 1.2 recover less than half of the score. The quickest way to find helpers is to take the complete model and switch off one head at a time.

**Make a prediction first:** how many of the other 21 heads will turn out to matter? And in which layer do you expect them?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

one_off = everybody ^ t.eye(utils.N_HEADS, dtype=t.bool)
knock_outs = score(one_off) - complete
utils.plot_knock_outs(knock_outs, named=[utils.head_index(name) for name in ("0.7", "1.4", "1.10")])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/knock_outs.png" width="850">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Two more heads stand out, 0.4 and 0.11, both in layer 0. They aren't new: 1.2 leaves them to a very hard bonus exercise. Here we can measure what they're worth. Are they enough? Switch on these five heads and nothing else.

As a control, add two *other* heads of layer 0 to the three from 1.2 instead: there are 36 such pairs, and we can try them all. We also repeat everything on new random strings, because we chose the two heads by looking at the first ones.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

CIRCUIT = ("0.4", "0.7", "0.11", "1.4", "1.10")
known = ("0.7", "1.4", "1.10")
others = [f"0.{head}" for head in range(12) if head not in (4, 7, 11)]
control_states = t.stack([state(*known, *pair) for pair in itertools.combinations(others, 2)])
new_tokens = utils.repeated_tokens(model, n_sequences=8, half=25, seed=1232)

print(f"{'heads that are on':<44}{'our strings':>12}{'new strings':>13}")
rows = {
    "0.7, 1.4, 1.10": state(*known)[None],
    "0.7, 1.4, 1.10 and 0.4, 0.11": state(*CIRCUIT)[None],
    "0.7, 1.4, 1.10 and two others (mean of 36)": control_states,
    "all 24": everybody[None],
}
for label, states in rows.items():
    print(f"{label:<44}{score(states).mean():>12.2f}{score(states, new_tokens).mean():>13.2f}")
best_control = [score(control_states, x).max().item() for x in (tokens, new_tokens)]
print(f"{'  the best of these 36':<44}{best_control[0]:>12.2f}{best_control[1]:>13.2f}")

circuit = [utils.head_index(name) for name in CIRCUIT]
print("\nAverage attention to the token 0, 1, 2 and 3 places back:")
for name, row in zip(CIRCUIT, utils.attention_by_distance(model, tokens, circuit)):
    print(f"  {name:<5}" + "".join(f"{value:>7.2f}" for value in row))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">heads that are on                            our strings  new strings
0.7, 1.4, 1.10                                      4.34         4.72
0.7, 1.4, 1.10 and 0.4, 0.11                        9.75        10.29
0.7, 1.4, 1.10 and two others (mean of 36)          4.18         4.60
all 24                                             10.40        11.14
  the best of these 36                              5.08         5.68

Average attention to the token 0, 1, 2 and 3 places back:
  0.4     0.08   0.21   0.30   0.18
  0.7     0.00   0.99   0.01   0.00
  0.11    0.75   0.04   0.03   0.03
  1.4     0.00   0.00   0.00   0.00
  1.10    0.00   0.00   0.00   0.00</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Yes, they are almost enough. Five of the 24 heads reach 9.75 of 10.40 points, and 10.29 of 11.14 on strings that played no part in choosing them. Two other helpers change little on average (4.18 instead of 4.34), and even the best of the 36 control pairs only reaches 5.08.

The attention patterns give a first idea of what the newcomers do. 0.7 looks at the previous token almost all the time. 0.4 spreads its attention over the last few tokens, and 0.11 looks mostly at the current one. 1.4 and 1.10 don't look at any of these places.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- A head can do nothing alone and still be essential. 0.7 and 1.10 are worth nothing by themselves and 2.8 points together.
- An interaction is measured with four runs: both, one, the other, neither. It depends on which other heads are on.
- Two heads of the last layer can't interact on this scale, in any context. That follows from the architecture, and it gives us 66 pairs with a known true score.
- Five of the 24 heads bring back almost the complete score. Two of them are 0.4 and 0.11, which 1.2 left to a bonus exercise.

What do 0.4 and 0.11 do? Which heads do they work with? For that we need one number per pair, not one per pair and context.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ One Number per Pair
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Average over the company

How do you get from many contexts to one number? The same way as in [16.1]: let the players arrive one after the other in a random order.
The only change is that the two heads $a$ and $b$ arrive *together*, as one block. The context is whoever is there before them.

With $n$ players there are $n-1$ arrivals, the block and the $n-2$ others. The block is equally likely to be first, second, and so on up to last. So

- the *size* of the context, from 0 to $n-2$, is uniform: each has probability $\frac{1}{n-1}$;
- all contexts of the same size are equally likely, and there are $\binom{n-2}{|C|}$ of them.

$$I_{ab}=\sum_{C\,\not\ni\,a,b}\frac{1}{(n-1)\binom{n-2}{|C|}}\;\Delta_{ab}(C)$$

This average is the **Shapley interaction index** (SII; Grabisch & Roubens, 1999). We'll call it the *pair score*.

For now our players are the five heads you just found, and the other 19 stay off. That's a game with 32 states. In `circuit_scores`, row $r$ is the state in which head number $p$ of the list is on if bit $p$ of $r$ is 1. `utils.all_states(5)` gives you these states in the right order.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

circuit_states = utils.all_states(5)
circuit_on = t.zeros(32, utils.N_HEADS, dtype=t.bool)
circuit_on[:, circuit] = circuit_states
circuit_scores = score(circuit_on)
print(f"no head on: {circuit_scores[0]:.2f}    0.4 and 0.7 on: {circuit_scores[0b00011]:.2f}    all five on: {circuit_scores[-1]:.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the interaction score of every pair

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement `pair_scores` from this definition. It takes a complete table of $2^n$ scores and returns a symmetric matrix of shape `(n, n)` with zeros on the diagonal.

<details><summary>Hint</summary>

`second_difference` wants a function. How can you turn the table into one? A state's row number is the sum of `1 << p` over the players that are on.

Or work with row numbers directly: for a context with row number `r` that contains neither $a$ nor $b$, switching on $a$ gives row `r + (1 << a)`.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def pair_scores(scores: Float[Tensor, "states"]) -> Float[Tensor, "players players"]:
    """The Shapley interaction index of every pair, from a table of all 2**n scores."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n = int(math.log2(len(scores)))
    rows = t.arange(len(scores))
    sizes = utils.all_states(n).sum(1)
    result = t.zeros(n, n, dtype=t.float64)
    for a, b in itertools.combinations(range(n), 2):
        contexts = rows[((rows >> a) & 1 == 0) & ((rows >> b) & 1 == 0)]
        delta = scores[contexts + (1 << a) + (1 << b)] - scores[contexts + (1 << a)] - scores[contexts + (1 << b)] + scores[contexts]
        weights = t.tensor([1 / ((n - 1) * math.comb(n - 2, size)) for size in sizes[contexts].tolist()], dtype=t.float64)
        result[a, b] = result[b, a] = weights @ delta.double()
    return result
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_pair_scores(pair_scores)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** look at the line that the last cell printed. With only 0.4 and 0.7 on, the score is where it was with no head on at all. What pair score do you expect for 0.4 - 0.7: zero, small, or large?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def print_matrix(matrix: Float[Tensor, "players players"], names=CIRCUIT) -> None:
    """A matrix of pair scores with the names of the players."""
    print(" " * 6 + "".join(f"{name:>8}" for name in names))
    for name, row in zip(names, matrix):
        print(f"{name:<6}" + "".join(f"{value:>8.2f}" if other != name else f"{'·':>8}" for other, value in zip(names, row)))


circuit_pairs = pair_scores(circuit_scores)
print_matrix(circuit_pairs)
print("\nShapley values of the five heads:")
print(" " * 6 + "".join(f"{value:>8.2f}" for value in utils.shapley_values(circuit_scores)))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">           0.4     0.7    0.11     1.4    1.10
0.4          ·    1.32    0.05    0.59    0.80
0.7       1.32       ·    1.39    2.35    4.51
0.11      0.05    1.39       ·    0.48    0.92
1.4       0.59    2.35    0.48       ·   -0.00
1.10      0.80    4.51    0.92   -0.00       ·

Shapley values of the five heads:
          0.90    3.90    0.90    1.36    2.56</pre>

</details>

##### Question - what surprises you in this table?

<details><summary>Answer</summary>

The strongest pair is 0.7 - 1.10, as expected, and 1.4 - 1.10 is 0.00, as it has to be.

But 0.4 - 0.7 scores 1.32, more than a quarter of the strongest pair, although the two of them do *nothing* when only they are on. And 0.4 and 1.10 do nothing on their own either, and still get 0.80.

So a pair score is not "what these two do as a pair". Then what is it?

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Where does a pair's score come from?

In 16.1 you took a game apart into **dividends**: what a group adds beyond everything its smaller groups explain. The interaction literature calls the same numbers **Möbius coefficients**. `utils.dividends_from_scores` is your function from 16.1, for a table of scores.

Let's look at the dividends of the five heads.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def group_name(row: int, names=CIRCUIT) -> str:
    """The heads that are on in row number `row`."""
    return " + ".join(name for p, name in enumerate(names) if row >> p & 1) or "nobody"


dividends = utils.dividends_from_scores(circuit_scores)
sizes = circuit_states.sum(1)
print("the largest dividends:")
for row in dividends.abs().argsort(descending=True)[:8].tolist():
    print(f"  {dividends[row]:>+6.2f}   {group_name(row)}")
print("\nsum of all dividends of groups with")
for size in range(1, 6):
    print(f"  {size} head{'s' if size > 1 else ' '}: {dividends[sizes == size].sum():>+6.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">the largest dividends:
   +2.84   0.7 + 1.10
   +1.87   0.7 + 0.11 + 1.10
   +1.53   0.4 + 0.7 + 1.10
   +1.36   0.7 + 1.4
   +1.03   0.4 + 0.7 + 1.4
   +0.83   0.7 + 0.11 + 1.4
   +0.20   0.4 + 0.7 + 0.11 + 1.4
   +0.13   nobody

sum of all dividends of groups with
  1 head :  -0.03
  2 heads:  +4.24
  3 heads:  +5.28
  4 heads:  +0.13
  5 heads:  -0.00</pre>

</details>

Read this list like a wiring diagram:

- No head earns anything alone. The five single dividends sum to -0.03.
- Only two pairs earn something: 0.7 with each of the induction heads.
- The rest is earned by groups of three, and all the big ones have the same form: **0.7, one induction head, and one of the two newcomers**. 0.4 and 0.11 help only if the other two parts are there already. They make a working circuit work better.

Now you can answer the question. How much of a group's dividend ends up in the score of one of its pairs?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - from dividends to pair scores

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

First work it out on paper. Take a game with a single dividend of 1, earned by a group of $k$ players that contains $a$ and $b$.

- For which contexts $C$ is $\Delta_{ab}(C)=1$, and what is it for all others?
- The block $\{a,b\}$ and the other members of the group arrive in a random order. How likely is it that the block comes last?

Then use the fact that pair scores add up over dividends, and implement `pair_scores_from_dividends`. The input is the table of dividends that you just printed, and the output is the same matrix as before.

<details><summary>Hint</summary>

The group has $k$ members, but the block counts as one arrival. How many arrivals are there, and in how many of them can the block be the last?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def pair_scores_from_dividends(dividends: Float[Tensor, "states"]) -> Float[Tensor, "players players"]:
    """The Shapley interaction index of every pair, from the dividends of all groups."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n = int(math.log2(len(dividends)))
    result = t.zeros(n, n, dtype=t.float64)
    for members, dividend in zip(utils.all_states(n), dividends.tolist()):
        group = members.nonzero().flatten().tolist()
        for a, b in itertools.permutations(group, 2):
            result[a, b] += dividend / (len(group) - 1)
    return result
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_pair_scores_from_dividends(pair_scores_from_dividends)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Answer - the derivation</summary>

$\Delta_{ab}(C)=1$ if $C$ contains all $k-2$ other members of the group: then the block completes it. In every other context the block changes nothing.
The block and the $k-2$ others are $k-1$ arrivals, and each of them is equally likely to be the last. So the block completes the group with probability $\frac{1}{k-1}$, and

$$I_{ab}=\sum_{T\,\ni\,a,b}\frac{d(T)}{|T|-1}.$$

A pair's own dividend counts in full. A group of three gives *each* of its three pairs one half.

</details>

Now split every pair score into the part that comes from the pair itself and the parts that come from larger groups.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print("Largest difference between the two ways to compute the scores:", f"{(pair_scores_from_dividends(dividends) - circuit_pairs).abs().max():.0e}")

parts = {
    "the pair itself": pair_scores_from_dividends(t.where(sizes == 2, dividends, 0)),
    "groups of three": pair_scores_from_dividends(t.where(sizes == 3, dividends, 0)),
    "larger groups": pair_scores_from_dividends(t.where(sizes > 3, dividends, 0)),
}
ranked = sorted(itertools.combinations(range(5), 2), key=lambda pair: -circuit_pairs[pair].item())
utils.plot_pair_sources(
    [f"{CIRCUIT[a]} - {CIRCUIT[b]}" for a, b in ranked],
    {label: [part[pair].item() for pair in ranked] for label, part in parts.items()},
)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/pair_sources.png" width="850">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - you read in a paper: "Heads 0.4 and 0.7 have an interaction score of 1.3, so they work together as a pair." What would you answer?

<details><summary>Answer</summary>

That the score is right and the sentence isn't. As a pair they do nothing: the blue part of their bar is missing. They get their score as members of trios, together with an induction head. Switch off both induction heads, and the interaction of 0.4 and 0.7 is gone.

Only two of the ten pairs do something by themselves. Every other pair score in the figure is a share of what three heads do together.

A high score means "there is some group in which both of these matter". To find out which group, you have to look at the contexts or at the dividends.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Can pairs explain the circuit?

A list of credits is also a *prediction*. Take the score with no head on, add the credits of the heads that are on, and you have a guess for the score of any state. That gives us a fair way to compare explanations: how well do they predict all 32 states?

With single credits only, the best-known choice is the Shapley values. If we allow credits for pairs as well, we need a rule for what to do with the groups of three, because there is no place for them in the table. Two rules are used most:

**Shapley-Taylor** (Dhamdhere, Agarwal & Sundararajan, 2020). Singles and pairs keep their own dividends. The dividend of every larger group is split equally among *its pairs*.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - Shapley-Taylor credits

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `shapley_taylor`. It returns one vector: the $n$ credits of the single heads, followed by the credits of all pairs in the order of `itertools.combinations(range(n), 2)`.

Before you start: a group of three gives each of its pairs one half in the SII. How much does it give them here, and why can't it be one half if the credits are supposed to add up to the total?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def shapley_taylor(dividends: Float[Tensor, "states"]) -> Float[Tensor, "credits"]:
    """Shapley-Taylor credits: n singles, then all pairs. Together they sum to the total change of the score."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n = int(math.log2(len(dividends)))
    singles = [dividends[1 << player].item() for player in range(n)]
    pairs = dict.fromkeys(itertools.combinations(range(n), 2), 0.0)
    for members, dividend in zip(utils.all_states(n), dividends.tolist()):
        group = members.nonzero().flatten().tolist()
        for pair in itertools.combinations(group, 2):
            pairs[pair] += dividend / math.comb(len(group), 2)
    return t.tensor([*singles, *pairs.values()], dtype=t.float64)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_shapley_taylor(shapley_taylor)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Answer - why not one half?</summary>

A group of three has three pairs. If each of them gets one half, the group has paid out 1.5 times what it earned. That's fine for the SII, which only asks "how much do these two interact on average". It isn't an accounting rule. Shapley-Taylor is one, so each pair gets a third.

</details>

**Faith-Shap** (Tsai, Yeh & Ravikumar, 2023) turns the question around. Don't fix a rule for the groups of three. Look for the single and pair credits that *predict the scores best*.

You know this idea from KernelSHAP in [16.2]: give every state a row with a 1 for each head that is on, and fit the scores with the Shapley kernel as row weights. For single credits the result is exactly the Shapley values. Faith-Shap is the same fit with more columns: one for every pair.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - Faith-Shap credits

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `design_matrix`, which returns one row per state and one column per credit (singles first, then pairs, in the same order as above), and `faith_shap`, which fits the credits.

`utils.fit_credits(columns, targets, row_weights, total)` is the fit from 16.2: it finds the credits for which `columns @ credits` comes closest to `targets`, among those that sum to `total`. `utils.shapley_kernel(states)` gives you the row weights.

<details><summary>Hint</summary>

When does a pair's credit count in the prediction for a state? And what does the prediction for the empty state have to be, if the credits only describe *changes*?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def design_matrix(states: Bool[Tensor, "states players"]) -> Float[Tensor, "states credits"]:
    """1 where a credit counts for a state, else 0: first the single players, then all pairs."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    first, second = t.triu_indices(states.shape[1], states.shape[1], 1)
    return t.cat([states, states[:, first] & states[:, second]], dim=1).double()
    # END SOLUTION


def faith_shap(scores: Float[Tensor, "states"]) -> Float[Tensor, "credits"]:
    """Faith-Shap credits: the singles and pairs that predict the scores best (Shapley kernel weights, exact total)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    states = utils.all_states(int(math.log2(len(scores))))
    changes = scores - scores[0]
    return utils.fit_credits(design_matrix(states), changes, utils.shapley_kernel(states), changes[-1])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_faith_shap(faith_shap)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now let the explanations predict all 32 states of the circuit. We also try something that looks natural and isn't: Shapley values plus SII pair scores, simply added up.

The error is the typical distance between the predicted and the real score (root mean square over the 30 states between "nobody" and "all five"). As a yardstick, the last line guesses the same number for each of these states: their average.

**Make a prediction first:** order the four explanations from best to worst. Which of them do you expect to be worse than the constant guess, if any?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

X = design_matrix(circuit_states)
empty_pairs = t.zeros(10, dtype=t.float64)
first, second = t.triu_indices(5, 5, 1)
explanations = {
    "Shapley values only": t.cat([utils.shapley_values(circuit_scores), empty_pairs]),
    "Shapley values + SII": t.cat([utils.shapley_values(circuit_scores), circuit_pairs[first, second]]),
    "Shapley-Taylor": shapley_taylor(dividends),
    "Faith-Shap": faith_shap(circuit_scores),
}
predictions = {label: circuit_scores[0] + X @ credits for label, credits in explanations.items()}
between = slice(1, 31)
real = circuit_scores[between]
print(f"{'explanation':<24}{'typical error':>14}{'all five on':>14}")
for label, predicted in predictions.items():
    print(f"{label:<24}{(predicted[between] - real).square().mean().sqrt():>14.2f}{predicted[-1]:>14.2f}")
print(f"{'one constant':<24}{(real.mean() - real).square().mean().sqrt():>14.2f}{'':>14}")
print(f"{'(real score)':<24}{'':>14}{circuit_scores[-1]:>14.2f}")

utils.plot_predictions(circuit_scores, {label: predictions[label] for label in ("Shapley values only", "Shapley-Taylor", "Faith-Shap")})


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/predictions.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">explanation              typical error   all five on
Shapley values only               3.55          9.75
Shapley values + SII              6.99         22.17
Shapley-Taylor                    0.90          9.75
Faith-Shap                        0.49          9.75
one constant                      2.27              
(real score)                                    9.75</pre>

</details>

##### Question - what do these numbers say about a list of Shapley values?

<details><summary>Answer</summary>

A list of Shapley values is a bad description of this circuit. Its typical error is 3.55 points, and someone who says the same number every time does better (2.27). Look at the left column of points in the first panel. With 0.4, 0.7 and 0.11 on and no induction head, the real score is close to 0, and the list predicts 5.8. It pays 0.7 its full credit even if nobody is there to use it.

Adding the SII scores makes it worse (6.99). For all five heads it predicts 22.17 instead of 9.75. The Shapley values already contain a share of every interaction, and now it is counted again.

With proper pair credits the error drops to 0.90 (Shapley-Taylor) and 0.49 (Faith-Shap). Faith-Shap wins, but it was *made* to win: its credits are fitted to these scores, although with other weights than our error uses. What's left is the price for describing trios with pairs.

None of this makes the Shapley values wrong. They answer another question: how to share out the total fairly.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - change the players

Replace a head of the circuit, or add a sixth one, and look at the table again. Before you run it, predict which entries change and which stay at 0.00.

- Take 0.7 out and put 0.8 in. What is left of the circuit?
- Add 1.3 as a sixth head. Which entries of its row can be different from zero?
- Is there a head in layer 0 with *negative* pair scores? (Look at the right end of the knock-out figure.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_heads = ("0.4", "0.7", "0.11", "1.4", "1.10", "0.8")

my_states = utils.all_states(len(my_heads))
my_on = t.zeros(len(my_states), utils.N_HEADS, dtype=t.bool)
my_on[:, [utils.head_index(name) for name in my_heads]] = my_states
print_matrix(pair_scores(score(my_on)), names=my_heads)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">           0.4     0.7    0.11     1.4    1.10     0.8
0.4          ·    1.42    0.11    0.58    0.89    0.09
0.7       1.42       ·    1.40    2.18    4.29   -0.40
0.11      0.11    1.40       ·    0.47    0.93    0.00
1.4       0.58    2.18    0.47       ·    0.00   -0.18
1.10      0.89    4.29    0.93    0.00       ·   -0.27
0.8       0.09   -0.40    0.00   -0.18   -0.27       ·</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- The Shapley interaction index averages a pair's second difference over the contexts it meets when the two arrive together in a random order.
- A group of $k$ players gives each of its pairs $1/(k-1)$ of its dividend. So a pair can score high without doing anything as a pair.
- Here the groups have a clear form: 0.7 with an induction head, made stronger by 0.4 and by 0.11.
- Pair scores from the SII don't add up to the total and can't be used to predict. Shapley-Taylor and Faith-Shap can: they differ in where they put what groups of three earn.

All of this used a complete table with 32 rows. For the whole model it would have 16.8 million.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ All 24 Heads
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One run, 276 updates

You found the five heads by switching off one at a time. That could miss a head that only matters when others are gone. To be sure, we want the pair scores of the *complete* game: 24 players, 276 pairs, and $2^{24}=16{,}777{,}216$ states. We can't run them all, so we have to sample.

You could sample contexts for one pair, use four runs for each, and then go on to the next pair. SHAP-IQ (Fumagalli et al., 2023) had a better idea: **let every run count for every pair.**

Take one state $S$ and any pair $a,b$. In the definition of $I_{ab}$, the score $v(S)$ shows up exactly once: as one of the four corners of the context $C=S\setminus\{a,b\}$.

- If both or neither of the two are on in $S$, the corner has a plus sign. If exactly one is on, it has a minus sign.
- The context has the weight from Part 2, $\frac{1}{(n-1)\binom{n-2}{|C|}}$.

So we can sort the sum by states instead of contexts, with one weight $w_{ab}(S)$ for every state and pair:

$$I_{ab}=\sum_{S} w_{ab}(S)\;v(S).$$
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - what one run tells every pair

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `query_weights`. For each state (row) it returns the weights $w_{ab}(S)$ of all pairs (columns, in the order of `t.triu_indices(n, n, 1)`). No model is needed here.

<details><summary>Hint</summary>

The weight depends on two numbers only: how many players are on in $S$, and how many of the two are among them. What is $|C|$ in terms of these?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def query_weights(states: Bool[Tensor, "states players"]) -> Float[Tensor, "states pairs"]:
    """How much the score of each state counts for the interaction index of every pair."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n = states.shape[1]
    first, second = t.triu_indices(n, n, 1)
    table = t.zeros(n + 1, 3, dtype=t.float64)  # number of players on, how many of the pair are among them
    for size in range(n + 1):
        for inside in range(3):
            if 0 <= size - inside <= n - 2:
                table[size, inside] = (-1) ** inside / ((n - 1) * math.comb(n - 2, size - inside))
    return table[states.sum(1)[:, None], states[:, first].long() + states[:, second].long()]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_query_weights(query_weights)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
On the five-head circuit, where we have all 32 states, this gives the same pair scores as before:
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from_queries = circuit_scores @ query_weights(circuit_states)
print(f"largest difference: {(from_queries - circuit_pairs[first, second]).abs().max():.0e}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now replace the sum over all states by a sample. If a state $S$ is drawn with probability $p(S)$, then $\frac{w_{ab}(S)\,v(S)}{p(S)}$ is an honest guess for the whole sum: on average it's exactly right. Take the mean over many draws.

Two details make the guesses better:

- The states with 0, 1, $n-1$ or $n$ heads on have large weights, and there are only $2n+2=50$ of them. We run all of these and sample the rest.
- We subtract the score of the empty state from every score. A constant can't change an interaction, but it would add noise.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - SHAP-IQ

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement `shapiq`, which estimates all pair scores with exactly `n_runs` runs, the $2n+2$ edge states included. You get two helpers:

- `utils.edge_states(n)` returns the edge states. The empty state is row 0.
- `utils.sample_states(n, n_samples, seed)` returns random states with 2 to $n-2$ players on, together with the probability of each.

<details><summary>Hint</summary>

The estimate is a sum of two parts. In which of them do you need the probabilities, and in which of them do you take a mean?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def shapiq(score: Callable, n: int, n_runs: int, seed: int) -> Float[Tensor, "pairs"]:
    """SHAP-IQ estimates of all pair scores: exact on the edge states, importance sampling for the rest."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    edges = utils.edge_states(n)
    sampled, probability = utils.sample_states(n, n_runs - len(edges), seed)
    edge_scores = score(edges)
    empty = edge_scores[0]
    from_edges = (edge_scores - empty) @ query_weights(edges)
    from_sample = ((score(sampled) - empty) / probability) @ query_weights(sampled) / len(sampled)
    return from_edges + from_sample
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_shapiq(shapiq)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Run it on the complete model, with 3,010 of the 16.8 million states.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

n = utils.N_HEADS
first, second = t.triu_indices(n, n, 1)
names = utils.pair_names()

estimate = shapiq(score, n, n_runs=3010, seed=0)
print("the ten largest pair scores according to SHAP-IQ:")
for pair in estimate.abs().argsort(descending=True)[:10].tolist():
    print(f"  {names[pair]:<12}{estimate[pair]:>+7.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">the ten largest pair scores according to SHAP-IQ:
  0.7 - 1.10    +4.37
  0.7 - 1.4     +2.62
  1.6 - 1.11    +1.94
  0.3 - 1.6     -1.83
  0.4 - 0.7     +1.78
  0.3 - 1.0     +1.73
  0.3 - 0.5     +1.63
  0.2 - 1.8     +1.53
  0.1 - 1.2     +1.50
  0.7 - 0.11    +1.47</pre>

</details>

##### Question - would you publish this list? How could you check it without a single further run?

<details><summary>Answer</summary>

The two pairs at the top look right, and 0.4 - 0.7 and 0.7 - 0.11 are familiar too. But the third place goes to 1.6 - 1.11, and six of the ten pairs contain none of our five heads. In the knock-out figure 1.6 and 1.11 did almost nothing. With a new model you wouldn't know which entries to believe.

You can ask a question whose answer you know. In Part 1 you showed that two heads of layer 1 can't interact, so 66 of these 276 numbers should be zero. Whatever the estimate says about them is noise.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The lie detector

**Make a prediction first:** what is the largest score that SHAP-IQ gives to a pair that can't interact?

While we're at it: for this model we can do even better.

You showed that the heads of layer 1 simply add up, whatever is on in layer 0. So one run for each of the $2^{12}=4{,}096$ states of *layer 0*, with the twelve contributions of layer 1 written down separately, tells you the score of all 16.8 million states. `utils.layer_table` does that. We first check it against real runs of the model, and then compute the exact pair scores from it.

Almost no other model gives you such a table. We use it as an answer sheet.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

base, adds = utils.layer_table(model, tokens, mean_z)
some_states = t.rand(64, n, generator=t.Generator().manual_seed(5)) < 0.7


def table_score(on: Bool[Tensor, "states heads"]) -> Float[Tensor, "states"]:
    """The same as `score`, but looked up in the table."""
    return utils.look_up(on, base, adds)


print(f"largest difference between the table and the model on 64 random states: {(table_score(some_states) - score(some_states)).abs().max():.0e}")

exact = utils.exact_pair_scores(base, adds)[first, second]
impossible = first >= 12  # both heads are in layer 1
print(f"\npairs that can't interact: {impossible.sum()}")
print(f"  largest exact score:      {exact[impossible].abs().max():.2f}")
print(f"  largest SHAP-IQ estimate: {estimate[impossible].abs().max():.2f}")
print("\nthe ten largest exact pair scores:   exact   SHAP-IQ")
for pair in exact.abs().argsort(descending=True)[:10].tolist():
    print(f"  {names[pair]:<32}{exact[pair]:>+8.2f}{estimate[pair]:>+10.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">largest difference between the table and the model on 64 random states: 2e-06

pairs that can't interact: 66
  largest exact score:      0.00
  largest SHAP-IQ estimate: 1.94

the ten largest exact pair scores:   exact   SHAP-IQ
  0.7 - 1.10                         +4.32     +4.37
  0.7 - 1.4                          +2.35     +2.62
  0.4 - 0.7                          +1.48     +1.78
  0.7 - 0.11                         +1.43     +1.47
  0.11 - 1.10                        +0.93     +0.88
  0.4 - 1.10                         +0.91     +1.04
  0.4 - 1.4                          +0.61     +0.30
  0.11 - 1.4                         +0.48     -0.11
  0.7 - 0.8                          -0.37     -0.09
  0.3 - 0.7                          -0.35     -0.55</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

The third place of the SHAP-IQ list, 1.6 - 1.11 with 1.94, is a pair that can't interact. Its true score is exactly 0. So this experiment produces scores of almost 2 out of nothing, and only two of the ten entries, 0.7 with 1.10 and with 1.4, are above that. 0.4 - 0.7 is in the list for a good reason, but from the list alone you couldn't know.

For this check you need no answer sheet, only one group of pairs that you *know* can't interact.

The exact scores also answer the question from the start of this part. The eight largest pairs are all made of our five heads, and the next one is smaller (and negative: 0.8 gets in the way of 0.7). Switching off single heads didn't miss anything large.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A better experiment for the same price

Why is the estimate so noisy? Look at one term: a score, which can be 10 points, times a weight with a plus or a minus sign. In the full sum the big positive and negative terms cancel. In a sample they come from *different* random states, so they cancel badly.

In Part 1 you never had this problem. The four corners of a second difference share the same context, so everything the other heads do cancels exactly. For 1.4 and 1.10 you got 0.00 both times.

Can we have both, many contexts *and* clean cancellation? Take one random state $R$. Run it, then run it with one head flipped (24 states), then with two heads flipped (276 states). For every pair, four of these 301 runs are the four corners of a second difference, in the context of the other heads of $R$.

If $R$ is drawn in the right way, this context has the distribution from Part 2, and the estimate is right on average. Draw a number $u$ between 0 and 1, and switch each head on with probability $u$. Think of $u$ as the moment when the pair arrives, and of the heads that are on as those that came earlier.

We'll call this recipe **four corners**; the name is ours. Its closest relative in the literature is *permutation sampling*, which takes one random arrival order at a time and uses only pairs that arrive next to each other.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Why should four corners be quieter? SHAP-IQ averages large scores first and subtracts afterwards. This recipe subtracts first, and then averages small numbers.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - four corners

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

- `all_pairs_in_context(score, start)` returns the second difference of every pair in one context, with $1+n+\binom n2$ runs: the state `start`, all its single flips and all its double flips.
- `four_corners(score, n, n_contexts, seed)` averages this over random starting states, drawn as described above.

Be careful with the signs. If neither $a$ nor $b$ is on in `start`, then `start` is the "neither" corner. Which corner is it if only $a$ is on?

<details><summary>Hint - the flips</summary>

`t.eye(n, dtype=t.bool)` has one `True` per row, and `start ^ flips` flips the marked heads of `start` (`^` means "exactly one of the two").

</details>

<details><summary>Hint - the signs</summary>

Two of the corners have a plus sign, "both" and "neither", and they are always two flips apart. So there are only two cases. In which case does `start` itself have a plus sign?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def all_pairs_in_context(score: Callable, start: Bool[Tensor, "players"]) -> Float[Tensor, "pairs"]:
    """The second difference of every pair, while the other players are as in `start`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n = len(start)
    first, second = t.triu_indices(n, n, 1)
    flip_one = t.eye(n, dtype=t.bool)
    flip_two = flip_one[first] | flip_one[second]
    scores = score(t.cat([start[None], start ^ flip_one, start ^ flip_two]))
    here, one, two = scores[0], scores[1 : n + 1], scores[n + 1 :]
    sign = 1 - 2 * (start[first] ^ start[second]).double()  # minus if exactly one of the two is on
    return sign * (here - one[first] - one[second] + two)
    # END SOLUTION


def four_corners(score: Callable, n: int, n_contexts: int, seed: int) -> Float[Tensor, "pairs"]:
    """The average of `all_pairs_in_context` over random starting states."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    generator = t.Generator().manual_seed(seed)
    total = 0
    for _ in range(n_contexts):
        moment = t.rand(1, generator=generator)
        total = total + all_pairs_in_context(score, t.rand(n, generator=generator) < moment)
    return total / n_contexts
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_all_pairs_in_context(all_pairs_in_context)
    tests.test_four_corners(four_corners)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Put three estimates next to the exact scores: SHAP-IQ with 3,010 runs, the ordinary knock-out experiment (one context, everybody on, 301 runs) and four corners with ten contexts, which is 3,010 runs again.

**Make a prediction first:** where will the red crosses, the pairs that can't interact, lie in each of the three panels? And will the knock-outs give scores that are too large, too small or about right?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

knock_out_pairs = all_pairs_in_context(table_score, everybody)
estimates = {
    "SHAP-IQ, 3,010 runs": estimate,
    "knock-outs, 301 runs": knock_out_pairs,
    "four corners, 3,010 runs": four_corners(table_score, n, n_contexts=10, seed=0),
}
utils.plot_lie_detector(exact, estimates, impossible)

print(f"{'':<26}{'average error':>14}{'largest impossible':>20}   top five found")
true_top = set(exact.abs().argsort(descending=True)[:5].tolist())
for label, values in estimates.items():
    found = len(true_top & set(values.abs().argsort(descending=True)[:5].tolist()))
    print(f"{label:<26}{(values - exact).abs().mean():>14.3f}{values[impossible].abs().max():>20.2f}   {found} of 5")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/lie_detector.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                           average error  largest impossible   top five found
SHAP-IQ, 3,010 runs                0.442                1.94   3 of 5
knock-outs, 301 runs               0.062                0.00   4 of 5
four corners, 3,010 runs           0.014                0.00   5 of 5</pre>

</details>

##### Question - which of the three would you use, and for what?

<details><summary>Answer</summary>

**SHAP-IQ** gives the impossible pairs anything between about -1.2 and 1.9. Most of the other pairs lie in the same cloud, so you've learned next to nothing about them.

**Knock-outs** put every impossible pair exactly at 0, and the order of the large pairs is right. (The one "miss" in the top five is a tie: 0.4 - 1.10 and 0.11 - 1.10 have practically the same score.)
But the sizes are wrong: 5.99 instead of 4.32 for the strongest pair. There is only one context, the one with everybody on, where these heads help each other more than on average. More runs won't help, because there is nothing left to sample.

**Four corners** has the zeros *and* nearly the right sizes. Still, look closely: all its large pairs lie above the line. All 276 pairs share the same ten starting states, so their errors go in the same direction. More contexts help here.

The zeros of the last two methods are no proof of quality. *Every* method that subtracts four runs in one context gives exactly 0 to these 66 pairs. So "largest impossible: 0.00" says nothing about the sizes: the knock-outs pass this check too, with 5.99 instead of 4.32.

So: knock-outs to find out *which* pairs matter, four corners if you need to know *how much*.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - compare the methods at equal cost

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

One seed and one budget prove little. Write the comparison that decides it.

`compare_at_equal_cost` gets a list of numbers of contexts. For each of them, give *both* methods the runs that four corners needs, and measure the error: the absolute difference from the exact score, averaged over all pairs and all seeds.

Add a control. What is the error of someone who runs nothing at all and answers "0" for every pair? A method that can't beat this isn't worth its runs.

Return a dictionary: `"SHAP-IQ"` and `"four corners"` hold lists with one error per budget, and `"zero"` holds one number.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def compare_at_equal_cost(
    score: Callable,
    n: int,
    exact: Float[Tensor, "pairs"],
    n_contexts_list: list[int],
    seeds: list[int],
    shapiq: Callable,
    four_corners: Callable,
) -> dict[str, list[float] | float]:
    """The average absolute error of both methods with the same number of runs, and of answering 0 for every pair."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    cost = 1 + n + math.comb(n, 2)

    def error(estimates: list[Tensor]) -> float:
        return (t.stack(estimates) - exact).abs().mean().item()

    return {
        "SHAP-IQ": [error([shapiq(score, n, contexts * cost, seed) for seed in seeds]) for contexts in n_contexts_list],
        "four corners": [error([four_corners(score, n, contexts, seed) for seed in seeds]) for contexts in n_contexts_list],
        "zero": exact.abs().mean().item(),
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_compare_at_equal_cost(compare_at_equal_cost)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We look the scores up in the table here, so the comparison takes seconds. The horizontal axis still counts every state as one run, because that's what it would cost you with any other model.

**Make a prediction first:** SHAP-IQ gets better with more runs. Within 30,100 runs, will it beat the control that always says "0"?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

n_contexts_list, seeds = [1, 3, 10, 30, 100], list(range(5))
errors = compare_at_equal_cost(table_score, n, exact, n_contexts_list, seeds, shapiq, four_corners)
runs = [301 * contexts for contexts in n_contexts_list]

print(f"{'runs':>8}{'SHAP-IQ':>12}{'four corners':>15}")
for row in zip(runs, errors["SHAP-IQ"], errors["four corners"]):
    print(f"{row[0]:>8,}{row[1]:>12.3f}{row[2]:>15.3f}")
print(f"always 0: {errors['zero']:.3f}      knock-outs (301 runs): {(knock_out_pairs - exact).abs().mean():.3f}")

utils.plot_errors(
    {"SHAP-IQ": runs, "four corners": runs, "knock-outs": [301]},
    {"SHAP-IQ": errors["SHAP-IQ"], "four corners": errors["four corners"], "knock-outs": [(knock_out_pairs - exact).abs().mean().item()]},
    errors["zero"],
)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/equal_cost.png" width="800">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">    runs     SHAP-IQ   four corners
     301       1.406          0.045
     903       0.843          0.024
   3,010       0.437          0.012
   9,030       0.252          0.007
  30,100       0.141          0.004
always 0: 0.069      knock-outs (301 runs): 0.062</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Four corners has about 30 to 40 times less error than your SHAP-IQ at every budget. With 301 runs it is already better than SHAP-IQ with 30,100.

The control hurts. Even after 30,100 runs, SHAP-IQ has twice the error of someone who says "0" every time. That sounds worse than it is: most of the 276 scores *are* almost 0, so "0" is a strong guess on average, and SHAP-IQ does find the strongest pair, which "0" never will.
The knock-outs, too, barely beat the control (0.062 and 0.069), although they find the right pairs. One average error doesn't tell you everything about a method.

Both lines fall at about the same rate: ten times more runs, about three times less error. That's the usual $1/\sqrt{\text{runs}}$ of sampling. The methods differ in how much noise they start with.

Is this a fair rival? You built the plain version of SHAP-IQ. We also ran the estimators of the `shapiq` library on this game, with 3,010 runs and five seeds. Its SHAP-IQ, which draws the states more cleverly, has an error of 0.34.
Permutation sampling reaches 0.031 and KernelSHAP-IQ, a weighted fit, 0.048. So against the best of these estimators four corners (0.012) still wins here, but by a factor of 2.6, not of 30 to 40.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is it really about repetition?

Two last checks of the main result. If these interactions belong to the induction circuit, they should disappear when there is nothing to copy. So we shuffle the first half of every string and leave the second half, which we score, exactly as it was. And they should come back on random strings that we haven't used for the map yet.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print(f"{'':<14}{'our strings':>13}{'new strings':>13}{'first half shuffled':>21}")
maps = [exact]
for other_tokens in (new_tokens, utils.shuffle_first_half(tokens, seed=5)):
    maps.append(utils.exact_pair_scores(*utils.layer_table(model, other_tokens, mean_z))[first, second])
for pair in exact.abs().argsort(descending=True)[:8].tolist():
    print(f"{names[pair]:<14}{maps[0][pair]:>+13.2f}{maps[1][pair]:>+13.2f}{maps[2][pair]:>+21.2f}")
print(f"{'largest of 276':<14}{maps[0].abs().max():>13.2f}{maps[1].abs().max():>13.2f}{maps[2].abs().max():>21.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                our strings  new strings  first half shuffled
0.7 - 1.10            +4.32        +4.63                +0.20
0.7 - 1.4             +2.35        +2.46                +0.14
0.4 - 0.7             +1.48        +1.54                -0.04
0.7 - 0.11            +1.43        +1.36                +0.06
0.11 - 1.10           +0.93        +0.92                +0.05
0.4 - 1.10            +0.91        +0.98                -0.02
0.4 - 1.4             +0.61        +0.62                -0.02
0.11 - 1.4            +0.48        +0.44                +0.02
largest of 276         4.32         4.63                 0.20</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

With nothing to copy, the map is almost empty: the largest of all 276 scores is 0.20 instead of 4.32. We changed only the tokens *before* the part that we score. On new strings all eight scores come back, and none of them differs by more than about 0.3.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣, and of the lesson

- SHAP-IQ uses every run for every pair, and its estimate is right on average. With a few thousand runs it's mostly noise here, and pairs that can't interact expose that.
- Four runs in the *same* context cancel everything the other heads do. Averaged over random contexts they give the same index, with 30 to 40 times less error than the SHAP-IQ you built. In a separate run against the `shapiq` library, its best estimator (permutation sampling) came much closer: 0.031 against 0.012, a factor of 2.6.
- Knock-outs from the complete model find the right pairs with 301 runs, but the size they report belongs to one context.
- Before you trust a noisy map, look for entries whose true value you know. They can expose noise, but not a wrong size.

What did you claim today, and which experiment carries each claim?

| Claim | Experiment | What could have gone against it |
|---|---|---|
| 0.7 and 1.10 do nothing alone and something together | four states of the model | the score of either head alone |
| Heads of layer 1 don't interact on this scale | a derivation, and measurements in two contexts | any second difference that isn't 0 |
| Five heads carry almost the whole score | the five heads alone, also on new strings | 36 other pairs of helpers |
| 0.4 and 0.11 help only in trios with 0.7 and an induction head | the dividends of all 32 states | a dividend for 0.4 + 0.7 |
| Single credits can't describe this circuit | predicting all states | the constant guess |
| Four corners needs fewer runs than SHAP-IQ *for this game* | equal budgets, five seeds, exact answer sheet | the control "always 0" |
| The interactions belong to copying | first half shuffled | pair scores that survive the shuffle |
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
You've measured what heads do together, taken pair scores apart, and compared two ways to sample them. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns.

**Difficulty** says how far a question takes you from what you ran. **Easy** is something you built, on a case it was designed for. **Medium** is one step beyond what you ran. **Hard** is a setting you never saw, or a number instead of a direction.

**Scoring.** The right interval or word earns full points and anything else earns nothing. The ranking earns one point per pair in the right order. There are 17 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** The dividends of the five-head circuit were: 0.7 + 1.10: 2.84,  0.7 + 0.11 + 1.10: 1.87,  0.4 + 0.7 + 1.10: 1.53,  0.7 + 1.4: 1.36,  0.4 + 0.7 + 1.4: 1.03,  0.7 + 0.11 + 1.4: 0.83. All others were 0.20 or smaller in size. The pair scores of 0.4 - 1.10 and 0.4 - 0.7 were 0.80 and 1.32 in the circuit.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A perfect backup &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** 1.4 and 1.10 add up: their pair score is 0.00.

**This question changes** the circuit. Three heads only, and now 1.4 is a perfect backup for 1.10: 0.7 with either of them scores 3 points, and 0.7 with both of them *still* scores 3 points. Every other state scores 0.

```diff
- pair_scores(circuit_scores)
+ backup = t.tensor([0, 0, 0, 3, 0, 3, 0, 3.0])   # players: 0.7, 1.4, 1.10
+ pair_scores(backup)
```

**What is the pair score of 1.4 - 1.10?**

| a | b | c | d | e |
|---|---|---|---|---|
| below -2.5 | -2.5 to -1 | -1 to -0.25 | -0.25 to 0.25 | 0.25 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Another scale &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 2 points

**From the lesson.** You showed that 1.4 and 1.10 have an interaction of exactly zero in every context.

**This question changes** only how the output is read: the score is now the *probability* of the correct token. The model, the heads and the strings stay the same.

```diff
- circuit_scores = score(circuit_on)
+ circuit_scores = score(circuit_on, read=utils.correct_token_probability)
  pair_scores(circuit_scores)
```

**Is the pair score of 1.4 - 1.10 positive, negative or zero?** Answer with one word.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. One head stays on &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** With all five heads as players, the pair 0.4 - 1.10 scored 0.80.

**This question changes** the players. 0.7 is always on and isn't a player any more. The other four heads are.

```diff
- pair_scores(circuit_scores)
+ always_on = circuit_scores[circuit_states[:, 1]]   # keep the 16 states in which 0.7 is on
+ pair_scores(always_on)                             # players: 0.4, 0.11, 1.4, 1.10
```

**What is the pair score of 0.4 - 1.10 now?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0 | 0 to 0.3 | 0.3 to 0.7 | 0.7 to 1.2 | 1.2 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. A loud loner &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 6 points

**From the lesson.** With 3,010 runs, SHAP-IQ and four corners had very different errors.

**This question changes** the game. Head 1.0 gets 20 extra points whenever it is on, no matter who else is on. The exact pair scores don't change.

```diff
+ louder = lambda on: table_score(on) + 20 * on[:, utils.head_index("1.0")]
- compare_at_equal_cost(table_score, n, exact, [10], seeds, shapiq, four_corners)
+ compare_at_equal_cost(louder, n, exact, [10], seeds, shapiq, four_corners)
```

**Rank the four average errors from smallest to largest:** A is SHAP-IQ on the original game, B is SHAP-IQ on the louder game, C is four corners on the original game, D is four corners on the louder game. Write the letters separated by `<`, or by `=` if two errors differ by at most 0.01.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. How often do they work together? &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The pair score of 0.4 - 0.7 is an average over random contexts: a moment $u$ between 0 and 1 is drawn, and every other head is on with probability $u$.

**This question changes** what we ask. We don't average. We draw 6,000 such contexts of the complete model and look at each second difference by itself.

```diff
- four_corners(table_score, n, n_contexts=6000, seed=0)
+ differences = [second_difference(table_score, context, a, b) for context in contexts]   # a, b = 0.4, 0.7
+ share = mean(abs(difference) < 0.1 for difference in differences)
```

**In what share of the contexts do 0.4 and 0.7 have (almost) no interaction, less than 0.1 in size?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 5% | 5% to 18% | 18% to 29% | 29% to 42% | 42% or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Your answers

One letter for Q1, Q3 and Q5, one word for Q2, and a ranking such as `"A < B = C < D"` for Q4.

Fill in every answer before you open any Reveal below.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# Fill in every answer before you open any Reveal below.
my_answers = {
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
Now the key, and your score. (The key is written out in the cell below. If you'd rather not see it before you've answered, answer first.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz({
    "Q1": Interval("b", points=3),
    "Q2": Word("positive", points=2, choices=("positive", "negative", "zero")),
    "Q3": Interval("e", points=3),
    "Q4": Ranking("C = D < A < B"),
    "Q5": Interval("d", points=3),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: a perfect backup</summary>

The pair score is **-1.5**.

**Answer: b.**

**The mental model.** There are two contexts. Without 0.7 nothing works, so the second difference is 0. With 0.7 on it is 3 - 3 - 3 + 0 = -3: the second head adds nothing. The block of the two is equally likely to arrive before or after 0.7, and the average is -1.5. A backup shows up as a *negative* score.

If you chose a, you took the context in which the backup is visible and forgot the other one. If you chose d, you remembered 0.00 from the real circuit; there the two heads add up, here they replace each other.
</details>

<details>
<summary>Reveal - Q2: another scale</summary>

It is **+0.031** on the probability scale, where the complete circuit reaches a probability of 0.13.

**Answer: positive.**

**The mental model.** The proof in Part 1 used that the score is linear in what the heads write. A probability isn't. With small logits, extra points hardly change it. Later the same points change it a lot. Two heads that each add their own push then look as if they needed each other.

Nothing in the model has changed, not a single weight. So an interaction belongs to the heads *and* the scale you read the output on. Always say which one you used.
</details>

<details>
<summary>Reveal - Q3: one head stays on</summary>

The pair score is **1.55**, up from 0.80.

**Answer: e.**

**The mental model.** 0.4 and 1.10 earn their dividend in a trio with 0.7. When 0.7 is always there, the trio is a pair: the dividend counts in full instead of one half. Two times 0.80 is close to the answer already.

If you chose d, you assumed that a pair score belongs to the two heads alone. It also depends on who the other *players* are.
</details>

<details>
<summary>Reveal - Q4: a loud loner</summary>

The errors are **0.437** (A), **1.623** (B), **0.012** (C) and **0.012** (D).

**Answer: C = D < A < B.**

**The mental model.** In four corners, head 1.0 is in the same position in all four runs of a second difference, so its 20 points cancel exactly.
(For pairs with 1.0 itself they cancel too, because they don't depend on the partner.) In SHAP-IQ the 20 points go into every term of the sum, with plus and minus signs, and only cancel on average. The noise grows with the *scores*, not with the interactions.

If you wrote A = B, you were thinking of the exact index, which really doesn't change.
</details>

<details>
<summary>Reveal - Q5: how often do they work together?</summary>

In **32.4%** of the contexts.

**Answer: d.**

**The mental model.** 0.4 and 0.7 only do something together if an induction head is there to use it. They show nothing if *both* 1.4 and 1.10 are missing. Three arrivals matter: the block, 1.4 and 1.10. The block comes first with probability 1/3.

If you chose c, you gave the four on/off states of 1.4 and 1.10 the same probability. But the two are not independent: both depend on the same moment $u$, so "both missing" is more likely than 1/4. If you chose e, you may have thought of a single induction head, which is missing half of the time.
</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# The key runs. This cell fails if a written answer or a number no longer matches.
backup = t.tensor([0, 0, 0, 3, 0, 3, 0, 3.0])
q1 = pair_scores(backup)[1, 2].item()

probability_scores = score(circuit_on, read=utils.correct_token_probability)
q2 = pair_scores(probability_scores)[3, 4].item()

q3 = pair_scores(circuit_scores[circuit_states[:, 1]])[0, 3].item()


def louder(on):
    return table_score(on) + 20 * on[:, utils.head_index("1.0")]


q4 = {}
for (sampled_name, corner_name), game in {("A", "C"): table_score, ("B", "D"): louder}.items():
    result = compare_at_equal_cost(game, n, exact, [10], seeds, shapiq, four_corners)
    q4 |= {sampled_name: result["SHAP-IQ"][0], corner_name: result["four corners"][0]}

generator = t.Generator().manual_seed(0)
contexts = t.rand(6000, n, generator=generator) < t.rand(6000, 1, generator=generator)
head_a, head_b = utils.head_index("0.4"), utils.head_index("0.7")
corner_scores = []
for a_on, b_on in itertools.product((False, True), repeat=2):
    contexts[:, head_a], contexts[:, head_b] = a_on, b_on
    corner_scores.append(table_score(contexts))
differences = corner_scores[3] - corner_scores[2] - corner_scores[1] + corner_scores[0]
q5 = (differences.abs() < 0.1).double().mean().item()

print(f"Q1  pair score of the backup: {q1:.2f}")
print(f"Q2  pair score on the probability scale: {q2:+.4f}   (probability with all five heads: {probability_scores[-1]:.4f})")
print(f"Q3  pair score with 0.7 always on: {q3:.2f}")
print("Q4  errors:", {name: round(q4[name], 3) for name in "ABCD"})
print(f"Q5  share of contexts without interaction: {q5:.1%}")

for question, value, edges in [("Q1", q1, [-2.5, -1, -0.25, 0.25]), ("Q3", q3, [0, 0.3, 0.7, 1.2]), ("Q5", q5, [0.05, 0.18, 0.29, 0.42])]:
    letter = "abcde"[sum(value >= edge for edge in edges)]
    assert quiz.questions[question].key == letter, (question, value, letter)
assert q2 > 0.001, q2
assert Ranking.from_values(q4, eps=0.01).key_text == "C = D < A < B", q4
utils.plot_quiz(q1, circuit_scores, probability_scores, circuit_pairs, q3, q4, differences)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_interactions.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

**Q2** shows the four states that matter for 1.4 and 1.10 when the other three heads are on. On the left scale the two steps are equally high. On the right scale the last step is much higher than the sum of the first two.

**Q3** compares the pair score of 0.4 - 1.10 with 0.7 as a player and with 0.7 always on.

**Q4** has a logarithmic axis. The two blue bars are equal, the red ones are not.

**Q5** is a histogram of the second difference of 0.4 and 0.7. There is one group of contexts at zero, and then a gap: the two heads either work together or they don't.

</details>

## What this quiz tested

- Q1 and Q5 ask what the average over contexts hides.
- Q2 asks which part of a result belongs to the model and which part to the scale.
- Q3 asks what happens to a trio when one member is always there.
- Q4 asks where the noise of an estimate comes from.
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

- **"Off" is a choice.** Our heads write their mean output when they're off. With zeros, or with the output on another string, you play a different game and can get other scores.
- **One model, one kind of text.** We used a two-layer model and random tokens. The answer sheet in Part 3 exists only because this model has no MLPs and no LayerNorm.
- **Four corners needs to choose its states.** If you only have the scores of states that were drawn at random, you can't use it, but you can use SHAP-IQ, or a fit like Faith-Shap or KernelSHAP-IQ (Fumagalli et al., 2024). It also did well because this game has a few large interactions and many zeros. Don't expect the same numbers for every game.
- **An interaction isn't a mechanism.** The scores say that 0.4, 0.7 and 1.10 work as a trio. They don't say *how*. For that you need the tools of 1.2: attention patterns, and what one head reads from another.

## Open questions

1. **What do 0.4 and 0.11 write?** Use the composition scores of 1.2 for all heads of layer 0 with 1.4 and 1.10. Is the order the same as the order of our dividends?
2. **Groups of three.** Extend `all_pairs_in_context` to third differences. How many runs does one context cost for all 2,024 trios, and which trios can you leave out because of Part 1?
3. **Use the structure.** For a layer-0 head $a$ and a layer-1 head $b$, show that the pair score is the *Shapley value* of $a$ in a game with twelve players, whose score is what $b$ adds. One random arrival order of layer 0 takes 13 runs and gives you all 144 of these pairs at once. Implement it and add it to the cost figure.
4. **A model with backups.** In GPT-2 small, some heads take over when the name mover heads of the IOI circuit are knocked out (original ARENA's 1.4.1). Which sign do you expect for the pair score of a name mover and its backup? You can test it with `second_difference` and a handful of runs.

## Further reading

- Grabisch & Roubens (1999), *An axiomatic approach to the concept of interaction among players in cooperative games*: where the Shapley interaction index comes from.
- Dhamdhere, Agarwal & Sundararajan (2020), [*The Shapley Taylor Interaction Index*](https://arxiv.org/abs/1902.05622).
- Tsai, Yeh & Ravikumar (2023), [*Faith-Shap: The Faithful Shapley Interaction Index*](https://arxiv.org/abs/2203.00870).
- Fumagalli et al. (2023), [*SHAP-IQ: Unified Approximation of any-order Shapley Interactions*](https://arxiv.org/abs/2303.01179), and (2024), [*KernelSHAP-IQ: Weighted Least Square Optimization for Shapley Interactions*](https://arxiv.org/abs/2405.10852).
- The library [`shapiq`](https://github.com/mmschlk/shapiq) has all of these indices and estimators.
- [16.6] Sparse Interaction Discovery with SPEX and ProxySPEX goes on from here: how do you find the large interactions among dozens or hundreds of players, when even all pairs are too many?
'''
