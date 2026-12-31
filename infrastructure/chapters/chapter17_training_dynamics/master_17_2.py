# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {
        "title": "Build a copying circuit",
        "icon": "1-circle-fill",
        "subtitle": "(15%)"
    },
    {
        "title": "Measure more than an attention stripe",
        "icon": "2-circle-fill",
        "subtitle": "(15%)"
    },
    {
        "title": "Intervene on the mechanism",
        "icon": "3-circle-fill",
        "subtitle": "(10%)"
    },
    {
        "title": "Which heads copy in a trained model?",
        "icon": "4-circle-fill",
        "subtitle": "(45%)"
    },
    {
        "title": "Held-out Quiz",
        "icon": "bullseye",
        "subtitle": "(15%)"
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
# [17.2] Induction Heads from Hand-Built Circuits to Pythia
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
`A B C D A B C` — what comes next?

You say `D`, because you remember what followed the first `C`. A transformer can do this with attention, but there's a catch. From the last `C`, a head has to look at the **first `D`**. If it looks at the earlier `C`, it copies the wrong letter. How can a head find the token *after* a match?

First you'll build a circuit of two heads that does it. You set every weight, so you know the truth, and you can check
whether your measurements find it. Then you'll look for copying heads in Pythia-14M, a small language model that was
trained ten times and saved again and again along the way. Does one head do the copying there, do several share it, or
does it depend on when you look?

In this section you will:

* build a two-head copying circuit and watch it copy
* break it in two ways, and find out which measurements notice
* remove the heads of a trained model one at a time, at two moments of its training
* test whether its heads follow the words, or only count positions
* write a rule that compares heads across ten training runs
* judge a transplant of heads between two checkpoints by its controls

Plan for about 2¾ hours with the quiz. A CPU is enough. Parts 1 to 3 compute in seconds. Part 4 downloads four small checkpoints (213 MB together) and computes for about a minute.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.2] Intro to Mech Interp.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Build a copying circuit

You write the two heads of the circuit and see it copy.

> ##### Learning Objectives
>
> - Implement the keys that a previous-token head writes.
> - Implement a head that matches them and copies the token it finds.

### 2️⃣ Measure more than an attention stripe

You measure the circuit in two ways: where it looks, and how much repetition helps it.

> ##### Learning Objectives
>
> - Implement the prefix score and the in-context gain.
> - Compare them on a circuit that looks at the right place and copies the wrong token.

### 3️⃣ Intervene on the mechanism

You turn the first head up from zero and run two controls next to it.

> ##### Learning Objectives
>
> - Implement a controlled sweep over the strength of the first head.
> - Explain what each of the two controls adds to the curve.

### 4️⃣ Which heads copy in a trained model?

You move from your own circuit to a trained model and remove its heads one at a time.

> ##### Learning Objectives
>
> - Implement the removal of one head and compare all heads at two checkpoints.
> - Design prompts that separate following the words from counting positions.
> - Implement a rule for when the leading head has changed, and see how much its answer depends on your choices.
> - Judge a transplant experiment by its controls.

### 🎯 Held-out Quiz

Predict what is left when two heads are removed together, and how a conflicting continuation and a stronger output change the loss. Distinguish evidence for the circuit from a gain you can get without it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Use the repository environment. A CPU is enough. Parts 1 to 3 need only NumPy and Matplotlib. Part 4 uses PyTorch and TransformerLens, and downloads 213 MB of model checkpoints.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import copy
import sys
from functools import partial
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch as t
chapter = "chapter17_training_dynamics"
section = "part2_induction_head_emergence"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))
import part2_induction_head_emergence.tests as tests
import part2_induction_head_emergence.utils as utils
MAIN = __name__ == "__main__"
np.set_printoptions(precision=4, suppress=True)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Build a copying circuit
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The trick is to let two heads work together.

1. A **previous-token head** in the first layer looks one step back at every position and leaves a note there: "the token before me was `C`".
2. An **induction head** in a later layer stands at the last `C` and searches the notes for a `C`. It finds that note at the first `D`, looks there, and copies what it sees.

```
position          0  1  2  3  4  5  6
token             A  B  C  D  A  B  C
note (key)        -  A  B  C  D  A  B
                           ^           the last C looks for the note "C" and finds it at D
```

We write every token as a one-hot vector, so a "note" is simply a one-hot row. Here are three helpers you know from earlier chapters. `previous_attention` is the attention pattern of the first head, and `causal_softmax` lets a position look only at itself and at what came before.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def repeat_tokens(period, repeats=3):
    """The tokens 0, ..., period-1, written `repeats` times in a row."""
    return np.tile(np.arange(period), repeats)


def previous_attention(length):
    """Attention pattern of the previous-token head: row i looks at position i-1. Row 0 has nothing to look at."""
    return np.eye(length, k=-1)


def causal_softmax(scores):
    """Softmax over the source positions (last axis), with every later position masked out."""
    mask = np.tril(np.ones_like(scores, dtype=bool))
    masked = np.where(mask, scores, -np.inf)
    exp = np.exp(masked - masked.max(-1, keepdims=True))
    return exp / exp.sum(-1, keepdims=True)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `prefix_keys`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Write the notes of the previous-token head. Given token ids of shape `(length,)`, return keys of shape `(length, vocab)`. Row `i` is the one-hot vector of token `i-1`, times `strength`. Row 0 is all zeros.

With `strength=1` the notes are complete, and with `strength=0` the first head is switched off. We'll use that in Part 3.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def prefix_keys(tokens, vocab, strength=1.0):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    one_hot = np.eye(vocab)[tokens]
    return strength * previous_attention(len(tokens)) @ one_hot
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_prefix_keys(prefix_keys)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

A head's output is its attention pattern times its values. What are the values here, if the head should pass on the token itself?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `induction_pattern` and `copy_logits`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Now the second head. It has two jobs.

**Look.** Every position asks for its own token. With one-hot tokens $E$ of shape `(length, vocab)` and the notes $K$ from `prefix_keys`, the scores are $S = \beta E K^\top$, and the pattern is their causal softmax. `beta` says how sharply the head prefers a match.

**Copy.** The head adds up the tokens it looks at and turns them into logits, $L = \alpha A E$, with the pattern $A$ and the output scale $\alpha$ (`scale`). The shape is `(length, vocab)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def induction_pattern(tokens, vocab, strength=1.0, beta=12.0):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    queries = np.eye(vocab)[tokens]
    return causal_softmax(beta * queries @ prefix_keys(tokens, vocab, strength).T)
    # END SOLUTION


def copy_logits(attention, tokens, vocab, scale=8.0):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return scale * attention @ np.eye(vocab)[tokens]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_induction_pattern(induction_pattern)
    tests.test_copy_logits(copy_logits)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

In $S$, which axis is the position that asks, and which one is the position it looks at? For the logits, ask yourself what each position the head looks at writes.

</details>

**Make a prediction first:** in `A B C D A B C`, which position gets most of the attention of the first `D`, whose letter has never been seen before? And what will the circuit predict there?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

letters = "ABCD"
sentence = np.array([0, 1, 2, 3, 0, 1, 2])
pattern = induction_pattern(sentence, 4)
predictions = copy_logits(pattern, sentence, 4).argmax(-1)
print("position  reads  looks most at     predicts next")
for i in range(3, 7):
    best = int(pattern[i].argmax())
    print(f"{i:>8}  {letters[sentence[i]]:>5}  position {best} ({letters[sentence[best]]}) {pattern[i, best]:.2f}  {letters[predictions[i]]:>8}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">position  reads  looks most at     predicts next
       3      D  position 0 (A) 0.25         A
       4      A  position 1 (B) 1.00         B
       5      B  position 2 (C) 1.00         C
       6      C  position 3 (D) 1.00         D</pre>

</details>

It copies. The last `C` looks at the first `D` and predicts `D`, and the second `A` and `B` find their successors as well.

**Question:** the first `D` looks "most" at position 0, with a weight of only 0.25. Why is its prediction worth nothing?

<details><summary>Answer</summary>

No earlier note says `D`, so all four visible positions get the same score and the same weight. The four letters get equal logits, and `argmax` returns the first of them. The circuit can only copy what has already been followed by something.

</details>

## Summary of 1️⃣

Copying takes two steps. One head writes down what came before each token, and another head searches these notes. The match is found at the position *after* the earlier copy, and that is where the answer stands.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Measure more than an attention stripe
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In a trained model you can't read off the notes. You need measurements, and here you can check them against a circuit you know. We use three copies of a block, for example `0 1 2 3 0 1 2 3 0 1 2 3` with period 4.

**Where does the head look?** From position `i` in the second block, the right place is `i - period + 1`, one step after the earlier copy. In a picture of the attention pattern these places form a stripe. The **prefix score** is the mean attention on the stripe.

**Does it help?** A model that uses the repetition should predict the second block better than the first. The **in-context gain** is the mean loss in the first block minus the mean loss in the second. We take the loss of the next token:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def next_token_loss(logits, tokens):
    """Cross-entropy in nats for predicting token i+1 from the logits at position i. Shape (length - 1,)."""
    x = logits[:-1]
    top = x.max(-1, keepdims=True)
    log_probs = x - top - np.log(np.exp(x - top).sum(-1, keepdims=True))
    return -log_probs[np.arange(len(x)), tokens[1:]]

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `prefix_score` and `icl_gain`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

`prefix_score` takes the attention pattern and returns the mean attention on the stripe. `icl_gain` takes the losses from `next_token_loss` and returns the mean loss in the first block minus the mean loss in the second.

Leave out the **last position of each block** in both. Its next token belongs to the next block, and in the first block nothing could have predicted it. So with period `p` you use the positions `0` to `p-2` and `p` to `2p-2`. A third block doesn't count.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def prefix_score(attention, period):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rows = np.arange(period, 2 * period - 1)
    return float(attention[rows, rows - period + 1].mean())
    # END SOLUTION


def icl_gain(losses, period):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return float(losses[: period - 1].mean() - losses[period : 2 * period - 1].mean())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_prefix_score(prefix_score)
    tests.test_icl_gain(icl_gain)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Write down the pairs (position, right place) for period 4 by hand. How many are there?

</details>

Now we break the circuit in two ways.

- **Wrong values:** we leave the attention as it is, but every position hands over the wrong token. A position with token 1 writes 2, one with 2 writes 3, and so on.
- **No notes:** we switch the first head off (`strength=0`). The second head finds no match anywhere.

**Make a prediction first:** which of the two breaks will the prefix score notice, and which one the in-context gain?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tokens = repeat_tokens(4)
pattern = induction_pattern(tokens, 4)
right = copy_logits(pattern, tokens, 4)
wrong = copy_logits(pattern, (tokens + 1) % 4, 4)
print("position  reads  comes next  right values say  wrong values say")
for i in range(4, 7):
    print(f"{i:>8}  {tokens[i]:>5}  {tokens[i + 1]:>10}  {right[i].argmax():>16}  {wrong[i].argmax():>16}")
flat = induction_pattern(tokens, 4, strength=0)
no_notes = copy_logits(flat, tokens, 4)
print("\n              prefix score   loss in block 1   loss in block 2   in-context gain")
for name, attention, logits in (("the circuit", pattern, right), ("wrong values", pattern, wrong), ("no notes", flat, no_notes)):
    losses = next_token_loss(logits, tokens)
    print(
        f"{name:<12}  {prefix_score(attention, 4):>12.2f}   {losses[:3].mean():>15.2f}"
        f"   {losses[4:7].mean():>15.2f}   {icl_gain(losses, 4):>15.2f}"
    )
print(f"Loss of a pure guess: {np.log(4):.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">position  reads  comes next  right values say  wrong values say
       4      0           1                 1                 2
       5      1           2                 2                 3
       6      2           3                 3                 0

              prefix score   loss in block 1   loss in block 2   in-context gain
the circuit           1.00              5.50              0.00              5.50
wrong values          1.00              0.61              8.00             -7.39
no notes              0.17              5.50              2.23              3.27
Loss of a pure guess: 1.39</pre>

</details>

**Question:** each measurement misses one of the two breaks. Which one, and why?

<details><summary>Answer</summary>

The prefix score misses the wrong values. The head looks at the right place and scores 1.00, and it's wrong every time.

The gain misses the switched-off head. Without a single match it still reports 3.27 nats. That's because the start is so bad: a loss of 5.50 in block 1, where a pure guess costs 1.39. There's a lot of room to improve, and in block 2 the head is still worse than guessing. A difference looks good when its first term is bad.

So look at the losses themselves, and at where the head looks. Keep that in mind for the trained model, where nice attention patterns are easy to find.

</details>

## Summary of 2️⃣

The prefix score asks where a head looks, and the loss asks whether that is any use. The gain compares two losses, so you have to look at both of them. Each number alone can be fooled.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Intervene on the mechanism
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Does the circuit really need its first head? We turn the head's `strength` up from 0 to 1 and watch the loss in the second block. A curve alone proves little, so two controls run alongside it:

- **wrong values:** the attention is the same at every strength, but each position writes the token after its own, as before
- **no notes:** the first head stays switched off (`strength=0`), whatever the other curves do

We choose the strength ourselves. This isn't training time, and a steep place in the curve says nothing about how a model learns.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `sweep`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Run the whole comparison on `repeat_tokens(period)`, with `period` as the vocabulary size. Return a dictionary of four arrays with one entry per strength:

- `"prefix"`: the prefix score
- `"right"`, `"wrong"`, `"no notes"`: the mean loss in the second block for the circuit and its two controls

Use the same positions of the second block as in `icl_gain`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def sweep(strengths, period=4):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    tokens = repeat_tokens(period)

    def block_loss(pattern, values):
        losses = next_token_loss(copy_logits(pattern, values, period), tokens)
        return losses[period : 2 * period - 1].mean()

    result = {"prefix": [], "right": [], "wrong": [], "no notes": []}
    for strength in strengths:
        pattern = induction_pattern(tokens, period, strength)
        result["prefix"].append(prefix_score(pattern, period))
        result["right"].append(block_loss(pattern, tokens))
        result["wrong"].append(block_loss(pattern, (tokens + 1) % period))
        result["no notes"].append(block_loss(induction_pattern(tokens, period, strength=0), tokens))
    return {name: np.array(values) for name, values in result.items()}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_sweep(sweep)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The targets are the same in all three conditions. Which argument of `copy_logits` differs for the wrong values, and which pattern belongs to the control without notes?

</details>

**Make a prediction first:** sketch the three loss curves from strength 0 to strength 1. Where does each one start, and where does it end?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

strengths = np.array([0., .05, .1, .2, .4, .7, 1.])
result = sweep(strengths)
print("strength  prefix score  right values  wrong values  no notes")
for i, strength in enumerate(strengths):
    print(f"{strength:>8.2f}  {result['prefix'][i]:>12.2f}  {result['right'][i]:>12.2f}  {result['wrong'][i]:>12.2f}  {result['no notes'][i]:>8.2f}")

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
image = axes[0].imshow(induction_pattern(repeat_tokens(4), 4), vmin=0, vmax=1, cmap="magma")
axes[0].set(title="Attention at strength 1", xlabel="Looks at position", ylabel="From position")
fig.colorbar(image, ax=axes[0], fraction=0.046, label="Attention")
axes[1].plot(strengths, result["prefix"], "o-", label="With notes")
axes[1].axhline(result["prefix"][0], ls="--", color="gray", label="No notes")
axes[1].set(title="Where the head looks", xlabel="Strength of the first head (our choice)", ylabel="Prefix score")
axes[1].legend()
for name, style in (("right", "o-"), ("wrong", "s-"), ("no notes", "--")):
    label = name if name == "no notes" else f"{name} values"
    axes[2].plot(strengths, result[name], style, label=label, color="gray" if name == "no notes" else None)
axes[2].set(title="What it's worth", xlabel="Strength of the first head (our choice)", ylabel="Loss in block 2 (nats)")
axes[2].legend()
utils.finish_figure(fig)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/induction_mechanism_signature.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">strength  prefix score  right values  wrong values  no notes
    0.00          0.17          2.23          0.87      2.23
    0.05          0.27          1.32          1.10      2.23
    0.10          0.40          0.51          1.79      2.23
    0.20          0.69          0.03          4.55      2.23
    0.40          0.96          0.00          7.56      2.23
    0.70          1.00          0.00          7.99      2.23
    1.00          1.00          0.00          8.00      2.23</pre>

</details>

**Question:** at strength 0 the wrong values win, 0.87 against 2.23. How can the broken circuit be better?

<details><summary>Answer</summary>

Without notes the head just counts what it has seen so far. In the second block of `0 1 2 3 0 1 …` the current token has already appeared twice, and the next one only once. So the right values vote *against* the next token. The wrong values turn every vote for the current token into a vote for its successor, and here that happens to be the right answer.

It works only because our tokens stand in counting order. The control isn't useless though. From strength 0.1 on it does worse than the circuit, and at strength 1 its loss is 8.00 against 0.00. If you had checked it at strength 0 only, you would have drawn the wrong conclusion. Look at a control along the whole curve.

</details>

## Summary of 3️⃣

With the first head switched on, the circuit copies almost perfectly. Without it, or with wrong values, it doesn't. You chose every weight yourself, so this shows that such a circuit is *enough* for copying. It says nothing yet about what a trained model does. That's next.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Which heads copy in a trained model?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In your circuit you know which head does the copying, because you put it there. In a trained model nobody did. You have to find it.

[Pythia-14M](https://arxiv.org/abs/2304.01373) is a small language model with 6 layers of 4 attention heads. It was trained [ten times from ten random starting points](https://arxiv.org/abs/2503.09543), and each run was saved again and again along the way. We start with the run with seed 1, at two moments of its training.

If you've done [19.2](../../../chapter19_platonic_representation_hypothesis/exercises/part2_do_real_models_converge/19.2_Do_Real_Models_Converge_Replicate_and_Critique_the_PRH_exercises.ipynb), you compared five sizes of Pythia there, from 70M to 1.4B parameters, all at the end of training. Here we take an even smaller one and move along two other axes, training time and random seed.

The task is the one you know, with real words. A prompt has 24 different random words, and then the first 12 of them once more. The word that should come next is the thirteenth. The model picks it from 50,304 tokens. If it just named some word of the prompt, it would be right about once in 24 tries, which is 11 of 256 prompts.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def last_logits(model, tokens, hooks=()):
    """Logits at the last position only, which is where we read the answer. Shape (batch, vocab)."""
    with t.inference_mode(), model.hooks(fwd_hooks=list(hooks)):
        resid = model(tokens, stop_at_layer=model.cfg.n_layers)
        return model.unembed(model.ln_final(resid[:, -1:]))[:, -1]


def is_correct(model, tokens, answers, hooks=()):
    """For each prompt: does the model name the right word?"""
    return last_logits(model, tokens, hooks).argmax(-1) == answers


def count_correct(model, tokens, answers, hooks=()):
    return int(is_correct(model, tokens, answers, hooks).sum())

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tokenizer = utils.load_tokenizer()
prompt_ids, answer_position = utils.word_prompts(tokenizer)
prompts = t.tensor(prompt_ids)
answers = prompts[:, answer_position]
pythia = {step: utils.load_pythia(seed=1, step=step) for step in (64_000, 143_000)}

print("Prompt:", tokenizer.decode(prompts[0, 1:].tolist()))
print("Right answer:", tokenizer.decode([int(answers[0])]))
hits = {step: is_correct(model, prompts, answers) for step, model in pythia.items()}
for step, hit in hits.items():
    print(f"step {step:>7,}: {int(hit.sum())} of {len(prompts)} right")
print("right at both steps:", int((hits[64_000] & hits[143_000]).sum()))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Prompt:  controvers poll should transcription short monitor cop transfer throw shot structural girl morph print smaller extends after ring disput relationships responsibility recording ident deploy controvers poll should transcription short monitor cop transfer throw shot structural girl
Right answer:  morph
step  64,000: 209 of 256 right
step 143,000: 209 of 256 right
right at both steps: 190</pre>

</details>

The two checkpoints are 79,000 training steps apart. They get the same number of prompts right, and mostly the same prompts.

To look inside, we remove one head at a time and count again. "Remove" needs a choice. Setting a head's output to zero
would also take away what the head adds to every prompt alike, and the later layers rely on that. So we replace the
output by its **mean over all prompts**. Whatever the head says about *this* prompt is gone, the rest stays. You met
this as mean ablation in [1.2] Intro to Mech Interp.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `remove_head`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

This is a hook function for `hook_z`. It gets `z`, the outputs of all heads in one layer, with shape `(batch, position, head, d_head)`.

At the **last position**, replace the output of `head` by its mean over the batch. Leave every other position and head alone, and return `z`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def remove_head(z, hook, head):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    z = z.clone()
    z[:, -1, head] = z[:, -1, head].mean(0)
    return z
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_remove_head(remove_head)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

After you pick one position and one head, which axes are left? Over which of them do the prompts differ?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `correct_without_each_head`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Remove each head of the model on its own and count how many prompts are still right. Return the counts as an array of shape `(n_layers, n_heads)`.

`count_correct` takes a list of hooks. A hook is a pair of a name, here `"blocks.{layer}.attn.hook_z"`, and a function that takes `z` and `hook`. For this model that makes 24 forward passes. Use the argument `remove` for the removal, so that we can swap it later.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def correct_without_each_head(model, tokens, answers, remove=remove_head):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    counts = np.zeros((model.cfg.n_layers, model.cfg.n_heads), dtype=int)
    for layer in range(model.cfg.n_layers):
        for head in range(model.cfg.n_heads):
            hook = (f"blocks.{layer}.attn.hook_z", partial(remove, head=head))
            counts[layer, head] = count_correct(model, tokens, answers, [hook])
    return counts
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_correct_without_each_head(correct_without_each_head)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`functools.partial` can fix the argument `head` before the model calls your hook. How many hooks should be active in each forward pass?

</details>

**Make a prediction first:** at step 64,000 the model gets 209 prompts right. How many of its 24 heads cost it more than half of those when you remove them: none, one or several?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def print_counts(step, counts):
    print(f"Right answers at step {step:,} without each head")
    print("         " + "".join(f"  H{head} " for head in range(4)))
    for layer, row in enumerate(counts):
        print(f"layer {layer}  " + "".join(f"{count:>4} " for count in row))


without = {64_000: correct_without_each_head(pythia[64_000], prompts, answers)}
print_counts(64_000, without[64_000])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Right answers at step 64,000 without each head
           H0   H1   H2   H3 
layer 0   210  207  208  197 
layer 1   202  208  200  186 
layer 2   176  207  208  212 
layer 3   204  211  211  212 
layer 4   210  151   13  203 
layer 5   210  208  209  209 </pre>

</details>

One head stands out. Without L4H2 (layer 4, head 2) 13 right answers are left, about as many as for naming any word of the prompt. Its neighbour L4H1 comes second. Taking away one of the others *at the last position* costs 33 answers at most.

**Make a prediction first:** step 143,000 gets 209 right as well. Sketch its table before you run the cell. Which heads will matter, and how much?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

without[143_000] = correct_without_each_head(pythia[143_000], prompts, answers)
print_counts(143_000, without[143_000])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Right answers at step 143,000 without each head
           H0   H1   H2   H3 
layer 0   210  207  210  200 
layer 1   200  203  201  196 
layer 2   159  207  199  205 
layer 3   200  206  169  211 
layer 4   207  102  159  202 
layer 5   207  204  205  208 </pre>

</details>

The largest loss now comes from L4H1. And two heads from earlier layers have joined in: L2H0 costs exactly as much as L4H2, and L3H2 nearly as much. What is left without these two together?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def without_heads(heads, remove=remove_head):
    """Hooks that remove several heads at once. heads is a list of (layer, head)."""
    return [(f"blocks.{layer}.attn.hook_z", partial(remove, head=head)) for layer, head in heads]


print("Right answers without L2H0 and L3H2 together")
for step, model in pythia.items():
    print(f"step {step:>7,}: {count_correct(model, prompts, answers, without_heads([(2, 0), (3, 2)]))}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Right answers without L2H0 and L3H2 together
step  64,000: 179
step 143,000: 116</pre>

</details>

At step 143,000 the work is spread more widely than at step 64,000.

Is one of the two checkpoints an accident? We ran your function on 17 checkpoints of this run and saved the counts. The two maps show your own numbers, as answers lost.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

saved = utils.load_head_costs()
utils.plot_heads_at_work({step: int(hit.sum()) for step, hit in hits.items()}, without, saved)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/same_score_different_heads.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** suppose you had only looked at step 64,000 and written "L4H2 is the copying head of this model". What would be wrong with that sentence?

<details><summary>Answer</summary>

It describes one checkpoint. From step 8,000 to step 96,000 the model loses most without L4H2, and from step 112,000 on without L4H1. The score doesn't show it: from step 32,000 on it moves between 183 and 218 without a trend, while the two lines cross underneath.

The word "the" is wrong as well. At step 143,000 four heads matter, and no single removal brings the model near zero.

So a sentence about a head needs a checkpoint, and a training run.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Where is the first head of your circuit?

Your own circuit has two heads, and so far we've only found heads that could be the second one. Before you search for the first, think about our test.

**Question:** suppose you remove the previous-token head of your *own* circuit, but only at the last position. Does the last `C` of `A B C D A B C` still find the `D`?

<details><summary>Answer</summary>

Yes, nothing changes. The last `C` needs the note "`C`" that stands at the first `D`, and that note was written three positions earlier. The only note you removed says what came before the last `C`, and nobody asks for it.

So our test is blind to heads that prepare something at earlier positions.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `remove_head_everywhere`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 3 minutes on this exercise.
> ```

The same as `remove_head`, but at **every** position. Each position gets its own mean over the prompts.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def remove_head_everywhere(z, hook, head):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    z = z.clone()
    z[:, :, head] = z[:, :, head].mean(0)
    return z
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_remove_head_everywhere(remove_head_everywhere)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** in which layers can the first head of the circuit be, if the second one is in layer 4? How should you recognize it? And will it be the same head at both steps?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def looks_back(model, tokens):
    """For each head: its mean attention to the previous token. Shape (n_layers, n_heads)."""
    with t.inference_mode():
        _, cache = model.run_with_cache(tokens, names_filter=lambda name: name.endswith("hook_pattern"))
    # The pattern has shape (batch, head, from, to), so "one step back" is the diagonal below the main one.
    return np.array([cache["pattern", i].diagonal(-1, 2, 3).mean((0, 2)).tolist() for i in range(model.cfg.n_layers)])


for step, model in pythia.items():
    print_counts(step, correct_without_each_head(model, prompts, answers, remove_head_everywhere))
    back = looks_back(model, prompts)
    top = np.argsort(-back.flatten())[:3]
    print("looks most at the previous token:", ", ".join(f"L{i // 4}H{i % 4} {back.flatten()[i]:.2f}" for i in top), "\n")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Right answers at step 64,000 without each head
           H0   H1   H2   H3 
layer 0   211  212  213  207 
layer 1   204  210  208  189 
layer 2     5  213  208  210 
layer 3   185  212  212  209 
layer 4   209  153   12  203 
layer 5   210  208  209  209 
looks most at the previous token: L2H0 0.87, L5H1 0.40, L1H0 0.29 

Right answers at step 143,000 without each head
           H0   H1   H2   H3 
layer 0   200  212  219  212 
layer 1   204  198  207  199 
layer 2    26  215  206  207 
layer 3   184  206  171  213 
layer 4   207  101  157  201 
layer 5   207  204  205  208 
looks most at the previous token: L2H0 0.85, L5H1 0.41, L1H0 0.32 </pre>

</details>

L2H0 is our candidate for the head you built in Part 1. It puts most of its attention on the previous token, far more than any other head. Without it hardly any right answers are left, at both steps. The lead in layer 4 changes, and the candidate stays the same.

**Question:** the two tests give L2H0 very different grades. Which one is right?

<details><summary>Answer</summary>

Both, they answer different questions. Removing a head at the last position asks: *who hands over the answer?* Removing it everywhere asks: *what can't the copying do without?* The second test also hits everything that a head prepares on the way.

We go on with the first test, because we want to know which heads hand over the answer. Keep in mind what it hides. "This head hardly matters" is only true for the position where you removed it.

One step is still open, and that's why we only call it a candidate. L2H0 looks one step back, and the copying needs it. That L4H1 and L4H2 really search *its* notes would take another experiment.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Words or positions?

L4H1 and L4H2 hand over the right word. Your circuit finds it by matching words. Do these two heads read the words at all? Before you say yes, look at our prompts again.

**Question:** a program that never reads a single word gets all 256 prompts right. How?

<details><summary>Answer</summary>

It returns whatever stands at position 13. The block always has 24 words and 12 of them come again, so the answer is always at that position, and always 23 places before the last word. A head could do the same. Its attention to the right word would look perfect, and it would have nothing to do with matching words.

Nothing we've measured at the last position can tell the two apart. We made this mistake ourselves and only noticed it when we already had results for all ten runs.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `change_last_word` and `looks_at`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Your circuit searches for an earlier copy of the *last* word and looks one place further. So change the last word and nothing else. A head that follows words must now look somewhere else. A head that counts positions still looks at position 13.

- `change_last_word(prompts, places)`: in prompt `i`, replace the last token by the token at position `places[i]`. Return the new prompts and the new right answers, which stand one position after `places[i]`. Don't change the old prompts.
- `looks_at(model, prompts, places)`: for each head, the attention from the last position to position `places[i]`, averaged over the prompts. The shape is `(n_layers, n_heads)`. `looks_back` above shows you how to get the patterns.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def change_last_word(prompts, places):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rows = t.arange(len(prompts))
    changed = prompts.clone()
    changed[:, -1] = prompts[rows, places]
    return changed, prompts[rows, places + 1]
    # END SOLUTION


def looks_at(model, prompts, places):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    with t.inference_mode():
        _, cache = model.run_with_cache(prompts, names_filter=lambda name: name.endswith("hook_pattern"))
    rows = t.arange(len(prompts))
    per_layer = [cache["pattern", layer][rows, :, -1, places].mean(0) for layer in range(model.cfg.n_layers)]
    return t.stack(per_layer).numpy()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_change_last_word(change_last_word)
    tests.test_looks_at(looks_at)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Every prompt has its own place. Which two index arrays pick one entry per row?

</details>

We take the new last word from positions 14 to 23. These words stand in the prompt only once so far, so there's exactly one right answer.

**Make a prediction first:** where will L4H1 and L4H2 look? And will the model find the new answer as often as the old one?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

places = t.randint(14, 24, (len(prompts),), generator=t.Generator().manual_seed(0))
changed, new_answers = change_last_word(prompts, places)
position_13 = t.full_like(places, answer_position)
rows = {}
for head in (1, 2):
    rows |= {f"L4H{head} looks at position 13, before": []}
    rows |= {f"L4H{head} looks at position 13, now": [], f"L4H{head} looks at the word after it": []}
rows |= {"names the word at position 13": [], "names the word after it": []}
rows |= {"  the same without L4H1": [], "  the same without L4H2": []}
for model in pythia.values():
    before = looks_at(model, prompts, position_13)
    rows["names the word after it"].append(count_correct(model, changed, new_answers))
    rows["names the word at position 13"].append(count_correct(model, changed, answers))
    after, at_13 = looks_at(model, changed, places + 1), looks_at(model, changed, position_13)
    for head in (1, 2):
        rows[f"L4H{head} looks at the word after it"].append(f"{after[4, head]:.2f}")
        rows[f"L4H{head} looks at position 13, before"].append(f"{before[4, head]:.2f}")
        rows[f"L4H{head} looks at position 13, now"].append(f"{at_13[4, head]:.2f}")
        rows[f"  the same without L4H{head}"].append(count_correct(model, changed, new_answers, without_heads([(4, head)])))
print("Another last word, positions unchanged   step 64,000   step 143,000")
for name, (early, late) in rows.items():
    print(f"{name:<38}   {early:>11}   {late:>12}")

varied_ids, varied_positions = utils.varied_prompts(tokenizer)
varied = t.tensor(varied_ids)
varied_answers = varied[t.arange(len(varied)), t.tensor(varied_positions)]
print("\nBlocks of 20 to 30 words                 step 64,000   step 143,000")
for name, heads in (("right", []), ("right without L4H1", [(4, 1)]), ("right without L4H2", [(4, 2)])):
    early, late = (count_correct(model, varied, varied_answers, without_heads(heads)) for model in pythia.values())
    print(f"{name:<38}   {early:>11}   {late:>12}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Another last word, positions unchanged   step 64,000   step 143,000
L4H1 looks at position 13, before               0.95           0.97
L4H1 looks at position 13, now                  0.01           0.00
L4H1 looks at the word after it                 0.76           0.78
L4H2 looks at position 13, before               0.92           0.96
L4H2 looks at position 13, now                  0.01           0.01
L4H2 looks at the word after it                 0.73           0.85
names the word at position 13                      0              0
names the word after it                          124            114
  the same without L4H1                           59             27
  the same without L4H2                            2             64

Blocks of 20 to 30 words                 step 64,000   step 143,000
right                                            196            202
right without L4H1                               134            107
right without L4H2                                 7            156</pre>

</details>

In the second table the length of the block varies from prompt to prompt, and with it the answer's position and its distance to the last word. A program that always returns the same position, or the same distance, now gets at most 31 of 256 right.

**Question:** what do these two tables rule out? And what do they say about the change between the two steps?

<details><summary>Answer</summary>

They rule out a fixed place and a fixed distance. You changed only the last word, and both heads moved their attention to what followed it earlier. Position 13 gets hardly any attention now, and the model never names the word there. With varied lengths it still gets about 200 of 256.

Your circuit would do the same. That doesn't prove that the two work the same way, because other rules fit as well. For example: find the last word of the block that appears twice, and name the word after it. This rule never asks which word comes last, and it gets all 256 prompts right in every version we used.

The change of heads survives both tests. At step 64,000 almost nothing is left without L4H2, and at step 143,000 the model loses more without L4H1.

With a new last word there are fewer right answers than before. The stretch that matches the earlier text is now one word long, where before it was twelve. That may be the reason, but we haven't tested it.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Ten training runs

One run is a story. There are ten, and we need a rule that says when the leading head has changed. We use the prompts with varied lengths, and we have to say exactly what we measure.

- **The lead of the model.** For each prompt, take the logit of the right word minus the logit of one wrong word, drawn at random from the same prompt. Average over the prompts.
- **The cost of a head.** Remove the head at the last position. The part of the lead that is lost is its cost. A cost of 0.6 means that 60% of the lead is gone. This is finer than counting right answers.
- **The start.** We have to begin somewhere. We take the first saved checkpoint where the right word beats the wrong one in at least 75% of the prompts. This picks a starting point and doesn't prove that the model copies. The answers stand at positions 7 to 17, and a program that reads no words and just prefers these positions, the earlier the better, wins 208 of the 256 comparisons.

There's a trap. With 24 heads, two can be about equally strong, and then chance decides which one comes first. So we use two separate sets of 256 prompts. Set A **picks** the leaders, and set B has to **confirm** a change.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `leader_change`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

You get four arrays with one cost per head: early and late in training, on set A and on set B. Return `(verdict, first, last)`.

- `first` and `last` are the most costly heads on set A, early and late.
- The verdict is `"same"` if they are the same head. Set B isn't asked in that case.
- It is `"changed"` if set B confirms both: `first` costs at least `lead` more than `last` early, and `last` costs at least `lead` more than `first` late.
- Otherwise it is `"unclear"`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def leader_change(early_a, late_a, early_b, late_b, lead=0.1):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    first, last = int(np.argmax(early_a)), int(np.argmax(late_a))
    if first == last:
        return "same", first, last
    confirmed = early_b[first] - early_b[last] >= lead and late_b[last] - late_b[first] >= lead
    return ("changed" if confirmed else "unclear"), first, last
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_leader_change(leader_change)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Which set may you use to choose a head, and which one only to compare the two heads you've already chosen?

</details>

**Make a prediction first:** in how many of the ten runs does the leading head change between the start and step 143,000?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def head_name(i):
    return f"L{i // 4}H{i % 4}"


def judge(run, start):
    """Your rule for one run, from checkpoint number `start` to the last one."""
    early, late = cost[run, start], cost[run, -1]
    return leader_change(early[0], late[0], early[1], late[1])


run_steps = list(saved["steps"])
run_names = ["original"] + [f"seed {run}" for run in range(1, 10)]
cost = saved["cost"] / saved["margin"][..., None]  # run, checkpoint, prompt set, head
past_the_bar = saved["pairs_right"][..., 1] >= 0.75  # run, checkpoint
print("run        start   right there   first   last   verdict")
for run in range(10):
    start = int(np.argmax(past_the_bar[run]))  # the first True
    verdict, first, last = judge(run, start)
    right = f"{saved['correct'][run, start, 1]} of 256"
    print(f"{run_names[run]:<8}  {run_steps[start]:>6,}   {right:>11}   {head_name(first)}    {head_name(last)}   {verdict}")

print("\nThe same rule with another start for all runs")
print(" start   changed   same   unclear   changed in seed (0: original)")
for start in range(1, 8):
    verdicts = [judge(run, start)[0] for run in range(10)]
    row = "".join(f"{verdicts.count(v):>{w}}" for v, w in (("changed", 10), ("same", 7), ("unclear", 10)))
    print(f"{run_steps[start]:>6,}{row}   {', '.join(str(run) for run in range(10) if verdicts[run] == 'changed')}")
utils.plot_leaders(cost[:, 1:, 1], run_steps[1:], run_names)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/who_leads.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">run        start   right there   first   last   verdict
original   3,000     46 of 256   L3H3    L3H1   changed
seed 1     2,000     18 of 256   L4H1    L4H1   same
seed 2     2,000     11 of 256   L4H1    L3H2   changed
seed 3     2,000      9 of 256   L4H3    L4H3   same
seed 4     2,000     10 of 256   L5H3    L4H2   changed
seed 5     2,000     15 of 256   L3H2    L3H2   same
seed 6     2,000     19 of 256   L4H2    L4H2   same
seed 7     2,000     19 of 256   L3H1    L3H1   same
seed 8     2,000     18 of 256   L5H1    L4H1   unclear
seed 9     2,000     20 of 256   L3H3    L3H0   changed

The same rule with another start for all runs
 start   changed   same   unclear   changed in seed (0: original)
 2,000         4      5         1   0, 2, 4, 9
 3,000         5      5         0   0, 2, 4, 8, 9
 5,000         4      5         1   2, 4, 8, 9
 8,000         3      5         2   2, 4, 8
16,000         4      5         1   1, 2, 4, 8
32,000         4      5         1   1, 2, 4, 8
64,000         2      8         0   1, 4</pre>

</details>

Under this rule another head leads at the end in four of these ten runs, the same head in five, and one run is unclear. Seed 1, our example, counts as "same": L4H1 leads, loses its place to L4H2 and gets it back. A comparison of two moments can't see that, and the figure can.

**How far can you trust the "four"?** Not very far, for three reasons.

- **It moves with the start.** The second table gives two to five changes. At steps 16,000 and 32,000 every model names at least 90 right words outright, and starts there again give four changes. But they aren't the same four. Only seeds 2 and 4 change with every start up to 32,000.
- **It hangs on thin leads.** In seed 8 the early lead on set B is just under 0.1. With `lead=0.08` the run would count as changed. In seed 3 the last lead on set A is only 0.005, and the rule doesn't ask set B about a "same". Another set of prompts could turn it into "unclear".
- **We chose along the way.** We changed our prompts twice after we had seen results. We began with tokens drawn from the whole vocabulary, and a few strange ones with oversized output weights decided the averages, so we switched to words. Then we varied the lengths, because of position 13. With words at fixed lengths the same rule gave five changes.

So read it as a first look. A leading head can change, and in seeds 2 and 4 that doesn't depend much on where you start. How often it happens is open. For a firm number you'd fix every choice first and then take new runs.

**Question:** why does the rule need set B at all? You have the costs of all 24 heads on set A.

<details><summary>Answer</summary>

You picked the most costly of 24 heads. The winner is partly good and partly lucky on these 256 prompts, so its lead on set A is too large on average. Set B had no say in the choice of the heads. A lead that was only luck on set A should mostly disappear there.

Set B isn't perfectly clean either, because we also use it to pick the start of each run.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A leader can lose its place in two ways: it gets worse, or another head overtakes it. A fraction can't tell these apart, so here is what each head costs in logits. The last row of each run is the model's whole lead.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print("Lost when a head is removed, in logits")
print("step                  " + "".join(f"{step:>9,}" for step in run_steps[1:]))
for run, heads in ((0, (15, 13)), (1, (17, 18))):
    for head in heads:
        print(f"{run_names[run]:<8}  {head_name(head):<10}  " + "".join(f"{value:>9.2f}" for value in saved["cost"][run, 1:, 1, head]))
    print(f"{run_names[run]:<8}  whole lead  " + "".join(f"{value:>9.2f}" for value in saved["margin"][run, 1:, 1]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">Lost when a head is removed, in logits
step                      2,000    3,000    5,000    8,000   16,000   32,000   64,000  143,000
original  L3H3             1.47     2.85     3.43     3.48     2.87     2.97     2.75     2.82
original  L3H1             0.64     1.56     2.69     3.58     3.81     4.71     5.29     5.46
original  whole lead       3.31     5.99     7.79     9.09     8.23     9.74     9.95    10.66
seed 1    L4H1             2.66     3.09     3.15     3.07     3.31     3.19     2.17     4.38
seed 1    L4H2             1.43     2.14     2.95     3.79     5.18     5.64     7.22     1.93
seed 1    whole lead       4.59     5.95     6.66     7.82    10.63    11.23    11.71    13.12</pre>

</details>

**Question:** L3H3 led the original run early on, and L4H2 led seed 1 for a long time. Which of these two got worse, and which one was overtaken?

<details><summary>Answer</summary>

L3H3 in the original run was overtaken. Its cost stays near 3 logits from step 3,000 on, while L3H1 grows from 0.6 to 5.5.

In seed 1 both things happen. Between step 64,000 and step 143,000 the cost of L4H2 falls from 7.2 to 1.9 logits, and that of L4H1 doubles from 2.2 to 4.4.

Be careful with small differences here. The whole lead grows during training as well, so a head can cost more logits just because all logits get larger. That's why the rule uses the fraction.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - judge a transplant

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise. There's no code to write.
> ```

In seed 1, why did the lead change between step 96,000 and step 128,000? Two explanations:

- **The heads changed.** L4H1 learned to write its word more strongly, or L4H2 forgot how to.
- **Their surroundings changed.** The heads write as before, but the rest of the model now responds differently.

A transplant can separate them. We take the model from step 128,000 and give L4H1 and L4H2 their old weights for reading and writing content from step 96,000 (`W_V`, `b_V` and `W_O`). Everything else stays new, also where the heads look. Then we remove each head again. We go back to the prompts with a fixed length and count right answers, as in your two tables.

Write down two things before you run the cell:

1. Without which head should the patched model do worse, if the heads changed? And if their surroundings changed?
2. The old weights come from a different model. Suppose the result looks like explanation 1. What else could have caused it, and which transplant would you run to rule that out?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def transplant(new_model, old_model, heads):
    """A copy of new_model in which these heads, given as (layer, head), read and write content with old weights."""
    patched = copy.deepcopy(new_model)
    for layer, head in heads:
        new, old = patched.blocks[layer].attn, old_model.blocks[layer].attn
        for name in ("W_V", "b_V", "W_O"):
            getattr(new, name).data[head] = getattr(old, name).data[head]
    return patched


def show(name, model):
    row = [count_correct(model, prompts, answers, without_heads(heads)) for heads in ([], [(4, 1)], [(4, 2)])]
    print(f"{name:<28}   {row[0]:>9}   {row[1]:>12}   {row[2]:>12}")


old, new = (utils.load_pythia(seed=1, step=step) for step in (96_000, 128_000))
print("right answers                  all heads   without L4H1   without L4H2")
show("step 96,000", old)
show("step 128,000", new)
show("128,000 with old L4H1, L4H2", transplant(new, old, [(4, 1), (4, 2)]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">right answers                  all heads   without L4H1   without L4H2
step 96,000                          183            134             43
step 128,000                         193             86            135
128,000 with old L4H1, L4H2          210            150             84</pre>

</details>

With their old weights, the model again loses more without L4H2. That looks like explanation 1. Now for your second point. Here are three controls: two other pairs of heads, and the same two heads with weights from step 143,000, when L4H1 already leads. Add your own if you had something else in mind, but leave single heads for the quiz.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print("right answers                  all heads   without L4H1   without L4H2")
show("128,000 with old L4H0, L4H3", transplant(new, old, [(4, 0), (4, 3)]))
show("128,000 with old L2H0, L3H2", transplant(new, old, [(2, 0), (3, 2)]))
show("128,000 with late L4H1, L4H2", transplant(new, pythia[143_000], [(4, 1), (4, 2)]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">right answers                  all heads   without L4H1   without L4H2
128,000 with old L4H0, L4H3          184             87            122
128,000 with old L2H0, L3H2          158             56             89
128,000 with late L4H1, L4H2         176             73            127</pre>

</details>

**Question:** what do these three add? And does the transplant prove that only the heads changed?

<details><summary>Answer</summary>

They test whether *any* foreign weights would bring the old leader back. None of these do.

- L4H0 and L4H3 hardly matter at the last position, and their old weights change little.
- L2H0 and L3H2 do matter. Their old weights don't fit well and cost the model 35 right answers, but it still loses more without L4H1. So a misfit alone doesn't flip the order.
- The third control is the tightest. The same two heads get foreign weights again, only from later instead of earlier. The model loses 17 right answers, and the order stays: 73 without L4H1, 127 without L4H2.

So the weights of L4H1 and L4H2 carry a good part of the change, but perhaps not all of it. In the patched model 84 answers are left without L4H2, and at step 96,000 it was 43. The surroundings may explain the rest.

A control can also fail. We first tried the same transplant from step 64,000 into step 143,000. The old leader came
back there as well, but the old weights of L4H0 and L4H3 alone took the model from 209 right answers to 54. Over that
distance old weights no longer fit, whatever heads they belong to, and the experiment shows nothing. So we chose two
checkpoints right around the crossing.

And this is one run. We tried three others with the same prompts. The table shows the right answers without the old
leader and without the new one:

| Run and steps | new model | with old weights | control: two other heads old |
|---|---:|---:|---:|
| original, 5,000 into 16,000 | 24 and 12 | 11 and 23 | 26 and 11 |
| original, 8,000 into 16,000 | 24 and 12 | 23 and 23 | 27 and 13 |
| seed 9, 8,000 into 32,000 | 44 and 17 | 9 and 9 | 32 and 18 |
| seed 8, 32,000 into 64,000 | 77 and 29 | 4 and 60 | 30 and 11 |

Only the first row is like seed 1. In the next two the new leader loses its lead, and the old one doesn't get it back.
In seed 8 the order flips, but the control alone cuts the model from 171 right answers to 85, so nothing can be read
from it.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Write your own list of words and repeat its beginning. Which word does each checkpoint expect next, and which head does it need for that? Try a shorter list, a rhyme, or a list in which one word appears twice with different words after it.

`utils.load_pythia(seed, step)` loads any other checkpoint of the ten runs. Each one is a download of 28 MB (`seed=0`, the original run) or 53 MB.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_words = "river music teacher window paper garden winter silver market bridge summer kitchen"
my_text = f" {my_words} " + " ".join(my_words.split()[:5])  # the list, then its first five words again
my_tokens = t.tensor([[0] + tokenizer.encode(my_text)])
print("..." + my_text[-45:])
# With a single prompt there is no mean to put in, so we take it from the 256 prompts above.
for step, model in pythia.items():
    _, cache = model.run_with_cache(prompts, names_filter="blocks.4.attn.hook_z")
    mean_z = cache["blocks.4.attn.hook_z"][:, -1].mean(0)
    for label, head in (("all heads", None), ("without L4H1", 1), ("without L4H2", 2)):

        def use_mean(z, hook, head=head):
            z[:, -1, head] = mean_z[head]
            return z

        hooks = [] if head is None else [("blocks.4.attn.hook_z", use_mean)]
        best = last_logits(model, my_tokens, hooks)[0].softmax(-1).topk(3)
        guesses = ", ".join(f"{tokenizer.decode([int(i)])!r} {float(p):.2f}" for p, i in zip(best.values, best.indices))
        print(f"step {step:>7,}  {label:<12}  {guesses}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">...mmer kitchen river music teacher window paper
step  64,000  all heads     ' garden' 0.34, '.' 0.03, ' gardens' 0.03
step  64,000  without L4H1  ' garden' 0.17, '.' 0.07, ',' 0.03
step  64,000  without L4H2  '.' 0.03, ' and' 0.02, ',' 0.01
step 143,000  all heads     ' garden' 0.43, ' building' 0.03, '-' 0.02
step 143,000  without L4H1  ' garden' 0.09, '-' 0.07, '.' 0.05
step 143,000  without L4H2  ' garden' 0.18, ' building' 0.05, ' bed' 0.03</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

| What you can now say | What it rests on |
|---|---|
| Two checkpoints with the same score can depend on different heads. | Removing each head at steps 64,000 and 143,000: 13 and 151 right without L4H2 and L4H1, then 159 and 102. |
| These heads don't rely on a fixed place. | With another last word their attention moves to what followed it, and the change of heads is still there. Other matching rules aren't excluded. |
| The trained model has a candidate for your first head, and it stays. | L2H0 looks one step back. Removed everywhere, it leaves 5 right answers early and 26 late. |
| In four of these ten runs the leading head changed, under this rule. | 4 changed, 5 same, 1 unclear. This is a first look: the start alone moves the count between 2 and 5, and it also moves which runs change. |
| In seed 1 the weights of L4H1 and L4H2 carry a good part of the change. | The transplant next to the crossing, and its three controls. It doesn't exclude a part for the rest of the model. |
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
You find a head with an enormous in-context gain. Someone else finds a head with a faint stripe. Which do you
investigate first? Q2 and Q3 use the trained model, and the other four experiments use your own circuit. By the end you
should be able to give a counterexample to either shortcut.

Positions start at zero. For your own circuit, unless a question changes them, use three copies of `[0, 1, 2, 3]`, four vocabulary items, strength 1, `beta=12` and output scale 8.

This follows the prediction exercises in [Deep Learning Alchemy](https://deep-learning-alchemy.github.io/).
Spend about **25 minutes**. Read the six changes and commit to one answer and a sentence of reasoning for each.
Name a result from the lesson that informed your prediction. Leave the new runs until after you have scored your answers.

Easy asks you to reuse a familiar calculation. Medium changes one of its assumptions. Hard asks you to predict
a quantity in a new setting. Every question with letters is worth three points. The ranking earns one point per
correctly ordered pair. There are **21 points**.
Your score stays in this notebook.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A stripe by chance · Easy · 3 points

**From the lesson.** With the previous-token head switched off (`strength=0`), all visible positions look equally attractive. The prefix score reads one cell from each row.

**This question changes** the period in that run. The score still skips the last token in the second block.

```diff
- period = 4
+ period = 9
  tokens = repeat_tokens(period, 3)
  attn = induction_pattern(tokens, period, strength=0)
  score = prefix_score(attn, period)
```

What is the mean prefix score?

**a** below 0.04 · **b** 0.04 to 0.09 · **c** 0.09 to 0.13 · **d** 0.13 to 0.18 · **e** at least 0.18
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Two heads fewer · Medium · 3 points

**From the lesson.** At step 143,000 the model of seed 1 gets 209 of 256 prompts right. Without L4H1 it's 102, and without L4H2 it's 159.

**This question changes** the number of heads that are missing. Both are replaced by their means in the same forward pass.

```diff
- hooks = [("blocks.4.attn.hook_z", partial(remove_head, head=1))]
+ hooks = [("blocks.4.attn.hook_z", partial(remove_head, head=head)) for head in (1, 2)]
  count_correct(pythia[143_000], prompts, answers, hooks)
```

How many of the 256 prompts are still right?

**a** below 35 · **b** 35 to 70 · **c** 70 to 105 · **d** 105 to 160 · **e** at least 160
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. One old head · Medium · 3 points

**From the lesson.** At step 128,000 the model of seed 1 loses more without L4H1 than without L4H2. When both heads get their old weights from step 96,000, it's the other way round.

**This question changes** the number of heads that get old weights. Now it's only one of the two.

```diff
- patched = transplant(new, old, [(4, 1), (4, 2)])
+ only_l4h1_old = transplant(new, old, [(4, 1)])
+ only_l4h2_old = transplant(new, old, [(4, 2)])
```

Here is what the two heads cost in the unchanged models, in logits:

| | without L4H1 | without L4H2 |
|---|---:|---:|
| step 96,000 | 2.1 | 5.4 |
| step 128,000 | 4.0 | 2.0 |

In which patched model are fewer prompts right without L4H2 than without L4H1?

**a** in both · **b** only with old L4H1 · **c** in neither, it takes both heads · **d** only with old L4H2 · **e** in neither, and also not with both
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Four ways to read the same row · Medium · 6 points

**From the lesson.** Wrong values keep the stripe and change the loss. Switching the first head off erases the stripe, and the head still writes something.

**This question changes** the four runs being compared. Each run scores only the next token after position 8, the first 0 of the third copy.

```diff
- logits = copy_logits(attn, tokens, 4)
+ # For each (strength, rotation, scale) below
+ attn = induction_pattern(tokens, 4, strength)
+ logits = copy_logits(attn, (tokens + rotation) % 4, 4, scale)
+ loss = next_token_loss(logits, tokens)[8]
```

Rank the four losses **from smallest to largest**. Use `<` between names and `=` for differences of at most 0.01 nat.

| Name | Strength | Rotation | Scale |
|---|---:|---:|---:|
| P | 0 | 1 | 8 |
| Q | 1 | 1 | 2 |
| R | 1 | 0 | 2 |
| S | 1 | 0 | 0 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Two memories disagree · Hard · 3 points

**From the lesson.** When successive copies agree, two matching keys can add evidence for the same answer.

**This question changes** only the middle block. Swap its 1 and 2, recompute both keys and values, and keep the last block intact.

```diff
  tokens = repeat_tokens(4, 3)
+ tokens[5:7] = [2, 1]
  attn = induction_pattern(tokens, 4)
  loss = next_token_loss(copy_logits(attn, tokens, 4), tokens)
```

Predict `loss[8]` in nats. The correct next token is still 1.

**a** below 0.1 · **b** 0.1 to 0.5 · **c** 0.5 to 0.9 · **d** 0.9 to 1.6 · **e** at least 1.6
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q6. Turn up the volume · Hard · 3 points

**From the lesson.** In-context gain subtracts mean repeated-block loss from first-block loss. Both means exclude the block boundary.

**This question changes** only the output scale of the circuit whose first head is switched off. The values are right and the attention is spread evenly.

```diff
  attn = induction_pattern(tokens, 4, strength=0)
- logits = copy_logits(attn, tokens, 4)
+ logits = copy_logits(attn, tokens, 4, scale=16)
  gain = icl_gain(next_token_loss(logits, tokens), 4)
```

How large is the gain in nats per token?

**a** below 0 · **b** 0 to 0.5 · **c** 0.5 to 2 · **d** 2 to 5 · **e** at least 5
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Your answers

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_answers = {
    "Q1": "",  # a to e
    "Q2": "",  # a to e
    "Q3": "",  # a to e
    "Q4": "",  # ranking from low to high
    "Q5": "",  # a to e
    "Q6": "",  # a to e
}
my_reasons = {
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
    "Q6": "",
}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next cell contains the key and scores your answers. Fill in the cell above before scrolling down.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking
quiz = Quiz({
    "Q1": Interval("b", points=3),
    "Q2": Interval("a", points=3),
    "Q3": Interval("d", points=3),
    "Q4": Ranking("R < P < S < Q"),
    "Q5": Interval("c", points=3),
    "Q6": Interval("e", points=3),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1. A stripe by chance</summary>

**Answer b.** The score is **0.076323**.

**The mental model.** At position 9 the mask allows ten sources, including the destination. The last scored row allows seventeen. Average the eight entries $1/10,\ldots,1/17$.

If you chose c, you may have divided by the period. If you chose a because there are 27 tokens, check which columns survive the mask.

</details>

<details>
<summary>Reveal - Q2. Two heads fewer</summary>

**Answer a.** **20** of 256 prompts are still right. On the other prompt set it's 27 (of 218 with all heads). At step 64,000 nothing is left on either set.

**The mental model.** The two heads do the same job side by side. With one of them gone, the other still pushes the right word up, often far enough to win. With both gone, hardly any head does that job.

If you chose b, you may have added the two losses: 209 minus 107 minus 50 is 52. That counts as if each prompt depended on one of the two heads only. Removing heads one at a time hides how much they do together. In fact 97 prompts survive either removal alone, and only 20 of them survive both.

</details>

<details>
<summary>Reveal - Q3. One old head</summary>

**Answer d.** With old L4H2 the model gets **153** prompts right without L4H1 and **113** without L4H2, so L4H2 leads again. With old L4H1 it's **70** and **90**, and L4H1 keeps its lead. We get the same two orders with three other sets of prompts.

**The mental model.** Look at which head changed more. L4H2 lost 3.4 logits between the two steps, and L4H1 gained 1.9. Old L4H2 is stronger than new L4H1 (5.4 against 4.0). Old L4H1 is only about as strong as new L4H2 (2.1 against 2.0), which is no lead.

If you chose b, you may have thought of the winner's rise first. Here the old leader's fall is the bigger part of the story.

</details>

<details>
<summary>Reveal - Q4. Four ways to read the same row</summary>

**Answer** `R < P < S < Q`. The losses are **0.3408, 0.8035, 1.3863 and 2.3407** nats.

**The mental model.** Compare the logit of token 1 with the other three. R copies 1, but quietly: its logit is only 2,
so some doubt remains. P looks everywhere equally and counts the shifted values. The three zeros now vote for 1, and
every other token gets two votes, so it's right for the wrong reason. S writes nothing and gives every token
probability 1/4. Q is sure about 2, just as quietly as R.

If you put P last, you may have remembered "wrong values are bad". With flat attention they turn a vote for the current token into a vote for the next one, as at strength 0 in Part 3.

</details>

<details>
<summary>Reveal - Q5. Two memories disagree</summary>

**Answer c.** The loss is **0.711299** nats. Almost all the attention stays on the same two addresses, but they now write different tokens.

**The mental model.** Both matched values get logits near 4 while the other two logits are near zero. The probability of the target is about $e^4/(2e^4+2)$, just under a half. The small excess over $\log 2$ is the mass left for the other tokens.

If you chose d, you may have expected the circuit to give up and predict uniformly, which costs 1.39 nats. Inspect the two large logits first.

</details>

<details>
<summary>Reveal - Q6. Turn up the volume</summary>

**Answer e.** The gain reaches **6.989005** nats. The two mean losses are **10.375679** and **3.386674**. At scale 8 they were 5.500160 and 2.225496.

**The mental model.** In the first block a histogram over visible values gives no write to the upcoming unseen token. Increasing the scale makes that error more confident. In the next block the token has appeared, so the loss grows more slowly. Both losses got worse while their difference improved.

If you chose b because the notes are missing, compare each mean with the no-output loss of $\log 4$. You can make a large apparent improvement by damaging the baseline.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this quiz tested

- Remove two heads together before you decide how much each of them matters.
- Ask which of two changes is larger before you explain who overtook whom.
- Change a value while keeping the matching keys fixed to distinguish copying from routing.
- Inspect both terms of an improvement score, especially after an ablation.

### Try it yourself - reproduce one result

Can you get Q1 without calling the attention implementation? You only need to know how many sources each scored row can see. Then try a period of 90. What does the score go to?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# Optional check for Q1. The scored rows are 9 to 16, and row i sees i + 1 sources.
rows = np.arange(9, 17)
print("Mean attention on the designated cell", round((1 / (rows + 1)).mean(), 6))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The key runs

These runs rebuild their inputs, so edits to your earlier examples won't change the key.
Each letter and all six pairwise comparisons are checked against the answers above.

<details>
<summary>Help - how should I read this figure?</summary>

From left to right: in Q1 every scored row spreads its attention over more sources than the one before, and the score
is the mean of the bars. In Q2 compare the last bar with the dashed line, which is what you'd expect if the two losses
just added up. In Q3 the lower bar of each pair is the head that the model needs more. The fourth panel holds the
scoring position fixed, and shorter bars mean a better prediction. In the last panel each downward slope is an apparent learning gain. Compare the endpoints vertically to see whether either
loss actually improved.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

long_tokens = repeat_tokens(9, 3)
chance = prefix_score(induction_pattern(long_tokens, 9, strength=0), 9)
standard = repeat_tokens(4, 3)
late_model = pythia[143_000]
heads_out = {"none": [], "L4H1": [1], "L4H2": [2], "both": [1, 2]}
left = {
    name: count_correct(late_model, prompts, answers, without_heads([(4, head) for head in heads]))
    for name, heads in heads_out.items()
}
one_old = {
    name: [count_correct(transplant(new, old, [(4, head)]), prompts, answers, without_heads([(4, out)])) for out in (1, 2)]
    for name, head in (("old L4H1", 1), ("old L4H2", 2))
}


def quiz_losses(sequence, strength=1.0, rotation=0, scale=8.0):
    pattern = induction_pattern(sequence, 4, strength)
    logits = copy_logits(pattern, (sequence + rotation) % 4, 4, scale)
    return next_token_loss(logits, sequence)
ranking_runs = {
    "P": quiz_losses(standard, strength=0, rotation=1)[8],
    "Q": quiz_losses(standard, rotation=1, scale=2)[8],
    "R": quiz_losses(standard, scale=2)[8],
    "S": quiz_losses(standard, scale=0)[8],
}
conflict = standard.copy()
conflict[5:7] = [2, 1]
disagreement = quiz_losses(conflict)[8]
ablated = [quiz_losses(standard, strength=0, scale=k) for k in (8, 16)]
interval_runs = {
    "Q1": (chance, [0.04, 0.09, 0.13, 0.18]),
    "Q2": (left["both"], [35, 70, 105, 160]),
    "Q5": (disagreement, [0.1, 0.5, 0.9, 1.6]),
    "Q6": (icl_gain(ablated[1], 4), [0, 0.5, 2, 5]),
}
for name, (value, _) in interval_runs.items():
    print(f"{name}  {value:.6f}")
print("Q4", {name: round(float(value), 6) for name, value in ranking_runs.items()})
for k, nll in zip((8, 16), ablated, strict=True):
    print(f"Scale {k}  first {nll[:3].mean():.6f}  repeated {nll[4:7].mean():.6f}")
print("Q2", left)
print("Q3 right without L4H1, without L4H2:", one_old)
fig, axes = plt.subplots(1, 5, figsize=(20, 4))
axes[0].bar(range(9, 17), 1 / np.arange(10, 18), color="0.6")
axes[0].axhline(chance, color="C0", label="Q1 score")
axes[0].set(title="Q1 · A stripe by chance", xlabel="Scored row", ylabel="Attention on the designated cell")
axes[0].legend()
axes[1].bar(list(left), list(left.values()), color=["0.6", "C0", "C1", "C3"])
axes[1].axhline(left["L4H1"] + left["L4H2"] - left["none"], color="black", ls="--", label="if the losses added up")
axes[1].set(title="Q2 · Two heads fewer", xlabel="Heads removed", ylabel="Right (of 256)")
axes[1].legend()
for i, (name, bars) in enumerate(one_old.items()):
    axes[2].bar([3 * i, 3 * i + 1], bars, color=["C0", "C1"], label=["without L4H1", "without L4H2"] if i == 0 else None)
axes[2].set_xticks([0.5, 3.5], list(one_old))
axes[2].set(title="Q3 · One old head", ylabel="Right (of 256)")
axes[2].legend()
panels = axes[2:]
row_losses = {**ranking_runs, "Q5": disagreement}
panels[1].barh(list(row_losses), list(row_losses.values()), color=["C0", "C3", "C2", "0.6", "C1"])
panels[1].set(title="Q4, Q5 · Which token gets the write?", xlabel="Loss at position 8 (nats)")
for nll, label in zip(ablated, ("Scale 8", "Scale 16"), strict=True):
    panels[2].plot(["First", "Repeated"], [nll[:3].mean(), nll[4:7].mean()], "o-", label=label)
panels[2].set(title="Q6 · Turn up the volume", ylabel="Mean loss (nats)")
panels[2].legend()
utils.finish_figure(fig)
for number, (value, edges) in interval_runs.items():
    letter = "abcde"[sum(value >= edge for edge in edges)]
    assert quiz.questions[number].key == letter, (number, value, letter)
leads_again = [name for name, (without_1, without_2) in one_old.items() if without_2 < without_1]
assert leads_again == ["old L4H2"] and quiz.questions["Q3"].key == "d", one_old
fresh_order = Ranking.from_values(ranking_runs, eps=0.01)
assert quiz.questions["Q4"].grade(fresh_order.key_text)[0] == 6, fresh_order.key_text

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1200">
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
## Limitations

Parts 1 to 3 study a circuit with one-hot keys and values that we set by hand. They show that such a circuit is enough
for copying, not that training finds it. We don't follow the *birth* of induction heads here. Our first useful
checkpoint is step 2,000, and by then the heads exist.

About Part 4:

- **One model size and one task.** All ten runs are the same tiny model, and it copies random words. We didn't test larger models this way.
- **One head at a time.** Removing heads one by one can miss heads that stand in for each other. Q2 tests one pair.
  There may be other such pairs, or groups, that we never tried.
- **A mean is a choice too.** Removing a head means putting in its mean over 256 prompts of the same kind. Another
  replacement, such as the output on a different prompt, asks a slightly different question.
- **Rounding.** By step 143,000 some numbers inside the model of seed 1 are so large that 32-bit arithmetic shifts single
  logits by up to 0.08. We repeated the last checkpoint of all ten runs in 64 bits. The mean costs move by less than
  0.001 logits, a count moves by at most 1, and no leader changes. So don't worry if one of your counts is off by one.
  `utils.measure_head_costs` makes our table of measurements, and with `double=True` it repeats this check.

## Open questions

- Do L4H1 and L4H2 really read the notes that L2H0 writes? You could remove L2H0 from what these two heads use as keys, and leave everything else intact.
- Freeze L4H2 of seed 1 at step 96,000 and go on training. Does L4H1 still take over?
- Several heads can copy from step 2,000 on. What decides who leads: chance, or something you could read from the weights early?
- Pythia-70M has ten runs as well. Does the leader change as often there?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further Reading

- [Olsson et al.: In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) describes how induction heads appear suddenly during training, and the evidence that they drive in-context learning.
- [Biderman et al.: Pythia](https://arxiv.org/abs/2304.01373), the models and their training checkpoints (Apache 2.0).
- [van der Wal et al.: PolyPythias](https://arxiv.org/abs/2503.09543), the nine extra training runs of Part 4 (Apache 2.0).
- [Tigges et al.: LLM Circuit Analyses Are Consistent Across Training and Scale](https://arxiv.org/abs/2407.10827) follows circuits through training in larger Pythia models. Heads come and go there too, while the algorithm stays.
- [ARENA induction circuits](https://arena-chapter1-transformer-interp.streamlit.app/), where you find induction heads in a two-layer model with hooks.
'''
