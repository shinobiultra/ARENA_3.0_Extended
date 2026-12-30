# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "One word", "icon": "1-circle-fill", "subtitle": "(15%)"},
    {"title": "Every feature, every neuron", "icon": "2-circle-fill", "subtitle": "(20%)"},
    {"title": "A fair race", "icon": "3-circle-fill", "subtitle": "(25%)"},
    {"title": "Train your own", "icon": "4-circle-fill", "subtitle": "(20%)"},
    {"title": "One hop back", "icon": "5-circle-fill", "subtitle": "(10%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": ""}
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [6.4] Transcoders
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-13.png" width="350">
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
```
// This file is part of the HOOMD-blue project, released
```

How does this line go on? You'd say "under", because a licence usually comes next. GPT-2 Small agrees and gives " under" 78%.

Now take one piece out. The MLP in layer 8 writes a vector into the residual stream at every word. We replace that vector by its average over ordinary text, so the MLP still says something, but nothing about this line. " under" falls to 31%, and " by" is close behind. Part of what GPT-2 knows about licences passes through this MLP.

In [6.1] you met sparse features, units that are often easier to read than neurons. A **transcoder** is a dictionary of such features that stands in for a whole MLP. Each feature reads the MLP's input and writes into the MLP's output, so you can switch single features on in the MLP's place. The released transcoder for this MLP has 24,576 of them. Switch on just one, the loudest at this word, and " under" is back at 71%.

But the MLP is made of parts already: 3,072 neurons, and each of them also reads the input and writes into the output. So let the neurons do the feature's job. **How many neurons is one feature worth?** Three answers to keep in mind:

* **Hundreds.** A feature is spread thinly over the neurons. That's why we needed a dictionary.
* **A handful.** A feature is a small team.
* **One.** The feature is something GPT-2 already had.

Each answer says something different about what a transcoder gives you.

In this section you will:

* switch single features and single neurons on in place of an MLP, and compare what they bring back
* compare every feature of a transcoder with every neuron, using only the weights
* race features against neurons on ordinary text, with the neurons picked as well as you can
* train a transcoder, a skip transcoder and an SAE, and look for the same pattern in yours
* trace one feature back to the features that feed it

Plan for about 3 hours with the quiz. You need a GPU with FILL_GB GB free. The notebook computes for about FILL_MIN minutes and downloads 0.9 GB: GPT-2 Small, two released transcoders and some text.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [6.1] SAE Variants.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ One word

You switch single parts of an MLP on at one word and read GPT-2's next prediction.

> ##### Learning Objectives
>
> * Understand what a transcoder feature reads and writes
> * Implement a replacement for an MLP that keeps only its loudest neurons
> * Compare one feature with one neuron at 20 places

### 2️⃣ Every feature, every neuron

One small function compares all features with all neurons. You run it in both directions.

> ##### Learning Objectives
>
> * Implement a matching that asks for the same reading and the same writing
> * Use made-up neurons as a control
> * Find out what the matched neurons have in common

### 3️⃣ A fair race

You leave the single word and measure on ordinary text. Then you make the opponent of the features as strong as you can.

> ##### Learning Objectives
>
> * Implement a greedy choice of neurons
> * Compare features and neurons at equal numbers of parts
> * Test by a swap whether a matching neuron can do its feature's work

### 4️⃣ Train your own

A transcoder, a skip transcoder and an SAE, all for the same MLP.

> ##### Learning Objectives
>
> * Implement the forward pass of a transcoder with an optional skip path
> * Compare which of the three dictionaries finds the neurons

### 5️⃣ One hop back

Features of one layer feed features of the next. You compute how strongly, which is the first step towards the attribution graphs of chapter 8.

> ##### Learning Objectives
>
> * Implement virtual weights between two transcoders
> * Split a feature's input into the parts that push it up or down

### 🎯 Held-out Quiz

Five experiments you haven't seen, each one change away from something you ran.

### ☆ Bonus

New write vectors for old neurons, a published circuit, limits and further reading.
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

from __future__ import annotations

import sys
from collections import namedtuple
from pathlib import Path

import matplotlib.pyplot as plt
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

chapter = "chapter6_sparse_feature_methods"
section = "part4_transcoders"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part4_transcoders.tests as tests
import part4_transcoders.utils as utils
from part1_sae_variants.solutions import batchtopk_encode

MAIN = __name__ == "__main__"
LAYER = 8
device = "cuda" if t.cuda.is_available() else "cpu"

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

model, tokenizer = utils.load_gpt2(device)
transcoder = utils.load_released_transcoder(LAYER, device)
mlp = model.blocks[LAYER].mlp

ordinary_text = utils.load_text(tokenizer, 256).to(device)
mean_acts, mean_out = utils.mlp_averages(model, LAYER, ordinary_text)
print(f"{mlp.W_out.shape[0]:,} neurons, {transcoder.W_dec.shape[0]:,} features")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_SIZES</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ One word
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Neurons and transcoder features work the same way. Both are a pair of vectors and a switch:

| | reads the MLP's input `x` with | switch | writes into the output |
|:--|:--|:--|:--|
| neuron `i` | `W_in[:, i]` | GELU | `acts[i] * W_out[i]` |
| feature `j` | `W_enc[:, j]` | ReLU | `acts[j] * W_dec[j]` |

The MLP's output is the sum of everything its neurons write, plus a bias. The transcoder was trained so that the sum of everything its *features* write comes close to the same output, with only about 70 of the 24,576 switched on at a word.

We need two helpers. `mlp_at` returns what the MLP reads and writes at the last word of a text. `next_word_probs` runs GPT-2 with another MLP output at that word and returns the probabilities of the next word.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def mlp_at(model, tokens):
    """What the MLP reads and writes at the last word of `tokens`. Two vectors of length 768."""
    names = [f"blocks.{LAYER}.ln2.hook_normalized", f"blocks.{LAYER}.hook_mlp_out"]
    with t.no_grad():
        _, cache = model.run_with_cache(tokens[None], names_filter=names, stop_at_layer=LAYER + 1)
    return cache[names[0]][0, -1], cache[names[1]][0, -1]


def next_word_probs(model, tokens, outputs):
    """Next-word probabilities, one row for each MLP output in `outputs`, written at the last word only."""

    def write(mlp_out, hook):
        mlp_out = mlp_out.clone()
        mlp_out[:, -1] = outputs
        return mlp_out

    with t.no_grad(), model.hooks(fwd_hooks=[(f"blocks.{LAYER}.hook_mlp_out", write)]):
        return model(tokens.expand(len(outputs), -1))[:, -1].softmax(-1)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here is how to keep only the loudest features. We call a feature **loud** if the vector it writes is long: its activation times the length of its write vector. All other features are off. What remains without any feature is the transcoder's bias `b_dec`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def keep_features(x, transcoder, n):
    """The transcoder's output when only its `n` loudest features are on. `x` has shape (..., 768)."""
    acts = F.relu(x @ transcoder.W_enc + transcoder.b_enc)
    loudness = acts * transcoder.W_dec.norm(dim=-1)
    keep = loudness.topk(n, dim=-1).indices
    kept = t.zeros_like(acts).scatter(-1, keep, acts.gather(-1, keep))
    return transcoder.b_dec + kept @ transcoder.W_dec

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

licence_tokens = utils.licence_line(tokenizer).to(device)
print("..." + tokenizer.decode(licence_tokens[-26:].tolist()))

x, y = mlp_at(model, licence_tokens)
outputs = {"the real MLP": y, "its average": mean_out, "one feature": keep_features(x, transcoder, 1)}
probs = next_word_probs(model, licence_tokens, t.stack(list(outputs.values())))
utils.print_next_words(tokenizer, list(outputs), probs)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_ONE_FEATURE</pre>

</details>

One feature of 24,576 brings most of the prediction back. Now the neurons.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `keep_neurons`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Do the same for neurons, with one difference. A feature that has nothing to say is off. A neuron never is: it always writes something, and later layers count on that. So a neuron that we don't keep writes what it writes **on average**.

* `acts` are the activations of all neurons, with shape `(..., 3072)`. There can be any number of leading axes.
* `mean_acts` are their averages over ordinary text, and `mean_out` is the average output of the whole MLP, bias included.
* What a neuron has to say about this word is how far it is from its average, in either direction. Its loudness is the length of the vector that this difference writes.

Return the MLP's output when the `n` loudest neurons do what they really do and all others stay at their average. With `n=3072` this is exactly the real output.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def keep_neurons(acts, mean_acts, W_out, mean_out, n):
    """The MLP's output when only its `n` loudest neurons differ from their average. Shape (..., 768)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    difference = acts - mean_acts
    loudness = difference.abs() * W_out.norm(dim=-1)
    keep = loudness.topk(n, dim=-1).indices
    kept = t.zeros_like(difference).scatter(-1, keep, difference.gather(-1, keep))
    return mean_out + kept @ W_out
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_keep_neurons(keep_neurons)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`mean_out` already contains what every neuron writes on average. What do you have to add for a neuron that you keep?

</details>

**Make a prediction first:** you'll keep the 1, 2, 4, ... 512 loudest neurons at this word and read off the probability of " under". The one feature reached 71%. At which number do the neurons first get there?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

COUNTS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]


def neuron_ladder(tokens, word):
    """Probability of `word` when only the n loudest neurons are kept, for n in COUNTS."""
    x, y = mlp_at(model, tokens)
    acts = F.gelu(x @ mlp.W_in + mlp.b_in, approximate="tanh")
    kept = [keep_neurons(acts, mean_acts, mlp.W_out, mean_out, n) for n in COUNTS]
    rows = t.stack([y, mean_out, keep_features(x, transcoder, 1), *kept])
    column = next_word_probs(model, tokens, rows)[:, tokenizer.encode(word)[0]].tolist()
    names = ["the real MLP", "its average", "one feature"] + [f"{n} neuron{'s' * (n > 1)}" for n in COUNTS]
    print(f"Probability of {word!r}")
    for name, p in zip(names, column):
        print(f"  {name:<14}{p:5.2f}  " + "#" * round(40 * p))


neuron_ladder(licence_tokens, " under")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_LADDER_LICENCE</pre>

</details>

How many neurons did it take?

<details><summary>Answer</summary>

One. The loudest neuron on its own does at least as much as the feature. It's neuron 594 of 3,072.

</details>

Maybe that was luck at one word. The feature has a number too, 13651. In 400 passages of ordinary text we looked for the places where this MLP matters most for the next word. At 20 of them, feature 13651 was the loudest feature. The next cell shows all 20, good and bad. It keeps *only* feature 13651, then *only* neuron 594, and prints the probability of the word that GPT-2 itself likes best there.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def only_neuron(x, i):
    """The MLP's output when neuron `i` does what it really does and all others stay at their average."""
    act = F.gelu(x @ mlp.W_in[:, i] + mlp.b_in[i], approximate="tanh")
    return mean_out + (act - mean_acts[i]) * mlp.W_out[i]


def only_feature(x, j):
    return transcoder.b_dec + F.relu(x @ transcoder.W_enc[:, j] + transcoder.b_enc[j]) * transcoder.W_dec[j]


rows = []
for tokens in utils.licence_places(tokenizer):
    tokens = tokens.to(device)
    x, y = mlp_at(model, tokens)
    probs = next_word_probs(model, tokens, t.stack([y, mean_out, only_feature(x, 13651), only_neuron(x, 594)]))
    best = int(probs[0].argmax())
    rows.append((tokens, best, probs[:, best].tolist()))
utils.print_places(tokenizer, rows)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_PLACES</pre>

</details>

Compare the last two columns. What do you see?

<details><summary>Answer</summary>

They rise and fall together. Where the feature helps, the neuron helps, and where one does harm, so does the other. FILL_PLACES_SENTENCE

</details>

So is a feature just a neuron? Try a second one before you decide. Here the loudest feature is number 11011.

**Make a prediction first:** again one neuron?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

extent_tokens = utils.extent_line(tokenizer).to(device)
print("..." + tokenizer.decode(extent_tokens[-20:].tolist()))
neuron_ladder(extent_tokens, " to")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_LADDER_EXTENT</pre>

</details>

What does the loudest neuron do here, and what do the next few do?

<details><summary>Answer</summary>

FILL_EXTENT_ANSWER

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

* Neurons and transcoder features are both a reading vector, a switch and a writing vector.
* The licence feature 13651 and neuron 594 bring back about the same, at 20 places out of 20 that we didn't pick by hand.
* For the "extent" feature 11011 the loudest neuron does nothing. It takes several.

Two features, two answers. Which of them is the usual case?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Every feature, every neuron
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
You could repeat the last part for all features, but there's a faster way. If a feature does the job of one neuron, it should **read** the same direction and **write** the same direction. Both are in the weights, so no text is needed.

To compare two directions we use the cosine: 1 means the same direction, 0 means nothing in common. Two random directions with 768 numbers have a cosine close to 0.

For every feature we look for the neuron that fits best. A neuron that reads the same but writes something else doesn't fit, and neither does the reverse. So a pair is only as good as the **smaller** of its two cosines.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `closest_match`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

You get two groups of parts, for example features and neurons. Each part is one row of its group's `read` matrix and the same row of its `write` matrix, with 768 numbers each.

For every row of group A, find the row of group B whose smaller cosine (reading or writing) is largest. Return three tensors with one entry per row of A: the index of the partner, the cosine of the reading vectors and the cosine of the writing vectors.

Go through group A in pieces of `chunk` rows. All pairs at once would be 75 million cosines, twice.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def closest_match(read_a, write_a, read_b, write_b, chunk=2048):
    """For each row of A its best partner in B, with the cosines of the reading and of the writing vectors."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    read_a, write_a, read_b, write_b = (F.normalize(v, dim=-1) for v in (read_a, write_a, read_b, write_b))
    partners, reading, writing = [], [], []
    for start in range(0, len(read_a), chunk):
        read_cos = read_a[start : start + chunk] @ read_b.T
        write_cos = write_a[start : start + chunk] @ write_b.T
        partner = t.minimum(read_cos, write_cos).argmax(dim=1, keepdim=True)
        partners.append(partner[:, 0])
        reading.append(read_cos.gather(1, partner)[:, 0])
        writing.append(write_cos.gather(1, partner)[:, 0])
    return t.cat(partners), t.cat(reading), t.cat(writing)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_closest_match(closest_match)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

After normalising, one matrix product gives all cosines between two groups. How do you combine the two matrices *before* you choose the partner?

</details>

Many features almost never fire, and a few fire nearly all the time. We only look at those that fire on 0.01% to 10% of the words in 100 passages.

Is a cosine of 0.3 a lot? For that we need neurons that can't have anything to do with the features. We make some up: in each of the 768 dimensions we shuffle the numbers among the neurons, the same way for reading and writing. The made-up neurons use the same numbers, but no real neuron is left.

**Make a prediction first:** every feature becomes a dot, with the cosine of the reading vectors on the x-axis and of the writing vectors on the y-axis. Your licence feature will be in the top right corner. Where are the other 18,551: around it, near zero, or spread out in between? Sketch it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

fires = utils.firing_rate(model, LAYER, transcoder, utils.load_text(tokenizer, 100, skip=7600).to(device))
live = ((fires > 1e-4) & (fires < 0.1)).nonzero()[:, 0]
features = transcoder.W_enc.T[live], transcoder.W_dec[live]
neurons = mlp.W_in.T, mlp.W_out
made_up = utils.make_up_neurons(*neurons)

feature_match = closest_match(*features, *neurons)
utils.plot_knots(
    [("features, each next to its closest neuron", feature_match, closest_match(*features, *made_up))],
    marks=[{"your licence feature": live.tolist().index(13651), "your 'extent' feature": live.tolist().index(11011)}],
)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/6.4_features_next_to_neurons.png" width="620">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
What are the two groups?

<details><summary>Answer</summary>

There's a big cloud around 0.25 and a tight knot in the corner. Hardly anything lies in between: only 4% of the features have a smaller cosine between 0.4 and 0.7. So it doesn't matter much where we draw the line. We draw it at 0.7 and say that a feature above it has a **twin** (our word, not a term from the literature).

13% of the features have a twin. They read and write like one single neuron. The other 87% are like no neuron, although even they are closer to a real neuron than to a made-up one.

</details>

Now turn the question round. Take each *neuron* and look for the feature that fits it best.

**Make a prediction first:** for what share of the 3,072 neurons is there a feature that reads and writes like it? Below 13%, about 13%, or far above?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

neuron_match = closest_match(*neurons, *features)
made_up_match = closest_match(*made_up, *features)
utils.plot_knots(
    [
        ("features, each next to its closest neuron", feature_match, closest_match(*features, *made_up)),
        ("neurons, each next to its closest feature", neuron_match, made_up_match),
    ],
    marks=[
        {"your licence feature": live.tolist().index(13651), "your 'extent' feature": live.tolist().index(11011)},
        {"neuron 594": 594},
    ],
    title="Most features are like no neuron. Most neurons are like some feature.",
)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/6.4_two_knots.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
How can both be true, 13% and 69%?

<details><summary>Answer</summary>

There are six times as many of these features as neurons. 2,414 features have a twin, and between them they cover 2,128 of the 3,072 neurons. The transcoder has found most neurons again, and then it has filled 16,138 more places with something else.

Nobody told it to look for neurons. It only saw the MLP's inputs and outputs.

</details>

We are not the first to see this. Shabalin and Piotrowski found the same in transcoders for Gemma, Qwen and Llama models, and called such features [neurons in disguise](https://arxiv.org/abs/2610.24521) (October 2026). You've just rebuilt their main finding on GPT-2. The rest of this lesson asks how far it goes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - why these neurons?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

No code here. 944 neurons have no twin. What makes the transcoder copy one neuron and not another?

Put yourself in its place during training. It wants to rebuild the MLP's output, but it pays for every feature it switches on. A copy of a neuron is on whenever that neuron has something to say.

**Make a prediction first:** we sort the neurons by two properties, how **often** they're on (activation above 0) and how **strong** they are when they're on (length of what they write). Which of the four corners will have the most twins, and which the fewest?

<details><summary>Hint</summary>

What does the copy of a neuron cost that is on at every second word? What does it bring each time?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

has_twin = t.minimum(neuron_match[1], neuron_match[2]) > 0.7
how_often, how_strong = utils.neuron_habits(model, LAYER, ordinary_text)
utils.print_habits(how_often, how_strong, has_twin)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_HABITS</pre>

</details>

<details><summary>Answer</summary>

The rare and strong neurons are copied almost without exception. Such a neuron is a bargain: the copy is seldom on, and when it is, it explains a lot. A neuron that whispers at every second word costs a place each time and brings little.

This fits, but it doesn't prove that rarity and strength are the *reason*. For that you'd have to change a neuron's habits and train a new transcoder. Your licence neuron 594 is a typical rare and strong one.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

* A match needs the same reading *and* the same writing, so a pair is as good as its smaller cosine.
* 13% of the features read and write like one neuron. Seen from the other side, 69% of the neurons have such a feature.
* Made-up neurons with the same numbers never match.
* Neurons that are rarely on and strong when they are get copied most.

All of this is about *directions*. Whether a twin also does the work of its neuron is another question, and the next part tests it.
'''
