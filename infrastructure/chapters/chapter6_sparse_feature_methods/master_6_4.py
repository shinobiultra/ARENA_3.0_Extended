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

In [6.1] you met sparse features, units that are often easier to read than neurons. A **transcoder** is a dictionary of such features that stands in for a whole MLP. Each feature reads the MLP's input and writes into the MLP's output, so you can switch single features on in the MLP's place. The released transcoder for this MLP
has 24,576 of them. Switch on just one, the loudest at this word, and " under" is back at 71%.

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

Plan for about 3½ hours with the quiz, without the Bonus. You need a GPU with 8 GB free. The notebook computes for about 5 minutes and downloads 0.9 GB: GPT-2 Small, two released transcoders and some text.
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
> * Check a first impression at 20 places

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
> * Compare how the three dictionaries find neurons, by a number and by a picture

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

<pre style="white-space: pre-wrap">3,072 neurons, 24,576 features</pre>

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

def keep_features(x, transcoder, n=None):
    """The transcoder's output when only its `n` loudest features are on (None: all). `x` has shape (..., 768)."""
    acts = F.relu(x @ transcoder.W_enc + transcoder.b_enc)
    if n is None:
        return transcoder.b_dec + acts @ transcoder.W_dec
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

<pre style="white-space: pre-wrap">...-2019 The Regents of the University of Michigan
// This file is part of the HOOMD-blue project, released
the real MLP  ' under' 0.78   ' by' 0.04   ' on' 0.03   ' in' 0.02
its average   ' under' 0.31   ' by' 0.24   ' on' 0.07   ' in' 0.06
one feature   ' under' 0.71   ' by' 0.09   '\n' 0.03   ' in' 0.03</pre>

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

<pre style="white-space: pre-wrap">Probability of ' under'
  the real MLP   0.78  ###############################
  its average    0.31  ############
  one feature    0.71  ############################
  1 neuron       0.82  #################################
  2 neurons      0.84  ##################################
  4 neurons      0.82  #################################
  8 neurons      0.75  ##############################
  16 neurons     0.60  ########################
  32 neurons     0.56  #######################
  64 neurons     0.77  ###############################
  128 neurons    0.71  ############################
  256 neurons    0.83  #################################
  512 neurons    0.82  #################################</pre>

</details>

How many neurons did it take?

<details><summary>Answer</summary>

One. The loudest neuron on its own does at least as much as the feature. It's neuron 594 of 3,072.

</details>

Maybe that was luck at one word. The feature has a number too, 13651. In 400 passages of ordinary text we looked for the places where GPT-2's prediction moves most when this MLP says only its average, for better or worse. At 20 of them, feature 13651 was the loudest feature. The next cell shows all 20, good and bad. (The line
you know is one of them.) It keeps *only* feature 13651, then *only* neuron 594, and
prints the probability of the word that GPT-2 itself likes best there.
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

<pre style="white-space: pre-wrap">text up to here                             best next word    real  average  feature  neuron
file was produced from images generously    ' provided'       0.44     0.59     0.53    0.53
 developers // Distributed under the MIT    ' license'        0.36     0.83     0.87    0.86
* This source code is licensed under the    ' Apache'         0.52     0.19     0.20    0.18
is source code is licensed under the MIT    ' License'        0.48     0.16     0.16    0.14
 *  * This source file is subject to the    ' terms'          0.44     0.15     0.23    0.25
 Public License version 3 (GPLv3)  * For    ' more'           0.20     0.10     0.07    0.05
pl-3.0.txt  * files that are distributed    ' with'           0.88     0.22     0.28    0.28
at are distributed with this source code    ' under'          0.43     0.06     0.21    0.22
Dimov // //  Distributed under the Boost    ' Software'       0.94     0.37     0.58    0.63
//  Distributed under the Boost Software    ' License'        0.98     0.45     0.31    0.25
ution and use in source and binary forms    ','               1.00     0.01     0.01    0.02
ms, with or without  * modification, are    ' permitted'      1.00     0.42     0.74    0.71
* but WITHOUT ANY WARRANTY; without even    ' the'            1.00     0.07     0.08    0.09
ts of the University of Michigan // This    ' program'        0.45     0.36     0.34    0.37
 of Michigan // This file is part of the    ' Reg'            0.08     0.27     0.18    0.18
part of the HOOMD-blue project, released    ' under'          0.78     0.31     0.71    0.82
19 The MediaPipe Authors. // // Licensed    ' under'          0.96     0.64     0.80    0.81
le is part of GCC.  GCC is free software    ';'               0.52     0.10     0.17    0.24
 in the hope that it will be useful, but    ' WITHOUT'        0.97     0.28     0.52    0.50
e Notes: This ebook is licensed for your    ' personal'       0.48     0.10     0.12    0.11</pre>

</details>

Compare the last two columns. What do you see?

<details><summary>Answer</summary>

They rise and fall together. On every line the two end within 0.11 of each other, whether they bring the word back (" under"), hardly move it (" Apache") or make it worse (" License" after "Boost Software"). At about half of the places neither of them brings much back. One part is only one part.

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

<pre style="white-space: pre-wrap">... colorectal cancer (PCCRC) in Veterans; 2) determine whether and the extent
Probability of ' to'
  the real MLP   0.68  ###########################
  its average    0.18  #######
  one feature    0.50  ####################
  1 neuron       0.18  #######
  2 neurons      0.39  ################
  4 neurons      0.46  ##################
  8 neurons      0.40  ################
  16 neurons     0.38  ###############
  32 neurons     0.66  ###########################
  64 neurons     0.60  ########################
  128 neurons    0.73  #############################
  256 neurons    0.65  ##########################
  512 neurons    0.67  ###########################</pre>

</details>

What does the loudest neuron do here, and what do the next few do?

<details><summary>Answer</summary>

On its own, the loudest neuron does nothing: 0.18, the same as the average MLP. Two bring 0.39 and four 0.46, close to the 0.50 of the feature. It takes 32 to pass it. The curve isn't smooth. With 8 or 16 neurons it goes down again, because some loud neurons push the other way.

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
<img src="media/transcoder_features_next_to_neurons.png" width="620">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
What are the two groups?

<details><summary>Answer</summary>

There's a big cloud around 0.25 and a tight knot in the corner. Hardly anything lies in between: only 4% of the features have a smaller cosine between 0.4 and 0.7. So it doesn't matter much where we draw the line.

13% of these features lie above it. (That's 13% of the 18,552 that fire often enough, not of all 24,576.) They read and write like one single neuron. The other 87% are like no neuron, although most of them are still closer to a real neuron than to a made-up one.

</details>

From now on we say that a feature has a **twin** if there's a neuron with both cosines above 0.7, and we call that neuron its twin as well. (That's our word, not a term from the literature.)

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
)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/transcoder_two_knots.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
How can both be true, 13% and 69%?

<details><summary>Answer</summary>

There are six times as many of these features as neurons. 2,414 features have a twin, and between them they cover 2,128 of the 3,072 neurons. The transcoder has found most neurons again. The other 16,138 of its features are something else.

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

<pre style="white-space: pre-wrap">neurons with a twin               weak          medium          strong
rarely on                    85% of 71      93% of 271      99% of 682
sometimes on                58% of 385      79% of 408      93% of 231
often on                    32% of 568      39% of 345      57% of 111</pre>

</details>

<details><summary>Answer</summary>

The rare and strong neurons are copied almost without exception. Such a neuron is a bargain: the copy is seldom on, and when it is, it explains a lot. If a neuron whispers at every second word, its copy has to be switched on each time and brings little.

This fits, but it doesn't prove that rarity and strength are the *reason*. For that you'd have to change a neuron's habits and train a new transcoder. Your licence neuron 594 is one of the rare and strong ones: it's on at 4% of the words, and only 27 of the 3,072 neurons are stronger.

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ A fair race
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
One feature at one word is an anecdote. Now we keep `n` parts at **every** word of 64 passages and ask how much of GPT-2's prediction survives.

We need a ruler. At every word GPT-2 predicts a distribution over the next word. If we change the MLP, the prediction moves, and the **KL divergence** says how far it moved, in nats. It's 0 if nothing changed. We use it as a share:

$$\text{share kept} = 1 - \frac{\text{mean KL with the changed MLP}}{\text{mean KL with the MLP at its average}}$$

So 1 is the real MLP, and 0 is an MLP that says the same at every word. `text.kl_share(outputs)` computes it. `outputs` has one row for every word in `text.x`. The first token of each passage isn't among them, because the transcoder wasn't trained on it. It always keeps its real output.

<details><summary>Why do we divide two means, and not take the mean of the ratios?</summary>

At many words the MLP hardly matters, and the KL in the denominator is almost 0. A ratio there can be anything, and a few such words would decide the mean.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

text = utils.Replay(model, LAYER, utils.load_text(tokenizer, 64, skip=6400).to(device), mean_out)
print(f"{len(text.x):,} words")
print(f"the real MLP: {text.kl_share(text.y):.2f}")
print(f"its average:  {text.kl_share(mean_out.expand_as(text.y)):.2f}")
print(f"all features: {text.kl_share(keep_features(text.x, transcoder)):.2f}")
print(f"no feature:   {text.kl_share(transcoder.b_dec.expand_as(text.y)):.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">8,128 words
the real MLP: 1.00
its average:  0.00
all features: 0.69
no feature:   -0.05</pre>

</details>

The transcoder isn't perfect. Even with all its features on, some of the prediction gets lost. With none of them, only its bias is left, and that's worth about as little as the average MLP. So features and neurons start from nearly the same point.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `race`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write the whole comparison. For every `n` in `counts`, compute the share kept by

* `"loudest features"`: the `n` loudest features at each word,
* `"loudest neurons"`: the `n` loudest neurons at each word,
* `"random neurons"`: `n` neurons drawn at random, new ones for each word. This is the control: does it matter at all which neurons we keep?

Return a dictionary with these three names. Each value is a list with one share for each entry of `counts`. Use `keep_features`, `keep_neurons` and `text.kl_share`. The random neurons get the same treatment as the loudest ones: they do what they really do, and the others stay at their average. Draw them with PyTorch's own
random numbers (`t.rand`, `t.rand_like`), so that `t.manual_seed` decides the result.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def race(text, counts, transcoder, mlp, mean_acts, mean_out):
    """Share of GPT-2's prediction kept by n loud features, n loud neurons and n random neurons."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    acts = F.gelu(text.x @ mlp.W_in + mlp.b_in, approximate="tanh")
    shares = {"loudest features": [], "loudest neurons": [], "random neurons": []}
    for n in counts:
        shares["loudest features"].append(text.kl_share(keep_features(text.x, transcoder, n)))
        shares["loudest neurons"].append(text.kl_share(keep_neurons(acts, mean_acts, mlp.W_out, mean_out, n)))
        drawn = t.rand_like(acts).topk(n, dim=-1).indices
        difference = t.zeros_like(acts).scatter(-1, drawn, (acts - mean_acts).gather(-1, drawn))
        shares["random neurons"].append(text.kl_share(mean_out + difference @ mlp.W_out))
    return shares
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_race(race)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

If every number in a row is random, what do the positions of the `n` largest ones give you?

</details>

**Make a prediction first:** how many of the loudest neurons do as much as the 32 loudest features?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

t.manual_seed(0)
shares = race(text, COUNTS, transcoder, mlp, mean_acts, mean_out)
utils.print_shares(COUNTS, shares)
level = shares["loudest features"][COUNTS.index(32)]
print(f"\n32 features keep {level:.2f}. Read across, that's {utils.read_across(COUNTS, shares['loudest neurons'], level)} of the loudest neurons.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">parts kept                1      2      4      8     16     32     64    128    256    512
loudest features       0.19   0.29   0.40   0.50   0.58   0.65   0.69   0.69   0.69   0.69
loudest neurons        0.01   0.10   0.19   0.28   0.36   0.46   0.55   0.64   0.72   0.81
random neurons         0.00  -0.00   0.00   0.00   0.00   0.01   0.01   0.02   0.03   0.08

32 features keep 0.65. Read across, that's 147 of the loudest neurons.</pre>

</details>

What headline does this table suggest? Would you publish it?

<details><summary>Answer</summary>

"32 features do the work of about 150 neurons." It would make a fine headline, but don't publish it yet. You compared the features with neurons that were picked by one simple rule. A better rule might need far fewer. Before you say that neurons are bad at something, give them the best chance you can.

</details>

Why could the loudest neurons be a poor choice? They all shout at once. If three of them write nearly the same vector, the second and third add little. If several push too far in one direction, it takes others to push back, and those may be quiet. A better rule looks at what is still **missing**.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `pick_best`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Build the output up one neuron at a time, for all words in parallel.

* `target` is what we want to rebuild, with shape `(words, 768)`: the MLP's real output minus its average.
* `amounts` has shape `(words, neurons)`: each neuron's activation minus its average. Neuron `i` can add `amounts[w, i] * W_out[i]` at word `w`, all of it or nothing.

Don't store a vector for every neuron at every word. That's 768 numbers for each of `words × neurons`, and memory won't hold it. The formula below needs only one number for each.

Do `n` times: for each word, find the neuron that makes the squared distance between the target and the sum so far shrink the most, and add it. Use every neuron at most once per word. If no neuron makes the distance smaller at some word, add nothing there. Return the sum, with shape `(words, 768)`.

The shrinking has a closed form. With $m$ for what is still missing and $v$ for the vector a neuron would add:

$$\|m\|^2 - \|m - v\|^2 = 2\, m \cdot v - \|v\|^2$$
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def pick_best(target, amounts, W_out, n):
    """Greedy: n times, add the neuron that brings the sum closest to the target. Returns the sum."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    missing, left = target.clone(), amounts.clone()
    squared_length = W_out.pow(2).sum(-1)
    words = t.arange(len(target), device=target.device)
    for _ in range(n):
        gain = 2 * left * (missing @ W_out.T) - left.pow(2) * squared_length
        best_gain, best = gain.max(dim=-1)
        amount = left[words, best] * (best_gain > 0)
        missing -= amount[:, None] * W_out[best]
        left[words, best] = 0
    return target - missing
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_pick_best(pick_best)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`missing @ W_out.T` gives $m \cdot w_i$ for all neurons at once. How do you get from $w_i$ to the vector $v$ that the neuron would really add? And what has to change after each step?

</details>

**Make a prediction first:** about how many well-picked neurons do as much as the 32 loudest features? More than the loudest ones needed, half as many, or far fewer?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

acts = F.gelu(text.x @ mlp.W_in + mlp.b_in, approximate="tanh")
amounts, target = acts - mean_acts, text.y - mean_out
FEWER = COUNTS[:8]
shares["well-picked neurons"] = [
    text.kl_share(mean_out + utils.in_pieces(pick_best, target, amounts, W_out=mlp.W_out, n=n)) for n in tqdm(FEWER)
]
needed = {name: utils.read_across(COUNTS, shares[name], level) for name in ("loudest neurons", "well-picked neurons")}
print(needed)
utils.plot_race(COUNTS, shares, level, needed)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/transcoder_race.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
What happened to the headline?

<details><summary>Answer</summary>

It shrank from about 150 neurons to about 40, only because you made the opponent stronger. The features didn't change at all. We went through the same thing when we planned this lesson: our first version was going to say that 32 neurons are worse than no MLP.

A result against a weak baseline mostly tells you about the baseline.

</details>

`pick_best` isn't free, though. It looks at the MLP's real output to choose, so you have to run the whole MLP first. The loudest features are found without looking.

The number also depends on where you look. In earlier runs of ours, which aren't in this notebook, we measured layer 10 too. There 32 features equal about 65 of the loudest neurons and about 37 well-picked ones.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Can a neuron stand in for its twin?

Twins point the same way. That doesn't mean they do the same work: a feature has its own switch, and it could turn on at other words than its neuron, or more softly. In [1.2] you found induction heads by their pattern and then removed them to see whether they matter. Here the matching was the pattern, and the test is a swap:
take the twins out of the transcoder and put the real neurons in their place.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `swap_twins`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Start from the `n` loudest features at each word, as in `keep_features`. Then replace those that have a twin.

* `twin_of` has one entry for each feature: the number of its neuron, or -1 if it has none.
* A feature without a twin writes what it always writes.
* A feature with a twin writes nothing. Instead, its neuron writes `activation * W_out`, with the neuron's own activation.
* Two of the loud features can have the same neuron. There's only one such neuron in GPT-2, so it writes once per word.
* A feature that is off isn't replaced. That happens when fewer than `n` features are on.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def swap_twins(x, transcoder, twin_of, mlp, n=32):
    """The output of the n loudest features, with every twin among them replaced by its real neuron."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    acts = F.relu(x @ transcoder.W_enc + transcoder.b_enc)
    loudest = (acts * transcoder.W_dec.norm(dim=-1)).topk(n, dim=-1).indices
    amount, neuron = acts.gather(-1, loudest), twin_of[loudest]
    swapped = (neuron >= 0) & (amount > 0)
    stay = t.zeros_like(acts).scatter(-1, loudest, amount * ~swapped)

    neuron_acts = F.gelu(x @ mlp.W_in + mlp.b_in, approximate="tanh")
    switched_on = t.zeros_like(neuron_acts).scatter_reduce(-1, neuron.clamp_min(0), swapped.to(x.dtype), "amax")
    return transcoder.b_dec + stay @ transcoder.W_dec + (neuron_acts * switched_on) @ mlp.W_out
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_swap_twins(swap_twins)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Build a table with one column per neuron that is 1 where the neuron should write. What happens to a cell that is set to 1 twice?

</details>

**Make a prediction first:** 13% of the features have a twin. What share of the 32 *loudest* features at a word have one: fewer, about as many, or more?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

partner, reading, writing = closest_match(transcoder.W_enc.T, transcoder.W_dec, *neurons)
partner = partner.long()  # we use it as an index
is_twin = t.minimum(reading, writing) > 0.7
text_acts = F.relu(text.x @ transcoder.W_enc + transcoder.b_enc)
loudest = (text_acts * transcoder.W_dec.norm(dim=-1)).topk(32).indices
switched_on = (text_acts > 0).float().sum(0)

print(f"{float(is_twin[loudest].float().mean()):.0%} of the 32 loudest features at a word have a twin")
print(f"{float(switched_on[is_twin].sum() / switched_on.sum()):.0%} of all features that are on at a word have one")
print(f"a feature with a twin is on at {float(fires[live][is_twin[live]].mean()):.2%} of the words, one without at {float(fires[live][~is_twin[live]].mean()):.2%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">62% of the 32 loudest features at a word have a twin
67% of all features that are on at a word have one
a feature with a twin is on at 1.89% of the words, one without at 0.14%</pre>

</details>

Did you expect that?

<details><summary>Answer</summary>

It's far more than 13%, because features with a twin are on far more often. That already explains it: among *all* features that are on at a word, 67% have a twin, even a bit more than among the 32 loudest. Being loud adds nothing.

(Often is meant compared with other *features*. Compared with other *neurons*, the copied ones are on rarely. And the 32 loudest come from all 24,576 features, not only from those in the figure.)

</details>

So at a typical word, most of the features that are on read and write like a neuron. Do they also *do* what their neurons do?

We compare five versions of the 32 loudest features: all as they are, the twins swapped for their neurons, the twins taken out with nothing in their place, and the same two for the *others*, where we swap each feature for the neuron that is closest to it. That's the control.

**Make a prediction first:** taking the twins out will hurt. How much of that damage do the neurons repair: nothing, about half, or nearly everything? And in the control?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

twin_of = t.where(is_twin, partner, -1)
closest_of_others = t.where(is_twin, -1, partner)


def without(group, n=32):
    """The n loudest features, minus those in `group`."""
    acts = F.relu(text.x @ transcoder.W_enc + transcoder.b_enc)
    keep = (acts * transcoder.W_dec.norm(dim=-1)).topk(n, dim=-1).indices
    kept = t.zeros_like(acts).scatter(-1, keep, acts.gather(-1, keep))
    return transcoder.b_dec + (kept * ~group) @ transcoder.W_dec


swap = {
    "all 32": text.kl_share(keep_features(text.x, transcoder, 32)),
    "twins swapped": text.kl_share(swap_twins(text.x, transcoder, twin_of, mlp)),
    "twins out": text.kl_share(without(is_twin)),
    "others swapped": text.kl_share(swap_twins(text.x, transcoder, closest_of_others, mlp)),
    "others out": text.kl_share(without(~is_twin)),
}
for name, share in swap.items():
    print(f"{name:<16}{share:6.3f}")
for group in ("twins", "others"):
    repaired = (swap[f"{group} swapped"] - swap[f"{group} out"]) / (swap["all 32"] - swap[f"{group} out"])
    print(f"the neurons repair {repaired:.0%} of the damage from taking out the {group}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">all 32           0.655
twins swapped    0.597
twins out        0.368
others swapped   0.341
others out       0.368
the neurons repair 80% of the damage from taking out the twins
the neurons repair -10% of the damage from taking out the others</pre>

</details>

<details><summary>What does this say?</summary>

The neurons repair most of the damage for the twins. In the control they do harm, so the match matters. That "twins out" and "others out" give the same number here is a coincidence. On other samples of text they differed by 0.01 to 0.02.

</details>

Why isn't the repair complete? There are two candidates. The directions of a pair are close, but not equal: at a cosine of 0.95, about 30% of a vector's length points elsewhere. And the two can have different switches: *when* they're on, and how strongly. The second one you can see. Look at two pairs. The first is your licence
feature and neuron 594. The second is a typical pair, the one in the middle if you sort all pairs by how much the feature writes compared with its neuron.

**Make a prediction first:** each dot is one word, with the length of what the neuron writes on the x-axis and of what the feature writes on the y-axis. (Below zero, GELU lets a little through. We draw that as 0.) If a twin had the switch of its neuron, all dots would lie on the diagonal. Where will they lie?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

other_x, other_y = (v.float() for v in utils.inputs_and_outputs(model, LAYER, utils.load_text(tokenizer, 100, skip=7600).to(device)))

twins = live[is_twin[live]]
feature_writes = F.relu(other_x @ transcoder.W_enc[:, twins] + transcoder.b_enc[twins]) * transcoder.W_dec[twins].norm(dim=-1)
neuron_acts = F.gelu(other_x @ mlp.W_in + mlp.b_in, approximate="tanh")
neuron_writes = (neuron_acts.clamp_min(0) * mlp.W_out.norm(dim=-1))[:, partner[twins]]

ratio = t.where(feature_writes > 0, feature_writes / neuron_writes.clamp_min(1e-6), t.nan).nanmedian(dim=0).values
typical = int(ratio.argsort()[len(ratio) // 2])
licence = twins.tolist().index(13651)
print(f"{'':<24}{'neuron on':>10}{'feature on':>12}{'when on, it writes':>20}")
for name, i in (("licence pair", licence), ("typical pair", typical)):
    print(f"{name:<24}{float((neuron_writes[:, i] > 0).float().mean()):>10.0%}{float((feature_writes[:, i] > 0).float().mean()):>12.0%}{float(ratio[i]):>14.2f} times")
print(f"The licence pair is number {int((ratio > ratio[licence]).sum()) + 1} of {len(ratio):,} pairs by the last column.")

titles = ["Your licence feature and neuron 594", f"A typical pair: feature {int(twins[typical])}, neuron {int(partner[twins[typical]])}"]
utils.plot_switches({title: (neuron_writes[:, i], feature_writes[:, i]) for title, i in zip(titles, (licence, typical))})
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/transcoder_two_switches.png" width="850">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Are twins neurons, then?

<details><summary>Answer</summary>

They're good copies, but no replacement. A twin has the directions of its neuron and its own switch. It turns on later, and when it's on, it writes less. In a typical pair it's only about 30% as much, at the words where the feature is on at all. Your licence pair is one of the best there are, with 70%, so don't take it for the usual case.

This can explain a part of what the swap costs. How much of it comes from the switches and how much from the directions, we haven't separated.

Before our first run we had written down that the swap may cost at most 0.05. On three other samples of text it cost 0.054, 0.056 and 0.060, and here it's 0.058. That's a narrow miss, but a miss. So we say that a twin *reads and writes like* a neuron, and not that it *is* one.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## So how many neurons is one feature worth?

Now you can answer the question for more than two features. Your 20 licence places come from a larger set. In 400 passages there are 21,302 words of at least three letters, away from the edges of the passage. We took the 2% of them where averaging the MLP moves GPT-2's prediction most, 426 places.

At each place the next cell switches on the loudest feature and measures how much of the prediction it brings back: 0 is the average MLP, 1 the real one. Then it goes up your ladder of 1, 2, 4, ... neurons to the first step that does at least as much. It does this twice, because you know by now that the loudest neurons are a
weak opponent: once with the loudest neurons, and once with those that `pick_best` chooses.

**Make a prediction first:** you'll get two panels, one for features with a twin and one for the others. From left to right, the feature brings back more and more. Upwards, it takes more and more neurons. Sketch both panels.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

texts = [tokens.to(device) for tokens in utils.important_places(tokenizer)]
x_there, y_there = (t.stack(rows) for rows in zip(*(mlp_at(model, tokens) for tokens in texts)))
acts_there = F.gelu(x_there @ mlp.W_in + mlp.b_in, approximate="tanh")
loudest_neuron = ((acts_there - mean_acts).abs() * mlp.W_out.norm(dim=-1)).argmax(-1)
loudest_feature = (F.relu(x_there @ transcoder.W_enc + transcoder.b_enc) * transcoder.W_dec.norm(dim=-1)).argmax(-1)

one_feature = keep_features(x_there, transcoder, 1)
by_loudness = [keep_neurons(acts_there, mean_acts, mlp.W_out, mean_out, n) for n in COUNTS]
well_picked = [mean_out + pick_best(y_there - mean_out, acts_there - mean_acts, mlp.W_out, n) for n in tqdm(COUNTS)]


def first_step(kl_neurons, kl_feature):
    """The first step in COUNTS at which the neurons do at least as much as the feature. None if none do."""
    return next((n for n, kl in zip(COUNTS, kl_neurons) if kl <= kl_feature), None)


places = []
for i, tokens in enumerate(tqdm(texts)):
    outputs = [y_there[i], mean_out, one_feature[i], *(out[i] for out in by_loudness), *(out[i] for out in well_picked)]
    log_probs = next_word_probs(model, tokens, t.stack([out.float() for out in outputs])).log()
    kl = (log_probs[0].exp() * (log_probs[0] - log_probs)).sum(-1).tolist()
    feature = int(loudest_feature[i])
    places.append(
        dict(
            feature=feature,
            twin=bool(is_twin[feature]),
            share=1 - kl[2] / kl[1],
            loudest=first_step(kl[3 : 3 + len(COUNTS)], kl[2]),
            picked=first_step(kl[3 + len(COUNTS) :], kl[2]),
            is_the_twin=bool(partner[feature] == loudest_neuron[i]),
        )
    )
utils.plot_needs(COUNTS, places)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/transcoder_neurons_needed.png" width="1100">
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.print_needs(COUNTS, places)
print("\nWithout the places of the licence feature")
utils.print_needs(COUNTS, [place for place in places if place["feature"] != 13651])
with_twin = [place for place in places if place["twin"]]
print(f"\nThe loudest neuron is the twin itself at {sum(place['is_the_twin'] for place in with_twin)} of {len(with_twin)} places.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">the feature brings back                below 0.1    0.1 to 0.3    0.3 to 0.5   0.5 or more
with a twin, places                           32            24            13            23
  median, loudest neurons                      1             1             1             1
  one is enough, loudest neurons             59%           71%           85%           74%
  median, well-picked neurons                  1             1             1             1
  one is enough, well-picked neurons           72%           79%           77%           78%
without, places                               68            89            91            86
  median, loudest neurons                      1             2             4            16
  one is enough, loudest neurons             69%           38%           23%           17%
  median, well-picked neurons                  1             1             4            16
  one is enough, well-picked neurons           85%           51%           27%           21%

Without the places of the licence feature
the feature brings back                below 0.1    0.1 to 0.3    0.3 to 0.5   0.5 or more
with a twin, places                           25            20            10            17
  median, loudest neurons                      1             1             1             1
  one is enough, loudest neurons             64%           70%           90%           88%
  median, well-picked neurons                  1             1             1             1
  one is enough, well-picked neurons           76%           85%           80%           94%
without, places                               68            89            91            86
  median, loudest neurons                      1             2             4            16
  one is enough, loudest neurons             69%           38%           23%           17%
  median, well-picked neurons                  1             1             4            16
  one is enough, well-picked neurons           85%           51%           27%           21%

The loudest neuron is the twin itself at 65 of 92 places.</pre>

</details>

What's your answer to the question in the introduction?

<details><summary>Answer</summary>

**One, if it has a twin. If not, as many as it has to say.**

With a twin, the median is one neuron in every column. Without one it climbs to 16.

That it climbs isn't a surprise by itself: whoever does more is harder to match. So compare the same column in both panels. In the last one, the feature brings back at least half of the prediction. With a twin, one neuron does as much at 74% of the places (only 23 of them, though). Without a twin, that happens at 17% of 86.

Does it hold against the stronger opponent? Yes. With well-picked neurons the medians hardly move: still 1 in every column with a twin, and 1, 1, 4 and 16 without. (Fewer places need more than one neuron, but not many.)

What the figure doesn't say:

* The one neuron is simply the loudest at that word. Often it's the twin, but not always.
* The ladder has steps, so "16" only means that 8 weren't enough and 16 were.
* We picked places where this MLP matters a lot. 20 of the 426 belong to your licence feature. Without them, the picture stays the same.
* In the first column the feature brings back little, or even does harm. There it's easy to match.

And a last twist: these neurons read what GPT-2 made them read, and write what GPT-2 made them write. What if they could write something new? Then the 32 loudest neurons nearly catch up with the 32 features, 0.64 against 0.65. You can try it in the Bonus.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Type a sentence and look at its last word. Which of its loudest features have a twin? Can you find a word where all of the top five do, or none?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sentence = "The Eiffel Tower is in the city of"

tokens = t.tensor([tokenizer.bos_token_id, *tokenizer.encode(sentence)], device=device)
x, y = mlp_at(model, tokens)
loud = (F.relu(x @ transcoder.W_enc + transcoder.b_enc) * transcoder.W_dec.norm(dim=-1)).topk(8)
for length, feature in zip(loud.values.tolist(), loud.indices.tolist()):
    print(f"feature {feature:>6}  writes {length:5.2f}  " + (f"twin of neuron {int(partner[feature])}" if is_twin[feature] else "no twin"))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

* 32 features do as much as about 150 of the loudest neurons, but only about 40 well-picked ones. A strong baseline can shrink a headline.
* The real neurons repair about 80% of the damage when their twins are taken out. For features without a twin, the closest neuron does harm.
* A twin has the directions of its neuron, but its own switch. Typically it writes about 30% as much.
* One feature is worth about one neuron if it has a twin. If not, the more it does, the more neurons it takes, also when they are picked well.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Train your own
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
So far you've studied a transcoder that somebody else trained. Would yours find neurons too, from a random start? And is it something about transcoders, or does any sparse dictionary do it?

You'll train three dictionaries for the same MLP. Each has 6,144 features and may use 32 of them per word (BatchTopK, from [6.1]).

| | reads | rebuilds | in the picture of a machine |
|:--|:--|:--|:--|
| **transcoder** | the MLP's input `x` | the output `y` | a second machine that does the same job |
| **skip transcoder** | `x` | `y` | the same, plus a straight wire: `x @ W_skip` is always added |
| **SAE** | the output `y` | `y` | a description of what came out |

The straight wire can do the simple part of the job, everything in the output that is a linear function of the input. [Paulo et al.](https://arxiv.org/abs/2501.18823) added it so that the features are free for the rest.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `Transcoder.forward`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`encode` is given. It reads `x` with `W_enc` and `b_enc` and keeps the largest activations. In training it keeps `k` per word on average, and afterwards it uses a fixed threshold.

Write `forward`. It returns the reconstruction and the activations. With `skip=True`, the skip path reads the *input* and adds `x @ W_skip`. Otherwise `W_skip` is `None`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class Transcoder(nn.Module):
    """A sparse dictionary that reads one vector and writes another, with an optional linear skip path."""

    def __init__(self, d_in=768, d_out=768, width=6144, k=32, skip=False, seed=0):
        super().__init__()
        generator = t.Generator().manual_seed(seed)
        self.k = k
        self.W_enc = nn.Parameter(t.randn(d_in, width, generator=generator) / d_in**0.5)
        self.b_enc = nn.Parameter(t.zeros(width))
        self.W_dec = nn.Parameter(F.normalize(t.randn(width, d_out, generator=generator), dim=-1))
        self.b_dec = nn.Parameter(t.zeros(d_out))
        self.W_skip = nn.Parameter(t.zeros(d_in, d_out)) if skip else None
        self.register_buffer("threshold", t.zeros(()))

    def encode(self, x):
        before_switch = x @ self.W_enc + self.b_enc
        if not self.training:
            return batchtopk_encode(before_switch, self.k, self.threshold)
        acts = batchtopk_encode(before_switch, self.k)
        with t.no_grad():  # the threshold is a running average of the smallest activation we keep
            lowest = acts[acts > 0].min()
            self.threshold.copy_(lowest if self.threshold == 0 else 0.99 * self.threshold + 0.01 * lowest)
        return acts

    def forward(self, x):
        """Returns the reconstruction and the activations."""
        acts = self.encode(x)
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        reconstruction = acts @ self.W_dec + self.b_dec
        if self.W_skip is not None:
            reconstruction = reconstruction + x @ self.W_skip
        return reconstruction, acts
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_transcoder_forward(Transcoder)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The loss and the training loop are given. The loss is the share of the output's variance that is left unexplained: 0 is perfect, and 1 is no better than always saying the average. It takes less than a minute per dictionary.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def unexplained_variance(reconstruction, target):
    return (reconstruction - target).pow(2).sum() / (target - target.mean(0)).pow(2).sum()


def train_dictionary(kind, x, y, width=6144, k=32, steps=6000, batch_size=2048, lr=1e-3, seed=0):
    """`kind` is "transcoder", "skip" or "sae". All three learn to rebuild y."""
    reads = y if kind == "sae" else x
    dictionary = Transcoder(width=width, k=k, skip=kind == "skip", seed=seed).to(x.device)
    dictionary.b_dec.data = y.float().mean(0)
    optimizer = t.optim.Adam(dictionary.parameters(), lr=lr)
    scheduler = t.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    generator = t.Generator(device=x.device).manual_seed(seed)
    for _ in tqdm(range(steps), desc=kind):
        rows = t.randint(0, len(x), (batch_size,), device=x.device, generator=generator)
        loss = unexplained_variance(dictionary(reads[rows].float())[0], y[rows].float())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        with t.no_grad():  # write vectors keep length 1, so the activation alone says how loud a feature is
            dictionary.W_dec.div_(dictionary.W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-8))
    return dictionary.eval().requires_grad_(False)

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

train_x, train_y = utils.inputs_and_outputs(model, LAYER, utils.load_text(tokenizer, 2400).to(device))
print(f"{len(train_x):,} words to train on")
own = {kind: train_dictionary(kind, train_x, train_y) for kind in ("transcoder", "skip", "sae")}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What do we compare with what?

For the two transcoders nothing changes: both read the MLP's input, and so do the neurons.

The SAE reads the MLP's *output*, so there's no `W_in` to compare its reading vectors with. We compare them with what the neurons *write*: does a feature look for the direction that neuron `i` writes in? That's a different question, so the column "with a twin" doesn't rank the SAE against the transcoders. The column "that write like one" does. It asks all three the same thing.

**Make a prediction first:** which of the three rebuilds the MLP best? And which finds the most neurons?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def look_for_neurons(dictionary, kind):
    """Match the features that fire on 0.01% to 10% of the words with the neurons."""
    fires = (dictionary(other_y if kind == "sae" else other_x)[1] > 0).float().mean(0)
    live = ((fires > 1e-4) & (fires < 0.1)).nonzero()[:, 0]
    reads, writes = dictionary.W_enc.T[live], dictionary.W_dec[live]
    sides = (1, 1) if kind == "sae" else (0, 1)  # what to compare with: 0 is the neurons' reading, 1 their writing
    match = closest_match(reads, writes, *(neurons[side] for side in sides))
    control = closest_match(reads, writes, *(made_up[side] for side in sides))
    twins = t.minimum(match[1], match[2]) > 0.7
    only_writing = closest_match(writes, writes, mlp.W_out, mlp.W_out)[2] > 0.7
    copied = t.zeros(3072, dtype=t.bool, device=device).index_fill(0, match[0][twins].long(), True)
    return dict(match=match, control=control, twins=twins.float().mean(), writes=only_writing.float().mean(), copied=copied)


found_by = {}
print(f"{'':<12}{'prediction':>12}{'features':>12}{'that write':>12}{'neurons':>12}")
print(f"{'':<12}{'kept':>12}{'with a twin':>12}{'like one':>12}{'with a twin':>12}")
for kind, dictionary in own.items():
    kept = text.kl_share(dictionary(text.y if kind == "sae" else text.x)[0])
    found_by[kind] = row = look_for_neurons(dictionary, kind)
    print(f"{kind:<12}{kept:>12.2f}{row['twins']:>12.1%}{row['writes']:>12.1%}{row['copied'].float().mean():>12.1%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">              prediction    features  that write     neurons
                    kept with a twin    like one with a twin
transcoder          0.64       10.7%       11.7%       19.2%
skip                0.68       11.9%       13.1%       22.1%
sae                 0.74        0.7%        8.9%        1.4%</pre>

</details>

What headline does this table suggest? Write it down, but look at the picture before you publish it.

<details><summary>Our headline</summary>

"The SAE rebuilds the MLP best, and it finds hardly any neurons." The first half is no wonder: the SAE sees the very thing that it has to rebuild. The second half is the column "with a twin".

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_knots(
    [
        (f"features of your {name}", found_by[kind]["match"], found_by[kind]["control"])
        for kind, name in (("transcoder", "transcoder"), ("skip", "skip transcoder"), ("sae", "SAE"))
    ],
    marks=[{}, {}, {}],
    title="Three dictionaries for the same MLP",
)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/transcoder_own_knots.png" width="1150">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Does the SAE find no neurons?

<details><summary>Answer</summary>

It does find them. There is a knot in its picture too, but it sits just to the left of the line. These features write like a neuron, and their reading cosine is about 0.65.

We drew the line at 0.7 because in the released transcoder there was hardly anything near it. Here it cuts right past a group. The number said "almost none", and the picture says "somewhere else".

</details>

How many are there, then? Move the line and see.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

LINES = (0.5, 0.6, 0.7)
print(f"{'':<12}{'features with a match':>24}{'neurons with a match':>30}")
print(f"{'line at':<12}" + ("".join(f"{line:>8}" for line in LINES) + " " * 6) * 2)
for kind, row in found_by.items():
    partners, smaller = row["match"][0], t.minimum(row["match"][1], row["match"][2])
    of_features = [float((smaller > line).float().mean()) for line in LINES]
    of_neurons = [len(partners[smaller > line].unique()) / 3072 for line in LINES]
    print(f"{kind:<12}" + "".join(f"{share:>8.1%}" for share in of_features) + " " * 6 + "".join(f"{share:>8.1%}" for share in of_neurons))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">               features with a match          neurons with a match
line at          0.5     0.6     0.7           0.5     0.6     0.7      
transcoder     14.5%   12.2%   10.7%         24.5%   21.4%   19.2%
skip           15.7%   13.4%   11.9%         27.5%   24.3%   22.1%
sae             8.1%    5.6%    0.7%         16.2%   11.2%    1.4%</pre>

</details>

<details><summary>How should I read this?</summary>

At 0.7 it looks as if the SAE had missed the neurons. At 0.5 you see that it matches 16% of them, against 25% for the transcoder. That's fewer, but far from none. "That write like one" agrees: 8.9% of the SAE's features against 11.7%.

Why does the SAE read off to the side? A likely reason: it looks for one neuron's part in a *sum*. Other neurons write partly in the same direction, so a good reader turns a little away from them. A transcoder can read what the neuron itself reads. We didn't test this explanation, and matching directions alone don't show that
an SAE feature really isolates its neuron. For that you'd need a swap, as in Part 3.

Both transcoders found their neurons from a random start, and nobody asked them to. The skip path makes the reconstruction better, but it changes little about the neurons. We had expected clearly more of them. In earlier runs with three random starts each, about 11% of the features had a twin without the skip path and about 12% with it.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

* A transcoder is a small machine that does the MLP's job. An SAE describes what came out.
* All three find neurons from a random start. The SAE matches fewer, and it reads them from a different angle.
* A share depends on where you draw the line. Look at the picture before you trust the number.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ One hop back
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
This part leaves neurons behind. It's a short step towards the **attribution graphs** of chapter 8, and it uses something that transcoder features share with neurons: a fixed vector to read with and a fixed vector to write with. So we can say how strongly a feature in layer 7 pushes a feature in layer 8, from the weights:

$$V_{fg} = W_\text{dec}^{(7)}[f] \cdot W_\text{enc}^{(8)}[:, g]$$

This number is called a **virtual weight**. If feature $f$ has activation $a_f$ at a word, it adds $a_f V_{fg}$ to what feature $g$ reads, divided by the scale of the LayerNorm in between.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `virtual_weights` and `trace_back`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`virtual_weights(source, target, j)` returns one number for each feature of `source`: its virtual weight to feature `j` of `target`.

`trace_back` splits what feature `j` reads at one word into parts that add up to exactly its value before the ReLU. You get the activations `acts` of the layer-7 features, the real output `mlp_out` of MLP 7, the residual stream `resid` that arrives at MLP 8 (it already contains `mlp_out`) and the `scale` that LayerNorm divides by. Return a dictionary with

* `"features"`: one number for each feature of layer 7,
* `"transcoder bias"`: from `b_dec` of layer 7,
* `"error"`: from the part of `mlp_out` that the layer-7 transcoder gets wrong. It's real, so it belongs in the graph,
* `"everything else"`: from all that was in the residual stream without MLP 7,
* `"own bias"`: feature `j`'s own `b_enc`, which nobody divides by anything.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def virtual_weights(source, target, j):
    """How strongly each feature of `source` pushes feature j of `target`, before activations and LayerNorm."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return source.W_dec @ target.W_enc[:, j]
    # END SOLUTION


def trace_back(acts, mlp_out, resid, scale, source, target, j):
    """Split what feature j of `target` reads at one word into its sources. The parts add up to its pre-activation."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    reads = target.W_enc[:, j] / scale
    error = mlp_out - (acts @ source.W_dec + source.b_dec)
    return {
        "features": acts * virtual_weights(source, target, j) / scale,
        "transcoder bias": source.b_dec @ reads,
        "error": error @ reads,
        "everything else": (resid - mlp_out) @ reads,
        "own bias": target.b_enc[j],
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_virtual_weights(virtual_weights)
    tests.test_trace_back(trace_back)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Write down `resid` as a sum: what was there without MLP 7, plus `mlp_out`. Then split `mlp_out` in the same way. Which vector does every part have to be multiplied with?

</details>

Try it on your "extent" feature.

**Make a prediction first:** will most of its input come through the features of layer 7, or from everything else?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

transcoder_7 = utils.load_released_transcoder(7, device)


def sources_of(tokens, j):
    """What feature j of layer 8 reads at the last word, split into its sources."""
    x7, mlp_out, resid, scale, x8 = utils.around_layer_8(model, tokens)
    acts = F.relu(x7 @ transcoder_7.W_enc + transcoder_7.b_enc)
    parts = trace_back(acts, mlp_out, resid, scale, transcoder_7, transcoder, j)
    total = float(x8 @ transcoder.W_enc[:, j] + transcoder.b_enc[j])
    assert abs(sum(float(t.as_tensor(part).sum()) for part in parts.values()) - total) < 0.02, "The parts don't add up."
    return parts, total


parts, total = sources_of(extent_tokens, 11011)
print(f"The 'extent' feature reads {total:.2f} at the last word.")
for name, part in parts.items():
    print(f"  {name:<18}{float(t.as_tensor(part).sum()):+7.2f}")
strongest = parts["features"].topk(4)
print("Strongest features of layer 7:", ", ".join(f"{j} ({push:+.2f})" for push, j in zip(strongest.values.tolist(), strongest.indices.tolist())))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">The 'extent' feature reads 14.99 at the last word.
  features            +2.86
  transcoder bias     +0.37
  error               +0.39
  everything else    +22.89
  own bias           -11.53
Strongest features of layer 7: 5021 (+1.98), 18443 (+0.29), 4855 (+0.27), 7613 (+0.13)</pre>

</details>

<details><summary>What contributed?</summary>

Only a small part comes through the features of layer 7, and most of that through a single one, number 5021. Much more was in the residual stream already: the word itself, what earlier MLPs made of it, and what the attention heads brought. That's why we ask "what contributed?" and not "what switched it on?".

</details>

Is the split more than bookkeeping? If a layer-7 feature contributes +2, then taking it out should lower what the target reads by about 2. "About", because layer 8's attention and LayerNorm also react. The next cell does this for every active layer-7 feature at one place in each of 20 passages, with the loudest layer-8 feature
there as the target. The control shuffles which feature gets which prediction.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

agreement, control = [], []
t.manual_seed(0)
for passage in utils.load_text(tokenizer, 20, skip=2400).to(device):
    tokens = passage[:61]
    x, _ = mlp_at(model, tokens)
    j = int(F.relu(x @ transcoder.W_enc + transcoder.b_enc).argmax())
    predicted = sources_of(tokens, j)[0]["features"]
    active = predicted.nonzero()[:, 0]
    measured = utils.take_out_sources(model, transcoder_7, transcoder, tokens, active, j)
    agreement.append(utils.rank_correlation(predicted[active], measured))
    control.append(utils.rank_correlation(predicted[active][t.randperm(len(active))], measured))
print(f"rank correlation of prediction and measurement, mean of 20 passages: {sum(agreement) / 20:.2f}")
print(f"with shuffled predictions: {sum(control) / 20:.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">rank correlation of prediction and measurement, mean of 20 passages: 0.64
with shuffled predictions: -0.00</pre>

</details>

<details><summary>What does this tell you about attribution graphs?</summary>

The split is exact on this input, and it predicts interventions well enough to be useful, but not perfectly. A graph of one hop also leaves most of the input unexplained if "everything else" is large. The graphs in [8.7] give every MLP its own transcoder and follow the attention heads too, so that "everything else" gets smaller. The error stays.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

* A virtual weight says how strongly one feature pushes a later one, from the weights alone.
* Everything that a feature reads can be split exactly into sources. The transcoder's error is one of them.

## What you can say now

| Claim | Evidence |
|:--|:--|
| Many transcoder features read and write like one neuron. | The knot, 0% for made-up neurons, and the same knot in transcoders you trained yourself. |
| They are good copies, not replacements. | The swap: the neurons repair about 80% of the damage. The switches differ: where a typical twin is on, it writes 30% as much. |
| Rare and strong neurons get copied most. | The table of habits. It's a correlation. |
| One feature is worth one neuron if it has a twin. If not, it takes more the more it does. | The 426 places, compared where the features bring back similar shares, with two ways of picking neurons. |
| 32 features are worth 150 or 40 neurons. It depends on who picks them. | The race with two ways of picking. |
| It isn't special to transcoders, but an SAE reads the neurons differently. | Three pictures for the same MLP, and the line moved. |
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
Five experiments that we ran and didn't show you. Each changes one thing in a run you know. The numbers you've seen won't answer them directly, but what you learned about twins will.

This follows the prediction exercises in [Deep Learning Alchemy](https://deep-learning-alchemy.github.io/).
Spend about **25 minutes**. Commit to one answer and a sentence of reasoning for each, and name the result from the lesson behind it. Leave the new runs until you've scored your answers.

There are **14 points**. Your score stays in this notebook.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A stricter line · Easy · 2 points

**From the lesson.** A feature of the released transcoder has a twin if both cosines with one neuron are above 0.7.

**This question changes** the line.

```diff
- twins = t.minimum(feature_match[1], feature_match[2]) > 0.7
+ twins = t.minimum(feature_match[1], feature_match[2]) > 0.9
```

What share of the twins is left?

**a** below 5% · **b** 5% to 15% · **c** 15% to 30% · **d** 30% to 50% · **e** at least 50%
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Picked features · Medium · 3 points

**From the lesson.** `pick_best` helped the neurons a lot. Choosing 32 of them well, instead of taking the 32 loudest, raised their share from 0.46 to 0.62. That's a gain of about 0.15.

**This question changes** who is picked. Now the *features* get the same help.

```diff
- output = mean_out + pick_best(text.y - mean_out, amounts, mlp.W_out, 32)
+ output = transcoder.b_dec + pick_best(text.y - transcoder.b_dec, feature_acts, transcoder.W_dec, 32)
  text.kl_share(output)
```

How much do the features gain, compared with the 32 loudest features?

**a** they lose 0.05 or more · **b** they lose less than 0.05 · **c** they gain less than 0.05 · **d** they gain 0.05 to 0.12 · **e** they gain 0.12 or more
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. The bargains, once more · Medium · 3 points

**From the lesson.** In the released transcoder, 69% of all neurons have a twin, and 99% of those that are rarely on and strong. The transcoder that *you* trained is only a quarter as wide. It has twins for 19% of the neurons.

**This question changes** the transcoder in the table of habits.

```diff
- utils.print_habits(how_often, how_strong, has_twin)
+ utils.print_habits(how_often, how_strong, found_by["transcoder"]["copied"])
```

Look at the corner "rarely on, strong", with 682 neurons. What share of them has a twin in your transcoder?

**a** below 15% · **b** 15% to 30% · **c** 30% to 45% · **d** 45% to 90% · **e** at least 90%
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Only the wire · Hard · 3 points

**From the lesson.** Your skip transcoder adds a linear function of the input to what its features write. The two were trained together.

**This question changes** the features: all of them are off, at every word. Only the skip path and the bias are left.

```diff
- output = own["skip"](text.x)[0]
+ output = text.x @ own["skip"].W_skip + own["skip"].b_dec
  text.kl_share(output)
```

What share of GPT-2's prediction is kept?

**a** below -0.15 · **b** -0.15 to 0.15 · **c** 0.15 to 0.40 · **d** 0.40 to 0.65 · **e** at least 0.65
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. The swap the other way · Hard · 3 points

**From the lesson.** You put real neurons in the place of their twins, inside the transcoder.

**This question changes** where the swap happens. GPT-2 keeps its own MLP with all 3,072 neurons. But the 2,128 neurons that have a twin go to their average, and their 2,414 twins write in their place, each with its activation minus its average.

```diff
- output = the loudest features, with twins replaced by their neurons
+ output = text.y - amounts[:, copied] @ mlp.W_out[copied]
+ output = output + (feature_acts - feature_acts.mean(0))[:, twins] @ transcoder.W_dec[twins]
  text.kl_share(output)
```

What share of GPT-2's prediction is kept?

**a** below 0.30 · **b** 0.30 to 0.55 · **c** 0.55 to 0.70 · **d** 0.70 to 0.85 · **e** at least 0.85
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
    "Q4": "",  # a to e
    "Q5": "",  # a to e
}
my_reasons = {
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
The next cell contains the key and scores your answers. Fill in the cell above before scrolling down.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz

quiz = Quiz({
    "Q1": Interval("e", points=2),
    "Q2": Interval("c", points=3),
    "Q3": Interval("d", points=3),
    "Q4": Interval("a", points=3),
    "Q5": Interval("b", points=3),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1. A stricter line</summary>

**Answer e.** **80%** of the twins are left.

**The idea that leads there.** The knot. Most of it lies between 0.90 and 0.95, and there's little between it and the cloud. If two groups are really separate, it hardly matters where you draw the line between them.

If you chose a, b or c, you may have expected one group that thins out towards 1. Then a stricter line would cut most of it away. In Part 4 you saw the opposite case: a line that runs through a group.

</details>

<details>
<summary>Reveal - Q2. Picked features</summary>

**Answer c.** The features gain only **0.02**.

**The idea that leads there.** Picking helps where there is a lot to choose from, and where loud parts get in each other's way. Every neuron is always a little on, 3,072 of them. Only about 70 features are on at a word, and you've seen that even all of them together keep not much more than the 32 loudest. That isn't a strict
limit, because some features do harm and could be left out. But it tells you that there isn't much to win.

If you chose e, you may have carried the neurons' gain over. It told you something about the neurons, not about picking in general.

</details>

<details>
<summary>Reveal - Q3. The bargains, once more</summary>

**Answer d.** **65%** of them have a twin.

**The idea that leads there.** Bargains come first. 19% of the neurons are about 590. If your transcoder copied the best bargains only, nearly all of these 590 would sit in this corner and fill up to 87% of it. In practice it isn't quite that strict.

If you chose b, you took the 19% for every corner. If you chose e, you took the number from a transcoder with four times as many features. It has room for neurons that are no bargain.

</details>

<details>
<summary>Reveal - Q4. Only the wire</summary>

**Answer a.** The share is **-0.40**, far worse than the average MLP. In earlier runs with three random starts it was always between -0.40 and -0.44.

**The idea that leads there.** Parts that were trained together lean on each other. What's left when you take one away doesn't have to be a weaker version of the whole. It can be worse than saying nothing.

**What we measured, and what we guess.** Switching the features off does two things: what they say about this word is gone, and so is what they write on average. If you add only that average back, the share is -0.34. So the missing average is only a small part of the story. For the rest we have a guess, not a measurement: the wire writes a lot that the features were meant to balance.

If you chose c or d, you may have thought of the best linear function for this job. A line that is fitted to work alone kept about 0.2 in earlier runs of ours. Nobody fitted this one to work alone.

</details>

<details>
<summary>Reveal - Q5. The swap the other way</summary>

**Answer b.** The share is **0.42**. With these neurons at their average and nothing in their place, it's -0.03.

**The idea that leads there.** The two switches. A twin turns on later than its neuron and typically writes 30% as much. Here such weak copies have to do the work of two thirds of the MLP. They repair a part of the damage, but nowhere near all of it.

If you chose c or d, you may have used "the neurons repair 80%" in the other direction. There, strong neurons stood in for weak copies, among only 32 parts per word. The two experiments differ in more than the direction, so their numbers can't be compared one to one.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this quiz tested

- Whether a result depends on where you draw the line.
- When a better choice helps, and when there's nothing to choose.
- That a small dictionary takes the best bargains first.
- That parts trained together can't be judged alone.
- That a copy with a later and softer switch can't carry the work of the original.

### Try it yourself - reproduce one result

Q1 needs only the two cosines from Part 2. Try other lines as well. From which value on does it start to matter?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

smaller = t.minimum(feature_match[1], feature_match[2])
for line in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
    print(f"line at {line:.2f}: {float((smaller > line).float().mean()):.1%} of the features have a twin")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The key runs

These runs use the models and the text from above. Each letter is checked against the key.

<details>
<summary>Help - how should I read this figure?</summary>

Each panel is one question. The grey bar is the number from the lesson that the question starts from, and the blue bar is the new result. The dotted lines are the edges of the intervals. In Q3 the grey bar is the same corner in the released transcoder.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

feature_acts = text_acts
smaller_cosine = t.minimum(feature_match[1], feature_match[2])
picked = transcoder.b_dec + utils.in_pieces(pick_best, text.y - transcoder.b_dec, feature_acts, W_out=transcoder.W_dec, n=32)
bargains = utils.rare_and_strong(how_often, how_strong)
skip_output = own["skip"](text.x)[0]
wire = text.x @ own["skip"].W_skip + own["skip"].b_dec
copied = partner[twins].unique()  # the same pairs on both sides: these neurons go, and `twins` come
without_copied = text.y - amounts[:, copied] @ mlp.W_out[copied]
twins_instead = without_copied + (feature_acts - feature_acts.mean(0))[:, twins] @ transcoder.W_dec[twins]
print(f"Q5  {len(copied):,} neurons out, {len(twins):,} twins in")

key_runs = {  # new result, edges, number from the lesson
    "Q1": (float((smaller_cosine > 0.9).float().sum() / (smaller_cosine > 0.7).float().sum()), [0.05, 0.15, 0.30, 0.50], 1.0),
    "Q2": (text.kl_share(picked) - level, [-0.05, 0.0, 0.05, 0.12], shares["well-picked neurons"][5] - shares["loudest neurons"][5]),
    "Q3": (float(found_by["transcoder"]["copied"][bargains].float().mean()), [0.15, 0.30, 0.45, 0.90], float(has_twin[bargains].float().mean())),
    "Q4": (text.kl_share(wire), [-0.15, 0.15, 0.40, 0.65], text.kl_share(skip_output)),
    "Q5": (text.kl_share(twins_instead), [0.30, 0.55, 0.70, 0.85], swap["twins swapped"]),
}
for name, (value, edges, before) in key_runs.items():
    letter = "abcde"[sum(value >= edge for edge in edges)]
    print(f"{name}  from the lesson {before:5.2f}   new {value:5.2f}   {letter}")
    assert quiz.questions[name].key == letter, (name, value, letter)
print(f"Q4  the wire plus the average of what the features write: {text.kl_share(wire + (skip_output - wire).mean(0)):.2f}")
print(f"Q5  with these neurons at their average: {text.kl_share(without_copied):.2f}")
utils.plot_quiz(key_runs)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/transcoder_quiz_runs.png" width="1100">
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
## New write vectors for old neurons

A transcoder chooses what its features read *and* what they write. How far would you get with the reading that GPT-2 already has? Keep the 32 loudest neurons at each word, but let all neurons write something new: the vectors that rebuild the MLP's output best on the training text. That's a linear regression.

The 32 loudest neurons keep 0.46 of the prediction, and the 32 loudest features 0.65. Here is how the neurons catch up.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def loudest_amounts(x, n=32):
    """Activation minus average for the n loudest neurons, 0 for all others."""
    difference = F.gelu(x @ mlp.W_in + mlp.b_in, approximate="tanh") - mean_acts
    keep = (difference.abs() * mlp.W_out.norm(dim=-1)).topk(n, dim=-1).indices
    return t.zeros_like(difference).scatter(-1, keep, difference.gather(-1, keep))


inner = t.zeros(3072, 3072, dtype=t.float64, device=device)
outer = t.zeros(3072, 768, dtype=t.float64, device=device)
for x, y in zip(train_x.split(4096), train_y.split(4096)):
    kept = loudest_amounts(x.float()).double()
    inner += kept.T @ kept
    outer += kept.T @ (y.double() - mean_out)
inner += 1e-3 * inner.diagonal().mean() * t.eye(3072, dtype=t.float64, device=device)
new_writes = t.linalg.solve(inner, outer).float()

kept = loudest_amounts(text.x)
print(f"own write vectors: {text.kl_share(mean_out + kept @ mlp.W_out):.2f}")
print(f"new write vectors: {text.kl_share(mean_out + kept @ new_writes):.2f}")
print(f"32 features:       {level:.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">own write vectors: 0.46
new write vectors: 0.64
32 features:       0.65</pre>

</details>

<details><summary>What does this mean?</summary>

They almost catch up. You've just built a transcoder that can't choose what it reads, and for this ruler that's nearly enough. It isn't the number of fitted values that does it: with the same regression, 32 random active neurons kept only about 0.1 in earlier runs of ours, and made-up neurons 0.12 to 0.15.

Part of the gain is just size. The loudest neurons overshoot, and in those earlier runs, multiplying all of them by one number, 0.7, brought them from 0.47 to 0.51.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Open exercise: the greater-than circuit

Dunefsky et al. trace a published circuit with these transcoders: "The war lasted from the year 1732 to the year 17" should go on with a number above 32. Here is a start. Does the behaviour survive if MLP 8 is replaced by all features of its transcoder?

Your task is open. Which features of layer 8 matter for it? Do they have twins? Which features of layer 7 feed them?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

prompt = "The war lasted from the year 1732 to the year 17"
tokens = t.tensor([tokenizer.bos_token_id, *tokenizer.encode(prompt)], device=device)
x, y = mlp_at(model, tokens)
years = [tokenizer.encode(f"{year:02d}")[0] for year in range(100)]
probs = next_word_probs(model, tokens, t.stack([y, keep_features(x, transcoder), mean_out]))[:, years]
later = probs[:, 33:].sum(-1) / probs.sum(-1)
for name, p in zip(("the real MLP", "all features", "its average"), later.tolist()):
    print(f"{name:<14} probability of a year above 32: {p:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">the real MLP   probability of a year above 32: 0.979
all features   probability of a year above 32: 0.972
its average    probability of a year above 32: 0.884</pre>

</details>

One prompt, one layer and one changed word don't prove much. [1.4.2] follows the whole circuit, and [8.7] builds its attribution graph.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Limitations

- **One MLP.** Almost everything here is layer 8 of GPT-2 Small. In earlier runs of ours, 8% to 15% of the features had a twin in the released transcoders for layers 2 to 11. In layers 0 and 1 it was below 2%.
- **The race has a ruler.** We measured how far GPT-2's prediction moves. If you measure the loss on the real next word instead, the 32 loudest neurons look *worse* than an average MLP. But the loss is a shaky ruler here: this MLP is worth only about 0.05 nats, and in our earlier runs the same comparison gave anything from -0.07 to -0.71 on nine
  samples of text. Averaging the MLP even helps on the fifth of the words that GPT-2 predicts worst.
- **Greedy isn't best.** `pick_best` finds good neurons, not the best possible ones. Someone may need fewer.
- **Directions and switches.** We call it a match if two directions agree. The switches differ, and the swap shows that this matters.
- **SAE and transcoder.** Our comparison is one width and one training recipe. In a layer of a Gemma model, Shabalin and Piotrowski counted 4.4% neuron features in an SAE and about 5% in a transcoder of the same width. How far apart the two are may depend on the model, the width and the line.
- **We didn't measure how readable the features are.** A feature without a twin may still be easier to name than any neuron. Look at the "extent" feature.

## Open questions

- Shabalin and Piotrowski report that features with a twin usually come back in another training run, and most others don't. Train a second transcoder with `seed=1` and match the two with `closest_match`. Do you see it too?
- What are the 944 neurons without a twin doing? They're on at many words and write little each time.
- Would a transcoder that starts with GPT-2's neurons as its first 3,072 features end up better, or just faster?

## Further reading

- [Comparing Sparsified MLPs and Transcoders: Many Transcoder Features Are Neurons in Disguise](https://arxiv.org/abs/2610.24521) (Shabalin and Piotrowski, 2026). The finding you rebuilt, in 13 larger transcoders. They also show that neurons with a few trained corrections can beat transcoders at replacing an MLP.
- [Transcoders Find Interpretable LLM Feature Circuits](https://arxiv.org/abs/2406.11944) (Dunefsky et al., 2024). Where the released transcoders come from.
- [Transcoders Beat Sparse Autoencoders for Interpretability](https://arxiv.org/abs/2501.18823) (Paulo et al., 2025). The skip transcoder, and a comparison of how readable the features are.
- [Circuit Tracing](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) (Ameisen et al., 2025). Attribution graphs in full.
'''
