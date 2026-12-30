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
print(f"all features: {text.kl_share(keep_features(text.x, transcoder, 24_576)):.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_RULER</pre>

</details>

The last line is the ceiling for the features. The transcoder isn't perfect, and even with everything switched on it loses some of the prediction.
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

Return a dictionary with these three names. Each value is a list with one share for each entry of `counts`. Use `keep_features`, `keep_neurons` and `text.kl_share`. The random neurons get the same treatment as the loudest ones: they do what they really do, and the others stay at their average.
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

<pre style="white-space: pre-wrap">FILL_RACE</pre>

</details>

It would make a fine headline: "32 features do the work of about FILL_LOUD_N neurons." Would you publish it?

<details><summary>Answer</summary>

Not yet. You compared the features with neurons that were picked by one simple rule. A better rule might need far fewer. Before you say that neurons are bad at something, give them the best chance you can.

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
<img src="media/6.4_race.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
What happened to the headline?

<details><summary>Answer</summary>

It shrank from about FILL_LOUD_N neurons to about FILL_BEST_N, only because you made the opponent stronger. The features didn't change at all. We went through the same thing when we planned this lesson: our first version was going to say that 32 neurons are worse than no MLP.

A result against a weak baseline mostly tells you about the baseline.

</details>

`pick_best` isn't free, though. It looks at the MLP's real output to choose, so you have to run the whole MLP first. The loudest features are found without looking. That is something the transcoder gives you: its loud parts are nearly the ones that matter.

The number also depends on where you look. In layer 10, 32 features equal about 65 of the loudest neurons and about 37 well-picked ones.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Can a neuron stand in for its twin?

Twins point the same way. That doesn't mean they do the same work: a feature has its own switch, and it could turn on at other words than its neuron, or more softly. In [1.2] you found induction heads by their pattern and then removed them to see whether they matter. Here the matching was the pattern, and the test is a swap: take the twins out of the transcoder and put the real neurons in their place.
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

We compare four versions of the 32 loudest features:

* all as they are
* twins swapped for their neurons
* twins taken out, with nothing in their place
* the control: the *other* features swapped for the neurons that are closest to them

**Make a prediction first:** twins are 62% of the 32 loudest features. Taking them out will hurt. How much of that damage do the neurons repair: nothing, about half, or nearly everything? And in the control?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

partner, reading, writing = closest_match(transcoder.W_enc.T, transcoder.W_dec, *neurons)
is_twin = t.minimum(reading, writing) > 0.7
twin_of = t.where(is_twin, partner, -1)
closest_of_others = t.where(is_twin, -1, partner)

loudest = (F.relu(text.x @ transcoder.W_enc + transcoder.b_enc) * transcoder.W_dec.norm(dim=-1)).topk(32).indices
print(f"{100 * float(is_twin[loudest].float().mean()):.0f}% of the 32 loudest features have a twin")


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
    print(f"{name:<16}{share:5.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_SWAP</pre>

</details>

One thing isn't fair yet. The twins write shorter vectors than the others, so the two groups differ in more than their match. The next cell repairs that. At every word it pairs each twin with one of the other loud features whose vector is equally long (within 15%), and it swaps only these pairs. "Work done by the neurons" is the part of the damage they repair: 100% if the swap costs nothing, 0% if it's as bad as leaving the features out, and below 0% if it's worse.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def equal_pairs(loudness, twin, other, tolerance=0.15):
    """Pair twins with other features that write equally long vectors at the same word. Each is used once."""
    log, words = loudness.clamp_min(1e-9).log(), t.arange(len(loudness), device=loudness.device)
    in_twins, in_others = t.zeros_like(twin), t.zeros_like(other)
    order = t.where(twin, t.rand_like(loudness), -1.0).argsort(dim=1, descending=True)
    for place in order.T:
        distance = (log - log[words, place][:, None]).abs().masked_fill(~other | in_others, 1e9)
        gap, match = distance.min(dim=1)
        found = twin[words, place] & (gap <= tolerance)
        in_twins[words[found], place[found]] = True
        in_others[words[found], match[found]] = True
    return in_twins, in_others


def work_done(group, n=32):
    """Swap only the loud features in `group` (words, n) for their closest neurons. Which share of the damage is repaired?"""
    acts = F.relu(text.x @ transcoder.W_enc + transcoder.b_enc)
    keep = (acts * transcoder.W_dec.norm(dim=-1)).topk(n, dim=-1).indices
    kept = t.zeros_like(acts).scatter(-1, keep, acts.gather(-1, keep) * ~group)
    out = transcoder.b_dec + kept @ transcoder.W_dec
    neuron_acts = F.gelu(text.x @ mlp.W_in + mlp.b_in, approximate="tanh")
    on = t.zeros_like(neuron_acts).scatter_reduce(-1, partner[keep], group.to(acts.dtype), "amax")
    everything, nothing, neurons_in = swap["all 32"], text.kl_share(out), text.kl_share(out + (neuron_acts * on) @ mlp.W_out)
    return (neurons_in - nothing) / (everything - nothing)


t.manual_seed(0)
loudness = (F.relu(text.x @ transcoder.W_enc + transcoder.b_enc) * transcoder.W_dec.norm(dim=-1)).gather(-1, loudest)
twin, other = is_twin[loudest] & (loudness > 0), ~is_twin[loudest] & (loudness > 0)
paired_twins, paired_others = equal_pairs(loudness, twin, other)
print(f"{float(paired_twins.float().sum(1).mean()):.1f} pairs per word")
print(f"{'work done by the neurons':<28}{'twins':>8}{'others':>8}")
print(f"{'all of them':<28}{work_done(twin):>8.0%}{work_done(other):>8.0%}")
print(f"{'pairs of equal length':<28}{work_done(paired_twins):>8.0%}{work_done(paired_others):>8.0%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_WORK</pre>

</details>

Are twins neurons, then?

<details><summary>Answer</summary>

They're good copies, but no replacement. All twins together lose only about FILL_LOST of their work when the real neurons take over. Among the louder ones, which is where the pairs come from, the neurons do only about half. We had written down 60% as the least we'd accept there, and this transcoder misses it.

A twin has the directions of its neuron, but its own switch. It turns on later: at 2% of the words, where its neuron is above zero at 7%. And when it's on, it writes about a third as much. These are medians over all pairs. So we say that a twin *reads and writes like* a neuron, and not that it *is* one.

The control shows that the match matters. For the other features, the closest neuron is worse than nothing.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## So how many neurons is one feature worth?

Now you can answer the question for more than two features. In the 400 passages that your 20 licence places come from, we marked the 2% of all places where averaging the MLP changes the prediction most: 426 places. At each one the next cell switches on the loudest feature, measures how much of the prediction it brings back, and then finds out how many of the loudest neurons do at least as much.

**Make a prediction first:** you'll see one row of dots for places where the loudest feature has a twin, and one for the others. Where will the dots pile up in each row?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def neurons_needed(tokens):
    """At the last word: the loudest feature, and the fewest loudest neurons (in COUNTS) that do as much. None if none do."""
    x, y = mlp_at(model, tokens)
    acts = F.gelu(x @ mlp.W_in + mlp.b_in, approximate="tanh")
    kept = [keep_neurons(acts, mean_acts, mlp.W_out, mean_out, n) for n in COUNTS]
    log_probs = next_word_probs(model, tokens, t.stack([y, mean_out, keep_features(x, transcoder, 1), *kept])).log()
    kl = (log_probs[0].exp() * (log_probs[0] - log_probs)).sum(-1)
    feature = int((F.relu(x @ transcoder.W_enc + transcoder.b_enc) * transcoder.W_dec.norm(dim=-1)).argmax())
    enough = [n for n, value in zip(COUNTS, kl[3:]) if value <= kl[2]]
    return feature, (enough[0] if enough else None)


found = [neurons_needed(tokens.to(device)) for tokens in tqdm(utils.important_places(tokenizer))]
needs = {
    "The loudest feature\nhas a twin": [n for feature, n in found if is_twin[feature]],
    "It has none": [n for feature, n in found if not is_twin[feature]],
}
utils.plot_needs(COUNTS, needs)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/6.4_neurons_needed.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
What's your answer to the question in the introduction?

<details><summary>Answer</summary>

It depends on the feature, and now you know on what. With a twin, one neuron is usually enough. Without one, it can be anything: at a third of the places a single neuron happens to do as well, and at others it takes dozens or hundreds.

So all three answers from the introduction are right for some features. What the transcoder adds to GPT-2's own neurons is the second row.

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

* 32 features do as much as about FILL_LOUD_N of the loudest neurons, but only about FILL_BEST_N well-picked ones. A strong baseline can shrink a headline.
* The real neurons do most of the work of their twins, but not all of it. For features without a twin, the closest neuron is worse than nothing.
* With a twin, one neuron is usually enough. Without one, it takes anything from 1 to hundreds.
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
The loss and the training loop are given. The loss is the share of the output's variance that is left unexplained: 0 is perfect, and 1 is no better than always saying the average. It takes about FILL_TRAIN_TIME per dictionary.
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

The SAE doesn't sit the same test. It reads the MLP's *output*, where `W_in` means nothing. What an SAE feature can share with neuron `i` is the direction that this neuron writes. If a feature reads along `W_out[i]` and also writes along it, it picks this neuron's contribution out of the sum. So for the SAE we compare the reading vectors with `W_out`.

That is a different question. To have one that is the same for all three, we also print how many features **write** like a neuron, whatever they read.

**Make a prediction first:** which of the three rebuilds the MLP best? And which finds the most neurons?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

other_x, other_y = (v.float() for v in utils.inputs_and_outputs(model, LAYER, utils.load_text(tokenizer, 100, skip=7600).to(device)))


def look_for_neurons(dictionary, kind):
    """Match the features that fire on 0.01% to 10% of the words with the neurons."""
    fires = (dictionary(other_y if kind == "sae" else other_x)[1] > 0).float().mean(0)
    live = ((fires > 1e-4) & (fires < 0.1)).nonzero()[:, 0]
    reads, writes = dictionary.W_enc.T[live], dictionary.W_dec[live]
    targets = (mlp.W_out, mlp.W_out) if kind == "sae" else neurons
    match = closest_match(reads, writes, *targets)
    twins = t.minimum(match[1], match[2]) > 0.7
    only_writing = closest_match(writes, writes, mlp.W_out, mlp.W_out)[2] > 0.7
    return dict(match=match, twins=twins.float().mean(), writes=only_writing.float().mean(), neurons=len(match[0][twins].unique()) / 3072)


found_by = {}
print(f"{'':<12}{'prediction':>12}{'features':>12}{'that write':>12}{'neurons':>12}")
print(f"{'':<12}{'kept':>12}{'with a twin':>12}{'like one':>12}{'with a twin':>12}")
for kind, dictionary in own.items():
    kept = text.kl_share(dictionary(text.y if kind == "sae" else text.x)[0])
    found_by[kind] = row = look_for_neurons(dictionary, kind)
    print(f"{kind:<12}{kept:>12.2f}{row['twins']:>12.1%}{row['writes']:>12.1%}{row['neurons']:>12.1%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_OWN</pre>

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

controls = {kind: (made_up[1], made_up[1]) if kind == "sae" else made_up for kind in own}
utils.plot_knots(
    [
        (f"features of your {name}", found_by[kind]["match"], closest_match(own[kind].W_enc.T, own[kind].W_dec, *controls[kind]))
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
<img src="media/6.4_own_knots.png" width="1150">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Who wins, and who finds the neurons?

<details><summary>Answer</summary>

Two different winners. The SAE rebuilds the MLP best. It has the easier job, because it sees the very thing that it has to rebuild. But there's no knot in its corner. FILL_SAE_WRITES of its features do write like a neuron, but hardly any of them reads along the same direction.

Both transcoders have the knot, although they started from random numbers. They read what the neurons read, and for many neurons the best thing a feature can do is to become one. The skip path improves the reconstruction, but it finds only about as many neurons. We had expected clearly more. With three random starts each, it was 10.6% to 10.9% of the features without the skip path and 11.6% to 11.8% with it.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

* A transcoder is a small machine that does the MLP's job. An SAE describes what came out.
* A transcoder finds neurons from a random start, with or without a skip path. The SAE on the same MLP hardly finds any.
* The better reconstruction isn't the one with more neurons in it. Say which of the two you want.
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
This part leaves neurons behind. It's a short step towards the **attribution graphs** of chapter 8, and it uses the property that makes transcoders popular there: a feature reads with one fixed vector and writes with another. So we can say how strongly a feature in layer 7 pushes a feature in layer 8, from the weights:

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
    assert abs(float(sum(part.sum() for part in parts.values())) - total) < 0.02, "The parts don't add up."
    return parts, total


parts, total = sources_of(extent_tokens, 11011)
print(f"The 'extent' feature reads {total:.2f} at the last word.")
for name, part in parts.items():
    print(f"  {name:<18}{float(part.sum()):+7.2f}")
strongest = parts["features"].topk(4)
print("Strongest features of layer 7:", ", ".join(f"{j} ({push:+.2f})" for push, j in zip(strongest.values.tolist(), strongest.indices.tolist())))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space: pre-wrap">FILL_TRACE</pre>

</details>

FILL_TRACE_SENTENCE

Is the split more than bookkeeping? If a layer-7 feature contributes +2, then taking it out should lower what the target reads by about 2. "About", because layer 8's attention and LayerNorm also react. The next cell does this for every active layer-7 feature at one place in each of 20 passages, with the loudest layer-8 feature there as the target. The control shuffles which feature gets which prediction.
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

<pre style="white-space: pre-wrap">FILL_CHECK</pre>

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
| They are good copies, not replacements. | The swap: the neurons do most of their work, but only about half for the louder ones. |
| Rare and strong neurons get copied most. | The table of habits. It's a correlation. |
| How many neurons a feature is worth depends on the feature, on who picks the neurons and on the ruler. | The race with two ways of picking, and the 426 places. |
| Not every sparse dictionary finds the neurons. | The SAE on the same MLP. |
'''
