# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Entropy, Cross-Entropy & KL", "icon": "1-circle-fill", "subtitle": "(15%)"},
    {"title": "Covariance, PCA & Effective Rank", "icon": "2-circle-fill", "subtitle": "(20%)"},
    {"title": "t-SNE & UMAP", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "Least Squares, Ridge & Probes", "icon": "4-circle-fill", "subtitle": "(15%)"},
    {"title": "Bootstrap, Monte Carlo & Permutation Nulls", "icon": "5-circle-fill", "subtitle": "(15%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [0.7] Foundations Toolkit
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-00.png" width="350">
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
Here are two results you'll reproduce in this section:

- A logit lens that puts 98% on the model's top token scores **worse** than a lens that knows nothing and spreads its bets evenly: a KL divergence of 1.54 nats against 1.04. Swap the arguments of the KL and the ranking flips (0.12 against 1.43).
- t-SNE takes three clusters (one ten times tighter than the others, one four times further away than the others) and draws them **the same size and evenly spaced**: the size ratio comes out as 0.99 and the gap ratio as 1.00.

Neither is a bug. Both follow from what the tools are built to do, and both catch out people who know the formula but not the intuition behind it.

The rest of the course reaches for a small set of measuring tools again and again: KL divergence, PCA, t-SNE, linear probes and bootstrap intervals. This section builds the intuition for each, one
part per family of tools. Every part starts with a small example you can work out by hand, before you see any formula.

You don't have to do this section in one sitting. Each part stands alone. Whenever a lesson first uses one of these tools, it gives you a few lines of intuition on the spot and links to the part here
that builds the tool properly. Each part opens with two "Can you skip this part?" questions. If you get both right, move on.

Everything here is hand-sized and runs on a CPU: a weather forecaster, a five-token lens, three clusters, a label hidden in a low-variance direction, a probe with more features than examples, five
seeds of one probe. The one real model is GPT-2 Small, for a single cell in Part 1 that shows a language model acting as a compressor.

In this section you will:

- work out a KL divergence by hand, then see why the order of its arguments decides which of two lenses wins;
- find the directions of greatest spread with PCA, and build a dataset where they are exactly the wrong directions;
- build t-SNE's neighbour probabilities and see what a t-SNE picture keeps and loses;
- fit a probe that memorises shuffled labels, then stop it;
- put an interval on a number and test whether it could have come from nothing;
- check each picture against a control that should fail.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [0.0] Prerequisites, [0.1] Ray Tracing.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Entropy, cross-entropy and KL divergence

How surprised are you, on average, if you believe the wrong distribution? That one question gives you entropy, cross-entropy and KL divergence. It also explains why a language model is a compressor, and why the direction of a KL matters.

> ##### Learning Objectives
>
> - Understand cross-entropy as a code length and KL divergence as average extra surprise, and work both out by hand for a two-outcome example
> - Implement a KL divergence that handles zero probabilities correctly
> - Predict which direction of KL punishes a lens that misses an outcome, and which punishes one that invents an outcome

### 2️⃣ Covariance, whitening, PCA and effective rank

How do features move together, which directions carry the spread, and how many directions does the spread really use? You'll find the directions of greatest spread with the SVD, build a dataset where
they are exactly the wrong ones, and count the directions a dataset uses with the entropy you met in Part 1️⃣.

> ##### Learning Objectives
>
> - Understand covariance as "how features move together", and PCA as "rotate to the directions of greatest spread"
> - Implement PCA with the SVD of the centred data, and effective rank as the exponential of an entropy
> - Predict when the directions that carry the most variance are not the ones that carry the label
> - Use a shuffled-feature control to tell structure from noise
> - Recognise the trap in comparing representations with CKA

### 3️⃣ t-SNE and UMAP

A t-SNE or UMAP plot answers one question well: who is next to whom? It also tempts you to read three things it doesn't keep. You'll build the part of t-SNE that decides what it keeps, and the part of UMAP that does the same job differently.

> ##### Learning Objectives
>
> - Understand t-SNE as "match each point's neighbour distribution in 2D", built from a softmax and a KL divergence
> - Implement the neighbour probabilities, and see how perplexity sets each point's own scale
> - Implement UMAP's fuzzy memberships, and see why they are not normalised over the whole graph
> - Predict what a t-SNE plot does to cluster sizes, gaps and pure noise, then check
> - Measure whether two maps keep the same neighbours, against the level of chance

### 4️⃣ Least squares, ridge and logistic probes

Many lessons read a model by fitting a small model to its activations. What does the fit measure, and when does it fool you? You'll fit a probe that has more features than examples and memorises shuffled labels, see what a penalty does to it, and find what actually stops it.

> ##### Learning Objectives
>
> - Understand least squares as "the projection onto what the features can express", and ridge as "prefer small weights when the data can't decide"
> - Implement ridge regression in closed form, with an unpenalised intercept
> - Predict how train and test accuracy move as the penalty grows, on real labels and on shuffled ones
> - Use held-out accuracy on shuffled labels as a control for every probe, and find what it takes to stop a probe memorising

### 5️⃣ Bootstrap, Monte Carlo standard errors and permutation nulls

If you ran this again, how different could the number be, and could it have come from nothing at all? You'll put an interval on a number by resampling, test an effect against a null you build by shuffling, and see why twenty tests at the 5% level usually give you a "discovery".

> ##### Learning Objectives
>
> - Understand the bootstrap as "pretend the sample is the population and redo the study"
> - Implement a bootstrap interval and a permutation p-value, and check them by simulation
> - Compute the standard error of a Monte Carlo estimate
> - Predict how many of twenty null results come out significant, and correct for it

### 🎯 Held-out Quiz

Five questions that each change one thing about a run you made in this section, none of which we show you. You predict each result and write down why, then see what really happened and what a good mental model would have said.

> ##### Learning Objectives
>
> - Predict the result of a change to a run you made from the results you already have
> - Name the result your prediction rests on, and notice where your picture of a tool breaks

### ☆ Bonus

What this section doesn't show, further reading on each part, and two open questions to try on your own.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

This section needs no GPU. One cell in Part 1️⃣ downloads GPT-2 Small (about 0.5 GB) and runs it on three short texts; every other cell is a toy example that runs on the CPU in seconds. The saved outputs and
figures below, the quiz's key runs included, come from one fresh-kernel run of 23 seconds on a laptop with an RTX 5090, where GPT-2 Small peaked at about 0.64 GiB of GPU memory.
'''

# ! CELL TYPE: code
# ! FILTERS: [~]
# ! TAGS: []

from IPython import get_ipython

ipython = get_ipython()
ipython.run_line_magic("load_ext", "autoreload")
ipython.run_line_magic("autoreload", "2")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import math
import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from jaxtyping import Float
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from torch import Tensor

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter0_fundamentals"
section = "part7_foundations_toolkit"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part7_foundations_toolkit.tests as tests
import part7_foundations_toolkit.utils as utils

t.set_default_dtype(t.float64)

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Entropy, cross-entropy and KL divergence
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Can you skip this part?

Answer both questions before you open the dropdowns. If you get both right, skip to Part 2️⃣.

**1.** A model's cross-entropy loss on some text is 2.0 nats, and the entropy of the text itself is 1.5 nats. What is the KL divergence from the text's distribution to the model's?

<details>
<summary>Answer</summary>

0.5 nats. Cross-entropy is entropy plus KL, so 0.5 nats is what training could still remove.
</details>

**2.** Let $P = (0.5, 0.5)$ and $Q = (1, 0)$. Which of $D_{KL}(P \| Q)$ and $D_{KL}(Q \| P)$ is infinite?

<details>
<summary>Answer</summary>

$D_{KL}(P \| Q)$. $P$ produces the second outcome half the time, and $Q$ calls it impossible. $D_{KL}(Q \| P) = \log 2 \approx 0.69$, because $Q$ only ever produces the first outcome, and $P$ gives that outcome probability one half.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A language model is a compressor

Here's a fact that makes cross-entropy concrete. If a model says the next token has probability $q$, then a code built from the model can write that token down in $-\log_2 q$ bits: likely tokens get
short codes, surprising ones get long codes. Add that up over a text and you get the size, in bits, of the text compressed by the model. So **a language model's cross-entropy loss, measured in bits,
is a code length.**

Let's measure it. We'll load GPT-2 Small and ask how many bits per byte it needs for a paragraph of English, then compare with gzip, an ordinary compressor that knows nothing about language. As a
control that should fail, we'll do the same on random hexadecimal text, where there's nothing to learn: the best any code can do is 4 bits per character.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

gpt2, tokenizer = utils.load_gpt2(device)

PARAGRAPH = (
    "The keeper of the lighthouse climbed the hundred and twelve steps every evening, carrying a can of oil in one hand and a "
    "lantern in the other. By the time he reached the top, the sun had usually slipped behind the headland, and the sea below "
    "had turned the colour of slate. He trimmed the wick, wiped the great lens with a soft cloth, and lit the flame, which "
    "the glass bent into a single white beam that swept across the water once every ten seconds. Ships passing in the night "
    "relied on that beam to tell them where the rocks were, though few of the sailors ever learned the keeper's name. On clear "
    "nights he sat by the window with a cup of tea and a book, glancing up whenever the light came round, and on foggy nights "
    "he rang the bell by the door until the mist began to lift."
)
RANDOM_HEX = utils.random_hex(len(PARAGRAPH))

compression = {}
for name, text in {"English paragraph": PARAGRAPH, "random hex (control)": RANDOM_HEX}.items():
    compression[name] = (utils.gpt2_bits_per_byte(gpt2, tokenizer, text), utils.gzip_bits_per_byte(text))
    print(f"{name:21s} GPT-2: {compression[name][0]:.2f} bits/byte   gzip: {compression[name][1]:.2f} bits/byte")
utils.plot_compression(compression)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/compression.png" width="600">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">English paragraph     GPT-2: 1.06 bits/byte   gzip: 4.41 bits/byte
random hex (control)  GPT-2: 4.11 bits/byte   gzip: 4.65 bits/byte</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

On English, GPT-2 Small needs about a quarter of what gzip does: it has learned which words follow which, so most tokens cost it a fraction of a bit. On random hexadecimal text there is nothing to
predict. The best possible code spends exactly 4 bits per character, and GPT-2 lands just above it. gzip is about 0.65 bits above the floor, so the gap between the two shrinks to about half a bit. The
model's advantage was never magic. It came from structure in the text, and it goes when the structure does.

Cross-entropy and compression are the same quantity measured in different units. The rest of this part is about the quantity itself.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Surprise and extra surprise

You live in a town where 90% of days are sunny and 10% are rainy. Call that distribution $P$.

When something you gave probability $q$ happens, a natural measure of your surprise is $-\log q$. An outcome you were sure of ($q = 1$) doesn't surprise you at all. A one-in-a-million outcome
surprises you a lot. And surprises from independent events add up. (This is the code length from above, measured in nats instead of bits.)

If you know the true odds, a sunny day surprises you by $-\log 0.9 = 0.105$ nats and a rainy day by $-\log 0.1 = 2.303$. Averaged over a year, that's

$$0.9 \times 0.105 + 0.1 \times 2.303 = 0.325 \text{ nats per day.}$$

This is the **entropy** of the weather, $H(P)$: the surprise you can't avoid.

Now suppose you trust a forecaster who always says 50/50; call that $Q$. Every day surprises you by $-\log 0.5 = 0.693$, so your average surprise is 0.693 nats per day. This is the **cross-entropy** $H(P, Q)$: the average surprise of someone who believes $Q$ while the world runs on $P$.

The difference, $0.693 - 0.325 = 0.368$ nats per day, is the **extra surprise that comes from believing $Q$ instead of $P$**. That's the KL divergence:

$$
D_{KL}(P \,\|\, Q) = \sum_x p(x) \log \frac{p(x)}{q(x)} = H(P, Q) - H(P).
$$

Here are the numbers, and the picture:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

P = t.tensor([0.9, 0.1])  # how often it is sunny, rainy
Q = t.tensor([0.5, 0.5])  # the forecaster who always says 50/50

entropy = -t.special.xlogy(P, P).sum()
cross_entropy = -t.special.xlogy(P, Q).sum()
print(f"H(P) = {entropy:.6f}   H(P, Q) = {cross_entropy:.6f}   difference = {cross_entropy - entropy:.6f}")

fwd_terms = t.special.xlogy(P, P) - t.special.xlogy(P, Q)  # each outcome's share of KL(P || Q)
rev_terms = t.special.xlogy(Q, Q) - t.special.xlogy(Q, P)  # each outcome's share of KL(Q || P)
utils.plot_kl_weather(P, Q, fwd_terms, rev_terms)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/kl_weather.png" width="760">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">H(P) = 0.325083   H(P, Q) = 0.693147   difference = 0.368064</pre>

</details>

Three things in the right-hand panel come back again and again in the course:

- **One outcome's term can be negative.** On rainy days the 50/50 forecaster is *less* surprised than someone who knows the true odds, since $-\log 0.5 < -\log 0.1$. So rain contributes
  $0.1 \log(0.1/0.5) = -0.161$. Once you average under $P$, the total is never negative, and it's zero only when $Q = P$.
- **Calling a real outcome impossible costs infinity.** If $q(x) = 0$ for some $x$ with $p(x) > 0$, then $D_{KL}(P \| Q) = \infty$. Outcomes that $P$ never produces contribute nothing, whatever $Q$ says about them.
- **It isn't symmetric.** Swap the roles, so the world runs at 50/50 and you believe 90/10. Now it rains half the time, and each rainy day surprises you a lot: $D_{KL}(Q \| P) = 0.511$, not 0.368.

This is also why training with cross-entropy loss works. $H(P)$ is fixed by the data, so the only way to lower the cross-entropy is to lower the KL from the data to the model.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `kl_divergence`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `kl_divergence(p, q)`. It sums over the last dimension and works for any leading batch dimensions. A term where $p(x) = 0$ must count as 0, even if $q(x) = 0$ too. If $p(x) > 0$ and $q(x) = 0$, the result must be $\infty$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def kl_divergence(p: Float[Tensor, "... n"], q: Float[Tensor, "... n"]) -> Float[Tensor, "..."]:
    """KL(p || q) in nats, summed over the last dimension. p and q are probability vectors."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return (t.special.xlogy(p, p) - t.special.xlogy(p, q)).sum(-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_kl_divergence(kl_divergence)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1</summary>

`p * (p.log() - q.log())` is right whenever $p(x) > 0$. What does PyTorch give you for `0 * (-inf)`?
</details>

<details>
<summary>Hint 2</summary>

`t.special.xlogy(a, b)` computes `a * log(b)`, and returns 0 whenever `a == 0`.
</details>

<details>
<summary>Help - the hand values fail with the arguments the right way round.</summary>

The hand values to hit are $D_{KL}(P \| Q) = 0.368064$ and $D_{KL}(Q \| P) = 0.510826$. If your two numbers come out swapped, you're averaging under $q$ instead of $p$: the weights in front of the log must be the *first* argument.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which way round?

The 7.1 logit lens decodes each layer's residual stream into a distribution over the vocabulary. It then asks how close that distribution is to the model's final output. Here is a toy version with a
five-token vocabulary. After "The Eiffel Tower is in", the final layer puts 85% on " Paris", 10% on " France" and a little on the rest. Two lenses decode an earlier layer:

- **Lens A** knows nothing. It puts 20% on every token.
- **Lens B** is confident and almost right. It puts 98% on " Paris", but gives " France" a probability of $10^{-8}$.

**Make a prediction first:** which lens has the smaller $D_{KL}(p_{\text{final}} \,\|\, p_{\text{lens}})$? Which has the smaller $D_{KL}(p_{\text{lens}} \,\|\, p_{\text{final}})$?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

TOKENS = [" Paris", " France", " the", " Europe", " a"]
p_final = t.tensor([0.85, 0.10, 0.03, 0.01, 0.01])
lens_a = t.full((5,), 0.2)
lens_b = t.tensor([0.98, 1e-8, 0.01, 0.005, 0.005])
lens_b = lens_b / lens_b.sum()

lens_kl = {}
for name, lens in [("A", lens_a), ("B", lens_b)]:
    lens_kl[(name, "fwd")] = kl_divergence(p_final, lens).item()
    lens_kl[(name, "rev")] = kl_divergence(lens, p_final).item()
    print(
        f"lens {name}: KL(final || lens) = {lens_kl[(name, 'fwd')]:.2f}, KL(lens || final) = {lens_kl[(name, 'rev')]:.2f}"
    )
utils.plot_kl_lens(TOKENS, p_final, lens_a, lens_b, lens_kl)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/kl_lens.png" width="760">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">lens A: KL(final || lens) = 1.04, KL(lens || final) = 1.43
lens B: KL(final || lens) = 1.54, KL(lens || final) = 0.12</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

$D_{KL}(p_{\text{final}} \| p_{\text{lens}})$: lens A 1.04, lens B 1.54. $D_{KL}(p_{\text{lens}} \| p_{\text{final}})$: lens A 1.43, lens B 0.12.

$D_{KL}(p_{\text{final}} \| p_{\text{lens}})$ averages over what the *model* does. The model says " France" 10% of the time, and lens B calls that a one-in-a-hundred-million event. So B pays
$0.1 \times \log(0.1 / 10^{-8}) = 1.61$ nats on that one token. Lens A is never confidently wrong, so it never pays much. This direction asks: **does the lens cover everything the model considers?**

$D_{KL}(p_{\text{lens}} \| p_{\text{final}})$ averages over what the *lens* does. Lens B almost always says " Paris", which the model likes too, so it pays little. Lens A spends 60% of its mass on
tokens the model thinks are unlikely. This direction asks: **does the lens avoid what the model rules out?**

That's why 7.1 puts $p_L$ first: a lens that is confidently wrong about a token the model cares about should look bad. You'll meet the same choice in 14.7's balanced KL, and in the KL penalty of RLHF in 2.4.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - bits per byte on your own text

Paste your own text into `my_text` (some code, French, a list of numbers, a sentence you made up) and **predict first** whether GPT-2 Small beats gzip on it, and by how much. Then run the cell. Keep the text under about 3,000 characters.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_text = "Le gardien du phare montait chaque soir les cent douze marches, une boîte d'huile dans une main et une lanterne dans l'autre."

print(f"GPT-2: {utils.gpt2_bits_per_byte(gpt2, tokenizer, my_text):.2f} bits/byte   gzip: {utils.gzip_bits_per_byte(my_text):.2f} bits/byte")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">GPT-2: 2.34 bits/byte   gzip: 7.43 bits/byte</pre>

</details>

Short texts are unfair to gzip, which pays for its own header and has little to learn from. GPT-2's advantage is largest where it has seen similar text during training.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- Surprise is $-\log q$. Entropy is the average surprise of someone who knows the true distribution, and cross-entropy is the average surprise of someone who believes another one. A language model's
  cross-entropy in bits is a code length, which is why GPT-2 compresses English far better than gzip, and random text not at all.
- KL divergence is the average extra surprise you get from believing $Q$ while the world runs on $P$. It equals cross-entropy minus entropy.
- It is zero only when $Q = P$. It is infinite when $Q$ rules out something $P$ does. It ignores outcomes $P$ never produces.
- The first argument decides whose behaviour you average over, so the two directions can rank the same candidates in opposite orders.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Covariance, whitening, PCA and effective rank
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Can you skip this part?

Answer both questions before you open the dropdowns. If you get both right, skip to Part 3️⃣.

**1.** You have a centred matrix of 100 activation vectors, each with 768 features. What shape is its covariance matrix, and what does the entry in row $i$, column $j$ tell you?

<details>
<summary>Answer</summary>

768 by 768. Entry $(i, j)$ says how features $i$ and $j$ move together across the 100 vectors: positive if they rise and fall together, negative if one rises when the other falls, zero if they're unrelated. The diagonal holds each feature's variance.
</details>

**2.** The first principal component of a dataset keeps 99% of its variance. Does it follow that a probe reading only that component can separate your two classes?

<details>
<summary>Answer</summary>

No. Variance measures how spread out the data is, not whether the spread has anything to do with your labels. The label can sit in a direction with almost no variance, and PCA will throw that direction away first.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Covariance, by hand

Take four points in the plane: $(0, 0)$, $(2, 1)$, $(4, 3)$ and $(6, 4)$. They lie almost on a straight line. Subtract the mean $(3, 2)$ and you get $(-3, -2)$, $(-1, -1)$, $(1, 1)$ and $(3, 2)$.

The **covariance matrix** collects how much each feature varies and how the features vary together. For centred data $X_c$ with $n$ rows it's $\frac{1}{n-1} X_c^\top X_c$. Here the variance of $x$ is
$(9 + 1 + 1 + 9)/3 = 6.67$, the variance of $y$ is $(4 + 1 + 1 + 4)/3 = 3.33$, and the covariance is $(6 + 1 + 1 + 6)/3 = 4.67$. The positive covariance says that $x$ and $y$ rise together.

The picture to carry around is **"rotate to the directions of greatest spread"**. The four points are spread almost entirely along one line. If we turn our axes to point along that line, and across
it, the covariance matrix becomes diagonal: one big number for the spread along the line and one small number for the spread across it. Those two numbers are the eigenvalues of the covariance matrix,
and the two directions are its eigenvectors. That rotation is **principal component analysis (PCA)**.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

points = t.tensor([[0.0, 0.0], [2.0, 1.0], [4.0, 3.0], [6.0, 4.0]])
centred = points - points.mean(0)
covariance = centred.T @ centred / (len(points) - 1)
eigenvalues, eigenvectors = t.linalg.eigh(covariance)  # in increasing order

print("covariance matrix:")
print(covariance)
print(f"eigenvalues: {eigenvalues[1]:.3f} (along the line) and {eigenvalues[0]:.3f} (across it)")
print(f"share of the spread along the line: {eigenvalues[1] / eigenvalues.sum():.1%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">covariance matrix:
tensor([[6.6667, 4.6667],
        [4.6667, 3.3333]])
eigenvalues: 9.955 (along the line) and 0.045 (across it)
share of the spread along the line: 99.6%</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We don't need to find eigenvectors of a $d \times d$ matrix. The **singular value decomposition** of the centred data does the same job directly. Write $X_c = U S V^\top$. The rows of $V^\top$ are the
principal components, in decreasing order of variance, and the variance along component $i$ is $s_i^2 / (n - 1)$. The projections of the data onto the components are $X_c V = U S$.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `pca_svd`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `pca_svd(X, k)`. It takes a data matrix of shape `(n, d)` and returns, for the top `k` components:

- `components`, with shape `(k, d)`: each row is a unit vector;
- `ratios`, with shape `(k,)`: the share of the **total** variance (summed over all $d$ components) that each component keeps;
- `projections`, with shape `(n, k)`: where each centred data point lands along each component.

Remember to centre the data first. The signs of the components are arbitrary, so the test compares them up to sign.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def pca_svd(
    X: Float[Tensor, "n d"], k: int
) -> tuple[Float[Tensor, "k d"], Float[Tensor, " k"], Float[Tensor, "n k"]]:
    """Top-k principal components of X: (components, explained-variance ratios, projections of the centred data)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    centred = X - X.mean(0)
    _, S, Vh = t.linalg.svd(centred, full_matrices=False)
    variances = S**2 / (len(X) - 1)
    components = Vh[:k]
    return components, variances[:k] / variances.sum(), centred @ components.T
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_pca_svd(pca_svd)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.linalg.svd(centred, full_matrices=False)` returns `U, S, Vh`, with `Vh` of shape `(min(n, d), d)`. The components are its first `k` rows. The variances are `S**2 / (n - 1)`, and each ratio divides one of them by the sum over *all* of them, not just the top `k`.
</details>

<details>
<summary>Help - my components don't match scikit-learn's.</summary>

The usual cause is skipping the centring. Without it, the first "component" is mostly the direction from the origin to the mean of the data, which carries no information about how the data varies. The test data has a large offset to catch exactly this.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A dataset where the spread points the wrong way

PCA keeps the directions with the most variance. That's a statement about spread. Nothing in it mentions labels. So here is a dataset built to catch out anyone who forgets that. It has 400 points in 5
dimensions, rotated so no single coordinate gives anything away. One direction is loud (standard deviation 4) and has nothing to do with the label. Three are quiet noise. And one is very quiet
(standard deviation 0.1), but it shifts by $\pm 0.3$ with the label: a gap of six standard deviations.

**Make a prediction first:** what share of the variance does the first principal component keep, and how well can a probe on the first component alone tell the two classes apart? What about a probe on the last component?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

X_hidden, y_hidden = utils.hidden_label_dataset()
train, test = slice(0, 200), slice(200, 400)
X_t = t.tensor(X_hidden)
# Fit PCA on the training rows only, then project every row with those components, so the held-out rows stay unseen.
components, ratios, _ = pca_svd(X_t[train], 5)
proj = ((X_t - X_t[train].mean(0)) @ components.T).numpy()

print("share of the variance kept by each component:", np.round(ratios.numpy(), 3))
for name, column in (("first", 0), ("last", -1)):
    feature = proj[:, [column]]
    probe = LogisticRegression().fit(feature[train], y_hidden[train])
    print(f"probe on the {name} component alone: held-out accuracy {probe.score(feature[test], y_hidden[test]):.1%}")
probe = LogisticRegression().fit(X_hidden[train], y_hidden[train])
print(f"probe on all five original coordinates: held-out accuracy {probe.score(X_hidden[test], y_hidden[test]):.1%}")
utils.plot_pca_trap(X_hidden, y_hidden, proj, ratios.numpy())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/pca_trap.png" width="760">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">share of the variance kept by each component: [0.943 0.019 0.017 0.015 0.006]
probe on the first component alone: held-out accuracy 55.0%
probe on the last component alone: held-out accuracy 99.5%
probe on all five original coordinates: held-out accuracy 100.0%</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

The first component keeps 94.3% of the variance, and a probe on it is at chance: both classes sit on top of each other along it. The last component keeps 0.6% of the variance, and a probe on it
separates the classes almost perfectly. The label was in the quietest direction, and PCA ranks directions by loudness.

Two lessons. First, "I kept 95% of the variance" is not "I kept the information I care about". If you reduce activations with PCA before probing, steering or comparing, check that the thing you care
about survives. Second, the full data doesn't have this problem (the probe on all five coordinates is fine): the loss comes from throwing directions away.

The failing control here is the first component. It looks like the star and does nothing.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Effective rank: how many directions does the spread really use?

A $d$-dimensional dataset can use all $d$ directions equally, or it can squeeze almost all its spread into one or two. We want a number that says how many directions are really in use.

Divide each variance by their total, and you get a distribution over directions: $p_i = \lambda_i / \sum_j \lambda_j$. If it's spread evenly over $d$ directions, the entropy is $\log d$. If it's
concentrated on one, the entropy is $0$. So take the entropy from [Part 1️⃣](#1-entropy-cross-entropy-and-kl-divergence) and undo the log:

$$
\text{effective rank} = \exp\Big(-\sum_i p_i \log p_i\Big).
$$

It's $d$ for perfectly even spread, 1 for a single direction, and a smooth number in between. (You'll meet the same trick as *perplexity* in Part 3️⃣.)
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `effective_rank`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `effective_rank(X)` for a data matrix of shape `(n, d)`. Centre the data, get the variances along the principal directions, normalise them into a distribution, and return the exponential of its entropy.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def effective_rank(X: Float[Tensor, "n d"]) -> Float[Tensor, ""]:
    """exp(entropy) of the normalised variances along the principal directions of X."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    singular_values = t.linalg.svdvals(X - X.mean(0))
    p = singular_values**2 / (singular_values**2).sum()
    return t.exp(-t.special.xlogy(p, p).sum())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_effective_rank(effective_rank)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

You don't need the covariance matrix. The squared singular values of the centred data are proportional to the variances, and the factor $1/(n-1)$ cancels when you normalise. `t.special.xlogy(p, p)` gives you $p \log p$ with $0 \log 0 = 0$.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Whitening

Sometimes you don't want to keep the loud directions, you want to level them. **Whitening** rotates to the principal directions and then divides each by its standard deviation, so every direction is
equally loud and the covariance becomes the identity. It's how you stop a few loud directions from dominating a distance or a probe. We've written it for you:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rng = np.random.default_rng(0)
cloud = t.tensor(rng.normal(size=(500, 2)) @ np.array([[3.0, 1.5], [0.0, 0.5]]))  # a long, thin, tilted cloud
centred = cloud - cloud.mean(0)
cov = centred.T @ centred / (len(cloud) - 1)
eigenvalues, eigenvectors = t.linalg.eigh(cov)
whitened = centred @ eigenvectors / eigenvalues.sqrt()  # rotate to the principal directions, then equalise them

print("covariance before:")
print(cov.numpy().round(2))
print("covariance after whitening:")
print((whitened.T @ whitened / (len(cloud) - 1)).numpy().round(2))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">covariance before:
[[8.74 4.38]
 [4.38 2.43]]
covariance after whitening:
[[1. 0.]
 [0. 1.]]</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How many directions does noise use?

**Make a prediction first:** 200 samples of 512-dimensional isotropic noise (every feature an independent standard normal) have no structure at all, so every direction is equally loud. What effective rank do you expect? (Careful: there are only 200 samples.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

noise = t.tensor(np.random.default_rng(0).normal(size=(200, 512)))
print(f"effective rank of 200 samples of 512-d noise: {effective_rank(noise):.1f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">effective rank of 200 samples of 512-d noise: 163.5</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Not 512, and not even 199. Centring 200 samples leaves at most 199 directions with any variance at all, and even among those the sample's variances are uneven: a finite sample of noise always has a
few directions louder than the rest. The result of about 164 is far below the 512 of the "true" noise. **Effective rank is limited by the number of samples as
well as the structure of the data.** When you compare effective ranks, compare them at the same number of samples.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now a control that should fail. Take data with real structure: 64 features driven by 5 hidden factors, plus a little noise. Then shuffle each feature's values independently, so the features keep their
individual distributions but stop moving together. The correlations vanish, so the spectrum should go flat.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

structured = utils.correlated_features()
shuffled = np.stack([np.random.default_rng(i).permutation(structured[:, i]) for i in range(structured.shape[1])], axis=1)

spectra = {}
for name, data in (("structured", structured), ("each feature shuffled", shuffled)):
    data = t.tensor(data)
    spectra[name] = t.linalg.svdvals(data - data.mean(0)).numpy() ** 2
    print(f"{name:22s} effective rank {effective_rank(data):.1f} of 64")
utils.plot_scree(spectra, "Shuffling each feature flattens the spectrum")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/scree.png" width="600">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">structured             effective rank 5.3 of 64
each feature shuffled  effective rank 53.1 of 64</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

The structured data has about five loud directions and a floor of noise, and an effective rank of about 5. After shuffling each feature separately, every direction is about as loud as every other, and
the effective rank jumps to about 53 out of 64. It doesn't reach 64 because a finite sample is never perfectly isotropic, as you saw above. The drop from 53 to 5 is the structure: features moving
together.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## CKA: a similarity between representations, and its trap

Centred kernel alignment (CKA) compares two representations of the *same* $n$ examples, say two layers or two models. It builds an $n \times n$ similarity matrix for each (how alike every pair of
examples is) and then measures how well the two similarity matrices correlate: 1 means the two representations see the same relationships, 0 means unrelated. **The trap:** when the number of features
$d$ is much larger than the number of examples $n$, two matrices of unrelated noise still score high. For independent noise, linear CKA is about $d/(d+n)$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA between two (n, d) feature matrices for the same n examples."""
    X, Y = X - X.mean(0), Y - Y.mean(0)
    return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


n = 1024
rng = np.random.default_rng(0)
print(f"{'features d':>10}  {'CKA of two unrelated noise matrices':>36}  {'d / (d + n)':>11}")
for d in (16, 256, 4096, 16384):
    print(f"{d:>10}  {linear_cka(rng.normal(size=(n, d)), rng.normal(size=(n, d))):>36.3f}  {d / (d + n):>11.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">features d   CKA of two unrelated noise matrices  d / (d + n)
        16                                 0.016        0.015
       256                                 0.201        0.200
      4096                                 0.801        0.800
     16384                                 0.941        0.941</pre>

</details>

With 1,024 examples and 16,384 features, two unrelated noise matrices score 0.94. A high CKA only means something next to a control with the same $n$ and $d$. Go deeper: the PRH chapter (19.1) builds on exactly this check.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- The covariance matrix says how features move together. PCA rotates to its eigendirections, "the directions of greatest spread", and you compute it from the SVD of the *centred* data. Without centring, the first component points at the mean.
- PCA ranks directions by variance, not by relevance. A dataset can keep 95% of its variance in a direction that carries none of the label, and put the label in the quietest direction of all.
- Effective rank is the exponential of the entropy of the normalised variances: how many directions the spread really uses. It depends on the number of samples (200 samples of 512-d noise give about
  164, not 512), and it collapses when features move together. Shuffling each feature independently is the control that flattens it.
- Whitening equalises all directions. CKA compares two representations, and with more features than examples it scores unrelated noise as similar.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ t-SNE and UMAP
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Can you skip this part?

**1.** In a t-SNE plot of activations, cluster X is drawn three times wider than cluster Y. What does that tell you about how spread out they are in activation space?

<details>
<summary>Answer</summary>

Almost nothing. t-SNE gives every point its own neighbourhood scale, so tight and loose clusters come out about the same size. Measure the spread in the original space.
</details>

**2.** You run t-SNE on 300 activation vectors with perplexity 2, and you see dozens of small clumps. Is that evidence of dozens of groups?

<details>
<summary>Answer</summary>

No. At perplexity 2, each point only looks at about two neighbours, and t-SNE draws clumps like these even for pure Gaussian noise. Before you believe the clumps, compare against a noise or shuffled-label control at the same settings.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Three clusters

Here are 300 points in three clusters of 100. A and C are spread out (standard deviation 1.0). B is ten times tighter (0.1). C sits four times further from B than A does. Next to the data is what t-SNE draws.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

X3, y3 = utils.three_clusters()
Z30 = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X3)
size_data, gap_data = utils.cluster_stats(X3, y3)
size_30, gap_30 = utils.cluster_stats(Z30, y3)
print(f"in the data:        radius A/B = {size_data:.2f}, gap(B, C) / gap(A, B) = {gap_data:.2f}")
print(f"t-SNE (perplexity 30): radius A/B = {size_30:.2f}, gap(B, C) / gap(A, B) = {gap_30:.2f}")
utils.plot_three_clusters(X3, Z30, y3, perp=30)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/tsne_sizes.png" width="760">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">in the data:        radius A/B = 9.34, gap(B, C) / gap(A, B) = 3.96
t-SNE (perplexity 30): radius A/B = 0.99, gap(B, C) / gap(A, B) = 1.00</pre>

</details>

The three blobs come out the same size: the ratio of A's radius to B's is 0.99, against 9.3 in the data. They're also evenly spaced: the gap ratio is 1.00, against 4.0 in the data. t-SNE hasn't failed here. It is built to keep one thing, who is next to whom, and it throws the rest away. Here's how.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## t-SNE in three steps

**Step 1: each point picks its neighbours, at its own scale.** For every point $i$, t-SNE turns distances into probabilities that answer one question: if $i$ picked a neighbour at random, how likely
is it to pick $j$? Near points get high probability, and far points get almost none. It's a softmax over negative squared distances, with a temperature set separately for each point:

$$
p_{j|i} = \frac{\exp\left(-\|x_i - x_j\|^2 / 2\sigma_i^2\right)}{\sum_{k \neq i} \exp\left(-\|x_i - x_k\|^2 / 2\sigma_i^2\right)}.
$$

The width $\sigma_i$ is chosen so that point $i$ has about `perplexity` effective neighbours. (Perplexity is the effective-rank trick from Part 2️⃣, applied to one row: the exponential of its
entropy.) A dense cluster needs a narrow Gaussian for that, and a sparse one needs a wide Gaussian. **This is where cluster size disappears.** In our data, points in B get $\sigma \approx 0.05$, and
points in A and C get $\sigma \approx 0.5$, ten times wider. So every point sees "about 30 neighbours", however spread out its cluster is.

**Step 2: ask the same question in 2D, with heavier tails.** The 2D map defines neighbour probabilities $q_{ij}$ in much the same way, but with a Student-t kernel $(1 + \|y_i - y_j\|^2)^{-1}$ in place
of the Gaussian. Because its tails are heavy, moderately distant points can be placed much further apart without much cost. That is what opens up clean gaps between clusters. The width of a gap
carries no meaning.

**Step 3: move the 2D points until the two sets of answers match.** t-SNE minimises $D_{KL}(P \,\|\, Q)$, the direction from [Part 1️⃣](#1-entropy-cross-entropy-and-kl-divergence). Two points that are
neighbours in the data but far apart in the map ($p$ large, $q$ small) cost a lot. Two points that aren't neighbours but sit fairly close in the map ($p$ small, $q$ larger) cost little. So the map is
careful to keep neighbours together, and relaxed about everything else.

In fact t-SNE symmetrises the probabilities, $p_{ij} = (p_{j|i} + p_{i|j}) / 2n$, so each pair gets one number. That doesn't change anything above.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `conditional_neighbour_probs`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement step 1 for given widths `sigmas`. Return the matrix whose row $i$ is $p_{\cdot | i}$. The diagonal must be zero, since a point never picks itself.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def conditional_neighbour_probs(X: Float[Tensor, "n d"], sigmas: Float[Tensor, " n"]) -> Float[Tensor, "n n"]:
    """P[i, j] = p(j | i): the probability that point i picks j as its neighbour, using a Gaussian of
    width sigmas[i] centred on x_i. The diagonal is zero and every row sums to one."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    sq_dists = t.cdist(X, X).pow(2)
    logits = -sq_dists / (2 * sigmas[:, None] ** 2)
    logits.fill_diagonal_(-math.inf)
    return logits.softmax(dim=-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_conditional_neighbour_probs(conditional_neighbour_probs)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1</summary>

`t.cdist(X, X)` gives you all the pairwise distances. Each row is then a softmax over negative squared distances divided by $2\sigma_i^2$.
</details>

<details>
<summary>Hint 2</summary>

If you set a logit to `-inf` before the softmax, it gets probability exactly 0. `fill_diagonal_` does that for the whole diagonal.
</details>

<details>
<summary>Help - my function passes the easy cases and fails the brute-force one.</summary>

Check that row $i$ divides by its own $\sigma_i$, not by one shared number. `sigmas[:, None]` turns the vector of widths into a column, so that each row of the distance matrix meets its own width.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We've written `sigmas_for_perplexity` for you. It runs a binary search for each point's $\sigma_i$, using the function you just wrote, until the row's perplexity (the exponential of its entropy) hits the target. Run it on the three clusters and look at the widths:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sigmas = utils.sigmas_for_perplexity(t.tensor(X3), 30.0, conditional_neighbour_probs)
for k, name in enumerate(utils.CLUSTER_NAMES):
    print(f"cluster {name}: median sigma = {sigmas[t.tensor(y3 == k)].median():.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">cluster A (spread 1.0): median sigma = 0.523
cluster B (spread 0.1): median sigma = 0.051
cluster C (spread 1.0, far away): median sigma = 0.502</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What a t-SNE plot can and can't tell you

**Make a prediction first:** 300 points drawn from a 50-dimensional standard Gaussian contain no clusters at all. What will t-SNE draw at perplexity 2, 30 and 100?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

noise_50d = np.random.default_rng(1).normal(size=(300, 50))
noise_maps = {
    f"perplexity {perp:g}": TSNE(n_components=2, perplexity=perp, init="pca", random_state=0).fit_transform(noise_50d)
    for perp in (2.0, 30.0, 100.0)
}
utils.plot_tsne_maps(noise_maps, "300 points of 50-dimensional Gaussian noise (there are no clusters)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/tsne_noise.png" width="760">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

At perplexity 2, each point only cares about its two nearest neighbours, and those tiny neighbourhoods get pulled into tight clumps. The result is dozens of "clusters" made from pure noise. At 30 and
100, the same data comes out as one roughly even disc. Any cluster in a t-SNE plot needs a control at the same settings before you believe it: noise, shuffled labels or a different seed. 11.1 runs
exactly these controls.
</details>

| You can read off | You can't read off |
|---|---|
| Which points are each other's neighbours | Cluster sizes, because each point has its own scale |
| Whether groups separate, once a noise control at the same settings doesn't | Distances between clusters, because of the heavy tails |
| | Density, or where a new point would go. scikit-learn's t-SNE has no `transform`, so placing new points means refitting everything. That's why 11.1 calls its t-SNE comparison transductive. |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## UMAP: fuzzy memberships

UMAP asks the same question with a different tool. Instead of probabilities that sum to one in each row, it gives every point a **fuzzy membership** in each of its $k$ nearest neighbours' neighbourhoods, a strength between 0 and 1.

- Each point's **nearest neighbour gets membership exactly 1**: nobody is left unconnected.
- Further neighbours fall off as $\exp(-(d - \rho_i) / \sigma_i)$, where $\rho_i$ is the distance to the nearest neighbour. Like t-SNE, each point has its own scale $\sigma_i$, chosen so that its $k$ memberships add up to $\log_2 k$. That's where cluster size disappears again.
- Two points can each claim the other. The two claims $a$ and $b$ are combined as $a + b - ab$, a "fuzzy or".

The map is then moved until its own memberships match these, with a cross-entropy over edges: pull together pairs that have high membership, push apart pairs that don't. The fall-off is per point, and
the memberships are **not** divided by a total over the whole graph. A tempting shortcut, "make them probabilities by dividing by the grand total", would shrink every membership to about $1/(nk)$ and
the nearest neighbour would no longer be a certain member.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `fuzzy_memberships`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement `fuzzy_memberships(X, k)`, returning the symmetric $n \times n$ matrix of memberships, with a zero diagonal. For each point, find its $k$ nearest neighbours (not itself) and their distances
$d$, take $\rho$ as the smallest of them, and get $\sigma$ from `utils.umap_sigmas(knn_dists, rhos, target)` with `target = log2(k)`. The membership of neighbour $j$ is
$\exp(-\max(d_{ij} - \rho_i, 0) / \sigma_i)$, and every other pair starts at 0. Then combine the two directions with $a + b - ab$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def fuzzy_memberships(X: Float[Tensor, "n d"], k: int) -> Float[Tensor, "n n"]:
    """UMAP's symmetric fuzzy membership matrix from each point's k nearest neighbours."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n = len(X)
    dists = t.cdist(X, X)
    dists.fill_diagonal_(math.inf)  # a point is not its own neighbour
    knn_dists, knn_idx = dists.topk(k, largest=False)
    rhos = knn_dists[:, 0]
    sigmas = utils.umap_sigmas(knn_dists, rhos, math.log2(k))
    strengths = t.exp(-(knn_dists - rhos[:, None]).clamp(min=0) / sigmas[:, None])
    directed = t.zeros(n, n, dtype=X.dtype)
    directed.scatter_(1, knn_idx, strengths)
    return directed + directed.T - directed * directed.T
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_fuzzy_memberships(fuzzy_memberships)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1</summary>

`dists.topk(k, largest=False)` returns the `k` smallest distances in each row and their indices. Set the diagonal of `dists` to infinity first, so that no point picks itself.
</details>

<details>
<summary>Hint 2</summary>

`directed.scatter_(1, knn_idx, strengths)` writes row $i$'s strengths into the columns of its neighbours. The "fuzzy or" is `directed + directed.T - directed * directed.T`.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

W = fuzzy_memberships(t.tensor(X3), 15)
nearest_neighbour_strength = t.stack([W[i][W[i] > 0].max() for i in range(len(W))])
print(f"memberships: {(W > 0).sum().item() // 2} edges among {len(W)} points")
print(f"smallest, over all points, of the strongest membership: {nearest_neighbour_strength.min():.2f}")
for k, name in enumerate(utils.CLUSTER_NAMES):
    print(f"cluster {name}: median total membership per point = {W[t.tensor(y3 == k)].sum(-1).median():.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">memberships: 2853 edges among 300 points
smallest, over all points, of the strongest membership: 1.00
cluster A (spread 1.0): median total membership per point = 6.00
cluster B (spread 0.1): median total membership per point = 6.03
cluster C (spread 1.0, far away): median total membership per point = 6.13</pre>

</details>

Every point is certain of its nearest neighbour, and a tight cluster (B) and a loose one (A) hand each of their points about the same amount of membership. As with t-SNE, the per-point scale removes
the size difference before the map is drawn, so the same table applies: you can read off who is next to whom, not how big a cluster is. UMAP pictures often look cleaner than t-SNE's. That is not
evidence that UMAP found more structure.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Do two maps keep the same neighbours?

How do you check a map, or compare two? Ask whether each point's $k$ nearest neighbours in one representation are also among its $k$ nearest in the other. The **mutual $k$-NN overlap** is the average
fraction that agree, between 0 and 1. Its level of chance is $k/(n-1)$: two unrelated layouts of $n$ points share about that fraction by luck. A control that shuffles which point goes where must land
there. The same check works between two layers, two models or a layer and its 2D map; 12.7 and the PRH chapter (19.1) use it on real representations.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

K = 10
Z5 = TSNE(n_components=2, perplexity=5, init="pca", random_state=0).fit_transform(X3)
Z15 = TSNE(n_components=2, perplexity=15, init="pca", random_state=0).fit_transform(X3)
unrelated_map = Z30[np.random.default_rng(1).permutation(len(Z30))]  # same layout, points shuffled

print(f"chance level k / (n - 1) = {K / (len(X3) - 1):.3f}")
for name, Z in (("t-SNE, perplexity 5", Z5), ("t-SNE, perplexity 15", Z15), ("t-SNE, perplexity 30", Z30), ("shuffled map (control)", unrelated_map)):
    print(f"{name:24s} keeps {utils.knn_overlap(X3, Z, K):.2f} of each point's {K} nearest neighbours")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">chance level k / (n - 1) = 0.033
t-SNE, perplexity 5      keeps 0.75 of each point's 10 nearest neighbours
t-SNE, perplexity 15     keeps 0.83 of each point's 10 nearest neighbours
t-SNE, perplexity 30     keeps 0.87 of each point's 10 nearest neighbours
shuffled map (control)   keeps 0.04 of each point's 10 nearest neighbours</pre>

</details>

t-SNE keeps most of each point's 10 nearest neighbours at all three perplexities (0.75 to 0.87, against a chance level of 0.03), and the most at perplexity 30. The shuffled control lands at chance, as it must.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The section's figure

Three of this section's results, each next to a control that should fail: the two lenses in both KL directions;
GPT-2 against gzip on English and on random text; and the size t-SNE draws for cluster A next to cluster B, for clusters of different spread and for a control where both have the same spread.
The first two panels come from Part 1. If you skipped it, the cell recomputes them with reference code (this loads GPT-2 Small).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

if "lens_kl" not in globals() or "compression" not in globals():  # Part 1 was skipped: recompute its two results
    lens_kl, compression = utils.part1_results(device)

X_equal, y_equal = utils.three_clusters(spread_b=1.0)  # the control: B is as spread out as A
Z_equal = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X_equal)
size_equal_data, _ = utils.cluster_stats(X_equal, y_equal)
size_equal_30, _ = utils.cluster_stats(Z_equal, y_equal)
print(f"A/B radius ratio, spreads 1.0 and 0.1: data {size_data:.2f}, t-SNE {size_30:.2f}")
print(f"A/B radius ratio, spreads 1.0 and 1.0: data {size_equal_data:.2f}, t-SNE {size_equal_30:.2f}")
utils.plot_signature(
    lens_kl,
    compression,
    {"A and B differ in spread": (size_data, size_30), "control: equal spreads": (size_equal_data, size_equal_30)},
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/foundations_signature.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">A/B radius ratio, spreads 1.0 and 0.1: data 9.34, t-SNE 0.99
A/B radius ratio, spreads 1.0 and 1.0: data 0.93, t-SNE 0.98</pre>

</details>

<details>
<summary>Help - how should I read this figure?</summary>

Left: lens B wins when you average under the lens (0.12 against 1.43) and loses when you average under the model (1.54 against 1.04), and the reverse for lens A. No lens is "closest" until you say which direction.

Middle: GPT-2 needs 1.06 bits per byte on English against gzip's 4.41, and on random hexadecimal text 4.11 against 4.65, close to the 4 bits that is the best any code can do. The model's advantage was structure, and it goes when the structure does.

Right: in the data cluster A is 9.34 times wider than cluster B, and t-SNE at perplexity 30 draws them at 0.99. The control gives B the same spread as A. The data's ratio is then 0.93 and the map's 0.98.
The map's ratio sits near 1 whether or not the true sizes differ, so you can't read a size off a t-SNE picture.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - change the perplexity

Change the perplexities in the loop below and rerun. Which settings leave the radius ratio near 1, and does any setting let some of the real size difference show through? Compare the median widths $\sigma$ that `sigmas_for_perplexity` picks for each cluster.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for perp in (5, 10, 50):
    Z = TSNE(n_components=2, perplexity=perp, init="pca", random_state=0).fit_transform(X3)
    widths = utils.sigmas_for_perplexity(t.tensor(X3), float(perp), conditional_neighbour_probs)
    medians = [round(widths[t.tensor(y3 == k)].median().item(), 3) for k in range(3)]
    print(f"perplexity {perp:>3}: radius A/B = {utils.cluster_stats(Z, y3)[0]:.2f}, median sigma per cluster {medians}")
utils.plot_three_clusters(X3, Z, y3, perp=perp)  # the map for the last perplexity in the loop

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/tsne_perplexity.png" width="760">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">perplexity   5: radius A/B = 1.00, median sigma per cluster [0.181, 0.018, 0.185]
perplexity  10: radius A/B = 1.12, median sigma per cluster [0.273, 0.026, 0.264]
perplexity  50: radius A/B = 1.00, median sigma per cluster [0.748, 0.073, 0.733]</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

At perplexities 5, 10 and 50 the radius ratio stays between 1.00 and 1.12, against 9.34 in the data. Perplexity 10 lets a little of the difference through, and nothing like the real ratio.

The widths show why. Each cluster's median $\sigma$ grows with the perplexity (A's goes from 0.18 to 0.75), but A's $\sigma$ stays about ten times B's at all three settings, which is exactly the ratio of their spreads.
The per-point scale keeps pace with each cluster's own scale, so every point still sees about the same number of neighbours however spread out its cluster is. The map shown is for perplexity 50.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- t-SNE turns distances into neighbour probabilities, with one scale per point, then moves 2D points until a heavy-tailed version of the same probabilities matches under $D_{KL}(P \| Q)$.
- UMAP gives each point fuzzy memberships in its nearest neighbours: the nearest has strength 1, the others fall off at a per-point scale, and nothing is normalised over the whole graph.
- Both keep who is next to whom. Cluster sizes, gaps and density are not preserved.
- Low perplexity makes clumps out of noise. Check every picture against a control at the same settings, and check how many neighbours a map keeps against the level of chance, $k/(n-1)$.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Least squares, ridge and logistic probes
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Can you skip this part?

Answer both questions before you open the dropdowns. If you get both right, skip to Part 5️⃣.

**1.** A probe on 768 features is trained on 500 examples and gets 100% on them. On the same probe, shuffled labels also give 100% on the training examples. What does that say about the real-label 100%?

<details>
<summary>Answer</summary>

Nothing. The probe can fit any labels, so fitting these ones shows no sign that it found a pattern. Only accuracy on examples it hasn't seen, set beside the same measurement on shuffled labels, says anything.
</details>

**2.** In ridge regression, why is the intercept left out of the penalty?

<details>
<summary>Answer</summary>

A penalty on the intercept pulls the predictions towards zero rather than towards the mean of the labels, so adding 100 to every label would change the fitted weights. Leave the intercept out of the penalty and shifting every label just shifts the intercept.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A probe that memorises

A **probe** is a small model fitted to a network's activations to see what they contain: "can a linear readout of this layer tell the two classes apart?" Here is the failure to watch for. We'll give a
logistic-regression probe 512 features and 200 training examples, and labels that are a coin flip, so that there is nothing to find. Then we'll test it on 200 fresh examples.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for seed in range(3):
    train_acc, test_acc = utils.shuffled_label_probe(n_train=200, d=512, seed=seed)
    print(f"seed {seed}: train accuracy {train_acc:.2f}, held-out accuracy {test_acc:.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">seed 0: train accuracy 1.00, held-out accuracy 0.47
seed 1: train accuracy 1.00, held-out accuracy 0.53
seed 2: train accuracy 1.00, held-out accuracy 0.45</pre>

</details>

On every seed the probe gets every training example right, and sits at chance on new ones. Its training accuracy told us nothing about the labels, only that 512 features are enough room to write down 200 coin flips. The rest of this part says why, and what a penalty does about it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A line through three points, by hand

Take three points: $(0, 1)$, $(1, 3)$ and $(2, 2)$. A line $\hat y = a + b x$ can't pass through all three. Least squares picks the line whose vertical misses are, in total, as small as possible.
The slope is the covariance of $x$ and $y$ divided by the variance of $x$, which is $1/2 = 0.5$ here, and the line passes through the point of means, $(1, 2)$. Let's compute it, and look at what's left over.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

x3, y3_line = t.tensor([0.0, 1.0, 2.0]), t.tensor([1.0, 3.0, 2.0])
slope = ((x3 - x3.mean()) * (y3_line - y3_line.mean())).sum() / ((x3 - x3.mean()) ** 2).sum()
intercept = y3_line.mean() - slope * x3.mean()
fitted = intercept + slope * x3
residual = y3_line - fitted
print(f"slope {slope:.2f}, intercept {intercept:.2f}")
print(f"fitted values {fitted.numpy()}, residual {residual.numpy()}")
print(f"residual dot the all-ones column: {residual.sum():.2f}   residual dot x: {residual @ x3:.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">slope 0.50, intercept 1.50
fitted values [1.5 2.  2.5], residual [-0.5  1.  -0.5]
residual dot the all-ones column: 0.00   residual dot x: 0.00</pre>

</details>

Look at the residual: $(-0.5, 1, -0.5)$. It is perpendicular to both columns the line is built from, the column of ones (it sums to zero) and the column of $x$ values. That is the whole idea.
**Think of the three $y$ values as one vector in three dimensions.** The columns $(1, 1, 1)$ and $(0, 1, 2)$ span a flat sheet inside that space, which is everything a line can express.
Least squares is the **projection of $y$ onto that sheet**: the fitted values are the point on the sheet nearest to $y$, and what's left over points straight out of it.

Now the probe's trick. A sheet spanned by $d$ columns inside a space of $n$ examples fills the whole space once $d \geq n$ (for generic features).
Then $y$ is already on the sheet, the projection is $y$ itself, and the residual is zero for *any* labels, coin flips included. That's memorisation, and it is geometry, not a bug in the probe.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Ridge: prefer small weights when the data can't decide

When the columns can express more than the data pins down, many weight vectors fit equally well. **Ridge regression** breaks the tie by adding a price on large weights:

$$
\min_{w, b} \; \|y - Xw - b\|^2 + \lambda \|w\|^2 .
$$

The intercept $b$ is not in the penalty, for the reason in the first question above. To get the closed form, centre $X$ and $y$ (subtract their means). The intercept then takes care of the means, and the weights solve

$$
w = (X_c^\top X_c + \lambda I)^{-1} X_c^\top y_c, \qquad b = \bar y - \bar x \cdot w .
$$

With $\lambda = 0$ that is ordinary least squares. As $\lambda$ grows, $w$ shrinks towards zero and the prediction towards the mean of $y$.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ridge_fit`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `ridge_fit(X, y, lam)`. It takes features of shape `(n, d)`, targets of shape `(n,)` and a penalty, and returns the weights (shape `(d,)`) and the intercept (a scalar), with the intercept **outside the penalty**.
The test compares against scikit-learn's `Ridge`, against ordinary least squares at $\lambda = 0$, and checks what the intercept does when the penalty is enormous.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ridge_fit(X: Float[Tensor, "n d"], y: Float[Tensor, " n"], lam: float) -> tuple[Float[Tensor, " d"], Float[Tensor, ""]]:
    """Ridge regression in closed form, with an unpenalised intercept. Returns (weights, intercept)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    x_mean, y_mean = X.mean(0), y.mean()
    X_c = X - x_mean
    w = t.linalg.solve(X_c.T @ X_c + lam * t.eye(X.shape[1]), X_c.T @ (y - y_mean))
    return w, y_mean - x_mean @ w
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ridge_fit(ridge_fit)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1</summary>

Subtract the column means from `X` and the mean from `y`, solve the $d \times d$ system with `t.linalg.solve(A, b)`, and get the intercept from the means: $b = \bar y - \bar x \cdot w$.
</details>

<details>
<summary>Help - my weights match, but the large-penalty intercept test fails.</summary>

A common version appends a column of ones to $X$ and adds $\lambda I$ to the whole matrix. That penalises the intercept too, so with a huge $\lambda$ the intercept collapses towards zero instead of staying at the mean of $y$. Centring is the cleanest way to leave it out.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
For classification probes we'll use scikit-learn's `LogisticRegression`, as in the cell above: a different loss, the same idea. Here we use your `ridge_fit` on labels of $-1$ and $+1$ and predict the sign of $Xw + b$. It makes the effect of $\lambda$ easy to read.

## What does the penalty do?

100 training examples with 150 features, of which ten carry the label (the other 140 are distractors). The same ridge probe, fitted at a range of penalties, on the real labels and on shuffled ones.

**Make a prediction first:** as $\lambda$ grows from 0.01 to a million, what happens to the training accuracy and to the held-out accuracy, on real labels and on shuffled labels? Does the penalty stop the shuffled-label probe from memorising?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def probe_accuracies(n_train: int, d: int, lam: float, shuffle: bool, seed: int = 0) -> tuple[float, float, float]:
    """(weight norm, train accuracy, test accuracy) of a ridge probe on labels in {-1, +1}."""
    X_tr, y_tr, X_te, y_te = (t.tensor(a) for a in utils.probe_split(n_train, d, shuffle, seed))
    w, b = ridge_fit(X_tr, y_tr, lam)
    return w.norm().item(), ((X_tr @ w + b).sign() == y_tr).double().mean().item(), ((X_te @ w + b).sign() == y_te).double().mean().item()


print(f"{'lambda':>8}  {'weight norm':>11}  {'real: train':>11} {'test':>5}  {'shuffled: train':>15} {'test':>5}")
for lam in (0.01, 1, 100, 1e3, 1e4, 1e6):
    norm, real_train, real_test = probe_accuracies(100, 150, lam, shuffle=False)
    _, shuf_train, shuf_test = probe_accuracies(100, 150, lam, shuffle=True)
    print(f"{lam:>8g}  {norm:>11.4f}  {real_train:>11.2f} {real_test:>5.2f}  {shuf_train:>15.2f} {shuf_test:>5.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">  lambda  weight norm  real: train  test  shuffled: train  test
    0.01       0.9442         1.00  0.64             1.00  0.50
       1       0.9218         1.00  0.63             1.00  0.50
     100       0.4492         1.00  0.65             0.99  0.53
    1000       0.1167         1.00  0.65             0.94  0.53
   10000       0.0145         0.98  0.65             0.92  0.53
   1e+06       0.0001         0.97  0.64             0.91  0.53</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Look at the weight-norm column first. It falls by four orders of magnitude, from 0.94 to 0.0001, so the penalty does exactly what it says to the weights. The accuracies barely notice.

On real labels the training accuracy goes from 1.00 to 0.97 and the held-out accuracy stays between 0.63 and 0.65 throughout. The penalty didn't help it.
On shuffled labels the training accuracy goes only from 1.00 to 0.91, while the held-out accuracy stays at chance (0.50 to 0.53). Even a penalty a hundred million times larger than the first leaves the probe fitting 91 of every 100 coin flips.

Accuracy looks only at the sign of $Xw + b$, and shrinking $w$ shrinks every prediction without flipping many signs.
As $\lambda$ grows, $w$ settles on the direction $X_c^\top y_c$, which still lines each example up with its own label when there are more features than examples. **A penalty changes how long the weights are.
It does not change how many labelings the features can express.** So a ridge penalty, however large, is no cure for a probe with too many features, and the shuffled-label control is how you find out.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What does stop it: more examples than features

If a penalty doesn't stop the probe, what does? The sheet spanned by the features has to be much smaller than the space of examples, so we need many more examples than features. Fix 150 features and a mild penalty, and raise the number of training examples.
This is also the control for the whole part: **the shuffled-label probe's held-out accuracy is the chance level every real result has to beat.**
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ns = [25, 50, 100, 400, 800, 1600]
results = {name: [] for name in ("real labels, train", "real labels, test", "shuffled labels, train", "shuffled labels, test (the control)")}
for n in ns:
    _, real_train, real_test = probe_accuracies(n, 150, 10.0, shuffle=False)
    _, shuf_train, shuf_test = probe_accuracies(n, 150, 10.0, shuffle=True)
    for key, value in zip(results, (real_train, real_test, shuf_train, shuf_test)):
        results[key].append(value)
    print(f"{n:>5} training examples: real labels train {real_train:.2f} test {real_test:.2f}   shuffled labels train {shuf_train:.2f} test {shuf_test:.2f}")
utils.plot_probe_vs_examples(ns, results, d=150)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/probe_vs_examples.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">   25 training examples: real labels train 1.00 test 0.58   shuffled labels train 1.00 test 0.50
   50 training examples: real labels train 1.00 test 0.64   shuffled labels train 1.00 test 0.48
  100 training examples: real labels train 1.00 test 0.64   shuffled labels train 1.00 test 0.51
  400 training examples: real labels train 0.94 test 0.80   shuffled labels train 0.76 test 0.51
  800 training examples: real labels train 0.94 test 0.84   shuffled labels train 0.67 test 0.52
 1600 training examples: real labels train 0.92 test 0.87   shuffled labels train 0.62 test 0.48</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Follow the red solid line, the training accuracy on shuffled labels. It is 1.00 at 25, 50 and 100 examples, then falls to 0.76, 0.67 and 0.62 as the examples outgrow the 150 features.
The red dashed line, the same probe on new examples, stays at chance (0.48 to 0.52) throughout. That dashed line is the control: it says what a held-out number is worth when the probe has found nothing.

With real labels the training accuracy falls a little (1.00 to 0.92) and the held-out accuracy climbs from 0.58 to 0.87: the probe stops memorising and starts to use the ten features that carry the label.
A real result is the gap between the teal lines closing, with the control sitting at 0.5. At 100 examples, the real probe's held-out 0.64 is 13 points above its control (0.51), and that gap is the evidence, not the 1.00 on the training set.
Going from 100 to 1,600 examples took the held-out accuracy from 0.64 to 0.87. A ridge penalty did nothing comparable.
</details>

On a real model, [1.3.1] Linear Probes fits probes of exactly this kind to a transformer's activations. Run the same control there: fit the probe on shuffled labels, with the same features and the same number of examples, and report the real probe's held-out accuracy next to it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- Least squares is the projection of the labels onto what the features can express. When the number of features reaches the number of examples, the features can express anything, so the probe fits any labels, shuffled ones included.
- Ridge adds a price on weight length, $\lambda \|w\|^2$, with the intercept left out. In closed form, centre the data, solve $(X_c^\top X_c + \lambda I) w = X_c^\top y_c$ and set $b = \bar y - \bar x \cdot w$.
- A penalty shrinks the weights, but it doesn't shrink what the features can memorise. With 150 features and 100 examples, a penalty a hundred million times larger left shuffled-label training accuracy at 0.91.
  What stops memorising is many more examples than features, and the shuffled-label control tells you whether it has.
- A probe's training accuracy is not evidence. Report its held-out accuracy beside the held-out accuracy of the same probe on shuffled labels.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ Bootstrap, Monte Carlo standard errors and permutation nulls
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Can you skip this part?

Answer both questions before you open the dropdowns. If you get both right, skip to the quiz.

**1.** You report a probe's accuracy from one run: 0.74. Rerun it with another random split and you get 0.79. Which number is the probe's accuracy?

<details>
<summary>Answer</summary>

Neither. Each is one draw from the many numbers you could have got. Report the average over many splits, with an interval that says how far a rerun could move it.
</details>

**2.** A permutation test shuffles the labels 99 times, and none of the shuffles gives a statistic as large as the one you observed. What p-value do you report: 0, or something else?

<details>
<summary>Answer</summary>

Something else: 1/100 = 0.01. The data you actually have is one more possible arrangement, so at least one of the 100 arrangements (yours) is as extreme as itself. A p-value of exactly 0 claims the null is impossible, which 99 shuffles can't show.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Five seeds, five answers

A small probe task: 160 examples, 20 features, one binary label that leans on one direction. We train the same logistic-regression probe on 60 examples and test it on the other 100, five times, changing only which 60 examples
we train on.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

X_probe, y_probe = utils.probe_task()
five = [utils.probe_accuracy_for_split(X_probe, y_probe, seed) for seed in range(5)]
print("held-out accuracy of five splits:", ", ".join(f"{a:.2f}" for a in five))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">held-out accuracy of five splits: 0.71, 0.69, 0.74, 0.80, 0.73</pre>

</details>

Which do you report? The best (the one a paper would show), the first, or the average? Whichever you choose, you owe the reader a way to see how much the number would move on a rerun. That's what an interval is for, and the **bootstrap** is the one tool that gives you one for almost any statistic.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The bootstrap, by hand

You have one sample, and you want to know how much a statistic computed from it (its mean, say) would wobble if you could draw a new sample from the same source. You can't draw a new one.
But the sample is the best picture of the source you have, so **pretend the sample is the population and redo the study**: draw $n$ values *with replacement* from your $n$ values, compute the statistic, and repeat many times.
The spread of the statistic across those resamples is your estimate of its wobble.

Take the sample $(3, 5, 8, 9, 14)$, with mean 7.8. Three resamples, each of five values drawn with replacement:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sample = np.array([3.0, 5.0, 8.0, 9.0, 14.0])
demo_rng = np.random.default_rng(0)
for _ in range(3):
    resample = demo_rng.choice(sample, size=len(sample), replace=True)
    print(f"resample {np.sort(resample)}  mean {resample.mean():.1f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">resample [ 5.  5.  8.  9. 14.]  mean 8.2
resample [ 3.  3.  3.  3. 14.]  mean 5.2
resample [ 8.  9.  9. 14. 14.]  mean 10.8</pre>

</details>

Values repeat and others drop out, which is what makes each resample a different, plausible sample. Do it thousands of times and take the middle 95% of the statistics: the **percentile interval**. The resamples must be drawn with replacement.
Without replacement, every resample would just be the same five numbers in a different order, and the mean would never move.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `bootstrap_ci`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `bootstrap_ci(x, stat, n_boot, alpha, rng)`. Draw `n_boot` resamples of `x` with replacement, apply `stat` to each, and return the `alpha / 2` and `1 - alpha / 2` quantiles of the results, as a pair `(low, high)`.

`stat` takes an array of resamples with shape `(n_boot, n)` and returns one number per resample, shape `(n_boot,)`: for the mean, `lambda a: a.mean(-1)`. Draw the resamples as one block of indices from `rng` (a NumPy `Generator`).
The test checks the interval's width on a small sample, and a simulation checks that a 95% interval covers the true mean about 95% of the time.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def bootstrap_ci(x: np.ndarray, stat: Callable, n_boot: int, alpha: float, rng: np.random.Generator) -> tuple[float, float]:
    """Percentile bootstrap interval for stat(x). `stat` maps an array of shape (n_boot, n) to shape (n_boot,)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    x = np.asarray(x)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    stats = stat(x[idx])
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_bootstrap_ci(bootstrap_ci)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`rng.integers(0, len(x), size=(n_boot, len(x)))` draws every resample's indices at once. Then `x[idx]` has shape `(n_boot, n)`, ready for `stat`.
</details>

<details>
<summary>Help - the interval has zero width.</summary>

You are resampling without replacement, for example with `rng.permutation`. Every resample then contains exactly the original values, so the mean of each one equals the sample mean and nothing varies.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now put an interval on the probe from the start of this part. Instead of five splits, use forty, and bootstrap their mean accuracy:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

forty = np.array([utils.probe_accuracy_for_split(X_probe, y_probe, seed) for seed in range(40)])
boot_rng = np.random.default_rng(0)
low, high = bootstrap_ci(forty, lambda a: a.mean(-1), n_boot=5000, alpha=0.05, rng=boot_rng)
print(f"mean held-out accuracy over 40 splits: {forty.mean():.3f}, 95% bootstrap interval ({low:.3f}, {high:.3f})")
print(f"the five splits from before: min {min(five):.2f}, max {max(five):.2f}; single splits over all 40: min {forty.min():.2f}, max {forty.max():.2f}")
utils.plot_bootstrap_means(forty, forty[np.random.default_rng(1).integers(0, 40, size=(5000, 40))].mean(1), (low, high))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/bootstrap_means.png" width="600">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">mean held-out accuracy over 40 splits: 0.722, 95% bootstrap interval (0.708, 0.736)
the five splits from before: min 0.69, max 0.80; single splits over all 40: min 0.62, max 0.81</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Over 40 splits the probe's mean held-out accuracy is 0.722, with a 95% interval of (0.708, 0.736). So the number to report is "0.72, 95% interval 0.71 to 0.74", not the best split.

Two different things are on the page. The interval is for the *mean*, so it is narrow, about 0.014 either side.
A *single* split ranges from 0.62 to 0.81 over the 40, and your five splits ranged from 0.69 to 0.80: that is how far one lucky or unlucky run can sit from the mean. One caution.
All 40 splits reuse the same 160 examples, so the interval says nothing about a fresh dataset of the same kind. For that you would bootstrap over examples, or collect more.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does the interval do what it says?

A "95% interval" is a promise about a procedure: run it on many fresh samples, and about 95% of the intervals should contain the true value. We can check, because we can draw as many fresh samples as we like from a source whose mean we know.
The same loop is the control for your resampling: a version that resamples without replacement should fail it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def bootstrap_coverage(n: int, n_sims: int, seed: int, with_replacement: bool = True, n_boot: int = 500) -> float:
    """Share of `n_sims` Normal samples of size `n` (true mean 0) whose 95% bootstrap interval contains 0."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_sims):
        sample = rng.normal(size=n)
        if with_replacement:
            lo, hi = bootstrap_ci(sample, lambda a: a.mean(-1), n_boot, 0.05, rng)
        else:  # the control that should fail: every resample is the same values in a different order
            lo, hi = np.quantile(np.stack([rng.permutation(sample) for _ in range(50)]).mean(-1), [0.025, 0.975])
        hits += lo <= 0.0 <= hi
    return hits / n_sims


n_sims = 1000
with_replacement = bootstrap_coverage(50, n_sims, seed=0)
without_replacement = bootstrap_coverage(50, n_sims, seed=0, with_replacement=False)
print(f"n = 50, {n_sims} simulations: the interval contains the true mean {with_replacement:.1%} of the time")
print(f"resampling without replacement (control): {without_replacement:.1%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">n = 50, 1000 simulations: the interval contains the true mean 94.0% of the time
resampling without replacement (control): 0.0%</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

The bootstrap interval contained the true mean in 94.0% of the 1,000 simulated samples, close to the 95% it promises. (A reading of 94.0% from 1,000 simulations has a standard error of about 0.75 points: see the next section.)

The control, where each resample is the same 50 values in a different order, never contains it (0.0%). Its interval collapses to a single point at the sample mean, and that point is almost never exactly the true mean.
This is the check behind the test in the exercise, and it's the check to repeat whenever you write a new interval procedure.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Monte Carlo standard errors

That coverage figure is itself an estimate made by simulation, and so is every p-value in the rest of this part. Whenever you estimate a probability $p$ by simulating $N$ times and counting, the estimate is a proportion of $N$ coin flips, so its standard error is

$$
\text{SE} = \sqrt{\frac{p(1-p)}{N}}.
$$

For the coverage above, with $p \approx 0.94$ and $N = 1000$ simulations, SE $= \sqrt{0.94 \times 0.06 / 1000} = 0.0075$: a reading of 93.5% and one of 95% are the same result. To halve the standard error you need four times the simulations.
Keep this in your pocket: before you read anything into a difference between two simulated numbers, compare it with their standard error.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The permutation null, by hand

The bootstrap asks how much a number wobbles. A **permutation test** asks a different question: could the effect you see have come from nothing? "Nothing" means the group labels carry no information, so shuffling them should give effects as big as yours about as often as chance allows.

Two groups of three: $x = (9, 8, 7)$ and $y = (3, 4, 5)$. The gap between the means is $8 - 4 = 4$. There are $\binom{6}{3} = 20$ ways to deal the six numbers into a group of three and a group of three. How many of them give a gap of 4 or more in either direction?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from itertools import combinations

pooled = np.array([9.0, 8.0, 7.0, 3.0, 4.0, 5.0])
gaps = []
for chosen in combinations(range(6), 3):
    first = pooled[list(chosen)]
    second = np.delete(pooled, chosen)
    gaps.append(first.mean() - second.mean())
gaps = np.array(gaps)
print(f"{len(gaps)} splits; the observed gap is {gaps[0]:.1f}")
print(f"splits with |gap| >= 4: {(np.abs(gaps) >= 4).sum()}, so p = {(np.abs(gaps) >= 4).mean():.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">20 splits; the observed gap is 4.0
splits with |gap| &gt;= 4: 2, so p = 0.10</pre>

</details>

Only the observed split and its mirror image (the two groups swapped) are that extreme, so $p = 2/20 = 0.10$. The observed split is itself one of the 20, which is why the smallest possible p-value is $1/20$, never zero.
With more data there are far too many splits to list, so we draw `n_perm` random ones. The estimate is then

$$
p = \frac{1 + \#\{\text{shuffles at least as extreme as the observed}\}}{n_{\text{perm}} + 1}.
$$

The $+1$ in both places counts the observed arrangement as one of the arrangements.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `permutation_p_value`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `permutation_p_value(x, y, stat, n_perm, rng)`, a two-sided test. `stat(a, b)` takes two arrays and returns a number, such as the difference in means.
Pool `x` and `y`, shuffle the pooled values `n_perm` times, split each shuffle into a group the size of `x` and a group the size of `y`, and count the shuffles whose statistic has an absolute value at least as large as the observed one.
Return the p-value with the $+1$ correction above.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def permutation_p_value(x: np.ndarray, y: np.ndarray, stat: Callable, n_perm: int, rng: np.random.Generator) -> float:
    """Two-sided permutation p-value, with the +1 correction, for stat(x, y)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    pooled = np.concatenate([x, y])
    observed = abs(stat(x, y))
    at_least_as_extreme = 0
    for _ in range(n_perm):
        shuffled = rng.permutation(pooled)
        at_least_as_extreme += abs(stat(shuffled[: len(x)], shuffled[len(x) :])) >= observed
    return (1 + at_least_as_extreme) / (n_perm + 1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_permutation_p_value(permutation_p_value)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`rng.permutation(pooled)` returns a shuffled copy. The first `len(x)` entries are the new `x` group and the rest the new `y` group. Compare `abs(stat(...))` with the observed `abs(stat(x, y))` and count with `>=`, so that a tie counts as "at least as extreme".
</details>

<details>
<summary>Help - my p-value is 0 for a huge effect.</summary>

You've left out the $+1$. A shuffle can't beat a perfectly separated effect, so the count is 0 and the p-value 0. Count the observed arrangement too: $(1 + 0) / (n_{\text{perm}} + 1)$.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A control that should fail: independent data

Does the test do what a p-value should? Under no effect the p-values should be spread evenly between 0 and 1, so only 5% of them fall below 0.05. Under a real effect they should pile up near 0.
We run the test on 300 experiments of each kind, with 15 values per group, and the planted effect is a shift of one standard deviation.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

mean_gap = lambda a, b: a.mean() - b.mean()
exp_rng = np.random.default_rng(0)
null_ps = np.array([permutation_p_value(exp_rng.normal(size=15), exp_rng.normal(size=15), mean_gap, 199, exp_rng) for _ in range(300)])
effect_ps = np.array([permutation_p_value(exp_rng.normal(1.0, 1.0, size=15), exp_rng.normal(size=15), mean_gap, 199, exp_rng) for _ in range(300)])
print(f"no effect: {(null_ps <= 0.05).mean():.1%} of p-values at or below 0.05; smallest p-value {null_ps.min():.3f}")
print(f"planted effect (one standard deviation): {(effect_ps <= 0.05).mean():.1%} at or below 0.05")
utils.plot_p_values(null_ps, effect_ps)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/p_values.png" width="760">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">no effect: 4.7% of p-values at or below 0.05; smallest p-value 0.010
planted effect (one standard deviation): 73.3% at or below 0.05</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

With no effect, 4.7% of the p-values come out at or below 0.05 and the histogram is flat.
That's the definition of a p-value working: it's uniform when the null is true, so the chance of a "significant" result is the level you chose (4.7% of 300 is within a standard error of 5%).
The smallest p-value is 0.010, and with 199 shuffles and the $+1$ correction the smallest possible one is $1/200 = 0.005$.

With a planted shift of one standard deviation and 15 values per group, 73.3% of the p-values are at or below 0.05, and the histogram piles up near 0. About one time in four this test misses an effect of that size.
That isn't a bug: it is the test's power at this sample size, and a p-value above 0.05 doesn't show there is no effect.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Back to Monte Carlo error: a permutation p-value is a proportion of $n_{\text{perm}}$ random shuffles, so it has a standard error too.
Take one two-group comparison and estimate its p-value 20 times each with 99, 999 and 9,999 shuffles (a different random generator each time). The spread between repeats should follow $\sqrt{p(1-p)/N}$ with $N = n_{\text{perm}}$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

data_rng = np.random.default_rng(3)
x_mc, y_mc = data_rng.normal(0.7, 1.0, size=20), data_rng.normal(size=20)
reference = permutation_p_value(x_mc, y_mc, mean_gap, 9999, np.random.default_rng(99))
print(f"one comparison, p estimated with 9,999 shuffles: {reference:.4f}")
print(f"{'shuffles':>9}  {'mean of 20 estimates':>20}  {'spread (std)':>12}  {'sqrt(p(1-p)/N)':>14}")
for n_perm in (99, 999, 9999):
    repeats = [permutation_p_value(x_mc, y_mc, mean_gap, n_perm, np.random.default_rng(seed)) for seed in range(20)]
    print(f"{n_perm:>9}  {np.mean(repeats):>20.4f}  {np.std(repeats, ddof=1):>12.4f}  {np.sqrt(reference * (1 - reference) / n_perm):>14.4f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">one comparison, p estimated with 9,999 shuffles: 0.1789
 shuffles  mean of 20 estimates  spread (std)  sqrt(p(1-p)/N)
       99                0.1895        0.0355          0.0385
      999                0.1736        0.0122          0.0121
     9999                0.1784        0.0037          0.0038</pre>

</details>

With 99 shuffles the estimates scatter by 0.036 around their mean, against 0.039 from the formula; with 999 by 0.012 (formula 0.012); with 9,999 by 0.004 (formula 0.004). Ten times the shuffles buys an error $\sqrt{10} \approx 3.2$ times smaller.
The mean stays near 0.18 throughout, so the estimates are unbiased, just noisy.

This comparison has a p-value of about 0.18. With 99 shuffles, two standard errors either side of that is 0.11 to 0.26, so the estimate could easily land anywhere in that range.
That's harmless when you only care that p is not small, and not good enough when the decision turns on whether p is above or below 0.05. Choose `n_perm` so that the standard error is small next to the margin you're deciding on.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Twenty tests of nothing

One p-value below 0.05 is a one-in-twenty event when nothing is going on. But a research project rarely runs one test: it compares many metrics, layers, heads or features.

**Make a prediction first:** you compare two groups on 20 different metrics, and none of them has any real effect. At the 5% level, how many metrics do you expect to come out significant? And how often will at least one do so?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

m_tests = 20
mt_rng = np.random.default_rng(7)
mt_ps = np.array([permutation_p_value(mt_rng.normal(size=20), mt_rng.normal(size=20), mean_gap, 499, mt_rng) for _ in range(m_tests)])
print(f"{m_tests} metrics, no real effect in any of them: {(mt_ps <= 0.05).sum()} with p <= 0.05; smallest p-value {mt_ps.min():.3f}")
print(f"Bonferroni threshold 0.05 / {m_tests} = {0.05 / m_tests:.4f}: {(mt_ps <= 0.05 / m_tests).sum()} significant")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">20 metrics, no real effect in any of them: 1 with p &lt;= 0.05; smallest p-value 0.012
Bonferroni threshold 0.05 / 20 = 0.0025: 0 significant</pre>

</details>

That is one experiment.
To see the pattern, repeat the whole thing 2,000 times (with a fast two-sample t-test in place of the permutation test, which gives p-values that agree closely for Normal data) and count the discoveries each time, with and without the **Bonferroni correction**: call a result significant only if its p-value is below $\alpha / m$, the level divided by the number of tests.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from scipy import stats

many = np.random.default_rng(11)
all_ps = stats.ttest_ind(many.normal(size=(2000, m_tests, 20)), many.normal(size=(2000, m_tests, 20)), axis=-1).pvalue
counts = {"uncorrected, p < 0.05": (all_ps < 0.05).sum(1), f"Bonferroni, p < 0.05 / {m_tests}": (all_ps < 0.05 / m_tests).sum(1)}
for name, c in counts.items():
    print(f"{name:<28} mean discoveries {c.mean():.2f}; at least one in {(c >= 1).mean():.1%} of experiments")
print(f"1 - 0.95^{m_tests} = {1 - 0.95**m_tests:.3f}")
utils.plot_discoveries(counts, m_tests)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/discoveries.png" width="640">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">uncorrected, p &lt; 0.05        mean discoveries 1.00; at least one in 64.4% of experiments
Bonferroni, p &lt; 0.05 / 20    mean discoveries 0.05; at least one in 5.1% of experiments
1 - 0.95^20 = 0.642</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

In the single experiment, 1 of the 20 null metrics came out "significant" (the smallest p-value was 0.012), and none survived the Bonferroni threshold.

Over 2,000 repeated experiments the uncorrected rule produces one discovery per experiment on average ($20 \times 0.05$) and at least one in 64.4% of them, close to $1 - 0.95^{20} = 0.642$.
With Bonferroni the average falls to 0.05 and "at least one false discovery" to 5.1%, which is the 5% we wanted. The price is power: a real effect now has to clear 0.0025, so smaller ones drop out.
When you scan many layers, heads, features or prompts, count how many you tried and say so.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

- A single run of a probe is one draw. The bootstrap resamples your sample with replacement, recomputes the statistic each time, and reads an interval off the middle of the results. A 95% interval is checked by simulation: it should contain the truth about 95% of the time.
- A permutation test builds the null by shuffling labels: the p-value is $(1 + \#\text{as extreme}) / (n_{\text{perm}} + 1)$, never 0. Under no effect its p-values are uniform, and under a real effect they pile up near 0.
- Anything you estimate by simulation has a Monte Carlo standard error, $\sqrt{p(1-p)/N}$ for a proportion. Four times the simulations halve it.
- Twenty tests of nothing give a "discovery" about two thirds of the time. Divide the threshold by the number of tests (Bonferroni) if you want the chance of any false discovery to stay near the level you chose, and expect to miss some real effects when you do.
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
You've run every tool in this section on a small case: a forecaster, a noise matrix, three clusters, a probe on shuffled labels, a bootstrap interval. We changed one thing in five of those runs and haven't shown you the results. Before you see them, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a tool, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this section, because it shows you which part of your picture of a tool is off.

**How it works.**

1. Each question shows its change as a diff against a cell you ran in this section.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this section. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** An interval question gives full points for the right interval and nothing for any other. A one-word question gives full points or none. There are 20 points in total. The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A forecaster who is almost sure &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 1, a town is sunny 90% of days ($P = (0.9, 0.1)$) and a forecaster who always says 50/50 ($Q$) gave $D_{KL}(P \| Q) = 0.368$ and $D_{KL}(Q \| P) = 0.511$, computed with your `kl_divergence`.

**This question changes.** The town stays as it is. The forecaster is now almost sure of sun.

```diff
  P = t.tensor([0.9, 0.1])    # how often it is sunny, rainy
- Q = t.tensor([0.5, 0.5])    # the forecaster who always says 50/50
+ Q = t.tensor([0.99, 0.01])  # a forecaster who is almost sure it will be sunny
```

Which is larger now, the **forward** KL, $D_{KL}(P \| Q)$, or the **reverse** KL, $D_{KL}(Q \| P)$?

## Q2. A larger perplexity &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 3, t-SNE at perplexity 30 drew cluster A (spread 1.0) and cluster B (spread 0.1) with a radius ratio of 0.99, against 9.34 in the data. Each cluster has 100 points.

**This question changes.** Only the perplexity.

```diff
- Z30 = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X3)
+ Z = TSNE(n_components=2, perplexity=100, init="pca", random_state=0).fit_transform(X3)
  size, gap = utils.cluster_stats(Z, y3)   # size is the radius of A divided by the radius of B
```

The radius ratio `size` is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 1.2 | 1.2 to 1.5 | 1.5 to 2.2 | 2.2 to 5 | above 5 |

## Q3. Fewer samples &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 2, 200 samples of 512-dimensional isotropic noise had an effective rank of 163.5.

**This question changes.** Only the number of samples.

```diff
- noise = t.tensor(np.random.default_rng(0).normal(size=(200, 512)))
+ noise = t.tensor(np.random.default_rng(0).normal(size=(100, 512)))
  print(f"effective rank: {effective_rank(noise):.1f}")
```

The effective rank is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 40 | 40 to 70 | 70 to 85 | 85 to 95 | above 95 |

## Q4. As many features as examples &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 5 points

**From the lesson.** In Part 4, a logistic-regression probe on 512 features and 200 coin-flip labels got every training example right, and 0.5 on new ones.

**This question changes.** The number of features drops to the number of training examples.

```diff
- train_acc, test_acc = utils.shuffled_label_probe(n_train=200, d=512, seed=seed)
+ train_acc, test_acc = utils.shuffled_label_probe(n_train=200, d=200, seed=seed)
```

The **training** accuracy (mean over five seeds) is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.60 | 0.60 to 0.80 | 0.80 to 0.95 | 0.95 to 0.99 | 0.99 or above |

## Q5. A bootstrap interval from five values &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 5 points

**From the lesson.** In Part 5, your 95% bootstrap interval for the mean of 50 Normal values contained the true mean in about 94% of 1,000 simulations (you ran `bootstrap_coverage(50, 1000, seed=0)`).

**This question changes.** Only the sample size.

```diff
- with_replacement = bootstrap_coverage(50, n_sims, seed=0)
+ with_replacement = bootstrap_coverage(5, n_sims, seed=0)    # n_sims = 1000
```

The share of the 1,000 intervals that contain the true mean is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.70 | 0.70 to 0.80 | 0.80 to 0.90 | 0.90 to 0.94 | 0.94 or above |

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_answers = {
    "Q1": "",  # "forward" or "reverse"
    "Q2": "",  # "a" to "e"
    "Q3": "",
    "Q4": "",
    "Q5": "",
}
my_reasons = {  # one sentence each: which result from this section are you relying on?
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
**The key is in the next cell.** Run the cell above once every answer is in, then run the next one: it holds the key and prints your score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Word

quiz = Quiz(
    {
        "Q1": Word("forward", points=2, choices=("forward", "reverse")),
        "Q2": Interval("c", points=4),
        "Q3": Interval("d", points=4),
        "Q4": Interval("e", points=5),
        "Q5": Interval("c", points=5),
    }
)
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

Q1's reveal runs your own `kl_divergence` from Part 1, so it is live and instant:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

P_quiz, Q_quiz = t.tensor([0.9, 0.1]), t.tensor([0.99, 0.01])
print(f"forward KL(P || Q) = {kl_divergence(P_quiz, Q_quiz):.3f}   reverse KL(Q || P) = {kl_divergence(Q_quiz, P_quiz):.3f}")
for name, (p_, q_) in {"sun": (0.9, 0.99), "rain": (0.1, 0.01)}.items():
    print(f"  {name}: forward term {p_ * math.log(p_ / q_):+.3f}   reverse term {q_ * math.log(q_ / p_):+.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Reveal - Q1: a forecaster who is almost sure</summary>

The forward KL is $D_{KL}(P \| Q) = 0.144$ and the reverse KL is $D_{KL}(Q \| P) = 0.071$. **Answer: forward.** The per-outcome terms are in the output above.

**The mental model.** From Part 1: the first argument decides whose behaviour you average over. The forward KL averages over the world, $P$.
It rains on 10% of days and this forecaster called that a 1% event, so the rainy days cost $0.1 \log(0.1 / 0.01) = 0.230$ nats, and the sunny days only give back $-0.086$.
The reverse KL averages over the forecaster's own beliefs, $Q$, and this forecaster almost never expects rain, so the rain term is small ($-0.023$) and the sunny days contribute $+0.094$.
A forecaster who is too sure about the common outcome is punished by the average over the world and spared by the average over its own beliefs. It is lens B from Part 1 again.

**If you chose reverse.** You may have carried over the 50/50 forecaster, whose reverse KL (0.511) was larger than its forward KL (0.368). That forecaster put half its mass on rain, which is rare in the world. This forecaster has the opposite fault, and the ranking flips.
</details>

<details>
<summary>Reveal - Q2: a larger perplexity</summary>

| setting | radius ratio A/B, three data seeds |
| --- | --- |
| perplexity 30 (the lesson) | 0.99, 0.95, 0.97 |
| perplexity 100 | 1.68, 1.69, 1.68 |

At perplexity 100 the median $\sigma$ of the three clusters is 2.41, 2.07 and 8.72 (seed 0). **Answer: c.**

**The mental model.** From Part 3: each point's $\sigma$ is set so that it has about `perplexity` effective neighbours, and that rescaling is what erases cluster size. It works as long as a point can find that many neighbours inside its own cluster.
Each cluster has only 100 points, so at perplexity 100 a point in B would need nearly all of its cluster as equal neighbours, and can't, and its $\sigma$ jumps from about 0.05 to about 2, close to A's.
The per-point rescaling stops matching each cluster's own scale, and part of the real size difference leaks into the map. It is still nowhere near a ruler: 1.68 against 9.34 in the data.

**If you chose a.** You applied the rule from the Try it cell (the ratio is about 1 at every perplexity you tried) outside the range you tried it in, which went up to 50.
**If you chose d or e**, you expected a large perplexity to turn t-SNE into a size measure. A bigger perplexity keeps more global structure, but the map is never a ruler.
</details>

<details>
<summary>Reveal - Q3: fewer samples</summary>

| samples | effective rank, five seeds |
| --- | --- |
| 200 (the lesson) | 163.5, 163.9, 163.7, 163.3, 163.7 |
| 100 | 89.8, 89.9, 89.8, 89.6, 89.5 |

**Answer: d.**

**The mental model.** From Part 2: effective rank is limited by the number of samples as well as the structure. Centring leaves at most $n - 1 = 99$ directions, so the answer can't be above 99. How close does it get?
With 512 features and only 100 samples, the samples are nearly orthogonal vectors in a huge space, so the 99 nonzero variances come out nearly equal and the effective rank is close to its ceiling: 90 of 99.
With 200 samples the variances are less even (163.6 of a ceiling of 199). The *fraction* of the ceiling used rises as the samples fall.

**If you chose c.** You scaled the 200-sample result down in proportion ($0.82 \times 100 \approx 82$), which has the right idea and a ratio that isn't constant. **If you chose a or b**, you let the effective rank fall faster than the sample count.
**If you chose e**, you forgot the ceiling of $n - 1$.
</details>

<details>
<summary>Reveal - Q4: as many features as examples</summary>

| features | training accuracy on coin-flip labels, five seeds |
| --- | --- |
| 512 (the lesson) | 1.000 on every seed |
| 200 | 1.000 on every seed |

Held-out accuracy is at chance in both settings. **Answer: e.** The Try it cell below shows where memorising starts to fail: 150 features still give 1.00, and 100 features give 0.88.

**The mental model.** From Part 4: a probe memorises when its features can express every labelling of the examples.
With as many features as examples the feature matrix is square and (for generic data) invertible, so a linear model fits *any* labels exactly, and a logistic regression can separate them. You didn't need 512 features for the result in the hook.
Roughly speaking, random labels on $n$ points can be separated by a hyperplane when the number of features is more than about half the number of points, so the probe runs out of room for memorising only when it has well under half as many features as examples.

**If you chose c or d.** You expected a probe with exactly as many features as examples to be "nearly full" and leave a few mistakes. The sheet of Part 4 doesn't leave a few mistakes: at $d = n$ it already fills the whole space.
</details>

<details>
<summary>Reveal - Q5: a bootstrap interval from five values</summary>

| sample size | coverage of the 95% interval, three seeds of 1,000 simulations |
| --- | --- |
| 50 (the lesson) | 0.940, 0.933, 0.934 |
| 5 | 0.838, 0.842, 0.834 |

**Answer: c.**

**The mental model.** From Part 5: a 95% interval is a promise about a procedure, checked by simulation, and the lesson only checked it at one sample size.
A bootstrap resample can only reuse the five values you have, and it measures their spread with divisor $n$ rather than $n - 1$, which is too small by a factor of $\sqrt{4/5} = 0.89$.
It also treats that spread as exactly known, when five values pin down a standard deviation very poorly. The exact interval for Normal data at five values uses the $t$ distribution (a multiplier of 2.78 where the bootstrap's behaves like 1.96).
An interval with the bootstrap's width has coverage of about $P(|t_4| < 1.96 \times 0.89) = 85\%$, close to what we measured.

**If you chose d or e**, you trusted the 95% label. It describes the procedure's promise at large samples. At five values the sample is too small for the resampling to stand in for fresh draws, and the interval is too narrow.
You can check any interval's coverage with the same loop, at the sample size you actually have.
</details>

## What this quiz tested

- **The first argument of a KL decides whose behaviour you average over** (Q1). A forecaster who calls a 10% event a 1% event is punished by the average over the world, and spared by the average over its own beliefs.
- **Perplexity is a neighbour count, and a cluster is a fixed number of points** (Q2). Its per-point scale rescales away the size difference only while a point can find its neighbours inside its own cluster.
- **Effective rank is limited by the number of samples** (Q3). Halve the samples and you roughly halve what the spread can use.
- **A probe's training accuracy measures room, not pattern** (Q4). Once the features can express every labelling of the examples, any labels fit.
- **An interval is a procedure with a track record, and the record depends on the sample size** (Q5). Check an interval's coverage by simulation when the sample is small.

## Try it yourself - reproduce one result

Pick the question you got most wrong and reproduce it. Q4 is the cheapest, and you can look for the crossover: how many features does the probe need before it can fit 200 coin flips?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for d in (50, 100, 150, 200):
    train_acc, test_acc = utils.shuffled_label_probe(n_train=200, d=d, seed=0)
    print(f"{d:>3} features, 200 examples of coin-flip labels: train accuracy {train_acc:.2f}, held-out accuracy {test_acc:.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"> 50 features, 200 examples of coin-flip labels: train accuracy 0.71, held-out accuracy 0.48
100 features, 200 examples of coin-flip labels: train accuracy 0.88, held-out accuracy 0.47
150 features, 200 examples of coin-flip labels: train accuracy 1.00, held-out accuracy 0.49
200 features, 200 examples of coin-flip labels: train accuracy 1.00, held-out accuracy 0.45</pre>

</details>

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which reruns the quiz's settings next to the ones you ran, about half a minute in total. You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the answers written in the key above are still the ones these runs produce.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    """Which of five intervals a-e the value falls in, for four ascending edges."""
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES = {"Q2": [1.2, 1.5, 2.2, 5.0], "Q3": [40, 70, 85, 95], "Q4": [0.60, 0.80, 0.95, 0.99], "Q5": [0.70, 0.80, 0.90, 0.94]}

# Q2: radius ratio of cluster A to cluster B, perplexity 30 (as in the lesson) and 100, over three data seeds
q2_runs = {30: [], 100: []}
for seed in range(3):
    X_q, y_q = utils.three_clusters(seed=seed)
    for perp in q2_runs:
        Z_q = TSNE(n_components=2, perplexity=perp, init="pca", random_state=seed).fit_transform(X_q)
        q2_runs[perp].append(utils.cluster_stats(Z_q, y_q)[0])
X_q0, y_q0 = utils.three_clusters(seed=0)
sigmas_100 = utils.sigmas_for_perplexity(t.tensor(X_q0), 100.0, conditional_neighbour_probs)
print("median sigma per cluster at perplexity 100:", [round(sigmas_100[t.tensor(y_q0 == k)].median().item(), 2) for k in range(3)])
# Q3: effective rank of 200 and of 100 samples of 512-d noise, over five seeds
q3_runs = {n: [float(effective_rank(t.tensor(np.random.default_rng(seed).normal(size=(n, 512))))) for seed in range(5)] for n in (200, 100)}
# Q4: training accuracy of the shuffled-label probe with 512 and with 200 features, over five seeds
q4_runs = {d: [utils.shuffled_label_probe(200, d, seed)[0] for seed in range(5)] for d in (512, 200)}
# Q5: coverage of the 95% bootstrap interval at n = 50 and n = 5, over three seeds of 1,000 simulations
q5_runs = {n: [bootstrap_coverage(n, 1000, seed) for seed in range(3)] for n in (50, 5)}

for name, runs, fmt in (("Q2: radius ratio A/B", q2_runs, "{:.2f}"), ("Q3: effective rank", q3_runs, "{:.1f}"), ("Q4: train accuracy", q4_runs, "{:.3f}"), ("Q5: coverage", q5_runs, "{:.3f}")):
    for setting, values in runs.items():
        print(f"{name}, setting {setting:>3}: " + ", ".join(fmt.format(v) for v in values) + f"   (mean {fmt.format(float(np.mean(values)))})")

# one figure of all the quiz's runs: the setting you ran (grey) next to the quiz's setting (teal), one dot per seed
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
panels = [
    (axes[0], q2_runs, "Q2: t-SNE perplexity", "radius of A / radius of B", 1.0, "equal sizes"),
    (axes[1], q3_runs, "Q3: samples of 512-d noise", "effective rank", None, ""),
    (axes[2], q4_runs, "Q4: features (200 examples)", "train accuracy, shuffled labels", 0.5, "chance"),
    (axes[3], q5_runs, "Q5: sample size", "coverage of a 95% interval", 0.95, "the promise"),
]
for ax, runs, xlabel, ylabel, reference, note in panels:
    for k, (setting, values) in enumerate(runs.items()):
        ax.scatter([k] * len(values), values, color="#64748B" if k == 0 else "#147D7E", s=22, zorder=3)
        ax.hlines(np.mean(values), k - 0.25, k + 0.25, color="#64748B" if k == 0 else "#147D7E")
    ax.set_xticks(range(len(runs)), [str(s) for s in runs])
    ax.set_xlim(-0.6, len(runs) - 0.4)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if reference is not None:
        ax.axhline(reference, color="grey", ls=":", lw=1)
        ax.text(len(runs) - 0.45, reference, note, ha="right", va="bottom", fontsize=7, color="grey")
fig.suptitle("The quiz's runs: grey is the setting you ran, teal the one we changed it to (dots are seeds, bars are means)", fontsize=10)
fig.tight_layout()
plt.show()

# the written key must still be what these runs produce
assert quiz.questions["Q1"].key == ("forward" if kl_divergence(P_quiz, Q_quiz) > kl_divergence(Q_quiz, P_quiz) else "reverse"), "Q1 key has drifted"
for question, runs in (("Q2", q2_runs[100]), ("Q3", q3_runs[100]), ("Q4", q4_runs[200]), ("Q5", q5_runs[5])):
    letters = {letter(value, EDGES[question]) for value in runs}
    assert letters == {quiz.questions[question].key}, f"{question} key has drifted: the seeds land in {sorted(letters)}"
print("The written key matches these runs.")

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
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">median sigma per cluster at perplexity 100: [2.41, 2.07, 8.72]
Q2: radius ratio A/B, setting  30: 0.99, 0.95, 0.97   (mean 0.97)
Q2: radius ratio A/B, setting 100: 1.68, 1.69, 1.68   (mean 1.68)
Q3: effective rank, setting 200: 163.5, 163.9, 163.7, 163.3, 163.7   (mean 163.6)
Q3: effective rank, setting 100: 89.8, 89.9, 89.8, 89.6, 89.5   (mean 89.7)
Q4: train accuracy, setting 512: 1.000, 1.000, 1.000, 1.000, 1.000   (mean 1.000)
Q4: train accuracy, setting 200: 1.000, 1.000, 1.000, 1.000, 1.000   (mean 1.000)
Q5: coverage, setting  50: 0.940, 0.933, 0.934   (mean 0.936)
Q5: coverage, setting   5: 0.838, 0.842, 0.834   (mean 0.838)
The written key matches these runs.</pre>

</details>

<details>
<summary>Help - how should I read this figure?</summary>

Each panel shows the setting you ran in the lesson (grey) and the one we changed it to (teal), with one dot per seed and a bar at the mean. Q2: the radius ratio moves from about 1.0 to 1.68, still far below the data's 9.34.
Q3: the effective rank drops from 163.6 to 89.7, so halving the samples cut the effective rank by 45%. Q4: both settings are at 1.000, a long way above the 0.5 that held-out accuracy gives.
Q5: coverage falls from 0.936 at 50 values to 0.838 at five, well short of the 0.95 the interval promises. The seeds barely differ in any panel, and none of the written intervals' edges is within the seed spread of a result.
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
## What this section doesn't show

- Every toy is small and hand-made. The probes read Gaussian features, the clusters sit in two dimensions, and the noise is exactly Normal. Real activations are heavy-tailed, correlated and far from isotropic, so use the numbers here for intuition, and rerun the controls on your own data.
- GPT-2 Small's bits per byte come from one paragraph of English and one of hexadecimal text. They show the direction of the effect (a model compresses structure and not noise), not a benchmark.
- Part 2's CKA block only shows its trap on independent noise. It doesn't tell you how to choose between CKA and the other ways of comparing representations.
- UMAP is built here in one step, the membership matrix. We didn't build the optimisation that moves the 2D points, so nothing in this section says what a UMAP picture will look like on a given dataset.
- The probes in Part 4 are linear, and the control is shuffled labels. Hewitt and Liang's control tasks (below) ask a harder question: how much of the probe's accuracy is the probe itself and how much is the representation.
- The permutation test here compares two groups with a difference of means. A test for a probe, a feature or a circuit needs a statistic that fits it, and a null that shuffles the right thing.
- Bonferroni controls the chance of any false discovery and is conservative. Procedures that control the share of false discoveries among your discoveries lose less power.

## Two questions to try

- **Reverse KL for a map.** t-SNE minimises $D_{KL}(P \| Q)$. What would a map optimised for $D_{KL}(Q \| P)$ be careful about, and what would it be relaxed about? Predict first, then change the loss in a small re-implementation of your own and look at the three clusters of Part 3.
- **Several metrics, some real.** Plant a real effect in 5 of the 20 metrics of Part 5 and compare three ways to decide: no correction, Bonferroni, and the Benjamini-Hochberg procedure. For each, count the real effects it finds and the false ones it lets in, over many repeats.

## Further reading

- [Six (and a half) intuitions for KL divergence](https://www.lesswrong.com/posts/no5jDTut5Byjqb4j5/six-and-a-half-intuitions-for-kl-divergence) gives more ways to see Part 1️⃣. It's also on the reading list of [0.0].
- Delétang et al. (2024), [*Language Modeling Is Compression*](https://arxiv.org/abs/2309.10668). The idea behind Part 1's hook, taken further: language models used as general-purpose compressors, on text, images and audio.
- Valmeekam et al. (2023), [*LLMZip: Lossless Text Compression using Large Language Models*](https://arxiv.org/abs/2306.04050). Compresses English text with a language model's next-token ranks, and reports 0.709 bits per character (the authors' figure, not rerun here).
- Shao et al. (2024), [*Language Generation with Strictly Proper Scoring Rules*](https://proceedings.mlr.press/v235/shao24c.html). The log loss that Part 1 interprets as a code length is one strictly proper scoring rule among others, and this paper trains language models with the others.
- [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/) (Wattenberg, Viégas and Johnson, Distill 2016) has interactive versions of everything in Part 3️⃣, and more traps besides.
- van der Maaten and Hinton (2008), [*Visualizing Data using t-SNE*](https://www.jmlr.org/papers/v9/vandermaaten08a.html). The original paper. Its section on the "crowding problem" explains why the map uses a Student-t kernel.
- McInnes, Healy and Melville (2018), [*UMAP*](https://arxiv.org/abs/1802.03426). Where the fuzzy memberships of Part 3 come from.
- Kornblith et al. (2019), [*Similarity of Neural Network Representations Revisited*](https://arxiv.org/abs/1905.00414). The CKA paper.
- Hewitt and Liang (2019), [*Designing and Interpreting Probes with Control Tasks*](https://arxiv.org/abs/1909.03368). Part 4's shuffled-label control, made stricter: compare a probe on the real task with the same probe on a task with arbitrary labels, and report the difference.
'''
