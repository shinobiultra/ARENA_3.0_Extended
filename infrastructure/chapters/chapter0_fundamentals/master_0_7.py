# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Entropy, Cross-Entropy & KL", "icon": "1-circle-fill", "subtitle": "(25%)"},
    {"title": "Covariance, PCA & Effective Rank", "icon": "2-circle-fill", "subtitle": "(35%)"},
    {"title": "t-SNE & UMAP", "icon": "3-circle-fill", "subtitle": "(40%)"},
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

Many lessons read a model by fitting a small model to its activations. What does the fit measure, and when does it fool you? You'll fit a probe that has more features than examples and memorises shuffled labels, then stop it with a penalty.

> ##### Learning Objectives
>
> - Understand least squares as "the projection onto what the features can express", and ridge as "prefer small weights when the data can't decide"
> - Implement ridge regression in closed form, with an unpenalised intercept
> - Predict how train and test accuracy move as the penalty grows, on real labels and on shuffled ones
> - Use held-out accuracy on shuffled labels as a control for every probe

### 5️⃣ Bootstrap, Monte Carlo standard errors and permutation nulls

If you ran this again, how different could the number be, and could it have come from nothing at all? You'll put an interval on a number by resampling, test an effect against a null you build by shuffling, and see why twenty tests at the 5% level usually give you a "discovery".

> ##### Learning Objectives
>
> - Understand the bootstrap as "pretend the sample is the population and redo the study"
> - Implement a bootstrap interval and a permutation p-value, and check them by simulation
> - Compute the standard error of a Monte Carlo estimate
> - Predict how many of twenty null results come out significant, and correct for it
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Parts 1️⃣–3️⃣ run on a CPU in about a minute. One cell in Part 1️⃣ downloads GPT-2 Small (about 0.5 GB) and runs it on a short text; the rest are toy examples that take seconds. The saved outputs and
figures below were produced in 19 seconds on a laptop RTX 5090, where GPT-2 Small peaked at about 0.6 GB of GPU memory.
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
components, ratios, projections = pca_svd(t.tensor(X_hidden), 5)
proj = projections.numpy()
train, test = slice(0, 200), slice(200, 400)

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">share of the variance kept by each component: [0.945 0.017 0.017 0.015 0.006]
probe on the first component alone: held-out accuracy 55.0%
probe on the last component alone: held-out accuracy 99.5%
probe on all five original coordinates: held-out accuracy 100.0%</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

The first component keeps 94.5% of the variance, and a probe on it is at chance: both classes sit on top of each other along it. The last component keeps 0.6% of the variance, and a probe on it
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
print(f"effective rank of the first 100 of them:      {effective_rank(noise[:100]):.1f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">effective rank of 200 samples of 512-d noise: 163.5
effective rank of the first 100 of them:      89.8</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Not 512, and not even 199. Centring 200 samples leaves at most 199 directions with any variance at all, and even among those the sample's variances are uneven: a finite sample of noise always has a
few directions louder than the rest. The result of about 164 is far below the 512 of the "true" noise. With 100 samples it drops to about 90. **Effective rank is limited by the number of samples as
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
Z100 = TSNE(n_components=2, perplexity=100, init="pca", random_state=0).fit_transform(X3)
unrelated_map = Z30[np.random.default_rng(1).permutation(len(Z30))]  # same layout, points shuffled

print(f"chance level k / (n - 1) = {K / (len(X3) - 1):.3f}")
for name, Z in (("t-SNE, perplexity 5", Z5), ("t-SNE, perplexity 30", Z30), ("t-SNE, perplexity 100", Z100), ("shuffled map (control)", unrelated_map)):
    print(f"{name:24s} keeps {utils.knn_overlap(X3, Z, K):.2f} of each point's {K} nearest neighbours")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">chance level k / (n - 1) = 0.033
t-SNE, perplexity 5      keeps 0.75 of each point's 10 nearest neighbours
t-SNE, perplexity 30     keeps 0.87 of each point's 10 nearest neighbours
t-SNE, perplexity 100    keeps 0.72 of each point's 10 nearest neighbours
shuffled map (control)   keeps 0.04 of each point's 10 nearest neighbours</pre>

</details>

t-SNE keeps most of each point's 10 nearest neighbours at all three perplexities (0.72 to 0.87, against a chance level of 0.03), and the most at perplexity 30. The shuffled control lands at chance, as it must.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The section's figure

Three of this section's results, each next to the control that should fail: the two lenses in both KL directions, GPT-2 against gzip on English and on random text, and the size t-SNE draws for cluster A next to cluster B.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

size_100, _ = utils.cluster_stats(Z100, y3)
utils.plot_signature(
    lens_kl,
    compression,
    {"the data": size_data, "t-SNE\nperplexity 30": size_30, "t-SNE\nperplexity 100": size_100},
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
<summary>Help - how should I read this figure?</summary>

Left: lens B wins when you average under the lens, and loses when you average under the model, and the reverse for lens A. No lens is "closest" without saying which direction. Middle: GPT-2's
advantage over gzip is large on English and small on random hexadecimal text, where there is no structure to learn. Right: the data's cluster A is more than nine times wider than B, and t-SNE draws
them within a few percent of each other at perplexity 30. At perplexity 100 some of the difference leaks back in, but nowhere near nine to one.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - change the perplexity

Change `perp` below to 5, then to 100, and rerun. Which setting starts to show that A is wider than B? Why might that be? Look at the widths `sigmas_for_perplexity` picks for each cluster at that perplexity.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

perp = 100
Z = TSNE(n_components=2, perplexity=perp, init="pca", random_state=0).fit_transform(X3)
widths = utils.sigmas_for_perplexity(t.tensor(X3), float(perp), conditional_neighbour_probs)
print("median sigma per cluster:", [round(widths[t.tensor(y3 == k)].median().item(), 3) for k in range(3)])
utils.plot_three_clusters(X3, Z, y3, perp=perp)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">median sigma per cluster: [2.411, 2.073, 8.719]</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Each cluster has 100 points, so at perplexity 100 a point in B can't find 100 effective neighbours inside its own tight cluster without spreading its weight over everything: its width jumps from 0.05
to about 2, close to A's. The per-point rescaling that erased the size difference at perplexity 30 mostly stops, and some of the true difference leaks back into the map (the radius ratio is 1.7). It's
still far from 9.3: a larger perplexity keeps more of the global structure, but it never turns t-SNE into a ruler.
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
