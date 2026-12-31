# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Entropy, Cross-Entropy & KL", "icon": "1-circle-fill", "subtitle": "(15%)"},
    {"title": "Covariance, PCA & Effective Rank", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "t-SNE & UMAP", "icon": "3-circle-fill", "subtitle": "(15%)"},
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
Type *hedgehog* into GPT-2 Small. Halfway through the network the word has become a list of 768 numbers, its **activation vector**. Do that for 263 words of four kinds (animals, foods, jobs and feelings) and you have a table with 263 rows and 768 columns.

You can't look at 768 numbers at once. So you ask **PCA**, the most used tool for this job, for a flat picture: the two directions along which the words differ most. What will you see?

- the four kinds of word, each in its own patch
- one cloud with all the words mixed up, because two directions out of 768 can't hold much
- separate groups that have nothing to do with the four kinds.

Write down your guess, and what each picture would tell you about GPT-2. You'll draw it in Part 2️⃣, and then you'll have to find out what it shows.

The rest of the course uses five small families of measuring tools again and again: KL divergence, PCA, maps such as t-SNE, probes, and intervals and tests. Each part of this section takes one family. You start from a case you can work out by hand, build the tool, and then use it on something where it can fool you.

In this section you will:

- work out a KL divergence by hand, and see what changes when you swap its two arguments
- draw GPT-2's picture of 263 words, and design the experiment that explains it
- build the two halves of t-SNE, draw a map with your own code, and test the usual explanation of what it does to cluster sizes
- fit probes to GPT-2's vectors and see what more examples do to them
- put an interval around an accuracy, and check how often it contains the right answer.

You can do the parts in separate sittings and in any order. Each starts with two questions that tell you whether you can skip it. Run the setup first, whichever part you choose. Later cells use functions from earlier parts; if you skipped one, load our versions:

```python
from part7_foundations_toolkit.solutions import kl_divergence, pca_svd, effective_rank, conditional_neighbour_probs, ridge_fit, bootstrap_ci, coverage, permutation_p_value
```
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

How surprised are you, on average, if you believe the wrong distribution? That one question gives you entropy, cross-entropy and KL divergence. It also explains what predicting text has to do with compressing it.

> ##### Learning Objectives
>
> - Understand cross-entropy as a code length and KL divergence as average extra surprise, and work both out by hand for a two-outcome example
> - Implement a KL divergence that handles zero probabilities correctly
> - Predict which of two guessers a KL divergence prefers, in each direction

### 2️⃣ Covariance, whitening, PCA and effective rank

How do features move together, which directions carry the spread, and how many directions does the spread really use? You'll build PCA, draw 263 words with it and test three explanations of the picture.

> ##### Learning Objectives
>
> - Understand covariance as "how features move together", and PCA as "rotate to the directions of greatest spread"
> - Implement PCA with the SVD of the centred data, and effective rank as the exponential of an entropy
> - Design an experiment that tells rival explanations of a PCA picture apart
> - Measure what the first few directions know about a label, next to two controls
> - Predict what shuffling each column does to a spectrum, and say what a shuffle leaves alone

### 3️⃣ t-SNE and UMAP

Which points stay close together when we draw a map? You'll write the probabilities and the loss of t-SNE, draw a map with them, and change one ingredient to see what it was doing.

> ##### Learning Objectives
>
> - Understand t-SNE as "match each point's neighbours in 2D", built from a softmax and a KL divergence
> - Implement the neighbour probabilities and the loss
> - Test an explanation of what a map does to cluster sizes by removing the ingredient it names
> - Measure how many neighbours a map keeps, next to chance and to a perfect score

### 4️⃣ Least squares, ridge and logistic probes

Many lessons read a model by fitting a small model to its activations. What does the fit measure, and when does it fool you?

> ##### Learning Objectives
>
> - Understand least squares as "the projection onto what the features can express", and ridge as "prefer small weights when the data can't decide"
> - Implement ridge regression in closed form, with an unpenalised intercept
> - Predict how a probe's accuracy on new words changes as it gets more words to learn from, with and without a penalty
> - Use shuffled labels as a control for a probe

### 5️⃣ Bootstrap, Monte Carlo standard errors and permutation nulls

If you ran this again, how different could the number be, and could it have come from nothing at all? You'll put an interval around a number by resampling, count how often such intervals are right, and test a difference by shuffling.

> ##### Learning Objectives
>
> - Understand the bootstrap as "pretend the sample is the population and redo the study"
> - Implement a bootstrap interval and measure how often it contains the truth
> - Choose what to resample from the question you want to answer
> - Implement a permutation p-value, and predict what happens when you run many tests at once

### 🎯 Held-out Quiz

Six questions that each change one thing about a run you made in this section, none of which we show you. You predict each result and write down why, then see what really happened and what a good mental model would have said.

> ##### Learning Objectives
>
> - Predict the result of a change to a run you made from the results you already have
> - Name the result your prediction rests on, and notice where your picture of a tool breaks

### ☆ Bonus

UMAP's fuzzy memberships as an extra exercise, what this section doesn't show, two open questions and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

You can run this section on a CPU. The second setup cell downloads GPT-2 Small (about 0.5 GB). The saved run took under two minutes on a laptop CPU, without a graphics card, and used about 2 GB of memory.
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

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

gpt2, tokenizer = utils.load_gpt2(device)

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

Answer both questions before you open the dropdowns. If you get both right, go on to Part 2️⃣.

**1.** A model's cross-entropy loss on some text is 2.0 nats, and the entropy of the text itself is 1.5 nats. What is the KL divergence from the text's distribution to the model's?

<details>
<summary>Answer (open it only if you plan to skip)</summary>

0.5 nats. Cross-entropy is entropy plus KL, so 0.5 nats is what training could still remove.
</details>

**2.** Let $P = (0.5, 0.5)$ and $Q = (1, 0)$. Which of $D_{KL}(P \| Q)$ and $D_{KL}(Q \| P)$ is infinite?

<details>
<summary>Answer (open it only if you plan to skip)</summary>

$D_{KL}(P \| Q)$. $P$ produces the second outcome half the time, and $Q$ calls it impossible. $D_{KL}(Q \| P) = \log 2 \approx 0.69$, because $Q$ only ever produces the first outcome, and $P$ gives that outcome probability one half.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A language model is a compressor

GPT-2 reads and writes text in **tokens**: whole short words, or pieces of longer ones. If it gives the next token probability $q$, its surprise is $-\log_2 q$ bits.
Add up those surprises over a text and you get an *ideal* code length, the number of bits a perfect coding scheme would need if sender and receiver both had the model.
We divide by the number of bytes in the text, so that texts of different length can be compared.

We'll compare that number with the size of a gzip file. (gzip is the program behind `.gz` files. It looks for strings that repeat.) The first text is a paragraph of English. The second is a control: random hexadecimal digits, each one of `0` to `f` with equal probability. Every digit takes one byte, 8 bits.

**Make a prediction first:** what's the lowest number of bits per byte *any* method could reach on the random digits, on average? And will GPT-2 beat gzip on both texts, or only on the English?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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
<img src="media/compression.png" width="640">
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

How can both methods get below eight bits per byte on random text?

<details>
<summary>Answer</summary>

There are only 16 digits, and they're equally likely. So each one carries $\log_2 16 = 4$ bits, and no method can do better than 4 bits per byte on average. Knowing which digits came before doesn't help. Both methods find out quickly that only 16 symbols occur, which already saves almost half. GPT-2 needs 4.11 bits per byte and gzip 4.65, both a little above the limit.

On the English paragraph the gap is much larger: 1.06 against 4.41. English has a lot to predict, and GPT-2 has learned to predict it. Two things are missing from the 1.06: the cost of sending GPT-2 itself (0.5 GB), and a program that turns its probabilities into an actual file.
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

<details>
<summary>PyTorch has <code>F.kl_div</code>. Why not use it?</summary>

You can, but two of its habits catch everybody once.
`F.kl_div(input, target)` computes $D_{KL}(\text{target} \,\|\, \text{input})$, so the order is the opposite of how we write it, and `input` has to be *log*-probabilities.
And its default averages over every entry instead of summing over the outcomes.
The call that agrees with yours, for a batch of rows, is `F.kl_div(q.log(), p, reduction="batchmean")`, which returns the mean of the rows' KL divergences.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which way round?

After "The Eiffel Tower is in", suppose a model gives " Paris" a probability of 85%, " France" 10%, and a little to three other tokens. (We pretend that there are only five tokens.) Two guessers try to say what the model will answer:

- **Guesser A** knows nothing and gives each token 20%.
- **Guesser B** is confident and almost right. It gives " Paris" 98%, but " France" a probability of $10^{-8}$.

**Make a prediction first:** which guesser has the smaller $D_{KL}(\text{model} \,\|\, \text{guess})$? Which has the smaller $D_{KL}(\text{guess} \,\|\, \text{model})$?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

TOKENS = [" Paris", " France", " the", " Europe", " a"]
p_model = t.tensor([0.85, 0.10, 0.03, 0.01, 0.01])
guess_a = t.full((5,), 0.2)
guess_b = t.tensor([0.98, 1e-8, 0.01, 0.005, 0.005])
guess_b = guess_b / guess_b.sum()

guess_kl = {}
for name, guess in [("A", guess_a), ("B", guess_b)]:
    guess_kl[(name, "model first")] = kl_divergence(p_model, guess).item()
    guess_kl[(name, "guess first")] = kl_divergence(guess, p_model).item()
    print(f"guesser {name}: KL(model || guess) = {guess_kl[(name, 'model first')]:.2f}, KL(guess || model) = {guess_kl[(name, 'guess first')]:.2f}")
utils.plot_kl_guess(TOKENS, p_model, guess_a, guess_b, guess_kl)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/kl_guess.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">guesser A: KL(model || guess) = 1.04, KL(guess || model) = 1.43
guesser B: KL(model || guess) = 1.54, KL(guess || model) = 0.12</pre>

</details>

How much does the single token " France" cost guesser B in each direction?

<details>
<summary>Answer</summary>

**Model first.** We average over what the *model* says. It says " France" 10% of the time, and B called that a one-in-a-hundred-million event.
So B pays $0.1 \times \log(0.1 / 10^{-8}) = 1.61$ nats for this one token, which is more than its whole total of 1.54 (its other terms add up to a small negative number).
A is never confidently wrong and pays 1.04. This direction asks: **does the guess leave room for everything the model does?**

**Guess first.** Now we average over what the *guesser* says.
B says " France" once in a hundred million times, so the token costs it nothing you can see: $10^{-8} \log(10^{-8} / 0.1) \approx -1.6 \times 10^{-7}$ nats. B's total is 0.12.
A puts 60% of its guesses on three tokens the model hardly ever says, and pays 1.43. This direction asks: **does the guess avoid what the model avoids?**

Neither direction is the right one. They answer different questions, so say which one you use, and why.
</details>

You'll meet both. [7.1] puts the model first when it checks guesses that were read out of a model's early layers. The penalty in [2.4.1] RLHF puts the model in training first and the reference model second.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - bits per byte on your own text

Paste your own text into `my_text` and **predict first** how many bits per byte GPT-2 and gzip will need. We start with a French sentence. GPT-2 was trained almost only on English. Use a nonempty string with at most 1,023 GPT-2 tokens. Check with `len(tokenizer(my_text)['input_ids'])`. The start token takes the remaining slot.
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

Short texts give gzip little to learn from and it still pays for its header. Try repeating your text a few times within the token limit. Which cost per byte falls further?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- Surprise is $-\log q$. Entropy is your average surprise if you know the true odds. Cross-entropy is your average surprise if you believe other odds. In bits, it's the length of an ideal code.
- KL divergence is the difference: the average *extra* surprise from believing $Q$ while the world runs on $P$. It's zero only when $Q = P$, and infinite when $Q$ rules out something that $P$ does.
- **The trap:** the first argument decides whose behaviour you average over. Swap the two and the ranking of two candidates can flip.
- **Where you'll use it:** cross-entropy is the loss of nearly every language model in the course, starting with [1.1]. KL divergence compares two models or two versions of one model in [1.6], [7.1] and [8.4], and the t-SNE loss in Part 3️⃣ is one.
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

Answer both questions before you open the dropdowns. If you get both right, go on to Part 3️⃣.

**1.** You have a centred matrix of 100 activation vectors, each with 768 features. What shape is its covariance matrix, and what does the entry in row $i$, column $j$ tell you?

<details>
<summary>Answer (open it only if you plan to skip)</summary>

768 by 768. Entry $(i,j)$ measures how features $i$ and $j$ vary together. Positive values mean they tend to rise and fall together, negative values mean opposite movements. Zero covariance still allows a nonlinear relationship. The diagonal holds each feature's variance.
</details>

**2.** You centre 10 vectors with 768 features each. How many principal components can have a variance above zero?

<details>
<summary>Answer (open it only if you plan to skip)</summary>

At most nine. Ten points span at most nine directions once you've subtracted their mean, just as two points lie on a line and three in a plane.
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

Check the centring. A large offset can dominate the uncentred second moment, as it does in the test. Try the points $(1,-5)$ and $(1,5)$ too. Their mean points along the horizontal axis, but the largest uncentred component is vertical. Which squares get added up along each axis?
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

Not 512, and not even 199. Once you've centred 200 samples, at most 199 directions have any variance. Even among those the variances are uneven, because in a finite sample some directions come out louder than others. The noise has 512 equally loud directions and 200 samples can't show them.

**Effective rank is limited by the number of samples as well as by the data.** When you compare two effective ranks, use the same number of samples.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 263 words, one picture

Now the question from the introduction. `utils.word_list()` returns the words: 68 animals, 66 foods, 63 jobs and 66 feelings, all in lower case.
`utils.word_vectors` gives each word to GPT-2 Small as a text of its own. GPT-2 cuts *hedgehog* into three tokens (`hed`, `ge`, `hog`), so we take the vector at the last token, which has seen the whole word.
We read it halfway, after 6 of the 12 layers.

**Make a prediction first:** is the effective rank of this 263 × 768 table closest to 1, 10, 50 or 200? And which of the introduction's three pictures will the first two components give?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

words, kinds = utils.word_list()  # kinds: 0 animal, 1 food, 2 job, 3 feeling
alone = utils.word_vectors(gpt2, tokenizer, words)  # each word is a text of its own
_, shares, coords = pca_svd(alone, 2)

print(f"{len(words)} words with {alone.shape[1]} numbers each")
print(f"component 1 keeps {shares[0]:.2%} of the variance, component 2 keeps {shares[1]:.3%}")
print(f"effective rank {effective_rank(alone):.1f}")
utils.plot_words(coords, shares, kinds)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/words_alone.png" width="560">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">263 words with 768 numbers each
component 1 keeps 99.86% of the variance, component 2 keeps 0.012%
effective rank 1.0</pre>

</details>

One direction holds 99.86% of the variance, and the picture shows two groups. If this were your own experiment you might write "GPT-2 sorts words along a single axis". But look at the colours: both groups contain all four kinds. So what *is* that axis? The quickest way to find out is to read the words.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

small_group = (coords[:, 0] - coords[:, 0].median()).abs() > 1000  # the sign of a component is arbitrary, so use the distance
print(f"the small group, all {small_group.sum()} words:")
print("  " + ", ".join(word for word, small in zip(words, small_group) if small))
print(f"the large group, every eighth of its {(~small_group).sum()} words:")
print("  " + ", ".join([word for word, small in zip(words, small_group) if not small][::8]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">the small group, all 39 words:
  cat, dog, horse, cow, bear, wolf, fox, mouse, rat, monkey, hawk, owl, crow, frog, ant, bee, worm, bread, cream, egg, ham, rice, bean, corn, apple, orange, lime, melon, cake, pie, doctor, builder, driver, editor, author, actor, manager, happy, content
the large group, every eighth of its 224 words:
  pig, elephant, donkey, shark, goose, toad, butterfly, sausage, sandwich, cabbage, pea, mango, peanut, teacher, waiter, sailor, scientist, drummer, cleaner, programmer, sad, jealous, grateful, scared, bitter, shocked, brave, melancholy</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - what makes the small group different?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

There's no code in this exercise. Here are three explanations that fit the two lists:

- **A. Common words.** *Cat*, *bread* and *happy* are words GPT-2 has seen very often, and it stores them in another way than rare ones.
- **B. One token.** GPT-2 didn't have to cut these words into pieces. A word that is a single token gets another kind of vector than a word that was put together from several.
- **C. First in the text.** Whatever token comes first in a text gets a strange vector, whatever it means. In a word that was cut up, the last token isn't first.

For a word that stands alone, B and C always give the same answer. So you need another experiment. Suppose we put one harmless token in front of a word, a newline, and read the word's vector again. For each explanation, write down what you'd see if

1. every word gets a newline in front
2. the words of the small group are used twice, once alone and once behind a newline, and you draw those two sets together.

Which of the two experiments tells more? Decide before you read on, because the next exercise runs one of them.

<details>
<summary>Answer</summary>

| | 1. every word behind a newline | 2. the small group, alone and behind a newline |
|---|---|---|
| **A. common words** | two groups, as before: *cat* is still a common word | one group: the words in both sets are the same |
| **B. one token** | two groups, as before: *cat* is still one token | one group |
| **C. first in the text** | the small group disappears: no word comes first any more | two groups, split exactly by the newline |

C predicts the opposite of A and B in both. The second experiment is the cleaner one, because each word is compared with itself. How common it is, what it means and how it's cut up are the same on both sides, so none of that can explain a difference.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - run the decisive experiment

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Implement `matched_pairs(words, n_tokens, vectors_of)`. Pick the words that are a single token. Return their vectors twice in one table: first all of them alone, then the same words in the same order, each behind a newline (`"\n"`). `vectors_of(words, front)` returns one row for each word in a list, with the text `front` before the word.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def matched_pairs(words: list[str], n_tokens: np.ndarray, vectors_of: Callable) -> Float[Tensor, "two_per_word d"]:
    """Every one-token word twice: the top half of the rows are the words alone, the bottom half the same words, in the
    same order, behind a newline."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    one_token = [word for word, n in zip(words, n_tokens) if n == 1]
    return t.cat([vectors_of(one_token, ""), vectors_of(one_token, "\n")])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_matched_pairs(matched_pairs)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def vectors_of(words: list[str], front: str) -> Tensor:
    return utils.word_vectors(gpt2, tokenizer, words, front)


pairs = matched_pairs(words, utils.count_tokens(tokenizer, words), vectors_of)
half = len(pairs) // 2
_, pair_shares, pair_coords = pca_svd(pairs, 1)
if pair_coords[:half].mean() < pair_coords[half:].mean():
    pair_coords = -pair_coords  # the sign of a component is arbitrary: turn it so that the lone words are on the right
right_side = pair_coords[:, 0] > pair_coords[:, 0].mean()
print(f"{half} one-token words, each alone and behind a newline: component 1 keeps {pair_shares[0]:.2%} of the variance")
print(f"  words on the right-hand side of component 1: {right_side[:half].sum()} of the {half} alone, {right_side[half:].sum()} of the {half} behind a newline")
print(f"  mean length of the vectors: {pairs[:half].norm(dim=1).mean():.0f} alone, {pairs[half:].norm(dim=1).mean():.0f} behind a newline")

behind = vectors_of(words, "\n")
print(f"all {len(words)} words behind a newline: component 1 keeps {pca_svd(behind, 1)[1][0]:.1%}, effective rank {effective_rank(behind):.1f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">39 one-token words, each alone and behind a newline: component 1 keeps 99.95% of the variance
  words on the right-hand side of component 1: 39 of the 39 alone, 0 of the 39 behind a newline
  mean length of the vectors: 3018 alone, 86 behind a newline
all 263 words behind a newline: component 1 keeps 9.0%, effective rank 105.7</pre>

</details>

Which explanations survive?

<details>
<summary>Answer</summary>

Only C. Component 1 separates the lone words from the same words behind a newline without a single mistake.
It can't be about how common a word is or how many tokens it has, because those are equal on both sides.
And with a newline in front of every word, the giant direction is gone from the full table: component 1 falls from 99.86% to about 9%, and the effective rank rises from 1.0 to about 106.

The vectors at the first position are more than thirty times as long as all the others. Variance is made of squares, so a few of them can outweigh everything else.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Explanation C can still mean two things. A word that stands alone has **nothing before it** to look at. It also sits at **place number 0**: GPT-2 adds a learned vector for the place 0, 1, 2, … to each token before the first layer (you build this in [1.1]). Normally the two go together. But the place number is just an input, so we can tell GPT-2 a wrong one.

**Make a prediction first:** a word stands alone, and we say it's at place 1. Is its vector still a giant? And what about a word behind a newline that we say is at place 0?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print(f"{'':8}{'alone,':>16}{'alone,':>16}{'behind newline,':>18}{'behind newline,':>18}")
print(f"{'word':8}{'place 0 (true)':>16}{'told place 1':>16}{'place 1 (true)':>18}{'told place 0':>18}")
for word in ("cat", "dog", "happy"):
    lengths = [utils.vector_length(gpt2, tokenizer, word, front, places) for front, places in (("", [0]), ("", [1]), ("\n", [0, 1]), ("\n", [1, 0]))]
    print(f"{word:8}{lengths[0]:>16.0f}{lengths[1]:>16.0f}{lengths[2]:>18.0f}{lengths[3]:>18.0f}")

one_token = [word for word, n in zip(words, utils.count_tokens(tokenizer, words)) if n == 1]
print(f"all {len(one_token)} one-token words:")
for name, front, places in (("alone, place 0 (true)", "", [0]), ("alone, told place 1", "", [1]), ("alone, told place 5", "", [5]), ("behind newline, told place 0", "\n", [1, 0])):
    lengths = [utils.vector_length(gpt2, tokenizer, word, front, places) for word in one_token]
    print(f"  {name:29} length {min(lengths):.0f} to {max(lengths):.0f}, mean {np.mean(lengths):.0f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                  alone,          alone,   behind newline,   behind newline,
word      place 0 (true)    told place 1    place 1 (true)      told place 0
cat                 3000             104                82              2573
dog                 3031              86                85              2642
happy               2996              92                87              2622
all 39 one-token words:
  alone, place 0 (true)         length 2970 to 3064, mean 3018
  alone, told place 1           length 84 to 112, mean 98
  alone, told place 5           length 86 to 136, mean 101
  behind newline, told place 0  length 2522 to 2703, mean 2622</pre>

</details>

The giant follows the place number. A lone word that is told it's second gets a vector of ordinary length, and a second token that is told it's first becomes a giant. That holds for all 39 one-token words.
The giants we made behind a newline are about 13% shorter than the real ones, so what stands in front plays a small part too.

So the most visible thing in our picture of GPT-2's words was "this token has place number 0".
Many language models have such giants at the start of a text, also models that handle place differently from GPT-2 ([Sun et al., 2024](https://arxiv.org/abs/2402.17762) call them *massive activations*).
The usual repair is to put a token in front that takes the giant and to leave that token out of the analysis.
TransformerLens, the library you'll use from [1.2] on, puts `<|endoftext|>` in front of each text by default for this reason among others.
When you read vectors from a model with other code, check what stands first.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What do the loudest directions know?

You now have two tables of the same 263 words. In the table of lone words, component 1 holds nearly all the variance. Does that make it useful? One way to ask: train a **probe**, a small classifier, to name the kind of a word (animal, food, job or feeling) when it may only look at the first $k$ components. Then test it on words it hasn't seen. Guessing gets about 25% right.

A number like "60% with four components" needs two neighbours before you can read it:

- **$k$ random directions** instead of the top $k$ components. Is PCA's choice better than no choice?
- **shuffled labels**: the same components, but each word gets the label of a random other word. How far from 25% can a probe get when there's nothing to learn?

PCA has to be fitted on the training words only. If the test words helped to choose the directions, they aren't unseen any more.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - write the comparison and its controls

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement `probe_by_directions(X, labels, ks, seed)`. It returns a dictionary with three lists of accuracies, each with one entry for each `k` in `ks`:

- `"top components"`: the probe sees the data along the first `k` principal components of the *training* rows
- `"random directions"`: it sees the data along `k` random directions
- `"shuffled labels"`: as in the first list, but the labels are shuffled among all words before the probe is trained.

Use `utils.half_split(n, seed)` for the row numbers of the training half and the test half, and `utils.probe_accuracy(features, labels, train, test)` for the probe. It takes the features of *all* rows, fits on the `train` rows and scores the `test` rows. Subtract the mean of the training rows from every row before you project it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def probe_by_directions(X: Float[Tensor, "n d"], labels: np.ndarray, ks: list[int], seed: int) -> dict[str, list[float]]:
    """Held-out accuracy of a probe that sees X along only k directions, for each k in ks: the top principal components,
    random directions (control) and the top components with shuffled labels (control)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rng = np.random.default_rng(seed)
    train, test = utils.half_split(len(X), seed)
    centred = X - X[train].mean(0)
    top, _, _ = pca_svd(X[train], max(ks))
    random = t.tensor(rng.normal(size=top.shape), dtype=X.dtype)
    shuffled = rng.permutation(labels)

    def curve(directions: Tensor, y: np.ndarray) -> list[float]:
        return [utils.probe_accuracy(centred @ directions[:k].T, y, train, test) for k in ks]

    return {"top components": curve(top, labels), "random directions": curve(random, labels), "shuffled labels": curve(top, shuffled)}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_probe_by_directions(probe_by_directions)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1</summary>

`pca_svd(X[train], max(ks))[0]` gives you all the components you need, one per row. The first `k` rows are the top `k` components, so you only fit PCA once.
</details>

<details>
<summary>Hint 2</summary>

All three lists come from the same steps with other directions or other labels. Write a small inner function `curve(directions, y)` and call it three times. For random directions, a matrix of independent normal numbers with the shape of the components will do.
</details>

<details>
<summary>Help - the test says that the test rows influenced the directions.</summary>

You fitted PCA on `X`. That includes the rows the probe will be tested on, so they had a say in which directions it may use. Fit PCA on `X[train]`, then project all rows with those components.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Run it on both tables with five different splits. **Make a prediction first:** how good is a probe that sees only component 1 of the lone words, the one with 99.86% of the variance? And how good is one that sees only component 1 behind a newline?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ks = [1, 2, 3, 5, 10, 20, 50, 100]
runs_alone = [probe_by_directions(alone, kinds, ks, seed) for seed in range(5)]
runs_behind = [probe_by_directions(behind, kinds, ks, seed) for seed in range(5)]
curves = {
    "alone": np.array([run["top components"] for run in runs_alone]),
    "behind a newline": np.array([run["top components"] for run in runs_behind]),
    "alone, random directions": np.array([run["random directions"] for run in runs_alone]),
    "alone, shuffled labels": np.array([run["shuffled labels"] for run in runs_alone]),
}
print(f"{'directions the probe may use':30}" + "".join(f"{k:>6}" for k in ks))
for name, accuracy in curves.items():
    print(f"{name:30}" + "".join(f"{a:>6.0%}" for a in accuracy.mean(0)))

_, shares_behind, coords_behind = pca_svd(behind, 2)
utils.plot_word_story((coords, shares), (coords_behind, shares_behind), kinds, ks, curves)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/word_story.png" width="980">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">directions the probe may use       1     2     3     5    10    20    50   100
alone                            25%   57%   73%   73%   79%   79%   79%   79%
behind a newline                 66%   82%   83%   88%   90%   89%   88%   89%
alone, random directions         27%   30%   35%   36%   43%   54%   59%   64%
alone, shuffled labels           23%   24%   24%   24%   22%   22%   25%   27%</pre>

</details>

The bands in the right-hand panel run from the worst to the best of the five splits.

<details>
<summary>Help - how should I interpret this?</summary>

**Left.** One number says nearly everything about the variance of the lone words, and it says almost nothing about their kind: with component 1 alone the probe is right 25% of the time, and guessing gives 25%.

**Middle.** The same words, the same layer and the same PCA. Jobs and feelings now have areas of their own, while animals and foods overlap. The first component alone gives 66%.

**Right.** Look at $k = 2$ for the lone words. Component 2 holds 0.012% of the variance, and it takes the probe from 25% to 57%.
The knowledge was in the table all along, in directions too quiet to see next to the giant. With ten components the lone words reach 79% and the words behind a newline 90%.
Ten random directions give 43%, so PCA's choice does help here. Shuffled labels stay between 22% and 27%.

So "component 1 keeps 99% of the variance" tells you how loud a direction is. What it's about is a separate question, and you answer it with an experiment.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Cosine similarity of the same words

The **cosine similarity** of two vectors is their dot product divided by both lengths: 1 if they point the same way, 0 if they're at right angles. It's the usual measure for "do these two words mean something similar to the model?".

**Make a prediction first:** in the table of lone words, how similar is *cat* to *dog*, *happy*, *doctor* and *hedgehog*? Put the four in order, and say where you expect a clear gap.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def cosine(a: Tensor, b: Tensor) -> float:
    return float(a @ b / (a.norm() * b.norm()))


row = {word: i for i, word in enumerate(words)}
behind_centred = behind - behind.mean(0)
print(f"{'cosine with cat':16}{'alone':>8}{'behind a newline':>19}{'... minus the mean':>21}")
for other in ("dog", "happy", "doctor", "hedgehog"):
    print(f"{other:16}" + "".join(f"{cosine(X[row['cat']], X[row[other]]):>{width}.2f}" for X, width in ((alone, 8), (behind, 19), (behind_centred, 21))))
gaussian = t.tensor(np.random.default_rng(0).normal(size=(2000, 768)))
print(f"size of the cosine between two random directions in 768 dimensions: {np.mean([abs(cosine(a, b)) for a, b in zip(gaussian[:1000], gaussian[1000:])]):.3f} on average")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">cosine with cat    alone   behind a newline   ... minus the mean
dog                 1.00               0.80                 0.46
happy               1.00               0.66                 0.06
doctor              1.00               0.66                 0.07
hedgehog            0.43               0.66                 0.09
size of the cosine between two random directions in 768 dimensions: 0.029 on average</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Among the lone words, *cat* is as close to *happy* and *doctor* as to *dog*, to two decimals: 1.00. In all four texts the vector we read sits at place 0, so all four are the same giant with a little meaning on top. *Hedgehog* is an animal too, but its last token sits at place 2, so it scores much lower.

Behind a newline *dog* is the closest, but *happy* still scores 0.66. The vectors share a large common part. Subtract the mean of all words and that part is gone: *dog* stands out and the others are close to zero. That includes *hedgehog*. Being an animal too isn't enough here.

What is zero worth? Two random directions in 768 dimensions are nearly at right angles, with a cosine of about ±0.03. So 0.03 between two vectors is what chance gives, and 0.66 means nothing until you know what two unrelated words get.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Shuffle every column

Here is a control that destroys structure on purpose. Take a table and shuffle each column on its own. Every feature keeps its values, but features no longer move together. If a low effective rank came from features moving together, the shuffle should make it jump.

We use it on two tables. The first is a toy: 1,000 rows and 64 features that are all driven by 5 hidden factors, plus a little noise. The second is our table of lone words, with effective rank 1.0.

**Make a prediction first:** what happens to the effective rank of each?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def shuffle_columns(X: Tensor) -> Tensor:
    """X with the values of each column in a random order, a different one for each column."""
    return t.stack([X[np.random.default_rng(i).permutation(len(X)), i] for i in range(X.shape[1])], dim=1)


structured = t.tensor(utils.correlated_features())
for name, X in (("toy with 5 hidden factors", structured), ("263 lone words", alone)):
    print(f"{name:26s} effective rank {effective_rank(X):5.1f}, after shuffling each column {effective_rank(shuffle_columns(X)):5.1f}")

spectra = {name: t.linalg.svdvals(X - X.mean(0)).numpy() ** 2 for name, X in (("toy", structured), ("toy, each column shuffled", shuffle_columns(structured)))}
utils.plot_scree(spectra, "Shuffling each column flattens the toy's spectrum")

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">toy with 5 hidden factors  effective rank   5.3, after shuffling each column  53.1
263 lone words             effective rank   1.0, after shuffling each column   1.3</pre>

</details>

The toy does what we hoped. Its effective rank goes from about 5 to about 53, close to its 64 features. The word table hardly moves. What does a shuffle leave alone, and where would you look?

<details>
<summary>Hint</summary>

A shuffle keeps the values in each column, so it keeps each column's *variance*. Print the largest variances.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

variances = alone.var(0)
largest = variances.argsort(descending=True)[:3]
for column in largest.tolist():
    print(f"column {column}: {variances[column] / variances.sum():.2%} of the total variance")

standardised = (alone - alone.mean(0)) / alone.std(0)  # now every column has variance 1
print(f"every column scaled to variance 1: effective rank {effective_rank(standardised):.1f}, after shuffling {effective_rank(shuffle_columns(standardised)):.1f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">column 447: 92.53% of the total variance
column 138: 7.25% of the total variance
column 378: 0.05% of the total variance
every column scaled to variance 1: effective rank 98.4, after shuffling 221.4</pre>

</details>

<details>
<summary>Answer</summary>

One of the 768 numbers, column 447, holds more than 92% of all the variance.
That's a fact about a single column, so shuffling can't touch it: the largest component always keeps at least as much variance as the loudest column.
The low effective rank of the word table comes from *which columns are loud*, and in the toy it comes from *columns that move together*. The shuffle only tests the second.

Scale each column to variance 1 first and the control works again, from about 98 to about 221. That's the structure in the word table that has to do with columns moving together.
Even so, part of it is still the split between the giants and the rest: component 1 of the scaled table mostly tells those two groups apart (correlation 0.88), because the giants differ from the other words in many columns at once.
A control only tests what it breaks, so say what that is before you trust it.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - how loud must a label be before PCA finds it?

In this toy with five features, one direction is loud (standard deviation 4) and has nothing to do with the label. The label moves the points by `-shift` or `+shift` along another direction, which is otherwise very quiet (0.1). The remaining three are noise (0.5). The five directions are rotated at random, so no single feature gives the label away.

At which `shift` will the first component start to carry the label? Choose your own values.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for shift in (0.3, 2.0, 3.0, 5.0):
    kept, first, last = [], [], []
    for seed in range(5):
        X_toy, y_toy = utils.hidden_label_dataset(seed=seed, shift=shift)
        train, test = utils.half_split(len(X_toy), seed)
        X_toy = t.tensor(X_toy)
        components, toy_shares, _ = pca_svd(X_toy[train], 5)
        Z = (X_toy - X_toy[train].mean(0)) @ components.T
        kept.append(toy_shares[0])
        first.append(utils.probe_accuracy(Z[:, :1], y_toy, train, test))
        last.append(utils.probe_accuracy(Z[:, -1:], y_toy, train, test))
    print(f"shift {shift}: component 1 keeps {np.mean(kept):.0%}; a probe on component 1 gets {np.mean(first):.0%}, a probe on component 5 gets {np.mean(last):.0%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">shift 0.3: component 1 keeps 95%; a probe on component 1 gets 51%, a probe on component 5 gets 99%
shift 2.0: component 1 keeps 76%; a probe on component 1 gets 51%, a probe on component 5 gets 53%
shift 3.0: component 1 keeps 61%; a probe on component 1 gets 54%, a probe on component 5 gets 53%
shift 5.0: component 1 keeps 62%; a probe on component 1 gets 100%, a probe on component 5 gets 52%</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

At a shift of 0.3 the two classes are almost perfectly separated in the data, and component 1 knows nothing about them. The label sits in the *last* component, the one you'd throw away first.
At 2 and 3 it's louder than the three noise directions and has moved up to component 2, so neither of our two probes sees it.
Component 1 finds the label only when the label becomes louder than the noise: a shift of ±`shift` has a standard deviation of about `shift`, so the change comes at about 4, the standard deviation of the loud direction.

If you reduce activations with PCA before you probe, steer or compare them, first check that what you're looking for survives.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Whitening

Sometimes you don't want the loud directions to win. **Whitening** rotates to the principal directions and then divides each one by its standard deviation. All directions become equally loud, and the covariance becomes the identity. We've written it for you:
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
**The trap:** whitening turns up quiet directions, and those may be pure noise. If you have fewer rows than features, as in the word table, some directions have no variance at all and you'd divide by zero. [11.2] shows how to choose which ones to keep. Whitening also helps in [11.4] and [19.3].
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## CKA: a similarity between representations, and its trap

Suppose two models, or two layers, look at the same $n$ examples. Do they see them in the same way?
You can't compare their features one by one, because feature 5 of one has nothing to do with feature 5 of the other.
**Linear CKA** (centred kernel alignment) compares something both have: the $n \times n$ table of dot products between examples, after centring each feature.
It's the cosine similarity of those two tables, so it's 1 if they are proportional to each other.

**Make a prediction first:** we give it two tables of random numbers that have nothing to do with each other, for 1,024 examples. What will CKA say with 16 features, and with 16,384?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA between two feature matrices, (n, d1) and (n, d2), for the same n examples."""
    X, Y = X - X.mean(0), Y - Y.mean(0)
    K, L = X @ X.T, Y @ Y.T  # dot products between examples
    return float(np.vdot(K, L) / (np.linalg.norm(K) * np.linalg.norm(L)))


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

With more features than examples, two unrelated tables of noise look almost identical to CKA. For this kind of noise the score is close to $d/(d+n)$. The reason: with very many features each example is about equally long and nearly at right angles to all others, so both dot-product tables are close to the same thing, a diagonal.

A high CKA means something only next to a control with the same $n$ and $d$. [19.1] starts from this check.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- The covariance matrix says how features move together. PCA rotates to the directions of greatest spread. Effective rank says how many directions the spread uses, and it can't be larger than the number of samples minus one.
- **The trap:** PCA finds what is *loud*. In our table of words, 99.86% of the variance was "this token has place number 0". A probe on that direction was no better than guessing. What you wanted to see was in directions with almost no variance.
- To find out what a component is about, look at the examples at its ends, write down rival explanations, and run the experiment on which they disagree. Matched pairs, the same items with one thing changed, are the cleanest.
- A control only tests what it breaks. Shuffling each column breaks "columns move together" and leaves "one column is huge" as it was.
- Cosine similarity and CKA need a baseline too: what do unrelated vectors get?
- **Where you'll use it:** PCA of activations in [9.2], [11.1] and [12.7], effective rank in [14.1] and [15.2], whitening in [11.2] and [11.4], CKA in [19.1].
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

Answer both questions before you open the dropdowns. If you get both right, go on to Part 4️⃣.

**1.** What does the *perplexity* of a t-SNE map set?

<details>
<summary>Answer (open it only if you plan to skip)</summary>

How many neighbours each point pays attention to. For every point, t-SNE picks a width so that its neighbour probabilities have the same entropy as `perplexity` equally likely neighbours.
</details>

**2.** For 1,001 points, a map keeps 40% of each point's 10 nearest neighbours. How much would you expect if the points had been placed on the map at random?

<details>
<summary>Answer (open it only if you plan to skip)</summary>

1%. Each of the 10 original neighbours has a chance of $10/1000$ to be among the 10 nearest on a random map.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Three clusters

PCA can only rotate and drop directions. t-SNE and UMAP draw a different kind of map: they move points around in 2D until close neighbours are close. What do you lose for that freedom?

Here are 300 points in three clusters of 100. A and C have a standard deviation of 1.0, B only 0.1. The distance between B and C is four times the distance between A and B.

**Make a prediction first:** which of these will you still see on a t-SNE map: that A is much wider than B, that C is much further away, both or neither?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

X3, y3 = utils.three_clusters()
Z30 = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X3)
size_data, gap_data = utils.cluster_stats(X3, y3)
size_30, gap_30 = utils.cluster_stats(Z30, y3)
print(f"in the data:           radius A/B = {size_data:.2f}, gap(B, C) / gap(A, B) = {gap_data:.2f}")
print(f"t-SNE (perplexity 30): radius A/B = {size_30:.2f}, gap(B, C) / gap(A, B) = {gap_30:.2f}")
for seed in (1, 2, 3):
    X_new, y_new = utils.three_clusters(seed=seed)
    size, gap = utils.cluster_stats(TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X_new), y_new)
    print(f"  t-SNE of three new clusters drawn the same way: radius A/B = {size:.2f}, gap(B, C) / gap(A, B) = {gap:.2f}")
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">in the data:           radius A/B = 9.34, gap(B, C) / gap(A, B) = 3.96
t-SNE (perplexity 30): radius A/B = 0.99, gap(B, C) / gap(A, B) = 1.00
  t-SNE of three new clusters drawn the same way: radius A/B = 0.95, gap(B, C) / gap(A, B) = 2.07
  t-SNE of three new clusters drawn the same way: radius A/B = 0.97, gap(B, C) / gap(A, B) = 1.94
  t-SNE of three new clusters drawn the same way: radius A/B = 1.00, gap(B, C) / gap(A, B) = 0.96</pre>

</details>

Could you recover either ratio from this map?

<details>
<summary>Answer</summary>

Not the size. A is more than nine times as wide as B in the data, and the map draws them equally wide, for each of the four datasets. The gap ratio is less steady: it varies from map to map and doesn't come close to 4 in any of them. Let's see how t-SNE decides where to put a point.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## t-SNE in three steps

**Step 1: each point picks its neighbours.** If point $i$ picked a neighbour at random, how likely is it to pick $j$? Near points should be likely and far points unlikely. t-SNE uses a softmax over negative squared distances, with a width $\sigma_i$ for each point:

$$
p_{j|i} = \frac{\exp\left(-\|x_i - x_j\|^2 / 2\sigma_i^2\right)}{\sum_{k \neq i} \exp\left(-\|x_i - x_k\|^2 / 2\sigma_i^2\right)}.
$$

The width is chosen so that point $i$ has about `perplexity` neighbours that matter. (The **perplexity** of a row of probabilities is the exponential of its entropy: 30 equally likely neighbours have perplexity 30.) A point in a dense cluster gets a small width, a point in a sparse one a large width.

**Step 2: ask the same question on the map.** Now each pair of points on the map gets a probability $q_{ij}$. Instead of a Gaussian, t-SNE uses a curve with a heavier tail, so that pairs that aren't neighbours can move far apart at little cost:

$$
q_{ij} = \frac{(1 + \|y_i - y_j\|^2)^{-1}}{\sum_{k \neq l} (1 + \|y_k - y_l\|^2)^{-1}}.
$$

This time the sum runs over all pairs at once. To match it, the probabilities from step 1 are turned into one number for each pair: $p_{ij} = (p_{j|i} + p_{i|j}) / 2n$.

**Step 3: move the points until the two agree.** The loss is $D_{KL}(P \,\|\, Q)$, the KL divergence of Part 1️⃣, summed over all pairs. The data comes first. So a pair of close neighbours that the map puts far apart is expensive, and a pair of strangers that the map puts side by side costs much less.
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
`utils.sigmas_for_perplexity` finds the width of each point by a binary search that calls the function you just wrote:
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

A's widths are about ten times B's, just like the clusters themselves.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `tsne_loss`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement steps 2 and 3. `P` is an $n \times n$ matrix with one probability for each pair. It has zeros on the diagonal and adds up to 1. `Y` holds the points on the map. Compute $q_{ij}$ for all pairs $i \neq j$ and return $D_{KL}(P \,\|\, Q)$ as one number. Use your `kl_divergence` from Part 1️⃣.

We'll follow the gradient of this loss to move the points, so it has to be differentiable. Leave the diagonal out *before* you take a logarithm. A term $0 \log 0$ is harmless as a number, but its gradient is `nan`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def tsne_loss(P: Float[Tensor, "n n"], Y: Float[Tensor, "n 2"]) -> Float[Tensor, ""]:
    """KL(P || Q) over all pairs i != j, where Q comes from the Student-t curve 1 / (1 + squared distance) on the map."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    pairs = ~t.eye(len(Y), dtype=t.bool)
    sq_dists = (Y[:, None] - Y[None]).pow(2).sum(-1)
    similarity = 1 / (1 + sq_dists[pairs])
    return kl_divergence(P[pairs], similarity / similarity.sum())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_tsne_loss(tsne_loss)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1</summary>

`pairs = ~t.eye(n, dtype=t.bool)` is a mask of everything off the diagonal. `P[pairs]` and `sq_dists[pairs]` are then flat vectors in the same order, and `kl_divergence` sums over them.
</details>

<details>
<summary>Hint 2</summary>

`(Y[:, None] - Y[None]).pow(2).sum(-1)` gives you all squared distances. Divide by the sum over *all* pairs, not by the sum of each row.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why does the size disappear?

You now have all of t-SNE except for a loop that follows the gradient, and `utils.fit_map` is that loop. So you can do more than use the method: you can take it apart.

The usual explanation of the lost sizes is step 1. Each point gets **its own width**, a tight cluster gets small widths, and that rescales every cluster to the same size. If that's the whole story, there is an easy test. Give all points **one width**, the median of all the widths, and B's small distances stay small.

**Make a prediction first:** with one width for all points, how much wider than B will the map draw A? In the data it's 9.3 times. Then make B much tighter still, so that A is 31 or 93 times as wide. What will the map do?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

spreads = [0.3, 0.1, 0.03, 0.01]  # the standard deviation of cluster B; A keeps 1.0
sizes = {"data": [], "own": [], "shared": []}
maps = {}
for spread in spreads:
    X_b, y_b = utils.three_clusters(spread_b=spread)
    X_b = t.tensor(X_b)
    own = utils.sigmas_for_perplexity(X_b, 30.0, conditional_neighbour_probs)
    shared = t.full_like(own, own.median())
    sizes["data"].append(utils.cluster_stats(X_b.numpy(), y_b)[0])
    for name, widths in (("own", own), ("shared", shared)):
        P_cond = conditional_neighbour_probs(X_b, widths)
        Z = utils.fit_map(utils.joint_probs(P_cond), X_b, tsne_loss)
        maps[(name, spread)] = Z
        sizes[name].append(utils.cluster_stats(Z, y_b)[0])
    neighbours = [utils.perplexity(P_cond)[t.tensor(y_b == k)].median().item() for k in range(3)]
    print(f"A is {sizes['data'][-1]:5.1f}x as wide as B; on the map {sizes['own'][-1]:.2f}x with own widths, {sizes['shared'][-1]:.2f}x with one width"
          f"   (neighbours per point with one width: A {neighbours[0]:.0f}, B {neighbours[1]:.0f}, C {neighbours[2]:.0f})")
utils.plot_size_test(maps[("own", 0.1)], maps[("shared", 0.1)], y3, sizes["data"], sizes["own"], sizes["shared"])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/tsne_size_test.png" width="980">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">A is   3.1x as wide as B; on the map 0.98x with own widths, 1.29x with one width   (neighbours per point with one width: A 22, B 86, C 23)
A is   9.3x as wide as B; on the map 0.98x with own widths, 1.38x with one width   (neighbours per point with one width: A 22, B 99, C 23)
A is  31.1x as wide as B; on the map 0.98x with own widths, 1.40x with one width   (neighbours per point with one width: A 22, B 99, C 23)
A is  93.4x as wide as B; on the map 0.98x with own widths, 1.40x with one width   (neighbours per point with one width: A 22, B 99, C 23)</pre>

</details>

Was the usual explanation right?

<details>
<summary>Answer</summary>

Only a small part of it. With one width for all points, A is drawn about 1.4 times as wide as B when it's really 9.3 times as wide. And when B gets another ten times tighter, the map hardly changes at all.

Look at the number of neighbours. With one width, a point in B has all 99 other points of its cluster as neighbours, and all of them count about equally.
Their distances are tiny compared with the width, so the softmax gives each of them about $1/99$. Make B ten times tighter and it still gives them $1/99$. The probabilities say *who* is a neighbour.
*How near* a neighbour is gets lost as soon as it's well inside the width. No loss function can put back what $P$ doesn't contain.

So taking away the individual widths didn't rescue the sizes. If the size of a cluster matters to you, measure it in the original space.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What does t-SNE draw when there's nothing to find?

**Make a prediction first:** 300 points from a 50-dimensional Gaussian have no clusters at all. What will t-SNE draw at perplexity 2, 30 and 100?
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

At perplexity 2 each point listens to very few neighbours, and pure noise falls into dozens of small clumps. At 30 and 100 the same data is one round cloud.

So clumps on a map are not evidence of groups until you've seen what noise looks like at the same setting. [11.1] takes this further, next to maps of a language model's vectors.
</details>

| A map can suggest | You need the original data for |
|---|---|
| which points to look at together | whether they really are nearest neighbours |
| that there may be groups | whether the groups stay with another seed, and whether noise gives them too |
| | how wide a cluster is, how far apart two are, how dense a region is |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## UMAP in two paragraphs

UMAP is the other map you'll meet. It starts from the $k$ nearest neighbours of each point and gives every one of them a *membership* between 0 and 1. The nearest gets exactly 1.
The others fall off with distance, at a rate chosen for each point so that its memberships add up to $\log_2 k$.
Then the points move until pairs with a high membership are close and pairs with a low one are apart.

Again each point is measured against its own neighbours, so be as careful with sizes and gaps as you are with t-SNE. UMAP's maps often look tidier. That isn't evidence that it found more. You can build the memberships in the Bonus.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Do two maps keep the same neighbours?

There is something you *can* measure about a map. For each point, take its $k$ nearest neighbours in the data and its $k$ nearest on the map. What share of the first list is in the second?
Averaged over all points, that's the **$k$-nearest-neighbour overlap**. It works for any two pictures of the same items: two layers, two models, or a layer and its map. [12.7] and [19.1] use it.

Two numbers frame it. A perfect map scores 1. A map with its points shuffled scores about $k/(n-1)$ by chance.

**Make a prediction first:** three clusters in two dimensions, drawn on a map with two dimensions. Will the ten nearest neighbours survive completely?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

K = 10
Z5 = TSNE(n_components=2, perplexity=5, init="pca", random_state=0).fit_transform(X3)
Z15 = TSNE(n_components=2, perplexity=15, init="pca", random_state=0).fit_transform(X3)
unrelated_map = Z30[np.random.default_rng(1).permutation(len(Z30))]  # same layout, points shuffled

print(f"chance level k / (n - 1) = {K / (len(X3) - 1):.3f}")
for name, Z in (("the data itself", X3), ("t-SNE, perplexity 5", Z5), ("t-SNE, perplexity 15", Z15), ("t-SNE, perplexity 30", Z30), ("shuffled map (control)", unrelated_map)):
    print(f"{name:24s} keeps {utils.knn_overlap(X3, Z, K):.2f} of each point's {K} nearest neighbours")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">chance level k / (n - 1) = 0.033
the data itself          keeps 1.00 of each point's 10 nearest neighbours
t-SNE, perplexity 5      keeps 0.75 of each point's 10 nearest neighbours
t-SNE, perplexity 15     keeps 0.83 of each point's 10 nearest neighbours
t-SNE, perplexity 30     keeps 0.87 of each point's 10 nearest neighbours
shuffled map (control)   keeps 0.04 of each point's 10 nearest neighbours</pre>

</details>

The data has only two dimensions, so the plane itself would have been a perfect map with an overlap of 1.00. t-SNE keeps between 75% and 87%. That's far above chance (3%), and it also means that between one and three of ten neighbours on the map are wrong, in the easiest case there is.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - change the perplexity

Which perplexities leave the radius ratio near 1? Does any setting let some of the real difference through? Compare the widths $\sigma$ too.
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

At perplexity 5, 10 and 50 the ratio stays between 1.00 and 1.12, against 9.34 in the data. The widths grow with the perplexity, but A's stay about ten times B's, which is the ratio of the clusters themselves. The map shown is for perplexity 50.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- t-SNE turns distances into probabilities of being a neighbour, asks the same of the points on the map, and moves them to lower $D_{KL}(P \| Q)$.
- **The trap:** sizes, gaps and clumps on the map look like facts about the data. Our map drew a cluster that is nine times wider at the same width, and turned noise into dozens of clumps at perplexity 2.
- The usual reason given for the lost sizes is that each point has its own width. We took that away and the map still didn't notice whether B was 9 or 93 times tighter than A. Well inside the width, the probabilities keep who is near and lose how near.
- What you can measure is how many neighbours a map keeps. Compare it with 1 and with $k/(n-1)$.
- **Where you'll use it:** t-SNE and its noise control in [11.1], overlap of neighbours in [12.7] and [19.1].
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

Answer both questions before you open the dropdowns. If you get both right, go on to Part 5️⃣.

**1.** A probe with 768 weights gets 100% on its 500 training examples. Name a run you'd want to see before you believe that it found something.

<details>
<summary>Answer (open it only if you plan to skip)</summary>

The same probe on examples it hasn't seen, next to the same probe trained on shuffled labels and scored the same way. With more weights than examples, a linear probe can usually fit any labels at all, so the 100% says nothing.
</details>

**2.** In ridge regression, why is the intercept left out of the penalty?

<details>
<summary>Answer (open it only if you plan to skip)</summary>

Penalising it would pull all predictions towards zero, and the weights would change if you added 100 to every target. With a free intercept, adding 100 to every target adds 100 to the intercept and changes nothing else.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A probe on coin flips

A **probe** is a small model that you train on the activations of a network to find out what they contain: "can a linear readout of this layer tell the two classes apart?" You used one in Part 2️⃣ (if you did that part).

Let's give one an impossible job. Each example has 512 random features, and its label is a coin flip, so there's nothing to find. We train on 200 examples and test on 200 new ones.

**Make a prediction first:** what accuracy will the probe have on the examples it was trained on, and on the new ones?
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

The probe gets every training example right and is no better than guessing on new ones. So 100% on the training set can mean "I had enough weights to write down 200 coin flips". The rest of this part is about why that happens and what helps.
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

Now back to the coin flips. A sheet spanned by $d$ columns inside a space of $n$ examples fills the whole space once $d \geq n$ (for generic features).
Then $y$ is already on the sheet, the projection is $y$ itself, and the residual is zero for *any* labels, coin flips included. That's how the probe above could fit coin flips: it had 512 columns for 200 examples.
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

We leave the intercept $b$ out of the penalty for the reason in the second self-check. Centre $X$ and $y$ by subtracting their means. For a positive penalty the solution is

$$
w = (X_c^\top X_c + \lambda I)^{-1} X_c^\top y_c, \qquad b = \bar y - \bar x \cdot w .
$$

With $\lambda = 0$ we get ordinary least squares. The inverse above then requires $X_c$ to have full column rank, as in the exercise's zero-penalty test. Otherwise use a least-squares solver or pseudoinverse. As $\lambda$ grows, $w$ shrinks towards zero and predictions approach the training mean of $y$.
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
    w = t.linalg.solve(X_c.T @ X_c + lam * t.eye(X.shape[1], dtype=X.dtype, device=X.device), X_c.T @ (y - y_mean))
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
## More words to learn from

Now a probe on a real model. We go back to the 263 words of Part 2️⃣, each behind a newline, halfway through GPT-2 Small. The question for the probe: is this word an animal or a food, or is it a job or a feeling? For classification we use your `ridge_fit` on labels of $+1$ and $-1$, and take the sign of $Xw + b$ as the answer.

To keep it small, the probe gets 60 of the 768 numbers, picked at random. We scale each number once, over all the words.
That looks at the test words but never at their labels; in a strict study you'd take the scale from the training words only. We train it on 10 words, then on 20, and so on up to 200.
We always test on all the other words, and repeat everything 40 times with other words and other numbers. There are three versions:

- **no penalty** ($\lambda = 10^{-6}$, just enough to make the solution unique)
- **a penalty** of $\lambda = 10$
- **shuffled labels**, no penalty, as the control.

**Make a prediction first:** sketch the accuracy on new words from 10 training words to 200, with and without the penalty. Does it rise all the way? Does it flatten? Does anything else happen?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

words, kinds = utils.word_list()
X_words = utils.word_vectors(gpt2, tokenizer, words, front="\n")
X_words = (X_words - X_words.mean(0)) / X_words.std(0)  # one scale for all 768 numbers; no labels used
y_words = t.tensor(np.where(kinds < 2, 1.0, -1.0))  # animal or food against job or feeling


def probe_curve(ns: list[int], d: int, lam: float, shuffle: bool = False, repeats: int = 40, first_seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Accuracy on unseen words and length of the weight vector, both of shape (repeats, len(ns))."""
    accuracy, norms = np.zeros((repeats, len(ns))), np.zeros((repeats, len(ns)))
    for r in range(repeats):
        rng = np.random.default_rng(first_seed + r)
        order = t.tensor(rng.permutation(len(X_words)))
        columns = t.tensor(rng.choice(X_words.shape[1], size=d, replace=False))
        y = y_words[t.tensor(rng.permutation(len(y_words)))] if shuffle else y_words
        for j, n in enumerate(ns):
            train, test = order[:n], order[n:]
            w, b = ridge_fit(X_words[train][:, columns], y[train], lam)
            accuracy[r, j] = ((X_words[test][:, columns] @ w + b).sign() == y[test]).double().mean()
            norms[r, j] = w.norm()
    return accuracy, norms


ns = [10, 20, 30, 40, 50, 60, 70, 80, 100, 120, 160, 200]
free, free_norms = probe_curve(ns, d=60, lam=1e-6)
penalised, _ = probe_curve(ns, d=60, lam=10.0)
control, _ = probe_curve(ns, d=60, lam=1e-6, shuffle=True)

print(f"{'training words':32}" + "".join(f"{n:>6}" for n in ns))
for name, values in (("no penalty", free), ("penalty 10", penalised), ("shuffled labels, no penalty", control)):
    print(f"{name:32}" + "".join(f"{v:>6.2f}" for v in values.mean(0)))
print(f"{'median length of the weights':32}" + "".join(f"{v:>6.2f}" for v in np.median(free_norms, axis=0)))
print(f"standard error of the accuracies: at most {max(a.std(0, ddof=1).max() for a in (free, penalised, control)) / np.sqrt(len(free)):.3f}")
utils.plot_probe_vs_examples(ns, {"no penalty": free, "penalty 10": penalised, "shuffled labels, no penalty": control}, np.median(free_norms, axis=0), d=60)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/probe_vs_examples.png" width="860">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">training words                      10    20    30    40    50    60    70    80   100   120   160   200
no penalty                        0.75  0.82  0.81  0.79  0.73  0.62  0.72  0.76  0.82  0.85  0.88  0.90
penalty 10                        0.74  0.83  0.84  0.85  0.86  0.86  0.86  0.86  0.88  0.88  0.90  0.91
shuffled labels, no penalty       0.49  0.49  0.50  0.50  0.50  0.50  0.50  0.49  0.49  0.51  0.51  0.52
median length of the weights      0.36  0.51  0.65  0.83  1.27  3.57  1.67  1.16  0.90  0.81  0.71  0.65
standard error of the accuracies: at most 0.013</pre>

</details>

At which number of words is the probe without a penalty at its worst, and what's special about that number?

<details>
<summary>Answer</summary>

At 60, the number of weights. With 20 words the probe is right about 82% of the time. Give it 60 words and it falls to about 62%. It takes about 100 words to win back what it lost, and at 200 it reaches 90%.

- **Fewer words than weights:** many weight vectors fit the training words perfectly. The solution with the smallest weights is picked, and that one is quite sensible.
- **As many words as weights:** the weights are only just enough to fit every word. There is hardly any choice left, so the probe must take whatever fits, even if it needs huge weights to do it. The right-hand panel shows that: the weights are longest at 60.
- **More words than weights:** a perfect fit is no longer possible. The probe has to compromise, and its mistakes average out.

A penalty of 10 forbids the huge weights, and the dip is gone. The shuffled control stays at about 0.50 all along, so the dip isn't a quirk of how we score.

GPT-2 Small has 768 numbers for each token. If you train a probe on all of them, expect the bad spot near 768 examples, which is a very ordinary size for a dataset. This is called **double descent**.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- Least squares projects the labels onto what the features can express. With at least as many features as examples it can express any labels, coin flips included.
- Ridge adds a price for long weights, $\lambda \|w\|^2$, and leaves the intercept free. Centre the data, solve $(X_c^\top X_c + \lambda I) w = X_c^\top y_c$ and set $b = \bar y - \bar x \cdot w$.
- **The trap:** accuracy on the training examples says nothing when there are many weights. And without a penalty, *more* examples can make a probe worse: ours was at its worst when it had as many words as weights.
- Report accuracy on unseen examples, next to the same probe on shuffled labels, and use a penalty.
- **Where you'll use it:** [0.6] and [1.3.1] train probes on real models. [0.6] also adds a harder control, a made-up task that a probe can only solve by memorising words. Ridge returns in [11.6] and [12.5].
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

Answer both questions before you open the dropdowns. If you get both right, go on to the quiz.

**1.** You report a probe's accuracy from one run: 0.74. Rerun it with another random split and you get 0.79. Which number is the probe's accuracy?

<details>
<summary>Answer (open it only if you plan to skip)</summary>

Both are scores on individual splits. To estimate the mean over random splits of this dataset, average many runs. To describe the variability of one run, also report the spread of the individual scores.
</details>

**2.** A permutation test shuffles the labels 99 times, and none of the shuffles gives a statistic as large as the one you observed. What p-value do you report: 0, or something else?

<details>
<summary>Answer (open it only if you plan to skip)</summary>

Report $1/100 = 0.01$. Include the observed arrangement in the count. It ties itself, so even when all 99 shuffled statistics are smaller, one of the 100 arrangements is at least as extreme. This is the smallest p-value the procedure can report.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which split do you believe?

You have 160 examples with 20 features and a label. You train a probe on 60 of them, picked at random, and test it on the other 100. Then you do it again with another random split.

For this part we invented the data ourselves: the features are Gaussian, and the label leans on one direction. So we can do something you never can with real data: let 400 people do this same small study, each with 160 examples of their own, and compare their answers with the truth. `utils.probe_studies` does all the training. First look at one person's results.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

studies, first_test, truth = utils.probe_studies(n_studies=400, n_splits=40)  # don't print `truth` yet
mine = studies[0]  # one study: the test accuracy of 40 splits of the same 160 examples
print("test accuracy of my first five splits:", ", ".join(f"{a:.2f}" for a in mine[:5]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">test accuracy of my first five splits: 0.63, 0.68, 0.66, 0.67, 0.67</pre>

</details>

Which of these do you put in the paper? Their mean is a good start. But how far could the mean be off?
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
## Does the interval do what it says?

A 95% interval promises this: if you repeated the whole study many times, about 95% of the intervals would contain the true value. That's a promise about a procedure, so you can test it by repeating. All you need is a case where you know the truth.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - count how often the interval is right

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Implement `coverage(samples, truth, rng)`. Each row of `samples` is one study's data. Compute a 95% bootstrap interval for the mean of each row, with your `bootstrap_ci` and 1,000 resamples. Return all the intervals, as an array of shape `(n_studies, 2)`, and the share of them that contain `truth`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def coverage(samples: Float[np.ndarray, "n_studies n"], truth: float, rng: np.random.Generator) -> tuple[Float[np.ndarray, "n_studies 2"], float]:
    """The 95% bootstrap interval for the mean of each row, and the share of the intervals that contain `truth`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    intervals = np.array([bootstrap_ci(row, lambda a: a.mean(-1), 1000, 0.05, rng) for row in samples])
    return intervals, float(np.mean((intervals[:, 0] <= truth) & (truth <= intervals[:, 1])))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_coverage(coverage)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We start with the easiest case: independent draws from a normal distribution whose true mean is 0.

**Make a prediction first:** what share of the intervals will contain 0 when each study has 50 values? And when each has only 5?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for n in (50, 5):
    normal_studies = np.random.default_rng(0).normal(size=(1000, n))
    _, share = coverage(normal_studies, 0.0, np.random.default_rng(1))
    print(f"{n:>2} values in each study: {share:.1%} of 1,000 intervals contain the true mean")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">50 values in each study: 92.7% of 1,000 intervals contain the true mean
 5 values in each study: 83.8% of 1,000 intervals contain the true mean</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

With 50 values the interval comes close to its promise. With 5 it doesn't: it's too narrow and misses the truth about three times as often as it should. Five values rarely show you the full spread of what they came from, and the resamples can only repeat those five.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Monte Carlo standard errors

The 1,000 studies are a sample too, so the share you just measured is itself uncertain. If each of $N$ independent trials succeeds with probability $p$, the observed share has a standard error of

$$
\text{SE} = \sqrt{\frac{p(1-p)}{N}}.
$$

With $p \approx 0.93$ and $N = 1000$ that's 0.008, so a second run with 50 values could easily give 92% or 94%. A true coverage of 95% would be almost three standard errors away from the 92.7% we got. So this interval is probably a little too narrow even at 50 values. To halve the standard error you need four times as many trials.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Forty splits of the same data

Back to the probe. More splits should give a better answer, so now use all forty of your splits and put an interval around their mean.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

low, high = bootstrap_ci(mine, lambda a: a.mean(-1), n_boot=5000, alpha=0.05, rng=np.random.default_rng(0))
print(f"mean accuracy over my 40 splits: {mine.mean():.3f}, 95% bootstrap interval ({low:.3f}, {high:.3f})")
print(f"single splits range from {mine.min():.2f} to {mine.max():.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">mean accuracy over my 40 splits: 0.680, 95% bootstrap interval (0.666, 0.693)
single splits range from 0.60 to 0.76</pre>

</details>

That looks precise. **Make a prediction first:** the other 399 people did the same with 160 examples of their own. How many of the 400 intervals contain the true accuracy of such a probe on new examples?

- about 95%, as in the normal case with 50 values
- fewer. If so, would you do better with only 5 splits, or worse?

Write down a third way to use the same data: take *one* split, and resample its 100 test examples (each one right or wrong) instead of the splits. Better or worse than forty splits?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rows = {
    "5 splits": studies[:, :5],
    "40 splits": studies,
    "100 test examples of one split": first_test,  # 1.0 where the first split's probe was right, 0.0 where it was wrong
}
results = {name: coverage(values, truth, np.random.default_rng(2)) for name, values in rows.items()}
print(f"true accuracy: {truth:.3f}")
for name, (intervals, share) in results.items():
    print(f"resampling {name:32s} the interval contains the truth in {share:.0%} of 400 studies; mean width {np.diff(intervals).mean():.3f}")
utils.plot_hit_rates({name: r[0] for name, r in results.items()}, truth, {name: r[1] for name, r in results.items()})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/hit_rates.png" width="980">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">true accuracy: 0.726
resampling 5 splits                         the interval contains the truth in 60% of 400 studies; mean width 0.060
resampling 40 splits                        the interval contains the truth in 33% of 400 studies; mean width 0.026
resampling 100 test examples of one split   the interval contains the truth in 91% of 400 studies; mean width 0.172</pre>

</details>

Why do forty splits do worse than five?

<details>
<summary>Answer</summary>

My own interval, (0.666, 0.693), is one of those that missed: the truth is 0.726. All forty splits use the *same 160 examples*. If your 160 happen to be a bit hard, as mine were, every split is a bit hard.
More splits tell you more and more exactly what the accuracy is **on these 160 examples**, and nothing about the next 160.
So the interval gets narrower around a value that isn't the truth, and it misses more often.

Resampling the test examples asks the right question: what if I had met other examples? The interval is almost seven times as wide, and it's right in 91% of the studies. (It isn't quite 95% because it still leaves out one thing, the 60 training examples that could have been different too.)

**Resample the thing that would be new if you did the study again.** That's usually prompts, images or people. It's rarely random seeds.
</details>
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

Every split has a distinct partner with the two groups swapped. The gap changes sign, so the two absolute gaps tie. Here the observed split and its partner are the only ones with $|\mathrm{gap}|=4$. That makes $2/20=0.10$ both our exact two-sided p-value and the smallest possible one for these data.

When there are too many splits to list, we can sample `n_perm` independent random shuffles instead. We report the Monte Carlo p-value

$$
p = \frac{1 + \#\{\text{shuffles at least as extreme as the observed}\}}{n_{\text{perm}} + 1}.
$$

The $+1$ counts the observed arrangement in addition to the random draws. This procedure can report as little as $1/(n_{\text{perm}}+1)$ if none of the sampled shuffles ties or exceeds the observed statistic. That's a different calculation from listing every split once.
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

Check the $+1$ and count ties. A shuffle can reproduce the observed absolute gap even for perfectly separated groups. If none of your sampled shuffles does as well, the observed split itself still counts once.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does the p-value do what it says?

Again we test a promise. If there's no effect, p-values should be spread evenly between 0 and 1, so about 5% of them are at or below 0.05. If there is an effect, they should pile up near 0. We run your test on 300 experiments of each kind, with 15 values in each group. The effect we plant is a shift of one standard deviation.

**Make a prediction first:** how often will the test notice the planted effect?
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

With no effect, 4.7% of the p-values are at or below 0.05, as promised. With 199 shuffles the smallest p-value you can get is $1/200 = 0.005$.

With the planted effect the test says yes in 73% of the experiments. In about one of four it misses an effect that is really there. So "p was above 0.05" doesn't mean "there's no effect". It can also mean "I had 15 values in each group".
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Twenty tests of nothing

One p-value below 0.05 is a one-in-twenty event for a single test with a continuous uniform p-value under the null. What happens when we compare many metrics, layers, heads or features?

**Make a prediction first:** suppose 20 independent tests each have a 5% chance of a false alarm and all 20 null hypotheses are true. How many false alarms do you expect, and how often will you see at least one?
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

That's one experiment. Now repeat it 2,000 times and count the discoveries each time. (We use a t-test here because it's much faster. For normal data it gives nearly the same p-values.) We also try the **Bonferroni correction**: call a result significant only if its p-value is below $\alpha / m$, the level divided by the number of tests.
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

Twenty tests with a 5% risk each give one false discovery on average. If the tests are independent, the chance of *none* is $0.95^{20} = 0.36$, so about 64% of the experiments have something to report, and it's never real.

Bonferroni brings that back to about 5%. It works for dependent tests too, because the chance that any of them fails is at most the sum of the 20 small risks. The price is that you'll also miss more real effects.

When you scan layers, heads, features or prompts, count how many you looked at and say so.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

- The bootstrap pretends that your sample is the population and repeats the study. An interval is a promise about a procedure, and you can check the promise by simulation. At 5 values it was broken.
- **The trap:** resampling the wrong thing. Forty splits of the same examples gave narrow intervals that contained the truth in only a third of the studies. Resample what would be new the next time.
- A permutation test shuffles the labels and asks how often chance does as well. Count ties and count the observed arrangement: $(1+B)/(N+1)$ for $B$ hits in $N$ shuffles.
- Twenty tests of nothing give at least one "discovery" about two times out of three. Say how many tests you ran.
- **Where you'll use it:** nearly everywhere. [6.1] and [9.1] build permutation nulls, [10.1] and [14.2] use your bootstrap, and [13.1] resamples whole prompts for the reason you've just seen.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What you can now claim, and what backs it

| Claim | The run behind it | The control |
|---|---|---|
| The ranking of two guessers depends on the direction of the KL | two guessers scored both ways (Part 1️⃣) | the same guessers, the same model |
| GPT-2's giant direction in our words is about the place number 0 | the same words alone and behind a newline; false place numbers (Part 2️⃣) | each word is compared with itself |
| Variance doesn't tell you what a direction knows | a probe on the first $k$ components | random directions, shuffled labels |
| A t-SNE map doesn't show how wide a cluster is | B made 3 to 93 times tighter than A (Part 3️⃣) | one width for all points |
| More examples can make a probe without a penalty worse | 10 to 200 words for 60 weights (Part 4️⃣) | a penalty, shuffled labels |
| Resampling splits gives intervals that are too narrow | 400 studies with a known truth (Part 5️⃣) | resampling test examples |

All of this comes from one small model, 263 words and toy data. What carries over to your own work is the way to check, more than the numbers.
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
You've run each tool in this section at least once. We changed one thing in six of those runs and haven't shown you the results. Before you see them, predict them.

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

**From the lesson.** In Part 1, a town is sunny on 90% of days ($P = (0.9, 0.1)$) and a forecaster always says 50/50 ($Q$). You found $D_{KL}(P \| Q) = 0.368$ and $D_{KL}(Q \| P) = 0.511$.

**This question changes.** The forecaster is now almost sure of sun.

```diff
  P = t.tensor([0.9, 0.1])    # how often it is sunny, rainy
- Q = t.tensor([0.5, 0.5])    # the forecaster who always says 50/50
+ Q = t.tensor([0.99, 0.01])  # a forecaster who is almost sure of sun
```

Which is larger now, the **forward** KL, $D_{KL}(P \| Q)$, or the **reverse** KL, $D_{KL}(Q \| P)$?

## Q2. One word without its newline &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 2, the table of 263 words had an effective rank of 1.0 when each word stood alone, and 105.7 when each had a newline in front.

**This question changes.** All words get a newline except one: *cat* stands alone.

```diff
- table = utils.word_vectors(gpt2, tokenizer, words, front="\n")
+ fronts = ["" if word == "cat" else "\n" for word in words]
+ table = utils.word_vectors(gpt2, tokenizer, words, front=fronts)
  print(f"{effective_rank(table):.1f}")
```

The effective rank is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 1.5 | 1.5 to 5 | 5 to 20 | 20 to 60 | 60 or above |

## Q3. A larger perplexity &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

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
| below 1.1 | 1.1 to 1.4 | 1.4 to 2 | 2 to 4 | 4 or above |

## Q4. Fewer samples &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 2, 200 samples of 512-dimensional noise had an effective rank of 163.5.

**This question changes.** Only the number of samples.

```diff
- noise = t.tensor(np.random.default_rng(0).normal(size=(200, 512)))
+ noise = t.tensor(np.random.default_rng(0).normal(size=(100, 512)))
  print(f"effective rank: {effective_rank(noise):.1f}")
```

The effective rank is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 40 | 40 to 70 | 70 to 85 | 85 to 95 | 95 or above |

## Q5. A probe that sees less &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 4, a probe without a penalty saw 60 of GPT-2's 768 numbers. Trained on 60 words, it got 0.62 on new words (mean of 40 repeats).

**This question changes.** The probe sees only 20 of the 768 numbers. It's still trained on 60 words, without a penalty.

```diff
- accuracy, _ = probe_curve([60], d=60, lam=1e-6)
+ accuracy, _ = probe_curve([60], d=20, lam=1e-6)
```

The mean accuracy on new words is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.50 | 0.50 to 0.56 | 0.56 to 0.66 | 0.66 to 0.72 | 0.72 or above |

## Q6. Ten times as many splits &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 5, 400 people put a 95% bootstrap interval around the mean accuracy of 40 splits of their own 160 examples. The interval contained the truth in 33% of the studies. With 5 splits it was 60%.

**This question changes.** Everybody uses 400 splits.

```diff
- studies, first_test, truth = utils.probe_studies(n_studies=400, n_splits=40)
+ studies, first_test, truth = utils.probe_studies(n_studies=400, n_splits=400)
  intervals, share = coverage(studies, truth, np.random.default_rng(2))
```

The share of the 400 intervals that contain the truth is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 15% | 15% to 28% | 28% to 40% | 40% to 60% | 60% or above |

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
    "Q6": "",
}
my_reasons = {  # one sentence each: which result from this section are you relying on?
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
        "Q2": Interval("b", points=3),
        "Q3": Interval("c", points=3),
        "Q4": Interval("d", points=4),
        "Q5": Interval("e", points=4),
        "Q6": Interval("a", points=4),
    }
)
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: a forecaster who is almost sure</summary>

The forward KL is 0.144 and the reverse KL is 0.071. **Answer: forward.**

**The mental model.** The first argument decides whose behaviour you average over. The forward KL averages over the real weather.
It rains on 10% of days, and the forecaster called that a 1% event: rain costs $0.1 \log(0.1 / 0.01) = 0.230$ nats and sun gives back 0.086. The reverse KL averages over the forecaster's own beliefs.
This forecaster hardly ever expects rain, so the rain term is small ($-0.023$) and sun costs 0.094. It's guesser B from Part 1 again.

**If you chose reverse,** you may have carried over the 50/50 forecaster. That one expected far too much rain, this one far too little, and the ranking flips.
</details>

<details>
<summary>Reveal - Q2: one word without its newline</summary>

The effective rank is 1.83 with *cat* alone. With any other one-token word instead of *cat* it's between 1.79 and 1.85. **Answer: b.**

**The mental model.** Variance is made of squares. The lone word's vector is more than thirty times as long as the others, so its square is about a thousand times as large, and it outweighs 262 normal words together. One wrong row in 263 is enough to give component 1 more than 90% of the variance.

**If you chose e or d,** you gave each row the same say, as if one word could only change 1/263 of the picture. **If you chose a,** you had the right idea and went a little too far: with 39 giants the rank was 1.0, and with a single one the normal words still leave a trace.
</details>

<details>
<summary>Reveal - Q3: a larger perplexity</summary>

| setting | radius ratio A/B, three data seeds |
| --- | --- |
| perplexity 30 (the lesson) | 0.99, 0.95, 0.97 |
| perplexity 100 | 1.68, 1.69, 1.68 |

**Answer: c.**

**The mental model.** Each point's width is set so that it has about `perplexity` neighbours. Each cluster has 100 points, so at perplexity 100 a point in B can't find enough neighbours at home.
Its width has to grow until it reaches other clusters: B's median width jumps from 0.05 to about 2.1, nearly the same as A's (2.4).
So A and B are measured with almost the same width, as in the experiment with one width for all points. The outcome is of the same kind: a little of the size shows, and nothing like 9.34.

**If you chose a or b,** you used the pattern from perplexity 5 to 50 outside the range in which you saw it. **If you chose d or e,** you expected that equal widths would bring the size back. Part 3 showed that they don't.
</details>

<details>
<summary>Reveal - Q4: fewer samples</summary>

| samples | effective rank, five seeds |
| --- | --- |
| 200 (the lesson) | 163.5, 163.9, 163.7, 163.3, 163.7 |
| 100 | 89.8, 89.9, 89.8, 89.6, 89.5 |

**Answer: d.**

**The mental model.** The effective rank can't be above $n - 1 = 99$. How close does it get? With 512 features and only 100 samples, the samples are nearly at right angles to each other, so the 99 directions are almost equally loud. With 200 samples they are less even: 164 of 199, or 82%, against 90 of 99, or 91%.

**If you chose c,** you scaled the old result down in proportion ($0.82 \times 100 = 82$). That's a sensible guess, but the share isn't constant. **If you chose e,** you expected the 99 directions to be almost exactly equal, which takes more than twice as many features: about 1,200 for a rank of 95. **If you chose a or b,** you let the rank fall faster than the samples.
</details>

<details>
<summary>Reveal - Q5: a probe that sees less</summary>

| numbers the probe sees | accuracy after 60 training words, three sets of 40 repeats |
| --- | --- |
| 60 (the lesson) | 0.615, 0.567, 0.607 |
| 20 | 0.774, 0.763, 0.782 |

**Answer: e.** A probe that sees a third of the numbers is much better.

**The mental model.** The bad spot isn't at "60 words". It's where the number of words equals the number of weights. With 20 weights it moves to 20 words, and at 60 words this probe has three words for each weight and is well past it.

**If you chose a or b,** you reasoned that less information means a worse probe. That would be right for a probe with a penalty, or with plenty of words. **If you chose c,** you expected no change. **If you chose d,** you had the direction and underestimated how much the bad spot costs.
</details>

<details>
<summary>Reveal - Q6: ten times as many splits</summary>

| splits for each study | the interval contains the truth, three seeds of 400 studies |
| --- | --- |
| 40 (the lesson) | 0.330, 0.333, 0.355 |
| 400 | 0.095, 0.092, 0.120 |

**Answer: a.**

**The mental model.** More splits make the interval narrower: ten times as many splits, about a third of the width. But it narrows around the accuracy *on these 160 examples*, and that value is as far from the truth as before. So the more work you do, the more often you're confidently wrong.

**If you chose c,** you expected that the splits don't matter once there are enough. **If you chose d or e,** you expected more work to give better coverage. It would, if each split brought new examples.
</details>

## What this quiz tested

- **The first argument of a KL decides whose behaviour you average over** (Q1).
- **A few very long rows can own the whole spectrum** (Q2). Look at the lengths of your vectors before you run PCA.
- **t-SNE's widths count neighbours, and a cluster has only so many points** (Q3).
- **Effective rank is limited by the number of samples** (Q4).
- **What matters for a probe is the number of examples for each weight** (Q5).
- **Repeating a measurement on the same data doesn't replace new data** (Q6).

## The runs behind this quiz

Every number in the reveals comes from the next cell. It runs the quiz's settings next to the ones from the lesson and checks that the key above still holds. You don't have to run it. If you do, it needs the cells of Parts 1️⃣ to 5️⃣ and takes about 35 seconds.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    """Which of five intervals a-e the value falls in, for four ascending edges."""
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES = {"Q2": [1.5, 5, 20, 60], "Q3": [1.1, 1.4, 2.0, 4.0], "Q4": [40, 70, 85, 95], "Q5": [0.50, 0.56, 0.66, 0.72], "Q6": [0.15, 0.28, 0.40, 0.60]}

# Q1: both directions of the KL for the forecaster who is almost sure
P_quiz, Q_quiz = t.tensor([0.9, 0.1]), t.tensor([0.99, 0.01])
forward, reverse = kl_divergence(P_quiz, Q_quiz).item(), kl_divergence(Q_quiz, P_quiz).item()
print(f"Q1: forward KL {forward:.3f}, reverse KL {reverse:.3f}")
# Q2: one word alone, all others behind a newline. First cat, then every other one-token word in turn
behind = utils.word_vectors(gpt2, tokenizer, words, front="\n")
alone = utils.word_vectors(gpt2, tokenizer, words)
q2_one = []
for i in np.flatnonzero(utils.count_tokens(tokenizer, words) == 1):
    table = behind.clone()
    table[i] = alone[i]
    q2_one.append(effective_rank(table).item())
q2_runs = {"none": [effective_rank(behind).item()], "one": q2_one}
print(f"Q2: effective rank with cat alone {q2_one[0]:.2f}; over all {len(q2_one)} one-token words {min(q2_one):.2f} to {max(q2_one):.2f}")
# Q3: radius ratio of cluster A to cluster B over three data seeds
q3_runs = {30: [], 100: []}
for seed in range(3):
    X_q, y_q = utils.three_clusters(seed=seed)
    for perp in q3_runs:
        Z_q = TSNE(n_components=2, perplexity=perp, init="pca", random_state=0).fit_transform(X_q)
        q3_runs[perp].append(utils.cluster_stats(Z_q, y_q)[0])
X_q0, y_q0 = utils.three_clusters(seed=0)
sigmas_100 = utils.sigmas_for_perplexity(t.tensor(X_q0), 100.0, conditional_neighbour_probs)
print("Q3: median width in clusters A, B, C at perplexity 100:", [round(sigmas_100[t.tensor(y_q0 == k)].median().item(), 2) for k in range(3)])
# Q4: effective rank of noise over five seeds
q4_runs = {n: [effective_rank(t.tensor(np.random.default_rng(seed).normal(size=(n, 512)))).item() for seed in range(5)] for n in (200, 100)}
# Q5: probe on 60 or 20 numbers, 60 training words, three sets of 40 repeats
q5_runs = {d: [probe_curve([60], d=d, lam=1e-6, first_seed=1000 * s)[0].mean() for s in range(3)] for d in (60, 20)}
# Q6: share of studies whose interval contains the truth, three sets of 400 studies
q6_runs = {40: [], 400: []}
for seed in range(3):
    studies_q, _, truth_q = utils.probe_studies(n_studies=400, n_splits=400, seed=seed)
    for n_splits in q6_runs:
        q6_runs[n_splits].append(coverage(studies_q[:, :n_splits], truth_q, np.random.default_rng(2))[1])

for name, runs, fmt in (("Q3: radius ratio A/B", q3_runs, "{:.2f}"), ("Q4: effective rank", q4_runs, "{:.1f}"), ("Q5: accuracy", q5_runs, "{:.3f}"), ("Q6: share of intervals", q6_runs, "{:.3f}")):
    for setting, values in runs.items():
        print(f"{name}, setting {setting:>3}: " + ", ".join(fmt.format(v) for v in values) + f"   (mean {fmt.format(float(np.mean(values)))})")

fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
panels = [
    (q2_runs, "Q2: words without a newline", "effective rank"),
    (q3_runs, "Q3: t-SNE perplexity", "radius of A / radius of B"),
    (q4_runs, "Q4: samples of 512-d noise", "effective rank"),
    (q5_runs, "Q5: numbers the probe sees", "accuracy on new words"),
    (q6_runs, "Q6: splits in each study", "intervals with the truth"),
]
for ax, (runs, xlabel, ylabel) in zip(axes, panels):
    for k, (setting, values) in enumerate(runs.items()):
        colour = "#64748B" if k == 0 else "#147D7E"
        ax.scatter([k] * len(values), values, color=colour, s=22, zorder=3)
        ax.hlines(np.mean(values), k - 0.25, k + 0.25, color=colour)
    ax.set_xticks(range(len(runs)), [str(s) for s in runs])
    ax.set_xlim(-0.6, len(runs) - 0.4)
    ax.set_ylim(0, None)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
fig.suptitle("Grey: the setting from the lesson. Teal: the quiz's setting. One dot for each seed (Q2: for each word), a bar at the mean", fontsize=10)
fig.tight_layout()
plt.show()

# the written key must still be what these runs produce
assert quiz.questions["Q1"].key == ("forward" if forward > reverse else "reverse"), "Q1 key has drifted"
for question, values in (("Q2", q2_runs["one"]), ("Q3", q3_runs[100]), ("Q4", q4_runs[100]), ("Q5", q5_runs[20]), ("Q6", q6_runs[400])):
    letters = {letter(value, EDGES[question]) for value in values}
    assert letters == {quiz.questions[question].key}, f"{question} key has drifted: the runs land in {sorted(letters)}"
print("The written key matches these runs.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="980">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: forward KL 0.144, reverse KL 0.071
Q2: effective rank with cat alone 1.83; over all 39 one-token words 1.79 to 1.85
Q3: median width in clusters A, B, C at perplexity 100: [2.41, 2.07, 8.72]
Q3: radius ratio A/B, setting  30: 0.99, 0.95, 0.97   (mean 0.97)
Q3: radius ratio A/B, setting 100: 1.68, 1.69, 1.68   (mean 1.68)
Q4: effective rank, setting 200: 163.5, 163.9, 163.7, 163.3, 163.7   (mean 163.6)
Q4: effective rank, setting 100: 89.8, 89.9, 89.8, 89.6, 89.5   (mean 89.7)
Q5: accuracy, setting  60: 0.615, 0.567, 0.607   (mean 0.596)
Q5: accuracy, setting  20: 0.774, 0.763, 0.782   (mean 0.773)
Q6: share of intervals, setting  40: 0.330, 0.333, 0.355   (mean 0.339)
Q6: share of intervals, setting 400: 0.095, 0.092, 0.120   (mean 0.102)
The written key matches these runs.</pre>

</details>

One word in 263 changes the effective rank from about 106 to below 2 (Q2), and ten times the work brings the intervals further away from their promise (Q6). In every panel all dots of the quiz's setting fall into the interval of the key.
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
## UMAP: build the memberships

This exercise is optional; nothing else in the course needs it. UMAP starts from distances to the $k$ nearest neighbours of each point.

- The **nearest neighbour gets a membership of exactly 1**.
- The others fall off as $\exp(-(d - \rho_i) / \sigma_i)$, where $\rho_i$ is the distance to the nearest neighbour. $\sigma_i$ is chosen for each point so that its $k$ memberships add up to $\log_2 k$.
- If $i$ gives $j$ a membership $a$ and $j$ gives $i$ a membership $b$, the pair gets $a + b - ab$: the chance that at least one of two independent events happens.

There's no division by a total over the whole graph, as there is in t-SNE.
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

Assume that all distances are different and that $3 \leq k < n$.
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

A tight cluster and a loose one give their points the same total membership, and the nearest neighbour has 1.00 everywhere because the formula says so. That describes the graph UMAP starts from. To know how wide it *draws* the clusters you'd have to build the layout too, and after Part 3️⃣ you know better than to guess.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this section doesn't show

- The word vectors come from one layer of one small model. That the first position is special is known for many models, but where the giant appears and how large it is differs.
- Our words are lower-case English nouns and adjectives that we picked by hand. The feelings are adjectives and the other kinds are nouns, so part of what the probe finds for that kind may be grammar.
- The clusters in Part 3 and the studies in Part 5 are toys with normal noise.
- GPT-2 Small's bits per byte come from one paragraph of English and one of hexadecimal text. They show the direction of the effect (a model compresses structure and not noise), not a benchmark.
- Part 2's CKA block only shows its trap on independent noise. It doesn't tell you how to choose between CKA and the other ways of comparing representations.
- The probes in Part 4 are linear, and the control is shuffled labels. Hewitt and Liang's control tasks (below) ask a harder question: how much of the probe's accuracy is the probe itself and how much is the representation.
- The permutation test here compares two groups with a difference of means. A test for a probe, a feature or a circuit needs a statistic that fits it, and a null that shuffles the right thing.
- Bonferroni controls the chance of any false discovery and is conservative. Procedures that control the share of false discoveries among your discoveries lose less power.

## Two questions to try

- **Reverse KL for a map.** t-SNE minimises $D_{KL}(P \| Q)$. What would a map optimised for $D_{KL}(Q \| P)$ be careful about, and what would it be relaxed about? Predict first, then swap the two arguments in your `tsne_loss`, run `utils.fit_map` on the three clusters of Part 3 and look at the map.
- **Several metrics, some real.** Plant a real effect in 5 of the 20 metrics of Part 5 and compare three ways to decide: no correction, Bonferroni, and the Benjamini-Hochberg procedure. For each, count the real effects it finds and the false ones it lets in, over many repeats.

## Further reading

- [Six (and a half) intuitions for KL divergence](https://www.lesswrong.com/posts/no5jDTut5Byjqb4j5/six-and-a-half-intuitions-for-kl-divergence) gives more ways to see Part 1️⃣. It's also on the reading list of [0.0].
- Delétang et al. (2024), [*Language Modeling Is Compression*](https://arxiv.org/abs/2309.10668). The idea behind Part 1's hook, taken further: language models used as general-purpose compressors, on text, images and audio.
- Valmeekam et al. (2023), [*LLMZip: Lossless Text Compression using Large Language Models*](https://arxiv.org/abs/2306.04050). Compresses English text with a language model's next-token ranks, and reports 0.709 bits per character (the authors' figure, not rerun here).
- Shao et al. (2024), [*Language Generation with Strictly Proper Scoring Rules*](https://proceedings.mlr.press/v235/shao24c.html). The log loss that Part 1 interprets as a code length is one strictly proper scoring rule among others, and this paper trains language models with the others.
- Sun et al. (2024), [*Massive Activations in Large Language Models*](https://arxiv.org/abs/2402.17762). The giants of Part 2, found and studied in many models.
- Nakkiran et al. (2019), [*Deep Double Descent*](https://arxiv.org/abs/1912.02292). Part 4's dip, for networks of different sizes and for different amounts of data.
- [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/) (Wattenberg, Viégas and Johnson, Distill 2016) has interactive versions of everything in Part 3️⃣, and more traps besides.
- van der Maaten and Hinton (2008), [*Visualizing Data using t-SNE*](https://www.jmlr.org/papers/v9/vandermaaten08a.html). The original paper. Its section on the "crowding problem" explains why the map uses a Student-t kernel.
- McInnes, Healy and Melville (2018), [*UMAP*](https://arxiv.org/abs/1802.03426). Where the fuzzy memberships of Part 3 come from.
- Kornblith et al. (2019), [*Similarity of Neural Network Representations Revisited*](https://arxiv.org/abs/1905.00414). The CKA paper.
- Hewitt and Liang (2019), [*Designing and Interpreting Probes with Control Tasks*](https://arxiv.org/abs/1909.03368). Part 4's shuffled-label control, made stricter: compare a probe on the real task with the same probe on a task with arbitrary labels, and report the difference.
'''
