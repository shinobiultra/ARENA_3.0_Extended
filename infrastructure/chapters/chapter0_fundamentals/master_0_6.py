# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Leakage", "icon": "1-circle-fill", "subtitle": "(20%)"},
    {"title": "Cherry-picking and Selection", "icon": "2-circle-fill", "subtitle": "(20%)"},
    {"title": "Probe Selectivity and Description Length", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "Random-Direction Controls", "icon": "4-circle-fill", "subtitle": "(15%)"},
    {"title": "The Subspace-Patching Illusion", "icon": "5-circle-fill", "subtitle": "(10%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [0.6] How to Know When an Interpretability Result Is Fake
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
Take the word *today* in `"Come back today," she said.` and in `She came back today.` Can a linear probe tell which *today* sits inside a quotation? It might read the surrounding context, or it might just remember which words tend to turn up in dialogue.

How would you tell those explanations apart? We'll give each token type a random yes or no and see how well a second probe can learn that assignment. Then we'll ask a different question. If you remove the direction the first probe reads, does GPT-2 become any worse at predicting a closing quotation mark?

We study GPT-2 Small and about 50,000 tokens of the Pile (`NeelNanda/pile-10k`, pinned), which you loaded in [1.2]. Nothing is trained except small probes. Two labels per token: a surface label ("starts with a capital letter") and a context label ("inside a quotation").

In this section you will:

- compare a random token split with a split that holds out whole documents
- pick one neuron from 3,072 and test it on fresh documents and shuffled labels
- measure a probe's selectivity and the cost of encoding its labels in bits
- compare the effect of removing a probe direction with the effects of removing random directions
- swap two GPT-2 answers, then build a three-unit toy network and patch its activations
- put the four GPT-2 experiments and their controls in one figure.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.2] Intro to Mech Interp.

[1.3.1] Linear Probes is a useful companion but not required: this section supplies the shuffled-label and random-direction controls that lesson doesn't.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Leakage

A probe is judged on data it has not seen, so everything depends on what "not seen" means. You'll split tokens by document instead of at random, fit a logistic probe, sweep it over the layers, and find two ways a probe can look better than it is.

> ##### Learning Objectives
>
> - Understand why a random split of tokens leaks information from neighbours in the same document
> - Implement a document split, a class-balanced logistic probe, and a layer sweep scored on held-out documents
> - Predict which of two labels a probe can read before the model has computed anything
> - Use the embeddings to check what a probe can infer from a token and its position

### 2️⃣ Cherry-picking and Selection

Pick the best of 3,072 neurons and you pick partly noise. You'll find the neuron that best separates two kinds of document, measure it on fresh documents, and compare with the best you'd get from shuffled labels.

> ##### Learning Objectives
>
> - Understand selection as a source of inflated effects
> - Implement max-activating examples, a selection-inflation measure and a permutation null for the maximum
> - Predict how much of a winner's effect survives on fresh prompts
> - Use a fresh split and a permutation null to tell a real neuron from the best of noise

### 3️⃣ Probe Selectivity and Description Length

A probe can score well by memorising words. You'll build the control task of Hewitt and Liang, compare a linear probe with two MLP probes, and measure how well each label compresses with an online code (Voita and Titov).

> ##### Learning Objectives
>
> - Understand selectivity as accuracy on the task minus accuracy on a control task of the same size
> - Implement control-task labels, selectivity, and an online code length
> - Predict whether a bigger probe is more selective
> - Check whether a probe's direction is stable across resamples

### 4️⃣ Random-Direction Controls

A direction that reads a property need not be one the model uses. You'll remove a claimed direction from the residual stream and compare the effect with hundreds of random directions.

> ##### Learning Objectives
>
> - Implement directional ablation and a random-direction null
> - Compute where a claim falls among the null, as a percentile
> - Explain why five draws give a poor estimate of the upper tail
> - Contrast a direction that reads with one that matters

### 5️⃣ The Subspace-Patching Illusion

You'll check your patching code on two GPT-2 prompts. Then you'll build a three-unit network where we know which units the output reads. Will a patch tell the same story?

> ##### Learning Objectives
>
> - Check a patching hook by exchanging two prompts' final states
> - Implement subspace activation patching
> - Understand dormant and disconnected directions
> - Predict what a patch along the sum of two directions does when each direction alone does nothing

### 🎯 Held-out Quiz

Predict four averages and one ranking across three seeds on the same GPT-2 data.

### ☆ Bonus

Try rating definition pairs without reading them, then explore the limits of the GPT-2 results, the patching illusion and multiple comparisons.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

We recommend a GPU. With GPT-2 Small and the Pile sample already downloaded, runs on the same laptop took between 4 minutes 18 seconds and 14 minutes 14 seconds, including kernel startup and the quiz. Allow more time when sharing the machine. Peak memory use on the RTX 5090 Laptop GPU was 10,410 MiB.
Our CPU run timed out after 30 minutes. In Part 4️⃣ alone, each of 200 random directions takes four batches of 30 documents, for 800 GPT-2 forward passes.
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
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from torch import Tensor

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter0_fundamentals"
section = "part6_fake_interpretability_results"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part6_fake_interpretability_results.tests as tests
import part6_fake_interpretability_results.utils as utils

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Leakage
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What a probe is

A **linear probe** is a logistic regression on a model's activations. It learns one direction $w$ and one threshold $b$, and says a token has the property when $w \cdot x + b > 0$.
If a probe reads a property well on tokens it was not fitted on, the property is *linearly readable* at that layer. That is all it says.
A probe with 768 weights has plenty of room to memorise, so the whole game is in what "tokens it was not fitted on" means, and in what the same probe does on a label that means nothing. Go deeper:
[0.7 Foundations Toolkit, Part 4](../part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).

We'll use two labels, one per token:

- **capital:** the token starts with a capital letter (ignoring a leading space). It is a *surface* label: the token's own spelling decides it.
- **inside:** an odd number of straight double-quote tokens precede this token. We count a quote only when it occupies a token by itself after stripping whitespace. This gives us a *context* label. The same word can be inside in one place and outside in another.

Because only about a fifth of tokens are inside a quotation, plain accuracy would reward a probe that always says "outside". We report **balanced accuracy**: the average of the accuracy on the inside tokens and on the outside tokens, so that always saying one thing scores 0.5.

Let's load GPT-2 Small, 400 documents of prose that contain quotation marks, and cache the residual stream at every layer.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

GPT2_REVISION = utils.GPT2_REVISION
texts = utils.load_pile_texts()
model = utils.load_gpt2(device)
is_quote, starts_capital = utils.token_tables(model, device)

# 400 prose documents with at least two quotation marks, and 120 without any. 128 tokens each, starting at the BOS token.
quote_tokens = utils.prose_documents(model, texts, is_quote, n_docs=400, with_quotes=True).to(device)
plain_tokens = utils.prose_documents(model, texts, is_quote, n_docs=120, with_quotes=False).to(device)
n_docs, seq_len = quote_tokens.shape

quote_mark = is_quote[quote_tokens]
inside = (quote_mark.long().cumsum(1) - quote_mark.long()) % 2 == 1  # an odd number of quotation marks came before this token
closing = quote_mark & inside  # a quotation mark that closes a quotation
capital = starts_capital[quote_tokens]
keep = t.ones_like(inside)
keep[:, 0] = False  # leave out the BOS token

doc_ids = t.arange(n_docs, device=device)[:, None].expand_as(quote_tokens)[keep]
tok = quote_tokens[keep]
y_inside, y_capital = inside[keep], capital[keep]

layers = []
with t.no_grad():
    for start in range(0, n_docs, 100):  # 100 documents at a time
        _, cache = model.run_with_cache(
            quote_tokens[start : start + 100], names_filter=lambda name: name.endswith("hook_resid_pre") or name == "blocks.11.hook_resid_post"
        )
        # layer l is the residual stream entering block l (so layer 0 is the embeddings); layer 12 is the final one.
        chunk_keep = keep[start : start + 100]
        layers.append(t.stack([cache[f"blocks.{l}.hook_resid_pre"][chunk_keep] for l in range(12)] + [cache["blocks.11.hook_resid_post"][chunk_keep]]))
        del cache
resid = t.cat(layers, dim=1)  # [layer, token, d_model]
del layers

print(f"{n_docs} documents, {len(tok)} tokens, residual stream of shape {tuple(resid.shape)}")
print(f"inside a quotation: {y_inside.float().mean():.3f} of tokens; starts with a capital: {y_capital.float().mean():.3f}; {int(closing.sum())} closing quotation marks")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">400 documents, 50800 tokens, residual stream of shape (13, 50800, 768)
inside a quotation: 0.216 of tokens; starts with a capital: 0.166; 693 closing quotation marks</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The split

Suppose we train on *Come back* and test on *today* from the same quotation. A clue that identifies the passage could help on *today* even if it's useless on a new document.
If you hold out a random 30% of *tokens*, lots of neighbours can straddle the split this way. To ask how well the probe works on new documents, hold out whole documents.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `document_split`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Implement `document_split(doc_ids, train_frac, seed)`, which takes the document id of every token and returns two boolean masks, `train` and `test`, with one entry per token.
Choose `round(train_frac * n_documents)` whole documents for training (shuffle the document ids with `t.randperm` and a generator seeded with `seed`), and put every other token in the test set. No document may appear on both sides.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def document_split(doc_ids: Int[Tensor, " n"], train_frac: float, seed: int = 0) -> tuple[Bool[Tensor, " n"], Bool[Tensor, " n"]]:
    """Split tokens into train and test masks so that every document is entirely on one side."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    docs = doc_ids.unique()
    generator = t.Generator().manual_seed(seed)
    shuffled = docs[t.randperm(len(docs), generator=generator).to(docs.device)]
    train_docs = shuffled[: round(train_frac * len(docs))]
    train = t.isin(doc_ids, train_docs)
    return train, ~train
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_document_split(document_split)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`doc_ids.unique()` lists the documents. Shuffle that list, take the first `round(train_frac * len(docs))` of them, and mark every token whose document is in that set with `t.isin(doc_ids, train_docs)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now compare the two splits on our data. A split of tokens at random puts most documents on both sides; yours puts none there:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

train, test = document_split(doc_ids, 0.7, seed=0)
generator = t.Generator().manual_seed(0)
token_train = (t.rand(len(doc_ids), generator=generator) < 0.7).to(device)
token_test = ~token_train

def shared_documents(a: Tensor, b: Tensor) -> int:
    return len(set(doc_ids[a].tolist()) & set(doc_ids[b].tolist()))

print(f"split by document: {int(train.sum())} train / {int(test.sum())} test tokens; documents on both sides: {shared_documents(train, test)}")
print(f"split by token:    {int(token_train.sum())} train / {int(token_test.sum())} test tokens; documents on both sides: {shared_documents(token_train, token_test)} of {n_docs}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">split by document: 35560 train / 15240 test tokens; documents on both sides: 0
split by token:    35578 train / 15222 test tokens; documents on both sides: 400 of 400</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Fitting a probe

We'll fit the probe by minimising a penalised, class-balanced logistic loss. With features $z_i$ (standardised, so that the penalty treats every direction alike), labels $y_i \in \{0, 1\}$ and weights $c_i$ that make the two classes count equally, we minimise

$$\frac{1}{n}\sum_i c_i \,\ell\big(y_i,\; w \cdot z_i + b\big) \;+\; \lambda \lVert w \rVert^2,$$

where $\ell$ is the logistic loss (`F.binary_cross_entropy_with_logits`) and $c_i = \tfrac{1}{2 p}$ for a positive token and $\tfrac{1}{2(1-p)}$ for a negative one, with $p$ the share of positives. The intercept $b$ is not penalised.
Later we'll use predicted probabilities to encode the labels. Set `balanced=False` to give every token weight 1 for that task. You can minimise the loss with `t.optim.LBFGS`, which is fast for a smooth problem this size.
The function should return weights for the *raw* features, so that `X @ w + b` are the logits.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `fit_logistic_probe`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement `fit_logistic_probe(X, y, lam)`. Standardise `X` with its mean and `X.std(0)` (add `1e-6` to the standard deviation), minimise the loss above in the standardised features, and then convert $(w, b)$ back to the raw features:
$w_\text{raw} = w / \sigma$ and $b_\text{raw} = b - \sum_j \mu_j w_{\text{raw},j}$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def fit_logistic_probe(X: Float[Tensor, "n d"], y: Tensor, lam: float = 1e-2, balanced: bool = True, steps: int = 500) -> tuple[Float[Tensor, " d"], Float[Tensor, ""]]:
    """Class-balanced, L2-penalised logistic regression. Returns (w, b) for the raw features: logits = X @ w + b."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    yf = y.to(X.dtype)
    positive_rate = yf.mean()
    weights = t.where(y.bool(), 0.5 / positive_rate, 0.5 / (1 - positive_rate)) if balanced else t.ones_like(yf)
    w = t.zeros(X.shape[1], dtype=X.dtype, device=X.device, requires_grad=True)
    b = t.zeros((), dtype=X.dtype, device=X.device, requires_grad=True)
    optimizer = t.optim.LBFGS([w, b], lr=1.0, max_iter=steps, line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)

    def closure():
        optimizer.zero_grad()
        loss = (weights * F.binary_cross_entropy_with_logits(Z @ w + b, yf, reduction="none")).mean() + lam * w.pow(2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    w_raw = w.detach() / sd
    return w_raw, b.detach() - (mu * w_raw).sum()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_fit_logistic_probe(fit_logistic_probe)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1</summary>

`t.optim.LBFGS` takes a `closure` that zeroes the gradients, computes the loss, calls `loss.backward()` and returns the loss. Call `optimizer.step(closure)` once: with `max_iter` large and `line_search_fn="strong_wolfe"` it runs the whole optimisation.
</details>

<details>
<summary>Hint 2</summary>

How much total weight should each class get? Convert boolean labels to floating point before taking their mean. You'll need one loss per token until you've applied its weight.
</details>

<details>
<summary>Help - my probe's logits are wrong but its predictions look sensible.</summary>

You may have left the weights in standardised units. A logit is $\sum_j w_j (x_j - \mu_j)/\sigma_j + b$, so the raw weight is $w_j/\sigma_j$ and the raw intercept absorbs $-\sum_j \mu_j w_j / \sigma_j$.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def balanced_accuracy(logits: Tensor, y: Tensor) -> float:
    """The mean of the accuracy on the positive tokens and the accuracy on the negative tokens."""
    predicted = logits > 0
    return 0.5 * (predicted[y.bool()].float().mean() + (~predicted[~y.bool()]).float().mean()).item()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `layer_sweep_accuracy`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `layer_sweep_accuracy(resid, y, train, test, lam)`. For each layer in `resid` (shape `[layers, n, d]`), fit a probe on the training tokens only and return its balanced accuracy on the test tokens, as a list with one number per layer.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def layer_sweep_accuracy(resid: Float[Tensor, "layer n d"], y: Tensor, train: Tensor, test: Tensor, lam: float = 1e-2) -> list[float]:
    """Held-out balanced accuracy of a logistic probe at every layer."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    accuracies = []
    for layer in resid:
        w, b = fit_logistic_probe(layer[train], y[train], lam)
        accuracies.append(balanced_accuracy(layer[test] @ w + b, y[test]))
    return accuracies
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_layer_sweep_accuracy(layer_sweep_accuracy)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Loop over `resid`. Index the layer's tokens with the `train` mask to fit, and with the `test` mask to score. Don't let a single test token into the fit.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which label can a probe read at layer 0?

Layer 0 is the embeddings: the token's vector plus its position, before any block has run. Nothing has been computed yet.

**Make a prediction first:** train a separate layer-0 probe for each label on the training documents. On held-out documents, how close to chance will each one be for "starts with a capital letter" and "inside a quotation"?

Then run the sweeps. We fit each label on the document split, and the context label also on the random token split.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

acc_inside_doc = layer_sweep_accuracy(resid, y_inside, train, test)
acc_inside_token = layer_sweep_accuracy(resid, y_inside, token_train, token_test)
acc_capital_doc = layer_sweep_accuracy(resid, y_capital, train, test)

print("layer:                                   " + " ".join(f"{l:5d}" for l in range(13)))
for name, values in [("inside, split by document", acc_inside_doc), ("inside, split by token (leaky)", acc_inside_token), ("capital, split by document", acc_capital_doc)]:
    print(f"{name:40s} " + " ".join(f"{v:5.3f}" for v in values))

utils.plot_probe_sweep(
    {"inside a quotation, held-out documents": acc_inside_doc, "inside a quotation, random token split (leaky)": acc_inside_token, "starts with a capital, held-out documents": acc_capital_doc},
    "A linear probe at every layer of GPT-2 Small",
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/probe_sweep.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">layer:                                       0     1     2     3     4     5     6     7     8     9    10    11    12
inside, split by document                0.578 0.662 0.702 0.719 0.730 0.729 0.734 0.731 0.726 0.721 0.712 0.703 0.692
inside, split by token (leaky)           0.599 0.686 0.731 0.746 0.754 0.761 0.761 0.764 0.759 0.761 0.769 0.772 0.779
capital, split by document               0.999 1.000 0.999 0.999 0.999 0.998 0.997 0.995 0.992 0.990 0.983 0.970 0.943</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Which part of the score can you already get before the first transformer block?

<details>
<summary>Answer</summary>

The **capital** line is the lesson of this part. At layer 0, before any block has run, the probe reads "starts with a capital letter" at 0.999. The score stays above 0.99 through layer 8 and rounds to 0.990 at layer 9.
The token's spelling decides the label, so this is the token, not a computation. It falls to 0.943 at layer 12, where the residual stream is being turned into a prediction of the *next* token.
So a high score later in the network, by itself, tells us little about what the blocks added.

The **inside** probe starts at 0.578 on held-out documents. So even token identity and position carry some signal. It climbs to 0.734 at layer 6 and then drifts down to 0.692 at layer 12.
So the label is linearly readable from the middle layers, at 73% balanced accuracy where chance is 50%. It is real but far from perfect.

The orange line is the leak. The probe trained and tested on a random split of *tokens* scores higher at every layer (0.761 against 0.734 at layer 6). The gap widens overall from 0.021 at layer 0 to 0.087 at layer 12, though it narrows at some steps.
Both lines come from the same model and probe design. Under the token split every test document also contributes training tokens, so that score answers a different question about new tokens in familiar documents.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- For a claim about new documents, split by document. The token split here shares all 400 documents between training and test.
- A probe is a detector for *anything* linearly readable, including the token itself. A surface label is read at layer 0, so a high score there says nothing about computation.
- The check you just ran: *does the number survive a split by document, and is it already there at layer 0?*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Cherry-picking and Selection
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The best of 3,072

Suppose you want to know whether GPT-2 has a neuron that responds to quotation marks. Layer 6's MLP has 3,072 neurons.
You take two kinds of document, ones with quotation marks and ones without, and for each neuron you compute how far apart the two kinds are in the neuron's mean activation over the document.
We measure that gap with **Cohen's d**: the difference of the two means divided by their pooled standard deviation, so that a gap of $d = 1$ means "one standard deviation apart". Then you report the neuron with the biggest gap.

That report has a problem even when the neuron is real: you picked the biggest of 3,072 noisy numbers, so it is biggest partly because the noise happened to point your way. The honest check is cheap.
Pick the neuron on one set of documents and measure it on another set it has never seen, and ask what the *best of 3,072 neurons* looks like when the labels mean nothing, by shuffling them.

A **permutation null** is that second check. Shuffle which documents count as "with quotation marks", recompute every neuron's $d$, and keep the largest $|d|$.
Do it hundreds of times and you get the distribution of the best neuron *under no effect*; its 95th percentile is the bar a real winner has to clear.
Toy numbers: with 100 documents and one neuron of pure noise, $|d|$ averages about 0.16; the best of 3,000 noise neurons averages about 0.75. Go deeper: [0.7 Foundations Toolkit, Part 5](../part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).

We average each neuron's activation over the 127 tokens after the start token. Each set contains 50 documents with at least two quote tokens in this window and 50 with no straight double quote in the first 600 characters. The two filters use different windows, so treat this as a comparison of document groups.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

@t.no_grad()
def doc_mean_neurons(tokens: Tensor, layer: int = 6) -> Float[Tensor, "doc neuron"]:
    """The mean activation of every MLP neuron in `layer` over each document's tokens (leaving out the BOS token)."""
    out = []
    for start in range(0, len(tokens), 50):
        _, cache = model.run_with_cache(tokens[start : start + 50], names_filter=f"blocks.{layer}.mlp.hook_post", stop_at_layer=layer + 1)
        out.append(cache[f"blocks.{layer}.mlp.hook_post"][:, 1:].mean(1))
    return t.cat(out)

neuron_means_quote = doc_mean_neurons(quote_tokens)
neuron_means_plain = doc_mean_neurons(plain_tokens)

def prompt_sets(seed: int, n_each: int = 50):
    """Draw a selection set and a fresh set (each n_each documents with and n_each without quotation marks) and their labels."""
    generator = t.Generator().manual_seed(seed)
    q = t.randperm(len(neuron_means_quote), generator=generator)[: 2 * n_each].to(device)
    p = t.randperm(len(neuron_means_plain), generator=generator)[: 2 * n_each].to(device)
    labels = t.arange(2 * n_each, device=device) < n_each
    make = lambda i: t.cat([neuron_means_quote[q[i * n_each : (i + 1) * n_each]], neuron_means_plain[p[i * n_each : (i + 1) * n_each]]])
    return make(0), make(1), labels  # selection, fresh (rows 0..n_each-1 have quotation marks), labels

def cohens_d(scores: Float[Tensor, "n m"], labels: Bool[Tensor, " n"]) -> Float[Tensor, " m"]:
    """Cohen's d of every column: (mean over label 1 - mean over label 0) / pooled standard deviation."""
    a, b = scores[labels], scores[~labels]
    pooled = (((len(a) - 1) * a.var(0) + (len(b) - 1) * b.var(0)) / (len(a) + len(b) - 2)).sqrt() + 1e-8
    return (a.mean(0) - b.mean(0)) / pooled

select_set, fresh_set, set_labels = prompt_sets(seed=0)
print(f"selection set {tuple(select_set.shape)}, fresh set {tuple(fresh_set.shape)}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `top_activating_examples`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

The most common way to "explain" a neuron or direction is to look at its top-activating examples. Implement `top_activating_examples(acts, k)`, where `acts` has shape `[docs, positions]`.
Return two tensors, the document indices and the position indices of the `k` largest activations (largest, not largest in size: a big negative number is not a top activation), ordered from largest to smallest.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def top_activating_examples(acts: Float[Tensor, "doc pos"], k: int) -> tuple[Int[Tensor, " k"], Int[Tensor, " k"]]:
    """Return (doc, position) of the k largest activations, largest first."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    top = acts.flatten().topk(k)
    return top.indices // acts.shape[1], top.indices % acts.shape[1]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_top_activating_examples(top_activating_examples)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Flatten `acts`, take `.topk(k)`, and turn each flat index back into a (document, position) pair with `// acts.shape[1]` and `% acts.shape[1]`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here are the top-activating examples of a direction we chose *at random*: a unit vector drawn from a Gaussian in the layer-6 residual stream. If it were a feature, its top examples should share something. Read them, and decide whether you would call this a feature:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

generator = t.Generator().manual_seed(0)
random_direction = t.randn(768, generator=generator).to(device)
random_direction /= random_direction.norm()
random_acts = (resid[6] @ random_direction)
flat_to_doc = t.arange(n_docs, device=device)[:, None].expand_as(quote_tokens)[keep]
flat_to_pos = t.arange(seq_len, device=device)[None, :].expand_as(quote_tokens)[keep]
top = random_acts.topk(12).indices
print("top 12 tokens of a random direction at layer 6 (the token is in [brackets]):")
utils.show_top_contexts(model, quote_tokens, flat_to_doc[top], flat_to_pos[top])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">top 12 tokens of a random direction at layer 6 (the token is in [brackets]):
  doc 142: ... and media literacy, and we got a[ lot] of
  doc 192: ... in the Indian Film Industry and a whole[ lot] of
  doc 395: ...crazy" play. A couple times per[ day] she
  doc 111: ...   https://www.apache.[org]/
  doc 220: ...   http://www.apache.[org]/
  doc 256: ...   http://www.apache.[org]/
  doc 108: ...   http://www.apache.[org]/
  doc  84: ... time flat. Jeep truck steps give you[ that] little
  doc 264: ... role BC Ferries plays in communities —[ that] it
  doc 140: ...o uso das capacidades[ de] streaming
  doc 155: ... she had been shot eight times and her[ body] was
  doc 164: ... allows us to discover "organic truths",[ that] would</pre>

</details>

How many examples of the same URL would you count as independent evidence for a feature?

<details>
<summary>Answer</summary>

Four of the twelve show `apache.[org]` in nearly identical URLs. You can also spot " that" three times and " lot" twice. Even this random direction gives us a pattern we could name.
To test a hypothesis about URLs, try new domains and compare against random directions on those same examples.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `selection_inflation`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `selection_inflation(effects_select, effects_fresh)`. Each argument has one effect per candidate neuron, measured on the selection set and on the fresh set.
Pick the winner as the candidate with the largest **size** $|\text{effect}|$ on the selection set.
Return `(winner, selected, fresh)`: the winner's index, its size on the selection set, and its effect on the fresh set *in the direction it was picked in* (a winner picked at $-0.9$ that is $-0.3$ on fresh data has fresh effect $0.3$; one that comes out $+0.3$ has $-0.3$).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def selection_inflation(effects_select: Float[Tensor, " m"], effects_fresh: Float[Tensor, " m"]) -> tuple[int, float, float]:
    """Pick the biggest effect on the selection set; return (winner, its size there, its effect on fresh data in the same direction)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    winner = effects_select.abs().argmax()
    direction = effects_select[winner].sign()
    return int(winner), float(effects_select[winner].abs()), float(effects_fresh[winner] * direction)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_selection_inflation(selection_inflation)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The winner comes from `effects_select` alone. Using the fresh data to choose it would be selecting on the test set, which is exactly the leak this part is about.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `permutation_null`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement `permutation_null(scores, labels, n_perm, generator)`. `scores` has one row per prompt and one column per candidate neuron, and `labels` says which prompts have the property.
For each of `n_perm` permutations, shuffle the labels with a fresh `t.randperm(n, generator=generator)`, compute `cohens_d(scores, shuffled_labels)` (we've given you `cohens_d`), and keep the largest $|d|$ over all candidates.
Return the `n_perm` maxima as a tensor.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def permutation_null(scores: Float[Tensor, "n m"], labels: Bool[Tensor, " n"], n_perm: int, generator: t.Generator) -> Float[Tensor, " n_perm"]:
    """The distribution of the largest |Cohen's d| over all candidates when the labels are shuffled."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    maxima = []
    for _ in range(n_perm):
        perm = t.randperm(len(labels), generator=generator).to(labels.device)
        maxima.append(cohens_d(scores, labels[perm]).abs().max())
    return t.stack(maxima)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_permutation_null(permutation_null, cohens_d)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Shuffle the *labels*, not the scores: the scores stay attached to their prompts. Take the max over candidates inside each permutation. A mean over candidates would be the null for one typical neuron, not for the winner of 3,072.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Pick, then check

**Make a prediction first:** we pick the neuron with the biggest $|d|$ on the 100 selection prompts and measure it on the 100 fresh ones. How much of the winner's effect survives: all of it, half, or almost none? And what if we first shuffle the labels?

We run both. With shuffled labels there is no effect to find, so whatever the winner scores on the selection set is selection alone. Five shuffles each (and a fresh shuffle for the fresh set), and a null of 200 permutations:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

d_select = cohens_d(select_set, set_labels)
d_fresh = cohens_d(fresh_set, set_labels)
winner, selected, fresh = selection_inflation(d_select, d_fresh)
print(f"real labels: winner = neuron {winner}, |d| on the selection set {selected:.3f}, on fresh prompts {fresh:.3f} (survives: {fresh / selected:.0%})")

shuffled_runs = []
for seed in range(5):
    generator = t.Generator().manual_seed(100 + seed)
    labels_a = set_labels[t.randperm(len(set_labels), generator=generator).to(device)]
    labels_b = set_labels[t.randperm(len(set_labels), generator=generator).to(device)]
    w, s, f = selection_inflation(cohens_d(select_set, labels_a), cohens_d(fresh_set, labels_b))
    shuffled_runs.append((s, f))
    print(f"shuffled labels, run {seed}: |d| on the selection set {s:.3f}, on fresh prompts {f:+.3f}")
shuffled_selected, shuffled_fresh = np.mean(shuffled_runs, axis=0)

null = permutation_null(select_set, set_labels, 200, t.Generator().manual_seed(0)).cpu().numpy()
print(f"permutation null over 3,072 neurons: mean max |d| {null.mean():.3f}, 95th percentile {np.percentile(null, 95):.3f}")
print(f"the real winner's |d| of {selected:.3f} is above the null's 95th percentile: {selected > np.percentile(null, 95)}")

utils.plot_selection(
    {"real labels": (selected, fresh), "shuffled labels\n(mean of 5)": (shuffled_selected, shuffled_fresh)}, null,
    "The winning neuron, where it was picked and on fresh prompts",
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/selection.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">real labels: winner = neuron 1189, |d| on the selection set 1.060, on fresh prompts 1.172 (survives: 111%)
shuffled labels, run 0: |d| on the selection set 0.651, on fresh prompts +0.065
shuffled labels, run 1: |d| on the selection set 0.801, on fresh prompts +0.067
shuffled labels, run 2: |d| on the selection set 0.924, on fresh prompts -0.071
shuffled labels, run 3: |d| on the selection set 0.897, on fresh prompts +0.258
shuffled labels, run 4: |d| on the selection set 0.823, on fresh prompts -0.029
permutation null over 3,072 neurons: mean max |d| 0.725, 95th percentile 0.874
the real winner's |d| of 1.060 is above the null's 95th percentile: True</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Which comparison tells us whether neuron 1189's score depends on the documents we chose it on?

<details>
<summary>Answer</summary>

**Real labels.** Neuron 1189 scores $|d| = 1.060$ on the 100 selection prompts and 1.172 in the same direction on fresh prompts. The ratio is 111%. Two noisy estimates can differ in either direction.
Across the 200 shuffles, the largest $|d|$ among 3,072 neurons averages 0.725 and its 95th percentile is 0.874. The gap between these two document groups survives both checks. What property of the documents drives it?

**Shuffled labels.** There is no effect to find, and the winners still look like findings: on the prompts they were picked from they score $|d|$ between 0.65 and 0.92, as big as the null says the best of 3,072 neurons should be.
On fresh prompts they scatter around zero (between $-0.07$ and $+0.26$). A negative value means the gap reversed direction. Across five shuffles the average drops from 0.82 to 0.06.

So an effect of $d \approx 0.8$ from the best of 3,072 neurons is what you'd get from nothing. The real winner is believable because it is above the null's 95th percentile and because it held up on fresh data, not because it was the biggest.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Which tokens drive neuron 1189 most strongly? Look inside the brackets in these ten examples from the first 100 quotation documents. This sample can overlap both sets above.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

neuron_acts = t.cat([
    model.run_with_cache(quote_tokens[i : i + 50], names_filter="blocks.6.mlp.hook_post", stop_at_layer=7)[1]["blocks.6.mlp.hook_post"][..., winner]
    for i in range(0, 100, 50)
])
neuron_acts[:, 0] = -1e9  # the BOS token
docs_, pos_ = top_activating_examples(neuron_acts, 10)
print(f"top 10 tokens of layer-6 neuron {winner}:")
utils.show_top_contexts(model, quote_tokens, docs_, pos_)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">top 10 tokens of layer-6 neuron 1189:
  doc  87: ...86 Failed to create target binding for binding[ _]update
  doc  28: ... "partnering with Assad on a[ ']Chem
  doc  82: ... throws an error "Expression[ does] not
  doc  55: ...? 🤔    "[It] happens
  doc  39: ... in creating this politician’s paradise[.]�
  doc  39: ... of most importance politically is Mass Psychology.[ ...] The
  doc  59: ...  Bind an event handler to the[ "]m
  doc  76: ... Rex Tillerson in my local Safeway shopping[ like]
  doc  44: ... or federal law from operating within the city[ limits],"
  doc  62: ...he's had something in his system for[ ']probably</pre>

</details>

Three of the ten highlighted tokens are quotation marks or apostrophes (two apostrophes and one double quote). The other seven are an underscore, "does", "It", a full stop, "...", "like" and "limits". In document 44 the quotation mark falls *outside* the brackets.
So we have not shown that it reads quotation state: it fires on several kinds of token, and "the best neuron" is a statement about the contrast we chose.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- The best of many candidates is biased upwards by the very act of picking it. Measure it on data it was not picked from.
- Max-activating examples of *any* direction can look like a story, so they are a way to find hypotheses, not evidence.
- The permutation null for the maximum tells you what "the best of 3,072" looks like from nothing. Its 95th percentile is the bar a real winner must clear.
- The check you just ran: *how many things did I look at, and does the winner survive a fresh set and beat the best of shuffled?*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Probe Selectivity and Description Length
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A probe that reads the word

Part 1 showed that a surface label is readable at layer 0 because the token *is* the answer. The same worry hangs over every probe: it may be reading which word it is looking at, which is available at every layer.
Hewitt and Liang (2019) proposed a **control task**. Give each distinct token type a random label once, then reuse it for every occurrence. We'll set the probability of drawing "yes" to the fraction of tokens inside quotations. A common word gets many votes, so the realised fraction of "yes" tokens can differ.

A probe's **selectivity** here is its balanced accuracy on the real task minus its balanced accuracy on the control. If a probe can remember a made-up label across documents, what else could explain a high score on real labels?

Minimum description length (MDL) probing (Voita and Titov, 2020) asks how many bits you'd need to send the labels to a friend who already has the activations. With an **online code**, send the first block at one bit per label, fit a probe on what you've sent, then use its probabilities to code the next block. Repeat to the end.

Divide the cost of the uniform code (one bit per label) by this total to get the **compression**. Independent fair coin flips cost at least one bit each on average when the features and earlier flips give no clues. A biased coin is different. Even a friend who knows only the bias can save bits.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `control_task_labels`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `control_task_labels(token_ids, base_rate, seed, vocab_size)`. Draw one random yes/no label per word type: `t.rand(vocab_size, generator=...) < base_rate`, with a generator seeded by `seed`. Return the label of each token, so that every occurrence of the same word has the same label.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def control_task_labels(token_ids: Int[Tensor, " n"], base_rate: float, seed: int, vocab_size: int) -> Bool[Tensor, " n"]:
    """A random label for every word type, with the given share of True, looked up for each token."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    generator = t.Generator().manual_seed(seed)
    per_type = t.rand(vocab_size, generator=generator) < base_rate
    return per_type.to(token_ids.device)[token_ids]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_control_task_labels(control_task_labels)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The random draw has one entry per *word type*, not per token. Index it with `token_ids` to get each token's label.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `selectivity`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Implement `selectivity(probe_fn, X, y, y_control, train, test)`. `probe_fn(X_train, y_train, X_test, y_test)` fits a probe on the training tokens and returns its held-out accuracy.
Call it once on the real labels and once on the control labels, with the same split, and return `(task_accuracy, control_accuracy, task_accuracy - control_accuracy)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def selectivity(probe_fn, X: Tensor, y: Tensor, y_control: Tensor, train: Tensor, test: Tensor) -> tuple[float, float, float]:
    """Held-out accuracy on the task, on the control task, and the difference between them."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    task = probe_fn(X[train], y[train], X[test], y[test])
    control = probe_fn(X[train], y_control[train], X[test], y_control[test])
    return task, control, task - control
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_selectivity(selectivity)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Both calls use the same features and the same train/test masks. Only the labels differ.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We'll compare three probes on the same layer-6 features and document split. You built the linear probe. The other two are MLPs with a single hidden layer of 64 or 1,024 units (`utils.fit_mlp_probe`).

**Make a prediction first:** will the MLP probes beat the linear probe on the control task? And on the real task?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def linear_probe(X_train, y_train, X_test, y_test) -> float:
    w, b = fit_logistic_probe(X_train, y_train)
    return balanced_accuracy(X_test @ w + b, y_test)

def mlp_probe(hidden: int, seed: int = 0):
    def probe(X_train, y_train, X_test, y_test) -> float:
        return balanced_accuracy(utils.fit_mlp_probe(X_train, y_train, hidden, seed=seed)(X_test), y_test)
    return probe

base_rate = y_inside.float().mean().item()
ctrl_inside = control_task_labels(tok, base_rate, seed=0, vocab_size=model.cfg.d_vocab)
print(f"control task: {ctrl_inside.float().mean():.3f} of tokens labelled 1 (the real label: {base_rate:.3f}); {len(tok.unique())} word types in the data")

probes = {"linear": linear_probe, "MLP, 64 units": mlp_probe(64), "MLP, 1,024 units": mlp_probe(1024)}
selectivity_rows = {}
print(f"{'layer 6 probe':18s} {'real label':>10s} {'control':>8s} {'selectivity':>12s}")
for name, probe_fn in probes.items():
    task_acc, control_acc, sel = selectivity(probe_fn, resid[6], y_inside, ctrl_inside, train, test)
    selectivity_rows[name] = (task_acc, control_acc)
    print(f"{name:18s} {task_acc:10.3f} {control_acc:8.3f} {sel:+12.3f}")
utils.plot_selectivity(selectivity_rows, "Accuracy on the real label and on a made-up label for each word (layer 6)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/selectivity.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">control task: 0.240 of tokens labelled 1 (the real label: 0.216); 10615 word types in the data
layer 6 probe      real label  control  selectivity
linear                  0.734    0.750       -0.016
MLP, 64 units           0.685    0.853       -0.168
MLP, 1,024 units        0.698    0.860       -0.162</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Which task benefits from a wider probe, and what does that tell you about the other task?

<details>
<summary>Answer</summary>

On the **control task** the MLPs score 0.853 and 0.860 against the linear probe's 0.750. A probe can learn quite a lot about which random label each word got. This draw labels 24.0% of tokens positive, compared with 21.6% for the real task.

On the **real label**, the MLPs score 0.685 and 0.698 against 0.734. Selectivity comes to $-0.016$ for the linear probe, $-0.168$ and $-0.162$ for the MLPs. The control demonstrates a capacity for word memory. It can't tell us how much the real fits used it or why the MLPs did worse.

To test reliance on word identity more directly, try comparing occurrences of *the same token* inside and outside quotations on held-out documents.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `online_code_length`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Implement `online_code_length(fit_proba, X, y, fractions)`. `fit_proba(X_train, y_train, X_eval)` fits a probe on the training tokens and returns the probability that each evaluation token has label 1.
`fractions` is an increasing sequence ending in 1.0; block $k$ ends at `max(1, round(fractions[k] * n))`.

- The first block is sent with a uniform code: 1 bit per label.
- Every later block is coded with the probability from a probe fitted on **all earlier blocks and nothing else**. A label $y$ with predicted probability $p$ of being 1 costs $-\log_2 p$ bits if $y = 1$ and $-\log_2(1-p)$ if $y = 0$ (clamp $p$ to $[10^{-6}, 1-10^{-6}]$).

Return `(total_bits, compression)`, where compression is $n$ divided by the total bits.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def online_code_length(fit_proba, X: Tensor, y: Tensor, fractions: tuple[float, ...]) -> tuple[float, float]:
    """The online code length of the labels in bits, and its compression against one bit per label."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n = len(X)
    ends = [max(1, round(f * n)) for f in fractions]
    bits = float(ends[0])  # the first block: 1 bit per label
    for start, end in zip(ends[:-1], ends[1:]):
        p = fit_proba(X[:start], y[:start], X[start:end]).clamp(1e-6, 1 - 1e-6)
        labels = y[start:end].to(p.dtype)
        bits += -(labels * p.log2() + (1 - labels) * (1 - p).log2()).sum().item()
    return bits, n / bits
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_online_code_length(online_code_length)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1</summary>

Loop over consecutive pairs of block ends `(start, end)`. Fit on `X[:start], y[:start]` and evaluate on `X[start:end]`. Never let the probe see the block it is coding.
</details>

<details>
<summary>Hint 2</summary>

The cost of the labels $y$ with predicted probabilities $p$ is `-(y * p.log2() + (1 - y) * (1 - p).log2()).sum()`. Use `log2` for bits.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We'll use an unweighted logistic loss so the class weights don't shift the target probabilities. We'll code the real label at layers 6 and 0 and the control at layer 6. This time we work in token order. A block can start partway through a document the probe has already seen, unlike the held-out document test.

**Make a prediction first:** does the real label at layer 6 compress better than the control task, and better than the same label at layer 0?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def logistic_proba(X_train, y_train, X_eval):
    w, b = fit_logistic_probe(X_train, y_train, balanced=False, steps=100)
    return t.sigmoid(X_eval @ w + b)

FRACTIONS = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.0625, 0.125, 0.25, 0.5, 1.0)
mdl = {}
for name, layer, labels in [("inside, layer 6", 6, y_inside), ("inside, layer 0", 0, y_inside), ("control task, layer 6", 6, ctrl_inside)]:
    bits, compression = online_code_length(logistic_proba, resid[layer], labels, FRACTIONS)
    mdl[name] = compression
    print(f"{name:22s} {bits / len(labels):.3f} bits per token, compression {compression:5.2f}x")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">inside, layer 6        0.687 bits per token, compression  1.46x
inside, layer 0        0.791 bits per token, compression  1.26x
control task, layer 6  0.567 bits per token, compression  1.76x</pre>

</details>

Could you beat a bit per token without seeing any activations?

<details>
<summary>Answer</summary>

Yes. Suppose you already knew the positive rate $p=0.216$. Always predicting that probability would cost about $-p\log_2 p-(1-p)\log_2(1-p)=0.753$ bits per token. This uses the full sample's rate as a yardstick. An online sender would need to share or estimate it.

The layer-0 code costs 0.791 bits per token, above that yardstick. Layer 6 costs 0.687, below it. The comparison with a uniform code alone credits the probe for savings you could get from class imbalance.

The control costs even less at layer 6 (0.567 bits). Remembering a label that repeats for every occurrence of a word can pay off in this code too. That still leaves open how the probe predicts actual quotations.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is the probe's direction stable?

When people call a probe's direction "the" feature, would another training sample give the same direction? We'll refit the layer-6 probe on five 70% subsets of the same documents and compare the directions by cosine similarity. Keep track of which documents those fits share.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

directions = []
for seed in range(5):
    train_s, _ = document_split(doc_ids, 0.7, seed)
    w, _ = fit_logistic_probe(resid[6][train_s], y_inside[train_s])
    directions.append(w / w.norm())
directions = t.stack(directions)
cosines = directions @ directions.T
pairs = cosines[t.triu(t.ones(5, 5, dtype=t.bool, device=device), diagonal=1)]
random_dirs = t.randn(2000, 768, generator=t.Generator().manual_seed(0)).to(device)
random_dirs /= random_dirs.norm(dim=-1, keepdim=True)
random_pairs = (random_dirs[:1000] * random_dirs[1000:]).sum(-1).abs()
print(f"cosine between the layer-6 probe direction from two different document splits: mean {pairs.mean():.2f}, range {pairs.min():.2f} to {pairs.max():.2f}")
print(f"cosine between two random directions: mean |cos| {random_pairs.mean():.3f}, largest of 1000 pairs {random_pairs.max():.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">cosine between the layer-6 probe direction from two different document splits: mean 0.88, range 0.86 to 0.90
cosine between two random directions: mean |cos| 0.028, largest of 1000 pairs 0.141</pre>

</details>

How much new evidence does each refit give you?

<details>
<summary>Answer</summary>

The ten pairwise cosines average 0.88 (range 0.86 to 0.90). Independent random directions have mean absolute cosine 0.028. But each pair of training sets shares 193 to 206 of its 280 documents. The direction is stable under these overlapping resamples. Replication on independent documents is a stronger test.

Try shuffling labels once before the five refits to keep the same overlap. How much agreement would you get then? And does a stable direction matter to GPT-2? That's the question for Part 4️⃣.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- The MLPs beat the linear probe on the word control and trail it on the quotation label. The control shows how well each probe *can* memorise words.
- The layer-6 quotation code improves on a predictor that already knows the class balance. The layer-0 code doesn't.
- Cosine similarity measures stability under the resampling scheme you chose. Check how much training data the fits share.
- The check you just ran: *does the probe beat a made-up label for each word, and does the label compress better than that label?*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Random-Direction Controls
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does GPT-2 use the direction we read?

We have a direction, the layer-6 probe's weight vector, that reads "inside a quotation". Does the model *use* it? The standard test is an **ablation**: remove the component of the residual stream along the direction at every position and see what changes.
We measure the change on the task the direction should matter for. When a quotation is open, the model should predict the closing quotation mark, and removing the "inside a quotation" direction should make that prediction worse.
Our **effect** is the drop in the mean log-probability the model gives to the true closing quotation mark, over the closing marks in our *test* documents, from the layer-6 residual stream on.

An effect of 0.05 nats means nothing alone. It becomes a result only next to the effect of directions that have no reason to matter. Draw random unit directions, ablate each one, and see where the claimed direction falls among them.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ablate_direction`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Implement `ablate_direction(resid, v)`: remove from every vector in `resid` (shape `[..., d]`) its component along `v`. `v` need not have unit length, and the result must not depend on its length.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ablate_direction(resid: Float[Tensor, "... d"], v: Float[Tensor, " d"]) -> Float[Tensor, "... d"]:
    """Project out the direction v (of any length) from every vector in resid."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    v = v / v.norm()
    return resid - (resid @ v)[..., None] * v
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ablate_direction(ablate_direction)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Normalise `v` first. The component along it is `(resid @ v)[..., None] * v`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `random_direction_null`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `random_direction_null(effect_fn, d, n, generator)`. Draw `n` random directions with `t.randn(n, d, generator=generator)`, scale each to unit length and call `effect_fn(direction)` on each. The function can return either a scalar tensor or a Python float. Return the `n` effects as one tensor.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def random_direction_null(effect_fn, d: int, n: int, generator: t.Generator) -> Float[Tensor, " n"]:
    """The effect of n random unit directions in d dimensions."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    directions = t.randn(n, d, generator=generator)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    return t.stack([t.as_tensor(effect_fn(v)) for v in directions])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_random_direction_null(random_direction_null)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Normalise each row of the random matrix, so that every random direction is as long as the claimed one will be.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `percentile_of_claim`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Implement `percentile_of_claim(claim, null)`: the fraction of the null effects that the claim beats, counting a tie as half. A claim above all of the null is at 1.0; one below all of it is at 0.0.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def percentile_of_claim(claim: float, null: Tensor) -> float:
    """The share of the null that the claim beats (ties count half)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    null = t.as_tensor(null)
    return ((null < claim).float().sum() + 0.5 * (null == claim).float().sum()).item() / len(null)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_percentile_of_claim(percentile_of_claim)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`(null < claim).sum()` counts the effects the claim beats. Add half of `(null == claim).sum()` and divide by `len(null)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The measurement itself, written for you. We run GPT-2 on the 120 documents of our test split, ablate a direction in the layer-6 residual stream at every position, and read off the log-probability of each true closing quotation mark.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

test_doc_mask = t.zeros(n_docs, dtype=t.bool, device=device)
test_doc_mask[doc_ids[test].unique()] = True
test_tokens = quote_tokens[test_doc_mask]
closing_doc, closing_pos = t.nonzero(closing[test_doc_mask], as_tuple=True)  # the closing marks of the test documents
closing_token = test_tokens[closing_doc, closing_pos]

@t.no_grad()
def closing_quote_logprob(layer: int, direction: Tensor | None = None) -> float:
    """Mean log-probability of the true closing quotation mark, with `direction` removed from the residual stream entering `layer`."""
    hooks = [] if direction is None else [(f"blocks.{layer}.hook_resid_pre", lambda resid, hook: ablate_direction(resid, direction))]
    total = 0.0
    for start in range(0, len(test_tokens), 30):  # 30 documents at a time, to keep the logits small
        logits = model.run_with_hooks(test_tokens[start : start + 30], fwd_hooks=hooks)
        here = (closing_doc >= start) & (closing_doc < start + 30)
        # the mark is predicted at the position before it
        picked = logits[closing_doc[here] - start, closing_pos[here] - 1].log_softmax(-1)[t.arange(int(here.sum())), closing_token[here]]
        total += picked.sum().item()
    return total / len(closing_doc)

def ablation_effect(layer: int, direction: Tensor) -> float:
    """How much removing the direction lowers the log-probability of the closing quotation mark (in nats)."""
    return baseline[layer] - closing_quote_logprob(layer, direction.to(device))

baseline = {layer: closing_quote_logprob(layer) for layer in (2, 6)}
print(f"{len(closing_doc)} closing quotation marks in the test documents; mean log-probability the model gives them: {baseline[6]:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">252 closing quotation marks in the test documents; mean log-probability the model gives them: -1.187</pre>

</details>

**Make a prediction first:** the claimed direction is the layer-6 probe's weight vector, fitted on the training documents. Where does its effect land among 200 random directions: above all of them, in the top 5%, or in the middle?
(We'll also try the **difference of means**: the mean layer-6 residual of the inside tokens minus that of the outside tokens.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

w_probe, _ = fit_logistic_probe(resid[6][train], y_inside[train])
x_in, x_out = resid[6][train][y_inside[train]], resid[6][train][~y_inside[train]]
diff_of_means = x_in.mean(0) - x_out.mean(0)

effect_probe = ablation_effect(6, w_probe)
effect_dom = ablation_effect(6, diff_of_means)
random_null = random_direction_null(lambda v: ablation_effect(6, v), 768, 200, t.Generator().manual_seed(1))
print(f"probe direction:        effect {effect_probe:+.4f} nats, percentile among 200 random directions {percentile_of_claim(effect_probe, random_null):.2f}")
print(f"difference of means:    effect {effect_dom:+.4f} nats, percentile among 200 random directions {percentile_of_claim(effect_dom, random_null):.2f}")
random_null = random_null.numpy()
print(f"random directions:      mean {random_null.mean():+.4f}, 95th percentile {np.percentile(random_null, 95):.4f}, largest {random_null.max():.4f}")
print(f"only 5 random directions (as a quick check might use): largest {random_null[:5].max():.4f}; the probe beats all 5: {bool(effect_probe > random_null[:5].max())}; the difference of means beats all 5: {bool(effect_dom > random_null[:5].max())}")
removed = lambda v: ((resid[6] @ (v / v.norm())).pow(2).mean() / resid[6].pow(2).sum(-1).mean()).item()
print(f"share of the squared residual norm each direction removes: probe {removed(w_probe):.4f}, difference of means {removed(diff_of_means):.4f}, random {removed(random_dirs[0]):.4f} (one draw)")
utils.plot_null(random_null, {"probe direction": effect_probe, "difference of means": effect_dom}, "Removing a direction at layer 6, against 200 random directions")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/random_null.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">probe direction:        effect +0.0080 nats, percentile among 200 random directions 0.64
difference of means:    effect +0.1097 nats, percentile among 200 random directions 0.99
random directions:      mean +0.0018, 95th percentile 0.0481, largest 0.1128
only 5 random directions (as a quick check might use): largest 0.0619; the probe beats all 5: False; the difference of means beats all 5: True
share of the squared residual norm each direction removes: probe 0.0013, difference of means 0.0111, random 0.0024 (one draw)</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Which direction stands out against the random effects, and what else does its removal change?

<details>
<summary>Answer</summary>

The **probe direction** removes only 0.008 nats from the closing quotation mark's log-probability, which is the 64th percentile of 200 random directions: typical for a random direction.
Even among the first five random draws, one effect reaches 0.062. The probe reads "inside a quotation" at 73% balanced accuracy, yet its removal has an unremarkable effect on this particular prediction. Other uses of the same direction could escape this check.

The **difference of means** removes 0.1097 nats. That's around the 99th percentile, above the random 95th percentile of 0.0481. It beats all five initial draws, but the largest of 200 reaches 0.1128.

Two things we haven't separated. The difference of means removes about 8.5 times as much of the residual's squared norm as the probe does (0.0111 against 0.0013), so some of its effect may be size. The random value of 0.0024 comes from one direction in Part 3's cosine check. We haven't measured the average for the 200 directions here.
And since the closing marks are themselves in the "inside" class, the difference of means may encode the quotation mark's own token identity rather than a state. The quiz's Q5 returns to it.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- If all six effects are exchangeable and there are no ties, the claimed direction will beat five random ones one time in six. With 200 draws you can see how far into the upper tail it falls.
- A direction that reads a property is not automatically one the model uses. Reading and causing are separate claims and need separate controls.
- The difference of means stands out against random directions. Try matching the amount of activation removed before attributing the effect to a specific feature.
- The check you just ran: *how does this direction compare with random ones, and with one that ought to work?*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ The Subspace-Patching Illusion
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Can you swap two answers?

**Activation patching** replaces part of a model's activation on one input (the *corrupt* run) with its value from another (the *clean* run) and asks how much of the clean output comes back.

Let's give ourselves a case where we know the answer. Run GPT-2 on two prompts that end in `today`. We'll exchange their final residual vectors just after the last block. All that's left is layer norm and the unembedding, applied separately at each position. So a successful exchange should swap *every* next-token logit.

**Make a prediction first:** after the two writes in `first_attempt`, will the two prompts trade answers, keep their own answers, or both give the same one?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    swap_prompts = ['"Come back today', 'Please come back today']
    swap_tokens = t.cat([model.to_tokens(prompt) for prompt in swap_prompts])  # same length, no padding
    swap_site = "blocks.11.hook_resid_post"

    def first_attempt(resid, hook, *, separate_output=False):
        saved = resid[0, -1].detach()
        out = resid.clone() if separate_output else resid
        out[0, -1] = resid[1, -1]
        out[1, -1] = saved
        return out

    def show_answers(label, swap=None, site=swap_site):
        hooks = [] if swap is None else [(site, swap)]
        logits = model.run_with_hooks(swap_tokens, fwd_hooks=hooks)[:, -1]
        for prompt, token in zip(swap_prompts, logits.argmax(-1)):
            print(f"{label:16} {prompt:24} -> {model.to_string(token)!r}")
        return logits

    original_logits = show_answers("Original")
    attempt_logits = show_answers("First attempt", first_attempt)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Original         "Come back today         -&gt; ','
Original         Please come back today   -&gt; ' for'
First attempt    "Come back today         -&gt; ' for'
First attempt    Please come back today   -&gt; ' for'</pre>

</details>

Which vector did the second prompt actually receive?

<details>
<summary>Answer</summary>

Both prompts now predict `' for'`. Look at `saved` just after the first write. Indexing one row and position gives a **view** of the original numbers. `detach()` disconnects it from autograd, but the view still shares storage with `resid`. With `out = resid`, the first write overwrites the very numbers we meant to save. The second write puts the second prompt's own vector back.

A second forward pass on fresh tensors would leave the view intact. This bug needs a write to the same storage. If we leave `resid` alone and write to a separate output, the detached view should work. We'll try that as a control.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `swap_last`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Write a hook that exchanges just the last vectors of two prompts and returns the full `[2, pos, d]` tensor. You may edit `resid` in place here because we're running GPT-2 without gradients. Can you do it with space for just one extra vector?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def swap_last(resid: Float[Tensor, "2 pos d"], hook) -> Float[Tensor, "2 pos d"]:
    """Exchange the two final vectors, leaving all earlier positions alone."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    saved = resid[0, -1].detach().clone()
    resid[0, -1] = resid[1, -1]
    resid[1, -1] = saved
    return resid
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_swap_last(swap_last)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Which slice must survive the first write? `clone()` allocates independent storage for the tensor you call it on.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    from functools import partial

    swapped_logits = show_answers("Your hook", swap_last)
    separate_logits = show_answers("Separate output", partial(first_attempt, separate_output=True))

    # Compare the entire vocabulary, even if the top two tokens happen to be close.
    t.testing.assert_close(swapped_logits, original_logits.flip(0))
    t.testing.assert_close(separate_logits, original_logits.flip(0))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Your hook        "Come back today         -&gt; ' for'
Your hook        Please come back today   -&gt; ','
Separate output  "Come back today         -&gt; ' for'
Separate output  Please come back today   -&gt; ','</pre>

</details>

Why did both fixes work?

<details>
<summary>Answer</summary>

Each fix keeps the first vector intact until the second write. Our solution copies just one vector. The control copies the whole output and writes to that copy. The distinction matters if you save activations for a long sequence. Even a one-vector view keeps the original storage alive, while a copy of that vector can outlive the rest of the batch on its own.

`detach()` cuts the gradient connection and `clone()` copies the values. With gradients off, the copy alone suffices.
</details>

**Try it yourself.** Run `_ = show_answers("Earlier", swap_last, "blocks.5.hook_resid_post")`. Why might the answers now fail to swap even with a correct hook?

<details>
<summary>Answer</summary>

On our run both prompts now predict `' and'`. Later attention layers can read earlier tokens of each original prompt. That route is still open when you patch only the final position after block 5. At the last block we deliberately shut it off, so we could test the hook itself.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which patches restore the output?

Once the whole vector works, can we find a smaller piece that does the same job?
A **subspace patch** replaces only the component along a direction $v$ (of unit length $\hat v$): the corrupt activation moves by $\big((h_\text{clean} - h_\text{corrupt})\cdot\hat v\big)\,\hat v$.
If a patch along $v$ restores the output, it is tempting to say "the model computes the feature in $v$". Makelov, Lange and Nanda (2023) show it need not be so.

Here is a network small enough to see it. Three units $h = (h_0, h_1, h_2)$ feed a readout $y = h_1 + h_2$. On the clean input $h = (2, 0, 1)$, so $y = 1$; on the corrupt input $h = (0, 0, 0)$, so $y = 0$.

| unit | clean | corrupt | read by the output? | what it is |
|---|---|---|---|---|
| $h_0$ | 2 | 0 | no | **disconnected**: it varies with the input and the output ignores it |
| $h_1$ | 0 | 0 | yes | **dormant**: the output reads it, but it is the same on every input |
| $h_2$ | 1 | 0 | yes | the real mechanism |

Patching along $h_2$ alone restores the output, as it should. Patching along $h_0$ alone changes nothing the readout can see. Patching along $h_1$ alone changes nothing, because it is the same on both inputs.

Now suppose someone patches along $v = e_0 + e_1$, the sum of the disconnected and the dormant unit, and reports what happens to the output. Neither unit is the mechanism. You'll implement the patch, predict its effect, and then run it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `patch_subspace`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `patch_subspace(act_clean, act_corrupt, v)`: return the corrupt activation moved by the clean-minus-corrupt difference **along the unit vector $\hat v$**, and nothing else. It should work on a single activation or a batch (`[..., d]`), and the length of `v` must not matter.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def patch_subspace(act_clean: Float[Tensor, "... d"], act_corrupt: Float[Tensor, "... d"], v: Float[Tensor, " d"]) -> Float[Tensor, "... d"]:
    """Replace the component of act_corrupt along v by its value in act_clean; leave everything else alone."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    v = v / v.norm()
    delta = (act_clean - act_corrupt) @ v
    return act_corrupt + delta[..., None] * v
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_patch_subspace(patch_subspace)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Normalise `v`, take the dot product of `act_clean - act_corrupt` with it, and add that many copies of `v` to `act_corrupt`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** will a patch along $e_0 + e_1$ change the output, given that a patch along $e_0$ alone and one along $e_1$ alone changes nothing?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

readout, clean, corrupt = t.tensor([0.0, 1.0, 1.0]), t.tensor([2.0, 0.0, 1.0]), t.zeros(3)
e0, e1, e2 = t.eye(3)
directions_5 = {"disconnected\n(e0)": e0, "dormant\n(e1)": e1, "real mechanism\n(e2)": e2, "e0 + e1": e0 + e1}
patch_effects = {}
for name, v in directions_5.items():
    patched = patch_subspace(clean, corrupt, v)
    patch_effects[name] = float(patched @ readout) / float(clean @ readout)
    print(f"patch along {name.replace(chr(10), ' '):22s}: corrupt activation becomes {[round(x, 3) for x in patched.tolist()]}, output {float(patched @ readout):.2f} (clean output {float(clean @ readout):.2f})")
utils.plot_patch_effects(patch_effects, "How much of the clean output each patch restores")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/patch_effects.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">patch along disconnected (e0)     : corrupt activation becomes [2.0, 0.0, 0.0], output 0.00 (clean output 1.00)
patch along dormant (e1)          : corrupt activation becomes [0.0, 0.0, 0.0], output 0.00 (clean output 1.00)
patch along real mechanism (e2)   : corrupt activation becomes [0.0, 0.0, 1.0], output 1.00 (clean output 1.00)
patch along e0 + e1               : corrupt activation becomes [1.0, 1.0, 0.0], output 1.00 (clean output 1.00)</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Which unit supplies the change in the diagonal patch, and which one passes it to the output?

<details>
<summary>Answer</summary>

A patch along the disconnected unit $e_0$ moves the corrupt activation to $(2, 0, 0)$, which the readout can't see (output 0). A patch along the dormant unit $e_1$ does nothing, since it is 0 in both runs (output 0).
A patch along the real mechanism $e_2$ restores the whole output (1.00). And the sum $e_0 + e_1$ moves the corrupt activation to $(1, 1, 0)$ and also restores all of it (1.00), though neither of its parts does anything alone and neither is the mechanism.
The arithmetic: the clean-minus-corrupt difference along $\hat v = (e_0 + e_1)/\sqrt 2$ is $2/\sqrt 2$, so the patch adds $(2/\sqrt 2)\,\hat v = (1, 1, 0)$. The disconnected unit supplied the *size* of the push, and the dormant one passed it to the output, a path the network never uses on real inputs.
If you had only tried the sum, you'd report that the subspace carries the effect.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

- Test the hook on a patch whose effect you know. Before an in-place edit, copy any values you'll need again. `detach()` alone leaves them vulnerable to the edit.
- A subspace patch that restores the output shows that the subspace can *move* the output. It does not show the model computes the feature there.
- Patch each component separately. If only the sum works, check how the units vary on real inputs and how the readout uses them. Here $e_1$ never varies, yet the patch makes it carry the signal.

**Could the same pattern come from an ordinary interaction?** Try a readout $xy$ where all four binary inputs occur naturally. Patch from $(1,1)$ into $(0,0)$, first along each axis and then along the diagonal. What changes if you patch $x$ with $y$ already at 1?

<details>
<summary>Answer</summary>

Either axis alone gives $(1,0)$ or $(0,1)$, both with output 0. The diagonal gives $(1,1)$ and output 1. So far this looks just like the three-unit example.

Now start at $(0,1)$. Changing $x$ alone takes the output from 0 to 1. Both inputs vary naturally and each can matter when the other is on. The first three patches alone couldn't tell us whether we'd created an artificial path.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Four GPT-2 results beside their controls

Each panel puts a claim beside its control on the same axis: **1.** a probe for "inside a quotation" on random tokens, on held-out documents and at the embeddings;
**2.** the best of 3,072 neurons where it was picked, on fresh prompts, with shuffled labels and the permutation null; **3.** the probe's accuracy next to its control task (and, in the title, how well each label compresses);
**4.** the claimed direction next to 200 random ones.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_signature({
    "leak": {"layer 6,\nrandom token split\n(leaky)": acc_inside_token[6], "layer 6,\nheld-out\ndocuments": acc_inside_doc[6], "layer 0,\nheld-out\ndocuments": acc_inside_doc[0]},
    "selection": {"real labels": (selected, fresh), "shuffled\nlabels": (shuffled_selected, shuffled_fresh)},
    "selection_null_p95": float(np.percentile(null, 95)),
    "selectivity": {"linear": selectivity_rows["linear"], "MLP, 1,024": selectivity_rows["MLP, 1,024 units"]},
    "mdl": (mdl["inside, layer 6"], mdl["control task, layer 6"]),
    "null": random_null,
    "claims": {"probe direction": effect_probe, "difference of means": effect_dom},
})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/signature.png" width="1500">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

**Panel 1.** The leaky token split (0.76) beats the honest held-out documents (0.73), which beat the embeddings (0.58); chance is 0.5.
**Panel 2.** With real labels the winner keeps its effect on fresh prompts (1.06 to 1.17) and clears the null's 95th percentile (0.87). The shuffled winners average 0.82 where we picked them and just 0.06 on fresh prompts.
**Panel 3.** The linear probe scores 0.73 on the real label and 0.75 on the control task. The 1,024-unit MLP does worse on the real label (0.70) and better on the control (0.86).
The label compresses 1.46 times, the control 1.76 times. **Panel 4.** The probe direction (orange) sits inside the pile of 200 random directions; the difference of means (green) sits at their far edge.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - audit your own label

Pick any property of a token, write it as a function of the token's text, and the cell below runs the audit you built on it: held-out documents against a random token split, layer 0 against layer 6, the control task and selectivity, and the compression of the label.
Change `my_label`, run it, and see how the split, layer and control affect your conclusion.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pieces = [model.tokenizer.decode([i]) for i in range(model.cfg.d_vocab)]

def audit_label(label_fn) -> None:
    """Run the audit on the token property label_fn(piece) -> bool, where piece is the token's text."""
    table = t.tensor([bool(label_fn(p)) for p in pieces], device=device)
    y = table[tok]
    print(f"label true for {y.float().mean():.3f} of tokens ({int(table.sum())} word types)")
    for layer in (0, 6):
        doc = layer_sweep_accuracy(resid[layer : layer + 1], y, train, test)[0]
        leaky = layer_sweep_accuracy(resid[layer : layer + 1], y, token_train, token_test)[0]
        print(f"layer {layer}: held-out documents {doc:.3f}, random token split {leaky:.3f}")
    control = control_task_labels(tok, y.float().mean().item(), 0, model.cfg.d_vocab)
    task_acc, control_acc, sel = selectivity(linear_probe, resid[6], y, control, train, test)
    print(f"layer 6 selectivity: task {task_acc:.3f}, control task {control_acc:.3f}, selectivity {sel:+.3f}")
    print(f"layer 6 compression: {online_code_length(logistic_proba, resid[6], y, FRACTIONS)[1]:.2f}x")

my_label = lambda piece: piece.strip().isdigit()  # try: piece.strip().lower() in ("the", "a", "an"), piece.endswith("ing"), ...
audit_label(my_label)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">label true for 0.018 of tokens (1692 word types)
layer 0: held-out documents 1.000, random token split 1.000
layer 6: held-out documents 1.000, random token split 1.000
layer 6 selectivity: task 1.000, control task 0.792, selectivity +0.207
layer 6 compression: 99.63x</pre>

</details>

For the digit label, both splits already score 1.000 at layer 0 to three decimal places. There's little room here to detect an improvement from context. We compute selectivity before rounding, which is why the displayed 1.000 and 0.792 give a gap of 0.207.
Try `piece.strip().lower() in ("the", "a", "an")` or `piece.endswith("ing")`, and see how each number changes.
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
On GPT-2 Small you split by document, checked neuron selection against a permutation null, compared a probe with a control task and a code length, and tested a direction against random ones. You then used a hand-built network to check a subspace patch.
Now predict four averages and one ranking on the same GPT-2 data. In Q1 and Q3 you've already seen one of the three runs. Will the result hold up across seeds?

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a method, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and any other interval earns nothing. The ranking earns one point per correctly ordered pair. There are 20 points in total. Your score stays on your machine.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** On the original split the layer-6 probe for "inside a quotation" scored 73% balanced accuracy on held-out documents. The best of 3,072 neurons kept 111% of its effect on fresh prompts. At layer 6 removing the probe direction cost 0.008 nats and removing the difference of means cost 0.110 nats. The random directions' 95th percentile was 0.048 nats.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A probe at layer 9 &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 1 you swept a logistic probe for "inside a quotation" over the layers, scored on held-out documents.

**This question changes.** Take layer 9 from your sweep and average its score over three document splits. Seed 0 repeats Part 1. Seeds 1 and 2 reshuffle the same 400 documents.

```diff
- acc_inside_doc = layer_sweep_accuracy(resid, y_inside, train, test)
+ train_s, test_s = document_split(doc_ids, 0.7, seed)
+ q1_runs.append(layer_sweep_accuracy(resid[9:10], y_inside, train_s, test_s)[0])
```

**What is the mean held-out balanced accuracy at layer 9?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.60 | 0.60 to 0.68 | 0.68 to 0.78 | 0.78 to 0.90 | 0.90 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. The best of 768 &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 2 you picked the winner among all 3,072 neurons of layer 6 and measured it on fresh prompts.

**This question changes.** Search only the first 768 neurons. Pick a winner on each draw of the prompts (seeds 0, 1 and 2). Seed 0 reuses Part 2's prompts.
Divide the winner's fresh effect, signed in the direction you picked, by its **magnitude** on the selection prompts. A negative fraction means the effect reversed.

```diff
- winner, selected, fresh = selection_inflation(d_select, d_fresh)
+ _, s768, f768 = selection_inflation(d_sel_s[:768], d_fresh_s[:768])
+ q2_runs.append(f768 / s768)
```

**What is the mean of the three fractions?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0 | 0 to 0.10 | 0.10 to 0.25 | 0.25 to 0.75 | 0.75 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Three probes, ranked by selectivity &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you measured the selectivity (real-label accuracy minus control-task accuracy) of a linear probe and two MLP probes at layer 6.

**This question changes.** Vary the MLP training seed. Seed 0 repeats Part 3. Seeds 1 and 2 change the initial weights and training order. The document split, control labels and linear fit stay fixed.

```diff
- probes = {"linear": linear_probe, "MLP, 64 units": mlp_probe(64), "MLP, 1,024 units": mlp_probe(1024)}
+ probes = {"linear": linear_probe, "MLP, 64 units": mlp_probe(64, seed=s), "MLP, 1,024 units": mlp_probe(1024, seed=s)}   # s = 0, 1, 2
```

**Rank the three probes by mean selectivity, from lowest to highest.** Use `<` between groups and `=` for means within 0.03 of each other. Use each of `LINEAR`, `MLP64` and `MLP1024` once.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. The capital-letter label, in bits &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 5 points

**From the lesson.** Part 3's online code compressed the context label 1.46 times at layer 6. The digit label in "Try it yourself" compressed 99.63 times there. Part 1's probe read "starts with a capital letter" at layer 0.

**This question changes.** Code the capital-letter label at layer 0. For seeds 0, 1 and 2, `token_order` shuffles the documents and keeps the tokens within each document in order. The block sizes stay the same.

```diff
- bits, compression = online_code_length(logistic_proba, resid[6], y_inside, FRACTIONS)
+ bits, compression = online_code_length(logistic_proba, resid[0][token_order], y_capital[token_order], FRACTIONS)
```

**What is the mean compression factor relative to one bit per token?** For example, 0.1 bits per token gives a factor of 10.

| a | b | c | d | e |
|---|---|---|---|---|
| below 10 | 10 to 40 | 40 to 80 | 80 to 160 | 160 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. The difference of means at layer 2 &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 5 points

**From the lesson.** In Part 4 you removed the layer-6 difference of means and measured the drop in the closing quotation mark's log-probability, against 200 random directions.

**This question changes.** Move both the estimate and the ablation to layer 2. This time estimate each direction on half the training documents (seeds 0, 1 and 2). The halves can overlap. Test on the same 252 closing marks as before and compare with 100 random directions.

```diff
- effect_dom = ablation_effect(6, diff_of_means)
+ q5_runs.append(ablation_effect(2, dom2))
```

**Averaging over the three estimates, how many nats does the closing quotation mark's log-probability drop?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0 | 0 to 0.05 | 0.05 to 0.20 | 0.20 to 0.50 | 0.50 or more |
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
    "Q3": "",  # a ranking using < and/or =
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
from quiz import Interval, Quiz, Ranking
quiz = Quiz({
    "Q1": Interval("c", points=3),
    "Q2": Interval("d", points=4),
    "Q3": Ranking("MLP1024 = MLP64 < LINEAR"),
    "Q4": Interval("b", points=5),
    "Q5": Interval("e", points=5),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: a probe at layer 9</summary>

The layer-9 probe scored **0.721, 0.748 and 0.742** on held-out documents for seeds 0, 1 and 2 (mean 0.737). The layer-6 probe on the seed-0 split scored 0.734.

**Answer: c.**

**The mental model.** In Part 1 the score barely moved from layer 4 (0.730) to layer 9 (0.721). The entire drop from layer 6 to layer 9 on that split was 0.013. Changing the split at layer 9 gave a range of 0.027. Be careful about picking a best layer from one sweep.

If you chose d or e, check which accuracy you used. Always guessing "outside" gets about 78% of tokens right overall, but only 50% balanced accuracy. If you chose a or b, compare the scores at layers 0 and 1 (0.578 and 0.662) with the middle of the sweep.
</details>

<details>
<summary>Reveal - Q2: the best of 768</summary>

With the first 768 neurons, the fractions for seeds 0, 1 and 2 are **0.374, 0.591 and 0.727** (mean 0.564). With all 3,072 candidates on the same draws they were 1.106, 0.660 and 0.577 (mean about 0.78).

**Answer: d.**

**The mental model.** A smaller search gives noise fewer chances to win. But it also rules out neuron 1189, the winner that held up in Part 2. On seed 0 that changes the fraction from 1.106 to 0.374. On seed 2 the smaller search actually keeps *more* of its effect. These runs change both the size and the membership of the search.

If you chose e, you may have carried over neuron 1189's result. If you chose a, b or c, think back to the shuffled winners. Their fresh effects sometimes changed sign. Here all three winners kept at least a quarter of the gap between the two document groups. The ratio alone can't tell us what caused that gap.
</details>

<details>
<summary>Reveal - Q3: three probes, ranked by selectivity</summary>

| Layer-6 probe | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---:|---:|---:|---:|
| LINEAR | -0.016 | -0.016 | -0.016 | -0.016 |
| MLP64 | -0.168 | -0.160 | -0.173 | -0.167 |
| MLP1024 | -0.162 | -0.158 | -0.187 | -0.169 |

**Answer: MLP1024 = MLP64 < LINEAR.**

**The mental model.** In Part 3 the MLPs beat the linear probe on the control task (0.85 and 0.86 against 0.75) and did worse on the real label. Both differences push selectivity down. That gap persists when we vary the MLP seed. The control shows that the MLPs can learn labels tied to words. It doesn't tell us how much they relied on word identity for the real task.

If you separated the MLPs, notice how their order switches on seed 2. The means differ by just 0.002, well inside the 0.03 tie rule.
</details>

<details>
<summary>Reveal - Q4: the capital-letter label, in bits</summary>

The capital-letter label at layer 0 compresses **28.30, 28.85 and 29.03 times** for document orders with seeds 0, 1 and 2 (mean 28.73).

**Answer: b.**

**The mental model.** In Part 1 the layer-0 probe read capitals at 0.999 balanced accuracy. A label you can read from the token is a good bet for a short code. Here it costs about 0.035 bits per token, far below Part 3's 0.687 bits for the context label at layer 6.

If you chose c, d or e, you may have used the digit result as a guide. Both labels were easy to classify, but the online code charges for the probability assigned to each correct label, even on a correct guess. And the digit run used a different layer, a rarer label and a different document order. We can't isolate the cost of any one change.
</details>

<details>
<summary>Reveal - Q5: the difference of means at layer 2</summary>

Removing the layer-2 difference of means lowers the closing quotation mark's log-probability by **1.309, 0.618 and 1.067 nats** for training halves drawn with seeds 0, 1 and 2 (mean 0.998).
One hundred random directions at layer 2 have a 95th percentile of 0.0096 and a largest effect of 0.0317. At layer 6 the difference of means took 0.110 nats.

**Answer: e.**

**The mental model.** Part 4 gave a reason to take early layers seriously. The closing marks themselves count as "inside", so even token identity can contribute to the difference of means. The mean drop here is about nine times the layer-6 result. Even the smallest drop beats the largest random draw at layer 2.

If you chose c, you carried over the layer-6 scale. Before attributing the jump to depth, remember that we also changed how many documents we used to estimate the direction. And as in Part 4, we haven't matched how much of the residual each direction removes. Try repeating both layers on the same training halves with quotation marks excluded from the estimates.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

You can reproduce the first of Q1's three scores with the original split. Then try seeds 1 and 2 with `document_split` and average all three.

```python
accuracy = layer_sweep_accuracy(resid[9:10], y_inside, train, test)[0]
print(f"layer 9, held-out documents: {accuracy:.3f}")
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The runs behind this quiz

The next cell reruns the five comparisons, plots the results and checks that the key matches them. You can skip it if you just want to read the results.
It took between 87 and 195 seconds on our laptop. Q5 alone runs GPT-2 on four batches for each of 100 random directions and three estimates of the difference of means, for 412 forward passes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right

def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]

# Q1: the probe at layer 9, three document splits
q1_runs = []
for seed in range(3):
    train_s, test_s = document_split(doc_ids, 0.7, seed)
    q1_runs.append(layer_sweep_accuracy(resid[9:10], y_inside, train_s, test_s)[0])
q1 = float(np.mean(q1_runs))
print(f"Q1: layer 9 held-out balanced accuracy {[round(r, 3) for r in q1_runs]}, mean {q1:.3f} (layer 6 on the seed-0 split: {acc_inside_doc[6]:.3f})")

# Q2: the winner among the first 768 neurons, three draws of the prompts
q2_runs, q2_full = [], []
for seed in range(3):
    sel_s, fresh_s, labels_s = prompt_sets(seed)
    d_sel_s, d_fresh_s = cohens_d(sel_s, labels_s), cohens_d(fresh_s, labels_s)
    _, s768, f768 = selection_inflation(d_sel_s[:768], d_fresh_s[:768])
    _, s_all, f_all = selection_inflation(d_sel_s, d_fresh_s)
    q2_runs.append(f768 / s768)
    q2_full.append(f_all / s_all)
q2 = float(np.mean(q2_runs))
print(f"Q2: fraction surviving among 768 candidates {[round(r, 3) for r in q2_runs]}, mean {q2:.3f} (among all 3,072: {[round(r, 3) for r in q2_full]})")

# Q3: selectivity of three probes, three seeds
q3_runs = {name: [] for name in ("LINEAR", "MLP64", "MLP1024")}
for seed in range(3):
    for name, probe_fn in [("LINEAR", linear_probe), ("MLP64", mlp_probe(64, seed)), ("MLP1024", mlp_probe(1024, seed))]:
        q3_runs[name].append(selectivity(probe_fn, resid[6], y_inside, ctrl_inside, train, test)[2])
q3 = {name: float(np.mean(v)) for name, v in q3_runs.items()}
print("Q3: selectivity " + ", ".join(f"{name} {q3[name]:+.3f} {[round(x, 3) for x in q3_runs[name]]}" for name in q3))

# Q4: the capital-letter label at layer 0, three orders of the documents
q4_runs = []
for seed in range(3):
    order = t.randperm(n_docs, generator=t.Generator().manual_seed(seed)).to(device)
    rank = t.empty_like(order)
    rank[order] = t.arange(n_docs, device=device)
    token_order = t.argsort(rank[doc_ids], stable=True)  # documents in a new order, tokens within a document in place
    q4_runs.append(online_code_length(logistic_proba, resid[0][token_order], y_capital[token_order], FRACTIONS)[1])
q4 = float(np.mean(q4_runs))
print(f"Q4: compression of the capital-letter label at layer 0 {[round(r, 2) for r in q4_runs]}, mean {q4:.2f}x")

# Q5: the layer-2 difference of means, from three halves of the training documents
q5_runs = []
for seed in range(3):
    half, _ = document_split(doc_ids[train], 0.5, seed)
    x2 = resid[2][train][half]
    dom2 = x2[y_inside[train][half]].mean(0) - x2[~y_inside[train][half]].mean(0)
    q5_runs.append(ablation_effect(2, dom2))
q5 = float(np.mean(q5_runs))
null2 = random_direction_null(lambda v: ablation_effect(2, v), 768, 100, t.Generator().manual_seed(2)).numpy()
print(f"Q5: layer-2 difference of means, drop in the closing mark's log-probability {[round(r, 3) for r in q5_runs]} nats, mean {q5:.3f}; 100 random directions: 95th percentile {np.percentile(null2, 95):.4f}, largest {null2.max():.4f}")

utils.plot_quiz_runs([
    {"title": "Q1: the probe at layer 9", "ylabel": "held-out balanced accuracy", "ylim": (0.5, 0.85), "bars": {"layer 0": acc_inside_doc[0], "layer 6": acc_inside_doc[6], "layer 9": q1}, "highlight": ["layer 9"]},
    {"title": "Q2: the best of 768 neurons", "ylabel": "fraction of the effect that survives", "bars": {"3,072 neurons": float(np.mean(q2_full)), "768 neurons": q2}, "highlight": ["768 neurons"]},
    {"title": "Q3: selectivity of three probes", "ylabel": "selectivity (task minus control)", "bars": q3, "highlight": ["LINEAR", "MLP64", "MLP1024"], "fmt": "{:+.3f}"},
    {"title": "Q4: the capital-letter label", "ylabel": "compression of the labels (x)", "bars": {"inside, layer 6": mdl["inside, layer 6"], "control, layer 6": mdl["control task, layer 6"], "capital, layer 0": q4}, "highlight": ["capital, layer 0"]},
    {"title": "Q5: the difference of means at layer 2", "ylabel": "drop in log-probability (nats)", "bars": {"layer 6": effect_dom, "layer 2": q5, "random, 95th pct (layer 2)": float(np.percentile(null2, 95))}, "highlight": ["layer 2"], "fmt": "{:.3f}"},
])

# The written key must match what these runs produced.
EDGES = {"Q1": [0.60, 0.68, 0.78, 0.90], "Q2": [0, 0.10, 0.25, 0.75], "Q4": [10, 40, 80, 160], "Q5": [0, 0.05, 0.20, 0.50]}
measured = {"Q1": q1, "Q2": q2, "Q4": q4, "Q5": q5}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.3f} falls in interval {letter}"
q3_order = Ranking.from_values(q3, eps=0.03)
# Compare all three pairs so either spelling of a tie counts.
assert q3_order.grade(quiz.questions["Q3"].key_text)[0] == q3_order.out_of, f"Q3: the key says {quiz.questions['Q3'].key_text}, but the runs give {q3_order.key_text}"
print("The key matches the runs:", {name: quiz.questions[name].key for name in measured}, "and Q3:", q3_order.key_text)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1500">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

The panels summarise the runs. **Q1:** the three-split mean at layer 9 is close to the seed-0 result at layer 6, well above the embeddings. **Q2:** with 768 candidates, about half the winner's effect survives on average, less than with 3,072.
**Q3:** the two MLPs are about 0.15 less selective than the linear probe and tie within 0.03. **Q4:** the capital-letter label at layer 0 compresses 28.7 times, against 1.46 for the context label and 1.76 for the control task.
**Q5:** the layer-2 difference of means has an effect near 1 nat, nine times its layer-6 effect and about a hundred times the random directions' 95th percentile.
</details>

## What this quiz tested

- **Check another split** (Q1). The spread at layer 9 exceeds the gap between layers 6 and 9 on the original split.
- **Check who can win** (Q2). Shrinking the search also excludes Part 2's winner.
- **Compare both tasks** (Q3). The two MLPs tie on selectivity across these training seeds.
- **Distinguish accuracy from compression** (Q4). Even a correct guess costs bits when the probe is uncertain.
- **Match the comparison** (Q5). To isolate the effect of layer, start by estimating both directions on the same documents.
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
## Can you rate two definitions without reading them?

Imagine a referee covers every word of two definitions but tells you how the pair was drawn. Could you still predict the mean human rating, from 1 to 5? Try this after the setup cell. You can skip the GPT-2 and Pile downloads for this exercise.

[SciDef](https://arxiv.org/abs/2602.05413) uses a natural language inference (NLI) model to score similarity. Of 60 pairs, 30 match a gold definition with a model prediction (GTP), 15 match two gold definitions and 15 match two predictions. Give every GTP pair a score of 1 and every other pair 0.

**Make a prediction first:** will this flag's correlation with human ratings be negative, from 0 to 0.5, or above 0.5? Sketch where you expect the ratings in each group to fall. Give one rival explanation for a high score that has nothing to do with reading the words.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `pearson_on`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Pearson's $r$ asks whether the high scores and high ratings land on the same rows. For scores $(1,2,3)$ and ratings $(3,2,1)$, subtract each column's mean. The arrows $(-1,0,1)$ and $(1,0,-1)$ point in opposite directions, so $r=-1$. A constant score gives a zero vector with no direction.

Take three one-dimensional arrays of equal length. Keep the rows selected by the boolean mask, then centre each remaining column and return their cosine $x^\top y/(\|x\|\|y\|)$. Return `None` for fewer than two rows or a constant column. Go deeper in [0.7, Part 2](../part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def pearson_on(score: np.ndarray, rating: np.ndarray, keep: np.ndarray) -> float | None:
    """Pearson correlation on the selected pairs, or None when undefined."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    x, y = score[keep], rating[keep]
    if len(x) < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return None
    x, y = x - x.mean(), y - y.mean()
    return float((x @ y) / (np.linalg.norm(x) * np.linalg.norm(y)))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_pearson_on(pearson_on)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Try `score[keep]`. If every selected value equals the first, stop before dividing. A flag can vary in the full dataset and become constant as soon as you filter.
</details>

The local `defsim.csv` is a numeric extract of [DefSim](https://huggingface.co/datasets/mediabiasgroup/DefSim) by Filip Kučera, Christoph Mandl, Isao Echizen, Radu Timofte and Timo Spinde (2026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It keeps the task number, pair kind, paper-ID equality, NLI definition score and human mean in task order. Text, model IDs and paper IDs have been removed.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pairs = np.genfromtxt(section_dir / "defsim.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
gtp = pairs["pair_kind"] == "GTP"
rating, nli = pairs["def_rating_mean"], pairs["nli_def"]
all_pairs = np.ones(len(pairs), dtype=bool)
for name, score in [("GTP flag", gtp), ("Same paper", pairs["same_paper"]), ("NLI", nli)]:
    print(f"{name:10}  n={len(pairs)}  r={pearson_on(score, rating, all_pairs):.4f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output for all pairs</summary>

FILTERS: ~streamlit
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">
END FILTERS
FILTERS: streamlit
```text
END FILTERS
GTP flag    n=60  r=0.7117
Same paper  n=60  r=0.6842
NLI         n=60  r=0.9374
FILTERS: streamlit
```
END FILTERS
FILTERS: ~streamlit
</pre>
END FILTERS
</details>

**Make a prediction first:** keep only the gold–prediction pairs. If the NLI score worked entirely by identifying this group, would you still expect a large positive correlation? Predict what happens to the flag too.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print(f"GTP only (n={gtp.sum()})")
print("GTP flag", pearson_on(gtp, rating, gtp))
print(f"NLI       {pearson_on(nli, rating, gtp):.4f}")
for name, mask in [("GTP", gtp), ("Other", ~gtp)]:
    print(f"{name:5}  rated 1: {sum(rating[mask] == 1):2}  rated 4 or more: {sum(rating[mask] >= 4):2}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output after restricting the comparison</summary>

FILTERS: ~streamlit
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">
END FILTERS
FILTERS: streamlit
```text
END FILTERS
GTP only (n=30)
GTP flag None
NLI       0.8809
GTP    rated 1:  5  rated 4 or more: 16
Other  rated 1: 27  rated 4 or more:  0
FILTERS: streamlit
```
END FILTERS
FILTERS: ~streamlit
</pre>
END FILTERS
</details>

How can both results be true? Explain the difference to the referee in one sentence before opening the answer.

<details>
<summary>Answer</summary>

Look at rows 4 and 5 of `defsim.csv`. Both are GTP pairs. The first has a rating of 1 and the second a 5. The flag gives them identical scores, while NLI gives them 0.017 and 0.982.

Of the 30 other pairs, 27 score 1. All 16 ratings of 4 or higher are in GTP. The flag separates two groups with different means, yet its correlation within GTP is undefined because it never changes there.

Try `pearson_on(pairs["same_paper"], rating, gtp)`. You'll get `None` again. Within each of the 30 gold–prediction pairs, both definitions come from the same paper.

If you expected NLI to collapse too, the within-group $r$ of 0.8809 is the surprise. NLI still tracks differences **among** those 30 pairs. The pooled result mixes both effects. Neither correlation tells us whether the model used metadata.

For a harder test, collect low- and high-rated examples of each kind with overlapping rating ranges. To hold out papers, you need both paper IDs. If one pair links papers A and B and another links B and C, keep all three together. Check that enough separate groups remain.
</details>

<details>
<summary>Can you measure rater agreement from a mean?</summary>

A mean of 3 could come from ratings (3, 3) or (1, 5). You need the independent ratings. Try two invented binary raters on ten items. Counts for (yes–yes, yes–no, no–yes, no–no) change from (4, 1, 1, 4) to (0, 1, 1, 8). Agreement stays at 8/10. Which result is more surprising?

For these complete pairs, nominal Krippendorff's $\alpha=1-D_o/D_e$. Observed disagreement is $2/10$ both times. Draw two votes without replacement from the 20 individual votes. With $y$ yes votes and $n$ no votes, $D_e=2yn/(20\times19)$.

It falls from $200/380$ to $72/380$, so $\alpha$ falls from $0.62$ to about $-0.056$. In the second table the raters disagree slightly more often than that baseline predicts. These are invented votes, separate from DefSim.
</details>

### Try it yourself - a caption that gives the game away

A probe predicts whether a bicycle is present. Every positive caption starts with “In this photo” and every negative one with “Here we see”. Design a negative example that makes the template rule fail. Which examples must share a split? Write down one prediction you'd revise if a text-only baseline won.

<details>
<summary>Help - would shuffling images settle it?</summary>

Keep “In this photo” and remove the bicycle from the same scene. Also try “Here we see” with the bicycle present. Cross both templates with both images for each new scene. Use the same neutral ending, such as “a quiet street”, in all four captions.

A template reader gets both original cases right and both conflicts wrong. A bicycle reader can get all four right. A random shuffle may pair a bicycle with another bicycle.

Keep every version of one scene together. Compare a caption-only rule with the probe on the conflicts, then swap just the bicycle and measure the change in the model's bicycle score. A probe win shows what you can read. A score change tests sensitivity to the image edit. To identify a path, intervene on that path and compare with a matched irrelevant edit.
</details>

**Come back without the table.** Later this week, name the cheapest score the referee could compute and why it works. Two study weeks later, restrict the sample to gold–prediction pairs and say which correlations you can still compute. Eight weeks after starting, split a collection of translated captions whose images come from overlapping photo shoots. Which IDs would you ask for?

<details>
<summary>Check your transfer</summary>

Ask for the original photo and shoot IDs and the mapping from translations to photos. Put all linked copies and shoots on one side of the split. If one shoot spans nearly the whole dataset, collect more independent shoots before making a claim about a new one.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this lesson doesn't show

Our quotation experiments use one model (GPT-2 Small), one context label, about 50,000 tokens from 400 prose documents, and one seed for most runs.

- We did not show that GPT-2 has no linear quotation feature. The probe reads quotation state at 73% balanced accuracy, above the 58% of the embeddings, so some of it is there. We showed that accuracy alone, without a control, can't tell it apart from word memory.
- The "inside" label counts standalone straight double-quote tokens. It misses curly quotes and marks joined to other punctuation in one token. A single missed mark can flip the label on every remaining token in the window.
- A random direction is one null. A random direction that removes as much of the residual as the claimed one does (a variance-matched null) is a stricter one, and we didn't build it. We also don't know what the difference of means encodes: it may be the closing mark's own token identity.
- The permutation null treats documents as interchangeable. A shared website or licence header can link documents. How would the null change if we kept related documents together?
- The subspace-patching illusion is shown on a hand-built network where we know the answer. Whether GPT-2's patches are illusory is the open exercise below.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The same illusion on GPT-2 (open exercise)

Makelov, Lange and Nanda (2023) found the illusion in a real model, on the indirect-object-identification (IOI) task from [1.4.1].
A direction trained by gradient descent to make a patch restore the right name can do it through a dormant part of the activation, even though the direction is not where the model computes the answer. To reproduce it:

1. Build IOI prompts and their corrupted versions (the two names swapped), as in 1.4.1, and pick a layer and position where patching the whole residual stream restores the answer.
2. Train a single unit direction $v$ by gradient descent so that `patch_subspace(clean, corrupt, v)` at that layer and position maximises the logit difference. Check recovery on fresh prompts.
3. Split $v$ into its component in the span of the activations' top principal components over your prompts (where the activations vary) and the rest. Patch along each part alone, using the same function. Which part carries the effect?
4. Compare with a direction chosen independently of patch recovery, such as the difference of means between the two names' activations.

What would count as the illusion? What would count as a real mechanism?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Many neurons, many layers, many prompts

Part 2 searched 3,072 neurons in one layer. Search all 36,864 neurons across 12 layers on the same prompts and the largest $|d|$ can only stay the same or increase. What happens to the null's 95th percentile as the number of candidates grows?
Compare a Bonferroni correction (divide 0.05 by the number of candidates) with the permutation null for the maximum, on this data, and decide which is stricter. 0.7 Foundations Toolkit, Part 5, builds both.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further reading

- Hewitt and Liang, [Designing and Interpreting Probes with Control Tasks](https://arxiv.org/abs/1909.03368) (2019): selectivity.
- Voita and Titov, [Information-Theoretic Probing with Minimum Description Length](https://aclanthology.org/2020.emnlp-main.14/) (2020): the online code.
- Makelov, Lange and Nanda, [Is This the Subspace You Are Looking For?](https://arxiv.org/abs/2311.17030) (2023): the subspace-patching illusion.
- Lones, [How to avoid machine learning pitfalls: a guide for academic researchers](https://arxiv.org/abs/2108.02497) (2021): a checklist for the whole pipeline, to hold next to the five checks of this section.
- Next: [10.2 *Replicate and Critique a Fresh Claim*](../../../chapter10_capstone_research_sprint/exercises/part2_replicate_critique_fresh_claim/10.2_Replicate_and_Critique_a_Fresh_Claim_exercises.ipynb) takes these checks to a claim you haven't seen, in an afternoon.
'''
