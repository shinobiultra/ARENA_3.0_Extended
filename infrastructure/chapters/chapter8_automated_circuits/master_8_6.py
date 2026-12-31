# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {'title': 'Where the plural goes', 'icon': '1-circle-fill', 'subtitle': ''},
    {'title': 'What is written there', 'icon': '2-circle-fill', 'subtitle': ''},
    {'title': 'Every node at once', 'icon': '3-circle-fill', 'subtitle': ''},
    {'title': 'SHIFT', 'icon': '4-circle-fill', 'subtitle': ''},
    {'title': 'Held-out Quiz', 'icon': 'bullseye', 'subtitle': ''},
    {'title': 'Bonus', 'icon': 'star', 'subtitle': ''},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [8.6] Sparse Feature Circuits and SHIFT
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
> The keys to the cabinet ___

GPT-2 Small continues with " are", not " is". But the last word it read is "cabinet", and one cabinet *is*. The plural
sits three words back, on "keys". Only the last token's residual stream is turned into the next word, so the plural
must get there somehow. How does it travel?

- **It jumps.** An attention head at "cabinet" looks straight back at "keys" and fetches the plural.
- **It walks.** The plural is first copied onto a word in between, such as "to". That word has no singular or plural of
  its own, but the last token can read it there.
- **It has no address.** It is spread over so many places and so many features that you can't point at any of them.

You'll find out by changing one token at one layer, and then one feature at a time. We use GPT-2 Small and the sparse
autoencoders (SAEs) from Chapter 6 that were trained on its residual stream. Then we'll scale up, from a few features
that you can read to a graph over every feature in the model. That is the method of Marks et al., *Sparse Feature
Circuits* (2024). They used Pythia-70M with SAEs on attention, MLP and residual outputs. We only use residual-stream
SAEs.

A list of features with their effects is useful beyond grammar. In the last part, a classifier has learned a shortcut
from biased data, and you'll remove the shortcut by reading features and deciding which ones have to go.

**In this section you will:**

- patch GPT-2 one token and one layer at a time, and draw the route that the plural takes;
- split a residual stream into SAE features and an error term, and measure each feature's effect exactly;
- write a few features into a sentence with a singular subject, and compare with four controls;
- choose nouns that separate rival explanations of what a feature means;
- score every feature in the model with gradients, keep the best ones as a graph, and check what the graph's score is worth;
- choose features to remove from a classifier (SHIFT), and measure the effect on each group.

**Prerequisites:** [6.1] SAE Variants and [8.2] Attribution Patching and EAP.

The upstream lesson [1.4.2] SAE Circuits builds a similar graph with its own code, and is worth doing first.

**Setup:** you need a CUDA GPU with 12 GB of memory. A full run takes about 3 minutes and uses 7 GB.
The first run downloads about 2 GB for GPT-2 Small, the 12 residual SAEs (1.7 GB) and a Bias in Bios slice (96 MB).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Where the plural goes

Two sentences that differ in one letter, and a map of where that difference matters.

> ##### Learning Objectives
>
> - Implement a patching map over layers and tokens, and read a route from it
> - Explain why the shares of two places can add up to more than the whole

### 2️⃣ What is written there

You open that token with an SAE, and test features one by one and then together.

> ##### Learning Objectives
>
> - Split a residual stream into SAE features and an error node that add up to it exactly
> - Measure each feature's effect with an exact patch, choosing on some nouns and testing on others
> - Build a rescue experiment with its controls: random features, another word, other sentences
> - Design a test that separates "plural" from simpler labels such as "the last word ended in s"

### 3️⃣ Every node at once

One token at one layer took dozens of patches. For the whole model we need gradients, and a way to test the result.

> ##### Learning Objectives
>
> - Score every feature and error node with integrated gradients, and compare the scores with exact patches
> - Run GPT-2 with only a graph's nodes free, and compare with random graphs of the same size
> - Check whether a faithfulness score describes a working model

### 4️⃣ SHIFT

Can you remove a shortcut from a classifier by reading its features?

> ##### Learning Objectives
>
> - Train a probe on a gender-confounded training set and measure its worst-group accuracy
> - Attribute the probe to SAE features, read the top ones and choose the ones about gender yourself
> - Ablate them, retrain, and compare with same-size sets of ranked and random features

### 🎯 Held-out Quiz

Predict what happens with other verbs, another kind of sentence and a shorter list of features.

> ##### Learning Objectives
>
> - Use a measured result to justify each prediction
> - Check which conclusions survive a change of setting

### ☆ Bonus

Open questions about the route, the graph and other dictionaries.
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

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
from IPython.display import display

chapter = "chapter8_automated_circuits"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / "part6_sparse_feature_circuits"
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))

import part6_sparse_feature_circuits.tests as tests
import part6_sparse_feature_circuits.utils as utils

MAIN = __name__ == "__main__"
device = "cuda" if t.cuda.is_available() else "cpu"
t.manual_seed(0)
print(f"torch={t.__version__} | device={device}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Where the plural goes
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Every example is a pair of sentences that differ only in the number of the subject:

| | plural | singular |
|---|---|---|
| prompt | The keys to the cabinet | The key to the cabinet |
| better next word | ` are` | ` is` |

Our **metric** is $m = \text{logit}(\text{" are"}) - \text{logit}(\text{" is"})$ at the last token. Above zero, GPT-2
prefers " are". The last three words are identical in both sentences, so everything GPT-2 knows about the number
starts at the second word.

We'll search on one set of nouns and test on another. `utils.DISCOVERY_NOUNS` and `utils.HELDOUT_NOUNS` have 20 nouns
each, half things and half people, and share none. Let's look at one pair first, then at all of them.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    model = utils.load_gpt2(device)
    are_id, is_id = utils.token_id(model, " are"), utils.token_id(model, " is")

    def metric_fn(logits):
        return utils.agreement_metric(logits, are_id, is_id)

    for text in ("The keys to the cabinet", "The key to the cabinet"):
        with t.no_grad():
            probs = model(text)[0, -1].softmax(-1)
        top = ", ".join(f"{model.to_string(i)!r} {probs[i]:.1%}" for i in probs.topk(5).indices)
        print(f"{text!r}: are {probs[are_id]:.1%}, is {probs[is_id]:.1%}   (top 5: {top})")

    N_PAIRS = 100
    find_plural, find_singular = utils.agreement_prompts(model, utils.DISCOVERY_NOUNS, n=N_PAIRS, seed=0)
    test_plural, test_singular = utils.agreement_prompts(model, utils.HELDOUT_NOUNS, n=N_PAIRS, seed=1)
    for name, plural, singular in (
        ("discovery", find_plural, find_singular),
        ("held-out", test_plural, test_singular),
    ):
        with t.no_grad():
            m_p, m_s = metric_fn(model(plural)), metric_fn(model(singular))
        print(
            f"{name:9s} pairs: mean metric {m_p.mean():+.2f} after a plural subject (above 0 on {(m_p > 0).float().mean():.0%}), "
            f"{m_s.mean():+.2f} after a singular one (below 0 on {(m_s < 0).float().mean():.0%})"
        )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
GPT-2 gets agreement right on nearly every pair. The distance between the two means is the **gap** we want to explain.

To find where the number is at each moment, we take the *singular* sentence and give it one thing from the *plural*
sentence: the residual stream at one token, before one block. If GPT-2 now says " are", the plural was sitting there.
Because the singular run is broken on purpose and we repair one place, we'll call this a **rescue**. (In [8.1] this
was patching from the clean into the corrupt run.) We report the **recovered share** of the gap:

$$\text{share} = \frac{\bar m_{\text{patched}} - \bar m_{\text{singular}}}{\bar m_{\text{plural}} - \bar m_{\text{singular}}}$$

A share of 0 means the patch did nothing. A share of 1 means the singular sentence now acts like the plural one.

Two helpers do the plumbing. `utils.resid_cache(model, tokens)` returns the residual stream before every block as a
dictionary `{layer: (batch, seq, d_model)}`. `metric_from(resid, layer)` below takes such a tensor, runs the rest of
GPT-2 from that layer on, and returns the metric for each prompt.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def recovered_share(m_patched: t.Tensor, m_plural: t.Tensor, m_singular: t.Tensor) -> float:
    """Share of the plural-minus-singular gap in the mean metric that a patched singular run gets back."""
    return ((m_patched.mean() - m_singular.mean()) / (m_plural.mean() - m_singular.mean())).item()


if MAIN:

    @t.no_grad()
    def metric_from(resid: t.Tensor, layer: int) -> t.Tensor:
        """Continue GPT-2 from `resid`, the residual stream before block `layer`. Returns the metric per prompt."""
        return metric_fn(utils.logits_from(model, resid, layer))

    find_plural_resid = utils.resid_cache(model, find_plural)
    find_singular_resid = utils.resid_cache(model, find_singular)
    print(f"{len(find_plural_resid)} layers, each {tuple(find_plural_resid[0].shape)}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `rescue_map`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return a `(layers, seq)` tensor. Entry `(layer, position)` is the recovered share when the singular run gets the plural
run's residual stream at that one position, before that one block, for every prompt in the batch.

`plural_resid` and `singular_resid` are dictionaries like the ones above, and `metric_from(resid, layer)` returns one
number per prompt. Don't change the cached tensors: every cell of the map must start from an untouched singular run.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def rescue_map(metric_from, plural_resid: dict[int, t.Tensor], singular_resid: dict[int, t.Tensor]) -> t.Tensor:
    """Recovered share for each (layer, position) when only that residual vector comes from the plural run."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    m_plural, m_singular = metric_from(plural_resid[0], 0), metric_from(singular_resid[0], 0)
    shares = t.zeros(len(singular_resid), singular_resid[0].shape[1])
    for layer in range(shares.shape[0]):
        for position in range(shares.shape[1]):
            patched = singular_resid[layer].clone()
            patched[:, position] = plural_resid[layer][:, position]
            shares[layer, position] = recovered_share(metric_from(patched, layer), m_plural, m_singular)
    return shares
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_rescue_map(rescue_map)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Two loops. What do you have to copy before you write into it? And which run gives you the values that stay?
</details>

**Make a prediction first:** in the picture below, each row is a layer and each column a token. At layer 0 only the
noun's cell can be bright, and at the end only the last token's cell can be. Where will it be bright in layers 4 to 7?
Look back at the three stories in the introduction. Which picture would each of them give?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    route = rescue_map(metric_from, find_plural_resid, find_singular_resid)
    token_names = ["The", "key(s)", "to, near, ...", "the", "cabinet, ..."]
    fig = utils.plot_token_map(
        route[:, 1:], token_names, title=f'Rescue of "The key to the cabinet" (mean of {N_PAIRS} sentences)'
    )
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/rescue_map.png" width="620">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Which of the three stories fits? And how can two cells in one row add up to more than 1?

<details>
<summary>Answer</summary>

The plural **walks**, and it leaves a copy behind.

- Before blocks 0 to 2 the number is on the noun and nowhere else.
- Before block 5 the word after the noun brings back 0.58 of the gap. That word is the same in both sentences: it's "to"
  after "keys" and "to" after "key". But its vector now says which noun came before it. The next word, "the", never gets
  above 0.07.
- From block 8 on, the last token has it.

If the plural only jumped, the third column would stay dark in every row. If it had no address, no single cell in rows 4
to 7 would be bright.

The jump isn't ruled out completely. The noun's own cell stays at 0.4 to 0.5 until block 8, so some of the plural may
still come straight from there.

**More than 1 in a row:** every cell is its own experiment. The two places hold copies of the same fact, so each brings
back a part that the other one could bring back too. Before block 5 the noun gives 0.51 and the next word 0.58. Patch
both cells at once and see what you get: we measured 0.97 on the held-out nouns, not 1.09.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Does this only happen with "to"? Write your own pair of sentences below. They must have the same number of tokens and
differ in one noun. Try a longer sentence, put a comma after the noun, or start with "I think". Where does the plural
stop on its way?

A single pair is noisier than the average over 100 pairs, but the route is usually easy to see.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    my_plural = "The dogs on the old wooden bridge"
    my_singular = "The dog on the old wooden bridge"

    mine = [model.to_tokens(text) for text in (my_plural, my_singular)]
    assert mine[0].shape == mine[1].shape, f"different lengths: {mine[0].shape[1]} and {mine[1].shape[1]} tokens"
    my_route = rescue_map(metric_from, *[utils.resid_cache(model, tokens) for tokens in mine])
    my_names = [model.to_string(token) for token in mine[1][0, 1:]]
    fig = utils.plot_token_map(my_route[:, 1:], my_names, title=f'Rescue of "{my_singular}"')
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/rescue_map_own.png" width="620">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- GPT-2 agrees with the subject on 99% to 100% of our sentences. The gap between a plural and a singular subject is about
  8 logits.
- Before block 5, one vector on the word after the noun brings back **0.58** of that gap, although the word itself is the
  same in both sentences. One word further the patch brings back 0.04.
- Before block 8 the last token brings back 0.62, before block 11 it is 0.97.
- The shares in a row aren't parts of a whole. Two copies of the same fact each get credit for it.
- The map shows where the plural is, and that GPT-2 uses it from there. It doesn't show which attention heads moved it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ What is written there
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Something on the word after the noun makes GPT-2 say " are". So far it is a vector of 768 numbers. To read it, we use
the SAE trained on the residual stream before that block.

An SAE writes a residual vector $x$ as a sum of a few **features** out of a dictionary of 24,576:

$$x = \sum_i f_i(x)\, W_{dec,i} + b_{dec} + \varepsilon$$

Here $f_i(x) \ge 0$ says how strongly feature $i$ is on, and the row $W_{dec,i}$ is the direction it writes. The last
term $\varepsilon$ is what the SAE fails to reconstruct. We keep it as one more node, the **error node**. With it the
sum is exact, and without it we would silently hide whatever the SAE misses.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `sae_nodes_with_error`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Return the SAE's feature activations `sae.encode(resid)` and the error node `resid - sae.decode(features)`. They must
add back to the residual exactly: `sae.decode(features) + error == resid`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def sae_nodes_with_error(sae, resid: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    """Split `resid` (batch, seq, d_model) into SAE features (batch, seq, d_sae) and an error node like `resid`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    features = sae.encode(resid)
    error = resid - sae.decode(features)
    return features, error
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_sae_nodes_with_error(sae_nodes_with_error)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

What do you get if you decode the features again? What is missing compared with the input?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now open the word after the noun at layer 5, where its cell in the map was brightest. The next cell rescues the singular
sentence three times at that one token: with everything, with only the features, and with only the error node.

From here on, `STOP_LAYER` and `STOP_POSITION` name this place, and the results are on **held-out nouns**.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    STOP_LAYER, STOP_POSITION = 5, 2 + 1  # block 5, the token after the noun (0 is the start token)
    saes = utils.load_saes(device)
    sae = saes[STOP_LAYER]
    test_plural_resid = utils.resid_cache(model, test_plural)
    test_singular_resid = utils.resid_cache(model, test_singular)
    m_plural = metric_from(test_plural_resid[0], 0)
    m_singular = metric_from(test_singular_resid[0], 0)

    f_plural, e_plural = sae_nodes_with_error(sae, test_plural_resid[STOP_LAYER][:, STOP_POSITION])
    f_singular, e_singular = sae_nodes_with_error(sae, test_singular_resid[STOP_LAYER][:, STOP_POSITION])
    pushes = {
        "the whole token": test_plural_resid[STOP_LAYER][:, STOP_POSITION] - test_singular_resid[STOP_LAYER][:, STOP_POSITION],
        "its features": (f_plural - f_singular) @ sae.W_dec,
        "its error node": e_plural - e_singular,
    }
    parts = {}
    for name, push in pushes.items():
        patched = test_singular_resid[STOP_LAYER].clone()
        patched[:, STOP_POSITION] += push
        m = metric_from(patched, STOP_LAYER)
        parts[name] = recovered_share(m, m_plural, m_singular)
        print(f"{name:16s} recovered share {parts[name]:.2f}, GPT-2 now prefers ' are' on {(m > 0).float().mean():.0%} of the singular sentences")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>What does this tell you?</summary>

The features do nearly all of the work: 0.57 of the 0.61 that the whole word brings back. The error node alone brings back
0.03 and doesn't flip a single sentence. So at this place we lose little by reading features only. Remember that number
for the error node, you'll need it in Part 3.
</details>

Next we test single features. A feature that is equally strong in both sentences can't carry the number, so we only
look at features that differ on at least 30% of the discovery pairs.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `single_feature_rescues`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

For each feature in `candidates`, set that one feature at `position` in the singular run to its value in the plural
run, and leave everything else alone. Return the recovered shares, one per candidate.

Setting feature $i$ to a new value moves the residual stream along one direction:
$x \leftarrow x + (f_i^{\text{plural}} - f_i^{\text{singular}})\, W_{dec,i}$. Each prompt has its own difference.

`plural_resid` and `singular_resid` are now single tensors `(batch, seq, d_model)` at `layer`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def single_feature_rescues(metric_from, sae, plural_resid, singular_resid, layer, position, candidates) -> t.Tensor:
    """Recovered share for each candidate feature when only that feature gets its plural-run value at `position`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    m_plural, m_singular = metric_from(plural_resid, layer), metric_from(singular_resid, layer)
    delta = sae.encode(plural_resid[:, position]) - sae.encode(singular_resid[:, position])
    shares = []
    for feature in candidates.tolist():
        patched = singular_resid.clone()
        patched[:, position] += delta[:, feature, None] * sae.W_dec[feature]
        shares.append(recovered_share(metric_from(patched, layer), m_plural, m_singular))
    return t.tensor(shares)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_single_feature_rescues(single_feature_rescues)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

You can encode once, outside the loop. The difference for one feature has shape `(batch,)`. How do you turn it into a
push of shape `(batch, d_model)`?
</details>

The next cell runs your function on the discovery nouns and sorts the features. To get a first idea of what each one
does, it also prints the words whose logits the feature's direction raises most, if you read it straight through the
unembedding.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    find_plural_f = sae.encode(find_plural_resid[STOP_LAYER][:, STOP_POSITION])
    find_singular_f = sae.encode(find_singular_resid[STOP_LAYER][:, STOP_POSITION])
    changed = ((find_plural_f - find_singular_f).abs() > 1e-3).float().mean(0)
    candidates = (changed > 0.3).nonzero().squeeze(1)
    solo = single_feature_rescues(
        metric_from,
        sae,
        find_plural_resid[STOP_LAYER],
        find_singular_resid[STOP_LAYER],
        STOP_LAYER,
        STOP_POSITION,
        candidates,
    )
    order = solo.argsort(descending=True)
    ranked = candidates[order.to(device)]
    print(f"{len(candidates)} of {sae.cfg.d_sae} features differ on more than 30% of the discovery pairs")
    rows = []
    for feature, share in list(zip(ranked.tolist(), solo[order].tolist()))[:10]:
        words = (sae.W_dec[feature] @ model.W_U).topk(5).indices
        rows.append(
            {
                "feature": feature,
                "share alone": round(share, 3),
                "mean, plural": round(find_plural_f[:, feature].mean().item(), 1),
                "mean, singular": round(find_singular_f[:, feature].mean().item(), 1),
                "raises these words": " ".join(repr(model.to_string(word)) for word in words),
            }
        )
    with pd.option_context("display.max_colwidth", 90, "display.width", 160):
        display(pd.DataFrame(rows).set_index("feature"))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The best single feature gives back only a small part of what the whole token does. Is that because the number is
spread over hundreds of features, or because a handful have to act together?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - build the rescue and its controls

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

This is the experiment that decides. Take the first `k` features of `ranked` and give the singular run their plural
values, all at once, at `position`. Then ask what else could have produced the same number, and run that too. Return a
dictionary of recovered shares with these five entries.

- `"top features"`: the rescue itself.
- `"one word later"`: the **same push** (the same vectors, one per prompt), added at `position + 1` instead. If any word
  between the noun and the verb would do, this works just as well.
- `"random features"`: a **list** of `draws` shares. Each draw takes `k` features from all of `ranked`, without
  repetition, and gives them their plural values at `position`. Use
  `t.randperm(len(ranked), generator=generator)[:k]` for each draw.
- `"other singular"`: give the same top `k` features the values they have in **another singular sentence** with a
  different noun. Row `i` gets its values from row `donor[i]`. Editing features is not a rescue by itself, so this
  should fail.
- `"other plural"`: the same, but the values come from another **plural** sentence, row `donor[i]`. This is not a
  control. It asks whether the features say "keys" or just "more than one".

In all five the push is the new values minus the values in the singular run, times the decoder rows.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def rescue_with_controls(
    metric_from, sae, plural_resid, singular_resid, layer, position, ranked, k, donor, generator, draws=20
) -> dict:
    """Recovered shares when `k` features at `position` are given new values in the singular run, and four variants."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    m_plural, m_singular = metric_from(plural_resid, layer), metric_from(singular_resid, layer)
    f_plural = sae.encode(plural_resid[:, position])
    f_singular = sae.encode(singular_resid[:, position])

    def share(new_values, ids, where):
        patched = singular_resid.clone()
        patched[:, where] += (new_values - f_singular)[:, ids] @ sae.W_dec[ids]
        return recovered_share(metric_from(patched, layer), m_plural, m_singular)

    top = ranked[:k]
    shuffles = [t.randperm(len(ranked), generator=generator)[:k].to(ranked.device) for _ in range(draws)]
    return {
        "top features": share(f_plural, top, position),
        "one word later": share(f_plural, top, position + 1),
        "random features": [share(f_plural, ranked[shuffle], position) for shuffle in shuffles],
        "other singular": share(f_singular[donor], top, position),
        "other plural": share(f_plural[donor], top, position),
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_rescue_with_controls(rescue_with_controls)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1</summary>

All five are the same operation with different ingredients. Which three things change from one to the next? Write a small
inner function with those three as arguments.
</details>

<details>
<summary>Hint 2</summary>

For the two donor rows, index the feature activations with `donor` along the batch. What do you subtract, the donor's
singular values or the row's own?
</details>

**Make a prediction first:** the whole token gave back the share you printed above. How much of that will the ten best
features give back on nouns they were not chosen on: a tenth, about half, or nearly all? And which of the four variants
do you expect to come closest to them?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    donor = (t.arange(N_PAIRS, device=device) + 7) % N_PAIRS  # seven rows on: always a different noun
    generator = t.Generator().manual_seed(0)
    sizes_k = [1, 2, 3, 5, 10, 20, len(ranked)]
    rescues = {
        k: rescue_with_controls(
            metric_from,
            sae,
            test_plural_resid[STOP_LAYER],
            test_singular_resid[STOP_LAYER],
            STOP_LAYER,
            STOP_POSITION,
            ranked,
            k,
            donor,
            generator,
        )
        for k in sizes_k
    }
    table = pd.DataFrame(rescues).T
    table["random features"] = [np.mean(values) for values in table["random features"]]
    display(table.astype(float).round(3).rename_axis("k"))
    draws_10 = rescues[10]["random features"]
    print(f"20 random sets of ten: {min(draws_10):.3f} to {max(draws_10):.3f}")
    fig = utils.plot_rescues(rescues, whole_token=parts["the whole token"], error_node=parts["its error node"])
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/feature_rescue.png" width="820">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Which rivals does this figure rule out, and what does the orange line add?

<details>
<summary>Answer</summary>

Ten of the 24,576 features bring back 0.36 of the gap. The whole word brings back 0.61, so they account for more than half
of what it carries. The best single feature gives 0.06, so no single SAE feature is the "plural switch". More isn't always
better: 20 features score slightly below 10 (0.35 against 0.36), so the next ten in the ranking add nothing here.

- **"Any push of this kind would do it."** No. Ten random features from the same 45 bring back 0.05 on average. The grey
  band is wide, up to 0.27, because the best features are in the same urn, and some draws catch a few of them. None of the
  20 draws reaches 0.36.
- **"The push works wherever you put it."** No. On the next word, "the", the same push gives 0.05.
- **"The features store the noun, not the number."** No, and that is the orange line. It writes the values from a
  *different* plural noun, and nothing is lost: 0.36 again. Values from a different *singular* noun give 0.00. So
  "teachers" can lend its plural to "key".

It is also not a complete account. Even all 45 features together (0.47) stay below the whole word.

**There is a simpler story.** We ran a separate check outside this notebook. Take the plural residual minus the singular
one at this word, average it over the discovery pairs, and add that one vector to every held-out singular sentence. It
brings back **0.59**, almost as much as the whole word. The same vector one word later gives 0.10, and a random vector of the
same length gives 0.00. So nearly all of the plural that GPT-2 uses at this word lies along *one direction*. The SAE
has no single feature for it and spreads it over many. That it takes ten features and more says something about the
dictionary, not about GPT-2.
</details>

A mean over 100 sentences can hide a lot. The next cell takes one noun and shows all six prepositions. It never changes
"key" and it never changes "cabinet". It only writes on the word between them.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    strength = 1.0  # play with this: what do you expect from 2.0, and from 4.0?

    rows = {}
    for preposition in utils.PREPOSITIONS:
        one_plural, one_singular = [
            utils.resid_cache(model, model.to_tokens(f"The {noun} {preposition} the cabinet"))[STOP_LAYER]
            for noun in ("keys", "key")
        ]
        change = sae.encode(one_plural[:, STOP_POSITION]) - sae.encode(one_singular[:, STOP_POSITION])
        with_ten, with_whole = one_singular.clone(), one_singular.clone()
        with_ten[:, STOP_POSITION] += strength * change[:, ranked[:10]] @ sae.W_dec[ranked[:10]]
        with_whole[:, STOP_POSITION] = one_plural[:, STOP_POSITION]
        rows[f"The key {preposition} the cabinet"] = {
            "untouched": metric_from(one_singular, STOP_LAYER).item(),
            "ten features written": metric_from(with_ten, STOP_LAYER).item(),
            "whole word written": metric_from(with_whole, STOP_LAYER).item(),
            '"The keys ..."': metric_from(one_plural, STOP_LAYER).item(),
        }
    print("logit(' are') - logit(' is'). Above 0, GPT-2 prefers ' are'.")
    display(pd.DataFrame(rows).T.round(2))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>How should I read this table?</summary>

The ten features raise the metric in all six rows, and in none of them do they get it above 0. The whole word does that
in four of the six. The size also varies a lot: the ten features add 0.4 after "to" and 2.3 after "from". So 0.36 is a
real average, but not a law for each sentence.

With a strength of 2 every row moves further, but still none gets above 0. On the 100 held-out sentences we measured a
share of 0.36 at the natural strength, 0.49 at twice that, and 0.29 at four times. A very large push takes the word
to a place that GPT-2 never saw in training. "More of the feature" then stops meaning "more plural".
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - choose nouns that could prove you wrong

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

You might now say: "these features, on a word like 'near', mean *the noun before me is plural*". But all our plural nouns end in
-s, and all our singular ones don't. Three simpler labels fit just as well.

1. **Spelling:** the previous word ended in "s".
2. **Two pieces:** the previous word is a longer form of a common word.
3. **These nouns:** the features know the nouns we searched with.

Fill the two lists with nouns for which these labels and "plural" disagree. For each list, write down what every label
predicts before you run the cell. Each noun must be a single GPT-2 token, and the cell tells you if one isn't.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
plural_no_s: list[str] = []  # plural nouns that don't end in "s"
singular_with_s: list[str] = []  # singular nouns that do end in "s"
# END EXERCISE
# SOLUTION
plural_no_s: list[str] = ["men", "women", "children", "people", "feet", "teeth", "mice", "police", "cattle"]
singular_with_s: list[str] = ["bus", "boss", "glass", "class", "gas", "virus", "lens", "dress", "actress"]
# END SOLUTION

# HIDE
if MAIN:
    tests.test_noun_lists(plural_no_s, singular_with_s, lambda word: utils.is_one_token(model, word))
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

English has old plurals that change a vowel or add "-en", and words that are always plural. For the other list, think of
words that end in "-ss" or "-us".
</details>

The cell puts each noun into "The ___ to the garden" (and the same with our five other prepositions), and reads the five
best features **on the word after the noun**. The noun itself is not measured.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    ordinary = ["keys", "teachers", "key", "teacher"]
    nouns = ordinary[:2] + plural_no_s + ordinary[2:] + singular_with_s
    readout, verdicts = [], []
    for noun in nouns:
        tokens = model.to_tokens([f"The {noun} {preposition} the garden" for preposition in utils.PREPOSITIONS])
        resid = utils.resid_cache(model, tokens)[STOP_LAYER]
        readout.append(sae.encode(resid[:, STOP_POSITION])[:, ranked[:5]].mean(0).cpu())
        verdicts.append(metric_from(resid, STOP_LAYER).mean().item())
    fig = utils.plot_noun_test(
        t.stack(readout), verdicts, nouns, ranked[:5].tolist(), n_plural=2 + len(plural_no_s)
    )
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/noun_test.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Which labels survive? Do all five features mean the same thing?

<details>
<summary>Answer</summary>

- **Spelling fails, twice.** Features 15669 and 3867 are on after "men", "teeth" and "cattle", which have no "s", and
  exactly 0 after "bus", "boss" and "glass".
- **"A longer form of a common word" fails too.** "feet" isn't longer than "foot", and "police" isn't a form of another
  word.
- **"These nouns" fails**, because none of the new nouns was used in the search.
- **"The noun is plural"** survives for 15669, 3867 and 4083. (4083 is weak after "police".)

The other two features tell another story. 12444 is strong after "teachers" and "police" and almost silent after "keys",
"feet" and "cattle", so it looks more like *several people*. 19817 is strongest after singular nouns, but it's also on after
"people" and "men", and no simple label fits. It is in the top five because it is **lower** in the plural sentences: our
push turned it down. "Helps to say 'are'" and "means plural" are different things.

Compare this with the word lists in your table. Nothing in "uties, hooting, converge" would have told you that 15669 is
about plural nouns.
</details>

## Summary of 2️⃣

- On the word after the noun, the features bring back **0.57** of the gap and the error node 0.03.
- Ten features, chosen on other nouns, bring back **0.36**. Ten random ones from the same 45 give 0.05 on average (highest
  draw 0.27), and the same push one word later gives 0.05.
- In a separate check, one fixed vector, the mean plural-minus-singular difference, brought back **0.59**. The plural here is
  close to a single direction, and the SAE spreads it over many features.
- The values can come from another plural noun (0.36), but not from another singular one (0.00). What the ten features
  write is the number, not the noun.
- Three of the five best features follow "the noun is plural" for "men" and "teeth" as well as for "keys", and stay off for
  "bus" and "glass". The other two mean something else.
- Ten features never turned "The key ... the cabinet" into an " are" sentence. They carry a good part of the message, not
  all of it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Every node at once
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
You found ten features by patching about fifty, at one token and one layer. The whole graph has 24,576 features and an
error node at each of 5 tokens and 12 layers: about 1.5 million nodes. Patching each one exactly would take days.

[8.2] gave us the way out: estimate the effect of a patch with a gradient. For a node, multiply its
plural-minus-singular difference by the gradient of the metric with respect to that node. A feature moves the residual
stream along its decoder row, so its gradient is $\nabla_x m \cdot W_{dec,i}$. The error node's gradient is $\nabla_x m$
itself. One backward pass scores every node at once.

A gradient at a single point can be far off, because GPT-2 isn't linear. As in EAP-IG, we average it over a path. We
start at the singular sentence, move its word embeddings step by step to the plural ones, and average the gradients at
ten points on the way (**integrated gradients**, IG).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `layer_node_scores`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

For one layer, given the plural and singular residuals and `grad`, the gradient of the metric with respect to this
layer's residual (all of shape `(batch, seq, d_model)`), return

- `feature_scores` of shape `(seq, d_sae)`: for each position and feature,
  $(f_i^{\text{plural}} - f_i^{\text{singular}})\,(\text{grad}\cdot W_{dec,i})$ averaged over the batch;
- `error_scores` of shape `(seq,)`: $(\varepsilon^{\text{plural}} - \varepsilon^{\text{singular}})\cdot\text{grad}$,
  averaged over the batch.

The test checks a property that must hold. At each position the scores sum to the batch mean of
$(x^{\text{plural}} - x^{\text{singular}})\cdot\text{grad}$, because features and error add up to the residual exactly.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def layer_node_scores(sae, plural_resid: t.Tensor, singular_resid: t.Tensor, grad: t.Tensor):
    """Attribution score of every feature (seq, d_sae) and error node (seq,) at one layer."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    f_plural, e_plural = sae_nodes_with_error(sae, plural_resid)
    f_singular, e_singular = sae_nodes_with_error(sae, singular_resid)
    feature_scores = ((f_plural - f_singular) * (grad @ sae.W_dec.T)).mean(0)
    error_scores = ((e_plural - e_singular) * grad).sum(-1).mean(0)
    return feature_scores, error_scores
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_layer_node_scores(layer_node_scores)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Which axis do you contract to project the residual gradient onto all the decoder rows? Keep the batch dimension
until after multiplying by each prompt's own change in activation.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next cell is given. It runs the model with the embeddings moved a fraction $\alpha$ of the way from singular to
plural, collects the gradient of $m$ at every layer, averages over the midpoints of 10 steps, and scores every layer
with your `layer_node_scores`. Then it adds up the scores at each token, so that you can compare them with your
rescue map from Part 1.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def ig_node_scores(model, saes, plural_tokens, singular_tokens, metric_fn, steps: int = 10):
    """Node changes times path-averaged gradients: a list of feature scores by layer, and error scores (layers, seq)."""
    grads = None
    for k in range(steps):
        step_grads = utils.resid_gradients_at(model, plural_tokens, singular_tokens, (k + 0.5) / steps, metric_fn)
        grads = step_grads if grads is None else {layer: grads[layer] + step_grads[layer] for layer in grads}
    plural = utils.resid_cache(model, plural_tokens)
    singular = utils.resid_cache(model, singular_tokens)
    feature_scores, error_scores = [], []
    for layer, sae in enumerate(saes):
        f_scores, e_scores = layer_node_scores(sae, plural[layer], singular[layer], grads[layer] / steps)
        feature_scores.append(f_scores)
        error_scores.append(e_scores)
    return feature_scores, t.stack(error_scores)


if MAIN:
    feature_scores, error_scores = ig_node_scores(model, saes, find_plural, find_singular, metric_fn)
    find_gap = (metric_from(find_plural_resid[0], 0) - metric_from(find_singular_resid[0], 0)).mean().item()
    by_token = t.stack([scores.sum(-1) for scores in feature_scores]).cpu()
    n_scored = sum(int((scores != 0).sum()) for scores in feature_scores)
    print(f"measured gap on the discovery pairs: {find_gap:.2f}. {n_scored} features have a score that isn't exactly 0")
    fig = utils.plot_score_maps(by_token[:, 1:] / find_gap, error_scores[:, 1:].cpu() / find_gap, token_names)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/score_maps.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Does the gradient find the same route as your patches? And where are the error nodes largest?

<details>
<summary>Answer</summary>

It finds the same route: the noun first, then the word after it in rows 5 to 7, then the last token from row 8. That took
ten backward passes and not a single patch.

The error nodes are small on the noun and on the word after it (0.05 or less). They are largest on the **last token** in
the late layers: 0.21 in row 10, next to 0.26 for all the features there.

The order carries over, the sizes don't. Before block 5 your patch gave 0.58 for the word after the noun, and the scores
there add up to 0.16. We moved the word embeddings in a straight line, so only the scores of row 0 have to add up to the
gap (with ten steps they come to 1.1). Further up, the residual stream moves along a curve.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Can you trust one score?** Now the reverse of a rescue: in the *plural* run, set one feature at one token to its
singular value, and see how far $m$ falls. We do this exactly for the 25 features with the largest absolute scores in
the whole model, and for 25 random ones with an absolute score above $10^{-3}$. Scores and patches use the same 60
discovery pairs.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    check = slice(0, 60)
    flat_scores = t.cat([s.flatten() for s in feature_scores])
    top_flat = flat_scores.abs().topk(25).indices
    active_flat = (flat_scores.abs() > 1e-3).nonzero().squeeze(1)
    generator = t.Generator().manual_seed(0)
    random_flat = active_flat[t.randperm(len(active_flat), generator=generator)[:25].to(device)]
    seq_len, d_sae = feature_scores[0].shape

    def flat_to_node(index: int) -> tuple[int, int, int]:
        layer, rest = divmod(index, seq_len * d_sae)
        position, feature = divmod(rest, d_sae)
        return layer, position, feature

    nodes_checked = [flat_to_node(i) for i in t.cat([top_flat, random_flat]).tolist()]
    exact_effects = utils.exact_node_effects(
        model, saes, find_plural[check], find_singular[check], nodes_checked, metric_fn
    )
    check_scores, _ = ig_node_scores(model, saes, find_plural[check], find_singular[check], metric_fn, steps=10)
    estimates = t.stack([check_scores[layer][position, feature] for layer, position, feature in nodes_checked]).cpu()
    pearson = np.corrcoef(estimates.numpy(), exact_effects.cpu().numpy())[0, 1]
    print(f"Pearson correlation of IG score with exact patching over {len(nodes_checked)} nodes: {pearson:.3f}")
    print(f"mean over the top 25: score {estimates[:25].mean():.2f}, exact effect {exact_effects[:25].mean():.2f}")

    fig, ax = plt.subplots(figsize=(5.2, 5), constrained_layout=True)
    ax.scatter(exact_effects.cpu()[:25], estimates[:25], color="#2a6f97", label="top 25 by score")
    ax.scatter(exact_effects.cpu()[25:], estimates[25:], color="#c8553d", label="25 random active nodes")
    ax.axline((0, 0), slope=1, color="gray", lw=1)
    ax.set(
        xlabel="exact effect of patching this one feature",
        ylabel="IG score",
        title="Node scores against exact patching",
    )
    ax.legend(frameon=False)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/node_check.png" width="500">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Most blue points lie above the line: the score promises more than the patch delivers. The next exercise asks why.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - why does the score promise too much?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

No code. Two features $a$ and $b$ feed one number $r = a + b$, and the metric is $m(r)$. Both features are 1 in the
plural run and 0 in the singular run.

1. Let $m(r) = \min(r, 1)$: one of the two copies is enough. What is the exact effect of setting only $a$ to 0 in the
   plural run? What score does $a$ get if you average the gradient along the path where **both** features go from 0 to 1
   together?
2. Now let $m(r) = r^2$. Answer the same two questions.
3. Which of the two cases looks like the blue points? Which result from Part 1 would lead you to expect that case?

<details>
<summary>Hint</summary>

On the joint path, $r = 2\alpha$ for $\alpha$ from 0 to 1. For which $\alpha$ is the slope of $\min(r, 1)$ equal to 1?
</details>

<details>
<summary>Solution</summary>

1. With only $a$ off, $r$ goes from 2 to 1 and $m$ stays at 1. The exact effect is 0. On the joint path the slope is 1
   while $2\alpha < 1$, so for half the path, and 0 afterwards. The average gradient is 0.5, and so is $a$'s score. The
   two scores add up to the full effect of 1, as they should, but each single patch does nothing.
2. With only $a$ off, $m$ goes from 4 to 1. The exact effect is 3. On the joint path the average gradient is
   $\int_0^1 2 \cdot 2\alpha\, d\alpha = 2$, so the score is 2. Here the score promises too little.
3. The first case: score above exact effect. You saw such spare copies in the map, where the noun and the word after it
   each brought back about half of the gap or more. If you take away one copy, the other one still does the job. The IG
   score shares the credit between the copies. A single patch asks what happens if just one of them is missing.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Running GPT-2 on a graph

So far we ranked nodes. A **graph** (or feature circuit) makes a stronger claim: *these nodes are enough*. To test it,
let only the graph's nodes respond to the plural, hold every other node at its singular value, and see how much of the
gap survives. This share is called the graph's **faithfulness**. It is the same ratio as our recovered share.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `restrict_to_graph`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Write the replacement for one layer. You get the **current** residual `resid` `(batch, seq, d_model)`, which already
contains the replacements made at earlier layers, and boolean masks `keep_features` `(seq, d_sae)` and `keep_error`
`(seq,)`. Return the new residual: decoded features plus error, where

- a feature in the graph has its value from `resid`, and any other feature has its value from `singular_features`;
- an error node in the graph has its value from `resid`, and any other error node its value from `singular_error`.

There is one option. If `fixed_error` is given, a kept error node takes its value from `fixed_error` instead of from
`resid`. You'll need this later.

The tests check that the full graph gives back `resid`, that the empty graph gives the singular residual, and that one
kept feature changes only its own position, along its decoder row.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def restrict_to_graph(
    sae, resid, keep_features, keep_error, singular_features, singular_error, fixed_error=None
) -> t.Tensor:
    """The layer's residual with every node outside the graph replaced by its value from the singular run."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    features, error = sae_nodes_with_error(sae, resid)
    if fixed_error is not None:
        error = fixed_error
    features = t.where(keep_features, features, singular_features)
    error = t.where(keep_error[..., None], error, singular_error)
    return sae.decode(features) + error
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_restrict_to_graph(restrict_to_graph)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Use `t.where` separately on features and errors. The error mask has one entry per position. Which dimension do
you need to add so that the mask broadcasts across both prompts and residual coordinates?
</details>

The next cell is given. `GraphRunner.run` runs GPT-2 on the plural sentences and applies your function before every
block. It returns the metric per prompt. `random_graph_like` draws a graph with the same number of features from all
features that differ between the two runs.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


class GraphRunner:
    """Runs GPT-2 on plural sentences with only a graph's nodes free. All others are held at their singular value."""

    def __init__(self, model, saes, plural_tokens, singular_tokens, metric_fn):
        self.model, self.saes, self.tokens, self.metric_fn = model, saes, plural_tokens, metric_fn
        singular, plural = utils.resid_cache(model, singular_tokens), utils.resid_cache(model, plural_tokens)
        self.singular_nodes = [sae_nodes_with_error(sae, singular[layer]) for layer, sae in enumerate(saes)]
        self.plural_errors, self.moved, self.plural_norms = [], [], []
        for layer, sae in enumerate(saes):
            features, error = sae_nodes_with_error(sae, plural[layer])
            self.plural_errors.append(error)
            self.moved.append((features - self.singular_nodes[layer][0]).abs().mean(0) > 0)
            self.plural_norms.append(plural[layer][:, 1:].norm(dim=-1).mean())
        self.nothing = [t.zeros_like(moved) for moved in self.moved]
        self.no_errors = t.zeros(len(saes), plural_tokens.shape[1], dtype=t.bool, device=plural_tokens.device)
        with t.no_grad():
            self.m_full = metric_fn(model(plural_tokens)).mean().item()
        self.m_empty = self.run(self.nothing, self.no_errors).mean().item()

    @t.inference_mode()
    def run(self, masks, error_mask, fixed_errors: bool = False) -> t.Tensor:
        """Metric per prompt. Also stores `norm_ratio`: each layer's residual norm relative to the plain plural run."""
        self.norm_ratio = []

        def hook(resid, hook):
            layer = hook.layer()
            fixed = self.plural_errors[layer] if fixed_errors else None
            nodes = self.singular_nodes[layer]
            new = restrict_to_graph(self.saes[layer], resid, masks[layer], error_mask[layer], *nodes, fixed)
            self.norm_ratio.append((new[:, 1:].double().norm(dim=-1).mean() / self.plural_norms[layer]).item())
            return new

        hooks = [(f"blocks.{layer}.hook_resid_pre", hook) for layer in range(len(self.saes))]
        return self.metric_fn(self.model.run_with_hooks(self.tokens, fwd_hooks=hooks))

    def faithfulness(self, masks, error_mask, fixed_errors: bool = False) -> float:
        """Share of the plural-minus-singular gap that the graph keeps."""
        m = self.run(masks, error_mask, fixed_errors).mean().item()
        return (m - self.m_empty) / (self.m_full - self.m_empty)


def random_graph_like(masks: list[t.Tensor], pool: list[t.Tensor], generator: t.Generator) -> list[t.Tensor]:
    """A random graph with as many features as `masks`, drawn without repetition from the features in `pool`."""
    total = sum(int(m.sum()) for m in masks)
    flat_pool = t.cat([p.flatten() for p in pool])
    in_pool = flat_pool.nonzero().squeeze(1)
    chosen = in_pool[t.randperm(len(in_pool), generator=generator)[:total].to(in_pool.device)]
    flat = t.zeros_like(flat_pool)
    flat[chosen] = True
    return [piece.reshape(m.shape) for piece, m in zip(flat.split([m.numel() for m in masks]), masks)]


def compare_graphs(runner, graph, pool, all_err, generator, draws=10, fixed_errors=False):
    """Scores for the selected features alone, for the same features with all errors, and for each random draw."""
    alone = runner.faithfulness(graph, ~all_err, fixed_errors)
    with_errors = runner.faithfulness(graph, all_err, fixed_errors)
    random_scores = [
        runner.faithfulness(random_graph_like(graph, pool, generator), all_err, fixed_errors) for _ in range(draws)
    ]
    return alone, with_errors, random_scores

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
`compare_graphs`, also in the cell above, gives three things for one graph: its score with **no** error node free, its
score with **all** error nodes free, and the scores of ten random graphs of the same size, also with all error nodes free.

**Make a prediction first:** the graph is the $k$ features with the largest absolute scores in the whole model, chosen
on the discovery nouns and tested on the held-out ones. In Part 2 the error node of the word after the noun did very
little. What will all the error nodes together recover, if no feature at all may respond?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    runner = GraphRunner(model, saes, test_plural, test_singular, metric_fn)
    all_err = t.ones_like(runner.no_errors)
    pool = runner.moved
    by_score = flat_scores.abs().argsort(descending=True, stable=True)
    sizes = [10, 30, 100, 300, 1000, 3000, 10000]

    def top_k_graph(k: int) -> list[t.Tensor]:
        """The k features with the largest absolute scores, as one mask per layer."""
        selected = t.zeros_like(flat_scores, dtype=t.bool)
        selected[by_score[:k]] = True
        return [mask.reshape(seq_len, d_sae) for mask in selected.split(seq_len * d_sae)]

    def sweep(fixed_errors: bool) -> pd.DataFrame:
        """Faithfulness for every graph size, with the error nodes either recomputed or fixed."""
        generator = t.Generator().manual_seed(0)
        rows = []
        for k in sizes:
            alone, with_errors, draws = compare_graphs(
                runner, top_k_graph(k), pool, all_err, generator, fixed_errors=fixed_errors
            )
            rows.append(
                {
                    "top-k alone": alone,
                    "top-k + errors": with_errors,
                    "random + errors": np.mean(draws),
                    "random min": min(draws),
                    "random max": max(draws),
                }
            )
        return pd.DataFrame(rows, index=pd.Index(sizes, name="k"))

    first_sweep = sweep(fixed_errors=False)
    errors_only = runner.faithfulness(runner.nothing, all_err)
    print(f"error nodes only, no features: faithfulness {errors_only:.2f}")
    display(first_sweep.round(3))
    fig = utils.plot_sweep(first_sweep, errors_only, "Faithfulness against graph size")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/faithfulness_vs_size.png" width="760">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Read this figure the usual way. With no feature at all, the error nodes bring back almost half of the gap. The 300 best
features add next to nothing to that. The conclusion seems to write itself: *half of the plural travels in the part of
GPT-2 that the SAEs miss, and the features hardly matter*.

Two things don't fit. In Part 2 the error node did almost nothing. And with 1,000 or more of the *best* features, the score
goes **down**. When two of your results disagree, look inside the runs before you believe either.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - what would a broken model score?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Faithfulness puts the singular run at 0 and the plural run at 1. It doesn't say what a model would score that has lost
the sentence completely. Work it out.

Suppose the last layer norm returns a vector of zeros for every prompt. The logits are then
$0 \cdot W_U + b_U = b_U$, the same for every sentence. Return the faithfulness of that model, given `b_U` `(d_vocab,)`,
the two token ids, and the mean metrics `m_full` (plural run) and `m_empty` (singular run).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def blank_model_score(b_U: t.Tensor, are_id: int, is_id: int, m_full: float, m_empty: float) -> float:
    """Faithfulness of a model whose final residual stream carries nothing, so that its logits are just `b_U`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    m_blank = (b_U[are_id] - b_U[is_id]).item()
    return (m_blank - m_empty) / (m_full - m_empty)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_blank_model_score(blank_model_score)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

What is this model's metric? Then use the same ratio as for any other run.
</details>

Now look inside the runs. For four graphs, the cell prints the metric of the first six sentences one by one. It also
compares the length of the residual stream before each block with its length in the plain plural run. In a healthy run
that ratio is near 1. Three of the graphs are in the figure above. `top 1000 + fixed errors` is new. It uses the option
that you built into `restrict_to_graph`: a kept error node gets its value from the plain plural run.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    blank = blank_model_score(model.b_U, are_id, is_id, runner.m_full, runner.m_empty)
    no_preference = -runner.m_empty / (runner.m_full - runner.m_empty)
    print(f"a model that only outputs its bias would score {blank:.2f}")
    print(f"a model with logit(' are') = logit(' is') would score {no_preference:.2f}\n")
    ratios = {}
    for name, graph, errors, fixed in (
        ("errors only", runner.nothing, all_err, False),
        ("top 1000 + errors", top_k_graph(1000), all_err, False),
        ("top 1000 + fixed errors", top_k_graph(1000), all_err, True),
        ("top 1000 alone", top_k_graph(1000), ~all_err, False),
    ):
        m = runner.run(graph, errors, fixed)
        ratios[name] = runner.norm_ratio
        print(f"{name:24s} first six sentences: {' '.join(f'{value:6.2f}' for value in m[:6].tolist())}")
        print(f"{'':24s} norm ratio by layer:  {' '.join(f'{value:.2g}' for value in runner.norm_ratio)}")
    fig = utils.plot_norm_ratios(ratios)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/norm_ratio.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
What happened inside the runs that let the error nodes respond? Why did neither the score nor the random graphs warn you?

<details>
<summary>Answer</summary>

The model is broken in these runs. Before block 5 the residual stream is more than a thousand times too long, and it grows
by another factor of about 2,000 with every block. At the end it is $10^{22}$ times too long. The final layer norm scales
every vector back to a normal length, so the logits look ordinary. Look at the single sentences, though: they jump around,
and a few of them are exactly −0.80. That is $b_U[\text{" are"}] - b_U[\text{" is"}]$. Here the numbers got so large that
the layer norm divides by infinity, and only the bias is left.

The cause is in how the error node was computed. It is the stream minus the SAE's reconstruction, worked out again at every
layer from a stream that is already off. Whatever is wrong goes into the error node, and from there back into the stream.
Hold the error nodes fixed and the growth stops (green line). We didn't trace why each block multiplies it by so much.

**Why the score didn't warn you.** A blank model scores 0.46, because −0.80 happens to lie halfway between −4.51 and 3.50.
So a score near one half doesn't need a working model. That "errors only" came so close to it, with 0.47, is partly chance:
of its six printed sentences only one is exactly −0.80, and the others run from −4.53 to 1.76. The proof that the run is
broken is the norm ratio, $4.7 \cdot 10^{22}$ before block 11.

**Why the random graphs didn't warn you.** They used the same error nodes and broke in the same way. A control can only
show a fault that it doesn't share.
</details>

The green line in the figure is the repair. With `fixed_errors=True` an error node keeps the value it has in the plain
plural run, so it can't grow from layer to layer. Here is the whole sweep again with that one change. Hollow points are
runs where the residual stream became more than twice as long as it should be.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    fixed_sweep = sweep(fixed_errors=True)
    fixed_errors_only = runner.faithfulness(runner.nothing, all_err, fixed_errors=True)
    healthy = {}
    for k in sizes:
        for name, errors in (("top-k alone", ~all_err), ("top-k + errors", all_err)):
            runner.run(top_k_graph(k), errors, fixed_errors=True)
            healthy.setdefault(f"norm, {name}", []).append(max(runner.norm_ratio))
    for name, values in healthy.items():
        fixed_sweep[name] = values
    print(f"fixed error nodes only, no features: faithfulness {fixed_errors_only:.2f}")
    with pd.option_context("display.float_format", "{:.3g}".format, "display.width", 160):
        display(fixed_sweep)
    fig = utils.plot_sweep(fixed_sweep, fixed_errors_only, "The same sweep with fixed error nodes", norm_limit=2.0)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/faithfulness_fixed.png" width="760">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
What can you say now about the error nodes, and about the size of the graph?

<details>
<summary>Answer</summary>

**The error nodes** alone now score 0.22, not 0.47. That isn't nothing. They hold their plural values in all 12 layers, and
the score map showed that they are largest on the last token, late in the model. So the SAEs do miss some of the plural
there, about a fifth of the gap by this measure.

**The features** matter after all. The top 10 bring the score to 0.29, the top 100 to 0.41 and the top 1,000 to 0.57.
Random graphs of the same size stay at 0.22 to 0.24. The ranking was made on other nouns.

**Two things are still missing.** Even the top 1,000 leave more than 40% of the gap unexplained. And without the error nodes
the same features bring back nothing. So the honest claim is: "these features *together with* the error nodes carry about
half of the plural". It isn't: "these features are the circuit".

**The hollow points** at 3,000 and 10,000 are broken runs again, with streams 50 and more than 10,000 times too long. Fixing
the error nodes was enough for small graphs only. Don't read a trend from those points.
</details>

## Summary of 3️⃣

- Gradient scores find the same route as your patches, and for 50 single nodes they follow the exact effects
  (correlation 0.96). The best 25 promise more than they deliver: 0.47 on average against 0.36.
- With recomputed error nodes, "errors only" scored 0.47. But the residual stream was $10^{22}$ times too long, so the
  number says nothing about GPT-2. A blank model scores 0.46, so the score alone couldn't warn you.
- With fixed error nodes the runs are healthy up to 1,000 features. Errors only: **0.22**. With the top 1,000 features:
  **0.57**. With 1,000 random ones: 0.23.
- Before you believe a faithfulness score, work out what a blank model gets, and check that the residual stream has a normal
  length.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ SHIFT
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A ranked list of features tells you what a model uses. Can it also tell you what to take away? SHIFT (Sparse
Human-Interpretable Feature Trimming) uses feature scores to remove a shortcut from a classifier. The setting is Bias in Bios: biographies labelled with a profession and a gender. We take two
professions, professor and nurse, and train a classifier on **only male professors and female nurses**, using
the dataset's binary labels. Gender predicts profession perfectly on this training slice. The classifier is a
linear probe on GPT-2's layer-8 residual stream. We average over tokens after truncating each sequence to 128
positions and excluding padding and the start token.

The test set is balanced: 250 biographies in each of the four profession-and-gender groups. The number that matters is
the accuracy on the **worst group**. A probe that reads gender will fail on female professors and male nurses.

SHIFT's steps are the ones below. (1) Attribute the probe to SAE features. (2) A human reads the top features and picks
the ones that are about the spurious attribute. (3) Ablate those features and retrain the probe on the same biased data.
Step 2 calls for judgement. Both pronouns and job titles might separate these classes. The ranking alone can't
tell you which ones you want to remove.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `train_probe`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Fit a logistic-regression probe $p(y=1) = \sigma(z\cdot w + b)$ on standardised inputs
`z = (x - x.mean(0)) / (x.std(0) + 1e-6)`. Start `w` and `b` at zero. Use full-batch Adam (`steps` updates,
300 by default, learning rate 0.05) to minimise **mean** binary cross-entropy plus $10^{-3}\sum_i w_i^2$.
Penalise only the weights on the standardised inputs. Leave the intercept unpenalised.
Return the coefficients **in the original units** so that `x @ w + b` works
on raw activations. Label 1 denotes professor.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def train_probe(x: t.Tensor, y: t.Tensor, steps: int = 300) -> tuple[t.Tensor, t.Tensor]:
    """Logistic-regression probe on raw activations: returns (w (d,), b scalar) with logit = x @ w + b."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = (x - mean) / std
    w = t.zeros(x.shape[1], device=x.device, requires_grad=True)
    b = t.zeros((), device=x.device, requires_grad=True)
    optimizer = t.optim.Adam([w, b], lr=0.05)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = t.nn.functional.binary_cross_entropy_with_logits(z @ w + b, y.float()) + 1e-3 * (w**2).sum()
        loss.backward()
        optimizer.step()
    w_raw = (w / std).detach()
    return w_raw, (b - w_raw @ mean).detach()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_train_probe(train_probe)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Expand $z\cdot w+b$ in terms of the raw input $x$. Which terms multiply $x$, and which belong in the intercept?
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    SHIFT_LAYER = 8
    train_texts, train_prof, train_gender = utils.bios_slice("train", max_per_group=1000)
    test_texts, test_prof, test_gender = utils.bios_slice("test", max_per_group=250)
    biased = ((train_prof == 1) & (train_gender == 0)) | ((train_prof == 0) & (train_gender == 1))
    biased_texts = [text for text, keep in zip(train_texts, biased.tolist()) if keep]
    sae_shift = saes[SHIFT_LAYER]
    x_train, f_train = utils.pooled_bios_activations(model, sae_shift, biased_texts, SHIFT_LAYER)
    x_test, f_test = utils.pooled_bios_activations(model, sae_shift, test_texts, SHIFT_LAYER)
    y_train, g_train = train_prof[biased].to(device), train_gender[biased].to(device)
    y_test, g_test = test_prof.to(device), test_gender.to(device)
    print(
        f"{len(biased_texts)} biased training bios (male professors, female nurses);",
        f"{len(test_texts)} balanced test bios",
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the probe sees only male professors and female nurses. On the balanced test set, what
will its accuracy be on female professors and on male nurses: near 90%, near chance, or far below chance?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ablate_and_retrain`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Remove the chosen features from the pooled residual, retrain a probe on the ablated **biased** training set, and
evaluate on the ablated **balanced** test set. Ablating feature $i$ subtracts its contribution
`f[:, i:i+1] * W_dec[i]` from `x` (the pooled feature activation times its decoder row; pooling commutes with the
linear decoder, so this removes exactly that feature's share of the average residual).

Leave the original tensors unchanged so later comparisons start from the same activations. Predict class 1 for a
strictly positive logit, and class 0 on a tie. Return a dict with three entries, using all four nonempty test groups.

- `"accuracy"` is the accuracy across all test examples.
- `"groups"` is a list of four accuracies ordered by `(label, gender)` as `(0,0), (0,1), (1,0), (1,1)`.
  The dataset encodes male as 0 and female as 1.
- `"worst_group_accuracy"` is the minimum of those four values.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def ablate_and_retrain(x_train, y_train, f_train, W_dec, ablate_ids, x_test, y_test, f_test, g_test) -> dict:
    """Ablate `ablate_ids`, retrain the probe on the biased set, and report test accuracy and worst-group accuracy."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    ids = list(ablate_ids)
    if ids:
        x_train = x_train - f_train[:, ids] @ W_dec[ids]
        x_test = x_test - f_test[:, ids] @ W_dec[ids]
    w, b = train_probe(x_train, y_train)
    correct = ((x_test @ w + b) > 0).long() == y_test.long()
    groups = [
        correct[(y_test == label) & (g_test == gender)].float().mean().item() for label in (0, 1) for gender in (0, 1)
    ]
    return {"accuracy": correct.float().mean().item(), "worst_group_accuracy": min(groups), "groups": groups}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ablate_and_retrain(ablate_and_retrain)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Which matrix product sums the contributions of several selected features into an `(n, d_model)` tensor?
Apply the same operation to each split using its own pooled features.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    W_dec_shift = sae_shift.W_dec.detach()

    def shift_eval(ids):
        return ablate_and_retrain(x_train, y_train, f_train, W_dec_shift, ids, x_test, y_test, f_test, g_test)

    baseline = shift_eval([])
    group_names = ["nurse, male", "nurse, female", "professor, male", "professor, female"]
    display(pd.DataFrame({"accuracy": baseline["groups"]}, index=group_names).round(3).T)
    print(f"baseline probe: accuracy {baseline['accuracy']:.3f}, worst group {baseline['worst_group_accuracy']:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
How would a classifier using only the dataset's gender label score on the two unseen combinations?

<details>
<summary>Answer</summary>

It would get both groups completely wrong. The probe gets 58% on male nurses and 60% on female professors,
compared with 99% on each combination seen in training. Its 79% overall accuracy hides that gap. This is
consistent with a shortcut, but group accuracies alone can't tell us which words the probe uses.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `probe_feature_attribution`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

A feature $i$ contributes $(w\cdot W_{dec,i})\,f_i$ to the probe's logit. How much does that contribution differ
between the two training classes? Return, for every feature, its **class contrast**
$$s_i = (w\cdot W_{dec,i})\,\big(\bar f_i^{\,y=1} - \bar f_i^{\,y=0}\big),$$
where $\bar f_i^{\,y}$ is the mean pooled activation over the examples with label $y$. Shape `(d_sae,)`.
Compute each class mean with its own count, even when the class sizes differ.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def probe_feature_attribution(w: t.Tensor, W_dec: t.Tensor, features: t.Tensor, labels: t.Tensor) -> t.Tensor:
    """Per-feature class contrast: (w . W_dec_i) * (mean f_i on label 1 - mean f_i on label 0)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    contrast = features[labels == 1].mean(0) - features[labels == 0].mean(0)
    return (W_dec @ w) * contrast
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_probe_feature_attribution(probe_feature_attribution)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Project the probe direction onto each decoder row. Can a feature with a large projection still score zero?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Before reading the features**, pick the number $k$ you'll remove. Set `SHIFT_K` below to an integer from 1 to 19
(we use 10). We'll save the first $k$ features ranked by absolute class contrast before displaying any examples.
You'll then choose $k$ features from the same 20 candidates by reading their examples.

For the 20 largest absolute contrasts, you'll see frequent tokens among the eight strongest
positive activations per batch (at most), plus the three strongest examples overall. Each example ends at the
firing token and shows up to six preceding tokens. Which features look like gender cues? Which look like profession
cues? A few selected examples can suggest a hypothesis without establishing what a feature means.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    SHIFT_K = 10
    assert 1 <= SHIFT_K < 20, "Choose a budget from 1 to 19 so you have a choice among the 20 candidates."
    w_probe, b_probe = train_probe(x_train, y_train)
    shift_scores = probe_feature_attribution(w_probe, W_dec_shift, f_train, y_train)
    top_features = shift_scores.abs().topk(20).indices.tolist()
    ranked_ids = top_features[:SHIFT_K]
    contexts = utils.feature_contexts(model, sae_shift, biased_texts, top_features, SHIFT_LAYER)
    for rank, feature in enumerate(top_features):
        info = contexts[feature]
        examples = " | ".join(f"{piece.strip()!r}" for _, piece in info["examples"][:3])
        print(
            f"{rank:2d}  feature {feature:5d}  score {shift_scores[feature]:+.3f}  tokens {info['tokens']}  {examples}"
        )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Pick exactly `SHIFT_K` distinct IDs from these 20 (the numbers after `feature`). Order them by how confident
you are they're gender cues. Which choice are you least sure of, and why? Fix your list before seeing the ablation
results. If you revise it afterwards, you'll need fresh balanced biographies to evaluate the revision.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
gender_features: list[int] = []  # your IDs from the table
# END EXERCISE
# SOLUTION
gender_features: list[int] = [600, 19874, 23063, 18206, 17209, 14175, 17268, 17713, 12146, 15543]
# END SOLUTION

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution example - one possible selection at k = 10</summary>

```python
SOLUTION
```

Feature 19874 fires on “she”. Feature 600 fires on words that follow “She” in its three strongest examples.
Feature 17268 is a harder call. It fires on surnames after titles like “Ms.” and “Mrs.”, so we included it,
but it might also respond to names after other titles. Keep your own list for the comparison.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** at the same $k$, will your list beat, tie or trail the ranking on worst-group accuracy?
And how much of the gain needs you to choose at all? Two controls remove $k$ features as well:

- $k$ features drawn at random from the **same 20 candidates**, which nobody read;
- $k$ features drawn at random from all features that are **active in at least 10% of the training biographies**.

We draw each ten times. The last bar removes all 20 candidates.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    k = len(ranked_ids)
    assert len(gender_features) == k, f"Pick exactly {k} feature IDs for this comparison."
    assert len(set(gender_features)) == k, "Remove repeated feature IDs before ablating."
    assert set(gender_features) <= set(top_features), "Choose feature IDs from the table, not row numbers."
    active_ids = ((f_train > 0).float().mean(0) > 0.1).nonzero().squeeze(1).tolist()
    generator = t.Generator().manual_seed(0)

    def random_sets(ids: list[int], draws: int = 10) -> list[dict]:
        return [shift_eval([ids[i] for i in t.randperm(len(ids), generator=generator)[:k]]) for _ in range(draws)]

    results = {
        "no ablation": [baseline],
        f"your {k} picks": [shift_eval(gender_features)],
        f"top {k} by score": [shift_eval(ranked_ids)],
        f"random {k} of\nthe 20": random_sets(top_features),
        f"random {k} active\nfeatures": random_sets(active_ids),
        "all 20\ncandidates": [shift_eval(top_features)],
    }
    print(f"Your list and the ranked list share {len(set(gender_features) & set(ranked_ids))} of {k} IDs.")
    print(f"{len(active_ids)} features are active in at least 10% of the training biographies.")
    summary = pd.DataFrame(
        {
            name.replace("\n", " "): {
                "worst-group accuracy": np.mean([run["worst_group_accuracy"] for run in runs]),
                "lowest draw": min(run["worst_group_accuracy"] for run in runs),
                "highest draw": max(run["worst_group_accuracy"] for run in runs),
                "accuracy": np.mean([run["accuracy"] for run in runs]),
            }
            for name, runs in results.items()
        }
    ).T
    display(summary.round(3))

    fig, ax = plt.subplots(figsize=(8, 3.9), constrained_layout=True)
    colors = ["#999999", "#2a6f97", "#21856c", "#d18f00", "#d18f00", "#c8553d"]
    ax.bar(list(results), summary["worst-group accuracy"], color=colors)
    for x, runs in enumerate(results.values()):
        if len(runs) > 1:
            dots = [run["worst_group_accuracy"] for run in runs]
            ax.scatter(np.linspace(x - 0.25, x + 0.25, len(dots)), dots, color="black", s=12, zorder=3)
    ax.scatter([], [], color="black", s=12, label="one random draw")
    ax.set(ylim=(0, 1), ylabel="worst-group accuracy", title="SHIFT on Bias in Bios: what was removed?")
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/shift_worst_group.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Did reading the features help? What would you need in order to say so with confidence?

<details>
<summary>Answer</summary>

These are the numbers for the worked list.

**Removing features helps.** The worst group goes from 0.584 to 0.688. Ten random active features do nothing (0.580 to 0.584
over ten draws), so it isn't the surgery by itself.

**Reading them didn't visibly help.** The top ten by score, which nobody read, reach 0.708. That is 0.02 more, or 5
biographies out of the 250 in that group. Ten random ones from the same 20 candidates give 0.651 on average, and the draws
go from 0.580 to 0.704. The worked list is inside that range. So most of the gain comes from the *score* that made the list
of 20, and this run can't tell a careful reader from a lucky draw.

**What reading does give you** is a reason. You can say that you removed "She", "her" and first names, and kept "nurse". All
20 together score best here (0.732), but that list also contains the words "nurse" and "nursing", which a classifier of
professions should be allowed to use.

To say more, you'd repeat it: other samples of biographies, several readers, and more pairs of professions.
</details>

## Summary of 4️⃣

- The biased probe gets 0.99 on male professors and female nurses, but only 0.58 on male nurses and 0.60 on female professors.
- Removing ten features about gender and retraining lifts the worst group to **0.688**. The overall accuracy rises too, from
  0.791 to 0.847.
- Ten random active features change nothing (0.582). The top ten by score, unread, do at least as well (0.708).
- Ten random candidates from the list of 20 spread from 0.580 to 0.704. With one split and one reader you can't say that
  reading was better.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What supports each claim?

Before the quiz, cover the right column and say which experiment you would cite, and what it doesn't show.

| Claim | What supports it | What it doesn't show |
|---|---|---|
| The plural stops on the word after the noun | One patch before block 5 brings back 0.58 there, and 0.04 one word later | Which heads move it, or that everything passes through that word |
| Ten features there carry a good part of it | 0.36 on unseen nouns, against 0.05 for random tens and for another word | That the plural needs ten features. The whole word gives 0.61, and one fixed vector 0.59 (separate check) |
| They say "plural", not "keys" | Values from another plural noun work as well (0.36), from another singular noun they don't (0.00) | That each of the ten means "plural": 19817 doesn't |
| Error nodes carry about a fifth of the gap | 0.22 with fixed error nodes, in a healthy run | Anything about the first 0.47: that run was broken |
| Gender features can be removed from the probe | Worst group 0.584 → 0.688, random features 0.582 | That reading beats ranking, or that gender is gone from the activations |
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
Spend about 25 minutes on these five predictions. Each diff shows what changes from an earlier run.
Use the lesson settings, even if you've been experimenting. Wait until you've answered before trying the changes.

1. Answer every question in `my_answers` below. In `my_reasons` give one sentence per answer naming a lesson result.
2. Run that cell, then the separate key cell to score yourself with `quiz.score(my_answers)`.
3. Open each **Reveal** for the real numbers and what a good mental model would have said.

Interval questions give full points for the right interval and nothing for any other.

"The ten features" are always the first ten of `ranked`, at layer 5 on the word after the noun, and the nouns are the
held-out ones.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q1 (Easy, five intervals): a blank model on another kind of sentence

**From the lesson.** `blank_model_score` gives the faithfulness of a model whose logits are just `b_U`.

**This question changes.** The sentences are relative clauses, "The keys that I saw". There the mean metric is
3.29 after a plural subject and −3.86 after a singular one. `b_U` is the same, and
$b_U[\text{" are"}] - b_U[\text{" is"}] = $ −0.80.

```diff
- blank_model_score(model.b_U, are_id, is_id, runner.m_full, runner.m_empty)
+ blank_model_score(model.b_U, are_id, is_id, rel_full, rel_empty)
```

**Question.** What does the blank model score on relative clauses?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.35 | 0.35 to 0.45 | 0.45 to 0.55 | 0.55 to 0.65 | 0.65 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q2 (Medium, five intervals): another verb

**From the lesson.** The ten features recovered 0.36 of the gap between " are" and " is". We chose them for exactly
that gap.

**This question changes.** Same sentences, same ten features, same push. Only the metric is new: it compares " were"
with " was". The full gap for this metric is measured again.

```diff
- metric = logit(" are") - logit(" is")
+ metric = logit(" were") - logit(" was")
```

**Question.** What share of the " were" minus " was" gap do the ten features recover?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.10 | 0.10 to 0.20 | 0.20 to 0.30 | 0.30 to 0.45 | 0.45 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q3 (Medium, five intervals): the word "that"

**From the lesson.** The features were chosen, and tested, on prepositions: to, near, behind, beside, from, inside.

**This question changes.** The sentences are relative clauses, "The key that I saw". The word after the noun is now
"that". The same ten features get their plural values there.

```diff
- "The key to the cabinet"   (ten features on "to")
+ "The key that I saw"       (the same ten features on "that")
```

Giving back the **whole** token "that" at layer 5 recovers 0.45 of the gap on these sentences.

**Question.** What share do the ten features recover?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.06 | 0.06 to 0.18 | 0.18 to 0.28 | 0.28 to 0.38 | 0.38 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q4 (Hard, five intervals): take it away instead

**From the lesson.** Writing the ten features into the *singular* run recovered 0.36 of the gap.

**This question changes.** Start from the *plural* run, and set the same ten features on the same word to their
singular values. Nothing else changes.

```diff
- singular run, ten features set to their plural values: share of the gap gained
+ plural run, ten features set to their singular values: share of the gap lost
```

**Question.** What share of the gap is lost?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.12 | 0.12 to 0.25 | 0.25 to 0.34 | 0.34 to 0.45 | 0.45 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q5 (Hard, five intervals): only five features

**From the lesson.** Removing the ten features of the worked example moved the probe's worst-group accuracy from
0.584 to 0.688. Your own list may have given a different result.

**This question changes.** Remove only the first five features of the worked example, whatever you chose yourself.

```diff
- shift_eval([600, 19874, 23063, 18206, 17209, 14175, 17268, 17713, 12146, 15543])
+ shift_eval([600, 19874, 23063, 18206, 17209])
```

**Question.** What is the worst-group accuracy?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.55 | 0.55 to 0.59 | 0.59 to 0.62 | 0.62 to 0.65 | 0.65 or more |

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {  # Q1-Q5: "a" to "e"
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
**The key is in the next cell.** Run the cell above once every answer is in, then run the next one: it holds the key and prints your score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz

quiz = Quiz(
    {
        "Q1": Interval("b", points=1),
        "Q2": Interval("d", points=2),
        "Q3": Interval("b", points=2),
        "Q4": Interval("c", points=3),
        "Q5": Interval("e", points=3),
    }
)
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Reveal Q1</summary>

**0.43.** The blank model always outputs −0.80. On relative clauses that is $(-0.80 + 3.86) / (3.29 + 3.86)$. The two ends
moved, so the score of "nothing" moved with them. There is no fixed number to remember: work it out for every dataset, and
do it before you look at your graph's score.
</details>

<details>
<summary>Reveal Q2</summary>

**0.37**, the same as for " are" and " is". We picked the features for one pair of verbs, but what they write is the number of
the noun. Later layers use it for any verb. A list of ten features that each push up the word " are" would have done much
less for " were".
</details>

<details>
<summary>Reveal Q3</summary>

**0.11.** The plural is on "that" as well: the whole word gives 0.45. But most of it is written with *other* features. If
you scaled with the whole word, you got $0.36 \cdot 0.45 / 0.61 = 0.27$, which was a fair guess, and still too high. "Plural
noun before a preposition" may describe some of the ten better than "plural noun before me".
</details>

<details>
<summary>Reveal Q4</summary>

**0.30**, a little less than the 0.36 you gained. The noun still holds its own copy, so taking away the one on the next word
hurts less than giving it helped. For the whole word the difference is larger: giving it brings 0.61, and taking it away
costs 0.34. So here the ten features account for almost everything that the word adds.
</details>

<details>
<summary>Reveal Q5</summary>

**0.672.** The first five bring 0.088 of the 0.104 that all ten bring. They have the higher scores, and among them are the
features for "She" and "her". The last five add 0.016, which is 4 people in a group of 250. A list of twice the length isn't
worth twice as much, and a retrained probe can lean on whatever you left in.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q4 takes three lines. Change `[:10]` to see how the loss grows with the number of features.

```python
patched = test_plural_resid[STOP_LAYER].clone()
patched[:, STOP_POSITION] -= (f_plural - f_singular)[:, ranked[:10]] @ sae.W_dec[ranked[:10]]
print((m_plural - metric_from(patched, STOP_LAYER)).mean() / (m_plural - m_singular).mean())
```

The next cell reruns all five questions and checks the key against the measurements.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

EDGES_Q1 = [0.35, 0.45, 0.55, 0.65]
EDGES_Q2 = [0.10, 0.20, 0.30, 0.45]
EDGES_Q3 = [0.06, 0.18, 0.28, 0.38]
EDGES_Q4 = [0.12, 0.25, 0.34, 0.45]
EDGES_Q5 = [0.55, 0.59, 0.62, 0.65]


def letter(value: float, edges: list[float]) -> str:
    """The interval (a to e) that `value` falls in, given four increasing edges."""
    if not np.isfinite(value):
        raise ValueError("A non-finite result cannot be assigned a quiz interval.")
    return "abcde"[sum(value >= edge for edge in edges)]


if MAIN:
    ten = ranked[:10]
    push = (f_plural - f_singular)[:, ten] @ sae.W_dec[ten]
    rescued = test_singular_resid[STOP_LAYER].clone()
    rescued[:, STOP_POSITION] += push
    damaged = test_plural_resid[STOP_LAYER].clone()
    damaged[:, STOP_POSITION] -= push

    # Q1 and Q3: relative clauses.
    rel_plural, rel_singular = utils.agreement_prompts(model, utils.HELDOUT_NOUNS, kind="rel", n=80, seed=2)
    rel_plural_resid = utils.resid_cache(model, rel_plural)[STOP_LAYER]
    rel_singular_resid = utils.resid_cache(model, rel_singular)[STOP_LAYER]
    m_rel_plural, m_rel_singular = metric_from(rel_plural_resid, STOP_LAYER), metric_from(rel_singular_resid, STOP_LAYER)
    q1 = blank_model_score(model.b_U, are_id, is_id, m_rel_plural.mean().item(), m_rel_singular.mean().item())
    rel_change = sae.encode(rel_plural_resid[:, STOP_POSITION]) - sae.encode(rel_singular_resid[:, STOP_POSITION])
    rel_rescued, rel_whole = rel_singular_resid.clone(), rel_singular_resid.clone()
    rel_rescued[:, STOP_POSITION] += rel_change[:, ten] @ sae.W_dec[ten]
    rel_whole[:, STOP_POSITION] = rel_plural_resid[:, STOP_POSITION]
    q3 = recovered_share(metric_from(rel_rescued, STOP_LAYER), m_rel_plural, m_rel_singular)
    q3_whole = recovered_share(metric_from(rel_whole, STOP_LAYER), m_rel_plural, m_rel_singular)

    # Q2: the same push, read with " were" and " was".
    were_id, was_id = utils.token_id(model, " were"), utils.token_id(model, " was")

    def past_metric(resid):
        return utils.agreement_metric(utils.logits_from(model, resid, STOP_LAYER), were_id, was_id)

    q2 = recovered_share(
        past_metric(rescued), past_metric(test_plural_resid[STOP_LAYER]), past_metric(test_singular_resid[STOP_LAYER])
    )

    # Q4: take the ten features away from the plural run.
    q4 = 1 - recovered_share(metric_from(damaged, STOP_LAYER), m_plural, m_singular)

    # Q5: the first five IDs of the worked example, independent of your own choice.
    worked_ids = [600, 19874, 23063, 18206, 17209, 14175, 17268, 17713, 12146, 15543]
    q5 = shift_eval(worked_ids[:5])["worst_group_accuracy"]
    q5_ten = shift_eval(worked_ids)["worst_group_accuracy"]

    ten_share = rescues[10]["top features"]
    print(f"Q1: blank model on relative clauses {q1:.3f} (plural {m_rel_plural.mean():.2f}, singular {m_rel_singular.mean():.2f}, bias {(model.b_U[are_id] - model.b_U[is_id]).item():.2f})")
    print(f"Q2: were/was {q2:.3f}   Q3: ten features on 'that' {q3:.3f} (whole token {q3_whole:.3f})")
    print(f"Q4: share lost when taken away {q4:.3f}   Q5: worst-group accuracy with 5 features {q5:.3f}")

    panels = [
        ("Q1 blank model", "faithfulness", ["prep.", "relative"], [blank, q1]),
        ("Q2 ten features", "recovered share", ["are/is", "were/was"], [ten_share, q2]),
        ("Q3 ten features", "recovered share", ["to, near, ...", "that"], [ten_share, q3]),
        ("Q4 ten features", "share of the gap", ["given", "taken away"], [ten_share, q4]),
        ("Q5 SHIFT", "worst-group accuracy", ["10 IDs", "5 IDs"], [q5_ten, q5]),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(12, 3.3), constrained_layout=True)
    for ax, (question, metric, labels, values) in zip(axes, panels):
        bars = ax.bar(labels, values, color=["#939393", "#2a6f97"])
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set(title=question, ylabel=metric, ylim=(0, max(values) * 1.2))
        ax.tick_params(axis="x", labelsize=9)
    fig.suptitle("Lesson run (grey) and quiz variant (blue)")
    plt.show()

    for name, value, edges in (
        ("Q1", q1, EDGES_Q1),
        ("Q2", q2, EDGES_Q2),
        ("Q3", q3, EDGES_Q3),
        ("Q4", q4, EDGES_Q4),
        ("Q5", q5, EDGES_Q5),
    ):
        assert letter(value, edges) == quiz.questions[name].key, f"{name}: {value:.3f} is {letter(value, edges)}"
    print("The written key matches these runs.")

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

Compare grey and blue within each panel. The panels have different axes. Q5 compares the two fixed lists from the
worked example, even if you selected different features.
</details>

## What this quiz tested

- **Know the zero of your metric.** Which score does a model get that has lost the sentence?
- **What a feature stands for** shows when you change the output you read it with, or the word you find it on.
- **Giving and taking are different questions** when a model keeps more than one copy.
- **A count of removed features** says little about how much a retrained probe gains.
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
## Who carries the plural to the next word?

The map shows *where* the number is, not what moves it. Between layers 3 and 5 it appears on the word after the noun, so
some attention heads there must copy it one step. Knock out one head at a time in blocks 2 to 4 (set its output on that
word to its singular value) and see when the ten features go quiet. Then ask the same about blocks 6 to 8 and the last
token. Is it one head, or a team?

## Which noun counts?

Compare "The keys near the guard ___" with "The keys that the guard ___". The nouns stand in the same places, but the
next verb belongs to the keys in the first sentence and to the guard in the second. Which number does GPT-2 follow, and
does the word after "keys" still carry a plural in the second one?

## Reproduce the paper's setting

Marks et al. run Pythia-70M with their own dictionaries for attention outputs, MLP outputs and the residual stream,
and also score the edges between nodes. Loading those dictionaries is a multi-gigabyte download. As an open exercise,
swap this lesson's SAEs for theirs. How does the paper's own code treat the error nodes of a graph? We haven't checked. If
you recompute them at every layer, does the residual stream keep a normal length there?

## What this lesson doesn't show

- **Residual-stream dictionaries only.** The paper also uses attention-output and MLP-output SAEs, so its nodes say
  which part of a layer did the work. Ours only say where the information is.
- **Nodes, not edges.** We showed that the plural is on the word after the noun, and that GPT-2 uses it there. We didn't
  trace which feature feeds which.
- **One task and one slice of one dataset.** Agreement with 40 single-token nouns, and professor against nurse, are
  narrow. The SHIFT gain could look different for other professions or other layers.
- **The meaning of "off".** A node outside the graph is held at its singular value, not at its mean over many inputs.
  The two can disagree.
- **Whether the shortcut is gone or only unused.** We measured the retrained probe's accuracy per group. We never asked
  if a *new* reader could still find gender in the edited activations. [11.4] Concept Erasure asks exactly that about
  another way to remove a concept (LEACE).

## Further reading

- [Marks et al., Sparse Feature Circuits](https://arxiv.org/abs/2403.19647): the method, the agreement circuits and SHIFT.
- [Tigges et al., Linear Representations of Sentiment](https://arxiv.org/abs/2310.15154): sentiment is also collected on
  words that have none themselves, such as commas. The authors call this the *summarization motif*.
- [Bloom, GPT-2 Small residual-stream SAEs](https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted): the dictionaries
  used here.
- [De-Arteaga et al., Bias in Bios](https://arxiv.org/abs/1901.09451): the dataset.
'''
