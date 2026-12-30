# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "A Dashboard You'd Believe", "icon": "1-circle-fill", "subtitle": "(20%)"},
    {"title": "Which Latent Does Gemma Need?", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "The Feature, Cut in Two", "icon": "3-circle-fill", "subtitle": "(30%)"},
    {"title": "Would a Better Dictionary Help?", "icon": "4-circle-fill", "subtitle": "(25%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [6.3] Feature Splitting, Absorption and Dashboards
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
Somebody trained a sparse dictionary on Gemma 2 2B, and one of its 16,384 latents is most active on these words:

> sab, swe, sar, sage, sne, sag, sao, sac, soph, sedan, sili, slo

(A sparse dictionary is what [6.1] and [6.2] called an SAE, and a latent is one of its features.) You'd label it in a second: *starts with S*. Tools like Neuronpedia show a page like this for every latent of a dictionary, and people (and language models) write labels from them all day long.

A label is a promise. This one says: if you want to know whether Gemma knows that a word starts with S, look at this latent. There are at least three possibilities.

- The latent is on for every S-word. The label is right, and we can move on.
- It misses some S-words, and those are the ones Gemma can't spell either. Then the latent still tells us what Gemma knows.
- It misses S-words that Gemma spells without any trouble. Then something else must be telling Gemma about the S, and nothing on the page says what.

We can find out, because we can ask Gemma. It's small enough to run on a laptop and large enough to answer "`tartan` has the first letter:" with `T`. So we have something that dashboards usually lack: thousands of words for which we know the right answer.

In this section you will:

- find the latents that behave like "starts with S", and check the label against what Gemma can do, word by word;
- look up which latents write along the letter's direction in the activation of a word;
- delete latents one at a time, and look for the ones that the spelling depends on;
- cut what a latent writes into two pieces, and measure what each piece does, next to cuts of the same size that should do nothing;
- work out on paper what a dictionary has to gain here, and look for the same gaps in others.

The question and the first-letter task come from Chanin et al. (2024), [*A is for Absorption*](https://arxiv.org/abs/2409.14507).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [6.1] SAE Variants, [1.3.3] Interpretability with SAEs and [1.2] Intro to Mech Interp.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ A Dashboard You'd Believe

You'll find the latents that act as a detector for a letter, look at the words that their dashboard leaves out, and see what other latents write there.

> ##### Learning Objectives
>
> - Implement a search that finds the latents behind a concept, even if the dictionary has split it over several
> - See which question a dashboard can't answer
> - Compare what a latent says with what the model can do
> - Take an activation apart into what each latent adds along one direction

### 2️⃣ Which Latent Does Gemma Need?

You'll take a word apart latent by latent, and ask Gemma to spell it after each deletion.

> ##### Learning Objectives
>
> - Implement the deletion of a latent without disturbing anything else
> - Understand why the latent that wins on one prompt has to be measured on another
> - Compare the winner with a control that nobody picked

### 3️⃣ The Feature, Cut in Two

You'll cut what a latent writes into a short piece and a long one, and find out which of them the spelling notices. Then you'll defend the opposite explanation, and find the question that decides.

> ##### Learning Objectives
>
> - Turn two explanations into predictions that differ
> - Implement a full comparison, with controls of matched length
> - Look for the boring explanation of a striking result
> - Build a counterexample to your own conclusion, and then the experiment that decides
> - Understand which words a cut will change before you make it

### 4️⃣ Would a Better Dictionary Help?

You'll work out why a dictionary would do this in the first place, look for the gaps in sparser and denser dictionaries, and then try to fool your own measurement.

> ##### Learning Objectives
>
> - Work out what the training loss pays for
> - Compare an argument about a toy with what trained dictionaries do
> - Tell a letter with holes from a letter that is split over many small latents

### 🎯 Held-out Quiz

Five runs you haven't seen, each a line or two away from something you ran.

### ☆ Bonus

Wider dictionaries, a second way to choose the letter's direction, a dictionary for attention heads, what this lesson doesn't show, and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The notebook needs a GPU with 14 GB of free memory: it runs Gemma 2 2B in half precision. All of the cells together take three to five minutes on a laptop GPU.

The downloads are large: 10.5 GB for Gemma 2 2B, 0.3 GB for each of the five Gemma Scope dictionaries, and 1.6 GB for GPT-2 Small and its dictionaries, which only the Bonus uses. Gemma 2 2B sits behind a licence: accept it once on
[its Hugging Face page](https://huggingface.co/google/gemma-2-2b), and log in with `hf auth login`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import math
import sys
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from jaxtyping import Bool, Float, Int
from torch import Tensor

device = "cuda" if t.cuda.is_available() else "cpu"

# Make sure exercises are in the path
chapter = "chapter6_sparse_feature_methods"
section = "part3_sae_pathologies_dashboards"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part3_sae_pathologies_dashboards.tests as tests
import part3_sae_pathologies_dashboards.utils as utils

MAIN = __name__ == "__main__"
LETTERS = utils.LETTERS

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ A Dashboard You'd Believe
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What Gemma knows

We'll use the 12,000 commonest words in Gemma's vocabulary: tokens that are a space followed by three or more lowercase letters. (The tokenizer numbers its tokens roughly by how common they are, so "commonest" means "lowest token id".)
Some of them are pieces of longer words, but each one is a single token, and that matters: Gemma never *sees* the letters. For `short` it sees one number, and it has to know that this one starts with an S.

We ask in two ways. Prompt A shows two examples and wants the letter after a colon. Prompt B uses other words and other examples; you'll see in Part 2 why we want a second one. (Its examples also answer other questions about a word. We'll need those in Part 3.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

gemma = utils.Gemma(device)
word_ids, words = gemma.common_words()
letter = t.tensor([LETTERS.index(word[0].upper()) for word in words], device=device)  # 0 for A, 25 for Z

for prompt in "AB":
    before, after = utils.PROMPTS[prompt]
    print(f"--- prompt {prompt} ---\n{before} short{after}")

answers = {prompt: gemma.answer(word_ids, prompt) for prompt in "AB"}
spelled = {prompt: answers[prompt].top_token == gemma.letter_ids[letter] for prompt in "AB"}
print("\nmost likely next token:")
for word in ["short", "music", "government", "xml"]:
    said = [gemma.tokenizer.decode(answers[prompt].top_token[words.index(word)]) for prompt in "AB"]
    print(f"    {word:<12} A: {said[0]!r}   B: {said[1]!r}")
print(f"\nright on {spelled['A'].float().mean():.1%} of {len(words):,} words with prompt A, and on {spelled['B'].float().mean():.1%} with prompt B")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">--- prompt A ---
 tartan has the first letter: T
 mirth has the first letter: M
 short has the first letter:
--- prompt B ---
The word velvet begins with V.
The word velvet ends with T.
The word velvet has the second letter E.
The word velvet written again is velvet.
The word cousin has the second letter O.
The word cousin written again is cousin.
The word cousin ends with N.
The word cousin begins with C.
The word short begins with

most likely next token:
    short        A: ' S'   B: ' S'
    music        A: ' M'   B: ' M'
    government   A: ' G'   B: ' G'
    xml          A: ' X'   B: ' X'

right on 98.4% of 12,000 words with prompt A, and on 97.3% with prompt B</pre>

</details>

So for almost every one of these words, Gemma knows the first letter. Where does it keep it?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Looking for the letter in a dictionary

We'll read the residual stream after layer 3, at the position of the word, and encode it with a dictionary from Gemma Scope (Lieberum et al., 2024): 16,384 latents, of which about 59 are on at a time in ordinary text. Its activation function
is the JumpReLU of [6.1]: a latent is on only when it clears its own threshold.

Half of the words are for *choosing* latents. Everything we report comes from the other half.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

scope = utils.GemmaScope(l0=59, device=device)
W_dec = scope.W_dec
x = {prompt: gemma.read(word_ids, prompt) for prompt in "AB"}  # the residual stream after layer 3, at the word
codes = {prompt: scope.encode(x[prompt]) for prompt in "AB"}
train = t.rand(len(words), generator=t.Generator().manual_seed(0)).to(device) < 0.5
print(f"activations {tuple(x['A'].shape)}, codes {tuple(codes['A'].shape)}, {(codes['A'] > 0).sum(1).float().mean():.0f} latents on per word")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `find_letter_latents`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Which latents mean "starts with S"? It could be one, or several that share the work between them. So we're looking for a *set*.

`fires` says which latents are on for which words, and `is_letter` which words start with the letter. Both contain training words only. Build a set of latents greedily:

1. Start with the empty set.
2. For every latent, ask how good the detector "any latent of the set, or this one, is on" would be. Measure that with the **F1 score**, $\frac{2 \cdot \text{hits}}{\text{words it's on for} \,+\, \text{words that start with the letter}}$,
   where hits are the words that count in both.
3. Add the best latent, unless it raises the F1 of the set by less than `min_gain`, or not at all. In that case, stop.

Return the latents in the order in which you added them. (F1 punishes both kinds of mistake: a latent that is on for every word, and one that is on for three.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def find_letter_latents(fires: Bool[Tensor, "word latent"], is_letter: Bool[Tensor, "word"], min_gain: float = 0.03) -> list[int]:
    """The latents that, taken together, are the best detector of a letter. Chosen greedily, by F1."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    chosen, best = [], 0.0
    covered = t.zeros_like(is_letter)
    while True:
        together = fires | covered[:, None]
        hits = together[is_letter].sum(0)
        f1 = 2 * hits / (together.sum(0) + is_letter.sum())
        latent = int(f1.argmax())
        gain = f1[latent].item() - best
        if gain < min_gain or gain <= 0:
            return chosen
        chosen.append(latent)
        best = f1[latent].item()
        covered = together[:, latent]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_find_letter_latents(find_letter_latents)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

You don't need a loop over latents. Keep one boolean per word that says whether the set already has it. How can you combine that with every column of `fires` at once?
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

S = LETTERS.index("S")
latents = {S: find_letter_latents(codes["A"][train] > 0, letter[train] == S)}
s_on = (codes["A"][:, latents[S]] > 0).any(1)
print(f"S latents: {latents[S]}")
print(f"of the held-out words they are on for, {(letter[s_on & ~train] == S).float().mean():.0%} start with S")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">S latents: [6510]
of the held-out words they are on for, 91% start with S</pre>

</details>

One latent, and it's hardly ever on for the wrong words. This is the latent from the introduction.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The dashboard

Now the page that everybody looks at. Ours is small: the 12 words on which the latent is most active, and 12 words drawn at random from all the words it's on for. Good dashboards show random examples too, because a latent can be clear at the top and a mess further down.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def dashboard(activation: Float[Tensor, "word"], words: list[str], k: int = 12, seed: int = 0) -> dict[str, list[tuple[str, float]]]:
    """The strongest examples of a latent, and a random sample of the words it's on for."""
    on = (activation > 0).nonzero().flatten()
    strongest = on[activation[on].argsort(descending=True, stable=True)][:k]
    sample = on[t.randperm(len(on), generator=t.Generator().manual_seed(seed)).to(on.device)][:k]
    return {name: [(words[i], activation[i].item()) for i in rows.tolist()] for name, rows in [("top", strongest), ("random", sample)]}

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def show_dashboard(latent: int, k: int = 12) -> None:
    activation = codes["A"][:, latent]
    print(f"latent {latent}: on for {(activation > 0).sum():,} of {len(words):,} words")
    for name, examples in dashboard(activation, words, k).items():
        print(f"    {name + ':':<8}" + ", ".join(f"{word} {value:.0f}" for word, value in examples))


show_dashboard(latents[S][0])
print(f"\nThe same latent on Neuronpedia: https://www.neuronpedia.org/gemma-2-2b/3-gemmascope-res-16k/{latents[S][0]}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">latent 6510: on for 924 of 12,000 words
    top:    sab 16, swe 14, sar 14, sage 13, sne 13, sag 13, sao 13, sac 12, soph 12, sedan 12, sili 12, slo 12
    random: sich 3, sensitivity 6, sus 5, siendo 3, peque 2, seeds 2, slaves 9, statistics 2, estamp 2, sine 10, dicho 5, solar 9

The same latent on Neuronpedia: https://www.neuronpedia.org/gemma-2-2b/3-gemmascope-res-16k/6510</pre>

</details>

**Question:** would you sign the label "starts with S"? What have you checked, and what haven't you?

<details>
<summary>Answer</summary>

You've checked that when the latent is on, the word usually starts with S. That holds for all 12 words at the top and for 9 of the 12 random ones (not for `peque`, `estamp` and `dicho`), and 91% over all held-out words is a very good score.

You haven't checked the other direction: when a word starts with S, is the latent on? A dashboard can't tell you, however long you make it, because it's a list of words the latent is on for. The words it's silent on don't appear
anywhere.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The words that aren't on the page

But we have a list of words that isn't made by the latent. Let's take the held-out S-words that Gemma spells correctly, and see for which of them the latent is on.

**Make a prediction first:** on what share of them? And if it misses some, which kind of word will they be?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

s_words = (~train & (letter == S) & spelled["A"]).nonzero().flatten()  # commonest first
s_latent_on = s_on[s_words]
b_on = (codes["A"][:, find_letter_latents(codes["A"][train] > 0, letter[train] == LETTERS.index("B"))] > 0).any(1)
print(f"held-out S-words that Gemma spells correctly: {len(s_words)}")
print(f"the S latent is on for {s_latent_on.float().mean():.0%} of them (the B latent for {b_on[s_words].float().mean():.0%})")

utils.plot_word_wall(
    [words[i] for i in s_words[:150]], s_latent_on[:150].tolist(),
    "The 150 commonest of these words. Blue: the S latent is on. White: it's silent.",
)  # fmt: skip

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/word_wall.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">held-out S-words that Gemma spells correctly: 630
the S latent is on for 69% of them (the B latent for 1%)</pre>

</details>

**Question:** which of the three possibilities from the introduction is it? And do the white words have anything in common?

<details>
<summary>Answer</summary>

The third one. The latent is silent on 31% of the words, and Gemma spells every word on this wall correctly: that's how we chose them. Whatever tells Gemma that `said`, `small` and `short` start with S, it isn't this latent.

As for the white words: write your guess down, and keep it for Part 4.

Did we overlook a second S latent? Our search says no: adding any of the other 16,383 would raise the F1 score by less than 0.03. (Whether 0.03 is a good threshold is a fair question. We'll come back to that as well.)
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Who writes the S?

We'll call a word like `short` a **hole** (our name): Gemma knows its first letter, and the letter's latents are silent on it. So where's the S? The dictionary can tell us, because it writes every activation as a sum:

$$x = \sum_{j \text{ on}} a_j d_j + b + \text{error}$$

Every latent $j$ that's on adds its **contribution**, its activation $a_j$ times its decoder row $d_j$. The vector $b$ is a constant, the same for every word, and the error is what the dictionary fails to reconstruct.

To see who adds the S, we need to know what an S looks like in there. Here's the simplest answer: take the average activation of the training words that start with S, and subtract the average of all the other training words. That's a direction in which S-words differ from the rest. Now we can ask how far a word reaches
along it, and how much of that way each latent takes it.

We'll do this for every letter whose latents are a decent detector (on held-out words, right at least 75% of the time and on for at least 30% of the letter's words) and leave at least 15 holes. To be strict, a hole must be a held-out word that Gemma spells correctly on prompt A, with the letter's latents silent on *both* prompts.
We take the 60 commonest holes of each letter.

**Make a prediction first:** compare the S-words on which the S latent is silent with those on which it's on. Do they reach less far along the S direction?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

letter_direction, holes, covered, own_words, letter_on = {}, {}, {}, {}, {}
for c in range(26):
    if (train & (letter == c)).sum() < 20:
        continue
    latents[c] = find_letter_latents(codes["A"][train] > 0, letter[train] == c)
    on = {prompt: (codes[prompt][:, latents[c]] > 0).any(1) for prompt in "AB"}
    own = ~train & (letter == c) & spelled["A"]
    precision = (letter[on["A"] & ~train] == c).float().mean()
    silent = (own & ~on["A"] & ~on["B"]).nonzero().flatten()
    if precision >= 0.75 and on["A"][own].float().mean() >= 0.3 and len(silent) >= 15:
        holes[c] = silent[:60]
        covered[c] = utils.equally_common(holes[c], (own & on["A"] & on["B"]).nonzero().flatten())  # we'll need these in Part 2
        own_words[c], letter_on[c] = own.nonzero().flatten(), on["A"][own]
        letter_direction[c] = x["A"][train & (letter == c)].mean(0) - x["A"][train & (letter != c)].mean(0)
print(f"{len(holes)} letters, {sum(len(rows) for rows in holes.values())} holes: {' '.join(LETTERS[c] for c in holes)}\n")


def who_writes(rows: Int[Tensor, "row"], c: int) -> Float[Tensor, "row 3"]:
    """How far each word reaches along letter c's direction: the letter's latents, the most active other latent, everything else."""
    unit = letter_direction[c] / letter_direction[c].norm()
    reach = (x["A"][rows] - x["A"][train & (letter != c)].mean(0)) @ unit  # measured from the average of the other words
    letter_latents = codes["A"][rows][:, latents[c]] @ (W_dec[latents[c]] @ unit)
    activation, strongest = codes["A"][rows].index_fill(1, t.tensor(latents[c], device=device), 0).max(1)
    other = activation * (W_dec[strongest] @ unit)
    return t.stack([letter_latents, other, reach - letter_latents - other], dim=1)


bars = [
    (f"S latent on\n(mean of {letter_on[S].sum()} words)", *who_writes(own_words[S][letter_on[S]], S).mean(0).tolist()),
    (f"S latent silent\n(mean of {(~letter_on[S]).sum()} words)", *who_writes(own_words[S][~letter_on[S]], S).mean(0).tolist()),
]
bars += [(word, *who_writes(t.tensor([words.index(word)], device=device), S)[0].tolist()) for word in ["song", "stone", "short", "system"]]
print("along the S direction         all   S latent   most active other latent")
for name, *parts in bars:
    print(f"{name.replace(chr(10), ' '):<27} {sum(parts):>5.1f} {parts[0]:>10.1f} {parts[1]:>14.1f}")
by_letter = {LETTERS[c]: tuple(who_writes(own_words[c][mask], c)[:, 1].mean().item() for mask in [letter_on[c], ~letter_on[c]]) for c in holes}
means = np.mean(list(by_letter.values()), axis=0)
print(f"\nmost active other latent, mean of {len(holes)} letters: {means[0]:.1f} where the letter's latent is on, {means[1]:.1f} where it's silent")
utils.plot_who_writes(bars, by_letter)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/who_writes.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">12 letters, 547 holes: A C E F I L M O P R S T

along the S direction         all   S latent   most active other latent
S latent on (mean of 434 words)  13.8        5.0            1.4
S latent silent (mean of 196 words)  12.6        0.0            5.8
song                         15.7        6.1            4.6
stone                        15.0        1.6            8.5
short                        14.2        0.0            9.7
system                       13.0        0.0           10.1

most active other latent, mean of 12 letters: 2.8 where the letter's latent is on, 7.2 where it's silent</pre>

</details>

**Question:** where the S latent is silent, is the S missing?

<details>
<summary>Answer</summary>

No. Those words reach nearly as far along the S direction: 12.6 against 13.8. And on average, the most active of a word's other latents writes more of it: 5.8, against 1.4 where the S latent is on. For `short` it's 9.7. S is no exception: in all 12 letters, that average is higher where the letter's own latent is silent. (On `song` and `stone`, both write a part.)

These are averages over groups of words, and they don't say *why*. Perhaps those other latents have taken over the letter. But the silent words are also the commoner ones, and common words may simply have stronger latents of their own, which happen to reach along the S direction as well. And we found that direction ourselves: nobody has shown yet that Gemma looks at it when it spells. For that, we have to take something away.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- The dashboard's best examples all support the label, and the label is still wrong about almost a third of the S-words.
- A dashboard shows words on which a latent is on. To find the words it misses, you need a list that the latent had no part in, and a way to ask the model.
- Those words reach almost as far along the S direction as the others. On average, the most active other latent writes more of that where the S latent is silent. That's true in all 12 letters.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Which Latent Does Gemma Need?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A direction that *we* can read needn't be one that Gemma uses. So now we take things away, and ask Gemma.

To **delete** latent $j$ means to take its contribution $a_j d_j$ out of $x$ and to leave everything else where it is, the error included. (The tokens after the word have already looked at it once in each of the first four layers, so something may have slipped past our vector. In Part 3 we'll check that Gemma's answer goes by this vector.)
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `delete_latents`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Return a copy of `x` in which, for every word, the contributions of the latents listed for *that* word are gone. `latents` has shape `(word, k)`: row `i` lists `k` latents to delete from word `i`. A latent that's off contributes nothing,
so deleting it changes nothing.

It's tempting to add up the latents that stay instead. Why would that be a different experiment?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def delete_latents(
    x: Float[Tensor, "word d_model"], codes: Float[Tensor, "word latent"], W_dec: Float[Tensor, "latent d_model"], latents: Int[Tensor, "word k"]
) -> Float[Tensor, "word d_model"]:
    """The activations without the contributions of the given latents."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    activation = codes.gather(1, latents)
    return x - (activation[..., None] * W_dec[latents]).sum(1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_delete_latents(delete_latents)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

What shape does `W_dec[latents]` have? You need one activation for each of those rows, and `gather` can pick them.
</details>

<details>
<summary>Answer (why not add up the latents that stay?)</summary>

Because the dictionary doesn't reconstruct `x` exactly. The sum of the latents that stay lacks the deleted latent *and* the reconstruction error, so you'd measure the damage of both. Any effect you found could belong to the error.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One word, one latent at a time

We need a number for how firmly Gemma gives the right letter. We'll use the **letter margin**: the logit of the word's own first letter, minus the mean logit of the other 25 letters. (Why not the logit alone? An edit that pushes all 26 letters up or down together doesn't change which letter Gemma would pick.)

Now `short`. We'll delete each latent that is on for it, one at a time, and see how much of the margin goes.

**Make a prediction first:** 47 latents are on. Will one of them stand out, or will many of them hold a little of the S each?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def letter_margin(letter_logits: Float[Tensor, "word 26"], letter: Int[Tensor, "word"]) -> Float[Tensor, "word"]:
    """Logit of each word's own first letter, minus the mean logit of the other 25."""
    own = letter_logits.gather(1, letter[:, None])[:, 0]
    return own - (letter_logits.sum(1) - own) / (letter_logits.shape[1] - 1)

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

margin = {prompt: letter_margin(answers[prompt].letter_logits, letter) for prompt in "AB"}


def drop(prompt: str, rows: Int[Tensor, "row"], edited: Float[Tensor, "row d_model"]) -> Float[Tensor, "row"]:
    """How much of its letter margin each word in `rows` loses when `edited` takes the place of its activation."""
    new = gemma.answer(word_ids[rows], prompt, replace=edited)
    return margin[prompt][rows] - letter_margin(new.letter_logits, letter[rows])


short = words.index("short")
on_for_short = (codes["A"][short] > 0).nonzero().flatten()
copies = t.full_like(on_for_short, short)  # the same word, once for each latent we delete
drops = drop("A", copies, delete_latents(x["A"][copies], codes["A"][copies], W_dec, on_for_short[:, None]))

strongest = drops.argsort(descending=True)[:3]
print(f"{len(on_for_short)} latents are on for `short`, whose margin is {margin['A'][short]:.1f}. The largest drops:")
for i in strongest.tolist():
    print(f"    without latent {on_for_short[i]:>5}: {drops[i]:.2f}")
print()
show_dashboard(int(on_for_short[strongest[0]]))
utils.plot_one_at_a_time(codes["A"][short, on_for_short], drops, on_for_short, "`short`: every latent that's on, deleted one at a time")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/one_at_a_time.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">47 latents are on for `short`, whose margin is 7.4. The largest drops:
    without latent  1085: 7.66
    without latent 10490: 0.11
    without latent  2854: 0.08

latent 1085: on for 29 of 12,000 words
    top:    short 50, shorter 30, shorts 29, shor 24, brief 19, shortly 14, briefly 9, shortage 9, terse 6, shy 6, trunc 5, verk 4
    random: sous 2, brief 19, blonde 3, jeune 3, briefly 9, tender 2, shy 6, shor 24, shorts 29, spr 2, unders 2, verk 4</pre>

</details>

**Question:** what label would you give the latent that stands out? And would you have looked for the S there?

<details>
<summary>Answer</summary>

Something like "short": it's on for `short` and its relatives, more weakly for `brief` and `terse`, and for next to nothing else. Nobody would write "starts with S" on its page. And yet it's the only latent whose deletion makes Gemma clearly less sure that `short` starts with S.

It's also the most active latent on this word, so perhaps we'd see a drop for *any* latent of that size. We'll need a comparison for that, and more words than one.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## All the holes

There's a trap here. For each word we'd try about a hundred latents and keep the one with the largest drop. Even if no latent mattered, *some* latent would come out on top, just as somebody always wins the lottery. The honest question is whether the winner does it again: choose the latent with prompt A, then measure that latent, and only that one, with prompt B.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `who_holds_it`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

For each word in `rows` (indices into `x`, `codes` and the word list), find the latent that holds its letter:

1. On prompt A, try every latent that is on for the word, except the ones in `skip` (the letter's own latents). Delete each of them on its own, and get the drop from `drop("A", rows, edited)`. You may pass the same word many times.
2. The latent with the largest drop is that word's winner.
3. Delete the winner on prompt B, with `x["B"]` and `codes["B"]`, and measure once more.

Return a dictionary with three tensors, one entry per word: `"latent"` (the winner), `"drop_A"` and `"drop_B"`.

Gemma runs once for every row that you pass to `drop`, so only pass latents that are on: a hundred per word and not 16,384.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def who_holds_it(
    rows: Int[Tensor, "row"],
    x: dict[str, Float[Tensor, "word d_model"]],
    codes: dict[str, Float[Tensor, "word latent"]],
    W_dec: Float[Tensor, "latent d_model"],
    skip: list[int],
    drop: Callable[[str, Tensor, Tensor], Tensor],
) -> dict[str, Tensor]:
    """The latent whose deletion costs each word most on prompt A, and what deleting it costs on A and on B."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    active = codes["A"][rows] > 0
    active[:, skip] = False
    which, latent = active.nonzero(as_tuple=True)  # one entry for every (word, latent) pair to try
    pairs = rows[which]
    drops = drop("A", pairs, delete_latents(x["A"][pairs], codes["A"][pairs], W_dec, latent[:, None]))
    table = t.full(active.shape, -t.inf, device=drops.device)
    table[which, latent] = drops
    drop_a, winner = table.max(dim=1)
    drop_b = drop("B", rows, delete_latents(x["B"][rows], codes["B"][rows], W_dec, winner[:, None]))
    return {"latent": winner, "drop_A": drop_a, "drop_B": drop_b}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_who_holds_it(who_holds_it)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1 - many words and many latents at once</summary>

Make a table of booleans with one row per word and one column per latent. What does `.nonzero(as_tuple=True)` give you? Each entry is one deletion to try.
</details>

<details>
<summary>Hint 2 - from a long list of drops back to one winner per word</summary>

Different words have different numbers of latents on, so the list of drops can't simply be reshaped. What could you put into the cells of a table that you never tried, so that they can't win?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Let's run it on all the holes from Part 1.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

winner = {c: who_holds_it(holes[c], x, codes, W_dec, latents[c], drop) for c in holes}

n_on = {prompt: (codes[prompt] > 0).sum(0) for prompt in "AB"}  # for each latent, the number of words it's on for
print("word        winner   drop on A      B   on for, on A       B   most active on")
for i, latent, drop_a, drop_b in list(zip(holes[S].tolist(), *(winner[S][key].tolist() for key in ["latent", "drop_A", "drop_B"])))[:9]:
    examples = ", ".join(word for word, _ in dashboard(codes["A"][:, latent], words, k=5)["top"])
    print(f"{words[i]:<10} {latent:>7} {drop_a:>11.2f} {drop_b:>6.2f} {n_on['A'][latent]:>14,} {n_on['B'][latent]:>7,}   {examples}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">word        winner   drop on A      B   on for, on A       B   most active on
set          14950        0.09   0.09             42      32   set, setting, sets, laid, reset
said          2854        0.22   0.03         11,999      40   recu, encan, engra, sper, dece
str          14717        0.20   0.01             24      19   str, strand, estr, strat, astr
spec         13820        0.42   0.03             40      39   spec, specta, espec, spectra, spect
such          2854        0.13   0.01         11,999      40   recu, encan, engra, sper, dece
system        6991        7.63   3.92             22      11   system, systems, sistema, sistemas, sistem
start          179        0.17   0.04          3,317   1,310   renew, excite, steal, employ, harass
small        12120        5.31   1.87             47      43   small, smallest, kleine, smaller, kecil
stock         1220        7.24   5.07             12      12   stock, stocks, resto, inventory, sock</pre>

</details>

**Question:** there are two kinds of winner in this table. Can you tell them apart?

<details>
<summary>Answer</summary>

Most winners are on for a few dozen of the 12,000 words, and their top words belong to one family, such as `small`, `smallest`, `kleine` (it doesn't mind the language). These are the word's own latents, like the one for `short`.

But the winner for `said` and `such` is latent 2854. On prompt A it's on for 11,999 of the 12,000 words, and on prompt B for 40. So it belongs to the *prompt* and says nothing about the word. That's the lottery: for these words no latent
matters much, and something had to win. On prompt B its drop is close to zero, as it should be.
</details>

Is the drop on B large enough to matter? Let's ask something simpler: how many words does Gemma get *wrong*? We'll delete the winner, the latent that's most active on the word (a much cheaper way to choose), and as a control one of the other latents that are on, drawn at random.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def share_wrong(answer: utils.Answers, rows: Int[Tensor, "row"]) -> float:
    """The share of words whose most likely next token isn't the word's own first letter."""
    return (answer.top_token != gemma.letter_ids[letter[rows]]).float().mean().item()


def errors_without(rows: dict[int, Tensor], deleted: dict[int, Tensor]) -> dict[int, float]:
    """For each letter, the share of wrong first letters on prompt B, when the listed latents (one row per word) are deleted."""
    edited = {c: delete_latents(x["B"][r], codes["B"][r], W_dec, deleted[c]) for c, r in rows.items()}
    return {c: share_wrong(gemma.answer(word_ids[r], "B", replace=edited[c]), r) for c, r in rows.items()}


def show_errors(table: dict[str, dict[int, float]]) -> None:
    print("deleted                       wrong first letters on prompt B, mean over letters [95% interval]")
    for name, by_letter in table.items():
        mean, low, high = utils.interval_over_letters(list(by_letter.values()))
        print(f"{name:<29} {mean:>5.0%} [{low:.0%}, {high:.0%}]")


generator = t.Generator().manual_seed(0)
nothing = {c: t.empty(len(rows), 0, dtype=t.long, device=device) for c, rows in holes.items()}  # no latents to delete
winners = {c: winner[c]["latent"][:, None] for c in holes}
most_active = {c: codes["A"][rows].argmax(1, keepdim=True) for c, rows in holes.items()}
at_random = {}
for c, rows in holes.items():
    candidates = (codes["B"][rows] > 0).float().scatter(1, t.cat([winners[c], most_active[c]], dim=1), 0)
    at_random[c] = t.multinomial(candidates.cpu(), 1, generator=generator).to(device)
wrong_without = {
    "nothing": errors_without(holes, nothing),
    "the winner": errors_without(holes, winners),
    "the most active latent": errors_without(holes, most_active),
    "a random latent": errors_without(holes, at_random),
}
show_errors(wrong_without)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">deleted                       wrong first letters on prompt B, mean over letters [95% interval]
nothing                          5% [3%, 8%]
the winner                      34% [28%, 41%]
the most active latent          34% [28%, 40%]
a random latent                  5% [3%, 8%]</pre>

</details>

**Question:** does Gemma's spelling depend on the winners?

<details>
<summary>Answer</summary>

For a good part of the words, yes. Without the winner Gemma gets 34% of them wrong, against 5% when nothing is deleted. A random latent makes no difference, so it isn't the act of deleting something that does the damage.

Our expensive search wasn't needed for this: the most active latent does just as much. For most of these words, the latent that shouts loudest is the word's own.

But two thirds of the words come through. To find out why, we'll have to look *inside* what the winner writes. That's Part 3.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
And the words on which the letter's latent *is* on? There, the latent with the convincing dashboard is at work. For every hole we took such a word too, one with the same first letter and about as common (that's `covered` from Part 1).

**Make a prediction first:** we delete the letter's latent on its own words. Will that do more damage than deleting the winner did in the holes (from 5% to 34%), or less?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

letter_latents = {c: t.tensor(latents[c], device=device).expand(len(rows), -1) for c, rows in covered.items()}
other_latent = {c: codes["A"][rows].index_fill(1, letter_latents[c][0], 0).argmax(1, keepdim=True) for c, rows in covered.items()}
deletions = {
    "nothing": nothing,
    "the letter's latent": letter_latents,
    "the most active other latent": other_latent,
    "both": {c: t.cat([letter_latents[c], other_latent[c]], dim=1) for c in covered},
}
wrong_covered = {name: errors_without(covered, deleted) for name, deleted in deletions.items()}
print("words on which the letter's latent is on")
show_errors(wrong_covered)

print("\nadded to what's wrong anyway, mean over letters [95% interval]")
for name, table, deleted in [("holes, without the winner", wrong_without, "the winner"), ("these words, without the letter's latent", wrong_covered, "the letter's latent")]:
    mean, low, high = utils.interval_over_letters([table[deleted][c] - table["nothing"][c] for c in holes])
    print(f"{name:<41} {mean:+.0%} [{low:+.0%}, {high:+.0%}]")

print("\nletter margin lost on these words, mean over letters")
for name, deleted in deletions.items():
    lost = [drop("B", rows, delete_latents(x["B"][rows], codes["B"][rows], W_dec, deleted[c])).mean().item() for c, rows in covered.items()]
    print(f"{name:<29} {np.mean(lost):.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">words on which the letter's latent is on
deleted                       wrong first letters on prompt B, mean over letters [95% interval]
nothing                          1% [0%, 2%]
the letter's latent             18% [11%, 24%]
the most active other latent     4% [3%, 5%]
both                            46% [39%, 52%]

added to what's wrong anyway, mean over letters [95% interval]
holes, without the winner                 +29% [+24%, +34%]
these words, without the letter's latent  +17% [+11%, +23%]

letter margin lost on these words, mean over letters
nothing                       -0.00
the letter's latent           0.70
the most active other latent  0.12
both                          2.25</pre>

</details>

**Question:** how much does Gemma need the letter's latent on the words it's on for?

<details>
<summary>Answer</summary>

Less than a hole needs its winner. The two groups don't start from the same error rate, so compare what each deletion *adds*: 17 points without the letter's latent, against 29 without a hole's winner. Gemma still spells about four out of five of these words without it.

Deleting the most active other latent adds only 3 points, but deleting both adds 45. Is that more than the two on their own? Careful: an answer flips only when the right letter has lost its whole lead. Two small losses can each leave a word standing and knock it over together. So the errors needn't add up, even if the losses do.

The letter margin has no such threshold. Alone, the two deletions cost 0.70 and 0.12, which makes 0.82. Together they cost 2.25. So the losses don't simply add up either. One possible explanation is that each of the two latents can partly stand in for the other. This table doesn't show whether that's how it works.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- For words like `short`, the latent that matters most for the first letter is one whose dashboard says something else: *this is the word `short`*.
- We picked the winner on one prompt and measured it on another, because the best of a hundred looks good even when nothing is going on. For some words nothing was, and the winner belonged to the prompt.
- Deleting it makes Gemma misspell about a third of the words, and deleting a random latent changes nothing. So the effect is real, and it's far from the whole story.
- On the words it's on for, deleting the letter's own latent adds 17 points of errors, against 29 for the winners in the holes. Deleting it together with the most active other latent costs far more than the two deletions on their own.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ The Feature, Cut in Two
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
There's a boring explanation for everything in 2️⃣. Deleting the latent for `short` may simply delete the *word*. If Gemma no longer knows which word it's looking at, how could it say what the word starts with? Then the latent wouldn't hold the letter at all. It would hold the word, and some later layer would look up the letter.

How could we tell? Whatever the latent says, it says with one vector, its contribution. And a vector can be cut into two pieces:

- the **letter piece**: the part of the contribution that points along the letter's own direction;
- **the rest**: everything at right angles to that direction.

(Both names are ours.) The letter's direction is the difference of averages from Part 1. You should know that it's our second choice. With the first, the weight vector of a linear probe, the experiment below came out differently. We settled on the averages using three letters, and then checked them on nine others, on new prompts and on unused words.
The Bonus shows both, and what went wrong.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - what would each story predict?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

No code for this one. Here are the two stories:

- **Word lookup.** The latent says which word this is. Later layers first settle which word they're looking at, and then recall how that word is spelled.
- **Absorption.** The latent also says "S", in the same way the S latent would have said it. Later layers read the letter directly from there, whichever latent wrote it. The S latent can stay silent because this one has *absorbed* its job.

For each story, does Gemma's answer survive if we delete...

| we delete | word lookup | absorption |
| --- | --- | --- |
| only the letter piece | ? | ? |
| only the rest | ? | ? |

Then two more questions:

1. Suppose that deleting the letter piece breaks the spelling. A sceptic says: "you pushed the activation, and of course something broke". What would you delete to answer that?
2. The rest is about five times as long as the letter piece. In which of the two rows does that make the result more convincing, and in which one less?

<details>
<summary>Answer</summary>

| we delete | word lookup | absorption |
| --- | --- | --- |
| only the letter piece | survives | **breaks** |
| only the rest | **breaks** | survives |

Told like this, the two stories disagree in both rows. (Keep the words "told like this" in mind: we'll come back to them.)

1. Something of the *same length* that isn't the letter piece: a random direction, another letter's direction, or the rest, shortened to the length of the letter piece. If the sceptic is right, they all break the spelling too.
2. If the long piece breaks the spelling, that could be due to its length alone. If the *short* piece breaks it and the long one doesn't, length can't be the reason. That would be the most convincing outcome.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `split_contribution`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

`contribution` has one row per word, and `direction` is a single vector of any length. Return the two pieces, `(letter_piece, rest)`, both shaped like `contribution`. The letter piece points along `direction` (or against it), the rest is
at right angles to it, and together they add up to the contribution.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def split_contribution(
    contribution: Float[Tensor, "word d_model"], direction: Float[Tensor, "d_model"]
) -> tuple[Float[Tensor, "word d_model"], Float[Tensor, "word d_model"]]:
    """The part of each contribution along `direction`, and the rest."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    unit = direction / direction.norm()
    piece = (contribution @ unit)[:, None] * unit
    return piece, contribution - piece
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_split_contribution(split_contribution)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

How far does a vector reach along a direction of length 1? And should the answer change if someone hands you `3 * direction`?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now cut the contribution of `short`'s winner, and ask Gemma three times on prompt B.

**Make a prediction first:** which of the two cuts will change Gemma's answer, the short piece or the long one? And if Gemma no longer says S, what will it say?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

contribution = {c: codes["B"][holes[c], winner[c]["latent"]][:, None] * W_dec[winner[c]["latent"]] for c in holes}

i = holes[S].tolist().index(short)
letter_piece, rest = split_contribution(contribution[S][[i]], letter_direction[S])
row = holes[S][[i]]
short_logits = {
    name: gemma.answer(word_ids[row], "B", replace=x["B"][row] - removed).letter_logits[0]
    for name, removed in [("nothing", 0 * rest), ("only the letter piece", letter_piece), ("only the rest", rest)]
}
print(f"latent {winner[S]['latent'][i]} writes a vector of length {contribution[S][i].norm():.1f}: letter piece {letter_piece.norm():.1f}, rest {rest.norm():.1f}\n")
print("deleted                  the three most likely letters")
for name, logits in short_logits.items():
    print(f"{name:<24} " + ", ".join(f"{LETTERS[k]} {logits[k]:.1f}" for k in logits.topk(3).indices.tolist()))
short_lengths = (letter_piece.norm().item(), rest.norm().item())
utils.plot_word_cut("short", short_lengths, short_logits)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/short_cut.png" width="640">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">latent 1085 writes a vector of length 50.8: letter piece 10.0, rest 49.8

deleted                  the three most likely letters
nothing                  S 24.5, O 20.1, C 19.5
only the letter piece    H 22.8, S 22.2, O 22.1
only the rest            S 24.5, L 18.9, H 18.8</pre>

</details>

**Question:** which story does `short` speak for? Would you publish it?

<details>
<summary>Answer</summary>

Absorption. The piece that's a fifth of the length decides the answer: without it, Gemma says H. Take away the long piece instead, nearly everything the latent wrote, and Gemma still says S.

But this is one word, and nobody has tried a random push of the same length yet. That's the next exercise.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `compare_cuts`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Now the full comparison, for all the holes of one letter. `ask(removed)` takes one vector per word, subtracts it from the word's activation, and returns Gemma's answers. Call it once for each of these deletions, and return its results in a
dictionary with these keys, in this order:

- `"nothing"`: zeros. How often is Gemma wrong anyway?
- `"only the letter piece"` and `"only the rest"`;
- `"the rest, shortened"`: the rest, scaled down for every word to the length of *that word's* letter piece;
- one entry for each item in `controls`, a dictionary that maps a name to a direction. Remove a vector along that direction which is as long as the word's letter piece. Where the letter piece points *against* the letter's direction,
  this one should point against the control's direction too.

The controls' directions can have any length. And some winners are off on prompt B, so their contribution is a row of zeros. For those words, every deletion should be zeros too, and not `nan`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def compare_cuts(
    contribution: Float[Tensor, "word d_model"],
    direction: Float[Tensor, "d_model"],
    controls: dict[str, Float[Tensor, "d_model"]],
    ask: Callable[[Tensor], utils.Answers],
) -> dict[str, utils.Answers]:
    """What the model answers after each cut, and after controls that are as long as the letter piece."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    letter_piece, rest = split_contribution(contribution, direction)
    size = (contribution @ direction / direction.norm())[:, None]  # signed: negative if the piece points backwards
    removed = {
        "nothing": t.zeros_like(contribution),
        "only the letter piece": letter_piece,
        "only the rest": rest,
        "the rest, shortened": t.nn.functional.normalize(rest, dim=1) * size.abs(),  # zeros stay zeros
    }
    for name, other in controls.items():
        removed[name] = size * other / other.norm()
    return {name: ask(vectors) for name, vectors in removed.items()}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_compare_cuts(compare_cuts)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

One number per word fixes the length of all three controls: how far the contribution reaches along the letter's direction. Which sign does it have, and which of the controls should keep that sign?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** across all these letters and words, how often will Gemma be wrong without the letter piece? You've seen what happens when the *whole* contribution goes: 34%.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

generator = t.Generator().manual_seed(1)
cuts = {}
for c, rows in holes.items():
    others = [k for k in holes if k != c]
    controls = {
        "another letter's direction": letter_direction[others[int(t.randint(len(others), (1,), generator=generator))]],
        "a random direction": t.randn(x["B"].shape[1], generator=generator).to(device),
    }
    cuts[c] = compare_cuts(
        contribution[c], letter_direction[c], controls, lambda removed: gemma.answer(word_ids[rows], "B", replace=x["B"][rows] - removed)
    )

wrong = {name: {c: share_wrong(cuts[c][name], rows) for c, rows in holes.items()} for name in cuts[S]}
print("deleted                       wrong first letters, mean over letters [95% interval]")
for name, by_letter in wrong.items():
    mean, low, high = utils.interval_over_letters(list(by_letter.values()))
    print(f"{name:<28}  {mean:>4.0%} [{low:.0%}, {high:.0%}]")
extra, low, high = utils.interval_over_letters([wrong["only the letter piece"][c] - wrong["only the rest"][c] for c in holes])
print(f"\nletter piece minus rest: {extra:+.0%} [{low:+.0%}, {high:+.0%}], larger in {sum(wrong['only the letter piece'][c] > wrong['only the rest'][c] for c in holes)} of {len(holes)} letters")
utils.plot_cut_in_two("short", short_lengths, short_logits, wrong)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/cut_in_two.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">deleted                       wrong first letters, mean over letters [95% interval]
nothing                         5% [3%, 8%]
only the letter piece          34% [27%, 42%]
only the rest                   3% [1%, 5%]
the rest, shortened             4% [2%, 7%]
another letter's direction      7% [3%, 13%]
a random direction              5% [3%, 8%]

letter piece minus rest: +31% [+24%, +38%], larger in 12 of 12 letters</pre>

</details>

**Question:** what does the table say about the two stories, and about the sceptic?

<details>
<summary>Answer</summary>

**Absorption, so far.** Deleting the letter piece makes Gemma get 34% of the words wrong, as many as deleting the whole contribution. Deleting the rest, which is five times longer, gives 3%, no more than deleting nothing. Word lookup, as we told it, predicted the opposite.

**The sceptic is wrong.** The three controls push the activation exactly as far as the letter piece does, and on average next to nothing happens. It isn't the size of the push that matters, but its direction.

This is what you'd expect from **feature absorption** (Chanin et al.): the latent for a word has absorbed the direction of a more general feature, and the general latent goes silent. They found it with ablations of whole latents. The cut shows which *part* of the latent the spelling reacts to.

We ran this twice more, with another split or with unused words, and with other prompts. The letter piece added 31 and 28 percentage points of errors, and the rest at most 1. (These percentages are means over the letters: first the share of wrong words within each letter, then the average.)
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Optional.** Did you notice the grey dot that sticks out, at about a third? For the words of one letter, another letter's direction *did* do damage. The next cell tries every letter's direction on the words of every letter.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

unit = {c: direction / direction.norm() for c, direction in letter_direction.items()}
table = t.zeros(len(holes), len(holes))
for i, (c, rows) in enumerate(holes.items()):
    size = (contribution[c] @ unit[c])[:, None]
    for k, other in enumerate(holes):
        table[i, k] = share_wrong(gemma.answer(word_ids[rows], "B", replace=x["B"][rows] - size * unit[other]), rows)

off_diagonal = table.masked_fill(t.eye(len(holes), dtype=bool), 0)
print(f"the word's own letter: {table.diag().mean():.0%} wrong, any other letter: {off_diagonal.sum() / (len(holes) * (len(holes) - 1)):.0%}")
print("the three largest entries off the diagonal:")
for index in off_diagonal.flatten().topk(3).indices.tolist():
    c, other = list(holes)[index // len(holes)], list(holes)[index % len(holes)]
    print(f"    words with {LETTERS[c]}, direction of {LETTERS[other]}: {off_diagonal.flatten()[index]:.0%} wrong; cosine of the two directions {unit[c] @ unit[other]:.2f}")
utils.plot_every_direction(table, [LETTERS[c] for c in holes])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/every_direction.png" width="640">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output, and what it says about the grey dot</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">the word's own letter: 34% wrong, any other letter: 6%
the three largest entries off the diagonal:
    words with I, direction of E: 33% wrong; cosine of the two directions 0.39
    words with I, direction of A: 30% wrong; cosine of the two directions 0.25
    words with I, direction of L: 20% wrong; cosine of the two directions -0.12</pre>

The diagonal is what we've measured already. Off the diagonal, two cells stand out, and both are in the row of I: its words suffer when you push along the direction of E or A.
All three are vowels, and their directions have something in common: the cosines with I are 0.39 and 0.25. So if you push along E, you also push a little along I. That doesn't explain everything: L comes third with 20%, and its cosine with I is slightly negative.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Can the word lookup be saved?

We told the word lookup in a way that made it easy to beat. Here's a better version. Later layers take the *nearest* of all the words they know, and recall that word's spelling. If you cut something out of `short`, the nearest word may be another one.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - save the word lookup

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

You're now the lawyer of the other side. Build a tiny world in which a pure lookup passes our experiment.

The world has two axes: the letter S, and everything else. `short` sits at `(1, 5)`, so its letter piece is `(1, 0)` and its rest is `(0, 5)`. There's one other word, `hat`. The model uses both axes to find the nearer of the two words, and returns that word's first letter (`utils.nearest_word`). It never reads a letter off the first axis.

Where does `hat` have to be, so that this model does what Gemma did? It should say S if nothing is deleted, **H** without the letter piece, S without the rest, and S if the rest is shortened to the length of the letter piece.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def save_the_lookup() -> tuple[float, float]:
    """The place of `hat`: (letter S, everything else)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return 0.0, 5.0
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_save_the_lookup(save_the_lookup)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Draw it on paper. Where does each of the four deletions leave `short`?
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

places = {"short": (1.0, 5.0), "hat": save_the_lookup()}
toy_short = t.tensor([places["short"]])
toy = compare_cuts(toy_short, t.tensor([1.0, 0.0]), {}, lambda removed: utils.nearest_word(toy_short - removed, places))
for name, nearest in toy.items():
    print(f"delete {name:<24} the nearest word is {nearest[0]:<6} so the model says {nearest[0][0].upper()}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">delete nothing                  the nearest word is short  so the model says S
delete only the letter piece    the nearest word is hat    so the model says H
delete only the rest            the nearest word is short  so the model says S
delete the rest, shortened      the nearest word is short  so the model says S</pre>

</details>

So our experiment can't rule out the word lookup. It only ruled out the clumsy version of it.

**Question:** you may ask Gemma other things about the same vector: prompt B has more endings, such as `ends with` or `written again is`. Which question would give the lookup away?

<details>
<summary>Answer</summary>

When the lookup says H, it doesn't misread the first letter of `short`. It takes the word for `hat`! So ask which word it is: "The word short written again is".

- **Word lookup** has settled on one word, and every answer has to fit it. If the first letter is now H, Gemma must write `hat`, or some other word with H.
- **Absorption** says that the first letter is read from its own direction. So Gemma writes `short`, and claims at the same time that it begins with H.

There's one thing to check first: do both answers go by *this* vector? We'll test that by putting in the whole vector of another word.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `swap_letter_piece`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

We can be bolder than a deletion. If Gemma reads the first letter from a direction, we should be able to *forge* it: take out the S and write a T.

Return the contribution with its letter piece replaced. The new piece points along `new_direction`, and it's `factor` times as long as the old one. The rest stays as it is.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def swap_letter_piece(
    contribution: Float[Tensor, "word d_model"],
    direction: Float[Tensor, "d_model"],
    new_direction: Float[Tensor, "word d_model"],
    factor: float = 1.0,
) -> Float[Tensor, "word d_model"]:
    """The contribution, with another letter's piece in the place of its own. Each word has a new direction of its own."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    letter_piece, rest = split_contribution(contribution, direction)
    length = letter_piece.norm(dim=1, keepdim=True)
    return rest + factor * length * new_direction / new_direction.norm(dim=1, keepdim=True)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_swap_letter_piece(swap_letter_piece)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now ask both questions about the same vectors, first for `short`.

**Make a prediction first:** we take out the S of `short` and write T, P, M, A or C. What will Gemma say the word begins with? And what will it write when you ask for the word again?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

at = holes[S].tolist().index(short)
row, own_contribution = holes[S][[at]], contribution[S][[at]]
base = x["B"][row] - own_contribution
table_word = words.index("table")
versions = {"short, untouched": x["B"][row], "without its S": base + split_contribution(own_contribution, letter_direction[S])[1]}
for new in "TPMAC":
    versions[f"S replaced by {new}"] = base + swap_letter_piece(own_contribution, letter_direction[S], letter_direction[LETTERS.index(new)][None])
versions["the whole vector of table"] = x["B"][[table_word]]

forged = []
print("the vector at the word        begins with   written again is")
for name, vector in versions.items():
    begins, again = (gemma.tokenizer.decode(gemma.answer(word_ids[row], prompt, replace=vector).top_token).strip() for prompt in ["B", "B, written again"])
    forged.append((name, begins, again))
    print(f"{name:<29} {begins:<13} {again}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">the vector at the word        begins with   written again is
short, untouched              S             short
without its S                 H             short
S replaced by T               T             short
S replaced by P               P             short
S replaced by M               M             short
S replaced by A               A             short
S replaced by C               C             short
the whole vector of table     T             table</pre>

</details>

Gemma writes `short`, and in the same breath it says that the word begins with whatever letter we wrote into it.

Again, that's one word. So let's take all the holes with a letter piece of at least 2 for which Gemma gets both answers right to begin with. The new letter is drawn at random for every word, but never its second choice from before, because that one might come up anyway.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rows = t.cat(list(holes.values()))
own = letter[rows]
piece_length = t.cat([(contribution[c] @ letter_direction[c] / letter_direction[c].norm()).abs() for c in holes])
generator = t.Generator().manual_seed(3)
vectors = {name: [] for name in ["nothing changed", "whole vector of another word", "letter piece deleted", "letter piece replaced", "replaced, twice as long"]}
new_letters, other_words, by_chance = [], [], []
held_out = (~train & spelled["B"]).nonzero().flatten()
for c, r in holes.items():
    new, chance = utils.draw_new_letters(answers["B"].letter_logits[r], c, list(holes), generator)
    pool = held_out[letter[held_out] != c]
    other = pool[t.randint(len(pool), (len(r),), generator=generator).to(device)]
    new_direction = t.stack([letter_direction[k] for k in new.tolist()])
    base = x["B"][r] - contribution[c]
    vectors["nothing changed"].append(x["B"][r])
    vectors["whole vector of another word"].append(x["B"][other])
    vectors["letter piece deleted"].append(base + split_contribution(contribution[c], letter_direction[c])[1])
    vectors["letter piece replaced"].append(base + swap_letter_piece(contribution[c], letter_direction[c], new_direction))
    vectors["replaced, twice as long"].append(base + swap_letter_piece(contribution[c], letter_direction[c], new_direction, factor=2))
    new_letters.append(new)
    other_words.append(other)
    by_chance.append(t.full((len(r),), chance))

new_letters, other_words = t.cat(new_letters), t.cat(other_words)
says = {name: {q: gemma.answer(word_ids[rows], q, replace=t.cat(v)).top_token for q in ["B", "B, written again"]} for name, v in vectors.items()}
start = says["nothing changed"]
fair = (start["B"] == gemma.letter_ids[own]) & (start["B, written again"] == word_ids[rows]) & (piece_length >= 2)
print(f"{fair.sum()} holes with a letter piece of at least 2, on which Gemma gets both answers right\n")
print("                                begins with            written again is")
print("the vector at the word          old letter  written   old word   word written in")
two_questions = {}
for name, answer in says.items():
    whole_vector = name == "whole vector of another word"
    old_letter, old_word = (answer["B"] == gemma.letter_ids[own])[fair], (answer["B, written again"] == word_ids[rows])[fair]
    target = letter[other_words] if whole_vector else new_letters
    new_letter = f"{(answer['B'] == gemma.letter_ids[target])[fair].float().mean():.0%}" if whole_vector or "replaced" in name else "-"
    new_word = f"{(answer['B, written again'] == word_ids[other_words])[fair].float().mean():.0%}" if whole_vector else "-"
    two_questions[name] = (old_letter.float().mean().item(), old_word.float().mean().item())
    print(f"{name:<30} {two_questions[name][0]:>11.0%} {new_letter:>8} {two_questions[name][1]:>10.0%} {new_word:>17}")

fooled = fair & (says["letter piece deleted"]["B"] != gemma.letter_ids[own])
still = (says["letter piece deleted"]["B, written again"] == word_ids[rows])[fooled].float().mean()
print(f"\n{fooled.sum()} words get a wrong first letter when the letter piece is deleted; {still:.0%} of these words are written again correctly")
print(f"a random guess would hit the new letter in {t.cat(by_chance)[fair.cpu()].mean():.0%} of the cases")
utils.plot_two_questions(forged, two_questions, int(fair.sum()))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/two_questions.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">372 holes with a letter piece of at least 2, on which Gemma gets both answers right

                                begins with            written again is
the vector at the word          old letter  written   old word   word written in
nothing changed                       100%        -       100%                 -
whole vector of another word            0%     100%         0%               99%
letter piece deleted                   59%        -        99%                 -
letter piece replaced                  37%      48%        99%                 -
replaced, twice as long                15%      82%        98%                 -

152 words get a wrong first letter when the letter piece is deleted; 99% of these words are written again correctly
a random guess would hit the new letter in 10% of the cases</pre>

</details>

(These are shares of the 372 words, not means over letters. The first row is 100% because we chose the words that way.)

**Question:** what is ruled out now, and what isn't? What can a stubborn lawyer still say?

<details>
<summary>Answer</summary>

**The test is fair.** With the whole vector of another word, Gemma writes that other word and gives its first letter. So both answers go by this vector, whatever the first layers may have passed on before.

**One shared decision is out.** Suppose later layers first settle which word this is, and then answer both questions from that decision. Then a word with a wrong first letter would have to be copied wrongly too. Look at the 152 words that get a wrong first letter: this story predicts that 0% of them are written correctly, and it's 99%. Nothing was mistaken for
`hat`.

**And the letter can be forged**, for `short` always, and for all the words in 48% of the cases with a piece as long as the old one. A random guess would be right 10% of the time. With a piece twice as long it's 82%.

The lawyer can still say:

- "There are two lookups, one for the spelling and one for the copy, and they go by different parts of the vector." We can't exclude that. But a lookup for the spelling that goes by the letter's direction *is* a way of reading the letter.
- "Your vector only pushes the answer towards a letter. It doesn't show how Gemma normally gets there." For the forged letters, that's fair. The deletion is the better evidence, because there we only took away something that Gemma's own latent had written.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Two bars we missed

Before the first run of this experiment, we wrote down what we'd ask for. Then we repeated it in a separate run, which isn't in this notebook, on 418 holes that play no part here.

| what we asked for | what we got |
|---|---|
| words with a wrong first letter are still copied correctly: at least 90% | 99%, and 99% in the separate run |
| in those words, the right copy has a median probability of at least 0.80 | **missed:** 0.60 |
| the new letter comes out with a piece of the old length: at least 30% | 48%, and 49% in the separate run |
| if none of the 20 nearest words begins with the new letter, it comes out at most 15 points less often | **missed:** 20 points less (separate run) |

The first miss: before the cut, the same words only reach 0.67. So the clean condition already missed this bar, and we should have checked that before we set it. The cut makes Gemma a little less sure of the word, though it stays the first choice.

The second miss is a real limit. In the separate run, we wrote nearly every other letter into every word, which gives 3,054 pairs of a word and a new letter. Then we looked for the words whose own vectors are nearest to the forged one (by distance or by angle, whichever ranks a word higher). If one of the 20 nearest begins with the new letter, that letter comes out in 55% of the pairs, and otherwise in 30%. That's 25 points.
Some letters are easier to forge than others, though, so we had fixed the comparison *within* each new letter. That gives the 20 points in the table.

It gets weaker step by step: 63% if the nearest word with the new letter is among the first 5, 56% if it's number 6 to 10, then 48% (11 to 20), 33% (21 to 50) and 20% (further away). So the neighbours of a word go together with how easily its spelling can be forged. That's an association: we haven't changed the neighbours of any word, and we don't know what's behind it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What does Gemma say instead?

Without its letter piece, `short` became a word with H. Here is what happened to the other S-words that broke.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

said = {c: cuts[c]["only the letter piece"].letter_logits.argmax(1) for c in holes}
broken = {c: (cuts[c]["only the letter piece"].top_token != gemma.letter_ids[c]) & (cuts[c]["nothing"].top_token == gemma.letter_ids[c]) for c in holes}
print(", ".join(f"{words[i]} → {LETTERS[k]}" for i, k in zip(holes[S][broken[S]].tolist(), said[S][broken[S]].tolist())))

pairs = [(words[i], LETTERS[k].lower()) for c in holes for i, k in zip(holes[c][broken[c]].tolist(), said[c][broken[c]].tolist())]
print(f"\nin all letters, {len(pairs)} words broke; for {sum(k in word[1:] for word, k in pairs) / len(pairs):.0%} of them, the wrong answer is a later letter of the same word")
no_letter = sum((~t.isin(cuts[c]["only the letter piece"].top_token, gemma.letter_ids)).sum().item() for c in holes)
print(f"answers that aren't a letter at all: {no_letter}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">spec → P, small → M, stock → T, support → P, seem → E, short → H, study → U, several → V, simple → P, story → T, soft → F, section → E, sound → O, surface → U, screen → C, stream → T, station → T, supply → P, speak → P, street → T, shape → H

in all letters, 156 words broke; for 95% of them, the wrong answer is a later letter of the same word
answers that aren't a letter at all: 0</pre>

</details>

That's striking. It looks as if we'd taken the first letter off the word, and Gemma moved on to the next ones!
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - rule out the boring explanation

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Before you tell anyone, look for a duller reading. Perhaps the later letters were Gemma's second choice all along. Write the function that can check this. For each word, return

- `lead`: the logit of the word's own letter, minus the largest logit among the *other* 25 letters (negative if another letter is ahead);
- `second`: the index of that other letter.

Don't change `letter_logits` in place: we still need it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def runner_up(letter_logits: Float[Tensor, "word 26"], letter: Int[Tensor, "word"]) -> tuple[Float[Tensor, "word"], Int[Tensor, "word"]]:
    """How far each word's own letter is ahead of the best other letter, and which letter that is."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    own = letter_logits.gather(1, letter[:, None])
    best_other, second = letter_logits.scatter(1, letter[:, None], -t.inf).max(dim=1)
    return own[:, 0] - best_other, second
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_runner_up(runner_up)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The own letter mustn't be able to win the maximum. What value could you put in its place first? `scatter` (without the underscore) returns a new tensor.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

broke = t.cat(list(broken.values()))  # in the order of `rows` and `own`
new_answer = t.cat(list(said.values()))
lead, second = runner_up(answers["B"].letter_logits[rows], own)  # before anything is deleted
in_word = t.tensor([LETTERS[k].lower() in words[i][1:] for i, k in zip(rows.tolist(), second.tolist())], device=device)
print("among the words that broke:")
print(f"    the second choice before the cut was already a later letter of the word: {in_word[broke].float().mean():.0%}")
print(f"    the wrong answer after the cut is that second choice:                    {(new_answer == second)[broke].float().mean():.0%}")
for word in ["small", "short"]:
    at = rows == words.index(word)
    print(f"`{word}`: second choice before the cut {LETTERS[second[at]]}, answer after the cut {LETTERS[new_answer[at]]}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">among the words that broke:
    the second choice before the cut was already a later letter of the word: 95%
    the wrong answer after the cut is that second choice:                    84%
`small`: second choice before the cut M, answer after the cut M
`short`: second choice before the cut O, answer after the cut H</pre>

</details>

So the dull reading wins. Gemma's second choice for `small` was M before we touched anything, and the cut didn't put a new letter there. It removed the first choice, and the second one moved up. (Not always: for `short` the second choice was
O, and H overtook it.)
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which words break?

Two thirds of the words are still spelled correctly without their letter piece. Why those?

Think of a race. The right letter starts with some lead over the runner-up, and the cut pushes it back. We know both numbers *before* we cut anything: the lead, from `runner_up`, and the length of the letter piece.

**Make a prediction first:** where in a plot of these two numbers will the broken words be?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

was_right = t.cat([cuts[c]["nothing"].top_token == gemma.letter_ids[c] for c in holes])
fifth = t.bucketize(piece_length, t.quantile(piece_length[was_right], t.tensor([0.2, 0.4, 0.6, 0.8], device=device)))
print("length of the letter piece    words that break")
for k in range(5):
    group = was_right & (fifth == k)
    print(f"{piece_length[group].min():>10.1f} to {piece_length[group].max():<10.1f} {broke[group].float().mean():>12.0%}")
winners = t.cat([winner[c]["latent"] for c in holes])
print("\nletter piece      share of the holes   words their winner is on for (median): prompt A   prompt B")
for name, group in [("shorter than 2", piece_length < 2), ("2 or longer", piece_length >= 2)]:
    print(f"{name:<16} {group.float().mean():>19.0%} {n_on['A'][winners[group]].median():>48,} {n_on['B'][winners[group]].median():>10,}")
utils.plot_breaks(piece_length[was_right], lead[was_right], broke[was_right], [words[i] for i in rows[was_right].tolist()], label=["short", "small", "special"])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/which_words_break.png" width="720">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">length of the letter piece    words that break
       0.0 to 0.1                  0%
       0.1 to 5.7                  8%
       5.7 to 8.2                 28%
       8.2 to 10.4                40%
      10.4 to 18.6                74%

letter piece      share of the holes   words their winner is on for (median): prompt A   prompt B
shorter than 2                   28%                                           11,999         40
2 or longer                      72%                                               28         25</pre>

</details>

**Question:** so why does Gemma still spell most of the words? And what about the words at the left edge?

<details>
<summary>Answer</summary>

The longer the letter piece and the smaller the lead, the more often a word breaks, so most of the orange points are in the lower right corner. Among the words with the longest pieces, 74% break. That's a trend and not a forecast for each word: where the two colours mix, these two numbers don't settle it.

At the left edge, the letter piece has a length of about zero. That's more than a quarter of the holes, and you've met their winners before: most of them belong to prompt A, like latent 2854. On prompt B they're off or nearly off,
so there was nothing to cut. We don't know where Gemma keeps the letter of these words, so we can't claim that every hole is explained this way.

And it's a rule for holes. In a separate run, we tried pushes of the same length on the words whose letter latent is on, and only about half as many of them broke. Those words reach further along the letter's direction to begin with.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
One more check, on a sentence that you may have formed in your head: "the short piece does all the damage". We only know that the two deletions break *equally many* words. Are they the same words?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def fails_without(removed: dict[int, Tensor]) -> Bool[Tensor, "hole"]:
    """For every hole of every letter: right when nothing is deleted, wrong on prompt B after `removed[c]` is subtracted."""
    wrong_now = [gemma.answer(word_ids[r], "B", replace=x["B"][r] - removed[c]).top_token != gemma.letter_ids[c] for c, r in holes.items()]
    return t.cat(wrong_now) & was_right


without_whole = fails_without(contribution)
print(f"without the whole contribution {without_whole.sum()} words fail, without the letter piece {broke.sum()}")
print(f"of the words that fail without the whole contribution, {broke[without_whole].float().mean():.0%} also fail without the letter piece")

generator, shuffled = t.Generator().manual_seed(2), []
for _ in range(20):  # each word gets a letter piece as long as that of some other word with the same letter
    borrowed = {c: contribution[c][t.randperm(len(r), generator=generator).to(device)] for c, r in holes.items()}
    without_borrowed = fails_without({c: split_contribution(borrowed[c], letter_direction[c])[0] for c in holes})
    shuffled.append(without_borrowed[without_whole].float().mean().item())
print(f"... and without a letter piece borrowed from another word of the same letter: {np.mean(shuffled):.0%} (at most {max(shuffled):.0%} in 20 draws)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">without the whole contribution 158 words fail, without the letter piece 156
of the words that fail without the whole contribution, 63% also fail without the letter piece
... and without a letter piece borrowed from another word of the same letter: 38% (at most 45% in 20 draws)</pre>

</details>

**Question:** is the sentence true?

<details>
<summary>Answer</summary>

No. The two deletions break about the same *number* of words, but more than a third of them are different words. So the rest does play a part when it goes together with the letter piece: it saves some words and breaks others. Equal averages can hide that, and only the answers word by word show it.
</details>

<details>
<summary>Optional: why did we borrow pieces from other words?</summary>

63% needs something to be compared with. The borrowed pieces tell us what the overlap would be if the word's own piece didn't matter, and all that counted was a push of a typical length: 38%. So the length of a word's *own* letter piece says something about that word.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Pick your own words. The function below finds the latent that holds a word's letter, cuts its contribution in two, and tells you what Gemma says. Try `phone` and `knife`, whose first letter isn't what you hear. Can you find a word that breaks without *the rest*?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def cut_word(word: str) -> None:
    """Find the latent that holds the word's first letter, cut its contribution in two, and print Gemma's answers."""
    row, c = t.tensor([words.index(word)], device=device), LETTERS.index(word[0].upper())
    skip = latents.get(c, [])
    is_on = bool((codes["A"][row][:, skip] > 0).any())
    latent = who_holds_it(row, x, codes, W_dec, skip, drop)["latent"]
    direction = x["A"][train & (letter == c)].mean(0) - x["A"][train & (letter != c)].mean(0)
    piece, rest = split_contribution(codes["B"][row, latent][:, None] * W_dec[latent], direction)
    said = [LETTERS[gemma.answer(word_ids[row], "B", replace=x["B"][row] - cut).letter_logits.argmax()] for cut in [0 * piece, piece, rest]]
    print(
        f"{word:<10} the letter's latents are {'on    ' if is_on else 'silent'}   latent {latent.item():>5} writes {piece.norm():>4.1f} + {rest.norm():>4.1f}"
        f"   Gemma says {said[0]}, without the letter piece {said[1]}, without the rest {said[2]}"
    )


for word in ["short", "sunset", "phone", "knife", "hour"]:
    if word in words:
        cut_word(word)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">short      the letter's latents are silent   latent  1085 writes 10.0 + 49.8   Gemma says S, without the letter piece H, without the rest S
sunset     the letter's latents are on       latent  8523 writes  2.9 + 16.3   Gemma says S, without the letter piece S, without the rest S
phone      the letter's latents are silent   latent  6711 writes  7.3 + 53.7   Gemma says P, without the letter piece F, without the rest P
knife      the letter's latents are on       latent 14817 writes  2.6 + 27.8   Gemma says K, without the letter piece K, without the rest K
hour       the letter's latents are on       latent  2854 writes  0.0 +  0.0   Gemma says H, without the letter piece H, without the rest H</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- What the latent for a word writes has a short piece along the letter's direction and a much longer rest. The spelling reacts when the short piece is missing, and hardly when only the rest is.
- That alone doesn't rule out a word lookup. A second question about the same vector rules out one version of it, in which a single decision about the word stands behind both answers: Gemma still writes the word correctly while it gets the first letter wrong.
- You can often forge the letter. It works more often if a word with the new letter is nearby, and we can't explain that part.
- Controls of the same length do next to nothing. It's the direction of the push that matters, and not its size.
- The wrong answers look like the word's next letters. That's mostly because these letters were Gemma's second choice before the cut.
- Most words survive the cut. The risk grows with the length of the letter piece and shrinks with the lead, and you know both beforehand. Equal averages don't mean equal words, so compare the answers word by word.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Would a Better Dictionary Help?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Why would a dictionary do this? It has an S latent, and the S latent works. It could simply leave it on for `short`. Maybe we were unlucky with this one dictionary, and another one gets it right. Before we look at others, let's think about what training rewards.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - what does a hole save?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Pencil and paper again. Here is the smallest world in which a hole can open. Every word is the sum of two unit vectors at right angles: a letter direction $s$, shared by all S-words, and a private direction $w$ of its own. The dictionary has an S latent that writes $s$, and one spare latent, which we give to the word `short`. Both of these
dictionaries reconstruct `short` perfectly:

- **Honest:** the spare latent writes $w$. On `short`, the S latent and the spare latent are both on.
- **With a hole:** the spare latent writes $s + w$. On `short`, only the spare latent is on.

A dictionary is trained to reconstruct its input while paying a **sparsity penalty**. In [6.1] you met two: the number of latents that are on (L0), and the sum of their activations times the lengths of their decoder rows (L1).

1. What does each dictionary pay for one occurrence of `short`, under L0 and under L1?
2. The word `short` makes up a fraction $p$ of the text. What does the hole save per token?
3. Now there are $K$ spare latents for thousands of words. Which words get one? Where do the holes open first?
4. What happens to the holes when the dictionary gets wider? And when the penalty gets stronger?
5. Which part of the training loss objects to the hole?

<details>
<summary>Hint</summary>

For L1: how long is the vector $s + w$, when $s$ and $w$ are at right angles and both have length 1?
</details>

<details>
<summary>Answer</summary>

1. Under L0, honest pays 2 and the hole pays 1. Under L1, honest pays $1 + 1 = 2$ and the hole pays $\lVert s + w \rVert = \sqrt{2} \approx 1.41$.
2. $p$ under L0, and about $0.59\,p$ under L1, times the strength of the penalty.
3. The saving grows with $p$, so the spare latents go to the **commonest** words, and that's where the holes open first.
4. A wider dictionary has more spare latents, so there are more holes, and they reach rarer words. A stronger penalty changes nothing here: it multiplies every saving by the same number, so the same words still get the same $K$ spare latents. For the strength to matter, something has to pull the other way, such as a reconstruction error that
   grows when fewer latents are on. This toy has nothing like that, so it makes no prediction for sparser dictionaries.
5. None. The S is still in the reconstruction, only under another latent's name. From the loss's point of view the hole is an improvement.

So in this toy, holes aren't an accident: the loss asks for them. Trained dictionaries have to compromise between thousands of features at once. Let's see where *their* gaps are.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Where are the gaps?

The toy says: at the common words. The function below checks that for one dictionary. It searches for each letter's latents again (another dictionary has other latents), takes the held-out words that start with the letter, and splits them into five equal groups, from the commonest fifth to the rarest. For each group it returns

- `own`: the share of words with at least one of the letter's latents on. That's the **coverage**;
- `other`: the same with the latents of the *next* letter in the list. That's the control: if it rises too, rare words simply switch on more latents.

Perfect letter latents would score 1 in `own` and 0 in `other`. Latents that are on at random would score the same in both. It also returns the `precision`: of all the held-out words that the letter's latents are on for, the share that starts with the letter.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def coverage_by_commonness(
    fires: Bool[Tensor, "word latent"],
    letter: Int[Tensor, "word"],
    train: Bool[Tensor, "word"],
    usable: Bool[Tensor, "word"],
    letters: list[int],
    n_bins: int = 5,
    min_gain: float = 0.03,
) -> dict[str, Tensor]:
    """The share of words on which the letter's latents are on, from the commonest words to the rarest."""
    latents = {c: find_letter_latents(fires[train], letter[train] == c, min_gain) for c in letters}
    own, other, precision = [], [], []
    for k, c in enumerate(letters):
        rows = (~train & usable & (letter == c)).nonzero().flatten()
        for shares, source in [(own, c), (other, letters[(k + 1) % len(letters)])]:
            covered = fires[rows][:, latents[source]].any(1).float()
            shares.append(t.stack([group.mean() for group in covered.tensor_split(n_bins)]))
        on = fires[:, latents[c]].any(1) & ~train
        precision.append((letter[on] == c).float().mean())
    return {"own": t.stack(own), "other": t.stack(other), "precision": t.stack(precision)}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Gemma Scope has five dictionaries of the same width at our layer. On ordinary text they have 315, 142, 59, 28 and 14 latents on. (For wider ones, see the Bonus.)

**Make a prediction first:** which of the five lines will be the lowest? And will every line rise from left to right?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def studied(letter: Tensor, train: Tensor, usable: Tensor) -> list[int]:
    """The letters with at least 75 words to test on."""
    return [c for c in range(26) if (~train & usable & (letter == c)).sum() >= 75]


def show_coverage(family: dict[str, dict[str, Tensor]]) -> None:
    print(f"{'':<16} covered: all  commonest fifth  rarest fifth   precision   another letter's latents: commonest, rarest fifth")
    for name, result in family.items():
        own, other = result["own"].mean(0), result["other"].mean(0)
        print(f"{name:<16} {own.mean():>12.2f} {own[0]:>16.2f} {own[-1]:>13.2f} {result['precision'].mean():>11.2f} {other[0]:>32.2f} {other[-1]:>7.2f}")


MIN_GAINS = [0.03, 0.01, 0.003]  # we'll look at the first one now, and at the others later
GEMMA_TITLE = "Gemma 2 2B: from dense to sparse"
gemma_letters = studied(letter, train, spelled["A"])
sweep = {gain: {GEMMA_TITLE: {}} for gain in MIN_GAINS}
for l0 in utils.GemmaScope.SPARSITIES:
    fires = utils.GemmaScope(l0, device).encode(x["A"]) > 0
    for gain in MIN_GAINS:
        sweep[gain][GEMMA_TITLE][f"{l0} on"] = coverage_by_commonness(fires, letter, train, spelled["A"], gemma_letters, min_gain=gain)

coverage = sweep[0.03][GEMMA_TITLE]
print(f"mean of {len(gemma_letters)} letters")
show_coverage(coverage)
utils.plot_coverage(
    {GEMMA_TITLE: {name: result["own"] for name, result in coverage.items()}},
    {GEMMA_TITLE: t.stack([result["other"].mean(0) for result in coverage.values()]).mean(0)},
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/coverage.png" width="720">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">mean of 21 letters
                 covered: all  commonest fifth  rarest fifth   precision   another letter's latents: commonest, rarest fifth
315 on                   0.62             0.59          0.66        0.22                             0.15    0.30
142 on                   0.72             0.68          0.76        0.35                             0.07    0.18
59 on                    0.82             0.63          0.93        0.78                             0.01    0.03
28 on                    0.60             0.39          0.73        0.85                             0.04    0.05
14 on                    0.39             0.26          0.52        0.81                             0.06    0.05</pre>

</details>

**Question:** compare this with what you wrote down. What does the toy get right, and what doesn't it say?

<details>
<summary>Answer</summary>

**The common words are covered least, in all five.** Every line is lowest at its left end. In our main dictionary, the letter latents cover 63% of the commonest fifth and 93% of the rarest. It's the opposite of what you'd expect from sloppy training, where rare words should suffer first. It also explains the white words on the wall in Part 1:
they're the common ones. (Nearly all the word pieces there, such as `sho` and `supp`, are blue. That isn't because they're pieces. In running text they're much rarer than their place in the list suggests, and whole words that are as rare are blue just as often.)

**In the two densest dictionaries this says little.** There, the control rises as well: with 315 latents on, from 0.15 to 0.30, while the coverage goes from 0.59 to 0.66. And their precision is 0.22 and 0.35. The latents that our search finds are on for all sorts of words, so there is no clean letter latent that *could* have holes.

**For sparser dictionaries, the toy made no prediction.** From 59 latents on to 28 and 14, coverage falls from 0.82 to 0.60 and 0.39.

So a sparser dictionary doesn't fill the gaps. It *seems* to have more of them. *Seems*, because there's a step in this measurement that we haven't questioned yet.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - fool your own measurement

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Once more, you're the other side's lawyer. Build a dictionary **without a single hole** on which our measurement still reports that the common words fall silent.

Return a table of booleans for `n_own` words with the letter, commonest first: which latents are on for which word? Every word must have at least one latent on. All the latents are perfect: none of them is ever on for a word with another letter. And yet the coverage of the commonest fifth has to come out as (nearly) 0.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def split_without_holes(n_own: int = 100) -> Bool[Tensor, "word latent"]:
    """Which latents are on for each word with the letter, commonest first. No latent is ever on for any other word."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    common = n_own // 5
    fires = t.zeros(n_own, 6, dtype=t.bool)
    fires[common:, 0] = True  # one latent for all the rarer words
    for k in range(5):  # and five small ones share the common words
        fires[k * common // 5 : (k + 1) * common // 5, 1 + k] = True
    return fires
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_split_without_holes(split_without_holes)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Which latents does `find_letter_latents` refuse to add, even though they never make a mistake? How much can a latent that's on for 4 out of 100 words raise the F1 score?
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

toy_own = split_without_holes()
toy_fires = t.cat([toy_own, toy_own, t.zeros(200, toy_own.shape[1], dtype=t.bool)])  # training words, held-out words, words with other letters
toy_letter = t.tensor([0] * 200 + [1] * 200)
toy_train = t.tensor(([True] * 100 + [False] * 100) * 2)
print("coverage of the toy, from the commonest fifth to the rarest")
for gain in MIN_GAINS:
    fifths = coverage_by_commonness(toy_fires, toy_letter, toy_train, t.ones(400, dtype=t.bool), [0, 1], min_gain=gain)["own"][0]
    print(f"    min_gain {gain:<6}", " ".join(f"{share:.2f}" for share in fifths))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">coverage of the toy, from the commonest fifth to the rarest
    min_gain 0.03   0.00 1.00 1.00 1.00 1.00
    min_gain 0.01   1.00 1.00 1.00 1.00 1.00
    min_gain 0.003  1.00 1.00 1.00 1.00 1.00</pre>

</details>

That's **feature splitting**. The letter is there for every word, but it's spread over several latents, and some of them are so small that our search threw them away. Nothing was absorbed. The number that decided it is `min_gain`, and we picked it ourselves.

So what about the real dictionaries? We measured them with all three values. And let's look at some of the small latents that the strict search turned down.

**Make a prediction first:** will the difference between the common and the rare words survive?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def show_sweep(title: str) -> None:
    """Coverage of the commonest and the rarest fifth, for each threshold, and the dictionaries whose commonest fifth isn't the lowest."""
    print("covered, commonest / rarest fifth   " + "".join(f"min_gain {gain:<9}" for gain in MIN_GAINS))
    for name in sweep[0.03][title]:
        fifths = [sweep[gain][title][name]["own"].mean(0) for gain in MIN_GAINS]
        print(f"{name:<35} " + "".join(f"{own[0]:.2f} / {own[-1]:.2f}       " for own in fifths))
    for gain in MIN_GAINS:
        for name, result in sweep[gain][title].items():
            own = result["own"].mean(0)
            if own.argmin() != 0:
                print(f"the commonest fifth isn't the lowest: {name}, min_gain {gain}, all five: " + " ".join(f"{share:.2f}" for share in own))


show_sweep(GEMMA_TITLE)
activations = utils.GemmaScope(28, device).encode(x["A"])
strict, lenient = (find_letter_latents(activations[train] > 0, letter[train] == S, gain) for gain in (0.03, 0.003))
print(f"\nwith 28 on, the strict search finds {len(strict)} S latent, the lenient one {len(lenient)}. The ones that were turned down:")
for latent in [j for j in lenient if j not in strict]:
    on = activations[:, latent] > 0
    print(f"    on for {on.sum():>4} words, {(letter[on] == S).float().mean():.0%} with S: {', '.join(word for word, _ in dashboard(activations[:, latent], words, k=7)['top'])}")
utils.plot_min_gain(sweep)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/min_gain.png" width="720">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">covered, commonest / rarest fifth   min_gain 0.03     min_gain 0.01     min_gain 0.003    
315 on                              0.59 / 0.66       0.63 / 0.70       0.70 / 0.74       
142 on                              0.68 / 0.76       0.71 / 0.79       0.76 / 0.82       
59 on                               0.63 / 0.93       0.65 / 0.94       0.66 / 0.95       
28 on                               0.39 / 0.73       0.44 / 0.77       0.49 / 0.81       
14 on                               0.26 / 0.52       0.34 / 0.60       0.46 / 0.68       
the commonest fifth isn't the lowest: 315 on, min_gain 0.003, all five: 0.70 0.71 0.70 0.69 0.74

with 28 on, the strict search finds 1 S latent, the lenient one 4. The ones that were turned down:
    on for   86 words, 93% with S: sedan, sed, septembre, sep, sediment, sab, seit
    on for  101 words, 86% with S: soy, sovere, sow, soph, sob, sober, sod
    on for   88 words, 93% with S: sta, sti, stim, stub, stu, stain, stare</pre>

</details>

<details>
<summary>Help - how should I read this figure?</summary>

Follow one colour from left to right to compare the dictionaries, and compare the solid line with the dotted one to see what the threshold does. The dotted line is the most lenient search. Where the orange lines stay below the blue ones, the commonest words are covered less than the rarest.
</details>

**Question:** what's left of "the common words are covered least" and "sparser dictionaries have more gaps"? And would you count the small latents as S latents?

<details>
<summary>Answer</summary>

**"The common words are covered least" survives.** With all three values, the commonest fifth is covered less than the rarest in every dictionary. It's also the lowest of all five groups, with one exception: in the densest dictionary, with the most lenient search, the groups are nearly level (0.69 to 0.74).

**"Sparser dictionaries have more gaps" shrinks.** With 14 latents on, the commonest fifth has a coverage of 0.26 with the strict search and 0.46 with the lenient one. A good part of the fall was made by our own search. In the dictionary of Parts 1 to 3 (59 on), the threshold hardly matters: 0.63 against 0.66.

**The small latents look like real pieces of a split letter.** All three are on mostly for S-words, one of them for words like `sta`, `sti` and `stu`. Calling their words "gaps" was our mistake.

And even the lenient search isn't the truth. Imagine a dictionary that splits the S perfectly: one latent for all the rare words, and one for each single common word. It has no holes, and every threshold here would report that the common words are missing. If you go low enough to find those latents, you'll count the latent for `short` as an S latent as well, and then there are no holes left, by
definition. So always say which search you used, and check whether your conclusion survives another one.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- In a toy, a hole saves the dictionary a little on every occurrence of the word and costs it nothing, so it opens at the commonest words first.
- In five trained dictionaries, the letter latents that we can find cover the commonest words least. That fits the toy. It doesn't show that the toy's reason is the right one.
- A letter that is split over many small latents looks just like a letter with holes, if your search is too strict. How strict it is changes the size of the effect a lot, but the commonest words were covered less than the rarest every time.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What you can claim, and why

| claim | the experiment behind it |
|---|---|
| "Starts with S" is right about the words on the dashboard, and wrong as a description of what Gemma knows. | the wall of S-words that Gemma spells correctly |
| Where the letter's latent is silent, the word's most active other latent writes more along the letter's direction, on average. | the reach along that direction, in 12 letters |
| For a word like `short`, one other latent matters for the first letter: the latent of the word itself. | every latent deleted, chosen on one prompt and measured on another |
| The spelling reacts to a short piece of what that latent writes, and hardly to the much longer rest alone. | the cut in two, with three controls of the same length |
| "Which word is it?" and "what does it begin with?" aren't both answered from one shared decision about the word. | two questions about the same vector |
| In the holes, the risk of a wrong letter grows with the length of the letter piece and shrinks with the lead. | both numbers, known before the cut, against the broken words |
| The letter latents we can find cover the commonest words least. | coverage in five sparsities, with a control and three thresholds |

And the label from the introduction? "Starts with S" would be a fine label if it came with a second sentence: *silent on set, small, short and other common words, many of which have latents of their own.*

All of this is one model and one layer. The Bonus says more about what that leaves open.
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
About 20 minutes. Five questions about runs you haven't seen, each a line or two of code away from one you have. Don't run them until you've answered.

1. Answer every question in `my_answers` below, with one sentence of reasoning in `my_reasons`.
2. Run the cell after it to score yourself with `quiz.score(my_answers)`.
3. Open each **Reveal** for the real numbers.

The right interval gives full points and any other interval gives nothing. A ranking gives one point for every pair in the right order. As in the lesson, every share of wrong letters is computed for each letter first and then averaged over the 12 letters.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q1 (Easy): half of the letter comes back

**From the lesson.** Gemma gets 5% of the first letters wrong when nothing is deleted, and 34% when the winner's whole contribution is deleted.

**This question changes.** We delete the whole contribution, and then put **half** of its letter piece back.

```diff
- replace = x["B"][rows] - contribution[c]
+ replace = x["B"][rows] - contribution[c] + 0.5 * letter_piece
```

**Question.** What share of the first letters is wrong now?

| a | b | c | d | e |
|---|---|---|---|---|
| below 1% | 1% to 3% | 3% to 15% | 15% to 30% | 30% or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q2 (Medium): the toy, with lengths from the real thing

**From the lesson.** In the toy, the letter $s$ and the private direction $w$ both had length 1. Under an L1 penalty the hole saved $2 - \sqrt 2 \approx 0.59$ on every occurrence of the word.

**This question changes.** What the latent for `short` really writes has a rest that is about five times as long as its letter piece. So let $s$ have length 1 and $w$ length **5**, still at right angles. (The penalty is still the sum of the activations times the lengths of
the decoder rows.)

```diff
- length_s, length_w = 1, 1
+ length_s, length_w = 1, 5
```

**Question.** How much does the hole save on every occurrence now?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.35 | 0.35 to 0.55 | 0.55 to 0.75 | 0.75 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q3 (Medium): the S latent goes reading

**From the lesson.** The S latent is on for 69% of the held-out S-words that Gemma spells correctly. Every word counts once.

**This question changes.** Every word counts as often as it *occurs* in 1,000 texts from the internet, GitHub, papers and so on. (We only count the words there. Whether the S latent is on for a word is still decided on prompt A.)

```diff
- s_latent_on.float().mean()
+ (s_latent_on * occurrences).sum() / occurrences.sum()
```

**Question.** For what share of the occurrences is the S latent on?

| a | b | c | d | e |
|---|---|---|---|---|
| below 10% | 10% to 40% | 40% to 60% | 60% to 80% | 80% or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q4 (Hard): ten times the push

**From the lesson.** Deleting the letter piece of the winner's contribution makes Gemma get 34% of the first letters wrong.

**This question changes.** We subtract the letter piece **ten times**. That's a push of about 60 on average, twice as long as everything the winner writes.

```diff
- removed = letter_piece
+ removed = 10 * letter_piece
```

**Question.** What share of the first letters is wrong now, over all the holes?

| a | b | c | d | e |
|---|---|---|---|---|
| below 40% | 40% to 55% | 55% to 70% | 70% to 84% | 84% or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q5 (Hard): one more thing to delete

**From the lesson.** Without the letter piece, Gemma gets 34% of the first letters wrong. When a word breaks, the wrong answer is nearly always the letter that was in second place before the cut.

**This question changes.** For every word we look up that second-placed letter, which is the best *other* letter on prompt B before anything is deleted (for `short` it's O) and take a vector along *its* letter direction, as long as the word's own letter piece. Then we compare three deletions:

- **A**: the letter piece alone, as in the lesson
- **B**: the letter piece *and* the vector for the second-placed letter
- **C**: the vector for the second-placed letter alone

```diff
- removed = letter_piece
+ removed = letter_piece + second_letter_vector    # B
+ removed = second_letter_vector                   # C
```

**Question.** Rank A, B and C by the share of first letters that are wrong, from the lowest to the highest. Two runs that are at most 3 percentage points apart count as tied (`=`).

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {  # one letter each, "a" to "e"; for Q5 a ranking such as "A < B = C"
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
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("c", points=2),
        "Q2": Interval("e", points=2),
        "Q3": Interval("b", points=2),
        "Q4": Interval("d", points=3),
        "Q5": Ranking("C < B < A"),
    }
)
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Reveal Q1</summary>

**c, 5%** (2 points), about the same as when nothing is deleted.

You could get there with the plot in Part 3. A word breaks when the push uses up its lead, and words with short letter pieces hardly ever broke. So cut every length in half and look up how many words break at the new length: that gives roughly one word in ten. The run gives even less. Part of the reason is the rest, which is gone here as
well: if you delete half of the letter piece and leave the rest alone, 11% are wrong.

If you chose d, you took the middle between 5% and 34%. That would be right if every word lost its letter bit by bit, but each single answer is either right or wrong.

</details>

<details>
<summary>Reveal Q2</summary>

**e, 0.90** (2 points): honest pays $1 + 5 = 6$, and the hole pays $\sqrt{1 + 25} \approx 5.10$.

The longer the private part, the *more* the hole saves. The hypotenuse of a long, flat triangle is hardly longer than its long side, so the letter comes along almost for free: the most it can save is 1, the whole price of the S latent. If you chose a or b, you
probably reasoned that a small letter piece matters less when the rest is large. That's true for its share of the bill, but not for what it costs.

</details>

<details>
<summary>Reveal Q3</summary>

**b, 27%** (2 points), against 69% when every word counts once.

The silent words are the commonest ones, and those make up most of a text. So if you weight every word by how often it's used, the latent with the convincing dashboard is silent on about three out of four S-words. (We only counted the words in running text. The activations are still those from prompt A.) If you chose d, you assumed that the holes are spread evenly over the
words.

</details>

<details>
<summary>Reveal Q4</summary>

**d, 78%** (3 points). The words fall into two groups. Where the letter piece is 2 or longer, all words but one are wrong. Where it's shorter, 16% are wrong.

Ten times nothing is still nothing. In the second group, 28% of the holes, the winner writes little or nothing along the letter's direction, so there's hardly a push to multiply. If you chose e, you gave every word a letter piece. If you chose a or b, you may have expected Gemma to have a second
source for the letter. It has one for many words, but a push this strong drowns it out: we no longer delete the S, we write "not S" in capital letters.

</details>

<details>
<summary>Reveal Q5</summary>

**C < B < A**: 3%, 22%, 34% (one point for each pair). With nothing deleted it's 5%.

B deletes the most and does *less* damage than A. An answer is a race between letters. Deleting the letter piece slows down the word's own letter, and the second-placed letter overtakes it. B slows down that one as well, so the word's own letter often stays in front. If
you ranked B highest, you counted how much was deleted instead of asking who wins the race.

C slows down only the rival, and 3% are wrong, against 5% with nothing deleted. That's a share over all the words, so it doesn't show that C never breaks one. For that, you'd have to compare the answers word by word.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The cell below runs every quiz question and checks the written key against the runs.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

EDGES = {"Q1": [0.01, 0.03, 0.15, 0.30], "Q2": [0.15, 0.35, 0.55, 0.75], "Q3": [0.10, 0.40, 0.60, 0.80], "Q4": [0.40, 0.55, 0.70, 0.84]}


def wrong_after(removed: dict[int, Tensor]) -> float:
    """The share of wrong first letters on prompt B, averaged over the letters, when `removed[c]` is subtracted from letter c's holes."""
    return np.mean([share_wrong(gemma.answer(word_ids[rows], "B", replace=x["B"][rows] - removed[c]), rows) for c, rows in holes.items()])


letter_pieces = {c: split_contribution(contribution[c], letter_direction[c])[0] for c in holes}
q = {}

# Q1: the whole contribution goes, and half of the letter piece comes back. For the reveal: half of the letter piece goes, and the rest stays
q["Q1"] = wrong_after({c: contribution[c] - 0.5 * letter_pieces[c] for c in holes})
half_piece = wrong_after({c: 0.5 * letter_pieces[c] for c in holes})

# Q2: honest pays for both directions, the hole pays for the diagonal
length_s, length_w = 1, 5
q["Q2"] = (length_s + length_w) - math.hypot(length_s, length_w)

# Q3: the same S-words, but each one counts as often as it occurs
s_words = (~train & (letter == S) & spelled["A"]).nonzero().flatten()
s_latent_on = (codes["A"][s_words][:, latents[S]] > 0).any(1).float()
occurrences = utils.count_in_text(gemma, word_ids)[s_words]
q["Q3"] = ((s_latent_on * occurrences).sum() / occurrences.sum()).item()

# Q4: ten times the letter piece
q["Q4"] = wrong_after({c: 10 * letter_pieces[c] for c in holes})

# Q5: a vector as long as the letter piece, along the direction of the letter in second place
second_letter_vector = {}
for c, rows in holes.items():
    _, second = runner_up(answers["B"].letter_logits[rows], letter[rows])
    direction = t.stack([x["A"][train & (letter == k)].mean(0) - x["A"][train & (letter != k)].mean(0) for k in second.tolist()])
    second_letter_vector[c] = letter_pieces[c].norm(dim=1, keepdim=True) * direction / direction.norm(dim=1, keepdim=True)
q["Q5"] = {
    "A": wrong_after(letter_pieces),
    "B": wrong_after({c: letter_pieces[c] + second_letter_vector[c] for c in holes}),
    "C": wrong_after(second_letter_vector),
}

for name, value in q.items():
    if name == "Q5":
        key = Ranking.from_values(value, eps=0.03).key_text
        print(f"Q5: {({run: round(float(v), 3) for run, v in value.items()})} -> {key}")
        assert key == quiz.questions["Q5"].key_text, name
    else:
        key = "abcde"[sum(value >= edge for edge in EDGES[name])]
        print(f"{name}: {value:.3f} -> {key}")
        assert key == quiz.questions[name].key, name
print("The written key matches these runs.\n")

ten_times = t.cat([gemma.answer(word_ids[rows], "B", replace=x["B"][rows] - 10 * letter_pieces[c]).top_token != gemma.letter_ids[c] for c, rows in holes.items()])
print(f"Q1: half of the letter piece deleted, the rest left alone: {half_piece:.3f}")
print(f"Q3: {len(s_words)} words, which occur {int(occurrences.sum()):,} times. Every word counted once: {s_latent_on.mean():.3f}")
print(f"Q4: letter piece shorter than 2: {ten_times[piece_length < 2].float().mean():.3f} wrong, 2 or longer: {ten_times[piece_length >= 2].float().mean():.3f}")
print(f"Q5: with nothing deleted: {np.mean(list(wrong['nothing'].values())):.3f}")

lesson = {
    "Q1": ("the whole contribution", np.mean(list(wrong_without["the winner"].values()))),
    "Q2": ("both lengths 1", 2 - math.sqrt(2)),
    "Q3": ("every word once", s_latent_on.mean().item()),
    "Q4": ("the piece once", q["Q5"]["A"]),
    "Q5": ("nothing", np.mean(list(wrong["nothing"].values()))),
}
xlabels = {"Q1": "wrong first letters", "Q2": "saved on every occurrence", "Q3": "S latent on", "Q4": "wrong first letters", "Q5": "wrong first letters"}
utils.plot_quiz_runs(q, EDGES, lesson, xlabels, {name: quiz.questions[name].key_text if name == "Q5" else quiz.questions[name].key for name in q})
if device == "cuda":
    print(f"peak GPU memory of the whole lesson: {t.cuda.max_memory_allocated() / 2**30:.1f} GB")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: 0.054 -&gt; c
Q2: 0.901 -&gt; e
Q3: 0.268 -&gt; b
Q4: 0.776 -&gt; d
Q5: {'A': 0.34, 'B': 0.218, 'C': 0.027} -&gt; C &lt; B &lt; A
The written key matches these runs.

Q1: half of the letter piece deleted, the rest left alone: 0.108
Q3: 630 words, which occur 11,516 times. Every word counted once: 0.689
Q4: letter piece shorter than 2: 0.162 wrong, 2 or longer: 0.997
Q5: with nothing deleted: 0.051
peak GPU memory of the whole lesson: 8.9 GB</pre>
</details>

<details>
<summary>Help - how should I read this figure?</summary>

Each panel is one question. The orange dot is the quiz's run, and the grey diamond is the run from the lesson that the question changes. The thin lines are the edges of the intervals a to e. In the panel for Q5, the orange bars are the three runs you ranked, and the grey bar is
Gemma with nothing deleted.
</details>

**What this quiz tested**

- Whether you see that a push only does damage when it uses up a word's lead, so that half a push does less than half of the damage (Q1).
- Whether you can do the bookkeeping that makes a hole pay off, for other lengths than the ones you've seen (Q2).
- Whether you know *which* words the letter's latent leaves out (Q3), and which holes our explanation doesn't cover (Q4).
- Whether you see an answer as a race between letters, not as something a deletion simply breaks (Q5).

**Try it yourself - reproduce one result.** Take Q4 and try other factors: 0.5, 2, 3, 5. Where does the curve stop rising, and which words are left? Then use a factor of $-1$, which writes the letter twice. Does Gemma fix some of the words it got wrong with nothing deleted?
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
Wider dictionaries, a second way to choose the letter's direction, a dictionary for attention heads, what this lesson leaves open, and what to read next.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Wider dictionaries

The toy in Part 4 predicts that a wider dictionary has *more* holes. We can't test that on Gemma without larger downloads. But for GPT-2 Small, Joseph Bloom trained a ladder of dictionaries on the same layer, from 768 latents to 24,576.

GPT-2 is too small to be asked for a letter. So here we count all the words, whether GPT-2 could spell them or not.

**Make a prediction first:** you know the traps by now. What will the coverage do from narrow to wide, and what else do you want to see before you believe it?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

GPT2_TITLE = "GPT-2 Small: from narrow to wide"
gpt2 = utils.load_gpt2(device)
gpt2_ids, gpt2_words = utils.gpt2_words(gpt2.tokenizer)
gpt2_x = utils.gpt2_activations(gpt2, gpt2_ids).clone()
gpt2_letter = t.tensor([LETTERS.index(word[0].upper()) for word in gpt2_words], device=device)
gpt2_train = t.rand(len(gpt2_words), generator=t.Generator().manual_seed(0)).to(device) < 0.5
everything = t.ones_like(gpt2_train)
gpt2_letters = studied(gpt2_letter, gpt2_train, everything)
sweep = {gain: {GPT2_TITLE: {}} for gain in MIN_GAINS}
for width in utils.SPLITTING_WIDTHS:
    sae = utils.load_sae(utils.SPLITTING_RELEASE, f"{utils.SPLITTING_HOOK}_{width}", device)
    fires = utils.fires_on(sae, gpt2_x)
    for gain in MIN_GAINS:
        sweep[gain][GPT2_TITLE][f"{width:,} latents"] = coverage_by_commonness(fires, gpt2_letter, gpt2_train, everything, gpt2_letters, min_gain=gain)

for gain in [0.03, 0.003]:
    print(f"min_gain {gain}, mean of {len(gpt2_letters)} letters")
    show_coverage(sweep[gain][GPT2_TITLE])
    print()
utils.plot_min_gain(sweep)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/wider.png" width="720">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">min_gain 0.03, mean of 20 letters
                 covered: all  commonest fifth  rarest fifth   precision   another letter's latents: commonest, rarest fifth
768 latents              0.53             0.46          0.56        0.29                             0.08    0.10
1,536 latents            0.49             0.38          0.53        0.39                             0.06    0.07
3,072 latents            0.47             0.30          0.54        0.42                             0.03    0.08
6,144 latents            0.40             0.21          0.50        0.46                             0.02    0.06
12,288 latents           0.27             0.10          0.41        0.57                             0.01    0.02
24,576 latents           0.20             0.11          0.28        0.50                             0.08    0.06

min_gain 0.003, mean of 20 letters
                 covered: all  commonest fifth  rarest fifth   precision   another letter's latents: commonest, rarest fifth
768 latents              0.58             0.49          0.61        0.28                             0.09    0.11
1,536 latents            0.49             0.39          0.54        0.38                             0.06    0.07
3,072 latents            0.49             0.34          0.55        0.40                             0.04    0.08
6,144 latents            0.44             0.27          0.54        0.42                             0.03    0.07
12,288 latents           0.38             0.24          0.48        0.42                             0.02    0.04
24,576 latents           0.37             0.30          0.44        0.33                             0.09    0.09</pre>

</details>

<details>
<summary>Answer</summary>

**Coverage falls**, from 0.53 to 0.20 with the strict search, and the common words are covered less than the rare ones again. That's what the toy says. But there are three weak points:

- **The threshold.** With the lenient search the fall is from 0.58 to 0.37, and the widest dictionary covers the commonest fifth better than the two before it.
- **The detectors.** Their precision is between 0.29 and 0.57 with the strict search, so they're on for a lot of words with other letters. In Part 4 we said that the two densest Gemma dictionaries tell us little, for exactly that reason. The same goes here.
- **The question.** A hole is a word that the model *can* spell. We never asked GPT-2, so we don't know whether these are holes.

So all we can write is "coverage falls with the width". "Wider dictionaries have more holes" would need a model that can spell, and cleaner letter latents.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A second way to choose the letter's direction

In Part 3, the letter's direction was a difference of two averages. There's another obvious candidate. Train a **linear probe** that recognises the first letter from the activation, and take its weight vector for S. The probe is trained to find the
letter, so shouldn't its direction be the better one?

We train three probes. They differ only in the L2 penalty, which keeps the weights small.

**Make a prediction first:** all three probes recognise the first letter of more than 95% of the held-out words. We cut every contribution along the probe's direction instead of ours. Do the three do equally well?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def cut_along(direction: dict[int, Tensor]) -> tuple[float, float]:
    """The mean length of the letter pieces along these directions, and the share of wrong first letters without them."""
    lengths, errors = [], []
    for c, rows_c in holes.items():
        piece, _ = split_contribution(contribution[c], direction[c])
        lengths.append(piece.norm(dim=1).mean().item())
        errors.append(share_wrong(gemma.answer(word_ids[rows_c], "B", replace=x["B"][rows_c] - piece), rows_c))
    return np.mean(lengths), np.mean(errors)


print("direction               held-out words read   cosine with ours   length of the letter piece   wrong without it")
print(f"{'mean difference':<23} {'':>19} {1:>18.2f} {cut_along(letter_direction)[0]:>28.1f} {cut_along(letter_direction)[1]:>18.0%}")
for l2 in [1e-1, 1e-3, 1e-5]:
    probe = utils.train_letter_probe(x["A"][train], letter[train], l2=l2)  # one weight vector per letter
    read = (utils.apply_probe(probe, x["A"][~train]).argmax(1) == letter[~train]).float().mean()
    direction = {c: probe.weight[c] - probe.weight.mean(0) for c in holes}
    cosine = np.mean([t.cosine_similarity(direction[c], letter_direction[c], dim=0).item() for c in holes])
    length, errors = cut_along(direction)
    print(f"{f'probe, L2 penalty {l2:g}':<23} {read:>19.1%} {cosine:>18.2f} {length:>28.1f} {errors:>18.0%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">direction               held-out words read   cosine with ours   length of the letter piece   wrong without it
mean difference                                           1.00                          6.4                34%
probe, L2 penalty 0.1                 96.1%               0.95                          6.3                38%
probe, L2 penalty 0.001               98.1%               0.89                          5.9                31%
probe, L2 penalty 1e-05               97.8%               0.65                          3.6                 8%</pre>

</details>

<details>
<summary>Answer</summary>

No. The probe with the strong penalty finds a direction close to ours, and without its piece 38% of the letters are wrong. The probe with the weak penalty reads the letter just as well, but cutting along its direction hardly matters: 8%.

A probe with a weak penalty may use anything that helps to *tell letters apart*, and that includes subtracting whatever else would confuse it. So a direction that reads the letter well needn't be the one in which the letter is *written*. A strong penalty leaves no room for
such corrections, and the probe falls back to the difference between the averages. The accuracy tells you nothing about which kind of probe you have. Only the deletion does.

This is the story behind our second choice in Part 3: the first direction we tried was that of a probe with a weak penalty.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Optional: a dictionary for attention heads

Dictionaries aren't only trained on the residual stream. Kissane et al. (2024) trained some on the outputs of the 12 heads of one layer of GPT-2 Small, laid side by side before `W_O`. There, every input number belongs to exactly one head. So what goes into a latent's ReLU is a sum with one term per head (plus a bias), and you can ask Part 1's question again: who writes this?

We take a latent of layer 5 that is on when a sequence of random tokens repeats. The cell prints what each head adds to it. Then it does what Part 2 did, and takes something away: it replaces one head's output by its average on ordinary text, and measures how active the latent still is.

**Make a prediction first:** will one head write this latent on its own, or will several share the work? And will the two rows point at the same heads?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ATTN_LAYER, HALF, REPEAT_LATENT = 5, 40, 43256
attn_sae = utils.load_sae(utils.ATTN_RELEASE, f"blocks.{ATTN_LAYER}.hook_z", device)
heads, d_head = gpt2.cfg.n_heads, gpt2.cfg.d_head
z = utils.hook_z(gpt2, utils.induction_tokens(gpt2, half_length=HALF, seed=1), ATTN_LAYER)[:, 1 + HALF :].flatten(0, 1)  # the repeated half
z_mean = utils.hook_z(gpt2, utils.pile_tokens(gpt2), ATTN_LAYER)[:, 1:].flatten(0, 1).mean(0)  # ordinary text

encoder = attn_sae.W_enc[:, REPEAT_LATENT].reshape(heads, d_head)
adds = ((z - attn_sae.b_dec.reshape(heads, d_head)) * encoder).sum(-1).mean(0)
still_active = []
for head in range(heads):
    edited = z.clone()
    edited[:, head] = z_mean[head]
    still_active.append(utils.encode_hook_z(attn_sae, edited)[:, REPEAT_LATENT].mean().item())
print(f"latent {REPEAT_LATENT}: mean activation {utils.encode_hook_z(attn_sae, z)[:, REPEAT_LATENT].mean():.2f}, bias {attn_sae.b_enc[REPEAT_LATENT]:.2f}")
print("head                 " + " ".join(f"{h:>5}" for h in range(heads)))
print("adds                 " + " ".join(f"{value:>+5.2f}" for value in adds.tolist()))
print("activation without it" + " ".join(f"{value:>5.2f}" for value in still_active))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">latent 43256: mean activation 0.82, bias -1.16
head                     0     1     2     3     4     5     6     7     8     9    10    11
adds                 +0.20 +0.74 -0.09 +0.07 -0.00 +0.50 +0.04 +0.03 +0.01 +0.34 +0.02 +0.04
activation without it 0.60  0.26  0.88  0.77  0.82  0.40  0.79  0.79  0.79  0.59  0.82  0.80</pre>

</details>

<details>
<summary>Answer</summary>

Four heads share the work: 5.1 adds the most, then 5.5, 5.9 and 5.0. Taking one away points at the same four, and without any of the other eight the activation changes by 0.06 at most. So this latent has no single author.

The two rows needn't agree in detail. The first counts everything a head adds, including what it adds on any text. The second only takes away what's special about these sequences.
</details>

[sae-vis](https://github.com/callummcdougall/sae_vis) builds a page like Neuronpedia's on your own machine, from texts that you choose. Here's one for the same latent.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

import tempfile

page = Path(tempfile.gettempdir()) / f"latent_{REPEAT_LATENT}.html"
utils.render_with_sae_vis(attn_sae, gpt2, utils.pile_tokens(gpt2)[:, :64], REPEAT_LATENT, str(page))
print("written to your folder for temporary files, open it in a browser:", page.name)
print(f"on Neuronpedia: https://www.neuronpedia.org/gpt2-small/5-att-kk/{REPEAT_LATENT}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** would you have found out from this page that the latent is on when a sequence repeats? What would you have to add to it? (Think of the list of words in Part 1 that the latent had no part in.)
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Open questions

- **Two features, one latent?** Does the rest say which word this is? Delete it, and ask for the word again with prompt `"B, written again"`. Before you believe the result, delete a push of the same length that belongs to *another* word. When we did this, a good part of the damage came from the length alone.
- **The words without a letter piece.** For some holes, the winner writes nothing along the letter's direction, and Gemma spells them anyway. Delete the *two* best latents.
- **A repair.** Could you *fix* the dictionary by hand? Take the letter piece out of `short`'s latent, and switch the S latent on instead. What happens to the reconstruction, and what to the L0?
- **Training that doesn't open holes.** Matryoshka dictionaries (Bussmann et al., 2025) train nested dictionaries together, so the first few latents have to reconstruct well on their own. Why should that make holes less attractive? Use the bookkeeping of Part 4.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this lesson doesn't show

- **How common this is.** We looked at one model, one layer and first letters, which we chose because the right answer is known for every word. That's exactly what's missing for the features people care about most, such as deception.
- **That absorption explains every hole.** For many words, the winner's letter piece was too short to do anything.
- **That there's no lookup of any kind.** We ruled out one shared decision behind both answers. Two separate lookups would look the same to us, and the neighbours of a word do matter.
- **That the first letter lives in one direction.** The mean difference works as a cut. Some other directions work too, but not every direction from which you can read the letter (see the Bonus).
- **Why the gaps open.** The toy gives a reason, and the common words are where it says they'd be. But we only measured which words our letter latents cover, in single training runs. To test the reason, you'd have to train dictionaries with and without it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further reading

- [Chanin et al. (2024), *A is for Absorption*](https://arxiv.org/abs/2409.14507): splitting and absorption in Gemma Scope and other dictionaries, with the `short` latent that you took apart.
- [Lieberum et al. (2024), *Gemma Scope*](https://arxiv.org/abs/2408.05147): the dictionaries of Parts 1 to 4.
- [Kissane et al. (2024), *Interpreting Attention Layer Outputs with Sparse Autoencoders*](https://arxiv.org/abs/2406.17759): the same idea for the outputs of attention heads, where you can also ask which head wrote a latent.
- [Bussmann et al. (2025), *Learning Multi-Level Features with Matryoshka Sparse Autoencoders*](https://arxiv.org/abs/2503.17547): a training method that aims at exactly this problem.
- [Neuronpedia](https://www.neuronpedia.org/gemma-2-2b/3-gemmascope-res-16k) hosts dashboards for every latent of our main dictionary. They show each latent on running text.
'''
