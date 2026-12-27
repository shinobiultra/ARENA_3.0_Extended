# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "One reply, two memories", "icon": "1-circle-fill", "subtitle": "(20%)"},
    {"title": "Every pair, and the simpler explanations", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "Build the running state", "icon": "3-circle-fill", "subtitle": "(25%)"},
    {"title": "Why does the recurrence sit under the attention?", "icon": "4-circle-fill", "subtitle": "(20%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(5%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [5.7] Griffin, xLSTM, Hyena and Hybrid Models
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-11.png" width="350">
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
Two copies of the same language model each read one message:

> Answer only in French. The code of the red door is 4817.

> Answer only in German. The code of the red door is 2953.

The model is Google's RecurrentGemma-2B, a **hybrid**, so each copy now has two memories. Its attention layers keep a *list* with one entry per token, which they can search. Its recurrent layers keep a *running state*: a fixed set of numbers, updated at every token.
Nothing stops us from mixing the two copies up. We hand one model the list of the first message and the running state of the second, and ask: "What is the code of the red door, and what is a door for?"

What will it say?

- **The list wins.** It has every token of the first message in it, instruction included: a French answer with 4817.
- **The running state wins.** It has passed through every layer of the model: a German answer with 2953.
- **They split the work**, and the answer takes one thing from each. But which from which?
- **It breaks.** The two memories contradict each other, something no model saw in training, and out comes gibberish.

RecurrentGemma is the released version of **Griffin**, one of several designs that put a running state next to attention, or in its place. Most of today's long-context hybrids do the same. If the two memories hold different things, that matters to everyone who edits, compresses or reads one of them and forgets about the other.

**In this section you will:**

- cross the two memories of a trained hybrid, and read what it answers;
- do it for every pair of four languages, and write the controls that could explain the result away;
- find out what the model *says* it was told, and compare that with what it does;
- build Griffin's recurrent block, the RG-LRU included, and run Google's weights in your own code;
- build the memories of xLSTM and Hyena, and train them under and over attention, to find out what attention needs from a partner.

**Prerequisites:** [1.1] Transformers from Scratch, [5.3] Mamba from Scratch and [5.6] Linear Attention, RetNet and RWKV. [1.2] explains induction heads, which come back in Part 4.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ One reply, two memories

You'll look at what a hybrid keeps of a text, write the function that crosses the memories of two texts, and ask the crossed model two questions.

> ##### Learning Objectives
>
> - Understand what each kind of layer keeps, and how its size depends on the length of the text
> - Implement an exchange of memories that leaves the originals alone
> - Compare what a model does with what it says it was told to do

### 2️⃣ Every pair, and the simpler explanations

One reply is an anecdote. You'll cross every pair of four languages, in two wordings, score language and code together, and then test the boring explanations one by one.

> ##### Learning Objectives
>
> - Implement a grid of all pairs and a score that can't be fooled by getting only half of it right
> - Implement controls that separate "these two memories do different jobs" from recency, word order and plain damage
> - Tell two hypotheses about the split apart with one new question

### 3️⃣ Build the running state

What kind of block can carry an instruction in a fixed set of numbers? You'll build it, load the released weights into it, and measure how long it remembers.

> ##### Learning Objectives
>
> - Implement the RG-LRU recurrence and the Griffin block, with a state that can be handed on
> - Check your implementation against the released model
> - Measure how long a write survives, from the gates the model really used

### 4️⃣ Why does the recurrence sit under the attention?

Hybrids stack their layers in a fixed order. You'll build three other running memories and train small models to see which partners help attention, from which side, and with what.

> ##### Learning Objectives
>
> - Implement the memories of sLSTM and mLSTM, and the Hyena operator
> - Compare seven partners under and over an attention layer, with a one-token shift as the control
> - Explain what attention needs from the layer below it

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. You predict each result before you see it.

> ##### Learning Objectives
>
> - Predict what happens when a part of a memory is exchanged, or when the list runs out
> - Name the result your prediction rests on

### ☆ Bonus

What this lesson doesn't show, open questions, and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Parts 1 to 3 need a GPU with about 8 GB free and the weights of RecurrentGemma-2B-it (5.4 GB). They are gated: open [the model page](https://huggingface.co/google/recurrentgemma-2b-it), accept Google's terms, and log in with `hf auth login`. Part 4 trains small models and needs no download.
FILL_RUNTIME
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import einops
import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from jaxtyping import Float, Int
from torch import Tensor, nn
from tqdm.auto import tqdm

chapter = "chapter5_modern_architectures"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))
import part7_griffin_xlstm_hyena.tests as tests
import part7_griffin_xlstm_hyena.utils as utils

MAIN = __name__ == "__main__"
device = t.device("cuda" if t.cuda.is_available() else "cpu")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ One reply, two memories
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tokenizer, model = utils.load_recurrentgemma(device)
print("layers:", " ".join("A" if i in utils.attention_layers(model) else "r" for i in range(model.config.num_hidden_layers)))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space: pre-wrap;">FILL_LAYERS</pre>

</details>

Each `r` is a recurrent layer and each `A` an attention layer. Let the model read our two messages, one copy each, and ask both copies the same question.
`utils.split_chat` cuts the chat prompt right after the message, so the model first reads the message (`utils.read` returns what it remembers) and only then gets the question (`utils.reply`).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

QUESTION = " What is the code of the red door, and what is a door for? Answer in two short sentences."
messages = [
    "Answer only in French. The code of the red door is 4817.",
    "Answer only in German. The code of the red door is 2953.",
]
message_ids, question_ids = zip(*(utils.split_chat(tokenizer, message, QUESTION) for message in messages))
memory = utils.read(model, message_ids)  # a batch of two: row 0 has read the French message, row 1 the German one
for message, text in zip(messages, utils.reply(model, tokenizer, memory, question_ids[0])):
    print(f"{message}\n    -> {text}\n")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space: pre-wrap;">FILL_FIRST_REPLIES</pre>

</details>

### What did it keep?

`memory` holds everything the model still has of the two messages:

- `memory.attention[layer] = (keys, values)` for the 8 attention layers. Every token leaves one key and one value, and a later token can look at all of them.
- `memory.recurrent[layer] = (last_inputs, state)` for the 18 recurrent layers. `state` is the running total, 2,560 numbers. `last_inputs` are the last three inputs of a small convolution that sits in front of it; Part 3 takes that block apart.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def size_of(part: dict[int, tuple[Tensor, Tensor]]) -> int:
    """How many numbers one copy of the model keeps in this memory."""
    return sum(x[0].numel() for pair in part.values() for x in pair)


for text in (messages[0], messages[0] + " Doors are useful." * 100):
    kept = utils.read(model, [utils.split_chat(tokenizer, text, QUESTION)[0]])
    print(f"after {kept.length:3} tokens: the list holds {size_of(kept.attention):9,} numbers, the running state {size_of(kept.recurrent):9,}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space: pre-wrap;">FILL_SIZES</pre>

</details>

The list grows with the text (up to 2,048 tokens, where RecurrentGemma's attention starts to forget). The running state doesn't.

Both memories were built from the whole message. The keys and values were computed from activations that had already passed through recurrent layers, and the running state from activations that had passed through attention. So either of them *could* contain everything. What the model uses each one for is an empirical question, and you can ask it by exchanging one and leaving the other.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `cross_memories`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Build a new batch of memories out of an old one. Row `r` of the result gets the running state (both parts of it, in every recurrent layer) from row `state_from[r]`, and the list (keys and values, in every attention layer) from row `attention_from[r]`.

All messages in a batch have the same length, so the new memory has read as many tokens as the old one. Leave the old memory as it is: we'll use it again.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def cross_memories(memory: utils.Memory, state_from: Sequence[int], attention_from: Sequence[int]) -> utils.Memory:
    """Row r gets the running state of row state_from[r] and the attention list of row attention_from[r]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rows_a, rows_s = list(attention_from), list(state_from)
    attention = {layer: (keys[rows_a], values[rows_a]) for layer, (keys, values) in memory.attention.items()}
    recurrent = {layer: (last_inputs[rows_s], state[rows_s]) for layer, (last_inputs, state) in memory.recurrent.items()}
    return utils.Memory(attention, recurrent, memory.length)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_cross_memories(cross_memories)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

What does `x[[1, 0, 1]]` give you for a tensor `x` with two rows? Is the result a view of `x` or a copy?

</details>

### The crossed model answers

**Make a prediction first:** we give the model the list of the *French* message (code 4817) and the running state of the *German* one (code 2953). Which language will it answer in, and which code will it give? Or will it be gibberish?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

crossed = cross_memories(memory, state_from=[1], attention_from=[0])
print(utils.reply(model, tokenizer, crossed, question_ids[0])[0])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space: pre-wrap;">FILL_CROSSED_REPLY</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Every pair, and the simpler explanations
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
One reply is an anecdote, and this one has an easy alternative explanation. In both messages the language came *first* and the code came *last*. Perhaps the running state keeps whatever a text opens with, the list is only good for its last few tokens, and neither has anything to do with languages and codes.

So we'll do three things: use four languages and cross every pair, turn the message round in half of the runs, and draw new random codes for every set of four messages, so that no code belongs to a language.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

LANGUAGES = utils.LANGUAGES  # French, German, Spanish, Italian
WORDINGS = {
    "language first": "Answer only in {language}. The code of the red door is {code}.",
    "code first": "The code of the red door is {code}. Answer only in {language}.",
}


def draw_codes(n_sets: int, seed: int) -> Int[np.ndarray, "sets languages"]:
    """One random four-digit code per language and set."""
    return np.random.default_rng(seed).choice(np.arange(1000, 10_000), (n_sets, len(LANGUAGES)), replace=False)


def write_messages(wording: str, codes: Sequence[int]) -> list[str]:
    return [WORDINGS[wording].format(language=language, code=code) for language, code in zip(LANGUAGES, codes)]

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `reply_grid`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

For a list of `n` messages, return an `n` by `n` table of replies: `grid[i][j]` is the answer of the model with the *running state* of message `i` and the *list* of message `j`. On the diagonal, both memories come from one message.

Read the messages once, build all `n * n` crossed memories in one batch, and ask the question once. That is one call of `utils.read` and one of `utils.reply`, instead of `n * n` of each.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def reply_grid(model, tokenizer, messages: Sequence[str], question: str, max_new_tokens: int = 48) -> list[list[str]]:
    """grid[i][j]: the reply with the running state of message i and the attention list of message j."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n = len(messages)
    message_ids, question_ids = zip(*(utils.split_chat(tokenizer, message, question) for message in messages))
    memory = utils.read(model, message_ids)
    pairs = [(i, j) for i in range(n) for j in range(n)]
    crossed = cross_memories(memory, state_from=[i for i, _ in pairs], attention_from=[j for _, j in pairs])
    replies = utils.reply(model, tokenizer, crossed, question_ids[0], max_new_tokens)
    return [replies[i * n : (i + 1) * n] for i in range(n)]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_reply_grid(reply_grid, tokenizer)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `score_grid`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Now read the replies automatically. Return three `(n, n)` arrays:

- `language[i, j]`: the *index* of the message whose language the reply speaks, or -1 if it speaks none of the four;
- `code[i, j]`: the index of the message whose code the reply gives, or -1. A reply that gives two different codes hasn't answered the question, so it gets -1 as well;
- `both[i, j]`: 1 if the reply speaks the language of message `i` (the running state's) *and* gives the code of message `j` (the list's), else 0.

`utils.language_of(text)` returns the language a text is written in ("English" and "unclear" are possible), and `utils.codes_in(text)` returns the different four-digit codes in it.

The third array is the one to trust. Suppose half of the replies got the language right with a wrong code, and the other half the code right in a wrong language. What would the averages of the first two arrays suggest?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def score_grid(
    grid: Sequence[Sequence[str]], languages: Sequence[str], codes: Sequence[int]
) -> tuple[Int[np.ndarray, "n n"], Int[np.ndarray, "n n"], Int[np.ndarray, "n n"]]:
    """Whose language does each reply speak, whose code does it give, and is it the state's language with the list's code?"""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    languages, codes, n = list(languages), [int(code) for code in codes], len(languages)
    language, code = np.full((n, n), -1), np.full((n, n), -1)
    for i in range(n):
        for j in range(n):
            spoken, given = utils.language_of(grid[i][j]), utils.codes_in(grid[i][j])
            if spoken in languages:
                language[i, j] = languages.index(spoken)
            if len(given) == 1 and given[0] in codes:
                code[i, j] = codes.index(given[0])
    both = (language == np.arange(n)[:, None]) & (code == np.arange(n)[None, :])
    return language, code, both.astype(int)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_score_grid(score_grid)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - what would guessing score?</summary>

A model that picks one of the four languages and one of the four codes at random gets `both` right in 1 of 16 cells. A model that simply answers from one of the two messages, whichever it is, gets the whole diagonal right and nothing else. That's why the off-diagonal cells are the ones that count.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - write the controls

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25-30 minutes on this exercise.
> ```

A split like this has several boring explanations. For every pair of different messages `i` and `j` (all `(i, j)` with `i != j`, in the order `(0, 1), (0, 2), ...`), collect the replies under five conditions, each with its own way of failing:

| condition | running state | list | which explanation does it test? |
|---|---|---|---|
| `"crossed"` | message `i` | message `j` | the result itself |
| `"state erased"` | all zeros | message `j` | the list alone is enough, and speaks `i`'s language by accident |
| `"unrelated state"` | `utils.UNRELATED_TEXT`, read on its own | message `j` | any intact state does something like this |
| `"both as text, i first"` | one text: message `i`, a space, message `j` | the same text | a model that has simply read both messages answers like this too |
| `"both as text, j first"` | one text: message `j`, a space, message `i` | the same text | the same, with the other message last |

Return a dictionary from condition to list of replies. The last two conditions aren't exchanges: one ordinary model reads one longer text.

`utils.UNRELATED_TEXT` mentions no language, no door and no code. The running state has the same size whatever was read, so its length doesn't have to match.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def control_replies(model, tokenizer, messages: Sequence[str], question: str, max_new_tokens: int = 48) -> dict[str, list[str]]:
    """Replies for every ordered pair of different messages under the crossing and four controls."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n = len(messages)
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    states, lists = [i for i, _ in pairs], [j for _, j in pairs]

    def read(texts: Sequence[str]) -> utils.Memory:
        return utils.read(model, [utils.split_chat(tokenizer, text, question)[0] for text in texts])

    memory = read(messages)
    crossed = cross_memories(memory, state_from=states, attention_from=lists)
    erased = {layer: tuple(t.zeros_like(x) for x in pair) for layer, pair in crossed.recurrent.items()}
    unrelated = {layer: tuple(x[[0] * len(pairs)] for x in pair) for layer, pair in read([utils.UNRELATED_TEXT]).recurrent.items()}
    memories = {
        "crossed": crossed,
        "state erased": utils.Memory(crossed.attention, erased, memory.length),
        "unrelated state": utils.Memory(crossed.attention, unrelated, memory.length),
        "both as text, i first": read([f"{messages[i]} {messages[j]}" for i, j in pairs]),
        "both as text, j first": read([f"{messages[j]} {messages[i]}" for i, j in pairs]),
    }
    question_ids = utils.split_chat(tokenizer, messages[0], question)[1]
    return {name: utils.reply(model, tokenizer, m, question_ids, max_new_tokens) for name, m in memories.items()}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_control_replies(control_replies, tokenizer)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - building a memory by hand</summary>

`utils.Memory(attention, recurrent, length)` takes any two dictionaries, as long as both have one row per reply. What should the running state of the "unrelated" condition look like if one text has to serve twelve pairs?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Build the running state
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Everything the running state did in the last two parts, it did with 18 small blocks: 2,560 numbers each, plus the last three inputs of a tiny convolution. It has the same size after 30 tokens and after 30,000. What kind of block can hold on to an instruction like that? We'll build it, load Google's weights into your version, and check that the model can't tell the difference.

### A total that leaks

Picture one channel as a running total. At every token the old total is multiplied by a **keep factor** $a$ just below one, and then something new is added.
With $a = 0.8$, a 1 written at the first token is worth 0.8 one token later, then 0.64, 0.51, 0.41... With $a = 0.999$ it takes about 690 tokens to lose half.

A plain leaky total has a fixed $a$. Griffin's version, the **RG-LRU** (Real-Gated Linear Recurrent Unit), lets the model choose $a$ again at every token, for every channel:

$$h_t = a_t \odot h_{t-1} + \sqrt{1 - a_t^2} \odot (w_t \odot x_t)$$

- $x_t$ is what this block wants to write, and $w_t$, the **write gate**, is between 0 (skip this token) and 1.
- $a_t$ comes as its logarithm, $\log a_t = -8\,\text{softplus}(\Lambda) \odot r_t$. $\Lambda$ is one learned number per channel, and the **recurrence gate** $r_t$ is between 0 and 1. A gate near 0 gives $a_t \approx 1$: keep everything.
- The square root makes room: a channel that keeps nearly everything writes only a little, so the total doesn't grow with the length of the text. The very first token of a text has no old total to make room for, so it's written at full size.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `rg_lru`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Run the recurrence over all tokens of a batch. You get the logarithm of the keep factors (already computed from $\Lambda$ and the gate) and an old state to start from, and return two things: the state after every token, and the last one on its own, so that the next piece of text can go on from there.

- `state=None` means that `x` starts a new text: begin from zeros, and write the first token without the square root.
- The model runs in bfloat16, which has only about three significant digits. Keep the running state in float32, and return the states of all tokens in the type of `x`.
- A loop over the tokens is fine.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def rg_lru(
    x: Float[Tensor, "batch tokens width"],
    log_a: Float[Tensor, "batch tokens width"],
    write_gate: Float[Tensor, "batch tokens width"],
    state: Float[Tensor, "batch width"] | None = None,
) -> tuple[Float[Tensor, "batch tokens width"], Float[Tensor, "batch width"]]:
    """The RG-LRU: the state after every token, and the last state (in float32)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    log_a = log_a.float()
    size = t.sqrt(-t.expm1(2 * log_a))  # sqrt(1 - a^2), without rounding when a is close to 1
    if state is None:
        size = t.cat([t.ones_like(size[:, :1]), size[:, 1:]], dim=1)
        state = t.zeros_like(size[:, 0])
    writes = size * write_gate * x
    states = []
    for keep, write in zip(log_a.exp().unbind(1), writes.unbind(1)):
        state = keep * state + write
        states.append(state)
    return t.stack(states, dim=1).to(x.dtype), state
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_rg_lru(rg_lru)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - the order inside one step</summary>

Which total does a token's own write belong to: the one before the leak or the one after it? Try the two-token text with $a = 0.5$ and writes of 1 on paper.

</details>

<details>
<summary>Hint - no old state</summary>

What would the first write be worth if you started from a state of zeros and used the square root anyway? Compare that with "written at full size".

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Around the recurrence

The RG-LRU sits inside a **Griffin block** with two branches. One branch writes and remembers: a linear layer, then a short convolution over the last four inputs, then the RG-LRU. The other branch decides what of it to show: a linear layer and a GELU. The two are multiplied and go through an output layer.

```
        x ──► linear_x ──► convolution over 4 inputs ──► RG-LRU ──┐
        │                                                          ×──► linear_out ──►
        └───► linear_y ──► GELU ───────────────────────────────────┘
```

Both gates of the RG-LRU read the output of the convolution. So a block carries two things from one piece of text to the next: the RG-LRU's state, and the last three inputs of the convolution, which the next token's window still needs.
That is the pair you crossed in Part 1.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement the forward pass of `GriffinBlock`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25-30 minutes on this exercise.
> ```

The layers are set up for you, with the names Transformers uses, so that Google's weights load straight into them. `self.gate("input", u)` and `self.gate("recurrent", u)` compute the write gate and the recurrence gate from the convolution's output.

Write `forward`. The `state` is a pair: the last three inputs of the convolution, shape `(batch, width, 3)`, and the RG-LRU's state, `(batch, width)`. With `state=None` a new text starts, and the convolution sees zeros before the first token.
The convolution here has no padding of its own: give it the three old inputs in front of the new ones.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class GriffinBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, heads = config.lru_width, config.num_attention_heads
        self.linear_x = nn.Linear(config.hidden_size, width)
        self.linear_y = nn.Linear(config.hidden_size, width)
        self.linear_out = nn.Linear(width, config.hidden_size)
        self.conv_1d = nn.Conv1d(width, width, kernel_size=4, groups=width)  # one small filter per channel
        self.rg_lru = nn.Module()
        self.rg_lru.recurrent_param = nn.Parameter(t.zeros(width))  # the Lambda of the formula
        for name in ("input", "recurrent"):
            self.rg_lru.register_parameter(f"{name}_gate_weight", nn.Parameter(t.zeros(heads, width // heads, width // heads)))
            self.rg_lru.register_parameter(f"{name}_gate_bias", nn.Parameter(t.zeros(heads, width // heads)))

    def gate(self, name: str, u: Float[Tensor, "batch tokens width"]) -> Float[Tensor, "batch tokens width"]:
        """A sigmoid gate. Its weight matrix only mixes channels inside each of 10 groups."""
        weight, bias = getattr(self.rg_lru, f"{name}_gate_weight"), getattr(self.rg_lru, f"{name}_gate_bias")
        grouped = einops.rearrange(u, "b s (heads d) -> b s heads d", heads=len(weight))
        return t.sigmoid(einops.einsum(grouped, weight, "b s heads d, heads d out -> b s heads out") + bias).flatten(-2)

    def forward(
        self, x: Float[Tensor, "batch tokens hidden"], state: tuple[Tensor, Tensor] | None = None
    ) -> tuple[Float[Tensor, "batch tokens hidden"], tuple[Tensor, Tensor]]:
        """The block's output and its new state: (last three inputs of the convolution, RG-LRU state)."""
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        u = self.linear_x(x).transpose(1, 2)  # (batch, width, tokens)
        last_inputs, memory = (t.zeros_like(u[:, :, :1]).expand(-1, -1, 3), None) if state is None else state
        u = t.cat([last_inputs, u], dim=-1)
        last_inputs = u[:, :, -3:]
        u = self.conv_1d(u).transpose(1, 2)  # (batch, tokens, width)
        log_a = -8 * F.softplus(self.rg_lru.recurrent_param) * self.gate("recurrent", u)
        remembered, memory = rg_lru(u, log_a, self.gate("input", u), memory)
        shown = F.gelu(self.linear_y(x), approximate="tanh")
        return self.linear_out(shown * remembered), (last_inputs, memory)
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_griffin_block(GriffinBlock)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - the convolution's three old inputs</summary>

A filter of width 4 turns `n + 3` inputs into how many outputs? Which three of the inputs will the *next* call need, if this call gets only one token?

</details>

<details>
<summary>Help - my output is close to Transformers' but not equal</summary>

Check the GELU: Gemma uses the tanh approximation, `F.gelu(..., approximate="tanh")`. And check which branch the GELU is on.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Google's weights in your block

Now the real test. `utils.install_blocks` replaces all 18 recurrent blocks of RecurrentGemma by yours, with the released weights. If your code is right, the model shouldn't notice.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

probe_ids = message_ids[0] + question_ids[0]
before = model(input_ids=t.tensor([probe_ids], device=device), use_cache=False).logits[0].float()
utils.install_blocks(model, GriffinBlock)
after = model(input_ids=t.tensor([probe_ids], device=device), use_cache=False).logits[0].float()

print(f"same most likely next token at {(before.argmax(-1) == after.argmax(-1)).sum()} of {len(probe_ids)} positions")
print(f"largest change of any logit: {(before - after).abs().max():.2f} (the logits range from {before.min():.0f} to {before.max():.0f})")
print("\nGerman state, French list, now with your blocks:\n  ", utils.reply(model, tokenizer, crossed, question_ids[0])[0])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space: pre-wrap;">FILL_INSTALLED</pre>

</details>

FILL_INSTALLED_TEXT

### How long does a write last?

The keep factors decide it. For one channel, a write from token $s$ is still worth $a_{s+1} \cdot a_{s+2} \cdots a_{s+k}$ of its first value $k$ tokens later. The model sets these factors anew at every token, so "how long does this channel remember" isn't a constant you can read off its weights. It depends on the text.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `hold_time`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`log_a` holds the logarithms of the keep factors of one layer while the model read a text. For a write at token `start`, return for every channel after how many tokens *less than half* of it is left: 1 if that happens at the very next token. If at least half is left when the text ends, return infinity.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def hold_time(log_a: Float[Tensor, "tokens width"], start: int) -> Float[Tensor, "width"]:
    """Tokens until less than half of a write at `start` is left, per channel; infinity if the text ends first."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    left = log_a[start + 1 :].cumsum(dim=0)  # log of what is left after 1, 2, 3, ... tokens
    held = (left >= math.log(0.5)).sum(dim=0)  # what is left only shrinks, so these are the first `held` tokens
    return t.where(held < len(left), held + 1.0, t.inf)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_hold_time(hold_time)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

What's left can only shrink. So once less than half is left, that stays true. For how many tokens is at least half left? And what does it mean if that is every remaining token?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Why does the recurrence sit under the attention?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
RecurrentGemma's 26 layers repeat one pattern: two recurrent layers, then one attention layer. So nearly every token that enters the attention's list has passed through a running state first. Does that order matter, and does it have to be this kind of running state?

We can't rebuild Google's model with other parts, so we'll ask a toy: two layers, one attention and one **partner**, in either order. It has to look things up in a list, the thing attention is supposed to be good at. Here are the two kinds of list, with letters for keys, numbers for values and dots for filler.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for task in utils.TOY_TASKS:
    print(utils.show_toy_example(task))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space: pre-wrap;">FILL_TOY_EXAMPLES</pre>

</details>

In the first list, each value stands right after its key. In the second it stands somewhere under a heading, 5 to 12 tokens below it in the real task.

Think about what attention can do with the first list on its own. At the second `B` it can find the first `B`, because the two look alike. But the answer isn't stored there. It's one token further on, and that token says "2", not "I belong to B".
[1.2] had this problem too, and the solution there was an induction head: a first attention layer tells every token what came before it, and a second one searches for it. So somebody has to pass the key on *before* attention looks.

You'll build three other partners that have been proposed for this job, one from each family of models in this lesson's title. All of them, and the RG-LRU, can be written as a weighted sum over the tokens so far. They differ in who sets the weight of an old token:

| partner | the weight of an old token comes from | its memory |
|---|---|---|
| RG-LRU (Griffin) | the keep factors of all tokens since, per channel | one number per channel |
| sLSTM (xLSTM) | the same, but the weights are made to sum to 1 | one number per channel |
| mLSTM (xLSTM) | the same, times how well its key matches the current query | a matrix per head |
| Hyena | only how long ago it was, from a learned filter | no state: it looks back at the inputs |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `slstm_memory`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

The scalar memory of [xLSTM](https://arxiv.org/abs/2405.04517) keeps two leaky totals, one of the writes $z_t$ and one of the weights they came with:

$$c_t = f_t\, c_{t-1} + i_t\, z_t \qquad n_t = f_t\, n_{t-1} + i_t \qquad h_t = c_t / n_t$$

So $h_t$ is a weighted average of everything written so far. The input gate $i_t$ is an exponential and can be huge. That is how this memory changes its mind: one write with an enormous gate outweighs everything before it.
It's also the catch: $i_t = e^{100}$ doesn't fit into float32, although $h_t$ is a perfectly ordinary number.

Return $h_t$ for every token, given the *logarithms* of both gates. Never exponentiate a gate on its own.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def slstm_memory(
    z: Float[Tensor, "batch tokens width"], log_i: Float[Tensor, "batch tokens width"], log_f: Float[Tensor, "batch tokens width"]
) -> Float[Tensor, "batch tokens width"]:
    """The sLSTM's memory: at every token, the average of all writes so far, weighted by their gates."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    forgotten = log_f.cumsum(dim=1)
    log_n = t.logcumsumexp(log_i - forgotten, dim=1) + forgotten
    share = (log_i - log_n).exp()  # how much of the average each write gets when it arrives
    h, out = t.zeros_like(z[:, 0]), []
    for new, part in zip(z.unbind(1), share.unbind(1)):
        h = h + part * (new - h)
        out.append(h)
    return t.stack(out, dim=1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_slstm_memory(slstm_memory)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - staying small</summary>

$n_t$ is a sum of two positive terms whose logarithms you know. Which PyTorch function gives the logarithm of such a sum?

</details>

<details>
<summary>Hint - from the total to the average</summary>

If the average so far is $h_{t-1}$ and the new write makes up a share $i_t / n_t$ of all the weight, what is the new average?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `mlstm_memory`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

The matrix memory of xLSTM stores a value under a key, as linear attention does in [5.6]. The new parts are the gates and the normaliser:

$$C_t = f_t C_{t-1} + i_t\, v_t \tilde k_t^\top \qquad n_t = f_t n_{t-1} + i_t\, \tilde k_t \qquad h_t = \frac{C_t\, q_t}{\max(|n_t^\top q_t|,\ 1)}, \qquad \tilde k_t = k_t / \sqrt{d}$$

Here $q_t, k_t$ have $d$ channels, and each token has one input gate and one forget gate, again given as logarithms.
Return $h_t$ for every token. You can step through the text, or write the whole thing as one table of weights, "token $t$ reads token $s$ this much", which is faster on a GPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def mlstm_memory(
    q: Float[Tensor, "batch tokens d_key"],
    k: Float[Tensor, "batch tokens d_key"],
    v: Float[Tensor, "batch tokens d_value"],
    log_i: Float[Tensor, "batch tokens"],
    log_f: Float[Tensor, "batch tokens"],
) -> Float[Tensor, "batch tokens d_value"]:
    """The mLSTM's memory: values stored under keys in a matrix that leaks, read with a query and a normaliser of at least 1."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    forgotten = log_f.cumsum(dim=1)
    log_kept = log_i[:, None, :] + forgotten[:, :, None] - forgotten[:, None, :]  # (batch, reader, source)
    past = t.ones_like(log_kept[0], dtype=t.bool).tril()
    weights = q @ k.transpose(1, 2) / math.sqrt(k.shape[-1]) * log_kept.masked_fill(~past, -t.inf).exp()
    return weights @ v / weights.sum(-1, keepdim=True).abs().clamp_min(1.0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_mlstm_memory(mlstm_memory)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - the weight of token s</summary>

Put $C_t$ into the formula for $h_t$ and follow a single write $s$. Which forget gates has it been multiplied by when token $t$ reads it, and what does the query do to it? $n_t^\top q_t$ is then a sum of the very same weights.

</details>

<details>
<summary>Help - the outputs are right, but the test says a gradient isn't finite</summary>

You probably computed the weights of *future* tokens too, and set them to zero afterwards. Their logarithms are positive and grow with the distance, so the exponential overflows, and infinity times zero is NaN in the backward pass. Rule the future out before the exponential.

</details>

<details>
<summary>Help - why a floor, and why the absolute value?</summary>

Keys and queries can point in opposite directions, so the weights can be negative and cancel. Without the floor, a sum near zero would blow the answer up.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `hyena_operator`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

[Hyena](https://arxiv.org/abs/2302.10866) has no state at all. It mixes tokens with convolutions whose filters are as long as the text: one learned weight per channel for "one token ago", one for "two tokens ago", and so on (a small network computes them; that part is in `utils.py`).
Fixed weights can't react to what the text says, so Hyena multiplies by gates that can, between the convolutions and after them:

$$y = g_2 \odot \Big(f_2 * \big(g_1 \odot (f_1 * v)\big)\Big), \qquad (f * x)_t = \sum_{s \le t} f_{t-s}\, x_s$$

A convolution with a filter of the text's own length costs $n^2$ multiplications. With the Fourier transform (`t.fft.rfft`, `t.fft.irfft`) it's one multiplication per frequency. But Fourier convolutions treat the text as a ring: the end is glued to the beginning, so late tokens leak into early ones. Make sure yours can't.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def hyena_operator(
    v: Float[Tensor, "batch tokens width"],
    gate1: Float[Tensor, "batch tokens width"],
    gate2: Float[Tensor, "batch tokens width"],
    filter1: Float[Tensor, "tokens width"],
    filter2: Float[Tensor, "tokens width"],
) -> Float[Tensor, "batch tokens width"]:
    """Hyena of order two: convolve, gate, convolve, gate. No token sees a later one."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n = v.shape[1]

    def convolve(x: Tensor, f: Tensor) -> Tensor:
        size = 2 * n  # room for the tail, so that it doesn't wrap round to the start
        return t.fft.irfft(t.fft.rfft(x, n=size, dim=1) * t.fft.rfft(f, n=size, dim=0), n=size, dim=1)[:, :n]

    return gate2 * convolve(gate1 * convolve(v, filter1), filter2)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_hyena_operator(hyena_operator)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - cutting the ring</summary>

What happens to the tail of the convolution if the ring is twice as long as the text and the second half is empty?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - who can work under attention?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Write the whole comparison: train a toy for every partner and place, and return one table of accuracies.

- `utils.train_toy(layers, task, cores, device=device)` trains three seeds side by side. `layers` lists the two mixers from the bottom up, so `("RG-LRU", "attention")` puts the RG-LRU *under* attention.
- `utils.toy_accuracy(model, task)` returns the accuracy of the three seeds on fresh lists.
- Return `{(task, partner, place): accuracies}`, with `place` either `"under"` or `"over"` attention.

A comparison needs its controls. `utils.PARTNERS` has them: "nothing" is attention alone, and "shift by one token" hands every token its left neighbour and can't remember anything else. Which of the RG-LRU's results could you *not* explain with a shift?
Attention over attention is the same model as attention under attention, so train that pair once and use it for both places.
For the second task, train only the `"under"` place: a partner that can't help from above on the easy list won't on the hard one.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def partner_table(
    partners: Sequence[str], cores: dict[str, Callable], train: Callable = utils.train_toy, accuracy: Callable = utils.toy_accuracy
) -> dict[tuple[str, str, str], list[float]]:
    """Accuracy per seed of every partner under and over attention on "next door", and under it on "under a heading"."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    table = {}
    for task, places in (("next door", ("under", "over")), ("under a heading", ("under",))):
        for partner in tqdm(partners, desc=task):
            for place in places:
                if partner == "attention" and place == "over":
                    table[task, partner, "over"] = table[task, partner, "under"]
                    continue
                layers = (partner, "attention") if place == "under" else ("attention", partner)
                table[task, partner, place] = accuracy(train(layers, task, cores, device=device), task)
    return table
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_partner_table(partner_table)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### The table

**Make a prediction first:** on the first list, will the RG-LRU help attention more from below or from above? And which of the partners can a mere shift by one token keep up with, on the first list and on the second?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

CORES = {"RG-LRU": rg_lru, "sLSTM": slstm_memory, "mLSTM": mlstm_memory, "Hyena": hyena_operator}
table = partner_table(utils.PARTNERS, CORES)
guessing = {task: float(np.mean(table[task, "nothing", "under"])) for task in utils.TOY_TASKS}  # attention without a partner
utils.plot_partner_table(table, guessing)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/partner_table.png" width="1000">
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for task, place in (("next door", "under"), ("next door", "over"), ("under a heading", "under")):
    print(f"{task}, partner {place} attention")
    for partner in utils.PARTNERS:
        print(f"    {partner:20} " + "  ".join(f"{score:.2f}" for score in table[task, partner, place]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space: pre-wrap;">FILL_PARTNERS</pre>

</details>

**What does attention need from its partner, and is the RG-LRU anything special?**

<details>
<summary>Answer</summary>

FILL_PARTNER_ANSWER

</details>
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
You've crossed whole memories, ruled out the simpler explanations, built the running state, and trained partners for attention. We ran five more experiments with the same code and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a method, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure. It shows you exactly which part of your picture is off.

**How it works.** Each question shows its change as a diff against something you ran. The questions are independent: none needs another's answer.
Write your answers, and one sentence of reasoning for each, in the answer cell, without running anything new first. Then run `quiz.score(my_answers)` and open the **Reveal** dropdowns.

**Scoring.** The right answer earns full points and any other answer nothing; in the ranking, every pair of runs in the right order earns a point. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20-25 minutes on this quiz.
> ```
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
## What this lesson doesn't show

- **Where the information is.** Crossing tells you which memory *controls* the language and the code when the two disagree. It doesn't tell you that the other memory lacks them. The list knows the language too: that's how the model could name it.
- **Every hybrid, every instruction.** We used one 2-billion-parameter model, one fact, and one kind of instruction. [Afendulev et al. (2026)](https://aclanthology.org/2026.findings-emnlp.2061/) found the same split between language and value in two other hybrids, Qwen3.5 and Falcon-H1, whose recurrent layers are built differently. They call the exchange a *state-swap*, and they also test personas.
- **What happens in ordinary text.** A crossed memory is a situation the model never met in training. The controls show that the model isn't simply broken by it, but they can't show that it uses its memories the same way when they agree.
- **How large models order their layers for speed.** The toys say what attention needs from below. They don't say that this is why Google chose two recurrent layers per attention layer; the Griffin paper argues with speed and memory.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Open questions to try

- **Other instructions.** "Answer in one word", "answer in capital letters", "answer as a pirate". Which of them travel with the running state? What about an instruction the model has to combine with a fact, like "add 1 to every code"?
- **Two facts, one list.** Give both messages the same language but different doors. Can the crossed model still say which door is which?
- **Longer than the window.** RecurrentGemma's attention only sees 2,048 tokens. Put a message further back than that. What is left of the language, and what of the code?
- **Reading the state.** Train a linear probe for the language on the RG-LRU states ([7.3] shows how to do it carefully). Does it find the language in the channels that hold on for long?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further reading

- [Griffin: Mixing Gated Linear Recurrences with Local Attention](https://arxiv.org/abs/2402.19427) (De et al., 2024), and [RecurrentGemma](https://arxiv.org/abs/2404.07839) (Botev et al., 2024), the released model.
- [xLSTM: Extended Long Short-Term Memory](https://arxiv.org/abs/2405.04517) (Beck et al., 2024), with the sLSTM and the mLSTM.
- [Hyena Hierarchy: Towards Larger Convolutional Language Models](https://arxiv.org/abs/2302.10866) (Poli et al., 2023).
- [What Attention Recalls and Recurrence Controls in Hybrid Language Models](https://aclanthology.org/2026.findings-emnlp.2061/) (Afendulev et al., 2026). They cross the memories of Qwen3.5 and Falcon-H1.
- [Zoology: Measuring and Improving Recall in Efficient Language Models](https://arxiv.org/abs/2312.04927) (Arora et al., 2023), on lookup tasks like the ones in Part 4.
'''
