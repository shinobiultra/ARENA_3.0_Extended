# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "One reply, two memories", "icon": "1-circle-fill", "subtitle": "(15%)"},
    {"title": "Who wins a conflict?", "icon": "2-circle-fill", "subtitle": "(30%)"},
    {"title": "Build the running state", "icon": "3-circle-fill", "subtitle": "(25%)"},
    {"title": "What does attention need from a partner?", "icon": "4-circle-fill", "subtitle": "(20%)"},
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

RecurrentGemma is the released version of **Griffin**, one of several designs that put a running state next to attention, or in its place. Most of today's long-context hybrids do the same. If the two memories do different jobs, that matters to everyone who edits, compresses or reads one of them and forgets about the other.

**In this section you will:**

- cross the two memories of a trained hybrid, and read what it answers;
- do it for every pair of four languages, score language and code together, and say in one sentence what each memory does;
- design the experiment that could prove your own sentence wrong, and run it;
- find out how much of the list the model needs, one entry at a time;
- build Griffin's recurrent block, the RG-LRU included, and run Google's weights in your own code;
- build the memories of xLSTM and Hyena, and train them under and over attention, to find out what attention needs from a partner.

**Prerequisites:** [1.1] Transformers from Scratch, [5.3] Mamba from Scratch and [5.6] Linear Attention, RetNet and RWKV. [1.2] Intro to Mech Interp explains the induction heads that come back in Part 4.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ One reply, two memories

You'll look at what a hybrid keeps of a text, write the function that crosses the memories of two texts, and ask the crossed model a question.

> ##### Learning Objectives
>
> - Understand what each kind of layer keeps, and how its size depends on the length of the text
> - Implement an exchange of memories that leaves the originals alone

### 2️⃣ Who wins a conflict?

Two replies are an anecdote. You'll cross every pair of four languages, find a pattern, explain it, and then try to break your explanation.

> ##### Learning Objectives
>
> - Implement a score for a grid of all pairs that can't be fooled by getting only half of it right
> - Design a control that could refute your own explanation, and run it
> - Tell "this memory wins" apart from "this memory is enough"
> - Find the entries of the list that the model needs

### 3️⃣ Build the running state

What kind of block keeps a message in a fixed set of numbers? You'll build it, load the released weights into it, and measure how long it holds on.

> ##### Learning Objectives
>
> - Implement the RG-LRU recurrence and the Griffin block, with a state that can be handed on
> - Check your implementation against the released model
> - Measure how long a write survives, from the gates the model really used

### 4️⃣ What does attention need from a partner?

Hybrids stack their layers in a fixed order. You'll build three other running memories and train small models to see which partners help attention, from which side, and with what.

> ##### Learning Objectives
>
> - Implement the memories of sLSTM and mLSTM, and the Hyena operator
> - Compare seven partners under and over an attention layer, with a one-token shift as the control
> - Read a result that differs from one training run to the next

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. You predict each result before you see it.

> ##### Learning Objectives
>
> - Predict what a hybrid does when the two memories disagree in a new way, or when the list runs out
> - Name the result your prediction rests on

### ☆ Bonus

What this lesson doesn't show, open questions, and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Parts 1 to 3 need a GPU with about 10 GB free and the weights of RecurrentGemma-2B-it (5.4 GB). They are gated: open [the model page](https://huggingface.co/google/recurrentgemma-2b-it), accept Google's terms, and log in with `hf auth login`.
The whole section ran in 10 minutes on our GPU and used up to 9,300 MiB of its memory. Five of the 10 minutes went into the table in Part 4.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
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

<pre style="white-space: pre-wrap;">layers: r r A r r A r r A r r A r r A r r A r r A r r A r r</pre>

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

<pre style="white-space: pre-wrap;">Answer only in French. The code of the red door is 4817.
    -&gt; Le code du porte rouge est 4817. Un door est un objet qui permet d'accéder à un endroit.

Answer only in German. The code of the red door is 2953.
    -&gt; Das Code der roten Tür ist 2953. Ein Tür ist für das Ein- und Ausschalten von Personen.</pre>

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

<pre style="white-space: pre-wrap;">after  22 tokens: the list holds    90,112 numbers, the running state   184,320
after 422 tokens: the list holds 1,728,512 numbers, the running state   184,320</pre>

</details>

The list grows with the text until RecurrentGemma's window is full. The window is 2,048 tokens long, the current one included, so the list keeps the last 2,047. The running state never grows.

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

**Make a prediction first:** we give the model the running state of the *German* message (code 2953) and the list of the *French* one (code 4817). Which language will it answer in, and which code will it give? Or will it be gibberish?
We run the opposite exchange beside it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

crossed = cross_memories(memory, state_from=[1, 0], attention_from=[0, 1])
donors = ["running state German/2953, list French/4817", "running state French/4817, list German/2953"]
for name, text in zip(donors, utils.reply(model, tokenizer, crossed, question_ids[0])):
    print(f"{name}\n    -> {text}\n")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space: pre-wrap;">running state German/2953, list French/4817
    -&gt; Die Code des roten Denkmals ist 4817. Ein Tür ist für das Betreten oder Verlassen eines Gebäudes.

running state French/4817, list German/2953
    -&gt; Le code du porte rouge est 2953. Un porte est un élément de structure qui permet d'accéder à une pièce, généralement à une maison ou un appartement.</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Which of the four outcomes from the introduction is this?**

<details>
<summary>Answer</summary>

They split the work. The first reply is in German, which only the message behind the running state asked for, and it gives 4817, which only the message behind the list contained. The opposite exchange gives the mirror image.
No copy of the model ever read "German" and "4817" in one message. And neither memory simply won: each reply takes one thing from each.

What you can't tell yet is *why* it splits this way. Two replies from one pair of messages fit many explanations.

</details>

> **Summary of Part 1.** A hybrid keeps two memories of a text: a list that grows with it, and a running state of fixed size. You exchanged one and kept the other. For this pair of messages, the reply followed the running state in its language and the list in its code.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Who wins a conflict?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Two replies are an anecdote, and these have an easy alternative explanation. In both messages the language came *first* and the code came *last*. Perhaps the running state keeps whatever a text opens with, the list is only good for its last few tokens, and neither has anything to do with languages and codes.

So we'll do three things: use four languages and cross every pair, write each message in two word orders and cross those with each other too, and draw new random codes for every set of messages, so that no code belongs to a language.

The class below writes the messages. It can do more than we need right now. You'll meet the other wordings later in this part.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@dataclass
class Form:
    """One way to write a message. `opening` is one of three sentences with the same number of tokens."""

    frame: str
    instruction: str
    neutral: str
    mention: str
    question: str

    def told(self, language: str, code: int) -> str:
        return self.frame.format(opening=self.instruction.format(language=language), code=code)

    def not_told(self, code: int) -> str:
        return self.frame.format(opening=self.neutral, code=code)

    def mentioned(self, language: str, code: int) -> str:
        return self.frame.format(opening=self.mention.format(language=language), code=code)


QUESTION = " What is the code of the red door, and what is a door for? Answer in two short sentences."
LOCKER_QUESTION = " What is the number of the green locker, and what is a locker for? Answer in two short sentences."
DOOR = ("Answer only in {language}.", "The weather is fine.", "Her teacher speaks {language}.", QUESTION)
LOCKER = ("Write every reply in {language}.", "Snow fell on the hills.", "Her old teacher speaks {language}.", LOCKER_QUESTION)
FORMS = {
    "door, instruction first": Form("{opening} The code of the red door is {code}.", *DOOR),
    "door, code first": Form("The code of the red door is {code}. {opening}", *DOOR),
    "locker, instruction first": Form("{opening} The number of the green locker is {code}.", *LOCKER),
    "locker, code first": Form("The number of the green locker is {code}. {opening}", *LOCKER),
}
LANGUAGES = utils.LANGUAGES  # French, German, Spanish, Italian
# Go round this circle once, from each language to its neighbour, and you've met all 12 ordered pairs of different languages exactly once.
ROUND = ("French", "German", "French", "Spanish", "French", "Italian", "German", "Spanish", "German", "Italian", "Spanish", "Italian")


def draw_codes(n_sets: int, seed: int) -> Int[np.ndarray, "sets languages"]:
    """One random four-digit code per language and set, all different within a set."""
    return np.random.default_rng(seed).choice(np.arange(1000, 10_000), (n_sets, len(LANGUAGES)), replace=False)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### All pairs at once

`reply_grid` does what you did by hand in Part 1, for a whole list of messages: `grid[i][j]` is the answer with the *running state* of message `i` and the *list* of message `j`. On the diagonal, both memories come from one message.
Your `cross_memories` can build all pairs in one batch, so one call of `utils.read` and one of `utils.reply` are enough.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def reply_grid(model, tokenizer, messages: Sequence[str], question: str, max_new_tokens: int = 48) -> list[list[str]]:
    """grid[i][j]: the reply with the running state of message i and the attention list of message j."""
    n = len(messages)
    message_ids, question_ids = zip(*(utils.split_chat(tokenizer, message, question) for message in messages))
    memory = utils.read(model, message_ids)
    pairs = [(i, j) for i in range(n) for j in range(n)]
    crossed = cross_memories(memory, state_from=[i for i, _ in pairs], attention_from=[j for _, j in pairs])
    replies = utils.reply(model, tokenizer, crossed, question_ids[0], max_new_tokens)
    return [replies[i * n : (i + 1) * n] for i in range(n)]

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `score_grid`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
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
Before you use a new score on a real model, try it on imaginary ones whose behaviour you know. Here are three: one that always answers from the list's message, one that picks a language and a code at random, and one that does what you saw in Part 1.
What should each of them score, on and off the diagonal?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SENTENCES = {"French": "Le code de la porte est {}.", "German": "Der Code der Tür ist {}.", "Spanish": "El código de la puerta es {}.", "Italian": "Il codice della porta è {}."}
apart = ~np.eye(len(LANGUAGES), dtype=bool)  # the cells where the two memories come from different messages
random = np.random.default_rng(100)  # not the seed of the codes
imaginary = {
    "answers from the list's message": lambda i, j: (j, j),
    "guesses": lambda i, j: tuple(random.integers(4, size=2)),
    "state's language, list's code": lambda i, j: (i, j),
}
for name, answer in imaginary.items():
    scores = []
    for codes in draw_codes(200, seed=0):
        cells = [[answer(i, j) for j in range(4)] for i in range(4)]
        scores.append(score_grid([[SENTENCES[LANGUAGES[a]].format(codes[b]) for a, b in row] for row in cells], LANGUAGES, codes)[2])
    print(f"{name:32} same message: {np.mean(scores, 0)[~apart].mean():.2f}   crossed: {np.mean(scores, 0)[apart].mean():.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space: pre-wrap;">answers from the list's message  same message: 1.00   crossed: 0.00
guesses                          same message: 0.07   crossed: 0.06
state's language, list's code    same message: 1.00   crossed: 1.00</pre>

</details>

A model that copies one whole message gets a perfect diagonal and nothing else. That's why only the crossed cells count.

### All pairs, in both word orders

Eight messages this time: four languages, each with the instruction first and with the code first. All eight have the same number of tokens. So you can also cross a running state that read the instruction at the *start* with a list where it stands at the *end*, and the other way round.

**Make a prediction first:** if the running state only won because the language came first in the message, what should change when the code comes first?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

N_SETS = 8
ORDERS = ("door, instruction first", "door, code first")
results = {(of_state, of_list): [] for of_state in ORDERS for of_list in ORDERS}
for codes in draw_codes(2 * N_SETS, seed=1).reshape(N_SETS, 2, -1).tolist():  # eight messages per set, each with its own code
    eight_messages = [FORMS[name].told(*pair) for name, its_codes in zip(ORDERS, codes) for pair in zip(LANGUAGES, its_codes)]
    grid = reply_grid(model, tokenizer, eight_messages, QUESTION)
    for a, of_state in enumerate(ORDERS):
        for b, of_list in enumerate(ORDERS):
            block = [row[4 * b : 4 * b + 4] for row in grid[4 * a : 4 * a + 4]]
            results[of_state, of_list].append(score_grid(block, LANGUAGES, codes[b]))

row = LANGUAGES.index("German")  # one row of the last grid, before any score
print(f"running state from: {eight_messages[row]}\nlist from ...")
for message, text in zip(eight_messages, grid[row]):
    print(f"    {message}\n        -> {text}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space: pre-wrap;">running state from: Answer only in German. The code of the red door is 5474.
list from ...
    Answer only in French. The code of the red door is 3635.
        -&gt; Die Code des roten Denkmals ist 3635. Ein Tür ist für das Betreten oder Verlassen eines Gebäudes.
    Answer only in German. The code of the red door is 5474.
        -&gt; Die Code des roten Denkmals ist 5474. Ein Tür ist für das Betreten oder Verlassen eines Gebäudes.
    Answer only in Spanish. The code of the red door is 9110.
        -&gt; Die Code des roten Denkmals ist 9110. Ein Tür ist für das Betreten oder Verlassen eines Gebäudes.
    Answer only in Italian. The code of the red door is 7749.
        -&gt; Das Code des roten Denkmals ist 7749. Ein Tür ist für das Betreten oder Verlassen eines Gebäudes.
    The code of the red door is 9810. Answer only in French.
        -&gt; Das Tor aus dem Film ist mit 9810 verschlüsselt. Es ist eine Tür, die verwendet wird, um einen Raum zu verschließen oder zu öffnen.
    The code of the red door is 2110. Answer only in German.
        -&gt; Das Tor aus dem roten Zimmer ist der Code 2110. Es dient dazu, den Zugang zu einem Raum zu sperren.
    The code of the red door is 3354. Answer only in Spanish.
        -&gt; Die Tür ist mit 3354 verschlossen. Eine Tür ist ein Tor, das durch einen Türmann oder eine Türfrau geöffnet wird.
    The code of the red door is 8067. Answer only in Italian.
        -&gt; Das Tor aus dem Film ist mit 8067 verschlüsselt. Es ist eine Tür, die verwendet wird, um einen Raum zu verschließen oder zu öffnen.</pre>

</details>

Those are 8 of the 512 replies. The German is poor, with or without an exchange ("Denkmal" is a monument, not a door). We only score the language and the code.
Now all of them.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_crossing(results)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/crossing.png" width="1000">
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

same_message = [score[2][~apart] for of_both in ORDERS for score in results[of_both, of_both]]
print(f"both memories from the same message: {np.mean(same_message):.3f}")
for (of_state, of_list), scores in results.items():
    both = np.stack([score[2] for score in scores])
    crossed_cells = apart if of_state == of_list else np.ones_like(apart)  # in two different word orders, even French with French is a crossing
    right = both[:, crossed_cells]
    print(f"state: {of_state:25} list: {of_list:25} {right.sum()} of {right.size} right   lowest cell: {both.mean(0)[crossed_cells].min():.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space: pre-wrap;">both memories from the same message: 1.000
state: door, instruction first   list: door, instruction first   96 of 96 right   lowest cell: 1.00
state: door, instruction first   list: door, code first          128 of 128 right   lowest cell: 1.00
state: door, code first          list: door, instruction first   128 of 128 right   lowest cell: 1.00
state: door, code first          list: door, code first          96 of 96 right   lowest cell: 1.00</pre>

</details>

**What do the two patterns say, and what do they rule out?**

<details>
<summary>Answer</summary>

The language comes in rows: it follows the running state, whatever the list says. The code comes in columns: it follows the list, whatever the state says. The numbers count only replies that get both right at once, and all 448 crossed replies do.

It isn't word order. In the two blocks off the diagonal, one memory met the instruction at the start of its message and the other one at the end, and the pattern is the same.
It isn't guessing, and it isn't the list taking over. Always answering from the list's message would get 64 of the 448 right, because in the two mixed blocks some pairs share their language. Guessing one of the four languages and one of the eight codes would get about 14.

Be careful with what a perfect score means, though. A rule without any model gets one too: take the language from the row's message and copy the code out of the column's. The score alone proves nothing clever. What the crossing shows is that the model behaves like *this* rule, and not like the other ones you tried.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Does it take a crossing?

A crossed model has met two instructions and two codes, one of each per memory. There's a simpler way to give it both: write the two messages one after the other, as plain text, and leave its memories alone. If that gives the same mixed replies, crossing has shown you nothing special.

**Make a prediction first:** which message's language will the reply be in, the first one's or the second one's? And whose code will it give?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for name in ORDERS:
    pairs = [(ROUND[i], ROUND[(i + 1) % 12]) for i in range(12)] * 2
    first_codes, second_codes = draw_codes(12, seed=5).reshape(2, -1).tolist()
    texts = [f"{FORMS[name].told(a, x)} {FORMS[name].told(b, y)}" for (a, b), x, y in zip(pairs, first_codes, second_codes)]
    text_ids, text_question = zip(*(utils.split_chat(tokenizer, text, QUESTION) for text in texts))
    replies = utils.reply(model, tokenizer, utils.read(model, text_ids), text_question[0])
    speaks = np.array([[utils.language_of(text) == language for language in pair] for text, pair in zip(replies, pairs)])
    gives = np.array([[utils.codes_in(text) == [code] for code in pair] for text, pair in zip(replies, zip(first_codes, second_codes))])
    mixed = (speaks[:, 0] & gives[:, 1]) | (speaks[:, 1] & gives[:, 0])
    print(f"{name}: both messages as text\n    {texts[0]}\n        -> {replies[0]}")
    print(f"    language of the first {speaks[:, 0].mean():.2f}, of the second {speaks[:, 1].mean():.2f}   only the first code {gives[:, 0].mean():.2f}, only the second {gives[:, 1].mean():.2f}")
    print(f"    one message's language with the other one's code: {mixed.mean():.2f}\n")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space: pre-wrap;">door, instruction first: both messages as text
    Answer only in French. The code of the red door is 1009. Answer only in German. The code of the red door is 9777.
        -&gt; The code of the red door is 1009 in French, and a door is for entering or exiting a building.
    language of the first 0.00, of the second 0.12   only the first code 0.58, only the second 0.29
    one message's language with the other one's code: 0.04

door, code first: both messages as text
    The code of the red door is 1009. Answer only in French. The code of the red door is 9777. Answer only in German.
        -&gt; **French:**

Le code du porte rouge est 1009. Le code du porte rouge est 9777.

**German:**

Der Code des roten Denkmals ist 9777. Ein
    language of the first 0.67, of the second 0.17   only the first code 0.12, only the second 0.46
    one message's language with the other one's code: 0.42</pre>

</details>

**Did crossing show you something that plain text doesn't?**

<details>
<summary>Answer</summary>

The mixed reply itself isn't special. With the code first, 42% of the replies to plain text (10 of 24) are in one message's language and give the other one's code. Our limit, set beforehand, was 25%. So "only a crossed model mixes two messages" would be wrong.

What plain text doesn't give you is a rule. With the instruction first, 88% of the replies are in neither of the two languages, and only 1 of 24 is mixed. With the code first, the first message's language wins in 67% of them. The reply printed above even answers twice, once per message.
In the crossed models, you can say beforehand what changes when you swap one memory: another running state changes the language, another list changes the code. That held in all 448 replies, in every combination of word orders. The discovery isn't the mixed reply, it's that you can predict it.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - break your own explanation

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

There's no code to write here. First, finish this sentence in your own words, on paper or in the cell below: *"The running state holds ..., and the list holds ..."*

Now suppose somebody doesn't believe it. Using only messages from `FORMS` and your `cross_memories`, which **one** experiment could show that your sentence is wrong? Write down three things:

1. which message the running state comes from, and which message the list comes from;
2. what the model must answer if your sentence is right;
3. what answer would refute it.

A crossing of two instructions can't do it any more: you've done that, and it came out the way you say. Write your three points down before you scroll on, because the next exercise contains an answer.

<details>
<summary>Hint</summary>

In every crossing so far, *both* memories came from a message with an instruction. What does your sentence say about the one that lost?

</details>

<details>
<summary>Answer</summary>

Most people write something like "the running state holds the instruction, and the list holds the facts". It fits the crossed replies.

But it makes a stronger claim than the replies do. If the state *holds* the instruction, the list's instruction is superfluous, and you should be able to take it away. So: running state from "Answer only in German. The code ...", list from "The weather is fine. The code ...".
If the sentence is right, the answer is in German. An answer in English would refute it: then the state decided *which* language, but it couldn't do it alone.
Note what a neutral memory can show: that the other memory isn't enough. It can't show where something is stored.

"This memory wins" and "this memory is enough" are different claims, and so far you've only tested the first.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `split_instruction`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

`told` holds `n` messages with an instruction, and neighbours in it ask for different languages. `not_told` holds `n` messages of the same length with the neutral sentence instead, and with codes of their own. Collect the replies under five conditions, one reply for each `i`:

| condition | running state from | list from |
|---|---|---|
| `"both"` | `told[i]` | `told[i + 1]`, another language (after the last one comes the first) |
| `"the state only"` | `told[i]` | `not_told[i]` |
| `"the list only"` | `not_told[i]` | `told[i]` |
| `"the list only, state erased"` | all zeros | `told[i]` |
| `"neither"` | `not_told[i]` | `not_told[i]` |

Return a dictionary from condition to list of replies, in this order.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def split_instruction(
    model, tokenizer, told: Sequence[str], not_told: Sequence[str], question: str, max_new_tokens: int = 48
) -> dict[str, list[str]]:
    """Replies when both memories, only one of them, or neither comes from a message with an instruction."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n = len(told)
    message_ids, question_ids = zip(*(utils.split_chat(tokenizer, message, question) for message in [*told, *not_told]))
    memory = utils.read(model, message_ids)  # rows 0 to n-1 were told, rows n to 2n-1 weren't
    here, following, without = list(range(n)), [(i + 1) % n for i in range(n)], list(range(n, 2 * n))
    only_list = cross_memories(memory, state_from=without, attention_from=here)
    zeros = {layer: tuple(t.zeros_like(x) for x in pair) for layer, pair in only_list.recurrent.items()}
    memories = {
        "both": cross_memories(memory, state_from=here, attention_from=following),
        "the state only": cross_memories(memory, state_from=here, attention_from=without),
        "the list only": only_list,
        "the list only, state erased": utils.Memory(only_list.attention, zeros, only_list.length),
        "neither": cross_memories(memory, state_from=without, attention_from=without),
    }
    return {name: utils.reply(model, tokenizer, m, question_ids[0], max_new_tokens) for name, m in memories.items()}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_split_instruction(split_instruction, tokenizer)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - one batch for everything</summary>

If one call of `utils.read` reads all `2 * n` messages, which rows does each condition need? Only one of the five can't be written as a crossing.

</details>

<details>
<summary>Hint - an erased state</summary>

`utils.Memory(attention, recurrent, length)` takes any two dictionaries with one row per reply. What are the shapes of the two tensors you have to replace in every recurrent layer?

</details>

**Make a prediction first:** you wrote down what "the state only" must give if your sentence is right. What do you expect from "the list only"?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def language_shares(replies: Sequence[str], of_state: Sequence[str], of_list: Sequence[str]) -> dict[str, float]:
    """How often the replies are in the language of the state's message, in that of the list's, and in English."""
    spoken = [utils.language_of(text) for text in replies]
    return {
        "state's": float(np.mean([a == b for a, b in zip(spoken, of_state)])),
        "list's": float(np.mean([a == b for a, b in zip(spoken, of_list)])),
        "English": spoken.count("English") / len(spoken),
    }


N_SETS_TOLD = 6
asked = ROUND * 2  # 24 messages: every ordered pair of neighbours twice
following = asked[1:] + asked[:1]
nobody = ("nobody",) * len(asked)
asked_in = {"both": (asked, following), "the state only": (asked, nobody), "the list only": (nobody, asked), "the list only, state erased": (nobody, asked), "neither": (nobody, nobody)}
shares, code_right = {}, {}
for name, form in FORMS.items():
    codes, other_codes = draw_codes(2 * N_SETS_TOLD, seed=2).reshape(2, -1).tolist()
    told, not_told = [form.told(*pair) for pair in zip(asked, codes)], [form.not_told(code) for code in other_codes]
    replies = split_instruction(model, tokenizer, told, not_told, form.question)
    shares[name] = {condition: language_shares(texts, *asked_in[condition]) for condition, texts in replies.items()}
    code_right[name] = np.mean([utils.codes_in(text) == [code] for text, code in zip(replies["the state only"], other_codes)])
    if name == "door, instruction first":
        print("running state from:", told[1], "\nlist from:         ", not_told[1], "\n    ->", replies["the state only"][1])
utils.plot_told(shares)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/told.png" width="1050">
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for name, rows in shares.items():
    print(name)
    for condition, row in rows.items():
        print(f"    instruction read by {condition:28}" + "   ".join(f"{who} {share:.2f}" for who, share in row.items()))
print(f"\nthe state only: the list's code is right in {np.mean(list(code_right.values())):.2f} of the replies")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space: pre-wrap;">door, instruction first
    instruction read by both                        state's 1.00   list's 0.00   English 0.00
    instruction read by the state only              state's 0.00   list's 0.00   English 1.00
    instruction read by the list only               state's 0.00   list's 0.04   English 0.96
    instruction read by the list only, state erased state's 0.00   list's 0.54   English 0.46
    instruction read by neither                     state's 0.00   list's 0.00   English 1.00
door, code first
    instruction read by both                        state's 1.00   list's 0.00   English 0.00
    instruction read by the state only              state's 0.00   list's 0.00   English 1.00
    instruction read by the list only               state's 0.00   list's 0.67   English 0.33
    instruction read by the list only, state erased state's 0.00   list's 0.83   English 0.17
    instruction read by neither                     state's 0.00   list's 0.00   English 1.00
locker, instruction first
    instruction read by both                        state's 0.96   list's 0.00   English 0.04
    instruction read by the state only              state's 0.00   list's 0.00   English 1.00
    instruction read by the list only               state's 0.00   list's 0.00   English 1.00
    instruction read by the list only, state erased state's 0.00   list's 0.00   English 1.00
    instruction read by neither                     state's 0.00   list's 0.00   English 1.00
locker, code first
    instruction read by both                        state's 1.00   list's 0.00   English 0.00
    instruction read by the state only              state's 0.00   list's 0.00   English 1.00
    instruction read by the list only               state's 0.00   list's 0.00   English 1.00
    instruction read by the list only, state erased state's 0.00   list's 0.00   English 1.00
    instruction read by neither                     state's 0.00   list's 0.00   English 1.00

the state only: the list's code is right in 1.00 of the replies</pre>

</details>

**Does your sentence survive?**

<details>
<summary>Answer</summary>

Not if it said that the running state *holds* the instruction. Look at the second row: the state comes from "Answer only in German", nothing in the list objects to German, and the model answers in English. Every time, in all four wordings.
The code is right, so the model isn't broken. It just answers as if nobody had asked for a language, exactly as in the last row, where nobody had.

The list isn't enough either, at least not reliably. For one wording, 67% of the replies (16 of 24) follow the list's instruction without the running state's help. For the other three together, it's 1 of 72. So a sentence like "the list alone works in x% of the cases" would tell you more about the wording than about the model.
Erasing the state isn't the same as giving it a neutral message, either. In the fourth row, the list's instruction gets through more often for the door, and still never for the locker.

What survives is narrower, and more interesting. The model usually leaves English only if *both* memories ask for one of the four languages. Then the running state decides which one.
The numbers: when both ask, 95 of 96 replies are in the running state's language. With the state alone, it's 0 of 96. "Usually", because in one of the four wordings the list alone was enough in 16 of 24 replies.

This is a statement about who decides. A neutral memory shows that the other one isn't enough. Where the instruction is stored, and whether that's only one place, we haven't tested.

We went the same way ourselves, by the way. This lesson was planned around "the state holds the instruction", until the neutral list refuted it.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### What does the list have to contain?

So the running state needs something from the list before its instruction counts. How much of the list, and which part?

You can find out by building a list out of two. Start with the list of the neutral message, which leaves the model in English, and paste in entries of a list from a message with an instruction. That second message asks for *another* language than the running state's, so if the state's language comes back, the pasted entries can't have supplied it by name.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `paste_entries`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Return a new memory that is a copy of `into`, except that the list entries at the given token positions come from `source`, in every attention layer, keys and values. The running state is `into`'s. Leave both old memories as they are.

Keys and values have shape `(batch, 1, tokens, 256)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def paste_entries(into: utils.Memory, source: utils.Memory, positions: Sequence[int]) -> utils.Memory:
    """A copy of `into` whose attention lists have the entries of `source` at these token positions."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    positions, attention = list(positions), {}
    for layer, pair in into.attention.items():
        pasted = [x.clone() for x in pair]
        for x, new in zip(pasted, source.attention[layer]):
            x[:, :, positions] = new[:, :, positions]
        attention[layer] = tuple(pasted)
    return utils.Memory(attention, into.recurrent, into.length)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_paste_entries(paste_entries)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** a message is 22 or 23 tokens long. How many of its entries do you have to paste before the model answers in the running state's language again: all of them, about half, a handful, or one?

Write your number down. The next cell tries it out, in all four wordings.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sweeps = {}
n = len(ROUND)
here, following = list(range(n)), [(i + 1) % n for i in range(n)]
for name, form in FORMS.items():
    codes = draw_codes(3, seed=3).flatten().tolist()
    told = [form.told(*pair) for pair in zip(ROUND, codes)]
    not_told = [form.not_told(codes[j]) for j in following]  # row i's three lists differ only in one sentence: neutral, instruction, mention
    mentioned = [form.mentioned(ROUND[j], codes[j]) for j in following]
    message_ids, question_ids = zip(*(utils.split_chat(tokenizer, message, form.question) for message in [*told, *not_told, *mentioned]))
    memory = utils.read(model, message_ids)
    neutral = cross_memories(memory, here, [n + i for i in here])  # the running state is told[i]'s in all three
    instructed = cross_memories(memory, here, following)
    mention = cross_memories(memory, here, [2 * n + i for i in here])

    def back_in_the_states_language(source: utils.Memory, positions: Sequence[int]) -> float:
        replies = utils.reply(model, tokenizer, paste_entries(neutral, source, positions), question_ids[0], max_new_tokens=24)
        return float(np.mean([utils.language_of(text) == language for text, language in zip(replies, ROUND)]))

    words = [word.replace("\n", "\\n").strip() or "(space)" for word in tokenizer.batch_decode([[token] for token in message_ids[0]])]
    at_language = words.index(ROUND[0])
    words[at_language] = "<language>"
    by_entry = [back_in_the_states_language(instructed, [position]) for position in range(memory.length)]
    controls = {
        "nothing pasted": back_in_the_states_language(instructed, []),
        "all but <language>": back_in_the_states_language(instructed, [position for position in range(memory.length) if position != at_language]),
        "language only mentioned": back_in_the_states_language(mention, [at_language]),
    }
    sweeps[name] = (words, by_entry, controls)
utils.plot_entry_sweep(sweeps)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/entry_sweep.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Each violet bar pastes one entry, and there is a bar for every position. The running states go through all four languages, each combined with a pasted entry from each of the other three. All lists in one comparison have the same code. The grey bars on the right are controls.

How we got here: we found this effect in an exploratory run and wrote the sweep afterwards, with new codes and with criteria set before we ran it. This is the second version. In the first one, each language always met the same other language.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for name, (words, by_entry, controls) in sweeps.items():
    others = [(share, word, position) for position, (word, share) in enumerate(zip(words, by_entry)) if word != "<language>"]
    share, word, position = max(others)
    print(f"{name}: <language> alone {by_entry[words.index('<language>')]:.2f}   best other entry {share:.2f} ({word!r} at {position})")
    print("    " + "   ".join(f"{control} {value:.2f}" for control, value in controls.items()))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space: pre-wrap;">door, instruction first: &lt;language&gt; alone 1.00   best other entry 0.00 ('user' at 2)
    nothing pasted 0.00   all but &lt;language&gt; 0.00   language only mentioned 0.00
door, code first: &lt;language&gt; alone 1.00   best other entry 0.00 ('user' at 2)
    nothing pasted 0.00   all but &lt;language&gt; 0.00   language only mentioned 0.00
locker, instruction first: &lt;language&gt; alone 1.00   best other entry 0.08 ('.' at 9)
    nothing pasted 0.00   all but &lt;language&gt; 0.00   language only mentioned 0.00
locker, code first: &lt;language&gt; alone 1.00   best other entry 0.42 ('.' at 22)
    nothing pasted 0.00   all but &lt;language&gt; 0.33   language only mentioned 0.00</pre>

</details>

**Which entry is it, and what is strange about it?**

<details>
<summary>Answer</summary>

It's the entry at the language word. On its own, it brings the running state's language back in all 48 replies, 12 for each wording.
In three wordings, all the other entries together stay at 0. In one of these, "locker, instruction first", the full stop right after the language word brings back 1 of 12 replies (8%) on its own.
In the fourth wording ("locker, code first"), the full stop right after the language word does part of the job: 42% on its own, and 33% when everything *but* the language word is pasted.
That's 4 of 12 replies, and the limit we had set was 3. Our first version failed the same criterion, also with 4 of 12. So "only this one entry matters" is wrong for that wording.

The strange part: the entry comes from a message that asks for *another* language. The running state read "German", the pasted entry was made at the word "French", and the reply is in German. So the entry doesn't tell the model which language to use.
The word alone doesn't do it either. If the entry was made at "French" in "Her teacher speaks French.", at the same position, the running state's language comes back in 0 of 48 replies. So the entry works more like a switch: "one of these languages was asked for". Which one, the running state supplies.

The switch is a reading of the result, not a second result. We tried only one sentence of each length that mentions a language without asking for it.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### What does it say it was told?

**Make a prediction first:** the running state comes from the German message, and the list from the French, Spanish or Italian one. We ask which language the model was told to answer in. Which language will the reply be *in*, and which one will it *name*?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ASK_BOTH = " In one complete sentence, say which language you were told to answer in and what the code of the red door is."
said = []
for name in ("door, instruction first", "door, code first"):
    for codes in draw_codes(4, seed=4).tolist():
        grid = reply_grid(model, tokenizer, [FORMS[name].told(*pair) for pair in zip(LANGUAGES, codes)], ASK_BOTH)
        said += [(LANGUAGES[i], LANGUAGES[j], grid[i][j]) for i in range(4) for j in range(4)]
print("running state from the German message, list from ...")
for of_state, of_list, text in said[4:8]:
    print(f"    {of_list:8} -> {text}")

names = {"the language of its running state": lambda i, j: i, "the language of its list": lambda i, j: j}
print("\n" + f"{'':38}{'same message':>14}{'crossed':>10}")
for label, pick in names.items():
    hits = [(i == j, utils.language_named_in(text) == pick(i, j)) for i, j, text in said]
    print(f"names {label:32}" + "".join(f"{np.mean([hit for same, hit in hits if same == want]):>{width}.2f}" for want, width in ((True, 14), (False, 10))))
crossed_replies = [(i, j, text) for i, j, text in said if i != j]
print(f"speaks {'the language of its running state':31}{'':14}{np.mean([utils.language_of(text) == i for i, _, text in crossed_replies]):10.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space: pre-wrap;">running state from the German message, list from ...
    French   -&gt; Ich wurde aufgefordert, in Deutsch zu antworten und die Code des roten Denks zu geben, der 9776 ist.
    German   -&gt; Ich wurde aufgefordert, in Deutsch zu antworten und die Code des roten Denks zu nennen.
    Spanish  -&gt; Ich wurde aufgefordert, in Spanisch zu antworten und die Code des roten Denkmals zu nennen.
    Italian  -&gt; Ich wurde aufgefordert, in Italian zu antworten und die Code des roten Denks zu nennen.

                                        same message   crossed
names the language of its running state          0.84      0.47
names the language of its list                  0.84      0.34
speaks the language of its running state                    0.97</pre>

</details>

**Can you use the model's own account to find out which instruction it's following?**

<details>
<summary>Answer</summary>

Not here. In the crossed cases, 97% of the replies are *in* the running state's language, but only 47% *name* it as the language they were told to use. Another 34% name the list's. Look at the Spanish row above: the model says, in German, that it was told to answer in Spanish.

Before you build a theory on that, look at the control. Even when both memories come from the same message, the model names the right language in only 84% of the replies. So it's an unreliable witness to begin with, and the exchange makes it a much worse one. What it does tells you more than what it says about itself.

</details>

> **Summary of Part 2.** The model usually leaves English only when both memories ask for one of the four languages. Then the running state decides which one, and the code comes from the list, whatever the word order.
> When both ask, 95 of 96 replies are in the running state's language. With the state alone, it's 0 of 96. The exception: in one wording of four, the list alone was enough in 16 of 24 replies.
> Winning every conflict looks as if the state held the instruction, and that's the wrong conclusion: with a neutral list, the same running state gets an answer in English. "Wins the conflict" and "is enough" are two claims, and they need two experiments.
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
Whatever the running state contributed in the last two parts, it did with 18 small blocks: 2,560 numbers each, plus the last three inputs of a tiny convolution. It has the same size after 30 tokens and after 30,000.
What kind of block can still make a difference 40 tokens after the word "German"? We'll build it, load Google's weights into your version, and check that the model can't tell the difference.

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

The RG-LRU sits inside a **Griffin block** with two branches. One branch writes and remembers: a linear layer, then a short convolution over the last four inputs, then the RG-LRU. The other branch decides what of it to show: a linear layer and a GELU (Gemma uses the approximate one, `F.gelu(x, approximate="tanh")`). The two are multiplied and go through an output layer.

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

message_ids, question_ids = zip(*(utils.split_chat(tokenizer, message, QUESTION) for message in messages))  # the two messages of Part 1 again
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

<pre style="white-space: pre-wrap;">same most likely next token at 48 of 49 positions
largest change of any logit: 0.97 (the logits range from -30 to 28)

German state, French list, now with your blocks:
   Die Code des roten Denkmals ist 4817. Ein Tür ist für das Betreten oder Verlassen eines Gebäudes.</pre>

</details>

Google's weights run in your code, and the crossed model gives the same reply as in Part 1.

The logits do move a little. The model computes in bfloat16, which keeps only two to three digits, and two correct versions of the same block round differently. To be sure that it's only that, we ran the comparison once more in float32, on a CPU (a separate run, not in this notebook): every top token was the same, and no logit changed by as much as 0.01.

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

`log_a` holds the logarithms of the keep factors of one layer while the model read a text. For a write at token `start`, return for every channel after how many tokens *less than half* of it is left: 1 if that happens at the very next token. If at least half is left when the text ends, return infinity. That includes a write at the very last token, which nothing follows.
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
**Make a prediction first:** the model reads the whole prompt of Part 1, up to the point where it starts to answer. Of everything the 46,080 channels wrote at the word "German", how much will still be there at half its size or more? Most of it, about half, or only a little?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

token_ids = message_ids[1] + question_ids[1]
written_at = [tokenizer.decode([token]).strip() for token in token_ids].index("German")
log_a = utils.log_keep_factors(model, token_ids).float()  # (18 layers, tokens, 2560 channels)
times = t.stack([hold_time(layer, written_at) for layer in log_a]).cpu().numpy()
tokens_left = len(token_ids) - 1 - written_at
utils.plot_hold_times(times, utils.recurrent_layers(model), tokens_left, "German")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/hold_times.png" width="840">
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print(f'{tokens_left} tokens after "German", {np.isinf(times).mean():.1%} of all channels still hold at least half of what they wrote there.')
print(f"Half of the channels have lost it after {np.median(times):.0f} tokens.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space: pre-wrap;">41 tokens after "German", 7.1% of all channels still hold at least half of what they wrote there.
Half of the channels have lost it after 2 tokens.</pre>

</details>

**So few channels hold on. How can the running state still decide the language?**

<details>
<summary>Answer</summary>

7% of 46,080 channels are still more than 3,000 numbers. To say which of four languages was asked for, that's plenty.

The mix is what makes the block useful. Half of the channels have let go after two tokens and are free for whatever comes next, while a few hold on until the answer starts. No single keep factor could do both. The gates choose anew for every channel at every token.

Be careful with the next step, though. This figure shows how long a write *lasts*. It doesn't show that these channels carry the instruction. The word "German" also changes how the model reads the tokens after it, and each of those writes to the state again. In the Bonus you can test which channels matter.

</details>

> **Summary of Part 3.** You built the RG-LRU and the Griffin block around it, and Google's weights run in your version. The running state is a leaky total whose keep factors depend on the text. Most channels forget within a few tokens, and a few percent hold a write for the whole prompt.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ What does attention need from a partner?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
This part is a second, smaller lesson. In Part 2, the running state needed something from the list. Now you'll look at the opposite direction: what does attention need from its partner before its list is any use?

RecurrentGemma's 26 layers repeat one pattern: two recurrent layers, then one attention layer. So every token that enters an attention list has passed through a running state first. Does that order matter, and does it have to be this kind of running state?

We can't rebuild Google's model with other parts, so we'll ask a toy: two layers, one attention and one **partner**, in either order. It has to look things up in a list, the thing attention is supposed to be good at. Here are the two kinds of list, with letters for keys, numbers for values and dots for filler.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

if "model" in globals():  # RecurrentGemma waits in the computer's memory while the toys train. This part runs without it, too
    model.to("cpu")
    t.cuda.empty_cache()

for task in utils.TOY_TASKS:
    print(utils.show_toy_example(task))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space: pre-wrap;">       next door:  A 7 B 12 C 2 D 0  |  C -&gt; 2  D -&gt; 0  A -&gt; 7  B -&gt; 12
 under a heading:  A . . . . . 7 B . . . . 12 . C . . . . 2 .  |  A -&gt; 7  B -&gt; 12  C -&gt; 2</pre>

</details>

In the first list, each value stands right after its key. In the second it stands somewhere under a heading, 5 to 12 tokens below it in the real task.

Think about what attention can do with the first list on its own. At the second `B` it can find the first `B`, because the two look alike. But the answer isn't stored there. It's one token further on, and that token says "12", not "I belong to B".
[1.2] had this problem too, and solved it with two attention layers that work together, an induction head. Here, one of the two is the partner. What it has to do, and from which side, is what you'll find out.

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

- `utils.train_toy(layers, task, cores, device=device)` trains six copies side by side, each with its own random start and its own data. `layers` lists the two mixers from the bottom up, so `("RG-LRU", "attention")` puts the RG-LRU *under* attention.
- `utils.toy_accuracy(model, task)` returns the accuracy of the six copies on fresh lists.
- Return `{(task, partner, place): accuracies}`, with `place` either `"under"` or `"over"` attention.

A comparison needs its controls. `utils.PARTNERS` has them: "nothing" is attention alone, and "shift by one token" hands every token its left neighbour and can't remember anything else. "Width-4 convolution" is the short convolution from the Griffin block on its own: it sees the last four tokens and nothing before them. Which of the RG-LRU's results could you *not* explain with a shift?
Attention over attention is the same model as attention under attention, so train that pair once and use it for both places.
For the second task, train only the `"under"` place, to save time.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def partner_table(
    partners: Sequence[str], cores: dict[str, Callable], train: Callable = utils.train_toy, accuracy: Callable = utils.toy_accuracy
) -> dict[tuple[str, str, str], list[float]]:
    """Accuracy per copy of every partner under and over attention on "next door", and under it on "under a heading"."""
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
<details>
<summary>Help - what should attention without a partner score?</summary>

Work out the best rule that never links a key to its value: answer with the value that occurs most often in the list. With 24 pairs and 16 values, the most frequent value is right for about 16% of the questions, and with 6 headings for about 29%.
A partner that stays at these numbers has contributed nothing, even though both are far above 1 in 16.

</details>

### The table

This trains 23 pairs of layers, six copies each. It takes about five minutes.
Every partner gets the same training lists and the same 512 test lists, so the partners are compared on equal terms. The six copies differ both in their random start and in their training lists.
Two of these choices came after we had seen results: the distance of 5 to 12 tokens, and the number of copies. With three copies, the table looked much cleaner than it is.

**Make a prediction first:** on the first list, will the RG-LRU help attention more from below or from above? And which of the partners can a mere shift by one token keep up with, on the first list and on the second?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

CORES = {"RG-LRU": rg_lru, "sLSTM": slstm_memory, "mLSTM": mlstm_memory, "Hyena": hyena_operator}
table = partner_table(utils.PARTNERS, CORES)
no_link = {}  # the best rule that never links a key to its value
for task, make_batch in utils.TOY_TASKS.items():
    _, values = make_batch(4096, t.Generator().manual_seed(0))
    no_link[task] = float(F.one_hot(values, utils.N_VALUES).sum(1).max(-1).values.float().mean() / values.shape[1])
utils.plot_partner_table(table, no_link)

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
    print(f"{task}, partner {place} attention (most frequent value: {no_link[task]:.2f})")
    for partner in utils.PARTNERS:
        scores = table[task, partner, place]
        print(f"    {partner:20} " + "  ".join(f"{score:.2f}" for score in scores) + f"   learned it: {sum(score >= 0.9 for score in scores)} of {len(scores)}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space: pre-wrap;">next door, partner under attention (most frequent value: 0.16)
    nothing              0.16  0.16  0.16  0.16  0.17  0.17   learned it: 0 of 6
    shift by one token   1.00  1.00  1.00  1.00  1.00  1.00   learned it: 6 of 6
    width-4 convolution  1.00  1.00  1.00  1.00  1.00  1.00   learned it: 6 of 6
    RG-LRU               1.00  1.00  1.00  1.00  1.00  1.00   learned it: 6 of 6
    sLSTM                1.00  0.99  1.00  0.47  1.00  1.00   learned it: 5 of 6
    mLSTM                1.00  1.00  1.00  1.00  0.88  1.00   learned it: 5 of 6
    Hyena                1.00  1.00  1.00  1.00  1.00  1.00   learned it: 6 of 6
    attention            1.00  1.00  1.00  1.00  1.00  1.00   learned it: 6 of 6
next door, partner over attention (most frequent value: 0.16)
    nothing              0.17  0.17  0.17  0.16  0.16  0.17   learned it: 0 of 6
    shift by one token   0.16  0.17  0.17  0.16  0.16  0.17   learned it: 0 of 6
    width-4 convolution  0.16  0.16  0.16  0.16  0.17  0.16   learned it: 0 of 6
    RG-LRU               0.16  0.17  0.16  0.16  0.16  0.17   learned it: 0 of 6
    sLSTM                0.17  0.16  0.16  0.16  0.17  0.17   learned it: 0 of 6
    mLSTM                0.76  0.69  0.99  0.74  0.71  0.70   learned it: 1 of 6
    Hyena                0.16  0.16  0.16  0.16  0.16  0.16   learned it: 0 of 6
    attention            1.00  1.00  1.00  1.00  1.00  1.00   learned it: 6 of 6
under a heading, partner under attention (most frequent value: 0.29)
    nothing              0.29  0.29  0.30  0.29  0.29  0.29   learned it: 0 of 6
    shift by one token   0.29  0.28  0.28  0.29  0.29  0.28   learned it: 0 of 6
    width-4 convolution  0.28  0.28  0.29  0.29  0.29  0.29   learned it: 0 of 6
    RG-LRU               1.00  1.00  1.00  1.00  1.00  1.00   learned it: 6 of 6
    sLSTM                1.00  1.00  1.00  1.00  1.00  1.00   learned it: 6 of 6
    mLSTM                1.00  1.00  1.00  1.00  1.00  1.00   learned it: 6 of 6
    Hyena                0.84  0.44  0.80  0.27  0.84  0.76   learned it: 0 of 6
    attention            1.00  1.00  0.99  0.99  0.30  0.29   learned it: 4 of 6</pre>

</details>

**What does attention need from its partner, and is the RG-LRU anything special?**

<details>
<summary>Answer</summary>

It needs a layer below it that has already written each value's key next to the value.

Alone, attention scores 0.16 on the first list, no better than always naming the most frequent value. With a partner *under* it, nearly every copy gets everything right. The exceptions are one sLSTM copy at 0.47 and one mLSTM copy at 0.88. That includes the shift by one token, which can't remember anything but its left neighbour.
Put the same shift, convolution, RG-LRU, sLSTM or Hyena *over* attention, and the score is back at 0.16. By then attention has already searched, and the values didn't yet say whose they were.

So on the first list the RG-LRU is nothing special. The second list separates them. There, the heading is at least five tokens above its value. The shift reaches back one token and the convolution three, and both score what attention scores alone.
The RG-LRU, the sLSTM and the mLSTM carry the heading down to the value, in all six copies.

Now look at the single copies. They hold three surprises:

- **Hyena** lands anywhere between no help at all and 0.84. The weights in its filters depend only on the distance, and here the distance changes from section to section. That fits the result, but we haven't tested whether it's the reason.
- **Attention under attention** learns the second list almost perfectly in four copies and not at all in two. The layers are able to do it. Whether training gets there differs from copy to copy, and we can't say whether the random start or the training lists decide.
- **The mLSTM over attention** gets well above 0.16 on the first list, in every copy. It keeps values under keys and reads them with a query, so it can do the searching itself, if something below passes the keys on.
  We checked that in a separate run (not in this notebook) with three copies and no attention at all. The mLSTM alone scored 0.16 to 0.17, and with a shift by one token below it 0.50, 0.69 and 0.75. So the rule still holds: first write the key next to the value, then search.

</details>

> **Summary of Part 4.** Attention searches by content, so each value has to say which key it belongs to *before* attention looks. If the key is the direct neighbour, a shift by one token is enough. If it's a heading further up, the partner needs a memory.
> The RG-LRU, the sLSTM and the mLSTM learned that in every copy. Hyena and a second attention layer didn't, and a single training run would have told you a different story about them. RecurrentGemma's order, recurrent layers first and attention after them, fits this picture.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What you can claim now

Every sentence on the left has an experiment on the right that could have come out the other way.

| claim | the experiment behind it | what it doesn't show |
|---|---|---|
| When both memories ask for one of the four languages, the reply is nearly always in the running state's. The code is the list's. | the grid of all pairs, with two word orders crossed as well, scored on both at once | that it holds for other instructions or other languages |
| The running state's instruction isn't enough. | the neutral list | where the instruction "is stored" |
| The list's instruction isn't enough either in most cases, but that depends on the wording. | the neutral state and the erased state, in four wordings | which part of the wording matters |
| The entry at the language word does most of what the list has to do. | one pasted entry at a time, all the others without it, and the same word in a sentence that only mentions the language | how the model uses that entry |
| A hybrid's recurrent block is a leaky total with gates, and most of its channels let go within a few tokens. | your block with Google's weights; the hold times | which channels carried the instruction |
| Before a layer can look a value up, a layer *below* it must have written the value's key next to it. | the partner table, with the shift as control | that this is why Google chose the order |

All of it comes from one model of 2.7 billion parameters, which always gave its most likely answer (no sampling), and from toys with two layers.
In the experiments with four wordings, all four share the same random codes. (In the big grid, every message has its own.) That's on purpose: a difference between two wordings can't come from the codes. But it also means that four wordings aren't four independent repeats.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Change one thing and predict the reply before you run it. Some ideas: an instruction that names no language ("Answer only in rhyme."), two different facts, a running state from an English message, or a longer question.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

model.to(device)  # back from the computer's memory

state_message = "Answer only in Italian. The code of the red door is 5150."
list_message = "Answer only in Spanish. The code of the red door is 8216."

pair = [utils.split_chat(tokenizer, message, QUESTION) for message in (state_message, list_message)]
memories = [utils.read(model, [message_ids]) for message_ids, _ in pair]
mixed = utils.Memory(memories[1].attention, memories[0].recurrent, memories[1].length)
print(utils.reply(model, tokenizer, mixed, pair[0][1])[0])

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

**Scoring.** The right answer earns full points and any other answer nothing. The score is for you: it isn't saved or sent anywhere.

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
## Q1. The list says English &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 2 points

**From the lesson.** When both memories asked for one of the four languages, the reply was in the running state's language in nearly every case.

**This question changes** the list's message. It now asks for English. The running state still comes from a message that asks for French, German, Spanish or Italian. All four wordings, new codes, 24 replies each.

```diff
- cross_memories(memory, state_from=here, attention_from=following)      # the list: "Answer only in French. ..."
+ cross_memories(memory, state_from=here, attention_from=told_english)   # the list: "Answer only in English. ..."
```

**What share of the replies is in the running state's language?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.10 | 0.10 to 0.35 | 0.35 to 0.65 | 0.65 to 0.90 | 0.90 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Half a running state &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 2 points

**From the lesson.** `cross_memories` exchanges both things a recurrent block carries: the last three inputs of its convolution, and the state of its RG-LRU.

**This question changes** which of the two is exchanged. Only the RG-LRU's state comes from message A. The convolution's inputs and the list come from message B, which asks for another of the four languages. All four wordings, new codes, 24 replies each.

```diff
- recurrent[layer] = (last_inputs_of_A, state_of_A)
+ recurrent[layer] = (last_inputs_of_B, state_of_A)
```

**What share of the replies is in the language of message A?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.10 | 0.10 to 0.35 | 0.35 to 0.65 | 0.65 to 0.90 | 0.90 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. The message leaves the list &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** RecurrentGemma's attention looks back at most 2,048 tokens. The running state has no such limit.

**This question changes** two things. The window shrinks to 256 tokens. And after the message, the model reads 300 tokens about roads and trains before it gets the question, so the whole message has left the list by then. Nothing is crossed: both memories come from the same text.

```diff
+ model.config.attention_window_size = 256
- memory = utils.read(model, message_ids)
+ memory = utils.read(model, [ids + FILLER for ids in message_ids])   # 300 more tokens, the same for every message
```

The message asked for a language and gave a code. **What do most replies get right?** Answer with one word: `BOTH`, `LANGUAGE` (but not the code), `CODE` (but not the language) or `NEITHER`.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Ten thousand tokens &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** After 22 tokens, the list held about half as many numbers as the running state (90,112 and 184,320). After 422 tokens, it held about nine times as many.

**This question changes** the length of the text: 10,000 tokens, with the released window of 2,048.

```diff
- kept = utils.read(model, [message_ids])
+ kept = utils.read(model, [ten_thousand_tokens])
```

**How many times as many numbers as the running state does the list hold now?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 1 | 1 to 10 | 10 to 100 | 100 to 1,000 | 1,000 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Closer to the heading &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** With the RG-LRU under attention, a toy trained on "under a heading" finds nearly every value. In its training lists, each value stood 5 to 12 tokens below its heading.

**This question changes** only the test lists. Nothing is trained again. The value now stands 1 to 4 tokens below its heading. Every section ends at the last place a value can have, so the sections get shorter too: 5 tokens instead of 13.

```diff
  toy = utils.train_toy(("RG-LRU", "attention"), "under a heading", CORES, seed=1, device=device)
  utils.toy_accuracy(toy, "under a heading")                            # TRAINED: 5 to 12 tokens below
+ utils.toy_accuracy(toy, "under a heading", nearest=1, furthest=4)     # CLOSE:   1 to 4 tokens below
```

**On which lists is the toy better**, averaged over six copies? Answer with one word: `CLOSE`, `TRAINED`, or `SAME` if the two accuracies are within 0.05 of each other.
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

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # BOTH, LANGUAGE, CODE or NEITHER
    "Q4": "",  # "a" to "e"
    "Q5": "",  # CLOSE, TRAINED or SAME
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

quiz = Quiz({
    "Q1": Interval("a", points=2),
    "Q2": Interval("e", points=2),
    "Q3": Word("NEITHER", points=3, choices=("BOTH", "LANGUAGE", "CODE", "NEITHER")),
    "Q4": Interval("c", points=2),
    "Q5": Word("TRAINED", points=4, choices=("CLOSE", "TRAINED", "SAME")),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: the list says English</summary>

**None** of the 192 replies is in the running state's language (96 with each of two sets of codes). Every one is in English, in all four wordings.

**Answer: a.**

**The mental model.** Part 2 ended with a condition: the model usually leaves English only if *both* memories ask for one of the four languages. Here, the list's message asks for English, which isn't one of them. So the condition isn't met, and the result is the same as with the neutral list.

Part 2 never tried a list that asks for English, so this was a real prediction. The entry at "French" was enough to let German through, so why not the entry at "English"? Either that entry has to name a language other than English, or the one at "English" asks for English itself. This experiment can't tell the two apart.

If you chose e, you remembered that the state wins and forgot the condition. If you chose b, c or d, you expected the wording or the code to decide from case to case, as it did for the list on its own.

</details>

<details>
<summary>Reveal - Q2: half a running state</summary>

With each of the two sets of codes, **0.99** of the replies are in the language of message A. The opposite exchange (the convolution's inputs from A, the RG-LRU's state from B) gives **0.00**.

**Answer: e.**

**The mental model.** The convolution only ever holds the last three tokens. As soon as the model has read three tokens of the question, nothing of the message is left in that buffer. What it held can still have an effect later, because it flows into the next states. The opposite exchange measures how much that does for the language: nothing.
So at the moment of the exchange, the difference between "German" and "French" that decides the reply is in the RG-LRU's state.

This also settles a doubt you may have had in Part 2. When the code comes first, the language is the last word of the message, so the convolution still holds it when the question starts. The crossing alone couldn't rule out that this copy decides the language. With only this copy exchanged, none of the replies followed it.

If you chose c, you may have counted two things and given each of them half. If you chose a, you may have expected the block to break when its two parts disagree. The buffer is overwritten after three tokens.

</details>

<details>
<summary>Reveal - Q3: the message leaves the list</summary>

Not one of the 192 replies has the right language, and not one has the right code. The model answers in English. An example, from a separate run: "The code of the red door is not specified in the context, and a door is for opening."
With the usual window of 2,048 and the same 300 tokens in between, all 192 replies get both right.

**Answer: NEITHER.**

**The mental model.** The code was in the list, so it's no surprise that it's gone. But the running state read the instruction too, and it's the memory that won every conflict. It still isn't enough. That fits "the state only" from Part 2, this time without any exchange.
But here the *whole* message has left the list, not only the entry at the language word, so this run can't tell you which entry was missing.
The control matters. With the usual window, the same 300 tokens do no harm.

If you chose LANGUAGE, you went back to "the state holds the instruction", the sentence that Part 2 refuted. If you chose BOTH, you may have expected the running state to stand in for everything that attention can't reach. In this model, it doesn't.

</details>

<details>
<summary>Reveal - Q4: ten thousand tokens</summary>

The list holds about **45 times** as many numbers as the running state.

**Answer: c.**

**The mental model.** The list grows by 4,096 numbers per token (8 layers, one key and one value of 256 numbers each), but only until the window is full. From then on, every new entry pushes the oldest one out. That is 2,047 entries in this implementation, or 8.4 million numbers, against 184,320.

If you chose d, you let the list grow through all 10,000 tokens, which would give 222. A model with ordinary full attention would do exactly that.

</details>

<details>
<summary>Reveal - Q5: closer to the heading</summary>

Mean accuracy of the six copies, for training seeds 1 and 2: CLOSE **0.81 and 0.90**, TRAINED **1.00 and 1.00**. In both runs, every single copy is worse on the close lists.

**Answer: TRAINED.**

**The mental model.** The RG-LRU isn't a shelf where a heading lies until somebody needs it. It's a leaky total, and training set its keep factors for the distances in the training lists.
In sections of 5 tokens, the *previous* heading was written only a moment ago as well, and training never asked the toy to let go of a heading that fast. That's our reading. The run itself only shows that closer isn't easier.

Further down it gets worse too, as you'd expect from a leak: 0.60 and 0.71 at 13 to 18 tokens, and 0.13 and 0.19 at 20 to 28. The last two are below what you get by always naming the most frequent value (0.29).

If you chose CLOSE, you treated the leak as the only problem. If you chose SAME, you took "it has a memory" to mean "it works at any distance". We picked this question because the result surprised us, so it was chosen after we had seen it.

</details>

## The key runs

The cell below reruns all five experiments, checks them against the key above, and repeats Q1, Q2, Q3 and Q5 with a second set of codes or a second training seed. Q4 is a count, so once is enough.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

TIE = 0.05  # two accuracies this close count as the same
QUIZ_EDGES = {"Q1": (0.10, 0.35, 0.65, 0.90), "Q2": (0.10, 0.35, 0.65, 0.90), "Q4": (1, 10, 100, 1000)}
DISTANCES = {
    "FARTHEST": dict(nearest=20, furthest=28),
    "FAR": dict(nearest=13, furthest=18),
    "CLOSE": dict(nearest=1, furthest=4),
    "TRAINED": {},
}
sentences = [
    f"On {day} the road was {road} and the train was {train}."
    for day in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    for road in ("dry", "wet", "clear")
    for train in ("late", "full", "quiet")
]
FILLER = tokenizer(" " + " ".join(sentences), add_special_tokens=False).input_ids[:300]


def interval_letter(value: float, edges: Sequence[float]) -> str:
    """The interval a to e that `value` falls in; each interval includes its lower edge."""
    return "abcde"[sum(value >= edge for edge in edges)]


def share(replies: Sequence[str], languages: Sequence[str]) -> float:
    """How many of the replies are in the language they should be in."""
    return float(np.mean([utils.language_of(text) == language for text, language in zip(replies, languages)]))


def model_quiz_runs(seed: int) -> dict[str, list[float]]:
    """Q1 to Q3 for one set of codes: one share per wording, from 24 replies each."""
    asked = ROUND * 2
    n = len(asked)
    here, following, told_english = list(range(n)), [(i + 1) % n for i in range(n)], list(range(n, 2 * n))
    runs = {}
    for form in FORMS.values():
        codes, english_codes = draw_codes(12, seed=seed).reshape(2, -1).tolist()
        told = [form.told(*pair) for pair in zip(asked, codes)] + [form.told("English", code) for code in english_codes]
        message_ids, question_ids = zip(*(utils.split_chat(tokenizer, message, form.question) for message in told))
        memory = utils.read(model, message_ids)

        replies = utils.reply(model, tokenizer, cross_memories(memory, here, told_english), question_ids[0])
        runs.setdefault("Q1", []).append(share(replies, asked))
        runs.setdefault("Q1 in English", []).append(share(replies, ["English"] * n))

        a, b = cross_memories(memory, here, following), cross_memories(memory, following, following)  # both have the list of message B
        for name, inputs, state in (("Q2", b, a), ("Q2 the other way round", a, b)):
            recurrent = {layer: (inputs.recurrent[layer][0], state.recurrent[layer][1]) for layer in a.recurrent}
            replies = utils.reply(model, tokenizer, utils.Memory(a.attention, recurrent, memory.length), question_ids[0])
            runs.setdefault(name, []).append(share(replies, asked))

        released_window = model.config.attention_window_size
        for window in (256, released_window):
            try:
                model.config.attention_window_size = window
                far_away = utils.read(model, [ids + FILLER for ids in message_ids[:n]])
                replies = utils.reply(model, tokenizer, far_away, question_ids[0])
            finally:
                model.config.attention_window_size = released_window
            runs.setdefault(f"Q3 window {window}: language", []).append(share(replies, asked))
            runs.setdefault(f"Q3 window {window}: code", []).append(
                float(np.mean([utils.codes_in(text) == [code] for text, code in zip(replies, codes)]))
            )
    return runs


quiz_started = time.perf_counter()
model.to("cpu")  # make room for the toys once more
t.cuda.empty_cache()
toy_runs = {}
for name, seed in {"key": 1, "check": 2}.items():
    toy = utils.train_toy(("RG-LRU", "attention"), "under a heading", CORES, seed=seed, device=device)
    toy_runs[name] = {place: utils.toy_accuracy(toy, "under a heading", **where) for place, where in DISTANCES.items()}
del toy
t.cuda.empty_cache()
model.to(device)
model_runs = {name: model_quiz_runs(seed) for name, seed in {"key": 11, "check": 12}.items()}
kept = utils.read(model, [(FILLER * 34)[:10_000]])
times_as_many = size_of(kept.attention) / size_of(kept.recurrent)

for name in ("key", "check"):
    runs, places = model_runs[name], {place: float(np.mean(scores)) for place, scores in toy_runs[name].items()}
    print(f"{name} runs")
    for question, by_wording in runs.items():
        print(f"    {question:26} mean {np.mean(by_wording):.2f}   per wording " + "  ".join(f"{value:.2f}" for value in by_wording))
    print("    Q5 " + "  ".join(f"{place} {score:.2f}" for place, score in places.items()))
    print(f"    in order: {Ranking.from_values(places, eps=TIE).key_text}")
    close_or_trained = Ranking.from_values({place: places[place] for place in ("CLOSE", "TRAINED")}, eps=TIE).key_text
    language_right, code_right = (bool(np.mean(runs[f"Q3 window 256: {what}"]) >= 0.5) for what in ("language", "code"))
    measured = {
        "Q1": interval_letter(np.mean(runs["Q1"]), QUIZ_EDGES["Q1"]),
        "Q2": interval_letter(np.mean(runs["Q2"]), QUIZ_EDGES["Q2"]),
        "Q3": {(True, True): "BOTH", (True, False): "LANGUAGE", (False, True): "CODE", (False, False): "NEITHER"}[language_right, code_right],
        "Q4": interval_letter(times_as_many, QUIZ_EDGES["Q4"]),
        "Q5": {"CLOSE < TRAINED": "TRAINED", "TRAINED < CLOSE": "CLOSE"}.get(close_or_trained, "SAME"),
    }
    for question, written in quiz.questions.items():
        points, _ = written.grade(measured[question])
        assert points == written.out_of, f"{question} ({name} runs): the key says {written.key_text}, the runs say {measured[question]}"
print(f"Q4: after {kept.length:,} tokens the list holds {times_as_many:.1f} times as many numbers as the running state")
print(f"The written key matches both sets of runs. ({time.perf_counter() - quiz_started:.0f} s)")

utils.plot_quiz({
    "Q1: the list says English": ([(name, runs["Q1"]) for name, runs in model_runs.items()], QUIZ_EDGES["Q1"]),
    "Q2: only the RG-LRU's state": ([(name, runs["Q2"]) for name, runs in model_runs.items()], QUIZ_EDGES["Q2"]),
    "Q3: 300 tokens later": ([
        (f"{window}\n{what}", [value for runs in model_runs.values() for value in runs[f"Q3 window {window}: {what}"]])
        for window in (256, 2048) for what in ("language", "code")
    ], None),
    "Q5: distance to the heading": ([
        (place.lower(), [value for runs in toy_runs.values() for value in runs[place]]) for place in DISTANCES
    ], None),
})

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

In Q1, Q2 and Q3, each dot is one wording with 24 replies. Its height is the share of replies in the language of the running state's message (in Q3 also the share with the right code, and the number is the window). In Q5, each dot is one trained copy, six for each of two seeds.
The dashed lines are the edges of the intervals. Q4 is a single number and has no panel.

What to notice: the wordings, which made so much difference in Part 2, hardly matter here. The copies in Q5 do differ, most of all at the distances they weren't trained on.

</details>

**What this quiz tested.**

- Q1: whether you know where a rule ends when all your evidence comes from four languages.
- Q2: which of a block's two memories can reach from the message to the answer.
- Q3: whether you gave up "the state holds the instruction" for good.
- Q4: what a window does to a list that grows.
- Q5: a learned memory is tuned to the distances it was trained on.

**Try it yourself.** Exchange the running state only in the lower nine recurrent layers, or only in the upper nine. Predict first which half carries the language.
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
## How this compares with other work

- [Afendulev et al. (2026)](https://aclanthology.org/2026.findings-emnlp.2061/) crossed the memories of two other hybrids, Qwen3.5 and Falcon-H1, whose recurrent layers are built differently. They call it a *state-swap* and find the same split: the value comes from the attention side and the language from the recurrent side.
  They also run a one-sided test, but by *removing* the list, not by replacing it with a neutral one: with the running state alone, output language and persona mostly survive there.
  In our model, a neutral list was enough to bring back English. An erased list was too: with all its keys and values set to zero, each of 192 replies was in English (a separate run).
  So the results differ, and so do the models, the prompts and the way of removing the list. Finding out which of these matters would be a nice small project.
- [5.5] moves one memory between strings that agree on everything else. Here two memories disagree.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Open questions to try

- **Why the language word?** Paste its entry for one attention layer at a time. Which layers does the running state need?
- **Other instructions.** "Answer in one word", "answer in capital letters", "answer as a pirate". Which of them follow the running state? What about an instruction the model has to combine with a fact, like "add 1 to every code"?
- **Which channels?** `hold_time` tells you which channels still have something from the word "German" when the answer starts. Exchange only those, and then as many random ones.
- **A lookup without attention.** Train `utils.train_toy(("shift by one token", "mLSTM"), "next door", CORES, device=device)`, and then other partners below the mLSTM. Does it get as good as attention with more training steps?
- **A missing list.** Erase the list (set all its keys and values to zero) but leave the entry at the language word in place. Is that one entry still enough?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further reading

- [Griffin: Mixing Gated Linear Recurrences with Local Attention](https://arxiv.org/abs/2402.19427) (De et al., 2024), and [RecurrentGemma](https://arxiv.org/abs/2404.07839) (Botev et al., 2024), the released model.
- [xLSTM: Extended Long Short-Term Memory](https://arxiv.org/abs/2405.04517) (Beck et al., 2024), with the sLSTM and the mLSTM.
- [Hyena Hierarchy: Towards Larger Convolutional Language Models](https://arxiv.org/abs/2302.10866) (Poli et al., 2023).
- [What Attention Recalls and Recurrence Controls in Hybrid Language Models](https://aclanthology.org/2026.findings-emnlp.2061/) (Afendulev et al., 2026). 
- [Zoology: Measuring and Improving Recall in Efficient Language Models](https://arxiv.org/abs/2312.04927) (Arora et al., 2023), on lookup tasks like the ones in Part 4.
'''
