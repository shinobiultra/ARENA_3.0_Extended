# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {
        "title": "Waves and dominoes",
        "icon": "1-circle-fill",
        "subtitle": ""
    },
    {
        "title": "A network that answers all at once",
        "icon": "2-circle-fill",
        "subtitle": ""
    },
    {
        "title": "When does each blank know?",
        "icon": "3-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Change a digit nobody wrote",
        "icon": "4-circle-fill",
        "subtitle": ""
    },
    {
        "title": "The third domino",
        "icon": "5-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Held-out Quiz",
        "icon": "bullseye",
        "subtitle": ""
    },
    {
        "title": "Bonus",
        "icon": "star",
        "subtitle": ""
    }
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [14.6] Sudoku and Constraint World Models
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-14-1.png" width="350">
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
Here is a 4×4 Sudoku. Every row, every column and every 2×2 box must hold 1, 2, 3 and 4. Dots and letters are blank.

```text
4 1 | 2 .
A 2 | 4 .
----+----
B . | C 2
. . | . .
```

Start with **A**. Its box already has 4, 1 and 2, so A is 3. Now look at **B**. The printed digits leave two choices there, 1 or 3, and this rule can't decide until you know that A is 3. Then B must be 1. **C** can also be 1 or 3, and it has to wait for B. You solve this board like falling dominoes: first A, then B, then C.

We'll train a small transformer that has to answer for every blank **at once**, in a single forward pass. It never writes A's digit down before it answers for B. And nobody tells it which cells share a row, a column or a box. If it gets B right, how does it do it?

- **Dominoes.** Somewhere inside the network, A's cell settles on a digit. B's cell reads it there, and C's cell reads B's. A digit that nobody wrote travels from blank to blank.
- **Everyone alone.** B's cell goes back to the printed digits and repeats A's reasoning by itself. What happens inside A's cell doesn't matter to B.
- **Seen it before.** There are only 288 finished boards of this size. The network recognises the board from the printed digits, and all its blanks become clear together.

The title calls this a *constraint world model*: does the network build its own picture of the board, in which a digit in one cell rules out digits in others? Or does it get by without one?

**Place your bet before you read on.** Then think about how you would prove it. By the end of the lesson you'll reach into A's cell, make it stand for a digit that nobody wrote, and see what B and C answer.

This is a small version of a question about language models. A model that completes "The capital of the state containing Dallas is" also answers in one pass, without writing "Texas" first ([1.4.2] SAE Circuits looks for that hidden middle step).
With real text we have to guess what the middle step should be. In Sudoku we know exactly which blank needs which, for thousands of boards.
In [14.5 Maze Transformers](../../exercises/part5_maze_transformers/14.5_Maze_Transformers_and_World_Models_exercises.ipynb) the interesting fact, a wall, was printed in the input. Here it isn't: A's digit exists only if the network works it out.

In this section you will:

- write a solver that fills a board in waves, and use it to find pairs of blanks where the first one rules out a digit for the second, and no other cell does;
- train a four-block transformer on finished boards and test it on boards it has never seen;
- read out what every blank would answer after each block;
- replace what one blank stands for inside the network, and measure the answer of its neighbour against three controls;
- follow the change to a third blank, and find out whether it travels through the second one.

**Prerequisites:** [[1.5.3] OthelloGPT](../../../chapter1_transformer_interp/exercises/part53_othellogpt/1.5.3_OthelloGPT_exercises.ipynb).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Waves and dominoes

Before we look inside a network, we work out who needs whom. You'll fill boards wave by wave and collect pairs of blanks where the second can't be decided without the first.

> ##### Learning Objectives
>
> - Compute which digits the printed clues still allow in each blank
> - Implement a solver that records in which wave each blank is filled
> - Select pairs of blanks where only the first one rules out a digit for the second

### 2️⃣ A network that answers all at once

You'll train a small transformer on finished boards. It sees sixteen digits or blanks and gets no information about rows, columns and boxes.

> ##### Learning Objectives
>
> - Implement the forward pass and a loss on the blank cells
> - Compare the network with the wave solver, wave by wave, on unseen boards

### 3️⃣ When does each blank know?

You'll turn the state of every blank into a digit after each block, and compare blanks from different waves.

> ##### Learning Objectives
>
> - Apply the network's own readout to its middle layers
> - Check that reading with a second, trained reader
> - Explain why the order of events isn't yet proof of who reads whom

### 4️⃣ Change a digit nobody wrote

Now the decisive test. You'll make A's cell stand for another digit and see what B answers.

> ##### Learning Objectives
>
> - Write down what each idea predicts before you measure
> - Implement a forward pass in which chosen cells are held at given states
> - Design the change and its controls: same digit, a third digit, and a cell that B has nothing to do with

### 5️⃣ The third domino

If the change reaches C as well, does it go through B? You'll hold B still and find out.

> ##### Learning Objectives
>
> - Test whether a middle cell carries an effect, with a matched control
> - Repeat the experiments on a second network
> - Pair each claim of the lesson with the experiment behind it

### 🎯 Held-out Quiz

Five new situations, from a blank with two informants to a network with only two blocks.

> ##### Learning Objectives
>
> - Use what you measured to predict experiments you haven't seen
> - Compare your reasoning with the results

### ☆ Bonus

Waves on 9×9 boards, open questions, and what this lesson doesn't show.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Everything runs on the processor; you don't need a graphics card or a download. The whole notebook ran in about one minute on a laptop with two threads, most of it for training three small networks. A different processor or thread count can change single answers, so expect small differences from the numbers on this page.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import sys
from itertools import permutations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm

chapter = "chapter14_jepa_world_models"
section = "part6_sudoku_transformers"
root_dir = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / chapter).is_dir())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))

import part6_sudoku_transformers.tests as tests
import part6_sudoku_transformers.utils as utils

MAIN = __name__ == "__main__"
if MAIN:
    t.set_num_threads(min(2, t.get_num_threads()))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Waves and dominoes
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We number the cells from 0 to 15 in reading order and write 0 for a blank. Here is the board from the introduction, with the numbers of our three blanks.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

opening = np.array([4, 1, 2, 0,
                    0, 2, 4, 0,
                    0, 0, 0, 2,
                    0, 0, 0, 0])
A, B, C = 4, 8, 10

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Two cells are **peers** if they share a row, a column or a box. A digit can't appear twice among peers, so the peers of a blank are the only cells that can directly rule a digit out for it. Every cell has seven of them. The function below gives you the three relations separately, each as a 16×16 table.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def peer_relations():
    row, col = np.divmod(np.arange(16), 4)
    other = ~np.eye(16, dtype=bool)
    same_row = (row[:, None] == row) & other
    same_col = (col[:, None] == col) & other
    same_box = (row[:, None] // 2 == row // 2) & (col[:, None] // 2 == col // 2) & other
    return np.stack((same_row, same_col, same_box))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `sudoku_peers`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Return a Boolean array of shape `(16, 16)`. Entry `[i, j]` is true exactly when cells `i` and `j` are peers.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def sudoku_peers():
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return peer_relations().any(axis=0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_sudoku_peers(sudoku_peers)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Two cells can share a row *and* a box. Does your table still say "peer" once, not twice?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `legal_candidates`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 8 minutes on this exercise.
> ```

The **candidates** of a blank are the digits that none of its peers shows. Take boards of shape `(n, 16)` and return a Boolean array of shape `(n, 16, 4)`. The last axis stands for the digits 1 to 4. A printed cell has no candidates: all four entries are false.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def legal_candidates(boards):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    shows = boards[..., None] == np.arange(1, 5)  # board × cell × digit
    ruled_out = np.einsum("ij,njd->nid", sudoku_peers(), shows)
    return ~ruled_out & (boards == 0)[..., None]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_legal_candidates(legal_candidates)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

First make a table "cell j shows digit d" with shape board × cell × digit. For blank i you want to know whether *any* peer j shows d. How can you combine that table with `sudoku_peers()`? (`np.einsum` on Boolean arrays returns "is there any match".)

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for name, cell in (("A", A), ("B", B), ("C", C)):
    digits = np.flatnonzero(legal_candidates(opening[None])[0, cell]) + 1
    print(f"{name}: the printed digits allow {digits.tolist()}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 13px; overflow-x: auto;">A: the printed digits allow [3]
B: the printed digits allow [1, 3]
C: the printed digits allow [1, 3]</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
One candidate is left at A, so A is solved. B and C still have two each. The printed digits alone don't decide them, at least not with this simple rule.

A blank with one candidate is called a **naked single**. Fill in *all* naked singles of the board at the same time and call that **wave 1**. The new digits rule out more candidates, so new naked singles appear. Fill those: wave 2. Go on until nothing changes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `solve_in_waves`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 12 minutes on this exercise.
> ```

Return two arrays of shape `(n, 16)`: the filled boards, and the wave in which each cell was filled. Printed cells have wave 0. If a blank never becomes a naked single, leave it at digit 0 and wave 0.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def solve_in_waves(boards):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    filled, wave = np.array(boards), np.zeros_like(boards)
    for number in range(1, 17):
        candidates = legal_candidates(filled)
        falls = candidates.sum(-1) == 1
        if not falls.any():
            break
        filled[falls] = candidates[falls].argmax(-1) + 1
        wave[falls] = number
    return filled, wave
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_solve_in_waves(solve_in_waves)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

What would go wrong if you filled one naked single and then recomputed the candidates before you filled the next one of the same wave?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

filled, wave = solve_in_waves(opening[None])
print("Filled board:\n", filled.reshape(4, 4))
print("Wave of each cell (0 = printed):\n", wave.reshape(4, 4))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 13px; overflow-x: auto;">Filled board:
 [[4 1 2 3]
 [3 2 4 1]
 [1 4 3 2]
 [2 3 1 4]]
Wave of each cell (0 = printed):
 [[0 0 0 1]
 [1 0 0 2]
 [2 4 3 0]
 [3 4 4 3]]</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A falls in wave 1, B in wave 2 and C in wave 3, as you worked out by hand.

Now we need many boards. There are only 288 finished 4×4 grids, so we can list them all. A puzzle is a finished grid with ten of its sixteen digits hidden, and we keep it only if exactly one of the 288 grids fits the six digits that are left.
We split the *finished grids* into training, validation and test grids before we hide anything, so no test solution appears in training.

One warning about "unseen": if you may rename the digits, the 288 grids are only 12 different patterns, and every test grid has a renamed relative in the training set. Keep the third idea, "seen it before", in mind.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def solution_grids():
    rows = list(permutations(range(1, 5)))
    solutions = []

    def extend(prefix):
        if len(prefix) == 4:
            solutions.append(prefix)
            return
        for row in rows:
            if len(prefix) % 2 and any(set(row[c:c+2]) & set(prefix[-1][c:c+2]) for c in (0, 2)):
                continue
            if all(all(digit != old[c] for old in prefix) for c, digit in enumerate(row)):
                extend([*prefix, row])

    extend([])
    return np.asarray(solutions).reshape(-1, 16)


def split_grids(grids, seed=146):
    shuffled = grids[np.random.default_rng(seed).permutation(len(grids))]
    return shuffled[:192], shuffled[192:240], shuffled[240:]


def sample_puzzles(source, all_grids, *, clues=6, per_grid=16, seed=147):
    """Hide digits at random and keep puzzles with exactly one solution. Returns boards and answers, (n, 16) each."""
    rng = np.random.default_rng(seed)
    # Pack a grid into one integer, three bits per cell. Then one AND compares all shown cells at once.
    bits = 1 << (3 * np.arange(16, dtype=np.int64))
    complete_codes = all_grids @ bits
    puzzles, answers = [], []
    for answer in source:
        accepted = {}
        for _ in range(60):
            shown = np.argpartition(rng.random((max(64, per_grid * 2), 16)), clues - 1, axis=-1)[:, :clues]
            clue_bits = (7 * bits)[shown].sum(axis=-1)
            clue_codes = (bits * answer)[shown].sum(axis=-1)
            unique = ((complete_codes[None, :] & clue_bits[:, None]) == clue_codes[:, None]).sum(axis=1) == 1
            accepted.update((int(code), cells) for code, cells in zip(clue_codes[unique], shown[unique]))
            if len(accepted) >= per_grid:
                break
        if len(accepted) < per_grid:
            raise ValueError("Too many distinct puzzles requested per grid.")
        for cells in list(accepted.values())[:per_grid]:
            board = np.zeros(16, dtype=np.int64)
            board[cells] = answer[cells]
            puzzles.append(board)
            answers.append(answer)
    return np.asarray(puzzles), np.asarray(answers)

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

all_grids = solution_grids()
train_grids, val_grids, test_grids = split_grids(all_grids)
train_boards, train_answers = sample_puzzles(train_grids, all_grids, per_grid=128, seed=147)
val_boards, val_answers = sample_puzzles(val_grids, all_grids, per_grid=128, seed=148)
test_boards, test_answers = sample_puzzles(test_grids, all_grids, per_grid=256, seed=149)
test_filled, test_wave = solve_in_waves(test_boards)
print("Training, validation and test boards:", len(train_boards), len(val_boards), len(test_boards))
print("The opening board's solution is a test grid:", bool((test_grids == solve_in_waves(opening[None])[0]).all(-1).any()))
print(f"Test boards the wave solver completes correctly: {(test_filled == test_answers).all(-1).sum()}")
print("Blanks per wave:", {number: int((test_wave == number).sum()) for number in range(1, test_wave.max() + 1)})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 13px; overflow-x: auto;">Training, validation and test boards: 24576 6144 12288
The opening board's solution is a test grid: True
Test boards the wave solver completes correctly: 12288
Blanks per wave: {1: 49443, 2: 53755, 3: 16099, 4: 3436, 5: 147}</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
This simple solver finishes every board. It has no trained parts at all, so it's our yardstick: it needs the rules, and it needs one wave after the other.

### Who tells B?

We want pairs like A and B from the opening board, where B needs A. That takes some care, because Sudoku has a second way to solve a cell. Suppose B could be 1 or 3, and 1 fits *nowhere else* in B's row. Then B must be 1, and you don't need A.
Players call this a hidden single. A network could use such a **second reason** as well, and then it would look as if B ignores A. The function below marks those blanks.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def second_reason(boards, digits):
    """digits (n, 16) names one digit per cell. True for blanks whose digit fits in no other blank of a row, column or box."""
    candidates = legal_candidates(boards)
    index = np.arange(len(boards))[:, None]
    fits = candidates.transpose(0, 2, 1)[index, digits - 1]  # board × cell × other cell: could it take my digit?
    unit = peer_relations() | np.eye(16, dtype=bool)
    places = np.einsum("rco,nco->rnc", unit.astype(int), fits.astype(int))
    return (places == 1).any(axis=0) & (boards == 0)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `find_dominoes`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Find all pairs A → B on a set of boards. B must meet four conditions:

1. B falls in wave 2.
2. The printed digits leave B exactly two candidates. One is its answer, `b_digit`. The other one is ruled out by A, so we call it `a_digit`.
3. B has no second reason on the printed board. (With `second=True`, select the blanks that *do* have one. We'll need them later.)
4. Among B's peers, exactly `informants` blanks fall in wave 1 with the digit `a_digit`. By default that is one: this blank is A, the only cell that tells B it can't be `a_digit`.

Return an integer array with one row `(board, A, B, a_digit, b_digit)` per pair, in the order of board and then B. If there are several informants, put the first one in the column for A. For the opening board, the row for our A and B is `(0, 4, 8, 3, 1)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def find_dominoes(boards, answers, *, informants=1, second=False):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    candidates, peers = legal_candidates(boards), sudoku_peers()
    _, wave = solve_in_waves(boards)
    waiting = (wave == 2) & (candidates.sum(-1) == 2) & (second_reason(boards, answers) == second)
    rows = []
    for board, b in np.argwhere(waiting):
        b_digit = answers[board, b]
        first, last = np.flatnonzero(candidates[board, b]) + 1
        a_digit = first + last - b_digit
        says_taken = np.flatnonzero(peers[b] & (wave[board] == 1) & (answers[board] == a_digit))
        if len(says_taken) == informants:
            rows.append((board, says_taken[0], b, a_digit, b_digit))
    return np.array(rows, dtype=int).reshape(-1, 5)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_find_dominoes(find_dominoes)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1</summary>

You already have everything for conditions 1 to 3 as arrays of shape `(n, 16)`. Combine them into one Boolean array, then loop over `np.argwhere` of it.

</details>

<details>
<summary>Hint 2</summary>

For condition 4, look at one board at a time. Which cells are peers of B, *and* fell in wave 1, *and* have the answer `a_digit`? Why does a printed cell never pass?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

dominoes = find_dominoes(test_boards, test_answers)
with_second = find_dominoes(test_boards, test_answers, second=True)
print("Pairs on the opening board (board, A, B, a_digit, b_digit):")
print(find_dominoes(opening[None], solve_in_waves(opening[None])[0]))
print(f"Test pairs without a second reason on the printed board: {len(dominoes)}")
print(f"Test pairs with one: {len(with_second)}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 13px; overflow-x: auto;">Pairs on the opening board (board, A, B, a_digit, b_digit):
[[0 4 8 3 1]]
Test pairs without a second reason on the printed board: 5023
Test pairs with one: 20855</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Most pairs have a second reason. Without that check, four out of five of our "dominoes" would have been blanks that the printed digits settle without A.

## Summary of 1️⃣

- Filling naked singles wave by wave solves every board, with no training.
- In a pair A → B, the printed digits leave B two choices, and in wave 2 A is the only cell that removes one of them.
- We chose the pairs from the puzzle alone, before there is any network. That way our choice can't favour one of the three ideas.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ A network that answers all at once
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Our transformer gets a sequence of sixteen tokens, one per cell. A token is a digit or "blank". Each cell starts as the sum of two learned vectors, one for its token and one for its position. Then come four blocks.
In each block every cell can look at every other cell (there's no causal mask, because a board has no direction), and an MLP updates each cell by itself. At the end, one linear readout turns the state of every cell into four scores, one per digit.

Two things follow, and we'll use both later:

- The network is never told that cell 0 and cell 3 share a row. If it treats peers differently from other cells, it has learned that.
- Before the first block, a blank cell's state is the same on every board: "blank" plus its position. So whatever a blank knows about its digit, it has collected inside the network.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class SudokuBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))

    def forward(self, state, visible=None):
        """`visible` (board × cell × cell, optional) says which cells each cell may look at."""
        batch, cells, width = state.shape
        q, k, v = self.qkv(self.norm1(state)).reshape(batch, cells, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        mask = None if visible is None else visible[:, None]
        read = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        state = state + self.out(read.transpose(1, 2).reshape(batch, cells, width))
        return state + self.mlp(self.norm2(state))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `SudokuTransformer.forward`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Add the token and position vectors, run the blocks, and apply the readout to the last state. `boards` has shape `(batch, 16)` and the logits `(batch, 16, 4)`.

With `cache=True`, return `(logits, states)`. `states` is one tensor of shape `(blocks + 1, batch, 16, width)`: entry 0 is the sum of the two embeddings, and entry `k` is the state after block `k`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class SudokuTransformer(nn.Module):
    def __init__(self, width=48, heads=4, blocks=4):
        super().__init__()
        self.digit = nn.Embedding(5, width)
        self.position = nn.Embedding(16, width)
        self.blocks = nn.ModuleList(SudokuBlock(width, heads) for _ in range(blocks))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4))

    def forward(self, boards, *, cache=False):
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        state = self.digit(boards) + self.position.weight
        states = [state]
        for block in self.blocks:
            state = block(state)
            states.append(state)
        logits = self.readout(state)
        return (logits, t.stack(states)) if cache else logits
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_sudoku_transformer(SudokuTransformer)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`self.position.weight` has shape `(16, width)`. What does broadcasting do when you add it to a tensor of shape `(batch, 16, width)`?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `blank_cross_entropy`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 6 minutes on this exercise.
> ```

The network sees the printed digits, so repeating them would be no achievement. Return the cross entropy averaged over the **blank** cells of the whole batch. Digits run from 1 to 4, but the four scores have the indices 0 to 3.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def blank_cross_entropy(logits, boards, answers):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    blank = boards == 0
    return F.cross_entropy(logits[blank], answers[blank] - 1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_blank_cross_entropy(blank_cross_entropy)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

What shapes do `logits[boards == 0]` and `answers[boards == 0]` have?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_sudoku_transformer(boards, answers, *, blocks=4, steps=800, seed=146, batch_size=128):
    rng = t.Generator().manual_seed(seed)
    with t.random.fork_rng(devices=[]):
        t.random.default_generator.manual_seed(seed)
        model = SudokuTransformer(blocks=blocks)
    boards, answers = t.as_tensor(boards), t.as_tensor(answers)
    optimizer = t.optim.AdamW(model.parameters(), lr=0.002)
    schedule = t.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0005)
    losses = []
    for _ in tqdm(range(steps), desc=f"Training {blocks} blocks, seed {seed}"):
        batch = t.randint(len(boards), (batch_size,), generator=rng)
        optimizer.zero_grad(set_to_none=True)
        loss = blank_cross_entropy(model(boards[batch]), boards[batch], answers[batch])
        loss.backward()
        optimizer.step()
        schedule.step()
        losses.append(loss.item())
    return model.eval(), losses


@t.no_grad()
def run_with_states(model, boards):
    """The digit each cell would answer (n, 16), and all states (blocks + 1, n, 16, width)."""
    parts = [model(chunk, cache=True) for chunk in t.as_tensor(boards).split(512)]
    logits, states = t.cat([part[0] for part in parts]), t.cat([part[1] for part in parts], dim=1)
    return logits.argmax(-1).numpy() + 1, states

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** The network has one forward pass for all ten blanks. On unseen boards, will it do equally well on blanks from every wave? If not, which wave suffers?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

model, losses = train_sudoku_transformer(train_boards, train_answers)
says, states = run_with_states(model, test_boards)
t.manual_seed(0)
untrained_says, _ = run_with_states(SudokuTransformer().eval(), test_boards)

waves = (1, 2, 3, 4)
by_wave = {name: [(digits == test_answers)[test_wave == number].mean() for number in waves]
           for name, digits in (("Transformer", says), ("Untrained transformer", untrained_says))}
solved = ((says == test_answers) | (test_boards != 0)).all(-1)
print(f"Test boards with every blank right: {solved.sum()} of {len(solved)} ({solved.mean():.1%})")
for name, values in by_wave.items():
    print(f"{name:22s}", "  ".join(f"wave {number}: {value:6.1%}" for number, value in zip(waves, values)))

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
left.plot(np.arange(1, len(losses) + 1), losses, color="#4268aa")
left.axhline(np.log(4), color="#6e7681", linestyle="--", label="Four equally likely digits")
left.set(xlabel="Training step", ylabel="Cross entropy on blank cells", title="Training on finished boards")
left.legend()
for shift, (name, color) in zip((-0.2, 0.2), (("Transformer", "#4268aa"), ("Untrained transformer", "#b8bec6"))):
    right.bar(np.array(waves) + shift, 100 * np.array(by_wave[name]), 0.4, color=color, label=name)
right.axhline(100, color="#2c8a78", linestyle="--", label="Wave solver")
right.set(xticks=waves, yticks=range(0, 101, 20), xlabel="Wave in which the rule fills the blank",
          ylabel="Blanks answered correctly (%)", ylim=(0, 128), title="Unseen boards")
right.legend(fontsize=8, loc="upper center", ncols=3)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sudoku_heldout.png" width="900" alt="Training loss, and the share of correct blanks by wave for the trained network, an untrained network and the wave solver">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 13px; overflow-x: auto;">Test boards with every blank right: 11726 of 12288 (95.4%)
Transformer            wave 1: 100.0%  wave 2:  99.9%  wave 3:  98.1%  wave 4:  89.6%
Untrained transformer  wave 1:  26.5%  wave 2:  26.7%  wave 3:  26.0%  wave 4:  24.6%</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** The network gets almost every blank right, and the errors sit in the late waves. Does that show that it solves boards in waves?

<details>
<summary>Answer</summary>

No, though it fits. Blanks from late waves have more candidates and fewer printed digits around them. They would be harder for a network that works in any other way, too. Accuracy tells us what comes out. All three ideas from the introduction can live with this figure, so we have to look inside.

</details>

## Summary of 2️⃣

- The network was never told the rules, and it completes most unseen boards in one pass.
- The later the wave of a blank, the more often the network gets it wrong. That's a hint, not evidence for dominoes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ When does each blank know?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Suppose the network does work like dominoes. Then A's cell should settle on its digit in an early block, B's cell later, and C's cell later still. If every cell works alone, or if the network recognises the whole board, there's no reason for this order.

To see it, we need the third blank for many boards. The function below extends your pairs to chains A → B → C. It asks for four things:

- C falls in wave 3 with two candidates, and B is the only blank that removes one of them.
- C has no second reason, neither on the printed board nor after wave 1.
- **A is not a peer of C.** By the rules, C has no direct business with A.
- B's other candidate is C's answer, as in the opening board (B could be 1 or 3, and C is 3). We'll need this in Part 5: if B changed its mind, C would have to change as well.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def find_chains(boards, answers):
    """One row (board, A, B, C, a_digit, b_digit) per chain. B is `b_digit` and C is `a_digit`, the same digit as A. Each could also be the other."""
    candidates, peers = legal_candidates(boards), sudoku_peers()
    _, wave = solve_in_waves(boards)
    after_wave_1 = np.where(wave == 1, answers, boards)
    middle = {(board, b): (a, a_digit, b_digit) for board, a, b, a_digit, b_digit in find_dominoes(boards, answers)}
    waiting = (wave == 3) & (candidates.sum(-1) == 2)
    waiting &= ~second_reason(boards, answers) & ~second_reason(after_wave_1, answers)
    rows = []
    for board, c in np.argwhere(waiting):
        other = (np.flatnonzero(candidates[board, c]) + 1).sum() - answers[board, c]
        says_other = np.flatnonzero(peers[c] & np.isin(wave[board], (1, 2)) & (answers[board] == other))
        if len(says_other) == 1 and (board, says_other[0]) in middle:
            a, a_digit, b_digit = middle[board, says_other[0]]
            if not peers[a, c] and a_digit == answers[board, c]:
                rows.append((board, a, says_other[0], c, a_digit, b_digit))
    return np.array(rows, dtype=int).reshape(-1, 6)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `early_answers`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

The readout normally sees only the last state. But all states have the same width, so you can ask it early: "if this were the last state, what would you answer?" This is the **logit lens** ([7.1] explains it for language models).

Take `states` of shape `(blocks + 1, n, 16, width)` and return the digit (1 to 4) that every cell would answer after every block, as a NumPy array of shape `(blocks + 1, n, 16)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def early_answers(model, states):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return model.readout(states).argmax(-1).numpy() + 1
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_early_answers(early_answers)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The readout was trained for the last state only. If it finds nothing in an early state, the digit might still be there, written in a way that this readout can't understand. So we also fit a separate linear reader for each state, on validation boards, and draw it as a dotted line.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def trained_reader(fit_states, fit_boards, fit_answers, states):
    """Fit one linear reader per state on the blanks of the fit boards. Return its digits for `states`."""
    blank = t.as_tensor(fit_boards == 0)
    target = F.one_hot(t.as_tensor(fit_answers)[blank] - 1, 4).float()
    digits = []
    for fit, state in zip(fit_states, states):
        x = F.pad(fit[blank], (0, 1), value=1.0)
        weight = t.linalg.solve(x.T @ x + 0.01 * t.eye(x.shape[1]), x.T @ target)
        digits.append((F.pad(state, (0, 1), value=1.0) @ weight).argmax(-1) + 1)
    return t.stack(digits).numpy()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** Draw three curves on paper: the share of A's, B's and C's that are right after 0, 1, 2, 3 and 4 blocks. A guess between two candidates gives 50%. Where does each curve leave the guessing level?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

chains = find_chains(test_boards, test_answers)
val_says, val_states = run_with_states(model, val_boards)
lens = early_answers(model, states)
reader = trained_reader(val_states, val_boards, val_answers, states)
groups = {
    "A (wave 1)": (dominoes[:, 0], dominoes[:, 1], "#c0563b"),
    "B (wave 2)": (dominoes[:, 0], dominoes[:, 2], "#4268aa"),
    "C (wave 3)": (chains[:, 0], chains[:, 3], "#2c8a78"),
}
fig, ax = plt.subplots(figsize=(7.6, 4.1), layout="constrained")
print("Right after block           0      1      2      3      4")
for name, (board, cell, color) in groups.items():
    for digits, style, label in ((lens, "o-", name), (reader, "s:", None)):
        right_share = (digits[:, board, cell] == test_answers[board, cell]).mean(-1)
        ax.plot(range(5), 100 * right_share, style, color=color, label=label, alpha=1 if label else 0.6)
        print(f"{name if label else '   trained reader':22s}", " ".join(f"{share:6.1%}" for share in right_share), f"  n = {len(board)}")
ax.plot([], [], "s:", color="#6e7681", label="Same blanks, trained reader")
ax.axhline(50, color="#6e7681", linestyle="--", linewidth=1, label="Coin between two candidates")
ax.set(xticks=range(5), xlabel="Blocks passed", ylabel="Blanks that would be right (%)", ylim=(0, 104),
       title="When would each blank answer correctly?")
ax.legend(fontsize=8, loc="lower right")
plt.show()
taken_early = lens[2, chains[:, 0], chains[:, 3]] == chains[:, 5]
print(f"After block 2, C's cell would answer with the digit that B will take: {taken_early.mean():.0%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sudoku_waves_by_block.png" width="760" alt="Share of correct answers after each block for blanks A, B and C, with a trained reader and the coin level">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 13px; overflow-x: auto;">Right after block           0      1      2      3      4
A (wave 1)              27.1%  92.2%  98.4%  99.3% 100.0%   n = 5023
   trained reader       22.2%  95.1%  99.4%  99.7% 100.0%   n = 5023
B (wave 2)              26.0%  42.6%  68.2%  96.4%  99.6%   n = 5023
   trained reader       23.1%  41.8%  70.3%  97.0%  99.6%   n = 5023
C (wave 3)              29.3%  69.8%  28.0%  62.5%  95.3%   n = 232
   trained reader       23.7%  76.3%  22.0%  65.5%  93.5%   n = 232
After block 2, C's cell would answer with the digit that B will take: 72%</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** Which of the three ideas does this figure speak against? And can you still defend "everyone alone"?

<details>
<summary>Answer</summary>

It speaks against "seen it before". If the network recognised the whole board, all blanks should become clear together. But A is right in 92% of the cases after one block. B gets to that level only after block 3 (96%), and C only at the very end (95%).
The trained reader shows the same order, so it isn't the readout that comes too late.

"Everyone alone" survives. If B's cell repeats A's reasoning by itself, it has more work to do than A, and more work may need more blocks. Then the order would be the same, although nobody reads anybody. To decide this we have to interfere.

One thing is odd. C starts well (70% after block 1), then turns to the wrong digit (28% right after block 2) and comes back. None of the three ideas predicts this. We come back to it in the Bonus.

</details>

## Summary of 3️⃣

- The answers become reliable in the order of the waves: first A, then B, then C. C takes a wrong turn on the way.
- The order of events doesn't tell us who reads whom.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Change a digit nobody wrote
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We know *when* the digits appear. We don't know whether B's cell *uses* what is in A's cell. To find out, we change A and nothing else.

The printed digits must stay as they are. If we wrote a different digit on the board, every cell could see it. Instead we change what A's cell stands for **inside** the network. The trick is a donor. Say we want A to say 1 instead of 3.
We look for another board where the same cell is blank, falls in wave 1 and is answered with 1. We run the network on that board and copy the state of this one cell after every block. Then we run our own board again, and after every block we overwrite A's state with the donor's.

So A's cell now behaves, from start to end, like a cell that has worked out a 1. All other cells are free. They see the same printed digits as before, and they may ignore A if they like.

You've met this kind of swap as activation patching in [1.4.1] Indirect Object Identification. Here we swap one cell in all layers at once.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - what does each idea predict?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 8 minutes on this exercise.
> ```

There's no code here. Take the opening board. A is 3. B could be 1 or 3, and without the change it answers 1. We'll try four changes:

1. **same**: A says 3, copied from another board. The state is foreign, but the message is the old one.
2. **clash**: A says 1, the digit that B wants.
3. **third**: A says 2 or 4, a digit that B can't be anyway.
4. **stranger**: a blank that shares no row, column or box with B says 1.

Write down what B should answer in each case (still 1, switches to 3, or undecided) under two ideas: "dominoes" and "everyone alone". Then add a third row for a dull explanation that we must rule out: "**confusion**: any foreign state in a cell upsets the network, whatever it says".

<details>
<summary>Hint</summary>

Work with B's two candidates. Which of them does A's message remove?

</details>

<details>
<summary>Answer</summary>

| | same | clash | third | stranger |
|---|---|---|---|---|
| **Dominoes** | still 1 | switches to 3 | undecided: nothing rules out the 3 any more | still 1 |
| **Everyone alone** | still 1 | still 1 | still 1 | still 1 |
| **Confusion** | errors | errors, about as many | errors, about as many | errors, about as many |

The four changes are equally foreign to the network. Only the dominoes care about *which* digit A says and about *who* says it. In "clash" and "stranger" the message is even the same. Only the sender differs.

"Seen it before" makes no clear prediction. A changed cell might spoil the recognition, but then it's the same as confusion.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `run_held`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 12 minutes on this exercise.
> ```

Write a forward pass in which chosen cells are **held** at given states.

- `boards` is an array of shape `(n, 16)`.
- `holds` is a list of pairs `(cells, states)`. `cells` has shape `(n,)`: one cell per board. `states` has shape `(blocks + 1, n, width)`: entry `k` is the state that this cell must have after block `k`, in the same order as the `states` from your `forward`.
- `after` lists the blocks after which you overwrite. With `None`, do it after every block.

Start from the usual sum of the two embeddings and leave it alone: every blank starts with the same state there, so there's nothing to swap. Return the logits, `(n, 16, 4)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def run_held(model, boards, holds, *, after=None):
    boards = t.as_tensor(boards)
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    state = model.digit(boards) + model.position.weight
    rows = t.arange(len(boards))
    for number, block in enumerate(model.blocks, start=1):
        state = block(state)
        if after is None or number in after:
            for cells, states in holds:
                state[rows, t.as_tensor(cells)] = states[number]
    return model.readout(state)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_run_held(run_held, SudokuTransformer)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`state[:, cells]` picks all the listed cells on *every* board. You want cell `cells[0]` on board 0, cell `cells[1]` on board 1, and so on. Which second index do you need?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `four_changes`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 12 minutes on this exercise.
> ```

Now set up the test and its controls. For every pair in `dominoes`, decide which cell gets changed and which digit it should say. Return a dictionary with the keys `"same"`, `"clash"`, `"third"` and `"stranger"`. Each value is a pair of integer arrays `(cells, digits)` with one entry per domino.

- `same`, `clash`, `third`: the cell is A. It says A's own digit, B's digit, or a third one. For `third`, draw one of the two digits that B can't be.
- `stranger`: draw a blank that falls in wave 1, is **not** a peer of B, and doesn't already say `b_digit` (otherwise nothing would change). Its digit is `b_digit`. If a board has no such cell, enter `-1` as the cell.

`wave` and `answers` have shape `(boards, 16)`, and the first column of `dominoes` tells you the board. Use `rng.choice` for the draws.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def four_changes(dominoes, wave, answers, seed=0):
    rng = np.random.default_rng(seed)
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    board, a, b, a_digit, b_digit = dominoes.T
    third = np.array([rng.choice([d for d in range(1, 5) if d not in pair]) for pair in zip(a_digit, b_digit)], dtype=int)
    allowed = (wave[board] == 1) & ~sudoku_peers()[b] & (answers[board] != b_digit[:, None])
    stranger = np.array([rng.choice(np.flatnonzero(row)) if row.any() else -1 for row in allowed], dtype=int)
    return {"same": (a, a_digit), "clash": (a, b_digit), "third": (a, third), "stranger": (stranger, b_digit)}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_four_changes(four_changes)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For the stranger, build one Boolean table of shape `(dominoes, 16)`. `wave[board]` and `sudoku_peers()[b]` both have that shape.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next cell finds the donors and runs the test. We take donors from the validation boards. We only use pairs where the unchanged network answers both A and B correctly, because a B that is wrong already can't tell us anything.

The boards aren't independent: many of them come from the same finished grid. So for the interval around each share, we draw whole *grids* again and again, not single boards.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def donor_states(donors, cells, digits, seed=0):
    """States (blocks + 1, n, width) of blanks at `cells` that the network worked out to be `digits` on other boards."""
    boards, answers, says, states = donors
    rng = np.random.default_rng(seed)
    usable = (solve_in_waves(boards)[1] == 1) & (says == answers)
    chosen = [rng.choice(np.flatnonzero(usable[:, cell] & (answers[:, cell] == digit))) for cell, digit in zip(cells, digits)]
    return states[:, chosen, cells]


def share_with_interval(hits, boards, per_grid=256, draws=1000):
    """Share of hits in percent, and a 95% interval from drawing finished grids again."""
    grid = np.unique(boards // per_grid, return_inverse=True)[1]
    hit, count = np.bincount(grid, hits), np.bincount(grid)
    picks = np.random.default_rng(0).integers(0, len(hit), (draws, len(hit)))
    low, high = np.quantile(hit[picks].sum(1) / count[picks].sum(1), (0.025, 0.975))
    return 100 * hits.mean(), 100 * low, 100 * high


def ask_b(model, dominoes, says, donors):
    """Run the four changes. Each entry holds the kept dominoes ("rows"), the digit that was "said", B's new digits ("b"),
    and the share of the changed cell's *other* blank peers that give a new answer ("others")."""
    board, a, b, a_digit, b_digit = dominoes.T
    known = dominoes[(says[board, a] == a_digit) & (says[board, b] == b_digit)]
    results = {}
    for name, (cells, digits) in four_changes(known, test_wave, test_answers).items():
        rows, cells, digits = known[cells >= 0], cells[cells >= 0], digits[cells >= 0]
        board, b, index = rows[:, 0], rows[:, 2], np.arange(len(rows))
        new = run_held(model, test_boards[board], [(cells, donor_states(donors, cells, digits))]).argmax(-1).numpy() + 1
        others = sudoku_peers()[cells] & (test_boards[board] == 0)
        others[index, b] = False
        results[name] = {"rows": rows, "said": digits, "b": new[index, b], "others": (new != says[board])[others].mean()}
    return results

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** For each of the four changes, what share of the B's will switch to A's old digit? Write down four numbers. Which of them would make you give up your bet from the introduction?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

labels = {"same": "A says its\nown digit", "clash": "A says\nB's digit", "third": "A says a\nthird digit",
          "stranger": "a stranger says\nB's digit"}
donors = (val_boards, val_answers, val_says, val_states)
changed = ask_b(model, dominoes, says, donors)
switched = {}
print("Change      pairs   B switches to A's digit   B keeps its answer   other blank peers with a new answer")
for name, change in changed.items():
    rows, new = change["rows"], change["b"]
    switched[name] = share_with_interval(new == rows[:, 3], rows[:, 0])
    share, low, high = switched[name]
    kept = 100 * (new == rows[:, 4]).mean()
    print(f"{name:10s}  {len(rows):5d}   {share:5.1f}%  [{low:4.1f}, {high:4.1f}] {kept:15.1f}% {100 * change['others']:20.1f}%")

fig, ax = plt.subplots(figsize=(7.4, 3.9), layout="constrained")
utils.bars(ax, [labels[name] for name in switched], list(switched.values()),
           colors=["#8c929c", "#c0563b", "#d9a441", "#8c929c"])
ax.set(ylabel="B's that switch to the other digit (%)", ylim=(0, 104), title="We change one cell. What does B answer?")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sudoku_four_changes.png" width="740" alt="Share of B cells that switch to their other candidate under four changes, with intervals">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 13px; overflow-x: auto;">Change      pairs   B switches to A's digit   B keeps its answer   other blank peers with a new answer
same         5004     0.6%  [ 0.4,  0.8]            99.1%                  0.5%
clash        5004    81.2%  [77.8, 84.1]            18.1%                 12.4%
third        5004    50.2%  [45.8, 54.1]            49.8%                 26.7%
stranger     4445     2.5%  [ 2.0,  3.1]            97.1%                 23.8%</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** Compare the result with your table. Which idea is left?

<details>
<summary>Answer</summary>

Only the dominoes are left.

- **"Same" against "clash".** We change the same cell in the same way, and only the digit is different. The switches go from 0.6% to 81.2%. A B that works alone wouldn't care, and a network that is simply confused would make as many errors in both cases.
- **"Clash" against "stranger".** The message is the same, but it comes from a cell outside B's row, column and box: 2.5%. The stranger isn't silent: among its *own* blank peers, 24% give a new answer. But B doesn't listen to it, although nobody told the network who is related to whom.
- **"Third".** A no longer rules anything out for B, and about half of the B's switch (50.2%).

If A were B's only source, we'd expect 0%, 100%, a tie and 0%. The network comes close, but 18% of the B's keep their answer although A says it's taken. Let's look at them.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### The ones that didn't follow

Almost one B in five keeps its answer. Did the network ignore A there, or did we overlook something?

**Question:** In Part 1 you made sure that B has no second reason. Read condition 3 of `find_dominoes` again. Which loophole does it leave open?

<details>
<summary>Answer</summary>

It only checks the *printed* board. But B's turn comes in wave 2, and by then the other wave-1 blanks have digits, too. With their help, B's digit may fit nowhere else in its row, column or box, even if A stays empty. Such a B doesn't need A.

</details>

**Question:** And what about "third"? A stops saying 3 and says 2 instead. Is B now free to choose? Think about where A's old digit can go.

<details>
<summary>Answer</summary>

Every row, column and box needs a 3 somewhere. If A gives it up, another cell must take it. When B is the only blank left where it fits, the rules now *demand* that B switches.

</details>

Both answers ask for the same check: does a certain digit fit only in B?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `only_fits_in_b`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 12 minutes on this exercise.
> ```

For every domino, build the board as it stands when it's B's turn: the printed digits, plus the answers of all blanks of wave 1. Only A's cell is different: it shows `a_says`, where 0 means blank. Then find out whether `digit` fits only in B, that is, in no other blank of B's row, column or box.

- `boards`, `wave` and `answers` have shape `(boards, 16)`. Don't change them.
- `a_says` and `digit` are integer arrays with one entry per domino.
- Return one Boolean per domino.

You don't have to write the check itself. `second_reason(boards, digits)` from Part 1 does it for any boards and any digits: `digits` names one digit per cell. You only need its result at B.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def only_fits_in_b(dominoes, boards, wave, answers, a_says, digit):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    board, a, b = dominoes[:, :3].T
    index = np.arange(len(dominoes))
    seen = np.where(wave[board] == 1, answers[board], boards[board])
    seen[index, a] = a_says
    digits = answers[board].copy()
    digits[index, b] = digit
    return second_reason(seen, digits)[index, b]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_only_fits_in_b(only_fits_in_b)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`np.where(wave[board] == 1, ..., ...)` gives you a new board per domino. Overwrite A's cell in it. For `digits` you can start from a copy of the answers and overwrite B's cell.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** For the clash, split the B's into those whose own digit fits only in B (A left blank) and all others. Which group follows A more often?

Let's say a digit is **forced** into B if it fits only there. For "third" there are two digits to check, so there are four groups: only B's own digit is forced into B, only A's old digit is, both are, or neither. The average was 50%. Write down a share for each group. Where do you expect a coin?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def print_groups(change, groups):
    rows, new = change["rows"], change["b"]
    for name, group in groups.items():
        share, low, high = share_with_interval((new == rows[:, 3])[group], rows[group, 0])
        print(f"  {name:34s} n = {group.sum():4d}   switches: {share:4.1f}%  [{low:.1f}, {high:.1f}]")


clash, third = changed["clash"], changed["third"]
pairs = clash["rows"]  # the same pairs as in "third"
own = only_fits_in_b(pairs, test_boards, test_wave, test_answers, a_says=np.zeros(len(pairs), dtype=int), digit=pairs[:, 4])
freed = only_fits_in_b(pairs, test_boards, test_wave, test_answers, a_says=third["said"], digit=pairs[:, 3])
print("A says B's digit")
print_groups(clash, {"B's digit fits only in B": own, "it fits elsewhere, too": ~own})
print("A says a third digit")
print_groups(third, {"only B's digit is forced into B": own & ~freed, "both are (a contradiction)": own & freed,
                     "neither is": ~own & ~freed, "only A's old digit is": ~own & freed})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 13px; overflow-x: auto;">A says B's digit
  B's digit fits only in B           n = 2320   switches: 65.4%  [62.7, 68.5]
  it fits elsewhere, too             n = 2684   switches: 94.8%  [93.9, 95.6]
A says a third digit
  only B's digit is forced into B    n =  464   switches:  0.0%  [0.0, 0.0]
  both are (a contradiction)         n = 1856   switches: 32.0%  [29.3, 34.7]
  neither is                         n = 1162   switches: 57.3%  [54.4, 60.4]
  only A's old digit is              n = 1522   switches: 82.2%  [80.2, 83.9]</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The clash.** Where nothing but A speaks against `a_digit`, 95% of the B's follow A. The B's that resist are mostly those with a proof of their own. There, two reasons contradict each other, and A still wins in 65% of the cases.

**"Third".** The 50% looked like a coin on every board. It's an average over four very different groups:

- Only B's own digit is forced into B: not one of 464 switches. (The interval [0, 0] only repeats what it saw. A true rate of up to about 1% could still hide there.)
- Both digits are: 32%. The rules contradict each other here, so there's no correct answer.
- Neither is: 57%. This is the only group that comes near a coin, and it's the only one where these rules leave B a free choice.
- Only A's old digit is: 82%. Nobody tells B to switch. The digit that A gave up needs a new place, and B is the last one left.

So the network doesn't just copy a ban from A to B. Its answers also fit the second way to solve a cell, the one that players call a hidden single. And an average can hide what is going on: always ask who is in it.

One caution: we *sorted* these pairs, we didn't change them. The groups come from different boards and may differ in other ways, too.

## Summary of 4️⃣

- B reads A's digit from A's cell, although nobody ever wrote it down. If A says another digit, B's answer follows.
- It matters which digit is said and who says it. Equally foreign states with the old digit, or from a cell that isn't a peer, change very little.
- Where B has no other reason, 95% follow A. Where the other digits prove B's answer, only 65% do.
- The 50% for "third" hides groups from 0% to 82%. The two rules of Sudoku predict their order.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ The third domino
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A's message changes B. Does the news travel on? In a chain A → B → C, C is no peer of A. If the network works like dominoes, C should change too: A says B's digit, so B switches to its other candidate, and that candidate is C's digit. C has to give way.

Suppose C does change. Then there are still two ways to explain it:

- **Through B:** C reads B, and B has changed.
- **Around B:** the change at A disturbs many cells, and C picks it up somewhere else.

You can separate them with the tool you already have. Change A, and at the same time hold B at the states it had in the *untouched* run. B's cell now carries on as if nothing had happened, although A still says the wrong digit. If the news travels through B, this should save C.

And the control? Holding any cell at its clean states removes some of the disturbance. So hold another blank peer of C instead of B, and see if that saves C as well.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `hold_the_middle`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 12 minutes on this exercise.
> ```

Return a dictionary with three lists of holds, ready for `run_held`:

- `"A changed"`: only A is held, at `a_states`.
- `"B held"`: A is held at `a_states`, and B at its clean states.
- `"other held"`: A is held at `a_states`, and *another blank peer of C* at its clean states. Draw one per chain. It must not be A or B.

`chains` has the columns `(board, A, B, C, a_digit, b_digit)`. `a_states` has shape `(blocks + 1, chains, width)`. `clean_states` has shape `(blocks + 1, boards, 16, width)` and holds the states of **all** boards from the untouched run.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def hold_the_middle(boards, chains, a_states, clean_states, seed=0):
    rng = np.random.default_rng(seed)
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    board, a, b, c = chains[:, :4].T
    index = np.arange(len(chains))
    allowed = (boards[board] == 0) & sudoku_peers()[c]
    allowed[index, a] = allowed[index, b] = False
    other = np.array([rng.choice(np.flatnonzero(row)) for row in allowed])
    change = (a, a_states)
    return {
        "A changed": [change],
        "B held": [change, (b, clean_states[:, board, b])],
        "other held": [change, (other, clean_states[:, board, other])],
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_hold_the_middle(hold_the_middle)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`clean_states[:, board, b]` with two index arrays of the same length gives one cell per chain. What shape does it have, and what shape does `run_held` want?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ask_b_and_c(model, chains, says, clean_states, donors):
    """What B and C answer in each run: {name: (B's digits, C's digits)}, and the kept rows of chains."""
    board, a, b, c, a_digit, b_digit = chains.T
    known = chains[(says[board, a] == a_digit) & (says[board, b] == b_digit) & (says[board, c] == a_digit)]
    board, a, b, c, a_digit, b_digit = known.T
    runs = {"same": [(a, donor_states(donors, a, a_digit))]}
    runs |= hold_the_middle(test_boards, known, donor_states(donors, a, b_digit), clean_states)
    index, results = np.arange(len(known)), {}
    for name, holds in runs.items():
        new = run_held(model, test_boards[board], holds).argmax(-1).numpy() + 1
        results[name] = new[index, b], new[index, c]
    return known, results

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** In the last three rows below, A says the wrong digit. What share of the C's switches when only A is changed? When B is held? When another blank is held?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

known, chain_runs = ask_b_and_c(model, chains, says, states, donors)
c_switched = {}
print(f"{len(known)} chains            B switches    C switches")
for name, (new_b, new_c) in chain_runs.items():
    c_switched[name] = share_with_interval(new_c == known[:, 5], known[:, 0])
    share, low, high = c_switched[name]
    print(f"{name:18s}  {100 * (new_b == known[:, 4]).mean():8.1f}%   {share:8.1f}%  [{low:.1f}, {high:.1f}]")

# The same four runs on the opening board
one = opening[None]
one_says, one_states = run_with_states(model, one)
row = np.array([[0, A, B, C, 3, 1]])
one_runs = {"Untouched": []}
one_runs |= hold_the_middle(one, row, donor_states(donors, [A], [1]), one_states)
titles = {"Untouched": "Untouched", "A changed": "A says 1", "B held": "A says 1, B held clean", "other held": "A says 1, D held clean"}
D = int(one_runs["other held"][1][0][0])
fig = plt.figure(figsize=(11, 7), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=(1, 1.15))
for ax, (name, holds) in zip(top.subplots(1, 4), one_runs.items()):
    new = run_held(model, one, holds).argmax(-1).numpy()[0] + 1
    utils.draw_board(ax, opening, new, before=one_says[0], marks={"A": A, "B": B, "C": C} | ({"D": D} if name == "other held" else {}), title=titles[name])
ax = bottom.subplots()
utils.bars(ax, ["A says its\nown digit", "A says\nB's digit", "A says B's digit,\nB held clean", "A says B's digit,\nanother blank held clean"],
           list(c_switched.values()), colors=["#8c929c", "#c0563b", "#2c8a78", "#8c929c"])
ax.set(ylabel="C's that switch (%)", ylim=(0, 104), title=f"The third domino, {len(known)} chains: C is no peer of A")
fig.suptitle("A digit nobody wrote", fontsize=14)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sudoku_digit_nobody_wrote.png" width="1050" alt="The opening board in four runs, and the share of C cells that switch when A is changed, with B or another blank held at its clean states">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 13px; overflow-x: auto;">221 chains            B switches    C switches
same                     0.9%        4.1%  [1.8, 7.2]
A changed               87.3%       73.8%  [66.7, 79.6]
B held                   0.0%        0.0%  [0.0, 0.0]
other held              87.3%       75.6%  [69.0, 81.6]</pre>

</details>

<details>
<summary>Help - how should I read this figure?</summary>

Top: the opening board. Black digits are printed. Blue digits are the network's answers, and red ones are answers that differ from the untouched run. A's own answer is red wherever we changed A; that's our doing, not a result. In the third board, B can't change because we hold it.
For the same reason, the 0.0% for B in the row "B held" is no result: it can't be anything else. What you should look at is C. D, in the last board, is the other blank peer of C that we hold instead of B.

Bottom: the share of C's that switch, over all chains. The thin lines are 95% intervals from drawing finished grids again. For the bar at zero this method gives [0, 0], because it can only repeat what it saw: no case in 221 chains. A true rate of about 1% could still hide there.
The opening board is a clear case that we picked for the introduction; the bars tell you how often it goes like that.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** In the third run A still says the wrong digit, and all other cells except B are free to react to it. What does C's answer tell you?

<details>
<summary>Answer</summary>

The news reaches C through B. When only A is changed, 74% of the C's switch, although A isn't a peer of C. As soon as B's cell stays as it was, not one of the 221 C's switches. A still says the wrong digit, and it still has its chance to disturb all the other blanks, but C doesn't notice.

Part of this zero was to be expected: A is no peer of C, so the rules give C no reason to read A directly. What the zero adds is that no *other* cell passes the news on to C, either.

The control rules out the easy explanation that holding *any* cell protects C: with another peer of C held, 76% switch, about as many as without it.

In this network some news gets lost on the way: 87% of the B's switch, but only 74% of the C's. Don't take that for a rule yet. It's one network.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### A second network

One network could have found its own odd solution. So we train another one with a different seed: other starting weights and another order of the boards. Everything after that is the same.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

second_model, _ = train_sudoku_transformer(train_boards, train_answers, seed=1)
second_says, second_states = run_with_states(second_model, test_boards)
second_donors = (val_boards, val_answers, *run_with_states(second_model, val_boards))
second_changed = ask_b(second_model, dominoes, second_says, second_donors)
second_known, second_runs = ask_b_and_c(second_model, chains, second_says, second_states, second_donors)
print("B switches            first network   second network")
for name in changed:
    print(f"  {name:18s} {switched[name][0]:12.1f}% {100 * (second_changed[name]['b'] == second_changed[name]['rows'][:, 3]).mean():14.1f}%")
print("C switches")
for name in chain_runs:
    print(f"  {name:18s} {c_switched[name][0]:12.1f}% {100 * (second_runs[name][1] == second_known[:, 5]).mean():14.1f}%")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 13px; overflow-x: auto;">B switches            first network   second network
  same                        0.6%            0.5%
  clash                      81.2%           80.8%
  third                      50.2%           50.0%
  stranger                    2.5%            2.0%
C switches
  same                        4.1%            2.4%
  A changed                  73.8%           87.2%
  B held                      0.0%            0.0%
  other held                 75.6%           83.4%</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Make any blank say any digit and see which answers change. Start with the opening board. Then try to stop the dominoes: which cell has to say what, so that C keeps its answer although A says 1? Or type your own puzzle. (Write 0 for a blank. There must be at least one blank.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_board = opening.copy()
my_cells = [A]   # cells to change, 0 to 15 in reading order; they must be blank
my_digits = [1]  # what each of them should say

before, _ = run_with_states(model, my_board[None])
my_holds = [([cell], donor_states(donors, [cell], [digit])) for cell, digit in zip(my_cells, my_digits)]
after = run_held(model, my_board[None], my_holds).argmax(-1).numpy() + 1
utils.print_boards(my_board, before[0], after[0])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 13px; overflow-x: auto;">puzzle        untouched     changed     (* = different answer)
4 1 2 .       4 1 2 3       4  1  2  3
. 2 4 .       3 2 4 1       1* 2  4  1
. . . 2       1 4 3 2       3* 4  1* 2
. . . .       2 3 1 4       2  3  3* 4</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

- A change of A's unwritten digit travels to C, two dominoes away.
- It goes through B: hold B still, and C is safe. Holding another peer of C doesn't help.
- A second network shows the same pattern, but not the same size: 87% of its C's switch, against 74% in the first.
  That is outside the first network's interval (67% to 80%), which only covers the choice of boards, not the choice of network. So how much news gets lost on the way depends on the network.

## What we can claim

| Claim | Experiment | What could have gone the other way |
|---|---|---|
| Answers become reliable in the order of the waves | Part 3, reading each state early | A trained reader could have shown another order |
| B uses the digit inside A's cell | Part 4, "clash" | "Same" could have caused as many switches as "clash" |
| It knows who is related to whom without being told | Part 4, "stranger" against "clash" | The stranger's message could have worked as well |
| A's word counts less when other digits prove B's answer | Part 4, sorting the pairs | All groups could have switched equally often |
| The news reaches C through B | Part 5, B held | C could still have switched; holding any other cell could have saved it, too |
| It isn't a quirk of one network | Part 5, second network | The second network could have disagreed |

This is the **constraint world model** of the title. Nobody gave the network a table of rows, columns and boxes, or a list of what each blank must be. It learned to let a cell stand for a digit, and to let that digit rule out others in the right places.

The same swap has been done in a real language model.
Lindsey et al. ([On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html), 2025) asked for the capital of the state containing Dallas, replaced the inner "Texas" features by those of California, and the answer changed from Austin to Sacramento.
Biran et al. ([Hopping Too Late](https://arxiv.org/abs/2406.12775), 2024) found that the middle step is worked out in early layers and the second step in later ones, as in our Part 3.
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
Take about 25 minutes. Each question changes one thing about an experiment you ran. Pick an answer, and write one sentence that names the result it follows from. All networks and boards are the ones from the lesson unless the question says otherwise.

## Q1. Two informants · Easy · 2 points

*From the lesson:* A was the only cell that told B "you can't be 3". When A said a third digit instead, half of the B's switched.

*This question changes:* Now **two** blanks of wave 1 tell B the same thing: both are peers of B, and both have the digit that B must not take. We make one of them say a third digit. The other one is left alone.

```diff
- find_dominoes(test_boards, test_answers)
+ find_dominoes(test_boards, test_answers, informants=2)
```

What share of the B's switches to that digit? (a) below 8%, (b) 8–25%, (c) 25–50%, (d) 50–75%, (e) 75% or above.

## Q2. Close B's eyes · Medium · 2 points

*From the lesson:* We changed what A says. B could still look at A.

*This question changes:* We leave A's cell alone, but B may not look at it: in every block, B's attention to A is set to zero, and the rest is rescaled to sum to one. All other cells still see A.

```diff
- run_held(model, boards, [(a, donor_states(donors, a, b_digit))])
+ run_without_looking(model, boards, reader=b, hidden=a)
```

What share of the B's (the same pairs as in Part 4) switches to A's digit? (a) below 5%, (b) 5–20%, (c) 20–40%, (d) 40–70%, (e) 70% or above.

## Q3. A late change · Medium · 2 points

*From the lesson:* We overwrote A's state after every block, and both B and C changed.

*This question changes:* Overwrite A's state only once, after block 3. Only block 4 comes after that.

```diff
- run_held(model, boards, [(a, a_states)])
+ run_held(model, boards, [(a, a_states)], after=(3,))
```

In which cells do at least a fifth of the answers switch? Write `B`, `C`, `both` or `neither`.

## Q4. A printed proof · Medium · 2 points

*From the lesson:* We left out all B's with a second reason on the printed board. Their digit fits nowhere else in some row, column or box, so the printed digits alone prove it, before any blank is filled.

*This question changes:* Take exactly those B's. Then the clash, as before: A says B's digit.

```diff
- find_dominoes(test_boards, test_answers)
+ find_dominoes(test_boards, test_answers, second=True)
```

What share of these B's switches to A's digit, against the printed proof? (a) below 10%, (b) 10–25%, (c) 25–40%, (d) 40–60%, (e) 60% or above.

## Q5. A network with two blocks · Hard · 3 points

*From the lesson:* Four blocks, and the chains A → B → C.

*This question changes:* Train a network with only two blocks, on the same boards, with the same seed and number of steps. Nothing is held.

```diff
- train_sudoku_transformer(train_boards, train_answers)
+ train_sudoku_transformer(train_boards, train_answers, blocks=2)
```

What share of the C's does it answer correctly? (a) below 35%, (b) 35–60%, (c) 60–75%, (d) 75–90%, (e) 90% or above.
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

my_answers = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
my_reasons = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next cell contains the key and scores your answers.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Word

quiz = Quiz({
    "Q1": Interval("a", points=2),
    "Q2": Interval("d", points=2),
    "Q3": Word("B", points=2, choices=("B", "C", "both", "neither")),
    "Q4": Interval("e", points=2),
    "Q5": Interval("b", points=3),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Q1: two informants</summary>

**Answer a.** 3.2% of 2,534 B's switch. With only one informant it was 50.2%.

**Mental model.** One informant is enough. When A stops saying its digit, the other blank still says it, so the digit stays forbidden for B. That is how the *rule* works, and the network behaves in the same way.

If you chose c or d, you carried over the result for "third" from Part 4. There, A was the only informant.

</details>

<details>
<summary>Q2: close B's eyes</summary>

**Answer d.** 55.4% of 5,004 B's switch.

**Mental model.** If B can't see A, nobody tells it which digit is forbidden, as in the change "third" (50.2%). Two very different operations, a foreign state in A or a blocked view of A, lead to similar numbers. This cut leaves A's state alone, so it also speaks against the worry that foreign states did the damage.

If you chose a or b, you expected B to find A's digit in another way. If you chose c, you may have thought that other cells still see A and can pass the news on. That may even save some of the B's, but more than half of them switch. If you chose e, you mixed up "no message" with "the wrong message".

</details>

<details>
<summary>Q3: a late change</summary>

**Answer B.** 33.5% of the B's switch, and none of the 221 C's.

**Mental model.** The news needs one block per domino. In block 4, B can still read the changed A. For C it's too late: C reads B in the same block, and B's state at that moment is still the old one. C could only have reacted by reading A directly, and it doesn't.

If you chose "both", count the blocks: A → B takes one, B → C takes another one. If you chose "neither", you may have remembered that 96% of the B's are right after block 3. But right isn't frozen: block 4 reads A once more and can still overturn B's answer.

</details>

<details>
<summary>Q4: a printed proof</summary>

**Answer e.** 71.1% of 20,827 B's switch, although the printed digits alone prove that A's message is wrong. With "same" it's 0.1%.

**Mental model.** The network can use the second reason only if it has learned it and gives it more weight than A's message. In training, the two never contradict each other, so nothing teaches the network what to do when they do.
In Part 4, B's with a proof that needed wave-1 digits followed A in 65% of the cases. A printed proof is there from the start, and yet it doesn't protect B better. Without any such proof it was 95%, so a proof does seem to count for something. A's word counts for more.

If you chose a, you expected the network to check the message against the printed digits. A careful human would.

</details>

<details>
<summary>Q5: a network with two blocks</summary>

**Answer b.** 49.1% of the C's are right: a coin between two candidates. The same network gets 100.0% of the A's and 96.2% of the B's right.

**Mental model.** Two blocks are enough for A → B, but B's digit comes too late for C. In Part 3, C was the last to become reliable, and Q3 showed that every domino needs a block. This is the small version of "hopping too late" in language models.

If you chose e, you took the high accuracy on wave 3 in Part 2 as a sign that these blanks are easy. They're easy only if there are enough blocks.

</details>

### What this quiz tested

- What B does with no informant, one and two.
- How many blocks the news needs per domino.
- What a network does when two sources disagree, which never happened in training.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Try it yourself - reproduce one result

Change Q3: overwrite A's state only after block 1, or only after block 2. When does the news still reach C? With block 2 you may find *more* switches at C than at B. How can that be? (Think about what A's cell does in the blocks after your change, and when B and C read for the last time.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

try_after = (2,)
board, a, b, c, a_digit, b_digit = known.T
late = run_held(model, test_boards[board], [(a, donor_states(donors, a, b_digit))], after=try_after).argmax(-1).numpy() + 1
index = np.arange(len(known))
print(f"A overwritten after block {try_after}: B switches {np.mean(late[index, b] == a_digit):.0%}, C switches {np.mean(late[index, c] == b_digit):.0%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

The figure below shows the five results. Grey bars repeat a number from the lesson, colored bars are the new runs. The dashed line in the last panel is a coin between two candidates.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

@t.no_grad()
def run_without_looking(model, boards, reader, hidden):
    """A forward pass in which cell reader[i] of board i can't look at cell hidden[i]."""
    boards = t.as_tensor(boards)
    visible = t.ones(len(boards), 16, 16, dtype=t.bool)
    visible[t.arange(len(boards)), t.as_tensor(reader), t.as_tensor(hidden)] = False
    state = model.digit(boards) + model.position.weight
    for block in model.blocks:
        state = block(state, visible)
    return model.readout(state)


def b_switches(change):
    return float(np.mean(change["b"] == change["rows"][:, 3]))


two_informants = ask_b(model, find_dominoes(test_boards, test_answers, informants=2), says, donors)
q1 = b_switches(two_informants["third"])
rows = changed["clash"]["rows"]
blind = run_without_looking(model, test_boards[rows[:, 0]], reader=rows[:, 2], hidden=rows[:, 1])
q2 = b_switches({"rows": rows, "b": blind.argmax(-1).numpy()[np.arange(len(rows)), rows[:, 2]] + 1})
board, a, b, c, a_digit, b_digit = known.T
index = np.arange(len(known))
late = run_held(model, test_boards[board], [(a, donor_states(donors, a, b_digit))], after=(3,)).argmax(-1).numpy() + 1
q3 = {"B": float(np.mean(late[index, b] == a_digit)), "C": float(np.mean(late[index, c] == b_digit))}
proof = ask_b(model, with_second, says, donors)
q4 = b_switches(proof["clash"])
small_model, _ = train_sudoku_transformer(train_boards, train_answers, blocks=2)
small_says, _ = run_with_states(small_model, test_boards)
q5 = {name: float((small_says == test_answers)[board, cell].mean()) for name, (board, cell, _) in groups.items()}

print(f"Q1: {q1:.1%} of {len(two_informants['third']['rows'])} B's switch (one informant: {switched['third'][0]:.1f}%)")
print(f"Q2: {q2:.1%} of {len(rows)} B's switch")
print(f"Q3: B {q3['B']:.1%}, C {q3['C']:.1%} of {len(known)} chains")
print(f"Q4: {q4:.1%} of {len(proof['clash']['rows'])} B's switch (same digit: {b_switches(proof['same']):.1%})")
print("Q5: right with two blocks:", ", ".join(f"{name} {value:.1%}" for name, value in q5.items()))

fig, axs = plt.subplots(1, 5, figsize=(14, 3.5), layout="constrained", width_ratios=(1, 1, 1, 1, 1.3))
grey, blue = "#b8bec6", "#4268aa"
axs[0].bar(["one\ninformant", "two\ninformants"], [switched["third"][0], 100 * q1], color=[grey, blue])
axs[0].set(title="Q1 · A says a third digit", ylabel="Share (%)")
axs[1].bar(["A says a\nthird digit", "B can't\nlook at A"], [switched["third"][0], 100 * q2], color=[grey, blue])
axs[1].set(title="Q2 · B's that switch")
axs[2].bar(["B", "C"], [100 * q3["B"], 100 * q3["C"]], color=blue)
axs[2].set(title="Q3 · A changed after block 3")
axs[3].bar(["no printed\nproof", "printed\nproof"], [switched["clash"][0], 100 * q4], color=[grey, blue])
axs[3].set(title="Q4 · A says B's digit")
final = {name: 100 * (says == test_answers)[board, cell].mean() for name, (board, cell, _) in groups.items()}
place = np.arange(3)
axs[4].bar(place - 0.2, list(final.values()), 0.4, color=grey, label="4 blocks")
axs[4].bar(place + 0.2, [100 * value for value in q5.values()], 0.4, color=blue, label="2 blocks")
axs[4].axhline(50, color="#6e7681", linestyle="--", linewidth=1)
axs[4].set(title="Q5 · Right answers", xticks=place, xticklabels=["A", "B", "C"])
axs[4].legend(fontsize=8, loc="upper center", ncols=2)
for ax in axs:
    for group in ax.containers:
        ax.bar_label(group, fmt="%.0f", fontsize=9, padding=1)
    ax.set(ylim=(0, 124), yticks=range(0, 101, 20))
plt.show()


def letter(value, edges):
    return "abcde"[sum(value >= edge for edge in edges)]


reached = [name for name, value in q3.items() if value >= 0.2]
for question, actual in {
    "Q1": letter(q1, (0.08, 0.25, 0.50, 0.75)),
    "Q2": letter(q2, (0.05, 0.20, 0.40, 0.70)),
    "Q3": {0: "neither", 1: reached[0] if reached else "", 2: "both"}[len(reached)],
    "Q4": letter(q4, (0.10, 0.25, 0.40, 0.60)),
    "Q5": letter(q5["C (wave 3)"], (0.35, 0.60, 0.75, 0.90)),
}.items():
    score, _ = quiz.questions[question].grade(actual)
    assert score == quiz.questions[question].out_of, f"{question}: key changed to {actual}"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sudoku_heldout_quiz.png" width="1260" alt="The five quiz results next to the numbers from the lesson">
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
## Waves on a 9×9 board

The wave rule works for the usual 9×9 Sudoku as well, but there it doesn't always get to the end. Write it for both sizes and watch where it gets stuck.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def lattice_units(n):
    """The rows, columns and boxes of an n×n board, as Boolean masks over its cells."""
    row, col = np.divmod(np.arange(n * n), n)
    box = int(n ** 0.5)
    return [*(row == k for k in range(n)), *(col == k for k in range(n)),
            *((row // box == r) & (col // box == c) for r in range(box) for c in range(box))]

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `lattice_deduction`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 14 minutes on this exercise.
> ```

Take one board of shape `(n, n)` with n = 4 or 9. Fill naked singles, wave after wave, until none is left, and return the board. Raise a `ValueError` if the digits conflict or if a blank has no candidate left.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def lattice_deduction(board):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    grid = np.array(board, copy=True)
    n = len(grid)
    if grid.shape != (n, n) or n not in (4, 9):
        raise ValueError("A Sudoku board must be 4×4 or 9×9.")
    digits = set(range(1, n + 1))
    units = [np.flatnonzero(mask) for mask in lattice_units(n)]
    if not np.isin(grid, [0, *digits]).all():
        raise ValueError("Use zero for blanks and positive digits up to the board size.")

    def candidates():
        flat = grid.ravel()
        allowed = [digits.copy() if digit == 0 else {int(digit)} for digit in flat]
        for unit in units:
            shown = [int(flat[cell]) for cell in unit if flat[cell] != 0]
            if len(set(shown)) != len(shown):
                raise ValueError("The clues conflict.")
            for cell in unit:
                if flat[cell] == 0:
                    allowed[cell].difference_update(shown)
        if any(not options for options in allowed):
            raise ValueError("A blank has no candidate left.")
        return allowed

    while True:
        allowed = candidates()
        moves = [(cell, next(iter(options))) for cell, options in enumerate(allowed) if not grid.flat[cell] and len(options) == 1]
        if not moves:
            return grid
        for cell, digit in moves:
            grid.flat[cell] = digit
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_lattice_deduction(lattice_deduction)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Make the list of rows, columns and boxes once. When can you be sure that the loop ends?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

classic = np.array([
    [5,3,0,0,7,0,0,0,0], [6,0,0,1,9,5,0,0,0], [0,9,8,0,0,0,0,6,0],
    [8,0,0,0,6,0,0,0,3], [4,0,0,8,0,3,0,0,1], [7,0,0,0,2,0,0,0,6],
    [0,6,0,0,0,0,2,8,0], [0,0,0,4,1,9,0,0,5], [0,0,0,0,8,0,0,7,9],
])
sparse = np.array([
    [0,0,0,0,0,0,0,1,0], [4,0,0,0,0,0,0,0,0], [0,2,0,0,0,0,0,0,0],
    [0,0,0,0,5,0,4,0,7], [0,0,8,0,0,0,3,0,0], [0,0,1,0,9,0,0,0,0],
    [3,0,0,4,0,0,2,0,0], [0,5,0,1,0,0,0,0,0], [0,0,0,8,0,6,0,0,0],
])
for name, puzzle in (("4×4 opening board", opening.reshape(4, 4)), ("9×9 classic", classic), ("9×9 with 17 digits", sparse)):
    print(f"{name}: {(puzzle == 0).sum()} → {(lattice_deduction(puzzle) == 0).sum()} blanks")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 13px; overflow-x: auto;">4×4 opening board: 10 → 0 blanks
9×9 classic: 51 → 0 blanks
9×9 with 17 digits: 64 → 63 blanks</pre>

</details>

On the last puzzle the waves stop almost at once, although it has exactly one solution. There you need stronger rules, such as the "second reason" from Part 1, or trial and error.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Open questions

- **Does an undecided cell say "1 or 3"?** All our messages come from cells that are down to one digit. For such a cell, "my digit is 3" and "3 is my only candidate" are the same thing, so we can't tell which of the two its state carries.
  Take a blank with two candidates, copy its state from boards where the pair is a different one, and see whether its peers react.
- **Does C believe B too early?** In Part 3, C's cell is on the right track after block 1, turns to the wrong digit after block 2, and comes back. Look at B at the same time: after block 1 it's still wrong more often than right.
  Perhaps C listens to B before B has made up its mind. You can test this. Overwrite B's state after block 1 only, with a donor that says B's digit or one that says A's digit, and read C with `early_answers` after block 2.
- **Chains that end in a tie.** We only kept chains where B's other digit is C's answer. In the remaining chains the rule leaves C undecided when B switches. Change `find_chains` and look at what the network does.
- **More blocks than waves.** Train networks with one, three and six blocks. Which wave does each of them still get right? What does a deep network do with the spare blocks?
- **Hopping in a language model.** Pick a two-step question from [Hopping Too Late](https://arxiv.org/abs/2406.12775) and repeat Part 4: copy the state of the middle word from another prompt. Which controls would play the roles of "same", "third" and "stranger"?

## What this lesson doesn't show

- We changed a cell's whole state. So we know that A's state carries a message that B uses, but not in which direction of the state it's written, or which attention heads read it.
- The donor's state fits its own board. On our board, a cell that says 1 next to a printed 1 is a combination that never occurs in training. The controls "same" and "stranger" show that foreign states alone do little harm, but they don't make the situation natural.
- "Dominoes" isn't the whole story. B also uses other reasons, and when two reasons contradict each other we can't say how the network chooses.
- We only looked at boards that the network solves, and at pairs and chains picked by a strict rule. What it does on the boards where it fails is open.
- All test boards are new, but up to renaming the digits their finished grids belong to the same twelve patterns as the training grids. On 9×9 boards, where nobody can list all grids, a network might have to work differently.

## Further reading

- Palm, Paquet and Winther, [Recurrent Relational Networks](https://arxiv.org/abs/1711.08028) (2018): a network for 9×9 Sudoku in which cells send each other messages, round after round. There the waves are built in; here they appeared.
- Shah et al., [Causal Language Modeling Can Elicit Search and Reasoning Capabilities on Logic Puzzles](https://arxiv.org/abs/2409.10502) (2024): a language model trained on 9×9 Sudoku, with a probe that finds the candidates of each cell.
- [1.5.3 OthelloGPT](../../../chapter1_transformer_interp/exercises/part53_othellogpt/1.5.3_OthelloGPT_exercises.ipynb) and [14.5 Maze Transformers](../../exercises/part5_maze_transformers/14.5_Maze_Transformers_and_World_Models_exercises.ipynb), for two more networks that build a board inside.
'''
