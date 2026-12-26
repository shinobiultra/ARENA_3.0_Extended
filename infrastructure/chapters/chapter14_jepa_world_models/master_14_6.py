# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {
        "title": "A board as constraints",
        "icon": "1-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Two models",
        "icon": "2-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Peers and candidates",
        "icon": "3-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Edit a candidate",
        "icon": "4-circle-fill",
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
Here's an eight-clue puzzle from a 4×4 Sudoku. Dots are the cells to fill.

```text
3 1 2 .
2 4 . .
. . . 2
. . 1 3
```

The transformer you train here sees sixteen digits or blanks and learns the rest from completed boards.
Its attention can connect any two cells.
Across 768 puzzles from 48 solution grids it never trains on, it solves **765**.
One head that we pick on a separate validation split puts **73.7%** of its attention on Sudoku peers, versus **41.4%** when we scramble which positions count as peers.
You'll get to change what an internal state says about a digit and see what the model does.

In this section you will:

- build an exact checker for the digits a cell can take and enumerate all 288 completed 4×4 grids;
- train a four-layer transformer to fill a whole board and compare it with a solver whose attention receives the peer graph;
- find peer-seeking heads and read candidate sets out of hidden states, with scrambled-position and shuffled-label controls;
- build a two-panel figure of learned peer attention and the model's response to a candidate edit, a random edit and a distant edit.

**Prerequisites:** [[1.5.3] OthelloGPT](../../../chapter1_transformer_interp/exercises/part53_othellogpt/1.5.3_OthelloGPT_exercises.ipynb).

For another example of a learned board model, see [14.5 Maze Transformers](../../exercises/part5_maze_transformers/14.5_Maze_Transformers_and_World_Models_exercises.ipynb).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ A board as constraints

Take a blank cell and trace three lines of evidence through the clues. Then turn that reasoning into an exact search and a source of held-out puzzles.

> ##### Learning Objectives
>
> - Construct the peer graph and compute legal candidate sets.
> - Solve small boards with backtracking and distinguish local legality from global solvability.
> - Split by completed grid before sampling clue masks.

### 2️⃣ Two models

Compare a bidirectional board transformer with an attention model that pools over a known peer graph. Both are trained on the same board family with different supervision and decoding.

> ##### Learning Objectives
>
> - Train a four-block transformer with loss on blank cells.
> - Fit and roll out a graph-constrained candidate head.
> - Compare exact puzzle solves with rule-breaking controls.

### 3️⃣ Peers and candidates

Inspect where heads attend and ask what a linear reader can recover about local candidate sets.

> ##### Learning Objectives
>
> - Measure attention on a cell's peers against a shuffled grid order.
> - Fit one four-output probe per residual layer and score it against shuffled labels.
> - Choose a candidate edit layer using validation boards.

### 4️⃣ Edit a candidate

Cut the score for one candidate in the residual stream and let the rest of the transformer finish computing. Watch whether it switches to the digit the candidate rule predicts.

> ##### Learning Objectives
>
> - Build and verify a minimum-norm edit along the probe direction.
> - Measure predicted move changes and local legality against matched controls.
> - Type in a puzzle and choose your own edit.

### 🎯 Held-out Quiz

Predict five changes to the experiments, from lighter clues to simultaneous edits.

> ##### Learning Objectives
>
> - Use the core plots to predict behavior on new variants.
> - Compare your reasoning with the rerun answers.

### ☆ Bonus

Solve with shrinking candidate sets on 4×4 and 9×9 puzzles, and think about how you might train a model for bigger boards.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Run locally with PyTorch and Matplotlib. The notebook uses at most two CPU threads and needs no downloads. The saved run used one thread and took about 90 seconds including the quiz. Using a different CPU thread count or backend can change individual counts. Zeros represent blanks.
Small numerical differences in training can change individual solves. With one CPU thread the same seed solved 765 of 768 puzzles, and all five quiz answers stayed in the same bins or ordering.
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

MAIN = __name__ == "__main__"
device = t.device("cpu")
if MAIN:
    t.set_num_threads(min(2, t.get_num_threads()))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ A board as constraints
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Picture a blank in the upper-left corner. A 3 to its right rules out 3. So does a 3 below it, or a 3 at the opposite corner of its little 2×2 square. A clue that shares both a row and a box only needs to count once. Number each cell from 0 to 15 in reading order. Its **peers** are the seven other cells that can veto a candidate digit.

Here is the distinction that matters for this lesson. In a row missing 2 and 4, both might be locally allowed at a cell. The full board might admit just one completion, with a 2 in that cell. From the clues alone, a local **candidate** bit asks if a digit is currently absent among the cell's peers. A **solution** answers a different question about choices all over the board.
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
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 6 minutes on this exercise.
> ```

Return the Boolean array of shape `(16, 16)` whose entry `[query, key]` is true exactly when the two cells are peers.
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

Take the union of the three relations along their relation axis.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `clue_tokens`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 6 minutes on this exercise.
> ```

Turn a single grid or batch of grids into four clue features per cell. A 3 becomes `[0, 0, 1, 0]` and a blank becomes four zeros.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def clue_tokens(boards):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    boards = t.as_tensor(boards, dtype=t.long)
    flat = boards.reshape(*boards.shape[:-2], 16) if boards.shape[-2:] == (4, 4) else boards
    return F.one_hot(flat, num_classes=5)[..., 1:].float()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_clue_tokens(clue_tokens)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Include the blank class in one-hot encoding, then discard that channel.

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
> You should spend up to 6 minutes on this exercise.
> ```

For each blank emit four Boolean bits, one per digit. Filled cells emit four false bits. A single board returns `(16, 4)`; a batch returns `(batch, 16, 4)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def legal_candidates(boards):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    flat = np.asarray(boards).reshape(-1, 16)
    present = flat[..., None] == np.arange(1, 5)
    forbidden = np.einsum("ij,bjd->bid", sudoku_peers(), present)
    candidates = ~forbidden & (flat == 0)[..., None]
    return candidates[0] if np.asarray(boards).ndim == 1 or np.shape(boards) == (4, 4) else candidates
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

The clue-digit test has axes board × source cell × digit. Combine it with a destination × source peer mask. NumPy's Boolean einsum combines matches with OR.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `valid_partial`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 6 minutes on this exercise.
> ```

Check rows, columns and 2×2 boxes for repeats. A filled duplicate is invalid even when it shares neither a row nor a column with its duplicate.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def valid_partial(board):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    board = np.asarray(board)
    if board.shape != (4, 4) or np.any((board < 0) | (board > 4) | (board != np.floor(board))):
        return False
    units = [*board, *board.T, *(board[r:r+2, c:c+2].ravel() for r in (0, 2) for c in (0, 2))]
    return all(len(unit[unit != 0]) == len(set(unit[unit != 0])) for unit in units)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_valid_partial(valid_partial)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Build the three sorts of units, then ignore zeros when checking uniqueness.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def apply_move(board, move):
    cell, digit = move
    out = np.array(board, copy=True, order="C")
    if cell not in range(16) or out.flat[cell] or digit not in range(1, 5):
        raise ValueError("A move fills a blank with one digit from 1 to 4.")
    out.flat[cell] = digit
    return out

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `solve_exact`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 8 minutes on this exercise.
> ```

Return one full legal completion or `None`. Try each locally legal digit at a blank, branch recursively, and backtrack if the branch fails.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def solve_exact(board):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not valid_partial(board):
        return None
    blanks = np.flatnonzero(np.asarray(board).ravel() == 0)
    if not len(blanks):
        return np.array(board, copy=True)
    candidates = legal_candidates(board)
    cell = int(blanks[candidates[blanks].sum(axis=-1).argmin()])
    for digit in np.flatnonzero(candidates[cell]) + 1:
        result = solve_exact(apply_move(board, (cell, digit)))
        if result is not None:
            return result
    return None
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_solve_exact(solve_exact)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A blank with zero candidates ends a branch immediately. Choosing the most constrained blank tends to reach such failures early.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Building the data takes the same idea in the other direction. Enumerate rows made of the digits 1–4, then extend prefixes that respect columns and the boxes completed so far. Once we have every completed board, a puzzle is a subset of a board's clues. We keep it only if exactly one grid in the full enumeration matches those clues.

This unique-solution check keeps the training objective well-defined.
It also makes the split meaningful.
The exact same puzzle cannot label one solution in one split and another in a different split.
Relabel the digits by order of first appearance and all three splits reduce to the same twelve patterns.
Every test grid has a relabeled cousin in training.
We're testing transfer to unseen *exact grids* in this small world.
Eight clues here means eight clues conditional on a unique completion.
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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
To count matches efficiently, pack each digit into three bits of an integer. A mask selects the bit groups at the clue positions, so integer AND removes the other digits from every solution at once. The result is the same comparison you could make with `(full_grid[shown] == puzzle[shown]).all()`. How many matches should a legal but under-specified puzzle have?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def sample_puzzles(source, all_grids, *, clues=8, per_grid=16, seed=147):
    if not 6 <= clues <= 16 or per_grid < 1:
        raise ValueError("Use 6–16 clues and a positive number of puzzles per source grid.")
    rng = np.random.default_rng(seed)
    bits = 1 << (3 * np.arange(16, dtype=np.int64))
    complete_codes = all_grids @ bits
    puzzles, answers = [], []
    for answer in source:
        accepted = {}
        for _ in range(30):
            # Random ranks give a uniformly sampled subset of exactly 'clues' cells per row.
            shown = np.argpartition(rng.random((max(64, per_grid * 2), 16)), clues - 1, axis=-1)[:, :clues]
            clue_bits = (7 * bits)[shown].sum(axis=-1)
            clue_codes = (bits * answer)[shown].sum(axis=-1)
            unique = ((complete_codes[None, :] & clue_bits[:, None]) == clue_codes[:, None]).sum(axis=1) == 1
            accepted.update((int(code), cells) for code, cells in zip(clue_codes[unique], shown[unique]))
            if len(accepted) >= per_grid:
                break
        if len(accepted) < per_grid:
            raise ValueError("Too many distinct unique-solution puzzles requested per grid.")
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
train_grids, dev_grids, test_grids = split_grids(all_grids, seed=146)
train_boards, train_answers = sample_puzzles(train_grids, all_grids, per_grid=128, seed=147)
dev_boards, dev_answers = sample_puzzles(dev_grids, all_grids, per_grid=16, seed=148)
test_boards, test_answers = sample_puzzles(test_grids, all_grids, per_grid=16, seed=149)
puzzle = test_boards[0].reshape(4, 4)
print("Train / validation / test grids:", *(len(split) for split in (train_grids, dev_grids, test_grids)))
print("Train / validation / test puzzles:", *(len(split) for split in (train_boards, dev_boards, test_boards)))
print("Puzzle:\n", puzzle)
print("Local candidate counts:\n", legal_candidates(puzzle).sum(-1).reshape(4, 4))
print("Exact completion:\n", solve_exact(puzzle))
ambiguous = puzzle.ravel().copy()
ambiguous[ambiguous != 0] = 0
print("Completions with clues removed:", (all_grids[:, ambiguous != 0] == ambiguous[ambiguous != 0]).all(-1).sum())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 13px; overflow-x: auto;">Train / validation / test grids: 192 48 48
Train / validation / test puzzles: 24576 768 768
Puzzle:
 [[3 1 2 0]
 [2 4 0 0]
 [0 0 0 2]
 [0 0 1 3]]
Local candidate counts:
 [[0 0 0 1]
 [0 0 1 1]
 [2 1 1 0]
 [1 1 0 0]]
Exact completion:
 [[3 1 2 4]
 [2 4 3 1]
 [1 3 4 2]
 [4 2 1 3]]
Completions with clues removed: 288</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The clues select one row from the 288-grid catalog. The candidate counts describe a different object: which cells already have a single possible digit and which cells still admit choices. The empty-board control keeps all 288 completions, so every example in our data has considerably more information than the control.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- Peer constraints define local candidates. Backtracking decides what can happen in the whole puzzle.
- Splitting before masking prevents the model from training on another masking of a test solution. Validation grids will help us choose a head and edit layer.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Two models
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The model that knows the rules sends each cell the digits written in its seven peers. Make attention uniform on that neighborhood and multiply the average by seven. The output is a four-number count vector. A count of 0 for 3 leaves 3 available. One or more occurrences rule it out.

We train four linear outputs on those counts, one score per candidate. A positive score means the head predicts the digit is available. The fitting objective is binary cross entropy on blank cells. We deliberately give this model candidate labels and the graph: it is a designed solver, a useful yardstick for the plain transformer.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `peer_attention`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 6 minutes on this exercise.
> ```

Return the clue digit counts and the attention matrix. Each query assigns equal weight to all its peers and zero weight to every other cell.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def peer_attention(tokens, peers):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mask = t.as_tensor(peers, dtype=t.bool, device=tokens.device)
    weights = t.zeros_like(mask, dtype=tokens.dtype).masked_fill(~mask, -t.inf).softmax(-1)
    return (weights @ tokens) * mask.sum(-1, keepdim=True), weights
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_peer_attention(peer_attention)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Mask the zero logits to minus infinity outside the peer graph. Multiply the weighted average by the number of sources.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def candidate_bce(logits, targets, blanks):
    loss = F.binary_cross_entropy_with_logits(logits, targets.to(logits.dtype), reduction="none")
    return (loss * blanks[..., None]).sum() / (blanks.sum().clamp(min=1) * logits.shape[-1])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `train_candidate_head`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 8 minutes on this exercise.
> ```

Fit a linear head from four clue counts to four candidate scores using the provided blank-cell loss. Return the trained head and the training curve.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_candidate_head(counts, targets, blanks, steps=120):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    head = nn.Linear(4, 4, device=counts.device)
    with t.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    optimizer = t.optim.Adam(head.parameters(), lr=0.08)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = candidate_bce(head(counts), targets, blanks)
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    return head, t.stack(losses).cpu().numpy()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_train_candidate_head(train_candidate_head)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Start from a zero-logit head, then minimise the loss with Adam. Keep detached losses so the training history retains only numbers.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
You can play a **naked single** whenever a blank has only one candidate. Write that digit, update candidates and keep going. A confident model can get stuck if it sees no single, and a bad candidate head can write conflicts. Stop when no blank receives a single. Let the independent Sudoku checker judge the final result.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Worked example · choose a naked single

Given four candidate bits per cell, find a blank with exactly one true bit. With two such
blanks, use reading order so reruns make the same move. The code below returns the flat cell
and its one-based digit, or `None` if no blank has a single available digit.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def naked_single_move(candidates, board):
    singles = np.flatnonzero((np.asarray(board).ravel() == 0) & (candidates.sum(axis=-1) == 1))
    if not len(singles):
        return None
    cell = int(singles[0])
    return cell, int(candidates[cell].argmax() + 1)


# HIDE
if MAIN:
    tests.test_naked_single_move(naked_single_move)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Walk through the two checks</summary>

Check both the candidate count and whether the board cell is actually blank.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `solve_by_head`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 9 minutes on this exercise.
> ```

Roll out the head on a batch of boards. Fill the first predicted naked single per board each round. Leave every other position untouched and score completion afterward.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def solve_by_head(boards, head, *, peer_mask=None):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    board = t.as_tensor(boards, device=head.weight.device).reshape(-1, 16).clone()
    peers = sudoku_peers() if peer_mask is None else peer_mask
    for _ in range(16):
        counts, _ = peer_attention(clue_tokens(board), peers)
        candidates = head(counts) > 0
        singles = (board == 0) & (candidates.sum(-1) == 1)
        if not singles.any():
            break
        cell = singles.long().argmax(axis=-1)
        active = t.where(singles.any(axis=-1))[0]
        board[active, cell[active]] = candidates[active, cell[active]].long().argmax(-1) + 1
    return board.cpu().numpy()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_solve_by_head(solve_by_head)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Look for one positive bit on a blank. The first true entry is the argmax of a Boolean row cast to integers. Handle rows with no move separately.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The plain transformer has a learned embedding for each digit or blank and an independent learned vector for each of the sixteen positions. At every layer, all positions can exchange messages. The embeddings can learn that position 0 is special to position 5. We never supply their row or box relationship for this model.

Within each block, head attention compares each query to every key.
An MLP then updates each cell separately.
Residual connections let each position carry information across layers.
The first state contains only embeddings.
Later states have seen the whole puzzle.
For attention and patching, see [1.2 Intro to Mechanistic Interpretability](../../../chapter1_transformer_interp/exercises/part2_intro_to_mech_interp/1.2_Intro_to_Mech_Interp_exercises.ipynb).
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

    def forward(self, state, *, cache=False):
        batch, cells, width = state.shape
        q, k, v = self.qkv(self.norm1(state)).reshape(batch, cells, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        if cache:
            weights = ((q @ k.transpose(-2, -1)) / q.size(-1) ** 0.5).softmax(-1)
            attended = weights @ v
        else:
            weights = None
            attended = F.scaled_dot_product_attention(q, k, v)
        state = state + self.out(attended.transpose(1, 2).reshape(batch, cells, width))
        return state + self.mlp(self.norm2(state)), weights

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `SudokuTransformer.forward`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 12 minutes on this exercise.
> ```

Implement the board forward pass. Add learned digit and position vectors, run the four blocks and map each final state to four digit logits. Cache the embedding state, every block's output and each head's weights when requested.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class SudokuTransformer(nn.Module):
    def __init__(self, width=48, heads=4):
        super().__init__()
        self.digit = nn.Embedding(5, width)
        self.position = nn.Embedding(16, width)
        self.blocks = nn.ModuleList(SudokuBlock(width, heads) for _ in range(4))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4))

    def forward(self, board, *, cache=False):
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        state = self.digit(board) + self.position.weight
        states, attention = [state], []
        for block in self.blocks:
            state, weights = block(state, cache=cache)
            if cache:
                states.append(state)
                attention.append(weights)
        logits = self.readout(state)
        return (logits, states, attention) if cache else logits
        # END SOLUTION

    def resume(self, state, layer):
        for block in self.blocks[layer:]:
            state, _ = block(state)
        return self.readout(state)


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

The input has shape batch × 16. The position matrix broadcasts across the batch. Keep the cached states in execution order so `resume(states[layer], layer)` reruns exactly the missing blocks.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Give the transformer the answer digit at each of the blanks as its training target. It already sees the clue digits, so fitting predictions at clue sites would reward copying part of the input. We minimise blank-cell cross entropy and evaluate completed grids formed by all blank-cell argmax choices at once. There is no search at this decode step.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `blank_cross_entropy`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 6 minutes on this exercise.
> ```

Average digit cross entropy over blank positions. Targets are digits 1 through 4 and the four logit columns index from zero.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def blank_cross_entropy(logits, boards, answers):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    cell_loss = F.cross_entropy(logits.transpose(1, 2), answers - 1, reduction="none")
    blanks = boards == 0
    return (cell_loss * blanks).sum() / blanks.sum().clamp(min=1)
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

PyTorch expects classes in dimension 1. Subtract one from the answer digits and mask the unreduced loss.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_sudoku_transformer(puzzles, answers, *, steps=800, seed=146, batch_size=128, device="cpu", progress=True):
    rng = t.Generator().manual_seed(seed)
    # Seed initialization without replacing the caller's PyTorch RNG stream.
    with t.random.fork_rng(devices=[]):
        t.random.default_generator.manual_seed(seed)
        model = SudokuTransformer().to(device)
    puzzle, target = (t.as_tensor(x, device=device) for x in (puzzles, answers))
    optimizer = t.optim.AdamW(model.parameters(), lr=0.002)
    schedule = t.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0005)
    losses = []
    for _ in tqdm(range(steps), desc="Training Sudoku", disable=not progress):
        batch = t.randint(len(puzzle), (batch_size,), generator=rng).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = blank_cross_entropy(model(puzzle[batch]), puzzle[batch], target[batch])
        loss.backward()
        optimizer.step()
        schedule.step()
        losses.append(loss.detach())
    return model.eval(), t.stack(losses).cpu().numpy()


@t.no_grad()
def complete_plain(model, boards):
    batch = t.as_tensor(boards, dtype=t.long, device=model.position.weight.device)
    outputs = [t.where(board == 0, model(board).argmax(-1) + 1, board).cpu() for board in batch.split(256)]
    return t.cat(outputs).numpy()


def score_boards(predicted, boards, answers):
    exact = (predicted == answers).all(axis=-1)
    legal = np.asarray([valid_partial(row.reshape(4, 4)) and (row != 0).all() for row in predicted])
    clue_ok = ((boards == 0) | (predicted == boards)).all(axis=-1)
    return {"solve": float(exact.mean()), "legal": float((legal & clue_ok).mean()),
            "digit": float((predicted[boards == 0] == answers[boards == 0]).mean())}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** Will the plain transformer reach the designed model's solve rate on the 768 test puzzles? What gap would you expect at the board level if only one digit out of a few thousand is wrong?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

peer_mask = sudoku_peers()
probe_train = train_boards[np.random.default_rng(153).choice(len(train_boards), 512, replace=False)]
probe_labels = t.from_numpy(legal_candidates(probe_train))
probe_blanks = t.from_numpy(probe_train == 0)
counts, designed_attention = peer_attention(clue_tokens(probe_train), peer_mask)
head, head_loss = train_candidate_head(counts, probe_labels, probe_blanks)
model, loss = train_sudoku_transformer(train_boards, train_answers, device=device)
wrong_order = np.arange(15, -1, -1)
wrong_graph = peer_mask[wrong_order]
outputs = {
    "Plain transformer": complete_plain(model, test_boards),
    "Peer attention": solve_by_head(test_boards, head),
    "Wrong peer graph": solve_by_head(test_boards, head, peer_mask=wrong_graph),
}
for name, predicted in outputs.items():
    metrics = score_boards(predicted, test_boards, test_answers)
    exact = int((predicted == test_answers).all(-1).sum())
    print(f"{name:19s}  exact {exact:3d}/{len(test_boards)}  blank digit {metrics['digit']:.2%}")
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), layout="constrained")
axes[0].plot(np.arange(1, len(loss) + 1), loss, color="#4268aa", alpha=0.7)
axes[0].axhline(np.log(4), color="#6e7681", linestyle="--", label="Uniform digits")
axes[0].set(xlabel="Update", ylabel="Blank digit cross entropy", title="Learn from completed grids")
axes[0].legend()
colors = ["#4268aa", "#2c8a78", "#8c929c"]
axes[1].bar(list(outputs), [np.mean((o == test_answers).all(-1)) for o in outputs.values()], color=colors)
axes[1].set(ylabel="Share of test puzzles exactly solved", ylim=(0, 1.08), title="Unseen solution grids")
axes[1].tick_params(axis="x", labelsize=8, rotation=12)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sudoku_heldout.png" width="900" alt="Learning curve and held-out exact solve rates against peer attention and a wrong graph">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 13px; overflow-x: auto;">Plain transformer    exact 765/768  blank digit 99.93%
Peer attention       exact 768/768  blank digit 100.00%
Wrong peer graph     exact  96/768  blank digit 31.04%</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The designed model gets all 768.
The plain model misses three whole boards despite getting 99.93% of blank digits right.
The wrong-graph rollout solves 96 boards.
We reverse the query order only, so a cell reads the peers of a distant cell while each query still receives seven source positions.
This is different from reversing both axes, which would preserve Sudoku geometry.
The peer baseline uses candidate labels and a sequential policy, so this is a comparison of two complete solvers and their controls.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- Training on blank digits teaches the plain transformer to complete nearly all of the eight-clue test boards.
- Giving the peer head the correct geometry and a naked-single policy yields a direct, strong baseline. Moving its masks to the wrong query cells harms that solver.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Peers and candidates
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A head can assign a lot of attention to position 1 when the query is at position 0. Maybe it has learned to look for clues in the same row. To inspect that idea across the whole board, add up the head's weight on a query's seven peers, then average the resulting mass over queries and puzzles. This keeps within-query probabilities on their original scale.

Some heads give much of their weight to themselves.
Uniform attention over all sixteen cells would put `7/16` on peers, but that is a poor baseline for a self-focused head.
Permute the Sudoku relation on both axes with the **same** permutation, then rescore the original attention matrix.
It still excludes the diagonal and each query still has seven labelled peers.
This tests where each head places its non-self mass.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def cache_puzzles(model, boards):
    batch = t.as_tensor(boards, device=model.position.weight.device)
    logits_parts, state_parts, attention_parts = [], [], []
    for puzzle in batch.split(128):
        logits, states, attention = model(puzzle, cache=True)
        logits_parts.append(logits.cpu())
        state_parts.append(t.stack(states).cpu())
        attention_parts.append(t.stack(attention).sum(dim=1).cpu())
    return t.cat(logits_parts), t.cat(state_parts, dim=1), t.stack(attention_parts).sum(0) / len(batch)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `peer_attention_mass`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 6 minutes on this exercise.
> ```

Reduce a set of attention matrices with shape `(..., 16, 16)` to one number for each leading index, preserving layer and head axes. Mask away non-peers, sum over keys, then average over queries.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def peer_attention_mass(weights, peer_mask):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mask = t.as_tensor(peer_mask, dtype=weights.dtype, device=weights.device)
    return (weights * mask).sum(dim=-1).mean(dim=-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_peer_attention_mass(peer_attention_mass)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The probability mass on peers is a sum. Averaging over both axes shrinks it by sixteen.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def random_order_mass(weights, peer_mask, *, draws=32, seed=150):
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(draws):
        order = rng.permutation(16)
        scores.append(peer_attention_mass(weights, peer_mask[np.ix_(order, order)]))
    return t.stack(scores).mean(0)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Attention tells us where information can flow.
To see which information is present at a cell, train a **linear probe**.
Imagine four readers, each with a weight vector and a bias.
They take the same residual vector and answer four yes/no questions such as “Does this blank locally allow a 3?” There is one affine reader per layer and digit.
Fit all five layers on 512 training boards while the transformer stays frozen.

Go deeper in [0.7 Foundations Toolkit, Part 4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb). The key trap here is that well-behaved probe outputs tell us what somebody can *read* from an activation. We'll change the activation to test what the model itself does with it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `candidate_probe`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 12 minutes on this exercise.
> ```

Fit independent affine four-bit probes on blank activations at each layer. Return weight
`(layer, width, digit)` and bias `(layer, digit)`. Use zero weights and biases, mean binary
cross entropy over all layers and blank digit bits, and Adam with its default betas and epsilon.
Use learning rate 0.025 and 180 updates for the lesson and quiz. The function takes both as arguments so
you can later measure sensitivity. For the shuffled-label control, permute the same target rows for every layer.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def candidate_probe(acts, targets, blanks, *, shuffle=False, seed=151, lr=0.025, steps=180):
    # Fit one independent affine four-bit probe per layer. Batch the fits in a single einsum.
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    x = acts[:, blanks]
    y = targets[blanks].float()
    if shuffle:
        order = t.randperm(len(y), generator=t.Generator().manual_seed(seed))
        y = y[order]
    weight = t.zeros(acts.size(0), acts.size(-1), 4, requires_grad=True)
    bias = t.zeros(acts.size(0), 4, requires_grad=True)
    optimizer = t.optim.Adam([weight, bias], lr=lr)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = t.einsum("lnd,ldk->lnk", x, weight) + bias[:, None]
        F.binary_cross_entropy_with_logits(logits, y.expand_as(logits)).backward()
        optimizer.step()
    return weight.detach(), bias.detach()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_candidate_probe(candidate_probe)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

After selecting blank positions, combine `(layer, example, width)` and `(layer, width, digit)` by summing along width. Four candidates can be simultaneously true, so use four binary losses.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def probe_logits(acts, probe):
    weight, bias = probe
    return t.einsum("lbnd,ldk->lbnk", acts, weight) + bias[:, None, None]


def probe_scores(acts, probe, boards):
    target = t.from_numpy(legal_candidates(boards))
    blanks = t.from_numpy(boards == 0)
    prediction = (probe_logits(acts, probe) > 0)[:, blanks]
    truth = target[blanks]
    sensitivity = prediction[:, truth].float().mean(-1)
    specificity = (~prediction[:, ~truth]).float().mean(-1)
    return (sensitivity + specificity) / 2, (prediction == truth).all(-1).float().mean(-1)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** Where will you first be able to read a complete candidate set reliably?
Would you expect the final state to beat every middle state even when the network is trained to output
one answer digit?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

fit_cache = cache_puzzles(model, probe_train)
dev_cache = cache_puzzles(model, dev_boards)
test_cache = cache_puzzles(model, test_boards)
dev_mass = peer_attention_mass(dev_cache[2], peer_mask)
dev_random = random_order_mass(dev_cache[2], peer_mask)
best_head = np.unravel_index(int((dev_mass - dev_random).argmax()), dev_mass.shape)
test_mass = peer_attention_mass(test_cache[2], peer_mask)
test_random = random_order_mass(test_cache[2], peer_mask)
probe_settings = {"lr": 0.025, "steps": 180}
probe = candidate_probe(fit_cache[1], probe_labels, probe_blanks, **probe_settings)
shuffled_probe = candidate_probe(fit_cache[1], probe_labels, probe_blanks, shuffle=True, **probe_settings)
dev_balanced, _ = probe_scores(dev_cache[1], probe, dev_boards)
edit_layer = 1 + int(dev_balanced[1:4].argmax())
balanced, exact = probe_scores(test_cache[1], probe, test_boards)
shuffled_balanced, shuffled_exact = probe_scores(test_cache[1], shuffled_probe, test_boards)
print(f"Head chosen on validation: block {best_head[0] + 1}, head {best_head[1] + 1}")
print(f"Test attention on peers: {float(test_mass[best_head]):.2%}, shuffled positions: {float(test_random[best_head]):.2%}")
print("Edit state chosen on validation: after block", edit_layer)
print(f"Probe exact candidate sets at that state: {float(exact[edit_layer]):.2%}, shuffled labels: {float(shuffled_exact[edit_layer]):.2%}")
fig, ax = plt.subplots(figsize=(7.1, 3.6), layout="constrained")
ax.plot(range(5), balanced, "o-", color="#4268aa", label="Probe, balanced bit accuracy")
ax.plot(range(5), shuffled_balanced, "o--", color="#6e7681", label="Shuffled labels, balanced")
ax.plot(range(5), exact, "s-", color="#2c8a78", label="Probe, exact candidate set")
ax.plot(range(5), shuffled_exact, "s--", color="#a47c51", label="Shuffled labels, exact set")
ax.set(xticks=range(5), xlabel="Residual state (0 = embedding)", ylabel="Accuracy on test blanks",
       ylim=(-.025, 1.025), title="Candidate information arrives after attention")
ax.legend(loc="center right", fontsize=8)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sudoku_candidate_probe.png" width="900" alt="Candidate probe accuracy and exact set match by layer against shuffled labels">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 13px; overflow-x: auto;">Head chosen on validation: block 2, head 4
Test attention on peers: 73.69%, shuffled positions: 41.38%
Edit state chosen on validation: after block 2
Probe exact candidate sets at that state: 90.33%, shuffled labels: 0.41%</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

A candidate label is often false, especially when clues are numerous.
Balanced accuracy gives equal weight to available and forbidden bits.
A reader that always predicts forbidden scores 50% on this measure.
Exact set agreement requires getting all four bits right for a blank.
The embedding reader sees a position and the blank token, so it has little puzzle-specific evidence.
At the edit layer we can recover about 90% of entire candidate sets and the shuffled control recovers less than 1%.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- The head chosen for large peer preference on validation also shows it on unseen grids.
- Candidate sets become linearly readable. Keep the layer choice fixed from validation when editing the test boards.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Edit a candidate
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Find a blank with exactly two locally legal candidates. Suppose the clean model writes 3 and the only other candidate is 1. If the remaining computation relies on the candidate representation you're changing, removing 3 could leave 1 as a new naked single. We score that predicted digit switch and also record whether the written digit breaks a printed clue's constraints.

Here is the intervention.
For the probe score $w^\top h + b$, moving in the direction $-w$ decreases its candidate score.
A step $\Delta h = -s w / \lVert w \rVert^2$ decreases that score by $s$.
This is the shortest Euclidean step for that change because the component perpendicular to $w$ leaves its dot product unchanged.
At each site, make the first edit strong enough to drive the selected score to −2 or lower,
with a minimum reduction of 4. Then keep the direction and increase its length by 2, 4, 8
and 16. Use the same random directions at every strength and compare edits of the same length.
Keep all target sites fixed across runs. We leave the puzzle input fixed and run the transformer
forward from the edited state.
Selecting a state after block 1, 2 or 3 leaves later blocks room to process the edit.

Compare with a random direction of the same length at the target, and with the same vector added to a distant cell.
Later attention can still carry information from that cell.
For the spatial control, move two rows and two columns away.
There is a trap when you edit *two* sites.
Cells 2 and 8 map to each other!
In that case we need two different destinations, each outside both targets and their peers.
We'll give you a helper that handles both settings.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def control_cells(batch, cell):
    destinations = 4 * ((cell // 4 + 2) % 4) + (cell % 4 + 2) % 4
    peer_or_self = sudoku_peers() | np.eye(16, dtype=bool)
    for board in batch.unique():
        selected = batch == board
        targets = cell[selected].tolist()
        if len(targets) == 1:
            continue
        if len(targets) != 2 or targets[0] == targets[1]:
            raise ValueError("Use one or two distinct target cells per board.")
        # Every pair on a 4×4 board has at least two common non-peers.
        free = np.flatnonzero(~peer_or_self[targets].any(axis=0))
        destinations[selected] = cell.new_tensor(free[:2])
    return destinations

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `patch_candidate_state`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 12 minutes on this exercise.
> ```

Clone the batch-by-cell-by-width residual tensor. Remove the specified probe score at each indexed site or apply a matched control. `digit` uses 1–4, while `cell` and `batch` are zero-based. Support an independent strength for each site. Use `control_cells(batch, cell)` for the spatial control.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def patch_candidate_state(state, weight, *, batch, cell, digit, strength=4.0, control="candidate", seed=152):
    # Single or multiple sites, with digits indexed from 1. Sites are unique per puzzle.
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    direction = weight[:, digit - 1].T
    direction = direction / direction.norm(dim=-1, keepdim=True).square().clamp(min=1e-12)
    delta = -t.as_tensor(strength, device=state.device)[..., None] * direction
    if control == "random":
        rng = t.Generator().manual_seed(seed)
        noise = t.randn(delta.shape, generator=rng).to(delta)
        delta = F.normalize(noise, dim=-1) * delta.norm(dim=-1, keepdim=True)
    if control == "nonpeer":
        cell = control_cells(batch, cell)
    patched = state.clone()
    patched[batch, cell] += delta
    return patched
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_patch_candidate_state(patch_candidate_state)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The weights for selected digits form one vector per edit. Divide by the squared norm to get a chosen logit change. Scale random vectors to the same Euclidean length.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `candidate_agreement`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 6 minutes on this exercise.
> ```

Return two Boolean vectors, one for a change from the clean move to the predicted remaining digit, and one for the local legality of the edited digit.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def candidate_agreement(clean, edited, goal, local_candidates):
    """The predicted change and local legality at each scored cell."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    changed_as_predicted = (edited == goal) & (edited != clean)
    legal = local_candidates[t.arange(len(edited)), edited - 1]
    return changed_as_predicted, legal
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_candidate_agreement(candidate_agreement)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Index each candidate row at its own edited digit. A legal unchanged move is not a successful intervention.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `edit_cases`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Choose eligible sites **before** running the edits. A site must be blank, have two candidates according
to the exact clue oracle, and receive a clean model choice among those two. Take the first one or two
eligible cells per puzzle in row-major order. Skip puzzles with fewer than the requested number.
Return one batch index, cell index, clean digit and alternative digit per selected site, plus the
four oracle candidate bits. An empty selection returns correctly shaped empty tensors.

Use `naked_single_move` from Part 2 as a model for the selection rule. For one worked example,
a row with candidates {1, 3} and clean choice 3 has alternative 1. After removing 3 from that
local candidate list, 1 is the new naked single at this site.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def edit_cases(boards, clean_logits, *, count=1):
    """Return one or two matched two-candidate targets per puzzle."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if count not in (1, 2):
        raise ValueError("Choose one or two target cells per puzzle.")
    local = t.from_numpy(legal_candidates(boards))
    clean = clean_logits.argmax(-1) + 1
    chosen_is_legal = local.gather(-1, (clean - 1).unsqueeze(-1)).squeeze(-1)
    eligible = (local.sum(-1) == 2) & chosen_is_legal
    enough = eligible.sum(-1, keepdim=True) >= count
    first = eligible & (eligible.cumsum(-1) <= count) & enough
    batch, cell = t.where(first)
    old = clean[batch, cell]
    candidates = local[batch, cell]
    goal = (candidates * t.arange(1, 5)).sum(-1) - old
    return batch, cell, old, goal, candidates
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_edit_cases(edit_cases)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A Boolean cumulative sum gives the ordinal number of an eligible cell in its row. Require
each puzzle to have at least the requested count before taking the first targets. Once you
know the two candidate digits, subtract the clean choice from their sum.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def resumed_targets(model, states, *, layer, batch, cell):
    logits = t.cat([model.resume(chunk, layer=layer).cpu() for chunk in states.split(128)])
    return logits[batch, cell]


@t.no_grad()
def run_edits(model, boards, cached, probe, *, layer, count=1, dose=1.0):
    if dose <= 0:
        raise ValueError("The edit multiplier must be positive.")
    clean_logits, acts, _ = cached
    batch, cell, old, goal, local = edit_cases(boards, clean_logits, count=count)
    if not len(batch):
        raise ValueError("This puzzle sample has no eligible edit sites.")
    # Run only eligible boards, keeping simultaneous edits in the same forward pass.
    keep, remap = t.unique(batch, sorted=True, return_inverse=True)
    weight, bias = probe[0][layer], probe[1][layer]
    target_state = acts[layer, batch, cell]
    selected_weight = weight[:, old - 1].T
    readout_before = (target_state * selected_weight).sum(-1) + bias[old - 1]
    strength = dose * (readout_before + 2.0).clamp(min=4.0)
    ratio = strength / selected_weight.norm(dim=-1).clamp_min(1e-12)
    ratio = ratio / target_state.norm(dim=-1).clamp_min(1e-12)
    residual = acts[layer, keep].to(model.position.weight.device)

    index = t.arange(len(old))
    before = (target_state @ weight + bias) > 0
    before_exact = (before == local).all(-1)
    only_goal = local.clone()
    only_goal[index, old - 1] = False
    other_digits = t.arange(1, 5) != old[:, None]
    clean = clean_logits[batch, cell]
    clean_margin = clean[index, old - 1] - clean[index, goal - 1]
    outcomes = {}
    for control in ("candidate", "random", "nonpeer"):
        patched = patch_candidate_state(
            residual, weight.to(residual), batch=remap, cell=cell, digit=old,
            strength=strength, control=control,
        )
        after = (patched[remap, cell].cpu() @ weight + bias) > 0
        transition = before_exact & (after == only_goal).all(-1)
        collateral = ((after != before) & other_digits).any(-1)
        logits = resumed_targets(model, patched, layer=layer, batch=remap, cell=cell)
        margin = logits[index, old - 1] - logits[index, goal - 1]
        reduction = clean_margin - margin
        edited = logits.argmax(-1) + 1
        flipped, legal = candidate_agreement(old, edited, goal, local)
        outcomes[control] = {
            "flip": float(flipped.float().mean()),
            "legal": float(legal.float().mean()),
            "flips": int(flipped.sum()),
            "legal_count": int(legal.sum()),
            "n": len(edited),
            "puzzles": len(keep),
            "norm_ratio": float(ratio.median()),
            "clean_margin": float(clean_margin.median()),
            "margin_drop": float(reduction.median()),
            "narrowed": int((reduction > 1e-5).sum()),
            "before_exact": int(before_exact.sum()),
            "collateral": int(collateral.sum()),
            "transitions": int(transition.sum()),
            "transition_flips": int((transition & flipped).sum()),
            "removed_bit_before": int(before[index, old - 1].sum()),
            "removed_bit_after": int(after[index, old - 1].sum()),
        }
    return outcomes


def matched_donor_indices(recipients, cells, digits, donor_boards, donor_logits):
    """Pick a donor with that blank/digit, minimizing the number of differing clues."""
    positions, target = cells.cpu().numpy(), digits.cpu().numpy()
    prediction = donor_logits.argmax(-1).cpu().numpy() + 1
    eligible = (donor_boards[:, positions].T == 0) & (prediction[:, positions].T == target[:, None])
    differences = (recipients[:, None, :] != donor_boards[None, :, :]).sum(axis=-1)
    nearest = np.where(eligible, differences, 17).argmin(axis=-1)
    return t.from_numpy(np.where(eligible.any(axis=-1), nearest, -1))


@t.no_grad()
def run_donor_controls(model, boards, cached, donor_boards, donor_cache, *, layer):
    clean, acts, _ = cached
    donor_logits, donor_states, _ = donor_cache
    batch, cell, old, goal, local = edit_cases(boards, clean)
    other = matched_donor_indices(boards[batch.numpy()], cell, goal, donor_boards, donor_logits)
    same = matched_donor_indices(boards[batch.numpy()], cell, old, donor_boards, donor_logits)
    both = (other >= 0) & (same >= 0)
    selected = acts[layer, batch[both]].to(model.position.weight.device)
    site = cell[both]
    rows = t.arange(len(site))
    if not len(site):
        raise ValueError("No sites have both kinds of validation donors.")
    original = selected[rows, site].clone()
    outcomes = {}
    for condition, donors in (("alternative-digit donor", other), ("same-digit donor", same)):
        donor = donor_states[layer, donors[both], site].to(selected)
        state = selected.clone()
        state[rows, site] = donor
        logits = resumed_targets(model, state, layer=layer, batch=rows, cell=site)
        hits, legal = candidate_agreement(old[both], logits.argmax(-1) + 1, goal[both], local[both])
        ratio = (donor - original).norm(dim=-1) / original.norm(dim=-1).clamp_min(1e-12)
        outcomes[condition] = {
            "n": len(site), "flips": int(hits.sum()), "legal_count": int(legal.sum()),
            "norm_ratio": float(ratio.median()),
        }
    return outcomes

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The oracle gives two locally valid digits, but the probe might already misread that set. To see which
manipulations really produce the intended state change in the probe, compare **all four** bits before and
after. Count a full transition when both starting candidates are read correctly and the edited set is
exactly the alternative digit. Separately count any change in an unedited bit. Track the clean-choice
minus alternative logit gap as well. A small reduction can move the preference without changing the
winner.

For a positive control, replace the target vector with a real cached vector at the same blank cell of a
validation board where the model prefers the alternative. Use the nearest clue pattern by number of
differing cells and the first match to break ties. Compare with a donor selected by the same rule that
prefers the original digit. We test both donors on the same receivers. A donated vector comes from a
real forward pass. Inserting it among the recipient's other states still makes a new combination, and
the two donor types can differ in length and many features.

**Make a prediction first:** At which multiplier will more than half of the 760 sites switch to the
predicted alternative, if any? At 1×, will you see a preference shift before you see many flips?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

doses = (1, 2, 4, 8, 16)
dose_runs = {
    dose: run_edits(model, test_boards, test_cache, probe, layer=edit_layer, dose=dose)
    for dose in doses
}
donors = run_donor_controls(model, test_boards, test_cache, dev_boards, dev_cache, layer=edit_layer)
print("Dose     Median |edit|/|state|    Predicted switches (target / random / nonpeer)    Locally legal (target)")
for dose, runs in dose_runs.items():
    target = runs["candidate"]
    counts = " / ".join(str(values["flips"]) for values in runs.values())
    print(f"{dose:>2}×      {target['norm_ratio']:>7.2f}                {counts:>16} of {target['n']}"
          f"                        {target['legal_count']}/{target['n']}")
base = dose_runs[1]["candidate"]
print(f"1×: clean median margin {base['clean_margin']:.2f} logits, target median reduction {base['margin_drop']:.2f}")
for name, run in dose_runs[1].items():
    print(f"1× {name}: margin narrowed at {run['narrowed']}/{run['n']} sites")
print(f"1×: {base['before_exact']}/{base['n']} pre-edit sets exact, "
      f"{base['removed_bit_before']} selected bits on before and {base['removed_bit_after']} after, "
      f"{base['collateral']} edits with other bit changes")
print(f"1×: {base['transitions']} complete two-to-one transitions, "
      f"{base['transition_flips']} predicted switches among them")
for name, run in donors.items():
    print(f"{name}: {run['flips']}/{run['n']} switches, {run['legal_count']}/{run['n']} legal, "
          f"median |edit|/|state| {run['norm_ratio']:.2f}")
fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.25), layout="constrained")
x = np.arange(test_mass.numel())
left.bar(x - 0.18, test_mass.flatten(), 0.36, label="Sudoku peers", color="#4268aa")
left.bar(x + 0.18, test_random.flatten(), 0.36, label="Random grid order", color="#8c929c")
left.set(xticks=[1.5, 5.5, 9.5, 13.5], xticklabels=["Block 1", "Block 2", "Block 3", "Block 4"],
         xlabel="Four heads per block", ylabel="Attention mass", ylim=(0, 0.88), title="Where each head reads")
left.legend(fontsize=8)
for key, label, color in (
    ("candidate", "Candidate direction", "#276a5e"),
    ("random", "Norm-matched random", "#7d6596"),
    ("nonpeer", "Displaced edit", "#697381"),
):
    right.plot(doses, [100 * dose_runs[dose][key]["flip"] for dose in doses],
               "o-", color=color, label=label)
right.plot(doses, [100 * dose_runs[dose]["candidate"]["legal"] for dose in doses],
           "s:", color="#9d593c", label="Candidate edit stays legal")
donor = donors["alternative-digit donor"]
right.axhline(100 * donor["flips"] / donor["n"], color="#b39758", linestyle="--",
              label="Alternative-digit donor")
right.set(xscale="log", xticks=doses, xticklabels=[f"{dose}×" for dose in doses], ylim=(-2, 105),
          xlabel="Edit multiplier", ylabel="Share of sites (%)", title="How much push changes the move?")
right.minorticks_off()
right.legend(fontsize=7.8, loc="center left")
fig.suptitle("Rules it found itself")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sudoku_rules_it_found.png" width="1050" alt="Peer attention and random grid order beside the candidate steering dose curve, controls, legality and donor result">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 13px; overflow-x: auto;">Dose     Median |edit|/|state|    Predicted switches (target / random / nonpeer)    Locally legal (target)
 1×         0.22                       5 / 0 / 0 of 760                        760/760
 2×         0.44                      16 / 1 / 0 of 760                        758/760
 4×         0.89                    159 / 21 / 0 of 760                        728/760
 8×         1.77                   568 / 103 / 1 of 760                        632/760
16×         3.55                   653 / 209 / 1 of 760                        653/760
1×: clean median margin 8.93 logits, target median reduction 0.19
1× candidate: margin narrowed at 632/760 sites
1× random: margin narrowed at 476/760 sites
1× nonpeer: margin narrowed at 400/760 sites
1×: 699/760 pre-edit sets exact, 759 selected bits on before and 0 after, 34 edits with other bit changes
1×: 679 complete two-to-one transitions, 5 predicted switches among them
alternative-digit donor: 269/760 switches, 671/760 legal, median |edit|/|state| 0.72
same-digit donor: 2/760 switches, 760/760 legal, median |edit|/|state| 0.51</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

At 1×, the selected bit is off at every site after the edit, yet only **5 of 760** moves switch.
There is movement below the decision threshold. The median clean gap is **8.93** logits, the median decrease
is **0.19**, and the gap narrows at **632/760** sites, compared with **476/760** for the random direction
and **400/760** for the displaced edit. Tiny numerical changes below 0.00001 logits do not count.

The starting probe reads the full set correctly at **699/760** sites. At 1×, **34/760** edits also
change another bit. The exact two-to-one transition occurs at **679/760** sites, and the same five moves
switch within that subset. Turning one bit off is an easier target than changing exactly the intended set.

The candidate direction reaches **159/760** predicted switches at 4× and **568/760** at 8×.
The norm-matched random direction switches **103/760** at 8× and the displaced edit switches **1/760**.
The alternative-digit donor switches **269/760** on the matched receiver sites. The same-digit donor
switches **2/760**. These donors replace the whole vector at the target, with median edit-to-state
norm ratios of **0.72** and **0.51** respectively.

The 8× edit has a median norm of **1.77 times** the original state norm and can shift probe scores far beyond the original margin. Only **632/760** moves remain locally legal. Strong perturbations establish that this
direction can steer the choice in this trained model. Their size and collateral effects leave open how
the model normally uses candidate information. Even a locally legal alternative can block any completion
of a puzzle with a unique solution.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Type a puzzle as a flat list of sixteen digits using zero for blanks, or change the flat cell and
edit multiplier. The example uses the first blank on a test board. A one-candidate cell has no other
locally legal digit, so try a two-candidate cell if you want to look for a legal switch.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

play_board = np.asarray(test_boards[0]).copy()  # Replace the argument to np.asarray with your own list.
play_cell = int(np.flatnonzero(play_board == 0)[0])
play_dose = 1.0
if play_board[play_cell] != 0:
    raise ValueError("Choose a blank cell to inspect a move.")
play_logits, play_states, _ = cache_puzzles(model, play_board[None])
play_digit = int(play_logits[0, play_cell].argmax()) + 1
play_weight, play_bias = probe[0][edit_layer], probe[1][edit_layer]
play_before = play_states[edit_layer, 0, play_cell] @ play_weight + play_bias
play_after = patch_candidate_state(
    play_states[edit_layer], play_weight, batch=t.tensor([0]), cell=t.tensor([play_cell]),
    digit=t.tensor([play_digit]), strength=play_dose * max(4.0, float(play_before[play_digit-1]) + 2.0),
)
play_result = model.resume(play_after, edit_layer).argmax(-1)[0, play_cell].item() + 1
play_scores = play_after[0, play_cell] @ play_weight + play_bias
print("Board:\n", play_board.reshape(4, 4))
print("Candidates:", np.flatnonzero(legal_candidates(play_board)[play_cell]) + 1)
print(f"Digit {play_digit} probe score: {float(play_before[play_digit-1]):.2f} → {float(play_scores[play_digit-1]):.2f}")
print("Model move:", int(play_logits[0, play_cell].argmax()) + 1, "→", play_result)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 13px; overflow-x: auto;">Board:
 [[3 1 2 0]
 [2 4 0 0]
 [0 0 0 2]
 [0 0 1 3]]
Candidates: [4]
Digit 4 probe score: 11.37 → -2.00
Model move: 4 → 4</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- A small edit can turn off a candidate bit in the probe and narrow the model's margin without crossing the decision boundary.
- A stronger dose steers more moves than both matched controls. Its size, collateral readout changes and illegal moves constrain the causal interpretation.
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
Spend about 25 minutes. For each question, pick an answer and write one sentence connecting it to a result from the lesson. Then score the predictions and open the reveals.

### Q1 · Easy — remove two more clues

*From the lesson:* The plain model almost always solves an eight-clue puzzle from an unseen solution grid.

*This question changes:* Sample 768 uniquely solvable six-clue puzzles from the same test grids with seed 154. Reuse the same model.

```diff
- sample_puzzles(test_grids, all_grids, per_grid=16, seed=149)
+ sample_puzzles(test_grids, all_grids, clues=6, per_grid=16, seed=154)
```

What share of the six-clue puzzles does it solve exactly? (a) below 45%, (b) 45–75%, (c) 75–93%, (d) 93–98%, (e) 98% or above.

### Q2 · Medium — where do candidates become easiest to read?

*From the lesson:* State 2 has the best balanced bit accuracy on eight-clue validation boards.

*This question changes:* Give your trained probes the six-clue test puzzles from Q1. Use the fixed
probe recipe from Part 3: Adam at learning rate 0.025 for 180 steps, with zero initialization.

```diff
- probe_scores(test_cache[1], probe, test_boards)
+ probe_scores(six_cache[1], probe, six_boards)
```

Which state has the highest balanced accuracy? The five layer bands are (a) embeddings, (b) after block 1, (c) after block 2, (d) after block 3, (e) after block 4.

### Q3 · Medium — split peer mass by relation

*From the lesson:* On validation, we picked one head by its excess attention on the union of peers.

*This question changes:* In that same head on the six-clue test puzzles, sum separately for row, column and box. Each relation consists of three other cells. Overlapping peers can count once in each relevant measure.

```diff
- peer_attention_mass(test_cache[2][best_head], peer_mask)
+ [peer_attention_mass(six_cache[2][best_head], mask) for mask in peer_relations()]
```

Rank `ROW`, `COLUMN` and `BOX` from smallest to largest, with `=` when the two shares differ by at most 0.05.

### Q4 · Hard — train on half of all solution grids

*From the lesson:* The full training split contains 192 distinct solution grids.

*This question changes:* Draw training examples from the first 144 train grids, half of the 288 total grids. Keep the 768 eight-clue test puzzles, update count, batch size and train seed fixed.

```diff
- sample_puzzles(train_grids, all_grids, per_grid=128, seed=147)
+ sample_puzzles(train_grids[:144], all_grids, per_grid=128, seed=147)
```

What share of test puzzles does the new model solve exactly? (a) below 60%, (b) 60–80%, (c) 80–90%, (d) 90–95%, (e) 95% or above.

### Q5 · Hard — remove two candidates simultaneously

*From the lesson:* Only a small fraction of single edits switched to the predicted alternative.

*This question changes:* On the eight-clue test set, select puzzles with at least two eligible target cells and apply both 1× edits in the same forward pass. Score each targeted move against its own predicted alternative. The two alternatives can conflict with one another. We score each cell against the printed clues without claiming the two moves form a legal pair.

```diff
- run_edits(model, test_boards, test_cache, probe, layer=edit_layer, count=1, dose=1.0)
+ run_edits(model, test_boards, test_cache, probe, layer=edit_layer, count=2, dose=1.0)
```

What share of targeted moves switches as predicted? (a) below 3%, (b) 3–8%, (c) 8–20%, (d) 20–40%, (e) 40% or above.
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
from quiz import Interval, Quiz, Ranking
quiz = Quiz({
    "Q1": Interval("c", points=2),
    "Q2": Interval("d", points=2),
    "Q3": Ranking("ROW < COLUMN = BOX"),
    "Q4": Interval("e", points=3),
    "Q5": Interval("a", points=3),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Q1 — fewer clues</summary>

**Answer c.** The seed-146 model solves 657 of 768 six-clue puzzles (85.5%), compared with 765 of 768 eight-clue puzzles. Six-clue masks use seed 154.

**Mental model.** One wrong digit spoils the entire board. In Part 2 the gap between per-digit and exact-grid scores already shows that amplification.

If you chose e, check how the blank-digit score can remain high as exact solves fall.

</details>

<details>
<summary>Q2 — probe depth</summary>

**Answer d.** Balanced accuracy from embeddings through block 4 is 50.00%, 90.11%, 94.19%, 94.75%, 93.42% for mask seed 154. State 3 leads by 0.56 percentage points over state 2.

**Mental model.** Part 3 already showed candidate information rising and then falling. Later reasoning can help on lighter clues, and the margin here is small.

If you chose c, you transferred the best depth from the eight-clue validation setting. The two middle probes are close on this variant.

</details>

<details>
<summary>Q3 — peer relations</summary>

**Answer ROW &lt; COLUMN = BOX.** In block 2, head 4, the six-clue row, column and box masses are 27.57%, 39.10% and 38.61%. Within 5 points the last two tie.

**Mental model.** The per-head spread in Part 4 leaves room for asymmetric attention even when the rules treat rows and columns symmetrically.

If you chose a three-way tie, compare the attention weights, not the equal number of peer cells in each relation.

</details>

<details>
<summary>Q4 — half the full solution catalog</summary>

**Answer e.** With 144 grids and training seed 146, the model solves 755 of 768 eight-clue puzzles (98.3%). The 192-grid reference solves 765.

**Mental model.** Part 2 demonstrates generalisation across solution grids even when cell embeddings are learned. Reusing the update budget with fewer grids still exposes the model to many independently masked examples.

If you chose c, check the variety left after reducing source grids: each supplies 128 distinct puzzles.

</details>

<details>
<summary>Q5 — two removals</summary>

**Answer a.** The edit switches 14 of 1,334 targeted moves (1.05%) across 667 eight-clue puzzles. Each control switches one targeted move.

**Mental model.** Part 4 shows that the probe bit is easy to erase while the move is much harder to redirect. Two concurrent perturbations retain that gap.

If you chose d or e, compare the readout change with the move change. Flipping two measured bits still leaves the rest of the computation available.

</details>

### What this quiz tested

- How exact solves respond to clue density and training-set diversity.
- Which board relationships and residual depths carry the signal under lighter clues.
- Whether simultaneous intervention changes the picture from the controlled single edit.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Try it yourself - reproduce one result

You can check the six-clue score on fresh masks while keeping the same solution grids and model. This takes a fraction of a second after training.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

try_boards, try_answers = sample_puzzles(test_grids, all_grids, clues=6, per_grid=8, seed=155)
print(score_boards(complete_plain(model, try_boards), try_boards, try_answers))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

The solve bars share a probability scale. The candidate-probe panel shows all five states. Relation masses overlap by construction. The final panel zooms in on a narrow range to show the two-edit controls; use its axis to compare with the absolute effect in the signature figure.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

six_boards, six_answers = sample_puzzles(test_grids, all_grids, clues=6, per_grid=16, seed=154)
six_cache = cache_puzzles(model, six_boards)
q1 = score_boards(complete_plain(model, six_boards), six_boards, six_answers)["solve"]
q2, _ = probe_scores(six_cache[1], probe, six_boards)
q3 = dict(zip(("ROW", "COLUMN", "BOX"), [
    float(peer_attention_mass(six_cache[2][best_head], mask)) for mask in peer_relations()
]))
half_boards, half_answers = sample_puzzles(train_grids[:144], all_grids, per_grid=128, seed=147)
half_model, _ = train_sudoku_transformer(half_boards, half_answers, seed=146, device=device)
q4 = score_boards(complete_plain(half_model, test_boards), test_boards, test_answers)["solve"]
both = run_edits(model, test_boards, test_cache, probe, layer=edit_layer, count=2, dose=1.0)
q5 = both["candidate"]["flip"]
print("Q5 switches by arm:", {arm: round(info["flip"] * info["n"]) for arm, info in both.items()})
print(f"Q1: {q1:.2%} ({round(q1 * len(six_boards))}/{len(six_boards)})")
print("Q2:", ", ".join(f"{float(value):.2%}" for value in q2))
print("Q3:", ", ".join(f"{label} {mass:.2%}" for label, mass in q3.items()))
print(f"Q4: {q4:.2%} ({round(q4 * len(test_boards))}/{len(test_boards)})")
print(f"Q5: {q5:.2%} ({round(q5 * both['candidate']['n'])}/{both['candidate']['n']})")
fig, axs = plt.subplots(1, 5, figsize=(13.5, 3.2), layout="constrained")
baseline_solve = score_boards(outputs["Plain transformer"], test_boards, test_answers)["solve"]
axs[0].bar(["8 clues", "6 clues"], [baseline_solve, q1], color=["#8c929c", "#4268aa"])
axs[0].set(title="Q1 · Clue count", ylabel="Exact solves", ylim=(0, 1.05))
axs[1].plot(range(5), q2, "o-", color="#4268aa", label="6 clues")
axs[1].plot(range(5), balanced, "o--", color="#8c929c", label="8 clues")
axs[1].set(title="Q2 · Probe depth", xlabel="Residual state", ylabel="Balanced accuracy", xticks=range(5), ylim=(0.45, 1.0))
axs[1].legend(fontsize=7)
axs[2].bar(list(q3), list(q3.values()), color="#4268aa")
axs[2].set(title="Q3 · Peer relation", ylabel="Attention mass", ylim=(0, 0.5))
axs[2].tick_params(axis="x", labelsize=7)
axs[3].bar(["192 grids", "144 grids"], [baseline_solve, q4], color=["#8c929c", "#4268aa"])
axs[3].set(title="Q4 · Training grids", ylabel="Exact solves", ylim=(0, 1.05))
axs[4].bar(["Candidate", "Random", "Non-peer"], [100 * value["flip"] for value in both.values()],
           color=["#2c8a78", "#8c929c", "#8c929c"])
axs[4].set(title="Q5 · Two edits", ylabel="Predicted flips (%)")
axs[4].tick_params(axis="x", labelrotation=15, labelsize=8)
plt.show()
def interval(value, edges):
    return "abcde"[sum(value >= edge for edge in edges)]
for question, actual in {
    "Q1": interval(q1, (0.45, 0.75, 0.93, 0.98)),
    "Q2": "abcde"[int(q2.argmax())],
    "Q3": Ranking.from_values(q3, eps=0.05).key_text,
    "Q4": interval(q4, (0.60, 0.80, 0.90, 0.95)),
    "Q5": interval(q5, (0.03, 0.08, 0.20, 0.40)),
}.items():
    score, _ = quiz.questions[question].grade(actual)
    assert score == quiz.questions[question].out_of, f"{question}: key changed to {actual}"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sudoku_heldout_quiz.png" width="1260" alt="The five rerun quiz variants with their measurements">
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
## Solve by shrinking candidate sets

Start with the candidate sets defined by the clues.
When a blank has one possible digit left, write it and propagate that new constraint.
Every propagation can only shrink candidate sets.
Think of a candidate set as a point in a **lattice** ordered by subset inclusion: ruling out a digit moves down to a smaller set, and finishing means reaching a state where this update cannot shrink any sets.
That fixed point can still contain blanks.

Fill all exposed singles in a round. If a valid completion exists, every singleton is forced, so filling multiple forced values together is sound. A conflict or empty set is a useful diagnostic when someone enters an inconsistent puzzle.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def lattice_units(n):
    index = np.arange(n * n)
    row, col = np.divmod(index, n)
    box = int(n ** 0.5)
    return [*(row == k for k in range(n)), *(col == k for k in range(n)),
            *((row // box == r) & (col // box == c) for r in range(box) for c in range(box))]

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `lattice_deduction`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 14 minutes on this exercise.
> ```

Implement fixed-point naked-single propagation on 4×4 and 9×9 grids. In each round, remove known digits along every unit, detect contradictions and fill the forced blank cells.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def lattice_deduction(board):
    """Iterate simultaneous naked-single deductions on a 4×4 or 9×9 grid."""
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
        if any(not bits for bits in allowed):
            raise ValueError("Deduction reached an empty candidate set.")
        return allowed

    while True:
        allowed = candidates()
        moves = [(cell, next(iter(bits))) for cell, bits in enumerate(allowed) if not grid.flat[cell] and len(bits) == 1]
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

Generate row, column and box units once. Stop if your pass proposes no new singletons. Since entries are filled at most once, this loop terminates.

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
for name, board in (("4×4 test puzzle", puzzle), ("9×9 classic", classic), ("9×9 sparse", sparse)):
    result = lattice_deduction(board)
    print(f"{name}: {int((board == 0).sum())} → {int((result == 0).sum())} blanks")
print("4×4 peer model matches fixed point:", np.array_equal(outputs["Peer attention"][0].reshape(4,4),
                                                             lattice_deduction(puzzle)))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="font-size: 13px; overflow-x: auto;">4×4 test puzzle: 8 → 0 blanks
9×9 classic: 51 → 0 blanks
9×9 sparse: 64 → 63 blanks
4×4 peer model matches fixed point: True</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### What this lesson doesn't show

Our model training and intervention use 4×4 puzzles and one model initialization.
The held-out solution grids come from the complete catalog of this toy.
The intervention changes a direction read by one affine probe at one layer. Other directions or cells can carry related information. The larger edits and mixed donor states need not resemble states the model visits when solving a board.
A full account of the Sudoku computation would need stronger causal tests.
For 9×9 training, a natural open question is which clues and overall difficulty to sample when the complete solution catalog is too large to enumerate.

If you want another board-model example, compare the residual interventions in [1.5.3 OthelloGPT](../../../chapter1_transformer_interp/exercises/part53_othellogpt/1.5.3_OthelloGPT_exercises.ipynb) and the edge edits in [14.5 Maze Transformers](../../exercises/part5_maze_transformers/14.5_Maze_Transformers_and_World_Models_exercises.ipynb).
In Sudoku, rule checking is local, while the correct choice may require reasoning across the board.
Try a stronger Sudoku deduction rule and see which cells it makes predictable.
'''
