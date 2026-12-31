# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Mazes and a solver", "icon": "1-circle-fill", "subtitle": "(25%)"},
    {"title": "Behaviour", "icon": "2-circle-fill", "subtitle": "(15%)"},
    {"title": "Does it know the walls?", "icon": "3-circle-fill", "subtitle": "(30%)"},
    {"title": "Who reads the walls?", "icon": "4-circle-fill", "subtitle": "(30%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""}
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [14.5] Maze Transformers and World Models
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
You're at cell 11. The exit is at 22. Moving straight down to 18 would bring you closer, but there's a wall in the way. A transformer gets the maze as a shuffled list of open passages, such as `11 10` and `12 11`.
How could it find a route?

Here are three stories:

- **It just heads for the exit**, and hopes for the best.
- **It draws a map.** While reading the list it stores where the walls are, and later it plans from that map.
- **It looks things up.** It keeps no map, and goes back to single passages in the list as it walks.

How could you tell these apart if all three give the same answer on an easy maze?

We'll train a four-layer transformer on small 6×6 mazes. This is a version of the task in [Spies et al., Fig. 1](https://arxiv.org/pdf/2412.11867#page=3), with each passage written as just two cell tokens.
Later we'll build **twin mazes**: two lists in which two numbers have traded places, so that the best way out is a different one. They'll let us ask *where* in the network the solver finds out about a wall.

In this section you will:

- train a solver and score the legality, goal reach and optimality of its paths,
- swap two mazes' passage lists while keeping the start, goal and list length fixed,
- probe the model's hidden states for the maze's walls, and test the probe's score against the cheapest rival you can think of,
- build twin mazes and check who can tell them apart,
- copy the solver's internal state from one twin to the other, one place at a time, and watch which exit it takes at a fork.

**Prerequisites:** [1.5.3] OthelloGPT and [1.4.1] Indirect Object Identification.

For a refresher, revisit [probing a board state](../../../chapter1_transformer_interp/exercises/part53_othellogpt/1.5.3_OthelloGPT_exercises.ipynb) and
[patching activations](../../../chapter1_transformer_interp/exercises/part41_indirect_object_identification/1.4.1_Indirect_Object_Identification_exercises.ipynb).

For the probe tool itself (what a ridge probe measures and how it misleads), see [0.7 Foundations Toolkit, Part 4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Mazes and a solver

We build the maze world from nothing: a breadth-first-search oracle, a maze generator with loops, the adjacency-list tokeniser, causal attention and the loss on path tokens. Then we train the transformer.

> ##### Learning Objectives
>
> - Implement an exact shortest-path oracle and a maze generator that has loops.
> - Tokenise a maze as an adjacency list followed by a query and a path.
> - Implement causal self-attention and a loss on path tokens only, and train a maze solver.

### 2️⃣ Behaviour

Before looking inside, we ask what the model does, and separate three claims that a path picture blurs together.

> ##### Learning Objectives
>
> - Decode paths and score legality, goal reach and optimality separately.
> - Compare the model with a wall-blind baseline and with a control that shows it the wrong maze.
> - Measure how the model behaves on mazes with more or fewer loops and on different grid sizes.

### 3️⃣ Does it know the walls?

We read the residual stream at the end of the passage list and ask whether the maze's walls can be decoded from it. Then we try to explain the probe's score without any map.

> ##### Learning Objectives
>
> - Implement a ridge probe and use it to decode which passages are open, layer by layer.
> - Build the strongest cheap baseline you can think of, and compare with an untrained model.
> - Design mazes on which the baseline is useless, and measure who can tell them apart.

### 4️⃣ Who reads the walls?

We change what is stored in different places inside the solver, and watch which exit it takes at a fork.

> ##### Learning Objectives
>
> - Implement an edit that makes several probes read new values with the smallest possible step.
> - Implement activation patching between two mazes that differ in two tokens.
> - Compare six conditions, with a matched control, at a decision that has a known right answer.
> - Trace a piece of information through the layers, and say which results were fixed by construction.

### 🎯 Held-out Quiz

Use the controls you built to reason about new changes to the mazes and the solver.

> ##### Learning Objectives
>
> - Predict how each change affects the solver's behaviour or what we can read from it.
> - Explain which result from the lesson your prediction rests on.

### ☆ Bonus

Open questions, limits, and where to read about the same effects in larger models.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Use a CUDA GPU with bfloat16 support. The whole notebook took 8 minutes on our laptop GPU (an RTX 5090), and most of that is training three small solvers: about 190 seconds each for the two with four blocks. We generate the mazes here and train from scratch, so there's nothing to download.

PyTorch reports a peak of 0.9 GiB for its tensors; a card with 6 GB is enough. Without a GPU the trainings would take hours.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import math
import os
import random
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # our sequences grow while we decode; this keeps PyTorch from hoarding memory

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch import Tensor, nn
from torch.nn import functional as F
from tqdm.auto import tqdm

chapter = "chapter14_jepa_world_models"
section = "part5_maze_transformers"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part5_maze_transformers.tests as tests
import part5_maze_transformers.utils as utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
MAIN = __name__ == "__main__"
if MAIN:
    t.set_num_threads(min(8, t.get_num_threads()))
    t.backends.cuda.matmul.allow_tf32 = True
    plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Mazes and a solver
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A maze here is a grid of cells with **passages** between some neighbouring cells; every other neighbouring pair has a wall between them. We store a maze as its set of passages, each a pair of cell tokens.
A cell's token is `row * 7 + column` whatever the maze's size, so the model sees the same token for the same cell in a 6x6 and in a 5x5 maze.

We start with a random spanning tree. Every cell is reachable, and there's exactly one simple path between any two cells. Each extra passage creates a **loop**. Close a passage on a loop and the rest of the loop gives a detour.
Close a passage outside all loops and you split the maze.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

GRID = 7  # a cell's token is row * GRID + column, for every maze size
N_CELLS = GRID * GRID
PAD, ADJ_END, ORIGIN, TARGET, PATH_START, PATH_END = range(N_CELLS, N_CELLS + 6)
VOCAB = N_CELLS + 6
MAX_LEN = 160
DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up, right, down, left
SIZE = 6  # the size of every training maze


@dataclass(frozen=True)
class Maze:
    size: int
    edges: frozenset  # the open passages, each (a, b) with a < b, a and b cell tokens

    def neighbours(self, cell: int) -> list[int]:
        """The cells you can step to from `cell` (in up, right, down, left order)."""
        r, c = divmod(cell, GRID)
        out = []
        for dr, dc in DIRS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < self.size and 0 <= cc < self.size:
                other = rr * GRID + cc
                if (min(cell, other), max(cell, other)) in self.edges:
                    out.append(other)
        return out


@dataclass(frozen=True)
class Puzzle:
    maze: Maze
    origin: int
    target: int


def grid_edges(size: int) -> list[tuple[int, int]]:
    """Every pair of neighbouring cells in a size x size grid, open or walled, as (a, b) with a < b."""
    out = []
    for r in range(size):
        for c in range(size):
            a = r * GRID + c
            if c + 1 < size:
                out.append((a, a + 1))
            if r + 1 < size:
                out.append((a, a + GRID))
    return out


GRID_EDGES = grid_edges(SIZE)  # the 60 neighbouring pairs of a 6x6 grid
EDGE_INDEX = {edge: i for i, edge in enumerate(GRID_EDGES)}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `bfs_shortest_path` and `distance_map`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Everything we later call "optimal" is measured against **breadth-first search**: visit cells in order of how many steps they are from the origin, and remember which cell each was reached from.

- `bfs_shortest_path(maze, origin, target)` returns the shortest route as a tuple of cells from `origin` to `target`, or `None` if `target` can't be reached.
  Use `maze.neighbours(cell)` in its given order and keep the first route found on a tie. We'll use that convention for training. When we score paths later, any equally short legal solution counts.
- `distance_map(maze, target)` returns a dict giving the number of steps from every reachable cell to `target`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def bfs_shortest_path(maze: Maze, origin: int, target: int) -> tuple[int, ...] | None:
    """A shortest path from origin to target as a tuple of cells, or None if there is none."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    parent = {origin: None}
    queue = deque([origin])
    while queue:
        cell = queue.popleft()
        if cell == target:
            break
        for nxt in maze.neighbours(cell):
            if nxt not in parent:
                parent[nxt] = cell
                queue.append(nxt)
    if target not in parent:
        return None
    path = [target]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return tuple(reversed(path))
    # END SOLUTION


def distance_map(maze: Maze, target: int) -> dict[int, int]:
    """The number of steps from each cell that can reach `target` to `target`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    dist = {target: 0}
    queue = deque([target])
    while queue:
        cell = queue.popleft()
        for nxt in maze.neighbours(cell):
            if nxt not in dist:
                dist[nxt] = dist[cell] + 1
                queue.append(nxt)
    return dist
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_bfs_shortest_path(bfs_shortest_path)
    tests.test_distance_map(distance_map)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Keep a `parent` dictionary and a queue. When the queue gives you `target`, walk the parents back to the origin and reverse. For `distance_map`, the same queue started from `target` gives every distance on the way.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `generate_maze`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Build a random spanning tree of the grid with **randomised Kruskal**: shuffle every neighbouring pair (`grid_edges(size)`), and open a pair only if its two cells are not yet connected (track components with a union-find).
Then open the first `extra_edges` of the pairs you skipped, to make loops. Use `random.Random(seed)` so the same seed gives the same maze.

The result is a `Maze` with a `frozenset` of sorted pairs. Assume `0 <= extra_edges <= (size - 1)**2`. It has exactly `size * size - 1 + extra_edges` passages, and every cell is reachable from every other.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def generate_maze(seed: int, size: int = SIZE, extra_edges: int = 6) -> Maze:
    """A random connected maze: a spanning tree of the size x size grid plus `extra_edges` loop-making passages."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rng = random.Random(seed)
    pairs = grid_edges(size)
    rng.shuffle(pairs)
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    opened, skipped = [], []
    for a, b in pairs:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_a] = root_b
            opened.append((a, b))
        else:
            skipped.append((a, b))
    return Maze(size, frozenset(opened + skipped[:extra_edges]))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_generate_maze(generate_maze)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Union-find in a few lines: `find(x)` follows `parent` to the root. A pair `(a, b)` joins two components exactly when `find(a) != find(b)`; then set `parent[find(a)] = find(b)`.
The pairs that fail this test are the ones that would close a loop: the first `extra_edges` of them are your extra passages.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A **puzzle** is a maze with an origin and a target, at least five steps apart. We'll use 3 to 9 extra passages for training and set aside 400 mazes with unseen passage sets.
The green dot marks the origin and the red cross marks the target.

**Make a prediction first:** on the maze from the introduction, can you get from 11 to 22 in five steps, the distance you would need on an empty grid?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def generate_puzzles(count, seed, size=SIZE, extra_edges=(3, 9), min_distance=5, exclude=frozenset()):
    """`count` puzzles on distinct mazes (none in `exclude`). `extra_edges` is an int, or a (low, high) range."""
    rng = random.Random(seed)
    puzzles, seen, counter = [], set(), seed * 1_000_003
    cells = [r * GRID + c for r in range(size) for c in range(size)]
    while len(puzzles) < count:
        counter += 1
        extra = rng.randint(*extra_edges) if isinstance(extra_edges, tuple) else extra_edges
        maze = generate_maze(counter, size, extra)
        if maze.edges in exclude or maze.edges in seen:
            continue
        for _ in range(20):
            origin, target = rng.sample(cells, 2)
            path = bfs_shortest_path(maze, origin, target)
            if path is not None and len(path) - 1 >= min_distance:
                puzzles.append(Puzzle(maze, origin, target))
                seen.add(maze.edges)
                break
    return puzzles


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

train_puzzles = generate_puzzles(60_000, seed=1)
train_keys = frozenset(p.maze.edges for p in train_puzzles)
held_puzzles = generate_puzzles(400, seed=2, exclude=train_keys)
sample = held_puzzles[0]
sample_path = bfs_shortest_path(sample.maze, sample.origin, sample.target)
print(f"One shortest path: {sample_path}")
print(f"{len(train_puzzles)} training mazes; sample maze has {len(sample.maze.edges)} passages, shortest path {len(sample_path) - 1} steps")
fig, axes = plt.subplots(1, 2, figsize=(7, 3.6))
utils.plot_maze(axes[0], sample.maze, origin=sample.origin, target=sample.target, title="A 6x6 maze with loops")
utils.plot_maze(axes[1], sample.maze, path=sample_path, origin=sample.origin, target=sample.target, title="Its shortest path (BFS)")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_sample.png" width="560">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Where does the extra walking come from?

<details><summary>Answer</summary>

The first move down would be `11 → 18`, which is blocked. Going left first won't get you a five-step route either. The entrances to 22 are from 21 and 29, each a step beyond the goal in one direction.
BFS gives `11 → 10 → 9 → 8 → 7 → 14 → 21 → 22`. This route overshoots the exit's column and comes back, costing two extra moves.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `tokenize_maze_adjacency`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

The model sees a sequence, laid out like this:

```
a1 b1  a2 b2  ...  an bn   ADJ_END   ORIGIN o   TARGET g   PATH_START   p0 p1 ... pk   PATH_END
\_____ the adjacency list _____/       \_____ the question _____/        \__ the answer __/
```

Each passage is two cell tokens, `a b`. We randomise the order and orientation so no passage has a fixed slot.
Create `rng = random.Random(order_seed)`, shuffle the sorted passages and then draw once per pair with `rng.random()`. Keep `(a, b)` if the draw is below 0.5 and reverse it otherwise. The answer is the BFS path, ending with `PATH_END`.

`tokenize_maze_adjacency(puzzle, order_seed, with_path)` returns `(tokens, prefix_len)`: the list of token ids, and the index of the first answer token (the length of everything up to and including `PATH_START`).
With `with_path=False` it stops after `PATH_START`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def tokenize_maze_adjacency(puzzle: Puzzle, order_seed: int = 0, with_path: bool = True) -> tuple[list[int], int]:
    """Tokens for the adjacency list, the question and (optionally) the BFS path, and the index of the first path token."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rng = random.Random(order_seed)
    edges = sorted(puzzle.maze.edges)
    rng.shuffle(edges)
    tokens: list[int] = []
    for a, b in edges:
        tokens += [a, b] if rng.random() < 0.5 else [b, a]
    tokens += [ADJ_END, ORIGIN, puzzle.origin, TARGET, puzzle.target, PATH_START]
    prefix_len = len(tokens)
    if with_path:
        tokens += list(bfs_shortest_path(puzzle.maze, puzzle.origin, puzzle.target)) + [PATH_END]
    return tokens, prefix_len
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_tokenize_maze_adjacency(tokenize_maze_adjacency)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Do the shuffle first, then the coin flips, both from the same `rng`, so a given `order_seed` always gives the same sequence. The passages are `sorted(puzzle.maze.edges)` before shuffling, so that the seed alone decides the order.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def batch_tokens(puzzles, seed=0, with_path=True):
    """Tokenise puzzles into one right-padded LongTensor [batch, length], and the prefix lengths [batch]."""
    rows, prefix_lens = [], []
    for i, puzzle in enumerate(puzzles):
        tokens, prefix_len = tokenize_maze_adjacency(puzzle, seed * 10_007 + i, with_path)
        rows.append(tokens)
        prefix_lens.append(prefix_len)
    x = t.full((len(rows), max(len(r) for r in rows)), PAD, dtype=t.long)
    for i, row in enumerate(rows):
        x[i, : len(row)] = t.tensor(row)
    return x, t.tensor(prefix_lens)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `CausalSelfAttention`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

The model is a standard pre-layer-norm decoder: token plus position embeddings, four blocks (attention, then an MLP, each added back into the residual stream), a final layer norm and an unembedding.
We give you the blocks, the model and the training loop.
You write the attention, because the rest of the lesson hangs on which token can see which.

`CausalSelfAttention(d_model, n_heads)` takes `x` of shape `[batch, seq, d_model]` and returns the same shape. One linear layer makes queries, keys and values (`self.qkv`). Another mixes the heads' outputs (`self.out`).
Position `i` may attend only to positions `j <= i`. With `return_pattern=True`, return `(output, pattern)`, where `pattern` has shape `[batch, heads, seq, seq]` and contains the attention weights after softmax.

To match our seeded run, read the last dimension of `self.qkv(x)` as all heads' queries, then all keys, then all values.
Grouping each head's query, key and value together also works, but gives the heads different initial weights for the same seed.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x: Tensor, return_pattern: bool = False):
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        batch, seq, d_model = x.shape
        q, k, v = self.qkv(x).view(batch, seq, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.d_head)
        future = t.triu(t.ones(seq, seq, dtype=t.bool, device=x.device), diagonal=1)
        pattern = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
        out = self.out((pattern @ v).transpose(1, 2).reshape(batch, seq, d_model))
        return (out, pattern) if return_pattern else out
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_causal_self_attention(CausalSelfAttention)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`self.qkv(x)` has shape `[batch, seq, 3 * d_model]`; reshape it to `[batch, seq, 3, n_heads, d_head]` and permute so that q, k and v are each `[batch, heads, seq, d_head]`. Scores are `q @ k.transpose(-1, -2) / sqrt(d_head)`.
Fill the positions above the diagonal with `-inf` before the softmax.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class Block(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x, return_pattern=False):
        if return_pattern:
            attn_out, pattern = self.attn(self.ln1(x), True)
        else:
            attn_out, pattern = self.attn(self.ln1(x)), None
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return (x, pattern) if return_pattern else x


class MazeTransformer(nn.Module):
    def __init__(self, n_layers=4, d_model=128, n_heads=4):
        super().__init__()
        self.n_layers = n_layers
        self.tok = nn.Embedding(VOCAB, d_model)
        self.pos = nn.Embedding(MAX_LEN, d_model)
        self.blocks = nn.ModuleList(Block(d_model, n_heads) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)
        self.unembed = nn.Linear(d_model, VOCAB, bias=False)

    def forward(self, tokens, cache=False, patch=None):
        """Logits [batch, seq, vocab]. With cache=True also return the residual stream after 0, 1, ..., n_layers blocks
        and each block's attention pattern. `patch = {layer: fn, ...}` replaces the residual stream after `layer` blocks
        by `fn(resid)`; layer 0 is the embeddings."""
        patch = patch or {}
        x = self.tok(tokens) + self.pos(t.arange(tokens.shape[1], device=tokens.device))
        resid, patterns = [], []
        for i, block in enumerate(self.blocks):
            if i in patch:
                x = patch[i](x)
            resid.append(x)
            if cache:
                x, pattern = block(x, True)
                patterns.append(pattern)
            else:
                x = block(x)
        if self.n_layers in patch:
            x = patch[self.n_layers](x)
        resid.append(x)
        logits = self.unembed(self.ln_f(x))
        return (logits, resid, patterns) if cache else logits

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `path_loss`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

We train the solver to write the **answer**. Predicting the second cell of a passage would also teach it about the grid, but that's a different objective.
`path_loss(logits, tokens, prefix_len)` is the cross-entropy of next-token prediction
**on the path tokens only** (including `PATH_END`), averaged over those tokens. The token at position `i + 1` is predicted by the logits at position `i`; the first path token is predicted from the `PATH_START` position, which
is `prefix_len - 1`.
Ignore padding.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def path_loss(logits: Tensor, tokens: Tensor, prefix_len: Tensor) -> Tensor:
    """Mean cross-entropy over path tokens. logits [batch, seq, vocab], tokens [batch, seq], prefix_len [batch]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    batch, seq, vocab = logits.shape
    positions = t.arange(seq - 1, device=tokens.device)[None]
    is_answer = (positions >= (prefix_len[:, None] - 1)) & (tokens[:, 1:] != PAD)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, vocab), tokens[:, 1:].reshape(-1), reduction="none").view(batch, seq - 1)
    return (loss * is_answer).sum() / is_answer.sum()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_path_loss(path_loss)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`F.cross_entropy(..., reduction="none")` gives one loss per prediction. Build a boolean mask over the `seq - 1` predictions that is true where the *target* position (`i + 1`) is at least `prefix_len` and is not padding,
multiply, and divide by the mask's sum.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now we train for 12,000 steps of AdamW with batch size 128, a one-cycle learning rate and bf16 on a GPU. Each batch gets a fresh passage order.

Your tokeniser writes one row at a time in Python, and the GPU would spend most of the training waiting for it. So we give you `BatchMaker`, which stores all mazes as tensors and shuffles, flips and assembles 128 rows at once on the GPU.
It makes the same kind of rows as `tokenize_maze_adjacency`. The first line of the cell below checks this on a few mazes.

**Make a prediction first:** will the average loss on the last 200 batches beat the loss of a solver that gives the correct next token probability 1/2 at every step?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class BatchMaker:
    """Training rows in the format of tokenize_maze_adjacency, with a fresh random passage order and orientation, built on the GPU."""

    def __init__(self, puzzles):
        n, most = len(puzzles), max(len(p.maze.edges) for p in puzzles)
        paths = [bfs_shortest_path(p.maze, p.origin, p.target) + (PATH_END,) for p in puzzles]
        longest = max(len(path) for path in paths)
        self.edges = t.tensor([sorted(p.maze.edges) + [(PAD, PAD)] * (most - len(p.maze.edges)) for p in puzzles], device=device)
        self.n_edges = t.tensor([len(p.maze.edges) for p in puzzles], device=device)
        self.tail = t.tensor(  # the question and the answer, everything after the list
            [[ADJ_END, ORIGIN, p.origin, TARGET, p.target, PATH_START, *path] + [PAD] * (longest - len(path)) for p, path in zip(puzzles, paths)], device=device
        )
        self.n, self.most = n, most

    def __call__(self, index):
        """Tokens [batch, seq] and prefix lengths [batch] for the puzzles in `index`."""
        n_edges, batch = self.n_edges[index], len(index)
        unused = t.arange(self.most, device=device)[None] >= n_edges[:, None]
        order = (t.rand(batch, self.most, device=device) + 2 * unused).argsort(1)  # unused slots go last
        edges = self.edges[index].gather(1, order[:, :, None].expand(-1, -1, 2))
        flip = t.rand(batch, self.most, 1, device=device) < 0.5
        x = t.full((batch, 2 * self.most + self.tail.shape[1]), PAD, device=device)
        x[:, : 2 * self.most] = t.where(flip, edges.flip(-1), edges).flatten(1)
        x.scatter_(1, 2 * n_edges[:, None] + t.arange(self.tail.shape[1], device=device), self.tail[index])
        return x, 2 * n_edges + 6


def train_maze_transformer(make_batch, n_layers=4, steps=12_000, batch_size=128, lr=1e-3, seed=0, progress=True):
    """Train a MazeTransformer on a BatchMaker's puzzles; returns (model, list of per-step losses)."""
    t.manual_seed(seed)
    model = MazeTransformer(n_layers).to(device)
    opt = t.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=device.type == "cuda")
    sched = t.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    losses = []
    for _ in tqdm(range(steps), disable=not progress, desc=f"{n_layers}-layer"):
        x, prefix_len = make_batch(t.randint(make_batch.n, (batch_size,), device=device))
        with t.autocast(device.type, dtype=t.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        loss = path_loss(logits.float(), x, prefix_len)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.detach())
    return model.eval(), t.stack(losses).tolist()

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

make_batch = BatchMaker(train_puzzles)
for row, puzzle in zip(make_batch(t.arange(20, device=device))[0].tolist(), train_puzzles):
    list_end = row.index(ADJ_END)
    assert {tuple(sorted(row[k : k + 2])) for k in range(0, list_end, 2)} == puzzle.maze.edges, "a row lists other passages than its maze has"
    assert row[list_end : row.index(PATH_END) + 1] == tokenize_maze_adjacency(puzzle)[0][2 * len(puzzle.maze.edges) :]

start = time.time()
model, train_losses = train_maze_transformer(make_batch)
print(f"trained in {time.time() - start:.0f}s on {device}; final loss {np.mean(train_losses[-200:]):.3f}")
fig, ax = plt.subplots(figsize=(5.5, 3.2))
ax.plot(range(100, len(train_losses) + 1), np.convolve(train_losses, np.ones(100) / 100, mode="valid"), color="#1c7ed6", label="solver")
ax.axhline(math.log(2), ls="--", color="#6c757d", label="p(correct token) = 1/2")
ax.legend(fontsize=8)
ax.set(xlabel="training step", ylabel="loss on path tokens (100-step mean)", yscale="log", title="The maze solver's training loss")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_training_loss.png" width="420">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Does this mean the model can solve a whole maze?

<details><summary>Answer</summary>

Giving the correct token probability $1/2$ costs $-\log(1/2) \approx 0.693$ nats. The last 200 batches average 0.055. But every prediction saw a **correct prefix** from BFS.
At test time a single wrong turn could lead to a prefix the solver has never seen in training.

</details>

## Summary of 1️⃣

- A maze is a set of passages; breadth-first search gives the optimal path that all of our scoring uses, and loops give a maze more than one route.
- The model reads the maze as an adjacency list, then the question, and writes the path. Only the answer is trained.
- Over the last 200 batches the loss averaged 0.055 nats per path token. What happens when the solver has to supply its own prefix?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Behaviour
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A plausible path can still be wrong

What happens when the solver has to live with its own mistakes? Imagine three outputs for the same maze.

1. every move is legal, but the path wanders in a loop;
2. the path reaches the goal, but takes four extra steps;
3. the path reaches the goal in exactly the BFS distance.

A drawn line that merely looks like a route supports none of these claims. So we score three things separately: **legal** (the path starts at the origin and every step crosses a real passage), **reaches the goal**, and
**optimal** (legal, reaches the goal, and has the BFS length). We decode greedily, one token at a time, feeding each choice back in.

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `rollout_model`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

`rollout_model(model, puzzles, constrain, max_steps, patch, batch)` decodes a path for each puzzle, a batch at a time.
`batch` is a pair `(tokens, prefix_len)` when we want to write the lists ourselves (Part 4 does). When it's `None`, tokenise with `batch_tokens(puzzles, seed=5, with_path=False)`.
Keep a buffer `seq` of shape `[batch, MAX_LEN]` (padded with `PAD`). At each step, run the model on `seq[:, :longest]`, take the logits at position `pos - 1` of each row (`pos` is where its next token goes), pick the argmax, write it at `pos`, and advance. A row stops at `PATH_END`.
Return, for each puzzle, the list of tokens produced before `PATH_END` (the cells of its path).

With `constrain=True`, we want to know whether the model's *ranking* contains a good path when the environment supplies legality. Allow only the origin for the first prediction.
After that, allow every neighbour of the last cell. If that cell is the target, **also** allow `PATH_END`. The model can still choose to walk away.

Pass `patch=patch` to the model at **every step** so that Part 4 can change activations during decoding. Stop a row when it emits `PATH_END` or when it has made `max_steps` predictions, whichever comes first.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def rollout_model(model, puzzles, constrain=False, max_steps=40, patch=None, batch=None):
    """Greedy decoding. Returns one list of generated path tokens (before PATH_END) per puzzle."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    x, prefix_len = batch if batch is not None else batch_tokens(puzzles, seed=5, with_path=False)
    n = len(puzzles)
    seq = t.full((n, MAX_LEN), PAD, dtype=t.long, device=device)
    seq[:, : x.shape[1]] = x.to(device)
    pos = prefix_len.to(device).clone()
    rows = t.arange(n, device=device)
    done = [False] * n
    paths: list[list[int]] = [[] for _ in puzzles]
    for _ in range(max_steps):
        logits = model(seq[:, : int(pos.max()) + 1], patch=patch)[rows, pos - 1]
        if constrain:
            allowed = t.zeros(n, VOCAB, dtype=t.bool)
            for i, puzzle in enumerate(puzzles):
                if not paths[i]:
                    allowed[i, puzzle.origin] = True
                else:
                    allowed[i, puzzle.maze.neighbours(paths[i][-1])] = True
                    if paths[i][-1] == puzzle.target:
                        allowed[i, PATH_END] = True
            logits = logits.masked_fill(~allowed.to(device), float("-inf"))
        nxt = logits.argmax(-1)
        for i, token in enumerate(nxt.tolist()):
            if not done[i] and token != PATH_END:
                paths[i].append(token)
            done[i] = done[i] or token == PATH_END
        seq[rows, pos] = nxt
        pos = pos + 1
        if all(done):
            break
    return paths
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_rollout_model(rollout_model)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Each step re-runs the model on the whole prefix, which is fine at this size. The logits for the next token are `model(seq[:, :longest])[rows, pos - 1]`, where `rows = arange(batch)`.
Keep one `done` flag per row, so rows that have written `PATH_END` stop collecting tokens.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `score_rollouts`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`score_rollouts(paths, puzzles)` returns a dict with the share of puzzles whose path is `"legal"`, `"reach"` (legal and ends on the target) and `"optimal"` (legal, ends on the target, and has exactly the BFS number of steps).
A path is legal if it is nonempty, starts at the origin, every token is a cell (`0 <= token < N_CELLS`) and every consecutive pair is a passage of `puzzle.maze`. Judge each path against its own puzzle's maze.

An empty prediction `[]` counts as a failed attempt. A missing prediction would leave a puzzle unscored. Raise `ValueError` if there are no puzzles or if you don't have exactly one path per puzzle.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def score_rollouts(paths: list[list[int]], puzzles: list[Puzzle]) -> dict[str, float]:
    """The shares of legal, goal-reaching and optimal paths."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not puzzles or len(paths) != len(puzzles):
        raise ValueError("Provide at least one puzzle and exactly one path per puzzle.")
    legal = reach = optimal = 0
    for path, puzzle in zip(paths, puzzles):
        ok = len(path) > 0 and path[0] == puzzle.origin and all(0 <= c < N_CELLS for c in path)
        ok = ok and all(b in puzzle.maze.neighbours(a) for a, b in zip(path, path[1:]))
        reaches = ok and path[-1] == puzzle.target
        legal += ok
        reach += reaches
        optimal += reaches and len(path) == len(bfs_shortest_path(puzzle.maze, puzzle.origin, puzzle.target))
    n = len(puzzles)
    return {"legal": legal / n, "reach": reach / n, "optimal": optimal / n}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_score_rollouts(score_rollouts)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Count the three nested conditions in one loop: `legal`, then `legal and ends on target`, then that and `len(path) == len(bfs_shortest_path(...))` (a path with k steps has k + 1 cells).

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - show the solver the wrong maze

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Suppose we show the model maze B and score its route on maze A. A low score could mean it followed B faithfully. It could also mean the swap just broke the model. What's the missing comparison?

Implement `compare_maze_lists(model, puzzles)` on a nonempty batch of distinct mazes of the same grid size.

1. Group row indices by number of passages. Within each group, give each row the **next** row's maze in input order, wrapping around. Keep the row's own origin and target.
   Raise `ValueError` if a group has only one maze because it would be its own control.
2. Run `rollout_model` once on the original batch and once on the swapped batch in the original row order. Use unconstrained decoding throughout.
3. Return three dictionaries from `score_rollouts`, in order. Score the original paths on the originals, the swapped paths on the originals and **the same swapped paths** on the mazes the model actually saw.

For example, with passage counts `[40, 42, 40, 42, 40]` the donor indices should be `[2, 3, 4, 1, 0]`. Why match the counts as well as the grid size?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def compare_maze_lists(model, puzzles: list[Puzzle]) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Score normal paths, swapped paths on the original maze, then swapped paths on the shown maze."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    by_size = {}
    for i, puzzle in enumerate(puzzles):
        by_size.setdefault(len(puzzle.maze.edges), []).append(i)
    swapped = puzzles.copy()
    for group in by_size.values():
        if len(group) < 2:
            raise ValueError("Each passage count needs at least two mazes for the swap.")
        for k, i in enumerate(group):
            donor = puzzles[group[(k + 1) % len(group)]]
            swapped[i] = Puzzle(donor.maze, puzzles[i].origin, puzzles[i].target)

    original_paths = rollout_model(model, puzzles)
    wrong_paths = rollout_model(model, swapped)
    return (
        score_rollouts(original_paths, puzzles),
        score_rollouts(wrong_paths, puzzles),
        score_rollouts(wrong_paths, swapped),
    )
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_compare_maze_lists(compare_maze_lists)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Every extra passage pushes the origin and target two positions to the right. Our model has learned position embeddings. What else would change if you swapped lists of different lengths?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We'll also try a **wall-blind baseline** that walks straight to the target, changing the row first and then the column. On our first maze this walk starts with the illegal step `11 → 18`.
Compare it with the solver when we supply legal moves at every step.

**Make a prediction first:** after swapping lists, will the paths be legal mainly on the original mazes, mainly on the ones shown, or rarely on either?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def template_path(puzzle):
    """Wall-blind baseline: step along the row to the target's row, then along the column."""
    (r, c), (tr, tc) = divmod(puzzle.origin, GRID), divmod(puzzle.target, GRID)
    cells = [puzzle.origin]
    while r != tr:
        r += 1 if tr > r else -1
        cells.append(r * GRID + c)
    while c != tc:
        c += 1 if tc > c else -1
        cells.append(r * GRID + c)
    return cells


splits = {
    "more loops": generate_puzzles(400, seed=3, extra_edges=(12, 14), exclude=train_keys),
    "fewer loops": generate_puzzles(400, seed=4, extra_edges=(0, 1), exclude=train_keys),
    "5x5 maze": generate_puzzles(400, seed=5, size=5, extra_edges=(2, 6)),
    "7x7 maze": generate_puzzles(400, seed=6, size=7, extra_edges=(4, 9)),
}
normal, wrong_on_original, shown_ok = compare_maze_lists(model, held_puzzles)
behaviour = {"held-out mazes": normal}
for name, puzzles in splits.items():
    behaviour[name] = score_rollouts(rollout_model(model, puzzles), puzzles)
behaviour["wall-blind baseline"] = score_rollouts([template_path(p) for p in held_puzzles], held_puzzles)
behaviour["swapped (original maze)"] = wrong_on_original
behaviour["swapped (shown maze)"] = shown_ok
behaviour["constrained"] = score_rollouts(rollout_model(model, held_puzzles, constrain=True), held_puzzles)

print(f"{'':45s} {'legal':>6s} {'reach':>6s} {'optimal':>8s}")
for name, scores in behaviour.items():
    print(f"{name:45s} {scores['legal']:6.3f} {scores['reach']:6.3f} {scores['optimal']:8.3f}")

fig, ax = plt.subplots(figsize=(11, 3.8))
utils.grouped_bars(ax, [name.replace(" (", "\n(").replace(" baseline", "\nbaseline") for name in behaviour], {k: [s[k] for s in behaviour.values()] for k in ("legal", "reach", "optimal")},
                   ["#74c0fc", "#1c7ed6", "#0b2f66"], ylabel="share of paths", title="Which maze does the solver follow?")
ax.legend(loc="upper center", ncol=3, fontsize=8)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_behaviour.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Why is the second score for the swapped paths so important? And which of the three scores does a legality mask guarantee?

<details><summary>Answer</summary>

**Same paths, different judges.** Only 23 of 400 swapped paths are legal on the original maze. The walks that ignore walls manage 23. Score the *same paths* on the maze shown and 356 are legal. The list matters.
We still don't know whether the solver builds a map or looks up passages as needed.

**What the mask buys.** With the right list and no mask, 344 of 400 paths are legal, 344 reach the target and 298 are optimal. That's 46 successful detours. Constraining the decoder guarantees legality on these connected mazes.
Now 381 reach the target and 301 are optimal. The mask buys 37 more arrivals but only 3 more shortest paths.

**The shifts.** The four shifted batches contain a single successful route between them, among 1,600. The two 6×6 shifts change connectivity **and** move the question to unfamiliar positions.
Even the 5×5 mazes, whose cell tokens all occurred in training, give zero successes. The 7×7 mazes also introduce cells never seen as inputs.
We'd need a separate test to distinguish sensitivity to position from difficulty with a different graph.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- On 400 held-out mazes like the training ones, the solver produces 344 legal paths, 344 legal arrivals and 298 shortest paths.
- The wall-blind baseline and the wrong-maze control say where the competence comes from: the paths follow the adjacency list that is shown.
- The solver legally reached the goal on at most 1 of 400 mazes in each shifted batch. Changing grid size or the number of loops also changes the length of the list.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Does it know the walls?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Behaviour says the model follows the list. It doesn't say *how*: it might look up passages while it walks, or it might first build a picture of the whole maze.
In a world-model reading, we'd call the second "knowing the walls". As in [1.5.3 OthelloGPT](../../../chapter1_transformer_interp/exercises/part53_othellogpt/1.5.3_OthelloGPT_exercises.ipynb), we'll try to
**read the state of the world out of the residual stream with a linear probe**.

**What a probe is.** A probe is a small model trained to predict a label from the residual stream. If a *linear* probe succeeds on held-out mazes, the information is there in a form that a later layer could read with a single matrix.
We fit a **ridge probe** by least squares with a penalty on the weights. We can solve for the weights directly.
A good score establishes *decodability*. Whether the solver *uses* the information is a separate question, and Part 4 is about that one.
Go deeper in [0.7 Foundations Toolkit, Part 4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).

**Where to probe.** Attention is causal: when the model reaches `ADJ_END`, the token that ends the list, it has seen every passage and has not yet seen the question.
That makes it a good place to look for a summary that could support *any* query on this maze.

**What to predict.** For each of the 60 neighbouring pairs in the 6x6 grid, is there a passage (1) or a wall (0)? `edge_labels` below writes these 60 answers as a vector.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def edge_labels(maze: Maze) -> Tensor:
    """1.0 where a neighbouring pair of the 6x6 grid is an open passage, else 0.0; shape [60], in the order of GRID_EDGES."""
    return t.tensor([float(edge in maze.edges) for edge in GRID_EDGES])


@t.no_grad()
def residuals_at(model, tokens, positions, batch_size=250):
    """The residual stream after 0, 1, ..., n_layers blocks at one position per row: n_layers + 1 tensors [n_rows, d_model]."""
    out = [[] for _ in range(model.n_layers + 1)]
    for i in range(0, len(tokens), batch_size):
        _, resid, _ = model(tokens[i : i + batch_size].to(device), cache=True)
        here = positions[i : i + batch_size].to(device)
        for layer, r in enumerate(resid):
            out[layer].append(r[t.arange(len(r), device=device), here].float())
    return [t.cat(chunks) for chunks in out]

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ridge_probe_predict`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Think of one output column as a vote about one wall. An intercept alone could learn that a passage is usually open. What we want to know is whether the votes change appropriately **from maze to maze**. We'll fit all 60 votes together.

For `ridge_probe_predict`, standardise each feature using the training column's mean and sample standard deviation (PyTorch's default, plus $10^{-6}$). Append a column of ones for the intercept.
Call this $n \times (d+1)$ matrix $A$. With $k$ targets per row and a $(d+1) \times k$ matrix of weights, we minimise

$$
\|A W - Y\|_F^2 + \lambda \|W\|_F^2.
$$

Here we penalise the intercept too. Setting the gradient to zero gives $(A^\top A + \lambda I) W = A^\top Y$. Solve for $W$ and return predictions on the test rows using the **same training statistics**.
Leave the targets as supplied. For connectivity the caller will supply $-1$ for a wall and $+1$ for a passage, so a score above zero predicts open.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ridge_probe_predict(x_train: Tensor, y_train: Tensor, x_test: Tensor, lam: float = 10.0) -> Tensor:
    """Ridge regression from features to targets. x [n, d], y [n, k]; returns predictions [n_test, k]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    ones = lambda x: t.ones(len(x), 1, device=x.device, dtype=x.dtype)
    a_train = t.cat([(x_train - mean) / std, ones(x_train)], dim=1)
    a_test = t.cat([(x_test - mean) / std, ones(x_test)], dim=1)
    gram = a_train.T @ a_train + lam * t.eye(a_train.shape[1], device=x_train.device, dtype=x_train.dtype)
    weights = t.linalg.solve(gram, a_train.T @ y_train)
    return a_test @ weights
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ridge_probe_predict(ridge_probe_predict)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Compute `mean` and `std` from `x_train` only, and use them for both matrices. `t.linalg.solve(gram, rhs)` solves the normal equations without forming an inverse.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the probe. We collect the residual stream at `ADJ_END` after 0, 1, 2, 3 and 4 blocks (0 is the embeddings), for 4,000 mazes the model never trained on to fit the probe, and our 400 held-out mazes to test it.
Three lines go on the same axes:

- the **probe**;
- the **majority rule**: for each of the 60 pairs, guess whichever of open or walled was more common in the probe's training mazes (what you could do knowing the grid and nothing else about a maze);
- the **random-label control**: the same probe trained on labels shuffled between mazes.

A 6×6 tree has 35 passages among 60 possible pairs. With six extra passages, always predicting open already gets $41/60 \approx 0.68$. An independent fair coin would get 0.5 in expectation.
Shuffling whole rows keeps each pair's base rate, so why might the shuffled probe beat a coin?

**Make a prediction first:** does the best `ADJ_END` probe recover most of the gap between the majority rule and perfect accuracy, or less than half?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

probe_puzzles = generate_puzzles(4000, seed=11, exclude=train_keys)
y_probe = t.stack([edge_labels(p.maze) for p in probe_puzzles]).to(device)
y_held = t.stack([edge_labels(p.maze) for p in held_puzzles]).to(device)
x_probe, prefix_probe = batch_tokens(probe_puzzles, seed=5, with_path=False)
x_held, prefix_held = batch_tokens(held_puzzles, seed=5, with_path=False)
states_probe = residuals_at(model, x_probe, prefix_probe - 6)  # ADJ_END sits six tokens before the first path token
states_held = residuals_at(model, x_held, prefix_held - 6)


def open_accuracy(pred, y):
    return ((pred > 0) == (y > 0.5)).float().mean().item()


probe_acc = [open_accuracy(ridge_probe_predict(sp, 2 * y_probe - 1, sh), y_held) for sp, sh in zip(states_probe, states_held)]
shuffled = y_probe[t.randperm(len(y_probe), generator=t.Generator().manual_seed(0)).to(device)]
random_acc = [open_accuracy(ridge_probe_predict(sp, 2 * shuffled - 1, sh), y_held) for sp, sh in zip(states_probe, states_held)]
prior = y_probe.mean(0) > 0.5
baseline_acc = (prior[None] == (y_held > 0.5)).float().mean().item()
best_layer = int(np.argmax(probe_acc))
print(f"The majority rule predicts open on {prior.sum().item()} of {len(prior)} pairs and scores {baseline_acc:.3f}.")
print("blocks   probe  random labels")
for layer, (a, r) in enumerate(zip(probe_acc, random_acc)):
    print(f"{layer:6d}   {a:.3f}  {r:.3f}")

fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.plot(range(5), probe_acc, "o-", color="#c1121f", label="probe")
ax.axhline(baseline_acc, color="#6c757d", ls="--", label="majority rule")
ax.plot(range(5), random_acc, "s:", color="#adb5bd", label="random labels")
ax.set(xlabel="residual stream after this many blocks (0 = embeddings)", ylabel="accuracy on held-out mazes", ylim=(0.5, 1.0), xticks=range(5),
       title="Is each passage open? Probe at ADJ_END")
ax.legend(fontsize=8)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_probe_by_layer.png" width="440">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
How much lower was the best probe's error rate than the majority rule's? Could a good score at layer 0 mean the model had already read this maze?

<details><summary>Answer</summary>

The majority rule says "open" on all 60 pairs and scores 0.684. The layer-0 probe scores the same: at the embeddings, `ADJ_END` is a fixed token plus a position.
The position reveals the *number* of passages, but two equally long lists give identical states whichever passages are open.

At layers 1 to 4, accuracy reaches 0.776, 0.816, 0.808 and 0.789. At the peak the error rate falls by $(0.816-0.684)/(1-0.684) \approx 42\%$. With shuffled labels, accuracy never gets above 0.684.

That looks like a map with some smudges. In OthelloGPT we'd now start editing it. Let's first try to be our own toughest critic.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is it a map or a tally?

Look at the list again: `11 10`, `12 11`, ... Imagine a very lazy reader. It forgets which numbers stood side by side and only keeps a **tally**: how often did each cell's number come up?
In a real list, cell 11 comes up once for each of its passages. That's one count per cell (49 columns in our code, because the vocabulary also covers 7×7 mazes; 36 of them matter here), and not a single one says which cells are connected.

If a tally like this could score as well as our probe, the probe's score wouldn't be evidence for a map.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `count_cells`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

`count_cells(tokens)` takes a padded batch of token rows `[n, seq]` and returns a float tensor `[n, N_CELLS]`: how often each cell's token appears **in the passage list**, that is, before `ADJ_END`.
The question repeats the origin and the target, so don't count anything after `ADJ_END`.

Below, we'll give these counts to the *same* ridge probe, with the same mazes and labels. We'll also probe a transformer with random weights that has never been trained.

**Make a prediction first:** the majority rule scores 0.68 and the solver's best probe is the peak you just saw. Where does the tally land: near the majority rule, somewhere between the two, or above the solver?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def count_cells(tokens: Tensor) -> Tensor:
    """How often each cell appears in the passage list (before ADJ_END). tokens [n, seq] -> [n, N_CELLS]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    in_list = (tokens == ADJ_END).cumsum(1) == 0
    return t.stack([((tokens == cell) & in_list).sum(1) for cell in range(N_CELLS)], dim=1).float()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_count_cells(count_cells)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

How could a cumulative sum over `tokens == ADJ_END` tell you which positions come before it?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tally_probe, tally_held = count_cells(x_probe).to(device), count_cells(x_held).to(device)
tally_acc = open_accuracy(ridge_probe_predict(tally_probe, 2 * y_probe - 1, tally_held), y_held)

t.manual_seed(100)
untrained = MazeTransformer().to(device).eval()
untrained_probe = residuals_at(untrained, x_probe, prefix_probe - 6)
untrained_held = residuals_at(untrained, x_held, prefix_held - 6)
untrained_acc = [open_accuracy(ridge_probe_predict(a, 2 * y_probe - 1, b), y_held) for a, b in zip(untrained_probe, untrained_held)]

print(f"majority rule               {baseline_acc:.3f}")
print(f"untrained transformer, best {max(untrained_acc):.3f}")
print(f"trained solver, best        {max(probe_acc):.3f}")
print(f"tally of the cells          {tally_acc:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">majority rule               0.684
untrained transformer, best 0.780
trained solver, best        0.816
tally of the cells          0.887</pre>

</details>

How can 36 counts say so much about 60 walls? And what is left of our map?

<details><summary>Answer</summary>

**Counting gives walls away.** A cell in the middle that comes up once has three walls around it. One that comes up four times has none. Every passage adds one to exactly two cells, so the 60 unknowns are tied down by 36 sums.
A linear probe on the tally gets 0.887 right, *more* than the best probe on the trained solver (0.816). Even random weights reach 0.780, because untrained attention already mixes the list's tokens into something like a blurred tally.

**What is left?** So far, nothing that needs a map. The score of 0.816 can't tell us whether the solver stored walls or just a poor tally. But it doesn't show that the solver has *no* map either.
A better average for one method doesn't mean that the two know the same things. We need mazes on which a tally is useless.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Twin mazes: same numbers, different walls

Take a 2×2 square of cells with two parallel passages and two parallel walls, and give it a **quarter turn**:

```
 a - b          a   b
          →     |   |
 c - d          c   d         (a line is a passage, a gap is a wall)
```

Each of the four cells had one passage inside the square and still has one. So the tally is **exactly** the same, but four walls have changed. In the list, it takes almost nothing. Write the two passages as `a b` and `d c`,
and let their second tokens trade places: `a c` and `d b`. Same length, same tokens, same order everywhere else.

We'll call the two mazes **twins**. The code below looks for twins with one more property that Part 4 needs: after the turn, the *shortest route is a different one*. It uses only the mazes, never the model.

- `quarter_turns(maze)` lists every square that can be turned while the maze stays connected.
- `find_twins(puzzles)` keeps puzzles with exactly one shortest route before and exactly one after the turn. The **fork** is the last cell the two routes share.
  It also picks a second square in the same maze whose turn leaves the shortest route alone. That will be our control in Part 4.
- `twin_batch(twins)` writes the token rows. `a` is the original maze, `b` its twin, and `c` the maze with the control square turned instead. Each row ends with the route up to the fork.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def pair(a, b):
    return (min(a, b), max(a, b))


def count_shortest(maze, origin, target):
    """The number of different shortest routes from origin to target."""
    dist = distance_map(maze, target)
    ways = {target: 1}
    for cell in sorted(dist, key=dist.get):
        if cell != target:
            ways[cell] = sum(ways[n] for n in maze.neighbours(cell) if dist[n] == dist[cell] - 1)
    return ways.get(origin, 0)


def quarter_turns(maze):
    """Every (lost, gained, turned maze): a 2x2 square whose two parallel passages `lost` turn into `gained`, with the maze still connected."""
    out = []
    for r in range(maze.size - 1):
        for c in range(maze.size - 1):
            a, b, below_a, below_b = [(r + dr) * GRID + c + dc for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1))]
            flat, upright = ((a, b), (below_a, below_b)), ((a, below_a), (b, below_b))
            for lost, gained in ((flat, upright), (upright, flat)):
                if all(e in maze.edges for e in lost) and not any(e in maze.edges for e in gained):
                    turned = Maze(maze.size, (maze.edges - set(lost)) | set(gained))
                    if len(distance_map(turned, 0)) == maze.size**2:
                        out.append((lost, gained, turned))
    return out


@dataclass(frozen=True)
class Twin:
    puzzle: Puzzle  # maze A with its origin and target
    turned: Maze  # maze B: one square of A given a quarter turn
    lost: tuple  # the two passages only A has
    gained: tuple  # the two passages only B has
    old_path: tuple  # the shortest route in A
    new_path: tuple  # the shortest route in B
    fork: int  # old_path[fork] == new_path[fork] is the last cell the routes share
    ahead: int  # how many steps after the fork a route first meets a changed passage (0 = right at the fork)
    control: tuple  # (lost, gained, turned maze) for another square, whose turn leaves the shortest route as it was


def find_twins(puzzles, seed=0):
    """At most one Twin per puzzle, chosen by the mazes alone."""
    rng, twins = random.Random(seed), []
    for p in puzzles:
        if count_shortest(p.maze, p.origin, p.target) != 1:
            continue
        old = bfs_shortest_path(p.maze, p.origin, p.target)
        found, controls = [], []
        for lost, gained, turned in quarter_turns(p.maze):
            if count_shortest(turned, p.origin, p.target) != 1:
                continue
            new = bfs_shortest_path(turned, p.origin, p.target)
            if new == old:
                controls.append((lost, gained, turned))
                continue
            fork = next(i for i in range(len(old)) if old[i] != new[i]) - 1
            meets = [i for path, changed in ((old, lost), (new, gained)) for i, step in enumerate(zip(path, path[1:])) if pair(*step) in changed]
            found.append((turned, lost, gained, old, new, fork, min(meets) - fork))
        if found:
            twin = rng.choice(found)
            controls = [c for c in controls if not set(c[0]) & set(twin[1])]
            if controls:
                twins.append(Twin(p, *twin, rng.choice(controls)))
    return twins


def trade_places(tokens, lost, gained):
    """Turn passages `lost` into `gained` by letting two second tokens trade places. Returns the row before and after, and the two positions.
    (If needed, the second passage is first written the other way round, in both rows.)"""
    before = list(tokens)
    slot = {pair(before[2 * k], before[2 * k + 1]): 2 * k for k in range(before.index(ADJ_END) // 2)}
    s, u = slot[lost[0]], slot[lost[1]]
    if pair(before[s], before[u + 1]) not in gained:
        before[u], before[u + 1] = before[u + 1], before[u]
    after = list(before)
    after[s + 1], after[u + 1] = before[u + 1], before[s + 1]
    return before, after, (s + 1, u + 1)


def twin_batch(twins, seed=5):
    """Token rows and the positions we need, as a dict. Each row holds the list, the question and the route up to the fork."""
    rows = {"a": [], "b": [], "c": []}
    traded, elsewhere, prefix = [], [], []
    for i, twin in enumerate(twins):
        tokens, prefix_len = tokenize_maze_adjacency(twin.puzzle, seed * 10_007 + i, with_path=False)
        tokens, _, _ = trade_places(tokens, *twin.control[:2])
        a, b, here = trade_places(tokens, twin.lost, twin.gained)
        _, c, there = trade_places(a, *twin.control[:2])
        for name, row in zip("abc", (a, b, c)):
            rows[name].append(row + list(twin.old_path[: twin.fork + 1]))
        traded.append(here)
        elsewhere.append(there)
        prefix.append(prefix_len)
    longest = max(len(r) for r in rows["a"])
    out = {name: t.tensor([r + [PAD] * (longest - len(r)) for r in rs], device=device) for name, rs in rows.items()}
    to = lambda values: t.tensor(values, device=device)
    prefix = to(prefix)
    return out | {
        "prefix": prefix,  # the index of the first path token
        "traded": to(traded),  # [n, 2], the two tokens that differ between a and b
        "elsewhere": to(elsewhere),  # [n, 2], the two tokens that differ between a and c
        "end": prefix[:, None] - 6,  # [n, 1], ADJ_END
        "goal": prefix[:, None] - 2,  # [n, 1], the target's cell token in the question
        "fork": prefix + to([w.fork for w in twins]),  # the position of the fork cell, which predicts the next step
        "old": to([w.old_path[w.fork + 1] for w in twins]),  # the exit the shortest route in A takes
        "new": to([w.new_path[w.fork + 1] for w in twins]),  # the exit the shortest route in B takes
        "lost": to([[EDGE_INDEX[e] for e in w.lost] for w in twins]),
        "gained": to([[EDGE_INDEX[e] for e in w.gained] for w in twins]),
        "near": to([w.ahead == 0 for w in twins]),
    }

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

all_twins = find_twins(generate_puzzles(7500, seed=12, exclude=train_keys))
twins = [w for w in all_twins if w.ahead == 0][:200] + [w for w in all_twins if w.ahead >= 1][:200]
b = twin_batch(twins)
print(f"{len(all_twins)} twins found; we keep {sum(w.ahead == 0 for w in twins)} that change right at the fork and {sum(w.ahead >= 1 for w in twins)} that change further on.")
print("Same tally in a, b and c:", t.equal(count_cells(b["a"]), count_cells(b["b"])) and t.equal(count_cells(b["a"]), count_cells(b["c"])))
print("Tokens that differ between a and b, per row:", sorted(set((b["a"] != b["b"]).sum(1).tolist())))

show = next(w for w in twins if w.ahead == 1)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), constrained_layout=True)
for ax, maze, path, title in zip(axes, (show.puzzle.maze, show.turned), (show.old_path, show.new_path), ("Maze A and its shortest route", "Its twin, maze B")):
    utils.plot_maze(ax, maze, path=path, origin=show.puzzle.origin, target=show.puzzle.target, title=title, fork=show.old_path[show.fork], square=show.lost)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_twins.png" width="560">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The shaded square has been turned and the ring marks the fork. Same origin, same target, same counts. Now we can ask who can tell the twins apart.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `twin_accuracy`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

You have a probe's 60 scores for maze A and its 60 scores for maze B (high means open). Only four pairs of cells differ: A has the two `lost` passages, B has the two `gained` ones.

Boil each row of scores down to one number: the evidence that we're looking at maze A. Add up the scores of the two `lost` passages and subtract those of the two `gained` ones.
A pair of twins is told apart correctly if A's row gives **more** evidence for A than B's row does. A tie is a coin flip, so it counts one half. Because of rounding, call it a tie when the two numbers differ by less than $10^{-4}$.

Return the share of twins told apart, as a float.

- `scores_a`, `scores_b`: `[n, 60]`
- `lost`, `gained`: `[n, 2]`, indices into the 60 columns

Before you run it: what must the tally score here, and what would random scores get?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def twin_accuracy(scores_a: Tensor, scores_b: Tensor, lost: Tensor, gained: Tensor) -> float:
    """Share of twin pairs in which maze A's scores favour A more than maze B's scores do. Ties count one half."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    evidence = lambda scores: scores.gather(1, lost).sum(1) - scores.gather(1, gained).sum(1)
    difference = evidence(scores_a) - evidence(scores_b)
    tie = difference.abs() < 1e-4
    return (((difference > 0) & ~tie).float() + 0.5 * tie.float()).mean().item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_twin_accuracy(twin_accuracy)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Each row needs its own four columns. Which tensor method picks different columns in different rows?

</details>

**Make a prediction first:** the tally won the first contest. On twins, will the trained solver's probe be near 0.5 like the tally, a little above, or close to 1? And the untrained transformer?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def twin_scores(states_fit, states_a, states_b):
    """twin_accuracy of a ridge probe fitted on the 4,000 probe mazes."""
    pred_a, pred_b = ridge_probe_predict(states_fit, 2 * y_probe - 1, t.cat([states_a, states_b])).chunk(2)
    return twin_accuracy(pred_a, pred_b, b["lost"], b["gained"])


end = b["end"][:, 0]
solver_a, solver_b = residuals_at(model, b["a"], end), residuals_at(model, b["b"], end)
untrained_a, untrained_b = residuals_at(untrained, b["a"], end), residuals_at(untrained, b["b"], end)
probe_twin = [twin_scores(*s) for s in zip(states_probe, solver_a, solver_b)]
untrained_twin = [twin_scores(*s) for s in zip(untrained_probe, untrained_a, untrained_b)]
tally_twin = twin_scores(tally_probe, count_cells(b["a"]), count_cells(b["b"]))
print(f"told apart, by number of blocks:  trained {[round(v, 3) for v in probe_twin]}")
print(f"                                untrained {[round(v, 3) for v in untrained_twin]}")
print(f"tally {tally_twin:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), constrained_layout=True)
for ax, solver, blank, tally, title, ylabel in (
    (axes[0], probe_acc, untrained_acc, tally_acc, "Contest 1: all 60 walls", "accuracy on held-out mazes"),
    (axes[1], probe_twin, untrained_twin, tally_twin, "Contest 2: twins with the same tally", "share of twins told apart"),
):
    ax.plot(range(5), solver, "o-", color="#c1121f", label="probe on the trained solver")
    ax.plot(range(5), blank, "s-", color="#868e96", label="probe on an untrained transformer")
    ax.axhline(tally, color="#1c7ed6", lw=2, label="probe on the tally")
    ax.set(xlabel="blocks before ADJ_END is read", ylabel=ylabel, title=title, ylim=(0.4, 1.03), xticks=range(5))
axes[0].axhline(baseline_acc, color="#212529", ls=":", label="majority rule")
axes[1].axhline(0.5, color="#212529", ls=":", label="coin flip")
for ax in axes:
    ax.legend(fontsize=8, loc="upper left" if ax is axes[0] else "center right")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_tally_vs_twins.png" width="860">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Which of the two contests would you use to answer "does it know the walls?", and what does each one leave out?

<details><summary>Answer</summary>

The left panel asks how many walls you'd get right on average. Counting wins it: 0.887 against 0.816. The right panel asks about the one thing a tally can't have, namely *which* cells were paired.
There the tally is stuck at 0.5 by construction (its two rows are identical, so every pair is a tie), the untrained transformer stays between 0.48 and 0.52, and the trained solver reaches 99.8%.

Look at *when* it happens. After one block the solver's probe is still at chance, after two it's nearly perfect. What might the first block have to do before the second can bring walls to `ADJ_END`? Keep that question in mind.

So the solver does store walls at `ADJ_END`. Training put something there that isn't in the counts. The average score alone would have led us astray twice: first it looked like a map because we compared it with a weak baseline, then it
looked like a tally because we compared it with a strong one.

What's left out? The twin test compares two mazes with each other. It doesn't say that each single wall is read correctly; the left panel shows that about one in five is not. And neither panel says that the solver *uses* what we read.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- A ridge probe at `ADJ_END` reads 0.816 of the walls. That beats the majority rule (0.684), but a plain tally of the cells reads 0.887.
- Twin mazes have the same tally and different walls. The probe on the trained solver tells 99.8% of them apart; the tally and an untrained transformer are at chance.
- So the walls are written at the end of the list. Does anybody read them there?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Who reads the walls?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We have found a place where the walls are written down. If the solver plans its route from there, we should be able to change its mind by changing what's written.

The twins are made for this. Their rows differ in two tokens, yet the right move at the **fork** is different: in maze A the shortest route takes the *old* exit, in maze B the *new* one. We feed the solver the same route up to the fork and measure

$$
\text{margin} = \text{logit(new exit)} - \text{logit(old exit)}
$$

at the fork cell. Below zero, the solver prefers maze A's exit. Above zero, it prefers maze B's.

We'll run maze A and change the solver's *activations*, never its input. Each of our three stories from the introduction makes a different forecast:

- **It just heads for the exit.** Then A and B get the same margin in the first place.
- **It draws a map, then plans from it.** Then changing the map at `ADJ_END` moves the margin.
- **It looks passages up as it walks.** Then only changing the passages' own tokens moves the margin.

Before we can test this, we need two tools: one that rewrites what a *probe* reads, and one that swaps in the *whole* state from another run.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `probe_edit`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Think of a probe score as a coordinate along a direction. Suppose $w=(2,0)$ and $b=1$. At $x=(1,3)$, the score $s(x)=w^\top x+b$ is 3. To reach a score of $-1$ with as little movement as possible, we'd move to $(-1,3)$.
Changing the second coordinate would cost distance without affecting the score.

A quarter turn changes **four** walls, so we want to set $k=4$ scores at once. The four directions aren't perpendicular: if we fix one score after the other, each step spoils the last one. So solve for them together.
For each row, find the *smallest* shift $\delta$ with

$$
W \delta = \text{target} - (W x + b),
$$

where $W$ is `[k, d]` with one probe direction per line. Return $x+\delta$ without changing `x` in place. Shapes: `x [n, d]`, `W [n, k, d]`, `b [n, k]`, `target [n, k]`. You can assume that the $k$ directions of a row are linearly independent.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def probe_edit(x: Tensor, W: Tensor, b: Tensor, target: Tensor) -> Tensor:
    """Move each row of x by the smallest step after which its k probe scores W x + b equal `target`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    missing = target - ((W @ x[:, :, None])[:, :, 0] + b)
    coefficients = t.linalg.solve(W @ W.transpose(1, 2), missing[:, :, None])
    return x + (W.transpose(1, 2) @ coefficients)[:, :, 0]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_probe_edit(probe_edit)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

A part of $\delta$ that is perpendicular to all $k$ directions changes no score, so the smallest step is a mix of the directions: $\delta = W^\top c$. Put that into the equation. What system do you have to solve for $c$?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `swap_patch`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Whatever a probe edit does, a critic can say: "you pushed in the wrong direction". So let's also have an edit without any direction to get wrong. Run the donor maze, and copy its **whole residual state** at some positions into the run on maze A.
This is activation patching, as in [1.4.1](../../../chapter1_transformer_interp/exercises/part41_indirect_object_identification/1.4.1_Indirect_Object_Identification_exercises.ipynb).

`swap_patch(model, donor_tokens, positions, layers)` returns a dictionary for our model's `patch` argument, with one function per entry in `layers`. The function for `layer` takes the residual stream `x [n, seq, d_model]` after that many blocks
and returns a copy in which row `i` has the donor's state (after the same number of blocks) at `positions[i]`, a row of one or more indices.

Later we'll let the solver write whole routes with your patch in place, so `x` may be longer than the donor row. Touch only the given positions.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def swap_patch(model, donor_tokens: Tensor, positions: Tensor, layers) -> dict:
    """A patch {layer: fn} that copies the donor run's residual stream at positions [n, n_positions] into the current run."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    _, donor, _ = model(donor_tokens, cache=True)
    rows = t.arange(len(donor_tokens), device=donor_tokens.device)[:, None]

    def copy_from(layer):
        def fn(x):
            x = x.clone()
            x[rows, positions] = donor[layer][rows, positions]
            return x

        return fn

    return {layer: copy_from(layer) for layer in layers}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_swap_patch(swap_patch)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`x[rows, positions]` with `rows` of shape `[n, 1]` picks `positions[i]` in row `i`.

If every function in your dictionary behaves as if it belonged to the *last* layer: when does Python look up the loop variable, when you define the function or when the model calls it?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - who changes the solver's mind?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-30 minutes on this exercise.
> ```

This is the experiment the whole lesson has been building up to. `compare_edits(model, batch, weights)` returns six patches in a dictionary. The keys are the names of the conditions, and each value is a pair `(tokens, patch)` that we can hand to the model:

| name | the solver reads | what we change inside |
|---|---|---|
| `"maze A"` | `batch["a"]` | nothing (`{}`) |
| `"ADJ_END: probe says B"` | `batch["a"]` | at `ADJ_END`, the four probe scores: $-1$ for the `lost` passages, $+1$ for the `gained` ones |
| `"ADJ_END: whole state of B"` | `batch["a"]` | at `ADJ_END`, everything the twin's run has there |
| `"traded tokens: state of B"` | `batch["a"]` | the same swap, at the two traded tokens |
| `"other square: state of C"` | `batch["a"]` | the control: a swap of the same kind and size, for the square that doesn't matter |
| `"maze B"` | `batch["b"]` | nothing |

Make every edit after **each** block, 1 to `model.n_layers`. This way nobody can say we picked the wrong layer. (Why not at layer 0 as well? For the traded tokens, that would simply hand the solver maze B.)

For the probe edit, `weights[layer] = (W, b)` holds all 60 probes at that layer: `W [60, d_model]` and `b [60]`. Pick the four that belong to each row, in the order `lost`, then `gained`. The edit has to act on the residual stream *as it is when it arrives*.
Which maze's run does the control's donor come from, and which positions do you swap?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def compare_edits(model, batch: dict, weights: list) -> dict:
    """The six conditions as {name: (tokens, patch)}."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    layers = range(1, model.n_layers + 1)
    rows = t.arange(len(batch["a"]), device=batch["a"].device)
    walls = t.cat([batch["lost"], batch["gained"]], dim=1)
    target = t.tensor([-1.0, -1.0, 1.0, 1.0], device=walls.device).expand(len(walls), 4)

    def say_b(layer):
        W, bias = weights[layer]

        def fn(x):
            x = x.clone()
            x[rows, batch["end"][:, 0]] = probe_edit(x[rows, batch["end"][:, 0]], W[walls], bias[walls], target)
            return x

        return fn

    return {
        "maze A": (batch["a"], {}),
        "ADJ_END: probe says B": (batch["a"], {layer: say_b(layer) for layer in layers}),
        "ADJ_END: whole state of B": (batch["a"], swap_patch(model, batch["b"], batch["end"], layers)),
        "traded tokens: state of B": (batch["a"], swap_patch(model, batch["b"], batch["traded"], layers)),
        "other square: state of C": (batch["a"], swap_patch(model, batch["c"], batch["elsewhere"], layers)),
        "maze B": (batch["b"], {}),
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_compare_edits(compare_edits)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Four of the six are one line each. For the probe edit, write a function that makes the patch for *one* layer and call it once per layer. If `walls` has shape `[n, 4]`, what's the shape of `W[walls]`?

</details>

The next cell runs your six conditions on all 400 twins. For half of them, a changed passage touches the fork itself ("near"). For the other half both exits are open in both mazes, and the first change is at least one step further on ("far").
We also let the solver write the whole route from the start in each condition.

**Make a prediction first:** in maze A, the solver mostly takes the old exit. In what share of the twins will it take the *new* exit after each of the four edits?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# the probes' weights: a ridge probe is affine in its input, so its output at 0 is the bias and at each unit vector (minus the bias) a weight
probe_weights = []
for states in states_probe:
    corners = t.cat([t.zeros(1, states.shape[1], device=device), t.eye(states.shape[1], device=device)])
    out = ridge_probe_predict(states, 2 * y_probe - 1, corners)
    probe_weights.append(((out[1:] - out[0]).T, out[0]))


@t.no_grad()
def at_the_fork(model, tokens, patch, batch):
    """The margin [n] and the token the solver ranks first [n], both at the fork."""
    rows = t.arange(len(tokens), device=tokens.device)
    logits = model(tokens, patch=patch)[rows, batch["fork"]]
    return logits[rows, batch["new"]] - logits[rows, batch["old"]], logits.argmax(-1)


def interval(top, bottom=None, n_boot=2000):
    """mean(top), or mean(top) / mean(bottom), with a 95% bootstrap interval from resampling the twins."""
    top = top.cpu().numpy()
    bottom = np.ones_like(top) if bottom is None else bottom.cpu().numpy()
    rows = np.random.default_rng(0).integers(0, len(top), (n_boot, len(top)))
    ratios = top[rows].mean(1) / bottom[rows].mean(1)
    return top.mean() / bottom.mean(), *np.quantile(ratios, [0.025, 0.975])


conditions = compare_edits(model, b, probe_weights)
margins, choices, routes = {}, {}, {}
for name, (tokens, patch) in conditions.items():
    margins[name], choices[name] = at_the_fork(model, tokens, patch, b)
    prompt = tokens.masked_fill(t.arange(tokens.shape[1], device=device)[None] >= b["prefix"][:, None], PAD)
    routes[name] = rollout_model(model, [w.puzzle for w in twins], patch=patch, batch=(prompt, b["prefix"]))

near = b["near"]
print(f"{len(twins)} pairs of twins, 95% intervals in brackets")
print(f"{'':27s} takes the new exit                       | share of the way from A's margin to B's  | writes B's")
print(f"{'':27s} near               far                 | near                far                  | shortest route")
for name in conditions:
    took_new = (choices[name] == b["new"]).float()
    exits = ["{:.2f} [{:.2f}, {:.2f}]".format(*interval(took_new[half])) for half in (near, ~near)]
    moved, whole_way = margins[name] - margins["maze A"], margins["maze B"] - margins["maze A"]
    shares = ["{:.3f} [{:.3f}, {:.3f}]".format(*interval(moved[half], whole_way[half])) for half in (near, ~near)]
    route = np.mean([tuple(r) == w.new_path for r, w in zip(routes[name], twins)])
    print(f"{name:27s} {exits[0]:18s} {exits[1]:19s} | {shares[0]:19s} {shares[1]:20s} | {route:.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">400 pairs of twins, 95% intervals in brackets
                            takes the new exit                       | share of the way from A's margin to B's  | writes B's
                            near               far                 | near                far                  | shortest route
maze A                      0.01 [0.00, 0.04]  0.32 [0.25, 0.38]   | 0.000 [0.000, 0.000] 0.000 [0.000, 0.000] | 0.02
ADJ_END: probe says B       0.01 [0.00, 0.04]  0.32 [0.25, 0.38]   | 0.000 [-0.000, 0.001] 0.002 [-0.001, 0.005] | 0.02
ADJ_END: whole state of B   0.01 [0.00, 0.04]  0.32 [0.26, 0.40]   | 0.001 [-0.000, 0.002] 0.008 [-0.001, 0.018] | 0.02
traded tokens: state of B   0.87 [0.81, 0.91]  0.55 [0.48, 0.62]   | 1.000 [0.999, 1.001] 0.999 [0.995, 1.004] | 0.56
other square: state of C    0.01 [0.00, 0.04]  0.31 [0.25, 0.38]   | 0.004 [-0.005, 0.016] -0.098 [-0.181, -0.033] | 0.02
maze B                      0.87 [0.81, 0.91]  0.54 [0.47, 0.61]   | 1.000 [1.000, 1.000] 1.000 [1.000, 1.000] | 0.55</pre>

</details>

Now the picture. On top, one pair of twins and the routes the solver writes. The ring marks the fork, and the shaded square is the one we turned. Below, one dot per pair of twins.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

panels = ["maze A", "ADJ_END: whole state of B", "traded tokens: state of B", "maze B"]
# the first twin that the solver gets right in both mazes (chosen without looking at the edits)
example = next(i for i, w in enumerate(twins) if tuple(routes["maze A"][i]) == w.old_path and tuple(routes["maze B"][i]) == w.new_path and w.fork >= 1)
w = twins[example]

fig = plt.figure(figsize=(12, 8.2), constrained_layout=True)
grid = fig.add_gridspec(2, 4, height_ratios=(1, 1.35))
for k, name in enumerate(panels):
    ax = fig.add_subplot(grid[0, k])
    maze = w.turned if name == "maze B" else w.puzzle.maze
    utils.plot_maze(ax, maze, path=routes[name][example], origin=w.puzzle.origin, target=w.puzzle.target, title=name, fork=w.old_path[w.fork], square=w.lost)
ax = fig.add_subplot(grid[1, :])
rng = np.random.default_rng(0)
for k, name in enumerate(conditions):
    for half, shift, color, label in ((near, -0.18, "#1c7ed6", "near: the change touches the fork"), (~near, 0.18, "#f08c00", "far: the change comes later")):
        values = margins[name][half].cpu().numpy()
        ax.scatter(k + shift + rng.uniform(-0.11, 0.11, len(values)), values, s=9, alpha=0.45, color=color, lw=0, label=label if k == 0 else None)
        ax.plot([k + shift - 0.14, k + shift + 0.14], [values.mean()] * 2, color="black", lw=2.5)
        ax.text(k + shift, 19.5, f"{(choices[name] == b['new'])[half].float().mean().item():.0%}", ha="center", color=color, fontsize=12, weight="bold")
ax.text(-0.52, 19.5, "takes the\nnew exit:", ha="right", va="center", fontsize=9)
ax.axhline(0, color="#212529", lw=1)
ax.set_xticks(range(len(conditions)), [name.replace(": ", ":\n") for name in conditions])
ax.set(ylabel="← old exit      margin (logits)      new exit →", ylim=(-19, 22), xlim=(-0.5, 5.5), yticks=range(-15, 16, 5), title="What moves the solver at the fork? One dot per pair of twins, black bar = mean")
ax.legend(loc="lower right", fontsize=9, markerscale=2)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_signature_result.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
At `ADJ_END`, the probe told 99.8% of the twins apart. What happened when we put the twin's whole state there? And which of the three stories is left?

<details><summary>Answer</summary>

**Next to nothing happened.** With B's whole state at `ADJ_END`, after every block, the solver takes the new exit in 1% of the near twins and 32% of the far ones, just as in plain maze A. The margin moves by 0.001 and 0.008 of the way to maze B,
and the intervals leave no room for more than about 2%. The probe edit does no better. And this can't be a matter of the wrong direction or the wrong layer, because we replaced *everything* that position holds at every depth.

**The traded tokens change its mind.** Swap the state there and the solver behaves as if it were in maze B: 87% and 55%. Look at the third maze on top. The solver still reads maze A, and walks straight through a wall of it.
We should be honest about this one: it's our positive control more than a discovery. Before the first block, the two rows differ only in these two tokens, so the news has to start there. How long it stays there is another matter, and we'll measure it below.

**The control doesn't move towards B.** Turning another square in the same way gives 1% and 31%. For far twins the margin even goes a little the *other* way (−0.098). One possible reason: in some mazes the other square lies on the way behind the new exit, and turning it can make that way longer. We haven't tested whether that's what moves the solver.

So the solver isn't blind to walls (the first story), and it doesn't consult the map at the end of the list (the second). It stores the walls at `ADJ_END`, a probe can read them there, and at this fork hardly anybody looks. Decodable isn't the same as used.
That speaks for the third story, looking things up, although a map could still sit somewhere else. So does the fork cell really fetch everything from the list itself?

Two more things to notice. The solver is far from perfect on far twins: even in maze B itself, it takes the right exit in only 54% of them, which is hard to tell from a coin flip between the two exits. So far twins show us what *moves* the solver, not how a good planner works. And "hardly anybody looks" is a claim about these twins at this fork. We'll come back to its limits below.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Follow the wall through the network

The traded tokens change the solver's mind. But the fork cell is many positions later, and within one block, attention makes only one hop from token to token. How does the news travel from the list to the fork?

We can watch it by swapping one place and **one** depth at a time. If we swap in B's state at some position after two blocks and the margin moves, then after two blocks that position holds news about the turned square that later blocks go on to use.
We'll express the effect as a share of the way from A's mean margin to B's: 0 means nothing happened, 1 means it's as good as running maze B.

**Make a prediction first:** we give you eight rows of positions. After one block, which row will be bright? And after two or three blocks, will the *near* and the *far* twins light up the same rows?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def patch_map(model, batch, half):
    """Share of the A-to-B change in mean margin when one group of positions gets B's state after 0..n_layers blocks: [groups, layers]."""
    prefix = batch["prefix"][:, None]
    seq = t.arange(batch["a"].shape[1], device=device)[None]
    traded = (seq[..., None] == batch["traded"][:, None, :]).any(-1)
    masks = {
        "the two traded tokens": traded,
        "the rest of the list": (seq < prefix - 6) & ~traded,
        "ADJ_END": seq == prefix - 6,
        "ORIGIN, o, TARGET": (seq >= prefix - 5) & (seq <= prefix - 3),
        "the goal's token g": seq == prefix - 2,
        "PATH_START": seq == prefix - 1,
        "the route before the fork": (seq >= prefix) & (seq < batch["fork"][:, None]),
        "the fork cell": seq == batch["fork"][:, None],
    }
    low, high = (at_the_fork(model, batch[k], {}, batch)[0][half].mean() for k in "ab")
    with t.no_grad():
        donor = model(batch["b"], cache=True)[1]
    out = np.zeros((len(masks), model.n_layers + 1))
    for i, mask in enumerate(masks.values()):
        for layer in range(model.n_layers + 1):
            patch = {layer: lambda x: t.where(mask[..., None], donor[layer], x)}
            out[i, layer] = (at_the_fork(model, batch["a"], patch, batch)[0][half].mean() - low) / (high - low)
    return list(masks), out


def draw_maps(model, title=""):
    """The near and the far map of one solver, side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True, constrained_layout=True)
    out = []
    for ax, half, name in zip(axes, (near, ~near), ("Near: the change touches the fork", "Far: the change comes at least one step later")):
        places, values = patch_map(model, b, half)
        out.append(values)
        image = ax.imshow(values, cmap="Reds", vmin=0, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(values):
            ax.text(j, i, f"{abs(v) if abs(v) < 0.005 else v:.2f}", ha="center", va="center", fontsize=9, color="white" if v > 0.6 else "black")
        ax.set(title=name, xlabel="B's state swapped in after this many blocks", xticks=range(model.n_layers + 1), yticks=range(len(places)), yticklabels=places)
        ax.grid(False)
    fig.colorbar(image, ax=axes, label="share of the change from A to B")
    fig.suptitle(title)
    plt.show()
    for name, values in zip(("near", "far"), out):
        for place, row in (("traded", 0), ("goal", 4), ("fork", 7)):
            print(f"{name:4s} {place:6s}", *(f"{v:6.2f}" for v in values[row]))
    return out


def swap_share(model, place, layers, half):
    """interval() for one swap of B's state: the share of the way from A's to B's mean margin."""
    low, high = (at_the_fork(model, b[k], {}, b)[0] for k in "ab")
    moved = at_the_fork(model, b["a"], swap_patch(model, b["b"], b[place], layers), b)[0] - low
    return interval(moved[half], (high - low)[half])


near_map, far_map = draw_maps(model)
print("far twins, the goal's token after two blocks: {:.2f} [{:.2f}, {:.2f}]".format(*swap_share(model, "goal", [2], ~near)))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_patch_map.png" width="940">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Two columns of each map had to come out the way they did. Which ones, and why? Then follow the red from left to right: where does the news stop on its way to the fork?

<details><summary>Answer</summary>

**The outer columns are fixed.** Before the first block, the two rows differ only in the two traded tokens. Swapping those gives maze B exactly (1.00), and swapping anything else changes nothing.
After the last block there's no attention left to carry news anywhere, so only the fork cell's own state counts. Everything in between was open.

**Near twins** take a direct flight. The news sits in the traded tokens after one block, and then moves to the fork cell: 0.35 after two blocks and 0.71 after three. The solver stands at the fork and looks up the passages that start there.

**Far twins** have a stopover. After two blocks, 0.37 of the change sits at **the goal's token**, 95% interval [0.28, 0.46], and the fork cell still knows nothing (0.01). One block later, the goal's row is dark again (0.03) and the fork cell has 0.45.
Part of the news goes from the list to the goal, and from the goal to the walker. The solver does prepare something before it needs it. But it does so at the token that says where the exit is, not at the end of the list where we went looking for a map.

`ADJ_END` stays blank in every column of both maps. So the truth is a mixture of the second and the third story, and we would have missed it if we had trusted the probe about *where* to look.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### The solver, or just this training run?

All of this came from one set of random starting weights. Let's train a second solver with another seed and draw its maps on the same twins.

**Make a prediction first:** here are three findings. Which will survive in the second solver?

1. A swap at `ADJ_END` does next to nothing.
2. For far twins, some of the news stops at the goal's token.
3. It gets there after two blocks.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

second, second_losses = train_maze_transformer(make_batch, seed=1)
print(f"second solver: loss {np.mean(second_losses[-200:]):.3f} (first solver {np.mean(train_losses[-200:]):.3f})")
second_maps = draw_maps(second, "A second solver, trained from another seed")
for half, name in ((near, "near"), (~near, "far")):
    print(f"{name:4s} twins, ADJ_END swapped after every block: " + "{:.3f} [{:.3f}, {:.3f}]".format(*swap_share(second, "end", range(1, 5), half)))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_patch_map_seed1.png" width="940">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Answer</summary>

**1 survives, with a footnote.** For near twins, B's whole state at `ADJ_END` moves the second solver by 0.000 [−0.002, 0.002] of the change. For far twins it's 0.031 [0.002, 0.062]. That interval just misses zero, so a trickle may run through the end of the list in this solver. It's small next to what the goal's token carries.

**2 survives.** In far twins, 0.53 of the change sits at the goal's token after three blocks.

**3 doesn't, at least not as it stands.** After two blocks the goal holds only 0.15, and most of the news is still at the traded tokens (0.71). This solver runs late: near news mostly reaches the fork cell in the third block, and far news in the last one.

We trained six of these solvers while writing this lesson. The stop at the goal's token showed up in all six, sometimes after two blocks and sometimes after three. If you'd studied only the first one, you might have written "block 2 is where the goal reads the list" in a paper.
Your own two solvers will differ a little from ours too, because training on a GPU isn't exactly repeatable.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - what does "nobody reads it" mean? (no code)

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

A colleague sees the table and writes: *"The solver never uses the information it stores at `ADJ_END`."*

1. Suppose every number in the table is right. Find two ways in which the sentence could still be false.
2. For each of them, describe an experiment that could show it. Say what you'd swap or block, what you'd measure, and what result would prove your colleague wrong.

<details><summary>Hint</summary>

What is the same in both twins, so that a swap can't change it? And what would the solver do if it *couldn't* look at the list any more?

</details>

<details><summary>Solution</summary>

There are more than two. Here are three.

**A swap only tests what differs between the twins.** Both lists have the same length and the same tally, so `ADJ_END` could hold either of these, the solver could rely on it, and we'd see nothing. To test this, take donors that differ in the number of passages
or in the tally (the "wrong maze" pairs from Part 2, for example), swap `ADJ_END` and score the routes. If legality drops, your colleague is wrong.

**There could be a backup.** Perhaps the solver prefers the list, and falls back on `ADJ_END` when it can't reach the list. Block the attention from the question and the route to the list's tokens, then compare a swap at `ADJ_END` with no swap.
If the margin now moves, the information *can* be used.

**We only looked at one decision.** The table shows the choice at the fork and the routes on 400 selected puzzles in one trained solver. Another decision (when to stop, say) or another training run might read `ADJ_END`. Repeat the comparison there.

What the experiment does show is narrower, and still surprising: *which of the twins we're in* is stored at `ADJ_END`, and at the fork the solver gets this from somewhere else.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Pick a twin (0 to 199 change right at the fork, 200 to 399 further on), a place and the blocks after which you swap. `"end"`, `"traded"`, `"elsewhere"` and `"goal"` are the places we've used.
The cell first lists the far twins in which a swap at the goal's token alone turns the solver from the old exit to the new one, and draws the first of them. Some things to look for:

- a far twin that isn't in the list, where the same swap isn't enough,
- a twin that the solver gets wrong even in maze B. What does a swap do there?
- layers `[0]` at `"traded"`. Why does this always give the same route as maze B?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def try_swap(index, place="goal", layers=(2,)):
    """Draw the solver's route in maze A, in A with B's state at `place` after each number of blocks in `layers`, and in maze B."""
    w, one = twins[index], {name: values[[index]] for name, values in b.items()}
    donor = one["c"] if place == "elsewhere" else one["b"]
    runs = {
        "maze A": (one["a"], {}, w.puzzle.maze),
        f"swap at {place}, blocks {list(layers)}": (one["a"], swap_patch(model, donor, one[place], layers), w.puzzle.maze),
        "maze B": (one["b"], {}, w.turned),
    }
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), constrained_layout=True)
    for ax, (name, (tokens, patch, maze)) in zip(axes, runs.items()):
        margin, choice = at_the_fork(model, tokens, patch, one)
        length = int(one["prefix"])
        route = rollout_model(model, [w.puzzle], patch=patch, batch=(tokens[:, :length], one["prefix"]))[0]
        print(f"{name:32s} margin {margin.item():+6.2f}   route {route}")
        utils.plot_maze(ax, maze, path=route, origin=w.puzzle.origin, target=w.puzzle.target, title=name, fork=w.old_path[w.fork], square=w.lost)
    plt.show()


_, after_goal = at_the_fork(model, b["a"], swap_patch(model, b["b"], b["goal"], [2]), b)
turned_by_goal = ((choices["maze A"] == b["old"]) & (after_goal == b["new"]) & (choices["maze B"] == b["new"]) & ~near).nonzero().flatten().tolist()
print("far twins turned around by the goal's token alone:", turned_by_goal)
try_swap(index=turned_by_goal[0], place="goal", layers=(2,))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_try_edit.png" width="820">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

Each claim of this lesson, with the experiment behind it:

| Claim | Experiment | What would have proved us wrong |
|---|---|---|
| The routes follow the list that is shown. | The same routes judged on the wrong and on the shown maze (Part 2) | Equal scores on both |
| `ADJ_END` stores walls, not just a tally. | Twins with the same tally, with an untrained transformer next to it | The trained solver at 0.5 as well |
| At this fork, the solver makes next to no use of that copy. | B's whole state at `ADJ_END`, after every block, in two solvers | A margin that moves towards B by more than a few percent |
| The news starts at the passages' own tokens. For a change right at the fork, the fork cell looks it up there. | One place and one depth at a time, near twins | A fork cell that stays blank until the last block |
| For changes further on, part of the news stops at the goal's token. | The same map for far twins, with an interval, in two solvers | A blank row at the goal |

A probe told us correctly *what* is stored. It couldn't tell us *who reads it*. For that we had to change the state and watch the behaviour.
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
You've trained a maze solver, read walls out of it, and traced one piece of news from the list to a decision. Now predict five results you haven't seen.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried.
A wrong answer here isn't a failure. It shows which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case close to the one it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** An interval or a word earns three points for an exact match and nothing otherwise. The ranking earns one point per correctly ordered pair. Your score stays in this notebook.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

## Q1. A tally without loops &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** With 3 to 9 extra passages, the majority rule gets 0.684 of the walls right and the ridge probe on the tally 0.887.

**This question changes.** All mazes are trees: no extra passage, so exactly 35 of the 60 pairs are open. The majority rule falls to $35/60 \approx 0.58$. We fit the tally probe again on 4,000 trees and test it on 400 other trees.

```diff
- probe_puzzles = generate_puzzles(4000, seed=11, exclude=train_keys)
+ trees = generate_puzzles(4000, seed=11, extra_edges=0)
```

**What share of the walls does the tally probe get right now?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.60 | 0.60 to 0.70 | 0.70 to 0.80 | 0.80 to 0.87 | 0.87 or more |

## Q2. Trade the first tokens &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In `a c`, `d b` the two *second* tokens had traded places. When we swapped B's state into these two positions after one block, the near twins went the whole way to maze B (1.00).

**This question changes.** We write both passages of the square the other way round, in both mazes. Now the two *first* tokens trade places: `b a` and `c d` turn into `c a` and `b d`. As before, we swap B's state into the two positions where the rows differ, after one block.

```diff
- swap_patch(model, b["b"], b["traded"], [1])
+ swap_patch(model, mirrored_b, b["traded"] - 1, [1])      # the solver reads mirrored_a
```

**What share of the way to maze B do the near twins go?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.10 | 0.10 to 0.35 | 0.35 to 0.65 | 0.65 to 0.90 | 0.90 or more |

## Q3. The fewest loops &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** On the mixture of 3 to 9 extra passages the solver found a shortest path on 298 of 400 mazes. With only 0 or 1 extra it solved 0.

**This question changes.** Use exactly 3 extra passages, the fewest in training. Reusing the generator seed gives us the same underlying trees, but origins and goals can change.

```diff
- held_puzzles = generate_puzzles(400, seed=2, exclude=train_keys)
+ q3_puzzles = generate_puzzles(400, seed=2, extra_edges=3, exclude=train_keys)
```

**How does the number solved optimally change?** Predict the new count minus the mixture count. A change of four solves is one percentage point.

| a | b | c | d | e |
|---|---|---|---|---|
| below −60 | −60 to −21 | −20 to 19 | 20 to 59 | 60 or more |

## Q4. Two blocks instead of four &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 6 points

**From the lesson.** The maps show how many blocks the news needs on its way to the fork, for near and for far twins.

**This question changes.** Train a solver with two blocks and otherwise the same settings. For each solver, count the twins in which it picks the right exit in **both** mazes: the old one in A and the new one in B.

```diff
- model, train_losses = train_maze_transformer(make_batch)
+ shallow, _ = train_maze_transformer(make_batch, n_layers=2)
```

**Rank the four shares, lowest first.** Use `<` between runs and `=` when the gap is **at most 0.10**.

- **A**: four blocks, near twins
- **B**: four blocks, far twins
- **C**: two blocks, near twins
- **D**: two blocks, far twins

## Q5. The goal's own doors &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** For far twins, 0.37 of the change passed through the goal's token after two blocks.

**This question changes.** Split the far twins into two groups: those where the goal is one of the four cells of the turned square, and those where the goal lies outside it. Then repeat the swap at the goal's token after two blocks.

```diff
- swap_share(model, "goal", [2], ~near)
+ swap_share(model, "goal", [2], ~near & goal_in_square), swap_share(model, "goal", [2], ~near & ~goal_in_square)
```

**In which group does the goal's token carry the larger share?** Answer `"inside"` (the goal is in the square), `"outside"`, or `"same"` if the two shares differ by at most 0.10.

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4": "",  # lowest to highest, using < or =
    "Q5": "",  # "inside", "outside" or "same"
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
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz(
    {
        "Q1": Interval("d", points=3),
        "Q2": Interval("a", points=3),
        "Q3": Interval("b", points=3),
        "Q4": Ranking("D < B < C = A"),
        "Q5": Word("inside", points=3, choices=("inside", "outside", "same")),
    }
)
if MAIN:
    quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Q1. A tally without loops</summary>

**Answer.** d. The tally probe gets **0.852** of the walls right.

**Mental model.** The majority rule lives off the base rate, so it drops by a tenth when the base rate does. The tally lives off the 36 sums: a cell that comes up once has one passage and otherwise walls, in a tree just as in a maze with loops.
It loses a little, because fewer passages means less help from the base rate, but it stays far above the rule.

If you chose c, you probably took the ten points that the majority rule loses off the tally as well. If you chose e, you assumed that nothing changes. A tree is a little harder to pin down from its counts.

</details>

<details>
<summary>Q2. Trade the first tokens</summary>

**Answer.** a. The share is **0.001**. With the swap at the *second* tokens of the same two passages it is 0.999, although these tokens are the same in both rows.

**Mental model.** Attention looks back, never ahead. When the solver reads the first token of `c a`, it can't know yet that `a` comes next. Only the second token can find out who its partner is, and in this solver that happens in the first block.
The map told you so: the fork cell already had some of the news after two blocks, so the second block must have found finished passages in the list. From then on, whatever is stored at the first tokens is no longer needed.

If you chose e, you moved the result from the lesson over without asking which of the two tokens knows about the pair. At layer 0 you'd have been right: there, the swap hands the solver maze B.

</details>

<details>
<summary>Q3. The fewest loops</summary>

**Answer.** b. The solver finds a shortest path on 261 of 400 puzzles, a change of **−37** from 298.

**Mental model.** The strongest clue in Part 2 is where the question lands in the sequence. With three extra passages the list has a familiar length, so there's no collapse as with 0 or 1 extra.
But with fewer loops there are fewer routes to choose from, so a wrong turn may cost more. That's our best guess for the drop, and we haven't tested it.

If you chose a, remember that the sparsest training mazes also have 3 extra passages. If you chose c, you predicted no change.
Changing the extra passages also changes which origins and goals pass the minimum distance, so the difference doesn't isolate the effect of loops.

</details>

<details>
<summary>Q4. Two blocks instead of four</summary>

**Answer.** D &lt; B &lt; C = A. The shares are A 0.805, B 0.22, C 0.73 and D 0.055.

**Mental model.** Near twins need two blocks: one to join the two cells of a passage, one for the fork cell to look the passage up. The shallow solver has two, and it's almost as good as the deep one.
Far twins need more. The news from beyond the next step has to be combined somewhere before the fork cell can use it, and the map showed a stopover at the goal. With two blocks there's no time for a stopover.

If you ranked both shallow runs below both deep ones, you were thinking "deeper is better" in general. What matters is how many blocks a *particular* decision needs.
Flipping a coin between the two exits would be right in both mazes a quarter of the time, so the deep solver isn't doing well on far twins either, and the shallow one is below even that: it often takes the same exit in both mazes.

</details>

<details>
<summary>Q5. The goal's own doors</summary>

**Answer.** inside. With the goal in the turned square (78 twins), the goal's token carries 0.54 [0.43, 0.66] of the change. With the goal outside (122 twins), it carries 0.05 [0.01, 0.14].

**Mental model.** Near twins showed what a cell's token does in this solver: it looks up the passages that start at its own cell. The goal's token stands for a cell too. It collects its own doors, and the fork cell can then read there from which side the exit can be entered.
A turned square that doesn't touch the goal is none of its business.

If you chose "same", you took the goal's token for a summary of the whole maze. It's a much smaller note than that. The ranges are wide, since the outside group has a small total change (1.5 logits on average, against 4.2 inside).

</details>

## Try it yourself - reproduce one result

For Q2 you already have everything. Try this in a new cell before the key runs do it for you.

```python
mirrored_a, mirrored_b = (write_backwards(b[k], b["traded"]) for k in "ab")   # write_backwards is defined in the next cell
patch = swap_patch(model, mirrored_b, b["traded"] - 1, [1])
moved = at_the_fork(model, mirrored_a, patch, b)[0] - at_the_fork(model, mirrored_a, {}, b)[0]
print(moved[near].mean())
```

## The key runs

The next cell trains the solver with two blocks, runs all five questions and checks the written key.
The checks compare the key with *your* solvers. If one of yours lands on the other side of an edge, the cell prints all the numbers and then stops with the question's name, before it draws the figure. That's a difference between training runs, not a mistake of yours. Comment out that `assert` to see the figure.

<details>
<summary>Help - how should I read this figure?</summary>

The three panels on the left show the intervals of Q1 to Q3 with their letters. The red dot is the result, the grey diamond is what you'd get if nothing changed. The panel at the top right has the four shares of Q4. A coin flip at each fork would be right in both mazes a quarter of the time.
At the bottom right are the two groups of Q5 with 95% intervals.

</details>

**What this quiz tested**

- Q1: what the tally's score rests on.
- Q2: which token can know about a pair, and when.
- Q3: a shift inside the training range against one outside it.
- Q4: counting the blocks that a decision needs.
- Q5: what the goal's token stores.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value, edges):
    return "abcde"[sum(value >= edge for edge in edges)]


def write_backwards(tokens, second_positions):
    """The same rows with the passages at `second_positions` (positions of their second tokens) written the other way round."""
    out, rows = tokens.clone(), t.arange(len(tokens), device=tokens.device)[:, None]
    out[rows, second_positions], out[rows, second_positions - 1] = tokens[rows, second_positions - 1], tokens[rows, second_positions]
    return out


def both_right(model, half):
    """Share of twins in which the solver takes the old exit in maze A and the new one in maze B."""
    in_a, in_b = (at_the_fork(model, b[k], {}, b)[1] for k in "ab")
    return ((in_a == b["old"]) & (in_b == b["new"]))[half].float().mean().item()


EDGES = {"Q1": [0.60, 0.70, 0.80, 0.87], "Q2": [0.10, 0.35, 0.65, 0.90], "Q3": [-60, -20, 20, 60]}
start = time.time()
# Q1: the tally on trees
trees, more_trees = generate_puzzles(4000, seed=11, extra_edges=0), generate_puzzles(400, seed=2, extra_edges=0)
y_trees, y_more = (t.stack([edge_labels(p.maze) for p in ps]).to(device) for ps in (trees, more_trees))
tally_trees, tally_more = (count_cells(batch_tokens(ps, with_path=False)[0]).to(device) for ps in (trees, more_trees))
q1 = open_accuracy(ridge_probe_predict(tally_trees, 2 * y_trees - 1, tally_more), y_more)
# Q2: trade the first tokens
mirrored_a, mirrored_b = (write_backwards(b[k], b["traded"]) for k in "ab")
low, high = (at_the_fork(model, x, {}, b)[0][near].mean() for x in (mirrored_a, mirrored_b))
q2, q2_second = (
    ((at_the_fork(model, mirrored_a, swap_patch(model, mirrored_b, where, [1]), b)[0][near].mean() - low) / (high - low)).item()
    for where in (b["traded"] - 1, b["traded"])
)
# Q3: the fewest loops
q3_puzzles = generate_puzzles(400, seed=2, extra_edges=3, exclude=train_keys)
q3_count = round(400 * score_rollouts(rollout_model(model, q3_puzzles), q3_puzzles)["optimal"])
q3 = q3_count - round(400 * normal["optimal"])
# Q4: two blocks
shallow, _ = train_maze_transformer(make_batch, n_layers=2)
q4 = {"A": both_right(model, near), "B": both_right(model, ~near), "C": both_right(shallow, near), "D": both_right(shallow, ~near)}
# Q5: the goal's own doors
goal_in_square = t.tensor([any(w.puzzle.target in e for e in w.lost) for w in twins], device=device)
q5 = {"inside": ~near & goal_in_square, "outside": ~near & ~goal_in_square}
q5_gap = {k: (margins["maze B"] - margins["maze A"])[group].mean().item() for k, group in q5.items()}
q5_n = {k: int(group.sum()) for k, group in q5.items()}
q5 = {k: swap_share(model, "goal", [2], group) for k, group in q5.items()}

print(f"Q1: the tally gets {q1:.3f} of the walls in trees -> {letter(q1, EDGES['Q1'])}")
print(f"Q2: swap at the traded first tokens {abs(q2):.3f} -> {letter(q2, EDGES['Q2'])}; at the second tokens of the same passages {q2_second:.3f}")
print(f"Q3: {q3_count}/400, change {q3:+d} -> {letter(q3, EDGES['Q3'])}")
print(f"Q4: right in both mazes { {k: round(v, 3) for k, v in q4.items()} } -> {Ranking.from_values(q4, eps=0.10).key_text}")
print("Q5: " + "; ".join(f"goal {k} the square: {q5[k][0]:.2f} [{q5[k][1]:.2f}, {q5[k][2]:.2f}] of {q5_gap[k]:.1f} logits, {q5_n[k]} twins" for k in q5))
print(f"(the key runs took {time.time() - start:.0f}s)")
if t.cuda.is_available():
    print(f"(peak GPU memory allocated by this notebook: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB)")
assert letter(q1, EDGES["Q1"]) == quiz.questions["Q1"].key, "Q1"
assert letter(q2, EDGES["Q2"]) == quiz.questions["Q2"].key, "Q2"
assert letter(q3, EDGES["Q3"]) == quiz.questions["Q3"].key, "Q3"
assert Ranking.from_values(q4, eps=0.10).key_text == quiz.questions["Q4"].key_text, "Q4"
assert q5["inside"][0] - q5["outside"][0] > 0.10 and quiz.questions["Q5"].key == "inside", "Q5"
print("The written key matches these runs.")

fig = plt.figure(figsize=(11.5, 6), constrained_layout=True)
grid = fig.add_gridspec(6, 2, width_ratios=(1.2, 1))
red, grey = "#c1121f", "#495057"
for i, (name, value, unchanged, limits, xlabel) in enumerate([
    ("Q1", q1, tally_acc, (0.5, 1), "share of walls right"),
    ("Q2", q2, near_map[0, 1], (-0.05, 1.1), "share of the way to maze B"),
    ("Q3", q3, 0, (-100, 100), "change in solves out of 400"),
]):
    ax = fig.add_subplot(grid[2 * i : 2 * i + 2, 0])
    ax.grid(False)
    for edge in EDGES[name]:
        ax.axvline(edge, color="#adb5bd", lw=0.8)
    for label, lo, hi in zip("abcde", [limits[0], *EDGES[name]], [*EDGES[name], limits[1]]):
        ax.text((lo + hi) / 2, 0.8, label, ha="center", color=grey, transform=ax.get_xaxis_transform())
    ax.plot(unchanged, 0, "D", color=grey, label="if nothing changed")
    ax.plot(value, 0, "o", color=red, ms=10, label="result")
    ax.set(title=f"{name}   {value:+d}" if name == "Q3" else f"{name}   {abs(value):.3f}", xlabel=xlabel, xlim=limits, ylim=(-1, 1), yticks=[])
    if i == 0:
        ax.legend(fontsize=8, loc="lower left", ncol=2)
ax = fig.add_subplot(grid[:3, 1])
bars = ax.bar(["A\n4 blocks, near", "B\n4 blocks, far", "C\n2 blocks, near", "D\n2 blocks, far"], list(q4.values()), color=["#1c7ed6", "#f08c00"] * 2)
ax.bar_label(bars, fmt="%.2f")
ax.axhline(0.25, color="black", ls=":", label="coin flips")
ax.set(title="Q4   Right exit in both mazes", ylabel="share of twins", ylim=(0, 1))
ax.legend(fontsize=8)
ax = fig.add_subplot(grid[3:, 1])
for k, (share, lo, hi) in enumerate(q5.values()):
    ax.errorbar(k, share, yerr=[[share - lo], [hi - share]], fmt="o", color=red, capsize=5, ms=9)
ax.axhline(0, color="black", lw=0.8)
ax.set(title="Q5   Far twins, swap at the goal's token", ylabel="share of the way to B", xticks=[0, 1], xticklabels=["goal in the square", "goal outside"], xlim=(-0.6, 1.6))
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_quiz_runs.png" width="1000">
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
## Things to try next

**Take the list away.** We found that the solver doesn't read `ADJ_END` at the fork. Would it, if it had to? Add an attention mask that hides the list from the question and the route, and see how much of the solver's skill is left. Then swap `ADJ_END` between twins again.

**Which head carries it?** The maps say *when* the news moves and from where to where. Now patch the output of single attention heads at the fork cell and at the goal's token. For near twins, is there one head that attends from a cell to the second tokens of its passages? What does its attention pattern look like along a whole route?

**Train it to draw the map.** Add a second loss that asks the solver to list all neighbours of a random cell right after `ADJ_END`. Does it now read the end of the list at the fork too, or does it keep two copies that don't talk to each other?

**Look at the mistakes.** In far twins the solver often takes the same exit in both mazes. Pick ten such pairs with `try_swap`. Does it head for the exit's direction, or for the exit with more passages behind it?

## What this lesson leaves open

- **One decision.** The twins test a single fork on puzzles with exactly one shortest route. Only about one puzzle in thirteen gives us such a pair. On most mazes several things change at once, and we haven't tested those.
- **What twins have in common.** Swaps between twins can't say anything about information that both share, such as the length of the list, the tally, the origin and the goal.
- **Averages.** A share of 0.4 can mean that every twin moves by 40%, or that four in ten move all the way. The dots in the big figure tell you more than the maps do.
- **A small world.** This is a toy with six by six cells and four blocks. All other grid sizes and list lengths that we tried in Part 2 broke it.

## The same question in larger models

Language models also gather information at tokens that end something, such as a comma or a full stop. [Tigges et al.](https://arxiv.org/abs/2310.15154) call this *summarization*. They find that in Pythia and GPT-2 the commas and full stops hold part of a text's sentiment, **and that later tokens do use it**.
So the same kind of place can be a dead end in one model and a relay in another. Only an intervention tells you which.

[Ravichander et al.](https://arxiv.org/abs/2005.00719) show the other side in language models of their time: probes decode properties of a sentence that the task doesn't need at all.
[Elazar et al.](https://arxiv.org/abs/2006.00995) remove what a probe can read and check whether the model's behaviour changes. We rewrote it instead of removing it.

### Further reading

- [Spies et al., *Transformers Use Causal World Models in Maze-Solving Tasks*](https://arxiv.org/pdf/2412.11867) find causally relevant maze features with sparse autoencoders, in solvers trained on a similar task. Look at where in the sequence their features live and compare with our maps.
- [Li et al., *Emergent World Representations*](https://arxiv.org/abs/2210.13382) edit the board state of OthelloGPT and change its moves. There, the edited position is also the one that makes the move. [Nanda's follow-up](https://www.neelnanda.io/mechanistic-interpretability/othello) asks how the choice of labels affects linear decodability.
- [Hewitt and Liang, *Designing and Interpreting Probes with Control Tasks*](https://arxiv.org/abs/1909.03368) is the classic on how to tell what a probe found from what it learned by itself.
'''
